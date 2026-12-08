"""Physical joint precision and strict trajectory rejection; no hardware access."""

from types import SimpleNamespace

import numpy as np
import pytest
from inference_platform.async_policy import AsyncBuffer
from inference_platform.contracts import Contract
from inference_platform.motion import JointStepLimitError, plan
from inference_platform.native_models import deployment_module


def contract(model="xiaomi", sides=None):
    return SimpleNamespace(
        count=7, dim=8, model_type=model, sides=sides or ["right"],
        config={"robot": "nero", "space": "joint"},
        actions=lambda values: np.asarray(values, dtype=float),
    )


def initial():
    return np.array([[0., 0., 0., 0., 0., 0., 0., .03]], dtype=np.float64)


def limits():
    return np.array([[[-3., 3.]] * 7])


def test_xiaomi_measured_feedback_keeps_precision_until_model_encoding():
    value = Contract.__new__(Contract)
    value.config = {"space": "joint"}
    value.model_type = "xiaomi"
    value.count = 7
    q = [0.1 + 1e-12] * 7
    state = value.state({"can1": {"joint_radians": q, "gripper_m": .03}}, {"right": "can1"})
    assert state.dtype == np.float64
    np.testing.assert_array_equal(state[:7], q)
    value.model_type = "pi05"
    assert value.state({"can1": {"joint_radians": q, "gripper_m": .03}}, {"right": "can1"}).dtype == np.float32


def test_xiaomi_ik_target_is_not_rounded_past_strict_guard(monkeypatch):
    from lerobot.robots.nero_dual_eef import nero_dual_eef as nero

    deployment = deployment_module()

    def bounded_solver(target, seed, bounds, step, **kwargs):
        assert seed.dtype == np.float64
        assert step == .20
        q = seed.copy()
        q[1] = .20
        return q, True, 0., 0.

    monkeypatch.setattr(nero, "solve_ik", bounded_solver)
    target = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., -.4]])
    prediction = deployment.Prediction(target, "eef", 0., "xiaomi")
    actions = deployment.joint_actions(prediction, initial()[0], "xiaomi")
    assert actions.dtype == np.float64
    points, durations, _ = plan(actions, contract(), initial(), limits(), lambda: None)
    assert points[1, 0, 1] == .20
    assert durations[0] == .8
    # The legacy cast really is outside the guard; it must not be accepted by
    # changing the guard's threshold or adding a broad epsilon.
    with pytest.raises(JointStepLimitError):
        plan(actions.astype(np.float32), contract(), initial(), limits(), lambda: None)


@pytest.mark.parametrize("seed_value", [0.1, .5471842288970947, 1.0779509544372559, -1.1])
def test_ik_step_bounds_round_only_inward(monkeypatch, seed_value):
    from lerobot.robots.nero_dual_eef import nero_dual_eef as nero

    seed = np.clip(np.full(7, seed_value), nero._JOINT_LIMITS[:, 0], nero._JOINT_LIMITS[:, 1])

    def bounded_fit(function, x0, *, bounds, **kwargs):
        low, high = bounds
        assert np.all(seed - low <= .20)
        assert np.all(high - seed <= .20)
        assert np.all(low >= nero._JOINT_LIMITS[:, 0])
        assert np.all(high <= nero._JOINT_LIMITS[:, 1])
        return SimpleNamespace(x=seed.copy())

    monkeypatch.setattr(nero, "least_squares", bounded_fit)
    _, ok, _, _ = nero.solve_ik(nero.joints_to_eef10(seed, .03), seed, max_joint_step_rad=.20)
    assert ok


@pytest.mark.parametrize("jump", [.20000001, .21, float(np.float32(.2))])
def test_over_limit_still_rejected_and_records_exact_joint(jump):
    action = initial().copy()
    action[0, 1] = -jump
    with pytest.raises(JointStepLimitError) as caught:
        plan(action, contract(), initial(), limits(), lambda: None)
    details = caught.value.motion_details
    assert details["transition"] == "segment_entry"
    assert details["limit_rad"] == .20
    assert details["arm_side"] == "right"
    assert details["violations"][0]["joint"] == 2
    assert details["violations"][0]["delta_rad"] == -jump
    assert details["violations"][0]["excess_rad"] > 0
    assert "右臂 J2" in str(caught.value)


def test_interior_jump_reports_point_and_preserves_fastwam_entry_rule():
    actions = np.tile(initial(), (2, 1))
    actions[:, 0] = [.5, .71]
    with pytest.raises(JointStepLimitError) as caught:
        plan(actions, contract("fastwam"), initial(), limits(), lambda: None)
    assert caught.value.motion_details["action_index"] == 1
    assert caught.value.motion_details["transition"] == "within_segment"
    assert caught.value.motion_details["limit_rad"] == .20
    actions[0, 0] = .50000001
    with pytest.raises(JointStepLimitError) as caught:
        plan(actions, contract("fastwam"), initial(), limits(), lambda: None)
    assert caught.value.motion_details["limit_rad"] == .50


def test_async_jump_includes_prefix_and_prediction_index():
    buffer = AsyncBuffer(initial())

    def planner(values, anchor):
        return plan(values, contract(), anchor, limits(), lambda: None)

    old = np.tile(initial(), (2, 1))
    old[:, 0] = [.1, .15]
    buffer.merge(old, 0, planner)
    prefix = buffer.reserve_prefix(1, 1 / 30)
    new = np.concatenate([prefix, prefix.copy()])
    new[-1, 0] = .31
    with pytest.raises(JointStepLimitError) as caught:
        buffer.merge(new, 0, planner)
    details = caught.value.motion_details
    assert details["async_merge"]["phase"] == "prefix_tail"
    assert details["async_merge"]["prefix_steps"] == 1
    assert details["async_merge"]["prediction_action_index"] == 1
