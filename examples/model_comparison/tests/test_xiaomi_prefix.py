"""Official Xiaomi prefix conversion without a model process or robot connection."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from comparison.contracts import NeroKinematics, Prediction, xr_absolute_eef
from comparison.deployment import NativePolicyProcess
from comparison.native_worker import normalize_xiaomi_prefix
from scipy.spatial.transform import Rotation
from test_deployment import make_deployment, payload


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    policy = NativePolicyProcess(str(make_deployment(tmp_path, "xiaomi")))
    policy.process = SimpleNamespace(poll=lambda: None)
    policy.kinematics = NeroKinematics()
    captured = {}

    def infer(message, check, timeout):
        check()
        captured["message"] = message
        relative = np.zeros((30, 60), dtype=np.float32)
        prefix = message.get("action_prefix")
        if prefix is not None:
            relative[:len(prefix)] = prefix
        actions = xr_absolute_eef(relative, message["state"], policy.kinematics)
        corruption = captured.get("corrupt")
        if corruption == "position":
            actions[0, 0] += 0.003
        elif corruption == "rotation":
            matrix = Rotation.from_rotvec([0.1, 0, 0]).as_matrix()
            actions[0, 3:6] = matrix @ actions[0, 3:6]
            actions[0, 6:9] = matrix @ actions[0, 6:9]
        elif corruption == "gripper":
            actions[0, 9] += 0.003 * 20
        elif corruption == "degenerate":
            actions[0, 3:9] = 0
        elif corruption == "representation":
            actions[0, 0] += 0.0008
            actions[0, 9] += 0.0005 * 20
        elif corruption == "no_tail":
            actions = actions[:len(prefix)]
        return Prediction(actions, "eef", 0.1, "xiaomi")

    def convert(prediction, state, model, check):
        captured["tail_seed"] = state.copy()
        captured["tail_length"] = len(prediction.actions)
        return np.tile(state, (len(prediction.actions), 1))

    def close():
        policy.closed = True
        policy.process = None
        policy.executor.shutdown(wait=False, cancel_futures=True)

    monkeypatch.setattr(policy, "infer", infer)
    monkeypatch.setattr(policy, "close", close)
    monkeypatch.setattr("comparison.deployment.joint_actions", convert)
    try:
        yield policy, captured
    finally:
        close()


def physical_prefix():
    sample = payload()
    prefix = np.tile(sample["state"], (2, 1)).astype(np.float64)
    prefix[:, 0] += [0.010000000012345, 0.020000000023456]
    prefix[:, 4] -= [0.005, 0.01]
    prefix[:, 7] += [0.001, 0.002]
    return prefix


def test_joint_prefix_is_transformed_to_measured_tool_frame(bridge):
    policy, captured = bridge
    sample, prefix = payload(), physical_prefix()
    policy.call({**sample, "action_prefix": prefix}, lambda: None)
    wire = captured["message"]["action_prefix"]
    assert wire.shape == (2, 60)
    position, rotation = policy.kinematics.pose(sample["state"][:7])
    for index, point in enumerate(prefix):
        target_position, target_rotation = policy.kinematics.pose(point[:7])
        np.testing.assert_allclose(wire[index, 8:11], rotation.T @ (target_position - position), atol=1e-7)
        np.testing.assert_allclose(
            wire[index, 11:14], Rotation.from_matrix(rotation.T @ target_rotation).as_rotvec(), atol=1e-7
        )
        np.testing.assert_allclose(wire[index, 14], point[7] - sample["state"][7], atol=1e-7)
    np.testing.assert_array_equal(wire[:, :8], 0)
    np.testing.assert_array_equal(wire[:, 15:], 0)


def test_original_joint_prefix_is_exact_and_tail_uses_its_last_seed(bridge):
    policy, captured = bridge
    prefix = physical_prefix()
    result = policy.call({**payload(), "action_prefix": prefix}, lambda: None)
    np.testing.assert_array_equal(result["actions"][:2], prefix)
    np.testing.assert_array_equal(captured["tail_seed"], prefix[-1])
    assert captured["tail_length"] == 1  # This fixture requests three returned steps.
    assert result["prefix_steps"] == 2


def test_unprefixed_call_retains_original_behavior_and_does_not_reuse_a_prefix(bridge):
    policy, captured = bridge
    sample = payload()
    policy.call({**sample, "action_prefix": physical_prefix()}, lambda: None)
    result = policy.call(sample, lambda: None)
    assert "action_prefix" not in captured["message"]
    np.testing.assert_array_equal(captured["tail_seed"], sample["state"])
    assert captured["tail_length"] == sample["prediction_steps"]
    assert result["prefix_steps"] == 0


@pytest.mark.parametrize("corruption", ["position", "rotation", "gripper", "degenerate"])
def test_nonmatching_native_prefix_is_rejected_instead_of_forced(bridge, corruption):
    policy, captured = bridge
    captured["corrupt"] = corruption
    with pytest.raises(ValueError, match="prefix"):
        policy.call({**payload(), "action_prefix": physical_prefix()}, lambda: None)
    # The action is rejected, but its completed RPC leaves the worker usable.
    assert policy.is_alive() and not policy.closed
    assert "tail_seed" not in captured


def test_bf16_sized_error_is_tolerated_but_original_prefix_remains_exact(bridge):
    policy, captured = bridge
    prefix = physical_prefix()
    captured["corrupt"] = "representation"
    result = policy.call({**payload(), "action_prefix": prefix}, lambda: None)
    np.testing.assert_array_equal(result["actions"][:len(prefix)], prefix)
    assert not policy.closed


def test_prefix_without_new_tail_is_rejected(bridge):
    policy, captured = bridge
    captured["corrupt"] = "no_tail"
    with pytest.raises(ValueError, match="prefix and a new action tail"):
        policy.call({**payload(), "action_prefix": physical_prefix()}, lambda: None)
    assert policy.is_alive() and not policy.closed
    assert "tail_seed" not in captured


@pytest.mark.parametrize("prefix", [np.zeros((0, 8)), np.zeros((30, 8)), np.zeros(8), np.zeros((2, 9)), np.full((2, 8), np.nan)])
def test_invalid_physical_prefix_is_rejected_before_model_call(bridge, prefix):
    policy, captured = bridge
    with pytest.raises(ValueError, match="prefix"):
        policy.call({**payload(), "action_prefix": prefix}, lambda: None)
    assert "message" not in captured


@pytest.mark.parametrize("channel,value,error", [(0, 4.0, "joint limits"), (7, 0.2, "gripper width")])
def test_out_of_range_physical_prefix_is_rejected(bridge, channel, value, error):
    policy, captured = bridge
    prefix = physical_prefix()
    prefix[0, channel] = value
    with pytest.raises(ValueError, match=error):
        policy.call({**payload(), "action_prefix": prefix}, lambda: None)
    assert "message" not in captured


@pytest.mark.parametrize("model", ["g05", "cosmos"])
def test_other_models_reject_prefixes(bridge, model):
    policy, captured = bridge
    policy.model = model
    with pytest.raises(ValueError, match="only by Xiaomi"):
        policy.call({**payload(), "action_prefix": physical_prefix()}, lambda: None)
    assert "message" not in captured


def test_worker_prefix_normalization_matches_official_timestep_statistics():
    mean = np.arange(30, dtype=np.float32)[:, None] * np.ones((1, 60), dtype=np.float32)
    std = np.full((30, 60), 2.0, dtype=np.float32)
    mask = np.zeros((30, 60), dtype=np.float32)
    mask[:, 8:15] = 1
    prefix = np.full((3, 60), 9.0, dtype=np.float32)
    normalized = normalize_xiaomi_prefix(prefix, mean, std, mask)
    expected = ((prefix - mean[:3]) / (std[:3] + 1e-6)) * mask[:3]
    np.testing.assert_array_equal(normalized, expected)
    np.testing.assert_array_equal(normalized[:, :8], 0)
    np.testing.assert_array_equal(normalized[:, 15:], 0)
    recovered = (normalized * (std[:3] + 1e-6) + mean[:3]) * mask[:3]
    np.testing.assert_allclose(recovered, prefix * mask[:3], rtol=1e-6)


@pytest.mark.parametrize("prefix", [np.zeros((0, 60)), np.zeros((30, 60)), np.zeros((2, 8)), np.full((2, 60), np.inf)])
def test_worker_rejects_invalid_tool_frame_prefix(prefix):
    with pytest.raises(ValueError, match="prefix"):
        normalize_xiaomi_prefix(prefix, np.zeros((30, 60)), np.ones((30, 60)), np.ones((30, 60)))
