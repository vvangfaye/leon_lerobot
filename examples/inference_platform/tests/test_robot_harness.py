"""Exercise real harness orchestration with simulated I/O, never a CAN device."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pytest
import test_inference
from inference_platform.app import create_platform_app
from inference_platform.robot_harness import HarnessOptions, HarnessSession, validate_decision


def evaluation(**changes: object) -> dict:
    return {
        "stage": "locating",
        "failure": "none",
        "confidence": 0.95,
        "object_held": False,
        "object_supported": True,
        "in_target": False,
        "pose_acceptable": False,
        "gripper_released": True,
        "gripper_clear": True,
        "reason": "Object visible on the table, gripper clear",
        **changes,
    }


def completed() -> dict:
    return evaluation(
        stage="complete",
        in_target=True,
        pose_acceptable=True,
        reason="Object supported in matching slot after release and retraction",
    )


def observation() -> dict:
    now = time.monotonic()
    return {
        "captured": now,
        "state": np.zeros(8),
        "points": np.zeros((1, 8)),
        "images": {"observation.images.head": np.full((32, 48, 3), 110, np.uint8)},
        "camera_sources": {"observation.images.head": {"kind": "live", "device": "cam"}},
        "camera_timestamps": {"observation.images.head": now},
        "feedback_timestamps": {"arm": now},
    }


def decision(session: HarnessSession, action: str = "observe", facts: dict | None = None) -> dict:
    pending = session.snapshot()["pending"]
    return {
        "run_id": pending["run_id"],
        "observation_id": pending["observation_id"],
        "action": action,
        "chunks": 1,
        "evaluation": facts or evaluation(),
    }


@pytest.fixture
def session(tmp_path: Path) -> HarnessSession:
    return HarnessSession(
        HarnessOptions(required_live_roles=("head",)),
        "test-run",
        "pack",
        {"observation.images.head": "head"},
        output_root=tmp_path,
    )


@pytest.fixture
def runtime_case():
    case = test_inference.RuntimeTests(methodName="runTest")
    case.setUp()
    case.runtime.harness_output_root = case.root / "harness"
    try:
        case.load()
        yield case
    finally:
        case.doCleanups()


def start(case, **options: object) -> HarnessSession:
    settings = {
        **case.settings,
        "duration": 10,
        "harness": {
            "required_live_roles": ["head"],
            "chunks_per_step": 1,
            "max_policy_chunks": 3,
            **options,
        },
    }
    case.runtime.start("harness", settings, case.runtime.revision)
    case.wait(lambda: case.runtime.harness.snapshot()["pending"] is not None)
    return case.runtime.harness


def submit_current(session: HarnessSession, action: str = "observe", facts: dict | None = None) -> str:
    value = decision(session, action, facts)
    # The real owner updates each camera on its own acquisition thread.
    time.sleep(0.08)
    session.submit(value)
    return value["observation_id"]


def test_reply_is_bound_to_run_and_observation_and_consumed_once(session):
    session._publish(observation())
    value = decision(session)
    with pytest.raises(ValueError, match="旧观测"):
        session.submit({**value, "run_id": "old-run"})
    session.submit(value)
    with pytest.raises(ValueError, match="已提交"):
        session.submit(value)
    assert session._take_reply() == value
    with pytest.raises(ValueError, match="等待中的决策"):
        session.submit(value)


def test_rejects_generated_motion_and_malformed_facts(session):
    session._publish(observation())
    value = decision(session)
    with pytest.raises(ValueError, match="决策必须"):
        validate_decision({**value, "joint_targets": [0] * 7})
    for confidence in (float("nan"), float("inf"), True, -0.1):
        with pytest.raises(ValueError, match="confidence"):
            validate_decision({**value, "evaluation": evaluation(confidence=confidence)})
    with pytest.raises(ValueError, match="布尔值"):
        validate_decision({**value, "evaluation": evaluation(object_held="false")})


def test_static_and_stale_frames_cannot_be_evidence(session):
    value = observation()
    value["camera_sources"]["observation.images.head"]["kind"] = "fixed"
    with pytest.raises(ValueError, match="静态"):
        session._publish(value)
    value = observation()
    value["camera_timestamps"]["observation.images.head"] -= 1
    with pytest.raises(ValueError, match="过期"):
        session._publish(value)


def test_finish_requires_multiple_complete_observations(session):
    base = {"action": "finish", "evaluation": completed()}
    assert session._admit(base) == "observe"
    assert session.outcome == "unverified"
    assert session._admit({**base, "evaluation": completed() | {"gripper_clear": False}}) == "observe"
    assert session.confirmations == 0
    assert session._admit(base) == "observe"
    assert session._admit(base) == "stop"
    assert session.outcome == "success"


def test_retry_is_not_an_arbitrary_recovery_skill(session):
    assert session._admit({"action": "retry_policy", "evaluation": evaluation()}) == "stop"
    assert session.outcome == "needs_human"


def test_scene_change_invalidates_even_an_accepted_finish(session):
    session._publish(observation())
    time.sleep(0.02)
    fresh = observation()
    assert session._unchanged(fresh)
    fresh["images"]["observation.images.head"][:] = 200
    assert not session._unchanged(fresh)


def test_small_object_motion_is_not_diluted_by_unchanged_background(session):
    previous = observation()
    previous["images"]["observation.images.head"] = np.full((480, 640, 3), 110, np.uint8)
    session._publish(previous)
    time.sleep(0.02)
    fresh = observation()
    fresh["images"]["observation.images.head"] = previous["images"]["observation.images.head"].copy()
    fresh["images"]["observation.images.head"][200:260, 300:360] = 255
    assert not session._unchanged(fresh)


def test_expired_after_submission_is_not_consumed(session):
    session._publish(observation())
    session.submit(decision(session))
    session.pending["expires_at"] = time.monotonic() - 0.1
    assert session._take_reply() is None


def test_missing_camera_does_not_publish_an_orphan_active_job(runtime_case):
    case = runtime_case
    previous = case.runtime.job
    settings = {**case.settings, "harness": {"required_live_roles": ["head", "right"]}}
    with pytest.raises(ValueError, match="实时相机"):
        case.runtime.start("harness", settings, case.runtime.revision)
    assert case.runtime.job is previous
    assert case.manager.motion_job is None
    assert case.readers["arm"].commands == []


def test_agent_waits_before_motion_preserves_policy_state_and_verifies_success(runtime_case):
    case = runtime_case
    session = start(case)
    assert case.runtime.chunks == 0
    assert "pause" in case.readers["arm"].commands
    assert "send" not in case.readers["arm"].commands
    original = submit_current(session, "run_policy")
    case.wait(
        lambda: (
            session.snapshot()["pending"] is not None
            and session.snapshot()["pending"]["observation_id"] != original
        )
    )
    assert case.runtime.chunks == 1
    assert case.runtime.policy.calls.count("reset") == 1
    first = submit_current(session, "finish", completed())
    case.wait(
        lambda: (
            session.snapshot()["pending"] is not None
            and session.snapshot()["pending"]["observation_id"] != first
        )
    )
    assert session.outcome == "unverified"
    submit_current(session, "finish", completed())
    case.wait(lambda: not case.runtime.thread.is_alive())
    assert session.outcome == "success"
    assert case.readers["arm"].commands[-1] == "hold"
    assert case.runtime.chunks == 1
    assert json.loads((session.path / "result.json").read_text())["task_outcome"] == "success"


def test_timeout_never_marks_success_or_sends_motion(runtime_case):
    case = runtime_case
    session = start(case, decision_timeout_s=1)
    case.wait(lambda: not case.runtime.thread.is_alive())
    assert session.outcome == "needs_human"
    assert case.runtime.chunks == 0
    assert "send" not in case.readers["arm"].commands


def test_stop_during_agent_wait_holds_and_rejects_late_reply(runtime_case):
    case = runtime_case
    session = start(case)
    late = decision(session, "run_policy")
    started = time.monotonic()
    case.runtime.stop()
    case.wait(lambda: not case.runtime.thread.is_alive())
    assert time.monotonic() - started < 2
    assert session.outcome == "unverified"
    assert case.readers["arm"].commands[-1] == "hold"
    assert "send" not in case.readers["arm"].commands
    with pytest.raises(ValueError):
        session.submit(late)


def test_shadow_never_obeys_agent_stop_or_adds_pause(runtime_case):
    case = runtime_case
    session = start(case, mode="shadow")
    session.submit(decision(session, "request_human"))
    case.wait(lambda: not case.runtime.thread.is_alive())
    assert case.runtime.chunks == 3
    assert "pause" not in case.readers["arm"].commands
    assert session.outcome == "unverified"


def test_api_preserves_local_post_protection_and_does_not_start_hardware(runtime_case):
    case = runtime_case
    client = create_platform_app(runtime=case.runtime, devices=case.manager, candidates=[]).test_client()
    status = client.get("/api/harness")
    assert status.status_code == 200
    assert "body" in status.json["catalog"]["tasks"]
    assert client.get("/harness").status_code == 200
    assert client.post("/api/harness/start", json={}).status_code == 403
    result = client.post(
        "/api/harness/start",
        json={"revision": case.runtime.revision, "task_id": "body"},
        headers={"X-Platform-Request": "1"},
    )
    assert result.status_code == 409
    assert "训练任务" in result.json["error"]
    assert case.readers["arm"].commands == []


def test_unsupported_mode_is_rejected_before_preparing(runtime_case):
    case = runtime_case
    settings = copy.deepcopy(case.settings)
    settings.update(rtcEnabled=True, harness={"required_live_roles": ["head"]})
    with pytest.raises(ValueError, match="关闭 RTC"):
        case.runtime.start("harness", settings, case.runtime.revision)
    assert case.readers["arm"].commands == []
