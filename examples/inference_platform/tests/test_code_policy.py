"""Exercise the full code trajectory path without a model or real actuators."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from inference_platform import harness_api
from inference_platform.app import create_platform_app
from inference_platform.code_policy import JOINT_LIMITS, PHASES, REQUIREMENTS, CodeProgram, retime
from inference_platform.devices import DeviceManager
from inference_platform.motion import ArmMotion
from inference_platform.runtime import InferenceRuntime
from test_inference import SimReader
from test_robot_harness import completed, decision, evaluation


def wait_for(predicate, seconds: float = 6) -> None:
    end = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= end:
            pytest.fail("Code trajectory runtime did not reach expected state")
        time.sleep(0.02)


@pytest.fixture
def payload():
    targets = [0.02, 0.019, 0.019, 0.019, 0.019, 0.025, 0.025]
    q = 0.0
    segments = []
    for phase, target in zip(PHASES, targets, strict=True):
        if phase != "release":
            q += 0.003
        segments.append({"phase": phase, "frames": [0, 1], "points": [[q, *([0.0] * 6), target]]})
    return {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": [*([0.0] * 7), 0.02],
        "source": {"layout": "synthetic"},
        "segments": segments,
    }


def test_plan_rejects_bounds_and_motion_during_release(tmp_path, payload):
    path = tmp_path / "body.json"
    payload["segments"][5]["points"][0][0] += 0.01
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="原地"):
        CodeProgram.load(path)
    payload["segments"][5]["points"][0][0] = 4.0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="关节硬限位"):
        CodeProgram.load(path)


def test_plan_rejects_changing_the_grip_while_carrying(tmp_path, payload):
    path = tmp_path / "body.json"
    payload["segments"][3]["points"][0][-1] = 0.022
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="保持夹爪"):
        CodeProgram.load(path)


def test_retime_rejects_pose_mismatch_and_respects_rate_limits(tmp_path, payload):
    path = tmp_path / "body.json"
    path.write_text(json.dumps(payload))
    program = CodeProgram.load(path)
    with pytest.raises(ValueError, match="阶段起点"):
        retime(program.segments[0], program.start, program.start + 0.1, JOINT_LIMITS, lambda: None)
    anchor, measured = program.segments[4].points[-1], program.segments[4].points[-1].copy()
    measured[-1] = 0.024  # Object contact can leave jaws wider than the commanded bite.
    points, durations = retime(program.segments[5], anchor, measured, JOINT_LIMITS, lambda: None)
    assert points[0, 0, -1] == anchor[-1]
    assert durations[0] == pytest.approx(0.6)


def test_owner_does_not_send_next_code_target_after_tracking_error():
    def unexpected_send(*args):
        pytest.fail("Tracking failure must stop before sending a new target")

    motion = SimpleNamespace(
        read=lambda: {"point": [0.1, *([0.0] * 7)]}, last_target=np.zeros(8), send=unexpected_send
    )
    with pytest.raises(ValueError, match="实测关节偏离"):
        ArmMotion.send_code(motion, [0.0] * 8, lambda: None)


@pytest.mark.parametrize("task_id", ["body", "ball"])
def test_full_code_harness_executes_without_loading_a_policy_and_gates_release(
    tmp_path, payload, monkeypatch, task_id
):
    payload["task_id"] = task_id
    file = tmp_path / f"{task_id}.json"
    file.write_text(json.dumps(payload))
    monkeypatch.setattr(harness_api, "BODY_PROGRAM", tmp_path / "body.json")
    inventory = {
        name: {"id": name, "kind": kind}
        for name, kind in (("can1", "arm"), ("headcam", "camera"), ("rightcam", "camera"))
    }
    readers = {}

    class CodeSimReader(SimReader):
        def control(self, operation, value, check):
            return super().control("send" if operation == "code_send" else operation, value, check)

    def factory(info, robot):
        readers[info["id"]] = CodeSimReader(info, robot)
        return readers[info["id"]]

    def unexpected_model(*args):
        pytest.fail("Code Policy must not load a model")

    manager = DeviceManager(
        scanner=lambda: (inventory, {}),
        factory=factory,
        present=lambda _: True,
        lease_path=tmp_path / "lease",
    )
    runtime = InferenceRuntime(manager, policy_factory=unexpected_model)
    runtime.harness_output_root = tmp_path / "runs"
    runtime.diagnostics_root = tmp_path / "diagnostics"
    try:
        manager.scan({"robot": "nero", "arms": "single", "space": "joint"})
        wait_for(lambda: not manager.scanning)
        for identity, role in (("can1", "right_follower"), ("headcam", "head"), ("rightcam", "right")):
            manager.open(identity, manager.revision)
            wait_for(lambda identity=identity: manager.workers[identity].snapshot()["phase"] == "ready")
            manager.assign(identity, role, manager.revision)
        manager.confirm(manager.revision, True)
        client = create_platform_app(runtime=runtime, devices=manager, candidates=[]).test_client()
        headers = {"X-Platform-Request": "1"}
        start = {
            "executor": "code",
            "task_id": task_id,
            "revision": runtime.revision,
            "duration": 45,
            "program_sha256": CodeProgram.load(file).digest,
        }
        response = client.post("/api/harness/start", json=start, headers=headers)
        assert response.status_code == 200, response.json
        session = runtime.harness
        assert session.program.task_id == task_id

        def next_observation(previous=None):
            wait_for(lambda: bool(session.pending) and session.pending["observation_id"] != previous)
            return session.pending["observation_id"]

        def reply(action: str, facts: dict) -> str:
            value = decision(session, action, facts)
            time.sleep(0.08)
            response = client.post("/api/harness/decision", json=value, headers=headers)
            assert response.status_code == 200, response.json
            return value["observation_id"]

        next_observation()
        assert "send" not in readers["can1"].commands
        for stage in PHASES:
            assert session.pending["next_stage"]["phase"] == stage
            if stage == "release":
                before = runtime.chunks
                next_observation(reply("run_code", evaluation(in_target=False)))
                assert runtime.chunks == before
            next_observation(reply("run_code", evaluation(**REQUIREMENTS[stage])))
        assert runtime.chunks == len(PHASES)
        assert runtime.model_state == "empty" and runtime.policy is None and runtime.contract is None
        next_observation(reply("finish", completed()))
        reply("finish", completed())
        wait_for(lambda: not runtime.thread.is_alive())
        assert session.outcome == "success", runtime.status()
        assert readers["can1"].commands[-1] == "hold"
    finally:
        runtime.close()
        manager.close()


def test_registered_paths_bind_exact_task_and_digest(tmp_path, payload, monkeypatch):
    from flask import Flask

    folder = tmp_path / "code_policy"
    folder.mkdir()
    monkeypatch.setattr(harness_api, "BODY_PROGRAM", folder / "body.json")
    calls = []
    engine = SimpleNamespace(start=lambda *args, program: calls.append((args, program)), status=lambda: {})
    app = Flask(__name__)
    harness_api.register_harness_routes(app, engine)
    client = app.test_client()

    def submit(task, digest, **extra):
        return client.post(
            "/api/harness/start",
            json={"executor": "code", "task_id": task, "revision": 1, "program_sha256": digest, **extra},
        )

    for task in ("body", "ball", "flat", "fork", "bullet"):
        path = folder / f"{task}.json"
        path.write_text(json.dumps(dict(payload, task_id=task)))
        digest = CodeProgram.load(path).digest
        assert submit(task, digest).status_code == 200
        args, loaded = calls.pop()
        assert loaded.task_id == task and loaded.path == path and loaded.digest == digest
        assert args[1]["task"] == (
            harness_api.BODY_TASK if task == "body" else harness_api.catalog()["tasks"][task]
        )
        assert submit(task, "0" * 64).status_code == 409
    for bad in ("lid", "../body", "unknown", "/tmp/ball", "ball.json", None, ["ball"]):
        assert submit(bad, digest).status_code == 409
    ball = folder / "ball.json"
    good = CodeProgram.load(ball).digest
    assert submit("ball", good, path=str(ball)).status_code == 409
    external = tmp_path / "elsewhere.json"
    ball.rename(external)
    ball.symlink_to(external)
    assert submit("ball", good).status_code == 409
    ball.unlink()
    ball.write_text(json.dumps(payload))
    response = submit("ball", CodeProgram.load(ball).digest)
    assert response.status_code == 409 and "task_id" in response.json["error"]
    ball.write_text(json.dumps(dict(payload, task_id="lid")))
    with pytest.raises(ValueError):
        CodeProgram.load(ball)
    assert not calls
