"""Check the harness driver's decisions and its retry against a fake service."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from inference_platform.code_policy import PHASES as RUNTIME_PHASES
from inference_platform.code_policy import REQUIREMENTS
from inference_platform.robot_harness import STAGES

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from drive_harness import (  # noqa: E402
    FACTS,
    PHASES,
    STAGE_OF,
    Client,
    StageError,
    decision_body,
    evaluation_for,
    finish_evaluation,
    next_phase,
    start_body,
)


class Fake:
    """A service that discards the first decision of a phase, as the runtime does on a changed scene."""

    def __init__(self) -> None:
        self.events=[dict(event='start',run_id='run-1',program={'sha256':'digest'})]
        self.chunks = 0
        self.observation = 0
        self.decisions: list[dict] = []
        self.closed = False
        self.finish_confirmations = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        fake: Fake = self.server.fake  # type: ignore[attr-defined]
        if self.path != "/api/harness":
            self._send({}, 404)
            return
        self._send(
            {
                "inference": {"revision": "revision-1"},
                "harness": {
                    "run_id": "run-1", "program": {"sha256":"digest"},
                    "phase": "finished" if fake.closed else "awaiting_decision",
                    "closed": fake.closed,
                    "outcome": "success" if fake.closed else None,
                    "policy_chunks": fake.chunks,
                    "steps": fake.chunks,
                    "pending": None
                    if fake.closed
                    else {
                        "run_id":"run-1", "observation_id": f"obs-{fake.observation}",
                        "next_stage": {"phase": next_phase(fake.chunks)},
                        "state": [0.0] * 7 + [0.04],
                        "frames": {},
                    },
                },
            }
        )

    def do_POST(self) -> None:
        fake: Fake = self.server.fake  # type: ignore[attr-defined]
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/harness/decision":
            fake.decisions.append(body)
            fake.observation += 1  # every decision is answered with a fresh observation
            if body["action"] == "finish":
                fake.finish_confirmations += 1
                if fake.finish_confirmations >= 2:
                    fake.closed = True
            elif body["action"] == "run_code" and len(fake.decisions) > 1:
                phase=next_phase(fake.chunks)
                fake.chunks += 1
                for event in ('code_stage_start','code_stage_verified_position','observation'):
                    fake.events.append(dict(event=event,phase=phase,run_id='run-1'))
            elif body['action']=='run_code':
                fake.events.append(dict(event='decision_discarded',run_id='run-1',reason='scene_changed',observation_id=body['observation_id']))
            self._send({"accepted": True})
        elif self.path == "/api/harness/start":
            self._send({"ok": True})
        else:
            self._send({}, 404)


@pytest.fixture
def service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.fake = Fake()  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client=Client(f"http://127.0.0.1:{server.server_port}")
        client.events_for=lambda run_id:list(server.fake.events)
        yield client, server.fake  # type: ignore[attr-defined]
    finally:
        server.shutdown()
        server.server_close()


def test_next_phase_follows_the_program_order() -> None:
    assert PHASES == tuple(RUNTIME_PHASES)
    assert [next_phase(index) for index in range(len(PHASES))] == list(PHASES)
    assert next_phase(len(PHASES)) is None


def test_evaluation_meets_what_the_runtime_requires() -> None:
    for phase in PHASES:
        evaluation = evaluation_for(phase, "because")
        assert set(FACTS) <= set(evaluation)
        for key, expected in REQUIREMENTS[phase].items():
            assert evaluation[key] is expected, (phase, key)
        assert evaluation["stage"] in STAGES
        assert evaluation["stage"] == STAGE_OF[phase]
        assert evaluation["failure"] == "none" and evaluation["confidence"] >= 0.85
    completion = finish_evaluation("done")
    assert completion["stage"] == "complete" and completion["stage"] in STAGES
    assert not completion["object_held"] and all(completion[key] for key in FACTS if key != "object_held")


def test_decision_and_start_bodies() -> None:
    evaluation = evaluation_for("lift", "held")
    assert decision_body("run", "obs", "run_code", evaluation) == {
        "run_id": "run", "observation_id": "obs", "action": "run_code", "chunks": 1, "evaluation": evaluation,
    }
    body = start_body("rev", "digest", timeout=120.0, duration=600.0)
    assert body["revision"] == "rev" and body["program_sha256"] == "digest" and body["executor"] == "code"
    assert body["options"] == {"mode": "agent", "chunks_per_step": 1, "decision_timeout_s": 120.0}


def test_run_phase_retries_when_the_runtime_discards_the_decision(service) -> None:
    client, fake = service
    assert client.run_phase("approach", "the gun is in view", settle=0.3) is True
    assert len(fake.decisions) == 2
    assert fake.chunks == 1
    assert [decision["observation_id"] for decision in fake.decisions] == ["obs-0", "obs-1"]
    assert fake.decisions[0]["evaluation"] == evaluation_for("approach", "the gun is in view")
    assert fake.decisions[0]["action"] == "run_code"


def test_run_phase_refuses_a_phase_the_harness_does_not_expect(service) -> None:
    client, fake = service
    fake.chunks = 2
    assert client.run_phase("approach", "stale", settle=0.3) is False
    assert fake.decisions == []


def test_owned_run_waits_for_the_first_complete_log_record(service, monkeypatch) -> None:
    client, fake = service
    reads = 0

    def startup_events(run_id):
        nonlocal reads
        assert run_id == "run-1"
        reads += 1
        if reads <= 2:
            assert not fake.decisions
            if reads == 1:
                raise StageError("read", "unknown_event_history")
            return []
        return list(fake.events)

    monkeypatch.setattr(client, "events_for", startup_events)
    client.execute_until("approach", "run-1", "digest")
    assert fake.chunks == 1
    assert [d["observation_id"] for d in fake.decisions] == ["obs-0", "obs-1"]


def test_lost_log_after_submission_does_not_resubmit(service, monkeypatch) -> None:
    client, fake = service

    def events(run_id):
        if fake.decisions:
            raise StageError("read", "unknown_event_history")
        return list(fake.events)

    monkeypatch.setattr(client, "events_for", events)
    with pytest.raises(StageError, match="unknown_event_history"):
        client.execute_until("approach", "run-1", "digest")
    assert len(fake.decisions) == 1


def test_two_confirmations_close_the_run(service) -> None:
    client, fake = service
    fake.chunks = len(PHASES)
    first = client.confirm("the gun is in the tray")
    assert first is not None and not first["closed"]
    second = client.confirm("still in the tray")
    assert second is not None and second["closed"] and second["outcome"] == "success"
    assert [decision["action"] for decision in fake.decisions] == ["finish", "finish"]
    assert fake.decisions[0]["evaluation"] == finish_evaluation("the gun is in the tray")


def test_observe_refreshes_the_observation_without_running_a_phase(service) -> None:
    client, fake = service
    fake.chunks = 2
    state = client.observe("still measuring")
    assert state is not None and not state["closed"]
    assert fake.chunks == 2
    assert state["pending"]["observation_id"] == "obs-1"
    assert [decision["action"] for decision in fake.decisions] == ["observe"]
    # The evaluation repeats what was reported for the phase the harness has reached.
    assert fake.decisions[0]["evaluation"] == evaluation_for("grasp", "still measuring")


def test_observe_reports_a_run_that_no_longer_awaits_a_decision(service) -> None:
    client, fake = service
    fake.closed = True
    assert client.observe("too late") is None
    assert fake.decisions == []


@pytest.mark.parametrize("part_id", ["body", "ball", "flat", "fork", "bullet"])
def test_verified_requires_six_real_facts_and_rechecks_ticket(service, tmp_path, monkeypatch, part_id):
    import numpy as np
    import drive_harness
    from head_camera import load
    from inference_platform.code_policy import JOINT_LIMITS
    from live_registration import TrayOffset
    from stage_program import check, hold_program
    from tray_scene import RegistrationBundle, TrayScene

    client, fake = service
    reg = RegistrationBundle("accepted", 0., 0., 0., TrayOffset((0., 0.), 0., 0., 0.), load(), "survey", "a"*64)
    scene = TrayScene(reg, -.003, (((-.5, -.5, .01), (-.49, -.3, .034)),) * 4)
    start = np.r_[np.zeros(7), .04]
    document, _ = hold_program(start, hold_jaw=.04, release_jaw=.06)
    document["task_id"] = part_id
    if part_id != "body":
        document["source"]["scene_sha256"] = scene.fingerprint
    program = check(document, path=tmp_path / "hold.json")
    fake.events[0]["program"]["sha256"] = program.digest
    original = client.harness

    def harness():
        state = original()
        state["program"]["sha256"] = program.digest
        if part_id != "body":
            state["program"]["task_id"] = part_id
        return state

    monkeypatch.setattr(client, "harness", harness)
    monkeypatch.setattr(drive_harness, "evaluation_for", lambda *args: pytest.fail("template used"))
    facts = dict(object_supported=True, object_held=False, in_target=False, pose_acceptable=True,
                 gripper_clear=False, gripper_released=False)
    cert = scene.certify(program, "approach", start, JOINT_LIMITS, run_id="run-1", observation_id="obs-0", part_id=part_id)

    def send(values, **overrides):
        options = dict(observation_id="obs-0", scene=scene, certificate=cert, part_id=part_id)
        return client.execute_verified("approach", "run-1", program.digest, facts=values,
                                       **{**options, **overrides})

    for bad in (None, {}, dict(facts, object_held="UNKNOWN"), dict(facts, gripper_clear=0),
                dict(facts, in_target=True), dict(facts, extra=True)):
        with pytest.raises(StageError, match="facts"):
            send(bad)
    for changed in (dict(certificate=None), dict(scene=scene.bump_revision()), dict(observation_id="old")):
        with pytest.raises(StageError):
            send(facts, **changed)
    with pytest.raises(StageError, match="unsupported part"):
        send(facts, part_id="lid")
    with pytest.raises(StageError, match="task_id"):
        send(facts, part_id="body" if part_id=="ball" else "ball")
    assert not fake.decisions
    with pytest.raises(StageError, match="scene_changed"):
        send(facts)
    assert len(fake.decisions) == 1 and fake.chunks == 0
    assert {key: fake.decisions[0]["evaluation"][key] for key in FACTS} == facts
    fresh = scene.certify(program, "approach", start, JOINT_LIMITS, run_id="run-1", observation_id="obs-1", part_id=part_id)
    send(facts, observation_id="obs-1", certificate=fresh)
    assert len(fake.decisions) == 2 and fake.chunks == 1
