"""Drive the automatic pick-and-place loop against a stand-in for the arm and the service."""

from __future__ import annotations

import json
import math
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, PHASES, REQUIREMENTS, CodeProgram

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

import auto_pick_place  # noqa: E402
import drive_harness  # noqa: E402
from adapt_code_policy import TOOL_CENTER, flange_pose, solve_near  # noqa: E402
from auto_pick_place import PickPlace, handle_offset, sideways_error  # noqa: E402
from drive_harness import next_phase  # noqa: E402
from gun_pose import GUN_POSES, gun_frame, load_gun_poses  # noqa: E402
from plan_pick_place import RADIUS, TABLE_Z, grasp_frame, plan, survey_program  # noqa: E402

REFERENCE = BODY_PROGRAM.parent / "body.ep81.json"
CALIBRATION = HARNESS / "calibration"
PX_PER_M = 135 / 0.040  # the handle's width in a wrist frame taken above it
FINGER_CENTRE = 340.0
pytestmark = pytest.mark.skipif(
    not REFERENCE.exists() or not GUN_POSES.exists(), reason="the EP81 program or the measured gun poses are missing"
)


class FakeArm:
    """Stops short of every commanded joint move, as the real arm does.

    A handle lies at a fixed place on the table. The jaws can only close on it when it is between
    them at the grasp height, and then they stop at its width.
    """

    def __init__(self, reference: CodeProgram, gun, offset_mm: float, deadband_deg: float = 0.2, lag: float = 0.0) -> None:
        self.joints = reference.start[:7].copy()
        self.jaw = float(reference.start[7])
        self.deadband = math.radians(deadband_deg)
        self.lag = lag  # the share of a move that is lost, on top of the deadband
        position, rotation = grasp_frame(gun)
        z7 = rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
        self.handle = (position + rotation @ TOOL_CENTER)[:2] + offset_mm / 1000.0 * z7
        self.moves: list[str] = []
        self.after: dict[str, list[np.ndarray]] = {}

    def tool(self) -> tuple[np.ndarray, np.ndarray]:
        position, rotation = flange_pose(self.joints)
        return position + rotation @ TOOL_CENTER, rotation

    def offset_mm(self) -> float:
        """Handle centre against the tool centre along the tool's z axis; negative is the right finger."""
        tool, rotation = self.tool()
        z7 = rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
        return float((self.handle - tool[:2]) @ z7) * 1000.0

    def holding(self) -> bool:
        tool, _ = self.tool()
        return abs(self.offset_mm()) < 15.0 and tool[2] < TABLE_Z + RADIUS + 0.008

    def execute(self, phase: str, rows: np.ndarray) -> None:
        self.moves.append(phase)
        for index in range(7):
            delta = rows[-1, index] - self.joints[index]
            self.joints[index] += delta - math.copysign(min(abs(delta), self.deadband + self.lag * abs(delta)), delta)
        jaw = float(rows[-1, 7])
        if phase == "grasp" and self.holding():
            jaw = max(jaw, 0.0404)
        self.jaw = jaw
        self.after.setdefault(phase, []).append(np.r_[self.joints, self.jaw])

    def wrist_frame(self) -> np.ndarray:
        image = np.full((480, 640), 205, np.uint8)
        image[341:, 150:218] = 30  # left finger
        image[341:, 463:521] = 30  # right finger
        centre = FINGER_CENTRE - self.offset_mm() / 1000.0 * PX_PER_M
        left, right = int(round(centre - 67.5)), int(round(centre + 67.5))
        image[300:, max(left, 0) : min(right, 640)] = 20  # the handle
        # Sensor noise, so that the row threshold falls between the dark parts and the table.
        noise = np.random.default_rng(0).integers(-6, 7, image.shape)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


class Fake:
    def __init__(self, arm: FakeArm) -> None:
        self.arm = arm
        self.run_id: str | None = None
        self.closed = True
        self.chunks = 0
        self.observation = 0
        self.confirmations = 0
        self.outcome: str | None = None
        self.decisions: list[dict] = []
        self.abort_at: str | None = None  # a phase whose in-position check fails, as on the real arm

    def publish(self) -> dict:
        self.observation += 1
        observation_id = f"obs-{self.observation}"
        return {
            "observation_id": observation_id,
            "run_id": self.run_id,
            "state": [*self.arm.joints.tolist(), self.arm.jaw],
            "next_stage": {"phase": next_phase(self.chunks)},
            "frames": {"observation.images.right": f"/api/harness/frame?observation_id={observation_id}&camera=observation.images.right"},
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _send(self, payload, status: int = 200, content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        fake: Fake = self.server.fake  # type: ignore[attr-defined]
        url = urlparse(self.path)
        if url.path == "/api/harness":
            pending = None if fake.closed else fake.publish()
            self._send({
                "inference": {"revision": "revision-1"},
                "harness": None if fake.run_id is None else {
                    "run_id": fake.run_id, "phase": "finished" if fake.closed else "awaiting_decision",
                    "closed": fake.closed, "outcome": fake.outcome, "policy_chunks": fake.chunks,
                    "steps": fake.chunks, "pending": pending,
                },
            })
        elif url.path == "/api/devices":
            self._send({
                "revision": "devices-1",
                "devices": [
                    {"id": "can1", "kind": "arm", "role": "right_follower", "sample": {
                        "joint_radians": fake.arm.joints.tolist(), "gripper_m": fake.arm.jaw}},
                    {"id": "cam-head", "kind": "camera", "role": "head"},
                    {"id": "cam-right", "kind": "camera", "role": "right"},
                    {"id": "cam-left", "kind": "camera", "role": "left"},
                ],
            })
        elif url.path == "/api/harness/frame":
            self._send(cv2.imencode(".jpg", fake.arm.wrist_frame())[1].tobytes(), content_type="image/jpeg")
        else:
            self._send({}, 404)

    def do_POST(self) -> None:
        fake: Fake = self.server.fake  # type: ignore[attr-defined]
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/harness/start":
            program = CodeProgram.load(drive_harness.PROGRAM)
            start = np.array(program.start, dtype=float)
            if np.max(np.abs(fake.arm.joints - start[:7])) > math.radians(2) or abs(fake.arm.jaw - start[7]) > 0.005:
                self._send({"error": "右臂未在此 Code Policy 的示教起点"}, 409)
                return
            fake.run_id, fake.closed, fake.chunks, fake.confirmations, fake.outcome = "run-1", False, 0, 0, None
            self._send({"ok": True})
        elif self.path == "/api/harness/stop":
            fake.closed = True
            self._send({"ok": True})
        elif self.path == "/api/harness/decision":
            program = CodeProgram.load(drive_harness.PROGRAM)
            fake.decisions.append(body)
            evaluation, action = body["evaluation"], body["action"]
            phase = next_phase(fake.chunks)
            if action == "run_code":
                required = REQUIREMENTS[phase] if phase else {}
                admitted = (
                    evaluation["confidence"] >= 0.85
                    and evaluation["failure"] == "none"
                    and all(evaluation[key] == expected for key, expected in required.items())
                )
                if admitted:
                    segment = program.segments[fake.chunks]
                    fake.arm.execute(segment.phase, np.array(segment.points, dtype=float))
                    if segment.phase == fake.abort_at:
                        fake.closed, fake.abort_at = True, None
                    else:
                        fake.chunks += 1
            elif action == "finish" and fake.chunks == len(program.segments):
                fake.confirmations += 1
                if fake.confirmations >= 2:
                    fake.closed, fake.outcome = True, "success"
            self._send({"accepted": True})
        else:
            self._send({}, 404)


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """A factory for a service and an arm whose handle is a given distance from the planned grasp point."""
    monkeypatch.setattr(drive_harness, "PROGRAM", tmp_path / "body.json")
    monkeypatch.setattr(drive_harness, "BACKUP", tmp_path / "body.ep81.json")
    shutil.copy2(REFERENCE, tmp_path / "body.json")
    reference = CodeProgram.load(REFERENCE)
    gun = gun_frame(load_gun_poses()["live"])
    servers = []

    def start(offset_mm: float, **arm):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.fake = Fake(FakeArm(reference, gun, offset_mm, **arm))  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return drive_harness.Client(f"http://127.0.0.1:{server.server_port}"), server.fake  # type: ignore[attr-defined]

    try:
        yield start, gun
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def driver(client, tmp_path) -> PickPlace:
    return PickPlace(client, tmp_path / "work", settle=0.0)


def test_handle_offset_on_the_stored_survey_frames() -> None:
    for name, expected in (("wrist_survey_20261208.jpg", -3.9), ("wrist_survey_20261209.jpg", 5.0)):
        frame = CALIBRATION / name
        if not frame.exists():
            continue
        offset, detail = handle_offset(cv2.imread(str(frame)), 0.0636)
        assert offset == pytest.approx(expected, abs=0.5)
        assert detail["handle_width_px"] == pytest.approx(135.0, abs=6.0)


def test_sideways_error_is_measured_from_the_commanded_tool() -> None:
    joints = CodeProgram.load(REFERENCE).start[:7]
    position, rotation = flange_pose(joints)
    z7 = rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
    moved, _, _ = solve_near(
        joints, position + 0.003 * np.r_[z7, 0.0], rotation, np.array([[-3.14, 3.14]] * 7), start=joints
    )
    assert sideways_error(moved, joints) == pytest.approx(3.0, abs=0.1)


def test_pick_centres_the_handle_closes_and_carries(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    session = driver(client, tmp_path).pick(gun)
    assert session["stage"] == "closed"
    assert fake.arm.jaw == pytest.approx(0.0404)
    assert abs(fake.arm.offset_mm()) <= 1.5  # the jaws closed on the centred handle
    assert fake.arm.moves.count("approach") <= 5  # survey, at most three sideways moves, descent, one correction
    assert fake.arm.moves[-1] == "grasp"
    assert fake.decisions[-1]["action"] == "run_code"

    session = driver(client, tmp_path).carry()
    assert session["stage"] == "carried"
    assert fake.arm.moves[-5:] == ["lift", "transfer", "place", "release", "retract"]
    assert fake.arm.jaw == pytest.approx(0.060)

    session = driver(client, tmp_path).finish("the gun is in the tray")
    assert session["stage"] == "finished" and session["outcome"] == "success"


def test_pick_needs_few_moves_when_the_handle_is_centred(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(0.0)
    session = driver(client, tmp_path).pick(gun)
    assert session["stage"] == "closed"
    assert fake.arm.moves.count("approach") <= 3


def test_pick_resumes_from_the_survey_height(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    gun_demo = gun_frame(load_gun_poses()["ep81"])
    planned, _ = plan(auto.reference, gun_demo, gun, start=auto.reference.start[:7], limits=auto.limits)
    auto.run(survey_program(planned), ("approach",), "survey")
    session = auto.pick(gun, resume=True)
    assert session["stage"] == "closed"
    assert fake.arm.moves.count("approach") <= 5
    assert abs(fake.arm.offset_mm()) <= 1.5


def test_pick_refuses_to_resume_away_from_the_gun(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    with pytest.raises(RuntimeError, match="above the gun"):
        driver(client, tmp_path).pick(gun, resume=True)
    assert fake.decisions == []


def test_pick_stops_when_the_handle_is_out_of_reach(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-22.0)
    with pytest.raises((RuntimeError, ValueError)):
        driver(client, tmp_path).pick(gun)
    assert "grasp" not in fake.arm.moves


def test_pick_stops_when_the_arm_is_not_at_the_start(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    fake.arm.joints[0] += 0.2
    with pytest.raises(RuntimeError, match="task start"):
        driver(client, tmp_path).pick(gun)
    assert fake.decisions == []


def test_carry_continues_from_the_measured_state_when_the_run_ended(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    driver(client, tmp_path).pick(gun)
    fake.closed = True  # the decision window expired while the jaws were being confirmed
    session = driver(client, tmp_path).carry()
    assert session["stage"] == "carried"
    assert fake.arm.moves[-5:] == ["lift", "transfer", "place", "release", "retract"]


def test_carry_resumes_after_the_phase_an_aborted_run_ended_with(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    session = driver(client, tmp_path).pick(gun)
    planned = {row["phase"]: np.array(row["points"], dtype=float) for row in session["document"]["segments"]}
    for phase in ("lift", "transfer"):
        fake.arm.execute(phase, planned[phase])
    fake.closed = True  # the harness aborted the run at the transfer's in-position check

    session = driver(client, tmp_path).carry()
    assert session["stage"] == "carried"
    program = json.loads((tmp_path / "body.json").read_text())
    assert program["source"]["resume_at"] == "place"
    assert fake.arm.moves[-3:] == ["place", "release", "retract"]
    assert fake.arm.jaw == pytest.approx(0.060)


def test_carry_releases_from_where_an_aborted_place_left_the_arm(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    session = driver(client, tmp_path).pick(gun)
    planned = {row["phase"]: np.array(row["points"], dtype=float) for row in session["document"]["segments"]}
    for phase in ("lift", "transfer", "place"):
        fake.arm.execute(phase, planned[phase])
    fake.arm.joints[3] += math.radians(0.9)  # the arm stopped short of the place pose
    fake.closed = True  # the harness aborted the run at the place's in-position check
    before = fake.arm.joints.copy()

    session = driver(client, tmp_path).carry()
    assert session["stage"] == "carried"
    program = json.loads((tmp_path / "body.json").read_text())
    assert program["source"]["resume_at"] == "release"
    release = np.array(next(row for row in program["segments"] if row["phase"] == "release")["points"])
    assert np.allclose(release[0, :7], before)  # the jaws open where the arm is, not where it was asked to be
    assert fake.arm.jaw == pytest.approx(0.060)
    # The retract moves as the planned retract would have from the planned place pose.
    retract = np.array(next(row for row in program["segments"] if row["phase"] == "retract")["points"])
    moved = flange_pose(retract[-1, :7])[0] - flange_pose(before)[0]
    expected = flange_pose(planned["retract"][-1, :7])[0] - flange_pose(planned["place"][-1, :7])[0]
    assert np.allclose(moved, expected, atol=2e-4)
    # The stand-in arm stops short of every joint move, so it ends a few millimetres off the program.
    assert np.allclose(flange_pose(fake.arm.joints)[0] - flange_pose(before)[0], expected, atol=5e-3)


def test_carry_refuses_to_continue_from_an_unknown_pose(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    driver(client, tmp_path).pick(gun)
    fake.arm.joints[0] += math.radians(3.0)
    fake.closed = True
    with pytest.raises(RuntimeError, match="end of any planned phase"):
        driver(client, tmp_path).carry()


def test_press_pushes_the_handle_down_from_where_it_was_released(serve, tmp_path, monkeypatch) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    session = auto.carry()
    before = fake.arm.joints.copy()
    monkeypatch.setattr(auto_pick_place, "phase_end_state", lambda run_id, phase: fake.arm.after[phase][-1])
    released = fake.arm.after["place"][-1]

    session = auto.press(8.0)
    assert session["stage"] == "carried"
    assert 4.0 <= session["pressed_mm"] <= 8.0  # what the arm actually pushed; the stand-in stops short
    # The push was followed by a run of its own that lets go and goes back up.
    program = json.loads((tmp_path / "body.json").read_text())
    assert program["source"]["resume_at"] == "release"
    pushed = fake.arm.after["place"][-1]  # where the push ended and the jaws opened
    assert flange_pose(pushed[:7])[0][2] == pytest.approx(flange_pose(released[:7])[0][2] - 0.008, abs=4e-3)
    assert fake.arm.moves[-7:] == list(PHASES)
    assert fake.arm.jaw == pytest.approx(0.060)
    # The arm makes the planned retract from where the push ended, so it is above the pushed pose
    # but not as high as it was before the press.
    assert flange_pose(pushed[:7])[0][2] < flange_pose(fake.arm.joints)[0][2] < flange_pose(before)[0][2]


def test_press_repeats_the_way_down_until_the_tool_is_at_the_release_pose(serve, tmp_path, monkeypatch) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    session = auto.carry()
    fake.arm.lag = 0.15  # from here on the arm also loses a share of every move
    monkeypatch.setattr(auto_pick_place, "phase_end_state", lambda run_id, phase: fake.arm.after[phase][-1])
    released = fake.arm.after["place"][-1]
    approaches = fake.arm.moves.count("approach")

    session = auto.press(8.0)
    assert session["stage"] == "carried"
    assert fake.arm.moves.count("approach") - approaches >= 2  # the first way down stopped short
    # The last approach is the hold of the release run; the one before it came down to the handle.
    assert np.max(np.abs(fake.arm.after["approach"][-2][:7] - released[:7])) <= math.radians(0.5)


def test_press_does_not_close_when_the_tool_cannot_get_back(serve, tmp_path, monkeypatch) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    session = auto.carry()
    # From here on the arm stops short of every move by more than the press tolerates.
    fake.arm.deadband, fake.arm.lag = math.radians(0.6), 0.5
    monkeypatch.setattr(auto_pick_place, "phase_end_state", lambda run_id, phase: fake.arm.after[phase][-1])
    grasps = fake.arm.moves.count("grasp")
    with pytest.raises(RuntimeError, match="where the handle was released"):
        auto.press(8.0)
    assert fake.arm.moves.count("grasp") == grasps
    assert fake.arm.jaw == pytest.approx(0.060)  # the jaws stay at the opening they were released at


def test_press_lets_go_where_the_arm_is_when_the_push_stops_short(serve, tmp_path, monkeypatch) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    session = auto.carry()
    monkeypatch.setattr(auto_pick_place, "phase_end_state", lambda run_id, phase: fake.arm.after[phase][-1])
    fake.abort_at = "place"  # the gun reached the bottom of its slot before the push ended

    session = auto.press(8.0)
    assert session["stage"] == "carried"
    assert 4.0 <= session["pressed_mm"] <= 8.0  # what the arm actually pushed; the stand-in stops short
    assert "the push moved the handle" in session["note"]
    assert fake.arm.moves[-7:] == list(PHASES)  # a fresh run that holds, lets go and goes back up
    assert fake.arm.jaw == pytest.approx(0.060)
    pressed = fake.arm.after["place"][-1]  # where the release run held the arm: at the bottom of the push
    assert flange_pose(fake.arm.joints)[0][2] > flange_pose(pressed[:7])[0][2]  # and it went back up from there


def test_go_start_moves_to_the_reference_start_and_stops_the_run(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    fake.arm.joints[0] += 0.2
    step = driver(client, tmp_path).go_start()
    reference = CodeProgram.load(REFERENCE)
    assert np.max(np.abs(fake.arm.joints - reference.start[:7])) <= math.radians(0.3)
    assert fake.arm.jaw == pytest.approx(reference.start[7])
    assert fake.closed
    assert fake.arm.moves == ["approach"]  # the move only; the holds stay unexecuted


def test_finish_holds_the_pose_when_the_run_ended(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    driver(client, tmp_path).pick(gun)
    driver(client, tmp_path).carry()
    fake.closed = True
    session = driver(client, tmp_path).finish("the gun is in the tray")
    assert session["outcome"] == "success"
    # the hold run opened the jaws once, in place, and the arm did not move
    assert fake.arm.moves[-7:] == ["approach", "grasp", "lift", "transfer", "place", "release", "retract"]
    assert fake.arm.jaw == pytest.approx(0.066)  # 6 mm wider than the 60 mm the carry left
