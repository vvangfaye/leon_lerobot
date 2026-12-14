"""Drive the automatic pick-and-place loop against a stand-in for the arm and the service."""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path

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
        self.held = False
        self.bias = np.zeros(7)
        self.contact = None
        self.lag = lag  # the share of a move that is lost, on top of the deadband
        position, rotation = grasp_frame(gun)
        z7 = rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
        self.handle = (position + rotation @ TOOL_CENTER)[:2] + offset_mm / 1000.0 * z7
        place = np.array(reference.segments[4].points[-1], dtype=float)  # the place phase's last point
        position, rotation = flange_pose(place[:7])
        self.slot = position + rotation @ TOOL_CENTER  # where the handle lies once the gun is in the tray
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
        """The jaws can close on the handle: at the grasp height on the table, or where the gun lies in the tray."""
        tool, _ = self.tool()
        if abs(self.offset_mm()) < 15.0 and tool[2] < TABLE_Z + RADIUS + 0.008:
            return True
        return bool(np.linalg.norm(tool - self.slot) < 0.03)

    def execute(self, phase: str, rows: np.ndarray) -> None:
        self.moves.append(phase)
        for index in range(7):
            delta = rows[-1, index] - self.joints[index]
            gap=np.broadcast_to(self.deadband,(7,))[index] + self.lag * abs(delta)
            self.joints[index] += delta - math.copysign(min(abs(delta),gap),delta)
        self.joints += self.bias
        if phase=="place" and self.contact:
            self.joints+=np.radians({"foam":[0,-.58,.10,-.79,-.10,-.18,.59],
                "rail":[0,-1.003,.319,-1.114,.181,-.347,1.47],"side":[1.1,0,0,0,0,0,0]}[self.contact])
        jaw = float(rows[-1, 7])
        if phase=="grasp" and jaw<self.jaw-.003 and self.holding():
            self.held=True
        if jaw> .045:
            self.held=False
        if self.held:
            jaw=max(jaw,.0404)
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


class Fake(drive_harness.Client):
    """In-memory transport. Verification uses fresh servo ticks; events persist across runs."""

    def __init__(self, arm: FakeArm):
        self.arm=arm
        self.run_id=None
        self.closed=True
        self.chunks=0
        self.decisions=[]
        self.histories={}
        self.pending=None
        self.abort_at=None
        self.discard=False
        self.lose_receipt=False
        self.confirmations=0
        self.outcome=None
        self.visual_supported=True

    def event(self, kind, **fields):
        self.histories[self.run_id].append(dict(event=kind,run_id=self.run_id,**fields))

    def publish(self):
        obs=f"{self.run_id}-{len(self.histories[self.run_id])}"
        self.pending=dict(run_id=self.run_id,observation_id=obs,state=self.arm_state().tolist(),
                          feedback_timestamps={"can1":time.monotonic()},next_stage={"phase":next_phase(self.chunks)})
        self.event("observation",**{k:v for k,v in self.pending.items() if k!="run_id"})

    def harness(self):
        if self.run_id is None:
            return None
        return dict(run_id=self.run_id,program={"sha256":self.program.digest},policy_chunks=self.chunks,
                    phase="finished" if self.closed else "awaiting_decision",closed=self.closed,
                    pending=None if self.closed else self.pending,next_stage={"phase":next_phase(self.chunks)},
                    task_outcome=self.outcome)

    def start_owned(self,digest,**kwargs):
        self.program=CodeProgram.load(drive_harness.PROGRAM)
        assert self.program.digest==digest
        q=self.arm_state()
        if max(abs(q[:7]-self.program.start[:7]))>math.radians(2) or abs(q[7]-self.program.start[7])>.005:
            raise RuntimeError("start pose")
        self.run_id=f"run{len(self.histories)+1}"
        self.histories[self.run_id]=[]
        self.chunks=self.confirmations=0
        self.closed=False
        self.outcome=None
        self.event("start",program={"sha256":digest})
        self.publish()
        return self.run_id

    def events_for(self,run_id):
        events=list(self.histories[run_id])
        if self.closed and run_id==self.run_id and events[-1]["event"]!="finish":
            events.append(dict(event="finish",phase="done",run_id=run_id,reason="decision timeout"))
        return events

    def arm_state(self):
        return np.r_[self.arm.joints,self.arm.jaw]

    def save_frames(self,state,directory):
        directory.mkdir(exist_ok=True,parents=True)
        cv2.imwrite(str(directory/auto_pick_place.WRIST_FRAME),self.arm.wrist_frame())
        (directory/"observation.json").write_text(json.dumps(state["pending"]))

    def camera_frame(self,role,path):
        cv2.imwrite(str(path),self.arm.wrist_frame())
        return path

    def post(self,path,body):
        assert body["run_id"]==self.run_id and not self.closed
        if path=="/api/harness/stop":
            self.closed=True
            self.event("finish",phase="stopped",reason="stop")
            return {}
        assert path=="/api/harness/decision" and body["observation_id"]==self.pending["observation_id"]
        self.decisions.append(body)
        if self.discard:
            self.discard=False
            self.event("decision_discarded",observation_id=body["observation_id"],reason="scene_changed")
            self.publish()
            return {}
        if body["action"]=="finish":
            self.confirmations+=1
            if self.confirmations==2:
                self.closed=True
                self.outcome="success"
                self.event("finish",phase="done",reason="confirmed")
            else:
                self.publish()
            return {}
        phase=next_phase(self.chunks)
        assert all(body["evaluation"][k]==v for k,v in REQUIREMENTS[phase].items())
        rows=self.program.segments[self.chunks].points.copy()
        if phase=="release":
            rows[:,:7]=self.arm.joints
        self.event("code_stage_start",phase=phase)
        logical=self.program.source.get('logical_phase',phase) if phase=='approach' else phase
        self.arm.execute(logical,rows)
        samples=[(i,self.arm_state()) for i in range(4)]
        if phase==self.abort_at or not settled(samples,rows[-1],phase):
            self.abort_at=None
            self.closed=True
            self.event("finish",phase="error",reason="目标位置到位超时，已中止")
        else:
            self.event("code_stage_verified_position",phase=phase)
            self.chunks+=1
            self.publish()
        if self.lose_receipt:
            self.lose_receipt=False
            raise ConnectionError("lost acknowledgement")
        return {}


def settled(samples, goal, phase):
    stable=0
    last=None
    stamp=None
    for t,point in samples:
        if t==stamp:
            continue
        near=np.max(abs(point[:7]-goal[:7]))<=math.radians(.8)
        if phase in ("approach","release","retract"):
            near=near and abs(point[7]-goal[7])<=.002
        still=last is not None and max(abs(point[:7]-last[:7]))<=math.radians(.05)
        stable=stable+1 if near and still else 0
        if stable>=3:
            return True
        last,stamp=point,t
    return False


@pytest.fixture
def serve(tmp_path,monkeypatch):
    monkeypatch.setattr(drive_harness,"PROGRAM",tmp_path/"body.json")
    monkeypatch.setattr(drive_harness,"BACKUP",tmp_path/"body.ep81.json")
    shutil.copy2(REFERENCE,tmp_path/"body.json")
    reference=CodeProgram.load(REFERENCE)
    gun=gun_frame(load_gun_poses()["live"])
    def start(offset_mm,**kwargs):
        fake=Fake(FakeArm(reference,gun,offset_mm,**kwargs))
        return fake,fake
    return start,gun


def driver(client,tmp_path):
    return PickPlace(client,tmp_path/"work",settle=0.,geometry=auto_pick_place.Geometry(-.3),
                     device_limits=auto_pick_place.JOINT_LIMITS,
                     phase_facts=lambda o:{k:v for k,v in drive_harness.EVALUATION["approach"].items()},
                     visual=lambda o:auto_pick_place.VisualCue(o.observation_id,client.visual_supported,True))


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


def test_pick_centres_the_handle_closes_and_carries(serve, tmp_path, monkeypatch) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    session = driver(client, tmp_path).pick(gun)
    assert session["stage"] == "closed"
    assert fake.arm.jaw == pytest.approx(0.0404)
    assert abs(fake.arm.offset_mm()) <= 1.5  # the jaws closed on the centred handle
    assert fake.arm.moves.count("approach") <= 5  # survey, at most three sideways moves, descent, one correction
    assert fake.arm.moves[-1] == "grasp"
    assert fake.decisions[-1]["action"] == "run_code"

    auto = driver(client, tmp_path)
    execute = auto.execute
    executed = []

    def record_phase(phase, **kwargs):
        executed.append(phase)
        return execute(phase, **kwargs)

    monkeypatch.setattr(auto, "execute", record_phase)
    session = auto.carry()
    assert session["stage"] == "carried"
    assert fake.arm.moves[-5:] == ["lift", "transfer", "place", "release", "retract"]
    assert executed.count("place") == 1
    place_entries = [step for step in session["history"] if step["phase"] == "place"]
    assert len(place_entries) == 1
    assert place_entries[0]["run_id"] == session["original_place"]["run_id"]
    assert place_entries[0]["observation_id"] == session["original_place"]["observation_id"]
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


@pytest.mark.parametrize("phase",["transfer","place"])
def test_carry_aborted_phase_is_never_skipped(serve,tmp_path,phase):
    start,gun=serve
    client,fake=start(-6.)
    auto=driver(client,tmp_path)
    session=auto.pick(gun)
    fake.abort_at=phase
    with pytest.raises(drive_harness.StageError,match="stage_timeout"):
        auto.carry()
    old=len(fake.arm.moves)
    with pytest.raises(drive_harness.StageError,match="stage_timeout"):
        driver(client,tmp_path).carry()
    assert len(fake.arm.moves)==old and "release" not in fake.arm.moves
    assert auto.load()["placement_run_id"]==session["placement_run_id"]


def test_carry_refuses_to_continue_from_an_unknown_pose(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    driver(client, tmp_path).pick(gun)
    fake.arm.joints[0] += math.radians(3.0)
    fake.closed = True
    with pytest.raises(RuntimeError, match="disagrees with verified phase"):
        driver(client, tmp_path).carry()


def test_press_measures_at_place_not_after_retract(serve,tmp_path):
    start,gun=serve
    client,fake=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    carried=auto.carry()
    with pytest.raises(drive_harness.StageError,match="height, alignment or support"):
        auto.press(2.)
    session=auto.load()
    z=lambda key:auto_pick_place.tool_centre(session[key]["measured"])[2]
    assert session["pressed_mm"]==pytest.approx(1000*(z("before_push")-z("after_push")))
    assert session["pressed_mm"]!=pytest.approx(2.)
    assert session['stage']=='release_pending' and fake.arm.held
    assert 'after_retract' not in session and 'after_release' not in session
    assert session["placement_run_id"]==carried["placement_run_id"]


@pytest.mark.parametrize("deadband,lag",[(.2,.15),(.6,.5)])
def test_press_never_regrips_after_failed_approach(serve,tmp_path,deadband,lag):
    start,gun=serve
    client,fake=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    auto.carry()
    fake.arm.deadband,fake.arm.lag=math.radians(deadband),lag
    grasps=fake.arm.moves.count("grasp")
    with pytest.raises(drive_harness.StageError,match="stage_timeout"):
        auto.press(8.)
    assert fake.arm.moves.count("grasp")==grasps and fake.arm.moves[-1]=="approach"


def test_timeout_has_no_verified_push_endpoint_or_automatic_open(serve,tmp_path):
    start,gun=serve
    client,fake=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    auto.carry()
    fake.abort_at="place"
    with pytest.raises(drive_harness.StageError,match="stage_timeout"):
        auto.press(2.)
    session=auto.load()
    assert session["stage"]=="push_unverified"
    assert "after_push" not in session and "pressed_mm" not in session
    assert fake.arm.moves[-1]=="place" and fake.arm.held
    assert session["reserved_m"]==.002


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


def test_let_go_without_release_boundary_preserves_grip(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    auto.carry()
    fake.arm.jaw = 0.042  # the jaws closed on the handle again
    before = fake.arm.joints.copy()
    with pytest.raises(drive_harness.StageError,match="no verified release boundary"):
        auto.let_go()
    assert np.array_equal(fake.arm.joints,before)


def test_press_point_pushes_the_closed_jaws_down_onto_a_point(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    session = auto.carry()
    before = fake.arm.joints.copy()
    slot = fake.arm.slot  # the tool position at the end of the place phase

    session = auto.press_point((float(slot[0]), float(slot[1]), float(slot[2])), 10.0)
    assert session["stage"] == "carried"
    assert fake.arm.moves[-4:] == ['place','unload','release','retract']
    observations=[session[k] for k in ('before_push','after_push','after_unload','after_release','after_retract')]
    assert all(a['stamp']<b['stamp'] for a,b in zip(observations,observations[1:]))
    assert all(.017<=step['measured'][7]<=.023 for step in observations[:3])
    assert session['pressed_mm']==pytest.approx(1000*(auto_pick_place.tool_centre(observations[0]['measured'])[2]-auto_pick_place.tool_centre(observations[1]['measured'])[2]))
    assert fake.arm.jaw == pytest.approx(0.060)
    # The pad came down onto the point and the arm went back up from there.
    assert flange_pose(fake.arm.joints)[0][2] > flange_pose(before)[0][2] - 0.02


def test_press_point_refuses_when_the_arm_is_away_from_the_point(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    auto.carry()
    fake.arm.joints[0] += 0.2
    with pytest.raises(RuntimeError, match="not next to the point"):
        auto.press_point((0.1, 0.1, 0.05), 10.0)


def test_step_moves_the_tool_by_the_offset_and_keeps_its_orientation(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    auto = driver(client, tmp_path)
    auto.pick(gun)
    auto.carry()
    before = auto_pick_place.tool_centre(fake.arm.joints)
    turn = flange_pose(fake.arm.joints)[1]

    step = auto.step((0.0, -15.0, 5.0), frames=False)

    # The program ends at the offset, with the orientation it started with; the stand-in arm settles short of it.
    document = json.loads((tmp_path / "work" / "move.json").read_text())
    commanded = np.asarray(document["segments"][0]["points"][-1], dtype=float)
    assert np.allclose(auto_pick_place.tool_centre(commanded[:7]) - before, [0.0, -0.015, 0.005], atol=2e-4)
    assert np.allclose(flange_pose(commanded[:7])[1], turn, atol=1e-4)  # the stand-in settles a hair off its last command
    assert np.linalg.norm(auto_pick_place.tool_centre(fake.arm.joints) - auto_pick_place.tool_centre(commanded[:7])) < 0.005
    assert fake.arm.jaw == pytest.approx(step["measured"][7])

    # A tilt leans the fingers about the jaw axis and leaves the tool where the offset puts it,
    # measured from where the arm has settled.
    settled = auto_pick_place.tool_centre(fake.arm.joints)
    settled_turn = flange_pose(fake.arm.joints)[1]
    auto.step((0.0, -15.0, 0.0), tilt_deg=-5.0, frames=False)
    document = json.loads((tmp_path / "work" / "move.json").read_text())
    tilted = np.asarray(document["segments"][0]["points"][-1], dtype=float)
    assert np.allclose(auto_pick_place.tool_centre(tilted[:7]) - settled, [0.0, -0.015, 0.0], atol=2e-4)
    lean = flange_pose(tilted[:7])[1][:, 0]
    assert math.degrees(math.acos(float(np.clip(lean @ settled_turn[:, 0], -1.0, 1.0)))) == pytest.approx(5.0, abs=0.01)
    assert np.allclose(flange_pose(tilted[:7])[1][:, 2], settled_turn[:, 2], atol=1e-3)  # the jaw axis has not moved


def test_pad_program_leans_the_fingers_by_the_tilt() -> None:
    state = np.array([0.67, 1.10, 0.21, 0.61, -0.27, -0.51, 1.43, 0.06])
    tool = auto_pick_place.tool_centre(state)
    point = np.array([tool[0], tool[1], tool[2] - auto_pick_place.FINGERTIP_BEYOND_TOOL - 0.012])
    limits = auto_pick_place.checked_limits(auto_pick_place.JOINT_LIMITS)

    rows = np.asarray(auto_pick_place.pad_program(state, point, 0.012, limits, tilt_deg=-5.0)["segments"][0]["points"])

    assert rows[-1, 7] == pytest.approx(auto_pick_place.PAD_JAW)
    rotation=flange_pose(rows[-1,:7])[1]
    offsets=auto_pick_place.fingertip_offsets(rows[-1,7],.005) @ rotation.T
    edge=offsets[np.isclose(offsets[:,2],offsets[:,2].min(),atol=1e-5)].mean(0)
    assert np.allclose(auto_pick_place.tool_centre(rows[-1,:7])+edge,point+[0,0,.012],atol=2e-4)
    fingers = flange_pose(rows[-1, :7])[1][:, 0]
    assert math.degrees(math.acos(-fingers[2])) == pytest.approx(5.0, abs=0.01)


def test_push_fell_short_measures_how_far_the_tool_ended_above_the_command() -> None:
    state = np.array([0.67, 1.10, 0.21, 0.61, -0.27, -0.51, 1.43, 0.02])
    commanded = state.copy()
    commanded[3] += math.radians(1.5)  # the commanded end is lower than where the arm stopped
    expected = (auto_pick_place.tool_centre(state)[2] - auto_pick_place.tool_centre(commanded)[2]) * 1000.0
    assert expected > auto_pick_place.CONTACT_MM
    assert auto_pick_place.push_fell_short(state, commanded) == pytest.approx(expected)
    assert auto_pick_place.push_fell_short(state, state) == pytest.approx(0.0)


def test_finish_keeps_closed_run_immutable(serve, tmp_path) -> None:
    start, gun = serve
    client, fake = start(-6.0)
    driver(client, tmp_path).pick(gun)
    driver(client, tmp_path).carry()
    fake.closed = True
    moves=list(fake.arm.moves)
    with pytest.raises(drive_harness.StageError,match="already closed"):
        driver(client,tmp_path).finish("the gun is in the tray")
    assert fake.arm.moves==moves


@pytest.mark.parametrize("degrees,expected",[(.799,True),(.800,True),(.801,False)])
def test_platform_tracking_threshold(degrees,expected):
    goal=np.zeros(8)
    q=goal.copy()
    q[3]=math.radians(degrees)
    assert settled([(i,q) for i in range(4)],goal,"place")==expected


@pytest.mark.parametrize("increment,expected",[(.0499,True),(.05,True),(.0501,False)])
def test_three_distinct_stable_feedback_intervals(increment,expected):
    q=np.zeros(8)
    step=np.r_[math.radians(increment),np.zeros(7)]
    samples=[(i,q+(i%2)*step) for i in range(4)]
    assert settled(samples,q,"place")==expected
    assert not settled([(1,q)]*8,q,"place")
    assert not settled(samples[:3],q,"place")


def test_residual_depends_on_direction_and_load(serve):
    start,_=serve
    arm=start(0.)[0].arm
    initial=arm.joints.copy()
    arm.deadband=np.radians([.13,.1,.15,.41,.18,.13,.33])
    arm.bias[1]=math.radians(.32)
    for sign in (1,-1):
        goal=initial+sign*.03
        arm.execute("transfer",np.array([np.r_[goal,.04]]))
        err=np.degrees(arm.joints-goal)
        assert err[1]>0
        assert err[3]==pytest.approx(-sign*.41) and err[6]==pytest.approx(-sign*.33)


def test_discard_and_lost_ack_are_reconciled_before_replay(serve,tmp_path):
    start,gun=serve
    client,_=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    client.discard=client.lose_receipt=True
    session=auto.carry()
    assert session["stage"]=="carried"
    assert client.arm.moves.count("lift")==1
    assert len({d["observation_id"] for d in client.decisions})==len(client.decisions)


def test_bound_release_discard_needs_fresh_evidence(serve,tmp_path):
    start,gun=serve
    client,_=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    client.visual_supported=False
    with pytest.raises(drive_harness.StageError,match="support"):
        auto.carry()
    client.visual_supported=True
    client.discard=True
    with pytest.raises(drive_harness.StageError,match="scene_changed"):
        auto.let_go()
    assert client.arm.moves[-1]=="place" and client.arm.held
    auto.let_go()
    assert client.arm.moves.count("release")==1


def test_retract_failure_never_reopens(serve,tmp_path):
    start,gun=serve
    client,_=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    client.abort_at="retract"
    for _ in range(2):
        with pytest.raises(drive_harness.StageError,match="retract_failed"):
            auto.carry()
    assert auto.load()["stage"]=="released"
    assert client.arm.moves.count("release")==1


def test_foreign_or_modified_session_cannot_continue(serve,tmp_path,monkeypatch):
    start,gun=serve
    client,_=start(-6.)
    auto=driver(client,tmp_path)
    session=auto.pick(gun)
    other=driver(client,tmp_path/"foreign")
    decisions = list(client.decisions)
    run_id = client.run_id
    with monkeypatch.context() as m:
        def unexpected_state_read():
            pytest.fail("read measured joints before rejecting a foreign run")
        m.setattr(client, "arm_state", unexpected_state_read)
        with pytest.raises(drive_harness.StageError,match="foreign_open_run"):
            other.run(session["document"],(),"foreign")
    assert not list(other.workdir.iterdir())
    assert client.run_id == run_id and not client.closed
    assert client.decisions == decisions
    session["document"]["source"]["method"]="a different program"
    auto.save(session)
    with pytest.raises(drive_harness.StageError,match="original_program_changed"):
        auto.carry()
    assert client.arm.moves[-1]=="grasp" and not client.closed


def test_release_holds_real_width_and_every_retract_row_is_base_vertical(serve,tmp_path):
    start,gun=serve
    client,_=start(0.)
    auto=driver(client,tmp_path)
    doc=auto.pick(gun)["document"]
    q=np.array(doc["segments"][4]["points"][-1])
    q[7]=.020268
    program=auto_pick_place.release_program(doc,q,auto.limits,straight_up=True)
    for segment in program["segments"][:5]:
        np.testing.assert_array_equal(segment["points"],[q])
    start_tcp=auto_pick_place.tool_centre(q)
    deltas=np.array([auto_pick_place.tool_centre(row)-start_tcp for row in program["segments"][-1]["points"]])
    assert np.max(abs(deltas[:,:2]))<.0002 and (np.diff(deltas[:,2])>0).all()


def test_shorten_ik_failure_and_protect_zero_travel(monkeypatch):
    q=np.array([.67,1.1,.21,.61,-.27,-.51,1.43])
    p,r=flange_pose(q)
    def limited(seed,point,rot,limits,start):
        if point[2]-p[2]>.007:
            raise ValueError("unreachable")
        return solve_near(seed,point,rot,limits,start)
    monkeypatch.setattr(auto_pick_place,"solve_near",limited)
    rows=auto_pick_place.rise_rows(q,[0,0,.01],r,.02,auto_pick_place.JOINT_LIMITS)
    assert .005<auto_pick_place.tool_centre(rows[-1])[2]-auto_pick_place.tool_centre(q)[2]<.007
    with pytest.raises(ValueError,match="insufficient"):
        auto_pick_place.rise_rows(q,np.zeros(3),r,.02,auto_pick_place.JOINT_LIMITS)


def test_rotation_preserves_named_tool_axis():
    for j,axis in enumerate("xyz"):
        expected=np.eye(3)[:,j]
        rot=auto_pick_place.turn(axis,12)
        np.testing.assert_allclose(rot@expected,expected)
        assert not np.allclose(rot,np.eye(3))
    with pytest.raises(ValueError):
        auto_pick_place.turn("x",np.nan)


@pytest.mark.parametrize("contact",["rail","side","foam"])
def test_pad_resistance_does_not_continue_or_open_under_load(serve,tmp_path,contact):
    start,gun=serve
    client,_=start(-6.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    auto.carry()
    client.arm.contact=contact
    released=client.arm.moves.count("release")
    try:
        session=auto.press_point(tuple(client.arm.slot),8)
    except drive_harness.StageError:
        session=auto.load()
    steps=[r for r in session["history"] if "before_push" in r]
    assert len(steps)<=1
    if client.arm.moves.count("release")>released:
        assert session["after_unload"]["measured"][7]==pytest.approx(.02)
        assert session["after_unload"]["stamp"]<session["after_release"]["stamp"]
    else:
        assert client.arm.jaw==pytest.approx(.02)


def test_pad_refuses_unknown_or_incompatible_phase_facts(serve,tmp_path):
    start,gun=serve
    client,_=start(0.)
    auto=driver(client,tmp_path)
    auto.pick(gun)
    auto.carry()
    moves=list(client.arm.moves)
    auto.phase_facts=lambda o:dict(drive_harness.EVALUATION["approach"],in_target=True)
    with pytest.raises(drive_harness.StageError,match="incompatible"):
        auto.press_point(tuple(client.arm.slot),8)
    assert client.arm.moves==moves


@pytest.fixture
def registered_scene():
    from head_camera import load
    from live_registration import TrayOffset
    from tray_scene import PayloadEnvelope, RegistrationBundle, TrayScene

    reg = RegistrationBundle("accepted", .2, 3.76, .3, TrayOffset((-.36, -.33), -.007, -.0096, 1.),
                             load(), "survey", "a"*64)
    walls = (((-.5, -.47, .01), (-.48, -.22, .034)), ((-.34, -.47, .01), (-.32, -.22, .034)),
             ((-.48, -.24, .01), (-.34, -.22, .034)), ((-.48, -.47, .01), (-.34, -.45, .034)))
    return TrayScene(reg, -.003, walls, held_part=PayloadEnvelope(((.0, .02, .0, .005),)))


def test_tray_cli_uses_native_pixels_and_registered_geometry(serve, registered_scene, monkeypatch, tmp_path):
    from head_camera import load
    from live_registration import CROP_X, SCALE, TRAY_REF

    start, _ = serve
    fake, _ = start(0.)
    fixed = np.array([[x, y] for x in (275, 380, 835, 990) for y in (180, 445, 595)])
    camera = load()
    corners = np.array([camera.pixel_to_plane(*uv, .058) for uv in TRAY_REF])
    moved = corners + [-.007, -.0096, 0.]
    landmarks = tmp_path / "landmarks.json"
    landmarks.write_text(json.dumps(dict(fixed_ref_px=fixed.tolist(), fixed_z_m=-.003,
        fixed_live_px=((fixed - [CROP_X, 0]) / SCALE).tolist(), tray_ref_px=TRAY_REF.tolist(),
        tray_live_px=((np.array([camera.project(x) for x in moved]) - [CROP_X, 0]) / SCALE).tolist())))
    safety = tmp_path / "safety.json"
    safety.write_text(json.dumps(dict(device_limits_rad=auto_pick_place.JOINT_LIMITS.tolist(),
        geometry=dict(table_z=-.003, boxes=registered_scene.walls, payload_spheres=[[0, .02, 0, .005]]),
        partitions=[[[-.41, -.34, .01], [-.40, -.32, .05]]])))
    monkeypatch.setattr(auto_pick_place, "Client", lambda base: fake)
    monkeypatch.setattr(auto_pick_place, "load_homography", lambda: pytest.fail("legacy map used"))
    monkeypatch.setattr(auto_pick_place, "install", lambda *_: pytest.fail("installation"))
    seen = []

    def measure(gray, free, junction, **kwargs):
        fitted = kwargs["camera"]
        assert set(kwargs) == {"camera"}
        np.testing.assert_allclose(fitted.pixel_to_plane(*free, .0195),
                                   camera.pixel_to_plane(free[0]*SCALE+CROP_X, free[1]*SCALE, .0195), atol=1e-7)
        return {"origin": [-.40, -.12], "yaw_deg": 10.}

    def inspect(self, gun, resume):
        assert gun == (-.40, -.12, 10.)
        assert self.scene.registration.offset.dx_m == pytest.approx(-.007, abs=1e-7)
        assert self.geometry.boxes[0][1][2] == .058 and len(self.geometry.boxes) == 5
        assert self.geometry.boxes[0][0][0] == pytest.approx(-.507, abs=1e-7)
        assert not self.geometry.payload_spheres and self.shaping.geometry.payload_spheres
        seen.append(self.reference.digest)
        return {}

    monkeypatch.setattr(auto_pick_place, "measure_gun", measure)
    monkeypatch.setattr(PickPlace, "pick", inspect)
    monkeypatch.setattr(sys, "argv", ["auto_pick_place", "--tray-landmarks", str(landmarks),
        "--safety-config", str(safety), "--feedforward", "preload_return", "pick", "--workdir", str(tmp_path),
        "--live-free", "510", "200", "--live-junction", "466", "130"])
    auto_pick_place.main()
    assert seen == [CodeProgram.load(REFERENCE).digest] and not fake.decisions


def test_registered_execution_cannot_fall_back_to_template(serve, registered_scene, tmp_path, monkeypatch):
    start, _ = serve
    fake, _ = start(0., deadband_deg=0.)
    work = tmp_path / "owned"
    opts = dict(scene=registered_scene, device_limits=auto_pick_place.JOINT_LIMITS)
    driver = PickPlace(fake, work, **opts)
    q = fake.arm_state()
    doc, _ = auto_pick_place.hold_program(q, hold_jaw=q[7], release_jaw=.060)
    before = driver.run(doc, (), "hold")
    with pytest.raises(drive_harness.StageError, match="facts"):
        driver.execute("approach")
    assert not fake.decisions
    with pytest.raises(drive_harness.StageError, match="scene changed"):
        PickPlace(fake, work)
    with pytest.raises(drive_harness.StageError, match="scene changed"):
        PickPlace(fake, work, scene=registered_scene.bump_revision(), device_limits=auto_pick_place.JOINT_LIMITS)
    driver.phase_facts = lambda obs: dict(drive_harness.EVALUATION["approach"])
    monkeypatch.setattr(drive_harness, "evaluation_for", lambda *a: pytest.fail("legacy template"))
    fake.lose_receipt = True
    sample = driver.pad_execute(before)
    assert sample["observation_id"] != before["observation_id"]
    assert len(fake.decisions) == 1 and fake.arm.moves == ["approach"]


def test_registered_low_transfer_rejected_before_install(serve, registered_scene, tmp_path, monkeypatch):
    start, _ = serve
    fake, _ = start(0.)
    driver = PickPlace(fake, tmp_path / "strict", scene=registered_scene, device_limits=auto_pick_place.JOINT_LIMITS)
    monkeypatch.setattr(auto_pick_place, "install", lambda *_: pytest.fail("unsafe installation"))
    fake.arm.joints = np.array([.67, 1.10, .21, .61, -.27, -.51, 1.43])
    q = fake.arm_state()
    doc, _ = auto_pick_place.hold_program(q, hold_jaw=q[7], release_jaw=.060)
    for stage in doc["segments"][3:]:
        stage["points"][0][0] += .01
    with pytest.raises(ValueError, match="high transit"):
        driver.run(doc, (), "low")
    assert fake.run_id is None


def test_registered_transfer_stops_on_low_feedback(serve, registered_scene, tmp_path, monkeypatch):
    start, _ = serve
    fake, _ = start(0., deadband_deg=0.)
    driver = PickPlace(fake, tmp_path / "strict", scene=registered_scene, device_limits=auto_pick_place.JOINT_LIMITS,
                       phase_facts=lambda obs: dict(drive_harness.EVALUATION[next_phase(fake.chunks)]))
    q = fake.arm_state()
    doc, _ = auto_pick_place.hold_program(q, hold_jaw=q[7], release_jaw=.060)
    for stage in doc["segments"][3:]:
        stage["points"][0][0] += .01
    driver.run(doc, ("approach", "grasp", "lift"), "transfer_test")
    original = fake.execute_verified
    measured = [.875038274, .901008773, -.122085781, .920922980,
                -.402263486, -.423155077, 1.200367646, .039096]

    def low_endpoint(*args, **kwargs):
        event = original(*args, **kwargs)
        return {**event, "state": measured}

    monkeypatch.setattr(fake, "execute_verified", low_endpoint)
    with pytest.raises(drive_harness.StageError, match="below floor"):
        driver.execute("transfer")
    assert fake.closed and fake.arm.moves == ["approach", "grasp", "lift", "transfer"]
    violation = json.loads(driver.owner_path.read_text())["high_transit_violation"]
    assert violation == {
        "run_id": fake.run_id,
        "digest": fake.program.digest,
        "observation_id": fake.pending["observation_id"],
        "stamp": fake.pending["feedback_timestamps"]["can1"],
        "measured": measured,
    }
