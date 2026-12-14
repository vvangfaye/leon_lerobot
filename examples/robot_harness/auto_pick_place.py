"""Drive one pick-and-place on the real robot, from a measured gun pose to the closed jaws.

The operator side of the harness in one loop. ``pick`` does everything that needs a measurement:

1. plan the approach from above the gun and stop 4 cm above it;
2. measure the handle against the fingertips in the wrist frame and move sideways until the
   handle is centred, re-measuring after every move;
3. descend to the grasp height, check the sideways error from the measured joints and correct it;
4. close the jaws and check the opening they stop at.

It then stops. ``carry`` runs lift, transfer, place, release and retract once the closed jaws have
been confirmed, and ``finish`` submits the completion confirmations once the placement has been
confirmed. This script confirms nothing on its own.

The arm stops short of every commanded joint move (see HANDOFF.md), so sideways moves are
commanded with a lead that is updated from what the previous move actually did, and every
correction is checked against the measured joints or a fresh wrist frame before going on.

Run with ``PYTHONPATH=examples/inference_platform``; the service owns the robot.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
import fcntl
from tempfile import NamedTemporaryFile
from collections.abc import Callable
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from inference_platform.code_policy import JOINT_LIMITS, PHASES, REQUIREMENTS, CodeProgram, checked_limits

HARNESS = Path(__file__).resolve().parent
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import TOOL_CENTER, flange_pose, smoothstep, solve_near  # noqa: E402
from drive_harness import BASE, FACTS, Client, StageError, install, next_phase, reconcile  # noqa: E402
from gun_pose import gun_frame, load_gun_poses, measure as measure_gun  # noqa: E402
from head_camera import HeadCamera, load as load_camera  # noqa: E402
from live_registration import load_homography, live_to_ep81, register_tray  # noqa: E402
from part_spec import PART_SPECS
from tray_scene import PayloadEnvelope, TrayScene, check_payload_high_transit  # noqa: E402
from plan_pick_place import (  # noqa: E402
    SURVEY,
    grasp_frame,
    lateral_program,
    plan,
    plan_from_survey,
    shift_gun,
    survey_program,
)
from residual_model import (Budget, Geometry, Sample, ShapingOptions, fit_residual_profile, fingertip_offsets, predict_residual, terminal_direction, validate_candidate, vector)
from seating import (Observation, ReleaseEvidence, SlotAnchor, TravelBudget, VisualCue,
                     authorize_release, classify_progress, grip_ok, lowest_tip, plan_seating_step)
from stage_program import MAX_JAW, check, continue_from, hold_program  # noqa: E402
from wrist_alignment import measure as measure_wrist  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "outputs/robot_harness/code_policy/body.ep81.json"
HANDLE_WIDTH = 0.040  # the jaws close to this on the handle
TOLERANCE_MM = 1.0  # sideways error accepted before the jaws close
LEAD_MM = 3.5  # what a sideways move falls short by, until a move has been measured
MAX_LEAD_MM = 6.0
MAX_SIDEWAYS_MOVES = 4
OPEN_JAW = 0.070
GRASPED_JAW = (0.036, 0.046)  # the handle is 40 mm wide; anything else is not a handle
WRIST_FRAME = "observation.images.right.jpg"
REACHED_DEG = 2.0  # a phase counts as finished when every joint is this close to its final point
PRESS_TOLERANCE_DEG = 0.5  # how close to the release pose the tool must be before the jaws close again
PRESS_STEP_DEG = 0.7  # the largest step the harness accepts from a pose the arm has stopped at
FINGERTIP_BEYOND_TOOL = 0.0133  # the flat end of the fingertips is this far past the tool centre, along the fingers
PAD_JAW = 0.020  # the jaws nearly closed, so that the two fingertips make a flat pad
MIN_MARGIN_DEG = 2.5  # how far from a joint limit a pose has to stay for the arm to reach it reliably
CONTACT_MM = 4.0  # the pad has met something when the fingertips end this far above the commanded height


def tool_centre(joints: np.ndarray) -> np.ndarray:
    position, rotation = flange_pose(np.asarray(joints, dtype=float)[:7])
    return position + rotation @ TOOL_CENTER


def sideways_error(measured: np.ndarray, commanded: np.ndarray) -> float:
    """How far the measured tool is from the commanded one along the tool's z axis, in millimetres."""
    position, rotation = flange_pose(np.asarray(commanded, dtype=float)[:7])
    z7 = rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
    return float((tool_centre(measured) - (position + rotation @ TOOL_CENTER))[:2] @ z7) * 1000.0


def handle_offset(image: np.ndarray, jaw: float) -> tuple[float, dict]:
    """Handle centre against the finger centre in millimetres, from a wrist frame above the handle.

    Negative is towards the left finger in the image, the tool's +z finger. The frame must show
    table on both sides of the handle; at the grasp height its shadow hides one edge.
    """
    alignment = measure_wrist(image, jaw)
    if not alignment.both_edges_visible or alignment.handle_width_px < 40:
        raise ValueError("the handle's two edges are not both visible in the wrist frame")
    return alignment.offset_mm_by_handle(HANDLE_WIDTH), {
        "offset_px": round(alignment.offset_px, 1),
        "handle_width_px": round(alignment.handle_width_px, 1),
        "angle_deg": round(alignment.angle_deg, 1),
    }


def resume_phase(measured: np.ndarray, document: dict, *, verified: tuple[str, ...] = ()) -> str:
    """Only resume an unambiguous verified prefix, with a consistent pose and held handle."""
    measured = vector(measured,8)
    if not verified or verified != tuple(PHASES[:len(verified)]) or verified[-1] not in ("grasp","lift","transfer","place"):
        raise RuntimeError("no resumable verified phase prefix")
    prev = document["segments"][len(verified)-1]["points"][-1]
    if np.max(abs(np.asarray(prev[:7])-measured[:7])) > math.radians(2) or not grip_ok(measured[7],"handle_held"):
        raise RuntimeError("measured state disagrees with verified phase")
    return PHASES[len(verified)]


def rise_rows(joints: np.ndarray, travel: np.ndarray, rotation: np.ndarray, jaw: float, limits: np.ndarray) -> list:
    """Shorten only the displacement; reject an unreachable or unsafe retract."""
    joints, travel = vector(joints,7), vector(travel,3)
    distance = np.linalg.norm(travel)
    limits = checked_limits(np.asarray(limits))
    if distance < .005 or travel[2] <= 0:
        raise ValueError("insufficient upward retract travel")
    if not 0 <= jaw <= MAX_JAW or np.min(np.minimum(joints-limits[:,0],limits[:,1]-joints)) < math.radians(MIN_MARGIN_DEG):
        raise ValueError("retract start outside jaw or joint margin")
    rotation = np.asarray(rotation,dtype=float)
    if rotation.shape!=(3,3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T@rotation,np.eye(3)) or np.linalg.det(rotation)<.999:
        raise ValueError("invalid retract orientation")
    direction = travel/distance
    while distance >= .005:
        previous, rows = joints.copy(), []
        try:
            for length in np.linspace(0,distance,max(2,math.ceil(distance/.002))+1)[1:]:
                previous,_,_ = solve_near(previous,flange_pose(joints)[0]+direction*length,rotation,limits,start=previous)
                if np.min(np.minimum(previous-limits[:,0],limits[:,1]-previous)) < math.radians(MIN_MARGIN_DEG):
                    raise ValueError("retract joint margin")
                rows.append([*previous.tolist(),jaw])
            return rows
        except ValueError:
            distance -= .002
    raise ValueError("no feasible retract with full-path soft margin")


def release_program(document: dict, measured: np.ndarray, limits: np.ndarray, *, straight_up: bool = False) -> dict:
    """A program that opens the jaws where the arm is and then makes the planned retract.

    A run that the harness aborted at the end of the place leaves the arm there with the jaws
    closed, off the planned pose by more than the 0.8 degrees a release at the planned pose would
    be verified against. The earlier phases hold the measured joints, the release opens the jaws
    there, and the retract is re-solved from there, keeping its planned motion. With
    ``straight_up`` the retract keeps the orientation the arm stopped in instead.
    """
    measured = vector(measured,8)
    joints, jaw_now = measured[:7], float(measured[7])
    if not 0.0 <= jaw_now <= MAX_JAW:
        raise ValueError("the measured jaw is outside the Code Policy range")
    planned = {row["phase"]: np.asarray(row["points"], dtype=float) for row in document["segments"]}
    holding_jaw = jaw_now
    release_jaw = min(MAX_JAW, max(float(planned["release"][-1, 7]), jaw_now + 0.006))
    if straight_up:
        travel = flange_pose(planned["retract"][-1, :7])[0] - flange_pose(planned["place"][-1, :7])[0]
        rows = rise_rows(joints, np.array([0., 0., travel[2]]), flange_pose(joints)[1], release_jaw, limits)
    else:
        offset = flange_pose(joints)[0] - flange_pose(planned["release"][-1, :7])[0]
        previous, rows = joints.copy(), []
        for row in planned["retract"]:
            position, rotation = flange_pose(row[:7])
            previous, _, _ = solve_near(previous, position + offset, rotation, limits, start=previous)
            rows.append([*previous.tolist(), release_jaw])

    def hold(phase: str, jaw: float) -> dict:
        return {"phase": phase, "frames": [0, 0], "points": [[*joints.tolist(), jaw]]}

    program = {
        "version": 1,
        "task_id": document.get("task_id", "body"),
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {
            "layout": "planned",
            "resumed_from_measured_state": True,
            "resume_at": "release",
            "method": "holds at the measured state, releases there, then the planned retract",
        },
        "segments": [
            hold("approach", jaw_now),
            *(hold(phase, holding_jaw) for phase in ("grasp", "lift", "transfer", "place")),
            hold("release", release_jaw),
            {"phase": "retract", "frames": [0, len(rows) - 1], "points": rows},
        ],
    }
    check(program, limits)
    return program


def phase_end_state(run_id: str, phase: str) -> np.ndarray:
    """The arm's measured state in the observation that followed a verified phase of a run."""
    path = ROOT / "outputs/robot_harness/runs" / run_id / "events.jsonl"
    verified = False
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event["event"] == "code_stage_verified_position":
            verified = event["phase"] == phase
        elif verified and event["event"] == "observation" and len(event.get("state", [])) == 8:
            return np.asarray(event["state"], dtype=float)
    raise RuntimeError(f"the run {run_id[:8]} has no observation after {phase}")


def press_program(
    document: dict, measured: np.ndarray, place: np.ndarray, depth: float, limits: np.ndarray, lead: np.ndarray | None = None
) -> dict:
    """Seat a gun that was released above its slot: grip the handle where it was let go, push it down, let go, go back up.

    ``measured`` is where the arm is (above the gun, jaws open) and ``place`` where the jaws
    released the handle. The way down and up follows the planned retract, reversed; the push is
    ``depth`` metres straight down from the grip pose. ``lead`` is added to the commanded joints
    of the grip pose, to make up for the arm stopping short of what it is commanded. When the
    gun reaches the bottom of its slot before the push ends, the arm stalls short of the
    commanded pose and the harness aborts the run with the jaws still closed.
    """
    if not math.isfinite(depth) or not 0 <= depth <= .05:
        raise ValueError("invalid press travel")
    measured = vector(measured,8)
    place = np.asarray(place, dtype=float)
    joints, jaw_now = measured[:7], float(measured[7])
    if not 0.0 <= jaw_now <= MAX_JAW:
        raise ValueError("the measured jaw is outside the Code Policy range")
    planned = {row["phase"]: np.asarray(row["points"], dtype=float) for row in document["segments"]}
    retract = planned["retract"]
    holding_jaw, release_jaw = float(planned["grasp"][-1, 7]), float(planned["release"][-1, 7])
    grip = place[:7] + (np.zeros(7) if lead is None else np.asarray(lead, dtype=float))
    if np.max(np.abs(grip - joints)) <= math.radians(4.5):
        way = [grip]  # already next to the handle: go straight there
    else:
        way = [joints + (row[:7] - retract[-1, :7]) for row in retract[-2::-1]] + [grip]
    position, rotation = flange_pose(grip)
    steps = max(2, int(math.ceil(depth / 0.002)))
    previous, push = grip.copy(), []
    for step in range(1, steps + 1):
        previous, _, _ = solve_near(
            previous, position - np.array([0.0, 0.0, depth * step / steps]), rotation, limits, start=previous
        )
        push.append([*previous.tolist(), holding_jaw])
    # The jaws stay at the opening they were released at: any wider and the fingertips do not
    # fit beside the handle in the tray.
    closing = [release_jaw + (holding_jaw - release_jaw) * smoothstep((i + 1) / 24) for i in range(24)]

    def segment(phase: str, points: list, jaw: float) -> dict:
        rows = [[*np.asarray(point, dtype=float).tolist(), jaw] for point in points]
        return {"phase": phase, "frames": [0, len(rows) - 1], "points": rows}

    program = {
        "version": 1,
        "task_id": document.get("task_id", "body"),
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {
            "layout": "planned",
            "resumed_from_measured_state": True,
            "resume_at": "press",
            "press_depth_m": depth,
            "lead_deg": np.degrees(np.zeros(7) if lead is None else lead).round(2).tolist(),
            "method": "down to where the handle was released, close, push down, release, back up",
        },
        "segments": [
            segment("approach", way, release_jaw),
            {"phase": "grasp", "frames": [0, 23], "points": [[*grip.tolist(), jaw] for jaw in closing]},
            segment("lift", [grip], holding_jaw),
            segment("transfer", [grip], holding_jaw),
            {"phase": "place", "frames": [0, len(push) - 1], "points": push},
            segment("release", [push[-1][:7]], release_jaw),
            segment("retract", way[-2::-1] + [joints], release_jaw),
        ],
    }
    check(program, limits)
    return program


def move_program(measured: np.ndarray, target: np.ndarray, limits: np.ndarray, step_deg: float = 3.0) -> dict:
    """A program that moves from the measured state to the target joints and jaws, in joint steps of at most ``step_deg``."""
    measured = np.asarray(measured, dtype=float)
    target = vector(target,8)
    if not math.isfinite(step_deg) or not 0 < step_deg <= 5:
        raise ValueError("invalid joint step")
    joints, jaw_now = measured[:7], float(measured[7])
    count = max(1, int(math.ceil(np.max(np.abs(target[:7] - joints)) / math.radians(step_deg))))
    rows = [
        [*(joints + (target[:7] - joints) * (index + 1) / count).tolist(), float(target[7])] for index in range(count)
    ]
    hold = {"frames": [0, 0], "points": [[*target[:7].tolist(), float(target[7])]]}
    # The release has to open the jaws in place, so it opens a little further and the retract keeps that.
    opened = {"frames": [0, 0], "points": [[*target[:7].tolist(), min(MAX_JAW, float(target[7]) + 0.006)]]}
    program = {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {"layout": "planned", "method": "joint-space move to a target pose, then holds"},
        "segments": [
            {"phase": "approach", "frames": [0, count - 1], "points": rows},
            *({"phase": phase, **(opened if phase in ("release", "retract") else hold)} for phase in PHASES[1:]),
        ],
    }
    check(program, limits)
    return program


def push_program(document: dict, measured: np.ndarray, depth: float, limits: np.ndarray, *, straight_up: bool = False, planned_rows: np.ndarray | None = None) -> dict:
    """Hold the measured pose, where the jaws are closed on the handle, and push straight down by ``depth``.

    Closing the jaws on the handle moves the arm a little, so the push starts from where the arm
    has settled, not from the pose it was told to grip at, and the jaws keep the opening they
    stopped at. When the gun reaches the bottom of its slot before the push ends, the arm stalls
    short of the commanded pose and the harness aborts the run with the jaws still closed. With
    ``straight_up`` the retract keeps the orientation the push ended in.
    """
    measured = np.asarray(measured, dtype=float)
    joints, jaw_now = measured[:7], float(measured[7])
    if not 0.0 <= jaw_now <= MAX_JAW:
        raise ValueError("the measured jaw is outside the Code Policy range")
    if not math.isfinite(depth) or not 0 < depth <= .05:
        raise ValueError("invalid push travel")
    planned = {row["phase"]: np.asarray(row["points"], dtype=float) for row in document["segments"]}
    release_jaw = float(planned["release"][-1, 7])
    position, rotation = flange_pose(joints)
    steps = max(2, int(math.ceil(depth / 0.002)))
    previous, push = joints.copy(), [] if planned_rows is None else np.asarray(planned_rows).tolist()
    for step in range(1, steps + 1) if planned_rows is None else ():
        previous, _, _ = solve_near(
            previous, position - np.array([0.0, 0.0, depth * step / steps]), rotation, limits, start=previous
        )
        push.append([*previous.tolist(), jaw_now])
    if straight_up:
        travel = flange_pose(planned["retract"][-1, :7])[0] - flange_pose(planned["place"][-1, :7])[0]
        rows = rise_rows(push[-1][:7], np.array([0., 0., travel[2]]), rotation, release_jaw, limits)
    else:
        offset = flange_pose(push[-1][:7])[0] - flange_pose(planned["release"][-1, :7])[0]
        previous, rows = np.array(push[-1][:7]), []
        for row in planned["retract"]:
            point, turn = flange_pose(row[:7])
            previous, _, _ = solve_near(previous, point + offset, turn, limits, start=previous)
            rows.append([*previous.tolist(), release_jaw])
    hold = {"frames": [0, 0], "points": [[*joints.tolist(), jaw_now]]}
    program = {
        "version": 1,
        "task_id": document.get("task_id", "body"),
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {
            "layout": "planned",
            "resumed_from_measured_state": True,
            "resume_at": "push",
            "press_depth_m": depth,
            "method": "holds at the measured grip, pushes down, releases, then the planned retract",
        },
        "segments": [
            *({"phase": phase, **hold} for phase in ("approach", "grasp", "lift", "transfer")),
            {"phase": "place", "frames": [0, len(push) - 1], "points": push},
            {"phase": "release", "frames": [0, 0], "points": [[*push[-1][:7], release_jaw]]},
            {"phase": "retract", "frames": [0, len(rows) - 1], "points": rows},
        ],
    }
    check(program, limits)
    return program


def turn(axis: str, degrees: float) -> np.ndarray:
    """A rotation about the tool's own ``z`` (the jaw axis) or ``x`` (the finger axis)."""
    if axis not in ("x","y","z") or not math.isfinite(degrees):
        raise ValueError("invalid rotation")
    return Rotation.from_euler(axis,degrees,degrees=True).as_matrix()


def push_fell_short(measured: np.ndarray, commanded_end: np.ndarray) -> float:
    """How many millimetres the tool ended above the commanded end of a push.

    The harness stops a run only when a joint is 0.8 degrees off, which near the tray is about a
    centimetre at the fingertips, so a push that meets a surface can still be verified in position.
    """
    return float(tool_centre(measured)[2] - tool_centre(commanded_end)[2]) * 1000.0


def pad_program(
    measured: np.ndarray, point: np.ndarray, height: float, limits: np.ndarray, pad_jaw: float = PAD_JAW, tilt_deg: float = 0.0, pad_half_width: float = .005
) -> dict:
    """Bring the closed jaws, flat, above a point.

    ``point`` is where the fingertips' flat end goes (base frame, metres) and ``height`` how far
    above it the pad stops. The arm has to be next to the point already, within 5 cm. It moves
    there in one joint-space move that keeps the jaws as they are while the fingers are still
    beside the handle, and closes them over the last third of the way. ``tilt_deg`` leans the
    fingers about the jaw axis, for a point the arm cannot reach with them straight down; the
    pad then meets the surface with its edge on the side it leans away from.
    """
    measured = np.asarray(measured, dtype=float)
    joints, jaw_now = measured[:7], float(measured[7])
    measured=vector(measured,8)
    point = vector(point,3)
    if not 0 <= pad_half_width <= .025 or not np.isfinite([height,tilt_deg,pad_jaw]).all() or not 0 < height <= .05 or abs(tilt_deg)>15 or not grip_ok(pad_jaw,"press_pad"):
        raise ValueError("invalid pad height, jaw or tilt")
    position, rotation = flange_pose(joints)
    tool = position + rotation @ TOOL_CENTER
    if np.linalg.norm(tool[:2] - point[:2]) > 0.05:
        raise RuntimeError("the arm is not next to the point; move it to the carried pose first")
    # Fingers straight down, with the jaw axis as it is now.
    jaw_axis = np.array([rotation[0, 2], rotation[1, 2], 0.0])
    if np.linalg.norm(jaw_axis) < 1e-6:
        raise ValueError("undefined horizontal jaw axis")
    jaw_axis /= np.linalg.norm(jaw_axis)
    down = np.array([0.0, 0.0, -1.0])
    flat = np.column_stack([down, np.cross(jaw_axis, down), jaw_axis]) @ turn("z", tilt_deg)
    offsets = fingertip_offsets(pad_jaw, pad_half_width) @ flat.T
    # Centre of the lowest edge, rather than the unrotated TCP projection.
    edge = offsets[np.isclose(offsets[:,2], offsets[:,2].min(), atol=1e-9)].mean(0)
    target = point + np.array([0.,0.,height]) - edge
    reached, _, _ = solve_near(joints, target - flat @ TOOL_CENTER, flat, limits, start=joints)
    count = max(3, int(math.ceil(np.max(np.abs(reached - joints)) / math.radians(2.5))))
    rows = []
    for step in range(1, count + 1):
        fraction = step / count
        jaw = jaw_now + (pad_jaw - jaw_now) * min(1.0, max(0.0, (fraction - 2 / 3) * 3))
        rows.append([*(joints + (reached - joints) * fraction).tolist(), jaw])

    def hold(jaw: float) -> dict:
        return {"frames": [0, 0], "points": [[*rows[-1][:7], jaw]]}

    # Only the approach runs, but the release phase still has to open the jaws, and the retract
    # phase has to keep them there.
    program = {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {"layout": "planned", "method": "to a point above the surface with the jaws closed and flat"},
        "segments": [
            {"phase": "approach", "frames": [0, len(rows) - 1], "points": rows},
            *({"phase": phase, **hold(pad_jaw + 0.010 if phase in ("release", "retract") else pad_jaw)} for phase in PHASES[1:]),
        ],
    }
    check(program, limits)
    return program


class PickPlace:
    """One pick-and-place on the running service, with its own working directory."""

    def __init__(
        self,
        client: Client,
        workdir: Path,
        *,
        reference: Path = REFERENCE,
        tolerance_mm: float = TOLERANCE_MM,
        lead_mm: float = LEAD_MM,
        timeout: float = 120.0,
        duration: float = 600.0,
        settle: float = 1.0,
        geometry: Geometry | None = None,
        device_limits: np.ndarray | None = None,
        shaping: ShapingOptions | None = None,
        visual: Callable[[Observation], VisualCue | None] | None = None,
        max_intrusion_m: float = .002,
        phase_facts: Callable[[Observation], dict | None] | None = None,
        scene: TrayScene | None = None,
    ) -> None:
        self.client, self.workdir = client, Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.reference = CodeProgram.load(reference)
        if shaping is not None and device_limits is None:
            raise ValueError("feedforward requires explicit device limits")
        self.limits = checked_limits(JOINT_LIMITS if device_limits is None else np.asarray(device_limits))
        if np.any(self.limits[:,0] >= self.limits[:,1]):
            raise ValueError("empty device/envelope intersection")
        self.scene = scene
        if scene is not None:
            if device_limits is None:
                raise ValueError("registered tray requires device limits")
            geometry = scene.to_geometry(loaded=False)
            if shaping is not None:
                shaping = replace(shaping, geometry=scene.to_geometry())
        self.geometry, self.shaping, self.visual = geometry, shaping, visual
        self.phase_facts = phase_facts
        self.device_limits_known = device_limits is not None
        if not math.isfinite(max_intrusion_m) or not 0 <= max_intrusion_m <= .05:
            raise ValueError("invalid maximum intrusion")
        self.max_intrusion_m = max_intrusion_m
        if not np.isfinite([tolerance_mm,lead_mm]).all() or not 0 < tolerance_mm <= 3 or not 0 <= lead_mm <= MAX_LEAD_MM:
            raise ValueError("invalid visual alignment budget")
        self.owner_path = self.workdir / "owner.json"
        self.owner = json.loads(self.owner_path.read_text()) if self.owner_path.exists() else {}
        if self.owner and self.owner.get("scene_sha256") != (scene.fingerprint if scene else None):
            raise StageError("session", "tray scene changed or missing")
        self.tolerance_mm, self.lead_mm = tolerance_mm, lead_mm
        self.timeout, self.duration, self.settle = timeout, duration, settle
        self.session_path = self.workdir / "session.json"

    # -- bookkeeping ---------------------------------------------------------------------

    def load(self) -> dict:
        return json.loads(self.session_path.read_text())

    def save(self, session: dict) -> dict:
        if self.session_path.exists():
            old=self.load()
            for key in ('placement_run_id','program_sha256','slot_anchor','gripper_mode'):
                if old.get(key)!=session.get(key):
                    raise StageError('session','immutable placement identity changed')
            session['runs']=old.get('runs',[]) if len(old.get('runs',[]))>len(session.get('runs',[])) else session.get('runs',[])
        self.atomic_write(self.session_path,session)
        return session

    @staticmethod
    def atomic_write(path: Path, value: dict) -> None:
        data = json.dumps(value,ensure_ascii=False,indent=1,allow_nan=False)
        with NamedTemporaryFile("w",dir=path.parent,delete=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name,path)

    def record(self, step: str, **fields) -> None:
        print(step, json.dumps(fields, ensure_ascii=False), flush=True)

    # -- one program on the harness ------------------------------------------------------

    def execute(self, phase: str, *, observation_id: str | None = None) -> dict:
        if not self.owner:
            raise StageError(phase,"unknown_run")
        if self.geometry is not None:
            run,digest=self.owner["run_id"],self.owner["digest"]
            state=self.client.owned(run,digest)
            pending=state.get("pending") or {}
            if self.scene and (pending.get("next_stage") or {}).get("phase") != phase:
                raise StageError(phase, "missing current stage observation")
            if (pending.get("next_stage") or {}).get("phase")==phase:
                doc=CodeProgram.load(self.workdir/"programs"/f"{digest}.json")
                if doc.digest!=digest:
                    raise StageError(phase,"archived program digest changed")
                if self.scene is not None:
                    obs = self.observation(self.evidence(pending))
                    if observation_id is not None and observation_id != obs.observation_id:
                        raise StageError(phase, "scene_changed")
                    cert = self.scene.certify(doc, phase, obs.state, self.limits, run_id=run,
                                              observation_id=obs.observation_id)
                    facts = self.phase_facts(obs) if self.phase_facts else None
                    event = self.client.execute_verified(
                        phase, run, digest, observation_id=obs.observation_id, facts=facts,
                        certificate=cert, scene=self.scene,
                    )
                    step = self.evidence(event)
                    if "end_high_floor_m" in dict(cert.min_margins):
                        geometry = self.scene.program_geometry(doc, loaded=phase in ("lift", "transfer", "place"))
                        end = doc.segments[PHASES.index(phase)].points[-1:]
                        if not check_payload_high_transit(end, geometry, measured=np.array([step["measured"]])).accepted:
                            self.owner["high_transit_violation"] = step
                            self.atomic_write(self.owner_path, self.owner)
                            self.stop_owned()
                            raise StageError(phase, "measured high transit height below floor")
                    return step
                i=PHASES.index(phase)
                anchor=doc.segments[i-1].points[-1] if i else doc.start
                rows=doc.segments[i].points.copy()
                measured=vector(pending["state"],8)
                if phase=="release":  # Platform holds the observed joints while opening.
                    anchor=np.r_[measured[:7],anchor[7]]
                    rows[:,:7]=measured[:7]
                validate_candidate(rows,rows,self.limits,self.geometry,Budget(anchor,measured,phase))
        event = self.client.execute_until(phase,self.owner["run_id"],self.owner["digest"],
                                          expected_observation=observation_id)
        return self.evidence(event)

    def evidence(self, pending: dict) -> dict:
        state = vector(pending["state"],8)
        if pending.get("run_id") != self.owner.get("run_id") or not pending.get("observation_id"):
            raise StageError("observation","unknown_run")
        stamp = float(pending["feedback_timestamps"]["can1"])
        if not math.isfinite(stamp):
            raise StageError("observation","stale_feedback")
        return {"measured":state.tolist(),"run_id":pending["run_id"],"digest":self.owner["digest"],
                "observation_id":pending["observation_id"],"stamp":stamp}

    def stop_owned(self) -> None:
        state = self.client.owned(self.owner["run_id"],self.owner["digest"])
        if not state.get("closed"):
            if self.client.post("/api/harness/stop", {"run_id":state["run_id"]}) is None:
                raise StageError("stop","unverified_receipt")
            deadline = time.monotonic()+10
            while not self.client.owned(self.owner["run_id"],self.owner["digest"]).get("closed"):
                if time.monotonic()>deadline:
                    raise StageError("stop","unverified_receipt")
                time.sleep(.05)

    def run(self, document: dict, phases: tuple[str, ...], name: str) -> dict:
        state = self.client.harness()
        if state and not state.get("closed") and self.owner.get("run_id") != state.get("run_id"):
            raise StageError("start", "foreign_open_run")
        path = self.workdir / f"{name}.json"
        program = check(document,self.limits,path)
        if self.geometry is not None:
            anchor = program.start
            measured = self.client.arm_state()
            for segment in program.segments:
                if self.scene is None:
                    validate_candidate(segment.points,segment.points,self.limits,self.geometry,
                                       Budget(anchor,measured,segment.phase))
                else:
                    self.scene.validate_stage(program, segment.phase, measured, self.limits)
                anchor=measured=segment.points[-1]
        # Validation can take time, so recheck ownership before stopping or installing.
        if self.scene and phases and self.phase_facts is None:
            raise StageError("start", "registered execution requires bound phase facts")
        state = self.client.harness()
        if state and not state.get("closed"):
            if self.owner.get("run_id") != state.get("run_id"):
                raise StageError("start","foreign_open_run")
            self.stop_owned()
        archive=self.workdir/'programs'/f'{program.digest}.json'
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            archive.write_bytes(path.read_bytes())
        install(archive)
        run_id = self.client.start_owned(program.digest, timeout=self.timeout,duration=self.duration)
        self.owner = {"run_id":run_id,"digest":program.digest}
        if self.scene:
            self.owner["scene_sha256"] = self.scene.fingerprint
        self.atomic_write(self.owner_path,self.owner)
        if self.session_path.exists():
            journal=self.load()
            journal.setdefault("runs",[]).append({**self.owner,"operation":name})
            self.save(journal)
        for phase in phases:
            self.execute(phase)
        return self.observe(name)

    def observe(self, name: str) -> dict:
        state = self.client.wait_pending()
        if state is None or state.get("run_id") != self.owner.get("run_id") or (state.get("program") or {}).get("sha256") != self.owner.get("digest"):
            raise StageError(name,"missing_bound_observation")
        step = self.evidence(state["pending"])
        frames = self.workdir / f"{name}_frames"
        self.client.save_frames(state,frames)
        return {**step,"frames":str(frames)}

    def wrist_frame(self, step: dict) -> np.ndarray:
        return cv2.imread(str(Path(step["frames"]) / WRIST_FRAME))

    # -- the loop ------------------------------------------------------------------------

    def above_the_gun(self, gun: tuple[float, float, float], measured: np.ndarray) -> None:
        """Refuse to continue unless the tool is about 4 cm above the gun's grasp point."""
        position, rotation = grasp_frame(gun)
        grasp = position + rotation @ TOOL_CENTER
        tool = tool_centre(measured)
        height, sideways = float(tool[2] - grasp[2]), float(np.linalg.norm(tool[:2] - grasp[:2]))
        if abs(height - SURVEY) > 0.012 or sideways > 0.03:
            raise RuntimeError(
                f"the arm is not {SURVEY * 100:.0f} cm above the gun ({height * 100:.1f} cm up, {sideways * 1000:.0f} mm to the side)"
            )

    def pick(self, gun: tuple[float, float, float], *, resume: bool = False) -> dict:
        """Align above the gun, descend and close. Returns the session; the run stays open.

        With ``resume`` the arm is already above the gun, where an earlier run stopped, and the
        approach is skipped.
        """
        if self.session_path.exists():
            raise StageError('pick','use a new workdir for a new placement')
        gun_demo = gun_frame(load_gun_poses()["ep81"])
        lead = self.lead_mm
        if resume:
            state = self.client.harness()
            if state is None or state.get("closed"):
                measured = self.client.arm_state()
                document, _ = hold_program(measured, hold_jaw=measured[7], release_jaw=min(0.07, measured[7] + 0.006))
                step = self.run(document, (), "hold")
            else:
                step = self.observe("resume")
            self.above_the_gun(gun, step["measured"])
            target = tuple(shift_gun(gun, step["measured"], 0.0))
        else:
            measured = self.client.arm_state()
            if np.max(np.abs(measured[:7] - self.reference.start[:7])) > math.radians(1.0):
                raise RuntimeError("the arm is not at the task start; run `drive_harness.py home` first")
            planned, _ = plan(self.reference, gun_demo, gun, start=self.reference.start[:7], limits=self.limits, scene=self.scene)
            step = self.run(survey_program(planned), ("approach",), "survey")
            target = gun

        # Above the gun, where both edges of the handle show: move sideways until it is centred.
        for move in range(MAX_SIDEWAYS_MOVES + 1):
            offset, detail = handle_offset(self.wrist_frame(step), step["measured"][7])
            self.record("survey", move=move, offset_mm=round(offset, 2), lead_mm=round(lead, 2), **detail)
            if abs(offset) <= self.tolerance_mm:
                break
            if move == MAX_SIDEWAYS_MOVES:
                raise RuntimeError(f"the handle is still {offset:+.1f} mm off after {move} sideways moves")
            commanded = -offset + math.copysign(lead, -offset)
            target = tuple(shift_gun(gun, step["measured"], commanded))
            document, _ = lateral_program(
                self.reference, gun_demo, target, current=step["measured"][:7], jaw_now=step["measured"][7], limits=self.limits
            )
            step = self.run(document, ("approach",), f"sideways_{move + 1}")
            fell_short = sideways_error(step["measured"], document["segments"][0]["points"][-1])
            self.record("sideways", move=move + 1, commanded_mm=round(commanded, 2), fell_short_mm=round(fell_short, 2))
            lead = min(MAX_LEAD_MM, abs(fell_short))

        # The tool is centred above the handle: go down, then check the sideways error from the joints.
        target = tuple(shift_gun(gun, step["measured"], 0.0))
        document, _ = plan_from_survey(
            self.reference, gun_demo, target, current=step["measured"][:7], jaw_now=step["measured"][7],
            open_jaw=OPEN_JAW, limits=self.limits, shaping=self.shaping, scene=self.scene,
        )
        step = self.run(document, ("approach",), "descent")
        for move in range(MAX_SIDEWAYS_MOVES + 1):
            error = sideways_error(step["measured"], document["segments"][0]["points"][-1])
            self.record("grasp height", move=move, sideways_error_mm=round(error, 2), lead_mm=round(lead, 2))
            if abs(error) <= self.tolerance_mm:
                break
            if move == MAX_SIDEWAYS_MOVES:
                raise RuntimeError(f"the tool is still {error:+.1f} mm off at the grasp height")
            commanded = -error + math.copysign(lead, -error)
            target = tuple(shift_gun(target, step["measured"], commanded))
            # The two corrections share a physical displacement budget if applied together.
            shaping = replace(self.shaping,visual_lead_m=max(self.shaping.visual_lead_m,lead/1000)) if self.shaping else None
            document, _ = plan_from_survey(
                self.reference, gun_demo, target, current=step["measured"][:7], jaw_now=step["measured"][7],
                open_jaw=step["measured"][7], survey=0.0, limits=self.limits, shaping=shaping, scene=self.scene,
            )
            step = self.run(document, ("approach",), f"grasp_sideways_{move + 1}")
            fell_short = sideways_error(step["measured"], document["segments"][0]["points"][-1])
            self.record("sideways", move=move + 1, commanded_mm=round(commanded, 2), fell_short_mm=round(fell_short, 2))
            lead = min(MAX_LEAD_MM, abs(fell_short))

        self.execute("grasp")
        step = self.observe("closed")
        jaw = step["measured"][7]
        self.record("closed", jaw_mm=round(jaw * 1000, 1))
        if not GRASPED_JAW[0] <= jaw <= GRASPED_JAW[1]:
            raise RuntimeError(f"the jaws stopped at {jaw * 1000:.1f} mm, which is not a handle")
        place = np.asarray(document["segments"][4]["points"][-1])
        return self.save({
            "placement_run_id":step["run_id"],"program_sha256":step["digest"],
            "slot_anchor":{"xyz":tool_centre(place).tolist(),"orientation":flange_pose(place[:7])[1].tolist()},
            "gripper_mode":"handle_held","operation_gripper_mode":"handle_held","runs":[dict(self.owner)],"reserved_m":0.,"history":[],"active":dict(self.owner),
            "stage": "closed", "gun": list(gun), "document": document, "measured": step["measured"],
            "frames": step["frames"], "run_id": step["run_id"],
            "note": "confirm the closed jaws, then run carry",
        })

    @staticmethod
    def observation(step: dict) -> Observation:
        return Observation(np.asarray(step["measured"]),step["run_id"],step["digest"],step["observation_id"],step["stamp"])

    def slot(self, session: dict) -> SlotAnchor:
        if not session.get("placement_run_id") or not session.get("program_sha256"):
            raise StageError("resume","legacy_session_without_identity")
        slot = session["slot_anchor"]
        r=np.asarray(slot["orientation"])
        tip_z=np.min((fingertip_offsets(.040,self.geometry.pad_half_width if self.geometry else .005) @ r.T)[:,2])
        return SlotAnchor(np.asarray(slot["xyz"]),r,float(slot["xyz"][2])+tip_z,self.max_intrusion_m)

    def release_tail(self, session: dict, *, pad_start: np.ndarray | None = None, clearance_z: float | None = None) -> dict:
        # Persist intent before the side effect. On retry the event log decides what actually ran.
        if session["active"] != self.owner:
            raise StageError("release","unknown_run")
        state=self.client.owned(self.owner["run_id"],self.owner["digest"])
        history=self.client.events_for(self.owner["run_id"])
        result=reconcile(self.owner["run_id"],self.owner["digest"],history,"release")
        if result.status not in ('verified','not_started','scene_changed','executing','verified_no_observation') and 'release' not in result.verified:
            raise StageError('release',result.status)
        if "release" not in result.verified:
            if state.get("closed") or (state.get("next_stage") or {}).get("phase") != "release":
                raise StageError("release",result.status)
            sample=self.evidence(state["pending"])
            o=self.observation(sample)
            cue=self.visual(o) if self.visual else None
            decision=authorize_release(ReleaseEvidence(o,self.slot(session),cue,pad_start is not None,
                pad_start,clearance_z,self.geometry,pad_start is not None),session["gripper_mode"])
            if not decision.allowed:
                session.update(stage="release_pending",note=decision.reason)
                self.save(session)
                raise StageError("release",decision.reason)
            session.update(stage="release_pending")
            self.save(session)
            sample=self.execute("release",observation_id=o.observation_id)
        elif result.observation:
            sample=self.evidence(result.observation)
        else:
            raise StageError("release",result.status)
        session.update(stage="released",after_release=sample)
        if session.get("after_push"):
            session["history"][-1]["after_release"]=sample
        self.save(session)
        # A closed/failed retract cannot cause a fresh release program to be installed.
        step=self.execute("retract")
        if session.get("after_push"):
            session["history"][-1]["after_retract"]=step
        session.update(stage="carried",after_retract=step,measured=step["measured"],run_id=step["run_id"],
                       note="confirm the placement independently")
        if not self.client.owned(self.owner["run_id"],self.owner["digest"]).get("closed"):
            session["frames"]=self.observe("carried")["frames"]
        return self.save(session)

    def carry(self) -> dict:
        session=self.load()
        self.slot(session)
        if check(session["document"],self.limits).digest!=session["program_sha256"]:
            raise StageError("carry","original_program_changed")
        if session.get("active") != self.owner:
            raise StageError("carry","unknown_run")
        if session["stage"] in ("release_pending","released"):
            return self.release_tail(session,pad_start=session.get("unload_start"),clearance_z=session.get("clearance_z"))
        if session["stage"] != "closed":
            raise StageError("carry","not at verified grasp")
        state=self.client.owned(self.owner["run_id"],self.owner["digest"])
        if state.get("closed"):
            events=self.client.events_for(self.owner["run_id"])
            rec=reconcile(self.owner["run_id"],self.owner["digest"],events,"retract")
            if rec.status != "closed_before_stage":
                raise StageError("carry",rec.status)
            measured=self.client.arm_state()
            phase=resume_phase(measured,session["document"],verified=rec.verified)
            if phase=="release":
                raise StageError("release","requires fresh support evidence")
            doc,_=continue_from(session["document"],measured,phase,limits=self.limits)
            self.run(doc,(),"carry")
            session["active"]=dict(self.owner)
            self.save(session)
        state=self.client.owned(self.owner["run_id"],self.owner["digest"])
        for phase in PHASES[state["policy_chunks"]:4]:
            step=self.execute(phase)
            end=np.asarray(session["document"]["segments"][PHASES.index(phase)]["points"][-1])
            session["history"].append({"phase":phase,"target":end.tolist(),**step})
            self.save(session)
        place = self.execute("place")
        identity = (place["run_id"], place["observation_id"])
        if not any((step.get("run_id"), step.get("observation_id")) == identity for step in session["history"]):
            target = session["document"]["segments"][PHASES.index("place")]["points"][-1]
            session["history"].append({"phase": "place", "target": target, **place})
        session.setdefault("original_place", place)
        session.update(stage="release_pending",operation_gripper_mode="handle_held")
        self.save(session)
        return self.release_tail(session)

    def prepare_press(self, depth_mm: float, mode: str) -> dict:
        session=self.load()
        self.slot(session)
        if session["stage"]!="carried":
            raise StageError("press","previous operation is not complete")
        if self.geometry is None or not self.device_limits_known:
            raise ValueError("seating requires fixture geometry and device limits")
        spent=session["reserved_m"]
        if not math.isfinite(depth_mm) or not 0 < depth_mm <= 50 or spent+depth_mm/1000 > .05+1e-12:
            raise ValueError("invalid or exhausted cumulative travel")
        session.update(stage="press_preparing",operation_gripper_mode=mode)
        if session.get("active") != self.owner:
            raise StageError("press","unknown_run")
        self.client.owned(self.owner["run_id"],self.owner["digest"])
        for key in ("pressed_mm","assessment","before_push","after_push","after_release","after_retract","unload_start","clearance_z"):
            session.pop(key,None)
        return session

    def push(self, session: dict, measured: np.ndarray, depth_mm: float, anchor: SlotAnchor) -> dict:
        remaining = depth_mm / 1000
        session["press_anchor"]={"xyz":anchor.xyz.tolist(),"orientation":anchor.orientation.tolist(),
                                 "surface_z":anchor.surface_z,"max_intrusion_m":anchor.max_intrusion_m}
        while remaining > 1e-9:
            increment=min(.002, remaining)
            assessment, after = self.push_increment(session,measured,increment,anchor)
            measured=np.asarray(after["measured"])
            remaining-=increment
            if assessment.status!="free_advance":
                break
        if assessment.status in ("grip_lost","pose_drift","unverified_timeout"):
            raise StageError("place",assessment.status)
        if session["operation_gripper_mode"]=="handle_held":
            session["stage"]="release_pending"
            self.save(session)
            return self.release_tail(session)
        return self.unload_pad(session,measured,anchor)

    def push_increment(self, session: dict, measured: np.ndarray, increment: float, anchor: SlotAnchor):
        mode=session["operation_gripper_mode"]
        travel=TravelBudget(increment,session["reserved_m"],.05)
        planned=plan_seating_step(measured,anchor,self.limits,self.geometry,travel,mode)
        if mode=="press_pad":
            document=self.pad_path(measured,planned.rows,"place")
            prefix=()
            phase="approach"
        else:
            document=push_program(session["document"],measured,travel.requested_m,self.limits,planned_rows=planned.rows)
            prefix=tuple(PHASES[:4])
            phase="place"
        # Reserve the worst possible travel before installation. A crash must never renew it.
        session.update(reserved_m=planned.spent_after_m,stage="push_reserved")
        self.save(session)
        self.run(document,prefix,"press_push")
        session["active"]=dict(self.owner)
        before=self.observe("before_push")
        session.setdefault("before_push",before)
        session.update(stage="pushing",pending_push=before)
        self.save(session)
        q0=np.asarray(before["measured"])
        # Holds can drift. Do not act on a push planned from a materially different state.
        if not grip_ok(q0[7],mode) or np.linalg.norm(tool_centre(q0)-tool_centre(measured))>.002:
            raise StageError("place","push anchor drifted")
        try:
            after=self.pad_execute(before) if mode=="press_pad" else self.execute(phase,observation_id=before["observation_id"])
        except StageError as exc:
            session.update(stage="push_unverified",note=exc.status,assessment="unverified_timeout")
            self.save(session)
            raise
        o=self.observation(after)
        target=planned.rows[-1]
        est=predict_residual(target[:7],terminal_direction(np.vstack([measured,planned.rows])),
                             "held" if mode=="handle_held" else "empty",self.shaping.profile if self.shaping else None)
        assessment=classify_progress(self.observation(before),o,target,est,mode,self.visual(o) if self.visual else None)
        entry={"phase":"place","platform_phase":phase,"commanded_m":travel.requested_m,"actual_m":assessment.travel_m,
               "target":target.tolist(),"before_push":before,"after_push":after,"assessment":assessment.status}
        session["history"].append(entry)
        first=np.asarray(session["before_push"]["measured"])
        session.update(after_push=after,assessment=assessment.status,stage="push_assessed",
                       pressed_mm=1000*(tool_centre(first)[2]-tool_centre(o.state)[2]) if assessment.travel_m is not None else None)
        self.save(session)
        return assessment, after

    def pad_path(self, start: np.ndarray, rows: np.ndarray, logical_phase: str) -> dict:
        # Only the first stage is submitted. The service checks the actual approach facts.
        doc=move_program(start,rows[-1],self.limits)
        doc["source"]["logical_phase"]=logical_phase
        doc["segments"][0].update(points=rows.tolist(),frames=[0,len(rows)-1])
        return doc

    def pad_execute(self, sample: dict) -> dict:
        obs=self.observation(sample)
        if self.scene is not None:
            return self.execute("approach", observation_id=obs.observation_id)
        facts=self.phase_facts(obs) if self.phase_facts else None
        if not facts or set(facts)!=set(FACTS) or any(facts.get(k) is not v for k,v in REQUIREMENTS["approach"].items()):
            raise StageError("approach","missing or incompatible bound visual facts for empty pad")
        event=self.client.execute_until("approach",obs.run_id,obs.digest,
                                        expected_observation=obs.observation_id,facts=facts)
        return self.evidence(event)

    def unload_pad(self, session: dict, q: np.ndarray, anchor: SlotAnchor) -> dict:
        height=max(.008,anchor.surface_z+.005-lowest_tip(q,q[7],self.geometry))
        rotation=flange_pose(q[:7])[1]
        up=np.asarray(rise_rows(q[:7],np.array([0.,0.,height]),rotation,q[7],self.limits))
        validate_candidate(up,up,self.limits,self.geometry,Budget(q,q,"approach"))
        session.update(stage="unloading",unload_start=q.tolist(),clearance_z=anchor.surface_z+.003)
        self.save(session)
        before=self.run(self.pad_path(q,up,"unload"),(),"pad_unload")
        unloaded=self.pad_execute(before)
        end=np.asarray(unloaded["measured"])
        jaw=session["document"]["segments"][5]["points"][-1][7]
        target=np.r_[end[:7],jaw]
        before=self.run(self.pad_path(end,np.array([target]),"release"),(),"pad_release")
        obs=self.observation(before)
        decision=authorize_release(ReleaseEvidence(obs,anchor,None,True,q,session["clearance_z"],
                                    self.geometry,True),"press_pad")
        if not decision.allowed:
            raise StageError("release",decision.reason)
        # Position is already unloaded. Do not replay a possibly executed open on restart.
        session.update(stage="pad_open_pending",active=dict(self.owner),after_unload=unloaded)
        self.save(session)
        released=self.pad_execute(before)
        end=np.asarray(released["measured"])
        session.update(stage="pad_released",after_release=released)
        session["history"][-1]["after_release"]=released
        self.save(session)
        retract=release_program(session["document"],np.r_[end[:7],q[7]],self.limits,straight_up=True)
        rows=np.asarray(retract["segments"][-1]["points"])
        rows[:,7]=end[7]
        before=self.run(self.pad_path(end,rows,"retract"),(),"pad_retract")
        after=self.pad_execute(before)
        session.update(stage="carried",active=dict(self.owner),after_retract=after,measured=after["measured"],
                       run_id=after["run_id"],frames=self.observe("carried")["frames"])
        session["history"][-1]["after_retract"]=after
        return self.save(session)

    def press(self, depth_mm: float, *, here: bool = False) -> dict:
        session=self.prepare_press(depth_mm,"handle_held")
        anchor=self.slot(session)
        original=np.asarray(session["original_place"]["measured"])
        measured=self.client.arm_state()
        if np.linalg.norm((tool_centre(measured)-anchor.xyz)[:2])>.03:
            raise StageError("approach","outside slot approach")
        place=measured if here else original
        lead=None
        for _ in range(MAX_SIDEWAYS_MOVES):
            document=press_program(session["document"],measured,place,0.,self.limits,lead)
            self.save(session)
            approached=self.run(document,("approach",),"press")
            measured=np.asarray(approached["measured"])
            error=measured[:7]-place[:7]
            if np.max(abs(error)) <= math.radians(PRESS_TOLERANCE_DEG):
                break
            lead=error+np.clip(-error,-math.radians(PRESS_STEP_DEG),math.radians(PRESS_STEP_DEG))
        else:
            raise StageError("approach","did not reach where the handle was released")
        if np.linalg.norm((tool_centre(measured)-anchor.xyz)[:2]) > .004 or abs(tool_centre(measured)[2]-tool_centre(original)[2])>.004:
            raise StageError("grasp","outside measured regrasp corridor")
        gripped=self.execute("grasp",observation_id=approached["observation_id"])
        measured=np.asarray(gripped["measured"])
        if not grip_ok(measured[7],"handle_held"):
            raise StageError("grasp","grip_lost")
        return self.push(session,measured,depth_mm,anchor)

    def press_point(self, point: tuple[float,float,float], depth_mm: float, *, height_mm: float=20.,
                    tilt_deg: float=0.) -> dict:
        point=vector(point,3)
        if not math.isfinite(height_mm) or not 0 < height_mm <= 50 or not math.isfinite(tilt_deg) or abs(tilt_deg)>15:
            raise ValueError("invalid pad height or tilt")
        if depth_mm/1000 > height_mm/1000+self.max_intrusion_m:
            raise ValueError("requested travel exceeds gap plus allowed intrusion")
        if self.phase_facts is None:
            raise StageError('press-point','empty pad requires observation-bound stage facts')
        session=self.prepare_press(depth_mm,"press_pad")
        measured=self.client.arm_state()
        document=pad_program(measured,point,height_mm/1000,self.limits,tilt_deg=tilt_deg,
                             pad_half_width=self.geometry.pad_half_width)
        approach=np.asarray(document["segments"][0]["points"])
        validate_candidate(approach,approach,self.limits,self.geometry,Budget(measured,measured,"approach"))
        original_point=session.setdefault("pad_surface_anchor",point.tolist())
        if not np.allclose(original_point,point,rtol=0.,atol=1e-6):
            raise StageError("press-point","pad surface anchor changed")
        if np.linalg.norm((point-self.slot(session).xyz)[:2])>.05:
            raise StageError("press-point","outside original slot region")
        self.save(session)
        before=self.run(document,(),"press_point")
        step=self.pad_execute(before)
        q=np.asarray(step["measured"])
        anchor=SlotAnchor(tool_centre(approach[-1]),flange_pose(approach[-1,:7])[1],point[2],self.max_intrusion_m)
        return self.push(session,q,depth_mm,anchor)

    def let_go(self) -> dict:
        session=self.load()
        if session.get("stage") not in ("release_pending","released"):
            raise StageError("release","no verified release boundary")
        return self.carry()

    def move_to(self, target: np.ndarray, *, measured: np.ndarray | None = None) -> dict:
        """Move the arm to a target state (7 joints and the jaw) and stop there."""
        measured = self.client.arm_state() if measured is None else measured
        step = self.run(move_program(measured, target, self.limits), ("approach",), "move")
        self.stop_owned()
        error = np.asarray(step["measured"][:7], dtype=float) - np.asarray(target, dtype=float)[:7]
        self.record(
            "move", error_deg=[round(float(value), 2) for value in np.degrees(error)], jaw_mm=round(step["measured"][7] * 1000, 1)
        )
        return step

    def step(
        self,
        offset_mm: tuple[float, float, float],
        *,
        jaw_mm: float | None = None,
        tilt_deg: float = 0.0,
        yaw_deg: float = 0.0,
        name: str = "step",
        frames: bool = True,
    ) -> dict:
        """Move the tool by an offset in the base frame and save frames.

        For walking over a part with the wrist camera. The orientation is kept, tilted by
        ``tilt_deg`` about the jaw axis or turned by ``yaw_deg`` about the finger axis where the
        arm cannot reach further with the fingers as they are. The frames land in ``<name>_frames``.
        """
        measured = self.client.arm_state()
        _, rotation = flange_pose(measured[:7])
        if not name or Path(name).name != name or name in ('.','..'):
            raise ValueError('invalid step name')
        if abs(tilt_deg)>15 or abs(yaw_deg)>30 or np.linalg.norm(vector(offset_mm,3))>50:
            raise ValueError("step exceeds inspection budget")
        rotation = rotation @ turn("z", tilt_deg) @ turn("x", yaw_deg)
        target = tool_centre(measured) + np.asarray(offset_mm, dtype=float) / 1000.0
        reached, _, _ = solve_near(measured[:7], target - rotation @ TOOL_CENTER, rotation, self.limits, start=measured[:7])
        jaw = float(measured[7]) if jaw_mm is None else jaw_mm / 1000.0
        step = self.move_to(np.r_[reached, jaw],measured=measured)
        if frames:
            directory = self.workdir / f"{name}_frames"
            directory.mkdir(parents=True, exist_ok=True)
            for role in ("right", "head"):
                self.client.camera_frame(role, directory / f"observation.images.{role}.jpg")
            (directory / "observation.json").write_text(json.dumps({"state": step["measured"]}, indent=1))
            step["frames"] = str(directory)
        return step

    def go_start(self) -> dict:
        """Move the arm to the reference program's start."""
        return self.move_to(self.reference.start)

    def finish(self, reason: str) -> dict:
        """Submit the completion confirmations against fresh observations of the finished placement."""
        session = self.load()
        if session["stage"] != "carried":
            raise RuntimeError(f"finish needs a carried placement, not stage {session['stage']!r}")
        if session["active"]!=self.owner:
            raise StageError("finish","unknown_run")
        state=self.client.owned(self.owner["run_id"],self.owner["digest"])
        if state.get("closed"):
            raise StageError("finish","placement run already closed")
        for _ in range(4):
            self.client.owned(self.owner["run_id"],self.owner["digest"])
            kwargs = {}
            if self.scene is not None:
                if not self.phase_facts:
                    raise StageError("finish", "missing bound completion facts")
                kwargs["observed_facts"] = lambda pending: self.phase_facts(self.observation(self.evidence(pending)))
            state = self.client.confirm(reason,expected_run=self.owner["run_id"],digest=self.owner["digest"], **kwargs)
            if state is None or state.get("closed"):
                break
        if state is None:
            raise RuntimeError("the run ended before the placement was confirmed")
        outcome=state.get("task_outcome",state.get("outcome"))
        if not state.get("closed") or outcome!="success":
            raise StageError("finish","completion unverified")
        session.update(stage="finished", outcome=outcome, reason=state.get("reason"))
        return self.save(session)


def measured_gun(client: Client, workdir: Path, free: tuple[float, float], junction: tuple[float, float],
                 *, live_camera: HeadCamera | None = None) -> tuple[float, float, float]:
    """Gun pose from a fresh head frame and the two annotated handle points."""
    frame = client.camera_frame("head", workdir / "head.jpg")
    gray = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2GRAY)
    if live_camera is not None:
        if gray.shape != (480, 640):
            raise ValueError("registered head frame must be 640x480")
        return gun_frame(measure_gun(gray, free, junction, camera=live_camera))
    return gun_frame(measure_gun(gray, free, junction, camera=load_camera(), to_ep81=live_to_ep81, homography=load_homography()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--safety-config",type=Path,help="device limits in radians and calibrated fixture geometry")
    parser.add_argument("--tray-landmarks", type=Path, help="surveyed fixed points and four independent 58 mm rim corners")
    parser.add_argument("--feedforward",choices=("off","endpoint_offset","preload_return"),default="off")
    parser.add_argument("--release-evidence",type=Path,help="visual assessment bound to run, digest and observation")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pick", help="align above the gun, descend and close")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--gun-pose", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"), help="measured gun pose in the base frame")
    p.add_argument("--live-free", nargs=2, type=float, metavar=("U", "V"), help="handle free end in the head frame")
    p.add_argument("--live-junction", nargs=2, type=float, metavar=("U", "V"), help="handle end at the gun body in the head frame")
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--resume", action="store_true", help="the arm is already above the gun; skip the approach")
    p.add_argument("--tolerance-mm", type=float, default=TOLERANCE_MM)
    p.add_argument("--lead-mm", type=float, default=LEAD_MM)
    p = sub.add_parser("carry", help="lift, transfer, place, release and retract")
    p.add_argument("--workdir", type=Path, required=True)
    p = sub.add_parser("press", help="push a gun that was released above its slot down into it")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--depth-mm", type=float, required=True, help="how far to push the handle down from where it is gripped")
    p.add_argument("--here", action="store_true", help="the arm is already next to the handle; grip it where it is")
    p = sub.add_parser("press-point", help="press down on a point with the closed jaws")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--point", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="where the fingertips meet the surface, base frame")
    p.add_argument("--depth-mm", type=float, required=True)
    p.add_argument("--height-mm", type=float, default=20.0, help="how far above the point the pad stops before pushing")
    p.add_argument("--tilt-deg", type=float, default=0.0, help="lean the fingers about the jaw axis")
    p = sub.add_parser("let-go", help="open the jaws where the arm is and retract")
    p.add_argument("--workdir", type=Path, required=True)
    p = sub.add_parser("step", help="move the tool by an offset in the base frame, keeping its orientation, and save frames")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--offset-mm", nargs=3, type=float, required=True, metavar=("DX", "DY", "DZ"))
    p.add_argument("--jaw-mm", type=float, help="jaw opening to end at; keeps the current one by default")
    p.add_argument("--tilt-deg", type=float, default=0.0, help="tilt the fingers about the jaw axis")
    p.add_argument("--yaw-deg", type=float, default=0.0, help="turn the fingers about their own axis")
    p.add_argument("--name", default="step", help="the frames land in <name>_frames")
    p = sub.add_parser("move", help="move the arm to the reference program's start, or to where the session left it")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--to", choices=("start", "carried"), required=True)
    p = sub.add_parser("finish", help="confirm the finished placement")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--reason", required=True)
    args = parser.parse_args()
    options = {}
    if args.safety_config:
        cfg=json.loads(args.safety_config.read_text())
        geometry=Geometry(**cfg["geometry"])
        if args.tray_landmarks:
            registration = register_tray(load_camera(), **json.loads(args.tray_landmarks.read_text()))
            payload = PayloadEnvelope(geometry.payload_spheres) if geometry.payload_spheres else None
            if geometry.payload_spheres == (
                (0., .055, 0., .052), (0., 0., 0., .052), (0., -.060, 0., .060), (0., -.110, 0., .092)
            ):
                payload = PART_SPECS["body"].grasp.payload_envelope
            scene = TrayScene(
                registration, geometry.table_z, geometry.boxes, partitions=cfg.get("partitions", ()),
                slots=tuple((slot["status"], slot.get("box")) for slot in cfg.get("slots", ())),
                held_part=payload, revision=cfg.get("scene_revision", 0), link_radius=geometry.link_radius,
                pad_half_width=geometry.pad_half_width, clearance_m=geometry.clearance_m,
                near_contact=geometry.near_contact,
            )
            options["scene"] = scene
            geometry = scene.to_geometry()
        options.update(geometry=geometry,device_limits=np.asarray(cfg["device_limits_rad"]),
                       max_intrusion_m=cfg.get("max_intrusion_m",.002))
        if args.feedforward!="off":
            profile=fit_residual_profile(Sample(**s) for s in cfg["residual_samples"]) if "residual_samples" in cfg else None
            options["shaping"]=ShapingOptions(geometry,args.feedforward,profile,visual_lead_m=cfg.get("visual_lead_m",0.))
    elif args.tray_landmarks:
        parser.error("--tray-landmarks requires --safety-config")
    elif args.feedforward!="off":
        parser.error("feedforward requires --safety-config")
    if args.release_evidence:
        def visual(o: Observation) -> VisualCue | None:
            raw=json.loads(args.release_evidence.read_text())
            if raw.get("run_id")!=o.run_id or raw.get("digest")!=o.digest or raw.get("observation_id")!=o.observation_id:
                return None
            return VisualCue(o.observation_id,raw.get("supported") is True,raw.get("in_target") is True,
                             raw.get("object_moved"),float(raw["lateral_m"]),float(raw["yaw_rad"]))
        def facts(o: Observation) -> dict | None:
            raw=json.loads(args.release_evidence.read_text())
            if (raw.get("run_id"),raw.get("digest"),raw.get("observation_id"))!=(o.run_id,o.digest,o.observation_id):
                return None
            return raw.get("phase_facts")
        options.update(visual=visual,phase_facts=facts)
    client = Client(args.base)
    args.workdir.mkdir(parents=True,exist_ok=True)
    with (args.workdir/'session.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_command(args,parser,client,options)


def run_command(args,parser,client: Client,options: dict) -> None:
    try:
        if args.command == "pick":
            if args.gun_pose is not None:
                gun = tuple(args.gun_pose)
            elif args.live_free is not None and args.live_junction is not None:
                scene = options.get("scene")
                gun = measured_gun(client, args.workdir, tuple(args.live_free), tuple(args.live_junction),
                                   live_camera=scene.registration.live_camera if scene else None)
            else:
                parser.error("give --gun-pose, or --live-free and --live-junction")
            driver = PickPlace(client, args.workdir, reference=args.reference, tolerance_mm=args.tolerance_mm, lead_mm=args.lead_mm, **options)
            session = driver.pick(gun, resume=args.resume)
        else:
            driver = PickPlace(client, args.workdir, **options)
            if args.command == "carry":
                session = driver.carry()
            elif args.command == "press-point":
                session = driver.press_point(tuple(args.point), args.depth_mm, height_mm=args.height_mm, tilt_deg=args.tilt_deg)
            elif args.command == "let-go":
                session = driver.let_go()
            elif args.command == "step":
                session = driver.step(tuple(args.offset_mm), jaw_mm=args.jaw_mm, tilt_deg=args.tilt_deg, yaw_deg=args.yaw_deg, name=args.name)
            elif args.command == "move":
                target = driver.reference.start if args.to == "start" else np.asarray(driver.load()["measured"], dtype=float)
                session = driver.move_to(target)
            elif args.command == "press":
                session = driver.press(args.depth_mm, here=args.here)
            else:
                session = driver.finish(args.reason)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"stopped: {exc}")
    print(json.dumps({k: v for k, v in session.items() if k != "document"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
