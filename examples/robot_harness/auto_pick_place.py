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
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from inference_platform.code_policy import JOINT_LIMITS, PHASES, CodeProgram, checked_limits

HARNESS = Path(__file__).resolve().parent
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import TOOL_CENTER, flange_pose, smoothstep, solve_near  # noqa: E402
from drive_harness import BASE, Client, install, next_phase  # noqa: E402
from gun_pose import gun_frame, load_gun_poses, measure as measure_gun  # noqa: E402
from head_camera import load as load_camera  # noqa: E402
from live_registration import load_homography, live_to_ep81  # noqa: E402
from plan_pick_place import (  # noqa: E402
    SURVEY,
    grasp_frame,
    lateral_program,
    plan,
    plan_from_survey,
    shift_gun,
    survey_program,
)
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


def resume_phase(measured: np.ndarray, document: dict) -> str:
    """The phase to continue with when a run ended: the one after the last phase the arm finished.

    The harness verifies the end of every code phase against the commanded joints (within 0.8
    degrees) and aborts the run when the arm does not get there. The arm then stands at the end of
    that phase, so the continuation starts with the next one. A run that ended at the place pose
    resumes at the release, which opens the jaws in place and is followed by the planned retract.
    """
    measured = np.asarray(measured, dtype=float)
    planned = {row["phase"]: np.asarray(row["points"], dtype=float) for row in document["segments"]}
    reached = [
        phase
        for phase in PHASES[1:]
        if np.max(np.abs(planned[phase][-1, :7] - measured[:7])) <= math.radians(REACHED_DEG)
    ]
    if not reached:
        raise RuntimeError("the arm is not at the end of any planned phase")
    if reached[-1] == PHASES[-1]:
        raise RuntimeError("the arm is at the end of the retract; there is nothing left to carry")
    return "release" if reached[-1] in ("place", "release") else PHASES[PHASES.index(reached[-1]) + 1]


def release_program(document: dict, measured: np.ndarray, limits: np.ndarray) -> dict:
    """A program that opens the jaws where the arm is and then makes the planned retract.

    A run that the harness aborted at the end of the place leaves the arm there with the jaws
    closed, off the planned pose by more than the 0.8 degrees a release at the planned pose would
    be verified against. The earlier phases hold the measured joints, the release opens the jaws
    there, and the retract is re-solved from there, keeping its planned motion.
    """
    measured = np.asarray(measured, dtype=float)
    joints, jaw_now = measured[:7], float(measured[7])
    if not 0.0 <= jaw_now <= MAX_JAW:
        raise ValueError("the measured jaw is outside the Code Policy range")
    planned = {row["phase"]: np.asarray(row["points"], dtype=float) for row in document["segments"]}
    holding_jaw = float(planned["grasp"][-1, 7])
    release_jaw = min(MAX_JAW, max(float(planned["release"][-1, 7]), jaw_now + 0.006))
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
    measured = np.asarray(measured, dtype=float)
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
    target = np.asarray(target, dtype=float)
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
    ) -> None:
        self.client, self.workdir = client, Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.reference = CodeProgram.load(reference)
        self.limits = checked_limits(JOINT_LIMITS)
        self.tolerance_mm, self.lead_mm = tolerance_mm, lead_mm
        self.timeout, self.duration, self.settle = timeout, duration, settle
        self.session_path = self.workdir / "session.json"

    # -- bookkeeping ---------------------------------------------------------------------

    def load(self) -> dict:
        return json.loads(self.session_path.read_text())

    def save(self, session: dict) -> dict:
        self.session_path.write_text(json.dumps(session, indent=1, ensure_ascii=False))
        return session

    def record(self, step: str, **fields) -> None:
        print(step, json.dumps(fields, ensure_ascii=False), flush=True)

    # -- one program on the harness ------------------------------------------------------

    def execute(self, phase: str) -> None:
        """Run one phase of the open run.

        A phase can take longer than the driver's first wait for it (the approach takes about 8 s),
        and the runtime discards a decision when the wrist image changed just before acting; both
        are retried against the newest observation.
        """
        expected = next_phase((self.client.harness() or {}).get("policy_chunks", 0))
        if expected != phase:
            raise RuntimeError(f"the harness expects {expected}, not {phase}")
        if self.client.run_phase(phase, f"auto pick-and-place: {phase}", settle=60.0):
            return
        state = self.client.harness() or {}
        if state.get("closed") or next_phase(state.get("policy_chunks", 0)) == phase:
            raise RuntimeError(f"{phase} was not executed")

    def run(self, document: dict, phases: tuple[str, ...], name: str) -> dict:
        """Install a program, start a run on it, execute its phases and return the new observation."""
        path = self.workdir / f"{name}.json"
        check(document, self.limits, path)
        state = self.client.harness()
        if state is not None and not state.get("closed"):
            self.client.post("/api/harness/stop", {"run_id": state["run_id"]})
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            state = self.client.harness()
            if state is None or state.get("closed"):
                break
            time.sleep(0.2)
        install(path)
        if not self.client.start(timeout=self.timeout, duration=self.duration):
            raise RuntimeError(f"the harness did not start a run on {path.name}")
        for phase in phases:
            self.execute(phase)
        return self.observe(name)

    def observe(self, name: str) -> dict:
        """Save the frames of the pending observation and read the arm."""
        observation = self.client.wait_pending()
        if observation is None:
            raise RuntimeError(f"no observation after {name}")
        time.sleep(self.settle)  # the arm keeps settling for a moment after a phase
        frames = self.workdir / f"{name}_frames"
        self.client.save_frames(observation, frames)
        return {
            "frames": str(frames),
            "measured": self.client.arm_state().tolist(),
            "run_id": observation["run_id"],
        }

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
            planned, _ = plan(self.reference, gun_demo, gun, start=self.reference.start[:7], limits=self.limits)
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
            open_jaw=OPEN_JAW, limits=self.limits,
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
            document, _ = plan_from_survey(
                self.reference, gun_demo, target, current=step["measured"][:7], jaw_now=step["measured"][7],
                open_jaw=step["measured"][7], survey=0.0, limits=self.limits,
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
        return self.save({
            "stage": "closed", "gun": list(gun), "document": document, "measured": step["measured"],
            "frames": step["frames"], "run_id": step["run_id"],
            "note": "confirm the closed jaws, then run carry",
        })

    def carry(self) -> dict:
        """Lift, transfer, place, release and retract, then stop for the placement to be confirmed."""
        session = self.load()
        if session["stage"] != "closed":
            raise RuntimeError(f"carry needs a closed grasp, not stage {session['stage']!r}")
        state = self.client.harness()
        phases = ("lift", "transfer", "place", "release", "retract")
        expected = next_phase(state.get("policy_chunks", 0)) if state is not None and not state.get("closed") else None
        if expected in phases:
            # The run that closed the jaws is still open: go on with the phase it expects.
            for phase in phases[phases.index(expected) :]:
                self.execute(phase)
            step = self.observe("carried")
        else:
            # The run ended, at the closed jaws or at the end of a phase the harness could not
            # verify: continue from the measured state, with the phase after the last finished one.
            measured = self.client.arm_state()
            resume_at = resume_phase(measured, session["document"])
            if resume_at == "release":
                # The planned release only opens at the planned place pose; this one opens where the arm is.
                document = release_program(session["document"], measured, self.limits)
                self.record("resuming", resume_at=resume_at)
            else:
                document, summary = continue_from(session["document"], measured, resume_at, limits=self.limits)
                self.record("resuming", resume_at=resume_at, largest_joint_step_deg=summary["largest_joint_step_deg"])
            step = self.run(document, ("approach", "grasp", *phases), "carry")
            session["document"] = document
        session.update(stage="carried", measured=step["measured"], frames=step["frames"], run_id=step["run_id"])
        session["note"] = "confirm the placement in the frames, then run finish"
        return self.save(session)

    def press(self, depth_mm: float, *, here: bool = False) -> dict:
        """Push a gun that was released above its slot down into it, then stop for the placement to be confirmed.

        The arm stops short of what it is commanded, and the harness aborts a run whose phase does
        not end within 0.8 degrees of its target. The way back down to the handle is therefore
        repeated, with a lead that keeps the last step small enough for the harness to accept it,
        until the tool is where the handle was released; only then do the jaws close. With ``here``
        the arm is already next to the handle and the jaws close where it is.

        The push and the release are separate runs: whatever the push ends at, the jaws open there
        and the arm makes the planned retract from there.
        """
        session = self.load()
        if session["stage"] != "carried":
            raise RuntimeError(f"press needs a carried placement, not stage {session['stage']!r}")
        place = phase_end_state(session["run_id"], "place")
        lead = None
        for attempt in range(1, MAX_SIDEWAYS_MOVES + 1):
            measured = self.client.arm_state()
            if here:
                place = measured[:7]
                document = press_program(session["document"], measured, measured, depth_mm / 1000.0, self.limits)
            else:
                document = press_program(session["document"], measured, place, depth_mm / 1000.0, self.limits, lead=lead)
            try:
                step = self.run(document, ("approach",), "press")
            except RuntimeError as exc:
                self.record("press approach", attempt=attempt, aborted=str(exc))
                continue
            error = np.asarray(step["measured"][:7], dtype=float) - place[:7]
            self.record(
                "press approach", attempt=attempt, error_deg=[round(float(value), 2) for value in np.degrees(error)],
                jaw_mm=round(step["measured"][7] * 1000, 1),
            )
            if here or np.max(np.abs(error)) <= math.radians(PRESS_TOLERANCE_DEG):
                break
            # Command a step of at most PRESS_STEP_DEG from where the arm is, towards the release pose.
            lead = error + np.clip(-error, -math.radians(PRESS_STEP_DEG), math.radians(PRESS_STEP_DEG))
        else:
            raise RuntimeError("the tool did not get back to where the handle was released")

        grip = np.asarray(document["segments"][2]["points"][0][:7], dtype=float)  # the lift holds the grip pose
        try:
            for phase in ("grasp", "lift", "transfer", "place"):  # on the run that came down to the handle
                self.execute(phase)
            aborted = None
        except RuntimeError as exc:
            # The gun reached the bottom of its slot, or the arm stopped short: the harness aborted
            # the run with the jaws closed on the handle.
            aborted = str(exc)
        measured = self.client.arm_state()
        pressed = (flange_pose(grip)[0][2] - flange_pose(measured[:7])[0][2]) * 1000.0
        self.record("push", commanded_mm=depth_mm, pushed_mm=round(pressed, 1), jaw_mm=round(measured[7] * 1000, 1), aborted=aborted)
        document = release_program(session["document"], measured, self.limits)
        step = self.run(document, tuple(PHASES), "press_release")
        note = "confirm the placement in the frames, then run finish"
        if aborted or pressed < depth_mm - 1.0:
            note = f"the push moved the handle {pressed:.1f} mm of {depth_mm:.0f} mm; confirm the placement, then run finish or press again"
        session.update(
            stage="carried", measured=step["measured"], frames=step["frames"], run_id=step["run_id"],
            pressed_mm=session.get("pressed_mm", 0.0) + pressed, note=note,
        )
        return self.save(session)

    def move_to(self, target: np.ndarray) -> dict:
        """Move the arm to a target state (7 joints and the jaw) and stop there."""
        measured = self.client.arm_state()
        step = self.run(move_program(measured, target, self.limits), ("approach",), "move")
        self.client.post("/api/harness/stop", {"run_id": step["run_id"]})
        error = np.asarray(step["measured"][:7], dtype=float) - np.asarray(target, dtype=float)[:7]
        self.record(
            "move", error_deg=[round(float(value), 2) for value in np.degrees(error)], jaw_mm=round(step["measured"][7] * 1000, 1)
        )
        return step

    def go_start(self) -> dict:
        """Move the arm to the reference program's start."""
        return self.move_to(self.reference.start)

    def finish(self, reason: str) -> dict:
        """Submit the completion confirmations against fresh observations of the finished placement."""
        session = self.load()
        if session["stage"] != "carried":
            raise RuntimeError(f"finish needs a carried placement, not stage {session['stage']!r}")
        state = self.client.harness()
        if state is None or state.get("closed"):
            # The run ended: confirm on a run that only holds the pose, with the jaws opening once.
            measured = self.client.arm_state()
            document, _ = hold_program(measured, hold_jaw=measured[7], release_jaw=min(0.07, measured[7] + 0.006))
            self.run(document, ("approach", "grasp", "lift", "transfer", "place", "release", "retract"), "hold")
        for _ in range(4):
            state = self.client.confirm(reason)
            if state is None or state.get("closed"):
                break
        if state is None:
            raise RuntimeError("the run ended before the placement was confirmed")
        session.update(stage="finished", outcome=state.get("outcome"), reason=state.get("reason"))
        return self.save(session)


def measured_gun(client: Client, workdir: Path, free: tuple[float, float], junction: tuple[float, float]) -> tuple[float, float, float]:
    """Gun pose from a fresh head frame and the two annotated handle points."""
    frame = client.camera_frame("head", workdir / "head.jpg")
    gray = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2GRAY)
    return gun_frame(measure_gun(gray, free, junction, camera=load_camera(), to_ep81=live_to_ep81, homography=load_homography()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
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
    p = sub.add_parser("move", help="move the arm to the reference program's start, or to where the session left it")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--to", choices=("start", "carried"), required=True)
    p = sub.add_parser("finish", help="confirm the finished placement")
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--reason", required=True)
    args = parser.parse_args()
    client = Client(args.base)
    try:
        if args.command == "pick":
            if args.gun_pose is not None:
                gun = tuple(args.gun_pose)
            elif args.live_free is not None and args.live_junction is not None:
                gun = measured_gun(client, args.workdir, tuple(args.live_free), tuple(args.live_junction))
            else:
                parser.error("give --gun-pose, or --live-free and --live-junction")
            driver = PickPlace(client, args.workdir, reference=args.reference, tolerance_mm=args.tolerance_mm, lead_mm=args.lead_mm)
            session = driver.pick(gun, resume=args.resume)
        else:
            driver = PickPlace(client, args.workdir)
            if args.command == "carry":
                session = driver.carry()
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
