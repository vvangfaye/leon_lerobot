"""Build a Code Policy program that continues from the arm's measured state.

A run that stops between phases (an expired decision window, a decision the runtime discards as
stale) cannot be resumed with the program that was running. The runtime starts a run only when the
arm is at the program's start (joints within 2 degrees, jaw within 5 mm), and it verifies the jaw
position at the end of the approach, release and retract phases (within 2 mm). The Code Policy
itself requires lift, transfer, place and retract to keep the previous phase's jaw and the release
to open in place by more than 5 mm.

This module builds a program whose start is the measured state, whose earlier phases hold still,
and which then continues with the phases of a planned program. ``plan_pick_place.plan_from_survey``
is the same idea for the approach itself.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from inference_platform.code_policy import JOINT_LIMITS, PHASES, CodeProgram, checked_limits

HARNESS = Path(__file__).resolve().parent
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from residual_model import Budget, Geometry, validate_candidate  # noqa: E402
from adapt_code_policy import flange_pose, smoothstep, solve_near  # noqa: E402

MAX_JAW = 0.07
START_JAW_TOLERANCE = 0.005  # runtime: measured jaw against the program's start
POSITION_JAW_TOLERANCE = 0.002  # runtime: measured jaw against the target of approach, release, retract
RELEASE_OPENING = 0.005  # Code Policy: the release must open by more than this
RESUMABLE = PHASES[1:]  # the approach is resumed with plan_pick_place.plan_from_survey


def _hold(phase: str, joints: np.ndarray, jaw: float) -> dict:
    return {"phase": phase, "frames": [0, 0], "points": [[*np.asarray(joints, dtype=float).tolist(), float(jaw)]]}


def _segment(phase: str, rows: np.ndarray) -> dict:
    return {"phase": phase, "frames": [0, len(rows) - 1], "points": np.asarray(rows, dtype=float).tolist()}


def check(document: dict, limits: np.ndarray | None = None, path: Path | None = None) -> CodeProgram:
    """Write the document, load it as a Code Policy and validate it against the device limits."""
    actual = checked_limits(JOINT_LIMITS if limits is None else np.asarray(limits, dtype=float))
    text = json.dumps(document, indent=1, allow_nan=False)
    if path is None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.json"
            path.write_text(text)
            program = CodeProgram.load(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        program = CodeProgram.load(path)
    program.validate_device(actual)
    return program


def _largest_step(segments: list[dict], start: np.ndarray) -> float:
    anchor = np.asarray(start, dtype=float)[:7]
    largest = 0.0
    for segment in segments:
        rows = np.asarray(segment["points"], dtype=float)
        largest = max(largest, float(np.max(np.abs(np.diff(np.vstack([anchor, rows[:, :7]]), axis=0)))))
        anchor = rows[-1, :7]
    return float(np.degrees(largest))


def continue_from(
    document: dict,
    measured: np.ndarray,
    resume_at: str,
    *,
    place_offset: float = 0.0,
    limits: np.ndarray | None = None,
    source: dict | None = None,
    geometry: Geometry | None = None,
) -> tuple[dict, dict]:
    """Continue a planned program from the measured state (7 joints and the jaw).

    ``document`` is a full planned program; its phases from ``resume_at`` on are kept, the earlier
    ones become holds. The approach hold keeps the measured jaw so that the runtime's jaw check
    passes; the other holds keep the planned holding jaw, so a held gun stays squeezed. With
    ``resume_at="grasp"`` the jaws close in place at the measured joints. With
    ``resume_at="place"`` and a non-zero ``place_offset`` (metres) the place and retract paths are
    shifted along the tool's z axis, away from the +z finger, to compensate a gun that sat closer
    to that finger when it was grasped.
    """
    if resume_at not in RESUMABLE:
        raise ValueError(f"resume_at must be one of {RESUMABLE}")
    actual = checked_limits(JOINT_LIMITS if limits is None else np.asarray(limits, dtype=float))
    measured = np.asarray(measured, dtype=float)
    joints, jaw_now = measured[:7].copy(), float(measured[7])
    if not 0.0 <= jaw_now <= MAX_JAW:
        raise ValueError("the measured jaw is outside the Code Policy range")
    planned = {row["phase"]: np.array(row["points"], dtype=float) for row in document["segments"]}
    holding_jaw = float(planned["grasp"][-1, 7])
    index = PHASES.index(resume_at)
    segments = [_hold("approach", joints, jaw_now)]
    for phase in PHASES[1:index]:
        if phase != "release":  # a resumed retract gets its own release hold below
            segments.append(_hold(phase, joints, holding_jaw))

    tail = PHASES[index + 1:]
    if resume_at == "grasp":
        grasp = planned["grasp"]
        # The planned grasp is a descent followed by the closing. The closing is everything at the
        # final joints, minus the descent's last row when that row already sits at those joints.
        first = int(np.argmax(np.all(np.isclose(grasp[:, :7], grasp[-1, :7], atol=1e-9), axis=1)))
        if first > 0 and abs(grasp[first, 7] - grasp[first - 1, 7]) < 1e-12:
            first += 1
        closing_rows = grasp[first:]
        count = len(closing_rows)
        ramp = [jaw_now + (holding_jaw - jaw_now) * smoothstep((i + 1) / count) for i in range(count)]
        segments.append(_segment("grasp", np.array([np.r_[joints, jaw] for jaw in ramp])))
    elif resume_at == "place" and place_offset:
        place, retract = planned["place"], planned["retract"]
        previous = joints.copy()
        rows = []
        for row in place:
            position, rotation = flange_pose(row[:7])
            previous, _, _ = solve_near(previous, position + rotation @ np.array([0.0, 0.0, -place_offset]), rotation, actual, start=previous)
            rows.append(np.r_[previous, row[7]])
        shifted = np.array(rows)
        old_end, _ = flange_pose(place[-1, :7])
        new_end, _ = flange_pose(shifted[-1, :7])
        previous = shifted[-1, :7].copy()
        rows = []
        for row in retract:
            position, rotation = flange_pose(row[:7])
            previous, _, _ = solve_near(previous, new_end + (position - old_end), rotation, actual, start=previous)
            rows.append(np.r_[previous, row[7]])
        planned["place"] = shifted
        planned["retract"] = np.array(rows)
        planned["release"] = np.array([np.r_[shifted[-1, :7], planned["release"][-1, 7]]])
        segments.append(_segment("place", planned["place"]))
    elif resume_at == "retract":
        # The jaws are already open. The release still has to open by more than 5 mm, so it opens
        # a little further, and the retract holds.
        release_jaw = jaw_now + 0.01
        if release_jaw > MAX_JAW:
            raise ValueError("the jaws are already open; nothing to hold")
        segments.append(_hold("release", joints, release_jaw))
        segments.append(_hold("retract", joints, release_jaw))
        tail = ()
    else:
        segments.append(_segment(resume_at, planned[resume_at]))
    for phase in tail:
        segments.append(_segment(phase, planned[phase]))

    program = {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {
            **(source or {}),
            "layout": "planned",
            "resumed_from_measured_state": True,
            "resume_at": resume_at,
            "place_offset_m": place_offset,
            "method": "holds at the measured state, then the planned phases",
        },
        "segments": segments,
    }
    if geometry is not None:
        anchor = measured
        for segment in segments:
            rows = np.asarray(segment["points"])
            validate_candidate(rows, rows, actual, geometry, Budget(anchor, anchor, segment["phase"]))
            anchor = rows[-1]
    check(program, actual)
    summary = {
        "resume_at": resume_at,
        "held_phases": [segment["phase"] for segment in segments[:index]],
        "largest_joint_step_deg": _largest_step(segments, joints),
        "points": int(sum(len(segment["points"]) for segment in segments)),
    }
    return program, summary


def hold_program(
    measured: np.ndarray, *, hold_jaw: float, release_jaw: float, source: dict | None = None
) -> tuple[dict, dict]:
    """A program that only holds the measured pose, to confirm a finished task.

    The jaws move from the measured opening to ``hold_jaw`` and back to ``release_jaw`` in place;
    the arm does not move. The release must open by more than 5 mm and stay within 70 mm.
    """
    measured = np.asarray(measured, dtype=float)
    joints, jaw_now = measured[:7].copy(), float(measured[7])
    if not hold_jaw + RELEASE_OPENING < release_jaw <= MAX_JAW:
        raise ValueError("the release must open by more than 5 mm and stay within 70 mm")
    if abs(jaw_now - hold_jaw) > 1.0 or abs(jaw_now - release_jaw) > 1.0:
        raise ValueError("the jaw targets must be plausible openings")
    segments = [_hold("approach", joints, jaw_now)]
    for phase in ("grasp", "lift", "transfer", "place"):
        segments.append(_hold(phase, joints, hold_jaw))
    for phase in ("release", "retract"):
        segments.append(_hold(phase, joints, release_jaw))
    program = {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": [*joints.tolist(), jaw_now],
        "source": {**(source or {}), "layout": "verification", "method": "hold at the measured state"},
        "segments": segments,
    }
    check(program)
    return program, {"largest_joint_step_deg": 0.0, "points": 7}
