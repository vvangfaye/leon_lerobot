"""Check the programs that continue from a measured state against the runtime's start and jaw rules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, PHASES, CodeProgram

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import flange_pose  # noqa: E402
from gun_pose import GUN_POSES, gun_frame, load_gun_poses  # noqa: E402
from plan_pick_place import plan  # noqa: E402
from stage_program import (  # noqa: E402
    POSITION_JAW_TOLERANCE,
    START_JAW_TOLERANCE,
    continue_from,
    hold_program,
)

REFERENCE = BODY_PROGRAM.with_name("body.ep81.json")
pytestmark = pytest.mark.skipif(
    not REFERENCE.exists() or not GUN_POSES.exists(), reason="EP81 program or measured gun poses are missing"
)
TAIL = ("lift", "transfer", "place", "release", "retract")


@pytest.fixture(scope="module")
def planned() -> dict:
    program = CodeProgram.load(REFERENCE)
    poses = load_gun_poses()
    document, _ = plan(program, gun_frame(poses["ep81"]), gun_frame(poses["live"]), start=program.start[:7])
    return document


def segment(document: dict, phase: str) -> np.ndarray:
    return np.array(next(row for row in document["segments"] if row["phase"] == phase)["points"], dtype=float)


def measured_after(document: dict, phase: str, jaw: float) -> np.ndarray:
    """The state the arm is in once ``phase`` has run: its last point with the jaw the hardware reads."""
    state = segment(document, phase)[-1].copy()
    state[7] = jaw
    return state


def test_resume_grasp_closes_in_place_at_the_measured_joints(planned) -> None:
    state = measured_after(planned, "grasp", 0.0697)  # the jaws stood open at the grasp height
    program, summary = continue_from(planned, state, "grasp")
    assert program["start"] == pytest.approx(state.tolist())
    assert np.allclose(segment(program, "approach")[0], state)
    closing = segment(program, "grasp")
    assert len(closing) == 24
    assert np.allclose(closing[:, :7], state[:7])
    assert np.all(np.diff(closing[:, 7]) < 0)
    assert abs(closing[0, 7] - 0.0697) < 1e-3
    assert closing[-1, 7] == pytest.approx(float(segment(planned, "grasp")[-1, 7]))
    for phase in TAIL:
        assert np.array_equal(segment(program, phase), segment(planned, phase))
    assert summary["held_phases"] == ["approach"]


def test_resume_transfer_holds_the_earlier_phases(planned) -> None:
    state = measured_after(planned, "lift", 0.0395)  # the physical jaw on the handle
    bite = float(segment(planned, "grasp")[-1, 7])
    program, summary = continue_from(planned, state, "transfer")
    for phase, jaw in (("approach", 0.0395), ("grasp", bite), ("lift", bite)):
        rows = segment(program, phase)
        assert len(rows) == 1
        assert np.allclose(rows[0, :7], state[:7])
        assert rows[0, 7] == pytest.approx(jaw)
    for phase in ("transfer", "place", "release", "retract"):
        assert np.array_equal(segment(program, phase), segment(planned, phase))
    assert summary["held_phases"] == ["approach", "grasp", "lift"]


def test_resume_place_offset_shifts_the_tool_along_its_z(planned) -> None:
    state = measured_after(planned, "transfer", 0.0395)
    program, summary = continue_from(planned, state, "place", place_offset=0.0027)
    place, planned_place = segment(program, "place"), segment(planned, "place")
    assert len(place) == len(planned_place)
    old_end, old_rotation = flange_pose(planned_place[-1, :7])
    new_end, new_rotation = flange_pose(place[-1, :7])
    shift = new_end - old_end
    # Away from the +z finger, with the same tool orientation.
    assert float(shift @ new_rotation[:, 2]) == pytest.approx(-0.0027, abs=1e-5)
    assert np.linalg.norm(shift) == pytest.approx(0.0027, abs=1e-4)
    assert np.allclose(new_rotation, old_rotation, atol=1e-6)
    assert np.allclose(segment(program, "release")[0, :7], place[-1, :7])
    # The retract rises by the same amounts above the new place end.
    for row, planned_row in zip(segment(program, "retract"), segment(planned, "retract"), strict=True):
        assert np.allclose(flange_pose(row[:7])[0] - new_end, flange_pose(planned_row[:7])[0] - old_end, atol=2e-4)
    assert summary["held_phases"] == ["approach", "grasp", "lift", "transfer"]


def test_resume_release_opens_in_place_and_resume_retract_holds(planned) -> None:
    state = measured_after(planned, "place", 0.0395)
    program, _ = continue_from(planned, state, "release")
    release = segment(program, "release")
    assert np.allclose(release[:, :7], state[:7])
    assert release[-1, 7] == pytest.approx(0.06)
    assert np.array_equal(segment(program, "retract"), segment(planned, "retract"))

    opened = measured_after(planned, "release", 0.0598)
    program, summary = continue_from(planned, opened, "retract")
    for phase in ("approach", "grasp", "lift", "transfer", "place", "release", "retract"):
        rows = segment(program, phase)
        assert len(rows) == 1
        assert np.allclose(rows[0, :7], opened[:7])
    # The release still has to open by more than 5 mm, so it opens a little further.
    assert segment(program, "release")[0, 7] == pytest.approx(0.0698)
    assert segment(program, "retract")[0, 7] == pytest.approx(0.0698)
    assert summary["held_phases"] == ["approach", "grasp", "lift", "transfer", "place", "release"]
    with pytest.raises(ValueError):
        continue_from(planned, np.r_[opened[:7], 0.068], "retract")


@pytest.mark.parametrize("resume_at", ["grasp", "lift", "transfer", "place", "release", "retract"])
def test_start_and_approach_jaw_follow_the_measured_jaw(planned, resume_at) -> None:
    index = PHASES.index(resume_at)
    # Resuming the grasp means the arm is at the grasp height with the jaws open, as after the
    # descent of a planned approach; every other phase resumes from the end of the previous one.
    state = measured_after(planned, "grasp" if resume_at == "grasp" else PHASES[index - 1], 0.0395)
    program, _ = continue_from(planned, state, resume_at)
    # The runtime starts a run only within 5 mm of the start jaw, and checks the approach's jaw within 2 mm.
    assert abs(program["start"][7] - state[7]) <= START_JAW_TOLERANCE
    assert abs(segment(program, "approach")[0, 7] - state[7]) <= POSITION_JAW_TOLERANCE
    # Every earlier phase is a hold at the measured joints.
    for row in program["segments"][:index]:
        assert np.allclose(np.array(row["points"])[0, :7], state[:7])


def test_hold_program_only_moves_the_jaws() -> None:
    state = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0598])
    program, summary = hold_program(state, hold_jaw=0.050, release_jaw=0.060)
    jaws = [row["points"][0][7] for row in program["segments"]]
    assert jaws == [0.0598, 0.050, 0.050, 0.050, 0.050, 0.060, 0.060]
    assert all(np.allclose(np.array(row["points"])[0, :7], state[:7]) for row in program["segments"])
    assert summary["largest_joint_step_deg"] == 0.0
    with pytest.raises(ValueError):
        hold_program(state, hold_jaw=0.056, release_jaw=0.060)  # opens by 4 mm
    with pytest.raises(ValueError):
        hold_program(state, hold_jaw=0.050, release_jaw=0.075)  # beyond the 70 mm limit


def test_resuming_the_approach_is_left_to_the_planner(planned) -> None:
    with pytest.raises(ValueError):
        continue_from(planned, measured_after(planned, "approach", 0.064), "approach")
