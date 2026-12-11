"""Check the dedicated pick-and-place planner and the 6-DoF warp against the EP81 program."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, CodeProgram, checked_limits

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import TOOL_CENTER, flange_pose, solve_near, solve_targets, warp_targets, yaw_frame  # noqa: E402
from gun_pose import GUN_POSES, ORIGIN_FROM_FREE, gun_frame, load_gun_poses  # noqa: E402
from plan_pick_place import (  # noqa: E402
    GRASP_FROM_FREE,
    OPEN,
    RADIUS,
    SURVEY,
    TABLE_Z,
    above_seed,
    grasp_frame,
    lateral_program,
    main,
    plan,
    plan_from_survey,
    survey_program,
)

REFERENCE = BODY_PROGRAM.with_name("body.ep81.json")
pytestmark = pytest.mark.skipif(
    not REFERENCE.exists() or not GUN_POSES.exists(), reason="EP81 program or measured gun poses are missing"
)
LIMITS = checked_limits(JOINT_LIMITS)
GUN_Z = TABLE_Z + RADIUS


def stage(program: CodeProgram, phase: str) -> np.ndarray:
    return next(segment for segment in program.segments if segment.phase == phase).points


def tool_centre(row: np.ndarray) -> np.ndarray:
    position, rotation = flange_pose(row[:7])
    return position + rotation @ TOOL_CENTER


def held_gun(grasp_position: np.ndarray, grasp_rotation: np.ndarray, gun) -> tuple[np.ndarray, np.ndarray]:
    """The gun's pose relative to the flange when the flange holds it at the grasp."""
    gun_rotation, gun_origin = yaw_frame(gun, GUN_Z)
    return grasp_rotation.T @ gun_rotation, grasp_rotation.T @ (gun_origin - grasp_position)


def gun_at(flange_position: np.ndarray, flange_rotation: np.ndarray, relative) -> tuple[np.ndarray, np.ndarray]:
    gun_rotation, offset = relative
    return flange_rotation @ gun_rotation, flange_position + flange_rotation @ offset


@pytest.fixture(scope="module")
def program() -> CodeProgram:
    return CodeProgram.load(REFERENCE)


@pytest.fixture(scope="module")
def guns() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    poses = load_gun_poses()
    return gun_frame(poses["ep81"]), gun_frame(poses["live"])


@pytest.fixture(scope="module")
def planned(program, guns):
    return plan(program, guns[0], guns[1], start=program.start[:7])


def load_valid(document: dict, path: Path) -> CodeProgram:
    path.write_text(json.dumps(document, allow_nan=False))
    loaded = CodeProgram.load(path)
    loaded.validate_device(LIMITS)
    return loaded


def test_identity_warp_reproduces_the_ep81_program(program, guns) -> None:
    gun_demo = guns[0]
    p_g, R_g = flange_pose(stage(program, "grasp")[-1, :7])
    targets, info = warp_targets(program, p_g, R_g, gun_demo, gun_demo)
    for segment in program.segments:
        for (position, rotation, jaw), point in zip(targets[segment.phase], segment.points, strict=True):
            expected_position, expected_rotation = flange_pose(point[:7])
            assert np.allclose(position, expected_position, atol=1e-9)
            assert np.allclose(rotation, expected_rotation, atol=1e-9)
            assert jaw == point[7]
    assert info["grasp_warp_rotation_deg"] < 1e-6
    assert info["place_warp_rotation_deg"] < 1e-6


def test_warp_lands_the_gun_where_ep81_did(program, guns) -> None:
    gun_demo, gun_live = guns
    p_g0, R_g0 = flange_pose(stage(program, "grasp")[-1, :7])
    p_p0, R_p0 = flange_pose(stage(program, "place")[-1, :7])
    R_d, g_d = yaw_frame(gun_demo, GUN_Z)
    final_rotation = R_p0 @ R_g0.T @ R_d
    final_origin = p_p0 + R_p0 @ R_g0.T @ (g_d - p_g0)

    p_f, R_f = grasp_frame(gun_live)
    targets, info = warp_targets(program, p_f, R_f, gun_demo, gun_live, gun_z=GUN_Z)
    segments, ik = solve_targets(targets, LIMITS, program.start[:7])
    p_p, R_p = flange_pose(segments["place"][-1, :7])
    rotation, origin = gun_at(p_p, R_p, held_gun(p_f, R_f, gun_live))
    assert np.allclose(rotation, final_rotation, atol=1e-3)
    assert np.allclose(origin, final_origin, atol=1e-3)
    # The grasp really was re-posed: a vertical tool on a gun turned by 52 degrees.
    assert info["grasp_warp_rotation_deg"] > 30.0
    assert ik["worst_ik_position_mm"] < 0.5


def test_grasp_frame_is_vertical_with_the_jaws_across_the_handle(guns) -> None:
    gun_live = guns[1]
    p_f, R_f = grasp_frame(gun_live)
    axis = np.array([math.cos(math.radians(gun_live[2])), math.sin(math.radians(gun_live[2])), 0.0])
    assert np.allclose(R_f[:, 0], [0.0, 0.0, -1.0], atol=1e-12)  # fingers point down
    assert np.allclose(R_f[:, 1], axis, atol=1e-12)  # tool +y runs along the handle to the free end
    assert np.allclose(np.cross(R_f[:, 0], R_f[:, 1]), R_f[:, 2], atol=1e-12)
    centre = p_f + R_f @ TOOL_CENTER
    assert centre[2] == pytest.approx(GUN_Z)
    free_end = np.array(gun_live[:2]) + ORIGIN_FROM_FREE * axis[:2]
    assert np.linalg.norm(centre[:2] - free_end) == pytest.approx(GRASP_FROM_FREE, abs=1e-9)


def test_planned_program_is_valid_and_closes_in_place(program, planned, tmp_path) -> None:
    document, summary = planned
    load_valid(document, tmp_path / "plan.json")
    assert summary["largest_joint_step_deg"] <= 5.0
    assert summary["worst_ik_position_mm"] < 0.5
    assert summary["worst_ik_rotation_deg"] < 0.5
    assert summary["points"] == sum(len(segment["points"]) for segment in document["segments"])

    approach = np.array(document["segments"][0]["points"])
    assert tool_centre(approach[-1])[2] == pytest.approx(GUN_Z + SURVEY, abs=1e-4)
    assert np.allclose(flange_pose(approach[-1, :7])[1][:, 0], [0.0, 0.0, -1.0], atol=1e-6)
    # The jaws open from the EP81 start opening while the arm travels to the point above the gun.
    assert abs(approach[0, 7] - float(program.start[7])) < 0.002
    assert approach[-1, 7] == pytest.approx(OPEN)
    assert np.all(np.diff(approach[:, 7]) >= -1e-12)

    grasp = np.array(document["segments"][1]["points"])
    closing = grasp[-24:]
    assert np.allclose(closing[:, :7], grasp[-1, :7], atol=1e-9)
    assert np.all(np.diff(closing[:, 7]) < 0)
    assert closing[0, 7] < OPEN
    assert closing[-1, 7] == pytest.approx(float(stage(program, "grasp")[-1, 7]))
    assert tool_centre(grasp[-1])[2] == pytest.approx(GUN_Z, abs=1e-4)
    # The tail keeps the measured jaw targets of EP81.
    for phase in ("lift", "transfer", "place", "release", "retract"):
        assert np.array_equal(np.array(document["segments"][PHASE_INDEX[phase]]["points"])[:, 7], stage(program, phase)[:, 7])


PHASE_INDEX = {"approach": 0, "grasp": 1, "lift": 2, "transfer": 3, "place": 4, "release": 5, "retract": 6}


def test_survey_program_holds_after_the_approach(planned, tmp_path) -> None:
    document, _ = planned
    survey = survey_program(document)
    load_valid(survey, tmp_path / "survey.json")
    approach = np.array(survey["segments"][0]["points"])
    last = approach[-1]
    assert np.all(approach[:, 7] <= 0.064 + 1e-12)
    assert len(survey["segments"][1:]) == 6
    for row in survey["segments"][1:]:
        point = np.array(row["points"][0])
        assert np.allclose(point[:7], last[:7])
        expected = 0.070 if row["phase"] in ("release", "retract") else last[7]
        assert point[7] == pytest.approx(expected)
    # The dummy release has to open by more than 5 mm and stay within 70 mm.
    assert last[7] + 0.005 < 0.070 <= 0.07


def test_plan_from_survey_moves_sideways_then_down_and_opens_the_jaws(program, planned, guns, tmp_path) -> None:
    document, _ = planned
    gun_demo, gun_live = guns
    current = np.array(document["segments"][0]["points"])[-1].copy()
    current[7] = 0.0636  # the measured jaw at the survey pose
    z7 = grasp_frame(gun_live)[1][:2, 2]
    z7 = z7 / np.linalg.norm(z7)
    # The handle sat 4.5 mm closer to the +z finger; move the planned gun there.
    shifted = (gun_live[0] + 0.0045 * z7[0], gun_live[1] + 0.0045 * z7[1], gun_live[2])
    resumed, summary = plan_from_survey(program, gun_demo, shifted, current=current[:7], jaw_now=0.0636, open_jaw=0.070)
    load_valid(resumed, tmp_path / "resumed.json")
    assert summary["lateral_mm"] == pytest.approx(4.5, abs=0.05)

    approach = np.array(resumed["segments"][0]["points"])
    assert np.allclose(resumed["start"][:7], current[:7])
    assert np.allclose(approach[0, :7], current[:7], atol=math.radians(0.5))  # the first step of the sideways move
    assert approach[0, 7] == pytest.approx(0.0636)
    assert np.all(np.diff(approach[:, 7]) >= -1e-12)
    assert approach[-1, 7] == pytest.approx(0.070)
    assert tool_centre(approach[-1])[2] == pytest.approx(GUN_Z, abs=1e-4)
    heights = [tool_centre(row)[2] for row in approach]
    assert max(heights) <= GUN_Z + SURVEY + 1e-4  # never above the survey height
    # The whole sideways move happens at the survey height; the descent below it is vertical.
    descent = next(index for index, height in enumerate(heights) if height < GUN_Z + SURVEY - 1e-3)
    assert descent >= 2
    start_centre = tool_centre(current)
    sideways = [np.linalg.norm(tool_centre(row)[:2] - start_centre[:2]) * 1000 for row in approach]
    assert sideways[descent] == pytest.approx(4.5, abs=0.05)
    assert all(abs(value - 4.5) < 0.1 for value in sideways[descent:])

    grasp = np.array(resumed["segments"][1]["points"])
    assert np.allclose(grasp[:, :7], approach[-1, :7], atol=1e-9)
    assert grasp[-1, 7] == pytest.approx(float(stage(program, "grasp")[-1, 7]))


def test_above_seed_stays_away_from_limits_and_the_wrist_singularity(program, guns) -> None:
    p_f, R_f = grasp_frame(guns[1])
    seed = above_seed(p_f + np.array([0.0, 0.0, 0.12]), R_f, LIMITS, program.start[:7])
    margin = np.min(np.minimum(seed - LIMITS[:, 0], LIMITS[:, 1] - seed))
    assert math.degrees(margin) >= 8.0
    assert abs(math.degrees(seed[5])) >= 10.0


def test_reference_program_with_hold_stages_is_rejected(program, planned, guns, tmp_path) -> None:
    document, _ = planned
    survey = load_valid(survey_program(document), tmp_path / "survey.json")
    # A survey program installed as body.json has one-point stages; warping it would only hold still.
    with pytest.raises(ValueError, match="hold"):
        plan(survey, guns[0], guns[1], start=program.start[:7])


def test_plan_from_the_grasp_height_only_moves_sideways(program, planned, guns, tmp_path) -> None:
    document, _ = planned
    gun_demo, gun_live = guns
    current = np.array(document["segments"][1]["points"])[-1].copy()  # the closing ends at the grasp pose
    current[7] = 0.0697
    z7 = grasp_frame(gun_live)[1][:2, 2]
    z7 = z7 / np.linalg.norm(z7)
    shifted = (gun_live[0] + 0.0045 * z7[0], gun_live[1] + 0.0045 * z7[1], gun_live[2])
    resumed, summary = plan_from_survey(
        program, gun_demo, shifted, current=current[:7], jaw_now=0.0697, open_jaw=0.0697, survey=0.0
    )
    load_valid(resumed, tmp_path / "resumed.json")
    assert summary["lateral_mm"] == pytest.approx(4.5, abs=0.05)

    approach = np.array(resumed["segments"][0]["points"])
    assert np.allclose(resumed["start"][:7], current[:7])
    assert all(abs(tool_centre(row)[2] - GUN_Z) < 1e-4 for row in approach)  # stays at the grasp height
    assert np.all(np.diff(approach[:, 7]) == 0)  # the jaws do not move
    sideways = [np.linalg.norm(tool_centre(row)[:2] - tool_centre(current)[:2]) * 1000 for row in approach]
    assert sideways[-1] == pytest.approx(4.5, abs=0.05)
    grasp = np.array(resumed["segments"][1]["points"])
    assert np.allclose(grasp[:, :7], approach[-1, :7], atol=1e-9)
    assert grasp[-1, 7] == pytest.approx(float(stage(program, "grasp")[-1, 7]))


def test_cli_lateral_shift_starts_from_the_actual_tool_position(program, planned, tmp_path, monkeypatch) -> None:
    document, _ = planned
    survey = np.array(document["segments"][0]["points"])[-1].copy()
    survey[7] = 0.0636
    position, rotation = flange_pose(survey[:7])
    z7 = rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
    # The arm stopped 2 mm short of the planned survey pose, along the tool's z axis.
    measured, _, _ = solve_near(
        survey[:7], position + rotation @ TOOL_CENTER + 0.002 * np.r_[z7, 0.0], rotation, LIMITS, start=survey[:7]
    )
    measured = np.r_[measured, 0.0636]
    poses = tmp_path / "gun_poses.json"
    poses.write_text(json.dumps(load_gun_poses()))
    output = tmp_path / "resumed.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plan_pick_place.py",
            "--program", str(program.path),
            "--gun-poses", str(poses),
            "--from-survey", *(str(value) for value in measured),
            "--lateral-mm", "-4.5",
            "--open-jaw", "0.070",
            "--output", str(output),
        ],
    )
    main()
    approach = np.array(json.loads(output.read_text())["segments"][0]["points"])
    moved = tool_centre(approach[-1])[:2] - tool_centre(measured)[:2]
    # The wrist measurement is relative to the fingertips, so the tool moves by exactly that much.
    assert float(moved @ z7) * 1000 == pytest.approx(-4.5, abs=0.15)
    assert np.allclose(approach[-1, :7], np.array(json.loads(output.read_text())["segments"][1]["points"])[-1, :7], atol=1e-9)


def test_lateral_program_stays_at_the_survey_height(program, planned, guns, tmp_path) -> None:
    document, _ = planned
    gun_demo, gun_live = guns
    current = np.array(document["segments"][0]["points"])[-1].copy()
    current[7] = 0.0636  # the measured jaw at the survey pose
    z7 = grasp_frame(gun_live)[1][:2, 2]
    z7 = z7 / np.linalg.norm(z7)
    shifted = (gun_live[0] + 0.0045 * z7[0], gun_live[1] + 0.0045 * z7[1], gun_live[2])
    moved, _ = lateral_program(program, gun_demo, shifted, current=current[:7], jaw_now=0.0636)
    load_valid(moved, tmp_path / "lateral.json")

    approach = np.array(moved["segments"][0]["points"])
    assert len(approach) >= 2
    # The move never leaves the survey height, so the handle stays measurable on both sides.
    assert all(tool_centre(row)[2] > GUN_Z + SURVEY - 1e-6 for row in approach)
    assert np.allclose(approach[-1, 7], 0.0636)
    for segment in moved["segments"][1:]:
        assert len(segment["points"]) == 1
        assert np.allclose(segment["points"][0][:7], approach[-1, :7])
    # The dummy release opens by 6 mm and stays within the jaw range.
    assert moved["segments"][-1]["points"][0][7] == pytest.approx(0.0696)
