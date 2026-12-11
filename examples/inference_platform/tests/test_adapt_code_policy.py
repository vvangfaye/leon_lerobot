"""Check the trajectory adapter against the compiled EP81 program."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, CodeProgram, retime

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from adapt_code_policy import DEMO_GUN, build  # noqa: E402

REFERENCE = BODY_PROGRAM.with_name("body.ep81.json")
pytestmark = pytest.mark.skipif(not REFERENCE.exists(), reason="EP81 program is not compiled")


@pytest.fixture(scope="module")
def program() -> CodeProgram:
    return CodeProgram.load(REFERENCE)


def stage(program: CodeProgram, phase: str):
    return next(segment for segment in program.segments if segment.phase == phase)


def largest_step(program: CodeProgram) -> float:
    """Largest joint change between adjacent points, in degrees."""
    anchor = program.start[:7]
    worst = 0.0
    for segment in program.segments:
        steps = np.diff(np.vstack([anchor, segment.points[:, :7]]), axis=0)
        worst = max(worst, float(np.max(np.abs(steps))))
        anchor = segment.points[-1, :7]
    return math.degrees(worst)


def test_zero_offset_reproduces_the_measured_program(program: CodeProgram) -> None:
    document, summary = build(program, DEMO_GUN, DEMO_GUN)
    assert [row["phase"] for row in document["segments"]] == [segment.phase for segment in program.segments]
    for original, adapted in zip(program.segments, document["segments"], strict=True):
        assert np.array_equal(original.points, np.asarray(adapted["points"]))
    assert document["start"] == program.start.tolist()
    # The round trip through FK leaves only floating-point noise.
    assert summary["worst_ik_position_mm"] < 1e-9
    # The step statistic covers the measured program's own adjacent steps.
    assert summary["largest_joint_step_deg"] == pytest.approx(largest_step(program))


def test_offset_program_is_valid_and_returns_to_the_measured_tray_path(
    program: CodeProgram, tmp_path: Path
) -> None:
    target = (DEMO_GUN[0] + 0.035, DEMO_GUN[1] - 0.03, DEMO_GUN[2] + 20.0)
    document, summary = build(program, target, DEMO_GUN)
    path = tmp_path / "adapted.json"
    path.write_text(json.dumps(document, allow_nan=False))
    adapted = CodeProgram.load(path)

    # The gun is grasped at its new pose, so the grasp joints must have moved.
    assert not np.allclose(stage(adapted, "grasp").points[:, :7], stage(program, "grasp").points[:, :7])
    # The warp is released before the place, so the tray stages stay measured.
    assert np.array_equal(stage(adapted, "transfer").points[-1], stage(program, "transfer").points[-1])
    for phase in ("place", "release", "retract"):
        assert np.array_equal(stage(adapted, phase).points, stage(program, phase).points)
    # The jaw targets follow the measured program in every stage.
    for original, moved in zip(program.segments, adapted.segments, strict=True):
        assert np.array_equal(original.points[:, -1], moved.points[:, -1])

    assert 0.0 < summary["worst_ik_position_mm"] < 0.5
    assert summary["largest_joint_step_deg"] <= 5.0
    anchor = adapted.start
    for segment in adapted.segments:
        _, time_s = retime(segment, anchor, anchor, JOINT_LIMITS, lambda: None)
        assert np.isfinite(time_s).all() and (time_s > 0).all()
        anchor = segment.points[-1]


def test_device_limits_are_never_exceeded(program: CodeProgram, tmp_path: Path) -> None:
    # The official model's sixth joint stops at -0.73 rad, inside the envelope.
    limits = JOINT_LIMITS.copy()
    limits[5, 0] = -0.73
    target = (DEMO_GUN[0] - 0.05, DEMO_GUN[1] + 0.05, DEMO_GUN[2] + 30.0)
    try:
        document, _ = build(program, target, DEMO_GUN, limits=limits)
    except ValueError:
        return  # The pose is unreachable within the device limits.
    path = tmp_path / "adapted.json"
    path.write_text(json.dumps(document, allow_nan=False))
    CodeProgram.load(path).validate_device(limits)


def test_unreachable_pose_is_rejected_instead_of_returned(program: CodeProgram) -> None:
    far = (DEMO_GUN[0] - 0.6, DEMO_GUN[1] + 0.6, DEMO_GUN[2] + 90.0)
    with pytest.raises(ValueError):
        build(program, far, DEMO_GUN)
