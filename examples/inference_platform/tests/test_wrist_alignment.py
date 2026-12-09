"""Check the wrist-frame handle measurement on the two frames taken during the run of 2026-12-08."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from wrist_alignment import measure  # noqa: E402

CALIBRATION = HARNESS / "calibration"
SURVEY = CALIBRATION / "wrist_survey_20261208.jpg"  # 4 cm above the grasp, jaws 63.6 mm
GRASP_HEIGHT = CALIBRATION / "wrist_grasp_height_20261208.jpg"  # at the grasp, jaws 69.7 mm


@pytest.mark.skipif(not SURVEY.exists() or not GRASP_HEIGHT.exists(), reason="wrist frames are missing")
def test_survey_frame_shows_the_handle_closer_to_the_left_finger() -> None:
    alignment = measure(cv2.imread(str(SURVEY)), 0.0636)
    # Read off the zoomed frame by hand: fingertips at x=217 and 464, handle from 259 to 396.
    assert 338 <= alignment.tip_row <= 348
    assert alignment.offset_px == pytest.approx(-13.0, abs=1.5)
    assert alignment.left_gap_px < alignment.right_gap_px
    assert alignment.gap_px == pytest.approx(246.0, abs=8.0)
    assert alignment.angle_deg == pytest.approx(4.0, abs=2.0)
    assert alignment.offset_mm == pytest.approx(-3.4, abs=0.4)


@pytest.mark.skipif(not SURVEY.exists() or not GRASP_HEIGHT.exists(), reason="wrist frames are missing")
def test_grasp_height_frame_after_the_lateral_correction() -> None:
    alignment = measure(cv2.imread(str(GRASP_HEIGHT)), 0.0697)
    # Read off the zoomed frame by hand: fingertips at x=207 and 468, handle from 218 to 438.
    assert 336 <= alignment.tip_row <= 346
    assert alignment.offset_px == pytest.approx(-9.5, abs=2.0)
    assert 4.0 <= alignment.left_gap_px < alignment.right_gap_px
    assert alignment.gap_px == pytest.approx(261.0, abs=8.0)
    assert alignment.offset_mm == pytest.approx(-2.7, abs=0.5)


@pytest.mark.skipif(not SURVEY.exists(), reason="wrist frames are missing")
def test_handle_depth_scales_the_offset() -> None:
    alignment = measure(cv2.imread(str(SURVEY)), 0.0636)
    # At the survey pose the handle axis is 4.4 cm below the fingertips.
    deeper = alignment.offset_mm_at_depth(0.044, camera_distance=0.2)
    assert deeper == pytest.approx(alignment.offset_mm * 1.22, rel=1e-6)
    assert abs(deeper) > abs(alignment.offset_mm)


def test_frame_without_fingers_is_rejected() -> None:
    with pytest.raises(ValueError):
        measure(np.full((480, 640, 3), 200, np.uint8), 0.06)
