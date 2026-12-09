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

from wrist_alignment import measure, row_edges  # noqa: E402

CALIBRATION = HARNESS / "calibration"
SURVEY = CALIBRATION / "wrist_survey_20261208.jpg"  # 4 cm above the grasp, jaws 63.6 mm
GRASP_HEIGHT = CALIBRATION / "wrist_grasp_height_20261208.jpg"  # at the grasp, jaws 69.7 mm
SURVEY_1209 = CALIBRATION / "wrist_survey_20261209.jpg"  # 4 cm above the grasp, jaws 63.6 mm, handle highlight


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


@pytest.mark.skipif(not SURVEY_1209.exists(), reason="wrist frame is missing")
def test_highlight_on_the_handle_does_not_split_its_silhouette() -> None:
    alignment = measure(cv2.imread(str(SURVEY_1209)), 0.0636)
    # Read off the zoomed frame by hand: fingertips at x=218 and 463, handle from 289 to 425.
    # Without joining the two halves of the handle the right edge reads 385 and the offset 11 mm.
    assert 338 <= alignment.tip_row <= 348
    assert alignment.offset_px == pytest.approx(16.9, abs=2.0)
    assert alignment.right_gap_px < alignment.left_gap_px
    assert alignment.gap_px == pytest.approx(245.0, abs=8.0)
    assert alignment.offset_mm_at_depth(0.04) == pytest.approx(5.3, abs=0.6)


def test_row_edges_joins_a_highlight_but_not_a_finger_or_a_table_gap() -> None:
    row = np.full(640, 205, np.uint8)
    row[150:218] = 30  # left finger
    row[289:386] = 20  # handle, left of the highlight
    row[386:394] = 125  # highlight: brighter than the handle, darker than the table
    row[394:426] = 20  # handle, right of the highlight
    row[463:520] = 30  # right finger
    assert row_edges(row, threshold=110) == (217, 463, 289, 425)

    row[386:394] = 205  # a table gap between two dark runs stays a gap, and the run beyond it is
    # then taken for the right finger: this is the misreading that the highlight fix prevents
    assert row_edges(row, threshold=110) == (217, 394, 289, 385)

    # A finger that reaches the edge of the searched columns is not the handle, even when the few
    # pixels between it and the handle are dimmer than the table (a shadowed gap).
    row[386:394] = 130
    row[200:213] = 30
    row[213:217] = 130
    row[217:386] = 20
    assert row_edges(row, threshold=110) == (212, 463, 217, 425)
