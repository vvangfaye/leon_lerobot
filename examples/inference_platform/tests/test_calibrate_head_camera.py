"""The stored head-camera calibration is the solution for the stored feature tracks.

Needs MuJoCo, the EP81 dataset and pyarrow; all live under ``outputs/`` or the environment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")
if not hasattr(mujoco, "MjModel"):
    # ``examples/robot_harness/mujoco`` is a namespace package once the harness is on sys.path.
    pytest.skip("the importable 'mujoco' module is not the MuJoCo package", allow_module_level=True)
pq = pytest.importorskip("pyarrow.parquet")

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from calibrate_head_camera import CALIBRATION_DIR, DATASET, MODEL, link_poses, ep81_states, solve  # noqa: E402

pytestmark = pytest.mark.skipif(
    not DATASET.exists() or not MODEL.exists() or not (CALIBRATION_DIR / "head_camera.json").exists(),
    reason="the EP81 dataset, the NERO model or the stored calibration are missing",
)


def test_solve_reproduces_the_stored_calibration() -> None:
    stored = json.loads((CALIBRATION_DIR / "head_camera.json").read_text())
    result = solve(
        link_poses(ep81_states()),
        json.loads((CALIBRATION_DIR / "star_track.json").read_text()),
        json.loads((CALIBRATION_DIR / "connector_track.json").read_text()),
    )
    assert len(result["star_frames"]) == 210
    assert len(result["connector_frames"]) == 126
    assert np.allclose(result["camera_position"], stored["camera_position"], atol=1e-9)
    assert np.allclose(result["camera_rotation_world_to_camera"], stored["camera_rotation_world_to_camera"], atol=1e-9)
    # The stored file came from another run of the same least-squares fit, which stops a few
    # 1e-6 px away on the focal length; everything else repeats to 1e-9.
    assert result["focal_px"] == pytest.approx(stored["focal_px"], abs=1e-4)
    assert result["star_offset_in_link4"] == pytest.approx(stored["star_offset_in_link4"], abs=1e-6)
    # The cap mark was constrained to link4's +z face, 40 mm from the joint.
    assert result["star_offset_in_link4"][2] == pytest.approx(0.04, abs=0.006)
    assert result["connector_link"] == "link7"
    # Reprojection residuals of the inlier frames, as recorded with the calibration.
    assert result["star_rms_px"] == pytest.approx(stored["star_rms_px"], abs=1e-6)
    assert result["connector_rms_px"] == pytest.approx(stored["connector_rms_px"], abs=1e-6)
