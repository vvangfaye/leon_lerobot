"""Check the head camera model, the live registration and the gun measurement against the EP81 data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HARNESS = Path(__file__).resolve().parents[2] / "robot_harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from gun_pose import EP81_FREE, EP81_JUNCTION, GUN_POSES, LIVE_FREE, LIVE_JUNCTION, TABLE_Z, gun_frame, measure  # noqa: E402
from head_camera import CALIBRATION, load  # noqa: E402
from live_registration import (  # noqa: E402
    LIVE_FRAME,
    REFERENCE,
    REGISTRATION,
    TRAY_LIVE,
    TRAY_REF,
    correspondences,
    ep81_to_live,
    fit,
    live_to_ep81,
    load_homography,
)

needs_reference = pytest.mark.skipif(not REFERENCE.exists(), reason="EP81 reference frame is not compiled")
needs_live = pytest.mark.skipif(not LIVE_FRAME.exists(), reason="live frame of 2026-12-08 is missing")


@pytest.fixture(scope="module")
def camera():
    return load(CALIBRATION)


@pytest.fixture(scope="module")
def recorded():
    return json.loads(GUN_POSES.read_text())


def test_calibration_describes_a_camera_above_the_table(camera) -> None:
    assert camera.position[2] > 0.5
    assert 600.0 < camera.focal < 1100.0
    # The optical axis points down at the table in front of the arm.
    assert camera.rotation[2, 2] < -0.8


def test_projection_and_plane_intersection_are_inverse(camera) -> None:
    for x, y in ((-0.30, -0.05), (-0.45, -0.30), (-0.55, 0.10), (-0.20, -0.25)):
        point = np.array([x, y, TABLE_Z])
        pixel = camera.project(point)
        assert 0.0 <= pixel[0] <= 1280.0 and 0.0 <= pixel[1] <= 720.0
        assert np.allclose(camera.pixel_to_plane(pixel[0], pixel[1], TABLE_Z), point, atol=1e-9)


def test_ray_through_a_projected_point_passes_through_it(camera) -> None:
    point = np.array([-0.38, -0.05, 0.12])
    pixel = camera.project(point)
    ray = camera.ray(pixel[0], pixel[1])
    offset = point - camera.position
    assert np.linalg.norm(np.cross(ray, offset)) < 1e-9


@needs_reference
def test_ep81_gun_measurement_matches_the_recorded_pose(camera, recorded) -> None:
    reference = cv2.imread(str(REFERENCE))
    measured = measure(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), EP81_FREE, EP81_JUNCTION, camera=camera)
    assert np.allclose(measured["origin"], recorded["ep81"]["origin"], atol=5e-4)
    assert measured["yaw_deg"] == pytest.approx(recorded["ep81"]["yaw_deg"], abs=0.1)
    # The gun of EP81 lies where the MuJoCo scene puts it, give or take the measurement error.
    assert np.linalg.norm(np.array(gun_frame(measured)[:2]) - np.array([-0.499, -0.016])) < 0.006


@needs_reference
@needs_live
def test_live_gun_measurement_matches_the_recorded_pose(camera, recorded) -> None:
    live = cv2.imread(str(LIVE_FRAME))
    measured = measure(
        cv2.cvtColor(live, cv2.COLOR_BGR2GRAY), LIVE_FREE, LIVE_JUNCTION,
        camera=camera, to_ep81=live_to_ep81, homography=load_homography(REGISTRATION),
    )
    assert np.allclose(measured["origin"], recorded["live"]["origin"], atol=5e-4)
    assert measured["yaw_deg"] == pytest.approx(recorded["live"]["yaw_deg"], abs=0.1)
    # On 2026-12-08 the gun lay about 10 cm from the EP81 pose and was turned by about 50 degrees.
    assert np.linalg.norm(np.array(measured["origin"]) - np.array(recorded["ep81"]["origin"])) == pytest.approx(0.11, abs=0.02)
    assert measured["yaw_deg"] - recorded["ep81"]["yaw_deg"] == pytest.approx(51.7, abs=1.0)


@needs_reference
@needs_live
def test_registration_reproduces_the_stored_mapping() -> None:
    reference = cv2.imread(str(REFERENCE))
    live = cv2.imread(str(LIVE_FRAME))
    src, dst = correspondences(reference, live)
    homography, _, report = fit(src, dst, load(CALIBRATION).focal)
    stored = load_homography(REGISTRATION)
    assert report["matches"] > 150
    # The tray corners anchor the mapping; SIFT matches cover the rest of the table. The front
    # right corner is 7 px off the matches, which bounds the mapping near the tray to a few mm.
    mapped = live_to_ep81(TRAY_LIVE, homography)
    corner_error = np.linalg.norm(mapped - TRAY_REF, axis=1)
    assert np.all(corner_error < 8.0)
    assert corner_error[2] == pytest.approx(7.3, abs=0.5)
    assert np.allclose(corner_error, report["homography_tray_err_px"], atol=1e-6)
    probe = np.float32([[100, 100], [300, 150], [500, 250], [600, 400], [250, 300]])
    assert np.all(np.linalg.norm(live_to_ep81(probe, homography) - live_to_ep81(probe, stored), axis=1) < 2.0)


def test_ep81_to_live_inverts_live_to_ep81() -> None:
    homography = load_homography(REGISTRATION)
    points = np.float32([[195, 70], [331, 74], [328, 210], [400, 180]])
    assert np.allclose(ep81_to_live(live_to_ep81(points, homography), homography), points, atol=1e-6)


def test_registration_is_only_a_table_plane_mapping() -> None:
    """A point above the table maps differently under the two fitted models: use the wrist camera there."""
    camera = load(CALIBRATION)
    report = json.loads(REGISTRATION.read_text())
    general, physical = np.asarray(report["homography"]), np.asarray(report["physical"])
    # The tool centre 8 cm above the table at the gun of 2026-12-08.
    live_general = ep81_to_live(camera.project(np.array([-0.38, -0.05, 0.08])), general)
    live_physical = ep81_to_live(camera.project(np.array([-0.38, -0.05, 0.08])), physical)
    assert np.linalg.norm(live_general - live_physical) > 2.0
