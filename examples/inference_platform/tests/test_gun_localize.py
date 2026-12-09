"""Check the RGB-D gun pose estimator on synthetic geometry, without MuJoCo."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

MUJOCO_DIR = Path(__file__).resolve().parents[2] / "robot_harness" / "mujoco"
if str(MUJOCO_DIR) not in sys.path:
    sys.path.insert(0, str(MUJOCO_DIR))

from localize import (  # noqa: E402
    GUN_HANDLE_END,
    GUN_HEAD_END,
    GUN_TOP,
    GUN_WIDTH,
    MAX_HEIGHT,
    back_project,
    estimate_gun,
    fit_gun,
    largest_cluster,
    segment_gun,
)
from scene import SceneLayout  # noqa: E402

# Boxes of the gun model in its own frame: centre, half size (metres).
GUN_BOXES = (
    ((0.012, 0.0, 0.0), (0.066, 0.019, 0.019)),
    ((-0.068, 0.0, 0.0), (0.024, 0.048, 0.019)),
    ((-0.068, -0.050, 0.0), (0.020, 0.002, 0.014)),
)
POSES = (
    (0.0, 0.0, 0.0),
    (0.035, -0.03, 20.0),
    (-0.05, 0.045, -35.0),
    (0.06, 0.06, 90.0),
    (-0.04, -0.05, 180.0),
    (0.02, 0.05, -120.0),
)


def box_surface(center: tuple[float, float, float], half: tuple[float, float, float], step: float = 0.002):
    """Points on the six faces of an axis-aligned box."""
    points = []
    for axis in range(3):
        other = [index for index in range(3) if index != axis]
        first = np.arange(-half[other[0]], half[other[0]] + step / 2, step)
        second = np.arange(-half[other[1]], half[other[1]] + step / 2, step)
        grid = np.array(np.meshgrid(first, second, indexing="ij")).reshape(2, -1).T
        for sign in (-1.0, 1.0):
            face = np.zeros((len(grid), 3))
            face[:, axis] = sign * half[axis]
            face[:, other[0]] = grid[:, 0]
            face[:, other[1]] = grid[:, 1]
            points.append(face + np.asarray(center))
    return np.vstack(points)


def gun_points(dx: float, dy: float, yaw: float, layout: SceneLayout) -> np.ndarray:
    """The visible gun surface at a pose offset from the layout's nominal one."""
    body = np.vstack([box_surface(center, half) for center, half in GUN_BOXES])
    angle = layout.gun_yaw + math.radians(yaw)
    turn = np.array(
        [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
    )
    pivot = np.array([*layout.gun_xy, layout.table_z + 0.019 + 0.001])
    return (body @ turn.T) + pivot + np.array([dx, dy, 0.0])


@pytest.mark.parametrize(("dx", "dy", "yaw"), POSES)
def test_fit_recovers_pose_including_the_head_direction(dx: float, dy: float, yaw: float) -> None:
    layout = SceneLayout()
    estimate = fit_gun(gun_points(dx, dy, yaw, layout))
    position, heading = estimate.error(
        (layout.gun_xy[0] + dx, layout.gun_xy[1] + dy), layout.gun_yaw + math.radians(yaw)
    )
    assert position < 0.0005
    assert abs(heading) < 0.3
    assert estimate.plausible
    assert estimate.length == pytest.approx(GUN_HEAD_END + GUN_HANDLE_END, abs=0.002)


def test_segment_keeps_the_gun_and_drops_table_tray_and_arm() -> None:
    layout = SceneLayout()
    gun = gun_points(0.035, -0.03, 20.0, layout)
    table = np.array(
        [[x, y, layout.table_z] for x in np.arange(-0.83, -0.11, 0.01) for y in np.arange(-0.57, 0.27, 0.01)]
    )
    tray = np.array(
        [
            [layout.tray_xy[0] + x, layout.tray_xy[1] + y, z]
            for x in np.arange(-0.12, 0.12, 0.01)
            for y in np.arange(-0.08, 0.08, 0.01)
            for z in (0.022, 0.034)
        ]
    )
    arm = np.array([[0.02 + 0.01 * i, 0.0, 0.3] for i in range(10)])
    cloud = np.vstack([gun, table, tray, arm])
    kept = largest_cluster(segment_gun(cloud, layout))
    # The band starts at half the gun's height; everything of the gun above it is kept.
    height = gun[:, 2] - layout.table_z
    expected = gun[(height > 0.5 * GUN_TOP) & (height < MAX_HEIGHT)]
    assert len(expected) > 0.3 * len(gun)
    assert len(kept) == len(expected)
    assert np.allclose(kept, expected)


def test_noisy_table_stays_out_of_the_band() -> None:
    layout = SceneLayout()
    rng = np.random.default_rng(2)
    table = np.array(
        [[x, y, layout.table_z] for x in np.arange(-0.83, -0.11, 0.01) for y in np.arange(-0.57, 0.27, 0.01)]
    )
    table[:, 2] += rng.normal(0.0, 0.005, len(table))
    # The band's floor is half the gun height, 3.9 sigma above the table.
    assert len(segment_gun(table, layout, noise=0.005)) <= 12
    assert len(segment_gun(table, layout)) <= 12


def test_stray_points_do_not_move_the_fit() -> None:
    layout = SceneLayout()
    gun = gun_points(0.035, -0.03, 20.0, layout)
    height = gun[:, 2] - layout.table_z
    visible = gun[(height > 0.5 * GUN_TOP) & (height < MAX_HEIGHT)]
    rng = np.random.default_rng(1)
    sample = visible[rng.choice(len(visible), 3000, replace=False)]
    # Ten depth pixels land 18 mm beside the gun, as depth edges do.
    stray = sample[rng.choice(len(sample), 10, replace=False)] + np.array([0.0, -0.018, 0.0])
    estimate = fit_gun(np.vstack([sample, stray]))
    position, heading = estimate.error(
        (layout.gun_xy[0] + 0.035, layout.gun_xy[1] - 0.03), layout.gun_yaw + math.radians(20.0)
    )
    assert position < 0.002
    assert abs(heading) < 0.5
    assert estimate.plausible


def test_empty_band_is_reported() -> None:
    with pytest.raises(ValueError):
        largest_cluster(np.empty((0, 3)))


def test_back_projection_round_trip_and_invalid_depth() -> None:
    intrinsics = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])
    # Camera frame aligned with the base frame, one metre up, looking along +Z.
    transform = np.eye(4)
    transform[:3, 3] = [0.0, 0.0, 1.0]
    # Projects to pixel (420, 100) at 0.5 m: 500 * 0.1005 / 0.5 + 319.5 = 420.
    point = np.array([0.1005, -0.1395, 1.5])
    depth = np.full((480, 640), 9.0)
    depth[100, 420] = 0.5
    depth[10, 10] = 0.0
    depth[11, 11] = np.nan
    recovered = back_project(depth, intrinsics, transform)
    assert len(recovered) == 640 * 480 - 2
    # Row-major order; the two invalid pixels come before (100, 420).
    assert np.allclose(recovered[100 * 640 + 420 - 2], point, atol=1e-12)


def test_estimate_gun_on_a_top_down_depth_frame() -> None:
    layout = SceneLayout()
    intrinsics = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])
    transform = np.eye(4)
    # A camera one metre above the gun, looking straight down: the optical axis
    # is -Z of the base frame and the image y axis points along -Y.
    transform[:3, :3] = np.diag([1.0, -1.0, -1.0])
    transform[:3, 3] = [layout.gun_xy[0], layout.gun_xy[1], 1.0]
    gun = gun_points(0.0, 0.0, 0.0, layout)
    depth = np.full((480, 640), 5.0)
    for point in gun:
        camera_point = transform[:3, :3].T @ (point - transform[:3, 3])
        u = int(round(intrinsics[0, 0] * camera_point[0] / camera_point[2] + intrinsics[0, 2]))
        v = int(round(intrinsics[1, 1] * camera_point[1] / camera_point[2] + intrinsics[1, 2]))
        depth[v, u] = min(depth[v, u], camera_point[2])
    estimate = estimate_gun(depth, intrinsics, transform, layout)
    position, heading = estimate.error(layout.gun_xy, layout.gun_yaw)
    assert estimate.plausible
    # One pixel covers about 1.9 mm at this distance, so allow two pixels.
    assert position < 0.004
    assert abs(heading) < 0.5
    assert estimate.width <= GUN_WIDTH + 0.02
