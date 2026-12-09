"""Estimate the massage gun pose from the head RGB-D view in the right arm base frame.

The estimator uses only what a calibrated camera provides: metric depth, the
camera intrinsics and the camera-to-base transform. The table plane and the
tray footprint are treated as known fixtures; the gun pose is the unknown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scene import SceneLayout

# T-shaped collision model of the gun body in its own frame (metres), as built
# by scene.py. The grasp centre is the body origin.
GUN_HEAD_END = 0.092
GUN_HANDLE_END = 0.078
GUN_WIDTH = 0.096
# Tray floor half extents in the tray frame, as built by scene.py.
TRAY_HALF = (0.124, 0.084)
MIN_HEIGHT = 0.012
MAX_HEIGHT = 0.07
# Height of the gun's top face above the table, as built by scene.py. The band
# never starts below half of it, which keeps a noisy table plane out of the cloud.
GUN_TOP = 0.039
TRAY_MARGIN = 0.02
CELL = 0.01
SIZE_TOLERANCE = 0.02
# Share of points ignored at each end of a measured extent. Depth edges shed
# stray pixels into the cloud, and one of them must not move the footprint.
TRIM = 0.005
MIN_POINTS = 50


@dataclass(frozen=True)
class GunEstimate:
    """Gun pose in the base frame, with the footprint the fit was based on."""

    x: float
    y: float
    yaw: float
    points: int
    length: float
    width: float

    @property
    def plausible(self) -> bool:
        return (
            abs(self.length - GUN_HEAD_END - GUN_HANDLE_END) <= SIZE_TOLERANCE
            and abs(self.width - GUN_WIDTH) <= SIZE_TOLERANCE
        )

    def error(self, xy: tuple[float, float], yaw: float) -> tuple[float, float]:
        """Position error in metres and yaw error in degrees against a reference."""
        position = math.hypot(self.x - xy[0], self.y - xy[1])
        delta = math.degrees(math.atan2(math.sin(self.yaw - yaw), math.cos(self.yaw - yaw)))
        return position, delta


def back_project(depth: np.ndarray, intrinsics: np.ndarray, camera_to_base: np.ndarray) -> np.ndarray:
    """Return every valid depth pixel as a point in the robot base frame."""
    height, width = depth.shape
    rows, columns = np.mgrid[0:height, 0:width]
    valid = np.isfinite(depth) & (depth > 0)
    rays = np.linalg.solve(
        np.asarray(intrinsics, dtype=float),
        np.vstack([columns[valid], rows[valid], np.ones(int(valid.sum()))]),
    )
    camera_points = depth[valid][:, None] * rays.T
    transform = np.asarray(camera_to_base, dtype=float)
    return camera_points @ transform[:3, :3].T + transform[:3, 3]


def extent(values: np.ndarray) -> tuple[float, float]:
    """Lower and upper end of a sample, ignoring the outer TRIM share at each end."""
    return float(np.quantile(values, TRIM)), float(np.quantile(values, 1.0 - TRIM))


def segment_gun(points: np.ndarray, layout: SceneLayout, noise: float = 0.0) -> np.ndarray:
    """Keep points that sit on the table, clear the tray and lie in the gun's height band.

    ``noise`` is the depth noise standard deviation in metres. The band's lower
    bound is raised to three sigma, and never below half the gun's height, so
    that a noisy table plane stays out of it.
    """
    height = points[:, 2] - layout.table_z
    band = (height > max(MIN_HEIGHT, 3.0 * noise, 0.5 * GUN_TOP)) & (height < MAX_HEIGHT)
    shifted = points[:, :2] - np.asarray(layout.tray_xy)
    cosine, sine = math.cos(layout.tray_yaw), math.sin(layout.tray_yaw)
    local_x = cosine * shifted[:, 0] + sine * shifted[:, 1]
    local_y = -sine * shifted[:, 0] + cosine * shifted[:, 1]
    tray = (np.abs(local_x) < TRAY_HALF[0] + TRAY_MARGIN) & (np.abs(local_y) < TRAY_HALF[1] + TRAY_MARGIN)
    return points[band & ~tray]


def largest_cluster(points: np.ndarray) -> np.ndarray:
    """Return the points of the largest connected blob in the table plane."""
    if len(points) == 0:
        raise ValueError("No points in the gun height band")
    origin = points[:, :2].min(axis=0)
    cells = np.floor((points[:, :2] - origin) / CELL).astype(int)
    size = cells.max(axis=0) + 1
    grid = np.zeros((int(size[0]), int(size[1])), dtype=np.uint8)
    grid[cells[:, 0], cells[:, 1]] = 1
    # The gun's faces can be a pixel apart after rasterising; bridge one cell.
    grid = cv2.dilate(grid, np.ones((3, 3), dtype=np.uint8))
    count, labels = cv2.connectedComponents(grid, connectivity=8)
    if count < 2:
        raise ValueError("No connected blob in the gun height band")
    largest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    return points[labels[cells[:, 0], cells[:, 1]] == largest]


def fit_gun(points: np.ndarray) -> GunEstimate:
    """Fit the T-shaped footprint and return the grasp centre and yaw."""
    if len(points) < MIN_POINTS:
        raise ValueError("Too few points to fit the gun footprint")
    box = cv2.boxPoints(cv2.minAreaRect(points[:, :2].astype(np.float32)))
    edges = [box[(index + 1) % 4] - box[index] for index in range(4)]
    lengths = [float(np.linalg.norm(edge)) for edge in edges]
    long_edge = int(np.argmax(lengths))
    axis = edges[long_edge] / lengths[long_edge]
    side = np.array([-axis[1], axis[0]])
    along = points[:, :2] @ axis
    across = points[:, :2] @ side
    low, high = extent(along)
    span = (high - low) / 3
    # The crossbar is the wide end; it sits at the head of the gun.
    low_width = float(np.ptp(extent(across[along <= low + span])))
    high_width = float(np.ptp(extent(across[along >= high - span])))
    if high_width > low_width:
        # Turn the long axis so that it points from the head to the handle tip.
        axis = -axis
        along = -along
        low, high = -high, -low
    # The head carries a visual end cap on one side, so take the centre line from
    # the symmetric handle rather than from the whole footprint.
    handle = along >= low + 0.5 * (high - low)
    centre = 0.5 * sum(extent(across[handle]))
    origin = (low + GUN_HEAD_END) * axis + centre * side
    return GunEstimate(
        x=float(origin[0]),
        y=float(origin[1]),
        yaw=math.atan2(float(axis[1]), float(axis[0])),
        points=len(points),
        length=high - low,
        width=float(np.ptp(extent(across))),
    )


def estimate_gun(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_base: np.ndarray,
    layout: SceneLayout = SceneLayout(),
    noise: float = 0.0,
) -> GunEstimate:
    """Locate the gun in one head-camera depth frame.

    ``noise`` is the depth noise standard deviation in metres; pass the camera's
    value so that the table plane is kept out of the gun's height band.
    """
    cloud = back_project(depth, intrinsics, camera_to_base)
    return fit_gun(largest_cluster(segment_gun(cloud, layout, noise)))
