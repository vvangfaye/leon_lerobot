"""Head camera of the EP81 recording, with ray and plane helpers in the right arm base frame.

``calibration/head_camera.json`` was solved from two features tracked through the EP81 head video
(``track_head_features.py`` then ``calibrate_head_camera.py``): the three-lobe mark on the elbow cap
(link4) and the ring of connector sockets on the wrist (link7). The camera is a pinhole with its
principal point at the image centre, valid for the 1280x720 EP81 frames.

The live head camera is 640x480 and was re-tilted after EP81. A fitted live camera
uses its native focal length and principal point, including the acquisition crop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CALIBRATION = Path(__file__).resolve().parent / "calibration" / "head_camera.json"
WIDTH, HEIGHT = 1280, 720


@dataclass(frozen=True)
class HeadCamera:
    """Pinhole camera in the right arm base frame. Defaults to EP81 pixel coordinates."""

    rotation: np.ndarray  # world -> camera; rows are image right, image down and forward
    position: np.ndarray
    focal: float  # pixels
    k1: float = 0.0  # radial distortion, zero for the solved calibration
    principal_point: tuple[float, float] = (WIDTH / 2, HEIGHT / 2)

    def ray(self, u: float, v: float) -> np.ndarray:
        """Unit direction of the ray through a native pixel, in the base frame."""
        cx, cy = self.principal_point
        x = (u - cx) / self.focal
        y = (v - cy) / self.focal
        if self.k1:
            scale = 1.0 + self.k1 * (x * x + y * y)
            x, y = x / scale, y / scale
        direction = self.rotation.T @ np.array([x, y, 1.0])
        return direction / np.linalg.norm(direction)

    def pixel_to_plane(self, u: float, v: float, z: float) -> np.ndarray:
        """Where the ray through a native pixel meets the horizontal plane at height ``z``."""
        direction = self.ray(u, v)
        if abs(direction[2]) < 1e-9:
            raise ValueError("ray is parallel to the plane")
        return self.position + (z - self.position[2]) / direction[2] * direction

    def project(self, point: np.ndarray) -> np.ndarray:
        """Native pixel of a point given in the base frame."""
        camera = self.rotation @ (np.asarray(point, dtype=float) - self.position)
        if camera[2] <= 0:
            raise ValueError("point is behind the camera")
        x, y = camera[0] / camera[2], camera[1] / camera[2]
        if self.k1:
            scale = 1.0 + self.k1 * (x * x + y * y)
            x, y = x * scale, y * scale
        return np.asarray(self.principal_point) + self.focal * np.array([x, y])


def load(path: Path = CALIBRATION) -> HeadCamera:
    """Load the solved head camera."""
    data = json.loads(Path(path).read_text())
    return HeadCamera(
        rotation=np.asarray(data["camera_rotation_world_to_camera"], dtype=float),
        position=np.asarray(data["camera_position"], dtype=float),
        focal=float(data["focal_px"]),
        k1=float(data.get("k1", 0.0)),
    )
