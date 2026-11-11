"""Build real-data inference requests without connecting to a robot."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .contracts import NeroKinematics, finite_array
from .dataset import Archive


class RequestKinematics:
    """Use an FK anchor supplied by the requesting robot host."""

    def set_request(self, state: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> None:
        self.joints = state[:7].copy()
        self.position = finite_array(position, (3,), "eef_position")
        self.rotation = finite_array(rotation, (3, 3), "eef_rotation")
        if not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-4) or not np.isclose(
            np.linalg.det(self.rotation), 1, atol=1e-4
        ):
            raise ValueError("eef_rotation must be a proper rotation matrix")

    def pose(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not np.array_equal(joints, self.joints):
            raise ValueError("Only the request's measured FK anchor is available")
        return self.position, self.rotation


def make_request(dataset: Path, episode: int, frame: int, output: Path) -> dict:
    archive = Archive(dataset)
    record = archive.episode(episode)
    if not 0 <= frame < len(record.state):
        raise ValueError(f"Frame must be in [0, {len(record.state)})")
    payload = {"state": record.state[frame], "task": np.asarray(record.task)}
    for camera, video in record.videos.items():
        cap = cv2.VideoCapture(str(video.path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, video.start_frame + frame)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Failed to read {camera} frame {frame}")
            payload[camera] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    position, rotation = NeroKinematics().pose(payload["state"][:7])
    payload.update(eef_position=position, eef_rotation=rotation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(file, **payload)
    return {"episode": episode, "frame": frame, "task": record.task, "request": str(output)}
