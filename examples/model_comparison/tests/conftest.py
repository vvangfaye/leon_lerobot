from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comparison.contracts import CAMERAS, JOINT_NAMES
from comparison.dataset import write_json


class TestKinematics:
    def pose(self, joints):
        return np.asarray(joints[:3], dtype=np.float32), Rotation.from_rotvec(joints[3:6]).as_matrix()


@pytest.fixture
def kinematics():
    return TestKinematics()


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "source"
    rows, episodes = [], []
    for ep in range(3):
        length = 35 + ep
        states = np.zeros((length, 8), dtype=np.float32)
        states[:, :7] = np.linspace(0.02, 0.12 + ep * 0.01, length)[:, None]
        states[:, 7] = 0.04
        actions = states.copy()
        actions[:, :7] += 0.01
        actions[:, 7] += 0.002
        offset = len(rows)
        row = {
            "episode_index": ep,
            "length": length,
            "tasks": ["put the object into the tray"],
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": offset,
            "dataset_to_index": offset + length,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for camera in CAMERAS:
            key = f"observation.images.{camera}"
            directory = root / "videos" / key / "chunk-000"
            directory.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(directory / f"file-{ep:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48)
            )
            for i in range(length):
                writer.write(np.full((48, 64, 3), 10 + ep * 30 + i, dtype=np.uint8))
            writer.release()
            row.update(
                {
                    f"videos/{key}/chunk_index": 0,
                    f"videos/{key}/file_index": ep,
                    f"videos/{key}/from_timestamp": 0.0,
                    f"videos/{key}/to_timestamp": length / 30,
                }
            )
        for i in range(length):
            rows.append(
                {
                    "action": actions[i].tolist(),
                    "observation.state": states[i].tolist(),
                    "timestamp": i / 30,
                    "frame_index": i,
                    "episode_index": ep,
                    "index": offset + i,
                    "task_index": 0,
                }
            )
        episodes.append(row)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(
        pa.Table.from_pylist([{"task_index": 0, "task": "put the object into the tray"}]),
        root / "meta/tasks.parquet",
    )
    features = {
        key: {"dtype": "float32", "shape": [8], "names": JOINT_NAMES}
        for key in ("action", "observation.state")
    }
    features.update(
        {
            f"observation.images.{key}": {
                "dtype": "video",
                "shape": [48, 64, 3],
                "names": ["height", "width", "channels"],
            }
            for key in CAMERAS
        }
    )
    write_json(
        root / "meta/info.json",
        {
            "codebase_version": "v3.0",
            "robot_type": "nero_follower",
            "fps": 30,
            "total_episodes": 3,
            "total_frames": len(rows),
            "total_tasks": 1,
            "features": features,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        },
    )
    return root
