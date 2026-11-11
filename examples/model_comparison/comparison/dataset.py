"""Read and partition LeRobot v3 data without changing source files."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import CAMERAS, JOINT_NAMES, finite_array


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Video:
    path: Path
    start_frame: int


@dataclass
class Episode:
    source_id: int
    task: str
    state: np.ndarray
    action: np.ndarray
    videos: dict[str, Video]
    metadata: dict
    table: pa.Table


class Archive:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.info = read_json(self.root / "meta/info.json")
        if self.info.get("robot_type") != "nero_follower":
            raise ValueError("This adapter is for NERO single-arm demonstrations")
        if self.info.get("codebase_version") != "v3.0" or self.info.get("fps") != 30:
            raise ValueError("This adapter requires LeRobot v3.0 data recorded at 30 FPS")
        features = self.info["features"]
        for name in ("action", "observation.state"):
            feature = features[name]
            names = feature.get("names")
            if feature.get("shape") != [8] or names not in [JOINT_NAMES, [f"right.{n}" for n in JOINT_NAMES]]:
                raise ValueError(f"{name}: expected the explicit NERO right-arm 7-joint + gripper layout")
        for camera in CAMERAS:
            feature = features[f"observation.images.{camera}"]
            if feature["dtype"] != "video" or feature["shape"][-1] != 3:
                raise ValueError(f"Expected RGB video for {camera}")
        self.rows = [
            row
            for path in sorted((self.root / "meta/episodes").rglob("*.parquet"))
            for row in pq.read_table(path).to_pylist()
        ]
        self.rows.sort(key=lambda row: row["episode_index"])
        if [r["episode_index"] for r in self.rows] != list(range(self.info["total_episodes"])):
            raise ValueError("Episode metadata is missing, duplicated, or noncontiguous")
        self._tables: dict[Path, pa.Table] = {}

    def episode(self, episode_id: int) -> Episode:
        row = self.rows[episode_id]
        path = self.root / self.info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        if path not in self._tables:
            self._tables[path] = pq.read_table(path)
        table = self._tables[path]
        table = table.filter(pa.compute.equal(table["episode_index"], episode_id))
        if len(table) != row["length"] or len(table) < 2:
            raise ValueError(f"Episode {episode_id}: incorrect number of rows")
        if table["frame_index"].to_pylist() != list(range(len(table))):
            raise ValueError(f"Episode {episode_id}: invalid frame indices")
        state = finite_array(table["observation.state"].to_pylist(), (len(table), 8), "state")
        action = finite_array(table["action"].to_pylist(), (len(table), 8), "action")
        if len(row["tasks"]) != 1 or not row["tasks"][0].strip():
            raise ValueError("Each episode must have exactly one nonempty task instruction")
        videos = {}
        for camera in CAMERAS:
            key = f"observation.images.{camera}"
            video_path = self.root / self.info["video_path"].format(
                video_key=key,
                chunk_index=row[f"videos/{key}/chunk_index"],
                file_index=row[f"videos/{key}/file_index"],
            )
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            start = row[f"videos/{key}/from_timestamp"] * self.info["fps"]
            if abs(start - round(start)) > 0.05:
                raise ValueError("Video start is not aligned to the recording frame grid")
            videos[camera] = Video(video_path, round(start))
        return Episode(episode_id, row["tasks"][0], state, action, videos, row, table)


def split_episodes(count: int, plan: dict | None = None) -> tuple[list[int], list[int]]:
    if plan is None:
        return list(range(count)), []
    train, val = plan["train_episodes"], plan["validation_episodes"]
    if any(type(i) is not int for i in train + val):
        raise ValueError("Split indices must be integers")
    if not train or len(set(train + val)) != len(train + val) or sorted(train + val) != list(range(count)):
        raise ValueError(
            "Train/validation split must be disjoint and cover every source episode exactly once"
        )
    return list(train), list(val)


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _aggregate_stats(rows: list[dict]) -> dict:
    result = {}
    features = {key.split("/")[1] for key in rows[0] if key.startswith("stats/")}
    for feature in features:
        prefix = f"stats/{feature}/"
        values = [
            {key.removeprefix(prefix): value for key, value in row.items() if key.startswith(prefix)}
            for row in rows
        ]
        if not all({"count", "mean", "std", "min", "max"} <= value.keys() for value in values):
            continue
        counts = np.asarray([v["count"] for v in values], dtype=np.float64)
        means = np.asarray([v["mean"] for v in values], dtype=np.float64)
        weights = counts.reshape((len(counts),) + (1,) * (means.ndim - 1))
        mean = (means * weights).sum(axis=0) / weights.sum(axis=0)
        variance = ((np.asarray([v["std"] for v in values]) ** 2 + (means - mean) ** 2) * weights).sum(
            axis=0
        ) / weights.sum(axis=0)
        result[feature] = {
            "count": np.asarray(counts.sum(axis=0)).reshape(-1).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "min": np.min([v["min"] for v in values], axis=0).tolist(),
            "max": np.max([v["max"] for v in values], axis=0).tolist(),
        }
    return result


def export_lerobot(archive: Archive, ids: list[int], root: Path) -> None:
    if not ids:
        return
    rows, tables, copied = [], [], set()
    offset = 0
    for new_id, source_id in enumerate(ids):
        episode = archive.episode(source_id)
        row = dict(episode.metadata)
        row.update(
            {
                "episode_index": new_id,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": offset,
                "dataset_to_index": offset + len(episode.table),
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
        )
        table = episode.table
        for name, values in {
            "episode_index": [new_id] * len(table),
            "index": list(range(offset, offset + len(table))),
        }.items():
            index = table.schema.get_field_index(name)
            table = table.set_column(index, table.schema.field(index), pa.array(values, type=pa.int64()))
        tables.append(table)
        rows.append(row)
        offset += len(table)
        for video in episode.videos.values():
            relative = video.path.relative_to(archive.root)
            if relative not in copied:
                link_or_copy(video.path, root / relative)
                copied.add(relative)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.concat_tables(tables), root / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    shutil.copyfile(archive.root / "meta/tasks.parquet", root / "meta/tasks.parquet")
    info = dict(archive.info)
    info.update(
        total_episodes=len(ids),
        total_frames=offset,
        total_videos=len(copied),
        splits={"train": f"0:{len(ids)}"},
    )
    write_json(root / "meta/info.json", info)
    write_json(root / "meta/stats.json", _aggregate_stats(rows))
    write_json(root / "meta/source_episodes.json", {str(i): source_id for i, source_id in enumerate(ids)})


def source_digest(archive: Archive) -> str:
    digest = hashlib.sha256()
    for path in [
        archive.root / "meta/info.json",
        *sorted((archive.root / "meta/episodes").rglob("*.parquet")),
        *sorted((archive.root / "data").rglob("*.parquet")),
    ]:
        digest.update(path.relative_to(archive.root).as_posix().encode())
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()
