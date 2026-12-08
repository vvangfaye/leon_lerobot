#!/usr/bin/env python
"""Extract timestamp-correct reference sheets from existing LeRobot v3 demonstrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "body": "outputs/pi05_rtc_101_20261031/dataset",
    "ball": "outputs/ball_head_collection_20261122/datasets/nero/fascia_gun_ball_head_20261122",
    "flat": "outputs/fascia_gun_three_parts_collection_20261201/datasets/nero/fascia_gun_flat_head_20261201",
    "fork": "outputs/fascia_gun_three_parts_collection_20261201/datasets/nero/fascia_gun_fork_head_20261201",
    "bullet": "outputs/fascia_gun_three_parts_collection_20261201/datasets/nero/fascia_gun_bullet_head_20261201",
}


def episode_metadata(root: Path, index: int) -> dict:
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path, filters=[("episode_index", "=", index)])
        if table.num_rows:
            return table.slice(0, 1).to_pylist()[0]
    raise ValueError(f"Episode {index} not found in {root}")


def prepare(root: Path, output: Path, task_id: str, index: int, count: int = 6) -> dict:
    info = json.loads((root / "meta/info.json").read_text())
    episode = episode_metadata(root, index)
    duration = (episode["length"] - 1) / info["fps"]
    times = np.linspace(0, duration, count).tolist()
    cameras = [name for name, feature in info["features"].items() if feature["dtype"] == "video"]
    cameras.sort(key=lambda name: {"head": 0, "right": 1, "left": 2}.get(name.rsplit(".", 1)[-1], 3))
    result = {
        "task_id": task_id,
        "dataset": str(root.resolve()),
        "episode_index": index,
        "tasks": episode["tasks"],
        "fps": info["fps"],
        "length": episode["length"],
        "duration_s": duration,
        "samples": [],
        "source": "recorded_demonstration",
        "stage_labels": "unannotated; sample times are not phase or success labels",
    }
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for camera in cameras:
        prefix = f"videos/{camera}"
        path = root / info["video_path"].format(
            video_key=camera,
            chunk_index=episode[f"{prefix}/chunk_index"],
            file_index=episode[f"{prefix}/file_index"],
        )
        tiles = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for sample_index, relative in enumerate(times):
                absolute = episode[f"{prefix}/from_timestamp"] + relative
                container.seek(int(absolute / stream.time_base), stream=stream, backward=True)
                frame = None
                for decoded in container.decode(stream):
                    if float(decoded.time) + 0.5 / info["fps"] >= absolute:
                        frame = decoded.to_ndarray(format="bgr24")
                        break
                if frame is None:
                    raise ValueError(f"Cannot decode {path} at {absolute:.3f}s")
                filename = f"{task_id}_{camera.rsplit('.', 1)[-1]}_{sample_index}.jpg"
                if not cv2.imwrite(str(output / filename), frame):
                    raise OSError(f"Cannot write {filename}")
                tile = cv2.resize(frame, (320, 180))
                cv2.rectangle(tile, (0, 0), (320, 22), (0, 0, 0), -1)
                cv2.putText(
                    tile,
                    f"{camera.rsplit('.', 1)[-1]}  t={relative:.2f}s",
                    (5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (255, 255, 255),
                    1,
                )
                tiles.append(tile)
                result["samples"].append(
                    {
                        "camera": camera,
                        "relative_time_s": relative,
                        "video_time_s": absolute,
                        "video": str(path.resolve()),
                        "image": str((output / filename).resolve()),
                    }
                )
        rows.append(np.concatenate(tiles, axis=1))
    sheet = output / f"{task_id}_episode_{index}.jpg"
    if not cv2.imwrite(str(sheet), np.concatenate(rows, axis=0)):
        raise OSError(f"Cannot write {sheet}")
    result["contact_sheet"] = str(sheet.resolve())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/robot_harness/references")
    args = parser.parse_args()
    references = [prepare(ROOT / DATASETS[key], args.output, key, args.episode) for key in args.tasks]
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "references": references}, ensure_ascii=False, indent=2))
    print(
        json.dumps({"manifest": str(manifest.resolve()), "sheets": [r["contact_sheet"] for r in references]})
    )


if __name__ == "__main__":
    main()
