#!/usr/bin/env python
"""Compile a fixed-layout massage gun task from a real demonstration and NERO IK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from inference_platform.code_policy import BODY_PROGRAM, JOINT_LIMITS, CodeProgram, retime
from prepare_demos import DATASETS, ROOT, episode_metadata, prepare

from lerobot.robots.nero_dual_eef.nero_dual_eef import joints_to_eef10, solve_ik

EPISODE = 81
OPEN_M = 0.060
GRIP_M = 0.0315
PLACE_FRAME = 250


def vertical_retract(anchor: np.ndarray, width: float) -> list[list[float]]:
    """Generate a short base-Z retreat with a fixed end-effector orientation."""
    origin = np.asarray(joints_to_eef10(anchor, width))
    seed = anchor.copy()
    previous_height = origin[2]
    result = []
    for offset in np.linspace(0.005, 0.025, 5):
        target = origin.copy()
        target[2] += offset
        seed, ok, error_mm, error_deg = solve_ik(
            target,
            seed,
            JOINT_LIMITS,
            np.radians(5),
            pos_tol_mm=1.0,
            rot_tol_deg=0.5,
        )
        height = joints_to_eef10(seed, width)[2]
        if not ok or height <= previous_height:
            raise ValueError(f"Cannot construct the upward retreat: {error_mm:.2f} mm / {error_deg:.2f} deg")
        previous_height = height
        result.append([*seed.tolist(), width])
    return result


def build(root: Path, reference: Path) -> dict:
    info = json.loads((root / "meta/info.json").read_text())
    metadata = episode_metadata(root, EPISODE)
    for key in ("action", "observation.state"):
        if info["features"][key]["names"] != [*[f"joint{i}.pos" for i in range(1, 8)], "gripper.pos"]:
            raise ValueError(f"Unexpected {key} convention")
    path = root / info["data_path"].format(
        chunk_index=metadata["data/chunk_index"], file_index=metadata["data/file_index"]
    )
    rows = pq.read_table(
        path,
        columns=["frame_index", "action", "observation.state"],
        filters=[("episode_index", "=", EPISODE)],
    ).sort_by("frame_index")
    column = rows.to_pydict()
    if column["frame_index"] != list(range(metadata["length"])):
        raise ValueError("Episode frames are incomplete")
    states, actions = np.asarray(column["observation.state"]), np.asarray(column["action"])
    segments = []
    for phase, first, last in (
        ("approach", 0, 111),
        ("grasp", 111, 142),
        ("lift", 142, 152),
        ("transfer", 152, 210),
        ("place", 210, PLACE_FRAME),
    ):
        # Keep each measured joint point. Replay the intended jaw target during
        # approach/grasp, then maintain the bite even when actual width is larger.
        points = states[first + 1 : last + 1].copy()
        if phase in ("approach", "grasp"):
            points[:, -1] = actions[first + 1 : last + 1, -1]
            if phase == "grasp":
                points[-1, -1] = GRIP_M
        else:
            points[:, -1] = GRIP_M
        segments.append({"phase": phase, "frames": [first, last], "points": points.tolist()})
    place = states[PLACE_FRAME, :-1]
    segments.extend(
        [
            {"phase": "release", "frames": [PLACE_FRAME, PLACE_FRAME], "points": [[*place.tolist(), OPEN_M]]},
            {
                "phase": "retract",
                "frames": [PLACE_FRAME, PLACE_FRAME],
                "points": vertical_retract(place, OPEN_M),
            },
        ]
    )
    return {
        "version": 1,
        "task_id": "body",
        "units": "rad,m",
        "start": states[0].tolist(),
        "source": {
            "dataset": str(root.resolve()),
            "episode": EPISODE,
            "fps": info["fps"],
            "reference": str(reference.resolve()),
            "data": str(path.resolve()),
            "release": "stationary open; stop before recorded secondary press",
            "retract": "generated via bounded IK, +25 mm base Z",
            "layout": "fixed",
        },
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / DATASETS["body"])
    parser.add_argument("--output", type=Path, default=BODY_PROGRAM)
    args = parser.parse_args()
    references = args.output.parent / "reference"
    ref = prepare(args.dataset, references, "body", EPISODE, count=9)
    data = build(args.dataset, Path(ref["contact_sheet"]))
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    try:
        program = CodeProgram.load(tmp)
        anchor = program.start
        durations = {}
        for segment in program.segments:
            _, time_s = retime(segment, anchor, anchor, JOINT_LIMITS, lambda: None)
            durations[segment.phase] = round(float(time_s.sum()), 2)
            anchor = segment.points[-1]
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "program": str(args.output.resolve()),
                "sha256": program.digest,
                "stage_seconds": durations,
                "reference": ref["contact_sheet"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
