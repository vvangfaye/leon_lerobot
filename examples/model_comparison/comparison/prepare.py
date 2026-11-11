"""Create one auditable dataset bundle for all three official model runtimes."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import CAMERAS, JOINT_NAMES, NeroKinematics
from .dataset import Archive, export_lerobot, read_json, source_digest, split_episodes, write_json


def xr_trajectory(episode: Any, kinematics: Any) -> dict:
    count = len(episode.state)
    poses = [kinematics.pose(row[:7]) for row in episode.state]
    targets = [kinematics.pose(row[:7]) for row in episode.action]
    zeros = np.zeros((count, 1), dtype=np.float32).tolist()
    result = {
        "trajectory_type": "success",
        "time": f"episode_{episode.source_id:06d}",
        "num_frames": count,
        "instruction": {
            "general": [
                {
                    "images": ["observations.ego", "observations.wrist_left", "observations.wrist_right"],
                    "conversations": [
                        {
                            "from": "human",
                            "value": "The following observations are captured from multiple views.\n# Ego View\n<image>"
                            "\n# Left-Wrist View\n<image>\n# Right-Wrist View\n<image>"
                            f"\nGenerate robot actions for the task:\n{episode.task}",
                        },
                        {"from": "gpt", "value": ""},
                    ],
                }
            ]
        },
        "observations": {},
        "proprios": {},
        "actions": {},
    }
    for camera, key in zip(CAMERAS, ("ego", "wrist_left", "wrist_right"), strict=False):
        video = episode.videos[camera]
        result["observations"][key] = [
            {"path": str(video.path), "start": video.start_frame, "crop_bbox": None}
        ]
    for side in ("left", "right"):
        active = side == "right"
        result["proprios"].update(
            {
                f"{side}_arm_joint": episode.state[:, :7].tolist()
                if active
                else np.zeros((count, 7)).tolist(),
                f"{side}_gripper_pos": episode.state[:, 7:].tolist() if active else zeros,
                f"{side}_ee_pos": [p.tolist() for p, _ in poses] if active else np.zeros((count, 3)).tolist(),
                f"{side}_ee_rotm": [r.reshape(-1).tolist() for _, r in poses]
                if active
                else [np.eye(3).reshape(-1).tolist()] * count,
            }
        )
        result["actions"].update(
            {
                f"{side}_gripper_pos": episode.action[:, 7:].tolist() if active else zeros,
                f"{side}_ee_pos": [p.tolist() for p, _ in targets]
                if active
                else np.zeros((count, 3)).tolist(),
                f"{side}_ee_rotm": [r.reshape(-1).tolist() for _, r in targets]
                if active
                else [np.eye(3).reshape(-1).tolist()] * count,
            }
        )
    result["proprios"]["waist_pos"] = zeros
    result["actions"].update(waist_pos=zeros, base_vel=np.zeros((count, 3)).tolist())
    return result


def xr_statistics(trajectories: list[dict], horizon: int = 30) -> dict:
    """Match XR-1's full-window statistics, using only the training split."""
    sums = np.zeros((horizon, 60), dtype=np.float64)
    squares = sums.copy()
    counts = np.zeros(horizon, dtype=np.int64)
    states = []
    for trajectory in trajectories:
        proprio, action = trajectory["proprios"], trajectory["actions"]
        n = trajectory["num_frames"]
        state = np.zeros((n, 60), dtype=np.float32)
        state[:, 8:15] = proprio["right_arm_joint"]
        state[:, 15:16] = proprio["right_gripper_pos"]
        states.append(state)
        position = np.asarray(proprio["right_ee_pos"], dtype=np.float32)
        rotation = np.asarray(proprio["right_ee_rotm"], dtype=np.float32).reshape(-1, 3, 3)
        target_position = np.asarray(action["right_ee_pos"], dtype=np.float32)
        target_rotation = np.asarray(action["right_ee_rotm"], dtype=np.float32).reshape(-1, 3, 3)
        current_grip = np.asarray(proprio["right_gripper_pos"], dtype=np.float32)
        target_grip = np.asarray(action["right_gripper_pos"], dtype=np.float32)
        windows = n - horizon + 1
        if windows <= 0:
            raise ValueError(f"XR-1 statistics require at least {horizon} frames per training episode")
        inverse = rotation[:windows].transpose(0, 2, 1)
        for step in range(horizon):
            target = slice(step, step + windows)
            values = np.zeros((windows, 60), dtype=np.float64)
            values[:, 8:11] = np.einsum("nij,nj->ni", inverse, target_position[target] - position[:windows])
            values[:, 11:14] = Rotation.from_matrix(inverse @ target_rotation[target]).as_rotvec()
            values[:, 14:15] = target_grip[target] - current_grip[:windows]
            sums[step] += values.sum(axis=0)
            squares[step] += (values * values).sum(axis=0)
            counts[step] += windows
    mean = sums / counts[:, None]
    std = np.sqrt(np.maximum(squares / counts[:, None] - mean * mean, 0))
    state = np.concatenate(states)
    q01, q99 = np.quantile(state, [0.01, 0.99], axis=0)
    # The native normalizer distinguishes zero padding from constant active channels.
    active = np.zeros(60, dtype=bool)
    active[8:16] = True
    q99[active & (q99 <= q01)] = q01[active & (q99 <= q01)] + 1e-6
    return {"mean": mean.tolist(), "std": std.tolist(), "q01": q01[None].tolist(), "q99": q99[None].tolist()}


def cosmos_statistics(episodes: list[Any]) -> dict:
    result = {}
    for key, attr in (("actions", "action"), ("proprio", "state")):
        values = np.concatenate([getattr(episode, attr) for episode in episodes])
        for name, operation in (
            ("min", np.min),
            ("max", np.max),
            ("mean", np.mean),
            ("std", np.std),
            ("median", np.median),
        ):
            result[f"{key}_{name}"] = operation(values, axis=0).tolist()
    return result


def prepare_bundle(
    source: Path, output: Path, split_plan: Path | None = None, kinematics: Any = None
) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing bundle: {output}")
    if output == source or output.is_relative_to(source):
        raise ValueError("Output must be outside the source dataset")
    archive = Archive(source)
    train, val = split_episodes(len(archive.rows), read_json(split_plan) if split_plan else None)
    kinematics = kinematics if kinematics is not None else NeroKinematics()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        trajectories = []
        for split, ids in (("train", train), ("val", val)):
            export_lerobot(archive, ids, temporary / "lerobot" / split)
            for source_id in ids:
                episode = archive.episode(source_id)
                trajectory = xr_trajectory(episode, kinematics)
                # Exported video paths survive moving the prepared bundle into its final location.
                for camera, key in zip(CAMERAS, ("ego", "wrist_left", "wrist_right"), strict=False):
                    relative = episode.videos[camera].path.relative_to(archive.root)
                    trajectory["observations"][key][0]["path"] = str(output / "lerobot" / split / relative)
                write_json(temporary / "xiaomi" / split / f"episode_{source_id:06d}.json", trajectory)
                if split == "train":
                    trajectories.append(trajectory)
        write_json(temporary / "xiaomi/normalization.json", xr_statistics(trajectories))
        write_json(
            temporary / "cosmos/dataset_statistics.json",
            cosmos_statistics([archive.episode(i) for i in train]),
        )
        manifest = {
            "schema_version": 1,
            "source": str(source),
            "source_digest": source_digest(archive),
            "robot": "nero",
            "side": "right",
            "fps": archive.info["fps"],
            "action_names": JOINT_NAMES,
            "cameras": list(CAMERAS),
            "train_episodes": train,
            "validation_episodes": val,
            "train_frames": sum(archive.rows[i]["length"] for i in train),
            "validation_frames": sum(archive.rows[i]["length"] for i in val),
            "task_instructions": sorted({row["tasks"][0] for row in archive.rows}),
            "normalization_source": "train_episodes_only",
            "source_modified": False,
            "representations": {
                "g05": "right-arm joint targets; native state-relative preprocessing",
                "xiaomi": "right-tool-frame SE(3) deltas plus gripper-width delta; inactive channels masked",
                "cosmos": "8D absolute joint and gripper targets",
            },
        }
        write_json(temporary / "manifest.json", manifest)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return manifest
