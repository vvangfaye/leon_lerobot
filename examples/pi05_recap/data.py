"""Auditable CPU-only inputs and episode-local targets for PI05 offline RL.

This module never imports a robot driver or a policy. Original demonstration
validation episodes remain validation episodes. Recorded rollouts must carry an
explicit human outcome and a healthy, command-level provenance sidecar.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.utils.recap import load_recap_metadata

SCHEMA_VERSION = 1
TRAINING_FEEDBACK_QUALITY_FILTER = {
    "max_feedback_age_seconds": 0.1,
    "scope": "rollout_training_frames_only",
    "description": (
        "Exclude stale-feedback frames from value/actor supervision without changing raw observations, "
        "episode time/segments or human terminal outcomes; runtime safety checks are unchanged."
    ),
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_vector(values: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return result


def _segments(segment_ids: Sequence[int] | None, length: int) -> np.ndarray:
    ids = np.zeros(length, dtype=np.int64) if segment_ids is None else np.asarray(segment_ids)
    if ids.shape != (length,) or ids.dtype.kind not in "iu" or np.any(np.diff(ids) < 0):
        raise ValueError("segment_ids must be nondecreasing integer IDs, one per frame")
    return ids.astype(np.int64)


def _end_mask(value: bool | Sequence[bool], length: int, name: str) -> np.ndarray:
    if isinstance(value, (bool, np.bool_)):
        mask = np.zeros(length, dtype=bool)
        mask[-1] = value
        return mask
    mask = np.asarray(value)
    if mask.shape != (length,) or mask.dtype.kind != "b":
        raise ValueError(f"{name} must be boolean or a boolean vector of frame length")
    return mask


def compute_return_targets(
    elapsed_s: Sequence[float],
    *,
    outcome: str,
    terminated: bool,
    truncated: bool,
    time_cost_per_second: float = 1.0,
    failure_penalty: float = 10.0,
    gamma_per_second: float = 1.0,
    segment_ids: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Compute Monte Carlo targets using physical elapsed time, not nominal FPS.

    Rewards at t<T-1 charge the actual time until the next observation. The last
    observation carries the known terminal outcome (0 for success, -penalty for
    failure); no fictitious final control interval is charged. A truncated end or
    an internal segment end has no known Monte Carlo continuation: its entire
    preceding segment is marked invalid, rather than treating it as failure.
    Invalid targets are finite zeros and must be excluded with ``valid``.
    """
    times = _finite_vector(elapsed_s, "elapsed_s")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Observation times must be strictly increasing")
    if outcome not in {"success", "failure"}:
        raise ValueError("An explicit success/failure outcome is required")
    if type(terminated) is not bool or type(truncated) is not bool or terminated == truncated:
        raise ValueError("Exactly one of terminated and truncated must be true")
    for name, value in (("time_cost_per_second", time_cost_per_second), ("failure_penalty", failure_penalty)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not math.isfinite(gamma_per_second) or not 0 < gamma_per_second <= 1:
        raise ValueError("gamma_per_second must be in (0,1]")
    ids = _segments(segment_ids, len(times))
    durations = np.r_[np.diff(times), 0.0]
    rewards = -float(time_cost_per_second) * durations
    discounts = np.power(float(gamma_per_second), durations)
    terminal = np.zeros(len(times), dtype=bool)
    terminal[-1] = terminated
    if terminated:
        rewards[-1] = -float(failure_penalty) if outcome == "failure" else 0.0
        discounts[-1] = 0.0
    segment_end = np.r_[ids[:-1] != ids[1:], True]
    returns = np.zeros(len(times), dtype=np.float64)
    valid = np.zeros(len(times), dtype=bool)
    continuation, known = 0.0, False
    for index in range(len(times) - 1, -1, -1):
        if segment_end[index]:
            continuation, known = 0.0, bool(terminal[index])
        if ids[index] < 0:
            known = False
        if known:
            continuation = rewards[index] + discounts[index] * continuation
            returns[index], valid[index] = continuation, True
    return {
        "rewards": rewards,
        "discounts": discounts,
        "returns": returns,
        "valid": valid,
        "segment_end": segment_end,
        "terminated": terminal,
        "truncated": _end_mask(truncated, len(times), "truncated"),
        "durations": durations,
    }


def compute_n_step_advantages(
    rewards: Sequence[float],
    discounts: Sequence[float],
    values: Sequence[float],
    *,
    n_steps: int,
    terminated: bool | Sequence[bool],
    truncated: bool | Sequence[bool],
    segment_ids: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Return n-step advantages without crossing episode or segment boundaries.

    ``discounts[t]`` already incorporates the actual duration of transition t.
    ``values`` has T entries, optionally T+1 when an actual post-truncation final
    observation is available. Truncation can bootstrap from that extra value;
    termination never bootstraps. Internal discontinuities cannot bootstrap from
    another segment. No padded/repeated terminal frame is a future observation.
    """
    r = _finite_vector(rewards, "rewards")
    d = _finite_vector(discounts, "discounts")
    v = _finite_vector(values, "values")
    length = len(r)
    if len(d) != length or len(v) not in {length, length + 1} or np.any((d < 0) | (d > 1)):
        raise ValueError("Inconsistent reward/discount/value lengths or invalid discounts")
    if type(n_steps) is not int or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    terminal = _end_mask(terminated, length, "terminated")
    truncation = _end_mask(truncated, length, "truncated")
    if np.any(terminal & truncation):
        raise ValueError("A transition cannot be terminated and truncated")
    ids = _segments(segment_ids, length)
    advantages = np.zeros(length, dtype=np.float64)
    valid = np.zeros(length, dtype=bool)
    bootstrap_index = np.full(length, -1, dtype=np.int64)
    for start in range(length):
        if ids[start] < 0:
            continue
        total, multiplier, complete = 0.0, 1.0, False
        for index in range(start, min(start + n_steps, length)):
            if ids[index] != ids[start]:
                break
            total += multiplier * r[index]
            multiplier *= d[index]
            if terminal[index]:
                complete = True
                break
            next_index = index + 1
            boundary = next_index == length or ids[next_index] != ids[start]
            if truncation[index] or boundary:
                if next_index == length and truncation[index] and len(v) == length + 1:
                    total += multiplier * v[next_index]
                    bootstrap_index[start], complete = next_index, True
                break
            if index - start + 1 == n_steps:
                total += multiplier * v[next_index]
                bootstrap_index[start], complete = next_index, True
        if complete:
            advantages[start], valid[start] = total - v[start], True
    return {"advantages": advantages, "valid": valid, "bootstrap_index": bootstrap_index}


def _contract(checkpoint: Path) -> dict[str, Any]:
    load_recap_metadata(checkpoint)
    cfg = _read_json(checkpoint / "config.json")
    names = cfg.get("action_feature_names")
    if (
        cfg.get("type") != "pi05"
        or not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Expected a PI05 checkpoint with explicit action_feature_names")
    if cfg.get("rtc_training_max_delay", 0) != 0 or cfg.get("rtc_config"):
        raise ValueError("This experiment requires the selected non-RTC checkpoint")
    if cfg.get("output_features", {}).get("action", {}).get("shape") != [len(names)]:
        raise ValueError("Checkpoint action names and dimension disagree")
    if cfg.get("input_features", {}).get("observation.state", {}).get("shape") != [len(names)]:
        raise ValueError("Checkpoint state dimension disagrees with its actions")
    cameras = sorted(key for key in cfg["input_features"] if key.startswith("observation.images."))
    if not cameras:
        raise ValueError("Checkpoint has no RGB observation contract")
    shapes = {key: cfg["input_features"][key]["shape"] for key in cameras}
    if any(
        len(shape) != 3 or shape[0] != 3 or any(type(size) is not int or size < 1 for size in shape)
        for shape in shapes.values()
    ):
        raise ValueError("Checkpoint cameras must have explicit RGB CHW shapes")
    for filename in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"Incomplete native checkpoint: missing {filename}")
    weights = checkpoint / "model.safetensors"
    with weights.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 2 <= header_size <= min(weights.stat().st_size - 8, 100_000_000):
            raise ValueError("Checkpoint is not a complete safetensors file")
        header = json.loads(stream.read(header_size))
    tensors = [value for name, value in header.items() if name != "__metadata__"]
    if (
        not tensors
        or max(value["data_offsets"][1] for value in tensors) != weights.stat().st_size - 8 - header_size
    ):
        raise ValueError("Checkpoint safetensors data is incomplete")
    return {"action_names": names, "camera_keys": cameras, "action_dim": len(names), "image_shapes": shapes}


def _dataset(root: Path, contract: dict[str, Any]) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    import pyarrow.parquet as pq

    info = _read_json(root / "meta/info.json")
    features = info["features"]
    names = contract["action_names"]
    for key in ("action", "observation.state"):
        if features.get(key, {}).get("names") != names or features[key].get("shape") != [len(names)]:
            raise ValueError(f"Dataset {key} contract differs from checkpoint: {root}")
    cameras = sorted(key for key in features if key.startswith("observation.images."))
    if cameras != contract["camera_keys"]:
        raise ValueError(f"Dataset camera contract differs from checkpoint: {root}")
    for key in cameras:
        shape = contract["image_shapes"][key]
        if features[key].get("shape") != [shape[1], shape[2], shape[0]]:
            raise ValueError(f"Dataset camera shape differs from checkpoint: {root}, {key}")
    fps = float(info["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Dataset FPS must be finite and positive")
    grouped: dict[int, list[dict[str, Any]]] = {}
    columns = {
        "episode_index",
        "frame_index",
        "timestamp",
        "action",
        "observation.state",
        "observation.elapsed",
        "action.commanded",
    }
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise ValueError(f"Dataset has no parquet frames: {root}")
    for file in files:
        parquet = pq.ParquetFile(file)
        available = set(parquet.schema_arrow.names)
        if not {"episode_index", "frame_index", "timestamp", "action", "observation.state"} <= available:
            raise ValueError(f"Dataset frame columns are incomplete: {file}")
        for row in parquet.read(columns=sorted(columns & available)).to_pylist():
            grouped.setdefault(int(row["episode_index"]), []).append(row)
    episodes = {}
    for episode_index, rows in grouped.items():
        rows.sort(key=lambda row: row["frame_index"])
        if [row["frame_index"] for row in rows] != list(range(len(rows))):
            raise ValueError(f"Missing/duplicate episode frames in {root}, episode {episode_index}")
        for key in ("action", "observation.state"):
            array = np.asarray([row[key] for row in rows], dtype=np.float64)
            if array.shape != (len(rows), len(names)) or not np.isfinite(array).all():
                raise ValueError(f"Invalid finite {key} in {root}, episode {episode_index}")
        times = [
            float(np.asarray(row.get("observation.elapsed", row["timestamp"])).reshape(-1)[0]) for row in rows
        ]
        if len(times) > 1 and np.any(np.diff(times) <= 0) or not np.isfinite(times).all():
            raise ValueError(f"Episode times must increase: {root}, episode {episode_index}")
        episodes[episode_index] = {"rows": rows, "frame_times": times}
    if info.get("total_frames") != sum(len(value["rows"]) for value in episodes.values()):
        raise ValueError(f"Dataset frame metadata is inconsistent: {root}")
    if info.get("total_episodes") != len(episodes):
        raise ValueError(f"Dataset episode metadata is inconsistent: {root}")
    return info, episodes


def _provenance(
    path: Path, rows: list[dict[str, Any]], cameras: list[str], *, allow_human: bool = False,
) -> tuple[list[int], list[int], list[float], dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(records) != len(rows):
        raise ValueError("Provenance frame count differs from parquet")
    valid, policy, observed_times, previous_time = [], [], [], -math.inf
    excluded_feedback, original_valid, original_policy = [], [], []
    commands: dict[str, tuple[float, list[float]]] = {}
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        if record.get("frame_index") != index:
            raise ValueError("Provenance frame indices must be contiguous")
        observed = float(record.get("observed_at", math.nan))
        if not math.isfinite(observed) or observed <= previous_time:
            raise ValueError("Provenance observation times must increase")
        previous_time = observed
        observed_times.append(observed)
        stamps = record.get("camera_timestamps", {})
        if set(stamps) != set(cameras) or any(
            not math.isfinite(float(value)) or not -0.01 <= observed - float(value) <= 0.5
            for value in stamps.values()
        ):
            raise ValueError("Missing/invalid camera capture timestamps")
        feedback = record.get("feedback_timestamps")
        if (
            not isinstance(feedback, dict)
            or set(feedback) != {"can1"}
            or any(
                not math.isfinite(float(value)) or not -0.01 <= observed - float(value) <= 0.5
                for value in feedback.values()
            )
        ):
            raise ValueError("Missing feedback capture timestamps")
        training_feedback_fresh = max(observed - float(value) for value in feedback.values()) <= (
            TRAINING_FEEDBACK_QUALITY_FILTER["max_feedback_age_seconds"] + 1e-9
        )
        if not training_feedback_fresh:
            excluded_feedback.append(index)
        command = record.get("command")
        command_flag = float(np.asarray(row.get("action.commanded", [0])).reshape(-1)[0])
        if command_flag not in (0, 1):
            raise ValueError("Invalid action.commanded flag")
        commanded = bool(command_flag)
        if command is None:
            if commanded:
                raise ValueError("Parquet reports a command with no provenance")
            continue
        allowed = {"policy", "hold", "human"} if allow_human else {"policy", "hold"}
        if not isinstance(command, dict) or command.get("source") not in allowed:
            raise ValueError("Unknown actual command source")
        if commanded != (command["source"] in {"policy", "human"}):
            raise ValueError("Recorded command flag differs from actual command source")
        sent = float(command.get("sent_at", math.nan))
        if not math.isfinite(sent) or not 0 <= sent <= observed:
            raise ValueError("Actual command timestamp is missing or in the future")
        action = np.asarray(command.get("action"), dtype=np.float64)
        if (
            action.shape != (len(row["action"]),)
            or not np.isfinite(action).all()
            or not np.allclose(action, row["action"], atol=1e-6, rtol=0)
        ):
            raise ValueError("Provenance action differs from the actual parquet target")
        if type(command.get("id")) is not int or command["id"] < 1:
            raise ValueError("Actual command has no identity")
        identity = str(command["id"])
        signature = sent, action.tolist()
        if identity in commands and commands[identity] != signature:
            raise ValueError("A command ID was reused for a different target")
        commands[identity] = signature
        original_valid.append(index)
        if command["source"] == "policy":
            original_policy.append(index)
        if training_feedback_fresh:
            valid.append(index)
            if command["source"] == "policy":
                policy.append(index)
    if not valid or (not policy and not allow_human):
        raise ValueError("Rollout contains no fresh real policy command for training")
    return (
        valid,
        policy,
        [value - observed_times[0] for value in observed_times],
        {
            **TRAINING_FEEDBACK_QUALITY_FILTER,
            "excluded_feedback_frame_indices": excluded_feedback,
            "excluded_valid_frames": len(original_valid) - len(valid),
            "excluded_policy_frames": len(original_policy) - len(policy),
            "original_valid_frames": len(original_valid),
            "original_policy_frames": len(original_policy),
            "first_original_command_frame": original_valid[0],
        },
    )


def _rollout(sidecar: Path, contract: dict[str, Any], checkpoint: Path) -> dict[str, Any]:
    meta = _read_json(sidecar)
    if meta.get("schema_version") != SCHEMA_VERSION or meta.get("source") != "policy":
        raise ValueError(f"Unsupported rollout sidecar: {sidecar}")
    if meta.get("outcome") not in {"success", "failure"}:
        raise ValueError(f"Rollout must be explicitly labelled success/failure: {sidecar}")
    if meta.get("quality", {}).get("valid") is not True or meta["quality"].get("error"):
        raise ValueError(f"Invalid-quality rollout cannot enter training: {sidecar}")
    if meta.get("terminated") is not True or meta.get("truncated") is not False:
        raise ValueError(f"Rollout needs a known task termination, not an unlabelled truncation: {sidecar}")
    if type(meta.get("assisted")) is not bool:
        raise ValueError("Rollout assisted flag must be explicit")
    if meta["assisted"]:
        raise ValueError(
            "Assisted rollout import requires explicit intervention segments (not implemented yet)"
        )
    if meta.get("arm_channels") != ["can1"] or meta.get("arm_roles") != {"can1": "right_follower"}:
        raise ValueError("Rollout must identify right follower can1 explicitly")
    source_checkpoint = Path(meta.get("checkpoint", "")).expanduser().resolve()
    if _contract(source_checkpoint) != contract:
        raise ValueError("Rollout source checkpoint has a different observation/action contract")
    if (
        meta.get("action_names") != contract["action_names"]
        or sorted(meta.get("camera_keys", [])) != contract["camera_keys"]
    ):
        raise ValueError("Rollout action/camera sidecar contract differs from checkpoint")
    root = Path(meta.get("dataset_root", "")).expanduser().resolve()
    if root != sidecar.parent.resolve():
        raise ValueError("Rollout sidecar must refer to its own dataset directory")
    info, episodes = _dataset(root, contract)
    episode_index = meta.get("episode_index", 0)
    if type(episode_index) is not int or set(episodes) != {episode_index}:
        raise ValueError("Each rollout sidecar must identify one unambiguous dataset episode")
    episode = episodes[episode_index]
    rows = episode["rows"]
    if any("observation.elapsed" not in row for row in rows):
        raise ValueError("Rollout requires actual elapsed time, not nominal FPS timestamps")
    if meta.get("frames") != len(rows) or not math.isclose(float(meta.get("fps", 0)), float(info["fps"])):
        raise ValueError("Rollout sidecar frame/FPS metadata differs from dataset")
    if (
        not isinstance(meta.get("task"), str)
        or not meta["task"].strip()
        or not isinstance(meta.get("episode_id"), str)
        or not meta["episode_id"]
    ):
        raise ValueError("Rollout task and episode identity are required")
    provenance = (root / meta.get("provenance_file", "rl_provenance.jsonl")).resolve()
    if provenance.parent != root:
        raise ValueError("Provenance file must stay inside its dataset directory")
    valid, policy, observed_times, training_quality = _provenance(provenance, rows, contract["camera_keys"])
    parquet_times = np.asarray(episode["frame_times"])
    if not np.allclose(parquet_times - parquet_times[0], observed_times, atol=0.05, rtol=0):
        raise ValueError("Provenance observation time diverges from recorded elapsed time")
    return {
        "episode_id": meta["episode_id"],
        "dataset_root": str(root),
        "episode_index": episode_index,
        "source": "rollout",
        "outcome": meta["outcome"],
        "assisted": False,
        "terminated": True,
        "truncated": False,
        "frames": len(rows),
        "fps": float(info["fps"]),
        "task": meta["task"],
        "action_names": contract["action_names"],
        "camera_keys": contract["camera_keys"],
        "frame_times": observed_times,
        "valid_frame_indices": valid,
        "policy_frame_indices": policy,
        "segment_ids": [
            -1 if index < training_quality["first_original_command_frame"] else 0
            for index in range(len(rows))
        ],
        "training_quality_filter": training_quality,
        "sidecar": str(sidecar),
        "sidecar_sha256": _sha256(sidecar),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_config_sha256": _sha256(source_checkpoint / "config.json"),
        "provenance_file": str(provenance),
        "provenance_sha256": _sha256(provenance),
        "info_sha256": _sha256(root / "meta/info.json"),
    }


def _policy_data_errors(episodes: list[dict[str, Any]]) -> list[str]:
    outcomes = {
        episode["outcome"]
        for episode in episodes
        if episode["source"] == "rollout" and episode["split"] == "train" and not episode["assisted"]
    }
    return (
        []
        if outcomes == {"success", "failure"}
        else [
            "Formal policy RL needs autonomous training rollouts with both success and failure; old demonstrations alone are not online experience"
        ]
    )


def prepare_manifest(
    *,
    demo_root: str | Path,
    split_plan: str | Path,
    rollout_roots: Sequence[str | Path],
    checkpoint: str | Path,
    output: str | Path,
    allow_value_pretrain: bool = False,
    skip_invalid_rollouts: bool = False,
    validation_fraction: float = 0.2,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Validate inputs, freeze episode splits and write an immutable manifest.

    The original training-plan split is mandatory. New rollouts are stratified by
    outcome and assigned by deterministic episode hashes, never by video frames.
    ``skip_invalid_rollouts`` explicitly quarantines invalid episodes in the
    manifest's rejection report; it never turns them into training data.
    ``allow_value_pretrain`` permits a clearly labelled value-only stage without
    new successes and failures; it cannot authorize policy RL on demonstrations.
    """
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    if (
        type(split_seed) is not int
        or type(allow_value_pretrain) is not bool
        or type(skip_invalid_rollouts) is not bool
    ):
        raise ValueError("Invalid split seed or value-pretrain flag")
    checkpoint = Path(checkpoint).expanduser().resolve()
    demo_root = Path(demo_root).expanduser().resolve()
    split_plan = Path(split_plan).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing manifest: {output}")
    contract = _contract(checkpoint)
    info, demos = _dataset(demo_root, contract)
    plan = _read_json(split_plan)
    train, val = plan.get("train_episodes"), plan.get("validation_episodes")
    if not isinstance(train, list) or not isinstance(val, list) or not train or not val:
        raise ValueError("An explicit original train/validation episode split is required")
    if (
        any(type(index) is not int for index in train + val)
        or len(set(train + val)) != len(train + val)
        or set(train + val) != set(demos)
    ):
        raise ValueError("Original split has overlap, duplicates or missing episodes")
    tasks_path = demo_root / "meta/tasks.parquet"
    task = ""
    if tasks_path.exists():
        import pyarrow.parquet as pq

        tasks = pq.read_table(tasks_path).to_pylist()
        if len(tasks) != 1 or not isinstance(tasks[0].get("task"), str):
            raise ValueError("First experiment requires one unambiguous demonstration task")
        task = tasks[0]["task"]
    if not task:
        raise ValueError("Demonstration task metadata is required")
    episodes = []
    for index in train + val:
        length = len(demos[index]["rows"])
        episodes.append(
            {
                "episode_id": f"demo:{index}",
                "dataset_root": str(demo_root),
                "episode_index": index,
                "source": "demo",
                "outcome": "success",
                "assisted": True,
                "split": "train" if index in train else "val",
                "frames": length,
                "fps": float(info["fps"]),
                "terminated": True,
                "truncated": False,
                "task": task,
                **contract,
                "frame_times": demos[index]["frame_times"],
                "valid_frame_indices": list(range(length)),
                "policy_frame_indices": list(range(length)),
                "segment_ids": [0] * length,
                "sidecar": None,
                "info_sha256": _sha256(demo_root / "meta/info.json"),
            }
        )
    sidecars: set[Path] = set()
    for candidate in rollout_roots:
        path = Path(candidate).expanduser().resolve()
        if path.is_file():
            if path.name != "rl_episode.json":
                raise ValueError("Rollout input file must be rl_episode.json")
            sidecars.add(path)
        elif path.is_dir():
            found = set(path.rglob("rl_episode.json"))
            if not found:
                raise ValueError(f"Rollout directory contains no labelled provenance sidecars: {path}")
            sidecars.update(found)
        else:
            raise FileNotFoundError(path)
    rollouts, rejected = [], []
    for sidecar in sorted(sidecars):
        try:
            rollouts.append(_rollout(sidecar, contract, checkpoint))
        except (ValueError, OSError) as exc:
            if not skip_invalid_rollouts:
                raise
            rejected.append({"sidecar": str(sidecar), "reason": str(exc), "error_type": type(exc).__name__})
    identities = {(episode["dataset_root"], episode["episode_index"]) for episode in episodes}
    episode_ids = {episode["episode_id"] for episode in episodes}
    for episode in rollouts:
        identity = episode["dataset_root"], episode["episode_index"]
        if identity in identities or episode["episode_id"] in episode_ids:
            raise ValueError("Duplicate demonstration/rollout episode identity")
        if episode["task"] != task:
            raise ValueError("Rollout task differs from demonstration task")
        identities.add(identity)
        episode_ids.add(episode["episode_id"])
    for outcome in ("success", "failure"):
        group = [episode for episode in rollouts if episode["outcome"] == outcome]
        group.sort(
            key=lambda episode: hashlib.sha256(f"{split_seed}:{episode['episode_id']}".encode()).hexdigest()
        )
        count = (
            min(len(group) - 1, max(1, math.ceil(len(group) * validation_fraction))) if len(group) >= 2 else 0
        )
        for position, episode in enumerate(group):
            episode["split"] = "val" if position < count else "train"
    episodes.extend(rollouts)
    errors = _policy_data_errors(episodes)
    if errors and not allow_value_pretrain:
        raise ValueError("; ".join(errors))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "training_quality_filter": dict(TRAINING_FEEDBACK_QUALITY_FILTER),
        "base_checkpoint": str(checkpoint),
        "demo_root": str(demo_root),
        "checkpoint_config_sha256": _sha256(checkpoint / "config.json"),
        "contract": contract,
        "phase": "value_pretrain" if allow_value_pretrain else "policy_rl",
        "policy_data_ready": not errors,
        "policy_data_errors": errors,
        "skip_invalid_rollouts": skip_invalid_rollouts,
        "rejected_rollouts": rejected,
        "original_split_plan": str(split_plan),
        "original_split_sha256": _sha256(split_plan),
        "split_seed": split_seed,
        "rollout_validation_fraction": validation_fraction,
        "episodes": episodes,
        "counts": dict(
            Counter(f"{episode['source']}/{episode['split']}/{episode['outcome']}" for episode in episodes)
        ),
        "limitations": [
            "Demonstrations are not new autonomous experience",
            "Human-labelled outcomes are not force measurements",
            "Assisted rollout import is not implemented in this first version",
        ],
    }
    manifest["dataset_files"] = {
        root: {
            str(file.relative_to(Path(root))): _sha256(file)
            for file in sorted((Path(root) / "data").rglob("*.parquet"))
        }
        for root in sorted({episode["dataset_root"] for episode in episodes})
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output)
    return manifest


def load_manifest(path: str | Path, *, require_policy_data: bool = True) -> dict[str, Any]:
    """Load a frozen manifest and reject changed provenance or holdout leakage."""
    manifest = _read_json(Path(path))
    if manifest.get("training_quality_filter") != TRAINING_FEEDBACK_QUALITY_FILTER:
        raise ValueError("Rollout training-quality filter changed; prepare a new manifest")
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("phase") not in {
        "value_pretrain",
        "policy_rl",
    }:
        raise ValueError("Unknown RECAP manifest schema or training phase")
    checkpoint = Path(manifest["base_checkpoint"])
    if (
        _sha256(checkpoint / "config.json") != manifest["checkpoint_config_sha256"]
        or _contract(checkpoint) != manifest["contract"]
    ):
        raise ValueError("Base checkpoint contract changed after manifest preparation")
    plan_path = Path(manifest["original_split_plan"])
    if _sha256(plan_path) != manifest["original_split_sha256"]:
        raise ValueError("Original episode split changed after manifest preparation")
    plan = _read_json(plan_path)
    seen, identities = set(), set()
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Manifest has no episodes")
    rejected = manifest.get("rejected_rollouts", [])
    if not isinstance(rejected, list) or any(
        not isinstance(item, dict)
        or not isinstance(item.get("sidecar"), str)
        or not isinstance(item.get("reason"), str)
        or not item["reason"]
        for item in rejected
    ):
        raise ValueError("Manifest rejected-rollout audit is malformed")
    if {item["sidecar"] for item in rejected} & {episode.get("sidecar") for episode in episodes}:
        raise ValueError("A rejected rollout cannot also be a training episode")
    demo_specs = [episode for episode in episodes if episode.get("source") == "demo"]
    if {episode.get("episode_index") for episode in demo_specs} != set(
        plan["train_episodes"] + plan["validation_episodes"]
    ) or any(episode.get("dataset_root") != manifest.get("demo_root") for episode in demo_specs):
        raise ValueError("Manifest must retain the complete original demonstration split")
    files_by_root = manifest.get("dataset_files", {})
    if set(files_by_root) != {episode["dataset_root"] for episode in episodes}:
        raise ValueError("Manifest dataset fingerprints are incomplete")
    for root, signatures in files_by_root.items():
        root_path = Path(root).resolve()
        present = {str(file.relative_to(root_path)) for file in (root_path / "data").rglob("*.parquet")}
        if set(signatures) != present:
            raise ValueError("Dataset parquet files changed after manifest preparation")
        for relative, digest in signatures.items():
            file = (root_path / relative).resolve()
            if not file.is_relative_to(root_path / "data") or _sha256(file) != digest:
                raise ValueError("Dataset frame data changed after manifest preparation")
    for episode in episodes:
        identity = episode["dataset_root"], episode["episode_index"]
        if episode["episode_id"] in seen or identity in identities:
            raise ValueError("Manifest repeats an episode")
        seen.add(episode["episode_id"])
        identities.add(identity)
        if (
            episode.get("source") not in {"demo", "rollout"}
            or episode.get("outcome") not in {"success", "failure"}
            or episode.get("split") not in {"train", "val"}
        ):
            raise ValueError("Unknown manifest source, outcome or split")
        if (
            type(episode.get("assisted")) is not bool
            or not isinstance(episode.get("task"), str)
            or not episode["task"].strip()
        ):
            raise ValueError("Manifest episode needs an explicit assisted flag and task")
        if episode.get("terminated") is not True or episode.get("truncated") is not False:
            raise ValueError("Manifest episode has no known task termination")
        if (
            episode["action_names"] != manifest["contract"]["action_names"]
            or episode["camera_keys"] != manifest["contract"]["camera_keys"]
        ):
            raise ValueError("Manifest episode contract disagrees with policy")
        if episode["source"] == "demo":
            expected = (
                "train"
                if episode["episode_index"] in plan["train_episodes"]
                else "val"
                if episode["episode_index"] in plan["validation_episodes"]
                else None
            )
            if episode["split"] != expected:
                raise ValueError("Original demonstration holdout would leak into training")
            if episode["outcome"] != "success" or not episode["assisted"]:
                raise ValueError("Demonstrations must remain expert success examples")
        else:
            if (
                _sha256(Path(episode["sidecar"])) != episode["sidecar_sha256"]
                or _sha256(Path(episode["provenance_file"])) != episode["provenance_sha256"]
            ):
                raise ValueError("Rollout provenance or outcome changed after manifest preparation")
            meta = _read_json(Path(episode["sidecar"]))
            if (
                meta.get("quality", {}).get("valid") is not True
                or meta["quality"].get("error")
                or meta.get("outcome") != episode["outcome"]
            ):
                raise ValueError("Invalid or relabelled rollout cannot enter training")
            source = Path(episode["source_checkpoint"])
            if (
                _contract(source) != manifest["contract"]
                or _sha256(source / "config.json") != episode["source_checkpoint_config_sha256"]
            ):
                raise ValueError("Rollout source checkpoint changed after manifest preparation")
            rebuilt = _rollout(Path(episode["sidecar"]), manifest["contract"], checkpoint)
            for key in (
                "episode_id",
                "dataset_root",
                "episode_index",
                "frames",
                "fps",
                "task",
                "assisted",
                "frame_times",
                "valid_frame_indices",
                "policy_frame_indices",
                "segment_ids",
                "training_quality_filter",
            ):
                if episode.get(key) != rebuilt[key]:
                    raise ValueError(f"Manifest rollout {key} differs from recorded provenance")
        if _sha256(Path(episode["dataset_root"]) / "meta/info.json") != episode["info_sha256"]:
            raise ValueError("Dataset metadata changed after manifest preparation")
        length = episode["frames"]
        if type(length) is not int or length <= 0 or len(episode["frame_times"]) != length:
            raise ValueError("Manifest episode frame count is invalid")
        times = _finite_vector(episode["frame_times"], "frame_times")
        if np.any(np.diff(times) <= 0):
            raise ValueError("Manifest episode time is not increasing")
        _segments(episode["segment_ids"], length)
        for key in ("valid_frame_indices", "policy_frame_indices"):
            indices = episode[key]
            if (
                not indices
                or any(type(index) is not int or not 0 <= index < length for index in indices)
                or indices != sorted(set(indices))
            ):
                raise ValueError(f"Invalid manifest {key}")
        if not set(episode["policy_frame_indices"]) <= set(episode["valid_frame_indices"]):
            raise ValueError("Policy frames must have real command provenance")
    errors = _policy_data_errors(episodes)
    if require_policy_data and (manifest["phase"] != "policy_rl" or errors):
        raise ValueError(
            "Formal policy RL is not allowed for this manifest: "
            + "; ".join(errors or ["value_pretrain phase"])
        )
    return manifest
