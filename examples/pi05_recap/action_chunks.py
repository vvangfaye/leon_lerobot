"""Recover raw policy macro-actions without relabeling interpolated SDK targets.

The raw 50-point prediction is a *plan*, never an actual command log. Actor
supervision requires an exact recorded input observation, an unclamped plan and
evidence that its complete execution reached the final target. Old recordings
can optionally be inspected with timestamp estimates, but remain audit-only.
This module imports neither policies nor robot drivers and does not write data.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ACTION_DOMAIN = "raw_policy_chunk"
PLAN_DOMAIN = "velocity_limited_interpolation"
MAX_COMMAND_LATENCY_SECONDS = 0.05
MAX_COMMAND_GAP_SECONDS = 0.15
MAX_FEEDBACK_AGE_SECONDS = 0.1


def _json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must have finite shape {shape}")
    return result


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_frames(root: Path, frames: int, width: int) -> tuple[dict, list[dict], dict[str, str]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = sorted(root.glob("data/**/*.parquet"))
    if not paths:
        raise ValueError("Raw-plan reconstruction needs recorded parquet observations")
    columns = ["frame_index", "episode_index", "observation.elapsed", "observation.state", "action"]
    table = pa.concat_tables([pq.read_table(path, columns=columns) for path in paths]).to_pydict()
    if table["frame_index"] != list(range(frames)) or table["episode_index"] != [0] * frames or frames < 1:
        raise ValueError("Expected one complete, contiguous recorded episode")
    table["observation.state"] = _array(table["observation.state"], (frames, width), "states")
    table["action"] = _array(table["action"], (frames, width), "sent targets")
    elapsed = np.asarray(table["observation.elapsed"], dtype=np.float64).reshape(-1)
    if elapsed.shape != (frames,) or not np.isfinite(elapsed).all() or np.any(np.diff(elapsed) <= 0):
        raise ValueError("Recorded elapsed time must be finite and strictly increasing")
    table["observation.elapsed"] = elapsed
    provenance_path = root / "rl_provenance.jsonl"
    records = [json.loads(line) for line in provenance_path.read_text().splitlines()]
    if len(records) != frames or [row.get("frame_index") for row in records] != list(range(frames)):
        raise ValueError("Provenance must identify every recorded frame")
    observed = np.array([_number(row.get("observed_at"), "observed_at") for row in records])
    if np.any(np.diff(observed) <= 0):
        raise ValueError("Provenance observation times must be strictly increasing")
    origins = observed - elapsed
    if np.ptp(origins) > 0.05:
        raise ValueError("Recorded elapsed and provenance clocks disagree by more than 50 ms")
    for index, record in enumerate(records):
        command = record.get("command")
        if command is not None and not np.allclose(
            _array(command.get("action"), (width,), "command.action"),
            table["action"][index],
            atol=2e-6,
            rtol=0,
        ):
            raise ValueError("Recorded action differs from its actual command provenance")
    table["observed_at"] = observed
    table["clock_origin"] = float(np.median(origins))
    table["clock_alignment_error_seconds"] = float(np.ptp(origins))
    hashes = {str(path.relative_to(root)): _hash(path) for path in [*paths, provenance_path]}
    return table, records, hashes


def _commands(records: list[dict], width: int) -> list[dict]:
    unique: dict[int, dict] = {}
    previous_id, previous_sent = 0, -math.inf
    for row in records:
        command = row.get("command")
        if command is None:
            if previous_id:
                raise ValueError("Actual command provenance disappears inside an episode")
            continue
        identity = command.get("id")
        if type(identity) is not int or identity < previous_id or identity < 1:
            raise ValueError("Actual command IDs must be positive and nondecreasing")
        sent = _number(command.get("sent_at"), "command.sent_at")
        if sent > row["observed_at"] + 1e-6 or sent < previous_sent:
            raise ValueError("Actual command time is future-dated or out of order")
        if command.get("source") not in {"policy", "hold"}:
            raise ValueError("Raw-plan collection does not support human takeover")
        action = _array(command.get("action"), (width,), "command.action")
        if identity in unique:
            original = unique[identity]
            if (
                original["sent_at"] != sent
                or original.get("chunk_id") != command.get("chunk_id")
                or not np.array_equal(original["action"], action)
            ):
                raise ValueError("One actual command ID has conflicting provenance")
        else:
            unique[identity] = {**command, "action": action, "observed_frame_index": row["frame_index"]}
        previous_id, previous_sent = identity, sent
    return list(unique.values())


def _execution_commands(execution: dict, sampled: list[dict], width: int, identity: int) -> list[dict]:
    """Use the complete post-send owner log, and cross-check frame snapshots."""
    log = execution.get("commands")
    if not isinstance(log, list) or not log:
        raise ValueError("Strict execution needs the complete actual command log")
    if any(c.get("source") != "policy" or c.get("chunk_id") != identity for c in log):
        raise ValueError("Complete command log contains another source or policy chunk")
    result = _commands(
        [{"frame_index": -1, "observed_at": c.get("sent_at"), "command": c} for c in log], width
    )
    first, last = execution.get("first_command_id"), execution.get("last_command_id")
    if (
        type(first) is not int
        or type(last) is not int
        or not 1 <= first <= last
        or [c["id"] for c in result] != list(range(first, last + 1))
        or len(result) != len(log)
    ):
        raise ValueError("Complete actual command log and first/last command IDs disagree")
    by_id = {c["id"]: c for c in result}
    for command in sampled:
        if command.get("chunk_id") != identity and not first <= command["id"] <= last:
            continue
        original = by_id.get(command["id"])
        if (
            original is None
            or command.get("chunk_id") != identity
            or abs(original["sent_at"] - command["sent_at"]) > 1e-6
            or not np.allclose(original["action"], command["action"], atol=2e-6, rtol=0)
        ):
            raise ValueError("Frame command provenance disagrees with the complete execution log")
    return result


def _interpolation_durations(points: np.ndarray) -> np.ndarray:
    delta = np.abs(np.diff(points, axis=0))
    return np.maximum(1 / 30, np.maximum(delta[:, :-1].max(axis=1) / 0.25, delta[:, -1] / 0.02))


def _on_timed_plan(action: np.ndarray, phase: float, points: np.ndarray, bounds: np.ndarray) -> bool:
    """A post-send timestamp can lag the actual interpolated target computation."""
    low = max(0.0, phase - MAX_COMMAND_LATENCY_SECONDS)
    high = min(float(bounds[-1]), phase + 0.002)
    if high < low:
        # A final endpoint can be confirmed after the final interval has ended.
        return phase >= bounds[-1] and np.allclose(action, points[-1], atol=2e-6, rtol=0)
    tolerance = np.r_[np.full(points.shape[1] - 1, 1e-4), 3e-6]
    scaled_action = action / tolerance
    for index in np.flatnonzero((bounds[:-1] <= high) & (bounds[1:] >= low)):
        duration = bounds[index + 1] - bounds[index]
        alpha_low = max(0.0, (low - bounds[index]) / duration)
        alpha_high = min(1.0, (high - bounds[index]) / duration)
        start, delta = points[index] / tolerance, (points[index + 1] - points[index]) / tolerance
        denominator = float(delta @ delta)
        alpha = alpha_low if denominator == 0 else float((scaled_action - start) @ delta) / denominator
        candidate = start + np.clip(alpha, alpha_low, alpha_high) * delta
        if np.max(np.abs(candidate - scaled_action)) <= 1:
            return True
    return False


def _anchor(
    observation: dict, table: dict, records: list[dict], cameras: list[str], channels: list[str], width: int
) -> int:
    index = observation.get("frame_index")
    if type(index) is not int or not 0 <= index < len(records):
        raise ValueError("Exact policy observation must name a recorded frame")
    record = records[index]
    if abs(_number(observation.get("observed_at"), "observation.observed_at") - record["observed_at"]) > 1e-6:
        raise ValueError("Policy input time differs from its recorded observation")
    state = _array(observation.get("state"), (width,), "observation.state")
    if not np.allclose(state, table["observation.state"][index], atol=2e-6, rtol=0):
        raise ValueError("Policy input state differs from its recorded observation")
    for key, identities, maximum_age in (
        ("camera_timestamps", cameras, 0.5),
        ("feedback_timestamps", channels, MAX_FEEDBACK_AGE_SECONDS),
    ):
        stamps = observation.get(key)
        if not isinstance(stamps, dict) or set(stamps) != set(identities):
            raise ValueError(f"Policy input is missing exact {key}")
        for identity, value in stamps.items():
            stamp = _number(value, key)
            if abs(stamp - record.get(key, {}).get(identity, -math.inf)) > 1e-6:
                raise ValueError(f"Policy input {key} differs from its recorded observation")
            if not -0.01 <= record["observed_at"] - stamp <= maximum_age:
                raise ValueError(f"Policy input has stale {key}")
    return index


def _reconstruct_chunk(
    chunk: dict,
    index: int,
    following_at: float,
    *,
    table: dict,
    records: list[dict],
    commands: list[dict],
    cameras: list[str],
    channels: list[str],
    width: int,
    chunk_size: int,
    allow_legacy_timestamp_estimate: bool,
    legacy_rpc_overhead_seconds: float,
) -> dict:
    result = {
        "chunk_index": index,
        "chunk_id": chunk.get("chunk_id"),
        "source": "policy",
        "action_domain": ACTION_DOMAIN,
        "raw_actions": None,
        "observation_frame_index": None,
        "observation_anchor": None,
        "execution_end_frame_index": None,
        "executed_mask": np.zeros(chunk_size, dtype=bool),
        "complete": False,
        "execution_valid": False,
        "strict_supervision_valid": False,
        "supervision_valid": False,
        "audit_only": True,
        "rejection_reasons": [],
    }
    reasons = result["rejection_reasons"]
    try:
        if chunk.get("full_prediction_execution") is False:
            raise ValueError("Prediction tail was intentionally not executed; not a complete actor training chunk")
        raw = _array(chunk.get("predicted_actions"), (chunk_size, width), "predicted_actions")
        result["raw_actions"] = raw
        if np.any((raw[:, -1] < 0) | (raw[:, -1] > 0.1)):
            raise ValueError("Raw gripper plan would require clamping")
        relative_plan_at = table["clock_origin"] + _number(chunk.get("at"), "chunk.at")
        plan_at = _number(chunk.get("planned_at", relative_plan_at), "chunk.planned_at")
        if abs(plan_at - relative_plan_at) > 0.05:
            raise ValueError("Absolute and recorded-relative plan clocks disagree")
        result["planned_at"] = plan_at
        strict = chunk.get("schema_version") == 1 and all(
            isinstance(chunk.get(key), dict) for key in ("observation", "plan", "execution")
        )
        if not strict:
            reasons.append("Legacy chunk has no exact recorded input / execution contract")
            if not allow_legacy_timestamp_estimate:
                return result
            inference_s = _number(chunk.get("inference_ms"), "inference_ms") / 1000
            if inference_s < 0:
                raise ValueError("inference_ms cannot be negative")
            estimated_at = plan_at - inference_s - legacy_rpc_overhead_seconds
            anchor_index = int(np.searchsorted(table["observed_at"], estimated_at, side="right") - 1)
            if anchor_index < 0:
                raise ValueError("Legacy estimated input is before the recorded episode")
            result["observation_anchor"] = {
                "estimated": True,
                "method": "plan_at - inference_ms - explicit RPC overhead estimate",
                "estimated_observed_at": estimated_at,
                "rpc_overhead_seconds": legacy_rpc_overhead_seconds,
                "frame_observed_at": float(table["observed_at"][anchor_index]),
            }
            selected = [c for c in commands if plan_at <= c["sent_at"] < following_at]
            if not selected:
                raise ValueError("Raw prediction has no actually sent commands")
            start = float(selected[0]["sent_at"])
            points = np.vstack([selected[0]["action"], raw])
            durations = _interpolation_durations(points)
            end = float(selected[-1]["sent_at"])
            completed = end - start >= durations.sum() - 0.002 and np.allclose(
                selected[-1]["action"], raw[-1], atol=2e-6, rtol=0
            )
            result["execution_coverage_estimated"] = True
        else:
            identity = chunk["chunk_id"]
            if type(identity) is not int or identity < 1:
                raise ValueError("Strict chunks need a positive integer chunk_id")
            observation, plan, execution = chunk["observation"], chunk["plan"], chunk["execution"]
            anchor_index = _anchor(observation, table, records, cameras, channels, width)
            result["observation_anchor"] = {**observation, "estimated": False}
            if plan.get("action_domain") != PLAN_DOMAIN or plan.get("clamped") is not False:
                raise ValueError(
                    "Actor raw-plan supervision requires a verified unclamped interpolation plan"
                )
            points = _array(plan.get("points"), (chunk_size + 1, width), "plan.points")
            durations = _array(plan.get("durations"), (chunk_size,), "plan.durations")
            if np.any(durations <= 0) or not np.allclose(points[1:], raw, atol=2e-6, rtol=0):
                raise ValueError("Executable plan endpoints differ from raw policy actions")
            if not np.allclose(durations, _interpolation_durations(points), atol=1e-5, rtol=0):
                raise ValueError("Executable plan timing differs from the declared interpolation contract")
            start = _number(execution.get("started_at"), "execution.started_at")
            end = _number(execution.get("ended_at"), "execution.ended_at")
            completed = execution.get("completed")
            if type(completed) is not bool:
                raise ValueError("Execution completion must be explicitly boolean")
            selected = _execution_commands(execution, commands, width, identity)
            result["command_evidence"] = "complete_post_send_execution_log"
            if any(c["sent_at"] < start - 1e-6 or c["sent_at"] > end + 1e-6 for c in selected):
                raise ValueError("Actual commands lie outside their claimed execution window")
            if table["observed_at"][anchor_index] > plan_at + 1e-6:
                raise ValueError("Policy observation occurs after its prediction was planned")
            if completed and (
                end - start < durations.sum() - 0.002
                or selected[-1]["sent_at"] - start < durations.sum() - 0.002
                or not np.allclose(selected[-1]["action"], raw[-1], atol=2e-6, rtol=0)
            ):
                raise ValueError(
                    "Claimed completion did not execute the raw plan's full duration and endpoint"
                )
            result["execution_coverage_estimated"] = False
        result["observation_frame_index"] = anchor_index
        result["plan"] = {"points": points, "durations": durations, "clamped": False if strict else None}
        result["execution"] = {
            "started_at": start,
            "ended_at": end,
            "completed": completed,
            "first_command_id": selected[0]["id"],
            "last_command_id": selected[-1]["id"],
        }
        if start < plan_at - 0.05 or end < start or end >= following_at:
            raise ValueError("Policy chunks overlap or have inconsistent plan/execution time")
        if any(c["sent_at"] > table["observed_at"][-1] + (0.05 if strict else 1e-6) for c in selected):
            raise ValueError("Execution is not supported by actual recorded observations")
        sent = np.array([c["sent_at"] for c in selected])
        if np.any(np.diff(sent) > MAX_COMMAND_GAP_SECONDS):
            raise ValueError("Actual command coverage contains a control gap over 150 ms")
        bounds = np.r_[0.0, np.cumsum(durations)]
        if not any(c["source"] == "policy" for c in selected):
            raise ValueError("A hold-only record is not an executed policy chunk")
        if any(not _on_timed_plan(c["action"], c["sent_at"] - start, points, bounds) for c in selected):
            raise ValueError(
                "Actually sent commands do not follow the raw interpolation plan (possible clamp)"
            )
        safe_phase = max(0.0, float(sent[-1] - start) - MAX_COMMAND_LATENCY_SECONDS)
        result["executed_mask"] = bounds[1:] <= safe_phase
        if completed:
            result["executed_mask"][:] = True
        result["complete"] = bool(completed and result["executed_mask"].all())
        result["execution_valid"] = True
        result["observed_command_count"] = len(selected)
        result["missing_command_ids"] = int(selected[-1]["id"] - selected[0]["id"] + 1 - len(selected))
        end_frame = int(np.searchsorted(table["observed_at"], end, side="left"))
        if end_frame < len(records):
            result["execution_end_frame_index"] = end_frame
        if not result["complete"]:
            reasons.append("Only an actually executed prefix is available; raw tail is not actor supervision")
        result["strict_supervision_valid"] = bool(strict and result["complete"])
        result["supervision_valid"] = result["strict_supervision_valid"]
        result["audit_only"] = not result["strict_supervision_valid"]
    except (ValueError, TypeError, KeyError, IndexError) as error:
        reasons.append(str(error))
    return result


def reconstruct_action_chunks(
    dataset_root: str | Path,
    *,
    expected_checkpoint: str | Path | None = None,
    chunk_size: int = 50,
    allow_legacy_timestamp_estimate: bool = False,
    legacy_rpc_overhead_seconds: float = 0.08,
) -> dict:
    """Return strict raw-plan samples plus rejected/audit-only chunk diagnostics.

    ``allow_legacy_timestamp_estimate`` permits inspection, never actor training.
    Estimated legacy anchors and coverage are explicitly marked and cannot set
    ``supervision_valid``. Parquet ``action`` remains the actual interpolated
    target and is never replaced by the returned ``raw_actions``.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if type(allow_legacy_timestamp_estimate) is not bool:
        raise ValueError("Legacy timestamp estimation must be explicitly boolean")
    if not math.isfinite(legacy_rpc_overhead_seconds) or legacy_rpc_overhead_seconds < 0:
        raise ValueError("Legacy RPC overhead estimate must be finite and nonnegative")
    root = Path(dataset_root).expanduser().resolve()
    episode, manifest = _json(root / "rl_episode.json"), _json(root / "inference.json")
    checkpoint = Path(episode["checkpoint"]).expanduser().resolve()
    if expected_checkpoint is not None and checkpoint != Path(expected_checkpoint).expanduser().resolve():
        raise ValueError("Rollout was generated by a different behavior checkpoint")
    if Path(manifest.get("checkpoint", "")).expanduser().resolve() != checkpoint:
        raise ValueError("Inference and RL behavior checkpoints disagree")
    config = _json(checkpoint / "config.json")
    names, cameras = episode["action_names"], episode["camera_keys"]
    if (
        config.get("type") != "pi05"
        or config.get("chunk_size") != chunk_size
        or config.get("n_action_steps") != chunk_size
        or config.get("rtc_training_max_delay", 0) != 0
        or config.get("rtc_config")
        or episode.get("config", {}).get("space") != "joint"
        or names != config.get("action_feature_names")
        or len(names) < 2
        or not names[-1].endswith("gripper.pos")
        or set(cameras)
        != {k for k in config.get("input_features", {}) if k.startswith("observation.images.")}
    ):
        raise ValueError("Expected the exact non-RTC PI05 joint-space raw-chunk contract")
    frames = episode["frames"]
    if type(frames) is not int or frames < 1:
        raise ValueError("Episode has no recorded observations")
    table, records, hashes = _read_frames(root, frames, len(names))
    commands = _commands(records, len(names))
    if not commands:
        raise ValueError("No actual sent commands are recorded")
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("inference.json has no raw prediction chunks")
    at = np.array([_number(c.get("at"), "chunk.at") for c in chunks])
    if np.any(np.diff(at) <= 0) or np.any(at < 0):
        raise ValueError("Prediction chunks must have strictly increasing plan times")
    identities = [c["chunk_id"] for c in chunks if "chunk_id" in c]
    if len(set(identities)) != len(identities):
        raise ValueError("Policy chunk IDs are duplicated")
    results = [
        _reconstruct_chunk(
            c,
            i,
            table["clock_origin"] + at[i + 1] if i + 1 < len(at) else math.inf,
            table=table,
            records=records,
            commands=commands,
            cameras=cameras,
            channels=episode.get("arm_channels", []),
            width=len(names),
            chunk_size=chunk_size,
            allow_legacy_timestamp_estimate=allow_legacy_timestamp_estimate,
            legacy_rpc_overhead_seconds=legacy_rpc_overhead_seconds,
        )
        for i, c in enumerate(chunks)
    ]
    healthy_labeled = (
        episode.get("quality", {}).get("valid") is True
        and episode.get("assisted") is False
        and episode.get("outcome") in {"success", "failure"}
        and episode.get("terminated") is True
        and episode.get("truncated") is False
    )
    if not healthy_labeled:
        for chunk in results:
            chunk["supervision_valid"] = chunk["strict_supervision_valid"] = False
            chunk["audit_only"] = True
            chunk["rejection_reasons"].append(
                "Actor supervision requires a healthy, unassisted human-labeled terminal episode"
            )
    hashes.update({name: _hash(root / name) for name in ("inference.json", "rl_episode.json")})
    return {
        "schema_version": 1,
        "action_domain": ACTION_DOMAIN,
        "dataset_root": str(root),
        "episode_id": episode["episode_id"],
        "checkpoint": str(checkpoint),
        "chunk_size": chunk_size,
        "action_names": names,
        "camera_keys": cameras,
        "outcome": episode.get("outcome"),
        "source_sha256": hashes,
        "clock_origin_estimate": table["clock_origin"],
        "clock_alignment_error_seconds": table["clock_alignment_error_seconds"],
        "chunks": results,
        "summary": {
            "chunks": len(results),
            "complete_chunks": sum(c["complete"] for c in results),
            "strict_supervision_chunks": sum(c["supervision_valid"] for c in results),
            "legacy_estimated_complete_chunks": sum(
                c["complete"] and c.get("execution_coverage_estimated", False) for c in results
            ),
            "partial_chunks": sum(c["execution_valid"] and not c["complete"] for c in results),
            "rejected_chunks": sum(not c["execution_valid"] for c in results),
        },
    }
