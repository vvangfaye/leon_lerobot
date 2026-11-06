"""Opt-in approximate alignment of old raw proposals for a success-filtered pilot.

This is not strict RECAP admission and estimates no advantage. Every sampled
sent target must fit the unchanged interpolation geometry and a single bounded
execution clock. Images are nearby recorded observations, not claimed to be the
original policy input. Missing endpoints and unexplained geometry stay rejected.
Original recordings are read-only; the independent annotation is reproducible.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .action_chunks import _commands, _interpolation_durations, _read_frames, reconstruct_action_chunks
from .pipeline import file_hash, read_manifest, write_json

SCHEMA = "lerobot.pi05.legacy_raw_macro_pilot.v1"


@dataclass(frozen=True)
class LegacyAlignmentConfig:
    max_command_latency_seconds: float = 0.05
    timestamp_tolerance_seconds: float = 0.002
    joint_geometry_tolerance_rad: float = 1e-4
    gripper_geometry_tolerance_m: float = 3e-6
    max_extra_prediction_latency_seconds: float = 0.15
    max_anchor_error_seconds: float = 0.18
    max_feedback_age_seconds: float = 0.1
    max_camera_age_seconds: float = 0.1
    max_anchor_joint_range_rad: float = 0.04
    max_anchor_gripper_range_m: float = 0.003
    max_missing_command_fraction: float = 0.05
    max_missing_command_run: int = 2

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= item.default:
                raise ValueError(f"Legacy configuration can only tighten finite default bounds: {item.name}")
        if type(self.max_missing_command_run) is not int:
            raise ValueError("Missing command run must be an integer")


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1] + 1e-10:
            merged[-1] = merged[-1][0], max(high, merged[-1][1])
        else:
            merged.append((low, high))
    return merged


def _phase_intervals(
    action: np.ndarray, points: np.ndarray, bounds: np.ndarray, tolerance: np.ndarray
) -> list[tuple[float, float]]:
    """Solve every component's line-segment inequality, without moving the curve."""
    delta = np.diff(points, axis=0)
    low, high = np.zeros(len(delta)), np.ones(len(delta))
    for dimension in range(points.shape[1]):
        nonzero = np.abs(delta[:, dimension]) > 1e-12
        left = np.divide(
            action[dimension] - tolerance[dimension] - points[:-1, dimension],
            delta[:, dimension],
            out=np.zeros(len(delta)),
            where=nonzero,
        )
        right = np.divide(
            action[dimension] + tolerance[dimension] - points[:-1, dimension],
            delta[:, dimension],
            out=np.ones(len(delta)),
            where=nonzero,
        )
        stationary = np.abs(action[dimension] - points[:-1, dimension]) <= tolerance[dimension]
        low = np.maximum(low, np.where(nonzero, np.minimum(left, right), np.where(stationary, 0, 2)))
        high = np.minimum(high, np.where(nonzero, np.maximum(left, right), 1))
    duration = np.diff(bounds)
    return _merge(
        [
            (float(bounds[i] + low[i] * duration[i]), float(bounds[i] + high[i] * duration[i]))
            for i in np.flatnonzero(low <= high)
        ]
    )


def _fit_clock(
    commands: list[dict], points: np.ndarray, plan_at: float, config: LegacyAlignmentConfig
) -> dict:
    duration = _interpolation_durations(points)
    bounds = np.r_[0, np.cumsum(duration)]
    tolerance = np.r_[
        np.full(points.shape[1] - 1, config.joint_geometry_tolerance_rad), config.gripper_geometry_tolerance_m
    ]
    first_sent = commands[0]["sent_at"]
    intervals = [(max(plan_at, first_sent - config.max_command_latency_seconds), first_sent)]
    phase_evidence = []
    for command in commands:
        phases = _phase_intervals(command["action"], points, bounds, tolerance)
        if not phases:
            raise ValueError(
                "Actual command is geometrically inconsistent with the raw plan (possible clamp)"
            )
        possible = []
        for phase_low, phase_high in phases:
            earliest = command["sent_at"] - config.max_command_latency_seconds - phase_high
            latest = command["sent_at"] + config.timestamp_tolerance_seconds - phase_low
            for low, high in intervals:
                if max(low, earliest) <= min(high, latest):
                    possible.append((max(low, earliest), min(high, latest)))
        intervals = _merge(possible)
        if not intervals:
            raise ValueError("Raw geometry cannot share one execution clock within the bounded send latency")
        phase_evidence.append(phases)

    def monotone_at(start: float) -> bool:
        previous_phase = 0.0
        for command, phases in zip(commands, phase_evidence, strict=True):
            low = max(previous_phase, command["sent_at"] - start - config.max_command_latency_seconds)
            high = command["sent_at"] - start + config.timestamp_tolerance_seconds
            possible = [max(low, left) for left, right in phases if max(low, left) <= min(high, right)]
            if not possible:
                return False
            previous_phase = min(possible)
        return True

    if not any(monotone_at(start) for low, high in intervals for start in (low, (low + high) / 2, high)):
        raise ValueError("Actual targets cannot follow a monotone interpolation phase")
    latest_start = max(high for _, high in intervals)
    conservative_phase = commands[-1]["sent_at"] - latest_start - config.max_command_latency_seconds
    covered = bounds[1:] <= conservative_phase
    endpoint_observed = bool(np.allclose(commands[-1]["action"], points[-1], atol=2e-6, rtol=0))
    full_time = commands[-1]["sent_at"] - latest_start >= bounds[-1] - config.timestamp_tolerance_seconds
    complete = endpoint_observed and full_time
    if complete:
        covered[:] = True
    return {
        "started_at_intervals": [list(v) for v in intervals],
        "started_at_uncertainty_seconds": max(high for _, high in intervals)
        - min(low for low, _ in intervals),
        "first_observed_sent_at": first_sent,
        "last_observed_sent_at": commands[-1]["sent_at"],
        "endpoint_snapshot_source": commands[-1]["source"],
        "completion_clock": "original command.sent_at; later hold frame observed_at never adds duration",
        "planned_execution_seconds": float(bounds[-1]),
        "complete": bool(complete),
        "endpoint_actually_observed": endpoint_observed,
        "full_duration_supported": bool(full_time),
        "executed_mask": covered.tolist(),
        "coverage_is_estimated": True,
        "geometry_joint_tolerance_rad": config.joint_geometry_tolerance_rad,
        "geometry_gripper_tolerance_m": config.gripper_geometry_tolerance_m,
        "max_command_latency_seconds": config.max_command_latency_seconds,
        "all_observed_commands_matched": True,
        "geometry_scope": "every recorded actual target; unobserved command IDs are not fabricated",
        "observed_command_ids": [c["id"] for c in commands],
    }


def _anchor(
    table: dict,
    records: list[dict],
    plan_at: float,
    inference_ms: float,
    previous: dict | None,
    config: LegacyAlignmentConfig,
) -> tuple[int, dict]:
    if not math.isfinite(inference_ms) or inference_ms < 0:
        raise ValueError("Inference duration is not finite and nonnegative")
    upper = plan_at - inference_ms / 1000
    # Runtime captured only after the recorder was created and after the prior
    # chunk's final send. The unmeasured host/RPC time is bounded, not assumed zero.
    lower = max(
        table["clock_origin"],
        upper - config.max_extra_prediction_latency_seconds,
        previous["sent_at"] if previous else -math.inf,
    )
    if upper < lower or upper < table["observed_at"][0]:
        raise ValueError("The possible policy input predates available recorded images")
    candidates = np.flatnonzero((table["observed_at"] >= lower) & (table["observed_at"] <= upper))
    if not len(candidates):
        raise ValueError("No recorded input observation lies in the causal prediction time window")
    index = int(candidates[0])
    selected = float(table["observed_at"][index])
    error = max(abs(selected - lower), abs(selected - upper))
    if error > config.max_anchor_error_seconds:
        raise ValueError("Approximate observation time uncertainty exceeds the explicit pilot budget")
    state_range = np.ptp(table["observation.state"][candidates], axis=0)
    if (
        state_range[:-1].max() > config.max_anchor_joint_range_rad
        or state_range[-1] > config.max_anchor_gripper_range_m
    ):
        raise ValueError("Candidate input observations vary too much in physical state")
    record = records[index]
    feedback_age = [selected - stamp for stamp in record["feedback_timestamps"].values()]
    camera_age = [selected - stamp for stamp in record["camera_timestamps"].values()]
    if (
        not feedback_age
        or not camera_age
        or any(
            not math.isfinite(x) or not -0.01 <= x <= config.max_feedback_age_seconds for x in feedback_age
        )
    ):
        raise ValueError("Approximate input observation has stale or missing physical feedback")
    if any(not math.isfinite(x) or not -0.01 <= x <= config.max_camera_age_seconds for x in camera_age):
        raise ValueError("Approximate input observation has stale or missing camera frames")
    return index, {
        "estimated": True,
        "method": "earliest recorded frame in causal post-send / pre-inference window",
        "possible_input_observed_at": [float(lower), float(upper)],
        "selected_observed_at": selected,
        "max_timestamp_error_seconds": error,
        "window_width_seconds": upper - lower,
        "selected_offset_from_window_midpoint_seconds": selected - (lower + upper) / 2,
        "candidate_frame_indices": candidates.tolist(),
        "candidate_state_range": state_range.tolist(),
        "feedback_age_seconds": feedback_age,
        "camera_age_seconds": camera_age,
        "unmeasured_host_latency_bound_seconds": config.max_extra_prediction_latency_seconds,
        "scope": "approximate nearby recorded image/state, never an exact original policy input claim",
    }


def align_legacy_action_chunks(
    dataset_root: str | Path,
    *,
    allow_approximate_pilot: bool = False,
    expected_checkpoint: str | Path | None = None,
    chunk_size: int = 50,
    config: LegacyAlignmentConfig | None = None,
) -> dict:
    if allow_approximate_pilot is not True:
        raise ValueError("Approximate legacy alignment requires explicit allow_approximate_pilot=True")
    config = config or LegacyAlignmentConfig()
    result = reconstruct_action_chunks(
        dataset_root, expected_checkpoint=expected_checkpoint, chunk_size=chunk_size
    )
    root = Path(result["dataset_root"])
    metadata = json.loads((root / "rl_episode.json").read_text())
    if (
        metadata.get("quality", {}).get("valid") is not True
        or metadata.get("quality", {}).get("error")
        or metadata.get("outcome") not in {"success", "failure"}
        or metadata.get("assisted") is not False
        or metadata.get("terminated") is not True
        or metadata.get("truncated") is not False
    ):
        raise ValueError("Legacy pilot still requires healthy, human-labeled unassisted terminated episodes")
    table, records, _ = _read_frames(root, metadata["frames"], len(result["action_names"]))
    commands = _commands(records, len(result["action_names"]))
    chunks = json.loads((root / "inference.json").read_text())["chunks"]
    aligned = []
    for index, original in enumerate(chunks):
        entry = {
            "episode_id": metadata["episode_id"],
            "chunk_id": f"legacy:{index:06d}",
            "source_chunk_index": index,
            "source": "rollout",
            "outcome": metadata["outcome"],
            "raw_actions": original.get("predicted_actions"),
            "approximate": True,
            "selection_method": "terminal_success_filter",
            "observation_frame_index": None,
            "alignment_eligible": False,
            "selected_actor": False,
            "strict_supervision_valid": False,
            "complete": False,
            "rejection_reasons": [],
        }
        try:
            if "schema_version" in original:
                raise ValueError(
                    "This pilot is only for old unversioned chunks; use strict admission for new records"
                )
            raw = result["chunks"][index]["raw_actions"]
            if raw is None or np.any((raw[:, -1] < 0) | (raw[:, -1] > 0.1)):
                raise ValueError("Raw plan is malformed or requires gripper clamping")
            plan_at = table["clock_origin"] + original["at"]
            next_at = table["clock_origin"] + chunks[index + 1]["at"] if index + 1 < len(chunks) else math.inf
            previous = next((c for c in reversed(commands) if c["sent_at"] < plan_at), None)
            selected = [c for c in commands if plan_at <= c["sent_at"] < next_at]
            if len(selected) < 2 or not any(c["source"] == "policy" for c in selected):
                raise ValueError("Raw chunk has insufficient actual policy command evidence")
            first_expected = previous["id"] + 1 if previous else 1
            if selected[0]["id"] != first_expected:
                raise ValueError(
                    "The initial actual command was not recorded; initial interpolation cannot be reconstructed"
                )
            ids = np.array([c["id"] for c in selected])
            times = np.array([c["sent_at"] for c in selected])
            missing = int(ids[-1] - ids[0] + 1 - len(ids))
            fraction = missing / int(ids[-1] - ids[0] + 1)
            if (
                fraction > config.max_missing_command_fraction
                or (np.diff(ids) - 1).max() > config.max_missing_command_run
                or np.diff(times).max() > 0.15
            ):
                raise ValueError("Missing actual command coverage exceeds the explicit pilot limits")
            points = np.vstack([selected[0]["action"], raw])
            if np.abs(np.diff(points[:, :-1], axis=0)).max() > 0.20 + 1e-6:
                raise ValueError("Raw adjacent targets violate the original interpolation contract")
            execution = _fit_clock(selected, points, plan_at, config)
            execution.update(
                {
                    "observed_command_count": len(selected),
                    "missing_command_ids": missing,
                    "missing_command_fraction": fraction,
                    "initial_point_is_first_actual_target_estimate": True,
                }
            )
            entry.update({"execution_evidence": execution, "complete": execution["complete"]})
            anchor, evidence = _anchor(table, records, plan_at, original["inference_ms"], previous, config)
            entry.update({"observation_frame_index": anchor, "observation_anchor": evidence})
            if not execution["complete"]:
                raise ValueError(
                    "Raw tail has no observed final endpoint / full-duration evidence; prefix is audit-only"
                )
            entry["alignment_eligible"] = True
            entry["selected_actor"] = metadata["outcome"] == "success"
        except (ValueError, KeyError, TypeError, IndexError) as error:
            entry["rejection_reasons"].append(str(error))
        aligned.append(entry)
    return {
        "schema": SCHEMA,
        "dataset_root": str(root),
        "episode_id": metadata["episode_id"],
        "source_hashes": result["source_sha256"],
        "config": asdict(config),
        "chunks": aligned,
    }


def _build(manifest: dict, manifest_file: Path, config: LegacyAlignmentConfig) -> dict:
    base_config = json.loads((Path(manifest["base_checkpoint"]) / "config.json").read_text())
    horizon = base_config["chunk_size"]
    chunks, episodes_audit, counts, source_hashes = [], [], Counter(), {}
    for episode in manifest["episodes"]:
        if episode["source"] != "rollout":
            continue
        result = align_legacy_action_chunks(
            episode["dataset_root"],
            allow_approximate_pilot=True,
            expected_checkpoint=episode["source_checkpoint"],
            chunk_size=horizon,
            config=config,
        )
        if result["episode_id"] != episode["episode_id"]:
            raise ValueError("Legacy episode identity changed from the original manifest")
        source_hashes[episode["episode_id"]] = result["source_hashes"]
        episodes_audit.append(
            {
                "episode_id": episode["episode_id"],
                "dataset_root": episode["dataset_root"],
                "split": episode["split"],
                "outcome": episode["outcome"],
            }
        )
        for chunk in result["chunks"]:
            chunk["split"] = episode["split"]
            counts["raw_chunks"] += 1
            counts["complete_clock_geometry_matched"] += int(chunk["complete"])
            counts["alignment_eligible"] += int(chunk["alignment_eligible"])
            counts["selected_actor_chunks"] += int(chunk["selected_actor"])
            counts[f"{episode['split']}/{episode['outcome']}/eligible"] += int(chunk["alignment_eligible"])
            counts[f"{episode['split']}/selected_actor_chunks"] += int(chunk["selected_actor"])
            chunks.append(chunk)
    blocked = [
        f"No approximately aligned complete successful raw macro in {split}"
        for split in ("train", "val")
        if not counts[f"{split}/selected_actor_chunks"]
    ]
    return {
        "schema": SCHEMA,
        "status": "blocked" if blocked else "ready",
        "approximate": True,
        "selection_method": "terminal_success_filter",
        "legacy_producer_contract": {
            "hold_snapshot_semantics": "capture copies the last real policy-send event and only relabels source to hold; id, sent_at and action remain unchanged",
            "sdk_hold_is_not_a_new_logged_command": True,
            "completion_uses_original_sent_at_not_hold_observation_time": True,
            "unversioned_producer_assumption": "Known historical recorder behavior; the unversioned data alone cannot authenticate a fabricated new-ID hold event",
        },
        "value_model_used_for_actor": False,
        "advantage_estimated": False,
        "manifest": str(manifest_file),
        "manifest_sha256": file_hash(manifest_file),
        "episodes": manifest["episodes"],
        "episode_alignment_audit": episodes_audit,
        "base_checkpoint": manifest["base_checkpoint"],
        "chunk_size": horizon,
        "config": asdict(config),
        "chunks": chunks,
        "stats": dict(counts),
        "source_hashes": source_hashes,
        "blocking_reasons": blocked,
        "limitations": [
            "Approximate input observations and sampled command evidence are not strict causal replay",
            "Terminal-success filtering is not a positive-advantage estimate or a robot-success guarantee",
            "Unobserved commands are counted, never synthesized; partial/unexplained raw plans are excluded",
        ],
    }


def prepare_legacy_alignment(
    manifest_path: str | Path,
    output: str | Path,
    *,
    allow_approximate_pilot: bool = False,
    config: LegacyAlignmentConfig | None = None,
) -> dict:
    if allow_approximate_pilot is not True:
        raise ValueError("Legacy pilot requires explicit allow_approximate_pilot=True")
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise ValueError(f"Refusing to replace an existing alignment artifact: {output}")
    manifest, manifest_file = read_manifest(manifest_path)
    report = _build(manifest, manifest_file, config or LegacyAlignmentConfig())
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    if report["status"] != "ready":
        raise ValueError(f"Approximate alignment blocked; audit saved to {output}")
    return report


def load_legacy_alignment(
    manifest_path: str | Path, labels: str | Path, *, allow_approximate_pilot: bool = False
) -> tuple[dict, dict]:
    if allow_approximate_pilot is not True:
        raise ValueError("Legacy pilot requires explicit allow_approximate_pilot=True")
    path = Path(labels).expanduser().resolve()
    annotation = json.loads(path.read_text())
    if (
        annotation.get("schema") != SCHEMA
        or annotation.get("status") != "ready"
        or annotation.get("approximate") is not True
    ):
        raise ValueError("Expected a ready independent approximate legacy-pilot annotation")
    manifest, manifest_file = read_manifest(manifest_path)
    expected = _build(manifest, manifest_file, LegacyAlignmentConfig(**annotation["config"]))
    if expected != annotation or expected["status"] != "ready":
        raise ValueError("Legacy alignment sources, whole-episode splits or selections changed")
    return manifest, annotation
