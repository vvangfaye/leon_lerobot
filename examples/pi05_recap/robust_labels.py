"""Conservative whole-macro labels from verified raw plans and episode-OoF values.

No positive fraction is forced. Uncertain/failed rollouts stay available to the
value learner but are not automatically copied by the actor. Original demos are
retained separately in the manifest for BC and the frozen-policy prior.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .action_chunks import reconstruct_action_chunks
from .pipeline import file_hash, load_cache, read_manifest, stage_directory, write_json
from .robust_value_pipeline import load_value_artifacts

SCHEMA = "lerobot.pi05.recap.chunk_labels.v2"
AUDIT_SCHEMA = "lerobot.pi05.recap.raw_chunk_audit.v1"


def _chunk_size(manifest: dict) -> int:
    config = json.loads((Path(manifest["base_checkpoint"]) / "config.json").read_text())
    size = config.get("chunk_size")
    if type(size) is not int or size < 1 or config.get("n_action_steps") != size:
        raise ValueError("Macro labels require the native checkpoint's full raw action horizon")
    return size


def _audit(manifest: dict, manifest_file: Path, *, legacy: bool = False) -> tuple[dict, dict]:
    size = _chunk_size(manifest)
    episodes, reconstructed, counts, sources = [], {}, Counter(), {}
    for episode in manifest["episodes"]:
        if episode["source"] != "rollout":
            continue
        identity = episode["episode_id"]
        item = {key: episode[key] for key in ("episode_id", "dataset_root", "split", "outcome")}
        try:
            result = reconstruct_action_chunks(
                episode["dataset_root"],
                expected_checkpoint=episode.get("source_checkpoint", manifest["base_checkpoint"]),
                chunk_size=size,
                allow_legacy_timestamp_estimate=legacy,
            )
            if result["episode_id"] != identity:
                raise ValueError("Raw-plan episode identity differs from the manifest")
            item["summary"] = result["summary"]
            item["chunks"] = [
                {
                    key: chunk[key]
                    for key in (
                        "chunk_index",
                        "chunk_id",
                        "observation_frame_index",
                        "complete",
                        "execution_valid",
                        "supervision_valid",
                        "audit_only",
                        "rejection_reasons",
                    )
                }
                | {"executed_mask": chunk["executed_mask"].tolist()}
                for chunk in result["chunks"]
            ]
            sources[identity] = {"dataset_root": result["dataset_root"], "files": result["source_sha256"]}
            reconstructed[identity] = result
            counts.update(result["summary"])
            counts[f"{episode['split']}_strict_supervision_chunks"] += result["summary"][
                "strict_supervision_chunks"
            ]
        except (ValueError, OSError, KeyError, TypeError) as error:
            item["error"] = str(error)
            counts["rejected_episodes"] += 1
        episodes.append(item)
    blocked = []
    if not counts["strict_supervision_chunks"]:
        blocked.append(
            "No strict complete raw policy macros; legacy frame targets cannot supervise the actor"
        )
    for split in ("train", "val"):
        if not counts[f"{split}_strict_supervision_chunks"]:
            blocked.append(f"No strict complete raw policy macro in {split}")
    return {
        "schema": AUDIT_SCHEMA,
        "status": "blocked" if blocked else "ready",
        "manifest": str(manifest_file),
        "manifest_sha256": file_hash(manifest_file),
        "chunk_size": size,
        "action_domain": "raw_policy_chunk",
        "allow_legacy_timestamp_estimate": legacy,
        "legacy_scope": "audit estimates only; never actor supervision",
        "stats": dict(counts),
        "blocking_reasons": blocked,
        "source_hashes": sources,
        "episodes": episodes,
    }, reconstructed


def audit_action_chunks(
    manifest_path: str | Path,
    output: str | Path,
    *,
    allow_legacy_timestamp_estimate: bool = False,
) -> dict:
    """Write an inspectable raw-plan audit, including zero-eligible old datasets."""
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise ValueError(f"Audit output already exists: {output}")
    try:
        manifest, manifest_file = read_manifest(manifest_path)
        report, _ = _audit(manifest, manifest_file, legacy=allow_legacy_timestamp_estimate)
    except (ValueError, OSError, KeyError, TypeError) as error:
        report = {
            "schema": AUDIT_SCHEMA,
            "status": "blocked",
            "manifest": str(Path(manifest_path).resolve()),
            "blocking_reasons": [str(error)],
            "stats": {},
            "episodes": [],
            "source_hashes": {},
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


def _cache_context(manifest: dict, manifest_file: Path, cache: str | Path) -> tuple[Path, dict]:
    directory, metadata = load_cache(cache)
    if metadata["manifest_sha256"] != file_hash(manifest_file):
        raise ValueError("Macro-label manifest and frozen feature cache do not match")
    source = {episode["episode_id"]: episode for episode in manifest["episodes"]}
    cached = {episode["episode_id"]: episode for episode in metadata["episodes"]}
    if len(cached) != len(metadata["episodes"]) or set(cached) != set(source):
        raise ValueError("Feature cache and manifest must have the exact same whole episodes")
    for identity, episode in cached.items():
        for key in ("source", "outcome", "split", "frames", "dataset_root", "episode_index"):
            if episode[key] != source[identity][key]:
                raise ValueError(f"Feature cache changed original episode {identity}: {key}")
        name = episode["file"]
        if Path(name).name != name or not (directory / name).is_file():
            raise ValueError("Cached episode must reference an existing local NPZ file")
    return directory, metadata


def _hashes(manifest_file: Path, cache: Path, cached: dict, value: Path, audit: dict) -> dict:
    return {
        "manifest": file_hash(manifest_file),
        "cache": {
            name: file_hash(cache / name) for name in ["cache.json", *[e["file"] for e in cached["episodes"]]]
        },
        "value": {
            name: file_hash(value / name)
            for name in (
                "value_ensemble.npz",
                "value_quality.json",
                "value_report.json",
                "state.json",
            )
        },
        "raw_rollouts": audit["source_hashes"],
    }


def _score_chunks(
    manifest: dict, cache: Path, cached: dict, result: Any, value_report: dict, raw: dict
) -> tuple[list[dict], dict]:
    spans = {episode["episode_id"]: episode for episode in value_report["episode_spans"]}
    if len(spans) != len(cached["episodes"]):
        raise ValueError("OoF value spans do not match frozen cache episodes")
    floor = float(value_report["train_oof_residual_absolute_p80"])
    multiplier = float(result.config.confidence_multiplier)
    agreement_minimum = float(result.config.minimum_member_agreement)
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("Train-OoF residual floor must be finite and nonnegative")
    if not math.isfinite(multiplier) or multiplier <= 0 or not 0.5 < agreement_minimum <= 1:
        raise ValueError("Conservative macro-label confidence configuration is invalid")
    annotations, counts = [], Counter()
    episode_lookup = {e["episode_id"]: e for e in manifest["episodes"]}
    total = sum(e["frames"] for e in cached["episodes"])
    if (
        result.predictions.shape != (total,)
        or result.uncertainty.shape != (total,)
        or result.members.ndim != 2
        or result.members.shape[1] != total
    ):
        raise ValueError("OoF value arrays do not preserve every original cached frame")
    cursor = 0
    for metadata in cached["episodes"]:
        identity, frames = metadata["episode_id"], metadata["frames"]
        span = spans.get(identity)
        if span is None or span["start"] != cursor or span["stop"] != cursor + frames:
            raise ValueError("OoF prediction spans must follow the exact original cache order")
        cursor += frames
        if identity not in raw:
            continue
        episode = episode_lookup[identity]
        with np.load(cache / metadata["file"], allow_pickle=False) as data:
            returns, valid = data["returns"], data["valid"]
            if returns.shape != (frames,) or valid.shape != (frames,) or valid.dtype != np.bool_:
                raise ValueError("Cached returns/valid mask do not match original episode frames")
            for macro in raw[identity]["chunks"]:
                if not macro["supervision_valid"]:
                    continue
                anchor = macro["observation_frame_index"]
                global_anchor = span["start"] + anchor
                entry = {
                    "episode_id": identity,
                    "chunk_id": macro["chunk_id"],
                    "source": "rollout",
                    "split": episode["split"],
                    "outcome": episode["outcome"],
                    "observation_frame_index": anchor,
                    "raw_actions": macro["raw_actions"].tolist(),
                    "execution": macro["execution"],
                    "positive": False,
                    "selected_actor": False,
                    "advantage": None,
                    "value": None,
                    "return": None,
                    "uncertainty": None,
                    "member_agreement": None,
                    "confidence_margin": None,
                    "exclusion_reason": None,
                }
                counts["strict_complete_macros"] += 1
                mean = float(result.predictions[global_anchor])
                sigma = float(result.uncertainty[global_anchor])
                target = float(returns[anchor])
                members = np.asarray(result.members[:, global_anchor])
                members = members[np.isfinite(members)]
                if (
                    not valid[anchor]
                    or not all(math.isfinite(x) for x in (mean, sigma, target))
                    or sigma < 0
                    or not len(members)
                ):
                    entry["exclusion_reason"] = "Anchor has no valid finite cached return / episode-OoF value"
                    counts["invalid_value_anchors"] += 1
                else:
                    advantage = target - mean
                    margin = multiplier * max(sigma, floor)
                    agreement = float(np.mean(target - members > 0))
                    positive = bool(
                        advantage > margin + 1e-6 * max(1.0, margin) and agreement >= agreement_minimum
                    )
                    selected = positive and episode["outcome"] == "success"
                    entry.update(
                        {
                            "advantage": advantage,
                            "value": mean,
                            "return": target,
                            "uncertainty": sigma,
                            "member_agreement": agreement,
                            "confidence_margin": margin,
                            "positive": positive,
                            "selected_actor": selected,
                            "exclusion_reason": None
                            if selected
                            else (
                                "Failed rollout is value-only in this release"
                                if episode["outcome"] == "failure"
                                else "Advantage does not clear both confidence and member-agreement gates"
                            ),
                        }
                    )
                    counts["scored_macros"] += 1
                    counts["positive_macros"] += int(positive)
                    counts["selected_actor_chunks"] += int(selected)
                    counts[f"{episode['split']}_selected_actor_chunks"] += int(selected)
                annotations.append(entry)
    return annotations, dict(counts)


def _write_stage(target: Path, report: dict) -> None:
    write_json(target / "advantages.json", report)
    write_json(target / "state.json", {"stage": "macro_advantage_labels", "status": report["status"]})


def label_advantages(
    manifest_path: str | Path,
    cache: str | Path,
    value: str | Path,
    output: str | Path,
    *,
    min_rollouts: int = 20,
) -> dict:
    """Save conservative macro labels, or an explicit blocked report before raising."""
    target = stage_directory(output)
    report = {
        "schema": SCHEMA,
        "status": "blocked",
        "stage": "macro_advantage_labels",
        "episodes": [],
        "chunks": [],
        "stats": {},
        "blocking_reasons": [],
        "manifest": str(Path(manifest_path).resolve()),
        "cache": str(Path(cache).resolve()),
        "value": str(Path(value).resolve()),
        "source_hashes": {},
    }
    try:
        manifest, manifest_file = read_manifest(manifest_path)
        report.update(
            {
                "manifest_sha256": file_hash(manifest_file),
                "episodes": manifest["episodes"],
                "base_checkpoint": manifest["base_checkpoint"],
                "chunk_size": _chunk_size(manifest),
            }
        )
        audit, reconstructed = _audit(manifest, manifest_file)
        write_json(target / "action_chunks.json", audit)
        report.update(
            {
                "raw_action_audit": str(target / "action_chunks.json"),
                "raw_action_audit_sha256": file_hash(target / "action_chunks.json"),
                "raw_action_stats": audit["stats"],
                "source_hashes": {
                    "manifest": file_hash(manifest_file),
                    "raw_rollouts": audit["source_hashes"],
                },
            }
        )
        # Policy episode-count/outcome prerequisites remain independent from the
        # macro provenance gate. Neither can be bypassed by fitting a critic.
        read_manifest(manifest_path, policy=True, min_rollouts=min_rollouts)
        if audit["status"] != "ready":
            raise ValueError("; ".join(audit["blocking_reasons"]))
        directory, metadata = _cache_context(manifest, manifest_file, cache)
        ensemble, value_report = load_value_artifacts(value, directory, manifest_file)
        report.update(
            {
                "cache": str(directory),
                "cache_sha256": file_hash(directory / "cache.json"),
                "base_sha256": metadata["base_sha256"],
                "value_ensemble_sha256": value_report["value_ensemble_sha256"],
                "value_quality_status": value_report["quality_status"],
                "confidence_multiplier": ensemble.config.confidence_multiplier,
                "minimum_member_agreement": ensemble.config.minimum_member_agreement,
                "train_oof_residual_absolute_p80": value_report["train_oof_residual_absolute_p80"],
            }
        )
        report["chunks"], report["stats"] = _score_chunks(
            manifest, directory, metadata, ensemble, value_report, reconstructed
        )
        report["source_hashes"] = _hashes(manifest_file, directory, metadata, Path(value).resolve(), audit)
        missing = [
            split
            for split in ("train", "val")
            if not report["stats"].get(f"{split}_selected_actor_chunks", 0)
        ]
        if missing:
            raise ValueError("No trustworthy positive successful complete raw macro in " + ", ".join(missing))
        report["status"] = "ready"
        report["limitations"] = [
            "Ensemble dispersion and train-OoF residual floor are empirical screens, not calibrated confidence",
            "Failure and uncertain rollouts remain value data; this actor stage copies only trusted successful macros",
            "Original successful demos remain separate BC data with a frozen supervised-policy prior",
        ]
        _write_stage(target, report)
        return report
    except (ValueError, OSError, KeyError, TypeError) as error:
        report["blocking_reasons"].append(str(error))
        if not (target / "action_chunks.json").exists():
            write_json(
                target / "action_chunks.json",
                {"schema": AUDIT_SCHEMA, "status": "blocked", "blocking_reasons": [str(error)]},
            )
        _write_stage(target, report)
        raise ValueError(f"Macro actor labels blocked; reports saved to {target}: {error}") from error


def load_actor_labels(
    manifest_path: str | Path,
    labels: str | Path,
    *,
    min_rollouts: int = 20,
) -> tuple[dict, dict]:
    """Re-audit sources and recompute every saved selection before actor training."""
    path = Path(labels).expanduser().resolve()
    if path.is_dir():
        path /= "advantages.json"
    annotation = json.loads(path.read_text())
    if annotation.get("schema") != SCHEMA or annotation.get("status") != "ready":
        raise ValueError("Actor requires ready v2 raw-chunk labels; legacy frame labels are unsupported")
    manifest, manifest_file = read_manifest(manifest_path, policy=True, min_rollouts=min_rollouts)
    if (
        annotation.get("manifest_sha256") != file_hash(manifest_file)
        or annotation.get("episodes") != manifest["episodes"]
    ):
        raise ValueError("Actor labels changed the original manifest / whole-episode split")
    audit_path = path.parent / "action_chunks.json"
    if annotation.get("raw_action_audit") != str(audit_path) or annotation.get(
        "raw_action_audit_sha256"
    ) != file_hash(audit_path):
        raise ValueError("Saved raw-action audit changed after labeling")
    audit, reconstructed = _audit(manifest, manifest_file)
    if audit["status"] != "ready" or json.loads(audit_path.read_text()) != audit:
        raise ValueError("Raw policy macro sources changed after labeling")
    cache, metadata = _cache_context(manifest, manifest_file, annotation["cache"])
    value = Path(annotation["value"]).resolve()
    if annotation.get("source_hashes") != _hashes(manifest_file, cache, metadata, value, audit):
        raise ValueError("Cache / value / raw-plan source hashes changed after labeling")
    ensemble, value_report = load_value_artifacts(value, cache, manifest_file)
    chunks, stats = _score_chunks(manifest, cache, metadata, ensemble, value_report, reconstructed)
    if chunks != annotation.get("chunks") or stats != annotation.get("stats"):
        raise ValueError("Macro labels differ from recomputed OoF confidence / success-only selections")
    for key, expected in {
        "manifest": str(manifest_file),
        "base_checkpoint": manifest["base_checkpoint"],
        "base_sha256": metadata["base_sha256"],
        "cache_sha256": file_hash(cache / "cache.json"),
        "value_ensemble_sha256": value_report["value_ensemble_sha256"],
        "value_quality_status": value_report["quality_status"],
        "chunk_size": _chunk_size(manifest),
        "raw_action_stats": audit["stats"],
        "confidence_multiplier": ensemble.config.confidence_multiplier,
        "minimum_member_agreement": ensemble.config.minimum_member_agreement,
        "train_oof_residual_absolute_p80": value_report["train_oof_residual_absolute_p80"],
    }.items():
        if annotation.get(key) != expected:
            raise ValueError(f"Macro confidence metadata changed: {key}")
    if any(not stats.get(f"{split}_selected_actor_chunks", 0) for split in ("train", "val")):
        raise ValueError("Both train and validation need a selected trustworthy successful macro")
    return manifest, annotation
