"""Audited CPU value stage for episode-out-of-fold macro-action advantages.

An unsuccessful quality screen still writes a completed diagnostic artifact,
but raises by default so an automated pipeline cannot silently train an actor.
The original in-sample MLP format is intentionally not accepted by this stage.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .data import load_manifest
from .pipeline import file_hash, load_cache, write_json
from .value_quality import (
    ValueQualityConfig,
    ValueQualityResult,
    evaluate_value_quality,
    fit_cross_fitted_value,
    load_regularized_value,
    save_regularized_value,
)

FORMAT = "lerobot.pi05.recap.episode_oof_value.v1"


def _context(cache: str | Path, manifest: str | Path | None = None) -> tuple[Path, dict, dict]:
    directory, metadata = load_cache(cache)
    manifest_path = Path(metadata["manifest"]).expanduser().resolve()
    if manifest is not None and Path(manifest).expanduser().resolve() != manifest_path:
        raise ValueError("Value artifacts require the exact manifest used for the frozen cache")
    source = load_manifest(manifest_path, require_policy_data=False)
    if Path(source["base_checkpoint"]).resolve() != Path(metadata["base_checkpoint"]).resolve():
        raise ValueError("Feature cache and manifest refer to different base checkpoints")
    base = Path(metadata["base_checkpoint"])
    required = {"config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"}
    required.update(path.name for path in base.glob("policy_*_step_*.safetensors"))
    if not required.issubset(metadata["base_sha256"]):
        raise ValueError("Feature cache must fingerprint the complete native policy and its processors")
    reference = {episode["episode_id"]: episode for episode in source["episodes"]}
    if len(reference) != len(metadata["episodes"]):
        raise ValueError("Feature cache and manifest have different episode sets")
    seen = set()
    for episode in metadata["episodes"]:
        identity = episode["episode_id"]
        if identity not in reference or identity in seen:
            raise ValueError("Feature cache has a missing, duplicate or unknown episode")
        seen.add(identity)
        for key in ("source", "outcome", "split", "frames", "dataset_root", "episode_index"):
            if episode[key] != reference[identity][key]:
                raise ValueError(f"Feature cache changed manifest episode {identity}: {key}")
        filename = episode["file"]
        if Path(filename).name != filename or not (directory / filename).is_file():
            raise ValueError("Cached episode must reference an existing local NPZ file")
    return directory, metadata, source


def _flatten(
    directory: Path, metadata: dict, *, with_features: bool
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, list[dict]]:
    features, returns, valid, spans = [], [], [], []
    cursor, dimension = 0, None
    for episode in metadata["episodes"]:
        with np.load(directory / episode["file"], allow_pickle=False) as cached:
            y, mask = cached["returns"].copy(), cached["valid"].copy()
            if y.shape != (episode["frames"],) or mask.shape != y.shape or mask.dtype != np.bool_:
                raise ValueError(f"Cached return/valid shape differs from episode {episode['episode_id']}")
            if with_features:
                x = cached["features"].astype(np.float32)
                if (
                    x.ndim != 2
                    or x.shape[0] != episode["frames"]
                    or (dimension is not None and x.shape[1] != dimension)
                ):
                    raise ValueError("Cached feature dimensions must agree across all original episodes")
                dimension = x.shape[1]
                features.append(x)
        returns.append(y)
        valid.append(mask)
        spans.append(
            {
                **{
                    key: episode[key]
                    for key in (
                        "episode_id",
                        "source",
                        "outcome",
                        "split",
                        "frames",
                        "file",
                        "dataset_root",
                        "episode_index",
                    )
                },
                "start": cursor,
                "stop": cursor + episode["frames"],
            }
        )
        cursor += episode["frames"]
    if not spans:
        raise ValueError("No episodes in frozen feature cache")
    return (
        np.concatenate(features) if with_features else None,
        np.concatenate(returns),
        np.concatenate(valid),
        spans,
    )


def _state_dim(base: str) -> int:
    config = json.loads((Path(base) / "config.json").read_text())
    shape = config.get("input_features", {}).get("observation.state", {}).get("shape")
    if not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int or shape[0] < 1:
        raise ValueError("Base checkpoint must declare a one-dimensional observation.state feature")
    return shape[0]


def _provenance(directory: Path, cache: dict, spans: list[dict]) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "cache": str(directory),
        "cache_sha256": file_hash(directory / "cache.json"),
        "cache_episode_sha256": {
            episode["file"]: file_hash(directory / episode["file"]) for episode in cache["episodes"]
        },
        "manifest": str(Path(cache["manifest"]).resolve()),
        "manifest_sha256": cache["manifest_sha256"],
        "base_checkpoint": str(Path(cache["base_checkpoint"]).resolve()),
        "base_sha256": cache["base_sha256"],
        "episode_spans": spans,
    }


def _quality(result: ValueQualityResult, returns: np.ndarray, valid: np.ndarray, spans: list[dict]) -> dict:
    return evaluate_value_quality(
        returns,
        valid,
        spans,
        result.predictions,
        result.uncertainty,
        result.members,
        cross_fitted=True,
        confidence_multiplier=result.config.confidence_multiplier,
        minimum_member_agreement=result.config.minimum_member_agreement,
    )


def _verify_oof_arrays(result: ValueQualityResult, valid: np.ndarray, spans: list[dict]) -> None:
    """Check the persisted row mapping and exclude fitted-in-sample members."""
    assignments = result.report.get("fold_assignments", {})
    train_ids = {episode["episode_id"] for episode in spans if episode["split"] == "train"}
    if set(assignments) != train_ids or any(
        type(fold) is not int or not 0 <= fold < result.config.folds for fold in assignments.values()
    ):
        raise ValueError("Value artifact has an invalid whole-episode cross-fit assignment")
    if Counter(model.fold for model in result.models) != Counter(
        dict.fromkeys(range(result.config.folds), result.config.ensemble_members)
    ):
        raise ValueError("Value artifact has an incomplete cross-fit ensemble")
    if (
        result.members.shape != (len(result.models), len(valid))
        or result.predictions.shape != valid.shape
        or result.uncertainty.shape != valid.shape
    ):
        raise ValueError("Value artifact frame/member arrays do not match original episode spans")
    for index, model in enumerate(result.models):
        dimension = result.report.get("feature_dim")
        if (
            type(dimension) is not int
            or model.feature_mean.shape != (dimension,)
            or model.feature_std.shape != (dimension,)
            or model.state_dim != result.config.state_dim
            or model.projection.ndim != 2
            or model.projection.shape[0] != dimension - model.state_dim
            or model.coefficients.shape != (model.projection.shape[1] + model.state_dim,)
            or not np.isfinite(model.feature_mean).all()
            or not np.isfinite(model.feature_std).all()
            or not (model.feature_std > 0).all()
            or not np.isfinite(model.coefficients).all()
        ):
            raise ValueError("Saved value member dimensions/statistics do not match its original features")
        expected_excluded = {identity for identity, fold in assignments.items() if fold == model.fold}
        if set(model.excluded_episode_ids) != expected_excluded:
            raise ValueError("Value model does not exclude its assigned whole training episodes")
        expected = np.zeros(len(valid), dtype=bool)
        for episode in spans:
            if episode["split"] == "val" or episode["episode_id"] in expected_excluded:
                expected[episode["start"] : episode["stop"]] = True
        expected &= valid
        if not np.array_equal(np.isfinite(result.members[index]), expected):
            raise ValueError("Saved member values include fitted-in-sample or invalid observations")
    mean = np.nanmean(result.members[:, valid], axis=0)
    std = np.nanstd(result.members[:, valid], axis=0)
    if not np.allclose(result.predictions[valid], mean, rtol=1e-10, atol=1e-10) or not np.allclose(
        result.uncertainty[valid], std, rtol=1e-10, atol=1e-10
    ):
        raise ValueError("Saved predictions/uncertainty do not match eligible OoF ensemble members")
    if not np.isnan(result.predictions[~valid]).all() or not np.isnan(result.uncertainty[~valid]).all():
        raise ValueError("Unobserved/invalid cached frames cannot have actor-ranking values")


def train_value(
    cache: str,
    output: str,
    config: ValueQualityConfig | None = None,
    *,
    audit_only: bool = False,
) -> dict:
    directory, metadata, _ = _context(cache)
    features, returns, valid, spans = _flatten(directory, metadata, with_features=True)
    state_dim = _state_dim(metadata["base_checkpoint"])
    if config is None:
        config = replace(ValueQualityConfig(), state_dim=state_dim)
    elif config.state_dim != state_dim:
        raise ValueError("Value state_dim must match observation.state in the original base checkpoint")
    target = Path(output).expanduser().resolve()
    if target.exists():
        raise ValueError(f"Value output already exists: {target}; choose a new directory")
    result = fit_cross_fitted_value(features, returns, valid, spans, config=config)
    _verify_oof_arrays(result, valid, spans)
    quality = _quality(result, returns, valid, spans)
    result.report.update(_provenance(directory, metadata, spans))
    result.report.update(quality)
    passed = quality["conservative_candidate_accepted"]
    result.report.update(
        {"quality_status": "passed" if passed else "blocked", "actor_training_allowed": passed}
    )
    save_regularized_value(result, target)
    report = {
        **result.report,
        "status": "completed",
        "stage": "cross_fitted_value",
        "value_ensemble_sha256": file_hash(target / "value_ensemble.npz"),
    }
    write_json(target / "value_report.json", report)
    write_json(
        target / "state.json",
        {
            "status": "completed",
            "stage": "cross_fitted_value",
            "quality_status": report["quality_status"],
            "actor_training_allowed": passed,
        },
    )
    if not passed and not audit_only:
        raise ValueError(
            f"Value quality is blocked; diagnostic artifacts saved to {target}. "
            + "; ".join(quality["violations"])
        )
    return report


def load_value_artifacts(
    value: str | Path, cache: str | Path, manifest: str | Path
) -> tuple[ValueQualityResult, dict]:
    """Reload and re-screen original OoF predictions; never trust a status flag."""
    path = Path(value).expanduser().resolve()
    if not (path / "value_ensemble.npz").is_file() or not (path / "value_report.json").is_file():
        raise ValueError(
            "Require an audited episode-OoF value ensemble; legacy in-sample MLP artifacts are unsupported"
        )
    report = json.loads((path / "value_report.json").read_text())
    state = json.loads((path / "state.json").read_text())
    if report.get("format") != FORMAT or state.get("status") != "completed":
        raise ValueError("Value ensemble stage is incomplete or has an unsupported artifact format")
    directory, metadata, _ = _context(cache, manifest)
    _, returns, valid, spans = _flatten(directory, metadata, with_features=False)
    expected = _provenance(directory, metadata, spans)
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Value artifact provenance changed: {key}")
    if report.get("value_ensemble_sha256") != file_hash(path / "value_ensemble.npz"):
        raise ValueError("Saved value ensemble archive changed after fitting")
    result = load_regularized_value(path)
    for key, value in expected.items():
        if result.report.get(key) != value:
            raise ValueError(f"Saved value model metadata differs from stage provenance: {key}")
    if result.config.state_dim != _state_dim(metadata["base_checkpoint"]):
        raise ValueError("Saved value state dimension differs from original checkpoint")
    _verify_oof_arrays(result, valid, spans)
    quality = _quality(result, returns, valid, spans)
    if not quality["conservative_candidate_accepted"]:
        raise ValueError("Recomputed value quality is blocked: " + "; ".join(quality["violations"]))
    result.report.update(quality)
    report.update(quality)
    report.update({"quality_status": "passed", "actor_training_allowed": True})
    return result, report
