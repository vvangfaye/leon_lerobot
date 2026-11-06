"""Episode-cross-fitted, regularized CPU values and explicit quality diagnostics.

This is a small local critic over *frozen* PI05 features, not RECAP's value VLM.
Targets and balancing labels are used only during fitting. Neither source nor
outcome is a prediction feature. Whole episodes are held out for cross-fitting;
the original validation episodes never influence model parameters/statistics.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ValueQualityConfig:
    folds: int = 3
    projection_dim: int = 64
    ridge_l2: float = 1.0
    ensemble_members: int = 3
    seed: int = 42
    max_frames_per_episode: int = 64
    state_dim: int = 8
    feature_clip: float = 5.0
    confidence_multiplier: float = 1.0
    minimum_member_agreement: float = 0.8

    def __post_init__(self) -> None:
        if min(self.folds, self.projection_dim, self.ensemble_members, self.max_frames_per_episode) < 1:
            raise ValueError("Fold, projection, ensemble and per-episode sample counts must be positive")
        if self.folds < 2:
            raise ValueError("Episode cross-fitting requires at least two folds")
        if self.state_dim < 0:
            raise ValueError("state_dim cannot be negative")
        for name in ("ridge_l2", "feature_clip", "confidence_multiplier"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0.5 < self.minimum_member_agreement <= 1:
            raise ValueError("minimum_member_agreement must be in (0.5, 1]")


def _arrays(
    features: np.ndarray,
    returns: np.ndarray,
    valid: np.ndarray,
    episodes: Sequence[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    x, y, usable = (
        np.asarray(features, dtype=np.float32),
        np.asarray(returns, dtype=np.float64),
        np.asarray(valid),
    )
    if x.ndim != 2 or y.shape != (len(x),) or usable.dtype != np.bool_ or usable.shape != y.shape:
        raise ValueError("Expected features[N,D], returns[N], and a boolean valid[N] mask")
    if (
        x.shape[1] < 1
        or not usable.any()
        or not np.isfinite(x[usable]).all()
        or not np.isfinite(y[usable]).all()
    ):
        raise ValueError("Eligible features and returns must be nonempty and finite")
    specs = [dict(episode) for episode in episodes]
    cursor, identities = 0, set()
    for episode in specs:
        if episode.get("start") != cursor or not cursor < episode.get("stop", -1) <= len(y):
            raise ValueError("Episode start/stop spans must partition all rows in order")
        cursor = episode["stop"]
        identity = episode.get("episode_id")
        if not isinstance(identity, str) or not identity or identity in identities:
            raise ValueError("Every whole episode needs a unique nonempty episode_id")
        identities.add(identity)
        if episode.get("split") not in {"train", "val"}:
            raise ValueError("Episode split must be train or val")
        if episode.get("source") not in {"demo", "rollout"} or episode.get("outcome") not in {
            "success",
            "failure",
        }:
            raise ValueError("Episode source/outcome must be explicitly labeled")
        if not usable[episode["start"] : episode["stop"]].any():
            raise ValueError(f"Episode {identity} has no eligible value observations")
    if cursor != len(y) or {episode["split"] for episode in specs} != {"train", "val"}:
        raise ValueError("Both whole-episode train/val sets must partition every input row")
    return x, y, usable, specs


def episode_balanced_weights(episodes: Sequence[dict], selected: Sequence[np.ndarray]) -> np.ndarray:
    """Equal sources, equal outcomes within source, equal episodes within group.

    Per-frame weights then sum to one. This changes the fitted behavior mixture;
    it is a deliberate experimental balancing choice, not an unbiased estimate
    of the original frame-frequency behavior value.
    """
    if len(episodes) != len(selected) or not episodes or any(not len(rows) for rows in selected):
        raise ValueError("Every fitted episode needs at least one selected row")
    counts: dict[tuple[str, str], int] = defaultdict(int)
    outcomes: dict[str, set[str]] = defaultdict(set)
    for episode in episodes:
        counts[episode["source"], episode["outcome"]] += 1
        outcomes[episode["source"]].add(episode["outcome"])
    weights = []
    for episode, rows in zip(episodes, selected, strict=True):
        source, outcome = episode["source"], episode["outcome"]
        mass = 1 / len(outcomes) / len(outcomes[source]) / counts[source, outcome]
        weights.extend([mass / len(rows)] * len(rows))
    return np.asarray(weights, dtype=np.float64)


def _fold_assignments(episodes: Sequence[dict], config: ValueQualityConfig) -> dict[str, int]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for episode in episodes:
        if episode["split"] == "train":
            groups[episode["source"], episode["outcome"]].append(episode["episode_id"])
    rng, assignments = np.random.default_rng(config.seed), {}
    for group in sorted(groups):
        identities = np.asarray(sorted(groups[group]))
        if len(identities) < config.folds:
            raise ValueError(f"Need at least {config.folds} train episodes in source/outcome group {group}")
        for index, identity in enumerate(rng.permutation(identities)):
            assignments[str(identity)] = index % config.folds
    return assignments


@dataclass
class RegularizedValueMember:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    projection: np.ndarray
    coefficients: np.ndarray
    intercept: float
    state_dim: int
    feature_clip: float
    fold: int
    excluded_episode_ids: tuple[str, ...] = ()

    def design(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_mean):
            raise ValueError("Value prediction feature dimension does not match the fitted critic")
        normalized = np.clip(
            (x - self.feature_mean) / self.feature_std, -self.feature_clip, self.feature_clip
        )
        visual_dim = x.shape[1] - self.state_dim
        visual = normalized[:, :visual_dim] @ self.projection
        return np.concatenate((visual, normalized[:, visual_dim:]), axis=1)

    def predict(self, features: np.ndarray, *, batch_size: int = 1024) -> np.ndarray:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        result = np.empty(len(features), dtype=np.float64)
        for start in range(0, len(features), batch_size):
            stop = min(start + batch_size, len(features))
            result[start:stop] = self.design(features[start:stop]) @ self.coefficients + self.intercept
        return result


@dataclass
class ValueQualityResult:
    predictions: np.ndarray
    uncertainty: np.ndarray
    members: np.ndarray
    report: dict[str, Any]
    models: list[RegularizedValueMember] = field(repr=False)
    config: ValueQualityConfig = field(default_factory=ValueQualityConfig)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        predictions = np.stack([model.predict(features) for model in self.models])
        return predictions.mean(axis=0), predictions.std(axis=0)


def _fit_member(
    features: np.ndarray,
    targets: np.ndarray,
    valid: np.ndarray,
    episodes: list[dict],
    config: ValueQualityConfig,
    *,
    fold: int,
    member: int,
    excluded: tuple[str, ...],
) -> RegularizedValueMember:
    selected = []
    for episode in episodes:
        rows = np.flatnonzero(valid[episode["start"] : episode["stop"]]) + episode["start"]
        if len(rows) > config.max_frames_per_episode:
            rows = rows[np.linspace(0, len(rows) - 1, config.max_frames_per_episode, dtype=int)]
        selected.append(rows)
    rows = np.concatenate(selected)
    weights = episode_balanced_weights(episodes, selected)
    x = features[rows].astype(np.float64)
    mean = (x * weights[:, None]).sum(axis=0)
    std = np.sqrt(((x - mean) ** 2 * weights[:, None]).sum(axis=0)).clip(1e-3)
    state_dim = min(config.state_dim, features.shape[1])
    visual_dim = features.shape[1] - state_dim
    dim = min(config.projection_dim, visual_dim)
    if dim == visual_dim:
        projection = np.eye(visual_dim, dtype=np.float32)
    else:
        rng = np.random.default_rng(config.seed + member * 1009)
        projection = rng.normal(size=(visual_dim, dim)).astype(np.float32) / np.sqrt(visual_dim)
    model = RegularizedValueMember(
        mean.astype(np.float32),
        std.astype(np.float32),
        projection,
        np.empty(dim + state_dim),
        0.0,
        state_dim,
        config.feature_clip,
        fold,
        excluded,
    )
    design = model.design(features[rows]).astype(np.float64)
    center_x = (design * weights[:, None]).sum(axis=0)
    center_y = float(targets[rows] @ weights)
    design -= center_x
    gram = design.T @ (design * weights[:, None])
    rhs = design.T @ ((targets[rows] - center_y) * weights)
    coefficients = np.linalg.solve(gram + np.eye(len(gram)) * config.ridge_l2, rhs)
    model.coefficients = coefficients
    model.intercept = center_y - float(center_x @ coefficients)
    return model


def _distribution(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"count": 0, "mean": None, "p10": None, "p50": None, "p90": None}
    return {
        "count": len(values),
        "mean": float(values.mean()),
        **{
            name: float(value)
            for name, value in zip(("p10", "p50", "p90"), np.quantile(values, [0.1, 0.5, 0.9]), strict=True)
        },
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    position = min(int(np.searchsorted(cumulative, quantile * cumulative[-1])), len(order) - 1)
    return float(values[order[position]])


def evaluate_value_quality(
    returns: np.ndarray,
    valid: np.ndarray,
    episodes: Sequence[dict],
    predictions: np.ndarray,
    uncertainty: np.ndarray | None = None,
    member_predictions: np.ndarray | None = None,
    *,
    cross_fitted: bool = False,
    confidence_multiplier: float = 1.0,
    minimum_member_agreement: float = 0.8,
    conservative_group_mse_ratio: float = 1.0,
) -> dict[str, Any]:
    """Report outcome subgroups without claiming they are Bayes-value ground truth.

    The subgroup baseline bound is an explicit conservative experimental gate.
    A Bayes value predicts mixed possible outcomes, so per-realized-outcome MSE
    is not a theoretical consistency condition. No threshold is tuned on val.
    Ensemble dispersion is not a calibrated confidence interval. We additionally
    require MC advantage to exceed the TRAIN-OoF absolute-residual p80 floor;
    that floor measures empirical outcome/fit ambiguity, not just model spread.
    """
    y, usable, pred = np.asarray(returns), np.asarray(valid), np.asarray(predictions)
    if y.ndim != 1 or usable.shape != y.shape or usable.dtype != np.bool_ or pred.shape != y.shape:
        raise ValueError("Value diagnostics require matching targets, predictions and boolean valid mask")
    if not math.isfinite(confidence_multiplier) or confidence_multiplier <= 0:
        raise ValueError("confidence_multiplier must be positive and finite")
    if not 0.5 < minimum_member_agreement <= 1:
        raise ValueError("minimum_member_agreement must be in (0.5, 1]")
    if not math.isfinite(conservative_group_mse_ratio) or conservative_group_mse_ratio <= 0:
        raise ValueError("conservative_group_mse_ratio must be positive and finite")
    # Reuse the whole-episode/label contract even when auditing an external
    # critic without its original feature matrix.
    _arrays(np.zeros((len(y), 1), dtype=np.float32), y, usable, episodes)
    sigma = np.zeros_like(y, dtype=float) if uncertainty is None else np.asarray(uncertainty)
    if (
        sigma.shape != y.shape
        or not np.isfinite(pred[usable]).all()
        or not np.isfinite(sigma[usable]).all()
        or (sigma[usable] < 0).any()
    ):
        raise ValueError("Eligible value predictions and nonnegative uncertainty must be finite")
    train = np.zeros(len(y), dtype=bool)
    for episode in episodes:
        if episode["split"] == "train":
            train[episode["start"] : episode["stop"]] = True
    train &= usable
    if not train.any() or not (usable & ~train).any():
        raise ValueError("Diagnostics require nonempty training and held-out observations")
    baseline = float(y[train].mean())
    training_episodes = [episode for episode in episodes if episode["split"] == "train"]
    training_rows = []
    for episode in training_episodes:
        rows = np.arange(episode["start"], episode["stop"])
        training_rows.append(rows[usable[rows]])
    residual_rows = np.concatenate(training_rows)
    residual_weights = episode_balanced_weights(training_episodes, training_rows)
    residual_floor = _weighted_quantile(np.abs(y[residual_rows] - pred[residual_rows]), residual_weights, 0.8)
    advantage = y - pred
    margin = confidence_multiplier * np.maximum(sigma, residual_floor)
    if member_predictions is None:
        agreement = np.ones(len(y))
    else:
        members = np.asarray(member_predictions)
        if members.ndim != 2 or members.shape[1] != len(y):
            raise ValueError("member_predictions must have shape [members, frames]")
        available = np.isfinite(members)
        count = available.sum(axis=0)
        if (count[usable] == 0).any():
            raise ValueError("Every eligible frame requires at least one nonleaking ensemble member")
        positive_count = ((y[None] - members > 0) & available).sum(axis=0)
        positive_fraction = positive_count / np.maximum(count, 1)
        agreement = np.where(advantage > 0, positive_fraction, 1 - positive_fraction)
    # Float32 cached returns must not turn a tie at the uncertainty boundary
    # into a confident positive merely through subtraction round-off.
    confident_positive = (
        usable
        & (advantage > margin + 1e-6 * np.maximum(1.0, margin))
        & (agreement >= minimum_member_agreement)
    )
    groups, violations = [], []
    for split, source, outcome in sorted({(e["split"], e["source"], e["outcome"]) for e in episodes}):
        selected = [
            e for e in episodes if (e["split"], e["source"], e["outcome"]) == (split, source, outcome)
        ]
        rows, episode_mses = [], []
        for episode in selected:
            indices = np.arange(episode["start"], episode["stop"])
            indices = indices[usable[indices]]
            rows.extend(indices.tolist())
            episode_mses.append(float(np.mean((pred[indices] - y[indices]) ** 2)))
        indices = np.asarray(rows, dtype=int)
        mse = float(np.mean((pred[indices] - y[indices]) ** 2))
        baseline_mse = float(np.mean((baseline - y[indices]) ** 2))
        ratio = mse / max(baseline_mse, 1e-12)
        record = {
            "split": split,
            "source": source,
            "outcome": outcome,
            "episodes": len(selected),
            "frames": len(indices),
            "mse": mse,
            "rmse": math.sqrt(mse),
            "baseline_mse": baseline_mse,
            "baseline_rmse": math.sqrt(baseline_mse),
            "mse_over_baseline": ratio,
            "prediction_mean": float(pred[indices].mean()),
            "target_mean": float(y[indices].mean()),
            "episode_mse": _distribution(np.asarray(episode_mses)),
            "ensemble_std": _distribution(sigma[indices]),
            "mc_advantage": _distribution(advantage[indices]),
            "member_sign_agreement": _distribution(agreement[indices]),
            "positive_fraction": float(np.mean(advantage[indices] > 0)),
            "confident_positive_frames": int(confident_positive[indices].sum()),
            "confident_positive_fraction": float(confident_positive[indices].mean()),
        }
        groups.append(record)
        if split == "val" and ratio > conservative_group_mse_ratio:
            violations.append(
                f"Held-out {source}/{outcome} MSE/baseline {ratio:.4g} exceeds conservative bound {conservative_group_mse_ratio}"
            )
    if not cross_fitted:
        violations.append(
            "Training predictions are not episode-out-of-fold; cannot rank actor samples with fitted-in-sample values"
        )
    val = usable & ~train
    return {
        "schema_version": 1,
        "prediction_semantics": "MC behavior-return regression over frozen observation features",
        "cross_fitted_training_predictions": cross_fitted,
        "baseline_train_mean": baseline,
        "validation_mse": float(np.mean((pred[val] - y[val]) ** 2)),
        "validation_baseline_mse": float(np.mean((baseline - y[val]) ** 2)),
        "group_balanced_validation_mse": float(
            np.mean([g["episode_mse"]["mean"] for g in groups if g["split"] == "val"])
        ),
        "train_oof_residual_absolute_p80": residual_floor,
        "residual_floor_weighting": "equal source, outcome within source, episode within group; train-OoF only",
        "confidence_multiplier": confidence_multiplier,
        "minimum_member_agreement": minimum_member_agreement,
        "groups": groups,
        "violations": violations,
        "conservative_candidate_accepted": not violations,
        "acceptance_scope": "Experimental conservative per-outcome subgroup screen, not a theoretical requirement for a Bayes value; no robot success claim",
        "uncertainty_scope": "Cross-fit/projection member dispersion plus train-OoF residual floor; empirical screening, not calibrated probabilistic confidence",
        "actor_data_requirement": "Value acceptance alone does not authorize actor training; require separately audited real observation-to-full-macro provenance",
    }


def fit_cross_fitted_value(
    features: np.ndarray,
    returns: np.ndarray,
    valid: np.ndarray,
    episodes: Sequence[dict],
    *,
    config: ValueQualityConfig | None = None,
) -> ValueQualityResult:
    """Fit low-capacity ridge members and produce genuinely episode-OoF values."""
    config = config or ValueQualityConfig()
    x, y, usable, specs = _arrays(features, returns, valid, episodes)
    assignments = _fold_assignments(specs, config)
    predictions = np.full((config.folds * config.ensemble_members, len(y)), np.nan)
    models = []
    for fold in range(config.folds):
        excluded = tuple(identity for identity, assigned in assignments.items() if assigned == fold)
        train = [e for e in specs if e["split"] == "train" and e["episode_id"] not in excluded]
        eligible = np.zeros(len(y), dtype=bool)
        for episode in specs:
            if episode["split"] == "val" or episode["episode_id"] in excluded:
                eligible[episode["start"] : episode["stop"]] = True
        rows = np.flatnonzero(eligible & usable)
        for member in range(config.ensemble_members):
            model = _fit_member(x, y, usable, train, config, fold=fold, member=member, excluded=excluded)
            index = len(models)
            predictions[index, rows] = model.predict(x[rows])
            models.append(model)
    mean = np.full(len(y), np.nan)
    uncertainty = np.full(len(y), np.nan)
    mean[usable] = np.nanmean(predictions[:, usable], axis=0)
    uncertainty[usable] = np.nanstd(predictions[:, usable], axis=0)
    report = evaluate_value_quality(
        y,
        usable,
        specs,
        mean,
        uncertainty,
        predictions,
        cross_fitted=True,
        confidence_multiplier=config.confidence_multiplier,
        minimum_member_agreement=config.minimum_member_agreement,
    )
    report.update(
        {
            "architecture": "episode_cross_fitted_source_outcome_episode_balanced_random_projection_ridge_ensemble",
            "config": asdict(config),
            "feature_dim": x.shape[1],
            "fold_assignments": assignments,
            "balancing": "Equal source mass; equal outcome mass within source; equal episode mass within source/outcome; uniform temporal sample cap",
            "selection_note": "Config must be chosen using train-OoF metrics; original val is untouched during fitting and cannot be used as a tuning loop",
        }
    )
    return ValueQualityResult(mean, uncertainty, predictions, report, models, config)


def save_regularized_value(result: ValueQualityResult, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {"predictions": result.predictions, "uncertainty": result.uncertainty, "members": result.members}
    metadata = []
    for index, model in enumerate(result.models):
        for name in ("feature_mean", "feature_std", "projection", "coefficients"):
            arrays[f"model_{index}_{name}"] = getattr(model, name)
        metadata.append(
            {
                name: getattr(model, name)
                for name in ("intercept", "state_dim", "feature_clip", "fold", "excluded_episode_ids")
            }
        )
    np.savez_compressed(directory / "value_ensemble.npz", **arrays)
    (directory / "value_quality.json").write_text(
        json.dumps({**result.report, "models": metadata}, indent=2) + "\n"
    )


def load_regularized_value(directory: str | Path) -> ValueQualityResult:
    directory = Path(directory)
    report = json.loads((directory / "value_quality.json").read_text())
    config = ValueQualityConfig(**report["config"])
    with np.load(directory / "value_ensemble.npz", allow_pickle=False) as data:
        models = []
        for index, metadata in enumerate(report["models"]):
            fields = {
                name: data[f"model_{index}_{name}"].copy()
                for name in ("feature_mean", "feature_std", "projection", "coefficients")
            }
            fields.update(metadata)
            fields["excluded_episode_ids"] = tuple(fields["excluded_episode_ids"])
            models.append(RegularizedValueMember(**fields))
        result = ValueQualityResult(
            data["predictions"].copy(),
            data["uncertainty"].copy(),
            data["members"].copy(),
            report,
            models,
            config,
        )
    if len(models) != config.folds * config.ensemble_members:
        raise ValueError("Saved ensemble member count does not match the cross-fit configuration")
    return result
