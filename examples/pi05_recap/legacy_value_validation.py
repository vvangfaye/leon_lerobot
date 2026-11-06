"""CPU-only outcome/ranking audit of legacy frozen-cache value predictions.

This is an analysis entry point, not an alternative path around the strict
value/actor gates. In particular, MC G-V contains the final recorded outcome;
its ability to separate successes from failures is not evidence that V can
predict outcomes or rank useful actions prospectively.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .data import load_manifest
from .pipeline import file_hash, load_cache
from .robust_value_pipeline import _flatten, _verify_oof_arrays
from .value_quality import evaluate_value_quality, load_regularized_value


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if (
        labels.ndim != 1
        or scores.shape != labels.shape
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("AUC expects finite scores and matching binary episode labels")
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return None
    difference = positive[:, None] - negative[None]
    return float(np.mean((difference > 0).astype(float) + 0.5 * (difference == 0)))


def _auc_bootstrap(labels: np.ndarray, scores: np.ndarray, *, seed: int = 42) -> dict:
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return {"auc": None, "bootstrap_p025_p975": None}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(2000):
        difference = rng.choice(positive, len(positive))[:, None] - rng.choice(negative, len(negative))[None]
        draws.append(float(np.mean((difference > 0).astype(float) + 0.5 * (difference == 0))))
    return {
        "auc": binary_auc(labels, scores),
        "bootstrap_p025_p975": np.quantile(draws, [0.025, 0.975]).tolist(),
        "bootstrap_unit": "episode, stratified by outcome; descriptive only at this small sample size",
    }


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(values, -50, 50)))


def calibrate_score(
    train_scores: np.ndarray, train_labels: np.ndarray, scores: np.ndarray, *, l2: float = 1.0
) -> tuple[np.ndarray, dict]:
    """Two-parameter logistic calibration fitted to train-OoF EPISODES only."""
    x, y, target = (
        np.asarray(train_scores, dtype=float),
        np.asarray(train_labels, dtype=float),
        np.asarray(scores, dtype=float),
    )
    if (
        x.ndim != 1
        or x.shape != y.shape
        or set(y.tolist()) != {0.0, 1.0}
        or not np.isfinite(x).all()
        or not np.isfinite(target).all()
        or l2 <= 0
    ):
        raise ValueError("Calibration requires finite train-OoF episode scores and both binary outcomes")
    mean, std = float(x.mean()), max(float(x.std()), 1e-8)
    design = np.c_[np.ones(len(x)), (x - mean) / std]
    prevalence = (y.sum() + 0.5) / (len(y) + 1)
    beta = np.asarray([math.log(prevalence / (1 - prevalence)), 0.0])
    penalty = np.diag([1e-6, l2])

    def objective(coefficients):
        logits = design @ coefficients
        return float(
            np.sum(np.logaddexp(0, logits) - y * logits) + 0.5 * coefficients @ penalty @ coefficients
        )

    for _ in range(100):
        probabilities = _sigmoid(design @ beta)
        gradient = design.T @ (probabilities - y) + penalty @ beta
        hessian = design.T @ (design * (probabilities * (1 - probabilities))[:, None]) + penalty
        delta = np.linalg.solve(hessian, gradient)
        rate = 1.0
        while rate > 1e-8 and objective(beta - rate * delta) > objective(beta):
            rate /= 2
        beta -= rate * delta
        if np.linalg.norm(rate * delta) < 1e-9:
            break
    return _sigmoid(beta[0] + beta[1] * (target - mean) / std), {
        "intercept": float(beta[0]),
        "standardized_value_slope": float(beta[1]),
        "train_score_mean": mean,
        "train_score_std": std,
        "l2": l2,
        "training_unit": "equal weight per train-OoF autonomous episode; validation labels never fit calibration",
        "warning": "Negative fitted slope means higher predicted value ranks success backwards; calibration cannot repair that ranking claim",
    }


def _proper_scores(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    y, p = np.asarray(labels), np.clip(np.asarray(probabilities), 1e-8, 1 - 1e-8)
    bins = []
    for low, high in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]:
        selected = (p >= low) & (p < high)
        if selected.any():
            bins.append(
                {
                    "range": [low, high],
                    "episodes": int(selected.sum()),
                    "predicted_success": float(p[selected].mean()),
                    "actual_success": float(y[selected].mean()),
                }
            )
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "reliability_bins": bins,
    }


def validate_legacy_value(cache: str, value: str, output: str) -> dict[str, Any]:
    """Audit a saved OoF critic while retaining its existing blocked status."""
    target = Path(output).expanduser().resolve()
    if target.exists():
        raise ValueError(f"Diagnosis output already exists: {target}")
    cache_path, metadata = load_cache(cache)
    manifest = load_manifest(metadata["manifest"], require_policy_data=False)
    model_path = Path(value).expanduser().resolve()
    stage_report = json.loads((model_path / "value_report.json").read_text())
    if stage_report.get("cache_sha256") != file_hash(cache_path / "cache.json"):
        raise ValueError("Value predictions refer to another frozen feature cache")
    if (
        stage_report.get("manifest_sha256") != metadata["manifest_sha256"]
        or stage_report.get("base_sha256") != metadata["base_sha256"]
    ):
        raise ValueError("Value predictions have mismatched manifest/base provenance")
    if stage_report.get("value_ensemble_sha256") != file_hash(model_path / "value_ensemble.npz"):
        raise ValueError("Value archive changed after fitting")
    for filename, digest in stage_report["cache_episode_sha256"].items():
        if Path(filename).name != filename or file_hash(cache_path / filename) != digest:
            raise ValueError("Frozen episode cache changed after value fitting")
    _, returns, valid, spans = _flatten(cache_path, metadata, with_features=False)
    result = load_regularized_value(model_path)
    _verify_oof_arrays(result, valid, spans)
    quality = evaluate_value_quality(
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
    specs = {episode["episode_id"]: episode for episode in manifest["episodes"]}
    summaries, frame_agreement = [], {}
    floor = quality["train_oof_residual_absolute_p80"]
    for span in spans:
        identity = span["episode_id"]
        spec = specs[identity]
        local = np.flatnonzero(valid[span["start"] : span["stop"]])
        rows = local + span["start"]
        times = np.asarray(spec["frame_times"], dtype=float)
        first = int(local[0])
        early = rows[times[local] <= times[first] + 1.0]
        advantage = returns[rows] - result.predictions[rows]
        margin = np.maximum(result.uncertainty[rows], floor) * result.config.confidence_multiplier
        available = np.isfinite(result.members[:, rows])
        positive_fraction = ((returns[rows][None] - result.members[:, rows] > 0) & available).sum(
            0
        ) / available.sum(0)
        member_agreement = np.where(advantage > 0, positive_fraction, 1 - positive_fraction)
        confident = (advantage > margin + 1e-6 * np.maximum(1.0, margin)) & (
            member_agreement >= result.config.minimum_member_agreement
        )
        summaries.append(
            {
                "episode_id": identity,
                "source": spec["source"],
                "split": spec["split"],
                "outcome": spec["outcome"],
                "success": int(spec["outcome"] == "success"),
                "first_fresh_frame": first,
                "first_fresh_elapsed_s": float(times[first]),
                "eligible_frames": len(rows),
                "early_fresh_frames": len(early),
                "value_first": float(result.predictions[rows[0]]),
                "value_early1s": float(result.predictions[early].mean()),
                "value_whole_episode": float(result.predictions[rows].mean()),
                "mc_return_first": float(returns[rows[0]]),
                "mc_advantage_first": float(advantage[0]),
                "mc_advantage_mean": float(advantage.mean()),
                "advantage_positive_fraction": float((advantage > 0).mean()),
                "confident_positive_fraction": float(confident.mean()),
                "ensemble_std_mean": float(result.uncertainty[rows].mean()),
                "member_sign_agreement_mean": float(member_agreement.mean()),
            }
        )
        if spec["source"] == "rollout":
            group = frame_agreement.setdefault(
                spec["split"],
                {
                    "frames": 0,
                    "mc_sign_matches_final_outcome": 0,
                    "success_positive_frames": 0,
                    "success_frames": 0,
                    "failure_positive_frames": 0,
                    "failure_frames": 0,
                },
            )
            group["frames"] += len(rows)
            group["mc_sign_matches_final_outcome"] += int(
                ((advantage > 0) == (spec["outcome"] == "success")).sum()
            )
            group[spec["outcome"] + "_positive_frames"] += int((advantage > 0).sum())
            group[spec["outcome"] + "_frames"] += len(rows)
    for group in frame_agreement.values():
        group["mc_sign_matches_final_outcome_fraction"] = (
            group["mc_sign_matches_final_outcome"] / group["frames"]
        )
    ranking = {}
    for score in ("value_first", "value_early1s", "value_whole_episode"):
        train = [row for row in summaries if row["source"] == "rollout" and row["split"] == "train"]
        val = [row for row in summaries if row["source"] == "rollout" and row["split"] == "val"]
        x, y = np.asarray([row[score] for row in train]), np.asarray([row["success"] for row in train])
        vx, vy = np.asarray([row[score] for row in val]), np.asarray([row["success"] for row in val])
        probabilities, calibrator = calibrate_score(x, y, vx)
        prevalence = (y.sum() + 0.5) / (len(y) + 1)
        ranking[score] = {
            "score_direction": "higher V predicts higher chance of success",
            "train_oof_episodes": len(train),
            "heldout_episodes": len(val),
            "train_oof": _auc_bootstrap(y, x),
            "heldout": _auc_bootstrap(vy, vx),
            "train_only_logistic_calibrator": calibrator,
            "heldout_calibrated": _proper_scores(vy, probabilities),
            "heldout_train_prevalence_baseline": _proper_scores(vy, np.full(len(vy), prevalence)),
            "heldout_predictions": [
                {
                    "episode_id": row["episode_id"],
                    "success": row["success"],
                    "score": row[score],
                    "calibrated_p_success": float(probability),
                }
                for row, probability in zip(val, probabilities, strict=True)
            ],
            "temporal_scope": "all future captured scenes; diagnostic, not prospective"
            if score == "value_whole_episode"
            else "first fresh feedback or first following one-second window; before using final outcome",
        }
    report = {
        "schema_version": 1,
        "scope": "CPU only; original datasets/splits and strict gates unchanged",
        "cache": str(cache_path),
        "cache_sha256": file_hash(cache_path / "cache.json"),
        "value": str(model_path),
        "value_ensemble_sha256": stage_report["value_ensemble_sha256"],
        "original_quality_status": stage_report["quality_status"],
        "recomputed_strict_quality": quality,
        "ranking_and_calibration": ranking,
        "mc_advantage_vs_final_outcome": frame_agreement,
        "independent_episode_counts": _episode_counts(summaries),
        "limitations": [
            "Only 23 train and seven held-out autonomous episodes (three held-out successes); uncertainty is large and frames are not independent trials.",
            "Bayes behavior values average possible outcomes; per-realized-outcome MSE is only this experiment's conservative screen, not a theoretical necessity.",
            "Near-chance early outcome AUC does not itself invalidate a Bayes behavior value: similar states can end differently under a stochastic behavior policy.",
            "MC G-V uses the recorded final outcome. Its sign/outcome agreement cannot independently validate critic action ranking or calibrated probabilities.",
            "MC sign equivalence to final outcome does not disprove RECAP or policy-gradient theory. Even a constant baseline may define valid MC policy-gradient advantages; this audit concerns an offline chunk-regression pilot without that on-policy likelihood objective.",
            "Whole-episode scores see later outcome-revealing scenes and are not prospective success forecasts.",
            "Stratified empirical bootstrap ranges are descriptive and omit model-refitting/domain-shift uncertainty; a degenerate range at AUC=1 is not certainty about unseen episodes.",
            "Logistic calibration sees train-OoF episode outcomes only. It is a diagnostic wrapper, not the deployed value model or a fix for poor score ranking.",
        ],
        "recommendation": {
            "trusted_recap_advantages": False,
            "eligible_mode": "reward_filtered_teacher_anchored_legacy_offline_pilot",
            "successful_raw_chunks_can_support_conservative_retraining": "conditional on a separate approximate raw-chunk/observation alignment audit; no value-based claim",
            "constraints": [
                "Use independently accepted successful raw inference chunks, not low-speed postprocessed targets.",
                "Treat known success/outcome as a reward filter; do not relabel a blocked critic as reliable RECAP or force top-30% positives.",
                "Keep original successful demonstrations and a frozen 100k teacher/reference anchor to limit capability regression.",
                "Exclude failures from unconditional actor imitation; retain them for value diagnostics and future better critic fitting.",
                "Compare the pilot against the original teacher on matched observations/noise before any separate real-world evaluation.",
            ],
        },
    }
    target.mkdir(parents=True)
    (target / "value_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    with (target / "episode_summaries.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return report


def _episode_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = "/".join((row["split"], row["source"], row["outcome"]))
        counts[key] = counts.get(key, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--value", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    report = validate_legacy_value(arguments.cache, arguments.value, arguments.output)
    print(
        json.dumps(
            {
                "output": arguments.output,
                "quality_status": report["original_quality_status"],
                "ranking_and_calibration": report["ranking_and_calibration"],
                "recommendation": report["recommendation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
