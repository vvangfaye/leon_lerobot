"""CPU checks for episode cross-fitting, model capacity and honest acceptance."""

from __future__ import annotations

import numpy as np
import pytest

from .value_quality import (
    ValueQualityConfig,
    episode_balanced_weights,
    evaluate_value_quality,
    fit_cross_fitted_value,
    load_regularized_value,
    save_regularized_value,
)


def synthetic():
    rng = np.random.default_rng(52)
    features, targets, episodes = [], [], []
    cursor = 0
    for split, count in [("train", 4), ("val", 2)]:
        for source, outcome in [("demo", "success"), ("rollout", "success"), ("rollout", "failure")]:
            for index in range(count):
                x = rng.normal(size=(12, 3)).astype(np.float32)
                features.append(x)
                targets.append(2 * x[:, 0] - 3 * x[:, 1] - 10)
                episodes.append(
                    {
                        "episode_id": f"{split}/{source}/{outcome}/{index}",
                        "source": source,
                        "outcome": outcome,
                        "split": split,
                        "start": cursor,
                        "stop": cursor + len(x),
                    }
                )
                cursor += len(x)
    return np.concatenate(features), np.concatenate(targets), np.ones(cursor, dtype=bool), episodes


def small_config(**kwargs):
    return ValueQualityConfig(folds=2, projection_dim=3, ridge_l2=0.001, ensemble_members=2, **kwargs)


def test_balancing_equalizes_sources_outcomes_episodes_not_frame_frequency():
    episodes = [
        {"source": "demo", "outcome": "success"},
        {"source": "demo", "outcome": "success"},
        {"source": "rollout", "outcome": "success"},
        {"source": "rollout", "outcome": "failure"},
    ]
    weights = episode_balanced_weights(episodes, [np.arange(2), np.arange(20), np.arange(3), np.arange(5)])
    np.testing.assert_allclose(
        [weights[:2].sum(), weights[2:22].sum(), weights[22:25].sum(), weights[25:].sum()], [0.25] * 4
    )
    assert weights.sum() == pytest.approx(1)


def test_ridge_learns_and_oof_members_exclude_entire_episode():
    x, y, valid, episodes = synthetic()
    result = fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
    assert np.sqrt(np.mean((result.predictions - y) ** 2)) < 0.05
    assert result.report["cross_fitted_training_predictions"]
    assert result.report["validation_mse"] < result.report["validation_baseline_mse"]
    for episode in episodes:
        available = np.isfinite(result.members[:, episode["start"] : episode["stop"]]).all(axis=1)
        assert available.sum() == (2 if episode["split"] == "train" else 4)
        if episode["split"] == "train":
            assert all(
                episode["episode_id"] in result.models[index].excluded_episode_ids
                for index in np.flatnonzero(available)
            )


def test_own_training_labels_cannot_leak_into_own_oof_prediction():
    x, y, valid, episodes = synthetic()
    original = fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
    episode = episodes[0]
    changed = y.copy()
    changed[episode["start"] : episode["stop"]] += 500
    refit = fit_cross_fitted_value(x, changed, valid, episodes, config=small_config())
    np.testing.assert_array_equal(
        original.predictions[episode["start"] : episode["stop"]],
        refit.predictions[episode["start"] : episode["stop"]],
    )


def test_validation_targets_and_features_do_not_change_any_fitted_statistics():
    x, y, valid, episodes = synthetic()
    original = fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
    val = np.zeros(len(y), dtype=bool)
    for episode in episodes:
        if episode["split"] == "val":
            val[episode["start"] : episode["stop"]] = True
    x[val] += 900
    y[val] -= 800
    refit = fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
    for left, right in zip(original.models, refit.models, strict=True):
        np.testing.assert_array_equal(left.feature_mean, right.feature_mean)
        np.testing.assert_array_equal(left.feature_std, right.feature_std)
        np.testing.assert_array_equal(left.coefficients, right.coefficients)
    np.testing.assert_array_equal(original.predictions[~val], refit.predictions[~val])


def test_invalid_observations_are_never_sampled_or_given_predictions():
    x, y, valid, episodes = synthetic()
    valid[::5] = False
    x[~valid], y[~valid] = np.nan, np.nan
    result = fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
    assert np.isnan(result.predictions[~valid]).all()
    assert np.isnan(result.members[:, ~valid]).all()
    assert np.isfinite(result.predictions[valid]).all()


def test_saved_ensemble_roundtrip_preserves_predictions(tmp_path):
    x, y, valid, episodes = synthetic()
    result = fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
    save_regularized_value(result, tmp_path / "value")
    loaded = load_regularized_value(tmp_path / "value")
    for left, right in zip(result.predict(x), loaded.predict(x), strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(result.predictions, loaded.predictions)
    assert loaded.config == result.config


def test_old_in_sample_critic_is_rejected_and_group_failure_cannot_hide():
    x, y, valid, episodes = synthetic()
    predictions = y.copy()
    for episode in episodes:
        if episode["split"] == "val" and episode["source"] == "rollout" and episode["outcome"] == "success":
            predictions[episode["start"] : episode["stop"]] -= 30
    report = evaluate_value_quality(y, valid, episodes, predictions)
    assert not report["conservative_candidate_accepted"]
    assert any("rollout/success" in violation for violation in report["violations"])
    assert any("out-of-fold" in violation for violation in report["violations"])
    assert "not a theoretical requirement" in report["acceptance_scope"]


def test_confident_labels_use_residual_floor_not_just_zero_ensemble_spread():
    x, y, valid, episodes = synthetic()
    predictions = y - 10
    predictions[::2] = y[::2] - 1
    report = evaluate_value_quality(y, valid, episodes, predictions, np.zeros(len(y)), cross_fitted=True)
    assert report["train_oof_residual_absolute_p80"] == pytest.approx(10)
    assert all(group["positive_fraction"] == 1 for group in report["groups"])
    assert all(group["confident_positive_frames"] == 0 for group in report["groups"])


@pytest.mark.parametrize(
    "kwargs", [{"folds": 1}, {"ridge_l2": 0}, {"state_dim": -1}, {"minimum_member_agreement": 0.4}]
)
def test_invalid_configs_rejected(kwargs):
    with pytest.raises(ValueError):
        ValueQualityConfig(**kwargs)


def test_insufficient_whole_episode_groups_and_overlapping_spans_rejected():
    x, y, valid, episodes = synthetic()
    with pytest.raises(ValueError, match="at least 5 train episodes"):
        fit_cross_fitted_value(x, y, valid, episodes, config=ValueQualityConfig(folds=5))
    episodes[1]["start"] -= 1
    with pytest.raises(ValueError, match="partition"):
        fit_cross_fitted_value(x, y, valid, episodes, config=small_config())
