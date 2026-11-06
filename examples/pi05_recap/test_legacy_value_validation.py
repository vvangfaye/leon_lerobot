"""Numerical and leakage checks for the independent legacy-value diagnosis."""

import numpy as np
import pytest

from .legacy_value_validation import _auc_bootstrap, _proper_scores, binary_auc, calibrate_score


def test_auc_uses_success_as_positive_with_half_credit_for_ties():
    labels = np.asarray([0, 0, 1, 1])
    assert binary_auc(labels, np.asarray([-2, -1, 1, 2])) == 1
    assert binary_auc(labels, np.asarray([2, 1, -1, -2])) == 0
    assert binary_auc(labels, np.zeros(4)) == 0.5
    assert binary_auc(np.ones(4), np.zeros(4)) is None
    with pytest.raises(ValueError, match="finite"):
        binary_auc(labels, np.asarray([0, 1, 2, np.nan]))


def test_calibrator_parameters_are_independent_of_the_heldout_score_distribution():
    scores = np.asarray([-3, -2, -1, 1, 2, 3])
    labels = np.asarray([0, 0, 0, 1, 1, 1])
    predictions, parameters = calibrate_score(scores, labels, np.asarray([-2, 0, 2]))
    _, shifted_parameters = calibrate_score(scores, labels, np.asarray([800, 900, 1000]))
    assert parameters == shifted_parameters
    assert predictions[0] < predictions[1] < predictions[2]
    assert parameters["standardized_value_slope"] > 0
    assert _proper_scores(np.asarray([0, 1]), predictions[[0, 2]])["brier"] < 0.25


def test_calibrator_exposes_reversed_value_ranking_rather_than_relabelling_auc():
    labels = np.asarray([0, 0, 1, 1])
    predictions, parameters = calibrate_score(np.asarray([2, 1, -1, -2]), labels, np.asarray([-3, 0, 3]))
    assert parameters["standardized_value_slope"] < 0
    assert predictions[0] > predictions[1] > predictions[2]
    assert binary_auc(labels, np.asarray([2, 1, -1, -2])) == 0


def test_bootstrap_keeps_episodes_as_units_and_is_reproducible():
    labels = np.asarray([0, 0, 0, 1, 1])
    scores = np.asarray([-1, 1, 3, 0, 2])
    left = _auc_bootstrap(labels, scores, seed=11)
    right = _auc_bootstrap(labels, scores, seed=11)
    assert left == right
    assert left["auc"] == binary_auc(labels, scores)
    assert 0 <= left["bootstrap_p025_p975"][0] <= left["bootstrap_p025_p975"][1] <= 1
    assert "episode" in left["bootstrap_unit"]


def test_calibration_requires_both_training_outcomes():
    with pytest.raises(ValueError, match="both binary outcomes"):
        calibrate_score(np.arange(5), np.ones(5), np.arange(2))
