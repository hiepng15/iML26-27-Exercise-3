"""Offline checks for the target-permutation reference and its interpretation."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor

from iml_feature_importance.testing import _p_values, target_permutation_reference


def test_empirical_p_values_count_ties_include_observed_and_correct_family():
    observed = np.array([4.0, 2.0, -1.0])
    null = np.array([[0.0, 2.0, 0.0], [1.0, 3.0, 1.0], [3.0, 1.0, -1.0]])
    raw, adjusted = _p_values(observed, null)
    np.testing.assert_allclose(raw, [0.25, 0.75, 1.0])
    np.testing.assert_allclose(adjusted, [0.75, 1.0, 1.0])


class RecordingIdentityRegressor(RegressorMixin, BaseEstimator):
    """Use a known prediction function so null losses can be computed independently."""

    fitted_targets = []

    def fit(self, X, y):
        type(self).fitted_targets.append(np.asarray(y).copy())
        return self

    def predict(self, X):
        return X["signal"].to_numpy()


def test_each_null_refits_and_uses_independently_permuted_evaluation_targets():
    X = pd.DataFrame({"signal": [0.0, 1.0, 4.0, 9.0, 16.0, 25.0]})
    y = X["signal"].to_numpy()
    RecordingIdentityRegressor.fitted_targets = []
    seed, repetitions, importance_repeats = 17, 4, 3
    summary, null = target_permutation_reference(
        RecordingIdentityRegressor(), X, y, X, y,
        null_repeats=repetitions, importance_repeats=importance_repeats, seed=seed, progress_every=0,
    )
    assert len(RecordingIdentityRegressor.fitted_targets) == repetitions + 1
    np.testing.assert_equal(RecordingIdentityRegressor.fitted_targets[0], y)

    permutation_seed, target_seed = np.random.SeedSequence(seed).spawn(2)
    feature_rng, target_rng = np.random.default_rng(permutation_seed), np.random.default_rng(target_seed)
    perturbed_predictions = np.array([y[feature_rng.permutation(len(y))] for _ in range(importance_repeats)])
    expected_null = []
    for repeat in range(repetitions):
        expected_train = target_rng.permutation(y)
        null_y = target_rng.permutation(y)
        np.testing.assert_equal(RecordingIdentityRegressor.fitted_targets[repeat + 1], expected_train)
        expected_null.append(np.abs(perturbed_predictions - null_y).mean() - np.abs(y - null_y).mean())
    np.testing.assert_allclose(null["importance"], expected_null)
    assert summary.loc[0, "baseline_mae"] == 0
    assert summary.loc[0, "raw_p"] > 0


def test_unused_column_has_zero_scores_and_no_significance(tmp_path):
    X = pd.DataFrame({"signal": np.arange(12.0), "unused": np.ones(12)})
    summary, null = target_permutation_reference(
        DecisionTreeRegressor(max_depth=2, random_state=0), X, X.signal, X, X.signal,
        features=["unused"], null_repeats=3, importance_repeats=2, seed=2,
        progress_every=0, checkpoint_dir=tmp_path,
    )
    assert summary.loc[0, "observed_importance"] == 0
    assert summary.loc[0, "raw_p"] == summary.loc[0, "bonferroni_p"] == 1
    assert not summary.loc[0, "significant"]
    assert (null.importance == 0).all()
    assert json.loads((tmp_path / "pimp_run.json").read_text())["complete"]
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "pimp_null_partial.csv"), null)


def test_reference_is_reproducible_and_rejects_empty_feature_selection():
    X = pd.DataFrame({"x": np.arange(8.0), "z": [0, 1] * 4})
    estimator = DecisionTreeRegressor(max_depth=2, random_state=0)
    first = target_permutation_reference(estimator, X, X.x, X, X.x, null_repeats=4, importance_repeats=2,
                                         seed=3, progress_every=0)
    second = target_permutation_reference(estimator, X, X.x, X, X.x, null_repeats=4, importance_repeats=2,
                                          seed=3, progress_every=0)
    for left, right in zip(first, second):
        pd.testing.assert_frame_equal(left, right)
    with pytest.raises(ValueError, match="distinct feature"):
        target_permutation_reference(estimator, X, X.x, X, X.x, features=[], null_repeats=2)
