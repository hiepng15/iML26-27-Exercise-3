"""Offline analytical checks for fixed-model perturbations and learner refits."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from iml_feature_importance.importance import (
    conditional_importance,
    group_loco_importance,
    loco_importance,
    permutation_importance,
)


class UsesX(RegressorMixin, BaseEstimator):
    def predict(self, X):
        return X["x"].to_numpy(dtype=float)


def test_unused_feature_has_zero_pfi_and_no_prediction_change():
    X = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0], "unused": [3, 5, 7, 9]})
    scores = permutation_importance(UsesX(), X, X["x"], features=["unused"], repeats=7)
    np.testing.assert_array_equal(scores["importance"], 0)
    np.testing.assert_array_equal(scores["mean_prediction_change"], 0)


def test_used_feature_can_have_exactly_zero_mae_importance():
    X = pd.DataFrame({"x": [-1.0, 1.0] * 20})
    scores = permutation_importance(UsesX(), X, np.zeros(len(X)), repeats=7, seed=8)
    np.testing.assert_array_equal(scores["importance"], 0)
    assert (scores["mean_prediction_change"] > 0).all()


def test_pfi_keeps_negative_estimates_and_does_not_modify_inputs():
    X = pd.DataFrame({"x": [-1.0, 1.0] * 20}, index=np.arange(100, 140))
    original = X.copy(deep=True)
    scores = permutation_importance(UsesX(), X, -X["x"], repeats=7)
    assert (scores["importance"] < 0).all()
    pd.testing.assert_frame_equal(X, original)


def test_conditional_permutation_preserves_a_discrete_duplicate():
    X = pd.DataFrame({"x": [-1.0, 1.0] * 20, "copy": [-1.0, 1.0] * 20})
    scores, diagnostics = conditional_importance(
        UsesX(), X, X["x"], X.copy(), features=["x"], repeats=7, max_depth=1, min_samples_leaf=1,
    )
    np.testing.assert_array_equal(scores["importance"], 0)
    assert diagnostics.loc[0, "mean_fraction_changed"] == 0
    assert diagnostics.loc[0, "conditional_spearman_error"] == 0
    assert diagnostics.loc[0, "marginal_spearman_error"] > 0.5


def test_cfi_partition_does_not_depend_on_evaluation_target():
    X = pd.DataFrame({"x": np.arange(60, dtype=float), "other": np.arange(60, dtype=float) ** 2})
    first, first_diagnostics = conditional_importance(
        UsesX(), X, np.zeros(60), X, repeats=3, max_depth=2, min_samples_leaf=5,
    )
    second, second_diagnostics = conditional_importance(
        UsesX(), X, np.arange(60), X, repeats=3, max_depth=2, min_samples_leaf=5,
    )
    pd.testing.assert_frame_equal(first_diagnostics, second_diagnostics)
    np.testing.assert_array_equal(first["mean_prediction_change"], second["mean_prediction_change"])


def test_conditional_permutation_supports_categorical_original_features():
    class CategoryModel:
        def predict(self, X):
            return X["sex"].map({"M": 1.0, "F": 2.0}).astype(float).to_numpy()

    X = pd.DataFrame({"sex": pd.Categorical(["M", "F"] * 20), "size": [1.0, 2.0] * 20})
    scores, diagnostics = conditional_importance(
        CategoryModel(), X, np.tile([1.0, 2.0], 20), X,
        features=["sex"], repeats=3, max_depth=1, min_samples_leaf=1,
    )
    np.testing.assert_array_equal(scores["importance"], 0)
    assert np.isnan(diagnostics.loc[0, "conditional_spearman_error"])
    assert X["sex"].dtype.name == "category"


def test_loco_refits_to_use_a_duplicate_but_joint_removal_loses_signal():
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.normal(size=120), "other": rng.normal(size=120)})
    X["copy"] = X["x"]
    y = 3 * X["x"] + 2 * X["other"]
    fitted = LinearRegression().fit(X.iloc[:80], y.iloc[:80])
    single = loco_importance(
        LinearRegression(), X.iloc[:80], y.iloc[:80], X.iloc[80:], y.iloc[80:],
        features=["x", "copy"], fitted_model=fitted,
    )
    joint = group_loco_importance(
        LinearRegression(), X.iloc[:80], y.iloc[:80], X.iloc[80:], y.iloc[80:],
        groups={"both": ["x", "copy"]}, fitted_model=fitted,
    )
    np.testing.assert_allclose(single["importance"], 0, atol=1e-12)
    assert joint.loc[0, "importance"] > 1


def test_invalid_repeat_count_is_rejected():
    X = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError, match="positive"):
        permutation_importance(UsesX(), X, X["x"], repeats=0)
