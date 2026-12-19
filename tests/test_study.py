"""Verify isolation of development/test rows and changes to source data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from iml_feature_importance.data import Dataset
from iml_feature_importance.study import dataset_fingerprint, develop, fit_record, load_design, score_model, split_indices


def test_identical_input_groups_stay_together_in_outer_and_inner_splits():
    groups = pd.Series(np.repeat(np.arange(20), 3))
    dataset = Dataset("grouped", pd.DataFrame({"x": groups.astype(float)}), groups, groups)
    development, test = split_indices(dataset, np.arange(len(groups)), 1, 0)[0]
    assert set(groups.iloc[development]).isdisjoint(groups.iloc[test])
    for train, valid in split_indices(dataset, development, 5, 1):
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[valid])
        assert set(train).isdisjoint(test)
        assert set(valid).isdisjoint(test)


def test_source_fingerprint_detects_reordered_and_changed_targets():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([2.0, 4.0, 6.0, 8.0])
    original = dataset_fingerprint(Dataset("a", X, y))
    assert original != dataset_fingerprint(Dataset("a", X, y + 1))
    assert original != dataset_fingerprint(Dataset("a", X.iloc[::-1].reset_index(drop=True), y))


def test_fitting_clones_the_estimator_and_scores_in_target_units():
    X = pd.DataFrame({"x": np.arange(10.0)})
    y = 3 * X.x + 7
    estimator = LinearRegression()
    fitted, info = fit_record(estimator, X, y)
    assert not hasattr(estimator, "coef_")
    assert score_model(fitted, X, y)["mae"] == pytest.approx(0, abs=1e-12)
    assert score_model(fitted, X, y)["r2"] == pytest.approx(1)
    assert not info["convergence_warning"]


def test_locked_design_cannot_be_replaced_or_reused_after_edits(tmp_path):
    (tmp_path / "design.json").write_text('{"datasets": {}}', encoding="utf-8")
    (tmp_path / "final_evaluation.json").write_text('{"design_sha256": "changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="design changed"):
        load_design(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="Final evaluation has started"):
        develop(tmp_path, tmp_path)
