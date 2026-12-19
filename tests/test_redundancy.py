"""Check exact conditional sampling and isolation of the duplicate control."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from iml_feature_importance import redundancy
from iml_feature_importance.data import Dataset
from iml_feature_importance.models import make_tree


def _pair():
    x = np.tile(np.array([-2.0, -1.0, 1.0, 2.0]), 20)
    return pd.DataFrame({"measurement": x, "measurement_copy": x}, index=np.arange(100, 180))


def test_exact_conditional_is_unchanged_while_pair_permutation_changes_a_used_predictor():
    X = _pair()
    y = pd.Series(3 * X.measurement, index=X.index)
    model = make_tree(0, 3).fit(X.iloc[:60], y.iloc[:60])
    original = X.copy(deep=True)
    exact = redundancy.exact_duplicate_importance(
        model, X.iloc[60:], y.iloc[60:], original="measurement", duplicate="measurement_copy",
    )
    np.testing.assert_array_equal(exact.importance, 0)
    np.testing.assert_array_equal(exact.mean_prediction_change, 0)
    np.testing.assert_array_equal(exact.fraction_changed, 0)
    group = redundancy.group_duplicate_importance(
        model, X.iloc[60:], y.iloc[60:], original="measurement", duplicate="measurement_copy", repeats=7,
    )
    assert group.importance.mean() > 1
    assert (group.mean_prediction_change > 0).all()
    pd.testing.assert_frame_equal(X, original)


@pytest.mark.parametrize("problem", ["mismatch", "extra_input", "same_name", "missing"])
def test_exact_control_rejects_an_invalid_known_conditional_law(problem):
    X = _pair()
    duplicate = "measurement_copy"
    if problem == "mismatch":
        X.loc[100, duplicate] += 1
    elif problem == "extra_input":
        X["other"] = 0
    elif problem == "same_name":
        duplicate = "measurement"
    else:
        X.loc[100, duplicate] = np.nan
    with pytest.raises(ValueError):
        redundancy.exact_duplicate_importance(None, X, np.zeros(len(X)), original="measurement", duplicate=duplicate)


def test_conditional_inputs_do_not_depend_on_evaluation_targets():
    class Recorder:
        def __init__(self):
            self.inputs = []

        def predict(self, X):
            self.inputs.append(X.copy(deep=True))
            return X.measurement.to_numpy()

    X = _pair()
    first, second = Recorder(), Recorder()
    redundancy.exact_duplicate_importance(first, X, X.measurement, original="measurement", duplicate="measurement_copy")
    redundancy.exact_duplicate_importance(second, X, -X.measurement, original="measurement", duplicate="measurement_copy")
    for first_X, second_X in zip(first.inputs, second.inputs, strict=True):
        pd.testing.assert_frame_equal(first_X, second_X)


def test_control_reuses_training_partition_and_preserves_original_results(tmp_path, monkeypatch):
    X = _pair()[["measurement"]].reset_index(drop=True)
    X["ignored_real_input"] = np.arange(len(X), dtype=float)
    y = 2 * X.measurement
    dataset = Dataset("Tiny", X, y)
    original_X, original_y = X.copy(deep=True), y.copy(deep=True)
    a, b = list(range(60)), list(range(60, 80))
    design = {"datasets": {"tiny": {"development": a, "test": b, "selected": {"Tree": "3"}}}}
    results_dir, output_dir = tmp_path / "results", tmp_path / "results" / "cfi_control"
    results_dir.mkdir()
    (results_dir / "design.json").write_text(json.dumps(design), encoding="utf-8")
    (results_dir / "scores.csv").write_text("original scores\n", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in results_dir.iterdir() if path.is_file()}
    monkeypatch.setattr(redundancy, "load_design", lambda *args: (design, {"tiny": dataset}))
    monkeypatch.setattr(redundancy, "CONTROL_FEATURES", {"tiny": "measurement"})
    fitted_rows = []

    class TrackingTree(RegressorMixin, BaseEstimator):
        def __init__(self, seed, max_depth):
            self.seed, self.max_depth = seed, max_depth

        def fit(self, X, y):
            # The separate protocol must be recorded before the first fit.
            assert (output_dir / "protocol.json").exists()
            fitted_rows.append(set(X.index))
            assert list(X.columns) == ["measurement", "measurement_copy"]
            self.model_ = make_tree(self.seed, self.max_depth).fit(X, y)
            return self

        def predict(self, X):
            return self.model_.predict(X)

        @property
        def named_steps(self):
            return self.model_.named_steps

    monkeypatch.setattr(redundancy, "make_tree", lambda seed, max_depth: TrackingTree(seed, max_depth))
    redundancy.run_cfi_control(tmp_path / "data", results_dir, output_dir, seeds=(0, 1), repeats=3)
    assert fitted_rows == [set(a), set(a)]
    for name, content in before.items():
        assert (results_dir / name).read_bytes() == content
    protocol = json.loads((output_dir / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["supplementary_posthoc"] and not protocol["independent_confirmation"]
    assert protocol["original_design_sha256"] == hashlib.sha256(before["design.json"]).hexdigest()
    importance = pd.read_csv(output_dir / "importance.csv")
    assert len(importance) == 2 * (2 + 2 * 3 + 3)
    assert set(importance.method) == {"PFI", "CFI (exact)", "Group CFI (exact)"}
    assert importance.loc[importance.method == "CFI (exact)", "importance"].eq(0).all()
    assert pd.read_csv(output_dir / "diagnostics.csv").joint_preserves_pair.all()
    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)


def test_control_rejects_main_results_directory(tmp_path):
    with pytest.raises(ValueError, match="must differ"):
        redundancy.run_cfi_control(tmp_path / "data", tmp_path / "results", tmp_path / "results")
