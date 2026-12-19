"""Exercise the complete recorded workflow offline on tiny categorical data."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from iml_feature_importance import experiments, study
from iml_feature_importance.data import Dataset
from iml_feature_importance.models import make_tree
from scripts import run_experiment


class TrackingTree(RegressorMixin, BaseEstimator):
    """Use the real preprocessing while recording every learner fit/prediction."""

    fits = []
    predictions = []

    def __init__(self, max_depth=2, random_state=0):
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        type(self).fits.append((set(X.index), tuple(X.columns)))
        self.model_ = make_tree(self.random_state, self.max_depth).fit(X, y)
        return self

    def predict(self, X):
        type(self).predictions.append((set(X.index), tuple(X.columns)))
        return self.model_.predict(X)

    @property
    def named_steps(self):
        return self.model_.named_steps


def test_development_to_locked_core_noise_and_pimp_keeps_partitions_and_raw_features(tmp_path, monkeypatch):
    # Each input row is repeated: a random row split would leak these groups.
    group = np.repeat(np.arange(32), 2)
    X = pd.DataFrame({
        "x": group.astype(float),
        "z": group * 0.9 + np.sin(group),
        "sex": pd.Categorical(np.where(group % 2, "F", "M"), categories=["M", "F", "I"]),
    })
    y = pd.Series(2 * X.x + 0.3 * X.z + (X.sex == "F"), name="rings")
    dataset = Dataset("Tiny offline dataset", X, y, pd.Series(group))
    original_X, original_y = X.copy(deep=True), y.copy(deep=True)
    monkeypatch.setattr(study, "LOADERS", {"tiny": lambda data_dir: dataset})
    monkeypatch.setattr(study, "FEATURE_GROUPS", {"tiny": {"related_measurements": ["x", "z"]}})

    def candidates(seed):
        return {"Tree": {
            "2": TrackingTree(2, seed),
            "unrestricted": TrackingTree(None, seed),
        }}

    monkeypatch.setattr(study, "model_candidates", candidates)
    monkeypatch.setattr(experiments, "model_candidates", candidates)
    TrackingTree.fits, TrackingTree.predictions = [], []
    data_dir, results_dir = tmp_path / "data", tmp_path / "results"
    design = study.develop(data_dir, results_dir, seed=9, repeats=2)
    manifest = design["datasets"]["tiny"]
    development, holdout = set(manifest["development"]), set(manifest["test"])

    assert development.isdisjoint(holdout)
    assert development | holdout == set(X.index)
    assert set(dataset.groups.iloc[list(development)]).isdisjoint(dataset.groups.iloc[list(holdout)])
    for split in manifest["validation_splits"]:
        train, valid = set(split["train"]), set(split["validation"])
        assert train | valid <= development
        assert train.isdisjoint(valid)
        assert set(dataset.groups.iloc[list(train)]).isdisjoint(dataset.groups.iloc[list(valid)])
    # The final rows must not even be scored during development exploration.
    assert TrackingTree.fits and TrackingTree.predictions
    assert all(rows <= development for rows, _ in TrackingTree.fits + TrackingTree.predictions)
    assert not (results_dir / "final_evaluation.json").exists()

    # These are test-only budgets, changed before the final design is locked.
    design["protocol"].update({
        "permutation_repeats": 2, "cfi_min_samples_leaf": 4,
        "cfi_sensitivity_depths": [2], "cfi_sensitivity_repeats": 2,
        "noise_columns": 1, "pimp_null_repeats": 2, "pimp_importance_repeats": 2,
    })
    study.write_json(results_dir / "design.json", design)
    for stage in ["core", "noise", "pimp"]:
        monkeypatch.setattr("sys.argv", [
            "run_experiment.py", "--stage", stage,
            "--data-dir", str(data_dir), "--results-dir", str(results_dir),
        ])
        run_experiment.main()

    # Refit-based ablations and noise controls never fit on holdout observations.
    assert all(rows <= development for rows, _ in TrackingTree.fits)
    assert any("sex" not in columns for _, columns in TrackingTree.fits)  # Actual categorical LOCO refit.
    importance = pd.read_csv(results_dir / "importance.csv")
    assert set(importance.method) == {"PFI", "CFI", "LOCO"}
    assert set(importance.feature) == {"x", "z", "sex"}
    assert set(importance.loc[importance.method == "LOCO", "feature"]) == {"x", "z", "sex"}
    group_loco = pd.read_csv(results_dir / "group_loco.csv")
    assert group_loco.loc[0, "removed_features"] == "x;z"
    noise = pd.read_csv(results_dir / "noise_importance.csv")
    assert set(noise.feature) == {"noise_1"}
    assert set(noise.partition) == {"Train", "Test"}
    pimp = pd.read_csv(results_dir / "pimp_summary.csv")
    assert set(pimp.feature) == {"x", "z", "sex"}
    assert (pimp.raw_p >= 1 / 3).all()
    lock = json.loads((results_dir / "final_evaluation.json").read_text(encoding="utf-8"))
    assert set(lock["completed_stages"]) == {"core", "noise", "pimp"}
    assert lock["design_sha256"] == hashlib.sha256((results_dir / "design.json").read_bytes()).hexdigest()
    pd.testing.assert_frame_equal(dataset.X, original_X)
    pd.testing.assert_series_equal(dataset.y, original_y)
