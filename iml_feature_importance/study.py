"""Development-only exploration and a recorded design for the final holdout."""

from __future__ import annotations

import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from iml_feature_importance.data import Dataset, load_abalone, load_wine_red
from iml_feature_importance.importance import conditional_importance, permutation_importance
from iml_feature_importance.models import mlp_candidates, tree_candidates

LOADERS = {"wine_red": load_wine_red, "abalone": load_abalone}
FEATURE_GROUPS = {
    "wine_red": {
        "sulfur_measurements": ["free_sulfur_dioxide", "total_sulfur_dioxide"],
        "acidity_measurements": ["fixed_acidity", "citric_acid", "pH"],
    },
    "abalone": {
        "length_and_diameter": ["length", "diameter"],
        "weight_measurements": ["whole_weight", "shucked_weight", "viscera_weight", "shell_weight"],
    },
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def dataset_fingerprint(dataset: Dataset) -> str:
    """Detect changed source values/row order before reusing a split manifest."""
    frame = dataset.X.assign(__target__=dataset.y)
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def split_indices(dataset: Dataset, indices: np.ndarray, count: int, seed: int):
    """Shared 75/25 splits; identical input rows never cross a boundary."""
    if dataset.groups is None:
        splitter = ShuffleSplit(n_splits=count, test_size=0.25, random_state=seed)
        pairs = splitter.split(dataset.X.iloc[indices])
    else:
        splitter = GroupShuffleSplit(n_splits=count, test_size=0.25, random_state=seed)
        pairs = splitter.split(dataset.X.iloc[indices], groups=dataset.groups.iloc[indices])
    return [(indices[a], indices[b]) for a, b in pairs]


def fit_record(estimator, X, y):
    """Keep the fitted estimator and explicitly record optimizer-budget warnings."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fitted = clone(estimator).fit(X, y)
    messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    inner = getattr(fitted, "regressor_", fitted)
    mlp = getattr(inner, "named_steps", {}).get("mlp")
    return fitted, {
        "convergence_warning": bool(messages), "n_iter": int(mlp.n_iter_) if mlp is not None else 0,
        "fit_seconds": time.perf_counter() - start,
    }


def score_model(model, X, y):
    predictions = model.predict(X)
    return {"r2": r2_score(y, predictions), "mae": mean_absolute_error(y, predictions)}


def model_candidates(seed: int):
    return {"Tree": tree_candidates(seed), "MLP": mlp_candidates(seed)}


def _development_audit(key: str, dataset: Dataset, indices: np.ndarray, output: Path):
    X, y = dataset.X.iloc[indices], dataset.y.iloc[indices]
    X.describe(include="all").to_csv(output / f"{key}_feature_summary.csv")
    y.describe().to_csv(output / f"{key}_target_summary.csv")
    numeric = X.select_dtypes(include=np.number)
    corr = numeric.corr(method="spearman")
    records = [
        {"dataset": key, "feature_a": a, "feature_b": b, "spearman": corr.loc[a, b]}
        for a in corr.index for b in corr.columns
    ]
    audit = {
        "dataset": key, "development_rows": len(indices), "original_features": X.shape[1],
        "missing_input_cells": int(X.isna().sum().sum()),
        "duplicate_input_rows_in_development": int(X.duplicated().sum()),
        "zero_height_rows": int((X["height"] == 0).sum()) if "height" in X else 0,
        "target_mean": float(y.mean()), "target_sd": float(y.std()),
    }
    return audit, records


def develop(data_dir: Path, results_dir: Path, *, seed: int = 0, repeats: int = 5):
    """Select models and inspect data using development rows only.

    The final holdout indices are recorded but their outcomes are never scored in
    this stage. All native feature groups were defined before exploring outcomes.
    """
    if repeats < 2:
        raise ValueError("Use at least two validation splits.")
    if (results_dir / "final_evaluation.json").exists():
        raise ValueError("Final evaluation has started. Use a new results directory for another design.")
    output = results_dir / "development"
    output.mkdir(parents=True, exist_ok=True)
    validation, audits, correlations, pilot, diagnostics = [], [], [], [], []
    manifests = {}
    for key, loader in LOADERS.items():
        dataset = loader(data_dir)
        development, test = split_indices(dataset, np.arange(len(dataset.X)), 1, seed)[0]
        folds = split_indices(dataset, development, repeats, seed + 1)
        audit, correlation = _development_audit(key, dataset, development, output)
        audits.append(audit)
        correlations.extend(correlation)
        selected = {}
        for family, candidates in model_candidates(seed).items():
            for name, estimator in candidates.items():
                for fold, (train, valid) in enumerate(folds):
                    model, info = fit_record(estimator, dataset.X.iloc[train], dataset.y.iloc[train])
                    train_scores = score_model(model, dataset.X.iloc[train], dataset.y.iloc[train])
                    valid_scores = score_model(model, dataset.X.iloc[valid], dataset.y.iloc[valid])
                    validation.append({
                        "dataset": key, "family": family, "model": name, "split": fold,
                        "train_r2": train_scores["r2"], "validation_r2": valid_scores["r2"],
                        "train_mae": train_scores["mae"], "validation_mae": valid_scores["mae"], **info,
                    })
                current = pd.DataFrame(validation)
                pd.DataFrame(validation).to_csv(output / "validation_scores.csv", index=False)
                scores = current.loc[(current.dataset == key) & (current.family == family) & (current.model == name)]
                print(f"{key} {family} {name}: validation R2={scores.validation_r2.mean():.3f}", flush=True)
            scores = pd.DataFrame(validation)
            means = scores.loc[(scores.dataset == key) & (scores.family == family)].groupby(
                "model", sort=False
            ).validation_r2.mean()
            selected[family] = str(means.idxmax())
        # A small pilot uses only the first development validation split and the selected tree.
        train, valid = folds[0]
        estimator = model_candidates(seed)["Tree"][selected["Tree"]]
        model, _ = fit_record(estimator, dataset.X.iloc[train], dataset.y.iloc[train])
        for method in ("PFI", "CFI"):
            if method == "PFI":
                values = permutation_importance(model, dataset.X.iloc[valid], dataset.y.iloc[valid], repeats=10, seed=seed)
            else:
                values, diag = conditional_importance(
                    model, dataset.X.iloc[valid], dataset.y.iloc[valid], dataset.X.iloc[train],
                    repeats=10, seed=seed, max_depth=3, min_samples_leaf=50,
                )
                diagnostics.append(diag.assign(dataset=key, stage="development"))
            pilot.append(values.assign(dataset=key, family="Tree", method=method))
        manifests[key] = {
            "fingerprint": dataset_fingerprint(dataset), "development": development.tolist(),
            "test": test.tolist(), "selected": selected, "feature_groups": FEATURE_GROUPS[key],
            "validation_splits": [{"train": a.tolist(), "validation": b.tolist()} for a, b in folds],
        }
        pd.DataFrame(audits).to_csv(output / "data_audit.csv", index=False)
        pd.DataFrame(correlations).to_csv(output / "correlations.csv", index=False)
        pd.concat(pilot, ignore_index=True).to_csv(output / "pilot_importance.csv", index=False)
        pd.concat(diagnostics, ignore_index=True).to_csv(output / "cfi_diagnostics.csv", index=False)
    design = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "stage": "development_complete",
        "seed": seed, "validation_repeats": repeats, "python": platform.python_version(),
        "sklearn": sklearn.__version__, "selection_metric": "mean validation R2",
        "importance_loss": "MAE increase (signed)", "datasets": manifests,
        "protocol": {
            "permutation_repeats": 50, "cfi_depth": 3, "cfi_sensitivity_depths": [2, 4],
            "cfi_sensitivity_repeats": 10,
            "cfi_min_samples_leaf": 50, "noise_columns": 3,
            "noise_models": ["selected tree depth", "unrestricted tree"],
            "loco": "fixed validated hyperparameters; no retuning after feature removal",
            "pimp_tree_depth": 6, "pimp_null_repeats": 999, "pimp_importance_repeats": 10,
            "pimp_null": "independently permute training and evaluation targets; fixed feature perturbations",
        },
    }
    write_json(results_dir / "design.json", design)
    return design


def load_design(data_dir: Path, results_dir: Path):
    path = results_dir / "design.json"
    if not path.exists():
        raise FileNotFoundError("Run --stage develop before final evaluation.")
    design = json.loads(path.read_text(encoding="utf-8"))
    lock_path = results_dir / "final_evaluation.json"
    if lock_path.exists():
        locked = json.loads(lock_path.read_text(encoding="utf-8"))
        if locked.get("design_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("The recorded design changed after final evaluation started.")
    datasets = {key: LOADERS[key](data_dir) for key in design["datasets"]}
    for key, dataset in datasets.items():
        if dataset_fingerprint(dataset) != design["datasets"][key]["fingerprint"]:
            raise ValueError(f"Source data changed for {key}; do not reuse the recorded splits.")
    return design, datasets
