"""Final native-data comparisons and clearly labelled independent-noise controls."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from iml_feature_importance.importance import (
    conditional_importance,
    group_loco_importance,
    loco_importance,
    permutation_importance,
)
from iml_feature_importance.study import fit_record, load_design, model_candidates, score_model


def _save(tables: list[pd.DataFrame | dict], path: Path, columns=None) -> None:
    if not tables:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    elif isinstance(tables[0], pd.DataFrame):
        pd.concat(tables, ignore_index=True).to_csv(path, index=False)
    else:
        pd.DataFrame(tables).to_csv(path, index=False)


def _performance(model, X_train, y_train, X_test, y_test):
    return {
        **{f"train_{name}": value for name, value in score_model(model, X_train, y_train).items()},
        **{f"test_{name}": value for name, value in score_model(model, X_test, y_test).items()},
    }


def _loco_with_warnings(function, estimator, X_train, y_train, X_test, y_test, *, identifiers, stage,
                        name, warning_records, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        values = function(estimator, X_train, y_train, X_test, y_test, **kwargs)
    for warning in caught:
        warning_records.append({
            **identifiers, "stage": stage, "feature": name,
            "warning_category": warning.category.__name__, "message": str(warning.message),
        })
    return values


def run_core(data_dir: Path, results_dir: Path) -> None:
    """Use recorded selections and holdout rows without further model tuning.

    PFI and the primary subgroup CFI use the recorded permutation budget (50).
    CFI depth sensitivity uses ten permutations at each alternative depth. LOCO
    reuses the fitted full baseline and refits identical fixed hyperparameters.
    """
    design, datasets = load_design(data_dir, results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    seed, protocol = design["seed"], design["protocol"]
    repeats = protocol["permutation_repeats"]
    sensitivity_repeats = protocol.get("cfi_sensitivity_repeats", 10)
    scores, importance, diagnostics, sensitivity, group_scores, training_warnings = [], [], [], [], [], []
    warning_columns = ["dataset", "family", "model", "stage", "feature", "warning_category", "message"]
    for key, dataset in datasets.items():
        manifest = design["datasets"][key]
        X_train, X_test = dataset.X.iloc[manifest["development"]], dataset.X.iloc[manifest["test"]]
        y_train, y_test = dataset.y.iloc[manifest["development"]], dataset.y.iloc[manifest["test"]]
        for family, selected in manifest["selected"].items():
            identifiers = {"dataset": key, "family": family, "model": selected}
            estimator = model_candidates(seed)[family][selected]
            fitted, info = fit_record(estimator, X_train, y_train)
            scores.append({**identifiers, **_performance(fitted, X_train, y_train, X_test, y_test), **info})
            _save(scores, results_dir / "scores.csv")
            if info["convergence_warning"]:
                training_warnings.append({
                    **identifiers, "stage": "full_fit", "feature": "",
                    "warning_category": "ConvergenceWarning",
                    "message": "Full-model optimizer reported non-convergence; training budget was unchanged.",
                })
            values = permutation_importance(fitted, X_test, y_test, repeats=repeats, seed=seed)
            importance.append(values.assign(**identifiers, method="PFI"))
            _save(importance, results_dir / "importance.csv")
            values, diag = conditional_importance(
                fitted, X_test, y_test, X_train, repeats=repeats, seed=seed,
                max_depth=protocol["cfi_depth"], min_samples_leaf=protocol["cfi_min_samples_leaf"],
            )
            importance.append(values.assign(**identifiers, method="CFI"))
            diagnostics.append(diag.assign(**identifiers))
            sensitivity.append(values.assign(
                **identifiers, method="CFI", max_depth=protocol["cfi_depth"], repeats_requested=repeats,
            ))
            _save(importance, results_dir / "importance.csv")
            _save(diagnostics, results_dir / "cfi_diagnostics.csv")
            _save(sensitivity, results_dir / "cfi_sensitivity.csv")
            for depth in protocol["cfi_sensitivity_depths"]:
                alternative, diag = conditional_importance(
                    fitted, X_test, y_test, X_train, repeats=sensitivity_repeats, seed=seed,
                    max_depth=depth, min_samples_leaf=protocol["cfi_min_samples_leaf"],
                )
                sensitivity.append(alternative.assign(
                    **identifiers, method="CFI", max_depth=depth, repeats_requested=sensitivity_repeats,
                ))
                diagnostics.append(diag.assign(**identifiers))
                _save(sensitivity, results_dir / "cfi_sensitivity.csv")
                _save(diagnostics, results_dir / "cfi_diagnostics.csv")
            for feature in X_train.columns:
                values = _loco_with_warnings(
                    loco_importance, estimator, X_train, y_train, X_test, y_test,
                    identifiers=identifiers, stage="single_loco", name=feature,
                    warning_records=training_warnings, features=[feature], fitted_model=fitted, seed=seed,
                )
                importance.append(values.assign(
                    **identifiers, method="LOCO", repeat=0, mean_prediction_change=np.nan,
                ))
                _save(importance, results_dir / "importance.csv")
                _save(training_warnings, results_dir / "training_warnings.csv", warning_columns)
            for name, columns in manifest["feature_groups"].items():
                values = _loco_with_warnings(
                    group_loco_importance, estimator, X_train, y_train, X_test, y_test,
                    identifiers=identifiers, stage="group_loco", name=name,
                    warning_records=training_warnings, groups={name: columns}, fitted_model=fitted, seed=seed,
                )
                group_scores.append(values.assign(**identifiers, method="Group LOCO", repeat=0))
                _save(group_scores, results_dir / "group_loco.csv")
                _save(training_warnings, results_dir / "training_warnings.csv", warning_columns)
            print(f"{key} {family} {selected}: final PFI/CFI/LOCO complete", flush=True)
    _save(training_warnings, results_dir / "training_warnings.csv", warning_columns)


def run_noise(data_dir: Path, results_dir: Path) -> None:
    """Compare train/test PFI only for three added independent normal inputs.

    Original targets and manifest splits are retained. Split-node usage and
    prediction changes establish whether the fitted model actually uses a noise
    input, independently of whether that use improves held-out MAE.
    """
    design, datasets = load_design(data_dir, results_dir)
    seed, protocol = design["seed"], design["protocol"]
    importance, usage, scores = [], [], []
    names = [f"noise_{index + 1}" for index in range(protocol["noise_columns"])]
    for number, (key, dataset) in enumerate(datasets.items()):
        manifest = design["datasets"][key]
        rng = np.random.default_rng(seed + 10_000 + number)
        augmented = dataset.X.copy()
        for name in names:
            augmented[name] = rng.standard_normal(len(augmented))
        X_train, X_test = augmented.iloc[manifest["development"]], augmented.iloc[manifest["test"]]
        y_train, y_test = dataset.y.iloc[manifest["development"]], dataset.y.iloc[manifest["test"]]
        variants = {"Good fit": manifest["selected"]["Tree"], "Unrestricted": "unrestricted"}
        for level, selected in variants.items():
            identifiers = {"dataset": key, "family": "Tree", "level": level, "model": level, "setting": selected}
            fitted, info = fit_record(model_candidates(seed)["Tree"][selected], X_train, y_train)
            scores.append({**identifiers, **_performance(fitted, X_train, y_train, X_test, y_test), **info})
            transformed_names = fitted.named_steps["preprocess"].get_feature_names_out()
            used = fitted.named_steps["tree"].tree_.feature
            for name in names:
                indices = np.flatnonzero(transformed_names == name)
                usage.append({
                    **identifiers, "feature": name,
                    "split_count": int(np.isin(used, indices).sum()),
                })
            for split, X, y in (("Train", X_train, y_train), ("Test", X_test, y_test)):
                values = permutation_importance(
                    fitted, X, y, features=names, repeats=protocol["permutation_repeats"], seed=seed,
                )
                importance.append(values.assign(**identifiers, partition=split, method="PFI"))
            _save(importance, results_dir / "noise_importance.csv")
            _save(usage, results_dir / "noise_usage.csv")
            _save(scores, results_dir / "noise_scores.csv")
            print(f"{key} {level}: noise-control train/test PFI complete", flush=True)
