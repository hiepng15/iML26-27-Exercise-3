"""Exact conditional-importance control for a measurement and its duplicate.

The control uses recorded data partitions and original target values. Its only
inputs are a measurement and its exact copy, so each singleton conditional
distribution is a point mass. Joint resampling has no remaining conditioning inputs.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from iml_feature_importance.importance import permutation_importance
from iml_feature_importance.models import make_tree
from iml_feature_importance.study import fit_record, load_design, score_model, write_json

CONTROL_FEATURES = {"wine_red": "alcohol", "abalone": "shell_weight"}


def _validate_pair(X: pd.DataFrame, original: str, duplicate: str) -> None:
    if original == duplicate or len(X.columns) != 2 or set(X.columns) != {original, duplicate}:
        raise ValueError("Use exactly two distinct columns: the original measurement and its duplicate.")
    if X.empty or not X.columns.is_unique:
        raise ValueError("The duplicate control needs nonempty, uniquely named input columns.")
    values = X[[original, duplicate]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Both duplicate-control columns must be finite numeric measurements.")
    if not np.array_equal(values[:, 0], values[:, 1]):
        raise ValueError("The duplicate must equal the original measurement at every row.")


def _baseline(model, X, y):
    predictions = np.asarray(model.predict(X), dtype=float).reshape(-1)
    return predictions, float(mean_absolute_error(y, predictions))


def exact_duplicate_importance(model, X: pd.DataFrame, y, *, original: str, duplicate: str) -> pd.DataFrame:
    """Compute exact singleton CFI by sampling the known conditional point mass.

    If X_duplicate = X_original by construction, conditional sampling of either
    member given the other returns its counterpart's value on the same row.
    Scores are evaluated by actual prediction calls, not assigned zero directly.
    This says nothing about observationally identifiable effects of changing one
    member independently: such a change leaves the constructed support.
    """
    _validate_pair(X, original, duplicate)
    baseline_predictions, baseline = _baseline(model, X, y)
    records = []
    for feature, counterpart in ((original, duplicate), (duplicate, original)):
        resampled = X.copy()
        resampled[feature] = X[counterpart].array
        predictions = np.asarray(model.predict(resampled), dtype=float).reshape(-1)
        records.append({
            "feature": feature, "method": "CFI (exact)", "repeat": 0,
            "importance": float(mean_absolute_error(y, predictions) - baseline),
            "mean_prediction_change": float(np.mean(np.abs(predictions - baseline_predictions))),
            "baseline_mae": baseline,
            "fraction_changed": float(resampled[feature].ne(X[feature]).mean()),
        })
    return pd.DataFrame(records)


def group_duplicate_importance(
    model, X: pd.DataFrame, y, *, original: str, duplicate: str, repeats: int = 50, seed: int = 0,
) -> pd.DataFrame:
    """Jointly permute the two inputs, preserving the complete input-pair support.

    There are no remaining covariates in this control. Drawing a joint input row
    is therefore empirical sampling from P(X_original, X_duplicate), the group
    conditional law with an empty conditioning set. Within-sample permutation is
    its usual empirical permutation estimate; the group importance is estimated.
    """
    _validate_pair(X, original, duplicate)
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    baseline_predictions, baseline = _baseline(model, X, y)
    rng = np.random.default_rng(seed)
    records = []
    for repeat in range(repeats):
        resampled = X.copy()
        order = rng.permutation(len(X))
        for feature in (original, duplicate):
            resampled[feature] = X[feature].iloc[order].array
        _validate_pair(resampled, original, duplicate)
        predictions = np.asarray(model.predict(resampled), dtype=float).reshape(-1)
        records.append({
            "feature": "measurement_pair", "method": "Group CFI (exact)", "repeat": repeat,
            "importance": float(mean_absolute_error(y, predictions) - baseline),
            "mean_prediction_change": float(np.mean(np.abs(predictions - baseline_predictions))),
            "baseline_mae": baseline,
            "fraction_changed": float(resampled.ne(X).any(axis=1).mean()),
        })
    return pd.DataFrame(records)


def _usage(model, original: str, duplicate: str):
    names = model.named_steps["preprocess"].get_feature_names_out()
    splits = model.named_steps["tree"].tree_.feature
    counts = {
        feature: int(np.isin(splits, np.flatnonzero(names == feature)).sum())
        for feature in (original, duplicate)
    }
    # This choice depends only on the fitted training structure, never test scores.
    used = max(counts, key=counts.get) if max(counts.values()) > 0 else ""
    return counts, used


def run_cfi_control(
    data_dir: Path, results_dir: Path, output_dir: Path, *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4), repeats: int = 50,
) -> None:
    """Evaluate exact redundancy with separate control outputs.

    All model seeds are retained. The control uses the recorded data partitions,
    original targets, and development-selected tree depths. It shares the
    previously evaluated test partition, so these results are exploratory and
    do not provide independent confirmation.
    """
    data_dir, results_dir, output_dir = Path(data_dir), Path(results_dir), Path(output_dir)
    if output_dir.resolve() == results_dir.resolve():
        raise ValueError("The supplementary output directory must differ from the main results directory.")
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds) or repeats < 1:
        raise ValueError("Provide distinct model seeds and a positive permutation count.")
    design, datasets = load_design(data_dir, results_dir)
    if not set(datasets).issubset(CONTROL_FEATURES):
        raise ValueError("The control requires a predeclared source measurement for each dataset.")
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "supplementary_posthoc": True,
        "independent_confirmation": False, "reuses_previously_evaluated_test": True,
        "original_design_sha256": hashlib.sha256((results_dir / "design.json").read_bytes()).hexdigest(),
        "source_measurements": {key: CONTROL_FEATURES[key] for key in datasets},
        "model_seeds": list(seeds), "feature_permutations": repeats, "input_count": 2,
        "model": "Decision tree; same depth as primary development-selected tree",
        "singleton_sampling": "Set each member to its counterpart on the same row; exact point mass",
        "group_sampling": "Jointly permute both inputs with the same row order; no remaining covariates",
        "usage_selection": "Highest split-node count using training structure only; ties prefer original",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "protocol.json", protocol)
    scores, importance, usage, diagnostics = [], [], [], []
    for key, dataset in datasets.items():
        manifest = design["datasets"][key]
        original, duplicate = CONTROL_FEATURES[key], f"{CONTROL_FEATURES[key]}_copy"
        pair = dataset.X[[original]].copy()
        pair[duplicate] = pair[original].array
        _validate_pair(pair, original, duplicate)
        a, b = manifest["development"], manifest["test"]
        X_train, X_test, y_train, y_test = pair.iloc[a], pair.iloc[b], dataset.y.iloc[a], dataset.y.iloc[b]
        selected_depth = manifest["selected"]["Tree"]
        depth = None if selected_depth == "unrestricted" else int(selected_depth)
        for seed in seeds:
            identifiers = {"dataset": key, "seed": seed, "depth": depth, "source_feature": original}
            model, _ = fit_record(make_tree(seed, depth), X_train, y_train)
            counts, used = _usage(model, original, duplicate)
            train_score, test_score = score_model(model, X_train, y_train), score_model(model, X_test, y_test)
            scores.append({
                **identifiers, "feature": original, "baseline_mae": test_score["mae"],
                "train_r2": train_score["r2"], "test_r2": test_score["r2"],
            })
            usage.extend({
                **identifiers, "feature": feature, "split_count": count, "used_member": used,
                "selected_for_usage_example": feature == used,
            } for feature, count in counts.items())
            exact = exact_duplicate_importance(model, X_test, y_test, original=original, duplicate=duplicate)
            marginal = permutation_importance(model, X_test, y_test, repeats=repeats, seed=10_000 + seed)
            joint = group_duplicate_importance(
                model, X_test, y_test, original=original, duplicate=duplicate, repeats=repeats, seed=10_000 + seed,
            )
            importance.extend([
                exact.assign(**identifiers), marginal.assign(method="PFI", **identifiers), joint.assign(**identifiers),
            ])
            diagnostics.append({
                **identifiers, "train_pair_equal": bool(X_train[original].eq(X_train[duplicate]).all()),
                "test_pair_equal": bool(X_test[original].eq(X_test[duplicate]).all()),
                "train_rows": len(a), "test_rows": len(b), "used_member": used,
                "singleton_max_abs_importance": float(exact.importance.abs().max()),
                "singleton_max_prediction_change": float(exact.mean_prediction_change.max()),
                "singleton_max_fraction_changed": float(exact.fraction_changed.max()),
                "joint_preserves_pair": True,
            })
        print(f"{key}: exact duplicate CFI control complete for {len(seeds)} model seeds", flush=True)
    values = pd.concat(importance, ignore_index=True)
    pd.DataFrame(scores).to_csv(output_dir / "scores.csv", index=False)
    values.to_csv(output_dir / "importance.csv", index=False)
    pd.DataFrame(usage).to_csv(output_dir / "usage.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output_dir / "diagnostics.csv", index=False)
    summary = values.groupby(["dataset", "source_feature", "method", "feature"], sort=False).agg(
        importance_mean=("importance", "mean"), importance_min=("importance", "min"),
        importance_max=("importance", "max"), prediction_change_mean=("mean_prediction_change", "mean"),
        fraction_changed_mean=("fraction_changed", "mean"), model_seeds=("seed", "nunique"),
        score_count=("importance", "size"),
    ).reset_index()
    summary.to_csv(output_dir / "summary.csv", index=False)
    protocol["completed_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output_dir / "protocol.json", protocol)
