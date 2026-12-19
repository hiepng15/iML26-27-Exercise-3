"""A target-permutation reference for MAE-based permutation importance.

PIMP refits a fixed learner to permuted targets and compares observed PFI
with the resulting reference scores. This is a global target-null reference,
not an automatically calibrated test of a feature's marginal or conditional
independence while other signal remains. A large p-value or small importance
alone does not establish irrelevance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone


def _permutation_batch(
    X: pd.DataFrame, features: list[str], repeats: int, rng: np.random.Generator,
) -> pd.DataFrame:
    """Stack baseline and feature/repetition blocks for one fast prediction call."""
    blocks = [X]
    for feature in features:
        for _ in range(repeats):
            perturbed = X.copy()
            # Permute values, not the index: labels must not undo the permutation.
            perturbed[feature] = X[feature].iloc[rng.permutation(len(X))].to_numpy()
            blocks.append(perturbed)
    return pd.concat(blocks, ignore_index=True)


def _scores(model, batch: pd.DataFrame, y: np.ndarray, n_features: int, repeats: int):
    predictions = np.asarray(model.predict(batch)).reshape(1 + n_features * repeats, len(y))
    losses = np.abs(predictions - y[None, :]).mean(axis=1)
    importance = (losses[1:] - losses[0]).reshape(n_features, repeats).mean(axis=1)
    return float(losses[0]), importance


def _p_values(observed: np.ndarray, null_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upper-tail Monte Carlo p-values, counting ties and including the observed draw."""
    raw = (1 + np.sum(null_values >= observed[None, :], axis=0)) / (len(null_values) + 1)
    return raw, np.minimum(1.0, raw * len(observed))


def _null_frame(null_values: np.ndarray, features: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "null_repeat": np.repeat(np.arange(1, len(null_values) + 1, dtype=np.int64), len(features)),
        "feature": np.tile(features, len(null_values)),
        "importance": null_values.ravel(),
    })


def target_permutation_reference(
    estimator,
    X_train: pd.DataFrame,
    y_train,
    X_eval: pd.DataFrame,
    y_eval,
    *,
    features: Sequence[str] | None = None,
    null_repeats: int = 999,
    importance_repeats: int = 10,
    seed: int = 0,
    progress_every: int = 50,
    checkpoint_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-feature PIMP summaries and long-form global-null PFI scores.

    Hyperparameters must be fixed in advance. A fresh clone is fitted to the
    original training targets and to each permuted training target vector.
    Evaluation targets are independently permuted *within the evaluation split*
    for each null fit; labels never move between training and evaluation rows.
    All models see exactly the same evaluation-feature permutation schedule.

    Importance is the mean increase in MAE, without clipping negative values.
    Upper-tail p-values use ``(1 + count(null >= observed)) / (B + 1)``;
    Bonferroni controls the reported family of ``len(features)`` comparisons
    only insofar as the underlying reference p-values are valid for the null
    of interest. Global target permutation is not a general conditional test.

    Optional checkpoints overwrite progress CSVs; they are not resumed.
    Permutation variation here is distinct from sampling/refitting uncertainty.
    """
    if null_repeats < 1 or importance_repeats < 1:
        raise ValueError("Both repetition counts must be positive.")
    if progress_every < 0:
        raise ValueError("progress_every must be nonnegative (zero disables progress messages).")
    if len(X_train) == 0 or len(X_eval) < 2:
        raise ValueError("Need training data and at least two evaluation rows.")
    if list(X_train.columns) != list(X_eval.columns):
        raise ValueError("Training and evaluation columns must match in order.")
    chosen = list(X_eval.columns) if features is None else list(features)
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError("features must contain distinct feature names.")
    if any(feature not in X_eval for feature in chosen):
        raise ValueError("All requested features must exist in the input data.")
    train_targets = np.asarray(y_train, dtype=float).reshape(-1)
    eval_targets = np.asarray(y_eval, dtype=float).reshape(-1)
    if len(train_targets) != len(X_train) or len(eval_targets) != len(X_eval):
        raise ValueError("Target lengths must match their corresponding feature matrices.")
    if not np.isfinite(train_targets).all() or not np.isfinite(eval_targets).all():
        raise ValueError("Targets must be finite.")

    permutation_seed, target_seed = np.random.SeedSequence(seed).spawn(2)
    batch = _permutation_batch(X_eval, chosen, importance_repeats, np.random.default_rng(permutation_seed))
    rng = np.random.default_rng(target_seed)
    observed_model = clone(estimator).fit(X_train, train_targets)
    baseline_mae, observed = _scores(observed_model, batch, eval_targets, len(chosen), importance_repeats)
    null_values = np.empty((null_repeats, len(chosen)))
    metadata = {
        "reference": "global_target_null",
        "features": chosen,
        "train_rows": len(X_train),
        "evaluation_rows": len(X_eval),
        "null_repeats": null_repeats,
        "importance_repeats": importance_repeats,
        "seed": seed,
        "estimator": repr(estimator),
        "complete": False,
    }
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "pimp_run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for repeat in range(null_repeats):
        null_train_targets = rng.permutation(train_targets)
        null_eval_targets = rng.permutation(eval_targets)
        null_model = clone(estimator).fit(X_train, null_train_targets)
        _, null_values[repeat] = _scores(null_model, batch, null_eval_targets, len(chosen), importance_repeats)
        completed = repeat + 1
        checkpoint_due = completed == null_repeats or (progress_every > 0 and completed % progress_every == 0)
        if checkpoint_due:
            if progress_every > 0:
                print(f"PIMP target-null reference: {completed}/{null_repeats} fits", flush=True)
            if checkpoint_dir is not None:
                _null_frame(null_values[:completed], chosen).to_csv(checkpoint_dir / "pimp_null_partial.csv", index=False)

    raw, adjusted = _p_values(observed, null_values)
    summary = pd.DataFrame({
        "feature": chosen,
        "observed_importance": observed,
        "baseline_mae": baseline_mae,
        "null_mean": null_values.mean(axis=0),
        "null_sd": null_values.std(axis=0, ddof=1) if null_repeats > 1 else np.nan,
        "raw_p": raw,
        "bonferroni_p": adjusted,
        "significant": adjusted < 0.05,
        "null_repeats": null_repeats,
        "importance_repeats": importance_repeats,
    })
    summary.attrs["reference"] = "global_target_null_not_general_feature_independence_test"
    null_frame = _null_frame(null_values, chosen)
    if checkpoint_dir is not None:
        summary.to_csv(checkpoint_dir / "pimp_summary.csv", index=False)
        metadata["complete"] = True
        (checkpoint_dir / "pimp_run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary, null_frame
