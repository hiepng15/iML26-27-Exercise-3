"""Loss-based importance for fixed models and paired learner refits.

All scores are increases in MAE, in target units. Negative estimates are retained.
Conditional permutation uses a learned subgroup approximation, not an exact
sample from the full conditional distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def _features(X: pd.DataFrame, features: Sequence[str] | None) -> list[str]:
    selected = list(X.columns if features is None else features)
    if X.empty or not X.columns.is_unique:
        raise ValueError("X must have rows and uniquely named columns.")
    if not selected or len(selected) != len(set(selected)) or not set(selected).issubset(X.columns):
        raise ValueError("Select distinct, existing feature columns.")
    return selected


def _baseline(model, X: pd.DataFrame, y) -> tuple[np.ndarray, float]:
    predictions = np.asarray(model.predict(X), dtype=float).reshape(-1)
    return predictions, float(mean_absolute_error(y, predictions))


def _record(model, X, y, feature, order, repeat, baseline, original_predictions):
    perturbed = X.copy()
    # Assigning the ExtensionArray preserves categorical dtype and positional order.
    perturbed[feature] = X[feature].iloc[order].array
    predictions = np.asarray(model.predict(perturbed), dtype=float).reshape(-1)
    same = X[feature].eq(perturbed[feature]) | (X[feature].isna() & perturbed[feature].isna())
    return {
        "feature": feature, "repeat": repeat,
        "importance": float(mean_absolute_error(y, predictions) - baseline),
        "mean_prediction_change": float(np.mean(np.abs(predictions - original_predictions))),
        "baseline_mae": baseline, "fraction_changed": float((~same).mean()),
    }


def permutation_importance(
    model, X: pd.DataFrame, y, *, features: Sequence[str] | None = None,
    repeats: int = 50, seed: int = 0,
) -> pd.DataFrame:
    """Return one row per original feature and random marginal permutation.

    Repetition spread measures Monte Carlo variation conditional on this model
    and evaluation sample; it is not a population confidence interval.
    """
    selected = _features(X, features)
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    predictions, baseline = _baseline(model, X, y)
    rng = np.random.default_rng(seed)
    records = [
        _record(model, X, y, feature, rng.permutation(len(X)), repeat, baseline, predictions)
        for feature in selected for repeat in range(repeats)
    ]
    return pd.DataFrame(records)


def _partition_tree(X_reference, feature, max_depth, min_samples_leaf, seed):
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), make_column_selector(dtype_include=np.number)),
        ("category", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), make_column_selector(dtype_exclude=np.number)),
    ])
    tree_type = DecisionTreeRegressor if pd.api.types.is_numeric_dtype(X_reference[feature]) else DecisionTreeClassifier
    tree = make_pipeline(preprocessing, tree_type(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed,
    ))
    available = X_reference[feature].notna()
    tree.fit(X_reference.loc[available].drop(columns=feature), X_reference.loc[available, feature])
    return tree


def _correlations(ranks: np.ndarray, others: np.ndarray) -> np.ndarray:
    correlations = []
    for column in others.T:
        valid = np.isfinite(ranks) & np.isfinite(column)
        left, right = ranks[valid], column[valid]
        left, right = left - left.mean(), right - right.mean()
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        correlations.append(np.dot(left, right) / denominator if denominator > 0 else np.nan)
    return np.asarray(correlations)


def _finite_mean(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else float("nan")


def conditional_importance(
    model, X: pd.DataFrame, y, X_reference: pd.DataFrame, *,
    features: Sequence[str] | None = None, repeats: int = 50, seed: int = 0,
    max_depth: int = 3, min_samples_leaf: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Approximate CFI by permuting held-out feature values within learned leaves.

    A partition tree predicts X_j from X_-j using reference inputs only (no y).
    This preserves empirical feature marginals and leaf membership but need not
    preserve the full joint distribution. Diagnostics expose coarse partitions
    and small held-out leaves. Correlation diagnostics cover numeric inputs only.
    """
    selected = _features(X, features)
    if repeats < 1 or min_samples_leaf < 1 or max_depth < 1 or X.shape[1] < 2:
        raise ValueError("Use positive repeats/depth/leaf size and at least two inputs.")
    if list(X_reference.columns) != list(X.columns):
        raise ValueError("Reference and evaluation inputs must have the same columns and order.")
    predictions, baseline = _baseline(model, X, y)
    rng = np.random.default_rng(seed)
    records, diagnostics = [], []
    for feature in selected:
        partition = _partition_tree(X_reference, feature, max_depth, min_samples_leaf, seed)
        leaves = partition[-1].apply(partition[0].transform(X.drop(columns=feature)))
        groups = [np.flatnonzero(leaves == leaf) for leaf in np.unique(leaves)]
        sizes = np.asarray([len(group) for group in groups])
        numeric = X.select_dtypes(include=np.number).drop(columns=feature, errors="ignore")
        ranks = X[feature].rank().to_numpy() if pd.api.types.is_numeric_dtype(X[feature]) else None
        others = numeric.rank().to_numpy()
        original_corr = _correlations(ranks, others) if ranks is not None else None
        marginal_errors, conditional_errors, changed = [], [], []
        for repeat in range(repeats):
            order = np.arange(len(X))
            for group in groups:
                order[group] = rng.permutation(group)
            record = _record(model, X, y, feature, order, repeat, baseline, predictions)
            records.append(record)
            changed.append(record["fraction_changed"])
            if ranks is not None:
                marginal_errors.append(_finite_mean(np.abs(
                    _correlations(ranks[rng.permutation(len(X))], others) - original_corr,
                )))
                conditional_errors.append(_finite_mean(np.abs(_correlations(ranks[order], others) - original_corr)))
        diagnostics.append({
            "feature": feature, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
            "evaluation_leaves": len(groups), "min_leaf_size": int(sizes.min()),
            "median_leaf_size": float(np.median(sizes)),
            "singleton_fraction": float(np.sum(sizes[sizes == 1]) / len(X)),
            "mean_fraction_changed": float(np.mean(changed)),
            "marginal_spearman_error": _finite_mean(marginal_errors),
            "conditional_spearman_error": _finite_mean(conditional_errors),
        })
    return pd.DataFrame(records), pd.DataFrame(diagnostics)


def _seeded_clone(estimator, seed):
    model = clone(estimator)
    states = {name: seed for name in model.get_params(deep=True) if name.endswith("random_state")}
    return model.set_params(**states)


def group_loco_importance(
    estimator, X_train: pd.DataFrame, y_train, X: pd.DataFrame, y, *,
    groups: dict[str, Sequence[str]], fitted_model=None, seed: int = 0,
) -> pd.DataFrame:
    """Refit the same learner after removing each declared group of original inputs.

    Hyperparameters stay fixed and preprocessing is refit on training rows only.
    If fitted_model is supplied, use the same seed as its original fit.
    """
    if list(X_train.columns) != list(X.columns):
        raise ValueError("Training and evaluation columns must match.")
    baseline_model = fitted_model
    if baseline_model is None:
        baseline_model = _seeded_clone(estimator, seed).fit(X_train, y_train)
    _, baseline = _baseline(baseline_model, X, y)
    records = []
    for name, columns in groups.items():
        columns = _features(X, columns)
        if len(columns) == X.shape[1]:
            raise ValueError("LOCO must leave at least one input; use an explicit dummy baseline otherwise.")
        reduced = _seeded_clone(estimator, seed).fit(X_train.drop(columns=columns), y_train)
        _, reduced_mae = _baseline(reduced, X.drop(columns=columns), y)
        records.append({
            "feature": name, "removed_features": ";".join(columns),
            "importance": reduced_mae - baseline, "baseline_mae": baseline, "reduced_mae": reduced_mae,
        })
    return pd.DataFrame(records)


def loco_importance(
    estimator, X_train: pd.DataFrame, y_train, X: pd.DataFrame, y, *,
    features: Sequence[str] | None = None, fitted_model=None, seed: int = 0,
) -> pd.DataFrame:
    """Compute single-feature LOCO with paired seeds and a fixed training procedure."""
    return group_loco_importance(
        estimator, X_train, y_train, X, y,
        groups={feature: [feature] for feature in _features(X, features)},
        fitted_model=fitted_model, seed=seed,
    )
