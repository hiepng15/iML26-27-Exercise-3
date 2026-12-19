"""Decision-tree and MLP models for feature-importance comparisons."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

TREE_DEPTHS = (1, 3, 6, None)
MLP_PENALTIES = (1000.0, 10.0, 1.0, 0.01)


def preprocessing() -> ColumnTransformer:
    """Select columns at fit time, including after a raw feature is removed.

    The dynamic selectors allow LOCO to remove a categorical or numeric column
    and allow the noise experiment to add numeric inputs without rebuilding the
    preprocessing configuration. All estimated quantities use training data only.
    """
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), make_column_selector(dtype_include=np.number)),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                make_column_selector(dtype_exclude=np.number),
            ),
        ],
        verbose_feature_names_out=False,
    )


def make_tree(seed: int = 0, max_depth: int | None = 6) -> Pipeline:
    """Return an unfitted tree with training-only imputation and category encoding."""
    return Pipeline([
        ("preprocess", preprocessing()),
        ("tree", DecisionTreeRegressor(max_depth=max_depth, random_state=seed)),
    ])


def make_mlp(seed: int = 0, alpha: float = 1.0) -> TransformedTargetRegressor:
    """Return an MLP with training-only input and target scaling.

    Convergence warnings remain enabled so optimizer limits can be recorded
    alongside the fitted model's scores.
    """
    return TransformedTargetRegressor(
        regressor=Pipeline([
            ("preprocess", preprocessing()),
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 64), activation="tanh", solver="lbfgs",
                    alpha=alpha, max_iter=600, random_state=seed,
                ),
            ),
        ]),
        transformer=StandardScaler(),
    )


def tree_candidates(seed: int = 0) -> dict[str, BaseEstimator]:
    """Four depths, with the remaining settings held fixed."""
    return {
        str(depth) if depth is not None else "unrestricted": make_tree(seed, depth)
        for depth in TREE_DEPTHS
    }


def mlp_candidates(seed: int = 0) -> dict[str, BaseEstimator]:
    """A fixed two-layer architecture with four L2 penalties."""
    return {f"alpha={alpha:g}": make_mlp(seed, alpha) for alpha in MLP_PENALTIES}
