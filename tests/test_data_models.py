"""Offline checks for raw feature handling and training-only preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from iml_feature_importance.data import load_abalone, load_wine_red
from iml_feature_importance.models import make_mlp, make_tree


def test_cached_wine_groups_identical_inputs_even_with_different_targets(tmp_path):
    columns = [
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
        "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol", "quality",
    ]
    rows = [[7, .5, .2, 2, .08, 12, 35, .99, 3.2, .5, 10, 5],
            [7, .5, .2, 2, .08, 12, 35, .99, 3.2, .5, 10, 6],
            [8, .4, .3, 3, .07, 15, 40, .98, 3.3, .6, 11, 7]]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "winequality-red.csv", sep=";", index=False)
    dataset = load_wine_red(tmp_path)
    assert dataset.X.shape == (3, 11)
    assert "fixed_acidity" in dataset.feature_names
    assert dataset.y.tolist() == [5, 6, 7]
    assert dataset.groups is not None
    assert dataset.groups.iloc[0] == dataset.groups.iloc[1]
    assert dataset.groups.iloc[0] != dataset.groups.iloc[2]


def test_abalone_preserves_raw_category_zero_height_and_rings(tmp_path):
    (tmp_path / "abalone.data").write_text(
        "M,.45,.36,0,.5,.2,.1,.15,15\nF,.5,.4,.14,.7,.3,.15,.2,9\nI,.3,.2,.08,.2,.08,.04,.06,7\n"
    )
    dataset = load_abalone(tmp_path)
    assert dataset.X.shape == (3, 8)
    assert list(dataset.X["sex"].cat.categories) == ["M", "F", "I"]
    assert dataset.X["height"].iloc[0] == 0
    assert dataset.y.name == "rings"
    assert dataset.y.tolist() == [15, 9, 7]


@pytest.mark.parametrize("remove", [None, "sex", "length"])
def test_tree_refits_after_dropping_an_original_feature_or_adding_noise(remove):
    X = pd.DataFrame({
        "sex": pd.Categorical(["M", "F", "I"] * 8),
        "length": np.linspace(.1, .7, 24),
        "weight": np.linspace(.2, 2, 24),
    })
    y = pd.Series(2 * X["length"] + X["weight"])
    if remove is not None:
        X = X.drop(columns=remove)
    X["noise"] = np.random.default_rng(1).normal(size=len(X))
    fitted = clone(make_tree(0)).fit(X, y)
    prediction = fitted.predict(X)
    assert prediction.shape == (len(X),)
    assert np.isfinite(prediction).all()
    assert fitted.named_steps["preprocess"].n_features_in_ == X.shape[1]


def test_mlp_preprocessing_and_target_scaling_use_training_data_only():
    X = pd.DataFrame({"value": np.linspace(1, 4, 12), "sex": ["M", "F", "I"] * 4})
    y = pd.Series(np.linspace(100, 120, len(X)))
    with threadpool_limits(limits=1):
        fitted = make_mlp(1, alpha=1).fit(X, y)
        predictions = fitted.predict(pd.DataFrame({"value": [200.0], "sex": ["unknown"]}))
    assert fitted.transformer_.mean_[0] == pytest.approx(y.mean())
    assert fitted.regressor_.named_steps["scale"].mean_[0] == pytest.approx(X["value"].mean())
    assert predictions.shape == (1,)
    assert np.isfinite(predictions).all()
