"""Load and cache Wine Quality red and Abalone regression data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

DATA_HOME = Path("data")
DATASET_URLS = {
    "wine_red": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "abalone": "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data",
}
DATASET_SOURCES = {
    "wine_red": "https://archive.ics.uci.edu/dataset/186/wine+quality",
    "abalone": "https://archive.ics.uci.edu/dataset/1/abalone",
}
ABALONE_COLUMNS = (
    "sex", "length", "diameter", "height", "whole_weight", "shucked_weight",
    "viscera_weight", "shell_weight", "rings",
)


@dataclass(frozen=True)
class Dataset:
    """Raw input columns, target, and optional groups that must not cross a split.

    Categorical inputs stay as single columns here. Encoding and scaling are fitted
    inside each model, so dropping or perturbing ``sex`` operates on the original
    feature rather than on individual dummy columns.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def _cached_file(data_home: str | Path, filename: str, url: str) -> Path:
    """Download once, replacing the cache file only after the download completes."""
    path = Path(data_home) / filename
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        contents = response.read()
    if not contents:
        raise ValueError(f"Empty dataset download: {url}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(contents)
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def _duplicate_groups(X: pd.DataFrame) -> pd.Series | None:
    """Keep identical input rows together, including rows with different targets."""
    if not X.duplicated(keep=False).any():
        return None
    return X.groupby(list(X.columns), sort=False, dropna=False, observed=True).ngroup().rename("duplicate_group")


def load_wine_red(data_home: str | Path = DATA_HOME) -> Dataset:
    """Predict red-wine quality from eleven original physicochemical measurements.

    The source file has 1,599 rows. Repeated input measurements are retained, but
    assigned a shared group so they cannot leak across development/test splits.
    """
    path = _cached_file(data_home, "winequality-red.csv", DATASET_URLS["wine_red"])
    data = pd.read_csv(path, sep=";")
    data.columns = data.columns.str.strip().str.replace(" ", "_", regex=False)
    expected = {
        "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
        "free_sulfur_dioxide", "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol", "quality",
    }
    if set(data.columns) != expected:
        raise ValueError(f"Unexpected Wine Quality columns in {path}")
    data = data.apply(pd.to_numeric, errors="raise")
    if data.empty or data.isna().any().any():
        raise ValueError(f"Wine Quality must contain non-missing observations: {path}")
    y = data.pop("quality").astype(float)
    X = data.astype(float)
    return Dataset("Wine Quality red", X, y, _duplicate_groups(X))


def load_abalone(data_home: str | Path = DATA_HOME) -> Dataset:
    """Predict ``rings`` directly, retaining all original physical measurements.

    The source file has 4,177 rows and eight inputs. The target is ring count;
    the UCI age convention adds 1.5 years. Zero heights and other unusual
    measurements remain in the data for the development audit.
    """
    path = _cached_file(data_home, "abalone.data", DATASET_URLS["abalone"])
    data = pd.read_csv(path, header=None)
    if data.shape[1] != len(ABALONE_COLUMNS):
        raise ValueError(f"Expected nine Abalone columns in {path}")
    data.columns = list(ABALONE_COLUMNS)
    if data.empty or data.isna().any().any() or not data["sex"].isin(["M", "F", "I"]).all():
        raise ValueError(f"Invalid or missing Abalone observations in {path}")
    for column in ABALONE_COLUMNS[1:]:
        data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
    data["sex"] = pd.Categorical(data["sex"], categories=["M", "F", "I"])
    y = data.pop("rings")
    return Dataset("Abalone", data, y, _duplicate_groups(data))
