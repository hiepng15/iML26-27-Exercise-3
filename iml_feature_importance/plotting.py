"""Matplotlib figures for model fit and feature-importance comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from pandas.errors import EmptyDataError

BLUE = "#20658f"
ORANGE = "#b55319"
GRAY = "#777777"
FAMILY_LABELS = {"Tree": "Decision tree", "MLP": "Neural network (MLP)"}
DATASET_LABELS = {"wine_red": "Wine Quality (red)", "abalone": "Abalone"}


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def _label(name: str) -> str:
    return str(name).replace("_", " ")


def _unit(dataset: str) -> str:
    return "quality points" if "wine" in dataset.lower() else "rings"


def _save(fig: plt.Figure, path: Path, caption: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if caption:
        fig.text(.5, -.015, caption, ha="center", va="top", fontsize=8, color=".3")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _bars(ax: plt.Axes, table: pd.DataFrame, order: list[str], color: str, *, error: bool) -> None:
    stats = table.groupby("feature")["importance"].agg(["mean", "std"]).reindex(order)
    kwargs = {"xerr": stats["std"].fillna(0).to_numpy(), "capsize": 2} if error else {}
    ax.barh(np.arange(len(order)), stats["mean"], color=color, height=.65, **kwargs)
    ax.set_yticks(np.arange(len(order)), [_label(name) for name in order], fontsize=8)
    ax.axvline(0, color=".6", lw=.8)
    ax.grid(axis="x", color=".92", lw=.6)
    ax.set_axisbelow(True)


def _plot_importance(importance: pd.DataFrame, scores: pd.DataFrame, output: Path) -> None:
    for dataset, frame in importance.groupby("dataset", sort=False):
        native = frame.loc[frame["method"] == "PFI"]
        order = native.groupby("feature")["importance"].mean().sort_values().index.tolist()
        if not order:
            continue
        families = [family for family in ("Tree", "MLP") if family in frame["family"].unique()]
        fig, axes = plt.subplots(len(families), 3, figsize=(11, 3.8 * len(families)),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
        for row, family in enumerate(families):
            family_frame = frame.loc[frame["family"] == family]
            selected = scores.loc[(scores["dataset"] == dataset) & (scores["family"] == family)] if not scores.empty else scores
            details = ""
            if not selected.empty:
                score = selected.iloc[0]
                details = f" · test R² {score['test_r2']:.3f}"
            for col, (method, color) in enumerate(zip(("PFI", "CFI", "LOCO"), (BLUE, ORANGE, GRAY), strict=True)):
                ax = axes[row, col]
                _bars(ax, family_frame.loc[family_frame["method"] == method], order, color, error=method != "LOCO")
                heading = "CFI (subgroup approximation)" if method == "CFI" else method
                ax.set_title(f"{FAMILY_LABELS[family]}{details}\n{heading}", fontsize=9.5)
                if row == len(families) - 1:
                    ax.set_xlabel(f"Increase in test MAE ({_unit(dataset)})", fontsize=9)
        fig.suptitle(f"{DATASET_LABELS.get(dataset, dataset)} · feature importance", fontsize=14)
        _save(fig, output / f"{_slug(dataset)}_importance.png",
              "PFI/CFI error bars: SD across perturbations on one fixed test set; not confidence intervals.\n"
              "LOCO: one paired refit per feature with fixed hyperparameters. Negative estimates are retained.")


def _plot_group_loco(table: pd.DataFrame, output: Path) -> None:
    if table.empty:
        return
    datasets = table["dataset"].unique()
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.3), squeeze=False, layout="constrained")
    for ax, dataset in zip(axes.flat, datasets, strict=True):
        frame = table.loc[table["dataset"] == dataset]
        order = frame.groupby("feature")["importance"].mean().sort_values().index.tolist()
        for offset, family, color in zip((-.18, .18), ("Tree", "MLP"), (BLUE, ORANGE), strict=True):
            values = frame.loc[frame["family"] == family].groupby("feature")["importance"].mean().reindex(order)
            ax.barh(np.arange(len(order)) + offset, values, height=.32, color=color, label=FAMILY_LABELS[family])
        ax.set_yticks(np.arange(len(order)), [_label(name) for name in order], fontsize=8)
        ax.axvline(0, color=".6", lw=.8)
        ax.set(title=DATASET_LABELS.get(dataset, dataset), xlabel=f"Increase in test MAE ({_unit(dataset)})")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Removing groups of related measurements", fontsize=14)
    _save(fig, output / "group_loco.png", "LOCO uses the same fixed learner settings before and after removal.")


def _plot_noise(table: pd.DataFrame, usage: pd.DataFrame, output: Path) -> None:
    if table.empty:
        return
    table = table.loc[table["model"].str.lower().eq("unrestricted") & table["feature"].str.startswith("noise")]
    if table.empty:
        return
    datasets = table["dataset"].unique()
    fig, axes = plt.subplots(2, len(datasets), figsize=(6 * len(datasets), 6.2), squeeze=False, layout="constrained")
    for col, dataset in enumerate(datasets):
        frame = table.loc[table["dataset"] == dataset]
        order = sorted(frame["feature"].unique())
        top, bottom = axes[:, col]
        for offset, partition, color in zip((-.18, .18), ("Train", "Test"), (BLUE, ORANGE), strict=True):
            stats = frame.loc[frame["partition"] == partition].groupby("feature")["importance"].agg(["mean", "std"]).reindex(order)
            top.barh(np.arange(len(order)) + offset, stats["mean"], xerr=stats["std"].fillna(0),
                     height=.32, color=color, label=partition, capsize=2)
        sensitivity = frame.loc[frame["partition"] == "Test"].groupby("feature")["mean_prediction_change"].mean().reindex(order)
        bottom.barh(np.arange(len(order)), sensitivity, color=GRAY, height=.6)
        labels = [_label(name) for name in order]
        if not usage.empty:
            counts = usage.loc[(usage["dataset"] == dataset) & usage["model"].str.lower().eq("unrestricted")]
            counts = counts.set_index("feature")["split_count"]
            labels = [f"{_label(name)} ({int(counts.get(name, 0))} splits)" for name in order]
        for ax in (top, bottom):
            ax.set_yticks(np.arange(len(order)), labels, fontsize=8)
            ax.axvline(0, color=".6", lw=.8)
        top.set(title=DATASET_LABELS.get(dataset, dataset), xlabel=f"Increase in MAE ({_unit(dataset)})")
        bottom.set_xlabel(f"Mean |prediction change| on test ({_unit(dataset)})")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Independent noise · unrestricted decision tree", fontsize=14)
    _save(fig, output / "noise_train_test.png",
          "Noise columns are constructed controls added to real data. Error bars: permutation SD, not confidence intervals.\n"
          "Split counts and prediction changes measure model usage; MAE changes measure predictive benefit.")


def _plot_pimp(summary: pd.DataFrame, null: pd.DataFrame, output: Path) -> None:
    if summary.empty or null.empty:
        return
    datasets = summary["dataset"].unique()
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 3.6), squeeze=False, layout="constrained")
    for ax, dataset in zip(axes.flat, datasets, strict=True):
        row = summary.loc[summary["dataset"] == dataset].sort_values("observed_importance", ascending=False).iloc[0]
        values = null.loc[(null["dataset"] == dataset) & (null["feature"] == row["feature"]), "importance"].dropna()
        ax.hist(values, bins=min(30, max(5, len(values) // 20)), color=BLUE, alpha=.85, label="Target-permutation reference")
        ax.axvline(row["observed_importance"], color=ORANGE, lw=2, label="Observed PFI")
        ax.set_title(f"{DATASET_LABELS.get(dataset, dataset)} · {_label(row['feature'])}\n"
                     f"Bonferroni-adjusted p = {row['bonferroni_p']:.3g}", fontsize=10)
        ax.set(xlabel=f"PFI ({_unit(dataset)})", ylabel="Null repetitions")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("PIMP · comparison with the global target-permutation reference", fontsize=13)
    _save(fig, output / "pimp_reference.png",
          "Strongest observed feature per dataset shown for illustration; CSVs contain every tested feature.\n"
          "Non-rejection does not establish irrelevance; target permutation removes all feature-target relationships.")


def plot_development(results_dir: Path, figures_dir: Path) -> None:
    """Plot development-only numerical correlations without reading test labels."""
    table = _read(Path(results_dir) / "development" / "correlations.csv")
    if table.empty:
        return
    datasets = table["dataset"].unique()
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 6), squeeze=False, layout="constrained")
    for ax, dataset in zip(axes.flat, datasets, strict=True):
        frame = table.loc[table["dataset"] == dataset]
        features = list(dict.fromkeys(frame["feature_a"].tolist() + frame["feature_b"].tolist()))
        matrix = pd.DataFrame(np.nan, index=features, columns=features)
        for row in frame.itertuples():
            matrix.loc[row.feature_a, row.feature_b] = row.spearman
            matrix.loc[row.feature_b, row.feature_a] = row.spearman
        for feature in features:
            matrix.loc[feature, feature] = 1
        image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        labels = [_label(feature) for feature in features]
        ax.set_xticks(np.arange(len(features)), labels, rotation=65, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(features)), labels, fontsize=8)
        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=12)
    fig.colorbar(image, ax=list(axes.flat), shrink=.65, label="Spearman correlation")
    fig.suptitle("Development set · relationships between numerical measurements", fontsize=14)
    _save(fig, Path(figures_dir) / "development_correlations.png", "Computed from development rows only; categorical sex is omitted.")


def plot_results(results_dir: Path, figures_dir: Path) -> None:
    """Render available CSV outputs, including partial development-only runs."""
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False}):
        importance = _read(results_dir / "importance.csv")
        if not importance.empty:
            _plot_importance(importance, _read(results_dir / "scores.csv"), figures_dir)
        _plot_group_loco(_read(results_dir / "group_loco.csv"), figures_dir)
        _plot_noise(_read(results_dir / "noise_importance.csv"), _read(results_dir / "noise_usage.csv"), figures_dir)
        _plot_pimp(_read(results_dir / "pimp_summary.csv"), _read(results_dir / "pimp_null.csv"), figures_dir)
        plot_development(results_dir, figures_dir)
