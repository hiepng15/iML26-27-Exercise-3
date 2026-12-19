"""Run the exact-redundancy CFI control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from iml_feature_importance.redundancy import run_cfi_control


def plot_control(output_dir: Path, figure_path: Path) -> None:
    """Show exact singleton zeros alongside perturbations that change predictions."""
    values = pd.read_csv(output_dir / "importance.csv")
    usage = pd.read_csv(output_dir / "usage.csv")
    selected = usage[["dataset", "seed", "used_member"]].drop_duplicates()
    values = values.merge(selected, on=["dataset", "seed"], validate="many_to_one")
    chosen = values[(values.feature == values.used_member) | (values.method == "Group CFI (exact)")]
    methods = ["PFI", "CFI (exact)", "Group CFI (exact)"]
    labels = ["Used member: PFI", "Used member: exact CFI", "Pair: joint permutation"]
    dataset_labels = {"wine_red": "Wine Quality (red) · alcohol + copy", "abalone": "Abalone · shell weight + copy"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, dataset in zip(axes, dataset_labels, strict=True):
        # Average permutations within a fitted model, then average the five fits.
        per_fit = chosen[chosen.dataset == dataset].groupby(["seed", "method"]).importance.mean()
        means = per_fit.groupby("method").mean().reindex(methods)
        ax.barh(np.arange(3), means, color=["#20658f", "#b55319", "#777777"], height=.55)
        ax.scatter([0], [1], color="#b55319", zorder=3)
        ax.set_yticks(np.arange(3), labels, fontsize=9)
        ax.axvline(0, color=".6", lw=.8, zorder=0)
        for index, value in enumerate(means):
            ax.annotate(f"{value:.3f}" if value != 0 else "exactly 0", (value, index),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_xlim(right=max(means) * 1.28)
        ax.set_title(dataset_labels[dataset], fontsize=11)
        unit = "quality points" if dataset == "wine_red" else "rings"
        ax.set_xlabel(f"Increase in test MAE ({unit})")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Known redundancy · exact singleton CFI despite tree usage", fontsize=14)
    fig.text(.5, -.025,
             "Real measurements and targets; one exact copy; five decision-tree fits.\n"
             "Copy equality makes singleton resampling deterministic; joint-permutation values remain empirical estimates.",
             ha="center", va="top", fontsize=8, color=".3")
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Existing locked primary results.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/cfi_control"))
    parser.add_argument("--figure", type=Path, default=Path("docs/figures/cfi_exact_control.png"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output_dir.resolve() == args.results_dir.resolve():
        parser.error("The CFI control needs a separate output directory.")
    marker = args.output_dir / "protocol.json"
    if marker.exists():
        if not args.overwrite:
            parser.error(f"Already exists: {marker}. Use a new --output-dir or explicit --overwrite.")
        protocol = json.loads(marker.read_text(encoding="utf-8"))
        if not protocol.get("supplementary_posthoc"):
            parser.error("Refusing to overwrite an output directory without a CFI-control marker.")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Refusing to write into a nonempty directory without a CFI-control marker.")
    with threadpool_limits(limits=1):
        run_cfi_control(args.data_dir, args.results_dir, args.output_dir)
        plot_control(args.output_dir, args.figure)


if __name__ == "__main__":
    main()
