"""Develop, lock, and evaluate the Wine Quality and Abalone importance study."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from iml_feature_importance.models import make_tree
from iml_feature_importance.study import develop, load_design, write_json
from iml_feature_importance.testing import target_permutation_reference


def run_pimp(data_dir: Path, results_dir: Path):
    design, datasets = load_design(data_dir, results_dir)
    protocol = design["protocol"]
    summaries, nulls = [], []
    for key, dataset in datasets.items():
        split = design["datasets"][key]
        a, b = split["development"], split["test"]
        print(f"PIMP {key}: {protocol['pimp_null_repeats']} null refits", flush=True)
        summary, null = target_permutation_reference(
            make_tree(design["seed"], protocol["pimp_tree_depth"]),
            dataset.X.iloc[a], dataset.y.iloc[a], dataset.X.iloc[b], dataset.y.iloc[b],
            null_repeats=protocol["pimp_null_repeats"],
            importance_repeats=protocol["pimp_importance_repeats"], seed=design["seed"] + 100,
            checkpoint_dir=results_dir / "pimp_checkpoints" / key,
        )
        summaries.append(summary.assign(dataset=key))
        nulls.append(null.assign(dataset=key))
        pd.concat(summaries, ignore_index=True).to_csv(results_dir / "pimp_summary.csv", index=False)
        pd.concat(nulls, ignore_index=True).to_csv(results_dir / "pimp_null.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["develop", "core", "noise", "pimp", "plots", "final"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5, help="Development validation splits.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing outputs for this stage.")
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    sentinel = {
        "develop": args.results_dir / "design.json", "core": args.results_dir / "scores.csv",
        "noise": args.results_dir / "noise_scores.csv", "pimp": args.results_dir / "pimp_summary.csv",
        "final": args.results_dir / "final_evaluation.json",
    }.get(args.stage)
    if sentinel is not None and sentinel.exists() and not args.overwrite:
        parser.error(f"Already exists: {sentinel}. Use a new --results-dir or explicit --overwrite.")
    with threadpool_limits(limits=1):
        if args.stage == "develop":
            develop(args.data_dir, args.results_dir, seed=args.seed, repeats=args.repeats)
            return
        if args.stage == "plots":
            from iml_feature_importance.plotting import plot_results
            plot_results(args.results_dir, args.figures_dir)
            return
        # Record the protocol BEFORE the holdout is scored, including partial runs.
        design, _ = load_design(args.data_dir, args.results_dir)
        lock_path = args.results_dir / "final_evaluation.json"
        if not lock_path.exists():
            write_json(lock_path, {
                "started_utc": datetime.now(timezone.utc).isoformat(), "protocol": design["protocol"],
                "design_sha256": hashlib.sha256((args.results_dir / "design.json").read_bytes()).hexdigest(),
                "design_created_utc": design["created_utc"], "python_executable": sys.executable,
                "note": "Protocol fixed after development exploration, before any final holdout scores.",
            })
        from iml_feature_importance.experiments import run_core, run_noise
        if args.stage in ("core", "final"):
            run_core(args.data_dir, args.results_dir)
        if args.stage in ("noise", "final"):
            run_noise(args.data_dir, args.results_dir)
        if args.stage in ("pimp", "final"):
            run_pimp(args.data_dir, args.results_dir)
        record = json.loads(lock_path.read_text(encoding="utf-8"))
        record.setdefault("completed_stages", {})[args.stage] = datetime.now(timezone.utc).isoformat()
        write_json(lock_path, record)
        if args.stage == "final":
            from iml_feature_importance.plotting import plot_results
            plot_results(args.results_dir, args.figures_dir)
            record = json.loads(lock_path.read_text(encoding="utf-8"))
            record["completed_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(lock_path, record)


if __name__ == "__main__":
    main()
