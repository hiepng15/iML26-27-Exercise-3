# Experimental protocol

The question is whether low loss-based feature importance means that a fitted model
does not use a feature, or that its learner can achieve similar performance without it.
PFI, approximate subgroup CFI, and LOCO address different parts of this question.
This document describes the procedure. Results are reported in the [README](../README.md).

## Running the study

From the project directory:

```powershell
uv sync --extra dev
uv run python scripts/run_experiment.py --stage develop
uv run python scripts/run_experiment.py --stage final
uv run python scripts/run_cfi_control.py
uv run --extra dev pytest -q
```

Development writes `results/design.json`, including split indices, selected settings,
feature groups, budgets, data fingerprints, and software versions. Final evaluation
records a design checksum before scoring the holdout. The design cannot be changed
after that evaluation starts. Existing stage outputs require an explicit `--overwrite`;
use another results directory for a different design. `core`, `noise`, `pimp`, and
`plots` are also available as separate stages. Plotting does not refit models.

## Data and development-only selection

- [Wine Quality red](https://archive.ics.uci.edu/dataset/186/wine+quality):
  eleven physicochemical inputs and the original quality-score target.
- [Abalone](https://archive.ics.uci.edu/dataset/1/abalone): eight original inputs and
  target `rings`. Rings are not converted to age; zero-height observations are retained.

Raw downloads are cached. Identical input rows share a group even when their targets
differ. The outer split reserves 25% of groups where groups are needed, otherwise 25%
of rows. Consequently, the Wine holdout need not contain exactly 25% of its rows.
The remaining development data supplies five shared 75/25 training/validation splits.
All model families use the same rows, with default seed 0 and validation seed 1.

The tree depths are `1`, `3`, `6`, and unrestricted. The MLP has two 64-neuron `tanh`
layers, L-BFGS with a 600-iteration limit, and L2 penalties `1000`, `10`, `1`, and `0.01`.
The setting with the highest mean validation R² is selected within each model family.
Underfitting and overfitting are assessed from training and validation performance.
Selected models are refitted on all development rows.
Imputation and category encoding are fitted inside each training pipeline; the MLP
also scales inputs and target. Convergence flags and iteration counts remain in the
outputs, and LOCO warnings are recorded. Reaching the budget is not evidence of convergence.

Development audits summarize features, target, missingness, duplicate inputs, unusual
heights, numerical Spearman correlations, and a small tree PFI/CFI pilot. They do not
score test outcomes. Native feature groups are declared in `study.FEATURE_GROUPS`.

## Common importance scale and perturbations

All importance values are signed increases in MAE, in quality points or rings.
Negative estimates are retained. R² describes predictive fit; it is not the importance loss.
Categorical `sex` stays one raw input: perturbing or removing it changes the complete
original feature, rather than individual one-hot columns.

PFI keeps the fitted model fixed, permutes each evaluation feature across rows, and
subtracts unperturbed MAE. The main comparison uses 50 permutations per feature.
Its standard deviation measures permutation variation conditional on this model and
test set. It is not a confidence interval for population importance.

## Approximate subgroup CFI

A separate tree predicts each input from all other inputs using reference training
features only, without target `y`. Its leaves define evaluation subgroups; the feature
is permuted within those leaves. Numeric inputs use a regression tree and categorical
inputs a classification tree. The main depth is 3 with minimum training leaf size 50.
Sensitivity runs use depths 2 and 4 with ten permutations each; the primary run uses 50.

This is a coarse approximation to conditional sampling, not exact sampling from
`P(X_j | X_-j)`. Outputs include evaluation leaf sizes, singleton fractions, changed-value
fractions, and numerical correlation changes relative to ordinary permutation.
Better preservation of these correlations does not prove preservation of the full joint
distribution. Categorical dependencies are not covered by the numerical diagnostics.

The [exact-redundancy control](cfi_control.md) uses a real measurement and an
exact copy as its only two inputs. The singleton conditional law is known,
which allows an exact-zero result to be examined separately from the subgroup
approximation. The control was designed using results from the main comparison
and shares its evaluation rows. It is an exploratory mechanism check rather
than an independent confirmation study. Its script and outputs are separate.

## LOCO and independent-noise controls

LOCO refits the same fixed, validated learner after removing one original feature.
Group LOCO removes the declared sulfur/acidity or size/weight groups together.
Full and reduced fits use paired seeds, the same training rows, and training-only
preprocessing. Hyperparameters are not retuned after removal. Each score is one paired
refit difference; it does not estimate variability across initialization or samples.

The noise experiment adds three independent standard-normal columns to the real inputs,
retains the original target and recorded splits, and fits the selected-depth and
unrestricted trees. It reports train/test PFI, split-node usage, and mean absolute
prediction changes. Model usage and predictive benefit are distinct measurements.
Near-zero empirical test PFI alone does not establish exact zero population importance.

## PIMP target-permutation reference

PIMP uses a separate, predeclared depth-6 tree with 999 null refits. Its statistic is
mean PFI over ten feature permutations. The observed and null fits use the identical
evaluation-feature perturbation schedule. Each null repetition independently permutes
training and evaluation targets within their respective partitions; labels never move
between partitions. Raw upper-tail p-values are `(1 + count(null >= observed)) / 1000`.
Bonferroni-adjusted values cover all original inputs within each dataset; none are zero.

This is a global target-null reference, not a generally calibrated test of one feature's
marginal or conditional independence while other signals remain. Non-rejection does
not establish irrelevance, and significance does not establish indispensability.

Cached `data/` and generated `results/` files are ignored by version control. Selected
README figures under `docs/figures/`, source code, and this protocol are retained.
