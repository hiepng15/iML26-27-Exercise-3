# Does low feature importance mean unused or unnecessary?

I compared permutation feature importance (PFI), approximate conditional feature
importance (CFI), and leave-one-covariate-out (LOCO) to examine model usage,
shared information, and whether other measurements can replace an input.

## Setup

I used [Wine Quality red](https://archive.ics.uci.edu/dataset/186/wine+quality)
(1,599 observations, 11 inputs, target: quality score) and
[Abalone](https://archive.ics.uci.edu/dataset/1/abalone)
(4,177 observations, 8 inputs, target: rings). Sex remained one categorical input.

I compared tree depths 1, 3, 6, and unrestricted with MLPs having two 64-neuron
tanh layers and L2 penalties 1000, 10, 1, and 0.01. The MLP used training-only
input/target scaling and L-BFGS with a 600-iteration limit. Each family's setting
was selected by mean validation R² over five shared development splits.
Identical Wine input rows stayed together. The reserved test sets contained
394 Wine and 1,045 Abalone observations.

| Dataset | Selected model | Test R² | Test MAE |
|---|---|---:|---:|
| Wine red | Tree, depth 3 | 0.168 | 0.578 quality points |
| Wine red | MLP, alpha=10 | 0.274 | 0.546 quality points |
| Abalone | Tree, depth 6 | 0.461 | 1.642 rings |
| Abalone | MLP, alpha=10 | 0.594 | 1.441 rings |

Importance is the increase in MAE. PFI and subgroup CFI use 50 perturbations of
a fixed model; LOCO removes an input and refits with the selected settings.

| Method | Interpretation tested | Experiment |
|---|---|---|
| PFI | Does low importance mean unused, or high importance mean indispensable? | Noise inputs and related measurements |
| CFI | Can a used input have exactly zero conditional importance? | Real measurement with an exact copy |
| LOCO | Does low importance describe usage in the original model? | Individual and grouped feature removal |
| PIMP | Does a positive score survive statistical testing? | Target permutation and multiple-test correction |

## Wine Quality red

![Wine Quality feature importance for decision tree and MLP](docs/figures/wine_red_importance.png)

For the MLP, alcohol had PFI **0.106**, subgroup CFI **0.061**, and LOCO **0.005**
quality points. The fitted model relied on alcohol, but a refit largely recovered
performance without it. Removing either sulfur measurement changed MAE by
-0.004 or -0.011; removing both increased it by 0.014.

## Abalone

![Abalone feature importance for decision tree and MLP](docs/figures/abalone_importance.png)

Length and diameter had development Spearman correlation 0.983. For the MLP,
importance values in rings were:

| Feature | PFI | Subgroup CFI | LOCO |
|---|---:|---:|---:|
| Length | 0.138 | 0.005 | 0.002 |
| Whole weight | 3.412 | 0.584 | 0.019 |

Marginal permutation was much more disruptive than subgroup permutation or
training without the input. Whole-weight CFI changed from 1.051 to 0.584 to
0.342 at partition depths 2, 3, and 4, showing sensitivity to the approximation.

Removing all four weight measurements increased MAE by **0.251** for the MLP
and **0.131** for the tree. Removing length and diameter together changed it
by only 0.004 and 0.001: other measurements could still substitute for size.

![Group removal with fixed learner settings](docs/figures/group_loco.png)

## Exact-redundancy CFI control

Each control tree received only a real measurement (Wine alcohol or Abalone
shell weight) and its exact copy, with the original targets and recorded splits.
Across five fit seeds, both inputs were used in splits, yet each had **CFI exactly
zero**: conditioning on the other copy determines its value, so resampling
changes neither predictions nor loss. Jointly permuting the pair increased MAE
by **0.138 quality points** on Wine and **1.245 rings** on Abalone.

![Exact conditional zeros with structural tree usage](docs/figures/cfi_exact_control.png)

This demonstrates structural model use despite zero CFI under complete redundancy.
Changing one copy alone violates the input constraint; it is not a feasible
independent intervention on the measurement.

## Independent-noise control

I added three independent normal inputs while retaining the real targets.
The unrestricted Wine tree used `noise_3` in **22 split nodes**. Its train PFI
was 0.081, but test PFI was **-0.00076**, despite a mean prediction change of
0.078 quality points. On Abalone, noise train PFI ranged from 0.393 to 0.490
rings, compared with -0.012 to 0.036 on test. Near-zero test importance therefore
coexisted with model usage.

![Noise usage and train versus test PFI](docs/figures/noise_train_test.png)

## Testing importance

PIMP used a separate depth-6 tree with **999 target-permutation refits** per
dataset, plus-one p-values, and Bonferroni correction. At adjusted p below 0.05,
the comparison retained alcohol, sulphates, and volatile acidity on Wine, and
shell weight on Abalone. Wine total sulfur dioxide had PFI 0.039 and raw
p=0.019, but adjusted p=0.209.

![PIMP global target-null reference](docs/figures/pimp_reference.png)

## Limits

- Native subgroup CFI approximates conditional sampling; pairwise correlation
  checks do not establish preservation of the full joint distribution.
- LOCO uses one paired refit per removal. Some reduced MLP fits reported
  convergence warnings, so small differences need caution.
- PFI/CFI error bars show permutation SD for a fixed model and evaluation sample,
  not population confidence intervals. Small positive or negative estimates do
  not establish exact effects.
- The duplicate control uses a constructed feature. It was designed using the
  completed main analysis and shares its evaluation rows, so it is exploratory.
- PIMP uses a global target-null reference, not a general conditional-independence
  test. Significance does not establish indispensability; non-rejection does not
  establish irrelevance.

## Reproduce

```powershell
uv sync --extra dev
uv run python scripts/run_experiment.py --stage develop
uv run python scripts/run_experiment.py --stage final
uv run python scripts/run_cfi_control.py
uv run --extra dev pytest -q
```

Data are cached in `data/`; scores and diagnostics are in `results/`. Existing
outputs are protected against replacement. The project has **31 passing offline
tests**. Further details and rerun options: [development](docs/development.md),
[methods](docs/methods.md), and [exact-CFI control](docs/cfi_control.md).

## AI statement

Vibe coding with my own ideas beats just prompting. 
