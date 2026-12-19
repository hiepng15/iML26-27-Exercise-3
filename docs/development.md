# Development exploration

Development data were used to check data quality, compare model settings, and
run a small importance pilot. Final test outcomes were excluded from these steps.
Split indices and selected settings are stored in `results/design.json`.

## Data checks

| Dataset | Development rows | Reserved test rows | Inputs | Missing development cells |
|---|---:|---:|---:|---:|
| Wine Quality red | 1,205 | 394 | 11 | 0 |
| Abalone | 3,132 | 1,045 | 8 | 0 |

Wine has 186 repeated input rows within development. Identical inputs share a
group in the outer split and every validation split, even if their targets differ.
The group split gives approximately 25% of rows to the holdout, not exactly 25%.

Abalone development includes two zero-height records and a maximum height of
1.13, compared with a median of 0.145. These records were retained. Sex was
treated as one categorical input, and the target was the observed number of
rings without conversion to age.

## Model selection

Mean R2 across five shared development validation splits:

| Dataset | Family | Setting | Train R2 | Validation R2 |
|---|---|---|---:|---:|
| Wine red | Tree | depth 1 | 0.216 | 0.166 |
| Wine red | Tree | depth 3 | 0.392 | **0.255** |
| Wine red | Tree | depth 6 | 0.608 | 0.208 |
| Wine red | Tree | unrestricted | 1.000 | -0.218 |
| Wine red | MLP | alpha=1000 | 0.000 | -0.015 |
| Wine red | MLP | alpha=10 | 0.523 | **0.354** |
| Wine red | MLP | alpha=1 | 0.964 | -0.459 |
| Wine red | MLP | alpha=0.01 | 0.999 | -0.958 |
| Abalone | Tree | depth 1 | 0.272 | 0.273 |
| Abalone | Tree | depth 3 | 0.429 | 0.391 |
| Abalone | Tree | depth 6 | 0.615 | **0.471** |
| Abalone | Tree | unrestricted | 1.000 | 0.111 |
| Abalone | MLP | alpha=1000 | 0.000 | -0.002 |
| Abalone | MLP | alpha=10 | 0.597 | **0.594** |
| Abalone | MLP | alpha=1 | 0.709 | 0.504 |
| Abalone | MLP | alpha=0.01 | 0.823 | 0.283 |

Depth 3 gave the highest mean validation R2 for the Wine tree, depth 6 for the
Abalone tree, and alpha=10 for both MLPs. The unrestricted trees fitted the
training data exactly but performed worse on validation, making them useful
for the overfitting control. The MLPs used two 64-neuron tanh layers, L-BFGS,
a 600-iteration limit, and training-only scaling of inputs and target. One of
five selected Wine MLP fits and two of five selected Abalone MLP fits reported
a convergence warning.

## Relationships and the small validation pilot

Wine development Spearman correlations include free/total sulfur dioxide
(0.789), fixed acidity/pH (-0.722), and fixed acidity/citric acid (0.660).
Abalone length/diameter is 0.983 and whole/shucked weight is 0.978.
These relationships motivate examining individual measurements alongside the
sulfur/acidity and size/weight groups. The groups were specified before final
test evaluation.

![Development-only numerical correlations](figures/development_correlations.png)

The pilot used the selected tree on the first development validation split,
with ten perturbations. Abalone length PFI was 0.098 rings and subgroup CFI
was 0.004 rings; shell-weight PFI was 1.992 and subgroup CFI was 0.392.
These are exploratory validation estimates. A value near zero does not establish
an exact population zero. Wine's shallow tree ignored several inputs, showing
that low importance can reflect restricted model capacity as well as the data.

The partition diagnostics had no singleton evaluation leaves. They measure
changes in numerical pairwise correlations; they do not establish preservation
of the entire joint distribution. Subgroup CFI is therefore reported as an
approximation, with depths 2 and 4 used as sensitivity checks around depth 3.

## Final evaluation settings

The final evaluation used the following settings:

- Native PFI and approximate CFI: 50 perturbations; LOCO: fixed selected settings.
- Predeclared single/group removals for sulfur/acidity and size/weight measurements.
- Three independent noise inputs, retained real targets, selected and unrestricted trees.
- PIMP global target-null reference: fixed depth-6 tree, 999 null refits, ten
  feature permutations per statistic, plus-one p-values and Bonferroni adjustment.

The CLI records a checksum of the complete design before scoring the test set.
Subsequent evaluation stages require the same splits, model selections, and
protocol.
