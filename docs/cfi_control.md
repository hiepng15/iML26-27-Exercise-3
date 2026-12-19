# Exact-redundancy CFI control

This control examines whether a model can use a feature whose conditional
importance is exactly zero. A real measurement and an exact copy provide a
known conditional distribution. The control was designed using results from
the main comparison and shares its evaluation rows, so it is an exploratory
mechanism check rather than an independent confirmation study.

## Construction and model

The inputs are the measured `alcohol` value for Wine or `shell_weight` for
Abalone, together with an exact copy of that measurement. The original targets
and recorded development/test rows are retained. Each control model receives
only this pair, so the data contain one real measurement and one constructed
feature.

The decision-tree pipeline uses the depths selected on development data: 3 for
Wine and 6 for Abalone. Each fit uses development rows only, with fit seeds
0 through 4. The control uses fixed source measurements and model settings.
The full protocol is recorded before fitting, and every fit's result is retained.

## Why singleton CFI is exactly zero

Let the measurement be Z and construct C = Z. For either member of the pair,
conditioning on the other member determines its value:

$$
P(Z\mid C)=\delta_C,\qquad P(C\mid Z)=\delta_Z.
$$

Exact conditional resampling therefore produces the original row. For any
fitted prediction function and any loss, its conditional importance is

$$
\mathbb E[L(f(\widetilde Z,C),Y)-L(f(Z,C),Y)]=0.
$$

The implementation constructs each draw by copying the counterpart's value,
then recomputes predictions and losses. The unchanged inputs make the loss
difference zero. This equality follows from the construction and holds for
any loss; it does not depend on a significance threshold.

## Establishing use and checking the pair

Record split counts for both columns. The member used for a compact summary is
chosen by the larger training-tree split count, with ties resolved in favor of
the original column. This selection uses no test outcomes. Retain both members
in the raw output, including any unused member.

Ordinary marginal permutation and its prediction changes provide additional
evidence of functional dependence on an individual coordinate. Changing only
one member breaks the copy constraint, so this is not a feasible on-support
causal intervention. Tree usage is a structural property of the fitted function.

Jointly permute both columns with the same row order as a positive control.
Each resulting input remains a valid observed pair (Z,C), with C=Z. Because
these are the model's only inputs, there are no other covariates to condition on:
this is an exact group-resampling scheme. The resulting numeric group score is
still a finite-sample permutation estimate, not an exact population effect.

## What the control establishes

An unused feature has CFI zero, and nonzero CFI implies model reliance. The
converse does not generally hold: a tree can structurally use an input while
its exact CFI is zero. In this control, that zero reflects complete redundancy
relative to the other available input.

The exact zero in this control is distinct from native length's estimated CFI
of 0.005. The control establishes no exact conditional-independence result for
the unmodified length/diameter or weight measurements. Their subgroup estimates
retain the approximation diagnostics and depth-sensitivity analysis.

## Reproduce and inspect

After generating `results/design.json` with the development stage, run from
the project directory:

```powershell
uv run python scripts/run_cfi_control.py
```

Outputs are saved in `results/cfi_control/`. The `protocol.json` records the
exploratory status, shared evaluation data, and a checksum linking the control
to the main design. The figure is `docs/figures/cfi_exact_control.png`. Existing
outputs are protected against accidental replacement; use a new `--output-dir`
and `--figure` for another run. The five seeds illustrate fit stability; their
range is not a confidence interval. The singleton-zero identity follows from
the conditional law independently of these repeated fits.
