# Pre-registration

Fill in the date and commit this file **before** running `--stage main`. `analyze.py`
computes the verdicts from the rules below; do not edit them after seeing results.

Date: _12/26/2026___________   Commit: _ju-baer___________

## Prior exposure (disclosed)

Before this file was written, a 1,500-step, width-32, m=4000 CPU pilot was run
(`results_cpu_pilot/`). It informed the design (pair tokens, learning rate). Pilot seeds are
not reused as evidence: the Modal grid uses 4,000 steps, other widths or label counts, and
its own report.

The completed pilot already points against **H3** (λ=0: V was larger with shared labels than
with independent ones, though smaller as a share of raw error). It also showed D *falling*
with λ under shared labels, which H1 does not cover (soft labels only). H3 is left as first
written.

## Setup

Metrics on 4,000 fresh test contexts with exact posteriors. 5 seeds per arm; arms with
the same seed share data. Paired differences, two-sided 95% t interval.

| Id | Prediction | Arms | PASS if |
|---|---|---|---|
| H1a | A small penalty does not reduce hidden error | soft: D(1) − D(0) | interval not entirely below 0 |
| H1b | A large penalty does not reduce hidden error | soft: D(10) − D(0) | interval not entirely below 0 |
| H1c | Training through projection is at least as good as plain | soft: D(0) − D(−1) | interval not entirely below 0 |
| H2 | Sanity: the penalty buys coherence | soft: V(0) − V(10) | interval above 0 |
| H3 | Incoherence depends on how labels were made | λ=0: V(independent) − V(shared) | interval above 0 |

Each is tested at widths 32 and 128. H1a–c are "no effect in this direction" claims: "PASS" means
*not refuted*, and with 5 seeds the power to detect a small effect is limited. Always report the
interval. A large-λ loss of accuracy may be optimisation (Theorem 2c) rather than Theorem 1; this
design does not separate the two without a learning-rate sweep.

## Exploratory (no verdicts)

Coupling κ against the size of the penalty's effect; D and V against width; effect of the
number of labelled contexts; V/E and D against λ under shared and independent labels; all LLM results.

## What would kill the story

- Any H1 clearly FAILS: the global-optimum assumption of Theorem 1 is what matters in practice,
  and the paper becomes about that implicit bias.
- H3 FAILS: the label-noise argument (Theorem 3, linear) does not transfer to transformers.
