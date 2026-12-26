# Theory

The statements below are elementary. None of the proof techniques is new. The point is
what they imply for a common practice: adding a consistency penalty to a training loss.

## Setup

Contexts `x ~ D`. For each context a *bundle* of `n` related events is queried. The truth
`p*(x)` satisfies linear identities, so it lies in an affine set `A`. Let `Π` be the
Euclidean projection onto `A`, `P` its linear part (an orthogonal projector) and
`N = I − P`. For a predictor `f`:

    E(f) = E‖f − p*‖²        total error
    D(f) = E‖Πf − p*‖²       hidden (coherent) error: survives projection
    V(f) = E‖f − Πf‖²        visible incoherence: computable without labels

Because `p* ∈ A`, Pythagoras gives `E = D + V`. That projection therefore never hurts,
for any coherent truth, is classical (Predd et al., 2009).

## Theorem 1 (the penalty cannot help in the population)

Let `F` be **any** model class (non-convex is fine) and let `f_λ` be a global minimiser
over `F` of `J_λ = E(f) + λV(f) = D(f) + (1+λ)V(f)`, `λ ≥ −1`, assumed to exist. For
`−1 ≤ λ₁ < λ₂`:

1. `V(f_λ₂) ≤ V(f_λ₁)`  (more penalty, more coherent)
2. `D(f_λ₂) ≥ D(f_λ₁)`  (more penalty, **no better** after projection)
3. `E(f_0) ≤ E(f_λ)` for every `λ`.

**Proof.** Put `μ = 1+λ ≥ 0`, `Dᵢ = D(f_λᵢ)`, `Vᵢ = V(f_λᵢ)`. Optimality gives
`D₁ + μ₁V₁ ≤ D₂ + μ₁V₂` and `D₂ + μ₂V₂ ≤ D₁ + μ₂V₁`. Adding,
`(μ₂ − μ₁)(V₂ − V₁) ≤ 0`, which is (1). The first inequality then gives
`D₂ − D₁ ≥ μ₁(V₁ − V₂) ≥ 0`, which is (2). (3) holds because `J_0 = E`. ∎

**Consequences.**
- If you will project at test time, the best penalty weight is **λ = −1**: train through
  the projection (`D` alone). No positive weight can do better.
- If you will not project, the best weight is `λ = 0`.
- So, for squared loss, exact identities and population training, **no λ > 0 is strictly better
  than the choice above for either deployment**. A penalty that helps in practice must be doing so through
  something this theorem assumes away: finite data (Theorem 3), optimisation (Theorem 2),
  a different loss, or approximate identities.
- `Πf_0` versus raw `f_λ`: `E(Πf_0) = D(f_0) ≤ D(f_λ) ≤ E(f_λ)`. Projecting the plain
  model beats the penalised model.

## Theorem 2 (training dynamics: what the penalty can change)

Take a model linear in its parameters, `f = f₀ + Φθ`, with kernel `K = ΦΦᵀ`, and `A`
linear for simplicity. Gradient flow on `J_λ/2` gives, for `e = f − p*`,

    ė = −K (I + λN) e .

**(a) Decoupling.** If `KP = PK` then `Pe(t) = exp(−tK) Pe(0)` for **every** `λ`, while
`Ne(t) = exp(−(1+λ)tK) Ne(0)`. The penalty speeds up the part that projection removes
anyway and leaves the deployed error unchanged at every time, not just at convergence.

*Proof.* `K` commutes with `P` and `N`; multiply the equation by `P`, then by `N`. ∎

**(b) Coupling.** In general
`d(Pe)/dt = −PKP (Pe) − (1+λ) PKN (Ne)`.
The weight `λ` reaches the deployed error only through `PKN`. Its sign is not fixed.
`κ = ‖PKN‖/‖K‖` is what `coherence.train.coupling` measures (per context, on the
empirical tangent kernel).

**(c) Step-size price.** Under (a) with gradient descent, `λ ≥ 0`, the iteration is stable
iff `η < 2 / max(λmax(KP), (1+λ) λmax(KN))`. When the second term dominates, a large
penalty forces a smaller step, which slows the coherent error by up to a factor `1+λ`.

**When does `K` commute?** When the identities are invariances under a finite group `G`
(paraphrase orbits, for example), `P` is the group average, and any kernel with
`K(gq, gq') = K(q, q')` commutes with it. This is a sufficient condition only. For
additivity identities, permutation equivariance alone does not imply it.

## Theorem 3 (finite labels: where coherence can pay)

Labels per query are `ȳ = p* + ε`, `Cov ε = Σ/k`, and `f̂ = Mȳ` is any linear smoother
(one bundle, `A` linear). Then

    R_raw  = ‖(M−I)p*‖²   + tr(MΣMᵀ)/k
    R_proj = ‖P(M−I)p*‖²  + tr(PMΣMᵀP)/k
    R_raw − R_proj = ‖N(M−I)p*‖² + tr(NMΣMᵀN)/k

*Proof.* Bias–variance, then Pythagoras on each term. ∎

**Visible noise.** If `M` commutes with `P` and label noise is itself coherent (`NΣ = 0`),
the variance part of the gap is zero: enforcing identities removes no noise. This happens
when one sampled outcome answers all related questions. If each question is labelled
independently, the noise has a large visible part and constraints remove it.

**Constrained fit versus projection.** Let `S` be the column space, `Π_S` the least-squares
hat matrix, and `C` the projector onto `S ∩ ker N` (the `λ → ∞` fit). For `Σ = σ²I`,

    R(C) < R(projected) ⇔ σ²/k > (b_C − b_P) / (tr(PΠ_S P) − dim(S∩ker N))

when the denominator is positive, with `b_C = ‖Cp* − p*‖²`, `b_P = ‖PΠ_S p* − p*‖²`.
`b_C ≥ b_P` by Theorem 1. So hard constraints win above a noise threshold and lose below
it. This is restricted least squares; the reading through Theorem 1 is what we use.

## What is assumed, and what would break it

| Assumption | If it fails |
|---|---|
| Squared (Brier) loss | Bregman projections still satisfy Pythagoras as an inequality or equality, but the additive split in Theorem 1 must be re-derived for log loss. Open. |
| Affine identities | For polytopes `E ≥ D + V`; post-hoc projection still helps (Predd), monotonicity is not proved here. |
| Identities are true | With approximate identities (imperfect paraphrases) projection can hurt (Mohri et al., Thm. 6.1). |
| Global minimisers | Adam on a transformer is not one. That is what Track B tests. |
| Linear model (Thm 2, 3) | Transformers leave the lazy regime. Tested, not proved. |

## Open problems worth pushing

1. Theorem 1 for log loss, where the split is in KL and projection is an I-projection.
2. A finite-sample version of Theorem 1 for nonlinear classes (localised Rademacher
   complexity of `P F` versus `F`).
3. Feature-learning: does training with `λ = −1` change `κ` over time?
4. Inequality constraints (entailment, monotonicity), where the coherent set has faces.
5. Unknown identities: learn `N` from data and bound the cost of learning it wrong.
