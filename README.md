# The Price of Coherence

**Should you train a model to be consistent, or train it to be right and correct its
consistency afterwards?**

Language models give probabilities that contradict each other: `P(A) + P(not A) ≠ 1`. The
common fix is a consistency penalty in the training loss. This repository asks what that
penalty can and cannot buy, proves it where it can be proved, and measures it where the
true probabilities are known exactly.

## The idea in one line

For a bundle of logically related questions, squared error splits exactly:

```
total error  =  hidden error D          +  visible incoherence V
                coherent but wrong         measurable without labels,
                (needs truth to see)       removable by projection, for free
```

A penalty on `V` pushes on the part you could have removed for free.

## Results in theory

| | Statement | Assumes |
|---|---|---|
| **1. Population** | Hidden error is non-decreasing in the penalty weight over all of `λ ∈ [−1, ∞)`, for **any model class**. No `λ > 0` beats both plain training (raw deployment) and training through the projection (projected deployment). | squared loss, true affine identities, global optima |
| **2. Dynamics** | If the tangent kernel commutes with the coherence projector, the penalty never changes deployed error at any training time. Otherwise it acts only through the coupling `‖PKN‖`. A large penalty also forces a smaller step size. | linear model |
| **3. Finite labels** | Exact risks for raw, projected and constrained fits. What coherence removes depends on whether label noise is itself coherent. | linear smoother |

Proofs, limits and open problems: [`docs/THEORY.md`](docs/THEORY.md). The mathematics is
elementary and comparing these training options is not new in itself (Wang et al.,
arXiv:2307.03886). What is claimed, and the closest prior work (including apparent
counter-evidence), is in [`docs/RELATED.md`](docs/RELATED.md).

![theory](docs/theory.png)

## Early evidence (CPU pilot, not a result)

Width 32, 4,000 contexts, 1,500 steps, mean of 3 seeds. It shaped the design, so it is not
evidence for the hypotheses. All numbers are test squared error on **D**, the hidden error
left after projection (lower is better).

| Training labels | λ = −1 (through projection) | λ = 0 | λ = 1 | λ = 10 |
|---|---|---|---|---|
| soft (exact probabilities) | 6.4e-4 | 9.8e-4 | 1.4e-3 | 8.5e-3 |
| independent 0/1 draw per question | 1.6e-3 | 2.2e-3 | 2.8e-3 | 1.0e-2 |
| shared 0/1 draw per context | 4.8e-2 | 4.7e-2 | 4.4e-2 | **2.7e-2** |

- **Soft labels:** the order Theorem 1 predicts, in all 3 seeds. The large loss at λ = 10 may
  be an optimisation effect (Theorem 2) and one seed is an outlier.
- **Shared labels:** the order **reverses** and a large penalty helps. Theorem 1 is about the
  population optimum and does not cover a finite sample with coherent label noise. Why the
  penalty helps here is unexplained, and is probably the most interesting thing to chase.
- **H3 is in trouble:** it predicts more visible error V with independent than with shared
  labels. The pilot shows the opposite (λ = 0: 9.8e-4 against 3.1e-3). V as a *share* of raw
  error does follow the theory (31% against 6%), but that is a reading made after seeing the
  numbers, so H3 stays as written.

Raw files: `results_cpu_pilot/oracle/`.

## Three experiment tracks

| Track | What | Ground truth | Cost |
|---|---|---|---|
| A `coherence/linear.py` | Checks Theorems 1–3 numerically | exact | free, seconds |
| B `coherence/train.py` | Small transformers infer which of 8 Markov chains produced a sequence; 254 related events per context | exact Bayes posterior | T4 |
| C `coherence/llm.py` | Qwen / SmolLM on marble-box probability questions; audit, then LoRA with each λ | exact counting | L4 |

## Run it

### 1. Install and check (free, about 5 minutes)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python -m coherence.linear --out results/linear       # Track A
python -m coherence.train --width 32 --steps 1500 --m 4000   # one arm on your CPU
```

### 2. Connect Modal

```bash
modal setup
```

In the Modal dashboard, also set a **workspace spending limit**. The cap in `modal_app.py`
is an estimate from function run time, not your bill.

### 3. Run in this order

```bash
modal run modal_app.py --stage pilot        # 4 runs: check timing and cost first
python -m coherence.analyze results
# now fill in the date in docs/PREREGISTRATION.md and commit
modal run modal_app.py --stage main         # 120 runs, hypotheses H1-H3
modal run modal_app.py --stage llm-audit    # 3 models, inference only
modal run modal_app.py --stage llm-train    # 12 LoRA runs
modal run modal_app.py --stage labels       # optional, 40 runs
modal run modal_app.py --stage scaling      # optional, 15 runs
python -m coherence.analyze results         # writes results/REPORT.md and figures
```

`--budget 40` (default, in USD) stops new runs before the estimate could exceed it.
Finished runs are skipped on re-run.

### Budget

**These are estimates; nothing here has been run on a Modal GPU.** The pilot stage exists
to replace them with measurements.

| Stage | GPU | Runs | Rough estimate |
|---|---|---|---|
| pilot | T4 | 4 | under $0.50 |
| main | T4 | 120 | $3 – 8 |
| llm-audit + llm-train | L4 | 15 | $2 – 6 |
| labels + scaling | T4 | 55 | $2 – 4 |
| **Total** | | | **about $8 – 19** of your $50 – 60 |

Prices used: T4 $0.59/h, L4 $0.80/h, times 1.35 for CPU, memory and start-up. Check
[modal.com/pricing](https://modal.com/pricing). If money is left over, spend it on seeds
first, then a learning-rate sweep at λ=10 (to separate Theorem 1 from Theorem 2c).

## Reading the output

`results/REPORT.md` gives PASS / FAIL / INCONCLUSIVE for each pre-registered hypothesis,
with 95% intervals over paired seeds. A PASS on H1 means *not refuted*, not proven. A FAIL
is publishable too: it would mean the implicit bias of training beats the optimum-level
argument.

## Layout

```
coherence/   core (projections) · linear (A) · world, model, train (B) · llm (C) · grid · analyze
modal_app.py GPU runner with spending cap and resume
docs/        THEORY · RELATED · PREREGISTRATION
tests/       projections, posterior, label noise, theorems, training and LLM smoke tests
```

## What this is not

- Not a claim that consistency training is useless. It can help with no labels (Mohri et
  al. 2025), with few labels (Theorem 3), with other losses, or with imperfect projection
  at serving time. Theorem 1 says where the help *cannot* come from.
- Not tested on real-world knowledge. Tracks B and C are synthetic by design, because
  hidden error is invisible without exact truth.
- Track C has only been smoke-tested with a tiny random model, never with the real
  checkpoints.

## Making it a paper

1. Run the grid and report every verdict.
2. Prove or refute Theorem 1 under log loss (open problem 1). This is the biggest theory upgrade.
3. Add the learning-rate sweep, so optimisation and population effects are separated.
4. Read Wang et al. (arXiv:2307.03886) in full and state exactly what the hidden/visible
   split adds to their analysis. The paper stands or falls on this.

MIT licence. Author: Jubaer.
