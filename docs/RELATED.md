# Related work and what is (and is not) new

Based on a targeted search in December 2026, not a systematic review. Several of these are
very recent preprints; re-check before submitting anything. Where an entry was seen only
in search snippets or in another paper's related-work section, it is marked †.

| Work | What it establishes | Relation to this repo |
|---|---|---|
| Predd et al. 2009, *Probabilistic coherence and proper scoring rules*, [arXiv:0710.3183](https://arxiv.org/abs/0710.3183) | Incoherent forecasts are dominated; projection improves the score in every world | We use it. **Not ours.** |
| Mohri, Schneider, Wu, *Coherence Mechanisms for Provable Self-Improvement*, [arXiv:2511.08440](https://arxiv.org/abs/2511.08440) | Bregman projection guarantees; relaxed, finite-sample, approximate and non-realisable cases; LLM paraphrase training | Closest on guarantees. Compares a penalised update with the *base model*. We compare penalised training with *plain supervised training plus projection*. (We read the first part of the paper.) |
| Wang et al., *On Regularization and Inference with Label Constraints*, [arXiv:2307.03886](https://arxiv.org/abs/2307.03886) | Compares a violation penalty, post-training constrained inference and on-training constrained inference. The penalty adds a bias that can raise risk (Prop. 3.2) while reducing complexity; conditions are given under which inference cannot help an already penalised model (Thm. 5.2). | **Closest prior work: the three-way comparison is already theirs.** Their setting is hard label constraints on structured outputs, with inequalities and bounds. Ours is probability bundles under squared loss, with an exact split into hidden and visible error. (Read through an automated summary of the PDF; read it in full before claiming anything.) |
| Kato, *Label-Free Calibration Certificates from Logical Coherence*, [arXiv:2610.21567](https://arxiv.org/abs/2610.21567) | What incoherence can and cannot refute about calibration | Coherent errors are invisible: **known**, and why we need an oracle world. (First part read.) |
| Dragonevskiy, *Understanding as No-Arbitrage*, [arXiv:2609.39341](https://arxiv.org/abs/2609.39341) | Dutch-book training objective; small LoRA experiments | **Apparent counter-evidence:** its trained penalty-style model beat decode-time projection of the *untrained base* model, and edged the control on accuracy. That baseline is not plain supervised training followed by projection, on a Brier metric, which is what Theorem 1 compares. Replicating this under our controls is a priority. |
| *Logically Consistent Accurate Forecasts*, [arXiv:2611.17735](https://arxiv.org/abs/2611.17735) † | A trained supervisor beats plain projection on forecasting | Apparent counter-evidence. It adds labels and a second model, so it changes more than the loss. Worth replicating under our controls. |
| Andrews & Sarkar, *Dutch Books for Language Models*, [arXiv:2609.02797](https://arxiv.org/abs/2609.02797) † | Measures LLM incoherence | Measurement. |
| Paleka et al., *Consistency checks for language model forecasters* † | Consistency violations predict forecast error | Motivation. |
| Yang et al., *Sample efficiency of data augmentation consistency regularization*, [arXiv:2202.12230](https://arxiv.org/abs/2202.12230) † | Exact linear analysis where consistency regularisation beats augmentation | Shows finite-sample gains are real; our Theorem 3 is in that regime. |
| Wakayama & Suzuki, [arXiv:2510.10981](https://arxiv.org/abs/2510.10981) †; *Bayesian Geometry of Transformer Attention*, [arXiv:2512.22471](https://arxiv.org/abs/2512.22471) † | Transformers approximate Bayes posteriors on synthetic tasks | Why an oracle world is a credible testbed. |

## Claimed contribution (modest and falsifiable)

1. A monotonicity statement over the whole range `λ ∈ [−1, ∞)`, for any model class, with
   the consequence that no positive weight is optimal for either way of deploying.
2. The commutator condition for when the penalty cannot affect deployed error *during*
   training.
3. The "visible label noise" prediction: the finite-data value of coherence depends on how
   related questions were labelled.
   (The CPU pilot already cuts against the transformer version of this; see the README.)
4. A test bed where all three can be measured exactly on transformers, plus an LLM check.

Comparing a penalty with correction after or during training is **not** new (Wang et al.), and
the monotonicity argument in (1) is the standard one for penalised objectives. What may be
new is its form for the hidden/visible split, plus (2) and (3). We did not find these stated. The mathematics is simple enough that it may
exist in the constrained-estimation literature; treat novelty as unconfirmed.
