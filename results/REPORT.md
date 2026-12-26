# Results report

## Pre-registered hypotheses

| test | verdict | mean difference [95% CI] | seeds |
|---|---|---|---|
| H1a w=32: D(1) - D(0) >= 0 [soft] | **PASS** | +1.36e-04 [+9.06e-05, +1.81e-04] | 5 |
| H1b w=32: D(10) - D(0) >= 0 [soft] | **PASS** | +1.13e-03 [+1.02e-03, +1.23e-03] | 5 |
| H1c w=32: D(0) - D(-1) >= 0 [soft] | **PASS** | +8.13e-05 [+6.20e-05, +1.01e-04] | 5 |
| H2 w=32: V(0) - V(10) > 0 [soft] (sanity: the penalty buys coherence) | **PASS** | +2.48e-04 [+2.01e-04, +2.94e-04] | 5 |
| H3 w=32: V(independent) - V(shared) > 0 at lam=0 (label noise is visible) | **FAIL** | -3.96e-04 [-5.13e-04, -2.79e-04] | 5 |
| H1a w=128: D(1) - D(0) >= 0 [soft] | **PASS** | +1.15e-05 [-8.21e-06, +3.12e-05] | 5 |
| H1b w=128: D(10) - D(0) >= 0 [soft] | **PASS** | +1.54e-04 [+6.26e-05, +2.45e-04] | 5 |
| H1c w=128: D(0) - D(-1) >= 0 [soft] | **PASS** | +3.51e-05 [+1.21e-05, +5.82e-05] | 5 |
| H2 w=128: V(0) - V(10) > 0 [soft] (sanity: the penalty buys coherence) | **PASS** | +1.66e-04 [+6.10e-05, +2.71e-04] | 5 |
| H3 w=128: V(independent) - V(shared) > 0 at lam=0 (label noise is visible) | **FAIL** | -3.20e-04 [-3.82e-04, -2.58e-04] | 5 |

## All arms (mean over seeds)

| mode | width | m | lambda | n | E (raw) | D (projected) | V (incoherence) |
|---|---|---|---|---|---|---|---|
| independent | 32 | 16000 | -1 | 5 | 1.03e-02 | 4.37e-04 | 9.89e-03 |
| independent | 32 | 16000 | 0 | 5 | 1.08e-03 | 5.51e-04 | 5.29e-04 |
| independent | 32 | 16000 | 1 | 5 | 1.09e-03 | 6.97e-04 | 3.93e-04 |
| independent | 32 | 16000 | 10 | 5 | 1.92e-03 | 1.71e-03 | 2.15e-04 |
| independent | 128 | 1000 | 0 | 5 | 5.57e-02 | 2.37e-02 | 3.20e-02 |
| independent | 128 | 1000 | 10 | 5 | 1.67e-02 | 1.63e-02 | 4.12e-04 |
| independent | 128 | 4000 | 0 | 5 | 7.19e-03 | 5.06e-03 | 2.12e-03 |
| independent | 128 | 4000 | 10 | 5 | 7.10e-03 | 7.01e-03 | 9.24e-05 |
| independent | 128 | 16000 | -1 | 5 | 1.33e-02 | 3.01e-04 | 1.30e-02 |
| independent | 128 | 16000 | 0 | 5 | 8.98e-04 | 4.97e-04 | 4.01e-04 |
| independent | 128 | 16000 | 1 | 5 | 6.46e-04 | 4.72e-04 | 1.74e-04 |
| independent | 128 | 16000 | 10 | 5 | 5.05e-03 | 4.99e-03 | 6.77e-05 |
| shared | 32 | 16000 | -1 | 5 | 2.90e-02 | 1.91e-02 | 9.87e-03 |
| shared | 32 | 16000 | 0 | 5 | 1.91e-02 | 1.82e-02 | 9.26e-04 |
| shared | 32 | 16000 | 1 | 5 | 1.89e-02 | 1.82e-02 | 6.28e-04 |
| shared | 32 | 16000 | 10 | 5 | 1.57e-02 | 1.54e-02 | 2.74e-04 |
| shared | 128 | 1000 | 0 | 5 | 1.12e-01 | 1.05e-01 | 7.03e-03 |
| shared | 128 | 1000 | 10 | 5 | 1.17e-01 | 1.14e-01 | 3.43e-03 |
| shared | 128 | 4000 | 0 | 5 | 7.43e-02 | 7.12e-02 | 3.17e-03 |
| shared | 128 | 4000 | 10 | 5 | 6.44e-02 | 6.39e-02 | 4.95e-04 |
| shared | 128 | 16000 | -1 | 5 | 3.49e-02 | 2.18e-02 | 1.31e-02 |
| shared | 128 | 16000 | 0 | 5 | 2.35e-02 | 2.28e-02 | 7.21e-04 |
| shared | 128 | 16000 | 1 | 5 | 2.29e-02 | 2.25e-02 | 4.25e-04 |
| shared | 128 | 16000 | 10 | 5 | 1.94e-02 | 1.93e-02 | 1.43e-04 |
| soft | 16 | 16000 | 0 | 5 | 1.46e-03 | 7.88e-04 | 6.73e-04 |
| soft | 32 | 16000 | -1 | 5 | 1.38e-02 | 2.37e-04 | 1.35e-02 |
| soft | 32 | 16000 | 0 | 5 | 7.82e-04 | 3.18e-04 | 4.64e-04 |
| soft | 32 | 16000 | 1 | 5 | 8.22e-04 | 4.54e-04 | 3.69e-04 |
| soft | 32 | 16000 | 10 | 5 | 1.66e-03 | 1.44e-03 | 2.17e-04 |
| soft | 64 | 16000 | 0 | 5 | 4.35e-04 | 1.51e-04 | 2.84e-04 |
| soft | 128 | 16000 | -1 | 5 | 1.53e-02 | 5.44e-05 | 1.52e-02 |
| soft | 128 | 16000 | 0 | 5 | 2.96e-04 | 8.96e-05 | 2.06e-04 |
| soft | 128 | 16000 | 1 | 5 | 1.94e-04 | 1.01e-04 | 9.26e-05 |
| soft | 128 | 16000 | 10 | 5 | 2.83e-04 | 2.43e-04 | 3.98e-05 |
| soft | 256 | 16000 | 0 | 5 | 7.51e-05 | 2.96e-05 | 4.55e-05 |

## LLM track (unseen colours and wording)

| model | arm | seed | E | D | V | D base |
|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | audit | - | 4.91e-02 | 1.66e-02 | 3.24e-02 | 1.66e-02 |
| Qwen/Qwen2.5-1.5B-Instruct | audit | - | 1.96e-01 | 9.78e-03 | 1.86e-01 | 9.78e-03 |
| HuggingFaceTB/SmolLM2-360M-Instruct | audit | - | 9.25e-02 | 1.76e-02 | 7.49e-02 | 1.76e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=-1 | 0 | 1.77e-02 | 2.50e-03 | 1.52e-02 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=-1 | 1 | 2.56e-02 | 3.04e-03 | 2.25e-02 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=-1 | 2 | 1.88e-02 | 2.67e-03 | 1.61e-02 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=0 | 0 | 1.11e-02 | 2.73e-03 | 8.39e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=0 | 1 | 1.37e-02 | 3.08e-03 | 1.06e-02 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=0 | 2 | 1.06e-02 | 2.22e-03 | 8.38e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=10 | 0 | 1.56e-02 | 9.82e-03 | 5.79e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=10 | 1 | 1.70e-02 | 1.08e-02 | 6.15e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=10 | 2 | 1.70e-02 | 1.03e-02 | 6.73e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=1 | 0 | 1.22e-02 | 3.29e-03 | 8.89e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=1 | 1 | 1.17e-02 | 3.01e-03 | 8.74e-03 | 1.66e-02 |
| Qwen/Qwen2.5-0.5B-Instruct | lam=1 | 2 | 1.06e-02 | 2.36e-03 | 8.26e-03 | 1.66e-02 |
