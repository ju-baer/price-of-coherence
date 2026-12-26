# Results report

## Pre-registered hypotheses

| test | verdict | mean difference [95% CI] | seeds |
|---|---|---|---|
| H1a w=32: D(1) - D(0) >= 0 [soft] | **NOT RUN** |  | 0 |
| H1b w=32: D(10) - D(0) >= 0 [soft] | **NOT RUN** |  | 0 |
| H1c w=32: D(0) - D(-1) >= 0 [soft] | **NOT RUN** |  | 0 |
| H2 w=32: V(0) - V(10) > 0 [soft] (sanity: the penalty buys coherence) | **NOT RUN** |  | 0 |
| H3 w=32: V(independent) - V(shared) > 0 at lam=0 (label noise is visible) | **NOT RUN** |  | 0 |
| H1a w=128: D(1) - D(0) >= 0 [soft] | **NOT RUN** |  | 0 |
| H1b w=128: D(10) - D(0) >= 0 [soft] | **NOT RUN** |  | 0 |
| H1c w=128: D(0) - D(-1) >= 0 [soft] | **NOT RUN** |  | 0 |
| H2 w=128: V(0) - V(10) > 0 [soft] (sanity: the penalty buys coherence) | **NOT RUN** |  | 0 |
| H3 w=128: V(independent) - V(shared) > 0 at lam=0 (label noise is visible) | **NOT RUN** |  | 0 |

## All arms (mean over seeds)

| mode | width | m | lambda | n | E (raw) | D (projected) | V (incoherence) |
|---|---|---|---|---|---|---|---|
| independent | 32 | 4000 | -1 | 3 | 1.96e-02 | 1.63e-03 | 1.80e-02 |
| independent | 32 | 4000 | 0 | 3 | 3.22e-03 | 2.24e-03 | 9.84e-04 |
| independent | 32 | 4000 | 1 | 3 | 3.56e-03 | 2.75e-03 | 8.07e-04 |
| independent | 32 | 4000 | 10 | 3 | 1.09e-02 | 1.03e-02 | 5.99e-04 |
| shared | 32 | 4000 | -1 | 3 | 5.90e-02 | 4.75e-02 | 1.15e-02 |
| shared | 32 | 4000 | 0 | 3 | 4.98e-02 | 4.67e-02 | 3.09e-03 |
| shared | 32 | 4000 | 1 | 3 | 4.65e-02 | 4.43e-02 | 2.22e-03 |
| shared | 32 | 4000 | 10 | 3 | 2.84e-02 | 2.74e-02 | 9.93e-04 |
| soft | 32 | 4000 | -1 | 3 | 1.91e-02 | 6.39e-04 | 1.84e-02 |
| soft | 32 | 4000 | 0 | 3 | 1.72e-03 | 9.83e-04 | 7.36e-04 |
| soft | 32 | 4000 | 1 | 3 | 2.07e-03 | 1.42e-03 | 6.50e-04 |
| soft | 32 | 4000 | 10 | 3 | 9.01e-03 | 8.45e-03 | 5.62e-04 |
