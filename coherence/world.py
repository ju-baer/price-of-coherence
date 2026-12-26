"""An oracle world: the exact Bayes posterior is known for every context.

K hidden hypotheses, each a Markov chain over S symbols. A context is a sequence
from one chain; the true probability of an event E is the posterior mass of E.
"""
from __future__ import annotations

import numpy as np


class World:
    def __init__(self, K=8, S=6, min_len=6, max_len=24, alpha=3.0, seed=1234):
        rng = np.random.default_rng(seed)
        self.K, self.S, self.min_len, self.max_len = K, S, min_len, max_len
        self.T = rng.dirichlet(np.full(S, alpha), size=(K, S))  # [k, from, to]
        self.pad = S

    def sample(self, n: int, rng: np.random.Generator):
        """Return (tokens [n, max_len], lengths [n], exact posterior [n, K])."""
        h = rng.integers(self.K, size=n)
        L = rng.integers(self.min_len, self.max_len + 1, size=n)
        x = np.zeros((n, self.max_len), dtype=np.int64)
        x[:, 0] = rng.integers(self.S, size=n)
        loglik = np.zeros((n, self.K))
        cdf = self.T.cumsum(-1)
        for t in range(1, self.max_len):
            u = rng.random(n)
            x[:, t] = np.minimum((u[:, None] > cdf[h, x[:, t - 1]]).sum(1), self.S - 1)
            loglik += np.where((t < L)[:, None], np.log(self.T[:, x[:, t - 1], x[:, t]]).T, 0.0)
        x[np.arange(self.max_len)[None, :] >= L[:, None]] = self.pad
        post = np.exp(loglik - loglik.max(1, keepdims=True))
        return x, L, post / post.sum(1, keepdims=True)


def labels(mode: str, post: np.ndarray, M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training targets [n, n_events].

    soft        exact posterior probability (population limit, no noise)
    shared      one outcome per context answers every event (noise is coherent)
    independent each (context, event) gets its own draw (noise is mostly visible)
    """
    p = np.clip(post @ M.T, 0.0, 1.0)
    if mode == "soft":
        return p.astype(np.float32)
    if mode == "shared":
        k = np.minimum((rng.random(len(post))[:, None] > post.cumsum(1)).sum(1), post.shape[1] - 1)
        return M.T[k].astype(np.float32)
    if mode == "independent":
        return (rng.random(p.shape) < p).astype(np.float32)
    raise ValueError(f"unknown label mode {mode!r}")
