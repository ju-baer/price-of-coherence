"""Coherent sets, projections and the visible / hidden error split.

A *bundle* is a vector of probabilities for logically related events over K
mutually exclusive outcomes. Coherent bundles are {M @ pi : pi in the simplex},
where M[e, k] = 1 if outcome k belongs to event e.

The theorems use the affine hull {M @ pi : sum(pi) = 1}: its projection is affine,
so squared error splits exactly (Pythagoras):

    |f - p*|^2  =  |proj(f) - p*|^2  +  |f - proj(f)|^2
    total E        hidden D              visible V (needs no labels)
"""
from __future__ import annotations

import numpy as np


def all_events(K: int) -> np.ndarray:
    """Membership matrix of all non-empty proper subsets of K outcomes."""
    return np.array([[(s >> k) & 1 for k in range(K)] for s in range(1, 2**K - 1)], dtype=np.float64)


def affine_projector(M: np.ndarray):
    """Return (P, c) such that proj(f) = f @ P + c, row-wise (P symmetric)."""
    K = M.shape[1]
    u = np.full(K, 1.0 / K)
    Z = np.linalg.svd(np.ones((1, K)))[2][1:].T  # basis of sum-zero directions
    U, s, _ = np.linalg.svd(M @ Z, full_matrices=False)
    Q = U[:, s > 1e-10]
    P = Q @ Q.T
    base = M @ u
    return P, base - P @ base


def split_error(f: np.ndarray, p_true: np.ndarray, P: np.ndarray, c: np.ndarray):
    """Per-bundle (E, D, V), each averaged over the events of the bundle."""
    proj = f @ P + c
    E = ((f - p_true) ** 2).mean(-1)
    D = ((proj - p_true) ** 2).mean(-1)
    V = ((f - proj) ** 2).mean(-1)
    return E, D, V


def simplex_project(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of v onto the probability simplex."""
    u = -np.sort(-v, axis=-1)
    css = np.cumsum(u, axis=-1) - 1.0
    idx = np.arange(1, v.shape[-1] + 1)
    rho = (u - css / idx > 0).sum(-1)
    theta = np.take_along_axis(css, rho[..., None] - 1, -1) / rho[..., None]
    return np.maximum(v - theta, 0.0)


def polytope_project(f: np.ndarray, M: np.ndarray, iters: int = 500) -> np.ndarray:
    """Nearest coherent bundle, min_{pi in simplex} |M pi - f|^2, by FISTA."""
    f = np.atleast_2d(f)
    step = 1.0 / np.linalg.norm(M, 2) ** 2
    x = np.full((f.shape[0], M.shape[1]), 1.0 / M.shape[1])
    y, t = x.copy(), 1.0
    for _ in range(iters):
        x_new = simplex_project(y - step * (y @ M.T - f) @ M)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = x_new + (t - 1) / t_new * (x_new - x)
        x, t = x_new, t_new
    return x @ M.T
