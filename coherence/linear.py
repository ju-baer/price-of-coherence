"""Track A: exactly solvable linear models. CPU only, no cost.

Checks Theorems 1-3 of docs/THEORY.md numerically and draws their figures.
Run: python -m coherence.linear --out results/linear
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LAMBDAS = [-1 + 1e-6, -0.5, 0.0, 0.3, 1.0, 3.0, 10.0, 100.0]


def instance(rng, n=24, r=10, d=12):
    """Homogeneous identities A p = 0, a truth that satisfies them, a feature matrix."""
    A = rng.normal(size=(r, n))
    N = np.linalg.pinv(A) @ A
    P = np.eye(n) - N
    p = P @ rng.normal(size=n)
    Phi = np.linalg.qr(rng.normal(size=(n, d)))[0]
    return P, N, p, Phi


def fit(Phi, p, P, N, lam):
    W = P + (1 + lam) * N
    return Phi @ np.linalg.solve(Phi.T @ W @ Phi, Phi.T @ W @ p)


def theorem1(trials=500, seed=0):
    """D(lambda) non-decreasing, V non-increasing, E minimal at lambda = 0."""
    rng = np.random.default_rng(seed)
    worst, curves = 0.0, []
    for _ in range(trials):
        P, N, p, Phi = instance(rng)
        D, V = [], []
        for lam in LAMBDAS:
            e = fit(Phi, p, P, N, lam) - p
            D.append(e @ P @ e)
            V.append(e @ N @ e)
        D, V = np.array(D), np.array(V)
        E = D + V
        worst = max(worst, np.max(-np.diff(D)), np.max(np.diff(V)), E[LAMBDAS.index(0.0)] - E.min())
        curves.append((D / E[2], V / E[2]))
    mean = np.mean(curves, axis=0)
    return {"max_violation": float(worst), "lambdas": LAMBDAS, "D": mean[0].tolist(), "V": mean[1].tolist()}


def flow(K, p, P, N, lam, times):
    """Gradient flow e' = -K (P + (1+lam) N) e from e(0) = -p. Returns D(t)."""
    W = P + (1 + lam) * N
    # K W is similar to the symmetric matrix W^1/2 K W^1/2
    Wh = P + np.sqrt(1 + lam) * N
    Wih = P + N / np.sqrt(1 + lam)
    s, U = np.linalg.eigh(Wh @ K @ Wh)
    c = U.T @ (Wh @ (-p))
    E = Wih @ U @ (np.exp(-np.outer(s, times)) * c[:, None])
    assert np.allclose(W, Wh @ Wh)
    return np.sum((P @ E) ** 2, axis=0)


def theorem2(trials=100, seed=1):
    """Penalty leaves D(t) unchanged iff the kernel does not couple the two subspaces."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 20, 60)
    out = {"times": times.tolist()}
    gaps = {"commuting": [], "coupled": []}
    example = {}
    for i in range(trials):
        P, N, p, _ = instance(rng)
        B = rng.normal(size=(len(p), len(p)))
        K = B @ B.T / len(p)
        for name, Kx in (("commuting", P @ K @ P + N @ K @ N), ("coupled", K)):
            d0, d10 = flow(Kx, p, P, N, 0.0, times), flow(Kx, p, P, N, 10.0, times)
            gaps[name].append(float(np.max(np.abs(d10 - d0)) / d0[0]))
            if i == 0:
                example[name] = {"plain": (d0 / d0[0]).tolist(), "penalty": (d10 / d0[0]).tolist()}
    out["max_gap"] = {k: float(np.max(v)) for k, v in gaps.items()}
    out["median_gap"] = {k: float(np.median(v)) for k, v in gaps.items()}
    out["example"] = example
    return out


def theorem3(seed=2, draws=20000):
    """Exact finite-label risks, checked by Monte Carlo, and the crossover in label noise."""
    rng = np.random.default_rng(seed)
    P, N, p, Phi = instance(rng, n=24, r=10, d=18)
    H = Phi @ Phi.T  # hat matrix of least squares
    # constrained LS = projector onto (column space of Phi) intersected with ker N
    _, s, Vt = np.linalg.svd(N @ Phi)
    null = Vt[np.sum(s > 1e-8):].T
    B = Phi @ null
    C = B @ B.T
    bias_proj = np.sum((P @ (H @ p - p)) ** 2)
    bias_con = np.sum((C @ p - p) ** 2)
    var_raw, var_proj, var_con = np.trace(H @ H), np.trace(P @ H @ H @ P), np.trace(C @ C)
    bias_raw = np.sum((H @ p - p) ** 2)
    k_noise = np.logspace(-3, 1, 40)  # sigma^2 / labels-per-query
    threshold = (bias_con - bias_proj) / (var_proj - var_con)
    sig = 0.3
    eps = sig * rng.normal(size=(draws, len(p)))
    Y = p + eps
    mc = {
        "raw": float(np.mean(np.sum((Y @ H - p) ** 2, 1))),
        "projected": float(np.mean(np.sum((Y @ H @ P - p) ** 2, 1))),
        "constrained": float(np.mean(np.sum((Y @ C - p) ** 2, 1))),
    }
    exact = {
        "raw": float(bias_raw + sig**2 * var_raw),
        "projected": float(bias_proj + sig**2 * var_proj),
        "constrained": float(bias_con + sig**2 * var_con),
    }
    return {
        "noise": k_noise.tolist(),
        "raw": (bias_raw + k_noise * var_raw).tolist(),
        "projected": (bias_proj + k_noise * var_proj).tolist(),
        "constrained": (bias_con + k_noise * var_con).tolist(),
        "crossover_noise": float(threshold),
        "monte_carlo": mc,
        "exact": exact,
    }


def figures(res, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    t1 = res["theorem1"]
    x = range(len(t1["lambdas"]))
    ax[0].plot(x, t1["D"], "o-", label="hidden D (survives projection)")
    ax[0].plot(x, t1["V"], "s-", label="visible V (incoherence)")
    ax[0].set_xticks(list(x), [f"{l:.3g}" for l in t1["lambdas"]])
    ax[0].set(xlabel="penalty weight lambda", ylabel="error / plain-training total", title="Theorem 1: population")
    t2 = res["theorem2"]
    for name, style in (("commuting", "-"), ("coupled", "--")):
        ex = t2["example"][name]
        ax[1].plot(t2["times"], ex["plain"], "C0" + style, label=f"{name}, lambda=0")
        ax[1].plot(t2["times"], ex["penalty"], "C1" + style, label=f"{name}, lambda=10")
    ax[1].set(xlabel="training time", ylabel="hidden D(t) / D(0)", title="Theorem 2: dynamics", yscale="log")
    t3 = res["theorem3"]
    for name in ("raw", "projected", "constrained"):
        ax[2].plot(t3["noise"], t3[name], label=name)
    ax[2].axvline(t3["crossover_noise"], color="k", ls=":", label="predicted crossover")
    ax[2].set(xlabel="label noise sigma^2 / k", ylabel="risk", title="Theorem 3: finite labels", xscale="log", yscale="log")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "theory.png", dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/linear")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"theorem1": theorem1(), "theorem2": theorem2(), "theorem3": theorem3()}
    (out / "linear.json").write_text(json.dumps(res))
    figures(res, out)
    print("Theorem 1 max violation     :", res["theorem1"]["max_violation"])
    print("Theorem 2 max gap in D(t)   :", res["theorem2"]["max_gap"])
    t3 = res["theorem3"]
    print("Theorem 3 exact             :", t3["exact"])
    print("Theorem 3 Monte Carlo       :", t3["monte_carlo"])
    print("Theorem 3 crossover sigma^2/k:", t3["crossover_noise"])


if __name__ == "__main__":
    main()
