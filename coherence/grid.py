"""The pre-registered experiment grid (docs/PREREGISTRATION.md)."""
from __future__ import annotations

from .train import Config

SEEDS = range(5)
LAMS = [-1.0, 0.0, 1.0, 10.0]


def oracle_grid(stage: str) -> list[Config]:
    if stage == "pilot":
        return [Config(lam=l, mode=md, seed=100) for md in ("soft", "independent") for l in (0.0, 10.0)]
    if stage == "main":  # H1, H2, H3
        return [
            Config(lam=l, mode=md, width=w, seed=s)
            for md in ("soft", "shared", "independent")
            for w in (32, 128)
            for l in LAMS
            for s in SEEDS
        ]
    if stage == "scaling":  # exploratory: how D and V scale with width
        return [Config(width=w, seed=s) for w in (16, 64, 256) for s in SEEDS]
    if stage == "labels":  # exploratory: number of labelled contexts
        return [
            Config(lam=l, mode=md, width=128, m=m, seed=s)
            for md in ("shared", "independent")
            for m in (1000, 4000)
            for l in (0.0, 10.0)
            for s in SEEDS
        ]
    raise ValueError(f"unknown stage {stage!r}")
