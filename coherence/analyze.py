"""Turn results/*.json into tables, figures and pre-registered PASS / FAIL verdicts.

Run: python -m coherence.analyze results
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# two-sided 95% Student t critical values by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci(diffs):
    """Mean and 95% t interval of paired differences."""
    d = np.asarray(diffs, float)
    if len(d) < 2:
        return float(d.mean()), float("nan"), float("nan")
    h = T95.get(len(d) - 1, 1.96) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def load(folder: Path):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def index(runs):
    idx = defaultdict(dict)
    for r in runs:
        c = r["config"]
        idx[(c["mode"], c["width"], c["m"], c["steps"], c["lam"])][c["seed"]] = r["test"]
    return idx


def paired(idx, key_a, key_b, fa, fb):
    seeds = sorted(set(idx.get(key_a, {})) & set(idx.get(key_b, {})))
    return [fa(idx[key_a][s]) - fb(idx[key_b][s]) for s in seeds]


def verdict(rows, name, diffs, want):
    """want='pos': CI above 0. want='nonneg': CI not entirely below 0."""
    if len(diffs) < 3:
        rows.append((name, "NOT RUN", "", len(diffs)))
        return
    mean, lo, hi = ci(diffs)
    if want == "pos":
        v = "PASS" if lo > 0 else ("FAIL" if hi < 0 else "INCONCLUSIVE")
    else:
        v = "FAIL" if hi < 0 else "PASS"
    rows.append((name, v, f"{mean:+.2e} [{lo:+.2e}, {hi:+.2e}]", len(diffs)))


def hypotheses(runs):
    idx = index(runs)
    rows = []
    D = lambda t: t["D"]
    V = lambda t: t["V"]
    steps = max((r["config"]["steps"] for r in runs), default=0)
    for w in (32, 128):
        k = lambda md, lam, m=16000: (md, w, m, steps, lam)
        verdict(rows, f"H1a w={w}: D(1) - D(0) >= 0 [soft]", paired(idx, k("soft", 1.0), k("soft", 0.0), D, D), "nonneg")
        verdict(rows, f"H1b w={w}: D(10) - D(0) >= 0 [soft]", paired(idx, k("soft", 10.0), k("soft", 0.0), D, D), "nonneg")
        verdict(rows, f"H1c w={w}: D(0) - D(-1) >= 0 [soft]", paired(idx, k("soft", 0.0), k("soft", -1.0), D, D), "nonneg")
        verdict(rows, f"H2 w={w}: V(0) - V(10) > 0 [soft] (sanity: the penalty buys coherence)",
                paired(idx, k("soft", 0.0), k("soft", 10.0), V, V), "pos")
        verdict(rows, f"H3 w={w}: V(independent) - V(shared) > 0 at lam=0 (label noise is visible)",
                paired(idx, k("independent", 0.0), k("shared", 0.0), V, V), "pos")
    return rows


def table(runs):
    idx = index(runs)
    lines = ["| mode | width | m | lambda | n | E (raw) | D (projected) | V (incoherence) |", "|---|---|---|---|---|---|---|---|"]
    for (mode, w, m, steps, lam), by_seed in sorted(idx.items()):
        vals = {k: np.mean([t[k] for t in by_seed.values()]) for k in "EDV"}
        lines.append(f"| {mode} | {w} | {m} | {lam:g} | {len(by_seed)} | {vals['E']:.2e} | {vals['D']:.2e} | {vals['V']:.2e} |")
    return "\n".join(lines)


def figures(runs, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = index(runs)
    modes, widths = ("soft", "shared", "independent"), sorted({k[1] for k in idx})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for a, mode in zip(ax, modes):
        for w in (32, 128):
            keys = sorted([k for k in idx if k[0] == mode and k[1] == w and k[2] == 16000], key=lambda k: k[4])
            if not keys:
                continue
            x = range(len(keys))
            for metric, style in (("D", "o-"), ("E", "s--")):
                a.plot(x, [np.mean([t[metric] for t in idx[k].values()]) for k in keys], style, label=f"{metric}, width {w}")
            a.set_xticks(list(x), [f"{k[4]:g}" for k in keys])
        a.set(title=f"{mode} labels", xlabel="lambda", yscale="log")
        if a.has_data():
            a.legend(fontsize=8)
    ax[0].set_ylabel("test squared error")
    fig.tight_layout()
    fig.savefig(out / "lambda_sweep.png", dpi=160)

    pts = []
    for w in widths:
        by_seed = next((v for k, v in idx.items() if k[0] == "soft" and k[1] == w and k[4] == 0.0), None)
        if by_seed:
            pts.append((w, np.mean([t["D"] for t in by_seed.values()]), np.mean([t["V"] for t in by_seed.values()])))
    if len(pts) > 1:
        w, d, v = map(np.array, zip(*pts))
        plt.figure(figsize=(5, 4))
        plt.loglog(w, d, "o-", label="hidden D")
        plt.loglog(w, v, "s-", label="visible V")
        plt.xlabel("width")
        plt.ylabel("test squared error")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "width_scaling.png", dpi=160)
    plt.close("all")


def llm_table(runs):
    lines = ["| model | arm | seed | E | D | V | D base |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        t = r["test"]
        base = r.get("base", t)["D"]
        arm = "audit" if "lam" not in r else f"lam={r['lam']:g}"
        lines.append(f"| {r['model']} | {arm} | {r.get('seed', '-')} | {t['E']:.2e} | {t['D']:.2e} | {t['V']:.2e} | {base:.2e} |")
    return "\n".join(lines)


def main(folder="results"):
    root = Path(folder)
    report = ["# Results report", ""]
    oracle = load(root / "oracle")
    pilot_free = [r for r in oracle if r["config"]["seed"] < 100]
    if pilot_free:
        report += ["## Pre-registered hypotheses", "", "| test | verdict | mean difference [95% CI] | seeds |", "|---|---|---|---|"]
        report += [f"| {a} | **{b}** | {c} | {d} |" for a, b, c, d in hypotheses(pilot_free)]
        report += ["", "## All arms (mean over seeds)", "", table(pilot_free)]
        figures(pilot_free, root)
    elif oracle:
        report += ["## Pilot runs only (no verdicts)", "", table(oracle)]
    llm = load(root / "llm")
    if llm:
        report += ["", "## LLM track (unseen colours and wording)", "", llm_table(llm)]
    (root / "REPORT.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main(*sys.argv[1:2])
