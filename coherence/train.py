"""Track B: train one arm in the oracle world and measure E, D, V exactly."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .core import affine_projector, all_events, polytope_project
from .model import QueryTransformer
from .world import World, labels


@dataclass
class Config:
    lam: float = 0.0          # -1 = train through projection, 0 = plain, >0 = penalty
    mode: str = "soft"        # soft | shared | independent
    width: int = 64
    depth: int = 3
    m: int = 16000            # labelled contexts (ignored for soft: fresh each step)
    seed: int = 0
    steps: int = 4000
    batch: int = 64
    lr: float = 3e-3
    eval_every: int = 250
    n_val: int = 1000
    n_test: int = 4000
    K: int = 8

    @property
    def run_id(self) -> str:
        return f"{self.mode}_lam{self.lam:g}_w{self.width}_m{self.m}_s{self.seed}_t{self.steps}"


def loss_fn(f, y, P, c, lam):
    """lam >= 0: Brier + lam * squared incoherence. lam == -1: Brier of the projected output."""
    proj = f @ P + c
    if lam == -1:
        return ((proj - y) ** 2).mean()
    if lam < 0:
        raise ValueError("lam must be -1 or >= 0")
    return ((f - y) ** 2).mean() + lam * ((f - proj) ** 2).mean()


@torch.no_grad()
def predict(model, x, L, ev, bs=256):
    return torch.cat([model(x[i : i + bs], L[i : i + bs], ev) for i in range(0, len(x), bs)])


def measure(f, p, P, c):
    proj = f @ P + c
    return {
        "E": ((f - p) ** 2).mean().item(),
        "D": ((proj - p) ** 2).mean().item(),
        "V": ((f - proj) ** 2).mean().item(),
    }


def coupling(model, x, L, ev, P, n_ctx=2):
    """|P K (I-P)|_F / |K|_F for the empirical tangent kernel K = J J^T of a context."""
    params = [q for q in model.parameters() if q.requires_grad]
    N = torch.eye(len(P), device=P.device, dtype=P.dtype) - P
    vals = []
    for i in range(n_ctx):
        f = model(x[i : i + 1], L[i : i + 1], ev)[0]
        rows = []
        for j in range(len(f)):
            g = torch.autograd.grad(f[j], params, retain_graph=True, allow_unused=True)
            rows.append(torch.cat([(a if a is not None else torch.zeros_like(q)).flatten() for a, q in zip(g, params)]))
        J = torch.stack(rows)
        K = J @ J.T
        vals.append((torch.linalg.norm(P @ K @ N) / torch.linalg.norm(K)).item())
    return float(np.mean(vals))


def run(cfg: Config, device: str | None = None, with_coupling: bool = True) -> dict:
    t0 = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    world = World(K=cfg.K)
    M = all_events(cfg.K)
    P_np, c_np = affine_projector(M)
    ten = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    P, c, ev = ten(P_np), ten(c_np), ten(M)

    def contexts(n, rng):
        x, L, post = world.sample(n, rng)
        return ten(x, torch.long), ten(L, torch.long), post

    # disjoint, fixed streams: every arm with the same seed sees the same data
    data_rng = np.random.default_rng([cfg.seed, 1])
    xv, Lv, pv = contexts(cfg.n_val, np.random.default_rng([99, 2]))
    xt, Lt, pt = contexts(cfg.n_test, np.random.default_rng([99, 3]))
    pv, pt_t = ten(pv @ M.T), ten(pt @ M.T)
    if cfg.mode != "soft":
        xtr, Ltr, post = contexts(cfg.m, data_rng)
        ytr = ten(labels(cfg.mode, post, M, data_rng))
    batch_rng = np.random.default_rng([cfg.seed, 4])

    model = QueryTransformer(world.S, cfg.K, cfg.width, cfg.depth, max_len=world.max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    warm = max(1, cfg.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, cfg.steps - warm)))),
    )
    history = []
    for step in range(cfg.steps):
        if cfg.mode == "soft":
            x, L, post = contexts(cfg.batch, data_rng)
            y = ten(post @ M.T)
        else:
            idx = ten(batch_rng.integers(cfg.m, size=cfg.batch), torch.long)
            x, L, y = xtr[idx], Ltr[idx], ytr[idx]
        loss = loss_fn(model(x, L, ev), y, P, c, cfg.lam)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            model.eval()
            history.append({"step": step + 1, **measure(predict(model, xv, Lv, ev), pv, P, c)})
            model.train()

    model.eval()
    ft = predict(model, xt, Lt, ev)
    out = {"config": asdict(cfg), "run_id": cfg.run_id, "history": history, "test": measure(ft, pt_t, P, c)}
    poly = polytope_project(ft.double().cpu().numpy(), M)
    out["test"]["D_polytope"] = float(((poly - pt @ M.T) ** 2).mean())
    if with_coupling:
        out["test"]["coupling"] = coupling(model, xt, Lt, ev, P)
    out["seconds"] = time.time() - t0
    out["device"] = device
    return out


def main():
    ap = argparse.ArgumentParser(description="Run one arm locally.")
    for k, v in asdict(Config()).items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    args = ap.parse_args()
    res = run(Config(**vars(args)))
    print(json.dumps({"run_id": res["run_id"], "test": res["test"], "seconds": res["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
