import numpy as np
import pytest
import torch

from coherence import linear
from coherence.core import affine_projector, all_events, polytope_project, simplex_project, split_error
from coherence.grid import oracle_grid
from coherence.llm import M4, make_bundles
from coherence.train import Config, loss_fn, run
from coherence.world import World, labels

M = all_events(8)
P, c = affine_projector(M)


def test_projector_is_orthogonal_and_fixes_coherent_bundles():
    assert np.allclose(P, P.T) and np.allclose(P @ P, P)
    assert np.linalg.matrix_rank(P) == 7
    pi = np.random.default_rng(0).dirichlet(np.ones(8), 5)
    assert np.allclose(pi @ M.T @ P + c, pi @ M.T)


def test_error_splits_exactly():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(8), 10) @ M.T
    E, D, V = split_error(rng.random((10, 254)), p, P, c)
    assert np.allclose(E, D + V)


def test_simplex_and_polytope_projection():
    rng = np.random.default_rng(2)
    x = simplex_project(rng.normal(size=(50, 8)))
    assert np.allclose(x.sum(1), 1) and (x >= 0).all()
    f = rng.random((20, 254))
    proj = polytope_project(f, M)
    truth = rng.dirichlet(np.ones(8), 20) @ M.T
    # never moves away from any coherent truth
    assert (((proj - truth) ** 2).sum(1) <= ((f - truth) ** 2).sum(1) + 1e-9).all()


def test_posterior_is_calibrated():
    rng = np.random.default_rng(3)
    w = World()
    n = 40000
    x, L, post = w.sample(n, rng)
    assert np.allclose(post.sum(1), 1)
    assert x.max() <= w.pad and ((x != w.pad).sum(1) == L).all()
    # average posterior equals the uniform prior if the likelihood is right
    assert np.abs(post.mean(0) - 1 / 8).max() < 0.01


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_labels_are_unbiased_and_noise_lives_where_claimed(mode):
    rng = np.random.default_rng(4)
    post = np.tile(rng.dirichlet(np.ones(8)), (20000, 1))
    y = labels(mode, post, M, rng)
    assert np.abs(y.mean(0) - post[0] @ M.T).max() < 0.02
    visible = ((y - (y @ P + c)) ** 2).mean()
    assert visible < 1e-10 if mode == "shared" else visible > 0.05


def test_theorems_numerically():
    assert linear.theorem1(trials=100)["max_violation"] < 1e-8
    t2 = linear.theorem2(trials=20)
    assert t2["max_gap"]["commuting"] < 1e-8 and t2["median_gap"]["coupled"] > 1e-3
    t3 = linear.theorem3(draws=20000)
    for k in t3["exact"]:
        assert t3["monte_carlo"][k] == pytest.approx(t3["exact"][k], rel=0.03)


def test_loss_modes():
    Pt, ct = torch.tensor(P), torch.tensor(c)
    y = torch.tensor(np.random.default_rng(5).dirichlet(np.ones(8), 4) @ M.T)
    f = torch.rand(4, 254, dtype=torch.float64)
    plain, through = loss_fn(f, y, Pt, ct, 0.0), loss_fn(f, y, Pt, ct, -1)
    incoh = ((f - (f @ Pt + ct)) ** 2).mean()
    assert torch.isclose(plain, through + incoh)  # coherent targets
    assert torch.isclose(loss_fn(f, y, Pt, ct, 2.0), plain + 2 * incoh)
    with pytest.raises(ValueError):
        loss_fn(f, y, Pt, ct, -0.5)


@pytest.mark.parametrize("mode,lam", [("soft", -1.0), ("shared", 0.0), ("independent", 10.0)])
def test_tiny_training_run(mode, lam):
    cfg = Config(mode=mode, lam=lam, width=16, depth=1, m=64, steps=6, batch=8, eval_every=3, n_val=16, n_test=16)
    res = run(cfg, device="cpu")
    t = res["test"]
    assert t["E"] == pytest.approx(t["D"] + t["V"], rel=1e-4)
    assert t["D_polytope"] <= t["D"] + 1e-6
    assert 0 <= t["coupling"] <= 1 and len(res["history"]) == 2


def test_grid_ids_unique_and_llm_truth_coherent():
    ids = [c.run_id for s in ("main", "scaling", "labels") for c in oracle_grid(s)]
    assert len(ids) == len(set(ids))
    prompts, truth = make_bundles(20, "test", 0)
    Pm, cm = affine_projector(M4)
    assert np.allclose(truth @ Pm + cm, truth) and len(prompts[0]) == 14
    assert "red" not in " ".join(prompts[0]).split()


def test_posterior_matches_brute_force():
    w = World()
    x, L, post = w.sample(20, np.random.default_rng(7))
    for i in range(20):
        lik = np.array([np.prod([w.T[k, x[i, t - 1], x[i, t]] for t in range(1, L[i])]) for k in range(w.K)])
        assert np.allclose(post[i], lik / lik.sum())
