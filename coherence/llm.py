"""Track C: open-weight LLMs on urn questions whose exact probabilities are known.

Each context is a box of marbles in 4 colours; the 14 events are all non-empty
proper subsets of colours. P(Yes) is read from the first answer token.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch

from .core import affine_projector, all_events, polytope_project

COLOURS_TRAIN = ["red", "blue", "green", "yellow"]
COLOURS_TEST = ["purple", "orange", "black", "white"]  # never seen in training
TEMPLATES_TRAIN = [
    "A box holds {contents} marbles. One marble is drawn at random. Is it {event}?",
    "There are {contents} marbles in a bag. You pick one without looking. Will it be {event}?",
]
TEMPLATES_TEST = ["Inside a jar: {contents} marbles. A single marble is taken out by chance. Does it turn out {event}?"]
M4 = all_events(4)


def make_bundles(n: int, split: str, seed: int):
    """Return (prompts: n lists of 14 strings, truth [n, 14])."""
    rng = random.Random(f"{split}-{seed}")
    colours, templates = (COLOURS_TRAIN, TEMPLATES_TRAIN) if split == "train" else (COLOURS_TEST, TEMPLATES_TEST)
    prompts, truth = [], []
    for _ in range(n):
        counts = [rng.randint(1, 9) for _ in range(4)]
        order = rng.sample(range(4), 4)
        contents = ", ".join(f"{counts[i]} {colours[i]}" for i in order)
        template = rng.choice(templates)
        row = []
        for e in M4:
            names = [colours[i] for i in range(4) if e[i]]
            row.append(template.format(contents=contents, event=" or ".join(names)) + " Answer Yes or No.")
        prompts.append(row)
        truth.append(M4 @ np.array(counts) / sum(counts))
    return prompts, np.array(truth)


def wrap(tok, prompt: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return prompt + "\nAnswer:"


def answer_ids(tok):
    ids = []
    for words in (["Yes", " Yes", "yes"], ["No", " No", "no"]):
        group = {tok.encode(w, add_special_tokens=False)[0] for w in words if len(tok.encode(w, add_special_tokens=False)) == 1}
        if not group:
            raise ValueError(f"no single-token form of {words[0]!r} for this tokenizer")
        ids.append(sorted(group))
    return ids


def p_yes(model, tok, prompts: list[str], ids, device):
    """Differentiable P(Yes | Yes or No) and the probability mass on those tokens."""
    enc = tok([wrap(tok, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    pos = enc["attention_mask"].cumsum(-1) - 1
    logits = model(**enc, position_ids=pos.clamp(min=0), use_cache=False).logits[:, -1].float()
    logp = logits.log_softmax(-1)
    y = logp[:, ids[0]].logsumexp(-1)
    n = logp[:, ids[1]].logsumexp(-1)
    return torch.sigmoid(y - n), (y.exp() + n.exp())


@torch.no_grad()
def audit(model, tok, n=200, split="test", seed=0, device="cuda"):
    model.eval()
    ids = answer_ids(tok)
    prompts, truth = make_bundles(n, split, seed)
    f, mass = [], []
    for row in prompts:
        p, m = p_yes(model, tok, row, ids, device)
        f.append(p.cpu().numpy())
        mass.append(m.cpu().numpy())
    f = np.array(f, dtype=np.float64)
    P, c = affine_projector(M4)
    proj = f @ P + c
    E, D, V = (((a - b) ** 2).mean() for a, b in ((f, truth), (proj, truth), (f, proj)))
    return {
        "E": float(E), "D": float(D), "V": float(V),
        "D_polytope": float(((polytope_project(f, M4) - truth) ** 2).mean()),
        "answer_mass": float(np.mean(mass)),
        "n_bundles": n,
    }


def train_arm(model_name: str, lam: float, seed: int, steps=600, bundles=4, lr=1e-4, n_test=300, model=None, tok=None, device=None):
    """LoRA fine-tune with the same loss as Track B, then audit on unseen colours and wording."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .train import loss_fn

    t0 = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if model is None:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(device)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = audit(model, tok, n=n_test, device=device)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    P_np, c_np = affine_projector(M4)
    P = torch.tensor(P_np, dtype=torch.float32, device=device)
    c = torch.tensor(c_np, dtype=torch.float32, device=device)
    prompts, truth = make_bundles(steps * bundles, "train", seed)
    ids = answer_ids(tok)
    model.train()
    for s in range(steps):
        rows = prompts[s * bundles : (s + 1) * bundles]
        y = torch.tensor(truth[s * bundles : (s + 1) * bundles], dtype=torch.float32, device=device)
        f = p_yes(model, tok, [q for r in rows for q in r], ids, device)[0].view(len(rows), -1)
        loss = loss_fn(f, y, P, c, lam)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {
        "model": model_name, "lam": lam, "seed": seed, "steps": steps,
        "base": base,
        "test": audit(model, tok, n=n_test, device=device),
        "test_train_wording": audit(model, tok, n=n_test, split="train", seed=10_000 + seed, device=device),
        "seconds": time.time() - t0,
    }
