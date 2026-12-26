"""Run Tracks B and C on Modal GPUs with a spending cap and resume.

    modal run modal_app.py --stage pilot
    modal run modal_app.py --stage main

Stages: pilot, main, labels, scaling (oracle world); llm-audit, llm-train.
Finished runs are skipped, so re-running a stage costs nothing for them. Keep the terminal open:
results are saved as they return.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

# USD per GPU-hour. Check https://modal.com/pricing before running.
PRICE = {"T4": 0.59, "L4": 0.80}
OVERHEAD = 1.35  # CPU, memory, container start-up
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
AUDIT_MODELS = ["HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
ORACLE_TIMEOUT, LLM_TIMEOUT = 1200, 3600

app = modal.App("price-of-coherence")
hf_cache = modal.Volume.from_name("poc-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy<3", "transformers>=4.46,<5", "peft>=0.13,<1", "accelerate")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_python_source("coherence")
)


@app.function(image=image, gpu="T4", timeout=ORACLE_TIMEOUT, max_containers=4)
def oracle_job(cfg: dict) -> dict:
    from coherence.train import Config, run

    return run(Config(**cfg))


@app.function(image=image, gpu="L4", timeout=LLM_TIMEOUT, max_containers=3, volumes={"/cache": hf_cache})
def llm_job(job: dict) -> dict:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from coherence.llm import audit, train_arm

    if job["kind"] == "train":
        return {**train_arm(job["model"], job["lam"], job["seed"]), "run_id": job["run_id"]}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(job["model"])
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(job["model"], torch_dtype=torch.float32).to("cuda")
    return {"model": job["model"], "run_id": job["run_id"], "test": audit(model, tok, n=300), "seconds": time.time() - t0}


def jobs_for(stage: str):
    """Return (folder, gpu, remote function, [(run_id, payload)], timeout)."""
    if stage.startswith("llm"):
        if stage == "llm-audit":
            jobs = [{"kind": "audit", "model": m, "run_id": "audit_" + m.split("/")[-1]} for m in AUDIT_MODELS]
        elif stage == "llm-train":
            jobs = [
                {"kind": "train", "model": LLM_MODEL, "lam": lam, "seed": s, "run_id": f"train_lam{lam:g}_s{s}"}
                for s in range(3)
                for lam in (-1.0, 0.0, 1.0, 10.0)
            ]
        else:
            raise ValueError(f"unknown stage {stage!r}")
        return "llm", "L4", llm_job, [(j["run_id"], j) for j in jobs], LLM_TIMEOUT
    from dataclasses import asdict

    from coherence.grid import oracle_grid

    return "oracle", "T4", oracle_job, [(c.run_id, asdict(c)) for c in oracle_grid(stage)], ORACLE_TIMEOUT


@app.local_entrypoint()
def main(stage: str = "pilot", budget: float = 40.0, chunk: int = 8, results: str = "results"):
    folder, gpu, fn, jobs, timeout = jobs_for(stage)
    out = Path(results) / folder
    out.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(results) / "ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"spent_usd": 0.0}
    todo = [(rid, p) for rid, p in jobs if not (out / f"{rid}.json").exists()]
    rate = PRICE[gpu] * OVERHEAD / 3600
    print(f"{stage}: {len(todo)}/{len(jobs)} runs to do; spent so far ${ledger['spent_usd']:.2f} of ${budget:.2f}")
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        worst = len(part) * timeout * rate
        if ledger["spent_usd"] + worst > budget:
            # shrink the batch until even its worst case fits
            part = part[: int((budget - ledger["spent_usd"]) / (timeout * rate))]
            if not part:
                print("Stopping: the next run could exceed the budget. Raise --budget to continue.")
                return
        for (rid, _), res in zip(part, fn.map([p for _, p in part], return_exceptions=True)):
            if isinstance(res, BaseException):
                ledger["spent_usd"] += timeout * rate  # assume the worst
                print(f"  FAILED {rid}: {res!r}")
            else:
                ledger["spent_usd"] += res["seconds"] * rate
                (out / f"{rid}.json").write_text(json.dumps(res))
                t = res["test"]
                print(f"  {rid}: E={t['E']:.2e} D={t['D']:.2e} V={t['V']:.2e} ({res['seconds']:.0f}s)")
            ledger_path.write_text(json.dumps(ledger))
    print(f"Estimated spend: ${ledger['spent_usd']:.2f}. Now run: python -m coherence.analyze {results}")
