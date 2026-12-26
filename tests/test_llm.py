"""Smoke test of Track C with a tiny random model, so it needs no download."""
import pytest
import torch

pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from coherence.llm import train_arm


class CharTok:
    chat_template = None
    pad_token, eos_token, padding_side = "\0", "\0", "left"

    def encode(self, w, add_special_tokens=False):
        return [{"Yes": 1, " Yes": 2, "yes": 3, "No": 4, " No": 5, "no": 6}[w]]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        ids = [[7 + (ord(ch) % 100) for ch in t] for t in texts]
        n = max(map(len, ids))
        return transformers.BatchEncoding(
            {
                "input_ids": torch.tensor([[0] * (n - len(i)) + i for i in ids]),
                "attention_mask": torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in ids]),
            }
        )


def test_llm_arm_runs():
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
    )
    model = transformers.Qwen2ForCausalLM(cfg)
    res = train_arm("tiny", lam=1.0, seed=0, steps=2, bundles=2, n_test=4, model=model, tok=CharTok(), device="cpu")
    for key in ("base", "test", "test_train_wording"):
        t = res[key]
        assert t["E"] == pytest.approx(t["D"] + t["V"], rel=1e-6)
