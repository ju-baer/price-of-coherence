"""A small transformer context encoder with an event-query head.

The context is read as symbol *pairs* (previous, current), the sufficient
statistic of a Markov chain, and pooled by summation so that evidence adds up.
"""
from __future__ import annotations

import torch
from torch import nn


class QueryTransformer(nn.Module):
    def __init__(self, S: int, K: int, width=64, depth=3, heads=4, max_len=24):
        super().__init__()
        self.S = S
        self.tok = nn.Embedding(S * S, width)
        self.pos = nn.Parameter(torch.randn(max_len, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Linear(width + K, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, 1)
        )

    def forward(self, x, lengths, events):
        """x [B, T], lengths [B], events [Q, K] -> probabilities [B, Q]."""
        pairs = x[:, :-1].clamp(max=self.S - 1) * self.S + x[:, 1:].clamp(max=self.S - 1)
        T = pairs.shape[1]
        pad = torch.arange(T, device=x.device)[None] >= (lengths - 1)[:, None]
        h = self.enc(self.tok(pairs) + self.pos[:T], src_key_padding_mask=pad)
        h = (self.norm(h) * (~pad)[..., None]).sum(1) / T**0.5
        B, Q = len(x), len(events)
        z = torch.cat([h[:, None].expand(B, Q, -1), events[None].expand(B, Q, -1)], -1)
        return torch.sigmoid(self.head(z)).squeeze(-1)
