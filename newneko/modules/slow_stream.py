"""Chunk-level slow stream: a coarse low-rate "background thought" channel (fast/slow timescales).

Pools the sequence into per-chunk summaries, mixes them causally (SDPA over ceil(T/C) positions),
and broadcasts back as a residual delta. Leak-proofing: mixed summaries are SHIFTED RIGHT one chunk
before broadcast, so token t receives only chunks strictly before its own (a chunk mean contains
later same-chunk tokens); chunk 0 gets zeros. ``alpha`` init 0 -> a freshly enabled module is an
exact no-op. Caller applies ``h = h + slow(h)``; this returns the delta so tests can inspect it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NewnekoConfig
from .common import RMSNorm


class ChunkSlowStream(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.chunk = cfg.slow_chunk
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        # single-head projections at full d_model (the summary stream is tiny)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # zero-init output scale: freshly enabled module is an exact no-op
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T, D) -> residual delta (B, T, D); caller does h = h + delta."""
        B, T, D = h.shape
        C = self.chunk
        x = self.norm(h)
        pad = (C - T % C) % C
        if pad:
            x = F.pad(x, (0, 0, 0, pad))                    # right-pad to a chunk multiple
        nc = (T + pad) // C
        summ = x.view(B, nc, C, D).mean(dim=2)              # (B, nc, D) chunk summaries

        # causal mixing on the summary sequence (chunk i sees chunks <= i)
        q = self.q_proj(summ).unsqueeze(1)                  # (B, 1, nc, D) single head
        k = self.k_proj(summ).unsqueeze(1)
        v = self.v_proj(summ).unsqueeze(1)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True).squeeze(1)  # (B, nc, D)

        # shift right by one chunk: token t receives chunks <= floor(t/C) - 1 only
        # (kills the intra-chunk future baked into the mean; chunk 0 gets zeros)
        shifted = torch.cat([mixed.new_zeros(B, 1, D), mixed[:, :-1]], dim=1)
        tokens = shifted.repeat_interleave(C, dim=1)[:, :T]  # back to token resolution
        return self.alpha * self.out_proj(tokens)
