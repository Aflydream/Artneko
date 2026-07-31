"""Shared building blocks: RMSNorm and Rotary Positional Embeddings (RoPE).

Kept dependency-light and reused by both the Newneko sparse encoder and the
matched Transformer baseline so comparisons stay apples-to-apples.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # compute in float32 for stability (incl. the fp32 weight), cast back to input dtype
        dtype = x.dtype
        x = x.float()
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight).to(dtype)


def build_rope_cache(
    seq_len: int,
    d_head: int,
    base: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) each of shape (seq_len, d_head).

    d_head must be even. Positions are absolute [0, seq_len).
    """
    if d_head % 2 != 0:
        raise ValueError(f"RoPE requires even d_head, got {d_head}")
    theta = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)                 # (seq_len, d_head/2)
    emb = torch.cat([freqs, freqs], dim=-1)         # (seq_len, d_head)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: int = 0,
) -> torch.Tensor:
    """Apply rotary embedding.

    x:   (B, H, T, Dh)
    cos: (S, Dh) precomputed cache with S >= offset + T
    sin: (S, Dh)
    offset: absolute position of x[..., 0, :] (useful for cached/streamed decoding)
    """
    T = x.shape[-2]
    cos_t = cos[offset:offset + T].unsqueeze(0).unsqueeze(0)  # (1,1,T,Dh)
    sin_t = sin[offset:offset + T].unsqueeze(0).unsqueeze(0)
    return (x * cos_t) + (_rotate_half(x) * sin_t)
