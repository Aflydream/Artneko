"""Numerical oracles for the performance rewrites in encoder.py.

The MoE sorted dispatch and the SDPA sliding-window attention are pure speed
rewrites -- they must compute EXACTLY the same math as before. Each is checked
against an independent naive reference:

  * MoE     -- dense oracle: evaluate every expert on every token and combine with
               the router's normalised top-k weights.
  * window  -- brute-force oracle: full T x T masked softmax attention with the
               causal-window mask {j <= i and i - j < window}.

Usage:  .venv\\Scripts\\python.exe tests\\test_moe_window.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from newneko.config import tiny_config
from newneko.modules.common import apply_rope, build_rope_cache
from newneko.modules.encoder import LocalWindowSelfAttention, MoEFeedForward


def moe_dense_oracle(moe: MoEFeedForward, x: torch.Tensor):
    """Evaluate ALL experts densely, then combine by the router's top-k weights."""
    B, T, D = x.shape
    x_flat = x.reshape(-1, D)
    probs = F.softmax(moe.router(x_flat), dim=-1)
    topk_probs, topk_idx = probs.topk(moe.top_k, dim=-1)
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    dense = torch.stack([exp(x_flat) for exp in moe.experts], dim=1)   # (N, E, D)
    gathered = torch.gather(
        dense, 1, topk_idx.unsqueeze(-1).expand(-1, -1, D))            # (N, k, D)
    out = (topk_probs.unsqueeze(-1) * gathered).sum(dim=1)
    return out.view(B, T, D)


def window_dense_oracle(attn: LocalWindowSelfAttention, x, cos, sin):
    """Full T x T attention with the causal window mask -- O(T^2) but exact."""
    B, T, D = x.shape
    H, Dh, w = attn.n_heads, attn.d_head, attn.window
    q, k, v = attn.qkv(x).view(B, T, 3, H, Dh).unbind(dim=2)
    q = apply_rope(q.transpose(1, 2), cos, sin)
    k = apply_rope(k.transpose(1, 2), cos, sin)
    v = v.transpose(1, 2)
    scores = q @ k.transpose(-1, -2) * (Dh ** -0.5)
    i = torch.arange(T)
    mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < w)  # self + w-1 past
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
    return attn.proj(out)


def main():
    torch.manual_seed(0)

    print("MoE sorted dispatch vs dense oracle:")
    for E, k in ((4, 1), (4, 2), (8, 2), (8, 3)):
        cfg = tiny_config(n_experts=E, moe_top_k=k)
        moe = MoEFeedForward(cfg).eval()
        x = torch.randn(3, 25, cfg.d_model)
        with torch.no_grad():
            fast, aux = moe(x)
            ref = moe_dense_oracle(moe, x)
        diff = (fast - ref).abs().max().item()
        print(f"  E={E} top_k={k}: max|fast-oracle| = {diff:.2e}  aux={float(aux):.4f}")
        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5), f"MoE mismatch: {diff}"
        assert torch.isfinite(aux)

    print("\nSDPA block window attention vs brute-force oracle:")
    for w, T in ((4, 13), (8, 32), (8, 50), (16, 16)):
        cfg = tiny_config(window_size=w)
        attn = LocalWindowSelfAttention(cfg).eval()
        x = torch.randn(2, T, cfg.d_model)
        cos, sin = build_rope_cache(T, cfg.d_head)
        with torch.no_grad():
            fast = attn(x, cos, sin)
            ref = window_dense_oracle(attn, x, cos, sin)
        diff = (fast - ref).abs().max().item()
        print(f"  window={w:>2} T={T:>3}: max|fast-oracle| = {diff:.2e}")
        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5), f"window mismatch: {diff}"

    print("\nSorted-dispatch MoE and SDPA window attention match their oracles. PASS")


if __name__ == "__main__":
    main()
