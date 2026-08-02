"""Matched decoder-only Transformer baseline.

The measuring stick. Standard pre-norm decoder: global causal attention (RoPE) +
dense SwiGLU-ish FFN. We size it to match Newneko's *activated* parameters and
FLOPs so every reported win is apples-to-apples ("Transformer is the incumbent to
beat, not a design constraint").
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from newneko.config import TransformerConfig
from newneko.modules.common import RMSNorm, apply_rope, build_rope_cache


class GlobalCausalAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.window = cfg.window
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))     # (B,H,T,Dh)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.window and self.window > 0:
            # NOTE: materialises a full T x T boolean mask -> O(T^2) memory. Acceptable for
            # the short-sequence accuracy probes this baseline serves; do NOT use the
            # windowed baseline for long-context cost benchmarks.
            idx = torch.arange(T, device=x.device)
            causal = idx[:, None] >= idx[None, :]
            within = (idx[:, None] - idx[None, :]) < self.window
            mask = (causal & within)[None, None]              # (1,1,T,T) local causal window
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.drop(self.proj(out))


class FFN(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GlobalCausalAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = FFN(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._rope = None
        self._rope_len = 0
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _rope_cache(self, T, device, dtype):
        if self._rope is None or self._rope_len < T or self._rope[0].device != device:
            self._rope = build_rope_cache(max(T, self._rope_len), self.cfg.d_head,
                                          self.cfg.rope_base, device, dtype)
            self._rope_len = self._rope[0].shape[0]
        cos, sin = self._rope
        return cos.to(dtype), sin.to(dtype)

    def forward(self, tokens):
        B, T = tokens.shape
        if T > self.cfg.max_seq_len:
            # matches ArtnekoBackbone: max_seq_len is a real bound, not a decorative field
            raise ValueError(
                f"sequence length {T} exceeds max_seq_len={self.cfg.max_seq_len}; "
                f"raise max_seq_len or shorten the batch")
        x = self.embed(tokens)
        cos, sin = self._rope_cache(T, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.final_norm(x)

    def compute_loss(self, tokens, targets):
        h = self.forward(tokens)
        logits = self.lm_head(h)
        lm = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                             targets.reshape(-1), ignore_index=-100)
        return lm, {"loss": float(lm.detach()), "lm": float(lm.detach())}

    @torch.no_grad()
    def logits(self, tokens):
        return self.lm_head(self.forward(tokens))

    def num_parameters(self, active: bool = False) -> int:
        return sum(p.numel() for p in self.parameters())
