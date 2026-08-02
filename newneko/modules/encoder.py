"""Sparse encoder: local windowed causal attention + Mixture-of-Experts FFN (the Newneko block).

Two departures from a vanilla Transformer block:
  1. attention is a sliding causal window of ``window_size`` (cost ~O(T*window), not O(T^2));
     long-range flow goes through the episodic memory (memory.py), not dense attention.
  2. the FFN is a top-k Mixture-of-Experts: many params, few activated per token (sparse activation).
The window is a banded boolean mask into ``scaled_dot_product_attention`` (a flash/flex sliding-window
kernel would make it truly linear in memory -- a Phase-3 optimisation).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import NewnekoConfig
from .common import RMSNorm, apply_rope
from .memory import EpisodicMemory
from .retro import RetroRetrieval


class LocalWindowSelfAttention(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.window = cfg.window_size
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        # banded-mask template cache (see _window_mask); plain attribute on purpose:
        # it must NOT enter state_dict, and each instance keeps its own per-device copy
        self._mask_cache: torch.Tensor | None = None

    def _window_mask(self, nb: int, device: torch.device) -> torch.Tensor:
        """Cached (nb, w, 2w) banded causal mask, rebuilt only when window/nb/device change.

        Row 0 is the "no previous block" variant and rows 1.. are identical, so a zero-copy [:nb]
        view of the largest template seen is bit-identical to rebuilding every forward (~5-8% cost).
        """
        m = self._mask_cache
        if m is None or m.device != device or m.shape[0] < nb:
            w = self.window
            n = nb if m is None else max(nb, m.shape[0])
            o = torch.arange(w, device=device)
            p = torch.arange(2 * w, device=device)
            allowed = (p[None, :] > o[:, None]) & (p[None, :] <= o[:, None] + w)  # (w,2w) causal window
            allowed = allowed.unsqueeze(0).repeat(n, 1, 1)  # (n,w,2w)
            allowed[0, :, :w] = False                       # block 0 has no real previous block
            self._mask_cache = m = allowed
        return m[:nb]

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Genuine sliding-window attention in O(T * window), not O(T^2).

        We tile the sequence into blocks of size ``window`` and let each query block
        attend only to itself and the immediately previous block (2*window keys),
        which exactly covers a causal window of ``window`` tokens. No T x T score
        matrix is ever formed, so cost/memory are linear in sequence length. The
        per-block attention itself runs through the fused ``scaled_dot_product_attention``
        kernel (same math as an explicit masked softmax, far fewer kernel launches).
        """
        B, T, D = x.shape
        H, Dh, w = self.n_heads, self.d_head, self.window
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)                       # each (B, T, H, Dh)
        q = apply_rope(q.transpose(1, 2), cos, sin)       # (B, H, T, Dh)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        pad = (w - T % w) % w
        if pad:
            q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
        Tp = T + pad
        nb = Tp // w
        qb = q.reshape(B, H, nb, w, Dh)
        kb = k.reshape(B, H, nb, w, Dh)
        vb = v.reshape(B, H, nb, w, Dh)
        kprev = F.pad(kb, (0, 0, 0, 0, 1, 0))[:, :, :-1]  # previous block (block 0 -> zeros)
        vprev = F.pad(vb, (0, 0, 0, 0, 1, 0))[:, :, :-1]
        k2 = torch.cat([kprev, kb], dim=3)                # (B, H, nb, 2w, Dh)
        v2 = torch.cat([vprev, vb], dim=3)

        allowed = self._window_mask(nb, x.device)         # (nb,w,2w) cached, zero-copy slice
        out = F.scaled_dot_product_attention(
            qb, k2, v2, attn_mask=allowed[None, None],
            dropout_p=self.drop.p if self.training else 0.0,
        )                                                 # (B,H,nb,w,Dh) fused kernel
        out = out.reshape(B, H, Tp, Dh)[:, :, :T]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.drop(self.proj(out))


class Expert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


class DenseFFN(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.ffn = Expert(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor):
        return self.ffn(x), x.new_zeros(())


class MoEFeedForward(nn.Module):
    """Top-k Mixture-of-Experts with a load-balancing auxiliary loss."""

    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.moe_top_k
        self.aux_weight = cfg.moe_aux_loss_weight
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [Expert(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_experts)]
        )

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)                         # (N, D)

        logits = self.router(x_flat)                      # (N, E)
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_idx = probs.topk(self.top_k, dim=-1)   # (N, k)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # Sorted dispatch: cluster the N*k (token, expert) slots by expert id so every
        # expert consumes ONE contiguous slice. This kills the per-expert nonzero/mask
        # work and -- crucially -- the per-expert `.any()` host round-trips of the naive
        # loop (E syncs per layer per forward stalled the whole CUDA pipeline; sorted
        # dispatch needs a single `counts.tolist()` sync).
        flat_e = topk_idx.reshape(-1)                     # (N*k,) expert id per slot
        order = torch.argsort(flat_e, stable=True)
        tok = order // self.top_k                         # source token of each sorted slot
        xg = x_flat[tok]                                  # expert-contiguous inputs (N*k, D)
        counts = torch.bincount(flat_e, minlength=self.n_experts)
        parts = []
        start = 0
        for e, c in enumerate(counts.tolist()):           # one host sync total, not E
            if c:
                parts.append(self.experts[e](xg[start:start + c]))
            start += c
        yg = torch.cat(parts, dim=0) if parts else xg.new_zeros(0, D)
        w = topk_probs.reshape(-1)[order].unsqueeze(-1)   # routing weight per sorted slot
        out = torch.zeros_like(x_flat)
        out.index_add_(0, tok, w * yg)

        # load-balancing aux loss (GShard/Switch style): E * sum_e f_e * P_e
        with torch.no_grad():
            one_hot = F.one_hot(topk_idx, self.n_experts).sum(dim=1).clamp(max=1).float()
            f_e = one_hot.mean(dim=0)                     # fraction of tokens -> expert e
        P_e = probs.mean(dim=0)                           # mean routing prob to expert e
        aux = self.aux_weight * self.n_experts * (f_e * P_e).sum()

        return out.view(B, T, D), aux


class EncoderBlock(nn.Module):
    def __init__(self, cfg: NewnekoConfig, layer_idx: int = 0):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = LocalWindowSelfAttention(cfg)
        self.use_memory = cfg.use_memory and (layer_idx in cfg.mem_layers)
        if self.use_memory:
            self.norm_mem = RMSNorm(cfg.d_model, cfg.norm_eps)
            self.memory = EpisodicMemory(cfg)      # delta-net long-range mixer (this layer only)
        self.use_retro = cfg.use_retro and (layer_idx in cfg.retro_layers)
        if self.use_retro:
            self.norm_retro = RMSNorm(cfg.d_model, cfg.norm_eps)
            self.retro = RetroRetrieval(cfg, chunk=cfg.retro_chunk, top_k=cfg.retro_top_k)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoEFeedForward(cfg) if cfg.use_moe else DenseFFN(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                precision: torch.Tensor | None = None, salience: torch.Tensor | None = None,
                mem_stream_window: int | None = None):
        x = x + self.attn(self.norm1(x), cos, sin)          # local (short-range) mixer
        if self.use_memory:
            # mem_stream_window (default None -> normal full forward, bit-identical): when set,
            # the delta-net long-range mixer runs its UNBOUNDED-context streaming path (windowed
            # state carry), so context length is not capped by activation memory.
            if mem_stream_window is not None:
                mem = self.memory.stream_forward(self.norm_mem(x), mem_stream_window)
            else:
                mem = self.memory(self.norm_mem(x), salience)   # delta-net (long-range) mixer;
            if precision is not None:                       # gate: trust retrieval vs local prior
                mem = mem * precision.unsqueeze(-1)
            x = x + mem
        if self.use_retro:
            # RETRO: unbounded external recall (retrieved past chunks) -- lifts the fixed-state
            # capacity ceiling the delta-net hits at long distance. Gated like the memory mixer.
            ret = self.retro(self.norm_retro(x))
            if precision is not None:
                ret = ret * precision.unsqueeze(-1)
            x = x + ret
        ffn_out, aux = self.ffn(self.norm2(x))
        x = x + ffn_out
        return x, aux


class SparseEncoder(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.blocks = nn.ModuleList([EncoderBlock(cfg, i) for i in range(cfg.n_layers)])
        self.grad_checkpoint = cfg.grad_checkpoint

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                precision: torch.Tensor | None = None, salience: torch.Tensor | None = None,
                mem_stream_window: int | None = None):
        """Run every block. Returns (final hidden, summed MoE aux loss).

        Per-layer hidden states are deliberately NOT collected: the only caller
        discarded them, and holding the list kept every block's output alive for
        the whole forward. Add an opt-in flag here if a probe ever needs them.
        """
        # lightweight entry validation (once per forward, NOT in the per-block loop)
        if x.dim() != 3 or x.shape[0] <= 0 or x.shape[1] <= 0 or x.shape[2] != self.d_model:
            raise ValueError(
                f"SparseEncoder expects input of shape (B>0, T>0, d_model={self.d_model}), "
                f"got {tuple(x.shape)}"
            )
        total_aux = x.new_zeros(())
        # Recompute each block in backward instead of storing its activations: trades ~1 extra
        # forward of compute for a large activation-memory saving (the delta scan's per-chunk
        # tensors dominate), which is what lets bigger models / longer sequences fit in 8GB.
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                x, aux = checkpoint(blk, x, cos, sin, precision, salience, mem_stream_window,
                                    use_reentrant=False)
            else:
                x, aux = blk(x, cos, sin, precision=precision, salience=salience,
                             mem_stream_window=mem_stream_window)
            total_aux = total_aux + aux
        return x, total_aux
