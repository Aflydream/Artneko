"""ArtnekoBackbone: the shared trunk reused by every Newneko model.

Operates only on (B,T,d_model) embeddings, so text-only and multimodal models differ
only in their front-end embedder. Pipeline: input gate (precision / write_salience) ->
SparseEncoder (windowed attn + gated delta-net memory + MoE) -> optional slow-stream ->
context gate (halt_bias) -> IterativeReasoner (adaptive-depth ponder) -> RMSNorm.
Returns dict(hidden, moe_aux, ponder_loss, mean_steps, signals, surprise*).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import NewnekoConfig
from .modules.common import RMSNorm, build_rope_cache
from .modules.encoder import SparseEncoder
from .modules.memory import EpisodicMemory
from .modules.reasoner import IterativeReasoner
from .modules.reasoner_energy import EnergyReasoner
from .modules.gate import NeuromodulatoryGate
from .modules.surprise import SurpriseEstimator
from .modules.slow_stream import ChunkSlowStream


class ArtnekoBackbone(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = SparseEncoder(cfg)   # local attention + (optional) per-block delta-net memory
        self.gate = NeuromodulatoryGate(cfg) if cfg.use_gate else None
        # human-like pillars: all default OFF -> None -> forward bitwise-unchanged
        self.surprise_est = SurpriseEstimator(cfg) if cfg.use_surprise else None
        self.slow_stream = ChunkSlowStream(cfg) if cfg.use_slow_stream else None
        if cfg.use_reasoner:
            self.reasoner = EnergyReasoner(cfg) if cfg.use_energy_reasoner else IterativeReasoner(cfg)
        else:
            self.reasoner = None
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self._rope_cache = None
        self._rope_len = 0
        # Streaming long-context switch, set by Newneko1.long_context_logits() around a forward.
        # Declared here (rather than conjured by setattr + read via getattr) so the contract is
        # visible on the class: None = ordinary bounded forward, int = windowed state-carry.
        self._mem_stream_window: int | None = None

    def _rope(self, T: int, device, dtype):
        if (self._rope_cache is None or self._rope_len < T
                or self._rope_cache[0].device != device):
            self._rope_cache = build_rope_cache(
                max(T, self._rope_len), self.cfg.d_head, self.cfg.rope_base, device, dtype
            )
            self._rope_len = self._rope_cache[0].shape[0]
        cos, sin = self._rope_cache
        return cos.to(dtype), sin.to(dtype)

    def forward(self, x: torch.Tensor) -> dict:
        if x.dim() != 3 or x.shape[0] <= 0 or x.shape[1] <= 0 or x.shape[2] != self.cfg.d_model:
            raise ValueError(
                f"ArtnekoBackbone expects input of shape (B>0, T>0, d_model={self.cfg.d_model}), "
                f"got {tuple(x.shape)}"
            )
        B, T, _ = x.shape
        # max_seq_len used to be documented-but-unenforced: RoPE grows on demand and the memory is
        # content-addressed, so an over-length batch quietly ran off the trained position range
        # instead of failing. Enforce it -- except on the streaming path, whose whole purpose is
        # unbounded context (long_context_logits sets _mem_stream_window).
        if self._mem_stream_window is None and T > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {T} exceeds max_seq_len={self.cfg.max_seq_len}. Raise "
                f"max_seq_len, shorten the batch, or use Newneko1.long_context_logits(tokens, "
                f"mem_window=...) to stream unbounded context at O(mem_window) memory."
            )
        cos, sin = self._rope(T, x.device, x.dtype)

        # gate: memory-control signals from the input state (they act inside the blocks)
        precision = salience = None
        if self.gate is not None:
            sig_in = self.gate(x)
            precision, salience = sig_in.precision, sig_in.write_salience

        # surprise pillar: prediction error boosts write salience (remember the surprising)
        surprise = None
        surprise_aux = None
        if self.surprise_est is not None:
            surprise, surprise_aux = self.surprise_est(x)
            salience = salience * (0.5 + surprise) if salience is not None else (0.5 + surprise)

        h, moe_aux = self.encoder(x, cos, sin, precision=precision, salience=salience,
                                  mem_stream_window=self._mem_stream_window)

        # slow-stream pillar: coarse chunk-level background channel as a residual delta
        if self.slow_stream is not None:
            h = h + self.slow_stream(h)

        # halting signal from the contextual state (richer than raw embeddings)
        signals = self.gate(h) if self.gate is not None else None

        ponder_loss = h.new_zeros(())
        mean_steps = None
        if self.reasoner is not None:
            halt_bias = signals.halt_bias if signals is not None else None
            h, ponder_loss, rinfo = self.reasoner(
                h, halt_bias,
                use_ckpt=self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled(),
            )
            mean_steps = rinfo["mean_steps"]

        h = self.final_norm(h)
        return {
            "hidden": h,
            "moe_aux": moe_aux,
            "ponder_loss": ponder_loss,
            "mean_steps": mean_steps,
            "signals": signals,
            # surprise pillar outputs (default OFF -> zero scalar / None, zero impact)
            "surprise_loss": (self.cfg.surprise_loss_weight * surprise_aux
                              if surprise_aux is not None else h.new_zeros(())),
            "surprise": surprise.detach() if surprise is not None else None,
        }

    def moe_inactive_params(self) -> int:
        """Params belonging to experts NOT activated per token (for active-param count)."""
        if not self.cfg.use_moe:
            return 0
        inactive_total = 0
        for blk in self.encoder.blocks:
            if hasattr(blk.ffn, "experts"):
                per_expert = sum(p.numel() for p in blk.ffn.experts[0].parameters())
                inactive = max(0, len(blk.ffn.experts) - self.cfg.moe_top_k)
                inactive_total += per_expert * inactive
        return inactive_total
