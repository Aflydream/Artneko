"""Newneko 1 (text) -- text-only model of the Artneko architecture.

Front-end: token embedding. Trunk: shared ``ArtnekoBackbone``. Head: LM + JEPA.
The multimodal sibling (``NewnekoMM`` in ``model_mm.py``) swaps only the front-end.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NewnekoConfig
from .backbone import ArtnekoBackbone
from .modules.predictive_head import PredictiveHead


class Newneko1(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.backbone = ArtnekoBackbone(cfg)
        self.head = PredictiveHead(cfg)
        if cfg.tie_embeddings:
            self.head.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> dict:
        # streaming episodic store (memory.reset/write/read) is intentionally NOT wired here;
        # it is driven explicitly by long-context eval, not this regular forward.
        return self.backbone(self.embed(tokens))

    def compute_loss(self, tokens: torch.Tensor, targets: torch.Tensor):
        out = self.forward(tokens)
        return _lm_jepa_loss(self.head, out, targets)

    @torch.no_grad()
    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head.logits(self.forward(tokens)["hidden"])

    @torch.no_grad()
    def long_context_logits(self, tokens: torch.Tensor, mem_window: int) -> torch.Tensor:
        """Logits for sequences longer than max_seq_len: the delta-net memory streams in windows
        of ``mem_window`` (carrying recurrent state) -> unbounded context at O(mem_window) memory.
        Bit-exact to the full forward where both fit (tests/test_stream_context).
        """
        self.backbone._mem_stream_window = mem_window
        try:
            return self.head.logits(self.forward(tokens)["hidden"])
        finally:
            self.backbone._mem_stream_window = None

    def num_parameters(self, active: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if active:
            total -= self.backbone.moe_inactive_params()
        return total


def _lm_jepa_loss(head: PredictiveHead, out: dict, targets: torch.Tensor):
    """Shared loss assembly for text and multimodal models.

    ``targets`` uses ignore_index=-100 for positions with no supervision (e.g. image
    patch positions in a VLM, which are context only).
    """
    h = out["hidden"]
    logits = head.logits(h)
    lm_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100
    )
    jepa = head.jepa_loss(h)
    total = lm_loss + out["moe_aux"] + out["ponder_loss"] + jepa + out["surprise_loss"]  # surprise aux (0 when off)
    metrics = {
        "loss": float(total.detach()),
        "lm": float(lm_loss.detach()),
        "moe_aux": float(out["moe_aux"].detach()),
        "ponder": float(out["ponder_loss"].detach()),
        "jepa": float(jepa.detach()) if torch.is_tensor(jepa) else float(jepa),
    }
    if out["mean_steps"] is not None:
        metrics["mean_steps"] = float(out["mean_steps"])
    return total, metrics
