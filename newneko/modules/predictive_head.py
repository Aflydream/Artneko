"""Predictive head: next-token LM logits + JEPA-style latent prediction.

  * LM head  -- standard next-token prediction (main loss; perplexity comparable to baseline).
  * JEPA aux -- predict the model's own future LATENT (stop-grad target) a few steps ahead.
                Predicting in representation space is the sample-efficiency / anti-hallucination
                lever: it learns a self-consistent world-model, not just surface statistics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NewnekoConfig


class PredictiveHead(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.horizon = cfg.jepa_horizon
        self.jepa_weight = cfg.jepa_weight
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # JEPA predictor (latent->future latent); only built when enabled so a jepa_weight=0
        # run pays no params for it (matters for param-matched comparisons).
        if self.jepa_weight > 0:
            self.predictor = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.SiLU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
        else:
            self.predictor = None

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(h)

    def jepa_loss(self, h: torch.Tensor) -> torch.Tensor:
        """1 - cosine similarity between predicted and actual future latent."""
        if self.predictor is None or self.jepa_weight <= 0 or h.shape[1] <= self.horizon:
            return h.new_zeros(())
        pred = self.predictor(h[:, : -self.horizon])          # (B, T-hz, D)
        target = h[:, self.horizon:].detach()                 # stop-grad target
        pred = F.normalize(pred, dim=-1)
        target = F.normalize(target, dim=-1)
        cos = (pred * target).sum(dim=-1)                     # (B, T-hz)
        return self.jepa_weight * (1.0 - cos).mean()
