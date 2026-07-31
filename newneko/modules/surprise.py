"""Surprise estimator: per-token prediction error as a "how novel is this?" signal.

A tiny forward model predicts the next hidden state; the smoothly-mapped cosine error is the
surprise, used to modulate memory write salience (remember the surprising). Key choices:
  * delta predictor pred_t = h_{t-1} + MLP(norm(h_{t-1})): the identity skip encodes a temporal-
    smoothness prior, so even UNTRAINED it ranks a repeated state as less surprising (zero params).
  * stop-grad target h_{t+1}.detach(): the error never adjusts future states, so the model cannot
    cheat by collapsing its own dynamics (the input side h[:, :-1] stays a live training path).
  * surprise = sigmoid(temperature*raw + bias), raw = 1 - cos in [0,2]; t=0 -> neutral 0.5.
Aux loss (mean raw error) trains the predictor; caller scales by cfg.surprise_loss_weight.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NewnekoConfig
from .common import RMSNorm


class SurpriseEstimator(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        hidden = max(32, cfg.d_model // 2)
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.w1 = nn.Linear(cfg.d_model, hidden)
        self.w2 = nn.Linear(hidden, cfg.d_model)
        # calibration scalars mapping raw error in [0,2] to surprise in (0,1)
        self.temperature = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (B, T, D) -> (surprise: (B, T) in (0,1), aux_loss: scalar).

        surprise[:, 0] is the neutral constant 0.5 (no predecessor to predict from).
        """
        B, T, _ = h.shape
        neutral = h.new_full((B, 1), 0.5)
        if T < 2:                                   # nothing to predict
            return neutral[:, :T], h.new_zeros(())

        prev = h[:, :-1]                                        # (B, T-1, D)
        pred = prev + self.w2(F.silu(self.w1(self.norm(prev)))) # delta predictor
        target = h[:, 1:].detach()                              # stop-grad: no cheating
        cos = F.cosine_similarity(pred, target, dim=-1, eps=1e-6)
        raw = 1.0 - cos                                         # (B, T-1) in [0, 2]
        surprise = torch.sigmoid(self.temperature * raw + self.bias)
        surprise = torch.cat([neutral, surprise], dim=1)        # (B, T)
        aux_loss = raw.mean()                       # caller scales by cfg.surprise_loss_weight
        return surprise, aux_loss
