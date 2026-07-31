"""Neuromodulatory gate: one lightweight controller emitting three per-token control signals.

Inspired by dopamine/noradrenaline-style global regulation. From the hidden state it emits:
  * halt_bias      -- added to the reasoner halting logit (negative => ponder longer).
  * write_salience -- [0,1], how worth-remembering a token is (drives episodic writes).
  * precision      -- [0,1], trust in retrieved memory context vs the local prior.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..config import NewnekoConfig
from .common import RMSNorm


@dataclass
class GateSignals:
    halt_bias: torch.Tensor      # (B, T)
    write_salience: torch.Tensor  # (B, T)
    precision: torch.Tensor      # (B, T)


class NeuromodulatoryGate(nn.Module):
    def __init__(self, cfg: NewnekoConfig, halt_bias_scale: float = 2.0):
        super().__init__()
        self.halt_bias_scale = halt_bias_scale
        hidden = max(32, cfg.d_model // 2)
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, h: torch.Tensor) -> GateSignals:
        raw = self.net(self.norm(h))                    # (B, T, 3)
        think, salience, precision = raw.unbind(dim=-1)
        # think>0 -> want to think longer -> negative halt bias
        halt_bias = -self.halt_bias_scale * torch.tanh(think)
        return GateSignals(
            halt_bias=halt_bias,
            write_salience=torch.sigmoid(salience),
            precision=torch.sigmoid(precision),
        )
