"""Energy-based reasoner: halting driven by optimisation progress, not just state.

Same PonderNet skeleton as ``reasoner.IterativeReasoner``, with one change: the halting logit reads
the ENERGY TRAJECTORY. A scalar E_n = energy_head(norm(state_n)) gives
    logit_n = halt(state_n) - energy_gain * clamp(E_{n-1} - E_n, -5, 5) + energy_bias
so a large energy DROP (still making progress) lowers the logit -> keep thinking; a flat trajectory
returns to the ``halt`` baseline -> stop. The clamp bounds the term against sigmoid saturation (bf16).
Exact-degeneracy contract (tests/test_humanlike.py): energy_gain=0 & energy_bias=0 with norm/step/halt
weights copied from an IterativeReasoner => training forward numerically identical to it.
forward/infer signatures match IterativeReasoner; info dict adds "mean_energy_drop" (diagnostic).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..config import NewnekoConfig
from .common import RMSNorm
from .encoder import Expert


class EnergyReasoner(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.max_steps = cfg.max_ponder_steps
        self.epsilon = cfg.ponder_epsilon
        self.weight = cfg.ponder_loss_weight
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.step = Expert(cfg.d_model, cfg.d_ff)
        self.halt = nn.Linear(cfg.d_model, 1)       # baseline halting term (as in IterativeReasoner)
        # energy pathway: scalar energy per token + learnable coupling into the logit
        self.energy_head = nn.Linear(cfg.d_model, 1)
        self.energy_gain = nn.Parameter(torch.tensor(float(cfg.energy_gain_init)))
        self.energy_bias = nn.Parameter(torch.tensor(0.0))

    def _energy(self, state: torch.Tensor) -> torch.Tensor:
        return self.energy_head(self.norm(state)).squeeze(-1)   # (B, T)

    def _substep(self, state: torch.Tensor, e_prev: torch.Tensor):
        """One refinement + energy-driven halt logit (the recompute unit for grad ckpt).

        The energy_head evaluation lives INSIDE this unit so checkpointing
        recomputes it in backward together with the step itself.
        """
        state = state + self.step(self.norm(state))             # one refinement step
        e = self._energy(state)                                 # (B, T)
        # big energy drop => still optimising => lower logit => keep pondering;
        # the clamp bounds the term so extreme drops cannot saturate the sigmoid
        # (gain * clamp(.) stays exactly 0 at energy_gain = 0 -> degeneracy intact)
        drop = torch.clamp(e_prev - e, -5.0, 5.0)
        logit = self.halt(state).squeeze(-1) - self.energy_gain * drop + self.energy_bias
        return state, logit, e

    def forward(
        self,
        h: torch.Tensor,                       # (B, T, D)
        halt_logit_bias: torch.Tensor | None = None,   # broadcastable to (B, T)
        max_steps: int | None = None,
        use_ckpt: bool = False,
    ):
        B, T, _ = h.shape
        N = max_steps or self.max_steps
        state = h
        e_prev = self._energy(h)               # E_0 on the input, before the loop
        not_halted = h.new_ones(B, T)          # P(still running before step n)
        # incremental accumulation, same summation order as IterativeReasoner
        out = torch.zeros_like(h)                           # (B, T, D)
        expected_steps = h.new_zeros(B, T)                  # (B, T)
        drop_sum = h.new_zeros(())                          # diagnostics only
        do_ckpt = use_ckpt and torch.is_grad_enabled()

        for n in range(1, N + 1):
            if do_ckpt:
                # recompute step+energy+halt in backward; the p_n weighting and
                # ponder loss below stay on the normal (non-checkpointed) path
                state, logit, e = checkpoint(self._substep, state, e_prev, use_reentrant=False)
            else:
                state, logit, e = self._substep(state, e_prev)
            drop_sum = drop_sum + (e_prev - e).mean().detach()
            e_prev = e
            if halt_logit_bias is not None:
                logit = logit + halt_logit_bias
            lam = torch.sigmoid(logit)                      # P(halt now | not halted)
            if n < N:
                p = not_halted * lam
                not_halted = not_halted * (1.0 - lam)
            else:
                p = not_halted                              # force halt on last step
            out = out + p.unsqueeze(-1) * state
            expected_steps = expected_steps + n * p

        ponder_loss = self.weight * expected_steps.mean()
        info = {
            "mean_steps": expected_steps.mean().detach(),
            "mean_energy_drop": (drop_sum / N).detach(),
        }
        return out, ponder_loss, info

    @torch.no_grad()
    def infer(self, h: torch.Tensor, halt_logit_bias: torch.Tensor | None = None):
        """Greedy early-exit inference: stop refining once cumulatively halted.

        Returns (out, used_steps). Structure mirrors IterativeReasoner.infer,
        with the energy-driven logit replacing the plain halt logit. When
        energy_gain is exactly 0 the energy term contributes nothing, so the
        energy_head evaluations are lazily skipped -- decided ONCE on the host
        before the loop (a single scalar .item(), keeping the file's host-sync
        discipline), never per step.
        """
        B, T, _ = h.shape
        state = h
        # one-time host-side gate: energy pathway inert at gain == 0 (exact, clamp*0 == 0)
        skip_energy = self.energy_gain.detach().item() == 0.0
        e_prev = None if skip_energy else self._energy(h)
        cum = h.new_zeros(B, T)
        out = h.new_zeros(B, T, state.shape[-1])
        not_halted = h.new_ones(B, T)
        used = 0
        for n in range(1, self.max_steps + 1):
            if skip_energy:
                # energy-free substep: same refinement + baseline logit (+ bias)
                state = state + self.step(self.norm(state))
                logit = self.halt(state).squeeze(-1) + self.energy_bias
            else:
                state, logit, e = self._substep(state, e_prev)
                e_prev = e
            if halt_logit_bias is not None:
                logit = logit + halt_logit_bias
            lam = torch.sigmoid(logit)
            p = not_halted * (lam if n < self.max_steps else torch.ones_like(lam))
            out = out + p.unsqueeze(-1) * state
            not_halted = not_halted * (1.0 - lam)
            cum = cum + p
            used = n
            # single reduced-scalar transfer from step 2 on (cuts host syncs)
            if n >= 2 and not_halted.max().item() < self.epsilon:
                if n < self.max_steps:
                    # fold the residual probability mass into the last state, exactly like
                    # the training path's forced final halt -- otherwise the output is
                    # systematically underweighted by up to epsilon on early exit
                    out = out + not_halted.unsqueeze(-1) * state
                break
        return out, used
