"""Iterative reasoner: adaptive-depth, weight-shared refinement (ACT / PonderNet).

Newneko's "System-2" lever: one shared refinement step applied a VARIABLE number of times, a learned
halting distribution deciding per token how long to think (extra test-time compute -> extra effective
depth). The neuromodulatory gate can bias the halting logit. PonderNet: p_n = lambda_n *
prod_{m<n}(1 - lambda_m) with a forced final halt; training weights all steps by p_n, inference may
early-exit once cumulative halt prob crosses 1 - epsilon.

Latent multi-branch thinking (Coconut, arXiv:2412.06769): with ``cfg.use_branch_reasoner`` the single
trajectory becomes K parallel branches fused by a confidence softmax; branch-only params are zero-init
so an untrained branch reasoner equals the single-branch one. Cognitive-load-adaptive width
(``cfg.use_adaptive_width``): a per-sample difficulty triage expands only hard samples to K branches.
Both flags OFF -> single-branch path is bitwise unchanged (dispatch resolved at construction time).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import NewnekoConfig
from .common import RMSNorm
from .encoder import Expert


class ConfidenceFusion(nn.Module):
    """Fuse K branch end-states by a learned confidence softmax over branches.

    Scoring is done per position -- (B, K, T, D) -> (B, K, T, 1) -- the simplest
    mathematically clear choice: each token position independently decides how
    much to trust each branch, with no pooling stage entangling positions. The
    branch-dim softmax then yields convex weights, so the fused state is always
    inside the convex hull of the branch states (scale-preserving).

    Anti-collapse symmetry break. The branch biases ship zero-initialised, so at
    init every branch is bitwise-identical; the learned score is then identical
    across branches and (by permutation symmetry) the gradient returned to each
    branch is bitwise-identical too -- gradient descent can NEVER diversify the
    branches (a self-preserving symmetric fixed point; empirically both
    branch_halt_bias and branch_state_bias stay bitwise-equal across K forever).
    We break the symmetry with a FIXED, non-uniform per-branch prior
    ``branch_prior`` (a buffer, NOT a learned parameter) added to the score
    logits. Two properties make this safe and effective:
      * Equivalence gate preserved. When the branch states are identical (s_k = s
        for all k, exactly the zero-init case), the fused output is the common
        state for ANY weights that sum to one:  sum_k w_k * s = s * sum_k w_k = s.
        So the prior redistributes weight WITHOUT moving the output -- the
        "zero-init enabled == disabled" equivalence holds up to fp rounding
        (~1e-7), independent of the prior's magnitude.
      * Symmetry broken. The weights are now non-uniform, and the gradient the
        fusion sends back to branch k is proportional to w_k, so the per-branch
        gradients differ from step 1 -> the fixed point is broken and branches
        diverge during training.
    Amplitude 0.1 (linspace(-0.1, 0.1)) is deliberately small: the max score gap
    is 0.2 -> weight ratio e^0.2 ~ 1.22, so no branch is starved of gradient
    (weights stay ~uniform, e.g. K=3 -> ~[0.30, 0.33, 0.37]), yet the asymmetry
    sits well above fp noise. It is symmetric around 0 so it only redistributes
    weight and never shifts the overall scale.
    """

    def __init__(self, d_model: int, n_branches: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_model // 4)
        self.w2 = nn.Linear(d_model // 4, 1)
        # fixed (non-learned) per-branch scoring prior. Registered as a buffer so
        # it follows .to(device)/dtype casts and lands in state_dict; it is only
        # ever built on the enabled path (K>1), so the disabled path and any
        # historic single-branch checkpoint are unaffected.
        self.register_buffer("branch_prior", torch.linspace(-0.1, 0.1, n_branches))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        score = self.w2(F.silu(self.w1(states)))            # (B, K, T, 1)
        score = score + self.branch_prior.view(1, -1, 1, 1)  # non-uniform per-branch prior
        weight = torch.softmax(score, dim=1)                # softmax over the branch dim
        return (weight * states).sum(dim=1)                 # (B, T, D)


# Registries backing cfg.branch_fusion / cfg.adaptive_width_metric. Both fields used to be
# validated against a single legal value in config.py and then never read here, so the config
# knob was decorative. Dispatching through these tables makes the field genuinely select the
# behaviour, and adding a variant is one entry instead of an edit in two files.
BRANCH_FUSIONS = {"confidence": ConfidenceFusion}
DIFFICULTY_METRICS = ("halt_entropy",)


class IterativeReasoner(nn.Module):
    """Adaptive-depth ponder reasoner with optional multi-branch / adaptive width.

    Compute profile (mean forward trajectories per sample):
      * baseline single-branch           ~ 1
      * full multi-branch (use_branch)    ~ K   (K packed branches, always on)
      * adaptive width (use_adaptive)     ~ 1 (triage) + hard_frac * K
                                            -> all-easy ~ 1, all-hard ~ 1 + K
    The triage pass is one extra grad-free step, so adaptive width only pays the
    K-branch cost on the hard fraction while easy samples keep the fast path.

    ``mean_steps`` semantics evolve with the mode: single-branch it is the mean
    ponder steps PER SAMPLE; multi-branch it is the mean ACROSS ACTIVE BRANCHES
    (K per sample); adaptive width it is the SAMPLE-COUNT-WEIGHTED mean of the
    easy (single-branch) and hard (across-branch) per-sample steps.
    """

    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.max_steps = cfg.max_ponder_steps
        self.epsilon = cfg.ponder_epsilon
        self.weight = cfg.ponder_loss_weight
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.step = Expert(cfg.d_model, cfg.d_ff)
        self.halt = nn.Linear(cfg.d_model, 1)
        self.n_branches = cfg.n_branches if getattr(cfg, "use_branch_reasoner", False) else 1
        if self.n_branches > 1:
            # Coconut-style branches diverge ONLY through these two zero-init
            # biases -> at init all K trajectories are identical, i.e. exactly
            # the single-branch computation replicated K times.
            self.branch_halt_bias = nn.Parameter(torch.zeros(self.n_branches))
            self.branch_state_bias = nn.Parameter(torch.zeros(self.n_branches, cfg.d_model))
            fusion_cls = BRANCH_FUSIONS.get(cfg.branch_fusion)
            if fusion_cls is None:
                raise ValueError(
                    f"unknown branch_fusion {cfg.branch_fusion!r}; "
                    f"available: {sorted(BRANCH_FUSIONS)}")
            self.fusion = fusion_cls(cfg.d_model, self.n_branches)
            # construction-time dispatch: rebinding the public entry points keeps
            # the single-branch forward()/infer() below byte-for-byte untouched
            # (nn.Module.__call__ resolves the instance attribute first)
            if getattr(cfg, "use_adaptive_width", False):
                # cognitive-load triage: easy samples stay single-branch, only
                # hard ones expand to K branches
                if cfg.adaptive_width_metric not in DIFFICULTY_METRICS:
                    raise ValueError(
                        f"unknown adaptive_width_metric {cfg.adaptive_width_metric!r}; "
                        f"available: {list(DIFFICULTY_METRICS)}")
                self.adaptive_metric = cfg.adaptive_width_metric
                self.adaptive_threshold = cfg.adaptive_width_threshold
                self.forward = self._adaptive_forward
                self.infer = self._adaptive_infer
            else:
                self.forward = self._branch_forward
                self.infer = self._branch_infer

    def _substep(self, state: torch.Tensor):
        """One ponder refinement + halt projection (the recompute unit for grad ckpt)."""
        state = state + self.step(self.norm(state))         # one refinement step
        logit = self.halt(state).squeeze(-1)                # (B, T)
        return state, logit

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
        not_halted = h.new_ones(B, T)          # P(still running before step n)
        # incremental accumulation instead of stacking (N, B, T, D): mathematically
        # identical (same summation order as stack+sum over dim 0) but avoids
        # materialising all N intermediate states at once
        out = torch.zeros_like(h)                           # (B, T, D)
        expected_steps = h.new_zeros(B, T)                  # (B, T)
        do_ckpt = use_ckpt and torch.is_grad_enabled()

        for n in range(1, N + 1):
            if do_ckpt:
                # recompute step+halt in backward; the p_n weighting and ponder
                # loss below stay on the normal (non-checkpointed) path
                state, logit = checkpoint(self._substep, state, use_reentrant=False)
            else:
                state, logit = self._substep(state)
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

        # per-sample expected steps (mean over T) -- carries grad so the adaptive
        # width path can synthesise a STRICT per-sample ponder loss; ponder_loss
        # and mean_steps stay bitwise identical to before (batch-mean over B*T).
        per_sample_steps = expected_steps.mean(dim=1)       # (B,)
        ponder_loss = self.weight * expected_steps.mean()
        info = {"mean_steps": expected_steps.mean().detach(),
                "per_sample_steps": per_sample_steps}
        return out, ponder_loss, info

    @torch.no_grad()
    def infer(self, h: torch.Tensor, halt_logit_bias: torch.Tensor | None = None):
        """Greedy early-exit inference: stop refining once cumulatively halted.

        Returns (out, used_steps). Runs the whole batch for the max number of steps
        any token still needs; a real deployment would exit per-token.
        """
        B, T, _ = h.shape
        state = h
        cum = h.new_zeros(B, T)
        out = h.new_zeros(B, T, state.shape[-1])
        not_halted = h.new_ones(B, T)
        used = 0
        for n in range(1, self.max_steps + 1):
            state = state + self.step(self.norm(state))
            logit = self.halt(state).squeeze(-1)
            if halt_logit_bias is not None:
                logit = logit + halt_logit_bias
            lam = torch.sigmoid(logit)
            p = not_halted * (lam if n < self.max_steps else torch.ones_like(lam))
            out = out + p.unsqueeze(-1) * state
            not_halted = not_halted * (1.0 - lam)
            cum = cum + p
            used = n
            # check only from step 2 on, with a single reduced-scalar transfer,
            # to cut host syncs (early exit before step 2 is essentially never hit)
            if n >= 2 and not_halted.max().item() < self.epsilon:
                if n < self.max_steps:
                    # fold the residual probability mass into the last state, exactly like
                    # the training path's forced final halt -- otherwise the output is
                    # systematically underweighted by up to epsilon on early exit
                    out = out + not_halted.unsqueeze(-1) * state
                break
        return out, used

    # ---- latent multi-branch thinking (only reachable when use_branch_reasoner) ----

    def _pack_branches(self, h: torch.Tensor, halt_logit_bias: torch.Tensor | None):
        """Replicate (B, T, D) -> (B*K, T, D) with per-branch biases applied.

        Layout is batch-major (index = b*K + k) so the inverse is a plain
        ``view(B, K, T, D)``. Packing is a broadcast add + one reshape copy --
        no new kernels; everything downstream (checkpointed _substep, the
        incremental p_n accumulation, the single-kernel early-exit reduction)
        runs on the packed batch exactly as on a normal one.
        """
        B, T, D = h.shape
        K = self.n_branches
        state = h.unsqueeze(1) + self.branch_state_bias.view(1, K, 1, D)    # (B, K, T, D)
        bias = self.branch_halt_bias.view(1, K, 1).expand(B, K, T)
        if halt_logit_bias is not None:
            bias = bias + halt_logit_bias.expand(B, T).unsqueeze(1)         # gate bias, all branches
        return state.reshape(B * K, T, D), bias.reshape(B * K, T)

    def _branch_forward(
        self,
        h: torch.Tensor,
        halt_logit_bias: torch.Tensor | None = None,
        max_steps: int | None = None,
        use_ckpt: bool = False,
    ):
        B, T, D = h.shape
        packed, packed_bias = self._pack_branches(h, halt_logit_bias)
        # reuse the untouched single-branch loop on the packed (B*K, T, D) batch;
        # its ponder_loss = weight * expected_steps.mean() over (B*K, T) is exactly
        # the mean of the K per-branch ponder losses. Same for mean_steps: on the
        # packed batch it is the MEAN PONDER STEPS ACROSS ALL ACTIVE BRANCHES
        # (K per sample here), not a per-sample single-trajectory count.
        out, ponder_loss, info = IterativeReasoner.forward(
            self, packed, packed_bias, max_steps, use_ckpt
        )
        return self.fusion(out.view(B, self.n_branches, T, D)), ponder_loss, info

    @torch.no_grad()
    def _branch_infer(self, h: torch.Tensor, halt_logit_bias: torch.Tensor | None = None):
        B, T, D = h.shape
        packed, packed_bias = self._pack_branches(h, halt_logit_bias)
        # the base infer()'s early-exit check reduces over the whole (B*K, T)
        # batch in one kernel -> exits only once EVERY branch has halted, so the
        # per-branch accumulations match _branch_forward's weighted sums and the
        # confidence fusion sees the same end-states as the training path
        out, used = IterativeReasoner.infer(self, packed, packed_bias)
        return self.fusion(out.view(B, self.n_branches, T, D)), used

    # ---- adaptive branch width (only reachable when use_adaptive_width) ----

    @torch.no_grad()
    def _triage_difficulty(self, h: torch.Tensor,
                           halt_logit_bias: torch.Tensor | None) -> torch.Tensor:
        """Per-sample difficulty in [0, 1] -- the ``"halt_entropy"`` metric.

        This implements the only entry in ``DIFFICULTY_METRICS``; ``self.adaptive_metric``
        (validated at construction) names it. A second metric goes here as a branch plus
        one registry entry.

        One extra grad-free _substep on the unpacked (B, T, D) input: the base
        loops do not expose their internal halt probabilities (and stay
        untouched by design), so the triage recomputes step 1's halt decision.
        lam near 0.5 -- the model cannot decide whether to stop thinking --
        marks a hard sample; the binary entropy H(lam) is bounded by ln 2, so
        dividing by ln 2 normalises the per-(B,T) entropy to [0, 1] before the
        mean over T.
        """
        _, logit = self._substep(h)
        if halt_logit_bias is not None:
            logit = logit + halt_logit_bias
        lam = torch.sigmoid(logit)                          # (B, T)
        # manual clamped entropy (autocast-safe, unlike F.binary_cross_entropy)
        p = lam.clamp(1e-7, 1.0 - 1e-7)
        ent = -(p * p.log() + (1.0 - p) * (1.0 - p).log())
        return ent.mean(dim=1) / math.log(2.0)              # (B,) in [0, 1]

    def _adaptive_forward(
        self,
        h: torch.Tensor,
        halt_logit_bias: torch.Tensor | None = None,
        max_steps: int | None = None,
        use_ckpt: bool = False,
    ):
        """Adaptive-width dispatch: fast single-branch intuition for easy samples,
        full K-branch deliberation only for the hard ones.

        The split is data dependent, so materialising the hard index (and the
        all-easy / all-hard shortcuts) costs one host sync -- inherent to
        conditional dispatch, the same class of sync as infer()'s early exit.
        Both sub-calls are the existing loops, so checkpointing (use_ckpt), the
        incremental p_n accumulation and the packing discipline apply unchanged.
        """
        B, T, D = h.shape
        d = self._triage_difficulty(h, halt_logit_bias)
        hard_idx = torch.nonzero(d > self.adaptive_threshold).flatten()
        n_hard = hard_idx.numel()
        if n_hard == 0:
            # all easy: exactly the single-branch computation, zero branch kernels
            out, ponder_loss, info = IterativeReasoner.forward(
                self, h, halt_logit_bias, max_steps, use_ckpt)
            info["hard_frac"] = 0.0
            return out, ponder_loss, info
        if n_hard == B:
            # all hard: behaviourally the non-adaptive full-K path (the one triage
            # pass above was still spent to reach this all-hard verdict)
            out, ponder_loss, info = self._branch_forward(
                h, halt_logit_bias, max_steps, use_ckpt)
            info["hard_frac"] = 1.0
            return out, ponder_loss, info
        # mixed: the full-batch single-branch pass supplies the easy rows (and the
        # fast-intuition baseline), then only the hard subset is re-thought with K
        # branches and scattered back over the corresponding rows
        base_out, _, info_easy = IterativeReasoner.forward(
            self, h, halt_logit_bias, max_steps, use_ckpt)
        h_hard = h.index_select(0, hard_idx)
        bias_hard = None
        if halt_logit_bias is not None:
            bias_hard = halt_logit_bias.expand(B, T).index_select(0, hard_idx)
        refined, _, info_hard = self._branch_forward(h_hard, bias_hard, max_steps, use_ckpt)
        # out-of-place index_copy keeps autograd intact: easy rows route gradients through the
        # full-batch single-branch pass above, hard rows through the packed K-branch pass.
        # (The triage pass itself is @torch.no_grad() and carries no gradient either way.)
        out = base_out.index_copy(0, hard_idx, refined)
        # STRICT per-sample ponder (NOT a mix of differently-normalised batch means):
        # each easy row keeps its triage expected-steps; each hard row takes the mean
        # over its K packed branches (index = j*K + k). Reassemble a (B,) per-sample
        # vector via differentiable index_copy, then average -> exact per-sample mean
        # over the whole batch. mean_steps is the detached twin of the same vector.
        easy_idx = torch.nonzero(d <= self.adaptive_threshold).flatten()
        steps_easy = info_easy["per_sample_steps"].index_select(0, easy_idx)      # (n_easy,)
        steps_hard = info_hard["per_sample_steps"].view(n_hard, self.n_branches).mean(dim=1)
        per_sample_steps = steps_easy.new_zeros(B).index_copy(
            0, easy_idx, steps_easy).index_copy(0, hard_idx, steps_hard)
        ponder_loss = self.weight * per_sample_steps.mean()
        info = {"mean_steps": per_sample_steps.mean().detach(),
                "per_sample_steps": per_sample_steps,
                "hard_frac": n_hard / B}
        return out, ponder_loss, info

    @torch.no_grad()
    def _adaptive_infer(self, h: torch.Tensor, halt_logit_bias: torch.Tensor | None = None):
        """Inference twin of _adaptive_forward: triage, deliberate hard rows only,
        scatter back. used_steps is the sample-weighted merge of both passes."""
        B, T, D = h.shape
        d = self._triage_difficulty(h, halt_logit_bias)
        hard_idx = torch.nonzero(d > self.adaptive_threshold).flatten()
        n_hard = hard_idx.numel()
        if n_hard == 0:
            return IterativeReasoner.infer(self, h, halt_logit_bias)
        if n_hard == B:
            return self._branch_infer(h, halt_logit_bias)
        base_out, used_easy = IterativeReasoner.infer(self, h, halt_logit_bias)
        h_hard = h.index_select(0, hard_idx)
        bias_hard = None
        if halt_logit_bias is not None:
            bias_hard = halt_logit_bias.expand(B, T).index_select(0, hard_idx)
        refined, used_hard = self._branch_infer(h_hard, bias_hard)
        out = base_out.index_copy(0, hard_idx, refined)
        n_easy = B - n_hard
        used = (n_easy * used_easy + n_hard * used_hard) / B   # sample-weighted merge
        return out, used
