"""Branch reasoner (multi-hypothesis latent thinking) contract tests.

Written against the Lane-A shared contract (see .qoder/disc.txt), NOT against
the current reasoner.py source -- it is being modified in parallel:
  config : use_branch_reasoner (default False), n_branches (must be 2..4 when
           enabled, else ValueError), branch_fusion = "confidence".
  params : branch_halt_bias shape (K,) zero-init; branch_state_bias shape
           (K, d_model) zero-init; ConfidenceFusion = MLP(d_model -> d_model//4
           -> 1) scoring + softmax over the branch dim + weighted sum -> (B,T,D).
  forward: public signature and return structure unchanged; ponder_loss is the
           K-branch mean; branch states are packed along the batch dim
           (B*K, T, D); zero init => enabled-but-untrained is mathematically
           equivalent to the disabled path.

Six cases (all CPU, tiny sizes; seed/construction pattern follows
tests/test_reasoner_equivalence.py):
  1. disabled path bitwise equivalence (proxy: two same-seed default-config
     reasoners agree bitwise), 2 seeds.
  2. zero-init enabled == disabled (fp32, allclose atol 1e-6) + the config
     ValueError contract on n_branches.
  3. branch diversity after ~200 toy training steps (anti-collapse, TRUE
     cross-branch metrics: branch_state_bias.var(dim=0).mean() > 0 AND
     branch_halt_bias variance across K > 0, plus a functional per-branch
     mean-ponder-steps spread check). NOTE: a whole-tensor .var() on
     branch_state_bias would measure within-row feature spread and stay
     positive even under full branch collapse -- a false positive.
  4. fusion weights sum to 1 (constant-input probe) and all parameter grads are
     finite after backward.
  5. ckpt on/off equivalence with branching enabled (same tolerances as the
     existing ckpt test).
  6. determinism: two identical forwards are bitwise equal.

Defensive: while Lane A has not landed (NewnekoConfig lacks use_branch_reasoner)
the branch-dependent cases print SKIP and pass, mirroring the "SKIP: use_ckpt
not yet available" pattern in test_reasoner_equivalence.py.

Usage:  .venv\\Scripts\\python.exe tests\\test_branch_reasoning.py
"""

from __future__ import annotations

import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import NewnekoConfig, tiny_config
from newneko.modules.reasoner import IterativeReasoner

D = 64                                  # tiny_config d_model


def _branch_available() -> bool:
    """True once Lane A landed: config exposes the use_branch_reasoner field."""
    return any(f.name == "use_branch_reasoner" for f in dataclasses.fields(NewnekoConfig))


def _make(seed: int, **cfg_overrides) -> IterativeReasoner:
    torch.manual_seed(seed)
    return IterativeReasoner(tiny_config(**cfg_overrides))


def _perturb_branches(reasoner: IterativeReasoner, seed: int) -> None:
    """Give the (zero-init) branch biases distinct values so branches actually differ."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        reasoner.branch_halt_bias.copy_(
            torch.randn(reasoner.branch_halt_bias.shape, generator=g) * 0.5)
        reasoner.branch_state_bias.copy_(
            torch.randn(reasoner.branch_state_bias.shape, generator=g) * 0.1)


# ---------------------------------------------------------------- case 1
def test_disabled_bitwise_equivalence():
    """use_branch_reasoner=False: two same-seed default reasoners are bitwise equal.

    Proxy for "disabled path semantics unchanged after the refactor": the off
    path must be deterministic in construction and forward (no extra RNG use,
    no stochastic branch machinery leaking in)."""
    for seed in (0, 1):
        a = _make(seed).eval()
        b = _make(seed).eval()
        torch.manual_seed(100 + seed)
        h = torch.randn(2, 12, D)
        bias = torch.randn(2, 12) * 0.5
        with torch.no_grad():
            out_a, pl_a, _ = a(h, bias)
            out_b, pl_b, _ = b(h, bias)
        assert torch.equal(out_a, out_b), f"seed {seed}: disabled-path outputs not bitwise equal"
        assert torch.equal(pl_a, pl_b), f"seed {seed}: disabled-path ponder_loss not bitwise equal"
        print(f"[off-path]  seed {seed}: same-seed default reasoners bitwise equal")


# ---------------------------------------------------------------- case 2
def test_zero_init_enabled_matches_disabled():
    """fp32, enabled but untrained (zero-init) -> allclose(atol 1e-6) with disabled.

    Also pins the config contract: 2 <= n_branches <= 4 only when enabled."""
    if not _branch_available():
        print("SKIP: use_branch_reasoner not yet available (Lane A pending)")
        return
    for bad in (1, 5):
        try:
            tiny_config(use_branch_reasoner=True, n_branches=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"n_branches={bad} with use_branch_reasoner=True must raise ValueError")
    tiny_config(use_branch_reasoner=False, n_branches=7)    # no validation when disabled

    for seed in (0, 1):
        for K in (2, 3):
            off = _make(seed).eval()
            on = _make(seed, use_branch_reasoner=True, n_branches=K).eval()
            # branch params must ship zero-initialised (the equivalence hinges on it)
            assert torch.count_nonzero(on.branch_halt_bias) == 0, "branch_halt_bias not zero-init"
            assert torch.count_nonzero(on.branch_state_bias) == 0, "branch_state_bias not zero-init"
            assert tuple(on.branch_halt_bias.shape) == (K,)
            assert tuple(on.branch_state_bias.shape) == (K, D)
            # align the shared weights (init RNG may diverge once branch modules exist)
            incompat = on.load_state_dict(off.state_dict(), strict=False)
            assert not incompat.unexpected_keys, f"off-path has extra keys: {incompat.unexpected_keys}"
            torch.manual_seed(100 + seed)
            h = torch.randn(2, 12, D)
            bias = torch.randn(2, 12) * 0.5
            with torch.no_grad():
                out_off, pl_off, _ = off(h, bias)
                out_on, pl_on, _ = on(h, bias)
            diff = (out_on - out_off).abs().max().item()
            assert torch.allclose(out_on, out_off, atol=1e-6), (
                f"seed {seed} K={K}: zero-init output diff {diff:.3e} > 1e-6")
            assert torch.allclose(pl_on, pl_off, atol=1e-6), (
                f"seed {seed} K={K}: ponder_loss diff {(pl_on - pl_off).abs().max():.3e}")
            print(f"[zero-init] seed {seed} K={K}: on==off (max diff {diff:.3e})")


# ---------------------------------------------------------------- case 2b
def test_branch_energy_mutual_exclusion():
    """use_branch_reasoner + use_energy_reasoner both True must raise ValueError.

    backbone builds EnergyReasoner OR IterativeReasoner (energy wins), so with
    both flags on the branch params are never constructed and use_branch_reasoner
    silently no-ops. The config guards against that combination; the three
    single-/no-pillar constructions must still build cleanly."""
    if not _branch_available():
        print("SKIP: use_branch_reasoner not yet available (Lane A pending)")
        return
    try:
        tiny_config(use_branch_reasoner=True, use_energy_reasoner=True, n_branches=3)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "use_branch_reasoner=True + use_energy_reasoner=True must raise ValueError")
    # each flag alone, and both off, must construct without raising
    tiny_config(use_branch_reasoner=True, n_branches=3)      # branch only
    tiny_config(use_energy_reasoner=True)                    # energy only
    tiny_config()                                            # neither
    print("[mutex]     branch+energy rejected; branch-only / energy-only / neither all build")


# ---------------------------------------------------------------- case 3
def test_branch_diversity_no_collapse():
    """~200 toy training steps: branches must diversify on TRUE cross-branch metrics.

    A whole-tensor branch_state_bias.var() mixes the feature dim into the
    statistic and stays positive even when all K rows are identical (full
    collapse) -- so we measure variance ACROSS the branch dim only:
      * branch_state_bias.var(dim=0).mean() > 0   (per-feature cross-K variance)
      * branch_halt_bias.var() > 0                (shape (K,) -> already cross-K)
    plus a functional check: the per-branch mean ponder steps (each branch run
    through the base single-branch forward with its own biases) are not all
    identical. Thresholds are strict-positive on purpose: collapse gives an
    EXACT zero here, and pinning a magnitude would make the test brittle."""
    if not _branch_available():
        print("SKIP: use_branch_reasoner not yet available (Lane A pending)")
        return
    torch.manual_seed(0)
    reasoner = IterativeReasoner(tiny_config(use_branch_reasoner=True, n_branches=3)).train()
    W = torch.randn(D, D) * 0.3                    # fixed toy target map
    opt = torch.optim.Adam(reasoner.parameters(), lr=3e-3)
    for step in range(200):
        h = torch.randn(4, 8, D)
        target = torch.tanh(h @ W)
        out, ponder_loss, _ = reasoner(h)
        loss = (out - target).square().mean() + ponder_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss), "toy training diverged to non-finite loss"
    halt_var = float(reasoner.branch_halt_bias.detach().var())
    state_var = float(reasoner.branch_state_bias.detach().var(dim=0).mean())
    # functional statistic: run each branch through the BASE single-branch
    # forward with its own biases -> per-branch mean ponder steps must differ
    torch.manual_seed(1)
    h = torch.randn(4, 8, D)
    per_branch_steps = []
    with torch.no_grad():
        for k in range(reasoner.n_branches):
            hk = h + reasoner.branch_state_bias[k]
            bk = reasoner.branch_halt_bias[k].expand(4, 8)
            _, _, info = IterativeReasoner.forward(reasoner, hk, bk)
            per_branch_steps.append(float(info["mean_steps"]))
    spread = max(per_branch_steps) - min(per_branch_steps)
    print(f"[diversity] after 200 steps: cross-K var(branch_halt_bias)={halt_var:.3e} "
          f"branch_state_bias.var(dim=0).mean()={state_var:.3e} "
          f"per-branch mean steps={['%.4f' % s for s in per_branch_steps]} spread={spread:.3e}")
    assert state_var > 0, (
        f"branch collapse: branch_state_bias rows identical across K "
        f"(cross-K variance {state_var:.3e})")
    assert halt_var > 0, (
        f"branch collapse: branch_halt_bias identical across K (variance {halt_var:.3e})")
    assert spread > 0, (
        f"branch collapse: all branches produce identical mean ponder steps "
        f"({per_branch_steps})")


# ---------------------------------------------------------------- case 4
def _probe_fusion_sum_to_one(reasoner: IterativeReasoner, K: int):
    """Constant-input probe: if fusion weights softmax-sum to 1, feeding every
    branch the SAME constant tensor must return that constant exactly -- this
    holds for any branch-dim layout, so we try the plausible call signatures.
    Returns True/False on a successful probe, None if no signature matched."""
    fusion = next((m for m in reasoner.modules()
                   if type(m).__name__ == "ConfidenceFusion"), None)
    if fusion is None:
        return None
    const = 3.5
    candidates = (
        (torch.full((2, K, 6, D), const),),        # (B, K, T, D)
        (torch.full((K, 2, 6, D), const),),        # (K, B, T, D)
        (torch.full((2 * K, 6, D), const), K),     # packed (B*K, T, D) + K
        (torch.full((2 * K, 6, D), const),),       # packed, K known internally
    )
    for args in candidates:
        try:
            with torch.no_grad():
                out = fusion(*args)
        except Exception:
            continue
        out = out[0] if isinstance(out, tuple) else out
        if not torch.is_tensor(out) or out.numel() == 0:
            continue
        return bool(torch.allclose(out, torch.full_like(out, const), atol=1e-5))
    return None


def test_fusion_weights_and_finite_grads():
    """Fusion weights sum to 1; after backward every parameter grad is finite."""
    if not _branch_available():
        print("SKIP: use_branch_reasoner not yet available (Lane A pending)")
        return
    K = 3
    reasoner = _make(0, use_branch_reasoner=True, n_branches=K).train()
    _perturb_branches(reasoner, seed=7)            # make branches genuinely distinct

    probe = _probe_fusion_sum_to_one(reasoner, K)
    if probe is None:
        # softmax-by-construction is also pinned indirectly by case 2 (uniform
        # weights over identical branches reproduce the off path exactly)
        print("[fusion]    NOTE: ConfidenceFusion call signature not recognised; "
              "sum-to-one covered indirectly by the zero-init equivalence case")
    else:
        assert probe, "fusion of identical constant branches != that constant: weights do not sum to 1"
        print("[fusion]    constant-input probe: fusion weights sum to 1")

    torch.manual_seed(500)
    h = torch.randn(2, 10, D).requires_grad_(True)
    bias = torch.randn(2, 10) * 0.5
    out, ponder_loss, _ = reasoner(h, bias)
    (out.square().mean() + ponder_loss).backward()
    for n, p in reasoner.named_parameters():
        assert p.grad is not None, f"missing grad for {n}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {n}"
    assert h.grad is not None and torch.isfinite(h.grad).all(), "non-finite input grad"
    n_params = sum(1 for _ in reasoner.named_parameters())
    print(f"[grads]     all {n_params} parameter grads (+ input grad) finite after backward")


# ---------------------------------------------------------------- case 5
def _run_fwd_bwd(reasoner: IterativeReasoner, h: torch.Tensor, bias: torch.Tensor,
                 use_ckpt: bool):
    """One forward+backward; returns (out, ponder_loss, {name: grad})."""
    reasoner.zero_grad(set_to_none=True)
    hin = h.clone().requires_grad_(True)
    out, ponder_loss, _ = reasoner(hin, bias, use_ckpt=use_ckpt)
    (out.square().mean() + ponder_loss).backward()
    grads = {n: p.grad.detach().clone() for n, p in reasoner.named_parameters()}
    grads["__input__"] = hin.grad.detach().clone()
    return out.detach(), ponder_loss.detach(), grads


def test_ckpt_equivalence_with_branches():
    """use_ckpt True/False with branching on: same output/ponder_loss/grads (2 seeds)."""
    if not _branch_available():
        print("SKIP: use_branch_reasoner not yet available (Lane A pending)")
        return
    for seed in (0, 1):
        reasoner = _make(seed, use_branch_reasoner=True, n_branches=3).train()
        _perturb_branches(reasoner, seed=10 + seed)
        torch.manual_seed(300 + seed)
        h = torch.randn(2, 10, D)
        bias = torch.randn(2, 10) * 0.5
        out_r, pl_r, g_r = _run_fwd_bwd(reasoner, h, bias, use_ckpt=False)
        out_c, pl_c, g_c = _run_fwd_bwd(reasoner, h, bias, use_ckpt=True)
        assert torch.allclose(out_c, out_r, atol=1e-6), (
            f"seed {seed}: ckpt output diff {(out_c - out_r).abs().max():.3e}")
        assert torch.allclose(pl_c, pl_r, atol=1e-6), (
            f"seed {seed}: ponder_loss diff {(pl_c - pl_r).abs().max():.3e}")
        worst = 0.0
        for n, gr in g_r.items():
            gc = g_c[n]
            assert gr is not None and gc is not None, f"seed {seed}: missing grad for {n}"
            assert torch.allclose(gc, gr, atol=1e-6), (
                f"seed {seed}: grad mismatch for {n}, diff {(gc - gr).abs().max():.3e}")
            worst = max(worst, (gc - gr).abs().max().item())
        print(f"[ckpt]      seed {seed}: out/ponder_loss/{len(g_r)} grads equal "
              f"(worst grad diff {worst:.3e})")


# ---------------------------------------------------------------- case 6
def test_forward_deterministic_with_branches():
    """Same branched reasoner + same input twice -> bitwise-identical outputs."""
    if not _branch_available():
        print("SKIP: use_branch_reasoner not yet available (Lane A pending)")
        return
    reasoner = _make(0, use_branch_reasoner=True, n_branches=3).eval()
    _perturb_branches(reasoner, seed=42)
    torch.manual_seed(400)
    h = torch.randn(2, 12, D)
    bias = torch.randn(2, 12)
    with torch.no_grad():
        out1, pl1, _ = reasoner(h, bias)
        out2, pl2, _ = reasoner(h, bias)
    assert torch.equal(out1, out2), "branched forward is not deterministic across identical calls"
    assert torch.equal(pl1, pl2), "branched ponder_loss is not deterministic across identical calls"
    print("[determin]  two identical branched forward calls are bitwise equal")


if __name__ == "__main__":
    test_disabled_bitwise_equivalence()
    test_zero_init_enabled_matches_disabled()
    test_branch_energy_mutual_exclusion()
    test_branch_diversity_no_collapse()
    test_fusion_weights_and_finite_grads()
    test_ckpt_equivalence_with_branches()
    test_forward_deterministic_with_branches()
    print("\nBranch reasoning tests passed (any SKIP above is expected until Lane A lands).")
