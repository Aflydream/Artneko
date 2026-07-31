"""Adaptive branch width (cognitive-load triage) contract tests.

Written against Lee's landed API (reasoner.py L117-128 construction-time
dispatch, L259-358 adaptive path; config.py L85-89 fields + L188-203
validation). Do NOT edit reasoner.py/config.py from this lane.

Contract under test: with use_adaptive_width (on top of use_branch_reasoner)
a grad-free single-branch triage scores per-sample difficulty (first-step halt
binary entropy / ln2, in [0,1]); samples with d > adaptive_width_threshold are
re-thought on the packed full-K branch path and scattered back via index_copy;
all-easy batches return the triage pass directly (zero branch kernels);
ponder_loss / mean_steps / used are sample-count-weighted merges.

Six cases (all CPU, tiny sizes; style follows tests/test_branch_reasoning.py):
  1. flag OFF == plain branch path, bitwise (2 seeds) + dispatch pin.
  2. threshold=1e-9 (everyone hard) == non-adaptive full-K, allclose 1e-6
     for both output and ponder_loss.
  3. zero-init untrained adaptive == single-branch output, allclose 1e-6.
  4. mixed-difficulty probe: hard subset strictly smaller than B, easy rows
     bitwise-untouched from the full-batch triage pass, hard rows rewritten.
  5. config validation contract (3 illegal combos raise, legal constructs).
  6. finite grads + nonzero input grad on the MIXED path; ckpt on/off
     output/ponder_loss/grad equivalence.

Defensive: while the adaptive API is absent (NewnekoConfig lacks
use_adaptive_width) the dependent cases print SKIP and pass.

Usage:  .venv\\Scripts\\python.exe tests\\test_adaptive_width.py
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


def _adaptive_available() -> bool:
    """True once the adaptive-width API landed: config exposes use_adaptive_width."""
    return any(f.name == "use_adaptive_width" for f in dataclasses.fields(NewnekoConfig))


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


def _mixed_bias(B: int, T: int, n_easy: int) -> torch.Tensor:
    """Per-row halt bias forcing a difficulty split: the first n_easy rows get a
    large bias (lam ~ 1 -> first-step halt entropy ~ 0 -> easy), the rest get 0
    (random-init lam ~ 0.5 -> normalised entropy ~ 1 -> hard at threshold 0.5)."""
    bias = torch.zeros(B, T)
    bias[:n_easy] = 12.0
    return bias


# ---------------------------------------------------------------- case 1
def test_flag_off_bitwise_equals_branch_path():
    """use_adaptive_width=False: bitwise identical to the plain branch path (2 seeds)."""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    for seed in (0, 1):
        plain = _make(seed, use_branch_reasoner=True, n_branches=3).eval()
        off = _make(seed, use_branch_reasoner=True, n_branches=3,
                    use_adaptive_width=False).eval()
        # dispatch pin: flag OFF must resolve to _branch_forward at construction
        assert off.forward.__func__ is IterativeReasoner._branch_forward, (
            "use_adaptive_width=False did not dispatch to _branch_forward")
        _perturb_branches(plain, seed=7 + seed)
        _perturb_branches(off, seed=7 + seed)
        torch.manual_seed(100 + seed)
        h = torch.randn(2, 12, D)
        bias = torch.randn(2, 12) * 0.5
        with torch.no_grad():
            out_p, pl_p, _ = plain(h, bias)
            out_o, pl_o, _ = off(h, bias)
        assert torch.equal(out_o, out_p), f"seed {seed}: flag-off output not bitwise equal"
        assert torch.equal(pl_o, pl_p), f"seed {seed}: flag-off ponder_loss not bitwise equal"
        print(f"[flag-off]  seed {seed}: bitwise equal to plain branch path")


# ---------------------------------------------------------------- case 2
def test_all_hard_matches_full_k():
    """threshold=1e-9 (min clamped entropy ~2e-6 > it -> everyone hard):
    output and ponder_loss allclose(1e-6) to the non-adaptive full-K path."""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    for seed in (0, 1):
        adap = _make(seed, use_branch_reasoner=True, n_branches=3,
                     use_adaptive_width=True, adaptive_width_threshold=1e-9).eval()
        full = _make(seed, use_branch_reasoner=True, n_branches=3).eval()
        _perturb_branches(adap, seed=20 + seed)
        full.load_state_dict(adap.state_dict())    # same param set (adaptive adds none)
        torch.manual_seed(200 + seed)
        h = torch.randn(3, 12, D)
        bias = torch.randn(3, 12) * 0.5
        # pin the triage outcome: every sample must be classified hard
        with torch.no_grad():
            d = adap._triage_difficulty(h, bias)
            assert (d > adap.adaptive_threshold).all(), "threshold=1e-9 left easy samples"
            out_a, pl_a, _ = adap(h, bias)
            out_f, pl_f, _ = full(h, bias)
        diff = (out_a - out_f).abs().max().item()
        assert torch.allclose(out_a, out_f, atol=1e-6), (
            f"seed {seed}: all-hard output diff {diff:.3e} > 1e-6")
        assert torch.allclose(pl_a, pl_f, atol=1e-6), (
            f"seed {seed}: all-hard ponder_loss diff {(pl_a - pl_f).abs().max():.3e}")
        print(f"[all-hard]  seed {seed}: adaptive == full-K (max diff {diff:.3e})")


# ---------------------------------------------------------------- case 3
def test_zero_init_matches_single_branch():
    """Untrained zero-init adaptive output == single-branch output (allclose 1e-6).

    Holds whatever the triage decides: easy rows literally ARE the single-branch
    pass; hard rows run K identical zero-init branches whose convex fusion is
    the common state up to fp rounding. (ponder_loss is NOT asserted here: on a
    mixed split its sample-weighted merge double-counts hard rows by design.)"""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    for seed in (0, 1):
        single = _make(seed).eval()
        adap = _make(seed, use_branch_reasoner=True, n_branches=3,
                     use_adaptive_width=True).eval()
        assert torch.count_nonzero(adap.branch_halt_bias) == 0, "branch_halt_bias not zero-init"
        assert torch.count_nonzero(adap.branch_state_bias) == 0, "branch_state_bias not zero-init"
        incompat = adap.load_state_dict(single.state_dict(), strict=False)
        assert not incompat.unexpected_keys, f"single path has extra keys: {incompat.unexpected_keys}"
        torch.manual_seed(300 + seed)
        h = torch.randn(2, 12, D)
        bias = torch.randn(2, 12) * 0.5
        with torch.no_grad():
            out_s, _, _ = single(h, bias)
            out_a, _, _ = adap(h, bias)
        diff = (out_a - out_s).abs().max().item()
        assert torch.allclose(out_a, out_s, atol=1e-6), (
            f"seed {seed}: zero-init adaptive vs single diff {diff:.3e} > 1e-6")
        print(f"[zero-init] seed {seed}: adaptive == single-branch (max diff {diff:.3e})")


# ---------------------------------------------------------------- case 4
def test_easy_fast_path_probe():
    """Mixed difficulty: hard subset < B, easy rows bitwise-untouched, hard rows rewritten."""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    B, T, n_easy = 4, 12, 2
    reasoner = _make(0, use_branch_reasoner=True, n_branches=3,
                     use_adaptive_width=True).eval()      # threshold default 0.5
    _perturb_branches(reasoner, seed=42)   # hard rows must actually change under K branches
    torch.manual_seed(400)
    h = torch.randn(B, T, D)
    bias = _mixed_bias(B, T, n_easy)
    with torch.no_grad():
        # replicate the internal decision deterministically (same input, no grad)
        d = reasoner._triage_difficulty(h, bias)
        hard_idx = torch.nonzero(d > reasoner.adaptive_threshold).flatten()
        n_hard = hard_idx.numel()
        assert 0 < n_hard < B, f"probe input did not split the batch (n_hard={n_hard}/{B})"
        assert set(hard_idx.tolist()) == set(range(n_easy, B)), (
            f"triage misclassified: hard rows {hard_idx.tolist()}, expected {list(range(n_easy, B))}")
        out, _, _ = reasoner(h, bias)
        # easy rows: bitwise identical to the full-batch single-branch triage pass
        base, _, _ = IterativeReasoner.forward(reasoner, h, bias)
        assert torch.equal(out[:n_easy], base[:n_easy]), (
            "easy rows were rewritten -- fast path violated")
        # hard rows: rewritten by the packed K-branch pass on the subset
        assert not torch.equal(out[n_easy:], base[n_easy:]), (
            "hard rows equal the single-branch pass despite perturbed branches")
        bias_hard = bias.index_select(0, hard_idx)
        refined, _, _ = reasoner._branch_forward(h.index_select(0, hard_idx), bias_hard)
        assert torch.equal(out[hard_idx], refined), (
            "hard rows do not match the K-branch pass on the hard subset")
    print(f"[fast-path] hard subset {n_hard}/{B} (< B), easy rows bitwise-untouched, "
          f"hard rows == subset full-K pass")


# ---------------------------------------------------------------- case 5
def test_config_validation_contract():
    """Three illegal combos raise ValueError; the legal combo constructs."""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    illegal = (
        dict(use_branch_reasoner=False, use_adaptive_width=True),
        dict(use_branch_reasoner=True, use_adaptive_width=True,
             adaptive_width_metric="not_a_metric"),
        dict(use_branch_reasoner=True, use_adaptive_width=True,
             adaptive_width_threshold=0.0),
        dict(use_branch_reasoner=True, use_adaptive_width=True,
             adaptive_width_threshold=1.5),
    )
    for kw in illegal:
        try:
            tiny_config(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"config {kw} must raise ValueError")
    # legal: adaptive on top of branches; and the metric/threshold are not
    # validated while the adaptive flag is off
    tiny_config(use_branch_reasoner=True, use_adaptive_width=True,
                adaptive_width_threshold=0.5)
    tiny_config(adaptive_width_metric="bogus", adaptive_width_threshold=7.0)
    print("[config]    4 illegal combos raise ValueError, legal combos construct")


# ---------------------------------------------------------------- case 6
def _run_fwd_bwd(reasoner: IterativeReasoner, h: torch.Tensor, bias: torch.Tensor,
                 use_ckpt: bool):
    """One forward+backward on the mixed path; returns (out, ponder_loss, grads)."""
    reasoner.zero_grad(set_to_none=True)
    hin = h.clone().requires_grad_(True)
    out, ponder_loss, _ = reasoner(hin, bias, use_ckpt=use_ckpt)
    (out.square().mean() + ponder_loss).backward()
    grads = {n: p.grad.detach().clone() for n, p in reasoner.named_parameters()}
    grads["__input__"] = hin.grad.detach().clone()
    return out.detach(), ponder_loss.detach(), grads


def test_grads_and_ckpt_equivalence():
    """Mixed path: all param grads finite, input grad nonzero; ckpt on/off equal."""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    for seed in (0, 1):
        reasoner = _make(seed, use_branch_reasoner=True, n_branches=3,
                         use_adaptive_width=True).train()
        _perturb_branches(reasoner, seed=60 + seed)
        torch.manual_seed(500 + seed)
        B, T, n_easy = 4, 10, 2
        h = torch.randn(B, T, D)
        bias = _mixed_bias(B, T, n_easy)
        with torch.no_grad():   # the grad checks below need a genuinely mixed split
            d = reasoner._triage_difficulty(h, bias)
            n_hard = int((d > reasoner.adaptive_threshold).sum())
        assert 0 < n_hard < B, f"seed {seed}: batch not mixed (n_hard={n_hard}/{B})"
        out_r, pl_r, g_r = _run_fwd_bwd(reasoner, h, bias, use_ckpt=False)
        for n, g in g_r.items():
            assert g is not None, f"seed {seed}: missing grad for {n}"
            assert torch.isfinite(g).all(), f"seed {seed}: non-finite grad for {n}"
        assert g_r["__input__"].abs().sum() > 0, f"seed {seed}: input grad is all-zero"
        out_c, pl_c, g_c = _run_fwd_bwd(reasoner, h, bias, use_ckpt=True)
        assert torch.allclose(out_c, out_r, atol=1e-6), (
            f"seed {seed}: ckpt output diff {(out_c - out_r).abs().max():.3e}")
        assert torch.allclose(pl_c, pl_r, atol=1e-6), (
            f"seed {seed}: ponder_loss diff {(pl_c - pl_r).abs().max():.3e}")
        worst = 0.0
        for n, gr in g_r.items():
            gc = g_c[n]
            assert torch.allclose(gc, gr, atol=1e-6), (
                f"seed {seed}: grad mismatch for {n}, diff {(gc - gr).abs().max():.3e}")
            worst = max(worst, (gc - gr).abs().max().item())
        print(f"[grad/ckpt] seed {seed}: {len(g_r)} grads finite, input grad nonzero, "
              f"ckpt on/off equal (worst grad diff {worst:.3e})")


# ---------------------------------------------------------------- case 7
def test_adaptive_infer_used_steps_merge():
    """_adaptive_infer used_steps across the three dispatch paths:
      * all easy  -> degenerates to the base IterativeReasoner.infer (same used).
      * all hard  -> degenerates to _branch_infer (same used).
      * mixed     -> used is the sample-count-weighted merge of the two passes,
                     ((B-n_hard)*used_easy + n_hard*used_hard) / B.
    Output equality on the degenerate paths is bitwise; the mixed used matches
    the independently recomputed weighted combination."""
    if not _adaptive_available():
        print("SKIP: use_adaptive_width not yet available")
        return
    B, T, n_easy = 4, 12, 2
    reasoner = _make(0, use_branch_reasoner=True, n_branches=3,
                     use_adaptive_width=True).eval()          # threshold default 0.5
    _perturb_branches(reasoner, seed=71)
    torch.manual_seed(700)
    h = torch.randn(B, T, D)

    # --- all easy: huge halt bias -> lam ~ 1 -> entropy ~ 0 -> base infer path
    bias_easy = torch.full((B, T), 12.0)
    with torch.no_grad():
        d = reasoner._triage_difficulty(h, bias_easy)
        assert (d <= reasoner.adaptive_threshold).all(), "all-easy setup left a hard row"
        out_a, used_a = reasoner.infer(h, bias_easy)
        out_b, used_b = IterativeReasoner.infer(reasoner, h, bias_easy)
    assert torch.equal(out_a, out_b), "all-easy infer output != base infer"
    assert used_a == used_b, f"all-easy used {used_a} != base infer used {used_b}"

    # --- all hard: threshold ~0 -> everyone hard -> _branch_infer path
    hard = _make(0, use_branch_reasoner=True, n_branches=3, use_adaptive_width=True,
                 adaptive_width_threshold=1e-9).eval()
    hard.load_state_dict(reasoner.state_dict())              # same (perturbed) params
    bias0 = torch.zeros(B, T)
    with torch.no_grad():
        d = hard._triage_difficulty(h, bias0)
        assert (d > hard.adaptive_threshold).all(), "all-hard setup left an easy row"
        out_a, used_a = hard.infer(h, bias0)
        out_b, used_b = hard._branch_infer(h, bias0)
    assert torch.equal(out_a, out_b), "all-hard infer output != _branch_infer"
    assert used_a == used_b, f"all-hard used {used_a} != _branch_infer used {used_b}"

    # --- mixed: used == sample-count-weighted merge of the two passes
    bias_mixed = _mixed_bias(B, T, n_easy)
    with torch.no_grad():
        d = reasoner._triage_difficulty(h, bias_mixed)
        hard_idx = torch.nonzero(d > reasoner.adaptive_threshold).flatten()
        n_hard = hard_idx.numel()
        assert 0 < n_hard < B, f"mixed setup did not split the batch (n_hard={n_hard}/{B})"
        _, used_merged = reasoner.infer(h, bias_mixed)
        # recompute the two constituent passes exactly as _adaptive_infer does
        _, used_easy = IterativeReasoner.infer(reasoner, h, bias_mixed)
        bias_hard = bias_mixed.index_select(0, hard_idx)
        _, used_hard = reasoner._branch_infer(h.index_select(0, hard_idx), bias_hard)
    expected = ((B - n_hard) * used_easy + n_hard * used_hard) / B
    assert abs(float(used_merged) - expected) < 1e-6, (
        f"mixed used {used_merged} != weighted merge {expected}")
    print(f"[infer-used] all-easy used={used_b}, all-hard matches _branch_infer, "
          f"mixed n_hard={n_hard}/{B} used={float(used_merged):.3f} == weighted {expected:.3f}")


if __name__ == "__main__":
    test_flag_off_bitwise_equals_branch_path()
    test_all_hard_matches_full_k()
    test_zero_init_matches_single_branch()
    test_easy_fast_path_probe()
    test_config_validation_contract()
    test_grads_and_ckpt_equivalence()
    test_adaptive_infer_used_steps_merge()
    print("\nAdaptive width tests passed (any SKIP above is expected until the API lands).")
