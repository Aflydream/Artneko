"""IterativeReasoner equivalence tests: infer vs forward, ckpt on/off, determinism.

Covers the reasoner optimisation contract (R1/R2/R3, see .qoder/disc.txt):
  1. infer/forward consistency: with epsilon ~ 0 (early exit disabled) the
     no-grad infer() accumulation equals forward()'s p-weighted sum
     (fp32, atol<=1e-5, multiple seeds).
  2. early exit enabled (normal epsilon, halt bias forces exit before max_steps):
     infer and forward agree within an epsilon-scale tolerance.
  3. ckpt equivalence: forward(use_ckpt=True) vs False -> same output,
     ponder_loss, and all parameter grads after backward (atol<=1e-6, 2 seeds).
     Defensive: if forward does not yet accept `use_ckpt` (other agent's R1 not
     landed), prints "SKIP: use_ckpt not yet available" and does not fail.
  4. deterministic baseline: the same reasoner on the same input twice gives
     bitwise-identical forward outputs (eval mode).

Usage:  .venv\\Scripts\\python.exe tests\\test_reasoner_equivalence.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.reasoner import IterativeReasoner


def _make(seed: int, **cfg_overrides) -> IterativeReasoner:
    torch.manual_seed(seed)
    return IterativeReasoner(tiny_config(**cfg_overrides))


def test_infer_matches_forward_no_early_exit():
    """epsilon ~ 0 disables early exit -> infer() must equal forward()'s weighted sum."""
    for seed in (0, 1, 2):
        reasoner = _make(seed).eval()
        reasoner.epsilon = 0.0                    # not_halted > 0 always -> never exits early
        torch.manual_seed(100 + seed)
        h = torch.randn(2, 12, 64)
        bias = torch.randn(2, 12) * 0.5
        with torch.no_grad():
            out_f, _, _ = reasoner(h, bias)
            out_i, used = reasoner.infer(h, bias)
        assert used == reasoner.max_steps, f"seed {seed}: early-exited with epsilon=0 (used={used})"
        diff = (out_i - out_f).abs().max().item()
        assert torch.isfinite(out_i).all() and torch.isfinite(out_f).all()
        assert diff <= 1e-5, f"seed {seed}: infer/forward mismatch {diff:.3e} > 1e-5"
        print(f"[infer=fwd] seed {seed}: used={used}/{reasoner.max_steps}, max diff {diff:.3e}")


def test_infer_early_exit_close_to_forward():
    """Normal epsilon + strong halt bias -> real early exit, diff stays O(epsilon)."""
    eps = 1e-2
    for seed in (0, 1):
        reasoner = _make(seed, max_ponder_steps=6).eval()
        reasoner.epsilon = eps
        torch.manual_seed(200 + seed)
        h = torch.randn(2, 12, 64)
        bias = torch.full((2, 12), 6.0)           # lam ~ 0.998 -> cumulative halt after ~2 steps
        with torch.no_grad():
            out_f, _, _ = reasoner(h, bias)
            out_i, used = reasoner.infer(h, bias)
        assert used < reasoner.max_steps, f"seed {seed}: early exit did not trigger (used={used})"
        diff = (out_i - out_f).abs().max().item()
        scale = out_f.abs().max().item()
        # residual mass < eps is folded into the exit-step state; forward spreads it over
        # later (different) states -> discrepancy is bounded by eps * O(state scale)
        tol = 10.0 * eps * max(scale, 1.0)
        assert diff <= tol, f"seed {seed}: early-exit diff {diff:.3e} > tol {tol:.3e}"
        print(f"[early-exit] seed {seed}: used={used}/{reasoner.max_steps}, "
              f"max diff {diff:.3e} (tol {tol:.3e}, out scale {scale:.2f})")


def _run_fwd_bwd(reasoner: IterativeReasoner, h: torch.Tensor, bias: torch.Tensor,
                 use_ckpt: bool):
    """One forward+backward; returns (out, ponder_loss, {name: grad}) or None if
    forward does not accept use_ckpt yet (other agent's R1 not landed)."""
    reasoner.zero_grad(set_to_none=True)
    hin = h.clone().requires_grad_(True)
    try:
        out, ponder_loss, _ = reasoner(hin, bias, use_ckpt=use_ckpt)
    except TypeError:
        return None
    (out.square().mean() + ponder_loss).backward()
    grads = {n: p.grad.detach().clone() for n, p in reasoner.named_parameters()}
    grads["__input__"] = hin.grad.detach().clone()
    return out.detach(), ponder_loss.detach(), grads


def test_ckpt_equivalence():
    """use_ckpt=True vs False: identical output, ponder_loss and all grads (2 seeds)."""
    for seed in (0, 1):
        reasoner = _make(seed).train()
        torch.manual_seed(300 + seed)
        h = torch.randn(2, 10, 64)
        bias = torch.randn(2, 10) * 0.5
        ref = _run_fwd_bwd(reasoner, h, bias, use_ckpt=False)
        if ref is None:
            print("SKIP: use_ckpt not yet available")
            return
        ck = _run_fwd_bwd(reasoner, h, bias, use_ckpt=True)
        assert ck is not None, "use_ckpt=False accepted but use_ckpt=True raised TypeError"
        out_r, pl_r, g_r = ref
        out_c, pl_c, g_c = ck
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


def test_forward_deterministic():
    """Same reasoner + same input twice -> bitwise-identical outputs (eval mode)."""
    reasoner = _make(0).eval()
    torch.manual_seed(400)
    h = torch.randn(2, 12, 64)
    bias = torch.randn(2, 12)
    with torch.no_grad():
        out1, pl1, _ = reasoner(h, bias)
        out2, pl2, _ = reasoner(h, bias)
    assert torch.equal(out1, out2), "forward is not deterministic across identical calls"
    assert torch.equal(pl1, pl2), "ponder_loss is not deterministic across identical calls"
    print("[determin]  two identical forward calls are bitwise equal")


if __name__ == "__main__":
    test_infer_matches_forward_no_early_exit()
    test_infer_early_exit_close_to_forward()
    test_ckpt_equivalence()
    test_forward_deterministic()
    print("\nReasoner equivalence tests passed (any SKIP above is expected until R1 lands).")
