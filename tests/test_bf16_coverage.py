"""bf16 blind-spot coverage: reasoner, retro retrieval and JEPA head under bf16.

tests/test_bf16_equiv.py + test_bf16_grad_stability.py cover RMSNorm / EpisodicMemory /
MoE, but three trained-under-autocast modules had NO bf16 test at all:

  * IterativeReasoner -- iterated residual refinement + sigmoid halting: bf16 rounding
                         compounds across ponder steps, and a bad halting distribution
                         (lam -> 0/1 saturation, non-finite ponder_loss) would silently
                         poison every training step. Checked: halting stats finite and
                         in [1, max_steps], ponder_loss finite and fp32-close, output
                         fp32-close, every grad (params + input) finite.
  * RetroRetrieval    -- the handwritten retrieval softmax now runs fp32 explicitly
                         (dtype-review item 1); this locks the bf16 surface: output
                         fp32-close, finite, grads finite. Chunk contents are given
                         well-separated per-chunk patterns so top-k neighbour picks
                         cannot flip on bf16 rounding (that would test tie-breaking,
                         not numerics).
  * PredictiveHead    -- JEPA cosine loss under bf16: value fp32-close, grads finite.

Method follows the existing files: fp32 reference runs on the SAME quantised input
(H.to(bf16).float()) so only the compute path differs; bf16 runs go through CPU
autocast with the honest module.to(bf16) fallback if a CPU-autocast op gap appears
(reported in the printed output). Tolerances 1e-2 as in test_bf16_equiv.py.

Usage:  .venv\\Scripts\\python.exe tests\\test_bf16_coverage.py
"""

from __future__ import annotations

import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.predictive_head import PredictiveHead
from newneko.modules.reasoner import IterativeReasoner
from newneko.modules.retro import RetroRetrieval

ATOL = RTOL = 1e-2   # bf16 rounding tolerance (same as test_bf16_equiv.py)


def _bf16_call(module, fn, *args):
    """Run fn(module, *args) under CPU bf16 autocast; honest .to(bf16) fallback.

    Returns (result, module_that_ran, mode). Grad checks must use the returned
    module: on fallback the grads live on the bf16 copy, not the original.
    """
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            return fn(module, *args), module, "autocast(cpu,bf16)"
    except RuntimeError as exc:   # CPU-autocast op gap -> honest fallback
        m16 = copy.deepcopy(module).to(torch.bfloat16)
        return fn(m16, *args), m16, f"module.to(bf16) fallback (autocast failed: {exc})"


def _assert_finite_grads(module, tag: str) -> int:
    n = 0
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        assert torch.isfinite(p.grad).all(), f"{tag}: non-finite grad on {name} under bf16"
        n += 1
    assert n > 0, f"{tag}: no parameter received a gradient"
    return n


def test_reasoner_bf16():
    """IterativeReasoner: bf16 halting stats / ponder_loss finite, grads finite, fp32-close."""
    torch.manual_seed(0)
    cfg = tiny_config()
    r = IterativeReasoner(cfg).train()
    h = torch.randn(2, 16, cfg.d_model)
    hq = h.to(torch.bfloat16).float()   # fp32 reference sees the same quantised values

    with torch.no_grad():
        out32, pl32, info32 = r(hq)

    h16 = h.clone().requires_grad_(True)
    r.zero_grad(set_to_none=True)
    (res, ran, mode) = _bf16_call(r, lambda m, x: m(x.to(torch.bfloat16)), h16)
    out16, pl16, info16 = res

    # halting distribution / ponder loss stay numerically sane under bf16
    assert torch.isfinite(out16.float()).all(), "reasoner output non-finite under bf16"
    assert torch.isfinite(pl16.float()).all(), "ponder_loss non-finite under bf16"
    ms = float(info16["mean_steps"])
    assert math.isfinite(ms), "mean_steps non-finite under bf16"
    assert 1.0 - 1e-4 <= ms <= cfg.max_ponder_steps + 1e-4, \
        f"bf16 halting distribution broken: mean_steps={ms} not in [1, {cfg.max_ponder_steps}]"
    assert torch.isfinite(info16["per_sample_steps"].float()).all()

    # fp32 closeness (output + ponder loss + halting mean)
    d_out = (out16.float() - out32).abs().max().item()
    d_pl = abs(pl16.float().item() - pl32.item())
    d_ms = abs(ms - float(info32["mean_steps"]))
    assert torch.allclose(out16.float(), out32, atol=ATOL, rtol=RTOL), \
        f"reasoner bf16 output diff {d_out} via {mode}"
    assert d_pl <= ATOL, f"ponder_loss bf16 diff {d_pl} via {mode}"
    assert d_ms <= 5e-2, f"mean_steps bf16 diff {d_ms} via {mode}"

    # gradient finiteness through refinement + halting + ponder loss
    (out16.float().square().mean() + pl16.float()).backward()
    n = _assert_finite_grads(ran, "reasoner")
    assert h16.grad is not None and torch.isfinite(h16.grad).all(), \
        "reasoner: non-finite input grad under bf16"
    assert h16.grad.abs().max().item() > 0, "reasoner: all-zero input grad under bf16"
    print(f"  reasoner: max|out16-out32|={d_out:.2e}  |dponder|={d_pl:.2e}  "
          f"mean_steps={ms:.3f} (|d|={d_ms:.2e})  {n} param grads finite  [{mode}]")


def test_retro_bf16():
    """RetroRetrieval: bf16 retrieval path fp32-close, output + grads finite.

    Tolerance note. This check used a 1e-2 bound while the cross-attention was
    effectively the uniform prior (measured top weight 1.2x chance): averaging ~16
    neighbour values cancelled most of their bf16 error, so the module looked more
    precise than bf16 allows. With the learnable temperature the softmax is sharp, the
    output tracks ONE retrieved value, and it inherits that value's bf16 precision
    directly -- measured 1.45x bf16 epsilon before the fix, 2.58x after, i.e. still the
    inherent precision at this output magnitude, not a regression. RETRO_ATOL is set
    from bf16 epsilon rather than inherited from ATOL so the other modules' (tighter)
    bounds are untouched.
    """
    torch.manual_seed(0)
    cfg = tiny_config()
    m = RetroRetrieval(cfg, chunk=8, top_k=2).train()
    B, T = 2, 48   # 6 chunks -> real top-k competition among strictly-earlier chunks
    # well-separated per-chunk patterns: summary-score gaps >> bf16 rounding, so the
    # top-k picks are identical in both precisions and we compare numerics, not ties
    base = torch.randn(T // 8, cfg.d_model).repeat_interleave(8, dim=0)   # (T, D)
    H = base.unsqueeze(0) + 0.3 * torch.randn(B, T, cfg.d_model)
    hq = H.to(torch.bfloat16).float()

    with torch.no_grad():
        ref = m(hq)                                        # fp32 reference

    h16 = H.clone().requires_grad_(True)
    m.zero_grad(set_to_none=True)
    (out, ran, mode) = _bf16_call(m, lambda mm, x: mm(x.to(torch.bfloat16)), h16)
    assert out.dtype == torch.bfloat16, f"retro returned {out.dtype} for bf16 input"
    assert torch.isfinite(out.float()).all(), "retro output non-finite under bf16"
    diff = (out.float() - ref).abs().max().item()
    # bound = a few bf16 ulps at this output magnitude (bf16 has 8 mantissa bits)
    retro_atol = 8 * (2 ** -8) * max(ref.abs().max().item(), 1.0)
    assert diff <= retro_atol, (
        f"retro bf16 diff {diff} exceeds {retro_atol:.4f} "
        f"(= 8 bf16 ulps at |out|max={ref.abs().max().item():.2f}) via {mode}")

    out.float().square().mean().backward()
    n = _assert_finite_grads(ran, "retro")
    assert h16.grad is not None and torch.isfinite(h16.grad).all(), \
        "retro: non-finite input grad under bf16"
    assert h16.grad.abs().max().item() > 0, "retro: all-zero input grad under bf16"
    print(f"  retro: max|bf16-fp32| = {diff:.2e}  {n} param grads finite  [{mode}]")


def test_jepa_bf16():
    """PredictiveHead.jepa_loss: bf16 value fp32-close, grads finite."""
    torch.manual_seed(0)
    cfg = tiny_config()   # jepa_weight=0.1 default -> predictor is allocated
    head = PredictiveHead(cfg).train()
    assert head.predictor is not None, "tiny_config no longer enables JEPA?"
    h = torch.randn(2, 16, cfg.d_model)
    hq = h.to(torch.bfloat16).float()

    with torch.no_grad():
        ref = head.jepa_loss(hq)                           # fp32 reference

    h16 = h.clone().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    (loss, ran, mode) = _bf16_call(head, lambda m, x: m.jepa_loss(x.to(torch.bfloat16)), h16)
    assert torch.isfinite(loss.float()).all(), "jepa_loss non-finite under bf16"
    diff = abs(loss.float().item() - ref.item())
    assert diff <= ATOL + RTOL * abs(ref.item()), \
        f"jepa_loss bf16 diff {diff} (bf16={loss.float().item():.6f} fp32={ref.item():.6f}) via {mode}"

    loss.float().backward()
    n = _assert_finite_grads(ran, "jepa")   # predictor params (lm_head untouched by jepa_loss)
    assert h16.grad is not None and torch.isfinite(h16.grad).all(), \
        "jepa: non-finite input grad under bf16"
    assert h16.grad.abs().max().item() > 0, "jepa: all-zero input grad under bf16"
    print(f"  jepa_loss: bf16={loss.float().item():.6f} fp32={ref.item():.6f} "
          f"|diff|={diff:.2e}  {n} param grads finite  [{mode}]")


def main():
    print("IterativeReasoner bf16 (halting / ponder_loss / grads / fp32-closeness):")
    test_reasoner_bf16()
    print("\nRetroRetrieval bf16 (retrieval path fp32-closeness + grads):")
    test_retro_bf16()
    print("\nPredictiveHead JEPA bf16 (loss fp32-closeness + grads):")
    test_jepa_bf16()
    print("\nreasoner / retro / JEPA bf16 paths finite, grad-safe and fp32-close. PASS")


if __name__ == "__main__":
    main()
