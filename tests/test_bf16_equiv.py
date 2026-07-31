"""bf16 numeric-path checks: memory + MoE wide-tolerance equivalence, RMSNorm dtype lock.

Stage A fixed RMSNorm to ``(norm * self.weight).to(dtype)`` so bf16 inputs yield bf16
outputs again. This file (1) regression-locks that dtype contract and (2) checks the two
heavy compute modules keep their fp32 semantics within bf16 rounding:

  * RMSNorm        -- bf16 in -> bf16 out, fp32 in -> fp32 out; values match the fp32
                      reference within bf16 tolerance.
  * EpisodicMemory -- NOTE on method: the chunk scan internally *disables* autocast and
                      runs fp32 (the triangular solve is numerically sensitive), so
                      wrapping the call in torch.autocast would be a no-op. The module's
                      real bf16 surface is a bf16 input tensor (input quantisation +
                      the final ``.to(in_dtype)`` cast), so we feed ``H.to(bf16)``
                      directly and compare against the fp32 forward.
  * MoEFeedForward -- forward under ``torch.autocast('cpu', torch.bfloat16)`` vs the
                      fp32 forward. If a CPU-autocast op gap breaks that path we fall
                      back to casting module + input to bf16 outright, and say so in
                      the printed output (honest reporting of which mode actually ran).

Tolerances are 1e-2 (bf16 keeps ~8 mantissa bits -> ~0.4% relative rounding; anything
past ~5e-2 would be suspicious and must be reported, not papered over).

Usage:  .venv\\Scripts\\python.exe tests\\test_bf16_equiv.py
"""

from __future__ import annotations

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.common import RMSNorm
from newneko.modules.encoder import MoEFeedForward
from newneko.modules.memory import EpisodicMemory

ATOL = RTOL = 1e-2   # bf16 rounding tolerance


def test_rmsnorm_dtype_and_values():
    """Regression lock for the stage-A fix: bf16 in -> bf16 out (used to come back fp32)."""
    torch.manual_seed(0)
    rn = RMSNorm(64)
    with torch.no_grad():
        rn.weight.normal_(1.0, 0.5)   # non-trivial weight so the weight-mul path is exercised

    x32 = torch.randn(2, 5, 64) * 3.0
    y32 = rn(x32)
    assert y32.dtype == torch.float32, f"fp32 in -> {y32.dtype} out"

    x16 = x32.to(torch.bfloat16)
    y16 = rn(x16)
    assert y16.dtype == torch.bfloat16, \
        f"bf16 in -> {y16.dtype} out (stage-A RMSNorm dtype fix regressed!)"
    # value check vs the fp32 path run on the SAME quantised values
    ref = rn(x16.float())
    diff = (y16.float() - ref).abs().max().item()
    assert torch.isfinite(y16.float()).all()
    assert torch.allclose(y16.float(), ref, atol=ATOL, rtol=RTOL), f"RMSNorm bf16 diff {diff}"
    print(f"  RMSNorm: bf16->bf16 / fp32->fp32 dtype OK, max|bf16-fp32ref| = {diff:.2e}")


def test_memory_bf16_input():
    """bf16 input through the chunked delta scan stays close to the fp32 forward."""
    torch.manual_seed(0)
    # small chunk -> several chunks at T=24, so the Hillis-Steele scan path is exercised
    mem = EpisodicMemory(tiny_config(mem_chunk=8)).eval()
    H = torch.randn(2, 24, mem.d_model)
    sal = torch.rand(2, 24)
    with torch.no_grad():
        ref = mem(H, sal)                                          # fp32 reference
        out = mem(H.to(torch.bfloat16), sal.to(torch.bfloat16))    # bf16 in -> bf16 out
    assert out.dtype == torch.bfloat16, f"memory returned {out.dtype} for bf16 input"
    assert torch.isfinite(out.float()).all()
    diff = (out.float() - ref).abs().max().item()
    assert torch.allclose(out.float(), ref, atol=ATOL, rtol=RTOL), f"memory bf16 diff {diff}"
    print(f"  EpisodicMemory: bf16 input, max|bf16-fp32| = {diff:.2e} (out dtype bf16 OK)")


def test_moe_bf16():
    """MoE under CPU bf16 autocast (or full-bf16 fallback) vs its fp32 forward."""
    torch.manual_seed(0)
    for E, k in ((4, 2), (8, 2)):
        cfg = tiny_config(n_experts=E, moe_top_k=k)
        moe = MoEFeedForward(cfg).eval()
        x = torch.randn(2, 24, cfg.d_model)
        with torch.no_grad():
            ref, _ = moe(x)
            try:
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    out, _ = moe(x)
                mode = "autocast(cpu,bf16)"
            except RuntimeError as exc:   # CPU-autocast op gap -> honest fallback
                moe16 = copy.deepcopy(moe).to(torch.bfloat16)
                out, _ = moe16(x.to(torch.bfloat16))
                mode = f"module.to(bf16) fallback (autocast failed: {exc})"
        out = out.float()
        assert torch.isfinite(out).all()
        diff = (out - ref).abs().max().item()
        assert torch.allclose(out, ref, atol=ATOL, rtol=RTOL), \
            f"MoE E={E} k={k} bf16 diff {diff} via {mode}"
        print(f"  MoE E={E} top_k={k}: max|bf16-fp32| = {diff:.2e}  [{mode}]")


def main():
    print("RMSNorm dtype regression (stage-A fix):")
    test_rmsnorm_dtype_and_values()
    print("\nEpisodicMemory bf16 vs fp32 (direct bf16 input; scan itself is fp32-forced):")
    test_memory_bf16_input()
    print("\nMoEFeedForward bf16 vs fp32:")
    test_moe_bf16()
    print("\nbf16 paths match fp32 within bf16 tolerance; RMSNorm dtype contract holds. PASS")


if __name__ == "__main__":
    main()
