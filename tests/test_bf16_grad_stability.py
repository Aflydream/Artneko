"""bf16 gradient stability for EpisodicMemory + scan-path (in-place vs cat) parity lock.

Three things must hold after the M1 scan-buffer preallocation:

  1. bf16 surface, forward+backward: feeding a bf16 input (the module's real bf16
     surface -- the scan itself force-disables autocast and runs fp32, see
     tests/test_bf16_equiv.py for why) under torch.autocast produces FINITE gradients
     on every parameter and on the inputs. A single Inf/NaN here would poison training
     (train.py only *skips* non-finite steps, it cannot fix a systematically bad path).

  2. bf16 gradients point the same way as fp32 gradients: per-parameter cosine
     similarity between the bf16-input run and an fp32 run **on the same quantised
     input values** must stay high. bf16 only perturbs the input quantisation and the
     final output cast, so direction must survive (cosine >= 0.98).

  3. Scan-path parity regression lock: the M1 no-grad path (preallocated buffers +
     narrow/copy_ in-place suffix writes) must match the autograd path (torch.cat)
     BITWISE on the same weights/input -- both suffix updates use only old values and
     identical kernels, so any nonzero diff means the rewrite broke the scan.

Usage:  .venv\\Scripts\\python.exe tests\\test_bf16_grad_stability.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.memory import EpisodicMemory

COS_MIN = 0.98   # bf16 input quantisation is ~0.4% relative; direction must survive


def _mem(**over) -> EpisodicMemory:
    # small chunk -> several chunks at T=24, so the Hillis-Steele scan (and its
    # backward) is exercised; phase clock + forget gate ON = every gate gets a grad.
    base = dict(mem_chunk=8, mem_phase=True, mem_use_forget_gate=True)
    base.update(over)
    return EpisodicMemory(tiny_config(**base))


def _grads(mem: EpisodicMemory, H: torch.Tensor, sal: torch.Tensor, bf16: bool):
    """One forward+backward; returns (param-name -> grad clone, H.grad, sal.grad)."""
    mem.zero_grad(set_to_none=True)
    Hi = H.detach().clone().requires_grad_(True)
    si = sal.detach().clone().requires_grad_(True)
    if bf16:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = mem(Hi.to(torch.bfloat16), si)
    else:
        out = mem(Hi, si)
    out.float().square().mean().backward()
    g = {n: p.grad.detach().clone() for n, p in mem.named_parameters() if p.grad is not None}
    return g, Hi.grad.detach().clone(), si.grad.detach().clone()


def test_bf16_grad_finite():
    """bf16 autocast forward+backward: every grad (params + inputs) is finite."""
    torch.manual_seed(0)
    mem = _mem().train()
    H = torch.randn(2, 24, mem.d_model)
    sal = torch.rand(2, 24)
    g16, gH, gs = _grads(mem, H, sal, bf16=True)
    assert len(g16) > 0, "no gradients at all?"
    for name, g in g16.items():
        assert torch.isfinite(g).all(), f"{name}: non-finite grad under bf16"
    for tag, g in (("input H", gH), ("salience", gs)):
        assert torch.isfinite(g).all(), f"{tag}: non-finite grad under bf16"
        assert g.abs().max().item() > 0, f"{tag}: all-zero grad under bf16"
    print(f"  {len(g16)} param grads + input/salience grads all finite under bf16 autocast")


def test_bf16_vs_fp32_grad_direction():
    """bf16-run grads vs fp32 grads on the SAME quantised input: cosine >= 0.98."""
    torch.manual_seed(1)
    mem = _mem().train()
    H = torch.randn(2, 24, mem.d_model)
    # fp32 reference sees the same quantised values, isolating the compute-path effect
    Hq = H.to(torch.bfloat16).float()
    sal = torch.rand(2, 24)
    g16, _, _ = _grads(mem, H, sal, bf16=True)
    g32, _, _ = _grads(mem, Hq, sal, bf16=False)
    assert g16.keys() == g32.keys(), "bf16/fp32 runs produced grads for different params"
    worst, worst_name = 1.0, ""
    for name in g32:
        a, b = g16[name].flatten().float(), g32[name].flatten()
        if b.norm() < 1e-12:   # degenerate direction -- nothing to compare
            continue
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        if cos < worst:
            worst, worst_name = cos, name
        assert cos >= COS_MIN, f"{name}: bf16/fp32 grad direction diverged (cos={cos:.4f})"
    print(f"  grad direction bf16 vs fp32: worst cosine = {worst:.4f} ({worst_name})")


def test_scan_paths_bitwise_equal():
    """M1 lock: no-grad in-place scan == autograd cat scan, bitwise, incl. multi-group."""
    torch.manual_seed(2)
    mem = _mem().eval()
    for T in (24, 50):
        H = torch.randn(2, T, mem.d_model)
        sal = torch.rand(2, T)
        # tiny budget -> several groups (state hand-off), default -> one big group
        for budget in (32_000_000, 2 * mem.n_heads * mem.chunk * mem.chunk * 2):
            mem.scan_budget = budget
            with torch.no_grad():
                fast = mem(H, sal)                 # in-place preallocated path
            ref = mem(H.requires_grad_(True), sal) # grads required -> cat path
            diff = (fast - ref.detach()).abs().max().item()
            assert diff == 0.0, \
                f"T={T} budget={budget}: in-place scan != cat scan (max|diff|={diff:.2e})"
        H.requires_grad_(False)
    print("  no-grad in-place scan == autograd cat scan: bitwise identical (diff = 0)")


def main():
    print("EpisodicMemory bf16 grad finiteness (autocast forward+backward):")
    test_bf16_grad_finite()
    print("\nbf16 vs fp32 gradient direction (same quantised input):")
    test_bf16_vs_fp32_grad_direction()
    print("\nScan-path parity (M1 in-place buffers vs cat, bitwise):")
    test_scan_paths_bitwise_equal()
    print("\nbf16 memory gradients finite & fp32-aligned; scan paths bitwise equal. PASS")


if __name__ == "__main__":
    main()
