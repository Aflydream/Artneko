"""FMM (frequency-multiplexed memory) gate: default-off unchanged + on-path chunk==seq + active.

``mem_fmm`` adds an EXTRA absolute content-driven band rotation to q,k in ``_proj_heads`` (a learnable
capacity axis that separates same-content keys occurring in different contexts). This gate locks:
  1. default (mem_fmm=False) builds NO FMM params and leaves the scan path untouched (the 5.59e-6
     bound is covered by test_memory_chunk; here we assert the params are simply absent);
  2. on-path correctness: with mem_fmm=True the chunk-parallel ``forward`` equals the sequential
     reference ``_forward_seq`` -- the FMM rotation is applied before the scan, so the same oracle
     that locks the delta math also locks FMM integration;
  3. the band is actually active: toggling FMM changes the output (not a silent no-op).

Usage:  .venv\\Scripts\\python.exe tests\\test_fmm_read.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import NewnekoConfig
from newneko.modules.memory import EpisodicMemory


def _mem(fmm, seed=0, **over):
    torch.manual_seed(seed)
    kw = dict(vocab_size=256, d_model=64, n_heads=4, mem_heads=4, mem_key_dim=8,
              mem_chunk=16, mem_phase=True, mem_use_forget_gate=True,
              mem_dual_value=True, max_seq_len=512, mem_fmm=fmm)
    kw.update(over)
    return EpisodicMemory(NewnekoConfig(**kw)).eval()


def test_default_off_builds_no_fmm():
    m = _mem(False)
    assert m.use_fmm is False and not hasattr(m, "fmm_proj"), "FMM params built when mem_fmm=False"
    print("[fmm] default off: no FMM params, scan path unchanged  OK")


def test_fmm_on_chunk_equals_seq():
    """The FMM rotation sits before the scan, so chunk-parallel == sequential reference (oracle)."""
    for seed in (1, 2):
        m = _mem(True, seed=seed)
        torch.manual_seed(seed + 10)
        H = torch.randn(2, 96, 64)
        with torch.no_grad():
            diff = float((m.forward(H) - m._forward_seq(H)).abs().max())
        assert diff < 1e-4, f"FMM on: chunk != seq, max|diff|={diff:.2e}"
        print(f"[fmm] on: chunk==seq (seed={seed}) max|diff|={diff:.2e}  OK")


def test_fmm_is_active():
    """Toggling FMM on the same weights must change the output (band is not a silent no-op)."""
    m = _mem(True, seed=3)
    torch.manual_seed(4)
    H = torch.randn(2, 64, 64)
    with torch.no_grad():
        out_on = m.forward(H)
        m.use_fmm = False
        out_off = m.forward(H)
        m.use_fmm = True
    diff = float((out_on - out_off).abs().max())
    assert diff > 1e-3, f"FMM on did not change output (diff={diff:.2e}) -- band inactive?"
    print(f"[fmm] on vs off (same weights) differ by {diff:.2e} (band active)  OK")


def test_fmm_finite_and_shape():
    m = _mem(True, seed=5)
    H = torch.randn(1, 128, 64)
    with torch.no_grad():
        out = m.forward(H)
    assert out.shape == (1, 128, 64) and torch.isfinite(out).all()
    print("[fmm] on: output finite with correct shape  OK")


if __name__ == "__main__":
    test_default_off_builds_no_fmm()
    test_fmm_on_chunk_equals_seq()
    test_fmm_is_active()
    test_fmm_finite_and_shape()
    print("\nFMM read: default-off unchanged + on-path chunk==seq + band active. PASS")
