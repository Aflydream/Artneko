"""The decay-matrix factorisation must not change the answer, on EITHER path.

``_chunk_scan_core`` needs the strictly-causal decay matrix Rm[i,j] = exp(L_{i-1} - L_j)
only inside ``tril(Rm * (X @ Kc^T), -1)``. On that strict lower triangle Rm is rank-1 in
log space, so it factorises into per-token scalings of the two operands and the (N,C,C)
tensor never has to exist. Two things gate that rewrite:

  * ``_decay_factorable`` -- a NUMERICAL bound. The factored form takes bare exponentials
    where the original took a difference of logs, so it can under/overflow. Guarded by a
    static worst-case span (C/2)*(-log decay_min) < 80.
  * ``factor_min_elems``  -- a PERFORMANCE gate. Measured, the rewrite only pays once the
    (N,C,C) working set leaves L2; below that it is a small regression.

Because the performance gate is on by default, ordinary small-T tests exercise only the
FALLBACK path -- so test_memory_chunk passing says nothing about the factored one. This
file forces each path explicitly and checks both against the sequential reference, and
against each other.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import NewnekoConfig
from newneko.modules.memory import EpisodicMemory


def _mem(**kw) -> EpisodicMemory:
    cfg = NewnekoConfig(d_model=64, n_heads=4, mem_heads=4, max_seq_len=2048, **kw)
    torch.manual_seed(0)
    return EpisodicMemory(cfg).eval()


def both_paths_match_sequential() -> float:
    """Force each path on the same weights/input; compare to the O(T) sequential reference."""
    worst = 0.0
    print(f"  {'config':<34} {'factored-seq':>13} {'fallback-seq':>13} {'fac-fallback':>13}")
    for chunk in (8, 16, 32, 64):
        for decay_min, fg in ((0.5, True), (0.5, False), (0.9, True), (0.1, True)):
            mem = _mem(mem_chunk=chunk, mem_decay_min=decay_min, mem_use_forget_gate=fg)
            if not mem._decay_factorable:
                continue                      # numerically out of range: no factored path exists
            torch.manual_seed(1)
            H = torch.randn(2, 97, 64)        # 97 = deliberately not a multiple of any chunk
            with torch.no_grad():
                ref = mem._forward_seq(H)
                mem.factor_min_elems = 0                    # force factored
                fac = mem(H)
                mem.factor_min_elems = 10 ** 15             # force fallback
                fal = mem(H)
            d_fac = float((fac - ref).abs().max())
            d_fal = float((fal - ref).abs().max())
            d_ab = float((fac - fal).abs().max())
            worst = max(worst, d_fac, d_fal, d_ab)
            name = f"C={chunk} decay_min={decay_min} fg={'on' if fg else 'off'}"
            print(f"  {name:<34} {d_fac:>13.2e} {d_fal:>13.2e} {d_ab:>13.2e}")
            assert d_fac < 1e-4, f"factored path diverged from sequential: {d_fac:.2e} ({name})"
            assert d_ab < 1e-4, f"factored and fallback paths disagree: {d_ab:.2e} ({name})"
    return worst


def guard_rejects_unsafe_spans() -> None:
    """The numerical guard must actually fire where a bare exponential would break."""
    cases = [(0.5, 64, True), (0.5, 128, True), (0.5, 256, False),
             (0.01, 32, True), (0.01, 64, False), (0.01, 128, False)]
    for decay_min, chunk, expect in cases:
        mem = _mem(mem_chunk=chunk, mem_decay_min=decay_min)
        got = mem._decay_factorable
        assert got == expect, (
            f"decay_min={decay_min} chunk={chunk}: expected factorable={expect}, got {got} "
            f"(span={mem._decay_span:.1f})")
        print(f"  decay_min={decay_min:<5} C={chunk:<4} span={mem._decay_span:>6.1f} "
              f"-> factorable={got}")


def unsafe_span_still_correct() -> None:
    """A config the guard rejects must still be CORRECT (via the fallback), not just skipped."""
    mem = _mem(mem_chunk=64, mem_decay_min=0.01)
    assert not mem._decay_factorable
    torch.manual_seed(2)
    H = torch.randn(2, 97, 64)
    with torch.no_grad():
        d = float((mem(H) - mem._forward_seq(H)).abs().max())
    print(f"  guard-rejected config (decay_min=0.01, C=64): max|chunk-seq| = {d:.2e}")
    assert d < 1e-4, f"fallback path wrong on a guard-rejected config: {d:.2e}"


def main() -> None:
    print("1. numerical guard fires exactly where the span demands it")
    guard_rejects_unsafe_spans()
    print("\n2. both paths agree with the sequential reference and with each other")
    worst = both_paths_match_sequential()
    print("\n3. a guard-rejected config is still correct on the fallback")
    unsafe_span_still_correct()
    print(f"\nDecay factorisation is answer-preserving on both paths "
          f"(worst |diff| = {worst:.2e}). PASS")


if __name__ == "__main__":
    main()
