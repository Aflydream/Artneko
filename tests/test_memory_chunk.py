"""Verify the chunk-parallel gated multi-head delta rule == the sequential delta rule.

If these match, the fast path is provably correct and we can trust it for training
and long-context runs. We stress:
  * several head counts (single- and multi-head),
  * the forget gate ON (with *randomised* decay so the cumulative decay spans its range)
    and OFF (pure multi-head delta),
  * the phase clock ON and OFF,
  * narrow keys (mem_key_dim < value head dim),
  * the log-space scan under *aggressive* forgetting with a *large* chunk
    (decay_min=0.01, chunk=64 -> 0.01**64 = 1e-128, which would annihilate any
    formulation that divides by the cumulative product; log space must survive),
  * sequence lengths that are NOT multiples of the chunk size (exercises padding).

Usage:  .venv\\Scripts\\python.exe tests\\test_memory_chunk.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.memory import EpisodicMemory


def _stress_gates(mem: EpisodicMemory) -> None:
    """Push the forget gate and phase clock away from their inits so both really vary."""
    with torch.no_grad():
        mem.decay_proj.weight.normal_(0.0, 1.5)
        mem.decay_proj.bias.normal_(0.0, 1.0)
        mem.decay_bias.uniform_(-1.0, 3.0)
        if mem.use_phase:
            mem.phase_proj.weight.normal_(0.0, 1.5)
            mem.phase_proj.bias.normal_(0.0, 1.0)
            mem.phase_base.uniform_(0.0, 2.0)
            # randomise the gain (init is 1.0) so the data-dependent branch of the clock
            # varies across heads and is exercised by the equivalence check too.
            mem.phase_gain.uniform_(0.25, 1.75)


def _check(mem: EpisodicMemory, tag: str, chunk: int = 8, lengths=(7, 8, 16, 50)) -> float:
    mem = mem.eval()
    mem.chunk = chunk
    worst = 0.0
    # default budget -> one big group (exercises the Hillis-Steele scan across many chunks);
    # tiny budget -> grp=2 (exercises the state hand-off across multiple groups).
    tiny = 2 * 3 * mem.n_heads * chunk * chunk
    for budget, btag in ((32_000_000, "1grp"), (tiny, "multi")):
        mem.scan_budget = budget
        for T in lengths:
            H = torch.randn(3, T, mem.d_model)
            with torch.no_grad():
                fast = mem.forward(H)
                slow = mem._forward_seq(H)
            max_diff = (fast - slow).abs().max().item()
            worst = max(worst, max_diff)
            assert torch.isfinite(fast).all(), f"{tag}/{btag}: non-finite output at T={T}"
            assert torch.allclose(fast, slow, atol=1e-4, rtol=1e-4), \
                f"{tag}/{btag}: mismatch T={T}: {max_diff}"
    print(f"  [{tag}] chunk={chunk:<3d} worst max|chunked-seq| = {worst:.2e}")
    return worst


def _mem(**over) -> EpisodicMemory:
    m = EpisodicMemory(tiny_config(d_model=64, n_heads=4, **over))
    _stress_gates(m)
    return m


def main():
    torch.manual_seed(0)
    worst = 0.0

    # --- core cross product: heads x phase x forget ---
    for heads in (1, 4, 8):
        for phase in (False, True):
            ptag = "ph=on " if phase else "ph=off"
            for fg in (False, True):
                ftag = "fg=on " if fg else "fg=off"
                m = _mem(mem_heads=heads, mem_phase=phase, mem_use_forget_gate=fg)
                worst = max(worst, _check(m, f"h={heads} {ftag} {ptag}"))

    # --- narrow keys (key dim decoupled from value dim) ---
    worst = max(worst, _check(_mem(mem_heads=4, mem_key_dim=8), "narrow keys kd=8    "))
    worst = max(worst, _check(_mem(mem_heads=8, mem_key_dim=2), "narrow keys kd=2    "))

    # --- log-space stress: aggressive forgetting with a large chunk ---
    # 0.01**64 = 1e-128: any 1/gamma formulation underflows fp32 here.
    for chunk in (32, 64, 128):
        m = _mem(mem_heads=4, mem_decay_min=0.01)
        worst = max(worst, _check(m, f"decay_min=0.01      ", chunk=chunk,
                                  lengths=(chunk - 1, chunk, 2 * chunk + 5)))

    print(f"\nGated multi-head phase-addressed log-space chunk scan matches the sequential "
          f"reference (worst |diff| = {worst:.2e}). PASS")


if __name__ == "__main__":
    main()
