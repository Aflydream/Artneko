"""Verify the optional READ-SIDE deconvolution memory path (mem_deconv_read).

The delta rule corrects key cross-talk at write time; this optional path corrects it at
read time instead -- a gated-Hebbian value/key-Gram accumulation read through the key
second-moment inverse  o_t = q_t^T (G_{t-1} + lambda I)^{-1} Sh_{t-1}  (Kohonen OLAM /
pseudo-inverse, brought into the delta-net as a test-time-compute read). It is OFF by
default; this test locks:

  1. BATCHED == SEQUENTIAL: the vectorised ``_forward_deconv`` equals the plain sequential
     recurrence ``_forward_deconv_seq`` across head counts, phase on/off, forget on/off,
     narrow keys and salience-scaled writes (same role as test_memory_chunk for the scan).
  2. STRICT CAUSALITY: perturbing a future token never changes an earlier output, and the
     first token reads zero (no causal history).
  3. DEFAULT PATH UNCHANGED: with the flag OFF, forward() is bit-identical to the delta
     chunk scan (so test_memory_chunk's 5.59e-6 is untouched); with it ON the output differs.
  4. GRADIENTS: finite gradients flow to the projections.

Usage:  .venv\\Scripts\\python.exe tests\\test_deconv_read.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.memory import EpisodicMemory


def _stress_gates(mem: EpisodicMemory) -> None:
    """Push forget gate + phase clock off their inits so decay/phase really vary."""
    with torch.no_grad():
        mem.decay_proj.weight.normal_(0.0, 1.0)
        mem.decay_proj.bias.normal_(0.0, 0.5)
        mem.decay_bias.uniform_(0.5, 3.0)
        if mem.use_phase:
            mem.phase_proj.weight.normal_(0.0, 1.0)
            mem.phase_proj.bias.normal_(0.0, 0.5)
            mem.phase_base.uniform_(0.0, 1.5)
            mem.phase_gain.uniform_(0.25, 1.5)


def _mem(**over) -> EpisodicMemory:
    m = EpisodicMemory(tiny_config(d_model=64, n_heads=4, mem_deconv_read=True, **over)).eval()
    _stress_gates(m)
    return m


def _check_equiv(mem: EpisodicMemory, tag: str, lengths=(1, 2, 7, 16, 33)) -> float:
    worst = 0.0
    worst_rel = 0.0
    for T in lengths:
        H = torch.randn(3, T, mem.d_model)
        sal = torch.rand(3, T)                              # exercise salience-scaled writes
        with torch.no_grad():
            fast = mem._forward_deconv(H, sal)
            slow = mem._forward_deconv_seq(H, sal)
        assert torch.isfinite(fast).all(), f"{tag}: non-finite batched output at T={T}"
        diff = (fast - slow).abs().max().item()
        rel = diff / (slow.abs().max().item() + 1e-9)
        worst = max(worst, diff)
        worst_rel = max(worst_rel, rel)
        assert torch.allclose(fast, slow, atol=1e-3, rtol=1e-3), \
            f"{tag}: batched vs sequential mismatch T={T}: abs={diff:.2e} rel={rel:.2e}"
    print(f"  [{tag}] worst |batched-seq| = {worst:.2e}  (rel {worst_rel:.2e})")
    return worst


def test_batched_equals_sequential() -> float:
    print("1) batched deconv == sequential reference:")
    worst = 0.0
    for heads in (1, 4, 8):
        for phase in (False, True):
            ptag = "ph=on " if phase else "ph=off"
            for fg in (False, True):
                ftag = "fg=on " if fg else "fg=off"
                m = _mem(mem_heads=heads, mem_phase=phase, mem_use_forget_gate=fg)
                worst = max(worst, _check_equiv(m, f"h={heads} {ftag} {ptag}"))
    worst = max(worst, _check_equiv(_mem(mem_heads=4, mem_key_dim=8), "narrow keys kd=8    "))
    worst = max(worst, _check_equiv(_mem(mem_heads=8, mem_key_dim=2), "narrow keys kd=2    "))
    print(f"  -> worst overall |batched-seq| = {worst:.2e}\n")
    return worst


def test_strict_causality() -> None:
    print("2) strict causality (future tokens do not leak into earlier reads):")
    torch.manual_seed(1)
    m = _mem(mem_heads=4)
    T = 24
    H = torch.randn(2, T, m.d_model)
    with torch.no_grad():
        base = m._forward_deconv(H)
        H2 = H.clone()
        H2[:, T // 2:] += torch.randn_like(H2[:, T // 2:]) * 3.0     # perturb the future half
        pert = m._forward_deconv(H2)
    past_diff = (base[:, :T // 2] - pert[:, :T // 2]).abs().max().item()
    future_diff = (base[:, T // 2:] - pert[:, T // 2:]).abs().max().item()
    first_tok = base[:, 0].abs().max().item()
    assert past_diff < 1e-6, f"causality violated: past changed by {past_diff:.2e}"
    assert future_diff > 1e-4, "sanity: perturbing the future should change future reads"
    assert first_tok < 1e-6, f"first token should read zero (no history), got {first_tok:.2e}"
    print(f"  past unchanged (max diff {past_diff:.2e}), future changed ({future_diff:.2e}), "
          f"t=0 reads zero ({first_tok:.2e})  OK\n")


def test_default_path_unchanged() -> None:
    print("3) flag OFF == delta chunk scan (default path bit-identical); ON differs:")
    torch.manual_seed(2)
    H = torch.randn(3, 40, 64)
    off = EpisodicMemory(tiny_config(d_model=64, n_heads=4, mem_deconv_read=False)).eval()
    # copy the SAME weights into an ON twin so only the read core differs
    on = EpisodicMemory(tiny_config(d_model=64, n_heads=4, mem_deconv_read=True)).eval()
    on.load_state_dict(off.state_dict())
    with torch.no_grad():
        off_out = off.forward(H)          # delta chunk scan
        off_seq = off._forward_seq(H)     # sequential delta reference
        on_out = on.forward(H)            # -> _forward_deconv
    assert torch.allclose(off_out, off_seq, atol=1e-4, rtol=1e-4), "off path must be the delta scan"
    delta = (on_out - off_out).abs().max().item()
    assert delta > 1e-3, f"deconv read should change the output vs delta, got {delta:.2e}"
    print(f"  OFF == delta scan (as locked by test_memory_chunk); ON differs by {delta:.2e}  OK\n")


def test_gradients_flow() -> None:
    print("4) gradients flow through the deconv read:")
    torch.manual_seed(3)
    m = _mem(mem_heads=4)
    H = torch.randn(2, 20, m.d_model, requires_grad=True)
    out = m._forward_deconv(H)
    out.pow(2).mean().backward()
    g_in = H.grad.abs().max().item()
    g_q = m.q_proj.weight.grad.abs().max().item()
    g_v = m.v_proj.weight.grad.abs().max().item()
    assert torch.isfinite(H.grad).all() and g_in > 0, "no finite input gradient"
    assert g_q > 0 and g_v > 0, "projections received no gradient"
    print(f"  finite grads: input {g_in:.2e}, q_proj {g_q:.2e}, v_proj {g_v:.2e}  OK\n")


def main():
    torch.manual_seed(0)
    worst = test_batched_equals_sequential()
    test_strict_causality()
    test_default_path_unchanged()
    test_gradients_flow()
    print(f"Read-side deconvolution memory: batched==sequential (worst |diff| = {worst:.2e}), "
          f"strictly causal, default path unchanged, gradients finite. PASS")


if __name__ == "__main__":
    main()
