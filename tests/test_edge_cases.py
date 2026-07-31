"""Edge-case tests: tiny/odd shapes, degenerate configs, streaming-write boundaries.

Tests CURRENT behaviour (what the code does today), not desired behaviour:
  1. T=1 forward: full model on a (B=2, T=1) batch -> correct shapes, all finite.
  2. pad boundaries: T exactly divisible vs not divisible by window/chunk (w=8,
     chunk=8, T=16 and T=13) -> correct shapes, all finite.
  3. mem_heads=1 + mem_dual_value=True: the `and nH > 1` guard (memory.py L144)
     must route to the non-dual branch -> identical to mem_dual_value=False
     (dual_value adds zero parameters, so same seed => same module).
  4. streaming write() with C > capacity: M3 FIXED by Qoder-Agent (write()
     clamps to the last `capacity` tokens up front) -> strict assertions on the
     kept-tail semantics. A C <= capacity write+read sanity path is asserted
     normally.
  5. salience all-zeros / all-ones: memory forward stays finite; zeros write
     nothing (zero output), ones == no salience given.

Usage:  .venv\\Scripts\\python.exe tests\\test_edge_cases.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.model import Newneko1
from newneko.modules.memory import EpisodicMemory


def test_t1_forward():
    """Minimal sequence length: forward a (B=2, T=1) batch through the full model."""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Newneko1(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 1))
    with torch.no_grad():
        out = model(tokens)
    h = out["hidden"]
    assert h.shape == (2, 1, cfg.d_model), f"hidden shape {tuple(h.shape)}"
    assert torch.isfinite(h).all(), "non-finite hidden at T=1"
    logits = model.logits(tokens)
    assert logits.shape == (2, 1, cfg.vocab_size), f"logits shape {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "non-finite logits at T=1"
    print(f"[T=1]      forward OK: hidden={tuple(h.shape)}, logits={tuple(logits.shape)}, finite")


def test_pad_boundaries():
    """T exactly divisible (16) and not divisible (13) by window=8 and mem_chunk=8."""
    torch.manual_seed(0)
    cfg = tiny_config(window_size=8, mem_chunk=8)
    model = Newneko1(cfg).eval()
    for T in (16, 13):
        tokens = torch.randint(0, cfg.vocab_size, (2, T))
        with torch.no_grad():
            h = model(tokens)["hidden"]
        assert h.shape == (2, T, cfg.d_model), f"T={T}: shape {tuple(h.shape)}"
        assert torch.isfinite(h).all(), f"T={T}: non-finite output"
    print("[pad]      T=16 (divisible) and T=13 (padded) both finite with correct shapes")


def test_single_head_dual_value():
    """nH=1 + dual_value=True must take the non-dual branch (`and nH > 1` guard).

    dual_value adds no parameters, so building both variants from the same seed
    gives identical modules -> outputs must match exactly.
    """
    torch.manual_seed(0)
    mem_dual = EpisodicMemory(tiny_config(mem_heads=1, mem_dual_value=True)).eval()
    torch.manual_seed(0)
    mem_plain = EpisodicMemory(tiny_config(mem_heads=1, mem_dual_value=False)).eval()
    torch.manual_seed(1)
    x = torch.randn(2, 24, 64)
    with torch.no_grad():
        out_d = mem_dual(x)
        out_p = mem_plain(x)
    assert out_d.shape == (2, 24, 64) and torch.isfinite(out_d).all()
    assert torch.allclose(out_d, out_p, atol=1e-6), (
        f"nH=1 dual_value=True diverged from non-dual branch, "
        f"max diff {(out_d - out_p).abs().max():.3e}"
    )
    print(f"[nH=1]     dual_value=True routed to non-dual branch, "
          f"max diff vs dual_value=False = {(out_d - out_p).abs().max():.3e}")


def test_stream_write_within_capacity():
    """Normal path: C <= capacity writes land verbatim, read returns finite context."""
    torch.manual_seed(0)
    cfg = tiny_config(mem_capacity=16)
    mem = EpisodicMemory(cfg).eval()
    B, D = 2, cfg.d_model
    mem.reset(B, torch.device("cpu"))
    H1 = torch.randn(B, 8, D)
    mem.write(H1)
    assert mem._fill == 8 and mem._ptr == 8, f"fill/ptr {mem._fill}/{mem._ptr}"
    with torch.no_grad():
        want_k = mem._stream_keys(H1)
        want_v = mem.v_proj(H1)
    assert torch.allclose(mem._store_k[:, :8], want_k, atol=1e-6), "stored keys mismatch"
    assert torch.allclose(mem._store_v[:, :8], want_v, atol=1e-6), "stored values mismatch"
    out = mem.read(torch.randn(B, 4, D))
    assert out.shape == (B, 4, D) and torch.isfinite(out).all()
    mem.write(torch.randn(B, 8, D))
    assert mem._fill == 16 and mem._ptr == 0, f"fill/ptr {mem._fill}/{mem._ptr}"
    out = mem.read(torch.randn(B, 4, D))
    assert out.shape == (B, 4, D) and torch.isfinite(out).all()
    print(f"[stream]   C<=capacity write verbatim + read OK (fill={mem._fill}, ptr={mem._ptr})")


def test_stream_write_over_capacity():
    """M3 FIXED by Qoder-Agent: write() clamps an oversized chunk up front
    (H = H[:, -capacity:], salience truncated in step) so the two-slice wrap logic
    never overflows. Strict semantics asserted here:
      * write(C > capacity) must NOT raise;
      * the ring holds exactly the input's LAST `capacity` tokens, in order
        (oldest surviving token sits at ptr);
      * fill == capacity, ptr in [0, capacity);
      * read() over the store stays finite.
    Covered from a fresh ring (ptr=0) and from a mid-ring start (ptr=3).
    """
    torch.manual_seed(0)
    cfg = tiny_config(mem_capacity=8)
    mem = EpisodicMemory(cfg).eval()
    B, D = 2, cfg.d_model
    cap = cfg.mem_capacity

    def check_tail(big: torch.Tensor, tag: str) -> None:
        with torch.no_grad():
            want_k = mem._stream_keys(big)[:, -cap:]
            want_v = mem.v_proj(big)[:, -cap:]
        assert mem._fill == cap, f"{tag}: fill {mem._fill} != capacity {cap}"
        assert 0 <= mem._ptr < cap, f"{tag}: ptr {mem._ptr} out of [0, {cap})"
        order = (torch.arange(cap) + mem._ptr) % cap  # oldest surviving token sits at ptr
        assert torch.allclose(mem._store_k[:, order], want_k, atol=1e-6), (
            f"{tag}: stored keys != last {cap} input tokens")
        assert torch.allclose(mem._store_v[:, order], want_v, atol=1e-6), (
            f"{tag}: stored values != last {cap} input tokens")
        out = mem.read(torch.randn(B, 4, D))
        assert out.shape == (B, 4, D) and torch.isfinite(out).all(), (
            f"{tag}: read() non-finite or wrong shape")

    # fresh ring: ptr=0, one oversized write (C=24, rest would have been 16 pre-fix)
    mem.reset(B, torch.device("cpu"))
    big = torch.randn(B, 24, D)
    mem.write(big)                                    # must not raise
    assert mem._ptr == 0, f"fresh: ptr {mem._ptr} != (0 + cap) % cap == 0"
    check_tail(big, "fresh")

    # mid-ring start: ptr=3, oversized write wraps across the ring boundary
    mem.reset(B, torch.device("cpu"))
    mem.write(torch.randn(B, 3, D))
    assert mem._ptr == 3
    big2 = torch.randn(B, 24, D)
    mem.write(big2)                                   # must not raise
    assert mem._ptr == 3, f"mid: ptr {mem._ptr} != (3 + cap) % cap == 3"
    check_tail(big2, "mid")

    print(f"[stream]   M3 fixed: write(C=24>cap={cap}) keeps last {cap} tokens "
          f"(fresh ptr=0 and mid-ring ptr=3), fill==cap, read finite")


def test_salience_extremes():
    """salience all-zeros and all-ones: no NaNs; zeros write nothing; ones == None."""
    torch.manual_seed(0)
    cfg = tiny_config()
    mem = EpisodicMemory(cfg).eval()
    torch.manual_seed(1)
    x = torch.randn(2, 24, cfg.d_model)
    with torch.no_grad():
        out0 = mem(x, salience=torch.zeros(2, 24))
        out1 = mem(x, salience=torch.ones(2, 24))
        outn = mem(x, salience=None)
    assert torch.isfinite(out0).all() and torch.isfinite(out1).all()
    assert torch.allclose(out0, torch.zeros_like(out0), atol=1e-6), "salience=0 must write nothing"
    assert torch.allclose(out1, outn, atol=1e-6), "salience=1 must equal salience=None"
    print(f"[salience] all-0 -> zero output; all-1 == None "
          f"(max diff {(out1 - outn).abs().max():.3e}); all finite")


if __name__ == "__main__":
    test_t1_forward()
    test_pad_boundaries()
    test_single_head_dual_value()
    test_stream_write_within_capacity()
    test_stream_write_over_capacity()
    test_salience_extremes()
    print("\nEdge-case tests passed (all strict; M3 over-capacity case now asserted).")
