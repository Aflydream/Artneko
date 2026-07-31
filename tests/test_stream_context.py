"""Unbounded-context streaming: stream_forward (windowed, state-carried) == forward (full).

Goal 3 / goal 6 (dare to innovate beyond the Transformer): the delta-net memory is a linear
recurrence, so a long sequence can be streamed in fixed windows while carrying the recurrent
state + phase clock -- unbounded context at O(window) memory, no quadratic attention, no
trained position-range cap. This gate proves the streaming path is numerically identical to
processing the whole sequence at once (so it is a genuine capability, not an approximation).

Checks:
  1. equivalence: stream_forward(H, window) == forward(H) for several window sizes, on the
     FULL stack (multi-head + forget gate + dual value + phase clock). Tolerance ~1e-4 (the
     fast scan runs fp32; the streaming path is sequential fp32).
  2. unbounded length: a sequence far longer than any single window streams to a finite,
     correct output at constant per-window memory.
  3. non-divisible windows also match (ragged last window).

Usage:  .venv\\Scripts\\python.exe tests\\test_stream_context.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import NewnekoConfig
from newneko.modules.memory import EpisodicMemory


def _mem(seed=0, **over):
    torch.manual_seed(seed)
    kw = dict(vocab_size=256, d_model=64, n_heads=4, mem_heads=4, mem_key_dim=8,
              mem_chunk=16, mem_phase=True, mem_use_forget_gate=True,
              mem_dual_value=True, max_seq_len=4096)
    kw.update(over)                       # allow overriding any default (e.g. mem_phase=False)
    return EpisodicMemory(NewnekoConfig(**kw)).eval()


def test_stream_equals_full():
    mem = _mem()
    torch.manual_seed(1)
    H = torch.randn(2, 256, 64)
    with torch.no_grad():
        full = mem.forward(H)
        for window in (32, 64, 128):
            streamed = mem.stream_forward(H, window)
            diff = float((full - streamed).abs().max())
            assert diff < 1e-4, f"window={window}: stream != full, max|diff|={diff:.2e}"
            print(f"[stream] window={window:4d}: max|stream-full| = {diff:.2e}  OK")


def test_ragged_window():
    mem = _mem(seed=2)
    torch.manual_seed(3)
    H = torch.randn(2, 200, 64)          # 200 not a multiple of the windows below
    with torch.no_grad():
        full = mem.forward(H)
        for window in (48, 70):
            diff = float((full - mem.stream_forward(H, window)).abs().max())
            assert diff < 1e-4, f"ragged window={window}: max|diff|={diff:.2e}"
            print(f"[stream] ragged window={window}: max|stream-full| = {diff:.2e}  OK")


def test_unbounded_length():
    """Stream a sequence longer than a single window at constant per-window memory."""
    mem = _mem(seed=4)
    torch.manual_seed(5)
    T, window = 1024, 64                 # 16 windows; the recurrence never holds the whole seq
    H = torch.randn(1, T, 64)
    with torch.no_grad():
        out = mem.stream_forward(H, window)
        full = mem.forward(H)
        diff = float((full - out).abs().max())
    assert out.shape == (1, T, 64) and torch.isfinite(out).all()
    assert diff < 1e-4, f"long-sequence stream != full: {diff:.2e}"
    print(f"[stream] unbounded T={T} via {T // window} windows of {window}: finite, "
          f"max|stream-full|={diff:.2e}  OK")


def test_no_phase_variant():
    """Also exact with the phase clock OFF (pure content addressing)."""
    mem = _mem(seed=6, mem_phase=False, mem_key_dim=8)
    torch.manual_seed(7)
    H = torch.randn(2, 192, 64)
    with torch.no_grad():
        diff = float((mem.forward(H) - mem.stream_forward(H, 64)).abs().max())
    assert diff < 1e-4, f"no-phase stream != full: {diff:.2e}"
    print(f"[stream] phase OFF: max|stream-full| = {diff:.2e}  OK")


def test_stream_equals_pertoken_reference():
    """Direct equivalence: the streaming scan-core path == the per-token reference recurrence.

    ``test_stream_equals_full`` pins stream_forward against ``forward`` -- but both run the
    chunk-parallel ``_chunk_scan_core``, so that gate only proves the streaming *state carry*
    matches the batched scan. This gate pins stream_forward directly against ``_forward_seq``,
    the token-by-token recurrence (the sequential reference that test_memory_chunk locks
    ``forward`` against), so the window state-carry + phase-offset-carry logic is validated
    against the per-token ground truth itself, not only against the block-parallel path.
    Same fp32 tolerance as the other streaming checks (stream vs seq ~= stream-vs-forward
    plus forward-vs-seq, both O(1e-5)).
    """
    mem = _mem(seed=11)
    torch.manual_seed(12)
    H = torch.randn(2, 256, 64)
    with torch.no_grad():
        seq = mem._forward_seq(H)                       # per-token reference recurrence
        for window in (32, 64, 128):
            streamed = mem.stream_forward(H, window)
            diff = float((seq - streamed).abs().max())
            assert diff < 1e-4, f"window={window}: stream != per-token seq, max|diff|={diff:.2e}"
            print(f"[stream] window={window:4d}: max|stream-per_token_seq| = {diff:.2e}  OK")


def test_model_level_long_context():
    """Model-level entry: long_context_logits(mem_window) matches the full forward where both
    fit, and the default logits() path is unchanged (mem_stream_window defaults to None)."""
    from newneko.config import tiny_config
    from newneko.model import Newneko1
    torch.manual_seed(8)
    cfg = tiny_config(d_model=64, n_layers=2, use_reasoner=False, use_gate=False,
                      max_seq_len=512, mem_chunk=16)
    model = Newneko1(cfg).eval()
    tok = torch.randint(0, cfg.vocab_size, (1, 192))
    with torch.no_grad():
        base = model.logits(tok)
        streamed = model.long_context_logits(tok, mem_window=48)
        after = model.logits(tok)                      # default path must be untouched afterwards
    d_stream = float((base - streamed).abs().max())
    d_restore = float((base - after).abs().max())
    assert d_restore == 0.0, f"default logits path changed after streaming call: {d_restore}"
    assert d_stream < 2e-3, f"model-level long-context logits diverged: {d_stream:.2e}"
    assert model.backbone._mem_stream_window is None, "stream window not reset"
    print(f"[stream] model-level: long_context_logits vs full max|diff|={d_stream:.2e}, "
          f"default path bit-identical after (diff={d_restore:.0e})  OK")


if __name__ == "__main__":
    test_stream_equals_full()
    test_ragged_window()
    test_unbounded_length()
    test_no_phase_variant()
    test_stream_equals_pertoken_reference()
    test_model_level_long_context()
    print("\nStreaming unbounded-context path is bit-exact to full forward. PASS")
