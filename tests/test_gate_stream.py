"""Verify the newly-wired gate channels and streaming memory are LIVE, not dead code.

Three checks:
  1. precision gate: scaling the retrieved-memory residual changes the output, and
     precision=0 removes the memory contribution entirely (block reduces to attn+ffn).
  2. write_salience gate: it actually modulates the delta-net write (salience=0 -> the
     memory mixer writes nothing -> zero memory output).
  3. streaming ring buffer: the vectorised write (with wrap-around) stores exactly what a
     naive per-token loop would, and salience scales stored values.

Usage:  .venv\\Scripts\\python.exe tests\\test_gate_stream.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.model import Newneko1
from newneko.modules.memory import EpisodicMemory


def test_precision_gate_live():
    torch.manual_seed(0)
    cfg = tiny_config(use_gate=True, use_reasoner=False)
    model = Newneko1(cfg).eval()
    blk = model.backbone.encoder.blocks[0]
    x = torch.randn(2, 20, cfg.d_model)
    cos, sin = model.backbone._rope(20, x.device, x.dtype)
    with torch.no_grad():
        base = blk(x, cos, sin, precision=None, salience=None)[0]
        p0 = blk(x, cos, sin, precision=torch.zeros(2, 20), salience=None)[0]
        p1 = blk(x, cos, sin, precision=torch.ones(2, 20), salience=None)[0]
        no_mem = x + blk.attn(blk.norm1(x), cos, sin)
        no_mem = no_mem + blk.ffn(blk.norm2(no_mem))[0]
    assert not torch.allclose(p0, p1), "precision does not affect output -> dead channel"
    assert torch.allclose(p0, no_mem, atol=1e-5), "precision=0 should drop the memory residual"
    print(f"[precision] live: |p1-p0|={ (p1-p0).abs().max():.3e}, precision=0 == attn+ffn OK")


def test_salience_gate_live():
    torch.manual_seed(0)
    cfg = tiny_config()
    mem = EpisodicMemory(cfg).eval()
    x = torch.randn(2, 24, cfg.d_model)
    with torch.no_grad():
        full = mem(x, salience=None)
        zero = mem(x, salience=torch.zeros(2, 24))
        half = mem(x, salience=torch.full((2, 24), 0.5))
    assert torch.allclose(zero, torch.zeros_like(zero), atol=1e-6), "salience=0 should write nothing"
    assert not torch.allclose(half, full), "salience does not modulate the write -> dead channel"
    print(f"[salience]  live: salience=0 -> zero output, |full-half|={(full-half).abs().max():.3e}")


def test_streaming_vectorised_matches_loop():
    torch.manual_seed(0)
    cfg = tiny_config(mem_capacity=20)
    mem = EpisodicMemory(cfg).eval()
    B, D = 2, cfg.d_model
    chunks = [torch.randn(B, 7, D) for _ in range(4)]      # 28 writes into capacity-20 ring (wraps)
    sal = [torch.rand(B, 7) for _ in range(4)]

    mem.reset(B, torch.device("cpu"))
    for H, s in zip(chunks, sal):
        mem.write(H, salience=s)
    fast_k = mem._store_k.clone(); fast_v = mem._store_v.clone()
    fast_fill, fast_ptr = mem._fill, mem._ptr

    # naive reference: per-token ring writes with the same key geometry
    ref_k = torch.zeros(B, cfg.mem_capacity, mem.k_total)
    ref_v = torch.zeros(B, cfg.mem_capacity, D)
    ptr = fill = 0
    with torch.no_grad():
        for H, s in zip(chunks, sal):
            k = mem._stream_keys(H)
            v = mem.v_proj(H) * s.unsqueeze(-1)
            for c in range(H.shape[1]):
                ref_k[:, ptr] = k[:, c]; ref_v[:, ptr] = v[:, c]
                ptr = (ptr + 1) % cfg.mem_capacity
                fill = min(fill + 1, cfg.mem_capacity)
    assert fast_fill == fill and fast_ptr == ptr, f"ring pointer mismatch {fast_ptr}/{ptr}"
    assert torch.allclose(fast_k, ref_k, atol=1e-6) and torch.allclose(fast_v, ref_v, atol=1e-6)
    out = mem.read(torch.randn(B, 5, D))
    assert out.shape == (B, 5, D) and torch.isfinite(out).all()
    print(f"[stream]    vectorised write == per-token loop (fill={fill}, ptr={ptr}), read OK")


def test_streaming_chunk_bigger_than_capacity():
    """M3 regression: a single write chunk larger than the ring must not overflow/corrupt."""
    torch.manual_seed(0)
    cfg = tiny_config(mem_capacity=16)
    mem = EpisodicMemory(cfg).eval()
    B, D = 2, cfg.d_model
    mem.reset(B, torch.device("cpu"))
    big = torch.randn(B, 40, D)                             # 40 > capacity 16
    mem.write(big, salience=torch.rand(B, 40))              # must not raise / overflow
    assert mem._fill == cfg.mem_capacity and 0 <= mem._ptr < cfg.mem_capacity
    # the ring should hold exactly the LAST `capacity` tokens' keys (order-independent set check)
    exp_k = mem._stream_keys(big[:, -cfg.mem_capacity:]).detach()
    got = mem._store_k                                       # ring filled left-to-right from ptr=0 here
    assert torch.allclose(got.sort(dim=1).values, exp_k.sort(dim=1).values, atol=1e-6), \
        "ring does not contain exactly the last `capacity` tokens"
    out = mem.read(torch.randn(B, 5, D))
    assert out.shape == (B, 5, D) and torch.isfinite(out).all()
    print(f"[stream+]   chunk C=40 > capacity=16 handled: fill={mem._fill} ptr={mem._ptr}, no overflow")


if __name__ == "__main__":
    test_precision_gate_live()
    test_salience_gate_live()
    test_streaming_vectorised_matches_loop()
    test_streaming_chunk_bigger_than_capacity()
    print("\nGate channels are live and streaming memory is correct. PASS")
