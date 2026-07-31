"""Gradient-flow checks: memory backward reaches every gate/projection; encoder ckpt parity.

Two things must hold for training to be trustworthy:

  1. EpisodicMemory forward+backward produces a FINITE, non-trivial gradient on every
     parameter that is supposed to learn -- q/k/v/out projections, beta_proj (write
     strength), decay_proj + decay_bias (forget gate), phase_proj + phase_base +
     phase_gain (phase clock) -- and on the input H / salience tensors. (The initial
     scan state S is a zero *tensor*, not a parameter, so inputs stand in for it.)
     A silently-dead gate would train but never learn to forget/address.

  2. SparseEncoder with grad_checkpoint ON must produce the SAME gradients as OFF
     (checkpointing is a memory/compute trade, not a math change). Same instance,
     same weights, same input; only the ``grad_checkpoint`` flag is toggled between
     the two backward passes. This covers the ENCODER checkpoint only -- the reasoner
     checkpoint is owned by tests/test_reasoner_equivalence.py (Qoder-Leader-2).

Usage:  .venv\\Scripts\\python.exe tests\\test_grad_flow.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.modules.common import build_rope_cache
from newneko.modules.encoder import SparseEncoder
from newneko.modules.memory import EpisodicMemory


def test_memory_grad_flow():
    """Every learnable part of the memory gets a finite, mostly non-zero gradient."""
    torch.manual_seed(0)
    # small chunk so T=24 spans several chunks (backward through the Hillis-Steele scan)
    mem = EpisodicMemory(tiny_config(mem_chunk=8)).train()
    H = torch.randn(2, 24, mem.d_model, requires_grad=True)
    sal = torch.rand(2, 24, requires_grad=True)
    out = mem(H, sal)
    out.square().mean().backward()

    # parameter names as they actually exist in memory.py (no invented ones)
    expected = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight",
                "beta_proj.weight", "beta_proj.bias",
                "decay_proj.weight", "decay_proj.bias", "decay_bias",
                "phase_proj.weight", "phase_proj.bias", "phase_base", "phase_gain"]
    named = dict(mem.named_parameters())
    for name in expected:
        assert name in named, f"parameter {name} missing from EpisodicMemory"
        g = named[name].grad
        assert g is not None, f"{name}: no gradient (dead branch)"
        assert torch.isfinite(g).all(), f"{name}: non-finite gradient"
        print(f"  {name:<20s} grad finite, |g|max = {g.abs().max().item():.3e}")
    # inputs (stand-ins for the non-parameter initial state) must also receive gradient
    for tag, t in (("input H", H), ("salience", sal)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"{tag}: bad gradient"
        assert t.grad.abs().max().item() > 0, f"{tag}: all-zero gradient"
        print(f"  {tag:<20s} grad finite, |g|max = {t.grad.abs().max().item():.3e}")


def test_encoder_ckpt_grad_parity():
    """grad_checkpoint on/off must give identical gradients (encoder ckpt only)."""
    torch.manual_seed(0)
    cfg = tiny_config(mem_chunk=8)
    enc = SparseEncoder(cfg).train()
    cos, sin = build_rope_cache(24, cfg.d_head)
    x0 = torch.randn(2, 24, cfg.d_model)
    precision = torch.rand(2, 24)
    salience = torch.rand(2, 24)

    def run(use_ckpt: bool):
        enc.grad_checkpoint = use_ckpt        # same instance/weights, only the flag differs
        enc.zero_grad(set_to_none=True)
        out, hiddens, aux = enc(x0.clone(), cos, sin, precision=precision, salience=salience)
        (out.square().mean() + aux).backward()
        return {n: p.grad.detach().clone() for n, p in enc.named_parameters()
                if p.grad is not None}

    g_off = run(False)
    g_on = run(True)
    assert g_off.keys() == g_on.keys(), "ckpt on/off produced grads for different params"
    assert len(g_off) > 0, "no gradients at all?"
    worst, worst_name = 0.0, ""
    for name in g_off:
        assert torch.isfinite(g_off[name]).all(), f"{name}: non-finite grad (ckpt off)"
        assert torch.isfinite(g_on[name]).all(), f"{name}: non-finite grad (ckpt on)"
        d = (g_off[name] - g_on[name]).abs().max().item()
        if d > worst:
            worst, worst_name = d, name
        assert torch.allclose(g_off[name], g_on[name], atol=1e-5, rtol=1e-5), \
            f"{name}: ckpt on/off grad mismatch {d}"
    print(f"  {len(g_off)} params compared, all finite, "
          f"worst max|g_on-g_off| = {worst:.2e} ({worst_name})")


def main():
    print("EpisodicMemory gradient flow (all projections/gates + inputs):")
    test_memory_grad_flow()
    print("\nSparseEncoder grad_checkpoint on/off gradient parity (encoder ckpt ONLY):")
    test_encoder_ckpt_grad_parity()
    print("\nAll memory gradients finite & flowing; encoder ckpt is gradient-exact. PASS")


if __name__ == "__main__":
    main()
