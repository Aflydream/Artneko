"""End-to-end smoke test: does everything run, backprop, and learn?

Runs on CPU with tiny configs. Checks, for the text model, the multimodal model
and the Transformer baseline:
  1. forward + compute_loss produce a finite scalar loss,
  2. backward populates gradients,
  3. a few Adam steps on a fixed batch reduce the loss (the modules actually learn).

Usage:  .venv\\Scripts\\python.exe tests\\smoke_test.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko import (
    Newneko1,
    NewnekoMM,
    tiny_config,
    tiny_mm_config,
    tiny_transformer_config,
)
from baselines.transformer import TransformerLM


def _overfit(model, batch_fn, steps: int = 30, lr: float = 3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first, last = None, None
    for i in range(steps):
        loss, metrics = batch_fn(model)
        opt.zero_grad()
        loss.backward()
        # verify at least some grads are populated on the first step
        if i == 0:
            has_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                for p in model.parameters()
            )
            assert has_grad, "no finite non-zero gradients on first step"
            first = metrics["loss"]
        opt.step()
        last = metrics["loss"]
        assert torch.isfinite(loss), f"non-finite loss at step {i}"
    return first, last


def test_text():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Newneko1(cfg)
    B, T = 4, 48
    tokens = torch.randint(0, cfg.vocab_size, (B, T))
    inp, tgt = tokens[:, :-1], tokens[:, 1:]

    def batch_fn(m):
        return m.compute_loss(inp, tgt)

    first, last = _overfit(model, batch_fn)
    total = model.num_parameters()
    active = model.num_parameters(active=True)
    print(f"[text] params total={total:,} active/token={active:,} "
          f"loss {first:.3f} -> {last:.3f}")
    assert last < first, "text model did not reduce loss"


def test_multimodal():
    torch.manual_seed(0)
    cfg = tiny_mm_config()
    model = NewnekoMM(cfg)
    B, Lt = 4, 20
    text = torch.randint(0, cfg.vocab_size, (B, Lt))
    image = torch.randn(B, cfg.n_channels, cfg.image_size, cfg.image_size)

    def batch_fn(m):
        return m.compute_loss(text=text, image=image)

    first, last = _overfit(model, batch_fn)
    n_img = model._n_img_tokens(image)
    print(f"[mm]   img_tokens={n_img} params total={model.num_parameters():,} "
          f"active/token={model.num_parameters(active=True):,} loss {first:.3f} -> {last:.3f}")
    assert last < first, "multimodal model did not reduce loss"


def test_baseline():
    torch.manual_seed(0)
    cfg = tiny_transformer_config()
    model = TransformerLM(cfg)
    B, T = 4, 48
    tokens = torch.randint(0, cfg.vocab_size, (B, T))
    inp, tgt = tokens[:, :-1], tokens[:, 1:]

    def batch_fn(m):
        return m.compute_loss(inp, tgt)

    first, last = _overfit(model, batch_fn)
    print(f"[base] params total={model.num_parameters():,} loss {first:.3f} -> {last:.3f}")
    assert last < first, "baseline did not reduce loss"


def test_memory_streaming():
    """Streaming episodic memory: write chunks, read retrieves something finite."""
    torch.manual_seed(0)
    cfg = tiny_config()
    from newneko.modules.memory import EpisodicMemory
    mem = EpisodicMemory(cfg)
    B, C, D = 2, 8, cfg.d_model
    mem.reset(B, torch.device("cpu"))
    for _ in range(3):
        mem.write(torch.randn(B, C, D))
    out = mem.read(torch.randn(B, C, D))
    assert out.shape == (B, C, D) and torch.isfinite(out).all()
    print(f"[mem]  streaming read ok, fill={mem._fill}, out={tuple(out.shape)}")


if __name__ == "__main__":
    test_text()
    test_multimodal()
    test_baseline()
    test_memory_streaming()
    print("\nAll smoke tests passed.")
