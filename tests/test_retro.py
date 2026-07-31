"""RETRO retrieval augmentation: causality + integration + external-library gates.

Checks:
  1. module causality: RetroRetrieval output for early positions is invariant to edits of
     future tokens (a query chunk may only retrieve strictly-earlier chunks -> no leakage),
     and chunk 0 (no earlier chunk) contributes exactly zero.
  2. sub-quadratic wiring: a Newneko with use_retro=True builds, forwards, backprops finite
     gradients, and overfits a fixed batch (the retro path actually learns).
  3. default-off invariance: use_retro=False leaves the model bit-identical to a model built
     without the retro fields (zero impact on existing gates / matched_eval).
  4. external library: no-library path stays bitwise identical after load+clear; a planted
     matching chunk is retrieved (hit oracle) and changes the output; chunk 0 gains access;
     causality still holds with a library loaded; load_library wires every retro block.

Usage:  .venv\\Scripts\\python.exe tests\\test_retro.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.model import Newneko1
from newneko.modules.retro import RetroRetrieval, load_library, clear_library


def test_module_causality():
    torch.manual_seed(0)
    cfg = tiny_config(d_model=64, n_heads=4)
    m = RetroRetrieval(cfg, chunk=8, top_k=2).eval()
    H = torch.randn(2, 50, 64)
    with torch.no_grad():
        o = m(H)
        assert o.shape == (2, 50, 64) and torch.isfinite(o).all()
        assert float(o[:, :8].abs().max()) == 0.0, "chunk 0 has no neighbours -> must be exactly 0"
        H2 = H.clone(); H2[:, 40:] = torch.randn(2, 10, 64)
        o2 = m(H2)
        drift = float((o[:, :32] - o2[:, :32]).abs().max())
    assert drift == 0.0, f"editing future tokens changed earlier output (leakage): {drift}"
    print(f"[retro] causal: chunk0=0, future-edit drift on early tokens = {drift:.1e}  OK")


def test_integration_learns():
    torch.manual_seed(0)
    cfg = tiny_config(use_retro=True, retro_chunk=8, retro_top_k=2, use_reasoner=False)
    model = Newneko1(cfg)
    assert any(b.use_retro for b in model.backbone.encoder.blocks), "retro not wired into any block"
    B, T = 4, 48
    tok = torch.randint(0, cfg.vocab_size, (B, T))
    inp, tgt = tok[:, :-1], tok[:, 1:]
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = last = None
    for i in range(25):
        loss, m = model.compute_loss(inp, tgt)
        opt.zero_grad(); loss.backward()
        if i == 0:
            assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                       for n, p in model.named_parameters() if "retro" in n), "no grad into retro params"
            first = m["loss"]
        opt.step(); last = m["loss"]
        assert torch.isfinite(loss)
    assert last < first, f"retro model did not reduce loss ({first:.3f} -> {last:.3f})"
    print(f"[retro] integration: retro wired + grads flow, loss {first:.3f} -> {last:.3f}  OK")


def test_default_off_invariance():
    torch.manual_seed(0)
    a = Newneko1(tiny_config())                          # retro defaults OFF
    torch.manual_seed(0)
    b = Newneko1(tiny_config(use_retro=False))
    tok = torch.randint(0, a.cfg.vocab_size, (2, 32))
    with torch.no_grad():
        da = (a.logits(tok) - b.logits(tok)).abs().max().item()
    assert not any(getattr(bl, "use_retro", False) for bl in a.backbone.encoder.blocks), \
        "retro should be OFF by default"
    assert da == 0.0, f"use_retro=False changed outputs: {da}"
    print(f"[retro] default-off: no retro blocks, outputs identical (diff={da:.1e})  OK")


def test_external_library():
    torch.manual_seed(1)
    cfg = tiny_config(d_model=64, n_heads=4)
    m = RetroRetrieval(cfg, chunk=8, top_k=2).eval()
    m.collect_stats = True
    H = torch.randn(2, 48, 64)
    with torch.no_grad():
        base = m(H)

        # library: 15 random distractor chunks + 1 planted chunk identical to query chunk 2
        planted = H[0, 16:24].clone()                        # (8, 64) = chunk 2 of batch row 0
        lib = torch.randn(16, 8, 64)
        lib[7] = planted
        m.load_external(lib)

        o = m(H)
        assert o.shape == base.shape and torch.isfinite(o).all()
        # chunk 0 (no earlier sequence chunk) now has library neighbours -> non-zero output
        assert float(o[:, :8].abs().max()) > 0.0, "chunk 0 should retrieve from the library"
        # the library changed the read (it participates in the top-k competition)
        assert float((o - base).abs().max()) > 0.0, "library had no effect on output"
        assert m.last_ext_hit_frac is not None and m.last_ext_hit_frac > 0.0, \
            f"no top-k pick came from the library (hit_frac={m.last_ext_hit_frac})"

        # hit oracle: recompute the summary scores exactly as forward does; the planted
        # chunk (identical content) must be the argmax external candidate for query chunk 2
        kb = torch.nn.functional.normalize(m.k_proj(H[0:1]), dim=-1).view(1, 6, 8, 64)
        summ = torch.nn.functional.normalize(kb.mean(dim=2), dim=-1)      # (1, 6, 64)
        scores = torch.einsum("bid,ed->bie", summ, m._ext_summ)           # (1, 6, 16)
        assert int(scores[0, 2].argmax()) == 7, \
            f"planted chunk not top external hit: argmax={int(scores[0, 2].argmax())}"

        # causality still holds with a library: future edits leave early outputs unchanged
        H2 = H.clone(); H2[:, 40:] = torch.randn(2, 8, 64)
        drift = float((m(H2)[:, :32] - o[:, :32]).abs().max())
        assert drift == 0.0, f"library mode leaked future edits into early output: {drift}"
        hit_frac = m.last_ext_hit_frac

        # clear -> bitwise identical to the no-library path (regression lock)
        m.clear_external()
        back = m(H)
    assert torch.equal(back, base), "clear_external did not restore the no-library path bitwise"
    print(f"[retro] external: chunk0 reads lib, planted-hit oracle ok, hit_frac="
          f"{hit_frac:.2f}, causal drift=0, clear->bitwise restore  OK")


def test_load_library_helper():
    torch.manual_seed(2)
    cfg = tiny_config(use_retro=True, retro_chunk=8, retro_top_k=2, use_reasoner=False)
    model = Newneko1(cfg).eval()
    tok = torch.randint(0, cfg.vocab_size, (2, 32))
    with torch.no_grad():
        base = model.logits(tok)
        chunks = torch.randint(0, cfg.vocab_size, (12, 8), dtype=torch.uint8)   # store.pt format
        n = load_library(model, chunks)
        assert n == sum(1 for b in model.backbone.encoder.blocks if b.use_retro) and n > 0
        assert all(b.retro._ext_summ is not None for b in model.backbone.encoder.blocks
                   if b.use_retro), "library not loaded into every retro block"
        with_lib = model.logits(tok)
        assert torch.isfinite(with_lib).all()
        assert float((with_lib - base).abs().max()) > 0.0, "library had no effect end-to-end"
        # library cache must NOT leak into checkpoints
        assert not any("_ext" in k for k in model.state_dict()), "ext cache leaked into state_dict"
        clear_library(model)
        back = model.logits(tok)
    assert torch.equal(back, base), "clear_library did not restore baseline logits bitwise"
    print(f"[retro] load_library: {n} blocks wired, end-to-end effect, no state_dict leak, "
          f"clear->bitwise restore  OK")


if __name__ == "__main__":
    test_module_causality()
    test_integration_learns()
    test_default_off_invariance()
    test_external_library()
    test_load_library_helper()
    print("\nRETRO causality + integration + default-off + external-library gates all hold. PASS")
