"""Every content-addressed retrieval must be able to ADDRESS, not average.

THE BUG THIS GUARDS AGAINST
---------------------------
Softmax retrieval only addresses if the best-vs-rest logit gap clears ~log(N) for N
candidates. Every retrieval path in this codebase normalises its keys to unit length and
then scaled the scores as if they were unnormalised Transformer keys (q.k ~ N(0, d), hence
the 1/sqrt(d)). With unit keys the score is a bounded cosine, so that scaling shrinks an
already-small gap. The measured result was retrieval that returned the mean of the store:

  memory.EpisodicMemory._retrieve   logit spread 0.44, top weight 1.24x chance
  retro.RetroRetrieval             logit spread 0.38-0.47, top weight 1.21-1.26x chance
  research/unbounded_memory_probe  softmax(cos * d**-0.5 * 8.0), which for d=64 cancels
                                   to softmax(cos) -- and the probe's hardcoded conclusion
                                   claimed near-lossless recall while its own table showed
                                   0.004

Three independent instances of ONE root cause, none of which failed a test, because every
existing test checked shapes, finiteness, causality and equivalence -- never whether the
retrieval could pick anything out. Consequences were real and load-bearing:
retro_external_eval.py's documented "honest negative" (KV probe stuck at the uniform
prior) was this bug, and on the copy task at distance 256 the fix moved accuracy from
0.216 to 1.000, matching a global Transformer.

WHAT IS ASSERTED
----------------
For each mechanism: with queries that genuinely match stored keys, the top softmax weight
must be many times the uniform baseline 1/N. The bound is deliberately loose (>= 5x) --
this catches "structurally cannot address", not a tuning regression. A learnable
temperature is free to move during training; what must never return is a module that
starts life unable to distinguish any candidate from any other.

Usage:  .venv\\Scripts\\python.exe tests\\test_retrieval_temperature.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from newneko.config import NewnekoConfig
from newneko.modules.memory import EpisodicMemory
from newneko.modules.retro import RetroRetrieval

MIN_CHANCE_RATIO = 5.0          # top weight must beat uniform by at least this


def _report(name, top, n_cand, spread):
    uniform = 1.0 / n_cand
    ratio = top / uniform
    print(f"  {name:<34} candidates={n_cand:>5}  top={top:.5f}  "
          f"uniform={uniform:.5f}  {ratio:>6.1f}x chance  (logit spread {spread:.2f}, "
          f"needs ~{math.log(n_cand):.1f})")
    return ratio


def test_episodic_store_can_address():
    """EpisodicMemory.read: the kNN store must retrieve, not average the whole ring."""
    worst = float("inf")
    for d_model, nH, N in ((256, 4, 512), (256, 4, 4096), (512, 8, 4096)):
        cfg = NewnekoConfig(d_model=d_model, n_heads=nH, mem_heads=nH, mem_capacity=N)
        mem = EpisodicMemory(cfg).eval()
        with torch.no_grad():
            # align the query projection with the key projection so this measures the
            # SCORING GEOMETRY, not whether an untrained q_proj happens to match k_proj
            mem.q_proj.weight.copy_(mem.k_proj.weight)
            torch.manual_seed(0)
            H = torch.randn(1, N, d_model)
            mem.reset(1, torch.device("cpu"))
            mem.write(H)
            qn = F.normalize(mem.q_proj(H).view(1, N, nH, mem.kd), dim=-1).view(1, N, mem.k_total)
            cos = torch.einsum("bqd,bcd->bqc", qn, mem._store_k[:, :N]) / nH
            scores = cos * mem.read_logit_scale.exp().clamp(max=100.0)
            w = F.softmax(scores, dim=-1)
            top = float(w.max(dim=-1).values.mean())
            spread = float((scores.max(-1).values - scores.min(-1).values).mean())
        worst = min(worst, _report(f"episodic store d={d_model} h={nH}", top, N, spread))
    assert worst >= MIN_CHANCE_RATIO, (
        f"episodic kNN read is at {worst:.2f}x chance -- the store is averaging, not "
        f"addressing. Check EpisodicMemory.read_logit_scale and the query normalisation.")


def test_episodic_store_recall_holds_as_it_grows():
    """The point of an unbounded store: recall must NOT decay as the store fills."""
    accs = []
    for N in (128, 512, 2048, 4096):
        cfg = NewnekoConfig(d_model=256, n_heads=4, mem_heads=4, mem_capacity=N)
        mem = EpisodicMemory(cfg).eval()
        with torch.no_grad():
            mem.q_proj.weight.copy_(mem.k_proj.weight)
            torch.manual_seed(0)
            H = torch.randn(1, N, 256)
            mem.reset(1, torch.device("cpu"))
            mem.write(H)
            got = mem.read(H)
            want = mem.out_proj(mem.v_proj(H))
            accs.append(float(F.cosine_similarity(got, want, dim=-1).mean()))
        print(f"  store N={N:>5}  recall(cos)={accs[-1]:.4f}")
    assert min(accs) > 0.9, (
        f"recall {min(accs):.3f} at some store size -- a store whose recall decays with N "
        f"cannot back an unbounded-context claim")
    assert accs[-1] >= accs[0] - 0.05, (
        f"recall decayed from {accs[0]:.3f} at N=128 to {accs[-1]:.3f} at N=4096")


def test_retro_cross_attention_can_address():
    """RetroRetrieval: the cross-attention over retrieved neighbours must be sharp."""
    worst = float("inf")
    for d_model, nH, C, k in ((128, 4, 32, 2), (256, 4, 32, 4), (512, 8, 64, 4)):
        cfg = NewnekoConfig(d_model=d_model, n_heads=nH, retro_chunk=C, retro_top_k=k,
                            use_retro=True, max_seq_len=4096)
        r = RetroRetrieval(cfg, chunk=C, top_k=k).eval()
        with torch.no_grad():
            torch.manual_seed(0)
            H = torch.randn(1, C * 16, d_model)
            nb = 16
            q = F.normalize(r.q_proj(H), dim=-1).view(1, nb, C, d_model)
            kk = F.normalize(r.k_proj(H), dim=-1).view(1, nb, C, d_model)
            ipos = torch.arange(C)
            qr = r._intra_rope(q, ipos)
            nkr = r._intra_rope(kk[:, :k].unsqueeze(1).expand(1, nb, k, C, d_model),
                                ipos).reshape(1, nb, k * C, d_model)
            att = torch.einsum("bicd,bind->bicn", qr, nkr)
            att = att * r.logit_scale.exp().clamp(max=100.0)
            w = F.softmax(att, dim=-1)
            top = float(w.max(dim=-1).values.mean())
            spread = float((att.max(-1).values - att.min(-1).values).mean())
        worst = min(worst, _report(f"retro cross-attn d={d_model} k={k}", top, k * C, spread))
    assert worst >= MIN_CHANCE_RATIO, (
        f"retro cross-attention is at {worst:.2f}x chance -- retrieved neighbours are being "
        f"averaged. Check RetroRetrieval.logit_scale and the query normalisation.")


def test_no_fixed_inverse_sqrt_scaling_on_unit_keys():
    """Structural guard: neither module may fall back to a constant 1/sqrt(d) scale.

    A learnable temperature can be trained anywhere; a hardcoded d**-0.5 on unit-norm
    keys is the specific mistake that produced all three instances, so assert the
    learnable parameter still exists and starts in an addressing regime.
    """
    cfg = NewnekoConfig(d_model=256, n_heads=4, mem_heads=4, use_retro=True, retro_chunk=32)
    mem = EpisodicMemory(cfg)
    retro = RetroRetrieval(cfg, chunk=32, top_k=4)
    for name, mod, attr in (("EpisodicMemory", mem, "read_logit_scale"),
                            ("RetroRetrieval", retro, "logit_scale")):
        assert hasattr(mod, attr), f"{name}.{attr} is gone -- retrieval temperature removed?"
        p = getattr(mod, attr)
        assert isinstance(p, torch.nn.Parameter), f"{name}.{attr} must be learnable"
        val = float(p.detach().exp())
        assert val >= math.log(4096), (
            f"{name}.{attr} starts at {val:.1f}, below log(4096)={math.log(4096):.1f}: "
            f"too flat to address a full store at init")
        print(f"  {name}.{attr} init temperature = {val:.1f} "
              f"(>= log(4096) = {math.log(4096):.1f})")


if __name__ == "__main__":
    print("episodic kNN store:")
    test_episodic_store_can_address()
    print("\nstore recall vs size:")
    test_episodic_store_recall_holds_as_it_grows()
    print("\nretro cross-attention:")
    test_retro_cross_attention_can_address()
    print("\nlearnable-temperature guard:")
    test_no_fixed_inverse_sqrt_scaling_on_unit_keys()
    print("\nAll content-addressed retrieval can address (not average). PASS")
