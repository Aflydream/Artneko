"""Human-like thinking pillars (Phase 1) unit tests: surprise / energy halting / slow stream.

Covers the three NEW, default-OFF modules (nothing here touches the wired model):

  1. SurpriseEstimator  -- shape/range/neutral-t0 contract; init-time oracle
     (repeated state must score far less surprising than uncorrelated states);
     aux_loss trains the predictor (finite grads) with a stop-grad target.
  2. EnergyReasoner     -- exact degeneracy to IterativeReasoner at
     energy_gain = energy_bias = 0 with copied norm/step/halt weights
     (explicitly independent of the energy_head weight values);
     finite grads (energy_head non-zero) when the energy term is live;
     finite grads with the clamp saturated by huge energy drops;
     bf16 forward stability; infer() early-exit contract; grad-ckpt parity.
  3. ChunkSlowStream    -- zero-init alpha => bitwise-zero delta (exact no-op);
     strict causality of the shifted chunk broadcast (perturbing token k must
     not change any token before its own chunk start); gradient flow; pad path.
  4. Backbone wiring    -- integration smoke: all three pillars ON inside a tiny
     Newneko1 -> forward/backward OK, surprise keys exposed, loss finite.

All CPU, fp32, seeded. Usage:  .venv\\Scripts\\python.exe tests\\test_humanlike.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import tiny_config
from newneko.model import Newneko1
from newneko.modules.reasoner import IterativeReasoner
from newneko.modules.reasoner_energy import EnergyReasoner
from newneko.modules.slow_stream import ChunkSlowStream
from newneko.modules.surprise import SurpriseEstimator


# ---------------------------------------------------------------- surprise

def test_surprise_contract():
    """Shape (B,T), finite, values in (0,1), t=0 is the neutral 0.5."""
    torch.manual_seed(0)
    est = SurpriseEstimator(tiny_config())
    h = torch.randn(2, 16, 64)
    s, aux = est(h)
    assert s.shape == (2, 16), f"surprise shape {tuple(s.shape)} != (2, 16)"
    assert torch.isfinite(s).all() and torch.isfinite(aux)
    assert ((s > 0) & (s < 1)).all(), "surprise left the open interval (0,1)"
    assert (s[:, 0] == 0.5).all(), "t=0 must be the neutral value 0.5"
    print(f"  contract: shape {tuple(s.shape)}, range [{s.min():.4f}, {s.max():.4f}], "
          f"t0 = 0.5, aux_loss = {aux.item():.4f}")


def test_surprise_oracle():
    """Same untrained model: a constant repeated sequence must be far less
    surprising than an uncorrelated random sequence (the delta predictor's
    identity skip makes this hold at init)."""
    torch.manual_seed(0)
    est = SurpriseEstimator(tiny_config())
    B, T, D = 4, 24, 64
    repeat = torch.randn(B, 1, D).repeat(1, T, 1)     # same vector at every step
    random = torch.randn(B, T, D)
    with torch.no_grad():
        s_rep, _ = est(repeat)
        s_rnd, _ = est(random)
    m_rep = s_rep[:, 1:].mean().item()                # skip the neutral t=0 fill
    m_rnd = s_rnd[:, 1:].mean().item()
    assert m_rep < m_rnd, f"oracle violated: repeat {m_rep:.4f} >= random {m_rnd:.4f}"
    print(f"  oracle: mean surprise repeat = {m_rep:.4f} < random = {m_rnd:.4f}")


def test_surprise_grads():
    """aux_loss backward: predictor params get finite grads; h grad finite
    (target is detached, so h only feeds the pred branch)."""
    torch.manual_seed(0)
    est = SurpriseEstimator(tiny_config()).train()
    h = torch.randn(2, 16, 64, requires_grad=True)
    _, aux = est(h)
    aux.backward()
    for name in ("w1.weight", "w1.bias", "w2.weight", "w2.bias"):
        g = dict(est.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all(), f"{name}: bad gradient"
        assert g.abs().max().item() > 0, f"{name}: all-zero gradient (dead predictor)"
    assert h.grad is not None and torch.isfinite(h.grad).all(), "h: bad gradient"
    print(f"  grads: predictor params non-zero & finite, "
          f"|h.grad|max = {h.grad.abs().max().item():.3e} (pred branch only)")


# ---------------------------------------------------------------- energy reasoner

def test_energy_degenerate_equivalence():
    """energy_gain = energy_bias = 0 + copied norm/step/halt weights ==
    IterativeReasoner, numerically (fp32, atol 1e-6). The equivalence must NOT
    depend on the energy_head weight values (gain * clamp(.) is exactly 0 at
    gain = 0), so it is re-asserted after blowing the energy_head up to random
    large values."""
    torch.manual_seed(0)
    base = IterativeReasoner(tiny_config()).eval()
    torch.manual_seed(1)                              # different init, then overwrite
    er = EnergyReasoner(tiny_config(energy_gain_init=0.0)).eval()
    er.norm.load_state_dict(base.norm.state_dict())
    er.step.load_state_dict(base.step.state_dict())
    er.halt.load_state_dict(base.halt.state_dict())
    assert er.energy_gain.item() == 0.0 and er.energy_bias.item() == 0.0

    torch.manual_seed(100)
    h = torch.randn(2, 12, 64)
    bias = torch.randn(2, 12) * 0.5
    with torch.no_grad():
        out_b, pl_b, _ = base(h, bias)
        out_e, pl_e, info = er(h, bias)
    d_out = (out_e - out_b).abs().max().item()
    d_pl = (pl_e - pl_b).abs().max().item()
    assert torch.allclose(out_e, out_b, atol=1e-6), f"degenerate out diff {d_out:.3e}"
    assert torch.allclose(pl_e, pl_b, atol=1e-6), f"degenerate ponder_loss diff {d_pl:.3e}"

    # W2: explicit energy_head independence -- random LARGE energy weights, gain
    # still 0 => still equivalent (the energy pathway must be exactly inert)
    with torch.no_grad():
        er.energy_head.weight.copy_(torch.randn_like(er.energy_head.weight) * 100.0)
        er.energy_head.bias.copy_(torch.randn_like(er.energy_head.bias) * 100.0)
    with torch.no_grad():
        out_e2, pl_e2, _ = er(h, bias)
    d_out2 = (out_e2 - out_b).abs().max().item()
    assert torch.allclose(out_e2, out_b, atol=1e-6), \
        f"gain=0 equivalence depends on energy_head weights (diff {d_out2:.3e})"
    assert torch.allclose(pl_e2, pl_b, atol=1e-6), "ponder_loss depends on energy_head weights"
    print(f"  degenerate: max|out diff| = {d_out:.3e}, |ponder_loss diff| = {d_pl:.3e}, "
          f"mean_energy_drop = {info['mean_energy_drop'].item():.4f}; "
          f"energy_head-independent (100x random weights: diff {d_out2:.3e})")


def test_energy_live_grads():
    """energy_gain != 0: output finite, every param grad finite, energy_head non-zero."""
    torch.manual_seed(0)
    er = EnergyReasoner(tiny_config()).train()        # energy_gain_init = 1.0 default
    h = torch.randn(2, 12, 64, requires_grad=True)
    out, pl, info = er(h)
    assert torch.isfinite(out).all() and torch.isfinite(pl)
    (out.square().mean() + pl).backward()
    for name, p in er.named_parameters():
        assert p.grad is not None, f"{name}: no gradient"
        assert torch.isfinite(p.grad).all(), f"{name}: non-finite gradient"
    eh = er.energy_head.weight.grad.abs().max().item()
    assert eh > 0, "energy_head got an all-zero gradient (dead energy pathway)"
    print(f"  live grads: all finite, |energy_head.grad|max = {eh:.3e}, "
          f"mean_steps = {info['mean_steps'].item():.3f}")


def test_energy_infer():
    """infer() runs, finite, used steps <= max_steps."""
    torch.manual_seed(0)
    er = EnergyReasoner(tiny_config()).eval()
    torch.manual_seed(200)
    h = torch.randn(2, 12, 64)
    out, used = er.infer(h)
    assert torch.isfinite(out).all()
    assert 1 <= used <= er.max_steps, f"used = {used} outside [1, {er.max_steps}]"
    print(f"  infer: used = {used}/{er.max_steps}, output finite")


def test_energy_ckpt_parity():
    """use_ckpt=True vs False: same output within 1e-5."""
    torch.manual_seed(0)
    er = EnergyReasoner(tiny_config()).train()
    torch.manual_seed(300)
    h = torch.randn(2, 10, 64, requires_grad=True)
    out_off, pl_off, _ = er(h, use_ckpt=False)
    out_on, pl_on, _ = er(h, use_ckpt=True)
    d = (out_on - out_off).abs().max().item()
    assert torch.allclose(out_on, out_off, atol=1e-5), f"ckpt out diff {d:.3e}"
    assert torch.allclose(pl_on, pl_off, atol=1e-5), "ckpt ponder_loss diff"
    print(f"  ckpt parity: max|on-off| = {d:.3e}")


def test_energy_clamp_saturation_grads():
    """Huge energy drops push |e_prev - e| deep into the clamp's saturation zone:
    the forward must stay finite and step/halt must still receive non-zero,
    finite gradients. Inside saturation the clamp's local derivative is 0, so
    the energy_head gradient may legitimately be zero -- only finiteness is
    asserted for it (that is the honest claim; pre-clamp this scenario risked
    sigmoid saturation killing ALL halting gradients)."""
    torch.manual_seed(0)
    er = EnergyReasoner(tiny_config()).train()        # energy_gain_init = 1.0
    with torch.no_grad():                             # blow up the energy scale
        er.energy_head.weight.mul_(1e4)
        er.energy_head.bias.fill_(100.0)
    torch.manual_seed(400)
    h = torch.randn(2, 12, 64, requires_grad=True)
    out, pl, info = er(h)
    drop = info["mean_energy_drop"].item()
    assert abs(drop) > 5.0, f"scenario failed to saturate the clamp (drop {drop:.1f})"
    assert torch.isfinite(out).all() and torch.isfinite(pl)
    (out.square().mean() + pl).backward()
    for name, p in er.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{name}: bad gradient"
    g_step = max(p.grad.abs().max().item() for n, p in er.named_parameters() if n.startswith("step."))
    g_halt = er.halt.weight.grad.abs().max().item()
    assert g_step > 0, "step got all-zero gradients under clamp saturation"
    assert g_halt > 0, "halt got all-zero gradients under clamp saturation"
    print(f"  clamp saturation: mean drop = {drop:.1f} (|.|>5), all grads finite, "
          f"|step.grad|max = {g_step:.3e}, |halt.grad|max = {g_halt:.3e}")


def test_energy_bf16_forward():
    """CPU bf16 forward (train path + infer): all outputs finite. Stability only,
    no precision comparison (bf16 has ~8 mantissa bits)."""
    torch.manual_seed(0)
    er = EnergyReasoner(tiny_config()).to(torch.bfloat16).eval()
    torch.manual_seed(500)
    h = torch.randn(2, 12, 64).to(torch.bfloat16)
    with torch.no_grad():
        out, pl, info = er(h)
        out_i, used = er.infer(h)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all() and torch.isfinite(pl.float())
    assert torch.isfinite(out_i.float()).all() and 1 <= used <= er.max_steps
    print(f"  bf16: forward + infer finite (mean_steps = {info['mean_steps'].float():.3f}, "
          f"infer used = {used})")


# ---------------------------------------------------------------- slow stream

def test_slow_zero_init():
    """Default alpha = 0 => the returned delta is exactly zero (no-op contract)."""
    torch.manual_seed(0)
    slow = ChunkSlowStream(tiny_config(slow_chunk=8))
    x = torch.randn(2, 40, 64)
    delta = slow(x)
    assert delta.shape == x.shape
    assert (delta == 0).all(), "alpha = 0 must give a bitwise-zero delta"
    print(f"  zero-init: delta is exactly zero at alpha = 0 (shape {tuple(delta.shape)})")


def test_slow_causality():
    """alpha = 1: perturbing tokens >= k must leave every token before k's own
    chunk start (C * floor(k/C)) bitwise unchanged."""
    torch.manual_seed(0)
    C, k = 8, 17
    slow = ChunkSlowStream(tiny_config(slow_chunk=C)).eval()
    with torch.no_grad():
        slow.alpha.fill_(1.0)
    x = torch.randn(2, 40, 64)
    x2 = x.clone()
    x2[:, k:] += torch.randn(2, 40 - k, 64)           # perturb everything from token k on
    with torch.no_grad():
        out1 = slow(x)
        out2 = slow(x2)
    safe = C * (k // C)                               # = 16: first token allowed to change
    assert torch.equal(out1[:, :safe], out2[:, :safe]), \
        f"future leak: tokens < {safe} changed after perturbing tokens >= {k}"
    assert not torch.equal(out1[:, safe + C:], out2[:, safe + C:]), \
        "perturbation had no downstream effect at all (module inert?)"
    d = (out1 - out2).abs().max().item()
    print(f"  causality: tokens 0..{safe - 1} bitwise unchanged "
          f"(perturbed k >= {k}, C = {C}); downstream max diff = {d:.3e}")


def test_slow_grads():
    """alpha != 0: all params get finite grads; q/k/v/out projections non-zero."""
    torch.manual_seed(0)
    slow = ChunkSlowStream(tiny_config(slow_chunk=8)).train()
    with torch.no_grad():
        slow.alpha.fill_(1.0)
    x = torch.randn(2, 40, 64, requires_grad=True)
    slow(x).square().mean().backward()
    named = dict(slow.named_parameters())
    for name, p in named.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{name}: bad gradient"
    for name in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight"):
        assert named[name].grad.abs().max().item() > 0, f"{name}: all-zero gradient"
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"  grads: {len(named)} params finite, projections non-zero, "
          f"|x.grad|max = {x.grad.abs().max().item():.3e}")


def test_slow_pad_path():
    """T not a multiple of C: shape preserved and causality still holds."""
    torch.manual_seed(0)
    C, k, T = 8, 17, 19                               # T = 19 -> pad 5 to reach 24
    slow = ChunkSlowStream(tiny_config(slow_chunk=C)).eval()
    with torch.no_grad():
        slow.alpha.fill_(1.0)
    x = torch.randn(2, T, 64)
    x2 = x.clone()
    x2[:, k:] += torch.randn(2, T - k, 64)
    with torch.no_grad():
        out1 = slow(x)
        out2 = slow(x2)
    assert out1.shape == (2, T, 64), f"pad path broke the shape: {tuple(out1.shape)}"
    assert torch.isfinite(out1).all()
    safe = C * (k // C)
    assert torch.equal(out1[:, :safe], out2[:, :safe]), "pad path leaked the future"
    print(f"  pad path: T = {T} (pad {(-T) % C}), shape OK, tokens 0..{safe - 1} unchanged")


# ---------------------------------------------------------------- backbone wiring

def test_backbone_integration():
    """All three pillars ON inside a tiny Newneko1: forward exposes the surprise
    keys, loss is finite, backward produces finite grads on the pillar params."""
    torch.manual_seed(0)
    cfg = tiny_config(use_surprise=True, use_slow_stream=True, slow_chunk=8,
                      use_energy_reasoner=True)
    model = Newneko1(cfg).train()
    bb = model.backbone
    assert bb.surprise_est is not None and bb.slow_stream is not None
    assert type(bb.reasoner).__name__ == "EnergyReasoner"
    tokens = torch.randint(0, cfg.vocab_size, (2, 24))
    out = model(tokens)
    assert out["surprise"] is not None and out["surprise"].shape == (2, 24)
    assert torch.isfinite(out["surprise_loss"])
    loss, metrics = model.compute_loss(tokens, tokens)
    assert torch.isfinite(loss), f"loss not finite: {metrics}"
    loss.backward()
    for mod, tag in ((bb.surprise_est, "surprise_est"), (bb.slow_stream, "slow_stream"),
                     (bb.reasoner, "reasoner")):
        for name, p in mod.named_parameters():
            assert p.grad is None or torch.isfinite(p.grad).all(), f"{tag}.{name}: bad grad"
    print(f"  integration: 3 pillars ON, loss = {metrics['loss']:.4f} finite, "
          f"surprise_loss = {float(out['surprise_loss'].detach()):.4f}, grads finite")


def main():
    print("SurpriseEstimator (contract / init-time oracle / stop-grad training signal):")
    test_surprise_contract()
    test_surprise_oracle()
    test_surprise_grads()
    print("\nEnergyReasoner (degeneracy to IterativeReasoner / live grads / infer / ckpt / clamp / bf16):")
    test_energy_degenerate_equivalence()
    test_energy_live_grads()
    test_energy_infer()
    test_energy_ckpt_parity()
    test_energy_clamp_saturation_grads()
    test_energy_bf16_forward()
    print("\nChunkSlowStream (zero-init no-op / strict causality / grads / pad path):")
    test_slow_zero_init()
    test_slow_causality()
    test_slow_grads()
    test_slow_pad_path()
    print("\nBackbone wiring (three pillars ON, integration smoke):")
    test_backbone_integration()
    print("\nAll human-like thinking pillar modules + wiring pass their contracts. PASS")


if __name__ == "__main__":
    main()
