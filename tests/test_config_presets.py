"""Config preset tests (task #27): factories instantiate, standard == defaults,
full_stack mirrors the research script, and the switch-dependency validation fires.

Pure CPU, config-focused; the one model forward (minimal preset at tiny dims)
proves "minimal" really is runnable end-to-end.

Usage:  .venv\\Scripts\\python.exe tests\\test_config_presets.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import (
    NewnekoConfig,
    full_stack_config,
    minimal_config,
    standard_config,
    tiny_config,
)


EXPERIMENT_FLAGS = (
    "use_moe", "use_memory", "use_retro", "use_reasoner", "use_branch_reasoner",
    "use_adaptive_width", "use_surprise", "use_energy_reasoner", "use_slow_stream",
    "use_gate", "use_vision", "grad_checkpoint",
)


def test_presets_instantiate():
    """Every preset constructs and passes __post_init__ (d_head/d_ff derived)."""
    for name, factory in (("minimal", minimal_config),
                          ("standard", standard_config),
                          ("full_stack", full_stack_config)):
        cfg = factory()
        assert isinstance(cfg, NewnekoConfig), name
        assert cfg.d_head == cfg.d_model // cfg.n_heads, name
        assert cfg.d_ff > 0, name
        cfg.to_dict()  # round-trippable
        # overrides pass through like the tiny_* factories
        assert factory(d_model=64, n_heads=4).d_model == 64, name
    print("[presets] minimal/standard/full_stack instantiate + overrides OK")


def test_standard_equals_default():
    """standard_config() is field-for-field identical to NewnekoConfig()."""
    std, ref = standard_config(), NewnekoConfig()
    assert std.to_dict() == ref.to_dict(), (
        "standard_config() drifted from NewnekoConfig() defaults: "
        f"{ {k: (v, ref.to_dict()[k]) for k, v in std.to_dict().items() if v != ref.to_dict()[k]} }"
    )
    assert std.d_head == ref.d_head
    print("[presets] standard_config() == NewnekoConfig() (all fields)")


def test_minimal_all_off_and_runnable():
    """minimal: every experimental flag off, and a tiny instance actually forwards."""
    cfg = minimal_config()
    for flag in EXPERIMENT_FLAGS:
        assert getattr(cfg, flag) is False, f"minimal_config left {flag}=True"
    assert cfg.jepa_weight == 0.0
    # smallest runnable proof: construct + loss + backward at tiny dims
    from newneko.model import Newneko1
    torch.manual_seed(0)
    small = minimal_config(vocab_size=64, d_model=64, n_layers=2, n_heads=4,
                           window_size=16, max_seq_len=128)
    model = Newneko1(small)
    tok = torch.randint(0, small.vocab_size, (2, 24))
    loss, _ = model.compute_loss(tok[:, :-1], tok[:, 1:])
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())
    print(f"[presets] minimal: all experiment flags off; tiny forward/backward OK "
          f"(loss={loss.item():.3f})")


def test_full_stack_matches_research_script():
    """full_stack_config() stays in lockstep with research/full_stack_artneko.py."""
    from research.full_stack_artneko import full_config
    ours, theirs = full_stack_config().to_dict(), full_config().to_dict()
    diff = {k: (ours[k], theirs[k]) for k in ours if ours[k] != theirs[k]}
    assert not diff, f"full_stack_config() diverged from research full_config(): {diff}"
    # the mutex resolution documented in both places
    cfg = full_stack_config()
    assert cfg.use_branch_reasoner and not cfg.use_energy_reasoner
    print("[presets] full_stack_config() == research full_config() (all fields)")


def _must_raise(name, **kw):
    try:
        tiny_config(**kw)
    except ValueError:
        return
    raise AssertionError(f"{name}: expected ValueError for {kw}")


def test_switch_dependency_validation():
    """Mutex/dependency combinations are rejected at config time."""
    # pre-existing mutex (regression guard)
    _must_raise("branch+energy", use_branch_reasoner=True, use_energy_reasoner=True)
    _must_raise("adaptive w/o branch", use_adaptive_width=True)
    # appended checks (task #27)
    _must_raise("branch w/o reasoner", use_branch_reasoner=True, use_reasoner=False)
    _must_raise("energy w/o reasoner", use_energy_reasoner=True, use_reasoner=False)
    _must_raise("ponder steps < 1", max_ponder_steps=0)
    _must_raise("ponder_epsilon out of (0,1)", ponder_epsilon=1.5)
    _must_raise("mem_layers out of range", mem_layers=(0, 7))
    _must_raise("retro_layers out of range", use_retro=True, retro_layers=(-1,))
    # legal neighbours of each rejected combo still pass (no over-tightening)
    tiny_config(use_branch_reasoner=True)                    # reasoner on by default
    tiny_config(use_energy_reasoner=True)
    tiny_config(use_reasoner=False)                          # off alone is fine
    tiny_config(mem_layers=(0, 1))
    tiny_config(use_retro=True, retro_layers=(0,))
    print("[presets] dependency/mutex validation: 8 bad combos raise, 5 legal pass")


if __name__ == "__main__":
    test_presets_instantiate()
    test_standard_equals_default()
    test_minimal_all_off_and_runnable()
    test_full_stack_matches_research_script()
    test_switch_dependency_validation()
    print("\nAll config preset tests passed.")
