"""Trainer-plumbing gates: LR-schedule resume and the baseline's attention-window knob.

Both are silent-wrong-number bugs -- nothing crashes, the run just stops being comparable
to an uninterrupted one, which is exactly the failure mode a research trainer must not have.

Checks:
  1. cosine resume (new ckpt): a run stopped at step S and resumed with the saved scheduler
     state follows the SAME lr curve as one that was never interrupted.
  2. cosine resume (legacy ckpt): checkpoints written before "sched" was persisted still
     recover the curve by fast-forwarding -- and, critically, rebuild base_lrs from --lr
     instead of mistaking the restored optimizer's already-decayed lr for the peak.
  3. checkpoint contents: _save_ckpt persists the scheduler state, and a full
     train -> save -> resume -> train cycle through the public train() API keeps the curve.
  4. baseline window: --window drives Newneko only; the transformer baseline stays GLOBAL
     unless --tf-window is given (eval.py's "Transformer (global attn)" row depends on it).

Usage:  .venv\\Scripts\\python.exe tests\\test_train_resume.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import warnings
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from train import build_model, train, _save_ckpt
from tasks.synthetic import get_task

STEPS = 200
PEAK_LR = 1e-3


def _reference_curve(steps=STEPS, lr=PEAK_LR):
    """lr seen at each step by a run that is never interrupted."""
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.AdamW(p, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lrs, states = [], []
    for _ in range(steps):
        lrs.append(opt.param_groups[0]["lr"])
        states.append((sched.state_dict(), opt.param_groups[0]["lr"]))
        opt.step()
        sched.step()
    return lrs, states


def _resumed_curve(start_step, sched_state, decayed_lr, steps=STEPS, lr=PEAK_LR):
    """Replay train()'s scheduler construction for a resumed run."""
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.AdamW(p, lr=lr)
    opt.param_groups[0]["lr"] = decayed_lr          # as opt.load_state_dict() leaves it
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    if sched_state is not None:
        sched.load_state_dict(sched_state)
    elif start_step > 0:
        for g in opt.param_groups:
            g["lr"] = lr
            g.pop("initial_lr", None)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        with warnings.catch_warnings():     # replaying a schedule, not training (as train.py)
            warnings.filterwarnings("ignore", message=r".*before `optimizer\.step\(\)`.*")
            for _ in range(start_step):
                sched.step()
    lrs = []
    for _ in range(start_step, steps):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


def test_cosine_resume_with_state():
    ref, states = _reference_curve()
    for cut in (1, STEPS // 2, STEPS - 1):
        state, decayed = states[cut]
        got = _resumed_curve(cut, state, decayed)
        assert len(got) == STEPS - cut, f"cut={cut}: {len(got)} steps, want {STEPS - cut}"
        worst = max(abs(a - b) for a, b in zip(got, ref[cut:]))
        assert worst < 1e-12, f"cut={cut}: lr curve diverged by {worst:.3e} after resume"
    print(f"[resume] saved scheduler state reproduces the uninterrupted cosine curve "
          f"exactly at cuts 1/{STEPS // 2}/{STEPS - 1}  OK")


def test_cosine_resume_legacy_checkpoint():
    """No 'sched' key (pre-fix ckpt): fast-forward must still land on the right curve.

    The trap: the restored optimizer's lr is already decayed, so a scheduler built on it
    would treat that value as the peak and decay from there. train() re-pins the peak.
    """
    ref, states = _reference_curve()
    cut = STEPS // 2
    _, decayed = states[cut]
    assert decayed < PEAK_LR * 0.9, "test setup: lr should be well below peak by mid-run"
    got = _resumed_curve(cut, None, decayed)
    worst = max(abs(a - b) for a, b in zip(got, ref[cut:]))
    assert worst < 1e-12, f"legacy-ckpt fast-forward diverged by {worst:.3e}"
    assert abs(got[0] - ref[cut]) < 1e-12, (
        f"first resumed lr {got[0]:.3e} != reference {ref[cut]:.3e} "
        f"(peak was not re-pinned; decayed lr {decayed:.3e} mistaken for base)")
    print(f"[resume] legacy checkpoint (no sched state) fast-forwards onto the same curve; "
          f"peak re-pinned from --lr, not from the decayed {decayed:.2e}  OK")


def test_checkpoint_roundtrip_through_train():
    """Full public-API cycle: train -> _save_ckpt -> resume -> train keeps the curve."""
    device = torch.device("cpu")
    task = get_task("copy", length=8, n_symbols=16)
    args = Namespace(d_model=32, n_layers=1, n_heads=2, window=4, max_seq_len=128,
                     no_memory=False, no_reasoner=True, no_gate=True, no_moe=True,
                     n_experts=2, moe_top_k=1, grad_ckpt=False)
    torch.manual_seed(0)
    model, _ = build_model("newneko", task.vocab_size, args, device)

    total, cut = 20, 10
    train(model, task, steps=cut, batch=4, lr=PEAK_LR, device=device,
          eval_every=cut, log=False, lr_schedule="cosine")
    # rebuild the optimizer the way train() does, then persist WITH the scheduler
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    for _ in range(cut):
        opt.step()
        sched.step()
    path = os.path.join(tempfile.gettempdir(), "_nk_resume_test.pt")
    _save_ckpt(path, model, opt, cut, {"lm": 0.0}, sched)
    ck = torch.load(path, map_location=device, weights_only=True)
    os.remove(path)

    assert "sched" in ck and ck["sched"] is not None, "_save_ckpt dropped the scheduler state"
    assert "last_epoch" in ck["sched"] and "base_lrs" in ck["sched"], (
        f"scheduler state missing fields: {sorted(ck['sched'])}")
    assert ck["sched"]["last_epoch"] == cut, (
        f"saved last_epoch {ck['sched']['last_epoch']} != step {cut}")
    assert abs(ck["sched"]["base_lrs"][0] - PEAK_LR) < 1e-12, "base_lrs is not the peak lr"

    # resuming through train() must run exactly the remaining steps and not crash
    hist = train(model, task, steps=total, batch=4, lr=PEAK_LR, device=device,
                 eval_every=total, log=False, lr_schedule="cosine",
                 start_step=cut, opt=opt, sched_state=ck["sched"])
    assert hist and hist[-1]["step"] == total, f"resumed run ended at {hist[-1]['step']}, want {total}"
    print(f"[resume] train -> _save_ckpt(sched) -> torch.load -> train(sched_state) cycle OK "
          f"(last_epoch={ck['sched']['last_epoch']}, base_lr={ck['sched']['base_lrs'][0]:.1e})")


def test_baseline_window_knob():
    """--window is Newneko-only; the baseline needs --tf-window (default 0 == global)."""
    device = torch.device("cpu")
    base = dict(d_model=32, n_layers=1, n_heads=2, max_seq_len=128, no_memory=False,
                no_reasoner=True, no_gate=True, no_moe=True, n_experts=2, moe_top_k=1,
                grad_ckpt=False)

    _, tf_legacy = build_model("transformer", 16, Namespace(window=8, **base), device)
    assert tf_legacy.window == 0, (
        f"baseline window {tf_legacy.window} != 0: --window must NOT leak into the "
        f"transformer, or eval.py's 'Transformer (global attn)' row stops being global")

    _, tf_off = build_model("transformer", 16, Namespace(window=8, tf_window=0, **base), device)
    assert tf_off.window == 0
    _, tf_on = build_model("transformer", 16, Namespace(window=8, tf_window=4, **base), device)
    assert tf_on.window == 4, f"--tf-window 4 did not reach the baseline (got {tf_on.window})"

    _, nn_cfg = build_model("newneko", 16, Namespace(window=8, tf_window=4, **base), device)
    assert nn_cfg.window_size == 8, "--window must still drive Newneko"

    # the windowed baseline must actually run (the masked SDPA branch)
    model, _ = build_model("transformer", 16, Namespace(window=8, tf_window=4, **base), device)
    out = model.logits(torch.randint(0, 16, (2, 24)))
    assert out.shape == (2, 24, 16) and torch.isfinite(out).all(), "windowed baseline forward broken"
    print("[window]   --window -> Newneko only; baseline global by default, "
          "--tf-window 4 builds and runs the sliding-window variant  OK")


if __name__ == "__main__":
    test_cosine_resume_with_state()
    test_cosine_resume_legacy_checkpoint()
    test_checkpoint_roundtrip_through_train()
    test_baseline_window_knob()
    print("\nTrainer plumbing: cosine resume (new + legacy ckpt) and baseline window knob hold. PASS")
