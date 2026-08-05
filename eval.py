"""Phase-1 scorecard: does the episodic memory actually buy long-range recall?

The decisive ablation. On the COPY task with copy distance far larger than the
stacked local reach (n_layers * window), we compare:

  * Newneko (full)        -- local window + episodic memory
  * Newneko (no memory)   -- local window only (ablation)
  * Transformer (global)  -- sees everything at O(T^2) (reference upper bound)

Expectation: memory-off Newneko is stuck near chance (it cannot see past its window);
memory-on Newneko recovers most/all of the accuracy that the global Transformer gets,
but at a fraction of the activated parameters -- the whole thesis in miniature.

Usage:  .venv\\Scripts\\python.exe eval.py --steps 600
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from train import build_model, train, evaluate
from tasks.synthetic import get_task


def make_args(**over) -> SimpleNamespace:
    base = dict(
        d_model=128, n_layers=4, n_heads=4, window=8, max_seq_len=2048,
        n_experts=8, moe_top_k=2,
        no_memory=False, no_reasoner=False, no_gate=False, no_moe=False,
    )
    base.update(over)
    return SimpleNamespace(**base)


def run_variant(kind, cfg_over, task, *, steps, batch, lr, device):
    args = make_args(**cfg_over)
    model, _ = build_model(kind, task.vocab_size, args, device)
    train(model, task, steps=steps, batch=batch, lr=lr, device=device,
          eval_every=max(1, steps // 2), log=False)
    acc = evaluate(model, task, batch, device, n_batches=16)
    return model.num_parameters(active=True), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--length", type=int, default=16)
    ap.add_argument("--n-symbols", type=int, default=32)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device)
    task = get_task("copy", length=args.length, n_symbols=args.n_symbols)
    print(f"Copy task: seq_len={task.seq_len} (copy distance ~{task.length}) "
          f"vs window={args.window}  |  device={device}\n")

    variants = [
        ("Newneko (full: window+memory)", "newneko", dict(window=args.window, n_layers=args.n_layers)),
        ("Newneko (ablation: no memory)", "newneko", dict(window=args.window, n_layers=args.n_layers, no_memory=True)),
        ("Transformer (global attn)", "transformer", dict(n_layers=args.n_layers)),
    ]

    rows = []
    for name, kind, over in variants:
        torch.manual_seed(args.seed)
        active, acc = run_variant(kind, over, task, steps=args.steps, batch=args.batch,
                                  lr=args.lr, device=device)
        rows.append((name, active, acc))
        print(f"  {name:34s} active/token={active:>9,}  acc={acc:.3f}")

    full = next(a for n, _, a in rows if "full" in n)
    abl = next(a for n, _, a in rows if "no memory" in n)
    tf_acc = next(a for n, _, a in rows if "Transformer" in n)
    full_p = next(p for n, p, _ in rows if "full" in n)
    tf_p = next(p for n, p, _ in rows if "Transformer" in n)
    print("\nVerdict:")
    print(f"  memory ON  acc = {full:.3f}")
    print(f"  memory OFF acc = {abl:.3f}")
    if full > abl + 0.15:
        print("  [ablation] Episodic memory delivers long-range recall the window alone cannot. PASS")
    else:
        print("  [ablation] No clear memory benefit yet; increase --steps or --n-pairs, or check config.")
    # The ablation above only compares Newneko against itself. Report the cross-model result too:
    # a memory-vs-no-memory win says nothing about whether the architecture beats the incumbent,
    # and quoting the ablation alone reads as a Transformer win when it is not one.
    print(f"\n  vs baseline: Newneko {full:.3f} @ {full_p:,} active/token   "
          f"Transformer {tf_acc:.3f} @ {tf_p:,} active/token")
    if full >= tf_acc and full_p <= tf_p:
        print("  [baseline] Newneko matches/beats the global Transformer at no greater active cost.")
    elif full >= tf_acc:
        print(f"  [baseline] Accuracy matched/beaten, but at {full_p / tf_p:.2f}x the active params "
              f"-- not yet a compute win.")
    else:
        print(f"  [baseline] Newneko is BEHIND the global Transformer ({full:.3f} vs {tf_acc:.3f}) "
              f"at {full_p / tf_p:.2f}x the active params. The ablation above is a mechanism check, "
              f"NOT evidence of an architectural advantage.")


if __name__ == "__main__":
    main()
