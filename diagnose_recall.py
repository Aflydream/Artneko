"""Is associative recall unlearned here because of the ARCHITECTURE or because of the SETUP?

THE OBSERVATION THAT PROMPTED THIS
----------------------------------
At d_model=128 / 2 layers / lr=3e-3 / 1500 steps, every arm sits at chance on the needle
and associative-recall tasks -- including a GLOBAL-attention Transformer. Associative recall
is the canonical induction-head task; a 2-layer global Transformer solving it is one of the
most reproducible results in interpretability. If that baseline is at chance, the finding is
about the training setup, not about any architecture, and every conclusion drawn from those
cells would be an artefact.

So: sweep the setup knobs on the CHEAPEST of the failing tasks (associative recall, seq_len
34) and find the region, if any, where the reference model learns. Only once a baseline
learns does an Artneko number on that task mean anything.

Reports the global Transformer first for exactly that reason: it is the instrument check.

Usage:  .venv\\Scripts\\python.exe diagnose_recall.py
        .venv\\Scripts\\python.exe diagnose_recall.py --task needle --steps 2000,8000
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from newneko import NewnekoConfig, TransformerConfig, Newneko1
from baselines.transformer import TransformerLM
from tasks.synthetic import get_task
from train import train, evaluate


def make_task(name: str, seq_len: int):
    if name == "assoc":
        return get_task("associative_recall", n_pairs=16, n_symbols=32), 34
    if name == "needle":
        return get_task("needle", seq_len=seq_len, n_symbols=32), seq_len
    if name == "copy":
        return get_task("copy", length=32, n_symbols=32), 65
    raise KeyError(name)


def run(arm: str, task, T: int, *, d_model, layers, window, lr, steps, batch, seed, device):
    torch.manual_seed(seed)
    V = task.vocab_size
    if arm == "tf_global":
        m = TransformerLM(TransformerConfig(
            vocab_size=V, d_model=d_model, n_layers=layers, n_heads=4,
            window=0, max_seq_len=T + 8))
    elif arm == "artneko":
        m = Newneko1(NewnekoConfig(
            vocab_size=V, d_model=d_model, n_layers=layers, n_heads=4,
            window_size=window, max_seq_len=T + 8, mem_heads=8,
            mem_use_forget_gate=True, mem_phase=True, mem_dual_value=True,
            use_reasoner=False, use_gate=False, use_moe=False))
    else:
        raise KeyError(arm)
    m = m.to(device)
    train(m, task, steps=steps, batch=batch, lr=lr, device=device,
          eval_every=max(1, steps), log=False, lr_schedule="cosine")
    acc = evaluate(m, task, batch, device, n_batches=16)
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="assoc", choices=["assoc", "needle", "copy"])
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--steps", default="1500,6000,20000")
    ap.add_argument("--lrs", default="3e-3,1e-3,3e-4")
    ap.add_argument("--layers", default="2,4")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/paper/diagnose_recall.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)

    task, T = make_task(args.task, args.seq_len)
    steps_list = [int(x) for x in args.steps.split(",")]
    lr_list = [float(x) for x in args.lrs.split(",")]
    layer_list = [int(x) for x in args.layers.split(",")]
    chance = 1.0 / task.n_symbols

    print(f"task={args.task} seq_len={T} chance={chance:.3f} d_model={args.d_model} "
          f"device={dev}")
    print("INSTRUMENT CHECK: tf_global must clear chance before any artneko cell is meaningful.\n")

    results, t0 = [], time.time()
    grid = list(itertools.product(layer_list, lr_list, steps_list))
    print(f"{'arm':>9} {'L':>2} {'lr':>7} {'steps':>6} | {'acc':>6} | {'vs chance':>9}")
    print("-" * 52)
    for arm in ("tf_global", "artneko"):
        best = 0.0
        for layers, lr, steps in grid:
            acc = run(arm, task, T, d_model=args.d_model, layers=layers, window=args.window,
                      lr=lr, steps=steps, batch=args.batch, seed=args.seed, device=dev)
            best = max(best, acc)
            flag = "LEARNS" if acc > 3 * chance else ""
            print(f"{arm:>9} {layers:>2} {lr:>7.0e} {steps:>6} | {acc:>6.3f} | "
                  f"{acc/chance:>8.2f}x {flag}")
            results.append(dict(arm=arm, layers=layers, lr=lr, steps=steps, acc=acc))
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"task": args.task, "chance": chance, "runs": results}, f, indent=2)
        print(f"{'':>9} {'':>2} {'best':>7} {'':>6} | {best:>6.3f} |")
        if arm == "tf_global" and best <= 3 * chance:
            print("\n  INSTRUMENT FAILS: the global Transformer never left chance anywhere in this")
            print("  grid. Do NOT report artneko numbers on this task -- widen the grid (more")
            print("  steps / more layers / lower lr) or treat the task as out of reach at this scale.")
    print(f"\n{time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
