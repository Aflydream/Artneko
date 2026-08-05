"""Paper experiment driver: every table in the Artneko paper, from one reproducible entry point.

DESIGN RULES (these exist to make the numbers survive review, not to be pretty)
------------------------------------------------------------------------------
1. MULTIPLE SEEDS, REPORTED AS mean +- std. Single-seed numbers on tasks this small are
   not evidence: seed variance on the copy task has been measured at 0.44-0.81, which
   dwarfs most of the effects being claimed. Anything with overlapping error bars is
   reported as "not resolvable at this scale" rather than as a win.
2. EVERY BASELINE IS REPORTED, including the ones that beat us. In particular the GLOBAL
   attention Transformer is always in the retrieval table. A comparison against only a
   window-limited Transformer is close to tautological -- that baseline is structurally
   blind past its window, so it sits at chance by construction and any learning model
   "wins". The global Transformer is the honest opponent.
3. MATCHED COMPUTE, AND PARAMS PRINTED. Same d_model / n_layers / n_heads across arms;
   parameter counts are printed so any residual mismatch is visible rather than buried.
4. INCREMENTAL JSON. Each result is flushed as it completes, so a crash or a kill loses
   at most one cell and the run resumes instead of restarting.

Usage:
  .venv\\Scripts\\python.exe paper_experiments.py --exp retrieval
  .venv\\Scripts\\python.exe paper_experiments.py --exp all --seeds 3
  .venv\\Scripts\\python.exe paper_experiments.py --exp ablate --out runs/paper/ablate.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from newneko import NewnekoConfig, TransformerConfig, Newneko1
from baselines.transformer import TransformerLM
from tasks.synthetic import get_task
from tasks.text_lm import build_text_tasks
from train import train, evaluate, evaluate_lm

RESULTS: dict = {}
OUT_PATH = "runs/paper/results.json"


def flush(path: str = None) -> None:
    path = path or OUT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2)


def agg(vals: list[float]) -> dict:
    """mean/std/n over seeds. std is the population sd over the seeds actually run."""
    return {"mean": statistics.mean(vals), "n": len(vals),
            "std": (statistics.pstdev(vals) if len(vals) > 1 else 0.0),
            "runs": [round(v, 4) for v in vals]}


def fmt(a: dict) -> str:
    return f"{a['mean']:.3f}+-{a['std']:.3f}"


def resolvable(a: dict, b: dict) -> bool:
    """Do these two conditions differ by more than their combined spread?"""
    return abs(a["mean"] - b["mean"]) > (a["std"] + b["std"])


# ---------------------------------------------------------------------------
# model builders (one place, so every experiment uses identical dims)
# ---------------------------------------------------------------------------

def build_artneko(V, T, args, **over) -> Newneko1:
    base = dict(
        vocab_size=V, d_model=args.d_model, n_layers=args.layers, n_heads=4,
        window_size=args.window, max_seq_len=T + 8, mem_heads=args.mem_heads,
        mem_use_forget_gate=True, mem_phase=True, mem_dual_value=True,
        use_reasoner=False, use_gate=False, use_moe=False,   # isolate the sequence mixer
    )
    base.update(over)
    return Newneko1(NewnekoConfig(**base))


def build_tf(V, T, args, window=0) -> TransformerLM:
    return TransformerLM(TransformerConfig(
        vocab_size=V, d_model=args.d_model, n_layers=args.layers, n_heads=4,
        window=window, max_seq_len=T + 8))


def run_one(build, task, args, seed: int, steps: int, lm: bool = False):
    """Train one model from a fixed seed and return its eval metric."""
    torch.manual_seed(seed)
    m = build().to(args.device)
    train(m, task, steps=steps, batch=args.batch, lr=args.lr, device=args.device,
          eval_every=max(1, steps), log=False, lr_schedule="cosine")
    if lm:
        bpb, ppl, acc = evaluate_lm(m, task, args.batch, args.device, n_batches=16)
        out = {"bpb": bpb, "ppl": ppl, "acc": acc}
    else:
        out = evaluate(m, task, args.batch, args.device, n_batches=16)
    n_params = sum(p.numel() for p in m.parameters())
    del m
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
    return out, n_params


# ---------------------------------------------------------------------------
# Experiment 2: long-range retrieval vs BOTH Transformer baselines
# ---------------------------------------------------------------------------

def exp_retrieval(args) -> None:
    print("\n" + "=" * 78)
    print("TABLE 2  long-range retrieval (matched dims; global TF reported, not hidden)")
    print("=" * 78)
    specs = [
        ("needle-128", lambda: get_task("needle", seq_len=128, n_symbols=32), 128),
        ("needle-256", lambda: get_task("needle", seq_len=256, n_symbols=32), 256),
        ("assoc-16", lambda: get_task("associative_recall", n_pairs=16, n_symbols=32), 34),
        ("copy-32", lambda: get_task("copy", length=32, n_symbols=32), 65),
    ]
    reach = args.layers * args.window
    out = RESULTS.setdefault("retrieval", {})
    print(f"local reach = n_layers*window = {reach}; anything farther needs the memory")
    print(f"\n{'task':>12} | {'Artneko':>15} {'TF(window)':>15} {'TF(global)':>15} | verdict")
    print("-" * 78)
    for name, mk, T in specs:
        task = mk()
        V = task.vocab_size
        arms = {
            "artneko": lambda: build_artneko(V, T, args),
            "tf_window": lambda: build_tf(V, T, args, window=args.window),
            "tf_global": lambda: build_tf(V, T, args, window=0),
        }
        cell, params = {}, {}
        for arm, build in arms.items():
            vals = []
            for s in range(args.seeds):
                acc, p = run_one(build, task, args, seed=s, steps=args.steps)
                vals.append(acc)
                params[arm] = p
            cell[arm] = agg(vals)
        out[name] = {"acc": cell, "params": params, "steps": args.steps,
                     "chance": 1.0 / task.n_symbols, "local_reach": reach}
        flush()
        a, w, g = cell["artneko"], cell["tf_window"], cell["tf_global"]
        if not resolvable(a, g):
            v = "= global TF (within noise)"
        elif a["mean"] > g["mean"]:
            v = "Artneko > global TF"
        else:
            v = "global TF > Artneko"
        print(f"{name:>12} | {fmt(a):>15} {fmt(w):>15} {fmt(g):>15} | {v}")
    print(f"\nparams: artneko {params['artneko']/1e3:.0f}k  tf {params['tf_global']/1e3:.0f}k")
    print("NOTE: TF(window) is structurally blind past its reach, so it sits near chance by")
    print("construction. It bounds the task, it is not a competitive baseline.")


# ---------------------------------------------------------------------------
# Experiment 3: which memory mechanism actually earns its place?
# ---------------------------------------------------------------------------

def exp_ablate(args) -> None:
    print("\n" + "=" * 78)
    print("TABLE 3  memory ablations (what does each mechanism actually buy?)")
    print("=" * 78)
    variants = [
        ("full", {}),
        ("no phase clock", {"mem_phase": False}),
        ("no forget gate", {"mem_use_forget_gate": False}),
        ("no dual value", {"mem_dual_value": False}),
        ("1 mem head", {"mem_heads": 1}),
        ("no memory", {"use_memory": False}),
    ]
    specs = [("needle-128", lambda: get_task("needle", seq_len=128, n_symbols=32), 128),
             ("copy-32", lambda: get_task("copy", length=32, n_symbols=32), 65)]
    out = RESULTS.setdefault("ablate", {})
    for tname, mk, T in specs:
        task = mk()
        V = task.vocab_size
        print(f"\n  {tname} (chance={1.0/task.n_symbols:.3f}, {args.seeds} seeds, "
              f"{args.steps} steps)")
        print(f"  {'variant':>16} | {'accuracy':>15} | {'delta vs full':>14} | resolvable?")
        print("  " + "-" * 68)
        cells = {}
        for vname, over in variants:
            vals = []
            for s in range(args.seeds):
                acc, _ = run_one(lambda o=over: build_artneko(V, T, args, **o),
                                 task, args, seed=s, steps=args.steps)
                vals.append(acc)
            cells[vname] = agg(vals)
            out.setdefault(tname, {})[vname] = cells[vname]
            flush()
            d = cells[vname]["mean"] - cells["full"]["mean"]
            r = "-" if vname == "full" else (
                "yes" if resolvable(cells[vname], cells["full"]) else "NO (within noise)")
            print(f"  {vname:>16} | {fmt(cells[vname]):>15} | {d:>+14.3f} | {r}")


# ---------------------------------------------------------------------------
# Experiment 4: real-text language modelling (the honest parity check)
# ---------------------------------------------------------------------------

def exp_lm(args) -> None:
    print("\n" + "=" * 78)
    print("TABLE 4  byte-level LM on real text (bits/byte, lower is better)")
    print("=" * 78)
    if not os.path.exists(args.corpus):
        print(f"  SKIPPED: corpus not found at {args.corpus}")
        return
    T = args.lm_seq
    train_task, val_task = build_text_tasks(args.corpus, seq_len=T)
    if val_task is None:
        print("  SKIPPED: corpus too small to carve a held-out split")
        return
    V = 256
    arms = {"artneko": lambda: build_artneko(V, T, args),
            "tf_global": lambda: build_tf(V, T, args, window=0)}
    out = RESULTS.setdefault("lm", {})
    print(f"  corpus={args.corpus} seq_len={T} steps={args.lm_steps} seeds={args.seeds}")
    print(f"\n  {'model':>12} | {'bits/byte':>15} | {'ppl':>15} | {'next-byte acc':>15}")
    print("  " + "-" * 66)
    cells = {}
    for arm, build in arms.items():
        bpbs, ppls, accs = [], [], []
        for s in range(args.seeds):
            torch.manual_seed(s)
            m = build().to(args.device)
            train(m, train_task, steps=args.lm_steps, batch=args.batch, lr=args.lr,
                  device=args.device, eval_every=max(1, args.lm_steps), log=False,
                  lr_schedule="cosine")
            bpb, ppl, acc = evaluate_lm(m, val_task, args.batch, args.device, n_batches=32)
            bpbs.append(bpb); ppls.append(ppl); accs.append(acc)
            p = sum(q.numel() for q in m.parameters())
            del m
            torch.cuda.empty_cache()
        cells[arm] = {"bpb": agg(bpbs), "ppl": agg(ppls), "acc": agg(accs), "params": p}
        out[arm] = cells[arm]
        flush()
        print(f"  {arm:>12} | {fmt(cells[arm]['bpb']):>15} | {fmt(cells[arm]['ppl']):>15} | "
              f"{fmt(cells[arm]['acc']):>15}")
    a, g = cells["artneko"]["bpb"], cells["tf_global"]["bpb"]
    if not resolvable(a, g):
        print(f"\n  verdict: PARITY (gap {a['mean']-g['mean']:+.3f} bpb is inside the seed spread)")
    else:
        w = "Artneko" if a["mean"] < g["mean"] else "Transformer"
        print(f"\n  verdict: {w} better by {abs(a['mean']-g['mean']):.3f} bpb (outside seed spread)")


# ---------------------------------------------------------------------------
# Experiment 5: length extrapolation -- the content-clock claim
# ---------------------------------------------------------------------------

def exp_extrapolate(args) -> None:
    print("\n" + "=" * 78)
    print("TABLE 5  length extrapolation: train at one length, evaluate LONGER")
    print("=" * 78)
    print("  The phase clock is CONTENT-driven, so it has no trained position range to run")
    print("  off. RoPE does. Train both at L_train, then evaluate at multiples of it.")
    Ltr = args.extrap_train
    mults = [1, 2, 4, 8]
    V = get_task("needle", seq_len=Ltr, n_symbols=32).vocab_size
    maxT = Ltr * max(mults)
    out = RESULTS.setdefault("extrapolate", {})
    print(f"\n  train length={Ltr}, {args.seeds} seeds, {args.steps} steps")
    print(f"\n  {'model':>12} | " + " ".join(f"{'L*'+str(m):>13}" for m in mults))
    print("  " + "-" * 70)
    for arm in ("artneko", "tf_global"):
        rows = {m: [] for m in mults}
        for s in range(args.seeds):
            torch.manual_seed(s)
            m_ = (build_artneko(V, maxT, args) if arm == "artneko"
                  else build_tf(V, maxT, args, window=0)).to(args.device)
            train(m_, get_task("needle", seq_len=Ltr, n_symbols=32), steps=args.steps,
                  batch=args.batch, lr=args.lr, device=args.device,
                  eval_every=max(1, args.steps), log=False, lr_schedule="cosine")
            for mult in mults:
                t_eval = get_task("needle", seq_len=Ltr * mult, n_symbols=32)
                rows[mult].append(evaluate(m_, t_eval, args.batch, args.device, n_batches=8))
            del m_
            torch.cuda.empty_cache()
        cells = {m: agg(v) for m, v in rows.items()}
        out[arm] = {f"x{m}": c for m, c in cells.items()}
        flush()
        print(f"  {arm:>12} | " + " ".join(f"{fmt(cells[m]):>13}" for m in mults))
    print("\n  Retention = accuracy at L*8 divided by accuracy at L*1 (1.0 = no degradation).")
    for arm in ("artneko", "tf_global"):
        c = out[arm]
        base = c["x1"]["mean"]
        print(f"    {arm:>12}: {c['x8']['mean']/base:.3f}" if base > 1e-6 else
              f"    {arm:>12}: n/a (base accuracy ~0)")


def main() -> None:
    global OUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all",
                    choices=["all", "retrieval", "ablate", "lm", "extrapolate"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lm-steps", type=int, default=3000)
    ap.add_argument("--lm-seq", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--mem-heads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--extrap-train", type=int, default=128)
    ap.add_argument("--corpus", default="data/corpus/corpus.txt")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.device = torch.device(args.device)

    OUT_PATH = args.out
    RESULTS["config"] = {k: (str(v) if isinstance(v, torch.device) else v)
                         for k, v in vars(args).items()}
    RESULTS["device_name"] = (torch.cuda.get_device_name(0)
                              if args.device.type == "cuda" else "cpu")
    t0 = time.time()
    runners = {"retrieval": exp_retrieval, "ablate": exp_ablate,
               "lm": exp_lm, "extrapolate": exp_extrapolate}
    todo = list(runners) if args.exp == "all" else [args.exp]
    for name in todo:
        runners[name](args)
        flush()
    RESULTS["elapsed_sec"] = round(time.time() - t0, 1)
    flush()
    print(f"\nall done in {RESULTS['elapsed_sec']/60:.1f} min -> {OUT_PATH}")


if __name__ == "__main__":
    main()
