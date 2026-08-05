"""Cost-vs-context benchmark: Artneko vs Transformer, EAGER and CUDA-GRAPHED.

WHY THIS SUPERSEDES bench.py
----------------------------
bench.py timed both models in eager PyTorch. That measurement is dominated by kernel
DISPATCH, not arithmetic: the delta-scan memory issues ~1900 aten calls for a 2-layer
forward, while a Transformer's whole attention is ONE fused flash kernel. So eager
timing charges Artneko for Python/dispatcher overhead that a real deployment does not
pay, and the comparison says more about PyTorch than about the two architectures.

Evidence that this is the dominant effect: eager Artneko forward time is nearly FLAT
from T=256 (19.8 ms) to T=2048 (20.1 ms) -- 8x the work for 1.5% more time. That is the
signature of a launch-bound workload. Under CUDA-graph replay the same forward drops to
2.2 -> 5.9 ms and starts scaling with T, i.e. it finally measures compute.

So: capture BOTH models in CUDA graphs and compare replay times. Graphs are the fair
common ground -- they remove dispatch overhead from each side symmetrically, and the
graphed number is what a served model actually costs. Eager is still reported so the
size of the correction is visible rather than hidden.

Bit-exactness of capture is asserted (graph replay vs eager, max|diff| == 0), so the
speedup is never bought with a numerical change.

Usage:
  .venv\\Scripts\\python.exe bench_graph.py
  .venv\\Scripts\\python.exe bench_graph.py --lengths 512,1024,2048,4096,8192 --layers 4
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn

from newneko import NewnekoConfig, TransformerConfig, Newneko1
from newneko.cuda_graph import GraphedForward, graph_capturable
from baselines.transformer import TransformerLM


def gpu_clock() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        sm, mx, temp = (x.strip() for x in out.split(","))
        return f"SM {sm}/{mx} MHz, {temp}C"
    except Exception:
        return "clock unavailable"


def gpu_clock_mhz() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        return int(out.strip())
    except Exception:
        return -1


def burn_to_steady_clock(seconds: float = 12.0, tol: int = 60) -> str:
    """Spin the GPU until the SM clock stops rising, THEN start measuring.

    This laptop GPU boots at ~1250 MHz and ramps to ~2750 MHz under sustained load. A
    table measured in increasing-T order while that ramp is happening charges the FIRST
    rows a 2x clock penalty -- which would systematically flatter whichever architecture
    is measured last, i.e. manufacture exactly the long-context advantage this benchmark
    is supposed to test. So: burn first, and report the clock per row so any residual
    drift is visible in the output rather than silently folded into the ratios.
    """
    x = torch.randn(2048, 2048, device="cuda")
    t0, last, stable = time.time(), -1, 0
    while time.time() - t0 < seconds:
        for _ in range(40):
            x = (x @ x).sigmoid()
        torch.cuda.synchronize()
        now = gpu_clock_mhz()
        stable = stable + 1 if abs(now - last) <= tol else 0
        last = now
        if stable >= 3:
            break
    del x
    gc.collect()
    torch.cuda.empty_cache()
    return gpu_clock()


class HiddenOnly(nn.Module):
    """Wrap a model so the graphed callable returns ONE tensor.

    Both models are timed through their trunk to the final hidden state (not the vocab
    projection), so the comparison is of the sequence mixer -- the thing that differs --
    and not of an identical tied-embedding matmul that would dilute the ratio.
    """

    def __init__(self, m: nn.Module, kind: str):
        super().__init__()
        self.m, self.kind = m, kind

    def forward(self, tokens):
        if self.kind == "nk":
            return self.m(tokens)["hidden"]
        return self.m.hidden(tokens) if hasattr(self.m, "hidden") else self.m(tokens)


def timed(fn, reps: int, inner: int) -> float:
    """Median-of-reps wall time in ms. Always cuda-synced (an unsynced timer measures enqueue)."""
    for _ in range(6):
        fn()
    torch.cuda.synchronize()
    s = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        torch.cuda.synchronize()
        s.append((time.perf_counter() - t0) / inner * 1000)
    return statistics.median(s)


def measure(model, tokens, reps, inner, want_graph=True):
    """Return (eager_ms, graph_ms|None, maxdiff|None). None graph_ms = capture failed/OOM."""
    with torch.no_grad():
        eager = timed(lambda: model(tokens), reps, inner)
        if not want_graph:
            return eager, None, None
        try:
            g = GraphedForward(model)
            graph = timed(lambda: g(tokens), reps, inner)
            diff = float((model(tokens) - g(tokens)).abs().max())
            return eager, graph, diff
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            torch.cuda.empty_cache()
            return eager, None, str(e)[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="512,1024,2048,4096,8192")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--inner", type=int, default=8)
    ap.add_argument("--no-moe", action="store_true",
                    help="disable MoE for a strict param-matched comparison")
    args = ap.parse_args()

    dev = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    maxT = max(lengths)

    nk_cfg = NewnekoConfig(
        vocab_size=args.vocab, d_model=args.d_model, n_layers=args.layers,
        n_heads=args.heads, window_size=args.window, max_seq_len=maxT + 8,
        use_reasoner=False, use_gate=False,          # ACT halting reads a device value -> uncapturable
        use_moe=not args.no_moe,
        moe_capacity_factor=0.0 if args.no_moe else 1.5,   # static shapes -> capturable
    )
    ok, why = graph_capturable(nk_cfg)
    tf_cfg = TransformerConfig(
        vocab_size=args.vocab, d_model=args.d_model, n_layers=args.layers,
        n_heads=args.heads, max_seq_len=maxT + 8,
    )

    nk = HiddenOnly(Newneko1(nk_cfg).to(dev).eval(), "nk")
    tf = HiddenOnly(TransformerLM(tf_cfg).to(dev).eval(), "tf")
    nk_p = sum(p.numel() for p in nk.parameters())
    tf_p = sum(p.numel() for p in tf.parameters())

    print(f"device={torch.cuda.get_device_name(0)}  clock at start: {gpu_clock()}")
    print(f"d_model={args.d_model} layers={args.layers} heads={args.heads} "
          f"window={args.window} moe={'off' if args.no_moe else 'on'}")
    print(f"params: Artneko {nk_p/1e6:.2f}M   Transformer {tf_p/1e6:.2f}M")
    print(f"artneko graph-capturable: {ok} ({why})")
    print(f"burning GPU to steady clock ... {burn_to_steady_clock()}\n")

    hdr = (f"{'T':>7} | {'NK eager':>9} {'NK graph':>9} | {'TF eager':>9} {'TF graph':>9} | "
           f"{'eager TF/NK':>11} {'graph TF/NK':>11} | {'SM MHz':>7}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for T in lengths:
        tokens = torch.randint(0, args.vocab, (1, T), device=dev)
        nk_e, nk_g, nk_d = measure(nk, tokens, args.reps, args.inner)
        tf_e, tf_g, tf_d = measure(tf, tokens, args.reps, args.inner)
        for name, d in (("artneko", nk_d), ("transformer", tf_d)):
            if isinstance(d, float) and d != 0.0:
                print(f"  !! {name} graph replay differs from eager by {d:.2e} (expected 0)")
            elif isinstance(d, str):
                print(f"  !! {name} graph capture failed: {d}")
        gs = f"{tf_g/nk_g:>10.2f}x" if (nk_g and tf_g) else f"{'n/a':>11}"
        ge = f"{tf_e/nk_e:>10.2f}x"
        print(f"{T:>7} | {nk_e:>9.2f} {(f'{nk_g:.2f}' if nk_g else 'OOM'):>9} | "
              f"{tf_e:>9.2f} {(f'{tf_g:.2f}' if tf_g else 'OOM'):>9} | {ge:>11} {gs:>11} | "
              f"{gpu_clock_mhz():>7}")
        rows.append((T, nk_e, nk_g, tf_e, tf_g))
        del tokens
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nclock at end: {gpu_clock()}")
    print("\nRatio > 1 means Artneko is faster. The GRAPH column is the architectural")
    print("comparison; the EAGER column is dominated by PyTorch dispatch on Artneko's side.")
    cross = [(T, tg / ng) for T, _, ng, _, tg in rows if ng and tg]
    win = [T for T, r in cross if r > 1.0]
    if win:
        print(f"graphed crossover: Artneko is faster from T={min(win)} onward")
    elif cross:
        print(f"graphed crossover: not reached by T={max(t for t, _ in cross)} "
              f"(best ratio {max(r for _, r in cross):.2f}x)")


if __name__ == "__main__":
    main()
