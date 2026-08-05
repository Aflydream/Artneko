"""Interleaved A/B microbenchmark for the delta-scan optimisations.

WHY INTERLEAVED
---------------
This is a laptop GPU with aggressive power management: after a sustained load the SM
clock drops to ~1545 MHz against a 3090 MHz ceiling, so the SAME code measured before
and after a heavy test run differed by 5x (3.7 ms vs 17.8 ms). Any A/B that times
variant A, then variant B, is measuring the clock ramp, not the code.

So every variant is timed in the SAME loop, alternating on each repetition, and the
MEDIAN of per-repetition times is reported. Drift affects both arms equally and cancels.
Clock state is printed alongside so a throttled run is visible rather than silent.

VARIANTS
--------
  split : two batched matmuls per Hillis-Steele round (A and B scanned separately)
  fused : one batched matmul per round -- both updates left-multiply by the same
          Ah[:, d:], so [A | B] travels as one block. Bitwise identical to `split`.

Usage:  .venv\\Scripts\\python.exe bench_scan.py
        .venv\\Scripts\\python.exe bench_scan.py --lengths 2048,8192,32768
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from newneko.config import NewnekoConfig
from newneko.modules.memory import EpisodicMemory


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


def scan_split(Amat, Bmat, gg, kd):
    """Previous implementation: A and B scanned with a separate matmul each."""
    Ah, Bh = Amat.clone(), Bmat.clone()
    d = 1
    while d < gg:
        updB = torch.matmul(Ah[:, d:], Bh[:, :-d]).add_(Bh[:, d:])
        updA = torch.matmul(Ah[:, d:], Ah[:, :-d])
        Bh.narrow(1, d, gg - d).copy_(updB)
        Ah.narrow(1, d, gg - d).copy_(updA)
        d *= 2
    return Ah, Bh


def scan_fused(Amat, Bmat, gg, kd):
    """Current implementation: [A | B] as one block, one matmul per round."""
    AB = torch.cat([Amat, Bmat], dim=-1)
    d = 1
    while d < gg:
        upd = torch.matmul(AB[:, d:, :, :kd], AB[:, :-d])
        upd[..., kd:].add_(AB[:, d:, :, kd:])
        AB.narrow(1, d, gg - d).copy_(upd)
        d *= 2
    return AB[..., :kd], AB[..., kd:]


def interleaved(variants: dict, reps: int, inner: int) -> dict:
    """Time every variant in one loop, alternating per rep. Returns median ms per call."""
    for fn in variants.values():                       # warm up all arms together
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    samples = {k: [] for k in variants}
    for _ in range(reps):
        for name, fn in variants.items():              # alternate within the rep
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(inner):
                fn()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - t0) / inner * 1000)
    return {k: statistics.median(v) for k, v in samples.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="2048,8192,32768")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--mem-heads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--inner", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    lengths = [int(x) for x in args.lengths.split(",")]

    print(f"interleaved A/B, {args.reps} reps x {args.inner} calls, median reported")
    print(f"device={dev}  clocks at start: {gpu_clock()}\n")

    # ---- 1. the scan kernel in isolation ----
    cfg = NewnekoConfig(d_model=args.d_model, n_heads=4, mem_heads=args.mem_heads,
                        max_seq_len=max(lengths) + 8)
    mem = EpisodicMemory(cfg).to(dev).eval()
    kd, hd, C, BH = mem.kd, mem.hd, mem.chunk, args.mem_heads
    print("Hillis-Steele scan alone (the 64% hot spot):")
    print(f"  {'T':>7} {'nb':>5} {'rounds':>7} | {'split ms':>9} {'fused ms':>9} | {'speedup':>8}")
    for T in lengths:
        nb = T // C
        torch.manual_seed(0)
        A = (torch.randn(BH, nb, kd, kd, device=dev) / kd ** 0.5) * 0.9
        B = torch.randn(BH, nb, kd, hd, device=dev) * 0.1
        r = interleaved({"split": lambda A=A, B=B, nb=nb: scan_split(A, B, nb, kd),
                         "fused": lambda A=A, B=B, nb=nb: scan_fused(A, B, nb, kd)},
                        args.reps, args.inner)
        a0, b0 = scan_split(A, B, nb, kd)
        a1, b1 = scan_fused(A, B, nb, kd)
        diff = max(float((a0 - a1).abs().max()), float((b0 - b1).abs().max()))
        assert diff == 0.0, f"fused scan diverged from split at T={T}: {diff:.2e}"
        print(f"  {T:>7} {nb:>5} {nb.bit_length()-1:>7} | {r['split']:>9.3f} {r['fused']:>9.3f} | "
              f"{r['split']/r['fused']:>7.2f}x")

    # ---- 2. the whole memory module (scan is one part of it) ----
    print(f"\nfull EpisodicMemory forward (projections + gates + scan):")
    print(f"  {'T':>7} | {'ms':>8}")
    for T in lengths:
        H = torch.randn(1, T, args.d_model, device=dev)
        with torch.no_grad():
            r = interleaved({"mem": lambda H=H: mem(H)}, args.reps, args.inner)
        print(f"  {T:>7} | {r['mem']:>8.3f}")

    print(f"\nclocks at end: {gpu_clock()}")
    print("if the SM clock fell well below max, the absolute ms are throttled -- the A/B ratio")
    print("is still valid (both arms saw the same clock), the absolute numbers are not.")


if __name__ == "__main__":
    main()
