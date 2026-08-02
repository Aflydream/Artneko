"""Run every test file in this directory in one command.

The suite is deliberately dependency-free (no pytest -- see requirements.txt: torch + numpy
only), so each test file is a standalone script with a ``__main__`` block. That made "run the
whole suite" a manual loop over 20+ files, which is how a red test hides. This runner executes
each file in a fresh subprocess (so a crash or a leaked global cannot take the rest down with
it), prints one line per file, and exits non-zero if anything failed -- usable as a CI step.

Usage:
  .venv\\Scripts\\python.exe tests\\run_all.py            # everything except gpu_smoke
  .venv\\Scripts\\python.exe tests\\run_all.py --gpu      # include GPU tests
  .venv\\Scripts\\python.exe tests\\run_all.py -k memory  # only files matching a substring
  .venv\\Scripts\\python.exe tests\\run_all.py -v         # stream each file's own output
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GPU_ONLY = {"gpu_smoke.py"}          # needs CUDA; opt in with --gpu


def discover(pattern: str, include_gpu: bool) -> list[str]:
    names = sorted(f for f in os.listdir(HERE)
                   if f.endswith(".py")
                   and (f.startswith("test_") or f.endswith("_test.py") or f in GPU_ONLY)
                   and f != os.path.basename(__file__))
    if not include_gpu:
        names = [n for n in names if n not in GPU_ONLY]
    if pattern:
        names = [n for n in names if pattern in n]
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description="run the Newneko test suite")
    ap.add_argument("-k", "--filter", default="", help="only run files containing this substring")
    ap.add_argument("--gpu", action="store_true", help="also run GPU-only tests (needs CUDA)")
    ap.add_argument("-v", "--verbose", action="store_true", help="stream each test's own output")
    ap.add_argument("-x", "--exitfirst", action="store_true", help="stop at the first failure")
    args = ap.parse_args()

    names = discover(args.filter, args.gpu)
    if not names:
        print(f"no test files matched {args.filter!r}")
        return 1

    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    width = max(len(n) for n in names)
    failed: list[tuple[str, str]] = []
    t_all = time.time()

    print(f"running {len(names)} test file(s) with {sys.executable}\n")
    for name in names:
        t0 = time.time()
        proc = subprocess.run([sys.executable, os.path.join(HERE, name)],
                              cwd=ROOT, env=env, capture_output=not args.verbose, text=True)
        dt = time.time() - t0
        if proc.returncode == 0:
            print(f"  PASS  {name:<{width}}  {dt:6.1f}s")
        else:
            print(f"  FAIL  {name:<{width}}  {dt:6.1f}s  (exit {proc.returncode})")
            tail = "" if args.verbose else ((proc.stdout or "") + (proc.stderr or ""))
            failed.append((name, "\n".join(tail.strip().splitlines()[-15:])))
            if args.exitfirst:
                break

    print(f"\n{len(names) - len(failed)}/{len(names)} passed in {time.time() - t_all:.1f}s")
    for name, tail in failed:
        print(f"\n----- {name} -----\n{tail}")
    if not args.gpu:
        print("\n(gpu_smoke.py skipped; re-run with --gpu on a CUDA machine)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
