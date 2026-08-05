"""Where does EpisodicMemory.forward actually spend its time?

bench_scan.py showed the Hillis-Steele scan is no longer the bottleneck: at T=8192 the
scan is 4.4 ms of a 17.1 ms forward (26%), and at T=32768 it is 4.8 of 27.2 ms (18%).
The scan is log-depth and launch-bound, so it barely grows; everything else grows
linearly in T. This script attributes the REST.

Method: torch.profiler with per-op CUDA time, plus a hand-rolled phase timer that
brackets the named stages of the chunk scan. Both are reported because the profiler
attributes by kernel (telling you WHICH op) while the phase timer attributes by
algorithm stage (telling you WHY it is there).

Usage:  .venv\\Scripts\\python.exe profile_scan.py --lengths 8192,32768
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

from newneko.config import NewnekoConfig
from newneko.modules.memory import EpisodicMemory


def phase_breakdown(mem: EpisodicMemory, H: torch.Tensor, reps: int = 20) -> dict:
    """Re-run the chunk-scan stages individually with cuda-synced timing around each.

    Mirrors _chunk_scan_core exactly (same shapes, same ops, same order) so the sum is
    comparable to the real forward. Timing each stage in its own synced bracket adds
    sync overhead, so treat these as SHARES of the total, not absolute costs.
    """
    dev = H.device
    B, T, _ = H.shape
    nH, kd, hd, C = mem.n_heads, mem.kd, mem.hd, mem.chunk
    times: dict[str, list[float]] = {}

    def stage(name, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.setdefault(name, []).append((time.perf_counter() - t0) * 1000)
        return out

    for _ in range(reps):
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            Hf = H.float()
            q, k, v, beta, a = stage("1_proj_heads", lambda: mem._proj_heads(Hf, None))
            BH = B * nH
            q_ = q.reshape(BH, T, kd); k_ = k.reshape(BH, T, kd); v_ = v.reshape(BH, T, hd)
            beta_ = beta.reshape(BH, T); a_ = a.reshape(BH, T)
            nb = T // C
            grp = max(1, min(nb, mem.scan_budget // max(1, BH * C * C)))
            gg = min(grp, nb)
            N = BH * gg
            sl = slice(0, gg * C)
            Qc = q_[:, sl].reshape(N, C, kd)
            Kc = k_[:, sl].reshape(N, C, kd)
            Vc = v_[:, sl].reshape(N, C, hd)
            bc = beta_[:, sl].reshape(N, C, 1)
            la = torch.log(a_[:, sl]).reshape(N, C)
            eyeC = torch.eye(C, device=dev, dtype=torch.float32)
            eyeK = torch.eye(kd, device=dev, dtype=torch.float32)

            def decay():
                L = torch.cumsum(la, dim=1)
                L_prev = L - la
                g_prev = torch.exp(L_prev).unsqueeze(-1)
                g_car = torch.exp(L[:, -1:] - L).unsqueeze(-1)
                Gam = torch.exp(L[:, -1])
                Rm = torch.exp(torch.clamp(L_prev.unsqueeze(-1) - L.unsqueeze(1), max=0.0))
                return L, L_prev, g_prev, g_car, Gam, Rm

            L, L_prev, g_prev, g_car, Gam, Rm = stage("2_decay_Rm", decay)
            KK = stage("3_KK_bmm", lambda: torch.bmm(Kc, Kc.transpose(1, 2)))
            M = stage("4_build_M", lambda: eyeC + bc * torch.tril(Rm * KK, diagonal=-1))
            rhs = torch.cat([bc * Vc, bc * (Kc * g_prev)], dim=-1)
            PU = stage("5_tri_solve", lambda: torch.linalg.solve_triangular(
                M, rhs, upper=False, unitriangular=True))
            Pv, Pk = PU[..., :hd], PU[..., hd:]
            Kcar = (Kc * g_car).transpose(1, 2)
            AB = stage("6_chunk_transition", lambda: (
                (Gam.view(N, 1, 1) * eyeK - torch.bmm(Kcar, Pk)).view(BH, gg, kd, kd),
                torch.bmm(Kcar, Pv).view(BH, gg, kd, hd)))
            Amat, Bmat = AB

            def scan():
                X = torch.cat([Amat, Bmat], dim=-1)
                d = 1
                while d < gg:
                    upd = torch.matmul(X[:, d:, :, :kd], X[:, :-d])
                    upd[..., kd:].add_(X[:, d:, :, kd:])
                    X.narrow(1, d, gg - d).copy_(upd)
                    d *= 2
                return X[..., :kd], X[..., kd:]

            Ah, Bh = stage("7_hillis_steele", scan)
            S = torch.zeros(BH, kd, hd, device=dev)
            S_all = torch.matmul(Ah, S.unsqueeze(1)) + Bh
            Sp = torch.cat([S.unsqueeze(1), S_all[:, :-1]], dim=1).reshape(N, kd, hd)
            W = stage("8_W_bmm", lambda: torch.tril(
                Rm * torch.bmm(Qc, Kc.transpose(1, 2)), diagonal=-1))
            U = Pv - torch.bmm(Pk, Sp)
            stage("9_output", lambda: torch.bmm(Qc * g_prev, Sp) + torch.bmm(W, U))
    return {k: statistics.median(v) for k, v in times.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="8192,32768")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--mem-heads", type=int, default=4)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lengths = [int(x) for x in args.lengths.split(",")]

    cfg = NewnekoConfig(d_model=args.d_model, n_heads=4, mem_heads=args.mem_heads,
                        max_seq_len=max(lengths) + 8)
    mem = EpisodicMemory(cfg).to(dev).eval()
    print(f"device={dev} d_model={args.d_model} mem_heads={args.mem_heads} "
          f"kd={mem.kd} hd={mem.hd} chunk={mem.chunk}\n")

    for T in lengths:
        H = torch.randn(1, T, args.d_model, device=dev)
        with torch.no_grad():
            for _ in range(5):
                mem(H)
        torch.cuda.synchronize()

        # ---- op-level (torch profiler) ----
        with torch.no_grad():
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         record_shapes=False) as prof:
                for _ in range(10):
                    mem(H)
                torch.cuda.synchronize()
        print(f"===== T={T}: top CUDA ops =====")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=args.top,
                                        max_name_column_width=40))

        # ---- stage-level (hand-rolled) ----
        ph = phase_breakdown(mem, H)
        tot = sum(ph.values())
        print(f"===== T={T}: algorithm-stage shares (sum={tot:.2f} ms incl. sync overhead) =====")
        for name, ms in sorted(ph.items(), key=lambda kv: -kv[1]):
            print(f"  {name:<20} {ms:>8.3f} ms  {100*ms/tot:>5.1f}%")
        print()


if __name__ == "__main__":
    main()
