"""Dual memory: gated multi-head delta-net fast weights + an external kNN store.

The per-block fast-weight memory (``forward``) is Newneko's sub-quadratic long-range mixer -- a
gated, phase-addressed, multi-head DeltaNet:
  * multi-head  -- ``mem_heads`` independent associative matrices (keys collide only within a head),
    multiplying recall capacity (the main lever for out-scaling global attention on retrieval).
  * delta rule  -- unit-norm keys + erase-before-write (S += beta*k(v - k.S)) give linear-time EXACT
    recall (naive linear attention blurs colliding keys).
  * forget gate -- data-dependent per-head decay a_t in [decay_min, 1) forgets stale associations.
  * phase clock -- data-dependent per-head phase Theta_t = cumsum(theta_t) rotates q,k (orthogonal,
    norm-preserving); the read sees only the RELATIVE phase Theta_t - Theta_j = positional addressing
    (which pure content addressing cannot do). Content-driven (not index-driven), so it does not run
    off-distribution as T grows past training length. Equivalent to a complex diagonal transition
    a_t = gamma_t*exp(i*theta_t) (cf. LRU/S5/RWKV-6), in real arithmetic for fast bf16 kernels.

``forward`` runs a chunk-parallel WY-form scan in O(T) (no T x T matrix, no softmax), numerically
identical to the sequential ``_forward_seq`` (tests/test_memory_chunk.py). The scan is in LOG space
(L_i = cumsum(log a)_i, decay = exp(L_x - L_y) <= 1) so it never divides by a vanishing cumulative
product -- decoupling chunk size from the forget-gate range (a naive k/gamma_i underflows fp32).
Key/value dims are decoupled (``mem_key_dim``). Value = successor (roll -1) with causal read-before-
write, so the memory does induction without leaking the target. The streaming API (reset/write/read)
is a separate content-addressable kNN episodic store for near-unbounded long-context evaluation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NewnekoConfig


class EpisodicMemory(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = max(1, cfg.mem_heads)
        # raise, not assert: `python -O` strips asserts, and a silently mis-shaped memory
        # would corrupt the scan rather than fail (same reason the config validates these).
        if cfg.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({cfg.d_model}) must be divisible by mem_heads ({self.n_heads})")
        self.hd = cfg.d_model // self.n_heads               # per-head value dim
        self.kd = cfg.mem_key_dim if cfg.mem_key_dim > 0 else self.hd   # per-head key/query dim
        if cfg.mem_phase and self.kd % 2 != 0:
            raise ValueError(
                f"mem_phase requires an even per-head key dim, got kd={self.kd} "
                f"(mem_key_dim={cfg.mem_key_dim}, d_model={cfg.d_model}, mem_heads={self.n_heads})")
        self.scale = self.kd ** -0.5
        self.k_total = self.n_heads * self.kd
        self.top_k = cfg.mem_top_k
        self.capacity = cfg.mem_capacity
        self.use_forget = cfg.mem_use_forget_gate
        self.decay_min = cfg.mem_decay_min
        self.beta_scale = cfg.mem_beta_scale
        self.dual_value = cfg.mem_dual_value
        self.use_phase = cfg.mem_phase
        # read-side deconvolution (OFF by default -> forward() takes the delta chunk-scan path,
        # bit-identical to before; test_memory_chunk stays 5.59e-6). See _forward_deconv.
        self.deconv_read = cfg.mem_deconv_read
        self.deconv_ridge = cfg.mem_deconv_ridge
        self.hard_topk = False   # dense soft read while training; True = sparse top-k (inference)
        # Learnable softmax temperature for the episodic kNN read (see _retrieve). A raw
        # Parameter so Newneko1._init_weights leaves it alone. init log(20): with per-head
        # cosines averaged into [-1,1] that gives a best-vs-rest logit gap of up to 20,
        # comfortably above log(mem_capacity)=log(4096)=8.3, so the store can actually address.
        self.read_logit_scale = nn.Parameter(torch.tensor(20.0).log())
        self.chunk = cfg.mem_chunk   # chunk size for the parallel delta-rule scan
        self.scan_budget = 32_000_000   # max ELEMENTS (not bytes) of one (N,C,C) work tensor per group
        # Can the (N,C,C) decay matrix Rm be factorised into per-token scalings? (see
        # _chunk_scan_core). Rm[i,j] = exp(L_{i-1} - L_j) splits as exp(L_{i-1}-Lmid) *
        # exp(Lmid-L_j), which removes the whole (N,C,C) tensor -- but each factor is now a
        # BARE exponential rather than a difference, so it can under/overflow where the
        # log-space difference could not. Referencing to the chunk MIDPOINT (not the start)
        # halves the worst-case exponent to (C/2)*(-log decay_min); guard on that. fp32 exp
        # underflows to zero near -87, so 80 leaves headroom. The bound is STATIC (config
        # only, no data), so the branch is decided once here -- no device sync, no shape
        # change, and the forward stays CUDA-graph capturable.
        self._decay_span = 0.5 * self.chunk * -float(torch.log(torch.tensor(self.decay_min)))
        self._decay_factorable = self._decay_span < 80.0
        # MEASURED (RTX 5060, d128/nH4, steady 2760 MHz, interleaved A/B, median of 9):
        #   T=2048  0.96x   T=8192  0.98x   T=32768  1.09x   T=65536  1.06x
        # i.e. the factorisation only pays once the (N,C,C) working set stops fitting in L2 --
        # below that the three extra (N,C,kd) scalings cost more than the saved traffic, since
        # M, the tril, and the triangular solve are still (N,C,C) regardless. Gate on the
        # working-set size so the win is taken at long context (the regime this architecture
        # exists for) without the short-context regression. Elements, not bytes; ~16 MB in fp32.
        self.factor_min_elems = 4_000_000

        # multi-head projections (keys/queries may be narrower than values)
        self.q_proj = nn.Linear(cfg.d_model, self.k_total, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.k_total, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.beta_proj = nn.Linear(cfg.d_model, self.n_heads)     # per-head write strength
        # per-head data-dependent forget gate; bias init high -> a ~ 1 at start (near-ungated)
        self.decay_proj = nn.Linear(cfg.d_model, self.n_heads)
        self.decay_bias = nn.Parameter(torch.full((self.n_heads,), 4.0))
        # data-dependent phase clock: per-head advance rate spread from 0 (pure content
        # addressing) to 1 (RoPE-like positional addressing) so heads can specialise.
        self.phase_proj = nn.Linear(cfg.d_model, self.n_heads)
        self.phase_base = nn.Parameter(torch.linspace(0.0, 1.0, self.n_heads))
        # Gain on the *data-dependent* part of the clock. Init 1.0 because that is the setting
        # measured best on exact copy (init 0 = pure index clock scored worse: worst-case 0.9957
        # vs 0.9995 over 3 seeds). Keeping it learnable still lets a head dial content-dependence
        # down toward a pure index clock where exact offsets matter, or up for length robustness.
        # A raw Parameter, so Newneko1._init_weights leaves it alone.
        self.phase_gain = nn.Parameter(torch.ones(self.n_heads))
        inv_freq = 1.0 / (cfg.mem_phase_base ** (torch.arange(0, self.kd, 2).float() / self.kd))
        self.register_buffer("inv_freq", inv_freq, persistent=False)   # (kd/2,)
        # frequency-multiplexed memory (FMM, default OFF): an EXTRA absolute content-driven band
        # rotation on q,k so same-content keys in different contexts separate in frequency. gain is
        # a raw Parameter (init 1) so _init_weights leaves it alone; when off it is never built and
        # _proj_heads skips the block (bitwise identical -> test_memory_chunk stays 5.59e-6).
        self.use_fmm = cfg.mem_fmm
        if self.use_fmm:
            self.fmm_proj = nn.Linear(cfg.d_model, self.n_heads)
            self.fmm_gain = nn.Parameter(torch.ones(self.n_heads))

        # streaming ring-buffer state (created lazily in reset())
        self._store_k: torch.Tensor | None = None
        self._store_v: torch.Tensor | None = None
        self._fill: int = 0
        self._ptr: int = 0

    # ---------------- projections / gates ----------------
    def _phase_cos_sin(self, Theta: torch.Tensor, dtype: torch.dtype):
        """(cos, sin) of the multi-frequency phase code. Theta: (B,nH,T) -> (B,nH,T,kd/2).

        Split out of ``_apply_phase`` because q and k rotate by the SAME Theta: computing
        the transcendentals once and reusing them halves the cos/sin traffic in the hot
        projection path (they were previously evaluated twice per call, once per tensor).
        """
        ang = Theta.unsqueeze(-1) * self.inv_freq.to(dtype)         # (B,nH,T,kd/2)
        return torch.cos(ang), torch.sin(ang)

    def _apply_phase(self, x: torch.Tensor, Theta: torch.Tensor | None = None,
                     cos: torch.Tensor | None = None, sin: torch.Tensor | None = None
                     ) -> torch.Tensor:
        """Rotate x by the cumulative phase Theta (orthogonal -> preserves unit norm).

        x: (B, nH, T, kd)   Theta: (B, nH, T)  ->  (B, nH, T, kd)
        Pairs dim p with dim p+kd/2 and rotates by ``Theta * inv_freq[p]``, so each head
        carries a multi-frequency positional code driven by its own learned clock.
        Pass a precomputed ``cos``/``sin`` pair to skip re-deriving them from Theta.
        """
        half = self.kd // 2
        if cos is None:
            cos, sin = self._phase_cos_sin(Theta, x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def _proj_heads(self, H: torch.Tensor, salience: torch.Tensor | None = None,
                    theta_offset: torch.Tensor | None = None, return_theta: bool = False):
        """Project the input into the multi-head delta-scan tensors.

        q,k: (B, nH, T, kd)   v: (B, nH, T, hd)   beta,a: (B, nH, T).
        Keys are unit-normalised per head; values are successor/self-shifted per head;
        ``a`` is the per-head forget gate in [decay_min, 1) (all-ones if disabled).
        ``salience`` (B, T), if given, scales the write strength: the neuromodulatory
        gate's write_salience decides how strongly each token is committed to memory.

        ``theta_offset`` (B, nH, 1), if given, is ADDED to the cumulative phase clock so a
        streaming window continues the previous window's clock (default None -> unchanged,
        so the fast forward / _forward_seq paths are bit-identical). ``return_theta`` also
        returns the full cumulative clock Theta (B, nH, T) so a streaming caller can carry
        the end-of-window offset forward.
        """
        B, T, _ = H.shape
        nH, kd, hd = self.n_heads, self.kd, self.hd
        q = (self.q_proj(H) * self.scale).view(B, T, nH, kd).transpose(1, 2)
        k = self.k_proj(H).view(B, T, nH, kd).transpose(1, 2)
        k = F.normalize(k, dim=-1)
        if self.use_phase:
            # clock increment per token/head. The learned gain lets a head sit anywhere between
            # a pure index clock (gain=0: exact relative offsets) and a fully content-driven
            # clock (large gain: stops on filler tokens, robust to unseen lengths).
            theta = (self.phase_base.view(1, -1, 1)
                     + self.phase_gain.view(1, -1, 1) * torch.tanh(self.phase_proj(H)).transpose(1, 2))
            Theta = torch.cumsum(theta, dim=2)                      # (B,nH,T) cumulative clock
            if theta_offset is not None:
                Theta = Theta + theta_offset                        # continue a previous window's clock
            # q and k rotate by the SAME clock -> derive cos/sin once and share them
            pcos, psin = self._phase_cos_sin(Theta, q.dtype)
            q = self._apply_phase(q, cos=pcos, sin=psin)            # read at phase Theta_t
            k = self._apply_phase(k, cos=pcos, sin=psin)            # write at phase Theta_j
        else:
            Theta = None
        if self.use_fmm:
            # extra ABSOLUTE (non-cumulative) band = fn(H), applied to q and k alike: same-content
            # keys in different contexts get different rotations -> separable in frequency (a learnable
            # capacity axis). Composes with the phase clock (both orthogonal). Off -> block skipped.
            band = self.fmm_gain.view(1, -1, 1) * torch.tanh(self.fmm_proj(H)).transpose(1, 2)  # (B,nH,T)
            bcos, bsin = self._phase_cos_sin(band, q.dtype)         # shared by q and k, as above
            q = self._apply_phase(q, cos=bcos, sin=bsin)
            k = self._apply_phase(k, cos=bcos, sin=bsin)
        v = self.v_proj(H).view(B, T, nH, hd).transpose(1, 2)      # (B,nH,T,hd)
        if self.dual_value and nH > 1:
            # dual routes: first heads store SUCCESSOR values (k=x_j, v=x_{j+1} -> induction),
            # remaining heads store SELF values (k=x_j, v=x_j -> direct positional fetch via the
            # phase code). Successor-only memories structurally cannot retrieve the sequence's
            # first token (nothing has it as a successor); the self route closes that hole and
            # gives copy a second, independent mechanism. Zero extra parameters.
            ns = nH - nH // 2
            v = torch.cat([torch.roll(v[:, :ns], shifts=-1, dims=2), v[:, ns:]], dim=1)
        else:
            v = torch.roll(v, shifts=-1, dims=2)                   # successor values (along time)
        # write strength in (0, beta_scale): beta=1 (exact overwrite) sits at the sigmoid centre,
        # and beta>1 gives the delta transition negative eigenvalues (richer state tracking).
        beta = self.beta_scale * torch.sigmoid(self.beta_proj(H)).transpose(1, 2)   # (B, nH, T)
        if salience is not None:
            beta = beta * salience.unsqueeze(1)               # gate-controlled write strength
        if self.use_forget:
            raw = self.decay_proj(H) + self.decay_bias              # (B, T, nH)
            a = self.decay_min + (1.0 - self.decay_min) * torch.sigmoid(raw)
            a = a.transpose(1, 2)                                   # (B, nH, T)
        else:
            a = torch.ones(B, nH, T, device=H.device, dtype=H.dtype)
        if return_theta:
            return q, k, v, beta, a, Theta
        return q, k, v, beta, a

    # -------- single-pass: gated multi-head delta rule (chunk-parallel, O(T)) --------
    def forward(self, H: torch.Tensor, salience: torch.Tensor | None = None) -> torch.Tensor:
        """Log-space chunk scan of the gated multi-head delta rule, with an affine state form.

        Key trick: the WY solve is *affine* in the incoming chunk state, since
        ``U_c = M_c^-1 beta (V_c - K_hat_c S_{c-1}) = Pv_c - Pk_c S_{c-1}``, and both blocks
        ``[Pv | Pk]`` come from ONE batched triangular solve that needs no state at all.
        Substituting gives a chunk-level linear recurrence with a small (kd x kd) transition

            S_c = (Gamma_c I - Kcar_c^T Pk_c) S_{c-1} + Kcar_c^T Pv_c

        so *all* the O(C^2) work (solve, pair matrices, outputs) is computed in parallel over
        chunks, and the sequential part is reduced to one tiny kd x kd matmul per chunk. The
        scan is launch-latency bound rather than FLOP bound, so this is what actually buys the
        speed: it cut the T=8192 scan from 46 ms to 5.8 ms and moved the cost crossover against
        a global-attention Transformer down to T ~ 12k on an RTX 5060.

        Provably equal to ``_forward_seq``. No O(T^2) score matrix, no softmax -- deliberately
        NOT the Transformer path.
        """
        # lightweight entry validation (once per call, never inside the scan loops)
        if H.dim() != 3 or H.shape[0] <= 0 or H.shape[1] <= 0 or H.shape[-1] != self.d_model:
            raise ValueError(
                f"EpisodicMemory.forward expects H of shape (B>0, T>0, d_model={self.d_model}), "
                f"got {tuple(H.shape)}")
        if self.deconv_read:
            # optional read-side deconvolution path (default OFF); the delta scan below is untouched
            return self._forward_deconv(H, salience)
        B, T, _ = H.shape
        in_dtype = H.dtype
        nH, kd, hd, C = self.n_heads, self.kd, self.hd, self.chunk
        # triangular solve is numerically sensitive; always run this scan in fp32
        with torch.autocast(device_type=H.device.type, enabled=False):
            H = H.float()
            q, k, v, beta, a = self._proj_heads(
                H, salience.float() if salience is not None else None)
            S0 = torch.zeros(B, nH, kd, hd, device=H.device, dtype=torch.float32)
            O, _ = self._chunk_scan_core(q, k, v, beta, a, S0)
            out = O.transpose(1, 2).reshape(B, T, self.d_model)
            out = self.out_proj(out)
        return out.to(in_dtype)

    def _chunk_scan_core(self, q, k, v, beta, a, S0):
        """Log-space chunk scan of the gated delta rule from an initial state ``S0``.

        Shared by ``forward`` (S0=0) and ``stream_forward`` (S0 carried across windows) so the
        streaming path reuses this fast chunk-parallel scan instead of a per-token python loop.
        q,k: (B,nH,T,kd); v: (B,nH,T,hd); beta,a: (B,nH,T); S0: (B,nH,kd,hd). Returns the per-head
        output O (B,nH,T,hd) and the final state S (B,nH,kd,hd); the caller applies out_proj. The
        arithmetic is identical to the previous inline scan (test_memory_chunk stays 5.59e-6;
        test_stream_context locks stream==forward within 1e-4).
        """
        B, nH, T, kd = q.shape
        hd = v.shape[-1]
        C = self.chunk
        BH = B * nH
        q = q.reshape(BH, T, kd); k = k.reshape(BH, T, kd); v = v.reshape(BH, T, hd)
        beta = beta.reshape(BH, T); a = a.reshape(BH, T)
        pad = (C - T % C) % C
        if pad:
            q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
            beta = F.pad(beta, (0, pad))               # pad 0 -> padded tokens never write
            a = F.pad(a, (0, pad), value=1.0)          # pad 1 -> no spurious forgetting
        Tp = T + pad
        nb = Tp // C
        log_a_full = torch.log(a)
        eyeC = torch.eye(C, device=q.device, dtype=torch.float32)
        eyeK = torch.eye(kd, device=q.device, dtype=torch.float32)
        # Group chunks so the O(C^2) working set stays bounded; one batched solve per group.
        grp = max(1, min(nb, self.scan_budget // max(1, BH * C * C)))
        S = S0.reshape(BH, kd, hd)
        outs = []
        for start in range(0, nb, grp):
            gg = min(grp, nb - start)
            sl = slice(start * C, (start + gg) * C)
            N = BH * gg
            Qc = q[:, sl].reshape(N, C, kd)
            Kc = k[:, sl].reshape(N, C, kd)
            Vc = v[:, sl].reshape(N, C, hd)
            bc = beta[:, sl].reshape(N, C, 1)
            la = log_a_full[:, sl].reshape(N, C)
            L = torch.cumsum(la, dim=1)                               # L_i
            L_prev = L - la                                           # L_{i-1}  (L_{-1}=0)
            g_prev = torch.exp(L_prev).unsqueeze(-1)                  # gamma_{i-1}
            g_car = torch.exp(L[:, -1:] - L).unsqueeze(-1)            # gamma_C/gamma_i
            Gam = torch.exp(L[:, -1])                                 # (N,) full-chunk decay
            # The strictly-causal decay matrix Rm[i,j] = exp(L_{i-1} - L_j) enters ONLY as
            # tril(Rm * (X @ Kc^T), -1) for X in {Kc, Qc}. On that strict lower triangle the
            # clamp is inactive (L is non-increasing => the exponent is already <= 0) and Rm
            # is rank-1 in log space, so it factorises into per-token scalings of the two
            # operands -- no (N,C,C) tensor, no two (N,C,C) multiplies. Midpoint-referenced
            # to halve the exponent range; see _decay_factorable for the safety bound.
            if self._decay_factorable and N * C * C >= self.factor_min_elems:
                Lmid = L[:, C // 2:C // 2 + 1]                        # (N,1) reference point
                dq = torch.exp(L_prev - Lmid).unsqueeze(-1)           # (N,C,1) row scaling
                Kd = (Kc * torch.exp(Lmid - L).unsqueeze(-1)).transpose(1, 2)   # (N,kd,C)
                M = eyeC + bc * torch.tril(torch.bmm(Kc * dq, Kd), diagonal=-1)
            else:
                # log-space fallback: a bare exp would under/overflow at this decay range
                Rm = torch.exp(torch.clamp(L_prev.unsqueeze(-1) - L.unsqueeze(1), max=0.0))
                Kd = Kc.transpose(1, 2)
                dq = None
                M = eyeC + bc * torch.tril(Rm * torch.bmm(Kc, Kd), diagonal=-1)
            rhs = torch.cat([bc * Vc, bc * (Kc * g_prev)], dim=-1)    # (N,C,hd+kd)
            PU = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
            Pv, Pk = PU[..., :hd], PU[..., hd:]
            Kcar = (Kc * g_car).transpose(1, 2)                       # (N,kd,C)
            Amat = (Gam.view(N, 1, 1) * eyeK - torch.bmm(Kcar, Pk)).view(BH, gg, kd, kd)
            Bmat = torch.bmm(Kcar, Pv).view(BH, gg, kd, hd)
            Ah, Bh = Amat, Bmat
            if gg > 1:
                # Hillis-Steele scan over the chunk transitions. Both updates left-multiply by
                # the SAME Ah[:, d:], so A and B travel as one [A | B] block and each round costs
                # ONE batched matmul instead of two. Measured at T=8192 (BH=4, nb=128, kd=hd=32)
                # this scan was 1.43 of the 2.22 ms scan -- 64%, and latency-bound on 512-way
                # batches of 32x32 GEMMs, not FLOP-bound. Fusing halves the GEMM launches:
                # 1.43 -> 0.74 ms (1.88x), bitwise identical to the split form (verified 0.0e+00)
                # and equal to a brute-force sequential recurrence to 5e-07.
                AB = torch.cat([Amat, Bmat], dim=-1)          # (BH, gg, kd, kd+hd)
                no_grad_path = not (torch.is_grad_enabled()
                                    and (Amat.requires_grad or Bmat.requires_grad))
                d = 1
                while d < gg:
                    # [A|B]_i <- A_i @ [A|B]_{i-d}, then re-add B_i to the B half
                    upd = torch.matmul(AB[:, d:, :, :kd], AB[:, :-d])
                    if no_grad_path:
                        # in-place suffix update: same kernels, same old values, commutative add
                        upd[..., kd:].add_(AB[:, d:, :, kd:])
                        AB.narrow(1, d, gg - d).copy_(upd)
                    else:
                        # autograd: stay out-of-place (in-place segment writes trip matmul's
                        # saved-view version counter under a double buffer)
                        upd = torch.cat([upd[..., :kd], upd[..., kd:] + AB[:, d:, :, kd:]], dim=-1)
                        AB = torch.cat([AB[:, :d], upd], dim=1)
                    d *= 2
                Ah, Bh = AB[..., :kd], AB[..., kd:]
            # fold in the state carried from previous groups/windows: S_c = Ah_c S_in + Bh_c
            S_all = torch.matmul(Ah, S.unsqueeze(1)) + Bh             # states AFTER each chunk
            Sp = torch.cat([S.unsqueeze(1), S_all[:, :-1]], dim=1).reshape(N, kd, hd)
            S = S_all[:, -1]                                          # carry to next group
            # same factorisation as M above: fold the decay into the operands, or fall back
            # to the explicit log-space Rm when the exponent range is unsafe.
            QK = torch.bmm(Qc * dq, Kd) if dq is not None else Rm * torch.bmm(Qc, Kd)
            W = torch.tril(QK, diagonal=-1)
            U = Pv - torch.bmm(Pk, Sp)
            O = torch.bmm(Qc * g_prev, Sp) + torch.bmm(W, U)          # (N,C,hd)
            outs.append(O.view(BH, gg * C, hd))
        out = torch.cat(outs, dim=1)[:, :T]                           # (BH,T,hd)
        return out.view(B, nH, T, hd), S.view(B, nH, kd, hd)

    def _forward_seq(self, H: torch.Tensor, salience: torch.Tensor | None = None) -> torch.Tensor:
        """Reference sequential gated multi-head delta rule (O(T) steps). Equivalence test only."""
        B, T, _ = H.shape
        in_dtype = H.dtype                                   # keep caller dtype (H is rebound below)
        nH, kd, hd = self.n_heads, self.kd, self.hd
        H = H.float()
        q, k, v, beta, a = self._proj_heads(
            H, salience.float() if salience is not None else None)
        S = torch.zeros(B, nH, kd, hd, device=H.device, dtype=torch.float32)
        outs = []
        for t in range(T):
            qt, kt, vt = q[:, :, t], k[:, :, t], v[:, :, t]               # (B,nH,kd/hd)
            bt, at = beta[:, :, t], a[:, :, t]                            # (B,nH)
            o = torch.einsum("bhk,bhkv->bhv", qt, S)                      # read S_{t-1}
            old = torch.einsum("bhk,bhkv->bhv", kt, S)                    # erase term
            u = bt.unsqueeze(-1) * (vt - old)                            # value increment
            S = at.unsqueeze(-1).unsqueeze(-1) * S + torch.einsum("bhk,bhv->bhkv", kt, u)
            outs.append(o)
        out = torch.stack(outs, dim=2)                                   # (B,nH,T,hd)
        out = out.transpose(1, 2).reshape(B, T, self.d_model)
        return self.out_proj(out).to(in_dtype)

    # -------- optional: READ-SIDE deconvolution (OLAM / pseudo-inverse read) --------
    def _forward_deconv(self, H: torch.Tensor, salience: torch.Tensor | None = None) -> torch.Tensor:
        """Gated-Hebbian accumulation read through the key second-moment inverse (pseudo-inverse).

        The delta rule corrects key cross-talk at WRITE time (erase-before-write). This is the
        other lever -- correct it at READ time. Alongside the Hebbian value state
        ``Sh_t = a_t Sh_{t-1} + beta_t k_t v_t^T`` keep the (cheap kd x kd) key second moment
        ``G_t = a_t G_{t-1} + beta_t k_t k_t^T`` and read

            o_t = q_t^T (G_{t-1} + lambda I)^{-1} Sh_{t-1}      (strictly causal: state before t)

        ``(G+lambda I)^{-1}`` cancels the q.k_j cross-talk between correlated stored keys, so at a
        FIXED state size the read recovers more associations than the plain Hebbian read once the
        store is overloaded (extra query-time compute -- one kd x kd solve -- instead of a bigger
        state). Lineage: Kohonen's 1972 optimal linear associative memory / pseudo-inverse memory;
        what is new is using it as the delta-net's read-time, test-time-compute mechanism. Probed
        positive at 4x overload in research/assoc_capacity_probe.py; this wires it into the model
        so it can be validated on a real training task (distance_curve d128).

        Same projections/gates as the delta path (``_proj_heads``: phase clock, dual-value split,
        forget gate, salience-scaled write strength) -- only the scan core differs. This is the
        batched implementation; it is verified equal to the sequential ``_forward_deconv_seq``
        (tests/test_deconv_read.py). Correctness-first: O(T^2) prefix construction (fine for the
        short-sequence capacity probe); a chunked prefix scan is the optimisation if it earns its
        place. Only runs when ``mem_deconv_read`` is set, so the default path is unaffected.
        """
        B, T, _ = H.shape
        in_dtype = H.dtype
        nH, kd, hd = self.n_heads, self.kd, self.hd
        with torch.autocast(device_type=H.device.type, enabled=False):
            H = H.float()
            q, k, v, beta, a = self._proj_heads(
                H, salience.float() if salience is not None else None)
            N = B * nH
            q = q.reshape(N, T, kd); k = k.reshape(N, T, kd); v = v.reshape(N, T, hd)
            beta = beta.reshape(N, T); a = a.reshape(N, T)
            # decayed strictly-causal weights R[t,j] = prod_{m=j+1..t-1} a_m = exp(L_{t-1}-L_j),
            # j<t only. Log space + reference to t-1 keeps every exponent <= 0 (a in (0,1] => L is
            # non-increasing), so no 1/gamma blow-up -- matches the state's own decay convention.
            la = torch.log(a)
            L = torch.cumsum(la, dim=1)                              # (N,T) non-increasing
            Lprev = L - la                                           # L_{t-1}  (Lprev[:,0]=0)
            diff = Lprev.unsqueeze(2) - L.unsqueeze(1)               # (N,T,T): [t,j] = L_{t-1}-L_j
            causal = torch.tril(torch.ones(T, T, device=H.device, dtype=torch.float32), diagonal=-1)
            R = torch.exp(torch.clamp(diff, max=0.0)) * causal       # strictly j<t, decayed
            Rb = R * beta.unsqueeze(1)                               # fold per-source write strength
            # prefix (strictly-causal, decayed) sums via bmm (no (N,T,T,kd) intermediate):
            KKf = (k.unsqueeze(-1) * k.unsqueeze(-2)).reshape(N, T, kd * kd)   # flat k_j k_j^T
            KVf = (k.unsqueeze(-1) * v.unsqueeze(-2)).reshape(N, T, kd * hd)   # flat k_j v_j^T
            G = torch.bmm(Rb, KKf).view(N, T, kd, kd)                # G_{t-1} per read position
            Sh = torch.bmm(Rb, KVf).view(N, T, kd, hd)               # Sh_{t-1} per read position
            eyeK = torch.eye(kd, device=H.device, dtype=torch.float32)
            X = torch.linalg.solve(G + self.deconv_ridge * eyeK, Sh)  # (G+lambda I)^{-1} Sh_{t-1}
            o = torch.einsum("ntk,ntkh->nth", q, X)                  # q_t^T (G+lambda I)^{-1} Sh
            out = o.view(B, nH, T, hd).transpose(1, 2).reshape(B, T, self.d_model)
            out = self.out_proj(out)
        return out.to(in_dtype)

    def _forward_deconv_seq(self, H: torch.Tensor, salience: torch.Tensor | None = None) -> torch.Tensor:
        """Sequential reference for ``_forward_deconv`` (equivalence test only).

        Maintains G_t, Sh_t by the gated-Hebbian recurrence and reads the strictly-causal
        (G_{t-1}+lambda I)^{-1} Sh_{t-1} at each step. Numerically safe (only multiplies by
        a_t <= 1, never divides by a cumulative product).
        """
        B, T, _ = H.shape
        in_dtype = H.dtype
        nH, kd, hd = self.n_heads, self.kd, self.hd
        H = H.float()
        q, k, v, beta, a = self._proj_heads(
            H, salience.float() if salience is not None else None)
        N = B * nH
        q = q.reshape(N, T, kd); k = k.reshape(N, T, kd); v = v.reshape(N, T, hd)
        beta = beta.reshape(N, T); a = a.reshape(N, T)
        eyeK = torch.eye(kd, device=H.device, dtype=torch.float32)
        G = torch.zeros(N, kd, kd, device=H.device, dtype=torch.float32)
        Sh = torch.zeros(N, kd, hd, device=H.device, dtype=torch.float32)
        outs = []
        for t in range(T):
            X = torch.linalg.solve(G + self.deconv_ridge * eyeK, Sh)          # (G_{t-1}+lambda I)^{-1} Sh_{t-1}
            outs.append(torch.einsum("nk,nkh->nh", q[:, t], X))              # read BEFORE the update
            kt, vt = k[:, t], v[:, t]
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
            at = a[:, t].unsqueeze(-1).unsqueeze(-1)
            G = at * G + bt * torch.einsum("nk,nj->nkj", kt, kt)
            Sh = at * Sh + bt * torch.einsum("nk,nh->nkh", kt, vt)
        out = torch.stack(outs, dim=1)                                       # (N,T,hd)
        out = out.view(B, nH, T, hd).transpose(1, 2).reshape(B, T, self.d_model)
        return self.out_proj(out).to(in_dtype)

    # -------- unbounded-context streaming: carry recurrent state across windows --------
    @torch.no_grad()
    def stream_forward(self, H: torch.Tensor, window: int) -> torch.Tensor:
        """Process H in windows carrying the recurrent state -> UNBOUNDED context at O(window).

        The Transformer answer to long context is a bigger attention matrix (quadratic, and
        capped by a trained position range). This is the other way: the delta-net memory is a
        linear recurrence, so a long sequence can be streamed in fixed-size windows while
        carrying (i) the state S (kd x hd per head) and (ii) the content phase-clock offset
        across windows. Context length is then unbounded at O(window) activation memory, and
        nothing is tied to an absolute position range (the clock is content-driven).

        Bit-exactness: a 1-token look-ahead feeds each window-boundary token its true successor
        value (the delta rule stores successor associations), and the phase offset continues the
        clock, so ``stream_forward(H, window)`` equals ``forward(H)`` for any window that divides
        into the sequence (verified in tests/test_stream_context.py). Each window reuses the same
        fast chunk-parallel scan as ``forward`` (via ``_chunk_scan_core``), carrying the state S
        across windows -- so streaming is ~8-12x faster than a per-token recurrence at long T.
        """
        B, T, _ = H.shape
        nH, kd, hd = self.n_heads, self.kd, self.hd
        with torch.autocast(device_type=H.device.type, enabled=False):
            Hf = H.float()
            S = torch.zeros(B, nH, kd, hd, device=H.device, dtype=torch.float32)
            theta_off = None
            outs = []
            for s in range(0, T, window):
                e = min(s + window, T)
                W = e - s
                buf = Hf[:, s:e + 1] if e < T else Hf[:, s:e]        # +1 look-ahead: boundary successor
                q, k, v, beta, a, Theta = self._proj_heads(buf, None, theta_off, return_theta=True)
                q, k, v = q[:, :, :W], k[:, :, :W], v[:, :, :W]      # drop the look-ahead token
                beta, a = beta[:, :, :W], a[:, :, :W]
                O, S = self._chunk_scan_core(q, k, v, beta, a, S)    # fast chunk scan, carry state
                outs.append(O)                                       # (B,nH,W,hd)
                if Theta is not None:
                    theta_off = Theta[:, :, W - 1:W]                 # carry clock at the real last token
            out = torch.cat(outs, dim=2)                             # (B,nH,T,hd)
            out = out.transpose(1, 2).reshape(B, T, self.d_model)
            out = self.out_proj(out)
        return out.to(H.dtype)

    # ---------------- core retrieval (streaming kNN) ----------------
    def _retrieve(
        self,
        q: torch.Tensor,          # (B, Tq, dk)
        cand_k: torch.Tensor,     # (B, Tc, dk)
        cand_v: torch.Tensor,     # (B, Tc, D)
        allowed: torch.Tensor | None = None,   # (B, Tq, Tc) bool, True = usable
    ) -> torch.Tensor:
        """Content-addressed softmax read over the episodic store.

        TEMPERATURE (this was the store's fatal bug). Stored keys are per-head unit
        vectors, so q.k is a sum of nH cosines -- bounded, tiny, and previously divided
        AGAIN by sqrt(k_total). Measured at d_model=256/nH=4 with 512 stored items the
        logit spread was 0.435 and the top softmax weight 0.00242 against a uniform
        baseline of 0.00195: the "retrieval" was averaging the whole store, 1.24x above
        chance. Softmax needs the best-vs-rest logit gap to clear ~log(Tc) to address at
        all (Tc=4096 -> 8.3), which a bounded cosine can never do unscaled.

        Fix: normalise the query per head too, average the per-head cosines into [-1, 1],
        and multiply by a LEARNABLE temperature (CLIP-style logit scale, init 20, capped
        at 100 so a saturating softmax cannot kill the gradient). q is also no longer
        borrowing the delta-scan's projection scale, which is tuned for a different job.
        """
        B, Tq, d = q.shape
        Tc = cand_k.shape[1]
        if Tc == 0:
            return q.new_zeros(B, Tq, self.d_model)

        # per-head unit-normalise the query so it matches the stored keys' geometry
        qn = F.normalize(q.view(B, Tq, self.n_heads, self.kd), dim=-1).view(B, Tq, d)
        cos = torch.einsum("bqd,bcd->bqc", qn, cand_k) / self.n_heads    # (B,Tq,Tc) in [-1,1]
        scores = cos * self.read_logit_scale.exp().clamp(max=100.0)
        if allowed is not None:
            valid_row = allowed.any(dim=-1, keepdim=True)                 # (B,Tq,1)
            scores = scores.masked_fill(~allowed, float("-inf"))
        else:
            valid_row = torch.ones(B, Tq, 1, dtype=torch.bool, device=q.device)

        if self.hard_topk and Tc > self.top_k:
            # sparse top-k read: an inference-time efficiency approximation
            topk_scores, topk_idx = scores.topk(self.top_k, dim=-1)
            # softmax in fp32 for low-precision robustness (fp32 input: .float() is a no-op)
            w = torch.nan_to_num(F.softmax(topk_scores.float(), dim=-1), nan=0.0).to(topk_scores.dtype)
            gathered = torch.gather(
                cand_v, 1, topk_idx.reshape(B, Tq * self.top_k, 1).expand(-1, -1, self.d_model)
            ).view(B, Tq, self.top_k, self.d_model)
            ctx = (w.unsqueeze(-1) * gathered).sum(dim=2)
        else:
            # dense differentiable read: every candidate gets gradient
            # softmax in fp32 for low-precision robustness (fp32 input: .float() is a no-op)
            weights = torch.nan_to_num(F.softmax(scores.float(), dim=-1), nan=0.0).to(scores.dtype)
            ctx = torch.einsum("bqc,bcd->bqd", weights, cand_v)           # (B,Tq,D)
        ctx = ctx * valid_row                                            # zero-out empty rows
        return self.out_proj(ctx)

    # ---------------- streaming API (long-context) ----------------
    # NOTE (semantics): the streaming store is a softmax kNN over the *flattened* multi-head
    # key space, WITHOUT the phase rotation (a streaming phase clock needs a carried offset;
    # planned together with the long-context eval). Keys ARE per-head unit-normalised so the
    # stored keys match the scan path's key geometry.
    def _stream_keys(self, H: torch.Tensor) -> torch.Tensor:
        B, C, _ = H.shape
        k = self.k_proj(H).view(B, C, self.n_heads, self.kd)
        return F.normalize(k, dim=-1).reshape(B, C, self.k_total)

    def reset(self, batch_size: int, device: torch.device) -> None:
        self._store_k = torch.zeros(batch_size, self.capacity, self.k_total, device=device)
        self._store_v = torch.zeros(batch_size, self.capacity, self.d_model, device=device)
        self._fill = 0
        self._ptr = 0

    @torch.no_grad()
    def write(self, H: torch.Tensor, salience: torch.Tensor | None = None) -> None:
        """Append chunk (B, C, D) into the ring buffer (keys/values detached).

        ``salience`` (B, C) in [0,1], if given, scales the stored values -- the gate's
        write_salience signal decides how strongly a token is committed to the store.
        Vectorised as at most two slice copies (no per-token python loop).
        """
        if self._store_k is None:
            raise RuntimeError("EpisodicMemory.write() called before reset(batch_size, device)")
        # A chunk larger than the ring can at most leave its last `capacity` tokens behind;
        # clamp up front so the two-slice wrap logic below can never overflow (M3 fix).
        if H.shape[1] > self.capacity:
            H = H[:, -self.capacity:]
            if salience is not None:
                salience = salience[:, -self.capacity:]
        B, C, _ = H.shape
        k = self._stream_keys(H).detach()
        v = self.v_proj(H).detach()
        if salience is not None:
            v = v * salience.unsqueeze(-1)
        pos = self._ptr
        first = min(C, self.capacity - pos)
        self._store_k[:, pos:pos + first] = k[:, :first]
        self._store_v[:, pos:pos + first] = v[:, :first]
        rest = C - first
        if rest > 0:                                   # ring wrap-around
            self._store_k[:, :rest] = k[:, first:]
            self._store_v[:, :rest] = v[:, first:]
        self._ptr = (pos + C) % self.capacity
        self._fill = min(self._fill + C, self.capacity)

    def read(self, H: torch.Tensor) -> torch.Tensor:
        """Retrieve from everything written so far. H: (B, C, D) -> (B, C, D)."""
        if self._store_k is None:
            raise RuntimeError("EpisodicMemory.read() called before reset(batch_size, device)")
        if self._fill == 0:
            return H.new_zeros(H.shape[0], H.shape[1], self.d_model)
        q = self.q_proj(H).view(H.shape[0], H.shape[1], self.n_heads, self.kd)
        q = q.reshape(H.shape[0], H.shape[1], self.k_total)   # match stored key layout
        cand_k = self._store_k[:, : self._fill]
        cand_v = self._store_v[:, : self._fill]
        return self._retrieve(q, cand_k, cand_v, allowed=None)

