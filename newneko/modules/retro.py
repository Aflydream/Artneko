"""RETRO-style retrieval augmentation: unbounded external recall to beat the fixed-state wall.

The delta-net memory's fixed kd x dv state saturates (distance_curve.py: recall collapses past ~4x
local reach). Retrieval removes the ceiling: keep the past as addressable chunks and, per query
chunk, retrieve the top-k most relevant PAST chunks and cross-attend. Chunk-level cost
O(T*(nb + k*chunk)) -- sub-quadratic, never forms a T x T matrix.

Causality: a query chunk may retrieve only strictly-earlier whole chunks -> no target leakage, no
intra-cross-attention mask needed.
External library ("true RETRO"): ``load_external(H_ext)`` caches a frozen pre-embedded chunk library;
external chunks join the within-sequence ones in one shared top-k competition. Frozen "past" -> no
mask. With no library loaded the path is bit-identical to the within-sequence variant (test_retro.py).
Integration: gated residual read in encoder.EncoderBlock: x = x + precision * retro(norm_retro(x)).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NewnekoConfig


class RetroRetrieval(nn.Module):
    """Within-sequence causal chunk retrieval + cross-attention (RETRO-lite v0).

    forward(H) -> (B, T, D): for each chunk, retrieve the top-k most similar strictly-earlier
    chunks and cross-attend this chunk's tokens to their tokens. Sub-quadratic, strictly causal.
    """

    def __init__(self, cfg: NewnekoConfig, chunk: int = 32, top_k: int = 2):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.scale = self.dh ** -0.5
        self.chunk = chunk
        self.top_k = top_k
        # query/key drive retrieval scoring + cross-attention; value is the retrieved content.
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # LEARNABLE cross-attention temperature. self.scale = dh**-0.5 is the textbook
        # Transformer scaling, which assumes UNNORMALISED q,k with unit per-dim variance
        # (so q.k ~ N(0, dh)). Here the keys are unit-normalised over the full d_model, so
        # q.k is a bounded cosine and dividing by sqrt(dh) shrinks it further: measured
        # logit spread 0.38-0.47 against a needed log(kc*C) of 4.2-5.6, i.e. a top attention
        # weight of 1.21-1.26x chance. The cross-attention WAS the uniform prior -- which is
        # exactly the "honest negative" recorded in retro_external_eval.py's docstring.
        # Init log(20): with cosine logits in [-1,1] that clears log(256)=5.5 comfortably.
        # (The same bug and the same fix apply to memory.EpisodicMemory._retrieve.)
        self.logit_scale = nn.Parameter(torch.tensor(20.0).log())
        # intra-chunk positional channel for the cross-attention. Content embeddings alone
        # cannot tell WHICH token inside a retrieved chunk to copy ("the j-th byte after the
        # key"): a causal encoding of the neighbour chunk stores no successor content at a
        # matched position, so copy-style reads NEED position. Two complementary channels:
        #   - RoPE on q / neighbour-k over intra-chunk positions -> relative offsets (e.g.
        #     "my position + 1") are first-order learnable instead of a slow table climb;
        #   - additive bias table (zero-init) for arbitrary non-relative layouts.
        # (KV-probe status: even with these channels the tiny-scale probe stayed at the
        #  uniform prior -- see retro_external_eval.py docstring for the honest negative.)
        self.rope_base = cfg.rope_base
        self.pos_bias = nn.Parameter(torch.zeros(chunk, chunk))
        # frozen external library cache (plain attrs: not in state_dict, refreshed on demand)
        self._ext_summ = None    # (Ne, D)    unit chunk-summary keys
        self._ext_k = None       # (Ne, C, D) unit token keys
        self._ext_v = None       # (Ne, C, D) token values
        self.collect_stats = False   # opt-in diagnostics (host sync!); eval/tests only
        self.last_ext_hit_frac = None  # fraction of top-k picks that came from the library

    def _intra_rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Rotate the last dim of x by intra-chunk positions. x: (..., P, D), pos: (P,)."""
        half = x.shape[-1] // 2
        freq = self.rope_base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        ang = pos.to(torch.float32)[:, None] * freq[None]    # (P, half)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    @torch.no_grad()
    def load_external(self, H_ext: torch.Tensor) -> None:
        """Cache an external chunk library from pre-embedded hidden states.

        H_ext: (Ne, C, D) with C == self.chunk, already on this module's device.
        Projections use the CURRENT weights -> call again after training steps to refresh.
        """
        Ne, C, D = H_ext.shape
        if C != self.chunk:
            raise ValueError(f"external chunk size {C} != retro chunk {self.chunk}")
        if D != self.d_model:
            raise ValueError(f"external dim {D} != d_model {self.d_model}")
        kk = F.normalize(self.k_proj(H_ext), dim=-1)         # unit keys, same domain as kb
        self._ext_k = kk
        self._ext_v = self.v_proj(H_ext)
        self._ext_summ = F.normalize(kk.mean(dim=1), dim=-1)  # (Ne, D) cosine summary index

    def clear_external(self) -> None:
        self._ext_summ = self._ext_k = self._ext_v = None
        self.last_ext_hit_frac = None

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        B, T, D = H.shape
        C, k = self.chunk, self.top_k
        H_in = H
        pad = (C - T % C) % C
        if pad:
            H = F.pad(H, (0, 0, 0, pad))
        Tp = T + pad
        nb = Tp // C

        q = self.q_proj(H)                                   # (B,Tp,D)
        kk = F.normalize(self.k_proj(H), dim=-1)             # unit keys (content-addressing)
        # unit-normalise the query the same way, so the cross-attention logit below is a
        # true cosine in [-1,1] and the learnable temperature fully controls its sharpness
        q = F.normalize(q, dim=-1)
        vv = self.v_proj(H)
        qb = q.view(B, nb, C, D)
        kb = kk.view(B, nb, C, D)
        vb = vv.view(B, nb, C, D)

        # chunk summary key = mean of unit keys over the chunk's tokens (coarse retrieval index)
        summ = F.normalize(kb.mean(dim=2), dim=-1)           # (B, nb, D)
        chunk_scores = torch.einsum("bid,bjd->bij", summ, summ)   # (B, nb, nb) chunk-vs-chunk

        # strictly-earlier candidate mask (chunk i may see chunks j < i)
        idx = torch.arange(nb, device=H.device)
        causal = idx[None, :] < idx[:, None]                 # (nb, nb) True where j < i
        neg = torch.finfo(chunk_scores.dtype).min
        chunk_scores = chunk_scores.masked_fill(~causal[None], neg)

        # external library candidates: frozen past -> always visible, no causal mask.
        # They join the SAME top-k competition (cosine summary scores share one domain).
        cand_k, cand_v = kb, vb                              # (B, n_cand, C, D) candidate pool
        if self._ext_summ is not None:
            es = self._ext_summ.to(device=H.device, dtype=summ.dtype)
            ext_scores = torch.einsum("bid,ed->bie", summ, es)         # (B, nb, Ne)
            chunk_scores = torch.cat([chunk_scores, ext_scores], dim=-1)
            Ne = es.shape[0]
            ek = self._ext_k.to(device=H.device, dtype=kb.dtype).unsqueeze(0).expand(B, Ne, C, D)
            ev = self._ext_v.to(device=H.device, dtype=vb.dtype).unsqueeze(0).expand(B, Ne, C, D)
            cand_k = torch.cat([cand_k, ek], dim=1)          # (B, nb+Ne, C, D)
            cand_v = torch.cat([cand_v, ev], dim=1)

        n_cand = cand_k.shape[1]                             # nb (no library) or nb+Ne
        kc = min(k, n_cand)
        top_val, top_idx = chunk_scores.topk(kc, dim=-1)     # (B, nb, kc)
        valid = top_val > neg / 2                            # (B, nb, kc) real vs padded pick
        if self.collect_stats and self._ext_summ is not None:
            self.last_ext_hit_frac = float(((top_idx >= nb) & valid).float().mean())

        # gather the top-kc chunks' tokens: (B, nb, kc, C, D)
        gid = top_idx.view(B, nb, kc, 1, 1).expand(B, nb, kc, C, D)
        nk = torch.gather(cand_k.unsqueeze(1).expand(B, nb, n_cand, C, D), 2, gid)
        nv = torch.gather(cand_v.unsqueeze(1).expand(B, nb, n_cand, C, D), 2, gid)
        nk = nk.reshape(B, nb, kc * C, D)                    # retrieved neighbour keys
        nv = nv.reshape(B, nb, kc * C, D)                    # retrieved neighbour values

        # cross-attention: query chunk tokens attend over retrieved neighbour tokens.
        # RoPE over intra-chunk positions gives the copy offset a direct positional channel
        # (rotation preserves norms, so the unit-key geometry of retrieval is untouched).
        ipos = torch.arange(C, device=H.device)
        qr = self._intra_rope(qb, ipos)                                # (B,nb,C,D)
        nkr = self._intra_rope(nk.view(B, nb, kc, C, D), ipos).reshape(B, nb, kc * C, D)
        # Logits in fp32, like the softmax below. The learnable temperature multiplies the
        # cosine by ~20, so it multiplies the score's rounding error by ~20 too: a bf16
        # cosine carries ~2e-3 of quantisation, which becomes ~4e-2 of logit error and can
        # flip which neighbour wins a now-sharp softmax. (Under fp32 this cast is a no-op.)
        att = torch.einsum("bicd,bind->bicn", qr.float(), nkr.float())  # (B,nb,C,kc*C) cosine
        att = att * self.logit_scale.exp().clamp(max=100.0).float()     # learnable temperature
        att = att + self.pos_bias.repeat(1, kc).float()      # additive non-relative layouts
        vmask = valid.view(B, nb, kc, 1).expand(B, nb, kc, C).reshape(B, nb, 1, kc * C)
        att = att.masked_fill(~vmask, neg)
        # softmax in fp32 for low-precision robustness (att is already fp32 above)
        w = torch.nan_to_num(F.softmax(att, dim=-1), nan=0.0).to(nv.dtype)  # chunk 0 -> 0
        ctx = torch.einsum("bicn,bind->bicd", w, nv)                   # (B,nb,C,D)
        # softmax over an all-masked row returns UNIFORM weights (not nan), which would average
        # non-existent neighbours; explicitly zero chunks that have no valid neighbour (e.g. chunk 0).
        has_neighbour = valid.any(dim=2).view(B, nb, 1, 1)             # (B,nb,1,1)
        ctx = ctx * has_neighbour
        out = self.out_proj(ctx.reshape(B, Tp, D))[:, :T]
        return out.to(H_in.dtype)


@torch.no_grad()
def load_library(model, chunks: torch.Tensor) -> int:
    """Encode raw byte/token chunks per retro layer and load them into every retro block.

    chunks: (Ne, C) integer token ids (e.g. store.pt["chunks"] from build_semantic_library.py).

    Domain alignment: each retro layer queries with its OWN post-norm hidden state
    (retro(norm_retro(x))), so the library must be encoded in the same representation --
    layer-0 embeddings would never match a deep layer's queries (verified failure mode:
    the KV probe stayed at chance with embedding-encoded libraries). We therefore run the
    model's regular forward over the library chunks (each chunk as an independent short
    sequence, RETRO-style) and capture every retro block's norm_retro OUTPUT via hooks;
    that tensor is exactly what forward() will compare queries against.
    Returns the number of retro blocks loaded. Call again after weight updates to refresh.
    """
    device = next(model.parameters()).device
    tok = chunks.to(device=device, dtype=torch.long)
    retro_blocks = [b for b in model.backbone.encoder.blocks if getattr(b, "use_retro", False)]
    if not retro_blocks:
        return 0
    for b in retro_blocks:                       # library chunks must not retrieve recursively
        b.retro.clear_external()
    captured: dict[int, torch.Tensor] = {}
    hooks = [b.norm_retro.register_forward_hook(
                 lambda mod, inp, out, i=i: captured.__setitem__(i, out.detach()))
             for i, b in enumerate(retro_blocks)]
    was_training = model.training
    try:
        model.eval()                             # deterministic encoding of the library
        model.forward(tok)                       # (Ne, C) -> hooks grab each layer's (Ne, C, D)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()
    for i, b in enumerate(retro_blocks):
        b.retro.load_external(captured[i])
    return len(retro_blocks)


def clear_library(model) -> None:
    """Drop the external library from every retro block (restores within-sequence-only mode)."""
    for blk in model.backbone.encoder.blocks:
        if getattr(blk, "use_retro", False):
            blk.retro.clear_external()
