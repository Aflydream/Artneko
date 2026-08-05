"""Newneko 1 configuration.

Central dataclasses for the Artneko model (Newneko 1) and the matched Transformer baseline; every
module in ``newneko/modules`` consumes ``NewnekoConfig`` so the whole network is reconfigurable from
here. Roadmap mapping: sparse encoder (windowed attn + MoE), dual memory (delta-net + kNN store),
iterative reasoner (weight-shared + ACT halt), neuromodulatory gate (3 signals), predictive head
(LM logits + JEPA latent prediction).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass
class NewnekoConfig:
    # ---- core dims ----
    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    dropout: float = 0.0
    max_seq_len: int = 2048
    norm_eps: float = 1e-5
    rope_base: float = 10000.0

    # ---- local windowed attention ----
    window_size: int = 128          # each token attends to <= window_size past tokens

    # ---- MoE sparse FFN ----
    use_moe: bool = True
    n_experts: int = 8
    moe_top_k: int = 2
    d_ff: int = 0                   # 0 -> defaults to 4 * d_model in __post_init__
    moe_aux_loss_weight: float = 1e-2
    # Dispatch mode. 0.0 = exact sorted dispatch (every routed token reaches its expert,
    # but costs one counts.tolist() device sync per layer per forward and has data-dependent
    # shapes). > 0 = fixed-capacity dispatch: each expert gets ceil(N*top_k/E * factor)
    # slots, so shapes are static and nothing touches the host -- which is what makes the
    # forward CUDA-graph capturable. Measured: that sync was the ONLY capture blocker in the
    # eval forward, and the model is launch-bound (T=512, batch 1->16 = 16x work for 1.2x
    # time). Tokens past capacity are dropped, so 1.25-2.0 is the useful range.
    moe_capacity_factor: float = 0.0

    # ---- dual memory (gated multi-head delta-net + episodic kNN store) ----
    use_memory: bool = True
    mem_heads: int = 4              # multi-head delta-net (raises recall capacity, fewer key collisions)
    mem_key_dim: int = 0            # per-head key/query dim; 0 -> same as value head dim (smaller = cheaper)
    mem_chunk: int = 64             # scan chunk; the Hillis-Steele scan removed the serial-depth
                                    # penalty of small chunks, and total work/activations grow as
                                    # O(T*chunk) -> 64 is as fast as 128 with half the memory
    mem_use_forget_gate: bool = True   # data-dependent per-head decay (forget stale associations)
    mem_decay_min: float = 0.5      # floor on per-step retention (log-space scan makes any value safe)
    mem_beta_scale: float = 2.0     # write strength = scale*sigmoid: (0,2) admits exact overwrite at the
                                    # centre (beta=1) and negative transition eigenvalues (expressivity)
    mem_dual_value: bool = True     # half the heads store successor values (induction), half store SELF
                                    # values (direct positional fetch; fixes the position-0 blind spot)
    mem_phase: bool = True          # data-dependent phase clock -> relative positional addressing in O(T)
    mem_phase_base: float = 10000.0    # multi-frequency base for the phase rotation (RoPE-style spectrum)
    mem_top_k: int = 8
    mem_capacity: int = 4096        # ring-buffer size of stored (key, value) pairs
    # read-side deconvolution (OLAM / pseudo-inverse read): OFF by default. When on, the memory
    # swaps the delta-rule scan for a gated-Hebbian accumulation (Sh=a*Sh+b*k v^T, G=a*G+b*k k^T)
    # read as o_t = q_t^T (G_{t-1}+ridge*I)^-1 Sh_{t-1} -- read-side error correction (extra
    # query-time compute) instead of a bigger state, to probe the fixed-state capacity wall.
    mem_deconv_read: bool = False   # OFF -> delta chunk-scan path bitwise unchanged (test_memory_chunk)
    mem_deconv_ridge: float = 1e-3  # ridge lambda on the key second-moment inverse (stability)
    # frequency-multiplexed memory (FMM): OFF by default. When on, q,k get an EXTRA absolute
    # content-driven rotation band=fn(H) (on top of the cumulative phase clock) so colliding keys
    # in different contexts separate in frequency -- a learnable capacity axis for repeats/entities.
    mem_fmm: bool = False           # OFF -> _proj_heads bitwise unchanged (test_memory_chunk 5.59e-6)
    mem_layers: Tuple[int, ...] = ()  # layers whose block runs the memory mixer; () -> every layer
                                      # (per-block long-range mixing is the validated design)

    # ---- retrieval augmentation (RETRO): unbounded external recall past the fixed-state wall ----
    use_retro: bool = False         # OFF by default -> zero impact on existing gates / matched_eval
    retro_chunk: int = 32           # query/retrieval chunk size for the retro cross-attention
    retro_top_k: int = 2            # neighbour chunks retrieved per query chunk
    retro_layers: Tuple[int, ...] = ()  # layers running the retro mixer; () -> every layer when enabled

    # ---- iterative reasoner (adaptive computation time) ----
    use_reasoner: bool = True
    max_ponder_steps: int = 4
    ponder_epsilon: float = 1e-2    # halt when cumulative halt-prob > 1 - epsilon
    ponder_loss_weight: float = 1e-2
    # MEASURED (copy task, d64/L2/w4, 400 steps, 3 seeds, max_ponder_steps=4):
    #   ponder_loss_weight=1e-2 -> mean_steps 1.11 / 1.14 / 1.04
    #   ponder_loss_weight=0.0  -> mean_steps 1.33 / 1.91 / 2.16
    # At the default the reasoner halts after ~1 of 4 steps, i.e. the adaptive-depth
    # "System-2" lever is effectively inert while still paying for its parameters. The
    # term is a raw penalty on expected steps, with none of PonderNet's KL-to-a-geometric-
    # prior counterweight, so nothing pushes back toward thinking longer. Accuracy impact
    # was NOT resolvable at this scale (seed variance 0.44-0.81 dwarfs the difference) --
    # if you are studying the reasoner, sweep this knob rather than trusting the default.

    # ---- latent multi-branch thinking (Coconut-style, arXiv:2412.06769) ----
    use_branch_reasoner: bool = False   # OFF by default -> single-branch path bitwise unchanged
    n_branches: int = 3             # K parallel thought branches (validated 2..4 when enabled)
    branch_fusion: str = "confidence"   # branch-dim softmax over learned confidence scores
    # cognitive-load-adaptive branch width: easy samples take the single-branch fast
    # path, only hard ones expand to the full K-branch deliberation
    use_adaptive_width: bool = False    # requires use_branch_reasoner=True to take effect
    adaptive_width_metric: str = "halt_entropy"   # per-sample difficulty signal source
    adaptive_width_threshold: float = 0.5   # normalised difficulty in (0,1); > threshold -> hard

    # ---- human-like thinking pillars (Phase 1: modules only, ALL OFF by default) ----
    use_surprise: bool = False      # per-token prediction-error (surprise) estimator
    surprise_loss_weight: float = 0.05  # scale on the surprise predictor's aux loss
    use_energy_reasoner: bool = False   # energy-trajectory halting variant of the reasoner
    energy_gain_init: float = 1.0   # init of the learnable energy->halt-logit coupling
    use_slow_stream: bool = False   # chunk-level slow stream (coarse background channel)
    slow_chunk: int = 8             # tokens per slow-stream chunk summary

    # ---- neuromodulatory gate ----
    use_gate: bool = True

    # ---- training-time memory/compute trade ----
    grad_checkpoint: bool = False   # recompute encoder blocks in backward (fits bigger models / longer
                                    # sequences in the 8GB envelope, at ~1 extra forward of compute)

    # ---- predictive head ----
    tie_embeddings: bool = True
    jepa_weight: float = 0.1
    jepa_horizon: int = 1           # predict latent state this many steps ahead

    # ---- multimodal (VLM+) ----
    use_vision: bool = False
    image_size: int = 32
    patch_size: int = 8
    n_channels: int = 3
    n_modalities: int = 4           # text / image / audio / ... (type embeddings)

    # ---- derived (filled in __post_init__) ----
    d_head: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        self.d_head = self.d_model // self.n_heads
        if self.use_retro and self.retro_chunk <= 0:
            raise ValueError(f"retro_chunk ({self.retro_chunk}) must be > 0 when use_retro")
        if self.use_retro and self.retro_top_k < 1:
            raise ValueError(f"retro_top_k ({self.retro_top_k}) must be >= 1 when use_retro")
        self.retro_layers = tuple(self.retro_layers) if self.retro_layers else tuple(range(self.n_layers))
        if self.use_memory and self.d_model % self.mem_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by mem_heads ({self.mem_heads})"
            )
        if self.use_memory:
            # resolved per-head key dim (memory.py: kd = mem_key_dim if > 0 else value head dim)
            kd = self.mem_key_dim if self.mem_key_dim > 0 else self.d_model // self.mem_heads
            if self.mem_phase and kd % 2 != 0:
                raise ValueError(
                    f"mem_phase requires an even per-head key dim, got kd={kd} "
                    f"(mem_key_dim={self.mem_key_dim}, d_model={self.d_model}, mem_heads={self.mem_heads})"
                )
            if not (0.0 < self.mem_decay_min < 1.0):
                raise ValueError(
                    f"mem_decay_min ({self.mem_decay_min}) must be in the open interval (0, 1)"
                )
            if self.mem_deconv_read and not (self.mem_deconv_ridge > 0.0):
                raise ValueError(
                    f"mem_deconv_ridge ({self.mem_deconv_ridge}) must be > 0 when mem_deconv_read"
                )
        if self.use_moe and not (1 <= self.moe_top_k <= self.n_experts):
            raise ValueError(
                f"moe_top_k ({self.moe_top_k}) must be in [1, n_experts={self.n_experts}]"
            )
        if self.d_ff <= 0:
            self.d_ff = 4 * self.d_model
        if not self.mem_layers:
            # default: every layer runs the per-block memory mixer (the validated design)
            self.mem_layers = tuple(range(self.n_layers))
        else:
            self.mem_layers = tuple(self.mem_layers)
        if self.use_vision and self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})"
            )
        if self.use_slow_stream and self.slow_chunk <= 0:
            raise ValueError(f"slow_chunk ({self.slow_chunk}) must be > 0 when use_slow_stream")
        if self.surprise_loss_weight < 0:
            raise ValueError(f"surprise_loss_weight ({self.surprise_loss_weight}) must be >= 0")
        if self.use_energy_reasoner and self.energy_gain_init < 0:
            raise ValueError(
                f"energy_gain_init ({self.energy_gain_init}) must be >= 0 when use_energy_reasoner"
            )
        if self.use_branch_reasoner and not (2 <= self.n_branches <= 4):
            raise ValueError(
                f"n_branches ({self.n_branches}) must be in [2, 4] when use_branch_reasoner"
            )
        if self.use_branch_reasoner and self.branch_fusion != "confidence":
            raise ValueError(
                f"branch_fusion ({self.branch_fusion!r}) must be 'confidence' when use_branch_reasoner"
            )
        if self.use_branch_reasoner and self.use_energy_reasoner:
            raise ValueError(
                "use_branch_reasoner and use_energy_reasoner cannot both be True: "
                "branching is only defined for the base IterativeReasoner"
            )
        if self.use_adaptive_width and not self.use_branch_reasoner:
            raise ValueError(
                "use_adaptive_width requires use_branch_reasoner=True: adaptive width "
                "is only defined over the multi-branch path"
            )
        if self.use_adaptive_width and self.adaptive_width_metric not in ("halt_entropy",):
            raise ValueError(
                f"adaptive_width_metric ({self.adaptive_width_metric!r}) must be one of "
                f"('halt_entropy',) when use_adaptive_width"
            )
        if self.use_adaptive_width and not (0.0 < self.adaptive_width_threshold < 1.0):
            raise ValueError(
                f"adaptive_width_threshold ({self.adaptive_width_threshold}) must be in "
                f"the open interval (0, 1) when use_adaptive_width"
            )
        # ---- appended cross-switch checks (task #27; purely additive, existing semantics kept) ----
        # branch / energy reasoners are variants dispatched inside `if cfg.use_reasoner` in
        # backbone.py -- enabling them with the reasoner off would be a silent no-op.
        if self.use_branch_reasoner and not self.use_reasoner:
            raise ValueError(
                "use_branch_reasoner requires use_reasoner=True: the branch reasoner is a "
                "variant of the iterative reasoner and is never constructed when it is off"
            )
        if self.use_energy_reasoner and not self.use_reasoner:
            raise ValueError(
                "use_energy_reasoner requires use_reasoner=True: the energy reasoner is a "
                "variant of the iterative reasoner and is never constructed when it is off"
            )
        if self.use_reasoner and self.max_ponder_steps < 1:
            raise ValueError(
                f"max_ponder_steps ({self.max_ponder_steps}) must be >= 1 when use_reasoner"
            )
        if self.use_reasoner and not (0.0 < self.ponder_epsilon < 1.0):
            raise ValueError(
                f"ponder_epsilon ({self.ponder_epsilon}) must be in the open interval (0, 1) "
                f"when use_reasoner"
            )
        # layer-selection tuples must reference existing layers (encoder.py indexes blocks by
        # `layer_idx in cfg.mem_layers/retro_layers`; an out-of-range index silently never fires)
        bad_mem = [i for i in self.mem_layers if not (0 <= i < self.n_layers)]
        if bad_mem:
            raise ValueError(
                f"mem_layers contains out-of-range layer indices {bad_mem} "
                f"(valid range: [0, n_layers={self.n_layers}))"
            )
        bad_retro = [i for i in self.retro_layers if not (0 <= i < self.n_layers)]
        if bad_retro:
            raise ValueError(
                f"retro_layers contains out-of-range layer indices {bad_retro} "
                f"(valid range: [0, n_layers={self.n_layers}))"
            )

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("d_head", None)   # derived (init=False): keep the dict round-trippable
        return d


@dataclass
class TransformerConfig:
    """Matched decoder-only Transformer baseline (global causal attention, dense FFN)."""

    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 0
    dropout: float = 0.0
    max_seq_len: int = 2048
    norm_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    window: int = 0                 # 0 = global attention; >0 = local sliding window (compute-matched baseline)

    d_head: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        self.d_head = self.d_model // self.n_heads
        if self.d_ff <= 0:
            self.d_ff = 4 * self.d_model

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("d_head", None)   # derived (init=False): keep the dict round-trippable
        return d


def tiny_config(**overrides) -> NewnekoConfig:
    """A very small config for CPU smoke tests / unit tests."""
    base = dict(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        window_size=16,
        n_experts=4,
        moe_top_k=2,
        mem_capacity=128,
        mem_top_k=4,
        max_ponder_steps=3,
        max_seq_len=256,
    )
    base.update(overrides)
    return NewnekoConfig(**base)


def tiny_transformer_config(**overrides) -> TransformerConfig:
    base = dict(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_seq_len=256,
    )
    base.update(overrides)
    return TransformerConfig(**base)


def tiny_mm_config(**overrides) -> NewnekoConfig:
    """Tiny multimodal config for smoke tests (vision enabled)."""
    base = dict(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        window_size=16,
        n_experts=4,
        moe_top_k=2,
        mem_capacity=128,
        mem_top_k=4,
        max_ponder_steps=3,
        max_seq_len=256,
        use_vision=True,
        image_size=16,
        patch_size=8,
        n_channels=3,
    )
    base.update(overrides)
    return NewnekoConfig(**base)


# ---------------------------------------------------------------------------
# Curated presets (task #27): tame the combinatorics of the ~27 use_*/experiment
# switches with three vetted entry points. Purely additive -- nothing above
# (defaults, validation, tiny_* factories) changes.
# ---------------------------------------------------------------------------


def minimal_config(**overrides) -> NewnekoConfig:
    """Every experimental mechanism OFF: the smallest runnable Newneko model.

    Windowed attention + dense FFN + LM head only (no MoE / memory / RETRO /
    reasoner / gate / human-like pillars / vision; JEPA aux loss disabled).
    Use it as the bottom rung of ablation ladders, as a fast debugging model,
    or as the sanity baseline when bisecting a regression to one mechanism.
    Core dims stay at the class defaults; override freely.
    """
    base = dict(
        use_moe=False,
        use_memory=False,
        use_retro=False,
        use_reasoner=False,
        use_branch_reasoner=False,
        use_adaptive_width=False,
        use_surprise=False,
        use_energy_reasoner=False,
        use_slow_stream=False,
        use_gate=False,
        use_vision=False,
        grad_checkpoint=False,
        jepa_weight=0.0,
    )
    base.update(overrides)
    return NewnekoConfig(**base)


def standard_config(**overrides) -> NewnekoConfig:
    """The recommended default combination -- exactly ``NewnekoConfig()``.

    Validated production mix: MoE + dual memory (forget gate / dual value /
    phase clock) + iterative reasoner + neuromodulatory gate + JEPA head;
    all research-phase switches (RETRO, branch/energy reasoner, surprise,
    slow stream, deconv read, vision) stay off. Field-for-field identical to
    the bare constructor; exists so call sites can state intent explicitly
    instead of relying on implicit defaults.
    """
    return NewnekoConfig(**overrides)


def full_stack_config(**overrides) -> NewnekoConfig:
    """Every compatible mechanism ON: the research "everything on" preset.

    Mirrors the switch combination validated end-to-end (construct / forward /
    backward / generate) in ``research/full_stack_artneko.py::full_config``:
    memory (8 heads, phase, forget gate, dual value) + MoE + gate + ponder
    reasoner + multi-branch latent thinking + surprise + slow stream + RETRO
    + JEPA. The one mutex is resolved the same way: branch reasoner is "real
    thinking", so the energy reasoner stays off. Dims are the small research
    footprint from that script; scale them up via overrides.
    """
    base = dict(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, window_size=16, max_seq_len=1024,
        use_memory=True, mem_heads=8, mem_key_dim=16, mem_phase=True, mem_use_forget_gate=True,
        mem_dual_value=True, mem_deconv_read=False,          # deconv is a separate read mode (off here)
        use_moe=True, n_experts=8, moe_top_k=2,
        use_gate=True,                                        # 3-signal neuromodulatory gate
        use_reasoner=True, max_ponder_steps=4,                # iterative "real thinking" (ACT ponder)
        use_branch_reasoner=True, n_branches=3,               # multi-hypothesis latent thinking (Coconut)
        use_energy_reasoner=False,                            # mutually exclusive with branch -> off
        use_surprise=True,                                    # surprise-gated memory
        use_slow_stream=True, slow_chunk=8,                   # fast/slow dual-clock
        use_retro=True, retro_chunk=32, retro_top_k=2,        # within-seq retrieval augmentation
        jepa_weight=0.1,                                      # predictive JEPA head
        grad_checkpoint=False,
    )
    base.update(overrides)
    return NewnekoConfig(**base)
