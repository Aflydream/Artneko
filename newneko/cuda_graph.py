"""CUDA-graph capture for the Newneko forward: replay instead of re-dispatching.

WHY
---
Profiling says this model is LAUNCH-BOUND, not compute-bound. At T=512 the forward
issues ~1920 aten calls for a 2-layer model (the delta-scan memory alone is 52% of
them), and going from batch 1 to batch 16 -- 16x the arithmetic -- costs only 1.2x the
wall clock. The GPU is idling while Python and the dispatcher enqueue work.

Neither standard fix was available here:
  * torch.compile needs Triton, which is not installed on this Windows box;
  * CUDA graphs refused to capture because MoEFeedForward's exact dispatch reads
    `counts.tolist()` back to the host every layer.

Setting cfg.moe_capacity_factor > 0 removes that last sync (fixed-capacity dispatch,
static shapes), which makes the whole eval forward capturable. A captured graph replays
the entire kernel sequence with ONE launch, so per-op dispatch cost disappears.

SCOPE / CAVEATS
---------------
  * Inference only (no_grad). Capturing backward needs make_graphed_callables and a
    static optimizer step; not attempted here.
  * One graph per input shape. Shapes are cached, so a varying-length eval loop just
    captures once per distinct T.
  * The returned tensor lives in the graph's private memory pool and is OVERWRITTEN by
    the next replay. `clone_output=True` (default) copies it out; set it False only if
    you consume the result before replaying again.
  * Anything reading a device value on the host (`.item()`, `.tolist()`) inside the
    captured region will fail capture. IterativeReasoner.infer's early-exit check does
    exactly that -- use the training-style forward, or disable the reasoner, when capturing.

Usage:
    from newneko.cuda_graph import GraphedForward
    g = GraphedForward(model)              # model built with moe_capacity_factor > 0
    logits = g(tokens)                     # first call captures, later calls replay
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GraphedForward:
    """Shape-keyed CUDA-graph cache around ``module(tokens) -> dict | Tensor``."""

    def __init__(self, module: nn.Module, warmup: int = 3, clone_output: bool = True):
        if not torch.cuda.is_available():
            raise RuntimeError("GraphedForward requires CUDA")
        self.module = module
        self.warmup = warmup
        self.clone_output = clone_output
        self._graphs: dict[tuple, tuple] = {}     # shape -> (graph, static_in, static_out)

    # -- capture -------------------------------------------------------------
    def _capture(self, tokens: torch.Tensor):
        static_in = tokens.clone()
        # Warm up on a side stream first: the caching allocator and any lazily-initialised
        # cuBLAS/cuDNN handles must be settled BEFORE capture, or they get baked in wrong.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(self.warmup):
                self.module(static_in)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            static_out = self.module(static_in)
        self._graphs[tuple(tokens.shape)] = (graph, static_in, static_out)
        return self._graphs[tuple(tokens.shape)]

    # -- replay --------------------------------------------------------------
    def __call__(self, tokens: torch.Tensor):
        key = tuple(tokens.shape)
        entry = self._graphs.get(key) or self._capture(tokens)
        graph, static_in, static_out = entry
        static_in.copy_(tokens)                   # feed this call's data into the static slot
        graph.replay()
        return self._detach(static_out)

    def _detach(self, out):
        if not self.clone_output:
            return out
        if torch.is_tensor(out):
            return out.clone()
        if isinstance(out, dict):
            return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in out.items()}
        if isinstance(out, (list, tuple)):
            return type(out)(v.clone() if torch.is_tensor(v) else v for v in out)
        return out

    @property
    def captured_shapes(self) -> list[tuple]:
        return list(self._graphs)


def graph_capturable(cfg) -> tuple[bool, str]:
    """Cheap pre-flight: would a forward under this config capture? (reason if not)."""
    if cfg.use_moe and cfg.moe_capacity_factor <= 0:
        return False, ("moe_capacity_factor is 0, so MoE dispatch calls counts.tolist() "
                       "(a device->host sync) every layer; set it to e.g. 1.25-2.0")
    return True, "ok"
