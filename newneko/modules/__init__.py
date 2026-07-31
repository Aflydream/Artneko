"""Newneko architecture modules."""

from __future__ import annotations

from .common import RMSNorm, build_rope_cache, apply_rope
from .encoder import SparseEncoder, EncoderBlock, MoEFeedForward, LocalWindowSelfAttention
from .memory import EpisodicMemory
from .reasoner import IterativeReasoner
from .gate import NeuromodulatoryGate, GateSignals
from .predictive_head import PredictiveHead

__all__ = [
    "RMSNorm",
    "build_rope_cache",
    "apply_rope",
    "SparseEncoder",
    "EncoderBlock",
    "MoEFeedForward",
    "LocalWindowSelfAttention",
    "EpisodicMemory",
    "IterativeReasoner",
    "NeuromodulatoryGate",
    "GateSignals",
    "PredictiveHead",
]
