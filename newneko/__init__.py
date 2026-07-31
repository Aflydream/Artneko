"""Newneko / Artneko package.

Artneko is the architecture (design paradigm); Newneko 1 is the first concrete
model implemented from it.
"""

from __future__ import annotations

from .config import (
    NewnekoConfig,
    TransformerConfig,
    tiny_config,
    tiny_transformer_config,
    tiny_mm_config,
)
from .backbone import ArtnekoBackbone
from .model import Newneko1
from .model_mm import NewnekoMM
from .perception import MultimodalEmbedder

__all__ = [
    "NewnekoConfig",
    "TransformerConfig",
    "tiny_config",
    "tiny_transformer_config",
    "tiny_mm_config",
    "ArtnekoBackbone",
    "Newneko1",
    "NewnekoMM",
    "MultimodalEmbedder",
]
