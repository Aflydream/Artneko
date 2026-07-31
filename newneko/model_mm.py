"""NewnekoMM -- the multimodal (VLM+) model of the Artneko architecture.

Same trunk as the text model; only the front-end changes to ``MultimodalEmbedder``. Input laid out
as ``[image patches | text tokens]``; predicts the next TEXT token autoregressively (image positions
carry no LM target, ignore_index=-100). More modalities = add an encoder + modality id in perception.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import NewnekoConfig
from .backbone import ArtnekoBackbone
from .perception import MultimodalEmbedder
from .modules.predictive_head import PredictiveHead
from .model import _lm_jepa_loss


class NewnekoMM(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.cfg = cfg
        self.embedder = MultimodalEmbedder(cfg)
        self.backbone = ArtnekoBackbone(cfg)
        self.head = PredictiveHead(cfg)
        if cfg.tie_embeddings:
            self.head.lm_head.weight = self.embedder.text_embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _n_img_tokens(self, image: torch.Tensor | None) -> int:
        if image is None or self.embedder.patch_embed is None:
            return 0
        return self.embedder.patch_embed.n_patches

    def forward(self, text: torch.Tensor | None = None, image: torch.Tensor | None = None) -> dict:
        embeds, modality_ids, text_positions = self.embedder(text=text, image=image)
        out = self.backbone(embeds)
        out["modality_ids"] = modality_ids
        out["text_positions"] = text_positions
        return out

    def build_targets(self, text: torch.Tensor, n_img: int) -> torch.Tensor:
        """Next-text-token targets over the [image | text] stream (image = -100)."""
        B, Lt = text.shape
        T = n_img + Lt
        targets = text.new_full((B, T), -100)
        if Lt >= 2:
            targets[:, n_img: n_img + Lt - 1] = text[:, 1:]
        return targets

    def compute_loss(self, text: torch.Tensor, image: torch.Tensor | None = None):
        out = self.forward(text=text, image=image)
        targets = self.build_targets(text, self._n_img_tokens(image))
        return _lm_jepa_loss(self.head, out, targets)

    @torch.no_grad()
    def logits(self, text: torch.Tensor | None = None, image: torch.Tensor | None = None):
        return self.head.logits(self.forward(text=text, image=image)["hidden"])

    def num_parameters(self, active: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if active:
            total -= self.backbone.moe_inactive_params()
        return total
