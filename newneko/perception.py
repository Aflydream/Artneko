"""Perception front-end: turn raw multimodal inputs into a unified token stream.

Each modality gets a small encoder projecting into the shared d_model space, plus a learned
modality-type embedding. v1 supports text + images (audio slots in the same way). A VLM batch is
laid out [image patches | text tokens] so text attends to image tokens locally AND can retrieve
them from episodic memory regardless of distance.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import NewnekoConfig

# modality ids
MOD_TEXT = 0
MOD_IMAGE = 1


class PatchEmbed(nn.Module):
    """Image -> patch tokens via a strided conv (Conv2d patchify)."""

    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.grid = cfg.image_size // cfg.patch_size
        self.n_patches = self.grid * self.grid
        self.proj = nn.Conv2d(
            cfg.n_channels, cfg.d_model,
            kernel_size=cfg.patch_size, stride=cfg.patch_size,
        )
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, cfg.d_model))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, C, H, W) -> (B, n_patches, D)
        x = self.proj(images)                      # (B, D, grid, grid)
        x = x.flatten(2).transpose(1, 2)           # (B, n_patches, D)
        return x + self.pos


class MultimodalEmbedder(nn.Module):
    def __init__(self, cfg: NewnekoConfig):
        super().__init__()
        self.cfg = cfg
        self.text_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.patch_embed = PatchEmbed(cfg) if cfg.use_vision else None
        self.modality_emb = nn.Embedding(cfg.n_modalities, cfg.d_model)

    def forward(
        self,
        text: torch.Tensor | None = None,        # (B, Lt) long
        image: torch.Tensor | None = None,       # (B, C, H, W) float
    ):
        if text is None and image is None:
            raise ValueError("MultimodalEmbedder needs at least one modality (text and/or image)")
        pieces, mod_ids, text_mask = [], [], []

        if image is not None:
            if self.patch_embed is None:
                raise ValueError(
                    "an image was passed but cfg.use_vision is False, so no patch embedder "
                    "was built; set use_vision=True in the config")
            img_tok = self.patch_embed(image)                        # (B, P, D)
            B, P, _ = img_tok.shape
            img_tok = img_tok + self.modality_emb(
                torch.full((B, P), MOD_IMAGE, device=img_tok.device, dtype=torch.long)
            )
            pieces.append(img_tok)
            mod_ids.append(torch.full((B, P), MOD_IMAGE, device=img_tok.device, dtype=torch.long))
            text_mask.append(torch.zeros(B, P, dtype=torch.bool, device=img_tok.device))

        if text is not None:
            txt_tok = self.text_embed(text)                          # (B, Lt, D)
            B, Lt, _ = txt_tok.shape
            txt_tok = txt_tok + self.modality_emb(
                torch.full((B, Lt), MOD_TEXT, device=txt_tok.device, dtype=torch.long)
            )
            pieces.append(txt_tok)
            mod_ids.append(torch.full((B, Lt), MOD_TEXT, device=txt_tok.device, dtype=torch.long))
            text_mask.append(torch.ones(B, Lt, dtype=torch.bool, device=txt_tok.device))

        embeds = torch.cat(pieces, dim=1)          # (B, T, D)
        modality_ids = torch.cat(mod_ids, dim=1)   # (B, T)
        text_positions = torch.cat(text_mask, dim=1)  # (B, T) bool
        return embeds, modality_ids, text_positions
