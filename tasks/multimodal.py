"""Synthetic vision-language task: classify an image, emit the class as a text token.

Each class has a fixed random image prototype; a sample is prototype + noise. The
batch is laid out for NewnekoMM as ``[image patches | PROMPT label]`` and supervised
to predict the label token at the PROMPT position -- which is only possible by
reading the image. A vision-blind model sits at chance (1/n_classes), so accuracy
well above chance proves the patch-embed + cross-modal fusion pathway works.
"""

from __future__ import annotations

import torch


class ImageClassToText:
    def __init__(self, n_classes: int = 8, image_size: int = 16, patch_size: int = 8,
                 n_channels: int = 3, noise: float = 0.3, seed: int = 0):
        self.n_classes = n_classes
        self.image_size = image_size
        self.patch_size = patch_size
        self.n_channels = n_channels
        self.noise = noise
        self.PROMPT = n_classes                       # special text token
        self.vocab_size = n_classes + 1
        g = torch.Generator().manual_seed(seed)
        # fixed per-class image prototypes
        self.proto = torch.randn(n_classes, n_channels, image_size, image_size, generator=g)

    def sample(self, batch: int, device=None):
        labels = torch.randint(0, self.n_classes, (batch,), device=device)
        imgs = self.proto.to(labels.device)[labels] + self.noise * torch.randn(
            batch, self.n_channels, self.image_size, self.image_size, device=labels.device
        )
        prompt = torch.full((batch, 1), self.PROMPT, dtype=torch.long, device=labels.device)
        text = torch.cat([prompt, labels[:, None]], dim=1)   # [PROMPT, label] (B,2)
        return text, imgs, labels
