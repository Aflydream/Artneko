"""Byte-level multilingual language-model task.

Byte-level (UTF-8, vocab=256) is the right substrate for "read every language":
Chinese, English, Japanese, Arabic, Russian... all become byte streams with a
single fixed 256-symbol vocabulary and no tokenizer. Point ``--corpus`` at a text
file or a directory of ``.txt`` files (your curated internet content) and it trains
on all of it; with no path it uses a small built-in multilingual seed so training
can start immediately.

``build_text_tasks`` splits the corpus into a train view and a held-out val view
(disjoint byte ranges) so reported perplexity/accuracy measures generalisation, not
memorisation. Each view exposes the same ``sample(batch, device)`` / ``vocab_size`` /
``seq_len`` interface as the synthetic tasks, so ``train.py`` drives it directly.
"""

from __future__ import annotations

import os
import glob

import torch

# Small but genuine multilingual seed (zh / en / ja / es / fr / de / ru / ko / ar).
MULTILINGUAL_SEED = (
    "人工智能正在改变世界。语言模型可以阅读中文、英文和日文。\n"
    "Artificial intelligence is changing the world; models read many languages.\n"
    "人工知能は世界を変えています。モデルは多くの言語を読みます。\n"
    "La inteligencia artificial esta cambiando el mundo y lee muchos idiomas.\n"
    "L'intelligence artificielle transforme le monde et lit de nombreuses langues.\n"
    "Kuenstliche Intelligenz veraendert die Welt und liest viele Sprachen.\n"
    "Искусственный интеллект меняет мир и читает много языков.\n"
    "인공지능은 세상을 바꾸고 여러 언어를 읽습니다.\n"
    "الذكاء الاصطناعي يغير العالم ويقرأ العديد من اللغات.\n"
) * 64  # repeat so the tiny seed is trainable; replace with real corpora via --corpus


def read_corpus(path: str) -> str:
    """Read a .txt file or a directory of .txt files (recursive) as one string."""
    if os.path.isdir(path):
        parts = []
        for f in sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True)):
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                parts.append(fh.read())
        text = "\n".join(parts)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    if not text:
        raise ValueError(f"no text found at {path}")
    return text


class ByteLMTask:
    vocab_size = 256
    is_lm = True                     # marks this as a language-model task (report perplexity)

    def __init__(self, text: str | None = None, seq_len: int = 128, *, data: torch.Tensor | None = None):
        if data is None:
            if text is None:
                text = MULTILINGUAL_SEED
            data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
        if data.numel() < seq_len + 1:
            raise ValueError(
                f"corpus has {data.numel()} bytes but seq_len={seq_len} needs at least "
                f"{seq_len + 1}; provide more text or lower --seq-len"
            )
        self.data = data
        self.seq_len = seq_len

    @classmethod
    def from_path(cls, path: str, seq_len: int = 128) -> "ByteLMTask":
        """Load a .txt file or a directory of .txt files as the corpus (no val split)."""
        return cls(text=read_corpus(path), seq_len=seq_len)

    def sample(self, batch: int, device=None):
        n = self.data.numel()
        L = self.seq_len + 1
        # +1 so the LAST full window (start = n - L) is reachable: randint's hi is exclusive,
        # so the old `n - L` bound left the final bytes of the corpus permanently unsampled.
        hi = max(1, n - L + 1)
        ix = torch.randint(0, hi, (batch,))
        # advanced indexing instead of a per-sample python slice + stack
        chunks = self.data[ix[:, None] + torch.arange(L)]        # (B, L)
        inp = chunks[:, :-1].contiguous()
        tgt = chunks[:, 1:].contiguous()
        if device is not None:
            inp, tgt = inp.to(device), tgt.to(device)
        return inp, tgt

    def answer_index(self, seq_len=None):
        return None


def build_text_tasks(corpus: str = "", seq_len: int = 128, val_fraction: float = 0.1):
    """Return (train_task, val_task) over disjoint byte ranges of the corpus.

    The last ``val_fraction`` of the byte stream is held out for validation. If the
    corpus is too small to carve out a usable val range, val_task is None and the
    whole corpus is used for training.
    """
    text = read_corpus(corpus) if corpus else MULTILINGUAL_SEED
    data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    n = data.numel()
    min_view = seq_len + 1
    n_val = int(n * val_fraction)
    if val_fraction > 0 and n - n_val >= min_view and n_val >= min_view:
        train_task = ByteLMTask(data=data[: n - n_val], seq_len=seq_len)
        val_task = ByteLMTask(data=data[n - n_val:], seq_len=seq_len)
        return train_task, val_task
    return ByteLMTask(data=data, seq_len=seq_len), None
