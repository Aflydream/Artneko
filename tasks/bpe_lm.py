"""BPE-token language-model task: same interface as ByteLMTask, but over BPE token ids.

The byte-level task feeds raw UTF-8 bytes (vocab 256). This one feeds BPE token ids from a
trained newneko.tokenizer.BPETokenizer, so a fixed context holds 3-5x more actual text and
the model stops wasting capacity on UTF-8 byte assembly. Everything downstream is unchanged:
the task exposes the same sample()/vocab_size/seq_len/is_lm contract, so train.py and
train_writer.py drive it exactly like the byte task -- only vocab_size differs (= tok.vocab_size).

The corpus is encoded to a flat id stream ONCE, then split into disjoint train/val ranges
(so reported perplexity measures generalisation, not memorisation), mirroring build_text_tasks.
"""

from __future__ import annotations

import torch

from .text_lm import read_corpus
from newneko.tokenizer import BPETokenizer


class BPELMTask:
    is_lm = True

    def __init__(self, ids: torch.Tensor, seq_len: int, vocab_size: int):
        if ids.numel() < seq_len + 1:
            raise ValueError(
                f"token stream has {ids.numel()} ids but seq_len={seq_len} needs "
                f">= {seq_len + 1}; add more text or lower --seq-len"
            )
        self.data = ids
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def sample(self, batch: int, device=None):
        n = self.data.numel()
        L = self.seq_len + 1
        # +1 so the last full window is reachable (randint's hi is exclusive); advanced
        # indexing instead of a per-sample python slice + stack. Mirrors ByteLMTask.sample.
        hi = max(1, n - L + 1)
        ix = torch.randint(0, hi, (batch,))
        chunks = self.data[ix[:, None] + torch.arange(L)]        # (B, L) token ids
        inp = chunks[:, :-1].contiguous()
        tgt = chunks[:, 1:].contiguous()
        if device is not None:
            inp, tgt = inp.to(device), tgt.to(device)
        return inp, tgt

    def answer_index(self, seq_len=None):
        return None


def build_bpe_tasks(corpus: str, tok: BPETokenizer, seq_len: int = 512,
                    val_fraction: float = 0.1):
    """Return (train_task, val_task) of BPE token ids over disjoint ranges of the corpus.

    Mirrors tasks.text_lm.build_text_tasks but tokenises with a trained BPE. If the corpus is
    too small to hold out a usable val range, val_task is None.
    """
    text = read_corpus(corpus) if corpus else ""
    if not text:
        raise ValueError("empty corpus for BPE tasks")
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    V = tok.vocab_size
    n = ids.numel()
    min_view = seq_len + 1
    n_val = int(n * val_fraction)
    if val_fraction > 0 and n - n_val >= min_view and n_val >= min_view:
        return (BPELMTask(ids[: n - n_val], seq_len, V),
                BPELMTask(ids[n - n_val:], seq_len, V))
    return BPELMTask(ids, seq_len, V), None
