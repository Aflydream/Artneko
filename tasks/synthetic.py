"""Synthetic tasks for Phase-1 mechanism validation.

These are cheap, controllable probes of the exact capability Newneko is supposed
to have and a window-limited model is not: retrieving information from beyond the
local attention window. The distance from a fact to its query is a knob, so we can
show Newneko (episodic memory) stays accurate while a windowed baseline collapses
once the distance exceeds its window.

Each task returns ``(inputs, targets)`` where ``targets`` is -100 everywhere except
the answer position(s). This plugs straight into ``model.compute_loss(inputs, targets)``
and the accuracy helper below.
"""

from __future__ import annotations

import torch


class AssociativeRecall:
    """[k1 v1 k2 v2 ... kN vN QUERY qk] -> predict the value paired with qk."""

    def __init__(self, n_pairs: int = 16, n_symbols: int = 32):
        assert n_pairs <= n_symbols, "need at least n_pairs distinct symbols"
        self.n_pairs = n_pairs
        self.n_symbols = n_symbols
        self.QUERY = n_symbols                 # special token
        self.vocab_size = n_symbols + 1
        self.seq_len = 2 * n_pairs + 2

    def sample(self, batch: int, device=None):
        B, P = batch, self.n_pairs
        perm = torch.argsort(torch.rand(B, self.n_symbols, device=device), dim=1)
        keys = perm[:, :P]                                       # (B,P) distinct keys
        values = torch.randint(0, self.n_symbols, (B, P), device=device)

        L = self.seq_len
        seq = torch.zeros(B, L, dtype=torch.long, device=device)
        seq[:, 0:2 * P:2] = keys
        seq[:, 1:2 * P:2] = values
        qidx = torch.randint(0, P, (B,), device=device)
        ar = torch.arange(B, device=device)
        seq[:, 2 * P] = self.QUERY
        seq[:, 2 * P + 1] = keys[ar, qidx]                      # query key
        qval = values[ar, qidx]

        targets = torch.full((B, L), -100, device=device)
        targets[:, -1] = qval                                   # answer at final position
        return seq, targets

    def answer_index(self, seq_len: int | None = None) -> int:
        return (seq_len or self.seq_len) - 1


class NeedleInHaystack:
    """A single (key,value) needle buried in random filler; query the key at the end.

    The needle is placed in the first ``needle_zone`` fraction of the sequence, so the
    query->needle distance is typically >> a small local window.
    """

    def __init__(self, seq_len: int = 256, n_symbols: int = 32, needle_zone: float = 0.5):
        self.seq_len = seq_len
        self.n_symbols = n_symbols
        self.needle_zone = needle_zone
        self.KEYMARK = n_symbols
        self.QUERY = n_symbols + 1
        self.vocab_size = n_symbols + 2

    def sample(self, batch: int, device=None):
        B, L = batch, self.seq_len
        seq = torch.randint(0, self.n_symbols, (B, L), device=device)
        key = torch.randint(0, self.n_symbols, (B,), device=device)
        val = torch.randint(0, self.n_symbols, (B,), device=device)
        ar = torch.arange(B, device=device)

        hi = max(2, min(int(L * self.needle_zone), L - 3))     # keep needle clear of the
        pos = torch.randint(1, hi, (B,), device=device)         # QUERY/key tail at L-2, L-1
        seq[ar, pos - 1] = self.KEYMARK
        seq[ar, pos] = key
        seq[ar, (pos + 1).clamp(max=L - 3)] = val

        seq[:, -2] = self.QUERY
        seq[:, -1] = key
        targets = torch.full((B, L), -100, device=device)
        targets[:, -1] = val
        return seq, targets

    def answer_index(self, seq_len: int | None = None) -> int:
        return (seq_len or self.seq_len) - 1


class Copy:
    """[content (L)] SEP [content (L)] -> predict the copied 2nd half (dense supervision).

    Copy distance ~L, so solving it requires reaching beyond a small local window,
    and every one of the L second-half positions is supervised (fast to learn).
    """

    def __init__(self, length: int = 32, n_symbols: int = 32):
        self.length = length
        self.n_symbols = n_symbols
        self.SEP = n_symbols
        self.vocab_size = n_symbols + 1
        self.seq_len = 2 * length + 1

    def sample(self, batch: int, device=None):
        B, L = batch, self.length
        content = torch.randint(0, self.n_symbols, (B, L), device=device)
        sep = torch.full((B, 1), self.SEP, dtype=torch.long, device=device)
        seq = torch.cat([content, sep, content], dim=1)         # (B, 2L+1)
        targets = torch.full((B, 2 * L + 1), -100, device=device)
        targets[:, L:2 * L] = content     # logits[L+i] predicts content[i]
        return seq, targets

    def answer_index(self, seq_len=None):
        return None


TASKS = {
    "associative_recall": AssociativeRecall,
    "needle": NeedleInHaystack,
    "copy": Copy,
}


def get_task(name: str, **kwargs):
    if name not in TASKS:
        raise KeyError(f"unknown task '{name}', options: {list(TASKS)}")
    return TASKS[name](**kwargs)


@torch.no_grad()
def answer_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Accuracy over the supervised (target != -100) positions."""
    mask = targets != -100
    if mask.sum() == 0:
        return 0.0
    pred = logits.argmax(dim=-1)
    correct = (pred[mask] == targets[mask]).float().mean()
    return float(correct)
