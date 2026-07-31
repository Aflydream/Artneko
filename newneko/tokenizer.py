"""Byte-level BPE tokenizer for Newneko -- fewer, denser tokens than raw bytes.

The byte-level LM (vocab=256) is tokenizer-free but each CJK char is 3 tokens and English words 4-8,
so a 512-token context holds only ~100-170 chars. GPT-2-style BPE merges frequent byte sequences
into single tokens (3-5x fewer tokens/byte = 3-5x more content per window, better sample efficiency).
Minimal & dependency-free: train (regex pre-tokenization + frequency-weighted pair merges),
encode/decode (exactly reversible -- base 256 byte tokens always present), save/load (JSON, no pickle).
Opt-in via the existing ``vocab_size`` plumbing; byte-level stays the default.
"""

from __future__ import annotations

import json
import re
from collections import Counter

# GPT-2's pre-tokenization regex: keeps contractions, splits letters / digits / punctuation /
# whitespace runs. Applied to the *text*; each piece is then encoded to UTF-8 bytes and BPE'd.
# CJK has no spaces, so those pieces are long byte runs that BPE will chunk by frequency.
_PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+""",
    re.UNICODE,
)


def _get_pairs(word: tuple[int, ...]) -> Counter:
    """Count adjacent symbol pairs inside one symbol-sequence."""
    pairs = Counter()
    for a, b in zip(word[:-1], word[1:]):
        pairs[(a, b)] += 1
    return pairs


class BPETokenizer:
    def __init__(self):
        # token id space: 0..255 are the raw bytes; merged tokens get ids >= 256.
        self.merges: dict[tuple[int, int], int] = {}     # (id, id) -> new id, in learned order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    # ---------------------------------------------------------------- training -------------
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        """Learn merges until the vocabulary reaches ``vocab_size`` (>=256)."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte tokens are always present)")
        # pre-tokenize -> unique words (as byte-id tuples) with frequencies
        freqs: Counter = Counter()
        for piece in _PAT.findall(text):
            b = piece.encode("utf-8")
            if b:
                freqs[tuple(b)] += 1
        words = {w: f for w, f in freqs.items()}
        n_merges = vocab_size - 256
        for m in range(n_merges):
            # count all adjacent pairs across the corpus (weighted by word frequency)
            pair_counts: Counter = Counter()
            for word, f in words.items():
                for p, c in _get_pairs(word).items():
                    pair_counts[p] += c * f
            if not pair_counts:
                break
            best, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break                                   # nothing worth merging left
            new_id = 256 + m
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            # apply the merge to every word
            words = {self._merge_word(w, best, new_id): f for w, f in words.items()}
            if verbose and (m + 1) % 200 == 0:
                print(f"  merge {m + 1}/{n_merges}: {best} -> {new_id} (count {best_count})")
        return self

    @staticmethod
    def _merge_word(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
        out, i, n = [], 0, len(word)
        while i < n:
            if i < n - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    def add_special(self, name: str) -> int:
        """Register a special token (e.g. '<|user|>'); returns its id (above all byte/merge ids)."""
        if name not in self.special:
            self.special[name] = 256 + len(self.merges) + len(self.special)
        return self.special[name]

    # ---------------------------------------------------------------- encode / decode ------
    def _encode_chunk(self, b: bytes) -> list[int]:
        ids = list(b)
        if len(ids) < 2:
            return ids
        # repeatedly apply the learned merge with the lowest new-id (earliest learned) present
        while True:
            pairs = set(zip(ids[:-1], ids[1:]))
            candidate = min((self.merges[p] for p in pairs if p in self.merges), default=None)
            if candidate is None:
                break
            # find the pair that produced `candidate` and merge all its occurrences
            pair = next(p for p in self.merges if self.merges[p] == candidate)
            ids = list(self._merge_word(tuple(ids), pair, candidate))
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in _PAT.findall(text):
            out.extend(self._encode_chunk(piece.encode("utf-8")))
        return out

    def decode(self, ids: list[int]) -> str:
        inv_special = {v: k for k, v in self.special.items()}
        buf = bytearray()
        for i in ids:
            if i in inv_special:
                continue                                # special tokens carry no bytes
            buf += self.vocab.get(i, b"")
        return buf.decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- persistence ----------
    def save(self, path: str) -> None:
        data = {
            "merges": [[list(p), nid] for p, nid in self.merges.items()],
            "special": self.special,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        tok = cls()
        for (a, b), nid in ((tuple(p), nid) for p, nid in data["merges"]):
            tok.merges[(a, b)] = nid
            tok.vocab[nid] = tok.vocab[a] + tok.vocab[b]
        tok.special = {k: int(v) for k, v in data.get("special", {}).items()}
        return tok
