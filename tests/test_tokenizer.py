"""BPE tokenizer gates: reversibility, compression, persistence, special tokens.

Checks:
  1. reversibility: decode(encode(x)) == x for ASCII, CJK, mixed, emoji, whitespace, empty
     -- the base 256 byte tokens guarantee any input round-trips exactly.
  2. compression: on real text a trained vocab yields materially fewer tokens than raw bytes
     (the whole point -- more content per context window).
  3. determinism: encode is stable across calls; merges apply in learned order.
  4. persistence: save -> load reproduces encode/decode exactly.
  5. special tokens: get ids above the byte/merge range and decode to nothing.
  6. id allocation (regression): add_special() BEFORE train() must not collide with merge
     ids, and vocab_size must stay == max_id + 1 so it is a valid nn.Embedding size.
  7. encode scaling (regression): per-char encode cost must stay ~flat as the vocab grows
     (the merge-id -> pair lookup must not rescan the whole merge table).

Usage:  .venv\\Scripts\\python.exe tests\\test_tokenizer.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from newneko.tokenizer import BPETokenizer

TRAIN = (
    "你好，世界！今天天气很好，我们一起去公园散步吧。\n"
    "Hello world, the weather is lovely today; let's take a walk in the park.\n"
    "人工智能正在改变世界，语言模型可以阅读中文和英文。\n"
    "Artificial intelligence is changing the world and reads many languages.\n"
) * 50


def test_reversibility_untrained():
    tok = BPETokenizer()                                  # no merges -> pure byte level
    for s in ["hello", "你好世界", "café ☕ 🐱", "  mixed\ttabs\n", "", "a", "数学123abc"]:
        assert tok.decode(tok.encode(s)) == s, f"byte-level roundtrip failed: {s!r}"
    print("[bpe] reversibility (untrained/byte-level): all inputs round-trip  OK")


def test_reversibility_trained():
    tok = BPETokenizer().train(TRAIN, vocab_size=600)
    for s in ["你好，世界！", "Hello world!", "café ☕ 🐱 emoji", "  spaces\n\ttabs  ",
              "", "z", "混合 mixed 中英文 123 test", TRAIN[:200]]:
        assert tok.decode(tok.encode(s)) == s, f"trained roundtrip failed: {s!r}"
    print("[bpe] reversibility (trained vocab=600): all inputs round-trip exactly  OK")


def test_compression():
    tok = BPETokenizer().train(TRAIN, vocab_size=800)
    sample = ("你好，世界！今天天气很好。Hello world, lovely weather today. "
              "人工智能正在改变世界。")
    n_bytes = len(sample.encode("utf-8"))
    n_tokens = len(tok.encode(sample))
    ratio = n_bytes / n_tokens
    assert ratio > 1.5, f"expected >1.5x fewer tokens than bytes, got {ratio:.2f}x"
    assert tok.vocab_size <= 800
    print(f"[bpe] compression: {n_bytes} bytes -> {n_tokens} tokens = {ratio:.2f}x denser, "
          f"vocab={tok.vocab_size}  OK")


def test_determinism():
    tok = BPETokenizer().train(TRAIN, vocab_size=500)
    s = "人工智能 changes the world 世界"
    assert tok.encode(s) == tok.encode(s), "encode not deterministic"
    print("[bpe] determinism: repeated encode identical  OK")


def test_persistence():
    tok = BPETokenizer().train(TRAIN, vocab_size=600)
    s = "你好 Hello 世界 world 🐱"
    ids_before = tok.encode(s)
    path = os.path.join(tempfile.gettempdir(), "_nk_bpe_test.json")
    tok.save(path)
    tok2 = BPETokenizer.load(path)
    os.remove(path)
    assert tok2.encode(s) == ids_before, "encode changed after save/load"
    assert tok2.decode(ids_before) == s, "decode changed after save/load"
    assert tok2.vocab_size == tok.vocab_size
    print(f"[bpe] persistence: save->load reproduces encode/decode (vocab={tok2.vocab_size})  OK")


def test_special_tokens():
    tok = BPETokenizer().train(TRAIN, vocab_size=400)
    uid = tok.add_special("<|user|>")
    aid = tok.add_special("<|assistant|>")
    assert uid >= 256 + len(tok.merges) and aid == uid + 1, "special ids overlap byte/merge range"
    # special ids carry no bytes: decoding a stream with them drops them but keeps the text
    ids = tok.encode("你好") + [uid] + tok.encode("hi")
    assert tok.decode(ids) == "你好hi", f"special-token decode wrong: {tok.decode(ids)!r}"
    print(f"[bpe] special tokens: <|user|>={uid} <|assistant|>={aid}, decode drops them  OK")


def test_special_before_train():
    """REGRESSION: add_special() BEFORE train() must not collide with merge ids.

    Merge ids used to be handed out as ``256 + m`` while specials used
    ``256 + len(merges) + len(special)``, so a special registered first got id 256
    and was then silently overwritten by the very first merge: the special decoded
    to nothing, the merge's bytes were lost, and vocab_size over-counted by one
    (an off-by-one nn.Embedding vs. the real max id). Both now draw from _next_id().
    """
    tok = BPETokenizer()
    uid = tok.add_special("<|user|>")
    aid = tok.add_special("<|assistant|>")
    tok.train(TRAIN, vocab_size=400)

    ids = list(tok.vocab) + list(tok.special.values())
    assert len(ids) == len(set(ids)), "special and merge ids collide"
    assert min(tok.merges.values()) > aid, (
        f"merge ids {min(tok.merges.values())} must sit above pre-registered specials {aid}")
    # vocab_size must be a valid nn.Embedding size: contiguous 0..max_id
    assert tok.vocab_size == len(set(ids)) == max(ids) + 1, (
        f"vocab_size {tok.vocab_size} != distinct {len(set(ids))} != max_id+1 {max(ids) + 1}")
    assert tok.vocab_size <= 400, f"vocab_size {tok.vocab_size} overshot the requested 400"
    s = "你好 Hello 世界"
    assert tok.decode(tok.encode(s)) == s, "round-trip broken with pre-registered specials"
    assert tok.decode(tok.encode("你好") + [uid] + tok.encode("hi")) == "你好hi"

    # the legacy order (train first) must be byte-for-byte unchanged
    t2 = BPETokenizer().train(TRAIN, vocab_size=400)
    n = len(t2.merges)
    assert t2.add_special("<|user|>") == 256 + n, "train-then-add_special numbering changed"
    print(f"[bpe] specials before train(): no collision, vocab_size={tok.vocab_size} "
          f"== max_id+1, legacy order unchanged  OK")


def test_encode_scales_with_vocab():
    """REGRESSION: encode must not scan the whole merge table per applied merge.

    ``_encode_chunk`` resolved a merge id back to its pair with
    ``next(p for p in self.merges if self.merges[p] == candidate)`` -- O(len(merges))
    per merge, making encode superlinear in vocab size (measured 13.6x slower at
    3.7k merges, worse above). A reverse index makes it O(1). Guard on the *ratio*
    of per-char cost between a small and a large vocab, so it is machine-independent.
    """
    import random
    import time

    # TRAIN is deliberately repetitive (good for round-trip tests, useless here: BPE
    # saturates at a few dozen merges). Build a deterministic high-entropy corpus so
    # the two vocabs really are an order of magnitude apart.
    rng = random.Random(0)
    syl = [a + b for a in "bcdfghjklmnpqrstvwz" for b in "aeiou"]
    words = ["".join(rng.choice(syl) for _ in range(rng.randint(1, 4))) for _ in range(3000)]
    big = " ".join(rng.choice(words) for _ in range(60_000))

    small = BPETokenizer().train(big, vocab_size=400)
    large = BPETokenizer().train(big, vocab_size=2000)
    assert len(large.merges) > 3 * len(small.merges), (
        f"vocabs too close to compare scaling: {len(small.merges)} vs {len(large.merges)}")
    sample = big[:20_000]

    def _timed(tok, text):
        t0 = time.perf_counter()
        tok.encode(text)
        return time.perf_counter() - t0

    def per_char(tok):
        tok.encode(sample[:200])                       # warm the reverse index
        return min(_timed(tok, sample) for _ in range(3)) / len(sample)

    ratio = per_char(large) / max(per_char(small), 1e-12)
    assert ratio < 4.0, (
        f"encode cost grew {ratio:.1f}x when merges grew "
        f"{len(large.merges) / len(small.merges):.1f}x -- reverse index likely regressed")
    assert large.decode(large.encode(sample)) == sample, "round-trip broken at large vocab"
    print(f"[bpe] encode scaling: {len(large.merges) / len(small.merges):.1f}x merges "
          f"({len(small.merges)} -> {len(large.merges)}) -> {ratio:.2f}x per-char cost "
          f"(bound 4.0)  OK")


if __name__ == "__main__":
    test_reversibility_untrained()
    test_reversibility_trained()
    test_compression()
    test_determinism()
    test_persistence()
    test_special_tokens()
    test_special_before_train()
    test_encode_scales_with_vocab()
    print("\nBPE tokenizer: reversibility + compression + determinism + persistence + specials "
          "+ id-allocation + encode scaling all hold. PASS")
