"""BPE tokenizer gates: reversibility, compression, persistence, special tokens.

Checks:
  1. reversibility: decode(encode(x)) == x for ASCII, CJK, mixed, emoji, whitespace, empty
     -- the base 256 byte tokens guarantee any input round-trips exactly.
  2. compression: on real text a trained vocab yields materially fewer tokens than raw bytes
     (the whole point -- more content per context window).
  3. determinism: encode is stable across calls; merges apply in learned order.
  4. persistence: save -> load reproduces encode/decode exactly.
  5. special tokens: get ids above the byte/merge range and decode to nothing.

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


if __name__ == "__main__":
    test_reversibility_untrained()
    test_reversibility_trained()
    test_compression()
    test_determinism()
    test_persistence()
    test_special_tokens()
    print("\nBPE tokenizer: reversibility + compression + determinism + persistence + specials all hold. PASS")
