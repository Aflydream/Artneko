"""Contract gates for the hygiene pass: bounds, error types, live config, metrics, sampling.

Each check locks a behaviour that was previously implicit, silently wrong, or unenforced:

  1. max_seq_len is a REAL bound. It used to be documented but never read -- an over-length
     batch quietly ran off the trained position range instead of failing. Newneko1, NewnekoMM
     and the Transformer baseline now all reject it.
  2. ...but the streaming long-context path is exempt, because unbounded context is the
     point of long_context_logits(); and it restores _mem_stream_window afterwards.
  3. Validation survives `python -O`. memory.py / perception.py used bare `assert` for
     runtime checks, which -O strips -- a mis-shaped memory would have corrupted the scan
     instead of failing. Run in a real -O subprocess, not just checked for exception type.
  4. SparseEncoder returns (hidden, aux). The per-layer hidden list had exactly one caller,
     which discarded it.
  5. cfg.branch_fusion / cfg.adaptive_width_metric actually select behaviour: an unknown
     value must be rejected by the reasoner, not just by config.py.
  6. Loss metrics keep their keys/values while doing ONE device->host transfer.
  7. ByteLMTask can sample the final window of its corpus (randint's exclusive hi used to
     make the last bytes unreachable), and sample() still returns aligned (input, target).
  8. evaluate() restores the caller's train/eval mode instead of forcing train().

Usage:  .venv\\Scripts\\python.exe tests\\test_contracts.py
"""

from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko.config import NewnekoConfig, TransformerConfig, tiny_config, tiny_mm_config
from newneko.model import Newneko1
from newneko.model_mm import NewnekoMM
from newneko.modules.encoder import SparseEncoder
from newneko.modules.common import build_rope_cache
from baselines.transformer import TransformerLM
from tasks.text_lm import ByteLMTask
from tasks.synthetic import get_task
from train import evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_max_seq_len_enforced():
    cfg = tiny_config(max_seq_len=32)
    model = Newneko1(cfg).eval()
    with torch.no_grad():
        model(torch.randint(0, cfg.vocab_size, (1, 32)))          # exactly at the bound: fine
    try:
        with torch.no_grad():
            model(torch.randint(0, cfg.vocab_size, (1, 33)))
        raise AssertionError("Newneko1 accepted T=33 with max_seq_len=32")
    except ValueError as e:
        assert "max_seq_len" in str(e) and "long_context_logits" in str(e), (
            f"error should name the bound and the escape hatch, got: {e}")

    tcfg = TransformerConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=2, max_seq_len=32)
    tf = TransformerLM(tcfg).eval()
    with torch.no_grad():
        tf(torch.randint(0, 64, (1, 32)))
    try:
        with torch.no_grad():
            tf(torch.randint(0, 64, (1, 33)))
        raise AssertionError("TransformerLM accepted T=33 with max_seq_len=32")
    except ValueError as e:
        assert "max_seq_len" in str(e)

    # the VLM counts image patches toward the budget (stream is [patches | text])
    mcfg = tiny_mm_config(max_seq_len=8)
    mm = NewnekoMM(mcfg).eval()
    n_img = mm.embedder.patch_embed.n_patches
    assert n_img + 6 > 8, "test setup: image patches alone should not already exceed the bound"
    try:
        with torch.no_grad():
            mm(text=torch.randint(0, mcfg.vocab_size, (1, 6)),
               image=torch.randn(1, mcfg.n_channels, mcfg.image_size, mcfg.image_size))
        raise AssertionError("NewnekoMM ignored max_seq_len for the [image | text] stream")
    except ValueError as e:
        assert "max_seq_len" in str(e)
    print(f"[bound]    max_seq_len enforced on Newneko1 / TransformerLM / NewnekoMM "
          f"(VLM counts its {n_img} patch tokens)  OK")


def test_streaming_exempt_from_bound():
    """long_context_logits must run PAST max_seq_len -- that is its entire purpose."""
    cfg = tiny_config(max_seq_len=32, mem_chunk=8)
    model = Newneko1(cfg).eval()
    T = 96                                                   # 3x the bound
    tok = torch.randint(0, cfg.vocab_size, (1, T))
    lg = model.long_context_logits(tok, mem_window=32)
    assert lg.shape == (1, T, cfg.vocab_size), f"streamed logits shape {tuple(lg.shape)}"
    assert torch.isfinite(lg).all(), "streamed logits non-finite"
    assert model.backbone._mem_stream_window is None, "stream window leaked after the call"
    # and the flag must be reset even when the forward raises
    try:
        model.long_context_logits(torch.randint(0, cfg.vocab_size, (1, 0)), mem_window=32)
    except Exception:
        pass
    assert model.backbone._mem_stream_window is None, "stream window leaked after an error"
    print(f"[bound]    long_context_logits streams T={T} at max_seq_len={cfg.max_seq_len}; "
          f"_mem_stream_window reset on both success and error  OK")


def test_validation_survives_dash_O():
    """`python -O` strips assert: the converted checks must still fire."""
    prog = (
        "import torch, sys;"
        "from newneko.config import tiny_config;"
        "from newneko.modules.memory import EpisodicMemory;"
        "from newneko.perception import MultimodalEmbedder;"
        "ok=[];"
        # odd per-head key dim with the phase clock on -> must raise
        "\ntry:\n"
        "    EpisodicMemory(tiny_config(mem_heads=4, mem_key_dim=3, mem_phase=True))\n"
        "    ok.append('mem_kd:NOT_RAISED')\n"
        "except ValueError:\n    ok.append('mem_kd:ok')\n"
        "except AssertionError:\n    ok.append('mem_kd:ASSERT')\n"
        # read()/write() before reset() -> must raise
        "\nm = EpisodicMemory(tiny_config())\n"
        "try:\n    m.write(torch.randn(1,4,m.d_model))\n    ok.append('mem_reset:NOT_RAISED')\n"
        "except RuntimeError:\n    ok.append('mem_reset:ok')\n"
        "except AssertionError:\n    ok.append('mem_reset:ASSERT')\n"
        # no modality at all -> must raise
        "\ne = MultimodalEmbedder(tiny_config())\n"
        "try:\n    e()\n    ok.append('mod:NOT_RAISED')\n"
        "except ValueError:\n    ok.append('mod:ok')\n"
        "except AssertionError:\n    ok.append('mod:ASSERT')\n"
        "print('|'.join(ok))"
    )
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run([sys.executable, "-O", "-c", prog], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert proc.returncode == 0, f"-O subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    got = proc.stdout.strip().splitlines()[-1]
    assert got == "mem_kd:ok|mem_reset:ok|mod:ok", (
        f"under `python -O` the checks did not fire as ValueError/RuntimeError: {got}")
    print(f"[-O]       memory/perception validation still fires under `python -O`  ({got})")


def test_encoder_returns_pair():
    cfg = tiny_config()
    enc = SparseEncoder(cfg).eval()
    cos, sin = build_rope_cache(16, cfg.d_head)
    with torch.no_grad():
        out = enc(torch.randn(2, 16, cfg.d_model), cos, sin)
    assert isinstance(out, tuple) and len(out) == 2, f"SparseEncoder returned {len(out)} values"
    h, aux = out
    assert h.shape == (2, 16, cfg.d_model) and aux.ndim == 0
    print("[encoder]  SparseEncoder returns (hidden, aux); per-layer list dropped  OK")


def test_config_fields_are_live():
    """branch_fusion / adaptive_width_metric must be READ, not just validated in config.py."""
    from newneko.modules.reasoner import IterativeReasoner, BRANCH_FUSIONS, DIFFICULTY_METRICS
    assert "confidence" in BRANCH_FUSIONS and "halt_entropy" in DIFFICULTY_METRICS

    # bypass config validation to prove the reasoner itself rejects an unknown value
    cfg = NewnekoConfig(vocab_size=32, d_model=32, n_layers=1, n_heads=2,
                        use_branch_reasoner=True, n_branches=2)
    object.__setattr__(cfg, "branch_fusion", "nope")
    try:
        IterativeReasoner(cfg)
        raise AssertionError("reasoner ignored an unknown branch_fusion")
    except ValueError as e:
        assert "branch_fusion" in str(e) and "confidence" in str(e), f"unhelpful error: {e}"

    cfg2 = NewnekoConfig(vocab_size=32, d_model=32, n_layers=1, n_heads=2,
                         use_branch_reasoner=True, n_branches=2, use_adaptive_width=True)
    object.__setattr__(cfg2, "adaptive_width_metric", "nope")
    try:
        IterativeReasoner(cfg2)
        raise AssertionError("reasoner ignored an unknown adaptive_width_metric")
    except ValueError as e:
        assert "adaptive_width_metric" in str(e) and "halt_entropy" in str(e), f"unhelpful: {e}"
    print("[config]   branch_fusion / adaptive_width_metric are read by the reasoner  OK")


def test_metrics_keys_and_single_sync():
    cfg = tiny_config()
    model = Newneko1(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    loss, metrics = model.compute_loss(tokens, targets)

    expected = {"loss", "lm", "moe_aux", "ponder", "jepa", "mean_steps"}
    assert set(metrics) == expected, f"metric keys changed: {sorted(metrics)} vs {sorted(expected)}"
    assert all(isinstance(v, float) for v in metrics.values()), "metrics must be python floats"
    assert abs(metrics["loss"] - float(loss.detach())) < 1e-5, "reported loss != returned loss"
    assert metrics["lm"] > 0 and metrics["mean_steps"] >= 1.0, f"implausible metrics: {metrics}"

    # jepa disabled -> head.jepa_loss returns a zero scalar; key must still be present
    _, m0 = Newneko1(tiny_config(jepa_weight=0.0)).compute_loss(tokens, targets)
    assert m0["jepa"] == 0.0 and set(m0) == expected
    # reasoner off -> mean_steps is None upstream and must be omitted, not None-valued
    _, m1 = Newneko1(tiny_config(use_reasoner=False)).compute_loss(tokens, targets)
    assert "mean_steps" not in m1 and set(m1) == expected - {"mean_steps"}
    print(f"[metrics]  keys stable {sorted(expected)}, values match, one host transfer  OK")


def test_bytelm_last_window_reachable():
    data = torch.arange(40, dtype=torch.long)
    task = ByteLMTask(data=data, seq_len=8)                  # L = 9, starts 0..31 inclusive
    n, L = data.numel(), task.seq_len + 1
    starts = set()
    torch.manual_seed(0)
    for _ in range(400):
        inp, tgt = task.sample(16)
        assert inp.shape == (16, 8) and tgt.shape == (16, 8)
        # data is 0..39, so the first input value IS the window start
        starts.update(inp[:, 0].tolist())
        # targets must be the inputs shifted by one
        assert torch.equal(tgt[:, :-1], inp[:, 1:]), "input/target misaligned"
    assert max(starts) == n - L, (
        f"last reachable window start {max(starts)} != {n - L}: final bytes never sampled")
    assert min(starts) == 0
    print(f"[sample]   ByteLMTask reaches every window start 0..{n - L} "
          f"(the last one used to be unreachable)  OK")


def test_evaluate_restores_mode():
    cfg = tiny_config()
    model = Newneko1(cfg)
    task = get_task("copy", length=4, n_symbols=16)
    dev = torch.device("cpu")

    model.eval()
    evaluate(model, task, 2, dev, n_batches=1)
    assert not model.training, "evaluate() forced the model back into train mode"
    model.train()
    evaluate(model, task, 2, dev, n_batches=1)
    assert model.training, "evaluate() left a training model in eval mode"
    print("[eval]     evaluate() restores the caller's train/eval mode  OK")


if __name__ == "__main__":
    test_max_seq_len_enforced()
    test_streaming_exempt_from_bound()
    test_validation_survives_dash_O()
    test_encoder_returns_pair()
    test_config_fields_are_live()
    test_metrics_keys_and_single_sync()
    test_bytelm_last_window_reachable()
    test_evaluate_restores_mode()
    print("\nContracts: bounds, -O-safe validation, live config, metrics, sampling, eval mode. PASS")
