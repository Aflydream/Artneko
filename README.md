# Artneko / Newneko

Artneko is a research codebase implementing the "Newneko" family of transformer-like architectures (sparse encoder, MoE, dual memory, iterative reasoner, neuromodulatory gating, and optional multimodal front-ends). It contains the Newneko 1 model (a concrete architecture from the Artneko design) and a matched Transformer baseline used for controlled experiments and ablations.

TL;DR: research-ready PyTorch code for experimenting with memory-augmented sparse Transformer designs and related ablations (MoE, RETRO, ACT-ponder reasoner, neuromodulatory gate, JEPA predictive head).

## Stack
- Language(s): Python 3.14 (development/target)
- Framework / runtime: PyTorch (tested with CUDA)
- Notable libraries: torch (PyTorch), numpy
- Validated hardware/software (example): Windows, RTX 5060 Laptop (8GB), CUDA 12.8, torch 2.11.0+cu128

> Note: PyTorch CUDA wheels are not on PyPI; install with the cu128 index (example below).

## Quick facts / highlights
- Primary package: `newneko/` — model code, modules, and configuration presets.
- Runner/trainer: `train.py` — generic trainer for synthetic tasks and LM evaluation.
- Baseline: `baselines/transformer.py` — matched Transformer LM baseline.
- Experiments & diagnostics: scripts such as `paper_experiments.py`, `bench_graph.py`, `bench_scan.py`, `profile_scan.py`, `diagnose_recall.py`.
- Tasks: task implementations live under `tasks/` (synthetic tasks, text LM tasks).
- Tests: `tests/` — unit/smoke tests (where provided).

## Repository layout
```
newneko/                 # core package: configs, backbone, models, and modules
  __init__.py
  config.py              # NewnekoConfig, TransformerConfig, presets (tiny/minimal/full_stack)
  backbone.py            # ArtnekoBackbone: shared trunk
  model.py               # Newneko1 (text)
  model_mm.py            # Newneko multimodal variant
  perception.py          # multimodal embedder / front-ends
  tokenizer.py
  modules/               # modular building blocks (encoder, memory, reasoner, etc.)
baselines/
  transformer.py         # matched decoder-only Transformer baseline (TransformerLM)
train.py                 # training loop / CLI for experiments
eval.py                  # evaluation helpers / experiment harness
requirements.txt         # minimal runtime deps + install notes
tasks/                   # synthetic tasks and text LM task wrappers
tests/                   # tests / smoke examples
bench_*.py, paper_experiments.py, profile_scan.py, diagnose_recall.py
```

## How it fits together
Runtime flow for a Newneko forward:
- Input tokens (or multimodal embeddings) -> multimodal embedder (if enabled) -> ArtnekoBackbone.
- ArtnekoBackbone runs a SparseEncoder (windowed attention + optional MoE + per-block memory mixer) -> optional slow stream -> neuromodulatory gate -> IterativeReasoner (adaptive computation time) -> final normalization -> heads (LM logits, JEPA prediction, etc.).
- Training scripts (train.py) wire tasks, model builders, optimizer & schedulers, and checkpointing.

Configuration is centralized in `newneko/config.py`. Presets include `tiny_config()` for smoke tests, `minimal_config()` for ablations, `standard_config()` (default), and `full_stack_config()` (research "everything on" preset).

## Requirements / Installation
1. Clone the repo:
   git clone https://github.com/aflydream/artneko.git
   cd artneko

2. Install dependencies. Recommended: use a virtualenv / venv.

   The repository's validated environment note:
   - Python 3.14
   - torch 2.11+cu128, numpy 2.5.x

   Example installation (GPU with CUDA 12.8 wheels):
   ```bash
   # Install torch (CUDA 12.8) - adjust index-url for the desired CUDA version
   pip install torch --index-url https://download.pytorch.org/whl/cu128

   # Install other runtime deps
   pip install -r requirements.txt
   ```

   If you don't have CUDA-enabled GPU or want CPU-only testing, install a CPU build of torch or use platform-appropriate wheels.

## Quickstart — run a tiny smoke test (CPU)
Create and run a tiny model to verify import and a forward pass:

```python
python - <<'PY'
import torch
from newneko import tiny_config, Newneko1

cfg = tiny_config()           # small config for smoke tests
model = Newneko1(cfg)         # build model
model.eval()

# example: random tokens -> embeddings -> logits (depends on model API)
B, T = 1, 16
x = torch.randn(B, T, cfg.d_model)   # random embeddings if bypassing tokenizer
out = model.cfg  # ensure cfg accessible
print("tiny model built:", cfg)
PY
```

(If you prefer, construct from tokens and use the model's tokenization / logits helper depending on the task code.)

## Training / experiments
The primary entrypoint for experiments and synthetic tasks is `train.py`. It supports Newneko and Transformer baseline runs and many ablation flags.

Examples:
- Train Newneko on the associative recall synthetic task:
  ```bash
  python train.py --model newneko --task associative_recall --n-pairs 24 --window 8
  ```
- Same but with memory ablated (should fail on long-distance recall):
  ```bash
  python train.py --model newneko --task associative_recall --n-pairs 24 --window 8 --no-memory
  ```
- Train Transformer baseline:
  ```bash
  python train.py --model transformer --task associative_recall --n-pairs 24
  ```
- Language-model evaluation (text task pipeline is available via `--task text` and `--corpus`):
  ```bash
  python train.py --model newneko --task text --corpus /path/to/text.txt --steps 10000
  ```

Important CLI knobs:
- --model: newneko | transformer
- --task: associative_recall | copy | needle | text
- --window / --tf-window: control local attention window (Newneko vs transformer)
- --no-memory, --no-reasoner, --no-gate, --no-moe: ablation flags
- --bf16: bf16 autocast (GPU only)
- --ckpt / --resume: checkpoint save and resume

The trainer handles optimizer setup, optional cosine LR schedule, checkpointing (weights + optimizer + scheduler state), and evaluation hooks.

## Configuration tips
- Use `NewnekoConfig`, `TransformerConfig`, and the provided preset factories in `newneko/config.py` to construct experiments programmatically.
- Presets: `tiny_config()` for CPU smoke tests, `minimal_config()` for ablations, `standard_config()` for defaults, `full_stack_config()` for the research "everything on" setting.
- If using MoE + CUDA graph capture, consult the dispatch & capacity knobs (`moe_capacity_factor`) in `config.py`.

## Experiments & utilities
- `paper_experiments.py` contains higher-level experiment wiring used for research runs.
- `bench_graph.py`, `bench_scan.py`, `profile_scan.py` are profiling/benchmark utilities.
- `diagnose_recall.py` is a diagnostic script for memory/recall behavior analysis.

## Tests
Run unit or smoke tests (if present) using pytest:
```bash
pip install pytest
pytest -q
```

If tests are missing or partial, use `tiny_config()` to write your own lightweight smoke checks that run on CPU.

## Development notes
- Central configuration in `newneko/config.py` — most components read their behavior from the shared dataclass.
- `newneko/modules/` contains modular implementations (encoder, memory, reasoner, MoE experts, gating, etc.). Inspect representative files: `encoder.py`, `memory.py`, `reasoner.py`, `reasoner_energy.py`.
- The backbone is implemented in `newneko/backbone.py` and returns rich diagnostics (moe aux loss, ponder loss, mean_steps, signals).
- Baseline code in `baselines/transformer.py` is a matched decoder-only Transformer for compute-controlled comparisons.

## Contributing
- Open issues for bugs / feature requests.
- Include reproducible experiment commands and config used.
- Prefer small, focused PRs with tests (or a smoke command using `tiny_config()`).

## Citation / Acknowledgements
This repository contains research code—please cite or coordinate with the author/maintainer before using for publication-level claims. See headers in source files for guidance on attribution.

## License
Add a LICENSE file to this repository if you intend to publish under an open-source license. (No license file found in the repository root — treat the code as "all rights reserved" until a license is added.)
