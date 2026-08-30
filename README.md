# Artneko / Newneko 1

Artneko 是一个面向长上下文与稀疏计算的研究型神经网络架构；**Newneko 1** 是当前仓库中的首个具体实现。项目使用 PyTorch，提供文本模型、图文模型、合成任务训练、基线对比、BPE 分词器，以及用于验证记忆、推理和低精度稳定性的测试。

> 当前项目是研究原型，不包含预训练权重或官方数据集。仓库中的训练与评测脚本主要用于机制验证和消融实验，结果不应直接视为通用基准结论。

## 核心思路

Newneko 将短程建模、长程记忆和可选的额外推理计算拆成独立模块：

```text
输入嵌入（文本 / 图像 patch）
        ↓
门控信号：precision / write_salience / halt_bias
        ↓
稀疏编码器：局部因果注意力 + 双路径记忆 + MoE FFN
        ↓
可选慢速流 / RETRO 检索增强
        ↓
共享参数的迭代推理器（ACT / PonderNet，可选多分支）
        ↓
RMSNorm → 下一 token 预测 + JEPA 风格辅助损失
```

主要组件：

| 组件 | 作用 |
| --- | --- |
| 局部窗口注意力 | 每个 token 只访问固定大小的因果窗口，避免构造完整的 `T × T` 注意力矩阵。 |
| 多头 DeltaNet 记忆 | 通过门控、擦除后写入和分块并行 scan 提供长程关联；支持 phase clock、forget gate 和 dual-value。 |
| Episodic kNN store | `reset/write/read` 流式接口，用环形缓冲区保存可检索的键值，支持长上下文评测。 |
| Top-k MoE | 每个 token 只激活少量专家，同时保留负载均衡辅助损失。 |
| 迭代推理器 | 共享一个 refinement block，根据学习到的 halt 分布决定每个位置的有效推理深度。 |
| 多分支 / 自适应宽度 | 可选的多假设 latent thinking；困难样本才展开多分支路径。默认关闭。 |
| RETRO-lite | 可选的严格因果 chunk 检索与 cross-attention，也可加载外部预嵌入 chunk 库。 |
| JEPA 风格预测头 | 在 next-token LM 损失之外预测未来 latent，作为可选辅助目标。 |

## 环境安装

`requirements.txt` 中的依赖只有 PyTorch 和 NumPy。仓库当前记录的验证环境为 Windows、Python 3.14、PyTorch 2.11.0+cu128、CUDA 12.8 和 8 GB 显存的 RTX 5060 Laptop。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# CUDA 12.8；如使用其他 CUDA/PyTorch 版本，请替换对应的官方 wheel 源
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

CPU 环境也可以运行大部分单元测试和小模型 smoke test，但训练速度会明显变慢。`--bf16` 只在 CUDA 设备上启用自动混合精度。

## 快速开始

### 运行最小端到端验证

```powershell
python tests\smoke_test.py
```

该测试会检查文本模型、图文模型和 Transformer 基线的 forward、反向传播、有限损失，以及固定 batch 上的学习能力；同时验证流式记忆接口。

### 训练合成任务

```powershell
# 关联回忆：局部窗口 + episodic memory
python train.py --model newneko --task associative_recall `
  --n-pairs 24 --window 8 --steps 600

# copy 任务：可用于观察记忆消融
python train.py --model newneko --task copy `
  --length 32 --window 8 --steps 600

# 字节级文本语言模型；--corpus 可指向 .txt 文件或目录
python train.py --model newneko --task text `
  --corpus path\to\corpus.txt --seq-len 256 --steps 2000
```

`train.py` 支持 `newneko` 和 `transformer` 两种模型，任务包括：

- `associative_recall`
- `needle`
- `copy`
- `text`

常用选项包括 `--bf16`、`--grad-accum`、`--grad-ckpt`、`--lr-schedule cosine`、`--ckpt path\to\run.pt` 和 `--resume path\to\run.pt`。使用 `python train.py --help` 查看完整参数。

### 运行记忆消融评测

```powershell
python eval.py --steps 600
```

该脚本在 copy 任务上比较：完整 Newneko、关闭 memory 的 Newneko，以及 global-attention Transformer 基线，并同时输出准确率和每 token 激活参数量。它是机制检查工具，不是完整的模型排行榜。

### 运行完整测试套件

项目不依赖 pytest；每个测试文件都是可独立运行的脚本。

```powershell
# 默认跳过需要 CUDA 的 gpu_smoke.py
python tests\run_all.py

# 在 CUDA 机器上加入 GPU 测试
python tests\run_all.py --gpu

# 只运行匹配文件名的测试，并在第一个失败处停止
python tests\run_all.py -k memory -x
```

## Python API

### 文本模型

```python
import torch

from newneko import Newneko1, NewnekoConfig

cfg = NewnekoConfig(
    vocab_size=512,
    d_model=256,
    n_layers=6,
    n_heads=4,
    max_seq_len=2048,
)
model = Newneko1(cfg)

tokens = torch.randint(0, cfg.vocab_size, (2, 128))
inputs, targets = tokens[:, :-1], tokens[:, 1:]

loss, metrics = model.compute_loss(inputs, targets)
logits = model.logits(inputs)       # (batch, time, vocab)
print(float(loss), metrics, logits.shape)
```

当序列超过 `max_seq_len` 时，可使用记忆流式接口进行无梯度长上下文推理：

```python
logits = model.long_context_logits(tokens, mem_window=64)
```

该路径依靠 DeltaNet 的 recurrent state 在窗口之间传递上下文；实际使用时应保持 memory 开启，并根据显存选择 `mem_window`。

### 图文模型

```python
import torch

from newneko import NewnekoMM, tiny_mm_config

cfg = tiny_mm_config()
model = NewnekoMM(cfg)
text = torch.randint(0, cfg.vocab_size, (2, 20))
image = torch.randn(2, cfg.n_channels, cfg.image_size, cfg.image_size)

loss, metrics = model.compute_loss(text=text, image=image)
```

图像先被切成 patch，与文本 token 拼接为 `[image patches | text tokens]`；语言模型目标只覆盖文本位置，图像位置使用 `ignore_index=-100`。

### 配置预设

`newneko.config` 提供三个用于实验的配置入口：

```python
from newneko.config import minimal_config, standard_config, full_stack_config

debug_cfg = minimal_config()       # 关闭实验机制，适合快速调试
default_cfg = standard_config()    # 等价于 NewnekoConfig() 的默认组合
research_cfg = full_stack_config() # 打开兼容的研究模块组合
```

默认配置启用 MoE、双路径 memory、迭代 reasoner、neuromodulatory gate 和 JEPA 辅助头；RETRO、multi-branch reasoner、surprise、slow stream、vision 等研究开关默认关闭。修改配置时应注意 `d_model` 必须能被 `n_heads` 和启用时的 `mem_heads` 整除。

## BPE 分词器

字节级 LM 默认使用 0–255 的原始字节 token，因而无需词表即可处理任意 UTF-8 文本。若希望在相同上下文长度中容纳更多内容，可选用仓库内的 byte-level BPE：

```python
from newneko.tokenizer import BPETokenizer

tokenizer = BPETokenizer().train(text, vocab_size=2048)
ids = tokenizer.encode("你好，Artneko")
assert tokenizer.decode(ids) == "你好，Artneko"
tokenizer.save("tokenizer.json")
```

BPE 实现无额外运行时依赖，保留全部原始 byte token，并支持 JSON 持久化和 special token。

## 目录结构

```text
Artneko/
├── newneko/                 # 模型、配置和核心模块
│   ├── backbone.py          # 共享 Artneko trunk
│   ├── model.py             # 文本模型 Newneko1
│   ├── model_mm.py          # 图文模型 NewnekoMM
│   ├── perception.py        # 文本 / 图像 patch 前端
│   ├── tokenizer.py         # byte-level BPE
│   └── modules/              # attention、memory、MoE、reasoner、gate、RETRO 等
├── baselines/               # matched Transformer baseline
├── tasks/                   # synthetic、byte-LM、BPE-LM、multimodal 任务
├── tests/                   # 独立测试脚本与测试运行器
├── train.py                 # 通用训练入口
├── eval.py                  # 记忆消融与基线比较
├── bench_*.py               # scan / CUDA graph / 相关微基准
├── diagnose_recall.py       # 回忆能力诊断
├── paper_experiments.py     # 论文式实验辅助脚本
└── requirements.txt         # 运行依赖
```

## 已知边界

- 这是实验代码库，当前没有预训练 checkpoint、标准数据集下载流程或稳定的发布 API。
- `NewnekoConfig` 中大量 `use_*` 开关用于研究和消融；开启全部模块会显著增加显存和计算量。
- MoE 默认使用精确 dispatch；设置 `moe_capacity_factor > 0` 可使用固定容量 dispatch，但超出专家容量的路由会被丢弃。
- `mem_deconv_read`、`mem_fmm`、energy reasoner、multi-branch reasoner 和 RETRO 等路径应结合对应测试或实验脚本单独验证，不建议未经评测就作为默认生产配置。
- 仓库当前未见单独的 `LICENSE` 文件；在再分发或商业使用前，请先向项目维护者确认许可。

## 项目状态

Artneko / Newneko 1 仍处于研究与快速迭代阶段。欢迎围绕记忆容量、长上下文泛化、稀疏计算效率和不同模块的消融结果提交 issue 或 pull request。
