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

## 独特设计与核心机制

下面这些不是普通 Transformer 的默认组件，而是 Artneko / Newneko 1 当前代码中重点探索的设计。这里使用“独特设计”描述仓库的实现与设计主张；是否构成学术意义上的首创，仍应结合相关论文和实验进行独立文献对比。

### 1. 内容驱动的相位时钟（Content-driven Phase Clock）

记忆模块不只依赖 token 内容，也学习一个**每个记忆头独立的相位时钟**：

```text
theta_t = phase_base + phase_gain × tanh(phase_proj(h_t))
Theta_t = cumsum(theta_t)
q_t, k_t = rotate(q_t, Theta_t), rotate(k_t, Theta_t)
```

查询和写入键使用同一个累计相位，因此两个时间点之间实际比较的是 `Theta_t - Theta_j`：

- 相位是内容驱动的，不是简单的绝对 index 编码；遇到 filler token 时，时钟可以学会放慢，降低长度外推时的绝对位置依赖。
- 多频率旋转把相对位置变成记忆寻址信号，让相同内容在不同相对位置拥有不同的读取几何。
- 相位是正交旋转，不改变向量范数；在流式推理时只需携带窗口末端的相位偏移，就能继续处理后续上下文。

这使 phase clock 同时承担“位置编码”和“记忆地址调制”两种职责，而不是在输入端附加一次固定位置 embedding。

### 2. 双值、多头 DeltaNet 记忆

每个启用 memory 的编码器 block 都有一组独立的 associative state。写入采用带擦除的 delta rule（伪代码）：

```text
S_t = S_(t-1) + beta_t · k_t · (v_t - k_t^T S_(t-1))
o_t = q_t^T S_(t-1)       # 先读，再写，保持因果性
```

实现上的关键点包括：

- **多头记忆**：不同头维护独立的键值矩阵，减少键碰撞，并允许不同头学习不同的寻址模式。
- **dual-value 路由**：一半头存储 successor value（适合 induction / 下一项预测），另一半存储 self value（适合直接定位和读取当前关联），弥补只存 successor 时第一个 token 没有前驱的问题。
- **可学习写入强度与遗忘门**：`beta_t` 控制写入/覆盖力度，`decay_t` 按头决定旧关联保留多久；写入还可以由 `write_salience` 进一步缩放。
- **读写解耦**：`mem_key_dim` 可以小于 value 维度，在保持较大表示空间的同时降低寻址成本。

这条路径让局部注意力负责短程关系，固定大小的状态负责跨窗口关联，不需要为每个新 token 保存完整的历史 attention matrix。

### 3. 对数空间的分块并行扫描

Delta rule 本身是递归的，但仓库没有把它实现成逐 token 的 Python 循环。记忆模块将递归改写为 chunk 内的 WY/仿射状态形式，并用 Hillis–Steele scan 并行合并 chunk transition：

- 遗忘因子在 log-space 中累积，读取时使用差分指数，避免长序列中累计乘积下溢。
- incoming state 对整个 chunk 保持仿射关系，因此同一个扫描内核既能处理普通 forward，也能携带 state 处理 streaming forward。
- 计算不构造 `T × T` 的 attention score；chunk 大小只影响工作集与显存占用。

这是一种“递归记忆 + 并行硬件执行”的折中：保留 recurrent memory 的固定状态语义，同时利用 GPU 的批量矩阵运算。

### 4. 三信号神经调节门与惊奇度写入

`NeuromodulatoryGate` 从隐状态产生三个 per-token 控制信号：

| 信号 | 控制对象 |
| --- | --- |
| `precision` | 当前 token 应该多大程度信任检索到的记忆，而不是局部上下文。 |
| `write_salience` | 当前 token 是否值得写入 episodic memory，以及写入强度。 |
| `halt_bias` | 迭代推理器何时停止继续思考。 |

可选的 `SurpriseEstimator` 会根据预测误差估计 surprise，并提升对应 token 的记忆写入 salience——也就是“把意外的信息记得更牢”。这让记忆不再是对所有 token 无差别写入，而是由内容、精度和推理状态共同调节。

### 5. 固定容量记忆与可扩展检索的两条长上下文路径

仓库把“快速压缩记忆”和“可扩展外部检索”分开：

1. `EpisodicMemory.forward()` 使用固定维度的 DeltaNet state，适合训练期和每个 block 内的快速长程混合。
2. `reset() / write() / read()` 使用 ring buffer 保存 detached 的 key/value，并通过带可学习温度的 kNN softmax 读取，适合跨窗口的长上下文推理。
3. `long_context_logits()` 在窗口之间传递 DeltaNet state 与 phase offset，并用一个 token 的 look-ahead 修复窗口边界的 successor value；在支持范围内，streaming path 与完整 forward 保持等价。
4. 可选的 RETRO-lite 把历史切成 chunk，只检索严格早于当前 chunk 的 top-k 邻居；也可以加载预嵌入的外部 chunk library，突破固定状态的容量上限。

### 6. 计算量随难度变化的推理器

`IterativeReasoner` 复用同一个 refinement block，多次迭代并学习 per-token halt distribution：简单位置可以较早停止，困难位置获得更多 test-time compute。其扩展机制包括：

- **multi-branch latent thinking**：并行生成多个隐空间分支，再用 confidence softmax 融合；分支使用小幅固定 prior 打破完全对称导致的 branch collapse。
- **adaptive width**：先做无梯度难度 triage，简单样本走单分支，只有困难样本展开完整的 `K` 分支，从而把分支计算预算放在真正需要的样本上。
- **energy reasoner**：可选的另一种基于能量轨迹的停止机制，与 branch reasoner 互斥，用于研究不同的 halting 信号。

### 7. 其他可组合的研究机制

- **FMM（frequency-multiplexed memory）**：在累计 phase clock 之外增加由内容驱动的绝对频带，让不同上下文中的相同内容可以在频率空间分离；默认关闭。
- **read-side deconvolution**：可选地累积 gated-Hebbian 的键二阶矩，并用带 ridge 的伪逆修正 key cross-talk；这是以额外读取计算换取固定状态容量的实验路径，默认关闭。
- **fast / slow dual clock**：`ChunkSlowStream` 对历史 chunk 做因果的粗粒度混合，同时避免把同一 chunk 内的未来 token 泄漏给当前 token。
- **CUDA-graph 友好的 MoE dispatch**：`moe_capacity_factor > 0` 时使用固定容量和静态形状，把 token 路由转换为批量矩阵乘；代价是超出专家容量的路由会被丢弃。
- **JEPA 风格 latent prediction**：预测模型自身未来 latent，而不是只依赖离散 token 的 next-token loss，用作可选的表征学习辅助目标。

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
