<div align="center">

# AgentRetrieval

**面向多端部署的无稠密向量（Dense-Free）、字节指针锚定通用智能检索框架**

[![Release](https://img.shields.io/badge/Release-v3.6.4-e11d48.svg)](docs/v3_6_4_all6_995q_parity_and_cache.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

[English](README.md) | **简体中文**

</div>

---

## 设计初衷与核心特性

AgentRetrieval 面向**多端便携的本地文档检索与 Agent 集成场景**而设计，让不同客户端和模型无需重资产基础设施即可高效检索本地知识库：

- **默认 Dense-Free（轻前处理、重后处理）**：拒绝强制向量库与 Embedding 绑定，采用无损 UTF-8 原文 + 词法/学习稀疏索引（`BM25 + ARSPINV1 + ripgrep` + 可选单层 Entity Wiki），把推理智能留在检索时的多步验证（SHA-256 `ReadReceipt` + `PreDeliveryEvaluator` + `CleanContextFinalizer`），基座模型越强精度自动提升，无需重建索引。
- **V3 模块化重构 + 可选 Embedding + 多端部署**：重构后的 `agent/src/` 抽离出独立无耦合的检索原语 [`RetrievalPrimitives`](agent/src/primitives/retrieval-primitives.ts)（`exact / fast / assist / agent` 分层模式），**按需兼容稠密 Embedding 检索**（`--build-dense`，支持 `llama.cpp` / `vLLM` / OpenAI 兼容接口 + Zvec），内置 **Anthropic 原生 `/v1/messages` Prompt Cache**，并提供横跨 **Linux CUDA/CPU** 与 **macOS Metal/AMX** 的零 PyTorch 稀疏引擎，以及 `CLI / MCP / Web UI / SDK` 四端交付接口。
- **彻底去除过拟合风险**：清理历史定制补丁并通过 `prompt-anti-overfit-gate` 校验；同一套通用 Harness 在未对后三个数据集做任何微调的情况下，**全部 6 大基准 `995Q` 同题评测超越 `v2.2.0`**。

---

## 基准评测表现

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval Benchmark Performance" width="100%"/>
</p>

> 图中 **`v3.6 (Haiku)`** 指搭载 `claude-haiku-5-5 medium` 与去过拟合通用 Harness 的当前版本，**`v2.2 (Terra)`** 指 `gpt-6.1-terra medium` 上一基线版本；全 `995Q` 采用相同题目、快照与全 Dense-Free 配置（`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`），后三个基准（`HERB` / `LongMemEval` / `WixQA`）未经任何调参即全部提升。

| 基准 (`n`) | 官方主指标 | `v2.2` (`Terra`) | **`v3.6` (`Haiku`)** | 净提升 | Gate-A (`v2.2` → **`v3.6`**) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **EnterpriseRAG 512K** (`200`) | Official Overall / 二值 | `85.71` / `88.50%` | **`89.35`** / **`92.00%`** | **`+3.64`** / **`+3.50pt`** | `92.5%` → **`95.0%`** (`+5`) |
| **LoCoMo Clean** (`245`) | Refined J-Score | `94.38` | **`94.94`** | **`+0.56`** | `93.9%` → **`94.3%`** (`+1`) |
| **MuSiQue 7K LLM-Wiki** (`250`) | Answer F1 / 裁判 | `75.50` / `83.60%` | **`76.01`** / **`89.20%`** | **`+0.51`** / **`+5.60pt`** | `83.6%` → **`88.0%`** (`+11`) |
| **HERB** (`100`) | Content Quality / LLM | `77.14` / `87.00%` | **`82.59`** / **`92.00%`** | **`+5.45`** / **`+5.00pt`** | `92.0%` → **`96.0%`** (`+4`) |
| **LongMemEval** (`100`, `0-Wiki`) | Overall Acc / LLM | `91.00%` / `89.00%` | **`98.00%`** / **`94.00%`** | **`+7.00pt`** / **`+5.00pt`** | `89.0%` → **`95.0%`** (`+6`) |
| **WixQA** (`100`) | CorpusMap Quality / LLM | `73.69` / `87.00%` | **`75.66`** / **`90.00%`** | **`+1.97`** / **`+3.00pt`** | `76.0%` → **`86.0%`** (`+10`) |
| **全 6 基准 (`995Q`)** | **Gate-A 总通过率** | `881 / 995 (88.54%)` | **`918 / 995 (92.26%)`** | **`+37` net (`+3.72pt`)** | `+62 wins / -25 regs` |

---

## 耗时（`P95` / `P99`）、Token 消耗与模型切换分析（`Terra` → `Haiku`）

### 1. 与 `v2.2` 对比（Token、平均耗时与 `P95 / P99`）

| 基准 (`n`) | `v2.2 (Terra)` Tokens | `v2.2 (Terra)` 平均 · `P95 / P99` | **`v3.6 (Haiku)` 原始 *(计费)* Tokens** | **`v3.6` 缓存命中** | **`v3.6 (Haiku)` 平均 · `P95 / P99`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EnterpriseRAG** (`200`) | `117.5K` | `49.2s` · `123s / 185s` | `527.0K` *(`492.8K`)* | `8.8%` *(W1 未开缓存)* | `206.7s` · `481s / 701s` |
| **LoCoMo** (`245`) | `72.4K` | `26.3s` · `52s / 74s` | `330.9K` *(`236.9K`)* | `34.8%` *(W1 未开缓存)* | `93.4s` · `184s / 239s` |
| **MuSiQue** (`250`) | `73.9K` | `36.2s` · `82s / 116s` | `266.6K` *(`196.5K`)* | `33.1%` *(W1 未开缓存)* | `124.1s` · `285s / 365s` |
| **HERB** (`100`) | `132.6K` | `52.2s` · `99s / 114s` | `678.1K` *(`284.5K`)* | **`74.3%`** | `203.1s` · `338s / 399s` |
| **LongMemEval** (`100`) | `68.5K` | `25.9s` · `46s / 56s` | `288.0K` *(`137.4K`)* | **`69.5%`** | `118.2s` · `254s / 323s` |
| **WixQA** (`100`) | `94.9K` | `51.0s` · `100s / 123s` | `470.6K` *(`208.7K`)* | **`72.8%`** | `180.9s` · `278s / 300s` |

- **`Terra` → `Haiku` 真实官网成本与「便宜轻量模型陷阱」简析**：
  - **精度全面精进**：去过拟合 + 通用预算扩展/纯净摘录机制使全 6 基准精度反超 `v2.2.0`（`+0.51` 至 `+7.00pt`）。
  - **真实官网阶梯费用（Wave-2 `$0.0474/Q` vs Terra `$0.0548/Q`，`-13.6%`；全 `995Q` 仅 `-1.3%`）**：按 2026 官方价（`claude-haiku-5-5` `<=100K` 为 `$0.10/$0.50`、超 `100K` 翻 `5x` 至 `$0.50/$2.50`；`gpt-6.1-terra` 为 `$1.00/$5.00`），Wave-2 未开缓存时 Haiku 反而**贵 `+70.8%`**（`$0.0936/Q`）；V3.6.4 原生 Prompt Cache（命中率 `72.8%`）将其费用腰斩 **`-49.4%`**（`$28.08 → $14.21`），使 Wave-2 整体更省 `-13.6%`（`LongMemEval -36.1%`、`WixQA -34.4%`、`MuSiQue -37.3%`）。
  - **为什么单价便宜 `10 倍` 却几乎没省钱（甚至在 HERB 更贵 `+16.5%`）**：轻量化推理模型依赖 **`10x–20x` 长思维链输出**（`6.50M` vs `0.54M`）+ 约 `2x` 多轮搜索写入，且 **`>100K` 5 倍涨价悬崖**极易触发——全 `995Q` 仅 **`4.2%` 的超线调用吞掉了 `41.4%` 总费用**（HERB 中 `51/100` 题超线、`13.7%` 调用吃掉 **`63.5%`** 预算，反超 Terra 达 `$0.0799/Q` vs `$0.0686/Q`），延迟也升至 `2x–4.6x`。详见 [docs/v3_6_4_all6_995q_parity_and_cache.md](docs/v3_6_4_all6_995q_parity_and_cache.md)。

### 2. 端到端耗时三段式归因（`97%–99%` 来自外部网络响应）

> **`端到端总耗时 ≈ 本地检索计算 (~1%–3%) + 远程 JEV 重排 (3%–17%) + 上游 LLM API 响应 (83%–97%)`**

无论是 `v2.2.0` 还是 `v3.6.4`，**本地检索计算极快，端到端耗时几乎全部消耗在外部网络模型与接口往返上**：

| 耗时分层 | 实测耗时 | 占端到端总耗时比 | 说明 |
| :--- | :--- | :---: | :--- |
| **1. 本地检索与存储**（`TS + arspinv_napi.node + rg + SQLite`） | 纯本地 `5–18 ms`；TS 混合检索 `105–292 ms`；512K 全库 `1.15 s`（`arspinv_napi` Top-50 `13.2 ms`） | **`~1% – 3%`** | 本地引擎绝非瓶颈，较最初 Python 守护进程提速 `1.2x–10.5x`。 |
| **2. 远程 JEV 重排**（`jev-1.14.0 SORT_ONLY`） | `1.56 – 5.34 s / 次` | **`3.4% – 10.4%`** *(v3.6)* / `6.7% – 17.4%` *(v2.2)* | 外部语义重排 HTTP 网络往返。 |
| **3. 上游 LLM API 响应**（`Agent + 审稿 + 定稿`） | `89.1 – 195.3 s / 题` *(v3.6)* · `22.2 – 48.7 s` *(v2.2)* | **`89.6% – 96.6%`** *(v3.6)* / `82.6% – 93.3%` *(v2.2)* | **唯一核心耗时来源**，取决于上游推理模型吞吐量、思维链长度与公网 RTT。 |

---

## 多端轻量化部署与硬件加速（GPU / CPU 量化矩阵）

零 PyTorch 原生 Learned Sparse 推理引擎（`native/sparse_cuda_engine/`）通过统一 C ABI 适配四大硬件平台，相比最初 PyTorch 基线实现了大幅量化压缩与算子加速（明细见 [docs/benchmarks.md](docs/benchmarks.md)）：

| 平台与硬件 | 原生后端 / 精度 | 单条 `512`-Tok 耗时 | 批处理均摊 (`512`-Tok) | 显存 / 内存占用 | 相对最初 PyTorch 提升 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Linux GPU**（`RTX 4070 SUPER`, `sm_89`） | CUDA `FP16` / `BF16` | **`3.65 ms`** *（E2E `5.13 ms`）* | **`3.2 ms / 块`** (`158.4K tok/s`) | **`636 MiB`** VRAM | 单条 E2E **`4.3x–13.7x`** · 批处理 **`3.5x`**（`B=1024` 不爆显存） |
| **macOS GPU**（`Apple M4 Max`, `64 GB`） | Metal `FP16` 原生 | **`34.56 ms`** | **`19.0 ms / 块`** (`27.0K tok/s`) | **`492 MB`** 统一内存 | **`3.6x`** vs CPU · **`2.6x`** vs PyTorch MPS |
| **macOS CPU**（`Apple M4 Max`） | Accelerate `AMX` | **`125.14 ms`** | **`76.6 ms / 块`** (`6.7K tok/s`) | **`779 MB`** 统一内存 | 批处理 **`2.3x`** vs PyTorch CPU |
| **Linux CPU**（`i7-8700K`, `AVX2`） | **`INT8` 量化原生** | **`435.97 ms`** | **`316.7 ms / 块`** (`1.6K tok/s`) | **`427 MiB`** RSS | 单条 **`2.1x`** · 批处理 **`6.5x`** · **内存直降 `7.7x`**（`3,285 MiB`） |

关键工程手段包括：分桶 CUDA Graphs（`L=64/128/256/512`）、零 Padding Varlen FlashAttention、L2 常驻 105K 词表分块、Apple Metal FP16 / AMX 与 x86 AVX2 `INT8` 对称量化。

---

## 重构接口与多端部署流程

### 核心重构接口（`agent/src/`）
- **无耦合原子检索原语（[`RetrievalPrimitives`](agent/src/primitives/retrieval-primitives.ts) & [`StratifiedRetrieval`](agent/src/primitives/stratified-retrieval.ts)）**：提供 `grep` / `search` / `read` / `inspect` 与四档分层检索模式——**`exact`**（正则精确匹配）、**`fast`**（BM25 + 学习稀疏 + 可选 Dense Zvec）、**`assist`**（轻量证据合成）、**`agent`**（完整多跳推理与双重审计）。
- **四端交付入口（`agent/src/adapters/` & [`ar` CLI](agent/bin/ar.ts)）**：支持独立命令行 **`ar`**、标准 **`ar mcp`** 协议服务端（无缝接入 Codex / Claude Code / IDE）、本地可视化 **`ar ui`**、以及 TypeScript SDK **`createRetrievalAgentSession()`**。

### 多端部署与快速上手指令

```bash
# 1. 安装依赖并按当前硬件平台编译原生加速模块
uv sync
cd agent && npm install && npm run build:native
# 按需选择稀疏推理引擎构建目标：
#   npm run build:sparse-cuda    # Linux NVIDIA GPU (CUDA sm_89)
#   npm run build:sparse-cpu     # Linux CPU (AVX2 / INT8 量化)
#   npm run build:sparse-macos   # macOS Apple Silicon (Metal FP16 + AMX)
cd .. && cp .env.example .env

# 2. 配置模型与可选 Embedding（写入 .env）
#   Anthropic 原生缓存：AR_LLM_PROVIDER=anthropic_compat, AR_ANTHROPIC_BASE_URL=..., AR_OPENAI_MODEL=claude-haiku-5-5
#   OpenAI 兼容接口：   AR_LLM_PROVIDER=openai_compat, AR_OPENAI_BASE_URL=..., AR_OPENAI_MODEL=...
#   可选稠密 Embedding：AR_EMBEDDING_URL=http://localhost:8080/v1, AR_EMBEDDING_MODEL=...

# 3. 运行确定性单测验证（最新实测：151 passed, 0 failed, 2 env-skipped）
cd agent && npm test && cd ..

# 4. 本地知识库多端接入流程（CLI / MCP / Web UI）
cd agent
npm run ar -- add mydocs /path/to/docs --ext .md,.txt,.ts
npm run ar -- ingest mydocs                     # 默认 Dense-Free（可按需加 --build-dense 和/或 --compile-wiki）
npm run ar -- grep "timeoutMs" --col mydocs      # 精确正则检索
npm run ar -- search "prompt cache" --col mydocs --mode fast --auto-read 3
npm run ar -- ask "PDE 校验是如何工作的？" --col mydocs --mode agent
npm run ar -- mcp --default-col mydocs           # 启动 stdio MCP Server 供外部 Agent 调用
npm run ar -- ui --port 8787                     # 启动本地 Web UI
```

完整接口集成示例与基准复现命令参见 [docs/modular-integration.md](docs/modular-integration.md) · [docs/configuration.md](docs/configuration.md) · [docs/benchmarks.md](docs/benchmarks.md)。

---

## Agent 总体架构与双层 RSI 自进化闭环

```mermaid
flowchart LR
    Docs["本地目录 / 语料"] --> Ingest["采集与索引编译 (SQLite WAL + UTF-8 Bin + Sparse/BM25 + 可选 Dense Zvec / Entity Wiki)"]
    Ingest <-->|"进程内 TS + C++17 N-API"| Prim["RetrievalPrimitives (grep · search · read · inspect · exact/fast/assist)"]
    Prim --> Surfaces["多端交付入口 (ar CLI · MCP Server · Web UI · Agent Harness)"]
    Surfaces -->|"ReadReceipt + PreDeliveryEvaluator + CleanContextFinalizer"| Ans["字节级溯源回答 ([doc#Lstart-Lend])"]
    Ans -.->|"运行轨迹 + ar eval"| Outer["RSI 外环（固定门禁：F1–F5 归因 + 防过拟合 Lint + 三阶 Pareto 门禁）"]
    Outer -->|"优先失效聚类"| Inner["RSI 内环（ar evolve / evolve-harness.ts 反思优化器）"]
    Inner -->|"候选 Harness 补丁"| Surfaces
```

| RSI 闭环层级 | 核心模块 | 职责机制 |
| :--- | :--- | :--- |
| **外环 Outer Loop** *（固定确定性门禁）* | [`attribution.ts`](agent/src/evolution/attribution.ts), [`pareto-gate.ts`](agent/src/evolution/pareto-gate.ts) | 将失败轨迹自动归因为 `F1`–`F5` 漏斗码，执行 `prompt-anti-overfit-gate` 校验，并经 错题批 → 防退化护卫批 → 未见 Holdout → Pareto 前沿 筛选。 |
| **内环 Inner Loop** *（可进化 Harness）* | [`reflector.ts`](agent/src/evolution/reflector.ts), [`orchestrator.ts`](agent/src/evolution/orchestrator.ts) | 基于聚类诊断提出通用 Harness 改进候选，通过 `ar eval` / `ar evolve` 或 `scripts/evolve-harness.ts`（`--mode analyze-only | dry-run | evolve`）离线验证。 |

---

## 文档导航与开源协议

- [docs/v3_6_4_all6_995q_parity_and_cache.md](docs/v3_6_4_all6_995q_parity_and_cache.md) — V3.6.4 全 6 基准 `995Q` 完整对齐、Prompt Cache 成本账单与 `P95/P99` 报告
- [docs/v3_6_3_haiku55_parity_and_lessons.md](docs/v3_6_3_haiku55_parity_and_lessons.md) — V3.6.3 Wave-1（`695Q`）根因分析与通用 Harness 修复复盘
- [docs/architecture.md](docs/architecture.md) · [docs/benchmarks.md](docs/benchmarks.md) · [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)

基于 [MIT License](LICENSE) 开源。
