<div align="center">

# AgentRetrieval

**面向全场景的无稠密向量（Dense-Free）、字节指针锚定通用智能检索框架**

[![Release](https://img.shields.io/badge/Release-v2.1.0-0ea5e9.svg)](agent/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

[English](README.md) | **简体中文**

</div>

---

**AgentRetrieval** (`v2.1.0`) 是一套面向生产环境的 **Dense-Free（无稠密向量、无向量数据库）** 通用智能检索与推理框架。系统将**轻前处理**的构建无关索引（`BM25 + Learned Sparse + 可选单层 Entity Wiki`）、**进程内 TypeScript + C++17 Node-API 检索引擎（`v2.0.0`）**、**零 PyTorch 的 CUDA / AVX2 学习稀疏推理引擎（`v2.1.0`）** 与 **基于 `raw_utf8.bin` 的 SHA-256 `ReadReceipt` 实锤核验** 融为一体，使用同一套通用 Agent 横跨多跳问答、长周期对话记忆与 `51.2` 万篇企业大库（完整支持 Linux 与 macOS）。

- **轻前处理、重后处理（随大模型升级持续受益）**：与微软 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) 一脉相承，离线建库保持极低成本与模型无关性；只需更换更强的底座模型，即可直接抬升端到端效果，**无需推倒重编索引**。
- **零 Python 运行时检索与专用稀疏推理加速（`v2.0.0` + `v2.1.0`）**：Node.js `TsSearchEngine` + `arspinv_napi.node` 消除冷启动开销（**`5.4x–24.5x`** 冷启动加速、512K 本地检索 **`16.9x`** 加速、批量预览与阅读压低 Token **`19.5%–36.3%`**）；`v2.1.0` 零 PyTorch C++/CUDA（`sm_89`）与 AVX2/F16C 文档编码器实现 **`6.1x–17.0x`**（`B=1`）GPU 加速、**`631.6 MiB`** 恒定显存与 **`2.19x–6.49x`** CPU 加速。
- **物理字节实锤溯源**：全基准共用同一套工具面、提示词与 `[doc_id#Lstart-Lend]` 原文坐标校验门禁，绝无单数据集魔改分支。

---

## 六大基准 vs. 开源及闭源 SOTA 实测对比（`950` 题全量验证）

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval vs Open-Source and Closed SOTA Baselines" width="100%"/>
</p>

| 基准测试集 | 核心指标 | Ours (`950Q`) | 最佳开源基线 | 最佳闭源 / 论文参考 |
| :--- | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** (`512K`) | Official Overall | **83.28** | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · OpenAI FS `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** *(refined)* | Cat 1–4 J-Score | **89.11** | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · 人类 `87.90` |
| **[HERB](https://arxiv.org/abs/2506.23139)** (`全未见`) | Content Quality | **77.36** | [GPT-4o ReAct](https://github.com/SalesforceAIResearch/HERB) `32.96` | Gemini-2.5-Flash `76.55` · [CorpusMap](https://arxiv.org/abs/2609.37226) `69.97` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** (`全未见`) | Judge / Factuality | **89.33%** | `BM25+GPT-4o` `83.0` | `E5+GPT-4o` `85.0` · [CorpusMap](https://arxiv.org/abs/2609.37226) `72.78` |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** (`全未见`) | Overall Accuracy | **88.00%** | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mastra](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle 4o `82.4%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** (`TS 引擎`) | Answer F1 | **71.40** | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` | [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` |

> **评测口径说明（仅供参考）**：各开源/论文基线的切分与底座模型（`GPT-4o`、`GPT-5.5` 等）并不统一，我方基于 `gpt-6.1-terra` 评测 `n=950` 随机集（`512K` `200` 题，其余各 `150` 题）；`WixQA` 为二元 LLM Judge（`89.33%`），论文口径为 `1–5` 分连续 Factuality。完整子类目拆解、`LoCoMo` 清洗追踪与 CLI 命令见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## Token 消耗与端到端延迟（`P50 / P95 / P99`）

<p align="center">
  <img src="docs/assets/cross_system_cost_latency_comparison.svg" alt="User Experience: Token Cost and End-to-End P95 and P99 Latency" width="100%"/>
</p>

- **Token 省流效果**：相比 `v1.1.0` 单题消耗压降 **`↓ 19.5%–36.3%`**；在 `HERB` 上比 `CorpusMap` 少用 **`↓ 78%`（`4.5×`）**（`111K` vs. `495K`），在 `EnterpriseRAG` 上亦更低（`85K` vs. `88K` 且 `0` 离线 Wiki）。
- **延迟分布与提速空间**：端到端 `P95/P99` 耗时中 **`77%–91%`** 来自上游 LLM API 与网络中转 RTT（本地检索本身 `<1.2s`）；若按 `3.8s/轮` 直连 API 速率折算，`512K` 端到端耗时可压缩 **`↓ 70.5%`（`3.38×`）**。`Mem0` / `ContextFact` 等预编译记忆库查询更快，是将重计算转嫁给了离线入库（如 `EverMemOS` 达 `942K` tok/对话）。
- **通用底座与底层原理简介**：六大基准共用同一套通用提示词（`AGENTS.md`）以防过拟合；上述省流与提速源自进程内 TypeScript + 零拷贝 C++17 `mmap` 稀疏索引（`arspinv_napi.node`）与 `512` 字符批量预览（完整微观加速图与跨系统全量对比表见 [docs/benchmarks.md](docs/benchmarks.md)）。

<details>
<summary><strong>点击展开 950Q Token 与端到端 P50 / P95 / P99 数值表</strong></summary>

| 基准数据集 (`950Q`) | 单题平均 Token *(较 `v1.1.0`)* | 端到端 `P50` | 端到端 `P95` | 端到端 `P99` |
| :--- | :---: | :---: | :---: | :---: |
| **EnterpriseRAG-512K** (`n=200`) | `84.5K` (**`↓ 36.3%`**) | `44.2s` | `129.2s` (**`↓ 41.5%`**) | `218.2s` |
| **LoCoMo** (`n=150`) | `65.4K` (**`↓ 21.3%`**) | `29.8s` | `77.7s` | `126.6s` |
| **HERB** (`n=150`) | `110.7K` (**`↓ 30.5%`**) | `64.0s` | `120.8s` | `144.3s` |
| **WixQA** (`n=150`) | `79.7K` (**`↓ 16.3%`**) | `61.2s` | `102.4s` | `127.5s` |
| **LongMemEval-S** (`n=150`) | `60.2K` (**`↓ 25.9%`**) | `34.2s` | `85.7s` | `125.2s` |
| **MuSiQue** (`n=150`, TS 引擎) | `75.1K` (**`↓ 29.9%`**) | `35.2s` | `85.4s` | `114.4s` |

完整跨系统 Token/延迟原表（`—` 表示未披露）与工程消融矩阵见 [docs/benchmarks.md](docs/benchmarks.md).

</details>

---

## 零 PyTorch 学习稀疏引擎（`v2.1.0`）与原生运行时（`v2.0.0`）

<p align="center">
  <img src="docs/assets/v21_sparse_engine_benchmarks.svg" alt="AgentRetrieval v2.1.0 Zero-PyTorch Learned Sparse Inference Engine Benchmarks" width="100%"/>
</p>

- **零 PyTorch C++/CUDA（`sm_89`）与 AVX2 CPU 引擎（`v2.1.0`）**：[`native/sparse_cuda_engine/`](native/sparse_cuda_engine/include/sparse_cuda_engine.h) 直接加载 `model.safetensors`，通过定制 Tensor Core FlashAttention、融合 Bias+GELU、cuBLASLt、L2 词表分块 Segment-Max + Top-256 及 `sparse_cuda_napi.node` 桥接，实现 **`B=1` GPU 提速 `6.1x–17.0x`**（端到端 `4.3x–13.7x`）、批量吞吐 **`3.0x–3.8x`**（支持 `B=1024` 零 OOM）、**`632–636 MiB` 恒定显存**（`B=512` 省 **`15.5x` / `-93.6%`**），以及 **Linux CPU `2.19x–6.49x` 提速**（省 **`6.5x–7.7x` 内存**），`v2.2.0` macOS Apple Silicon MLX 将复用同一 C ABI。
- **进程内 TypeScript + C++17 N-API 引擎（`v2.0.0`）**：`M3BridgeClient` 默认 `AR_SEARCH_ENGINE=auto` —— 编译 `arspinv_napi.node` 后自动启用零 Python 进程内检索引擎（`125/125` WordPiece 与 SAG2 全等、`20/20` 512K Top-50 位一致、冷启动 **`5.36x–24.47x`**），并落地 `512` 字符统一预览与零成本拒答前 Top-5 核验护栏。

<details>
<summary><strong>点击展开 `v2.1.0` 学习稀疏引擎详细性能与 FP32 等价指标表</strong></summary>

| 引擎后端 (`v2.1.0`) | 目标硬件 | 单样本延迟 (`B=1`, `L=64/256/512`) | 批量吞吐 (`B=8..1024`) | 显存 / 内存占用 | FP32 对齐精度 (`cos_mean` / `Spearman` / `Top20`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`libsparse_cuda_engine.so`** (`FP16`) | NVIDIA Ada (`sm_89`, RTX 4070 SUPER) | **`1.42 / 2.17 / 3.65 ms`** GPU（`6.1x–17.0x` vs PyTorch） | **`582–763 chunks/s`** GPU / **`539–593 chunks/s`** E2E（`3.0x–3.8x` PyTorch） | **`636 MiB`** 恒定显存 @ `B<=1024`（`B=512` 省 **`15.5x`**） | `0.99989` / `0.99975` / `19.95/20` |
| **`libsparse_cpu_engine.so`** (`FP16+F16C`) | Linux x86_64 (`AVX2 / FMA / F16C`) | `107 / 413 / 902 ms` | **`2.65 chunks/s`（`2.19x`, `B=32`）** | **`504 MiB`** RSS（省 **`6.52x`**） | `0.99997` / `0.99976` / `19.95/20` |
| **`libsparse_cpu_engine.so`** (`A13W8` / `INT8-U7`) | Linux x86_64 (`AVX2 / VPMADDUBSW`) | `55–50 / 272–195 / 506–436 ms` | **`3.74x` (`A13W8`) / `6.49x` (`INT8-U7`, `B=8`)** | **`426–427 MiB`** RSS（省 **`7.70x`**） | `19.70/20` Top-20 (`A13W8`) |
| **Apple Silicon MLX *(规划 `v2.2.0`)*** | macOS Apple Silicon (`M1–M4`) | 复用同一 `sparse_cuda_engine.h` C ABI | *待 macOS 环境验证* | Unified Memory | 严格 FP32 对齐门禁 |

</details>

---

## 系统架构与运行时工具面概览

```mermaid
flowchart LR
    Docs["归一化语料 (JSONL)"] --> Comp["海马体实体 Wiki 编译器与 v1.1 元数据增强 (Python)"]
    Docs --> SparseEng["v2.1.0 零 PyTorch 稀疏引擎 (CUDA sm_89 / CPU AVX2 / macOS MLX)"]
    SparseEng --> Store
    Comp --> Store["字节空间存储与索引 (SQLite WAL + kg_events + raw_utf8.bin + Zvec/ARSPINV1 + rg)"]
    Store <-->|"进程内 v2.0.0 TS+N-API (auto) 或 stdio JSON-RPC (python)"| Engine["Dense-Free 检索引擎 (BM25 + ARSPINV1 + rg + Hoisted SAG2 + JEV)"]
    Engine <-->|"srch_N.md 清单 (512 字符 KWIC)"| Harness["通用 Agent Harness (TS / Pi SDK + AGENTS.md)"]
    Store -->|"UTF-8 Pread + SHA-256 ReadReceipt"| Harness
    Harness -->|"0 tool_calls"| Gate["交卷校验 (ReadReceipt + PreDeliveryEvaluator)"]
    Gate -->|"REVISE"| Harness
    Gate -->|"PASS"| Ans["带原文坐标实锤的最终答案"]
```

- **`bm25_search`**：多条件检索漏斗，向 `search_results/srch_N.md` 溢写无数值打分候选概览与统一 `512` 字符窗口（`K=20`, `previews_per_doc=2`）。
- **`read_node` 与 `read` / `compute_helper`**：从 `raw_utf8.bin` 执行 UTF-8 `pread` 批量阅读（原文 `8 KiB` / Wiki `32 KiB`，`M=8`），签发 `[doc_id#Lstart-Lend]` 与 SHA-256 `ReadReceipt` 并提供确定性日期/数学计算。
- **`query_entity_ledger`**：*(启用实体 Wiki / `kg_events` 时)* 直接检索锚定字节坐标的规范时序账本。
- **两层交卷守卫 (`agent_before_settle`)**：第 1 层校验 `ReadReceipt` 与 `pre-abstention-unread-top5` 防误拒答；第 2 层调用 [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts) 核验实锤依据。

架构细则见 [docs/architecture.md](docs/architecture.md)。

---

## 快速开始（Linux & macOS）

### 环境依赖
- **Python**: `3.12`（推荐使用 [`uv`](https://docs.astral.sh/uv/)）
- **Node.js**: `>= 22.0`（支持 `--experimental-strip-types` 与内置 `node:sqlite`）
- **C++17 工具链与命令行**：`g++`（Linux）或 `clang++`（macOS），`PATH` 中安装 [`ripgrep` (`rg`)](https://github.com/BurntSushi/ripgrep)
- **可选增强组件**：[`opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) 权重（`AR_SPARSE_MODEL_DIR`）、CUDA Toolkit 12+（`sm_89`，用于构建 `libsparse_cuda_engine.so`）及 `AR_JEV_API_KEY`。

### 1. 安装依赖、构建原生插件与配置 `.env`

```bash
uv sync
cd agent && npm install && npm run build:native && cd ..

# （可选，v2.1.0）编译零 PyTorch 学习稀疏推理引擎与 N-API 桥接
#   Linux CUDA GPU: cd agent && npm run build:sparse-cuda && cd ..
#   Linux AVX2 CPU: cd agent && npm run build:sparse-cpu  && cd ..

cp .env.example .env
# 编辑 .env 填入 AR_OPENAI_API_KEY（或 OPENAI_API_KEY）、AR_OPENAI_BASE_URL、AR_OPENAI_MODEL
```

| 运行模式 | 所需环境变量 | 检索配置参数 | 硬件要求 |
| :--- | :--- | :--- | :--- |
| **纯 CPU BM25 模式** *(零门槛起步)* | `AR_OPENAI_API_KEY`、`AR_OPENAI_BASE_URL`、`AR_OPENAI_MODEL` | `--lexical-profile statistical_bm25_v1` | 纯 CPU 即可 |
| **全量自适应混合模式** *(推荐)* | `+ AR_SPARSE_MODEL_DIR` + `--build-sparse` | `--lexical-profile adaptive_hybrid` | CUDA GPU 或 CPU |
| **自适应混合 + JEV 语义重排** | `+ AR_JEV_API_KEY`（或 `AR_JEV_KEY_FILE`） | `+ --enable-jev-rerank` | GPU/CPU + JEV API |

#### 下载 Learned Sparse 稀疏编码模型 *(可选，开启 `adaptive_hybrid` 必需)*

```bash
.venv/bin/hf download opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
  --local-dir ./models/opensearch-neural-sparse-encoding-multilingual-v1
```

### 2. 运行全量单元测试与会话装配烟测

```bash
.venv/bin/pytest tests/unit/ -v
cd agent && npm test && npm run smoke && npm run preflight && cd ..
# 可选 CUDA 内核单测：
# .venv/bin/python native/sparse_cuda_engine/tests/test_kernels_unit.py
```

### 3. 端到端流水线：归一化、快照构建、索引与通用评测

```bash
# 0. 数据归一化
.venv/bin/python -m agent_retrieval.benchmarks.normalize_unified \
  --benchmarks musique --raw-root ./datasets

# （可选）为实体密集语料编译分区隔离的海马体实体 Wiki 与 kg_events
# .venv/bin/python -m agent_retrieval.compiler.hippocampal_compiler --benchmark locomo --var-dir ./var

# 1. 构建 SQLite WAL + raw_utf8.bin 字节空间快照
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/build-spatial-snapshot.ts \
  --benchmark musique

# 2. 构建 BM25 (+ rg_docs) 与纯正文 term_stats.sqlite；配置 AR_SPARSE_MODEL_DIR 时追加 --build-sparse
cd .. && .venv/bin/python -m agent_retrieval.daemon.snapshot_indexer \
  --snapshot-dir ./var/snapshots/musique/current \
  --build-bm25 --build-term-stats

# 3A. 启动通用 Agent 检索评测 —— 纯 CPU BM25（AR_SEARCH_ENGINE=auto 自动使用 TS+N-API 引擎）
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/run-benchmark-eval.ts \
  --mode agent --benchmarks musique --split dev --max-queries 25 --lexical-profile statistical_bm25_v1

# 3B. 或运行全量 Adaptive Hybrid + JEV SORT_ONLY 未见划分评测（LoCoMo holdout）
./scripts/with-node.sh node --experimental-strip-types \
  scripts/run-benchmark-eval.ts \
  --mode agent --benchmarks locomo --split holdout --max-queries 100 --seed 20261127 \
  --lexical-profile adaptive_hybrid --enable-jev-rerank
```

### 4. 在自定义语料上使用 AgentRetrieval

按 [`NormalizedCorpusDocSchema`](agent/src/contracts/core-schemas.ts) 将文档写入 `./var/normalized_benchmarks/my_corpus/corpus.normalized.jsonl` 后，调用 [`buildSpatialSnapshotFromJsonl()`](agent/src/storage/sqlite-spatial-snapshot.ts)、运行 `snapshot_indexer`，再通过 [`createRetrievalAgentSession()`](agent/session-runner.ts) 接入业务对话流（详见 [docs/modular-integration.md](docs/modular-integration.md)）。

---

## 文档导航与仓库结构

| 文档路径 | 内容索引 |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | 双平面系统拓扑、5 层 Dense-Free 检索漏斗、海马体编译器与交卷不变量 |
| [docs/benchmarks.md](docs/benchmarks.md) | `630Q` & `950Q` 完整子类目结果、延迟解剖、`v2.0.0`/`v2.1.0` 引擎性能与复现指令 |
| [docs/configuration.md](docs/configuration.md) | `.env` 变量、`AR_SEARCH_ENGINE=auto\|ts\|python`、`GlobalBudgetController` 与 6 种隔离策略 |
| [docs/modular-integration.md](docs/modular-integration.md) | 独立调用检索引擎、空间存储、Wiki 编译器及自定义应用嵌入示例 |
| [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md) | 完整论文书目、开源 vs. 闭源分类、代码致谢与社区质量审计索引 |

```text
.
├── README.md                          # 英文文档与快速开始
├── README_CN.md                       # 简体中文文档与快速开始
├── LICENSE                            # MIT 开源协议
├── pyproject.toml                     # Python 3.12 包定义与 ar-* 命令行入口 (v2.1.0)
├── .env.example                       # 脱敏环境变量模板
├── native/                            # C++17 / CUDA 原生加速模块 (Linux & macOS)
│   ├── arspinv_napi/                  # 无锁 mmap ARSPINV1 N-API 插件 (arspinv_napi.node)
│   └── sparse_cuda_engine/            # 零 PyTorch CUDA (sm_89) + CPU AVX2 引擎、C ABI 与 N-API 桥接
├── src/agent_retrieval/               # Python 离线索引器、Wiki 编译器与回退守护进程
│   ├── daemon/                        # snapshot_indexer.py & search_daemon.py (JSON-RPC v1.5.0)
│   ├── compiler/                      # 海马体实体 Wiki 编译器 & enrich_v11.py
│   ├── storage/                       # Zvec、ARSPINV1、ripgrep 适配器、词频统计、Sparse 编码器
│   ├── strategy/, judge/, benchmarks/, contracts/, config/
├── agent/                             # Node >= 22 TypeScript Agent 运行时与评测 Harness (v2.1.0)
│   ├── session-runner.ts              # 生产 Agent 会话组装入口
│   ├── AGENTS.md                      # 精简通用检索与原文溯源规范
│   ├── .pi/extensions/retrieval-harness.ts # 工具注册、溢写缓冲、事件账本与交卷守卫
│   ├── src/retrieval/                 # v2.0.0 进程内 TS 检索引擎 + v2.1.0 sparse-doc-encoder
│   ├── src/                           # 运行时配置、SearchDaemonClient (auto|ts|python)、SQLite 存储
│   ├── eval/, scripts/, tests/        # 门禁检查、评测脚本与确定性集成/全等测试集
├── tests/unit/                        # Python 检索引擎、编译器与数据适配器单元测试集
├── scripts/                           # 图表生成脚本（generate_benchmark_charts.py）
└── docs/                              # 架构详解、基准报告、引用致谢、配置规范与 SVG 图表
```

---

## 致谢与参考文献

完整对照表见 [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)：
- **核心组件与工程参考**：**SAG-Benchmark (`SAG2`)**（<https://github.com/Zleap-AI/SAG-Benchmark>, `MIT`, 见 [`NOTICE.md`](src/agent_retrieval/storage/analyzer/NOTICE.md)）· **Castorini Piika (`v0.3.0`)**（`PiSearchBackend` 契约）· [`HappyFox001/Super-Reasoning-Engine`](https://github.com/HappyFox001/Super-Reasoning-Engine) & `laya-mlx` (`v2.2.0` Apple MLX C ABI 蓝图) · **`@earendil-works/pi-coding-agent` / `pi-ai`** · [`Zvec`](https://github.com/alibaba/zvec) · [`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) · [`ripgrep`](https://github.com/BurntSushi/ripgrep) · [`jieba`](https://github.com/fxsjy/jieba)。
- **学术论文与基线**：CorpusMap (`arXiv:2609.37226`) · LLM-Wiki (`arXiv:2605.25480`) · LightRAG (`arXiv:2410.05779`) · HippoRAG 2 (`arXiv:2502.14802`) · GraphRAG (`arXiv:2404.16130`) & LazyGraphRAG · RAPTOR (`arXiv:2401.18059`) · Hindsight (`arXiv:2512.12818`) · Mem0 (`arXiv:2504.19413`) · Zep (`arXiv:2501.13956`) · MemGPT/Letta (`arXiv:2310.08560`) · A-MEM (`arXiv:2502.12110`) · Linger · EverOS · Mastra OM · PipesHub · Onyx · HydraDB · EnterpriseRAG-Bench (`arXiv:2605.05253`) · HERB (`arXiv:2506.23139`) · WixQA (`arXiv:2505.08643`) · LoCoMo (`arXiv:2402.17753`, [`dial481`](https://github.com/dial481/locomo-audit), [`LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined)) · LongMemEval (`arXiv:2410.10813`) · MuSiQue (`arXiv:2108.00573`) · LogicalRAG (`arXiv:2605.27123`)。

---

## 开源协议与引用

本项目基于 [MIT License](LICENSE) 开源协议发布。

```bibtex
@software{agentretrieval2026,
  title   = {AgentRetrieval: Dense-Free, Byte-Anchored Universal Agentic Retrieval},
  year    = {2026},
  version = {2.1.0},
  note    = {MIT Open-Source Framework},
  license = {MIT}
}
```
