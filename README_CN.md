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

## 基准评测表现

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="Accuracy vs. Open-Source and Commercial Baselines" width="100%"/>
</p>

- **评测模型与样本量**：基于 `gpt-6.1-terra` 评测各基准随机子集——EnterpriseRAG `200` 题，LoCoMo、HERB、WixQA、LongMemEval-S、MuSiQue 各 `150` 题（非全量数据集）；WixQA 采用 `LLM-as-a-Judge`。
- **测试硬件环境**：`Intel Core i7-8700K`、`48 GB 内存`、`NVIDIA RTX 4070 SUPER (12 GB)`（Linux）。
- **对比口径**：各外部基线的模型与数据切分不同，仅作工程参考；完整子类目拆解与清洗追踪见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## 效率与延迟对比（`v1.1.0` -> `v2.1.0`）

### 版本演进（`v1.1.0` vs. `v2.1.0`）

| 基准 | Token `v1.1.0` | Token `v2.1.0` | Token 变化 | `P95 / P99` `v1.1.0` | `P95 / P99` `v2.1.0` |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **EnterpriseRAG** | `132.7K` | **`84.5K`** | **`↓ 36%`** | `216s / 284s` | **`129s / 218s`** |
| **MuSiQue** | `107.1K` | **`75.1K`** | **`↓ 30%`** | `93s / 114s` | **`85s / 113s`** |
| **HERB** | `159.3K` | **`110.7K`** | **`↓ 31%`** | `59s / 71s` | `120s / 137s` |
| **LongMemEval-S** | `81.2K` | **`60.2K`** | **`↓ 26%`** | `38s / 57s` | `83s / 118s` |
| **LoCoMo** | `83.2K` | **`65.4K`** | **`↓ 21%`** | `33s / 40s` | `77s / 122s` |
| **WixQA** | `95.3K` | **`79.7K`** | **`↓ 16%`** | `42s / 50s` | `101s / 127s` |

> **端到端延迟构成（宏观均值）**：`端到端延迟 ≈ 本地检索引擎 (~1%) + 远程 JEV 重排 (~13%) + 上游 LLM API 响应 (~86%)`

1. **上游 LLM API 耗时占主导（均值 `~86%`，区间 `77%–91%`）**：本地检索引擎仅占约 `~1%`，已不再是瓶颈，整体延迟主要取决于外部 API 响应速率。`v2.1.0` 批量实测期间，第三方 API 单轮响应由 `v1.1.0` 的 **`3–4s/轮`** 升至 **`8–12s/轮`**（受网络及并发批量请求波动影响，变慢 `2.1×–2.9×`），致使 4 个小库原始 `P95` 数值反升；若按 `v1.1.0` 同等 API 速率折算，EnterpriseRAG `P95` 由 `216s` 降至 **`73s`（`↓ 66%`）**、HERB 由 `59s` 降至 **`48s`（`↓ 19%`）**，切换更快 API 即可立竿见影降尾延迟。
2. **本地检索大幅提速（`v1.1.0` -> `v2.1.0`）**：以进程内 TypeScript + C++17 `mmap` 稀疏索引（`arspinv_napi.node`）替换 Python 子进程后，EnterpriseRAG 检索 `P95` 从 `161.9s` 降至 `34.1s`（**提速 `↑ 4.7×`**），本地 `512K` 检索从 `19.1s` 降至 `1.13s`（**提速 `↑ 16.9×`**），冷启动**提速 `↑ 5.4×–24.5×`**。
3. **GPU 稀疏编码提速（`v1.1.0` -> `v2.1.0`）**：在 `RTX 4070 SUPER` 上以原生 C++/CUDA 引擎替代 PyTorch，单条推理延迟由 `24.1 ms` 降至 `1.4 ms`（**提速 `↑ 17.0×`**），批量吞吐由 `164` 升至 `572 chunks/s`（**提速 `↑ 3.5×`**），峰值显存由 `9.9 GB` 降至 `636 MiB`（**降低 `↓ 94%`**，`B=1024` 零 OOM）。
4. **CPU 稀疏编码提速（`v1.1.0` -> `v2.1.0`）**：在无 GPU 的 `i7-8700K` 上，原生 AVX2/F16C 引擎吞吐由 `1.2` 升至 `4.5 chunks/s`（**提速 `↑ 3.7×`**，`INT8` 可达 **提速 `↑ 6.5×`**），内存占用由 `3,285 MiB` 降至 `426 MiB`（**降低 `↓ 87%`**）；`v2.2.0` Apple Silicon MLX 将复用同一 C ABI。

### 横向对比其他系统（`Ours` vs. 开源及商业 SOTA）

| 基准 | 系统 | 方案类型 | Token / 题 | `P95 / P99` |
| :--- | :--- | :--- | :---: | :---: |
| **EnterpriseRAG** | **`Ours`** | **`在线检索`** | **`84.5K`** | **`129s / 218s`** |
| EnterpriseRAG | CorpusMap | 离线构图 | `88.1K` | `—` |
| **HERB** | **`Ours`** | **`轻量 Wiki`** | **`110.7K`** | **`120s / 137s`** |
| HERB | CorpusMap | 离线构图 | `494.7K` | `—` |
| **MuSiQue** | **`Ours`** | **`在线检索`** | **`75.1K`** | **`85s / 113s`** |
| MuSiQue | ReadAgent | 在线检索 | `80.0K` | `—` |
| **LoCoMo** | **`Ours`** | **`轻量 Wiki`** | **`65.4K`** | **`77s / 122s`** |
| LoCoMo | LangMem | 离线记忆 | `—` | `60s / —` |
| LoCoMo | ContextFact | 预编译稠密 | `—` | `1.9s / —` |
| LoCoMo | Mem0 | 预编译稠密 | `—` | `1.4s / —` |

- **离线预编译 vs. 在线检索**：`Mem0`、`ContextFact` 通过离线预编译稠密向量与记忆抽取换取低查询延迟（同类 `EverMemOS` 单对话入库消耗达 `942K` Token）；我方坚持无稠密向量、轻前处理与在线多步实锤校验。
- **通用设计取舍**：六大基准共用同一套通用提示词（`AGENTS.md`），不做单数据集定向过拟合。
- **数据口径**：`—` 表示原论文或仓库未披露；完整硬件规格表、微观加速图及复现命令见 [docs/benchmarks.md](docs/benchmarks.md)。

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
