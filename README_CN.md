<div align="center">

# AgentRetrieval

**面向全场景的无稠密向量（Dense-Free）、字节指针锚定通用智能检索框架**

[![Release](https://img.shields.io/badge/Release-v2.2.0-0ea5e9.svg)](agent/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

[English](README.md) | **简体中文**

</div>

---

**AgentRetrieval** 是一套面向生产环境的 **Dense-Free（无稠密向量、无向量数据库）** 通用智能检索与推理框架。系统围绕**“最小化固定离线资产投入（轻前处理、重后处理）”**独立设计，以无损 UTF-8 原文与轻量词法/稀疏索引（`BM25 + Learned Sparse + ripgrep + 按需可选单层 Entity Wiki`）取代高重建成本的稠密向量库和多层构图，结合 **进程内 TypeScript + C++17 Node-API 检索引擎**、**横跨 Linux CUDA/CPU 与 Apple Silicon Metal/AMX 的零 PyTorch 推理引擎**、**SHA-256 `ReadReceipt` 物理溯源**，以及 **双层反思进化闭环**。

- **轻前处理、重后处理（随基座模型演进自动增益）**：独立从“降低固定资产绑定、把计算重心留在测试时推理与校验”出发，离线索引保持模型无关，只需升级底座大模型即可直接抬升检索与推理上限，**无需推倒重编索引**——这一思路与微软 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) 及近期论文 [Raw-RAG](https://arxiv.org/abs/2610.30755)（`89.93%`）在理念上**不谋而合**。
- **跨四平台零 PyTorch 原生稀疏推理与进程内检索**：Node.js `TsSearchEngine` + `arspinv_napi.node` 消除冷启动开销；零 PyTorch 学习稀疏推理引擎通过统一 C ABI 原生支持 **Linux NVIDIA CUDA (`sm_89`)**、**Linux AVX2/F16C CPU**、**macOS Apple M4 Max Metal FP16 GPU** 与 **macOS Accelerate AMX CPU**。
- **物理字节溯源与双层反思进化闭环**：全基准共用同一套通用提示词与 `[doc_id#Lstart-Lend]` 原文校验门禁；失败轨迹自动按漏斗错误码（`F1`–`F5`）聚类归因，经防过拟合门禁与三阶泛化验证筛选 Harness 候选迭代——这一闭环范式与 [GEPA](https://arxiv.org/abs/2507.19457) **不谋而合**。

---

## 基准评测表现

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="Accuracy vs. Open-Source and Commercial Baselines" width="100%"/>
</p>

| 基准 (`n`) | 当前成绩 | 官方指标与计算公式 | 评测口径与关键结论 |
| :--- | :---: | :--- | :--- |
| **EnterpriseRAG** (`200`) | **`85.71`** | **Official Overall**：$\frac{1}{N}\sum_{i=1}^{N} C_i \cdot P_i$（二值正确性 `88.50%` × 要点完整度 `90.75%`；任意事实错误整题归零） | `511,958` 篇文档 / `1.11M` 文本块；拒答 `100%`、召回 `96.36%`；较上一版 `83.28` 提升 `+2.43`，领先 `Onyx 72.40` 与 `OpenAI 61.03`。 |
| **LoCoMo** (`245`) | **`94.38`** *(`94.69%` All-5)* | **Refined J-Score / All-5**：结合 [`LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined) 与 [`dial481`](https://github.com/dial481/locomo-audit) 标注审计（`232/245 = 94.69%` 无权重 All-5；`94.38` 分类加权 J-Score） | 全量 `245` 题（`0` 排除）；未清洗原始得分 `93.26` J-Score / `93.88%` All-5，召回 `99.39%`。 |
| **HERB** (`100`) | **`77.14`** | **Content Quality (`0–100`)**：CorpusMap 综合质量评分，联合评估答案综合度与原子级要点召回（`91.05%` 原子事实召回） | 覆盖全部 `26` 个企业产品（`64%` 未见集，`87.00%` LLM 通过率）；超越 `CorpusMap Top 69.97` 与 `Gold Oracle 66.90`。 |
| **WixQA** (`100`) | **`73.69`** | **CorpusMap Quality (`0–100`)**：细粒度客服知识问答质量评分（`87.00%` 二值 LLM 通过率，专家撰稿集达 `96.0%`） | `50` 专家 + `50` 模拟题（`74%` 未见集）；超越 `CorpusMap (Sol) 72.78`。 |
| **LongMemEval** (`100`) | **`91.00%`** | **Overall Accuracy**：单会话、多会话、时序、知识更新与拒答全类无权重准确率（`89.00%` 官方 LLM，`92.19%` 宏平均） | `74%` 未见集，**零编译 Wiki（`0-Wiki`）纯原文**，证据发现率 `99.79%`；超越 `Zep 90.20%` 与 `Raw-RAG 89.93%`。 |
| **MuSiQue** (`250`) | **`75.50`** F1 *(`66.00` EM)* | **Answer F1 / EM**：SQuAD 归一化 Token 级 F1 与精确匹配（`76.40` 支持证据 F1，`83.60%` LLM 裁判通过率） | `7,009` 篇 LLM-Wiki 对齐语料池（召回 `96.57%`）；超越 `LLM-Wiki 73.90 / 63.40` 与 `LightRAG 65.90 / 55.00`。 |

- **模型与测试硬件**：统一使用 `gpt-6.1-terra`（`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`）评测，硬件覆盖 Linux（`Intel Core i7-8700K`、`48 GB 内存`、`NVIDIA RTX 4070 SUPER 12 GB`）与 macOS（`Apple M4 Max 16 核`、`64 GB 统一内存`）；完整子类目与审计细则见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## 效率与延迟

### 纵向对比初始版本

| 基准 (`n`) | 初始 Token | 当前 Token | Token 降幅 | 平均耗时 | 初始 `P95 / P99` | 当前 `P95 / P99` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **EnterpriseRAG** (`200`) | `132.7K` | **`117.5K`** | **`↓ 11.4%`** | `49.2s` | `216s / 284s` | **`123s / 185s`** |
| **MuSiQue** (`250`) | `107.1K` | **`73.9K`** | **`↓ 31.1%`** | `36.2s` | `93s / 114s` | **`82s / 116s`** |
| **HERB** (`100`) | `159.3K` | **`132.6K`** | **`↓ 16.8%`** | `52.2s` | `59s / 71s` | `99s / 114s` |
| **LongMemEval** (`100`) | `81.2K` | **`68.5K`** | **`↓ 15.7%`** | `25.9s` | `38s / 57s` | `46s / 56s` |
| **LoCoMo** (`245`) | `83.2K` | **`72.4K`** | **`↓ 12.9%`** | `26.3s` | `33s / 40s` | `52s / 74s` |
| **WixQA** (`100`) | `95.3K` | **`94.9K`** | **`↓ 0.4%`** | `51.0s` | `42s / 50s` | `100s / 123s` |

### 端到端耗时三段式拆解

> `端到端总耗时 ≈ 本地检索计算 (~1%–3%) + 远程 JEV 重排 (~6%–14%) + 上游 LLM API 响应 (83%–93%)`

| 耗时分层 | 单次调用实测耗时 | 占端到端总耗时比 | 结论 |
| :--- | :--- | :---: | :--- |
| **1. 本地检索与存储**（`TS + arspinv_napi.node + rg + SQLite`） | LoCoMo/HERB/LongMem 纯本地 **`5–18 ms`**；TS 混合检索 **`105–292 ms`**；512K 全库 **`1.15 s`**（`arspinv_napi` Top-50 **`13.18 ms`**） | **`~1% – 3%`** | 本地引擎绝非瓶颈，较 Python 守护进程提速 `1.2x–10.5x`。 |
| **2. 远程 JEV 重排接口**（`jev-1.14.0 SORT_ONLY`） | `1.56 – 5.34 s / 次` | **`~6% – 14%`** | 外部语义重排 HTTP 往返（与 SearchDaemon 合计占 `2.05–8.54 s`，即 `6.7%–17.4%`）。 |
| **3. 上游 LLM API 响应**（`Agent + 审稿校验 + 定稿`） | `22.2 – 48.7 s / 题` | **`82.6% – 93.3%`** | **唯一主瓶颈**，取决于外部大模型生成速率与公网 RTT。 |

### 零 PyTorch 原生 Learned Sparse 推理引擎（4 平台实测矩阵）

| 平台与实测硬件 | 原生后端 | 单条 `512` Token 耗时 | 批处理均摊耗时 (`512` Token) | 峰值显存 / 内存 | 相对 PyTorch 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linux GPU**（`RTX 4070 SUPER`, `sm_89`） | CUDA `FP16` / `BF16` | **`3.65 ms`** *（端到端 `5.13 ms`）* | **`3.2 ms / 块`** (`158.4K tok/s`) | **`636 MiB`** VRAM | 单条 **`6.1x`** · 批处理 **`3.5x`** |
| **macOS GPU**（`Apple M4 Max`, `64 GB`） | Metal `FP16` 原生 | **`34.56 ms`** | **`19.0 ms / 块`** (`27.0K tok/s`) | **`492 MB`** 统一内存 | **`3.6x`** vs CPU · **`2.6x`** vs MPS |
| **macOS CPU**（`Apple M4 Max`） | Accelerate `AMX` | **`125.14 ms`** | **`76.6 ms / 块`** (`6.7K tok/s`) | **`779 MB`** 统一内存 | 批处理 **`2.3x`** vs CPU |
| **Linux CPU**（`i7-8700K`, `AVX2`） | `INT8` 原生 | **`435.97 ms`** | **`316.7 ms / 块`** (`1.6K tok/s`) | **`427 MiB`** RSS | 单条 **`2.1x`** · 批处理 **`6.5x`** |

- 批处理均摊耗时按单个 `512` tokens 标准文本块换算（`512 ÷ 实测 tok/s`）；完整 `64 / 256 / 512` 长度明细见 [docs/benchmarks.md](docs/benchmarks.md)。按一篇 **约 `5,000` tokens 的长文章（10 个 `512`-token 块）**换算，RTX 4070 SUPER 仅需 **约 `32 ms`**，M4 Max Metal GPU **约 `190 ms`**，M4 Max CPU **约 `0.77 s`**，老旧 `i7-8700K` 纯 CPU 也只需 **约 `3.2 s`**。

### 横向对比其他系统（`Ours` vs. 开源及商业 SOTA）

| 基准 | 系统 | 方案类型 | Token / 题 | `P95 / P99` |
| :--- | :--- | :--- | :---: | :---: |
| **EnterpriseRAG** | **`Ours`** | **`在线检索`** | **`117.5K`** | **`123s / 185s`** |
| EnterpriseRAG | CorpusMap | 离线构图 | `88.1K` | `—` |
| **HERB** | **`Ours`** | **`轻量 Wiki`** | **`132.6K`** | **`99s / 114s`** |
| HERB | CorpusMap | 离线构图 | `494.7K` | `—` |
| **MuSiQue** | **`Ours`** | **`在线检索`** | **`73.9K`** | **`82s / 116s`** |
| MuSiQue | ReadAgent | 在线检索 | `80.0K` | `—` |
| **LoCoMo** | **`Ours`** | **`轻量 Wiki`** | **`72.4K`** | **`52s / 74s`** |
| LoCoMo | LangMem | 离线记忆 | `—` | `60s / —` |
| LoCoMo | ContextFact | 预编译稠密 | `—` | `1.9s / —` |
| LoCoMo | Mem0 | 预编译稠密 | `—` | `1.4s / —` |

- **离线预编译 vs. 在线检索**：`Mem0`、`ContextFact` 通过离线预编译稠密向量与记忆抽取换取低查询延迟（同类 `EverMemOS` 单对话入库消耗达 `942K` Token）；我方坚持无稠密向量、轻前处理与在线多步实锤校验。`—` 表示原论文或仓库未披露。

---

## 系统架构、工具面与双层反思进化闭环

```mermaid
flowchart LR
    Docs["归一化语料 (JSONL)"] --> Comp["海马体实体 Wiki 与事实账本编译器 (Python)"]
    Docs --> SparseEng["零 PyTorch 稀疏引擎 (CUDA sm_89 / AVX2 / macOS Metal & AMX)"]
    SparseEng --> Store
    Comp --> Store["字节空间存储与索引 (SQLite WAL + kg_events + raw_utf8.bin + Zvec/ARSPINV1 + rg)"]
    Store <-->|"进程内 TS+N-API (auto) 或 stdio JSON-RPC (python)"| Engine["Dense-Free 检索引擎 (BM25 + ARSPINV1 + rg + Hoisted SAG2 + JEV)"]
    Engine <-->|"srch_N.md 清单 (512 字符 KWIC)"| Harness["通用 Agent Harness (TS / Pi SDK + AGENTS.md)"]
    Store -->|"UTF-8 Pread + SHA-256 ReadReceipt"| Harness
    Harness -->|"0 tool_calls"| Gate["交卷校验 (ReadReceipt + PreDeliveryEvaluator + CleanContextFinalizer)"]
    Gate -->|"REVISE"| Harness
    Gate -->|"PASS"| Ans["带原文坐标实锤的最终答案"]
    Ans -.->|"执行轨迹"| Outer["外层确定性循环: F1–F5 归因 + 防过拟合校验 + 三阶门禁 + Pareto 池"]
    Outer -->|"优先错题簇"| Inner["内层反思优化: Harness 迭代器 (agent/src/evolution/)"]
    Inner -->|"AR_HARNESS_CANDIDATE_FILE"| Harness
```

### 在线运行时工具面
- **`bm25_search`**：多条件检索漏斗，向 `search_results/srch_N.md` 溢写无数值打分候选概览与统一 `512` 字符窗口（`K=20`, `previews_per_doc=2`）。
- **`read_node` 与 `read` / `compute_helper`**：从 `raw_utf8.bin` 执行 UTF-8 `pread` 批量阅读（原文 `8 KiB` / Wiki `32 KiB`，`M=8`），签发 `[doc_id#Lstart-Lend]` 与 SHA-256 `ReadReceipt` 并提供确定性日期/数学计算。
- **`query_entity_ledger`**：*(启用实体 Wiki / `kg_events` 时)* 直接检索锚定字节坐标的规范时序账本。
- **两层交卷守卫 (`agent_before_settle`)**：第 1 层校验 `ReadReceipt` 与 `pre-abstention-unread-top5` 防误拒答；第 2 层调用 [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts) 与 [`CleanContextFinalizer`](agent/src/llm/provider-setup.ts) 核验实锤依据。

### 双层反思进化闭环（[`agent/src/evolution/`](agent/src/evolution/index.ts)）

| 循环层级 | 核心模块 | 运行机制 |
| :--- | :--- | :--- |
| **外层循环** *(固定、确定性)* | [`attribution.ts`](agent/src/evolution/attribution.ts)、[`pareto-gate.ts`](agent/src/evolution/pareto-gate.ts) | 将失败轨迹自动归因至漏斗错误码（`F1_LEXICAL_MISS` ~ `F5_PREMATURE_OR_LOOP`），过滤上游 HTTP 波动、执行防过拟合 Linter，并依次通过 **三阶门禁**（错题复测 -> 正常样本防回归 -> 未见集泛化 -> Pareto 前沿池筛选）。 |
| **内层循环** *(可变 Harness)* | [`reflector.ts`](agent/src/evolution/reflector.ts)、[`orchestrator.ts`](agent/src/evolution/orchestrator.ts) | 面向 `system_prompt`、`retrieval_skill`、`pre_delivery_evaluator`、`clean_context_finalizer`、`format_guard` 与 `hippocampal_wiki_hint` 生成通用改进建议，并通过 `AR_HARNESS_CANDIDATE_FILE` 安全注入隔离运行校验。 |

```bash
# 零成本对历史评测结果执行自动错误归因与优先级排序：
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/evolve-harness.ts --mode analyze-only \
  --run-roots ../var/runs/your_run --out-dir ../var/evolution_out
# 完整进化模式：--mode dry-run | evolve [--max-rounds 3] [--error-batch-size 24] [--guard-batch-size 24]
```

架构细则见 [docs/architecture.md](docs/architecture.md)。

---

## 快速开始（Linux & macOS）

### 环境依赖
- **Python**: `3.12`（推荐使用 [`uv`](https://docs.astral.sh/uv/)）
- **Node.js**: `>= 22.0`（支持 `--experimental-strip-types` 与内置 `node:sqlite`）
- **C++17 工具链与命令行**：`g++`（Linux）或 `clang++`（macOS），`PATH` 中安装 [`ripgrep` (`rg`)](https://github.com/BurntSushi/ripgrep)
- **可选增强组件**：[`opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) 权重（`AR_SPARSE_MODEL_DIR`）、CUDA Toolkit 12+（`sm_89`）、macOS Metal/Accelerate SDK（`Makefile.macos`）及 `AR_JEV_API_KEY`。

### 1. 安装依赖、构建原生插件与配置 `.env`

```bash
uv sync
cd agent && npm install && npm run build:native && cd ..

# （可选）编译零 PyTorch 学习稀疏推理引擎与 N-API 桥接
#   Linux CUDA GPU: cd agent && npm run build:sparse-cuda && cd ..
#   Linux AVX2 CPU: cd agent && npm run build:sparse-cpu  && cd ..
#   macOS Metal/AMX: make -C native/sparse_cuda_engine -f Makefile.macos

cp .env.example .env
# 编辑 .env 填入 AR_OPENAI_API_KEY（或 OPENAI_API_KEY）、AR_OPENAI_BASE_URL、AR_OPENAI_MODEL
```

| 运行模式 | 所需环境变量 | 检索配置参数 | 硬件要求 |
| :--- | :--- | :--- | :--- |
| **纯 CPU BM25 模式** *(零门槛起步)* | `AR_OPENAI_API_KEY`、`AR_OPENAI_BASE_URL`、`AR_OPENAI_MODEL` | `--lexical-profile statistical_bm25_v1` | 纯 CPU 即可 |
| **全量自适应混合模式** *(推荐)* | `+ AR_SPARSE_MODEL_DIR` + `--build-sparse` | `--lexical-profile adaptive_hybrid` | CUDA / Metal / CPU |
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

最新 TypeScript 全量测试（`cd agent && npm test`）：**`83/83` 全部通过（`0` 失败，`0` 跳过，`89.07 s`）**。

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
| [docs/architecture.md](docs/architecture.md) | 双平面系统拓扑、5 层 Dense-Free 检索漏斗、海马体编译器与双层进化闭环 |
| [docs/benchmarks.md](docs/benchmarks.md) | 全量基准子类目结果、延迟解剖、4 平台原生推理测试与复现指令 |
| [docs/eval_artifacts/](docs/eval_artifacts/README.md) | 六大基准全部脱敏 Agent 原始轨迹（`sessions/*.json`）、裁判记录与审计汇总（可独立验证） |
| [docs/configuration.md](docs/configuration.md) | `.env` 变量、`AR_SEARCH_ENGINE=auto\|ts\|python`、`AR_HARNESS_CANDIDATE_FILE` 与 6 种隔离策略 |
| [docs/modular-integration.md](docs/modular-integration.md) | 独立调用检索引擎、空间存储、Wiki 编译器及自定义应用嵌入示例 |
| [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md) | 完整论文书目、开源 vs. 闭源分类、代码致谢与社区质量审计索引 |

```text
.
├── README.md                          # 英文文档与快速开始
├── README_CN.md                       # 简体中文文档与快速开始
├── LICENSE                            # MIT 开源协议
├── pyproject.toml                     # Python 3.12 包定义与 ar-* 命令行入口
├── .env.example                       # 脱敏环境变量模板
├── native/                            # C++17 / CUDA / Metal 原生加速模块 (Linux & macOS)
│   ├── arspinv_napi/                  # 无锁 mmap ARSPINV1 N-API 插件 (arspinv_napi.node)
│   └── sparse_cuda_engine/            # 零 PyTorch CUDA (sm_89) + CPU AVX2 + macOS Metal/AMX 引擎与 N-API 桥接
├── src/agent_retrieval/               # Python 离线索引器、Wiki 编译器与回退守护进程
│   ├── daemon/                        # snapshot_indexer.py & search_daemon.py (JSON-RPC)
│   ├── compiler/                      # 海马体实体 Wiki 编译器 & enrich_v11.py
│   ├── storage/                       # Zvec、ARSPINV1、ripgrep 适配器、词频统计、Sparse 编码器
│   ├── strategy/, judge/, benchmarks/, contracts/, config/
├── agent/                             # Node >= 22 TypeScript Agent 运行时与评测 Harness
│   ├── session-runner.ts              # 生产 Agent 会话组装入口（含 AR_HARNESS_CANDIDATE_FILE 热覆盖）
│   ├── AGENTS.md                      # 精简通用检索与原文溯源规范
│   ├── .pi/extensions/retrieval-harness.ts # 工具注册、溢写缓冲、事件账本与交卷守卫
│   ├── src/evolution/                 # 双层反思进化模块 (attribution, reflector, pareto-gate, orchestrator)
│   ├── src/retrieval/                 # 进程内 TS 检索引擎 + sparse-doc-encoder
│   ├── src/                           # 运行时配置、SearchDaemonClient (auto|ts|python)、SQLite 存储
│   ├── eval/, scripts/, tests/        # 门禁检查、evolve-harness.ts、评测脚本与 83 个确定性全等/单测
├── tests/unit/                        # Python 检索引擎、编译器与数据适配器单元测试集
├── scripts/                           # 图表生成脚本（generate_benchmark_charts.py）
└── docs/                              # 架构详解、基准报告、引用致谢、配置规范与 SVG 图表
```

---

## 致谢与参考文献

完整对照表见 [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)：
- **核心组件与工程参考**：**SAG-Benchmark (`SAG2`)**（<https://github.com/Zleap-AI/SAG-Benchmark>, `MIT`, 见 [`NOTICE.md`](src/agent_retrieval/storage/analyzer/NOTICE.md)）· **Castorini Piika (`v0.3.0`)**（`PiSearchBackend` 契约）· [`HappyFox001/Super-Reasoning-Engine`](https://github.com/HappyFox001/Super-Reasoning-Engine) & `laya-mlx` Apple MLX C ABI 蓝图 · **`@earendil-works/pi-coding-agent` / `pi-ai`** · [`Zvec`](https://github.com/alibaba/zvec) · [`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) · [`ripgrep`](https://github.com/BurntSushi/ripgrep) · [`jieba`](https://github.com/fxsjy/jieba)。
- **同期独立收敛与对比基线**：**LazyGraphRAG** · **Raw-RAG** (`arXiv:2610.30755`) · **GEPA** (`arXiv:2507.19457`) · CorpusMap (`arXiv:2609.37226`) · LLM-Wiki (`arXiv:2605.25480`) · LightRAG (`arXiv:2410.05779`) · HippoRAG 2 (`arXiv:2502.14802`) · GraphRAG (`arXiv:2404.16130`) · RAPTOR (`arXiv:2401.18059`) · Hindsight (`arXiv:2512.12818`) · Mem0 (`arXiv:2504.19413`) · Zep (`arXiv:2501.13956`) · MemGPT/Letta (`arXiv:2310.08560`) · A-MEM (`arXiv:2502.12110`) · Linger · EverOS · Mastra OM · PipesHub · Onyx · HydraDB · EnterpriseRAG-Bench (`arXiv:2605.05253`) · HERB (`arXiv:2506.23139`) · WixQA (`arXiv:2505.08643`) · LoCoMo (`arXiv:2402.17753`, [`dial481`](https://github.com/dial481/locomo-audit), [`LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined)) · LongMemEval (`arXiv:2410.10813`) · MuSiQue (`arXiv:2108.00573`) · LogicalRAG (`arXiv:2605.27123`)。

---

## 开源协议与引用

本项目基于 [MIT License](LICENSE) 开源协议发布。

```bibtex
@software{agentretrieval2026,
  title   = {AgentRetrieval: Dense-Free, Byte-Anchored Universal Agentic Retrieval},
  year    = {2026},
  version = {2.2.0},
  note    = {MIT Open-Source Framework},
  license = {MIT}
}
```
