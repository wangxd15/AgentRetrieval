<div align="center">

# AgentRetrieval

**面向多端便携部署的无稠密向量（Dense-Free）本地文档检索与 Agent 运行时**

[![Release](https://img.shields.io/badge/Release-v3.6.6-e11d48.svg)](docs/v3_6_6_context_and_cost_optimization.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Runtime](https://img.shields.io/badge/Runtime-Zero%20Python%20(TS%20%2B%20C%2B%2B17)-0f766e.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

[English](README.md) | **简体中文**

</div>

---

## 为什么做 AgentRetrieval

**AgentRetrieval** 是一套以**“最小化固定离线资产投入（轻前处理、重后处理）”**为核心理念、面向**多端便携接入 AI Agent** 的 **Dense-Free（无稠密向量、无强制向量库）** 通用智能检索与推理框架。系统以无损 UTF-8 原文与轻量词法/稀疏索引（`BM25 + Learned Sparse + ripgrep + 按需可选单层 Entity Wiki`）取代高重建成本的稠密向量库和多层构图，结合 **进程内 TypeScript + C++17 Node-API 检索引擎**、**横跨 Linux 与 macOS 的零 PyTorch 原生推理引擎**、**SHA-256 `ReadReceipt` 物理字节溯源**，以及 **双层反思进化闭环**。

- **轻前处理、重后处理（随基座模型演进自动增益）**：避免脆弱的 Embedding 模型绑定与高昂的写入期重编成本，将智能留在查询时多跳检索与多阶段检验（`PreDeliveryEvaluator` + `CleanContextFinalizer`）；离线索引保持模型无关，只需升级底座大模型即可直接抬升效果，**无需推倒重编索引**——这一思路与微软 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) 及 [Raw-RAG](https://arxiv.org/abs/2610.30755)（`89.93%`）在理念上**不谋而合**。
- **多端便携本地文档检索（默认 Dense-Free，同时支持可选 Embedding）**：通过 V3 模块化重构提供统一的 `ar` CLI、`MCP`、`Web UI` 与 TypeScript SDK，让各类终端或编码 Agent 开箱检索本地知识库；默认零向量库运行，亦按需通过 `--build-dense` 接入稠密向量（`llama.cpp` / `vLLM` / OpenAI 兼容接口）。
- **跨四平台零 PyTorch 原生稀疏推理**：Node.js `TsSearchEngine` + `arspinv_napi.node` 消除冷启动开销；统一 C ABI 稀疏编码引擎原生覆盖 **Linux NVIDIA CUDA (`sm_89`)**、**Linux AVX2 `INT8` CPU**、**macOS Apple M4 Max Metal FP16 GPU** 与 **macOS Accelerate AMX CPU**。
- **物理字节溯源与去过拟合双层自进化**：全基准共用同一套无过拟合通用提示词与 `[doc_id#Lstart-Lend]` SHA-256 `ReadReceipt` 原文校验门禁；失败轨迹自动按漏斗错误码（`F1`–`F5`）归因，经防过拟合与三阶 Pareto 门禁迭代进化——这一闭环范式与 [GEPA](https://arxiv.org/abs/2507.19457) **不谋而合**。

---

## 基准评测表现

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval Benchmark Performance" width="100%"/>
</p>

> - **测试条件与抽样说明（仅供参考）**：**`v3.6 (Haiku)`**（`claude-haiku-5-5`，去过拟合通用 Harness + Prompt Cache）对比 **`v2.2 (Terra)`**（`gpt-6.1-terra`），均采用全 Dense-Free 配置（`adaptive_hybrid` + `jev-1.14.0` 重排），按官方指标与 **LLM-as-a-Judge** 评测。受 API 成本限制，本项目按具有统计代表性的**抽样子集**评测（**EnterpriseRAG** `n=200` @ 512K、**LoCoMo** `n=245` 审计集、**MuSiQue** `n=250` @ 7K 池、**HERB** `n=100`、**WixQA** `n=100`、**LongMemEval** `n=100` `0-Wiki`），未跑全量数据集；图表中其他系统柱条来自其原论文或榜单公布成绩，因此**跨系统数值仅作横向参考**，不代表全量绝对对齐。
> - **图表缩写说明**：**`CM`** = [CorpusMap](https://arxiv.org/abs/2609.37226)（含 `CM Top` / `CM Sol` / `CM Terra` / `CM 5.5`；`Raw 5.5` 为 CorpusMap Raw 基线） · **`Oracle`** = HERB 标准黄金上下文（Gold Oracle） · **`Hippo2`** = [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG)。
> - **基准数据源**：[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)（[论文](https://arxiv.org/abs/2605.05253)） · [LoCoMo](https://github.com/snap-research/locomo)（[论文](https://arxiv.org/abs/2402.17753)、[LoCoMo_refined](https://github.com/mem-eval-suite/LoCoMo_refined)、[dial481 审计](https://github.com/dial481/locomo-audit)） · [HERB](https://github.com/SalesforceAIResearch/HERB)（[论文](https://arxiv.org/abs/2506.23139)） · [WixQA](https://huggingface.co/datasets/Wix/WixQA)（[论文](https://arxiv.org/abs/2505.08643)） · [LongMemEval](https://arxiv.org/abs/2410.10813) · [MuSiQue](https://arxiv.org/abs/2108.00573)。
> - **基线方案来源**：[PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) · [Onyx](https://github.com/onyx-dot-app/onyx) · [HydraDB](https://hydradb.com) · [Neurond / OpenAI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) · [Linger](https://github.com/simplexai-labs/linger) · [Zep](https://arxiv.org/abs/2501.13956) · [EverOS](https://github.com/EverMind-AI/EverOS) · [Hindsight](https://github.com/vectorize-io/hindsight) · [Mem0](https://github.com/mem0ai/mem0) · [MemGPT](https://github.com/letta-ai/letta) · [Raw-RAG](https://arxiv.org/abs/2610.30755) · [CorpusMap](https://arxiv.org/abs/2609.37226) · [Gemini (HERB)](https://arxiv.org/abs/2506.23139) · [LLM-Wiki](https://arxiv.org/abs/2605.25480) · [LightRAG](https://github.com/HKUDS/LightRAG) · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) · [GraphRAG](https://github.com/microsoft/graphrag) · [RAPTOR](https://github.com/parthsarthi03/raptor)。

- **6 大基准 4 项超越 SOTA、2 项逼近 SOTA，且全线超越 `v2.2`（`+0.51` 至 `+7.00pt`）**：在评测子集上 **HERB（`82.59`）**、**WixQA（`75.66`）**、**LongMemEval（`98.0%`，`0-Wiki`）** 与 **MuSiQue（`76.01` F1）** 全面领先已公布基线，**LoCoMo（`94.94` vs. `95.00`）** 与 **EnterpriseRAG 512K（`89.35` vs. `93.24`）** 紧逼 SOTA；整体通过率由 `88.5%` 升至 **`92.3%`**（净胜 `+37` 题）。
- **去过拟合后零调参直接涨点**：清理定制补丁后，未经任何调参的 `HERB`（`+5.45`）、`LongMemEval`（`+7.00pt`）、`WixQA`（`+1.97`）全部超越上一版本。完整数据见 [docs/v3_6_4_all6_995q_parity_and_cache.md](docs/v3_6_4_all6_995q_parity_and_cache.md)。

---

## 核心版本演进：精度、引擎速度与成本

> 各关键版本聚焦**精度演进、本地检索/推理引擎速度（剔除波动较大的外部网络 API 响应耗时）与成本压缩**；底层模型从 `GLM-5.3` → `GPT-6.1-Terra` → `Claude-Haiku-5.5` 的切换主要受可用 API 接口供应变化驱动，非人为挑题；统计口径未完全对齐处已用 **`/`** 标明（详表见 [v3.6.6 上下文与降本报告](docs/v3_6_6_context_and_cost_optimization.md)）。

| 版本 | 模型 | 核心能力与优化（Changelog） | 精度表现（6 大基准） | 本地引擎速度 *(不含外部网络 API)* | 成本与 Token 效率 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`v1.1.0`** | `GLM-5.3` → `GPT-6.1-Terra` | Python `SearchDaemon` + UTF-8 字节树 + Entity Wiki `kg_events` + `ReadReceipt` | `LME 88.0%` / `MuSiQue 79.9 (n=80)` *(早期子集；`/` 口径未对齐)* | Python 后端 **`1.10s–3.21s`** 混合检索；PyTorch Sparse **`22.3 ms`** GPU / **`923 ms`** CPU | `~72K–159K` tok/题 *(早期无成本基准 `/`)* |
| **`v2.0–v2.2.0`** | `GPT-6.1-Terra` | 批量预览 (`K=20`)、`CleanContextFinalizer`、进程内 TS + C++17 N-API、四端零 PyTorch 稀疏引擎、双层 RSI | `995Q`: **`88.5%`** Gate-A (`ERB 85.7 · LoCoMo 94.4 · MuSiQue 75.5 · HERB 77.1 · LME 91.0% · WixQA 73.7`) | TS+C++17 **`10.2–13.2 ms`** (`512K` Top-50)、**`105–292 ms`** 混合 (**`9.1×–10.4×`** MuSiQue / **`3.5×`** 512K)；CUDA **`3.65 ms`** (**`4.3×–13.7×`**) | Token 降 `-0.4%–31%` (`~68K–133K`)，**`$0.051/题`** |
| **`v3.0–v3.6.4`** | `Claude-Haiku-5.5` | **纯 TS 核心零 Python 运行时**、可选 `--build-dense`、**全面去除过拟合补丁**、`ar` CLI/MCP/Web UI、原生 Prompt Cache | `995Q`: **`92.3%`** Gate-A (`+3.72pt` vs `v2.2`: `ERB 89.4 · LoCoMo 94.9 · MuSiQue 76.0 · HERB 82.6 · LME 98.0% · WixQA 75.7`) | 纯 TS `sag2` **`0.23 ms/题`** + 沿用 C++17 与四端原生稀疏推理（`3.65 ms` CUDA · `34.6 ms` Metal · `125 ms` AMX · `436 ms` AVX2 `INT8`） | Prompt Cache 较无缓存降 **`-49%`** → **`$0.050/题`**（Wave-2 `$0.047/题`） |
| **`v3.6.6`** *(当前)* | `Claude-Haiku-5.5` | 4 层 Prompt 去重、**Search-Only Epoch-Frozen 上下文折叠 (`72K`)**、跨轮未读去重、C1 缓存/PDE 修复 | **与 `v3.6.4` 性能相当**（`/` `390Q` 同题 **`92.6%`**，`+0`；Unseen `300Q` **`96.0%`**，详表见[报告](docs/v3_6_6_context_and_cost_optimization.md)） | 沿用纯 TS + C++17 N-API + 四端零 PyTorch 推理引擎速度 | 缓存配对单价再降 **`-43.7%`** → **`$0.027/题`**（Unseen `$0.0255/题`），**`>100K` 题目 `-85.2%`** (`108→16`) |

- **三阶段降本路径**：`v2.2` 批量预览与压缩减少 token（`-0.4%–31%`，`$0.051/题`）→ `v3.6.4` 原生 Prompt Cache（较无缓存 Haiku 降 `-49%`，`$0.047–$0.050/题`）→ `v3.6.6` Epoch-Frozen 折叠与去重将 `>100K` 5× 阶梯悬崖题数砍掉 **`85.2%`**，缓存配对均价再省 **`43.7%`** 至 **`~$0.027/题`**。
- **聚焦本地引擎速度的原因**：外部大模型 API 网络响应受服务商负载与思维链长短影响极大，剥离网络延迟后可见本地检索与稀疏编码已稳定在毫秒至亚秒级。

---

## 多端轻量化推理引擎（量化与硬件加速）

零 PyTorch 原生稀疏编码器（`native/sparse_cuda_engine/`），以单条 `512`-Token 文本块实测耗时对比最初 PyTorch 基线（[详细评测](docs/benchmarks.md)）：

| 平台与硬件 | 后端 / 精度 | 单块耗时 (`512`-Tok) | 内存 / 显存 | 相对最初 PyTorch 加速 |
| :--- | :--- | :---: | :---: | :--- |
| **Linux GPU**（`RTX 4070 SUPER`） | CUDA `FP16` | **`3.65 ms`** | `636 MiB` | **`4.3× – 13.7×`** |
| **macOS GPU**（`M4 Max`） | Metal `FP16` | **`34.6 ms`** | `492 MB` | **`2.6× – 3.6×`** |
| **macOS CPU**（`M4 Max`） | Accelerate `AMX` | **`125 ms`** | `779 MB` | **`2.3×`** |
| **Linux CPU**（`i7-8700K`） | AVX2 `INT8` | **`436 ms`** | `427 MiB` | **`2.1× – 6.5×`**（内存降 **`7.7×`**） |

---

## 重构接口与快速部署

- **核心检索原语（[`RetrievalPrimitives`](agent/src/primitives/retrieval-primitives.ts)）**：提供无耦合 `grep / search / read / inspect` 与四档检索模式（`exact` / `fast` / `assist` / `agent`），按需支持 `--build-dense`。
- **多端交付入口**：`ar` CLI（`agent/bin/ar.ts`）、MCP 服务端（`ar mcp`）、本地 Web UI（`ar ui`）及 TypeScript SDK（`createRetrievalAgentSession()`）。

```bash
# 1. 安装依赖并编译本地原生模块（仅需 Node.js >= 22，用户侧零 Python 依赖）
cd agent && npm install && npm run build:native
# 按需编译稀疏加速后端：npm run build:sparse-cuda | build:sparse-cpu | build:sparse-macos
cd .. && cp .env.example .env    # 自行填写 AR_LLM_PROVIDER (anthropic_compat | openai_compat)、API Key、模型及可选 AR_EMBEDDING_URL

# 2. 运行单测验证并接入本地文档（入库、快照索引、--compile-wiki 均由纯 TS 执行）
cd agent && npm test
npm run ar -- add mydocs /path/to/docs --ext .md,.txt,.ts
npm run ar -- ingest mydocs                     # 默认 Dense-Free（按需加 --build-sparse / --build-dense / --compile-wiki）
npm run ar -- search "prompt cache" --col mydocs --mode fast --auto-read 3
npm run ar -- ask "PDE 校验如何工作？" --col mydocs --mode agent
npm run ar -- mcp --default-col mydocs           # 启动 MCP Server；或 `npm run ar -- ui` 启动 Web UI
```

> **说明**：用户侧安装、文档入库、快照构建、Entity Wiki 编译与全流程检索仅需 **Node.js ≥ 22**；Python（`uv sync`，见 [`src/agent_retrieval/README.md`](src/agent_retrieval/README.md)）仅保留给离线学术基准清洗（`ar-normalize`）、PyTorch 稀疏基线对标和画图脚本使用。

---

## Agent 总体架构与双层 RSI 自进化

```mermaid
flowchart LR
    Docs["本地文档 / 语料"] --> Ingest["入库与索引 (UTF-8 + BM25/稀疏 + 可选稠密/Wiki)"]
    Ingest <-->|"TS + C++ N-API"| Prim["RetrievalPrimitives (exact · fast · assist · agent)"]
    Prim --> Surfaces["多端入口 (ar CLI · MCP · Web UI · Agent 底座)"]
    Surfaces -->|"字节凭证 + 校验"| Ans["可溯源回答"]
    Ans -.->|"ar eval / 轨迹"| Outer["RSI 外环（F1–F5 归因 + 防过拟合 + Pareto 门禁）"]
    Outer -->|"失效聚类"| Inner["RSI 内环（ar evolve Harness 优化器）"]
    Inner --> Surfaces
```

- **外环 Outer Loop**（[`attribution.ts`](agent/src/evolution/attribution.ts)、[`pareto-gate.ts`](agent/src/evolution/pareto-gate.ts)）：自动归因失败模式（`F1–F5`）、执行防过拟合门禁并跨错题/护卫/Holdout 集筛选。
- **内环 Inner Loop**（[`reflector.ts`](agent/src/evolution/reflector.ts)、[`orchestrator.ts`](agent/src/evolution/orchestrator.ts)）：通过 `ar eval` / `ar evolve` 生成并验证可泛化的 Harness 改进。

---

## 文档导航与协议

[架构设计](docs/architecture.md) · [基准细节](docs/benchmarks.md) · [v3.6.6 上下文与降本报告](docs/v3_6_6_context_and_cost_optimization.md) · [v3.6.4 对齐与成本报告](docs/v3_6_4_all6_995q_parity_and_cache.md) · [配置说明](docs/configuration.md) · [模块化集成](docs/modular-integration.md) · [参考文献](docs/references-and-acknowledgments.md) · [MIT 协议](LICENSE)
