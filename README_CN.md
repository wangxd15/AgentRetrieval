<div align="center">

# AgentRetrieval

**面向多端便携部署的无稠密向量（Dense-Free）本地文档检索与 Agent 运行时**

[![Release](https://img.shields.io/badge/Release-v3.6.8-e11d48.svg)](#版本演进changelog)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Runtime](https://img.shields.io/badge/Runtime-Zero%20Python-0f766e.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

[English](README.md) | **简体中文**

</div>

---

## 为什么做 AgentRetrieval

**AgentRetrieval** 是一套以**“最小化固定离线资产投入（轻前处理、重后处理）”**为核心理念、面向**多端便携接入 AI Agent** 的 **Dense-Free（无稠密向量、无强制向量库）** 通用智能检索与推理框架。系统以无损 UTF-8 原文与轻量词法/稀疏索引（`BM25 + Learned Sparse + ripgrep + 按需可选单层 Entity Wiki`）取代高重建成本的稠密向量库和多层构图，结合 **轻量化本地检索引擎**、**横跨 Linux 与 macOS 的零 PyTorch 原生推理引擎**、**SHA-256 `ReadReceipt` 物理字节溯源**，以及 **双层反思进化闭环**。

- **轻前处理、重后处理（随基座模型演进自动增益）**：避免脆弱的 Embedding 模型绑定与高昂的写入期重编成本，将智能留在查询时多跳检索与多阶段检验（`PreDeliveryEvaluator` + `CleanContextFinalizer`）；离线索引保持模型无关，只需升级底座大模型即可直接抬升效果，**无需推倒重编索引**——这一思路与微软 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) 及 [Raw-RAG](https://arxiv.org/abs/2610.30755)（`89.93%`）在理念上**不谋而合**。
- **多端便携本地文档检索（默认 Dense-Free，同时支持可选 Embedding）**：通过 V3 模块化重构提供统一的 `ar` CLI、`MCP`、`Web UI` 与 TypeScript SDK，让各类终端或编码 Agent 开箱检索本地知识库；默认零向量库运行，亦按需通过 `--build-dense` 接入稠密向量（`llama.cpp` / `vLLM` / OpenAI 兼容接口）。
- **跨四平台零 PyTorch 原生稀疏推理**：轻量化进程内本地检索结合零 PyTorch 稀疏编码引擎，原生覆盖 **Linux NVIDIA CUDA (`sm_89`)**、**Linux AVX2 `INT8` CPU**、**macOS Apple M4 Max Metal FP16 GPU** 与 **macOS Accelerate AMX CPU**。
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
- **去过拟合后零调参直接涨点**：清理定制补丁后，未经任何调参的 `HERB`（`+5.45`）、`LongMemEval`（`+7.00pt`）、`WixQA`（`+1.97`）全部超越上一版本。

---

## 版本演进（Changelog）

| 版本 | 核心改动 | 精度（6 大基准） | 单次检索 / 单块编码 | 单题成本 |
| :--- | :--- | :--- | :--- | :--- |
| **`v3.6.8`** | 推理提速与降本优化（缓存安全动态推理路由与主语/多跳护栏） | 与 `v3.6.4` 相当（`750Q` `90.9%`，优于 `v2.2`） | `5–290 ms` / `3.65 ms` | **`$0.027`**（较 `v2.2 Terra` 降 **`47.9%`**、较 `v3.6.4` 降 **`47.3%`**、较 `v3.6.6` 降 **`20.7%`**；P50 提速 **`34.6%–39.0%`**） |
| **`v3.6.6`** | 上下文压缩与 Harness 优化 | 与 `v3.6.4` 相当（`/`） | `5–290 ms` / `3.65 ms` | **`$0.027`**（再降 **`43.7%`**） |
| **`v3.6.4`** | 去过拟合、零 Python 重构与缓存优化 | **`92.3%`**（4/6 SOTA） | `5–290 ms` / `3.65 ms` | **`$0.050`**（缓存降 **`49%`**） |
| **`v2.0–v2.2`** | 检索引擎重构、硬件加速与校验闭环 | `88.5%` | `5–290 ms`（512K `10–13 ms`）/ `3.65 ms` | **`$0.051`**（Token 最高降 `31%`） |
| **`v1.1`** | 初始 Dense-Free 检索基线 | `/` | `1.1–3.2 s` / `22.3 ms` | `/` |

- **`v3.6.8` 提速降本策略与收益**：通过 **Turn-0 问句复杂度前置分流**（常规查证用 `low`、多跳嵌套/穷举题用 `medium`）、**Settle 阶段动态分层验收**、**Pass-2 拒答反锚定单向升档兜底**与 **主语错配护栏**，在保持 Prompt Cache 前缀稳定命中（`71.6%`）的同时，输出 Token 较 `v3.6.4` 降低 **`21.1%`**（较 `v3.6.6` 降低 **`32.1%`**）、`>100K` 高价档触发减少 **`84.4%`**；在 `750Q` 配对评测（较 `v3.6.4`）上，`P85` 以下耗时全面大幅下降（P50 **`-34.6%`** 至 `84.7s`、P75 **`-20.2%`**、P85 **`-12.9%`**、Mean **`-18.7%`**），`P90 / P95 / P99`（`276.8s / 372.9s / 490.1s`，Max **`-16.1%`**）则维持近基线水准，原因是最难的尾部约 `18%` 题目按策略直通 `medium` 以保精度（`>P90` 中 `82.7%`、`>P95` 中 `92.1%` 为 `medium` 直通路由）；同提示词 `390Q` 较 `v3.6.6` 全分位点均实现加速（P50 **`-39.0%`**、Mean **`-28.7%`**、P90 **`-15.1%`**、P95 **`-13.4%`**、P99 **`-12.6%`**）。单题成本降至 **`$0.027`**（较 `v2.2 Terra` 降 **`47.9%`**、较 `v3.6.4` 降 **`47.3%`**、较 `v3.6.6` 再降 **`20.7%`**），精度与历史最优水准无显著差异（`750Q` `90.9%` vs. `92.7%`, `p=0.092`；6 库 LLM 均分 `91.3%` vs. `92.0%`）。

> *模型随可用接口先后使用 `GLM-5.3` → `GPT-6.1-Terra` → `Claude-Haiku-5.5`；`/` 表示口径未对齐；速度仅计本地检索与 GPU 单块编码耗时（不含网络响应）。*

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
    Ingest <-->|"本地引擎"| Prim["RetrievalPrimitives (exact · fast · assist · agent)"]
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

[架构设计](docs/architecture.md) · [配置说明](docs/configuration.md) · [模块化集成](docs/modular-integration.md) · [参考文献](docs/references-and-acknowledgments.md) · [MIT 协议](LICENSE)
