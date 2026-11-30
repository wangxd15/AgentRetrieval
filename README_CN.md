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

### 版本演进路线（`v1.1.0` -> `v2.1.0`）

| 版本号 | 定位 | 核心工程与性能突破 |
| :--- | :--- | :--- |
| **`v1.1.0`** | 基线架构 | 5 层 Dense-Free 混合检索引擎（`search_daemon.py`）、海马体实体 Wiki、`ReadReceipt` 核验（`630Q` 基线） |
| **`v1.2.0`** | 极速化与 `950Q` 验证 | `ARSPINV1` C++17 mmap 稀疏内核（`46.8x`）、Hoisted SAG2（512K 检索 `16.9x`）、批量预览与读取（压降 Token `19.5%–36.3%`）及 `950Q` 扩大验证 |
| **`v2.0.0`** | 原生 TS 重构 *(主版本)* | 进程内 TypeScript + C++17 `arspinv_napi.node`（`AR_SEARCH_ENGINE=auto\|ts\|python`），`5.4x–24.5x` 冷启动、`125/125` 分词与 SAG2 全等、`20/20` 512K Top-50 位一致、统一 `512` 字符预览与拒答护栏 |
| **`v2.1.0`** | 学习稀疏推理引擎 | 零 PyTorch C++/CUDA（`sm_89`）+ Linux CPU（`AVX2/FMA/F16C`）文档编码引擎，统一 C ABI（`sparse_cuda_engine.h`）与 `sparse_cuda_napi.node` 桥接（`v2.2.0` 将在同一 C ABI 上接入 macOS Apple Silicon MLX） |

### Token 消耗骤降、512K 检索加速与原生 TS 提速全景（`v1.1.0` -> `v2.0.0`）

<p align="center">
  <img src="docs/assets/v11_vs_v20_efficiency_speedup.svg" alt="AgentRetrieval v1.1.0 to v2.0.0 Token Efficiency and Runtime Speedup" width="100%"/>
</p>

<details>
<summary><strong>点击展开 `630Q`（`v1.1.0` vs. `v1.2.0 / v2.0.0`）严格同题对照表与 `950Q` 延迟分解表</strong></summary>

#### 表 1：`v1.1.0` vs. `v1.2.0 / v2.0.0` 同题同集对照（严格相同 `630` 题，`gpt-6.1-terra`）

| 基准 (`630Q` 切片) | `n` | 核心指标 | `v1.1.0` | `v1.2.0 / v2.0.0` | Gate-A / OffLLM | 平均 Token 变化 | 检索与启动提速 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **EnterpriseRAG-512K** | `150` | Official Overall | `86.97` | `82.70` | `88.67%` / `87.33%` | `132,673 -> 88,429` (**`-33.3%`**) | SearchDaemon `65.3s -> 13.54s` (**`4.82x`**)，`ARSPINV1` `46.8x` |
| **LoCoMo** *(refined)* | `100` | Cat 1–4 J-Score | `95.65` | `91.30` | `94.00%` / `92.75%` | `83,160 -> 62,190` (**`-25.2%`**) | `v2.0.0` TS 冷启动 **`24.47x`** |
| **HERB** | `100` | Content Quality | `75.74` | **`76.69`** (`+0.95`) | **`91.00%`** (`+3.0pp`) | `159,338 -> 113,705` (**`-28.6%`**) | Search `7.0s -> 6.54s` |
| **WixQA** | `100` | CorpusMap Quality | `68.79` | **`71.88`** (`+3.09`) | **`72.00%`** (`+7.0pp`) / `86.0%` | `95,280 -> 76,664` (**`-19.5%`**) | Search `5.7s -> 6.22s` |
| **LongMemEval-S** | `100` | Official Acc | `88.00` | `87.00` | **`86.00%`** (`+1.0pp`) | `81,204 -> 60,121` (**`-26.0%`**) | Search `7.4s -> 6.28s` (**`-15.1%`**) |
| **MuSiQue** *(实跑 `v2.0.0` TS)* | `80` | Answer F1 *(EM)* | `79.93` | `77.35` (`69.35`) | **`86.25%`** (`SupF1 75.01`) | `107,120 -> 75,823` (**`-29.2%`**) | **`5.36x`** 启动、**`5.74x`** 稳态查询（每题 Daemon 仅 `3.52s`） |

#### 950Q 端到端延迟解剖（`Avg / P50 / P95 / P99`）

| 基准 (`n`) | 离线 Wiki | Avg | P50 | P95 | P99 | SearchDaemon (`BM25+Sparse+rg+JEV`) | Agent LLM + Read + Audit | 平均 Token | 合规率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuSiQue** (`n=150`, TS) | `0` Wiki | `40.2s` | `35.2s` | `85.4s` | `114.4s` | **`3.50s` (`8.7%`)** | `36.7s` (`91.3%`) | `75,095` | `100.0%` |
| **LoCoMo** (`n=150`) | 实体 Wiki | `38.7s` | `29.8s` | `77.7s` | `126.6s` | `4.94s` (`12.8%`) | `33.7s` (`87.2%`) | `65,437` | `100.0%` |
| **LongMemEval-S** (`n=150`) | `0` Wiki | `40.3s` | `34.2s` | `85.7s` | `125.2s` | `6.44s` (`16.0%`) | `33.9s` (`84.0%`) | `60,157` | `98.7%` |
| **WixQA** (`n=150`) | 实体 Wiki | `61.3s` | `61.2s` | `102.4s` | `127.5s` | `6.36s` (`10.4%`) | `55.0s` (`89.6%`) | `79,715` | `100.0%` |
| **HERB** (`n=150`) | 实体 Wiki | `70.0s` | `64.0s` | `120.8s` | `144.3s` | `6.60s` (`9.4%`) | `63.4s` (`90.6%`) | `110,704` | `100.0%` |
| **EnterpriseRAG-512K** (`n=200`) | `0` Wiki (`111 万`块) | `58.4s` | `44.2s` | `129.2s` | `218.2s` | **`13.42s` (`23.0%`)** | `45.0s` (`77.0%`) | `84,504` | `100.0%` |

</details>

### 跨系统延迟（`P50 / P95 / P99`）、Token 成本对比与“通用 Agent vs. 专项 Skills”思考

<p align="center">
  <img src="docs/assets/cross_system_cost_latency_comparison.svg" alt="Cross-System Cumulative Tokens and P50 P95 P99 Tail Latency Comparison" width="100%"/>
</p>

- **工程体验 vs. 学术口径（全生命周期对比，`—` 表示未披露）**：针对 52 个记忆系统的调研（[`arXiv:2608.15008`](https://arxiv.org/html/2608.15008)）显示，100% 报告了准确率但仅 **21%** 披露了效率指标，且极少系统公开 `P95/P99` 长尾与跨轮累计 Token（许多“几千 Token / 1–2 秒”口径仅统计最终回答上下文，却将大量计算转嫁给离线入库——如 `EverMemOS` 建库消耗 `942K Tokens/长对话` 约为原文 `60` 倍，`CorpusMap` 构建成本最高达 `$4,732`）。在累计 Query Token 口径下，我方 `v1.2.0 / v2.0.0` 在 `EnterpriseRAG` 上优于 `CorpusMap`（`84.5K` vs. `88.1K` 且 **`0` 离线 Wiki**），在 `HERB` 上省出 **`4.5 倍`** Token（`110.7K` vs. `494.7K`）；在多跳 `MuSiQue` 上我方端到端 `40.2s`（本地 Daemon 仅 `3.5s`、`36.7s` 为上游大模型多轮思考 RTT）也完全处于开源多跳 Agentic 架构的真实区间（`PRISMA 20.8s`、`LLM-Wiki 27.1s`、`HippoRAG 2 38.2s`、`RAPTOR 40.2s`、`LightRAG 51.3s`）。
- **核心检索耗时分布与网络/API 提速空间（阿姆达尔定律解剖）**：将端到端响应拆解为三层后可见——① **纯本地检索与启动**（`v2.0.0` TS + `ARSPINV1` 在 MuSiQue/LoCoMo 仅 `75–78 ms`、512K 本地检索仅 `1.13 s`）；② **本地 `SearchDaemon` 总计（含远程 JEV 重排）**（MuSiQue `3.50 s / 8.7%`、LoCoMo/HERB/WixQA/LME `4.94–6.60 s / 9.4%–16.0%`、512K `13.42 s / 23.0%`）；③ **上游大模型思考与 API 网络 RTT 占据全链路高达 `77.0%–91.3%`**。正因本地数据处理和检索优化已不再是主要卡点，多轮中转网络延迟（`950Q` 期间约 `8–11s/轮`）在端到端及 `P95/P99` 长尾中掩盖了部分微观提速——当按 `v1.1.0` 较快 API 响应速率（`3.8s/轮`）归一化折算，512K 端到端平均耗时可压缩 **`-70.5%`（`86.1s -> 25.4s`，`3.38×` 加速）**。这意味着后续只要切换低延迟直连 API 或本地大模型 + 本地重排器，端到端均速与 `P95/P99` 长尾仍有极其可观的进一步下降空间。
- **单一通用 Agent 的真实难点所在**：六大基准的数据形态、证据拓扑与答案格式差异极大；即便检索端已将核心证据召回至 **`94%–100%`**，通用推理模型仍会在不同题型上暴露出典型推理缺陷——例如**明明已找到原文证据却过于保守地错误拒答（False Abstention）**、部分证据匹配却答偏，或 `3–4` 跳桥接 / `40+` 异构协作碎片遗漏。
- **工程取舍与下一步演进（通用底座 + 场景化 Skills + 分级路由）**：若针对单一基准编写强微调提示词往往能进一步拔高单榜得分；但为避免过拟合、验证框架通用性，本仓库坚持**六大基准共用同一套通用 Harness 与提示词（`AGENTS.md`）**，依然在全部 6 个数据集上达到了接近或超越开源 SOTA 的综合水准。面向实际业务落地，最佳实践正是在本套**字节锚定通用底座**之上，按题型挂载模块化 **Skills**（如多跳证据链校验、跨时间线对账、宽扇出枚举）并引入分级路径（`Fast Path -> Adaptive Path -> Deep Agent`），以实现准确率、延迟与成本的帕累托最优。

<details>
<summary><strong>点击展开跨系统累计 Token 与 Avg / P50 / P95 / P99 延迟对照表（<code>—</code> 表示论文/仓库未公布）</strong></summary>

*注：以下仅作工程量级参考——各系统运行硬件、LLM 底座（`GPT-4.1-mini`、`GPT-4o`、`GPT-5.5`、`gpt-6.1-terra`）、API 中转耗时与数据切分并不一致。*

| 系统 / 论文 | 基准数据集 | 累计 Query Tokens | 离线构建开销 | Avg / P50 延迟 | P95 | P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AgentRetrieval `v2.0 TS` (我方)** | `MuSiQue` (`n=150`) | **`75.1K`** *(`-29.9%` vs `v1.1`)* | `0` LLM Wiki | `40.2s` / `35.2s` *(`3.5s` Daemon)* | `85.4s` | `114.4s` |
| **PRISMA** (`arXiv:2601.05465`) | `MuSiQue` | — | `0` 图构建 | `20.8s` *(三级检索)* / — | — | — |
| **LLM-Wiki** / **HippoRAG 2** / **RAPTOR** / **LightRAG** | `MuSiQue` | — | 图 / 树构建 | `27.1s` / `38.2s` / `40.2s` / `51.3s` | — | — |
| **ReadAgent** / **JERR** (`EMNLP'25`) | `MuSiQue LR` | `80.0K` / `44.3K–98.5K` | `—` / 图构建 | — | — | — |
| **AgentRetrieval `v1.2` (我方)** | `EnterpriseRAG-512K` | **`84.5K`** *(`-36.3%` vs `v1.1`)* | `0` LLM Wiki | `58.4s` / `44.2s` *(`13.4s` Daemon)* | **`129.2s`** *(`-41.5%`)* | `218.2s` |
| **CorpusMap (`GPT-5.5`)** | `EnterpriseRAG` / `WixQA` / `HERB` | `88.1K` / `74.5K` / `494.7K` | 最高 `$4,732` *(或 GLiNER)* | — | — | — |
| **AgentRetrieval `v1.2` (我方)** | `HERB` / `WixQA` (`n=150`) | **`110.7K`** / `79.7K` | 分区实体 Wiki | `64.0s` / `61.2s` *(P50)* | `120.8s` / `102.4s` | `144.3s` / `127.5s` |
| **AgentRetrieval `v1.2` (我方)** | `LoCoMo` (`n=150`) | `65.4K` *(`-21.3%` vs `v1.1`)* | 分区实体 Wiki | `38.7s` / `29.8s` *(`4.9s` Daemon)* | `77.7s` | `126.6s` |
| **EverOS** *(Agentic / EverMemOS)* | `LoCoMo` | `—` *(仅终答 `6.7K`)* | `942K / 对话` *(`~60x` 原文)* | `—` / `6.7s` *(仅检索 `4–15s`)* | — | — |
| **Linger** | `LoCoMo` | — | 多页面 Wiki 写入维护 | — | — | — |
| **Mem0** / **ContextFact-E** / **LangMem** | `LoCoMo` | `—` *(Mem0 终答 `7.0K`)* | 离线记忆抽取 | `0.71s` / `1.45s` / `18.0s` *(P50)* | `1.44s` / `1.90s` / `59.8s` | — |

</details>

### 扩展 `950` 题全量实测 vs. 开源及闭源 SOTA（`v1.2.0 / v2.0.0`）

扩题未重编任何额外离线 Wiki（`LoCoMo`、`HERB`、`WixQA`、`LongMemEval-S` 为严格未见新题；`MuSiQue 150Q` 在 `AR_SEARCH_ENGINE=ts` 上实跑验证）：

| 基准测试集 | 评测集规模 | 官方核心指标 | Ours (`950Q`, `Dense-Free`) | 开源基线（5+ 论文 / 仓库） | 闭源 / 论文参考 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=200` (`512K` docs) | **Official Overall** | **83.28** *(OffLLM `87.50%`, Pass `89.00%`)* | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` *(Dense+KG)* · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · codos.ai `92.64` · [HydraDB](https://hydradb.com) `88.70` · OpenAI File Search `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=150` -> `146` *(refined)* | **Cat 1–4 J-Score** | **89.11** *(All-5 `91.10%`; `dial481` `88.24`)* | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.61` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` · [MemGPT](https://github.com/letta-ai/letta) `74.00` · [Mem0ᵍ](https://github.com/mem0ai/mem0) `68.40` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · [A-MEM](https://arxiv.org/abs/2502.12110) `48.40` *(人类参考 `87.90`)* |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=150` (`全未见`) | **Content Quality** | **77.36** *(Pass `90.67%`, Nugget `90.31%`)* | [HERB 官方仓库](https://github.com/SalesforceAIResearch/HERB) *(GPT-4o ReAct `32.96`)* | Gemini-2.5-Flash Long-Ctx `76.55` · [CorpusMap Top](https://arxiv.org/abs/2609.37226) `69.97` · Oracle `66.90` · CM (`5.5`) `64.37` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=150` (`全未见`) | **LLM Judge / Factuality** | **89.33%** *(Exp `95.77%`, Sim `83.54%`)* | `BM25+GPT-4o` `83.0` (`Exp`) / `76.0` (`Sim`) · `BM25+Claude-3.7` `80.0` / `74.0` | `E5+GPT-4o` `85.0` (`Exp`) / `77.0` (`Sim`) · [CM (Sol)](https://arxiv.org/abs/2609.37226) `72.78` · CM (`5.5`) `70.68` · Raw `67.51` |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** | `n=150` (`全未见`) | **Overall Accuracy** | **88.00%** *(Pass `86.67%`, Disc `100%`)* | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mem0](https://github.com/mem0ai/mem0) `94.40%` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.00%` · [Mastra OM](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle GPT-4o `82.4%` · Full-Ctx GPT-4o `60.2%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=150` (`dev`, TS 引擎) | **Answer F1** *(EM / Acc)* | **71.40** *(`60.83` / `82.00%`)* | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` *(`63.40`)* · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` · [RAPTOR](https://github.com/parthsarthi03/raptor) `52.20` | `80Q dev` 切片：`77.35 F1 / 69.35 EM / 86.25% Acc` *(`150Q` Rec `96.46%`)* |

> **评测范围与对比口径声明（仅供参考，不具备权威榜单可比性）**：外部基线多采用**全量数据集**与不同底座模型（`GPT-4.1-mini`、`GPT-4o`、`GPT-5.5` 等），而我方受限于预算采用 **`gpt-6.1-terra`** 在 **`950` 题随机抽样集**（EnterpriseRAG `n=200/500`，其余 5 项各 `n=150`）评测。`WixQA`（`71` 题 ExpertWritten + `79` 题 Simulated）中 **`89.33%`**（`95.77%` Exp / `83.54%` Sim）为二元 LLM Judge，论文汇报 `1–5` 分连续 Factuality（我方 `CorpusMap Quality` 为 `71.68`）。`LoCoMo` 清洗后 `146` 题为 `89.11` Cat 1–4 / `91.10%` All-5，**全 `950` 题实现 `0` 次长上下文压缩丢桥证据**。

完整子类目拆解、典型失败案例如 `LocalWindow` 默认关闭消融详情见 [docs/benchmarks.md](docs/benchmarks.md)。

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
