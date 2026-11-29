<div align="center">

# AgentRetrieval

**面向全场景的无稠密向量（Dense-Free）、字节指针锚定通用智能检索框架**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Retrieval](https://img.shields.io/badge/Retrieval-Dense--Free%20%7C%20No%20Vector%20DB-0284c7.svg)](docs/architecture.md)

[English](README.md) | **简体中文**

</div>

---

**AgentRetrieval** 是一套面向生产环境的 **Dense-Free（无稠密向量、无向量数据库）** 通用智能检索与推理框架。系统仅用**一套通用 Agent 架构**横跨 `51.2` 万篇企业大库、超长周期个人记忆、异构多源企业协作与多跳复杂问答，在多个开源基线上取得领先，同时也如实呈现与头部闭源/稠密系统之间的客观差距。

> **核心设计哲学：轻前处理、重后处理 —— 解耦数据索引与模型推理（Future-Proof Architecture）**  
> 传统重前处理方案（如重型多层 GraphRAG 或定制化 Dense 索引）将系统的能力上限锁死在了建库瞬间的模型水平上——一旦底座模型迭代，全量重算向量或重编知识图谱的沉没成本极高。  
> 与微软 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) 将语义理解延迟至查询期的思路一脉相承，本项目坚持 **“轻前处理（稀疏/词法索引 + 可选单层字节锚定 Entity Wiki）+ 重后处理（通用 Agent 多轮推理检索）”** 范式：离线建库保持极低成本与模型无关性，在线检索充分释放 Test-time Compute 潜力。**随着通用大模型持续迭代升级，只需直接更换更强的底座模型，整个检索架构的效果即可同步迭代提升，无需对前处理流程或全库索引进行重新编译。**

### 为什么选择 Dense-Free？（架构权衡、硬件占用与数据处理逻辑）
- **本地优先与消费级硬件可跑**：纯 CPU `BM25` 模式**无需任何 GPU** 即可本地开跑，方便 Agent 直接轻量调用；即使开启 [`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) 混合检索，在单张消费级 **RTX 4070** 上完成 `EnterpriseRAG-Bench` **`511,958` 篇文档（`1,109,912` 个切片）**的全量稀疏向量编码 `neural_sparse.zvec`（`1.75 GiB`）仅耗时 **`1.86 小时`**（`165.7 chunks/s`），配合 CPU 侧 `bm25.zvec`（`6.12 GiB` / `3.12 h`）与纯正文 `term_stats.sqlite`（`9.33 GiB` / `2.89 h`），彻底省去外置 ANN 向量数据库（`Qdrant`/`Milvus`/`Vespa`）与 Embedding 集群运维成本。
- **轻前处理、重后处理（随底座模型升级持续受益）**：与其把检索上限锁死在静态 Dense Embedding 或多层有损递归摘要里，我们将前处理尽量做轻——超大规模或纯文本库（`EnterpriseRAG-512K`、`LongMemEval-S`、`MuSiQue`）采用 **`0` 离线 Wiki 编译**；仅在实体别名混淆严重的对话/协作库（`LoCoMo`、`HERB`、`WixQA`）构建单层分区隔离的 **Entity Resolution** 旁路实体卡（锚定精确字节偏移，核心目的是消歧而非取代原文）。检索理解重心放在**查询期多步检索、语义重排与核验**上，意味着未来只需替换更强的推理模型即可直接抬升整套框架表现，无需推倒重建索引。
- **物理字节指针实锤与统一通用 Harness**：全基准共用同一套工具面、提示词与 SHA-256 `ReadReceipt` 核验门禁，杜绝针对单个数据集魔改分支 Agent。

核心组成：
1. **常驻热启动 5 层 Dense-Free 检索引擎**（[`search_daemon.py`](src/agent_retrieval/daemon/search_daemon.py)）：融合 `BM25` + `OpenSearch Neural Sparse` + `ripgrep` 正则锚定（以及可选开启的类 LogicalRAG CNF `LocalWindow` 滑窗布尔过滤，生产自治模式默认关闭，可通过 `--enable-local-window` 启用）+ 纯正文语料词频统计（`term_stats.sqlite`）+ `SORT_ONLY` 语义重排（`jev-1.14.0`）。
2. **无损海马体实体 Wiki 编译器与事件账本**（[`hippocampal_compiler.py`](src/agent_retrieval/compiler/hippocampal_compiler.py) + [`enrich_v11.py`](src/agent_retrieval/compiler/enrich_v11.py)）：分区隔离的实体卡、标准 10 字段元数据、死胡同路径追踪及锚定 UTF-8 精确字节坐标的 SQLite `kg_events` 时序账本。
3. **字节级精确空间存储与防伪回执**（[`sqlite-spatial-snapshot.ts`](agent/src/storage/sqlite-spatial-snapshot.ts)）：依托 SQLite WAL + 连续 `raw_utf8.bin` `pread` 半开切片，签发 SHA-256 `ReadReceipt` 与 `[doc_id#Lstart-Lend]` 精确行号坐标。
4. **纯文件渐进披露 Harness 与交卷审计**（[`retrieval-harness.ts`](agent/.pi/extensions/retrieval-harness.ts) + [`AGENTS.md`](agent/AGENTS.md)）：`srch_N.md` 展示零数值打分的完整候选概览；交卷前由物理 `ReadReceipt` 核验与无状态 [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts) 进行独立终审。

---

## 六大基准 vs. 开源及闭源 SOTA 实测对比

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval vs Open-Source and Closed SOTA Baselines" width="100%"/>
</p>

下表均按各基准**官方评测指标**统计（统一评测模型与运行配置：**OpenAI `gpt-6.1-terra`** + `adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`，未见新题抽样种子 `seed=20261127`；`LoCoMo`、`HERB`、`WixQA`、`LongMemEval-S` 为严格 **`n=100` 全未见 `holdout` / `holdout+test` 新题**，与历史 `dev` 调优 `0` 重叠；`EnterpriseRAG-Bench` 为 **511,958 篇全量 `150` 题**；`MuSiQue` 为 `n=80`）：

| 基准测试集 | 评测集规模 | 官方核心指标 | Ours (`Dense-Free`) | 开源基线（5+ 论文 / 仓库） | 闭源 / 论文参考 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=150` (`512K` docs) | **Official Overall** | **86.97** | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` *(Dense+KG)* · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · codos.ai `92.64` · [HydraDB](https://hydradb.com) `88.70` · OpenAI File Search `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=100` (`全未见`) | **Cat 1–4 J-Score** | **95.65** | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.61` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` · [MemGPT/Letta](https://github.com/letta-ai/letta) `74.00` · [Mem0ᵍ](https://github.com/mem0ai/mem0) `68.40` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · [A-MEM](https://arxiv.org/abs/2502.12110) `48.40` *(人类参考 `87.90`)* |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=100` (`全未见`) | **Content Quality** | **75.74** | [HERB 官方仓库](https://github.com/SalesforceAIResearch/HERB) *(GPT-4o ReAct 全题型均值 `32.96`)* | Gemini-2.5-Flash Long-Ctx `76.55` · [CorpusMap Top](https://arxiv.org/abs/2609.37226) `69.97` · Oracle `66.90` · CM (`GPT-5.5`) `64.37` · Raw (`GPT-5.5`) `62.31` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=100` (`全未见`) | **LLM Judge / Factuality** | **87.00%** *(Exp `95.12%`, Sim `81.36%`)* | `BM25+GPT-4o` `83.0` (`Exp`) / `76.0` (`Sim`) · `BM25+Claude-3.7` `80.0` (`Exp`) / `74.0` (`Sim`) | `E5+GPT-4o` `85.0` (`Exp`) / `77.0` (`Sim`) · [CM (Sol)](https://arxiv.org/abs/2609.37226) `72.78` · CM (`GPT-5.5`) `70.68` · Raw (`5.5`) `67.51` *(`WixQA-79`)* |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** | `n=100` (`全未见`) | **Overall Accuracy** | **88.00%** | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mem0](https://github.com/mem0ai/mem0) `94.40%` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.00%` · [Mastra OM](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle GPT-4o `82.4%` · Full-Ctx GPT-4o `60.2%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=80` (`dev`) | **Answer F1** *(EM)* | **79.93** *(`70.97`)* | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` *(`63.40`)* · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` *(`55.00`)* · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` *(`51.40`)* · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` *(`48.20`)* · [RAPTOR](https://github.com/parthsarthi03/raptor) `52.20` *(`44.20`)* | Agentic SAG2 `R@10 95.39%` *(vs 我方发现召回 `97.45%`)* |

> **评测范围与对比口径声明（仅供参考，不具备严格可比性与权威排名效力）**：表中对比结果存在**数据规模/划分切片**与**推理/裁判底座模型**双重客观差异。一方面，外部开源/闭源基线通常在**各基准全量数据集**或特定子集（如 `WixQA-ExpertWritten`、`WixQA-Simulated` 与 `WixQA-79`）上评测，而受限于 API 与 Token 成本，我们仅在**随机抽样切片**上完成测试（EnterpriseRAG-Bench `n=150/500`，LoCoMo/HERB/WixQA/LongMemEval-S 各随机抽样 `n=100` 全未见新题，MuSiQue `n=80`）；另一方面，**模型底座并不同一**——我方采用 **OpenAI `gpt-6.1-terra`**，而 `EverOS`、`Mem0`、`WixQA`、`LongMemEval`、`CorpusMap` 等公开基线与论文多采用 **`GPT-4.1-mini`、`GPT-4o`、`GPT-4o-mini` 或 `GPT-5.5`** 等不同模型。此外，`WixQA`（`41` 题 ExpertWritten + `59` 题 Simulated 未见样本，文档发现召回 `95.0%` / 阅读召回 `89.0%`）我方 **`87.00%`**（`Exp 95.12%`、`Sim 81.36%`）为 **二元 LLM-as-a-Judge（`CORRECT`/`WRONG`）** 准确率，而 `WixQA`（`arXiv:2505.08643`）与 `CorpusMap`（`arXiv:2609.37226`）汇报的是 **1–5 分制归一化连续 LLM Factuality（`0–100`）**。因此，**本对比表格仅供工程参考，不具备权威榜单排名的直接对比效力**；作为单一通用 **Dense-Free** 方案，我们在多项基准上仍落后于头部 Dense/KG 系统（[PipesHub](https://github.com/pipeshub-ai/pipeshub-ai)、[Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard)、[HydraDB](https://hydradb.com)、[Hindsight](https://github.com/vectorize-io/hindsight)、[Mem0](https://github.com/mem0ai/mem0)、[Zep](https://arxiv.org/abs/2501.13956)）。

### 方案取舍、延迟解剖（P50 / P95 / P99）与典型短板案例

1. **端到端响应延迟分布与瓶颈拆解**（`gpt-6.1-terra`、`adaptive_hybrid` + `jev-1.14.0`）：

| 基准 (`n`) | 离线 Wiki | Avg | P50 | P95 | P99 | SearchDaemon (`BM25+Sparse+rg+JEV`) | Agent LLM + Read + Audit | 平均 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LoCoMo** (`n=100`) | 实体 Wiki | `19.1s` | `16.4s` | `33.2s` | `40.0s` | `4.7s` (`24.8%`) | **`14.4s` (`75.2%`)** | `83,160` |
| **LongMemEval-S** (`n=100`) | `0` Wiki | `23.3s` | `20.4s` | `37.6s` | `57.1s` | `7.4s` (`31.7%`) | **`15.9s` (`68.3%`)** | `81,204` |
| **WixQA** (`n=100`) | 实体 Wiki | `27.7s` | `26.7s` | `41.7s` | `50.4s` | `5.7s` (`20.5%`) | **`22.0s` (`79.5%`)** | `95,280` |
| **HERB** (`n=100`) | 实体 Wiki | `36.1s` | `32.6s` | `59.4s` | `71.4s` | `7.0s` (`19.5%`) | **`29.1s` (`80.5%`)** | `159,339` |
| **EnterpriseRAG-512K** (`n=150`) | `0` Wiki (`111 万`块) | `95.3s` | `74.2s` | `220.7s` | `274.5s` | **`65.3s` (`68.5%`)** | `30.0s` (`31.5%`) | `133,104` |

   - **延迟瓶颈究竟在哪？** 在 `<=1 万` 篇语料上，本地 `SearchDaemon`（含 `JEV`）每题总计仅耗时 **`4.7s–7.4s`**，**`68%–81%` 的时间消耗在多轮 Agent 大模型响应、网络 RTT 与交卷核验上**；而到了 `51.2 万` 篇（`111 万`块）规模，瓶颈**反转为 `SearchDaemon`（`65.3s` / 占比 `68.5%`）**，主要来自 `9.3 GiB` `term_stats.sqlite` `SAG2` 共现扩词、`Zvec` 扫描及两轮 `jev-1.14.0` HTTP 重排——这也是后续通过内存分片与本地小重排器压低延迟的首要优化抓手。

2. **Dense-Free 仍难以攻克的典型失败场景（真实案例透视）**：
   - **企业内部黑话与“零词面重叠”同义改写（`EnterpriseRAG-512K`）**：例如 **`qst_0267`** 提问“*preventing switching to a slower attention implementation due to temporary scratch memory growth*”，而原始技术文档通篇使用的是工程黑话 **`per-pool workspace "watermark"`** 与 **`paged-attn kernel fallback`**；又如 **`qst_0184`** 问“*isolated network*”，而邮件里写的是“*private hosting architecture review*”。在没有 Dense 语义近邻向量时，词法与 `105k` 词表 Sparse 仍会漏召此类黑话改写。
   - **高相似旗标/标识符碰撞（`EnterpriseRAG-512K`）**：例如 **`qst_0207`** 询问工具调用开关名但问句未给出标识串，检索被字面更像的旧流式旗标 `ff_obs_streaming` 吸引，遗漏真正的 `obs.route_tags_tool_calls`。
   - **隐式跨会话时间计算与超宽扇出枚举**：`LongMemEval-S` 中 `temporal-reasoning`（`77.8%`）在缺乏离线时间图谱时仍落后于 `Hindsight`/`Zep`；`HERB` 单题证据分散在 `40+` 条 Slack/PR 中，偶发触及单题 `96 KiB` 读取预算上限。

3. **`LocalWindow` 控制变量消融与默认关闭（Opt-in）工程决策**：
   - 在 `EnterpriseRAG-512K`（`n=150`）受控消融对比中，于 `PRODUCTION_AUTONOMOUS_CONFIG` 将 `LocalWindow` 默认设为 `OFF`（`disableLocalWindow: true`）后，Gate-A 通过率维持在 `92.00%`（`138/150`），阅读文档召回率（Read Recall）从 `91.66%` 提升至 `92.61%`（`+0.95 pp`），发现召回率（Disc Recall）从 `92.90%` 提升至 `93.26%`，且彻底消除了 `F3_PRUNED_EARLY`（`2 -> 0`）；而 `Official Overall`（`85.20` vs. `86.97`）的小幅差异主要源自从未触发 `LocalWindow` 的题目本身的综合表达与裁判波动。
   - 需要明确指出的是，该结论**并不否定** [LogicalRAG](https://arxiv.org/abs/2605.27123) 的 LLM 驱动布尔逻辑检索方向：在本项目已有的强混合栈（`BM25 + Neural Sparse + ripgrep + JEV`）之上，无条件将未充分收敛的宽泛 CNF 滑窗命中直接送入 RRF 融合反而会引入排序噪声。因此新版框架将其作为**默认关闭的可选增强（Opt-in）**，完整保留升级后的 CNF `LocalWindow` 模块（`must_cooccur_groups`、Wiki 别名桥接、Quorum 回退与 `[LocalWindow Explain]`），可通过 `--enable-local-window` 按需开启并用于后续收敛门控预过滤优化。

完整子类目拆解、延迟数据与 CLI 复现指令请见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## 系统架构与运行时工具面概览

```mermaid
flowchart LR
    Docs["归一化语料 (JSONL)"] --> Comp["海马体实体 Wiki 编译器与 v1.1 元数据增强 (Python)"]
    Comp --> Store["字节空间存储与索引构建 (SQLite WAL + kg_events + raw_utf8.bin + Zvec + rg)"]
    Store <-->|"stdio JSON-RPC v1.5.0"| Daemon["常驻热启动 Dense-Free 检索引擎 (BM25 + Sparse + rg + JEV)"]
    Daemon <-->|"srch_N.md 清单"| Harness["通用 Agent Harness (TS / Pi SDK + AGENTS.md)"]
    Store -->|"UTF-8 Pread + SHA-256 ReadReceipt"| Harness
    Harness -->|"0 tool_calls"| Gate["交卷校验 (ReadReceipt + PreDeliveryEvaluator)"]
    Gate -->|"REVISE"| Harness
    Gate -->|"PASS"| Ans["带原文坐标实锤的最终答案"]
```

### Agent 工具面与两层交卷门禁
- **`bm25_search`**：多条件异步检索漏斗，支持内联传入 `confirmed_facts` / `missing_gaps` 状态字段；将无打分的完整候选概览与 `~360` 字符共现窗口溢写到 `search_results/srch_N.md`。
- **`read_node`**：从 `raw_utf8.bin` 执行 UTF-8 精确字节 `pread`（原文默认 `8 KiB`、旁路 Wiki 卡默认 `32 KiB`），返回 `[doc_id#Lstart-Lend]` 行号坐标与 SHA-256 `ReadReceipt`。
- **`read` 与 `compute_helper`**：渐进阅读 `search_results/srch_N.md` 候选清单，并调用确定性日期差/日期偏移/事件排序/数学计算器（`date_diff`、`date_offset`、`sort_events`、`eval_math`）。
- **`query_entity_ledger`** *(编译实体 Wiki / `kg_events` 时自动启用)*：直接在 SQLite 账本上检索锚定原文字节偏移量的规范实体时序事件。
- **两层交卷守卫 (`agent_before_settle`)**：第 1 层确定性校验 `ReadReceipt` 覆盖度并禁止仅凭派生 `wiki_*` 卡直接交卷；第 2 层调用无状态 [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts)（至多 1 轮 `REVISE`）核对 `[Cited Lines]` 实锤片段。

架构细则与契约边界见 [docs/architecture.md](docs/architecture.md)。

---

## 快速开始

### 环境依赖
- **Python**: `3.12`（推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理环境）
- **Node.js**: `>= 22.0`（原生支持 `--experimental-strip-types` 与内置 `node:sqlite`）
- **系统命令行工具**: `PATH` 中需安装 [`ripgrep` (`rg`)](https://github.com/BurntSushi/ripgrep)
- **可选增强组件**：本地 [`opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) 模型权重（`AR_SPARSE_MODEL_DIR`）用于开启 `adaptive_hybrid`；以及 `AR_JEV_API_KEY` 用于开启 `jev-1.14.0` `SORT_ONLY` 重排。

### 1. 安装依赖并配置 `.env`

```bash
uv sync
cd agent && npm install && cd ..
cp .env.example .env
# 编辑 .env 填入 AR_OPENAI_API_KEY（或 OPENAI_API_KEY）、AR_OPENAI_BASE_URL、AR_OPENAI_MODEL
```

| 运行模式 | 所需环境变量 | 检索配置参数 | 硬件要求 |
| :--- | :--- | :--- | :--- |
| **纯 CPU BM25 模式** *(零门槛起步)* | `AR_OPENAI_API_KEY`、`AR_OPENAI_BASE_URL`、`AR_OPENAI_MODEL` | `--lexical-profile statistical_bm25_v1` | 纯 CPU 即可 |
| **全量自适应混合模式** *(推荐)* | `+ AR_SPARSE_MODEL_DIR` + `--build-sparse` | `--lexical-profile adaptive_hybrid` | CUDA GPU 或 CPU |
| **自适应混合 + JEV 语义重排** | `+ AR_JEV_API_KEY`（或 `AR_JEV_KEY_FILE`） | `+ --enable-jev-rerank` | GPU/CPU + JEV API |

完整变量说明与预算控制详见 [`.env.example`](.env.example) 与 [docs/configuration.md](docs/configuration.md)。

#### 下载 Learned Sparse 稀疏编码模型 *(可选，开启 `adaptive_hybrid` 必需)*

若仅使用纯 CPU BM25 模式（`--lexical-profile statistical_bm25_v1`），无需下载任何本地权重即可直接运行。如需开启 **`adaptive_hybrid`** 或 **`neural_sparse_opensearch_v1`**，请下载 [`opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) 至代码默认自动探测路径 `./models/opensearch-neural-sparse-encoding-multilingual-v1`：

```bash
# 方式一（推荐）：使用 .venv 内置 Hugging Face CLI 下载（国内可加 HF_ENDPOINT=https://hf-mirror.com）
.venv/bin/hf download opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
  --local-dir ./models/opensearch-neural-sparse-encoding-multilingual-v1

# 方式二：Git LFS 克隆
# git lfs install && git clone https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
#   ./models/opensearch-neural-sparse-encoding-multilingual-v1
```

若存放在其他目录，请在 `.env` 中配置 `AR_SPARSE_MODEL_DIR=/path/to/opensearch-neural-sparse-encoding-multilingual-v1`，并在运行 `snapshot_indexer` 时追加 `--build-sparse`。

### 2. 运行全量单元测试与会话装配烟测

```bash
.venv/bin/pytest tests/unit/ -v
cd agent && npm test && npm run smoke && npm run preflight && cd ..
```

### 3. 端到端流水线：归一化、快照构建、索引与通用评测

下面以 `musique` 为统一示例（可无缝替换为 `locomo`、`herb`、`wixqa`、`longmemeval_v1` 或 `enterpriserag_bench`）：

```bash
# 0. 将 $AR_SHARED_DATASETS_DIR（默认 ./datasets）下的原始数据集归一化为标准 JSONL
.venv/bin/python -m agent_retrieval.benchmarks.normalize_unified \
  --benchmarks musique --raw-root ./datasets

# （可选）为对话记忆或异构企业语料编译分区隔离的海马体实体 Wiki 与 kg_events
# .venv/bin/python -m agent_retrieval.compiler.hippocampal_compiler --benchmark locomo --var-dir ./var

# 1. 构建 SQLite WAL + raw_utf8.bin 字节空间快照
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/build-spatial-snapshot.ts \
  --benchmark musique

# 2. 构建 BM25（自动生成 rg_docs）与纯正文 term_stats.sqlite 统计库
#    如已配置 AR_SPARSE_MODEL_DIR，可额外追加 --build-sparse
cd .. && .venv/bin/python -m agent_retrieval.daemon.snapshot_indexer \
  --snapshot-dir ./var/snapshots/musique/current \
  --build-bm25 --build-term-stats

# 3A. 启动通用 Agent 检索评测 —— 纯 CPU BM25 模式
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/run-benchmark-eval.ts \
  --mode agent \
  --benchmarks musique \
  --split dev \
  --max-queries 25 \
  --lexical-profile statistical_bm25_v1

# 3B. 或运行全量 Adaptive Hybrid + JEV SORT_ONLY 未见划分评测（例如 LoCoMo holdout, seed=20261127）
./scripts/with-node.sh node --experimental-strip-types \
  scripts/run-benchmark-eval.ts \
  --mode agent \
  --benchmarks locomo \
  --split holdout \
  --max-queries 100 \
  --seed 20261127 \
  --lexical-profile adaptive_hybrid \
  --enable-jev-rerank
```

### 4. 在你自己的自定义语料上使用 AgentRetrieval

按 [`NormalizedCorpusDocSchema`](agent/src/contracts/core-schemas.ts) 将文档写入 `./var/normalized_benchmarks/my_corpus/corpus.normalized.jsonl`（每行一个 JSON 对象）：

```json
{"benchmark_id":"my_corpus","doc_id":"doc_001","source_uri":"kb/dns-setup.md","doc_type":"MARKDOWN","title":"Custom Domain DNS Setup","raw_utf8_text":"# Custom Domain DNS\nAdd a CNAME record pointing to...","native_metadata":{"team":"platform"}}
```

`doc_type` 支持 `"MARKDOWN"`、`"FLAT_TEXT"`、`"JSON_DOC"` 与 `"AI_CONVERSATION"`。随后调用 [`buildSpatialSnapshotFromJsonl()`](agent/src/storage/sqlite-spatial-snapshot.ts)、运行 `snapshot_indexer`，并通过 [`createRetrievalAgentSession()`](agent/session-runner.ts) 接入你自己的业务对话流 —— 完整可复制代码见 [docs/modular-integration.md](docs/modular-integration.md)。

---

## 模块化复用与完整文档导航

AgentRetrieval 由四个低耦合模块构成（`SearchDaemonClient`、`SqliteSpatialSnapshotStore`、`hippocampal_compiler.py` 与 `createRetrievalAgentSession()`），支持独立复用或整套接入：

| 文档路径 | 内容索引 |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | 双平面系统拓扑、5 层 Dense-Free 检索漏斗、海马体编译器 4-Pass + 第 7 节事实回填与交卷不变量 |
| [docs/benchmarks.md](docs/benchmarks.md) | `512K` 大库扩展与 `4 × 100` 未见新题完整子类目结果、官方指标定义与复现指令 |
| [docs/configuration.md](docs/configuration.md) | `.env` 环境变量全表、TS 运行时预设、`GlobalBudgetController` 预算门限与 6 种语料隔离策略 |
| [docs/modular-integration.md](docs/modular-integration.md) | 独立调用检索引擎守护进程、空间存储、Wiki 编译器及自定义应用嵌入 TypeScript 示例 |
| [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md) | 完整论文书目、开源 vs. 闭源分类矩阵、代码移植说明与社区质量审计索引 |

---

## 仓库目录结构

```text
.
├── README.md                          # 英文文档与快速开始
├── README_CN.md                       # 简体中文文档与快速开始
├── LICENSE                            # MIT 开源协议
├── pyproject.toml                     # Python 3.12 包定义与 ar-* 命令行入口
├── .env.example                       # 脱敏环境变量模板
├── src/agent_retrieval/               # Python 检索引擎、海马体编译器与数据适配层
│   ├── daemon/                        # search_daemon.py (JSON-RPC v1.5.0) & snapshot_indexer.py
│   ├── compiler/                      # 海马体实体 Wiki 编译器 & enrich_v11.py
│   ├── storage/                       # Zvec、ripgrep 适配器、sidecar 词频统计、Neural Sparse 编码器
│   ├── strategy/                      # 查询拆解、统计扩词与 JEV 排序配置常量
│   ├── judge/                         # 分类器客户端、缓存与计费追踪
│   ├── benchmarks/                    # 统一基准数据清洗与划分流水线
│   ├── contracts/                     # Pydantic 契约模型
│   └── config/                        # 环境变量与密钥加载（OpenAI-Compat, GLM, DeepSeek, JEV）
├── agent/                             # Node >= 22 TypeScript Agent 运行时与评测 Harness
│   ├── session-runner.ts              # 生产 Agent 会话组装入口
│   ├── AGENTS.md                      # 精简通用检索与原文溯源规范
│   ├── .pi/extensions/retrieval-harness.ts # 工具注册、溢写缓冲、事件账本与交卷守卫
│   ├── src/                           # 运行时配置、SearchDaemonClient、SQLite 存储、指标计算器
│   ├── eval/                          # Track-A/B/C 验收门禁、preflight CLI 与防回退棘轮集
│   ├── scripts/                       # build-spatial-snapshot.ts、run-benchmark-eval.ts (--split)
│   └── tests/                         # TypeScript 确定性契约与集成测试集
├── tests/unit/                        # Python 检索引擎、编译器与数据适配器单元测试集
├── scripts/                           # 图表生成脚本（generate_benchmark_charts.py）
└── docs/                              # 架构详解、基准报告、引用致谢、配置规范与 SVG 图表
```

---

## 致谢、代码复用与参考论文

我们明确致谢并列出本项目直接复用代码/契约、借鉴提示词/架构思路以及用于评测审计的开源仓库与学术论文（完整对照见 [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)）：

- **代码、接口契约与底层检索组件**：
  - **SAG-Benchmark (`SAG2`)** —— *SQL-Retrieval Augmented Generation with Query-Time Dynamic Hyperedges*（<https://github.com/Zleap-AI/SAG-Benchmark>，`MIT`）：移植自 `sag2.py` 的分词器、停用词表、`2/2/1` 字段加权与统计扩词（详见 [`NOTICE.md`](src/agent_retrieval/storage/analyzer/NOTICE.md)）。
  - **Castorini Piika (v0.3.0)**（<https://github.com/castorini/piika>）：复用 `PiSearchBackend` 可插拔检索契约 Schema（[`core-schemas.ts`](agent/src/contracts/core-schemas.ts)）。
  - **`@earendil-works/pi-coding-agent` & `@earendil-works/pi-ai`**：TypeScript Agent 会话运行时与扩展钩子。
  - **核心运行时检索引擎**：[`Zvec`](https://github.com/alibaba/zvec)、[`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1)、[`ripgrep`](https://github.com/BurntSushi/ripgrep) 与 [`jieba`](https://github.com/fxsjy/jieba)。
- **学术论文与开源架构参考**：
  - **CorpusMap**：Jeong 等，*"Follow the Entities: A Corpus Map for Agentic Search"*（`arXiv:2609.37226`，<https://arxiv.org/abs/2609.37226>，含 HERB 及 WixQA-79 `CM (Sol)` / `GPT-5.5` 基线）
  - **LLM-Wiki**：Haoliang Ming 等，*"Retrieval as Reasoning: Self-Evolving Agent-Native Retrieval via LLM-Wiki"*（`arXiv:2605.25480`，<https://arxiv.org/abs/2605.25480>，含 MuSiQue Table 1 横向基线）
  - **LightRAG**：Guo 等，*"LightRAG: Simple and Fast Retrieval-Augmented Generation"*（`arXiv:2410.05779`，<https://arxiv.org/abs/2410.05779> · <https://github.com/HKUDS/LightRAG>）
  - **HippoRAG 2**：Gutiérrez 等，*"From RAG to Memory: Non-Parametric Continual Learning for Large Language Models"*（`arXiv:2502.14802`，<https://arxiv.org/abs/2502.14802> · <https://github.com/OSU-NLP-Group/HippoRAG>）
  - **GraphRAG & LazyGraphRAG**：Edge 等，*"From Local to Global: A Graph RAG Approach to Query-Focused Summarization"*（`arXiv:2404.16130`，<https://arxiv.org/abs/2404.16130> · <https://github.com/microsoft/graphrag>）；微软研究院 *LazyGraphRAG*（"轻前处理 + 查询期延迟推理"范式共鸣：<https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/>）
  - **RAPTOR**：Sarthi 等，*"RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"*（`arXiv:2401.18059`，<https://arxiv.org/abs/2401.18059> · <https://github.com/parthsarthi03/raptor>）
  - **Hindsight**：*"Hindsight is 20/20: Building Agent Memory that Retains, Recalls, and Reflects"*（`arXiv:2512.12818`，<https://arxiv.org/abs/2512.12818> · <https://github.com/vectorize-io/hindsight>）
  - **Mem0**：*"Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory"*（`arXiv:2504.19413`，<https://arxiv.org/abs/2504.19413> · <https://github.com/mem0ai/mem0>）
  - **Zep**：Rasmussen 等，*"Zep: A Temporal Knowledge Graph Architecture for Agent Memory"*（`arXiv:2501.13956`，<https://arxiv.org/abs/2501.13956>）
  - **MemGPT (Letta)**：Packer 等，*"MemGPT: Towards LLMs as Operating Systems"*（`arXiv:2310.08560`，<https://arxiv.org/abs/2310.08560> · <https://github.com/letta-ai/letta>）
  - **A-MEM**：Xu 等，*"A-MEM: Agentic Memory for LLM Agents"*（`arXiv:2502.12110`，<https://arxiv.org/abs/2502.12110> · <https://github.com/agiresearch/A-mem>）
  - **Linger**：<https://github.com/simplexai-labs/linger> · **EverOS**：<https://github.com/EverMind-AI/EverOS> · **Mastra Observational Memory**：<https://github.com/mastra-ai/mastra> · **PipesHub**：<https://github.com/pipeshub-ai/pipeshub-ai> · **Onyx**：<https://github.com/onyx-dot-app/onyx> · **HydraDB**：<https://hydradb.com>
  - **EnterpriseRAG-Bench & BM25 Wins at Scale**：*"EnterpriseRAG-Bench: A RAG Benchmark for Company Internal Knowledge"*（`arXiv:2605.05253`，<https://arxiv.org/abs/2605.05253>）与 *"BM25 Wins at Scale: A Scaling Study of Retrieval-Augmented Generation Paradigms"*（`arXiv:2607.26497`，<https://arxiv.org/abs/2607.26497>）
  - **CoALA**：Sumers 等，*"Cognitive Architectures for Language Agents"*（`arXiv:2309.02427`，<https://arxiv.org/abs/2309.02427>）· **HtmlRAG**：Tan 等，*"HtmlRAG: HTML is Better Than Plain Text for Modeling Retrieved Knowledge in RAG Systems"*（`arXiv:2411.02959`，<https://arxiv.org/abs/2411.02959>）
  - **LogicalRAG**：*"Rethinking Agentic RAG: Toward LLM-Driven Logical Retrieval Beyond Embeddings"*（`arXiv:2605.27123`，<https://arxiv.org/abs/2605.27123>）
- **基准测试与社区质量审计**：
  - **EnterpriseRAG-Bench**：<https://github.com/onyx-dot-app/EnterpriseRAG-Bench> · [Leaderboard](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard)
  - **HERB**：*"Benchmarking Deep Search over Heterogeneous Enterprise Data"*（`arXiv:2506.23139`，<https://arxiv.org/abs/2506.23139> · <https://github.com/SalesforceAIResearch/HERB>）
  - **WixQA**：*"WixQA: A Multi-Dataset Benchmark for Enterprise Retrieval-Augmented Generation"*（`arXiv:2505.08643`，<https://arxiv.org/abs/2505.08643> · [HuggingFace Dataset](https://huggingface.co/datasets/Wix/WixQA)）
  - **LoCoMo**：Maharana 等，*"Evaluating Very Long-Term Conversational Memory of LLM Agents"*（`arXiv:2402.17753`，<https://arxiv.org/abs/2402.17753> · <https://github.com/snap-research/locomo>）
  - **LongMemEval**：Wu 等，*"LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"*（`ICLR 2025`，`arXiv:2410.10813`，<https://arxiv.org/abs/2410.10813>）
  - **MuSiQue**：Trivedi 等，*"MuSiQue: Multihop Questions via Single-hop Question Composition"*（`TACL 2022`，`arXiv:2108.00573`，<https://arxiv.org/abs/2108.00573>）
  - **LoCoMo 社区审计**：[`dial481/locomo-audit`](https://github.com/dial481/locomo-audit) 与 [`mem-eval-suite/LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined)

---

## 开源协议与引用

本项目基于 [MIT License](LICENSE) 开源协议发布。

```bibtex
@software{agentretrieval2026,
  title   = {AgentRetrieval: Dense-Free, Byte-Anchored Universal Agentic Retrieval},
  year    = {2026},
  note    = {MIT Open-Source Framework},
  license = {MIT}
}
```
