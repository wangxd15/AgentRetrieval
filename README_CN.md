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

完整子类目拆解、版本演进路线（`v1.1.0` -> `v2.1.0`）、内部微观性能表及 CLI 复现命令详见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## 真实体验与成本：Token 消耗与端到端延迟（`P50 / P95 / P99`）

<p align="center">
  <img src="docs/assets/cross_system_cost_latency_comparison.svg" alt="User Experience and Cost: Token Savings and End-to-End P50 P95 P99 Tail Latency Comparison" width="100%"/>
</p>

- **全生命周期成本与延迟实况（`"—"` 表示未披露）**：据 52 个记忆系统的调研（[`arXiv:2608.15008`](https://arxiv.org/html/2608.15008)），100% 披露了准确率但仅 **21%** 报告了效率指标，且绝大多数系统省略 `P95/P99` 长尾延迟，或仅统计“最终回答上下文”而非“全链路累计 Query Token”。在全生命周期口径下，`AgentRetrieval` 相比 `v1.1.0` 将单题 Token 压降 **`↓ 19.5%–36.3%`**，在 `EnterpriseRAG` 上优于 `CorpusMap`（`84.5K` vs. `88.1K` 且 `0` 离线 Wiki），在 `HERB` 上节省 **`4.5×`（`↓ 78%`）** Token（`110.7K` vs. `494.7K`）；在多跳 `MuSiQue` 上 `40.2s` 端到端耗时（`P50 35.2s`）亦处于开源多跳 Agentic 架构主流区间（`20.8s–51.3s`）。
- **核心耗时分布与网络/API 提速空间**：在全部 6 个基准（`950Q`）中，**端到端及 `P95/P99` 长尾耗时的 `77.0%–91.3%` 来自上游大模型推理与 API 中转网络 RTT**（`950Q` 测试期间约 `8–11s/轮`），而本地检索本身已进入亚秒至 1 秒量级（`MuSiQue`/`LoCoMo` 热查询 `75–78 ms`，`512K` 本地检索 `1.13 s`）。若按 `v1.1.0` 较快 API 响应速率（`~3.8s/轮`）折算，`512K` 端到端均值可压缩 **`↓ 70.5%`（`86.1s -> 25.4s`，`↑ 3.38×`）**——换言之，只要切换到更低延迟直连 API 或本地大模型，端到端均速与 `P95/P99` 仍有极大进一步优化空间。
- **单一通用 Agent vs. 场景化 Skills**：不同基准题型暴露出截然不同的推理挑战（如找到原文却因过于保守而**错误拒答**、`3–4` 跳桥接断裂或 `40+` 异构碎片漏检）。我们刻意保留**同一套通用核心 Harness 与提示词（`AGENTS.md`）**以防单榜过拟合，同时为实际落地指明“通用字节锚定底座 + 模块化 **Skills** + 分级路由（`Fast -> Adaptive -> Deep`）”的帕累托演进路线。
- **底层工程原理简介（面向技术开发者）**：上述端到端省流与提速源自进程内 TypeScript 运行时与零拷贝 C++17 `mmap` 稀疏索引核（`arspinv_napi.node`，`111 万`块检索提速 **`↑ 46.8×`** 至 `10.9 ms`、冷启动 **`↑ 5.4×–24.5×`**）、提升外置共现打分（`512K` 本地搜索提速 **`↑ 16.9×`**），以及统一 `512` 字符批量预览读取（`K=20, M=8`）——完整子模块加速图（`v11_vs_v20_efficiency_speedup.svg`）与消融表见 [docs/benchmarks.md](docs/benchmarks.md)。

<details>
<summary><strong>点击展开用户视角 Token 节省与端到端 `P50 / P95 / P99` 延迟表（`—` 表示未披露）</strong></summary>

#### 自身版本演进（`v1.1.0` -> `v1.2.0 / v2.0.0`，严格同题 `630Q` 与扩题 `950Q`）

| 基准数据集 | `n` (`630Q` / `950Q`) | 核心指标 (`v1.1 -> v1.2/v2.0` -> `950Q`) | 单题平均 Token 变化 (`630Q` / `950Q`) | 端到端 `Avg` (`950Q`) | 端到端 `P50` | 端到端 `P95` | 端到端 `P99` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **EnterpriseRAG-512K** | `150` / `200` | `86.97 -> 82.70` -> **`83.28`** *(OffLLM `87.50%`)* | `132.7K -> 88.4K` (**`↓ 33.3%`**) / `84.5K` (**`↓ 36.3%`**) | `58.4s` | `44.2s` | **`129.2s`** *(`↓ 41.5%`)* | `218.2s` |
| **LoCoMo** *(refined)* | `100` / `146` | `95.65 -> 91.30` -> **`89.11`** *(All-5 `91.10%`)* | `83.2K -> 62.2K` (**`↓ 25.2%`**) / `65.4K` (**`↓ 21.3%`**) | `38.7s` | `29.8s` | `77.7s` | `126.6s` |
| **HERB** | `100` / `150` | `75.74 -> 76.69` -> **`77.36`** *(Pass `90.67%`)* | `159.3K -> 113.7K` (**`↓ 28.6%`**) / `110.7K` (**`↓ 30.5%`**) | `70.0s` | `64.0s` | `120.8s` | `144.3s` |
| **WixQA** | `100` / `150` | `68.79 -> 71.88` -> **`71.68`** *(OffLLM **`89.33%`**)* | `95.3K -> 76.7K` (**`↓ 19.5%`**) / `79.7K` (**`↓ 16.3%`**) | `61.3s` | `61.2s` | `102.4s` | `127.5s` |
| **LongMemEval-S** | `100` / `150` | `88.00 -> 87.00` -> **`88.00%`** | `81.2K -> 60.1K` (**`↓ 26.0%`**) / `60.2K` (**`↓ 25.9%`**) | `40.3s` | `34.2s` | `85.7s` | `125.2s` |
| **MuSiQue** *(实跑 `v2.0` TS)* | `80` / `150` | `79.93 -> 77.35` -> **`71.40`** F1 *(`82.00%` Acc)* | `107.1K -> 75.8K` (**`↓ 29.2%`**) / `75.1K` (**`↓ 29.9%`**) | `40.2s` | `35.2s` | `85.4s` | `114.4s` |

#### 跨系统累计 Token 与端到端延迟参考（`—` 表示未披露）

*注：以下仅作工程量级参考——各系统运行硬件、LLM 底座（`GPT-4.1-mini`、`GPT-4o`、`GPT-5.5`、`gpt-6.1-terra`）、API 中转耗时与数据切分并不一致。*

| 系统 / 论文 | 基准数据集 | 累计 Query Tokens | 离线构建开销 | 端到端 `Avg / P50` | `P95` | `P99` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AgentRetrieval `v2.0 TS` (我方)** | `MuSiQue` (`n=150`) | **`75.1K`** *(`↓ 29.9%` vs `v1.1`)* | `0` LLM Wiki | `40.2s` / `35.2s` | `85.4s` | `114.4s` |
| **PRISMA** (`arXiv:2601.05465`) | `MuSiQue` | — | `0` 图构建 | `20.8s` / — | — | — |
| **LLM-Wiki** / **HippoRAG 2** / **RAPTOR** / **LightRAG** | `MuSiQue` | — | 图 / 树构建 | `27.1s` / `38.2s` / `40.2s` / `51.3s` / — | — | — |
| **ReadAgent** / **JERR** (`EMNLP'25`) | `MuSiQue LR` | `80.0K` / `44.3K–98.5K` | `—` / 图构建 | — | — | — |
| **AgentRetrieval `v1.2` (我方)** | `EnterpriseRAG-512K` | **`84.5K`** *(`↓ 36.3%` vs `v1.1`)* | `0` LLM Wiki | `58.4s` / `44.2s` | **`129.2s`** *(`↓ 41.5%`)* | `218.2s` |
| **CorpusMap (`GPT-5.5`)** | `EnterpriseRAG` / `WixQA` / `HERB` | `88.1K` / `74.5K` / `494.7K` | 最高 `$4,732` *(或 GLiNER)* | — | — | — |
| **AgentRetrieval `v1.2` (我方)** | `HERB` / `WixQA` (`n=150`) | **`110.7K`** / `79.7K` | 分区实体 Wiki | `70.0s` (`64.0s` P50) / `61.3s` (`61.2s` P50) | `120.8s` / `102.4s` | `144.3s` / `127.5s` |
| **AgentRetrieval `v1.2` (我方)** | `LoCoMo` (`n=150`) | `65.4K` *(`↓ 21.3%` vs `v1.1`)* | 分区实体 Wiki | `38.7s` / `29.8s` | `77.7s` | `126.6s` |
| **EverOS** *(Agentic / EverMemOS)* | `LoCoMo` | `—` *(仅终答 `6.7K`)* | `942K / 对话` *(`~60×` 原文)* | `—` / `6.7s` *(仅检索 `4–15s`)* | — | — |
| **Linger** | `LoCoMo` | — | 多页面 Wiki 写入维护 | — | — | — |
| **Mem0** / **ContextFact-E** / **LangMem** | `LoCoMo` | `—` *(Mem0 终答 `7.0K`)* | 离线记忆抽取 | `—` / `0.71s` · `1.45s` · `18.0s` | `1.44s` / `1.90s` / `59.8s` | — |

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
