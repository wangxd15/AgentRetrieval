<div align="center">

# AgentRetrieval

**Dense-Free, Byte-Anchored Universal Agentic Retrieval Framework**

[![Release](https://img.shields.io/badge/Release-v2.1.0-0ea5e9.svg)](agent/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

**English** | [简体中文](README_CN.md)

</div>

---

**AgentRetrieval** (`v2.1.0`) is a **Dense-Free** universal retrieval and reasoning agent framework (**no dense embeddings, no ANN vector databases**). Pairing a **light preprocessing** model-agnostic index (`BM25 + Learned Sparse + optional single-layer Entity Wiki`) with an **in-process TypeScript + C++17 Node-API retrieval runtime (`v2.0.0`)**, a **zero-PyTorch CUDA & AVX2/F16C Learned Sparse inference engine (`v2.1.0`)**, and **byte-exact `raw_utf8.bin` `ReadReceipt` verification**, it scales from multi-hop QA and long-horizon memory to `512K`-document enterprise search across Linux and macOS.

- **Light Pre-Processing, Heavy Post-Processing (Future-Proof)**: Like Microsoft Research's [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/), offline indexing stays model-agnostic; intelligence lives in query-time multi-step retrieval and verification, so upgrading the foundation LLM improves end-to-end accuracy without re-indexing.
- **Native Zero-Python Query & Inference Engines (`v2.0.0` + `v2.1.0`)**: In-process Node.js `TsSearchEngine` + `arspinv_napi.node` (`5.4x–24.5x` cold startup speedup, `16.9x` 512K local search speedup, `-19.5%` to `-36.3%` fewer tokens via batch preview/read) plus a zero-PyTorch C++/CUDA (`sm_89`) & AVX2/F16C Learned Sparse encoder (`6.1x–17.0x` `B=1` GPU speedup, `631.6 MiB` flat VRAM, `2.19x–6.49x` CPU speedup).
- **Verifiable Provenance**: Every factual claim cites `[doc_id#Lstart-Lend]` slices read from `raw_utf8.bin` with SHA-256 `ReadReceipt`s under one unified prompt across all benchmarks.

---

## Benchmark Performance vs. Published SOTA (`950` Queries)

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval vs Open-Source and Closed SOTA Baselines" width="100%"/>
</p>

### Release Evolution (`v1.1.0` -> `v2.1.0`)

| Version | Focus | Key Engineering Gains |
| :--- | :--- | :--- |
| **`v1.1.0`** | Baseline Architecture | 5-layer Dense-Free hybrid (`search_daemon.py`), Hippocampal Entity Wiki, `ReadReceipt` audit (`630Q` baseline) |
| **`v1.2.0`** | Speed & `950Q` Validation | `ARSPINV1` C++17 mmap sparse kernel (`46.8x`), Hoisted SAG2 (`16.9x` 512K search), Batch Preview/Read (`-19.5%` to `-36.3%` tokens), expanded `950Q` suite |
| **`v2.0.0`** | Native TS Runtime *(Major)* | In-process TypeScript + C++17 `arspinv_napi.node` (`AR_SEARCH_ENGINE=auto\|ts\|python`), `5.4x–24.5x` cold startup, `125/125` WordPiece & SAG2 parity, `20/20` Top-50 512K bit-parity, `512`-char preview & pre-abstention guard |
| **`v2.1.0`** | Learned Sparse Accelerator | Zero-PyTorch C++/CUDA (`sm_89`) & Linux CPU (`AVX2/FMA/F16C`) encoder via C ABI (`sparse_cuda_engine.h`) + `sparse_cuda_napi.node` (`v2.2.0` macOS Apple Silicon MLX planned on the same C ABI) |

### Token Savings, 512K Search Speedup & Native TS Acceleration (`v1.1.0` -> `v2.0.0`)

<p align="center">
  <img src="docs/assets/v11_vs_v20_efficiency_speedup.svg" alt="AgentRetrieval v1.1.0 to v2.0.0 Token Efficiency and Runtime Speedup" width="100%"/>
</p>

<details>
<summary><strong>Click to expand exact 630Q (`v1.1.0` vs. `v1.2.0 / v2.0.0`) &amp; 950Q Latency tables</strong></summary>

#### Table 1: Exact Apples-to-Apples (`v1.1.0` vs. `v1.2.0 / v2.0.0`, Same `630Q`, `gpt-6.1-terra`)

| Benchmark (`630Q` Slice) | `n` | Metric | `v1.1.0` | `v1.2.0 / v2.0.0` | Gate-A / OffLLM | Avg Tokens Delta | Local Search / Startup Gain |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **EnterpriseRAG-512K** | `150` | Official Overall | `86.97` | `82.70` | `88.67%` / `87.33%` | `132,673 -> 88,429` (**`-33.3%`**) | SearchDaemon `65.3s -> 13.54s` (**`4.82x`**), `46.8x` local `ARSPINV1` |
| **LoCoMo** *(refined)* | `100` | Cat 1–4 J-Score | `95.65` | `91.30` | `94.00%` / `92.75%` | `83,160 -> 62,190` (**`-25.2%`**) | `24.47x` cold startup (`v2.0.0` TS) |
| **HERB** | `100` | Content Quality | `75.74` | **`76.69`** (`+0.95`) | **`91.00%`** (`+3.0pp`) | `159,338 -> 113,705` (**`-28.6%`**) | Search `7.0s -> 6.54s` |
| **WixQA** | `100` | CorpusMap Quality | `68.79` | **`71.88`** (`+3.09`) | **`72.00%`** (`+7.0pp`) / `86.0%` | `95,280 -> 76,664` (**`-19.5%`**) | Search `5.7s -> 6.22s` |
| **LongMemEval-S** | `100` | Official Acc | `88.00` | `87.00` | **`86.00%`** (`+1.0pp`) | `81,204 -> 60,121` (**`-26.0%`**) | Search `7.4s -> 6.28s` (**`-15.1%`**) |
| **MuSiQue** *(on TS `v2.0.0`)* | `80` | Answer F1 *(EM)* | `79.93` | `77.35` (`69.35`) | **`86.25%`** (`SupF1 75.01`) | `107,120 -> 75,823` (**`-29.2%`**) | **`5.36x`** startup, **`5.74x`** steady search (`3.52s` total daemon/q) |

#### 950Q Latency Anatomy (`Avg / P50 / P95 / P99`)

| Benchmark (`n`) | Offline Wiki | E2E Avg | P50 | P95 | P99 | SearchDaemon (`BM25+Sparse+rg+JEV`) | Agent LLM + Read + Audit | Avg Tokens | Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuSiQue** (`n=150`, TS) | `0` Wiki | `40.2s` | `35.2s` | `85.4s` | `114.4s` | **`3.50s` (`8.7%`)** | `36.7s` (`91.3%`) | `75,095` | `100.0%` |
| **LoCoMo** (`n=150`) | Entity Wiki | `38.7s` | `29.8s` | `77.7s` | `126.6s` | `4.94s` (`12.8%`) | `33.7s` (`87.2%`) | `65,437` | `100.0%` |
| **LongMemEval-S** (`n=150`) | `0` Wiki | `40.3s` | `34.2s` | `85.7s` | `125.2s` | `6.44s` (`16.0%`) | `33.9s` (`84.0%`) | `60,157` | `98.7%` |
| **WixQA** (`n=150`) | Entity Wiki | `61.3s` | `61.2s` | `102.4s` | `127.5s` | `6.36s` (`10.4%`) | `55.0s` (`89.6%`) | `79,715` | `100.0%` |
| **HERB** (`n=150`) | Entity Wiki | `70.0s` | `64.0s` | `120.8s` | `144.3s` | `6.60s` (`9.4%`) | `63.4s` (`90.6%`) | `110,704` | `100.0%` |
| **EnterpriseRAG-512K** (`n=200`) | `0` Wiki (`1.11M` chunks) | `58.4s` | `44.2s` | `129.2s` | `218.2s` | **`13.42s` (`23.0%`)** | `45.0s` (`77.0%`) | `84,504` | `100.0%` |

</details>

### Cross-System Latency (`P50 / P95 / P99`), Token Cost & Universal Agent Trade-Offs

<p align="center">
  <img src="docs/assets/cross_system_cost_latency_comparison.svg" alt="Cross-System Cumulative Tokens and P50 P95 P99 Tail Latency Comparison" width="100%"/>
</p>

- **Engineering vs. Academic Cost Transparency (`"—"` = Unreported)**: According to a 52-system survey ([`arXiv:2608.15008`](https://arxiv.org/html/2608.15008)), 100% of memory papers report accuracy while only **21%** report any efficiency metric—most omit `P95`/`P99` tail latency or count only *final answer context* instead of *total lifecycle tokens*. Comparing cumulative pipeline tokens shows `AgentRetrieval v1.2.0 / v2.0.0` uses fewer tokens than `CorpusMap` on `EnterpriseRAG` (`84.5K` vs. `88.1K` with `0` offline Wiki) and **`4.5x` fewer tokens** on `HERB` (`110.7K` vs. `494.7K`). On `MuSiQue`, our `40.2s` E2E (`3.5s` SearchDaemon + `36.7s` LLM RTT) aligns with published multi-hop agentic systems (`20.8s–51.3s`), whereas low-latency memory stores (`Mem0` `0.71s`, `ContextFact` `1.45s`) shift heavy LLM work into offline ingestion (e.g., `EverMemOS` `942K` tokens/conversation, `≈60x` raw text).
- **Latency Bottleneck & Further Speedup Headroom (Local Retrieval vs. Network/API RTT)**: Separating pure local execution (`75–78 ms` warm search on MuSiQue/LoCoMo, `1.13 s` on `512K`) and `SearchDaemon` totals including remote JEV reranking (`3.50 s / 8.7%` on MuSiQue, `4.94 s–6.60 s / 9.4%–16.0%` on memory/enterprise sets, `13.42 s / 23.0%` on `512K`) reveals that **`77.0%–91.3%` of end-to-end and `P95/P99` tail latency is dominated by upstream LLM inference and network relay RTT** (~`8–11s/turn` during `950Q` runs). Under Amdahl's Law, local data indexing and retrieval are already compressed to sub-second/`1s`-class latency—when normalized to our `v1.1.0` faster API rate (`~3.8s/turn`), `512K` E2E wall clock falls by **`-70.5%` (`86.1s -> 25.4s`, `3.38×`)**, confirming massive headroom for further average and `P95/P99` reductions under lower-RTT direct endpoints or local LLM + local rerankers.
- **The Core Challenge of One Universal Retrieval Agent**: Heterogeneous benchmarks vary sharply in evidence structure and answer formats. Even when retrieval locates all gold documents (`94%–100%` recall), general-purpose LLMs still exhibit dataset-dependent reasoning flaws—including overly cautious **false abstention** (finding exact evidence yet refusing to commit), partial bridge drops on `3–4` hop chains, or incomplete fan-out across `40+` Slack/PR artifacts.
- **Universal Core + Composable Task Skills (Pareto Direction)**: Strong per-dataset prompt tuning could raise single-benchmark scores further, so we intentionally retain **one universal core harness & prompt** (`AGENTS.md`) to prevent overfitting and demonstrate near-SOTA generalization across all 6 benchmarks. Combining this universal byte-anchored core with modular task-specific **Skills** (e.g., multi-hop synthesis, temporal reconciliation, wide fan-out) and tiered routing (`Fast Path -> Adaptive Path -> Deep Agent`) represents the cleanest Accuracy–Latency–Token Pareto path.

<details>
<summary><strong>Click to expand cross-system Cumulative Token &amp; P50 / P95 / P99 comparison table (`—` = unreported)</strong></summary>

*Reference only: hardware, LLM backbones (`GPT-4.1-mini`, `GPT-4o`, `GPT-5.5`, `gpt-6.1-terra`), API relays, splits, and query sets differ.*

| System / Paper | Benchmark | Cumulative Query Tokens | Offline Build Cost | Avg / P50 Latency | P95 | P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AgentRetrieval `v2.0 TS` (Ours)** | `MuSiQue` (`n=150`) | **`75.1K`** *(`-29.9%` vs `v1.1`)* | `0` LLM Wiki | `40.2s` / `35.2s` *(`3.5s` Daemon)* | `85.4s` | `114.4s` |
| **PRISMA** (`arXiv:2601.05465`) | `MuSiQue` | — | `0` Graph | `20.8s` *(3-stage)* / — | — | — |
| **LLM-Wiki** / **HippoRAG 2** / **RAPTOR** / **LightRAG** | `MuSiQue` | — | Graph / Tree | `27.1s` / `38.2s` / `40.2s` / `51.3s` | — | — |
| **ReadAgent** / **JERR** (`EMNLP'25`) | `MuSiQue LR` | `80.0K` / `44.3K–98.5K` | `—` / Graph | — | — | — |
| **AgentRetrieval `v1.2` (Ours)** | `EnterpriseRAG-512K` | **`84.5K`** *(`-36.3%` vs `v1.1`)* | `0` LLM Wiki | `58.4s` / `44.2s` *(`13.4s` Daemon)* | **`129.2s`** *(`-41.5%`)* | `218.2s` |
| **CorpusMap (`GPT-5.5`)** | `EnterpriseRAG` / `WixQA` / `HERB` | `88.1K` / `74.5K` / `494.7K` | Up to `$4,732` *(or GLiNER)* | — | — | — |
| **AgentRetrieval `v1.2` (Ours)** | `HERB` / `WixQA` (`n=150`) | **`110.7K`** / `79.7K` | Partitioned Entity Wiki | `64.0s` / `61.2s` *(P50)* | `120.8s` / `102.4s` | `144.3s` / `127.5s` |
| **AgentRetrieval `v1.2` (Ours)** | `LoCoMo` (`n=150`) | `65.4K` *(`-21.3%` vs `v1.1`)* | Partitioned Entity Wiki | `38.7s` / `29.8s` *(`4.9s` Daemon)* | `77.7s` | `126.6s` |
| **EverOS** *(Agentic / EverMemOS)* | `LoCoMo` | `—` *(Final `6.7K`)* | `942K / conv` *(`~60x` raw)* | `—` / `6.7s` *(Retr-Only `4–15s`)* | — | — |
| **Linger** | `LoCoMo` | — | Multi-Page Wiki Update | — | — | — |
| **Mem0** / **ContextFact-E** / **LangMem** | `LoCoMo` | `—` *(Mem0 Final `7.0K`)* | Offline Mem Extraction | `0.71s` / `1.45s` / `18.0s` *(P50)* | `1.44s` / `1.90s` / `59.8s` | — |

</details>

### Expanded `950Q` Benchmark vs. Open-Source & Closed SOTA (`v1.2.0 / v2.0.0`)

Expanded without building any additional offline Wiki (`LoCoMo`, `HERB`, `WixQA`, `LongMemEval-S` are unseen `holdout`/`test` queries with `0` overlap against `dev`; `MuSiQue 150Q` evaluated live on `AR_SEARCH_ENGINE=ts`):

| Benchmark | Eval Set | Official Metric | Ours (`950Q`, `Dense-Free`) | Open-Source Baselines (5+ Papers / Repos) | Closed / Paper Ref |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=200` (`512K` docs) | **Official Overall** | **83.28** *(OffLLM `87.50%`, Pass `89.00%`)* | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` *(Dense+KG)* · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · codos.ai `92.64` · [HydraDB](https://hydradb.com) `88.70` · OpenAI File Search `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=150` -> `146` *(refined)* | **Cat 1–4 J-Score** | **89.11** *(All-5 `91.10%`; `dial481` `88.24`)* | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.61` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` · [MemGPT](https://github.com/letta-ai/letta) `74.00` · [Mem0ᵍ](https://github.com/mem0ai/mem0) `68.40` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · [A-MEM](https://arxiv.org/abs/2502.12110) `48.40` *(Human `87.90`)* |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=150` (`Unseen`) | **Content Quality** | **77.36** *(Pass `90.67%`, Nugget `90.31%`)* | [HERB Benchmark](https://github.com/SalesforceAIResearch/HERB) *(GPT-4o ReAct `32.96`)* | Gemini-2.5-Flash Long-Ctx `76.55` · [CorpusMap Top](https://arxiv.org/abs/2609.37226) `69.97` · Oracle `66.90` · CM (`5.5`) `64.37` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=150` (`Unseen`) | **LLM Judge / Factuality** | **89.33%** *(Exp `95.77%`, Sim `83.54%`)* | `BM25+GPT-4o` `83.0` (`Exp`) / `76.0` (`Sim`) · `BM25+Claude-3.7` `80.0` / `74.0` | `E5+GPT-4o` `85.0` (`Exp`) / `77.0` (`Sim`) · [CM (Sol)](https://arxiv.org/abs/2609.37226) `72.78` · CM (`5.5`) `70.68` · Raw `67.51` |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** | `n=150` (`Unseen`) | **Overall Accuracy** | **88.00%** *(Pass `86.67%`, Disc `100%`)* | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mem0](https://github.com/mem0ai/mem0) `94.40%` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.00%` · [Mastra OM](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle GPT-4o `82.4%` · Full-Ctx GPT-4o `60.2%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=150` (`dev`, TS Engine) | **Answer F1** *(EM / Acc)* | **71.40** *(`60.83` / `82.00%`)* | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` *(`63.40`)* · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` · [RAPTOR](https://github.com/parthsarthi03/raptor) `52.20` | `80Q dev` slice: `77.35 F1 / 69.35 EM / 86.25% Acc` *(Rec `96.46%` on `150Q`)* |

> **Evaluation Scope & Reference Disclaimer (For Reference Only — Not Authoritative)**: Published SOTA figures above typically evaluate **full benchmark splits** or specific subsets using different reasoning/judge models (`GPT-4.1-mini`, `GPT-4o`, `GPT-4o-mini`, `GPT-5.5`), whereas we evaluate OpenAI **`gpt-6.1-terra`** on **sampled subsets (`n=950`: `200` on EnterpriseRAG-Bench and `150` each on the other 5)**. On `WixQA` (`71` ExpertWritten + `79` Simulated unseen queries), our **`89.33%`** (`95.77%` Exp / `83.54%` Sim) is **Binary LLM-as-a-Judge (`CORRECT`/`WRONG`)**, while `WixQA`/`CorpusMap` report **1–5 normalized Factuality (`0–100`)** (our internal `CorpusMap Quality` composite is `71.68`). On `LoCoMo`, auditing yields `89.11` Cat 1–4 / `91.10` All-5 (`0` `bridge_evidence_dropped_in_compaction` across all `950` queries).

Full category breakdowns, failure forensics, and CLI reproduction commands are in [docs/benchmarks.md](docs/benchmarks.md).

---

## Zero-PyTorch Learned Sparse Engine (`v2.1.0`) & Native Runtime (`v2.0.0`)

<p align="center">
  <img src="docs/assets/v21_sparse_engine_benchmarks.svg" alt="AgentRetrieval v2.1.0 Zero-PyTorch Learned Sparse Inference Engine Benchmarks" width="100%"/>
</p>

- **Zero-PyTorch C++/CUDA (`sm_89`) & AVX2 CPU Engine (`v2.1.0`)**: Under [`native/sparse_cuda_engine/`](native/sparse_cuda_engine/include/sparse_cuda_engine.h), `opensearch-neural-sparse-encoding-multilingual-v1` document encoding loads `model.safetensors` directly via custom Tensor Core FlashAttention (`sm_89`), fused Bias+GELU, cuBLASLt GEMMs, L2-tiled segment-max + Top-256, and `sparse_cuda_napi.node` — delivering **`6.1x–17.0x`** `B=1` GPU speedup (`4.3x–13.7x` E2E), **`3.0x–3.8x`** batched throughput (`B=1024` zero-OOM), flat **`632–636 MiB` VRAM** (**`15.5x` lower** at `B=512`), and **`2.19x–6.49x` Linux CPU speedup** (`6.5x–7.7x` lower RSS), with `v2.2.0` macOS Apple Silicon MLX planned on the exact same C ABI.
- **In-Process TypeScript + C++17 N-API Engine (`v2.0.0`)**: `M3BridgeClient` (`agent/src/search/search-daemon-client.ts`) defaults to `AR_SEARCH_ENGINE=auto` — running pure-TS WordPiece (`125/125`, `0.54 ms/q`), pure-TS `Sag2Analyzer` (`125/125` + `12/12`), and `arspinv_napi.node` (`20/20` 512K Top-50 bit-parity, `5.36x–24.47x` startup speedup) whenever built, with unified `512`-char previews and zero-cost pre-abstention top-5 verification.

<details>
<summary><strong>Click to expand v2.1.0 Learned Sparse hardware specifications &amp; numerical equivalence gate</strong></summary>

| Backend (`v2.1.0`) | Hardware Target | Single-Sample Latency (`B=1`, `L=64/256/512`) | Batched Throughput (`B=8..1024`) | Memory Footprint | FP32 Equivalence (`cos_mean` / `Spearman` / `Top20`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`libsparse_cuda_engine.so`** (`FP16`) | NVIDIA Ada (`sm_89`, RTX 4070 SUPER) | **`1.42 / 2.17 / 3.65 ms`** GPU (`6.1x–17.0x` vs PyTorch) | **`582–763 chunks/s`** GPU / **`539–593 chunks/s`** E2E (`3.0x–3.8x` PyTorch) | **`636 MiB`** flat VRAM @ `B<=1024` (`15.5x` less @ `B=512`) | `0.99989` / `0.99975` / `19.95/20` |
| **`libsparse_cpu_engine.so`** (`FP16+F16C`) | Linux x86_64 (`AVX2 / FMA / F16C`) | `107 / 413 / 902 ms` | **`2.65 chunks/s` (`2.19x`, `B=32`)** | **`504 MiB`** RSS (`6.52x` less than `3,285 MiB`) | `0.99997` / `0.99976` / `19.95/20` |
| **`libsparse_cpu_engine.so`** (`A13W8` / `INT8-U7`) | Linux x86_64 (`AVX2 / VPMADDUBSW`) | `55–50 / 272–195 / 506–436 ms` | **`3.74x` (`A13W8`) / `6.49x` (`INT8-U7`, `B=8`)** | **`426–427 MiB`** RSS (`7.70x` less) | `19.70/20` Top-20 (`A13W8`) |
| **Apple Silicon MLX *(Planned `v2.2.0`)*** | macOS Apple Silicon (`M1–M4`) | Unified `sparse_cuda_engine.h` C ABI | *Pending macOS hardware validation* | Unified Memory | Strict FP32 parity gate |

</details>

---

## Architecture & Agent Runtime Overview

```mermaid
flowchart LR
    Docs["Raw Corpus (JSONL)"] --> Comp["Hippocampal Entity Wiki Compiler & v1.1 Enrich (Python)"]
    Docs --> SparseEng["v2.1.0 Zero-PyTorch Sparse Engine (CUDA sm_89 / CPU AVX2 / macOS MLX)"]
    SparseEng --> Store
    Comp --> Store["Spatial Store & Indexer (SQLite WAL + kg_events + raw_utf8.bin + Zvec/ARSPINV1 + rg)"]
    Store <-->|"In-Process v2.0.0 TS+N-API (auto) or stdio JSON-RPC (python)"| Engine["Dense-Free Engine (BM25 + ARSPINV1 Sparse + rg + Hoisted SAG2 + JEV)"]
    Engine <-->|"srch_N.md Manifest (512-char KWIC)"| Harness["Universal Agent Harness (TS / Pi SDK + AGENTS.md)"]
    Store -->|"UTF-8 Pread + SHA-256 ReadReceipt"| Harness
    Harness -->|"0 tool_calls"| Gate["Pre-Settlement Audit (ReadReceipt + PreDeliveryEvaluator)"]
    Gate -->|"REVISE"| Harness
    Gate -->|"PASS"| Ans["Verified Cited Answer"]
```

- **`bm25_search`**: Multi-condition query funnel spilling score-free candidate overviews + unified `512`-char windows (`K=20`, `previews_per_doc=2`) into `search_results/srch_N.md`.
- **`read_node` & `read` / `compute_helper`**: UTF-8 byte-exact `pread` slices (`8 KiB` raw / `32 KiB` Wiki, batch `M=8`) with `[doc_id#Lstart-Lend]` coordinates, SHA-256 `ReadReceipt`s, and deterministic date/math helpers (`date_diff`, `date_offset`, `sort_events`, `eval_math`).
- **`query_entity_ledger`** *(when Entity Wiki / `kg_events` is compiled)*: Structured SQLite timeline queries anchored to exact byte offsets.
- **Two-Layer Settlement (`agent_before_settle`)**: Layer-1 enforces `ReadReceipt` coverage and blocks Wiki-only citations (plus zero-cost pre-abstention top-5 verification); Layer-2 runs stateless [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts).

Architecture details in [docs/architecture.md](docs/architecture.md).

---

## Quickstart (Linux & macOS)

### Prerequisites
- **Python**: `3.12` (managed via [`uv`](https://docs.astral.sh/uv/))
- **Node.js**: `>= 22.0` (`--experimental-strip-types` and built-in `node:sqlite`)
- **C++17 Toolchain & CLI**: `g++` (Linux) or `clang++` (macOS), plus [`ripgrep` (`rg`)](https://github.com/BurntSushi/ripgrep) on `PATH`
- **Optional Upgrades**: Local [`opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) weights (`AR_SPARSE_MODEL_DIR`) for `adaptive_hybrid`, CUDA Toolkit 12+ (`sm_89`) for `libsparse_cuda_engine.so`, and `AR_JEV_API_KEY` for `jev-1.14.0` `SORT_ONLY` reranking.

### 1. Install Dependencies, Build Native Addons & Configure `.env`

```bash
# Python environment (offline indexing / compilation / analytics)
uv sync

# TypeScript runtime + C++17 N-API sparse index addon (arspinv_napi.node)
cd agent && npm install && npm run build:native && cd ..

# (Optional, v2.1.0) Build Zero-PyTorch Learned Sparse engine + N-API bridge
#   CUDA GPU (Linux): cd agent && npm run build:sparse-cuda && cd ..
#   AVX2 CPU (Linux): cd agent && npm run build:sparse-cpu  && cd ..

cp .env.example .env
# Edit .env and set AR_OPENAI_API_KEY (or OPENAI_API_KEY), AR_OPENAI_BASE_URL, AR_OPENAI_MODEL
```

| Profile | Required Env Vars | Search Mode | Hardware |
| :--- | :--- | :--- | :--- |
| **Zero-GPU BM25-Only** *(Quickest Start)* | `AR_OPENAI_API_KEY`, `AR_OPENAI_BASE_URL`, `AR_OPENAI_MODEL` | `--lexical-profile statistical_bm25_v1` | CPU only |
| **Full Adaptive Hybrid** *(Recommended)* | `+ AR_SPARSE_MODEL_DIR` + `--build-sparse` | `--lexical-profile adaptive_hybrid` | CUDA GPU or CPU |
| **Adaptive Hybrid + JEV Rerank** | `+ AR_JEV_API_KEY` (or `AR_JEV_KEY_FILE`) | `+ --enable-jev-rerank` | CUDA/CPU + JEV API |

#### Download the Learned Sparse Encoder *(Optional — Required for `adaptive_hybrid`)*

```bash
.venv/bin/hf download opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
  --local-dir ./models/opensearch-neural-sparse-encoding-multilingual-v1
```

If stored elsewhere, set `AR_SPARSE_MODEL_DIR=/path/to/opensearch-neural-sparse-encoding-multilingual-v1` in `.env`, then pass `--build-sparse` when running `snapshot_indexer`.

### 2. Verify All Deterministic Tests & Session Assembly

```bash
.venv/bin/pytest tests/unit/ -v
cd agent && npm test && npm run smoke && npm run preflight && cd ..
# Optional CUDA kernel unit tests:
# .venv/bin/python native/sparse_cuda_engine/tests/test_kernels_unit.py
```

### 3. End-to-End Pipeline & Benchmark Evaluation

Below is a consistent `musique` walkthrough (use `locomo`, `herb`, `wixqa`, `longmemeval_v1`, or `enterpriserag_bench` identically; `AR_SEARCH_ENGINE=auto` uses in-process TS + `arspinv_napi.node` automatically):

```bash
# 0. Normalize raw datasets placed under $AR_SHARED_DATASETS_DIR (default: ./datasets)
.venv/bin/python -m agent_retrieval.benchmarks.normalize_unified \
  --benchmarks musique --raw-root ./datasets

# (Optional) Compile partition-isolated Hippocampal Entity Wiki + kg_events (e.g. for locomo / herb / wixqa)
# .venv/bin/python -m agent_retrieval.compiler.hippocampal_compiler --benchmark locomo --var-dir ./var

# 1. Materialize SQLite WAL + raw_utf8.bin spatial snapshot
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/build-spatial-snapshot.ts \
  --benchmark musique

# 2. Build BM25 (+ automatic rg_docs) and pure-body term_stats.sqlite
#    Add `--build-sparse` when AR_SPARSE_MODEL_DIR is configured
cd .. && .venv/bin/python -m agent_retrieval.daemon.snapshot_indexer \
  --snapshot-dir ./var/snapshots/musique/current \
  --build-bm25 --build-term-stats

# 3A. Run universal agent evaluation — Zero-GPU BM25-Only mode
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/run-benchmark-eval.ts \
  --mode agent \
  --benchmarks musique \
  --split dev \
  --max-queries 25 \
  --lexical-profile statistical_bm25_v1

# 3B. Or run full Adaptive Hybrid + JEV SORT_ONLY on unseen holdout splits (e.g. locomo, seed=20261127)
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

### 4. Using AgentRetrieval on Your Own Custom Corpus

Write documents matching [`NormalizedCorpusDocSchema`](agent/src/contracts/core-schemas.ts) to `./var/normalized_benchmarks/my_corpus/corpus.normalized.jsonl`:

```json
{"benchmark_id":"my_corpus","doc_id":"doc_001","source_uri":"kb/dns-setup.md","doc_type":"MARKDOWN","title":"Custom Domain DNS Setup","raw_utf8_text":"# Custom Domain DNS\nAdd a CNAME record pointing to...","native_metadata":{"team":"platform"}}
```

Then call [`buildSpatialSnapshotFromJsonl()`](agent/src/storage/sqlite-spatial-snapshot.ts), run `snapshot_indexer`, and embed [`createRetrievalAgentSession()`](agent/session-runner.ts) directly — see [docs/modular-integration.md](docs/modular-integration.md).

---

## Documentation Index & Repository Layout

| Document | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Dual-plane topology, 5-layer Dense-Free funnel, Hippocampal Compiler Pass 1–4 + Sec-7 backfill, settlement invariants |
| [docs/benchmarks.md](docs/benchmarks.md) | Full-scale `630Q` & `950Q` breakdowns, latency anatomy, `v2.0.0`/`v2.1.0` engine benchmarks, and reproduction commands |
| [docs/configuration.md](docs/configuration.md) | `.env` variables, `AR_SEARCH_ENGINE=auto\|ts\|python`, `GlobalBudgetController`, and 6 partition isolation modes |
| [docs/modular-integration.md](docs/modular-integration.md) | Copy-paste TypeScript & CLI snippets for standalone search, spatial store, wiki compiler, and session embedding |
| [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md) | Complete bibliography, open-source vs. closed taxonomy, code attributions, and audit references |

```text
.
├── README.md                          # English overview & quickstart
├── README_CN.md                       # 简体中文文档与快速开始
├── LICENSE                            # MIT License
├── pyproject.toml                     # Python 3.12 package & CLI entrypoints (ar-*, v2.1.0)
├── .env.example                       # Sanitized environment configuration template
├── native/                            # C++17 / CUDA Native Modules (Linux & macOS)
│   ├── arspinv_napi/                  # Lock-free mmap ARSPINV1 N-API addon (arspinv_napi.node)
│   └── sparse_cuda_engine/            # Zero-PyTorch CUDA (sm_89) + CPU AVX2 engine, C ABI & N-API bridge
├── src/agent_retrieval/               # Python Indexer, Compiler, Analytics & Fallback Search Daemon
│   ├── daemon/                        # snapshot_indexer.py & search_daemon.py (JSON-RPC v1.5.0)
│   ├── compiler/                      # Hippocampal Entity Wiki compiler & enrich_v11.py
│   ├── storage/                       # Zvec wrappers, ARSPINV1, ripgrep, sidecar stats, sparse encoder
│   ├── strategy/                      # Query decomposition, statistical expansion, JEV constants
│   ├── judge/, benchmarks/, contracts/, config/
├── agent/                             # Node >= 22 TypeScript Agent Runtime & Eval Harness (v2.1.0)
│   ├── session-runner.ts              # Production agent session assembler
│   ├── AGENTS.md                      # Compact universal retrieval & provenance rules
│   ├── .pi/extensions/retrieval-harness.ts # Tools, spill buffers, ledger & settlement guard
│   ├── src/retrieval/                 # In-process v2.0.0 TS retrieval engine + v2.1.0 sparse-doc-encoder
│   ├── src/                           # Runtime config, SearchDaemonClient (auto|ts|python), SQLite store
│   ├── eval/                          # Offline Track-A/B/C gates, CLI preflight & ratchet suites
│   ├── scripts/                       # build-spatial-snapshot.ts, run-benchmark-eval.ts, recompute-*.ts
│   └── tests/                         # Deterministic TypeScript integration, parity & contract tests
├── tests/unit/                        # Python search daemon, compiler & normalizer unit tests
├── scripts/                           # Chart generation utilities (generate_benchmark_charts.py)
└── docs/                              # Architecture, benchmarks, references, config & SVG charts
```

---

## References & Acknowledgments

We explicitly credit the open-source repositories, interface contracts, academic papers, and community audits referenced in this project (full attribution table in [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)):

- **Code, Contracts & Inference Design**:
  - **SAG-Benchmark (`SAG2`)** — *SQL-Retrieval Augmented Generation with Query-Time Dynamic Hyperedges* (<https://github.com/Zleap-AI/SAG-Benchmark>, `MIT`): tokenizer, stopwords, `2/2/1` field weighting, and statistical expansion derived from `sag2.py` (see [`NOTICE.md`](src/agent_retrieval/storage/analyzer/NOTICE.md)).
  - **Castorini Piika (v0.3.0)** (<https://github.com/castorini/piika>): `PiSearchBackend` pluggable search contracts in [`core-schemas.ts`](agent/src/contracts/core-schemas.ts).
  - **Zero-PyTorch Inference Architecture References**: [`HappyFox001/Super-Reasoning-Engine`](https://github.com/HappyFox001/Super-Reasoning-Engine) (Roofline/SOL engineering discipline) and `laya-mlx` Apple Silicon MLX C-ABI blueprint for `v2.2.0`.
  - **`@earendil-works/pi-coding-agent` & `@earendil-works/pi-ai`**: TypeScript agent session runtime and extension hooks.
  - **Runtime Retrieval Stack**: [`Zvec`](https://github.com/alibaba/zvec), [`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1), [`ripgrep`](https://github.com/BurntSushi/ripgrep), and [`jieba`](https://github.com/fxsjy/jieba).
- **Academic Papers & Baselines Referenced**:
  - **CorpusMap**: Jeong et al., *"Follow the Entities: A Corpus Map for Agentic Search"* (`arXiv:2609.37226`) · **LLM-Wiki**: Haoliang Ming et al., *"Retrieval as Reasoning: Self-Evolving Agent-Native Retrieval via LLM-Wiki"* (`arXiv:2605.25480`) · **LightRAG** (`arXiv:2410.05779`) · **HippoRAG 2** (`arXiv:2502.14802`) · **GraphRAG** (`arXiv:2404.16130`) & **LazyGraphRAG** · **RAPTOR** (`arXiv:2401.18059`) · **Hindsight** (`arXiv:2512.12818`) · **Mem0** (`arXiv:2504.19413`) · **Zep** (`arXiv:2501.13956`) · **MemGPT/Letta** (`arXiv:2310.08560`) · **A-MEM** (`arXiv:2502.12110`) · **Linger** · **EverOS** · **Mastra OM** · **PipesHub** · **Onyx** · **HydraDB** · **EnterpriseRAG-Bench** (`arXiv:2605.05253`) · **HERB** (`arXiv:2506.23139`) · **WixQA** (`arXiv:2505.08643`) · **LoCoMo** (`arXiv:2402.17753`, [`dial481/locomo-audit`](https://github.com/dial481/locomo-audit), [`mem-eval-suite/LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined)) · **LongMemEval** (`arXiv:2410.10813`) · **MuSiQue** (`arXiv:2108.00573`) · **LogicalRAG** (`arXiv:2605.27123`).

---

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@software{agentretrieval2026,
  title   = {AgentRetrieval: Dense-Free, Byte-Anchored Universal Agentic Retrieval},
  year    = {2026},
  version = {2.1.0},
  note    = {MIT Open-Source Framework},
  license = {MIT}
}
```
