<div align="center">

# AgentRetrieval

**Dense-Free, Byte-Anchored Universal Agentic Retrieval Framework**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Retrieval](https://img.shields.io/badge/Retrieval-Dense--Free%20%7C%20No%20Vector%20DB-0284c7.svg)](docs/architecture.md)

**English** | [简体中文](README_CN.md)

</div>

---

**AgentRetrieval** is a **Dense-Free** universal retrieval and reasoning agent framework (**no dense embeddings, no ANN vector databases**). Using one unified agent architecture across multi-hop QA, `512K`-document enterprise corpora, technical knowledge bases, and long-horizon conversational memory, it outperforms open-source baselines on EnterpriseRAG-512K, LoCoMo, and MuSiQue while transparently reporting gaps against specialized dense/graph-assisted systems.

> **Core Design Philosophy: Light Pre-Processing, Heavy Post-Processing — Decoupling Data Indexing from Model Reasoning (Future-Proof Architecture)**  
> Heavy preprocessing pipelines (such as multi-layer GraphRAG or bespoke dense vector indexes) lock a system's ceiling to the model capability available at index build time—forcing costly full-corpus re-indexing or recompilation whenever foundation models advance.  
> Sharing the deferred-comprehension philosophy of Microsoft Research's [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/), AgentRetrieval adopts a **"Light Pre-Processing (Lexical/Sparse Indexing + Optional Single-Layer Byte-Anchored Entity Wiki) + Heavy Post-Processing (Universal Multi-Step Agentic Retrieval)"** paradigm: offline indexing stays low-cost and model-agnostic, while inference harnesses **Test-time Compute**. **As general-purpose foundation models continue to improve, simply swapping in a stronger model directly upgrades end-to-end retrieval and reasoning performance with zero preprocessing or index recompilation.**

### Why Dense-Free? — Architectural Trade-offs & Data Flow
- **Local-First & Consumer Hardware Footprint**: Runs with **zero GPU** in pure CPU `BM25` mode, making local agent invocation straightforward. When enabling Learned Sparse ([`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1)) for higher recall, encoding **`511,958` documents (`1,109,912` chunks)** on a single consumer **RTX 4070** finishes `neural_sparse.zvec` (`1.75 GiB`) in **`1.86 hours`** (`165.7 chunks/s`), paired with CPU `bm25.zvec` (`6.12 GiB`, `3.12 h`) and pure-body `term_stats.sqlite` (`9.33 GiB`, `2.89 h`) — zero remote ANN clusters (`Qdrant`/`Milvus`/`Vespa`) and zero dense re-embedding bills.
- **Light Pre-Processing, Heavy Query-Time Reasoning (Future-Proof Scaling)**: Rather than locking retrieval fidelity into static dense vectors or lossy multi-layer hierarchical summaries, AgentRetrieval keeps preprocessing lightweight: massive or raw-text corpora (`EnterpriseRAG-512K`, `LongMemEval-S`, `MuSiQue`) run with **`0` offline Wiki compilation**, while entity-dense corpora (`LoCoMo`, `HERB`, `WixQA`) build only a single-layer, partition-isolated **Entity Resolution** sidecar card set bound to exact byte offsets to eliminate aliasing and homonym confusion. Because intelligence lives in **query-time multi-step retrieval and verification**, swapping in stronger reasoning LLMs directly boosts performance without touching stored indexes.
- **Byte-Exact Provenance & One Universal Harness**: Every factual claim must cite SHA-256 `ReadReceipt` slices read directly from `raw_utf8.bin` under one unified prompt and tool surface across all 6 benchmarks.

Core components:
1. **Hot-Resident 5-Layer Dense-Free Search Daemon** ([`search_daemon.py`](src/agent_retrieval/daemon/search_daemon.py)): Combines `BM25` + `OpenSearch Neural Sparse` + `ripgrep` regex anchors (with optional opt-in LogicalRAG-style CNF `LocalWindow` co-occurrence via `--enable-local-window`, default OFF in autonomous mode) + pure-body corpus term statistics (`term_stats.sqlite`) + `SORT_ONLY` semantic reranking (`jev-1.14.0`).
2. **Lossless Hippocampal Entity Wiki Compiler & Event Ledger** ([`hippocampal_compiler.py`](src/agent_retrieval/compiler/hippocampal_compiler.py) + [`enrich_v11.py`](src/agent_retrieval/compiler/enrich_v11.py)): Partition-isolated sidecar entity cards, Canonical 10-key metadata, Dead-End tracking, and queryable SQLite `kg_events` timelines bound to exact UTF-8 byte coordinates.
3. **Byte-Exact Spatial Store & Provenance Auditing** ([`sqlite-spatial-snapshot.ts`](agent/src/storage/sqlite-spatial-snapshot.ts)): Contiguous `raw_utf8.bin` pread slices emitting SHA-256 `ReadReceipt` tokens and exact 1-based line coordinates `[doc_id#Lstart-Lend]`.
4. **File-First Agent Harness & Pre-Settlement Audit** ([`retrieval-harness.ts`](agent/.pi/extensions/retrieval-harness.ts) + [`AGENTS.md`](agent/AGENTS.md)): Score-free candidate overviews spilled to `search_results/srch_N.md`, deterministic `ReadReceipt` checks, and a stateless [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts).

---

## Benchmark Performance vs. Published SOTA

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval vs Open-Source and Closed SOTA Baselines" width="100%"/>
</p>

All evaluations follow each benchmark's **official scoring metric** under one universal **Dense-Free** agent running **OpenAI `gpt-6.1-terra`** (`--thinking-level medium`, `adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`, deterministic unseen split sampling `seed=20261127`; `LoCoMo`, `HERB`, `WixQA`, and `LongMemEval-S` have `0` overlap against prior `dev` runs):

| Benchmark | Eval Set | Official Metric | Ours (Dense-Free) | Open-Source Baselines (5+ Papers / Repos) | Closed / Paper Ref |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=150` (`512K` docs) | **Official Overall** | **86.97** | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` *(Dense+KG)* · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · codos.ai `92.64` · [HydraDB](https://hydradb.com) `88.70` · OpenAI File Search `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=100` (`Unseen`) | **Cat 1–4 J-Score** | **95.65** | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.61` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` · [MemGPT/Letta](https://github.com/letta-ai/letta) `74.00` · [Mem0ᵍ](https://github.com/mem0ai/mem0) `68.40` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · [A-MEM](https://arxiv.org/abs/2502.12110) `48.40` *(Human `87.90`)* |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=100` (`Unseen`) | **Content Quality** | **75.74** | [HERB Benchmark](https://github.com/SalesforceAIResearch/HERB) *(GPT-4o ReAct All-Query `32.96`)* | Gemini-2.5-Flash Long-Ctx `76.55` · [CorpusMap Top](https://arxiv.org/abs/2609.37226) `69.97` · Oracle `66.90` · CM (`GPT-5.5`) `64.37` · Raw (`GPT-5.5`) `62.31` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=100` (`Unseen`) | **LLM Judge / Factuality** | **87.00%** *(Exp `95.12%`, Sim `81.36%`)* | `BM25+GPT-4o` `83.0` (`Exp`) / `76.0` (`Sim`) · `BM25+Claude-3.7` `80.0` (`Exp`) / `74.0` (`Sim`) | `E5+GPT-4o` `85.0` (`Exp`) / `77.0` (`Sim`) · [CM (Sol)](https://arxiv.org/abs/2609.37226) `72.78` · CM (`GPT-5.5`) `70.68` · Raw (`5.5`) `67.51` *(`WixQA-79`)* |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** | `n=100` (`Unseen`) | **Overall Accuracy** | **88.00%** | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mem0](https://github.com/mem0ai/mem0) `94.40%` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.00%` · [Mastra OM](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle GPT-4o `82.4%` · Full-Ctx GPT-4o `60.2%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=80` (`dev`) | **Answer F1** *(EM)* | **79.93** *(`70.97`)* | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` *(`63.40`)* · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` *(`55.00`)* · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` *(`51.40`)* · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` *(`48.20`)* · [RAPTOR](https://github.com/parthsarthi03/raptor) `52.20` *(`44.20`)* | Agentic SAG2 `R@10 95.39%` *(vs Ours Disc `97.45%`)* |

> **Evaluation Scope & Reference Disclaimer (For Reference Only — Not Authoritative)**: Published SOTA figures above are typically evaluated on **full benchmark splits** or specific paper subsets (`WixQA-ExpertWritten` vs `WixQA-Simulated` vs 79-q multi-article `WixQA-79`, `HERB` long-context vs full RAG), **and differ in both sample sizes and reasoning/judge models**. Due to API and token budget constraints, our runs evaluate OpenAI **`gpt-6.1-terra`** on **random sampled subsets** (`n=150` out of 500 on EnterpriseRAG-Bench; `n=100` unseen on LoCoMo, HERB, WixQA, LongMemEval-S; `n=80` on MuSiQue), whereas baseline repositories and papers (such as `EverOS`, `Mem0`, `WixQA`, `LongMemEval`, and `CorpusMap`) commonly report results using models such as **`GPT-4.1-mini`, `GPT-4o`, `GPT-4o-mini`, or `GPT-5.5`**. Furthermore, on `WixQA` (`41` ExpertWritten + `59` Simulated unseen queries, `95.0%` Discovered / `89.0%` Read Recall vs. `BM25` `73%/55%` and `E5` `81%/67%`), our **`87.00%`** (`Exp 95.12%`, `Sim 81.36%`) is **Binary LLM-as-a-Judge (`CORRECT`/`WRONG`)**, whereas `WixQA` (`arXiv:2505.08643`) & `CorpusMap` (`arXiv:2609.37226`) report **1–5 normalized continuous LLM Factuality (`0–100`)**. Because sample counts, splits, rubrics, and underlying models all differ, **this comparison is strictly for reference and does not constitute an apples-to-apples or authoritative leaderboard ranking**, and our single universal **Dense-Free** agent still trails specialized dense/graph systems ([PipesHub](https://github.com/pipeshub-ai/pipeshub-ai), [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard), [HydraDB](https://hydradb.com), [Hindsight](https://github.com/vectorize-io/hindsight), [Mem0](https://github.com/mem0ai/mem0), [Zep](https://arxiv.org/abs/2501.13956)).

### Trade-offs, Latency Anatomy & Known Failure Modes

1. **Latency Distribution (`Avg / P50 / P95 / P99`) & Bottleneck Decomposition** (`gpt-6.1-terra`, `adaptive_hybrid` + `jev-1.14.0`):

| Benchmark (`n`) | Offline Wiki | Avg | P50 | P95 | P99 | SearchDaemon (`BM25+Sparse+rg+JEV`) | Agent LLM + Read + Audit | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LoCoMo** (`n=100`) | Entity Wiki | `19.1s` | `16.4s` | `33.2s` | `40.0s` | `4.7s` (`24.8%`) | **`14.4s` (`75.2%`)** | `83,160` |
| **LongMemEval-S** (`n=100`) | `0` Wiki | `23.3s` | `20.4s` | `37.6s` | `57.1s` | `7.4s` (`31.7%`) | **`15.9s` (`68.3%`)** | `81,204` |
| **WixQA** (`n=100`) | Entity Wiki | `27.7s` | `26.7s` | `41.7s` | `50.4s` | `5.7s` (`20.5%`) | **`22.0s` (`79.5%`)** | `95,280` |
| **HERB** (`n=100`) | Entity Wiki | `36.1s` | `32.6s` | `59.4s` | `71.4s` | `7.0s` (`19.5%`) | **`29.1s` (`80.5%`)** | `159,339` |
| **EnterpriseRAG-512K** (`n=150`) | `0` Wiki (`1.11M` chunks) | `95.3s` | `74.2s` | `220.7s` | `274.5s` | **`65.3s` (`68.5%`)** | `30.0s` (`31.5%`) | `133,104` |

   - **Where Latency Goes**: On `<=10K`-doc corpora, the local SearchDaemon finishes in **`4.7s–7.4s`** total per query, and **`68%–81%`** of wall clock is multi-turn Agent LLM generation + network RTT + final audit. At `512K` scale (`1.11M` chunks), the bottleneck **flips to `SearchDaemon` (`65.3s`, `68.5%`)** due to `9.3 GiB` `term_stats.sqlite` co-occurrence expansion, `Zvec` BM25/Sparse scans, and 2-round `jev-1.14.0` HTTP reranking — making local/in-memory `term_stats` sharding and faster local rerankers the top latency-compression targets.

2. **Where Dense-Free Still Falls Short (Concrete Observed Failure Cases)**:
   - **Insider Jargon & Zero-Lexical-Overlap Paraphrasing (`EnterpriseRAG-512K`)**: Pure lexical + `105k`-vocab sparse encoders struggle when questions paraphrase proprietary engineering slang without keyword overlap — e.g. **`qst_0267`** asks about *"preventing switching to a slower attention implementation due to temporary scratch memory growth"*, whereas the target doc uses **`per-pool workspace "watermark"`** and **`paged-attn kernel fallback`**; **`qst_0184`** asks about *"running model serving inside their own isolated network"*, while the thread labels it *"private hosting architecture review"*.
   - **Look-Alike Flag / Identifier Collisions (`EnterpriseRAG-512K`)**: In **`qst_0207`**, the query asks for a tool-invocation kill switch without naming it, causing lexical matching to surface a similar streaming flag (`ff_obs_streaming`) instead of `obs.route_tags_tool_calls`.
   - **Implicit Temporal Anchors & Wide-Fan-Out Enumeration**: On `LongMemEval-S`, `temporal-reasoning` (`77.8%`) trails specialized temporal-KG memory systems (`Hindsight` / `Zep`) when multi-session relative dates are ambiguous; on `HERB`, answers fragmented across `40+` Slack/PR threads occasionally hit the `96 KiB` per-query read cap.

3. **Controlled `LocalWindow` Ablation & Default-OFF Engineering Choice**:
   - In a controlled `EnterpriseRAG-512K` (`n=150`) comparison (`LocalWindow ON` vs. `OFF`), defaulting `LocalWindow` to `OFF` (`disableLocalWindow: true`) in `PRODUCTION_AUTONOMOUS_CONFIG` maintains `92.00%` Gate-A Pass Rate (`138/150`), improves Read Document Recall (`91.66% -> 92.61%`, `+0.95 pp`) and Discovered Recall (`92.90% -> 93.26%`), and eliminates premature pruning (`F3_PRUNED_EARLY: 2 -> 0`), while `Official Overall` (`85.20` vs. `86.97`) differs primarily due to synthesis/judge variance on queries that never invoked `LocalWindow`.
   - Importantly, this empirical result does **not** disprove LLM-driven boolean retrieval ([LogicalRAG](https://arxiv.org/abs/2605.27123)): on top of an already strong `BM25 + Neural Sparse + ripgrep + JEV` hybrid stack, unconditional RRF fusion of broad CNF filters adds ranking noise when candidates fail to converge narrowly. We therefore keep the upgraded CNF `LocalWindow` module (`must_cooccur_groups`, Wiki alias bridging, quorum fallback, `[LocalWindow Explain]`) intact as opt-in (`--enable-local-window`) for targeted boolean-filtering workloads and future convergence-gated pre-filter research.

See [docs/benchmarks.md](docs/benchmarks.md) for category/subset breakdowns, latency tables, and full reproduction commands.

---

## Architecture & Agent Runtime Overview

```mermaid
flowchart LR
    Docs["Raw Corpus (JSONL)"] --> Comp["Hippocampal Entity Wiki Compiler & v1.1 Enrich (Python)"]
    Comp --> Store["Spatial Store & Indexer (SQLite WAL + kg_events + raw_utf8.bin + Zvec + rg)"]
    Store <-->|"stdio JSON-RPC v1.5.0"| Daemon["Hot-Resident Dense-Free Search Daemon (BM25 + Sparse + rg + JEV)"]
    Daemon <-->|"srch_N.md Manifest"| Harness["Universal Agent Harness (TS / Pi SDK + AGENTS.md)"]
    Store -->|"UTF-8 Pread + SHA-256 ReadReceipt"| Harness
    Harness -->|"0 tool_calls"| Gate["Pre-Settlement Audit (ReadReceipt + PreDeliveryEvaluator)"]
    Gate -->|"REVISE"| Harness
    Gate -->|"PASS"| Ans["Verified Cited Answer"]
```

### Agent Action Surface & Settlement Guard
- **`bm25_search`**: Multi-condition query funnel with inline `confirmed_facts` / `missing_gaps` state fields; spills score-free candidate overviews + `~360`-char windows into `search_results/srch_N.md`.
- **`read_node`**: Byte-exact `raw_utf8.bin` pread slices (`8 KiB` raw / `32 KiB` sidecar Wiki) returning `[doc_id#Lstart-Lend]` coordinates and tamper-evident SHA-256 `ReadReceipt`s.
- **`read` & `compute_helper`**: Progressive inspection of `search_results/srch_N.md` manifests plus deterministic date arithmetic (`date_diff`, `date_offset`, `sort_events`, `eval_math`).
- **`query_entity_ledger`** *(when Entity Wiki / `kg_events` is compiled)*: Structured SQLite timeline queries across canonical entity state transitions bound to source byte offsets.
- **Two-Layer Settlement (`agent_before_settle`)**: Layer-1 validates `ReadReceipt` coverage and blocks Wiki-only citations; Layer-2 runs stateless [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts) (max 1 `REVISE` round) against `[Cited Lines]` evidence packets.

Deep dive into every plane, invariant, and schema in [docs/architecture.md](docs/architecture.md).

---

## Quickstart

### Prerequisites
- **Python**: `3.12` (managed via [`uv`](https://docs.astral.sh/uv/))
- **Node.js**: `>= 22.0` (`--experimental-strip-types` and built-in `node:sqlite`)
- **System CLI**: [`ripgrep` (`rg`)](https://github.com/BurntSushi/ripgrep) on `PATH`
- **Optional Upgrades**: Local [`opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) weights (`AR_SPARSE_MODEL_DIR`) for `adaptive_hybrid`, and `AR_JEV_API_KEY` for `jev-1.14.0` `SORT_ONLY` reranking.

### 1. Install Dependencies & Configure `.env`

```bash
# Python environment
uv sync

# TypeScript runtime dependencies
cd agent && npm install && cd ..

# Configure API keys & paths (never commit .env)
cp .env.example .env
# Edit .env and set AR_OPENAI_API_KEY (or OPENAI_API_KEY), AR_OPENAI_BASE_URL, AR_OPENAI_MODEL
```

| Profile | Required Env Vars | Search Mode | Hardware |
| :--- | :--- | :--- | :--- |
| **Zero-GPU BM25-Only** *(Quickest Start)* | `AR_OPENAI_API_KEY`, `AR_OPENAI_BASE_URL`, `AR_OPENAI_MODEL` | `--lexical-profile statistical_bm25_v1` | CPU only |
| **Full Adaptive Hybrid** *(Recommended)* | `+ AR_SPARSE_MODEL_DIR` + `--build-sparse` | `--lexical-profile adaptive_hybrid` | CUDA GPU or CPU |
| **Adaptive Hybrid + JEV Rerank** | `+ AR_JEV_API_KEY` (or `AR_JEV_KEY_FILE`) | `+ --enable-jev-rerank` | CUDA/CPU + JEV API |

See [`.env.example`](.env.example) and [docs/configuration.md](docs/configuration.md) for `AR_GLM_*`, `AR_DEEPSEEK_*`, and budget controls.

#### Download the Learned Sparse Encoder *(Optional — Required for `adaptive_hybrid`)*

If you run in pure CPU BM25 mode (`--lexical-profile statistical_bm25_v1`), no extra model download is required. To enable **`adaptive_hybrid`** or **`neural_sparse_opensearch_v1`**, download the exact encoder [`opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) into the default auto-detected directory `./models/opensearch-neural-sparse-encoding-multilingual-v1`:

```bash
# Option 1 (Recommended): Hugging Face CLI bundled in .venv
.venv/bin/hf download opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
  --local-dir ./models/opensearch-neural-sparse-encoding-multilingual-v1

# Option 2: Git LFS clone
# git lfs install && git clone https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
#   ./models/opensearch-neural-sparse-encoding-multilingual-v1
```

If stored elsewhere, set `AR_SPARSE_MODEL_DIR=/path/to/opensearch-neural-sparse-encoding-multilingual-v1` in `.env`, then pass `--build-sparse` when running `snapshot_indexer`.

### 2. Verify All Deterministic Tests & Session Assembly

```bash
.venv/bin/pytest tests/unit/ -v
cd agent && npm test && npm run smoke && npm run preflight && cd ..
```

### 3. End-to-End Pipeline & Benchmark Evaluation

Below is a consistent `musique` walkthrough (use `locomo`, `herb`, `wixqa`, `longmemeval_v1`, or `enterpriserag_bench` identically):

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

Write documents matching [`NormalizedCorpusDocSchema`](agent/src/contracts/core-schemas.ts) to `./var/normalized_benchmarks/my_corpus/corpus.normalized.jsonl` (one JSON object per line):

```json
{"benchmark_id":"my_corpus","doc_id":"doc_001","source_uri":"kb/dns-setup.md","doc_type":"MARKDOWN","title":"Custom Domain DNS Setup","raw_utf8_text":"# Custom Domain DNS\nAdd a CNAME record pointing to...","native_metadata":{"team":"platform"}}
```

Supported `doc_type` values are `"MARKDOWN"`, `"FLAT_TEXT"`, `"JSON_DOC"`, and `"AI_CONVERSATION"`. Then call [`buildSpatialSnapshotFromJsonl()`](agent/src/storage/sqlite-spatial-snapshot.ts), run `snapshot_indexer`, and embed [`createRetrievalAgentSession()`](agent/session-runner.ts) directly — see [docs/modular-integration.md](docs/modular-integration.md) for runnable TypeScript snippets.

---

## Modular Reuse & Documentation Index

AgentRetrieval is structured as four loosely coupled building blocks (`SearchDaemonClient`, `SqliteSpatialSnapshotStore`, `hippocampal_compiler.py`, and `createRetrievalAgentSession()`) so you can adopt the full agent loop or embed individual planes:

| Document | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Dual-plane topology, 5-layer Dense-Free funnel, Hippocampal Compiler Pass 1–4 + Sec-7 backfill, settlement invariants |
| [docs/benchmarks.md](docs/benchmarks.md) | Full-scale `512K` & `4 × 100` unseen breakdowns, official metric formulas, and exact evaluation CLI commands |
| [docs/configuration.md](docs/configuration.md) | `.env` variables, TypeScript runtime presets, `GlobalBudgetController` limits, and 6 partition isolation modes |
| [docs/modular-integration.md](docs/modular-integration.md) | Copy-paste TypeScript & CLI snippets for standalone search daemon, spatial store, wiki compiler, and session embedding |
| [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md) | Complete bibliography, open-source vs. closed taxonomy, code attributions, and audit references |

---

## Repository Layout

```text
.
├── README.md                          # English overview & quickstart
├── README_CN.md                       # 简体中文文档与快速开始
├── LICENSE                            # MIT License
├── pyproject.toml                     # Python 3.12 package & CLI entrypoints (ar-*)
├── .env.example                       # Sanitized environment configuration template
├── src/agent_retrieval/               # Python Search Daemon, Compiler & Normalizers
│   ├── daemon/                        # search_daemon.py (JSON-RPC v1.5.0) & snapshot_indexer.py
│   ├── compiler/                      # Hippocampal Entity Wiki compiler & enrich_v11.py
│   ├── storage/                       # Zvec wrappers, ripgrep adapter, sidecar stats, sparse encoder
│   ├── strategy/                      # Query decomposition, statistical expansion, JEV constants
│   ├── judge/                         # Classifier client, cache & cost tracking
│   ├── benchmarks/                    # Unified corpus & query normalizers
│   ├── contracts/                     # Shared Pydantic models & typed RPC contracts
│   └── config/                        # Env/secret loader (OpenAI-Compat, GLM, DeepSeek, JEV)
├── agent/                             # Node >= 22 TypeScript Agent Runtime & Eval Harness
│   ├── session-runner.ts              # Production agent session assembler
│   ├── AGENTS.md                      # Compact universal retrieval & provenance rules
│   ├── .pi/extensions/retrieval-harness.ts # Tools, spill buffers, ledger & settlement guard
│   ├── src/                           # Runtime config, SearchDaemonClient, SQLite store, metrics
│   ├── eval/                          # Offline Track-A/B/C gates, CLI preflight & ratchet suites
│   ├── scripts/                       # build-spatial-snapshot.ts, run-benchmark-eval.ts (--split)
│   └── tests/                         # Deterministic TypeScript integration & contract tests
├── tests/unit/                        # Python search daemon, compiler & normalizer unit tests
├── scripts/                           # Chart generation utilities (generate_benchmark_charts.py)
└── docs/                              # Architecture, benchmarks, references, config & SVG charts
```

---

## References & Acknowledgments

We explicitly credit the open-source repositories, interface contracts, academic papers, and community audits referenced in this project (full attribution table in [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)):

- **Code, Contracts & Core Engines**:
  - **SAG-Benchmark (`SAG2`)** — *SQL-Retrieval Augmented Generation with Query-Time Dynamic Hyperedges* (<https://github.com/Zleap-AI/SAG-Benchmark>, `MIT`): tokenizer, stopwords, `2/2/1` field weighting, and statistical expansion derived from `sag2.py` (see [`NOTICE.md`](src/agent_retrieval/storage/analyzer/NOTICE.md)).
  - **Castorini Piika (v0.3.0)** (<https://github.com/castorini/piika>): `PiSearchBackend` pluggable search contracts in [`core-schemas.ts`](agent/src/contracts/core-schemas.ts).
  - **`@earendil-works/pi-coding-agent` & `@earendil-works/pi-ai`**: TypeScript agent session runtime and extension hooks.
  - **Runtime Retrieval Stack**: [`Zvec`](https://github.com/alibaba/zvec), [`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1), [`ripgrep`](https://github.com/BurntSushi/ripgrep), and [`jieba`](https://github.com/fxsjy/jieba).
- **Academic Papers & Baselines Referenced**:
  - **CorpusMap**: Jeong et al., *"Follow the Entities: A Corpus Map for Agentic Search"* (`arXiv:2609.37226`, <https://arxiv.org/abs/2609.37226>; includes HERB and `CM (Sol)`/`GPT-5.5` WixQA-79 baselines)
  - **LLM-Wiki**: Haoliang Ming et al., *"Retrieval as Reasoning: Self-Evolving Agent-Native Retrieval via LLM-Wiki"* (`arXiv:2605.25480`, <https://arxiv.org/abs/2605.25480>; Table 1 MuSiQue baselines below)
  - **LightRAG**: Guo et al., *"LightRAG: Simple and Fast Retrieval-Augmented Generation"* (`arXiv:2410.05779`, <https://arxiv.org/abs/2410.05779> · <https://github.com/HKUDS/LightRAG>)
  - **HippoRAG 2**: Gutiérrez et al., *"From RAG to Memory: Non-Parametric Continual Learning for Large Language Models"* (`arXiv:2502.14802`, <https://arxiv.org/abs/2502.14802> · <https://github.com/OSU-NLP-Group/HippoRAG>)
  - **GraphRAG & LazyGraphRAG**: Edge et al., *"From Local to Global: A Graph RAG Approach to Query-Focused Summarization"* (`arXiv:2404.16130`, <https://arxiv.org/abs/2404.16130> · <https://github.com/microsoft/graphrag>); Microsoft Research *LazyGraphRAG* (aligned "light preprocessing / query-time test-time compute" paradigm: <https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/>)
  - **RAPTOR**: Sarthi et al., *"RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"* (`arXiv:2401.18059`, <https://arxiv.org/abs/2401.18059> · <https://github.com/parthsarthi03/raptor>)
  - **Hindsight**: *"Hindsight is 20/20: Building Agent Memory that Retains, Recalls, and Reflects"* (`arXiv:2512.12818`, <https://arxiv.org/abs/2512.12818> · <https://github.com/vectorize-io/hindsight>)
  - **Mem0**: *"Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory"* (`arXiv:2504.19413`, <https://arxiv.org/abs/2504.19413> · <https://github.com/mem0ai/mem0>)
  - **Zep**: Rasmussen et al., *"Zep: A Temporal Knowledge Graph Architecture for Agent Memory"* (`arXiv:2501.13956`, <https://arxiv.org/abs/2501.13956>)
  - **MemGPT (Letta)**: Packer et al., *"MemGPT: Towards LLMs as Operating Systems"* (`arXiv:2310.08560`, <https://arxiv.org/abs/2310.08560> · <https://github.com/letta-ai/letta>)
  - **A-MEM**: Xu et al., *"A-MEM: Agentic Memory for LLM Agents"* (`arXiv:2502.12110`, <https://arxiv.org/abs/2502.12110> · <https://github.com/agiresearch/A-mem>)
  - **Linger**: <https://github.com/simplexai-labs/linger> · **EverOS**: <https://github.com/EverMind-AI/EverOS> · **Mastra Observational Memory**: <https://github.com/mastra-ai/mastra> · **PipesHub**: <https://github.com/pipeshub-ai/pipeshub-ai> · **Onyx**: <https://github.com/onyx-dot-app/onyx> · **HydraDB**: <https://hydradb.com>
  - **EnterpriseRAG-Bench & BM25 Wins at Scale**: *"EnterpriseRAG-Bench: A RAG Benchmark for Company Internal Knowledge"* (`arXiv:2605.05253`, <https://arxiv.org/abs/2605.05253>) & *"BM25 Wins at Scale: A Scaling Study of Retrieval-Augmented Generation Paradigms"* (`arXiv:2607.26497`, <https://arxiv.org/abs/2607.26497>)
  - **CoALA**: Sumers et al., *"Cognitive Architectures for Language Agents"* (`arXiv:2309.02427`, <https://arxiv.org/abs/2309.02427>) · **HtmlRAG**: Tan et al., *"HtmlRAG: HTML is Better Than Plain Text for Modeling Retrieved Knowledge in RAG Systems"* (`arXiv:2411.02959`, <https://arxiv.org/abs/2411.02959>)
  - **LogicalRAG**: *"Rethinking Agentic RAG: Toward LLM-Driven Logical Retrieval Beyond Embeddings"* (`arXiv:2605.27123`, <https://arxiv.org/abs/2605.27123>)
- **Benchmarks & Community Audits**:
  - **EnterpriseRAG-Bench**: <https://github.com/onyx-dot-app/EnterpriseRAG-Bench> · [Leaderboard](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard)
  - **HERB**: *"Benchmarking Deep Search over Heterogeneous Enterprise Data"* (`arXiv:2506.23139`, <https://arxiv.org/abs/2506.23139> · <https://github.com/SalesforceAIResearch/HERB>)
  - **WixQA**: *"WixQA: A Multi-Dataset Benchmark for Enterprise Retrieval-Augmented Generation"* (`arXiv:2505.08643`, <https://arxiv.org/abs/2505.08643> · [HuggingFace Dataset](https://huggingface.co/datasets/Wix/WixQA))
  - **LoCoMo**: Maharana et al., *"Evaluating Very Long-Term Conversational Memory of LLM Agents"* (`arXiv:2402.17753`, <https://arxiv.org/abs/2402.17753> · <https://github.com/snap-research/locomo>)
  - **LongMemEval**: Wu et al., *"LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"* (`ICLR 2025`, `arXiv:2410.10813`, <https://arxiv.org/abs/2410.10813>)
  - **MuSiQue**: Trivedi et al., *"MuSiQue: Multihop Questions via Single-hop Question Composition"* (`TACL 2022`, `arXiv:2108.00573`, <https://arxiv.org/abs/2108.00573>)
  - **LoCoMo Audits**: [`dial481/locomo-audit`](https://github.com/dial481/locomo-audit) and [`mem-eval-suite/LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined)

---

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@software{agentretrieval2026,
  title   = {AgentRetrieval: Dense-Free, Byte-Anchored Universal Agentic Retrieval},
  year    = {2026},
  note    = {MIT Open-Source Framework},
  license = {MIT}
}
```
