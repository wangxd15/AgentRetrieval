<div align="center">

# AgentRetrieval

**Dense-Free, Byte-Anchored Universal Agentic Retrieval Framework**

[![Release](https://img.shields.io/badge/Release-v2.2.0-0ea5e9.svg)](agent/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

**English** | [简体中文](README_CN.md)

</div>

---

**AgentRetrieval** is a **Dense-Free** universal retrieval and reasoning agent framework (**no dense embeddings, no ANN vector databases**). Built around **minimal fixed offline asset investment ("Light Pre-Processing, Heavy Post-Processing")**, it pairs lossless UTF-8 storage and lexical/sparse indices (`BM25 + Learned Sparse + ripgrep + optional single-layer Entity Wiki`) with an in-process TypeScript + C++17 Node-API runtime, a zero-PyTorch multi-platform sparse inference engine across Linux and macOS, byte-exact `ReadReceipt` provenance, and an offline **Dual-Loop Reflective Harness Evolution** pipeline.

- **Light Pre-Processing, Heavy Post-Processing (Scales with Stronger LLMs)**: Designed independently to avoid brittle embedding lock-in and costly write-time graph rebuilds; intelligence stays in query-time retrieval and multi-stage verification (`PreDeliveryEvaluator` + `CleanContextFinalizer`), so stronger foundation models lift accuracy without re-indexing—independently converging with Microsoft Research's [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) and [Raw-RAG](https://arxiv.org/abs/2610.30755) (`89.93%`).
- **Dense-Free Multi-Platform Native Inference**: In-process Node.js `TsSearchEngine` + `arspinv_napi.node` paired with a zero-PyTorch Learned Sparse engine sharing a uniform C ABI across **Linux CUDA (`sm_89`)**, **Linux AVX2/F16C CPU**, **Apple M4 Max Metal FP16 GPU**, and **Apple M4 Max Accelerate AMX CPU**.
- **Verifiable Provenance & Dual-Loop Self-Evolution**: Every factual claim cites byte-exact `[doc_id#Lstart-Lend]` spans with SHA-256 `ReadReceipt`s under one universal harness; failed traces cluster into deterministic funnel error codes (`F1`–`F5`) to drive anti-overfit, 3-tier-gated harness improvements—independently converging with [GEPA](https://arxiv.org/abs/2507.19457).

---

## Benchmark Results

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="Accuracy vs. Open-Source and Commercial Baselines" width="100%"/>
</p>

| Benchmark (`n`) | Current Score | Official Metric & Formula | Eval Split & Takeaways |
| :--- | :---: | :--- | :--- |
| **EnterpriseRAG** (`200`) | **`85.71`** | **Official Overall**: $\frac{1}{N}\sum_{i=1}^{N} C_i \cdot P_i$ (`88.50%` binary correctness × `90.75%` completeness; any factual error sets $C_i=0$) | `511,958` docs / `1.11M` chunks; `100%` abstention, `96.36%` recall; up `+2.43` from `83.28`, ahead of `Onyx 72.40` & `OpenAI 61.03`. |
| **LoCoMo** (`245`) | **`94.38`** *(`94.69%` All-5)* | **Refined J-Score / All-5**: [`LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined) + [`dial481`](https://github.com/dial481/locomo-audit) non-destructive audit (`232/245 = 94.69%` All-5; `94.38` category-weighted J-Score) | All `245` queries (`0` excluded); raw unfiltered `93.26` J-Score / `93.88%` All-5; `99.39%` recall. |
| **HERB** (`100`) | **`77.14`** | **Content Quality (`0–100`)**: CorpusMap rubric combining synthesis quality & atomic nugget recall (`91.05%` nugget recall) | `64%` unseen across all `26` enterprise products (`87.00%` LLM judge); beats `CorpusMap Top 69.97` & `Oracle 66.90`. |
| **WixQA** (`100`) | **`73.69`** | **CorpusMap Quality (`0–100`)**: Fine-grained Help-Center answer quality (`87.00%` LLM judge, `96.0%` expert-written) | `50` expert + `50` simulated (`74%` unseen); beats `CorpusMap (Sol) 72.78`. |
| **LongMemEval** (`100`) | **`91.00%`** | **Overall Accuracy**: Unweighted semantic accuracy across single/multi-session, temporal, update & abstention (`89.00%` official LLM, `92.19%` macro) | `74%` unseen, **zero compiled Wiki (`0-Wiki`)**, `99.79%` evidence discovery; beats `Zep 90.20%` & `Raw-RAG 89.93%`. |
| **MuSiQue** (`250`) | **`75.50`** F1 *(`66.00` EM)* | **Answer F1 / EM**: SQuAD token-level F1 & Exact Match (`76.40` support F1, `83.60%` LLM judge pass) | `7,009`-doc LLM-Wiki aligned pool (`96.57%` recall); beats `LLM-Wiki 73.90 / 63.40` & `LightRAG 65.90 / 55.00`. |

- **Model & Test Hardware**: Evaluated with `gpt-6.1-terra` (`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`) on Linux (`Intel Core i7-8700K`, `48 GB RAM`, `NVIDIA RTX 4070 SUPER 12 GB`) and macOS (`Apple M4 Max 16-core`, `64 GB Unified Memory`); full breakdowns in [docs/benchmarks.md](docs/benchmarks.md).

---

## Efficiency & Latency

### Self-Comparison vs. Initial Version

| Benchmark (`n`) | Initial Token | Current Token | Token Delta | Avg Latency | Initial `P95 / P99` | Current `P95 / P99` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **EnterpriseRAG** (`200`) | `132.7K` | **`117.5K`** | **`↓ 11.4%`** | `49.2s` | `216s / 284s` | **`123s / 185s`** |
| **MuSiQue** (`250`) | `107.1K` | **`73.9K`** | **`↓ 31.1%`** | `36.2s` | `93s / 114s` | **`82s / 116s`** |
| **HERB** (`100`) | `159.3K` | **`132.6K`** | **`↓ 16.8%`** | `52.2s` | `59s / 71s` | `99s / 114s` |
| **LongMemEval** (`100`) | `81.2K` | **`68.5K`** | **`↓ 15.7%`** | `25.9s` | `38s / 57s` | `46s / 56s` |
| **LoCoMo** (`245`) | `83.2K` | **`72.4K`** | **`↓ 12.9%`** | `26.3s` | `33s / 40s` | `52s / 74s` |
| **WixQA** (`100`) | `95.3K` | **`94.9K`** | **`↓ 0.4%`** | `51.0s` | `42s / 50s` | `100s / 123s` |

### Three-Tier End-to-End Latency Breakdown

> `End-to-End Latency ≈ Local Retrieval (~1%–3%) + Remote JEV Rerank (~6%–14%) + Upstream LLM API (83%–93%)`

| Latency Component | Measured Speed per Call | Share of E2E Query Time | Role |
| :--- | :--- | :---: | :--- |
| **Local Retrieval** (`TS + arspinv_napi.node + rg + SQLite`) | `5–18 ms` (LoCoMo/HERB/LongMem local-only); `105–292 ms` warm TS hybrid; `1.15 s` @ 512K (`13.18 ms` N-API Top-50) | **`~1% – 3%`** | Local compute is sub-second and `1.2x–10.5x` faster than Python (`[V3.4]`). |
| **Remote JEV Rerank** (`jev-1.14.0 SORT_ONLY`) | `1.56 – 5.34 s` per HTTP round-trip | **`~6% – 14%`** | External rerank network call (combined `SearchDaemon+JEV`: `2.05–8.54 s` = `6.7%–17.4%`). |
| **Upstream LLM API** (`Agent + Evaluator + Finalizer`) | `22.2 – 48.7 s` per query | **`82.6% – 93.3%`** | Primary runtime bottleneck governed by external reasoning throughput & RTT. |

### Zero-PyTorch Native Learned Sparse Engine (4 Platforms)

| Platform & Hardware | Backend Mode | Single `512`-Token Chunk | Batched Amortized (`512`-Tok) | Memory Footprint | Speedup vs. PyTorch |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linux GPU** (`RTX 4070 SUPER`, `sm_89`) | CUDA `FP16` / `BF16` | **`3.65 ms`** *(E2E `5.13 ms`)* | **`3.2 ms / chunk`** (`158.4K tok/s`) | **`636 MiB`** VRAM | **`6.1x`** single · **`3.5x`** batch |
| **macOS GPU** (`Apple M4 Max`, `64 GB`) | Metal `FP16` Native | **`34.56 ms`** | **`19.0 ms / chunk`** (`27.0K tok/s`) | **`492 MB`** Unified | **`3.6x`** vs CPU · **`2.6x`** vs MPS |
| **macOS CPU** (`Apple M4 Max`) | Accelerate `AMX` | **`125.14 ms`** | **`76.6 ms / chunk`** (`6.7K tok/s`) | **`779 MB`** Unified | **`2.3x`** batch vs CPU |
| **Linux CPU** (`i7-8700K`, `AVX2`) | `INT8` Native | **`435.97 ms`** | **`316.7 ms / chunk`** (`1.6K tok/s`) | **`427 MiB`** RSS | **`2.1x`** single · **`6.5x`** batch |

- Batched amortized latency is normalized to one `512`-token chunk (`512 ÷ measured tok/s`); full `L=64 / 256 / 512` sweeps are in [docs/benchmarks.md](docs/benchmarks.md). Encoding a full **~5,000-token article** (`10 × 512`-token chunks) finishes in **~32 ms** on RTX 4070 SUPER, **~190 ms** on M4 Max Metal GPU, **~0.77 s** on M4 Max CPU, and **~3.2 s** on `i7-8700K` CPU.
- **Why Speedups Vary by Regime (`RTX 4070 SUPER` `FP16`/`BF16`)**:
  - **Online single short query (`B=1, L<=64`) — `17.0x` kernel (`1.42 ms` vs `24.10 ms`; E2E `1.76 ms` = `13.7x`)**: Driven by **bucketed CUDA Graphs** (`L=64/128/256/512`), which replace hundreds of sequential Python/CUDA driver launches per `BERT-12L + MLM` forward pass with a single graph replay.
  - **Single standard `512`-token chunk (`B=1, L=512`) — `6.1x` (`3.65 ms` vs `22.27 ms`)**: Longer sequences shift time from launch overhead to Tensor Core compute, narrowing the graph launch advantage to kernel efficiency.
  - **Offline varlen batched indexing (`B=8..512`) — `3.5x` (`3.2 ms / 512-tok chunk`, `158.4K tok/s`, `77.6% SOL`)**: Both engines saturate Tensor Cores; our edge comes from **0% Pad Packed Varlen FlashAttention** (`1.79x–2.35x` saved PAD FLOPs), **L2-resident 105K vocab tiling**, and **Register Top-256** while locking VRAM flat at `636 MiB` (zero OOM at `B=1024`).

### Cross-System Comparison (`Ours` vs. Published SOTA)

| Benchmark | System | Approach | Token / Query | `P95 / P99` |
| :--- | :--- | :--- | :---: | :---: |
| **EnterpriseRAG** | **`Ours`** | **`Online Search`** | **`117.5K`** | **`123s / 185s`** |
| EnterpriseRAG | CorpusMap | Offline Graph | `88.1K` | `—` |
| **HERB** | **`Ours`** | **`Light Wiki`** | **`132.6K`** | **`99s / 114s`** |
| HERB | CorpusMap | Offline Graph | `494.7K` | `—` |
| **MuSiQue** | **`Ours`** | **`Online Search`** | **`73.9K`** | **`82s / 116s`** |
| MuSiQue | ReadAgent | Online Search | `80.0K` | `—` |
| **LoCoMo** | **`Ours`** | **`Light Wiki`** | **`72.4K`** | **`52s / 74s`** |
| LoCoMo | LangMem | Offline Memory | `—` | `60s / —` |
| LoCoMo | ContextFact | Pre-Compiled Dense | `—` | `1.9s / —` |
| LoCoMo | Mem0 | Pre-Compiled Dense | `—` | `1.4s / —` |

- **Offline Pre-Compilation vs. Online Search**: `Mem0` and `ContextFact` pre-compile dense embeddings and extracted memories offline (`EverMemOS` spends `942K` tokens/conversation during ingestion); AgentRetrieval stays dense-free with light preprocessing and online verification. `—` denotes unreported metrics.

---

## Architecture, Runtime Surface & Dual-Loop Self-Evolution

```mermaid
flowchart LR
    Docs["Raw Corpus (JSONL)"] --> Comp["Hippocampal Entity Wiki & Fact Ledger Compiler (Python)"]
    Docs --> SparseEng["Zero-PyTorch Sparse Engine (CUDA sm_89 / AVX2 / macOS Metal & AMX)"]
    SparseEng --> Store
    Comp --> Store["Spatial Store & Indexer (SQLite WAL + kg_events + raw_utf8.bin + Zvec/ARSPINV1 + rg)"]
    Store <-->|"In-Process TS+N-API (auto) or stdio JSON-RPC (python)"| Engine["Dense-Free Engine (BM25 + ARSPINV1 Sparse + rg + Hoisted SAG2 + JEV)"]
    Engine <-->|"srch_N.md Manifest (512-char KWIC)"| Harness["Universal Agent Harness (TS / Pi SDK + AGENTS.md)"]
    Store -->|"UTF-8 Pread + SHA-256 ReadReceipt"| Harness
    Harness -->|"0 tool_calls"| Gate["Pre-Settlement Audit (ReadReceipt + PreDeliveryEvaluator + CleanContextFinalizer)"]
    Gate -->|"REVISE"| Harness
    Gate -->|"PASS"| Ans["Verified Cited Answer"]
    Ans -.->|"Session Traces"| Outer["Outer Loop: F1–F5 Attribution + Anti-Overfit Lint + 3-Tier Gate + Pareto Pool"]
    Outer -->|"Priority Clusters"| Inner["Inner Loop: Reflective Harness Optimizer (agent/src/evolution/)"]
    Inner -->|"AR_HARNESS_CANDIDATE_FILE"| Harness
```

### Online Runtime Tool Surface
- **`bm25_search`**: Multi-condition query funnel spilling score-free candidate overviews + unified `512`-char windows (`K=20`, `previews_per_doc=2`) into `search_results/srch_N.md`.
- **`read_node` & `read` / `compute_helper`**: UTF-8 byte-exact `pread` slices (`8 KiB` raw / `32 KiB` Wiki, batch `M=8`) with `[doc_id#Lstart-Lend]` coordinates, SHA-256 `ReadReceipt`s, and deterministic date/math helpers (`date_diff`, `date_offset`, `sort_events`, `eval_math`).
- **`query_entity_ledger`** *(when Entity Wiki / `kg_events` is compiled)*: Structured SQLite timeline queries anchored to exact byte offsets.
- **Two-Layer Settlement (`agent_before_settle`)**: Layer-1 enforces `ReadReceipt` coverage and blocks Wiki-only citations (plus zero-cost pre-abstention top-5 verification); Layer-2 runs stateless [`PreDeliveryEvaluator`](agent/src/llm/provider-setup.ts) and [`CleanContextFinalizer`](agent/src/llm/provider-setup.ts).

### Dual-Loop Reflective Harness Evolution ([`agent/src/evolution/`](agent/src/evolution/index.ts))

| Loop Layer | Module & Role | Concrete Mechanism |
| :--- | :--- | :--- |
| **Outer Loop** *(Fixed & Deterministic)* | [`attribution.ts`](agent/src/evolution/attribution.ts), [`pareto-gate.ts`](agent/src/evolution/pareto-gate.ts) | Clusters failed traces into funnel error codes (`F1_LEXICAL_MISS` .. `F5_PREMATURE_OR_LOOP`), filters transient HTTP blips, enforces anti-overfit linting, and gates every change across **3 verification tiers** (`Stage 1 Failing Batch -> Stage 2 Anti-Regression Guard -> Stage 3 Holdout -> Pareto Frontier`). |
| **Inner Loop** *(Mutable Harness)* | [`reflector.ts`](agent/src/evolution/reflector.ts), [`orchestrator.ts`](agent/src/evolution/orchestrator.ts) | Proposes generalizable edits across `system_prompt`, `retrieval_skill`, `pre_delivery_evaluator`, `clean_context_finalizer`, `format_guard`, and `hippocampal_wiki_hint`, injected cleanly in isolated runs via `AR_HARNESS_CANDIDATE_FILE`. |

```bash
# Zero-cost offline failure clustering & priority attribution over completed runs:
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/evolve-harness.ts --mode analyze-only \
  --run-roots ../var/runs/your_run --out-dir ../var/evolution_out
# Full reflective evolution (--mode dry-run | evolve [--max-rounds 3] [--error-batch-size 24] [--guard-batch-size 24])
```

Architecture details in [docs/architecture.md](docs/architecture.md).

---

## Quickstart (Linux & macOS)

### Prerequisites
- **Python**: `3.12` (managed via [`uv`](https://docs.astral.sh/uv/))
- **Node.js**: `>= 22.0` (`--experimental-strip-types` and built-in `node:sqlite`)
- **C++17 Toolchain & CLI**: `g++` (Linux) or `clang++` (macOS), plus [`ripgrep` (`rg`)](https://github.com/BurntSushi/ripgrep) on `PATH`
- **Optional Upgrades**: Local [`opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) weights (`AR_SPARSE_MODEL_DIR`) for `adaptive_hybrid`, CUDA Toolkit 12+ (`sm_89`) for `libsparse_cuda_engine.so`, Apple Metal/Accelerate SDK (`Makefile.macos`), and `AR_JEV_API_KEY` for `jev-1.14.0` `SORT_ONLY` reranking.

### 1. Install Dependencies, Build Native Addons & Configure `.env`

```bash
# Python environment (offline indexing / compilation / analytics)
uv sync

# TypeScript runtime + C++17 N-API sparse index addon (arspinv_napi.node)
cd agent && npm install && npm run build:native && cd ..

# (Optional) Build Zero-PyTorch Learned Sparse engine + N-API bridge
#   CUDA GPU (Linux): cd agent && npm run build:sparse-cuda && cd ..
#   AVX2 CPU (Linux): cd agent && npm run build:sparse-cpu  && cd ..
#   macOS Metal/AMX:  make -C native/sparse_cuda_engine -f Makefile.macos

cp .env.example .env
# Edit .env and set AR_OPENAI_API_KEY (or OPENAI_API_KEY), AR_OPENAI_BASE_URL, AR_OPENAI_MODEL
```

| Profile | Required Env Vars | Search Mode | Hardware |
| :--- | :--- | :--- | :--- |
| **Zero-GPU BM25-Only** *(Quickest Start)* | `AR_OPENAI_API_KEY`, `AR_OPENAI_BASE_URL`, `AR_OPENAI_MODEL` | `--lexical-profile statistical_bm25_v1` | CPU only |
| **Full Adaptive Hybrid** *(Recommended)* | `+ AR_SPARSE_MODEL_DIR` + `--build-sparse` | `--lexical-profile adaptive_hybrid` | CUDA / Metal / CPU |
| **Adaptive Hybrid + JEV Rerank** | `+ AR_JEV_API_KEY` (or `AR_JEV_KEY_FILE`) | `+ --enable-jev-rerank` | GPU/CPU + JEV API |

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

Latest verified TypeScript run (`cd agent && npm test`): **`83/83` passed (`0` failed, `0` skipped, `89.07 s`)**.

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
| [docs/architecture.md](docs/architecture.md) | Dual-plane topology, 5-layer Dense-Free funnel, Hippocampal Compiler, settlement & Dual-Loop Evolution |
| [docs/benchmarks.md](docs/benchmarks.md) | Full-scale benchmark breakdowns, latency anatomy, 4-platform sparse engine benchmarks, and reproduction commands |
| [docs/eval_artifacts/](docs/eval_artifacts/README.md) | Sanitized raw agent trajectories (`sessions/*.json`), judge verdicts, and audit summaries across all 6 benchmarks |
| [docs/configuration.md](docs/configuration.md) | `.env` variables, `AR_SEARCH_ENGINE=auto\|ts\|python`, `AR_HARNESS_CANDIDATE_FILE`, and 6 partition isolation modes |
| [docs/modular-integration.md](docs/modular-integration.md) | Copy-paste TypeScript & CLI snippets for standalone search, spatial store, wiki compiler, and session embedding |
| [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md) | Complete bibliography, open-source vs. closed taxonomy, code attributions, and audit references |

```text
.
├── README.md                          # English overview & quickstart
├── README_CN.md                       # 简体中文文档与快速开始
├── LICENSE                            # MIT License
├── pyproject.toml                     # Python 3.12 package & CLI entrypoints (ar-*)
├── .env.example                       # Sanitized environment configuration template
├── native/                            # C++17 / CUDA / Metal Native Modules (Linux & macOS)
│   ├── arspinv_napi/                  # Lock-free mmap ARSPINV1 N-API addon (arspinv_napi.node)
│   └── sparse_cuda_engine/            # Zero-PyTorch CUDA (sm_89) + CPU AVX2 + macOS Metal/AMX engine & N-API bridge
├── src/agent_retrieval/               # Python Indexer, Compiler, Analytics & Fallback Search Daemon
│   ├── daemon/                        # snapshot_indexer.py & search_daemon.py (JSON-RPC)
│   ├── compiler/                      # Hippocampal Entity Wiki compiler & enrich_v11.py
│   ├── storage/                       # Zvec wrappers, ARSPINV1, ripgrep, sidecar stats, sparse encoder
│   ├── strategy/, judge/, benchmarks/, contracts/, config/
├── agent/                             # Node >= 22 TypeScript Agent Runtime & Eval Harness
│   ├── session-runner.ts              # Production agent session assembler (+ AR_HARNESS_CANDIDATE_FILE hook)
│   ├── AGENTS.md                      # Compact universal retrieval & provenance rules
│   ├── .pi/extensions/retrieval-harness.ts # Tools, spill buffers, ledger & settlement guard
│   ├── src/evolution/                 # Dual-Loop Reflective Harness Evolution (attribution, reflector, pareto-gate)
│   ├── src/retrieval/                 # In-process TS retrieval engine + sparse-doc-encoder
│   ├── src/                           # Runtime config, SearchDaemonClient (auto|ts|python), SQLite store
│   ├── eval/, scripts/, tests/        # Offline gates, evolve-harness.ts, eval scripts & 83 deterministic tests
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
  - **Zero-PyTorch Inference Architecture References**: [`HappyFox001/Super-Reasoning-Engine`](https://github.com/HappyFox001/Super-Reasoning-Engine) (Roofline/SOL engineering discipline) and `laya-mlx` Apple Silicon MLX C-ABI blueprint.
  - **`@earendil-works/pi-coding-agent` & `@earendil-works/pi-ai`**: TypeScript agent session runtime and extension hooks.
  - **Runtime Retrieval Stack**: [`Zvec`](https://github.com/alibaba/zvec), [`OpenSearch Neural Sparse`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1), [`ripgrep`](https://github.com/BurntSushi/ripgrep), and [`jieba`](https://github.com/fxsjy/jieba).
- **Academic Papers, Concurrent Convergences & Baselines**:
  - **Independent Concurrent Convergences**: **LazyGraphRAG** (Microsoft Research) · **Raw-RAG** (*"Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought"*, `arXiv:2610.30755`) · **GEPA** (*"GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"*, `arXiv:2507.19457`).
  - **Referenced Architectures & Benchmarks**: **CorpusMap** (`arXiv:2609.37226`) · **LLM-Wiki** (`arXiv:2605.25480`) · **LightRAG** (`arXiv:2410.05779`) · **HippoRAG 2** (`arXiv:2502.14802`) · **GraphRAG** (`arXiv:2404.16130`) · **RAPTOR** (`arXiv:2401.18059`) · **Hindsight** (`arXiv:2512.12818`) · **Mem0** (`arXiv:2504.19413`) · **Zep** (`arXiv:2501.13956`) · **MemGPT/Letta** (`arXiv:2310.08560`) · **A-MEM** (`arXiv:2502.12110`) · **Linger** · **EverOS** · **Mastra OM** · **PipesHub** · **Onyx** · **HydraDB** · **EnterpriseRAG-Bench** (`arXiv:2605.05253`) · **HERB** (`arXiv:2506.23139`) · **WixQA** (`arXiv:2505.08643`) · **LoCoMo** (`arXiv:2402.17753`, [`dial481/locomo-audit`](https://github.com/dial481/locomo-audit), [`mem-eval-suite/LoCoMo_refined`](https://github.com/mem-eval-suite/LoCoMo_refined)) · **LongMemEval** (`arXiv:2410.10813`) · **MuSiQue** (`arXiv:2108.00573`) · **LogicalRAG** (`arXiv:2605.27123`).

---

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@software{agentretrieval2026,
  title   = {AgentRetrieval: Dense-Free, Byte-Anchored Universal Agentic Retrieval},
  year    = {2026},
  version = {2.2.0},
  note    = {MIT Open-Source Framework},
  license = {MIT}
}
```
