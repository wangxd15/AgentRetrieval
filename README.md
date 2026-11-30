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

## Benchmark Results

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="Accuracy vs. Open-Source and Commercial Baselines" width="100%"/>
</p>

- **Model & Sample Size**: Evaluated with `gpt-6.1-terra` on random subsets — EnterpriseRAG `200`, LoCoMo `150`, HERB `150`, WixQA `150`, LongMemEval-S `150`, and MuSiQue `150` (not full datasets); WixQA uses `LLM-as-a-Judge`.
- **Test Hardware**: `Intel Core i7-8700K`, `48 GB RAM`, `NVIDIA RTX 4070 SUPER (12 GB)` (Linux).
- **Scope**: Published baselines differ in models and splits and are shown for engineering reference; full category breakdowns and audits are in [docs/benchmarks.md](docs/benchmarks.md).

---

## Efficiency & Latency (`v1.1.0` -> `v2.1.0`)

### Version Evolution (`v1.1.0` vs. `v2.1.0`)

| Benchmark | Token `v1.1.0` | Token `v2.1.0` | Token Delta | `P95 / P99` `v1.1.0` | `P95 / P99` `v2.1.0` |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **EnterpriseRAG** | `132.7K` | **`84.5K`** | **`↓ 36%`** | `216s / 284s` | **`129s / 218s`** |
| **MuSiQue** | `107.1K` | **`75.1K`** | **`↓ 30%`** | `93s / 114s` | **`85s / 113s`** |
| **HERB** | `159.3K` | **`110.7K`** | **`↓ 31%`** | `59s / 71s` | `120s / 137s` |
| **LongMemEval-S** | `81.2K` | **`60.2K`** | **`↓ 26%`** | `38s / 57s` | `83s / 118s` |
| **LoCoMo** | `83.2K` | **`65.4K`** | **`↓ 21%`** | `33s / 40s` | `77s / 122s` |
| **WixQA** | `95.3K` | **`79.7K`** | **`↓ 16%`** | `42s / 50s` | `101s / 127s` |

1. **Latency Breakdown & Third-Party API Impact**: End-to-end latency consists of three parts—the **local retrieval engine** (heavily optimized in `v2.1.0` to sub-second / `1.1s`), **remote `JEV` reranking** (`9%–23%` combined with local search), and **upstream LLM API response** (**`77%–91%`** of total wall clock). During `v2.1.0` batch evaluation, third-party API latency rose from **`3–4s/turn`** (`v1.1.0`) to **`8–12s/turn`** (`2.1×–2.9×` slower, affected by network variance and concurrent batching), causing raw `P95` on the 4 smaller corpora to appear higher despite fewer turns and tokens; normalized to `v1.1.0` API speed, EnterpriseRAG `P95` drops from `216s` to **`73s` (`↓ 66%`)** and HERB drops from `59s` to **`48s` (`↓ 19%`)**, confirming large speedup headroom under faster APIs or stronger hardware.
2. **Local Retrieval Speedup (`v1.1.0` -> `v2.1.0`)**: Replacing Python subprocess search with an in-process TypeScript + C++17 `mmap` sparse index (`arspinv_napi.node`) cut EnterpriseRAG search `P95` from `161.9s` to `34.1s` (**`↑ 4.7×` faster**), local `512K` search from `19.1s` to `1.13s` (**`↑ 16.9×` faster**), and cold startup by **`↑ 5.4×–24.5×`**.
3. **GPU Sparse Encoding Speedup (`v1.1.0` -> `v2.1.0`)**: Replacing PyTorch with our native C++/CUDA engine (`RTX 4070 SUPER`) cut single-query latency from `24.1 ms` to `1.4 ms` (**`↑ 17.0×` faster**), lifted batched throughput from `164` to `572 chunks/s` (**`↑ 3.5×` faster**), and reduced peak VRAM from `9.9 GB` to `636 MiB` (**`↓ 94%`**, zero OOM at `B=1024`).
4. **CPU Sparse Encoding Speedup (`v1.1.0` -> `v2.1.0`)**: On `i7-8700K` (zero GPU), our native AVX2/F16C engine lifted throughput from `1.2` to `4.5 chunks/s` (**`↑ 3.7×` faster**, up to **`↑ 6.5×`** in `INT8`) while cutting RSS memory from `3,285 MiB` to `426 MiB` (**`↓ 87%`**); `v2.2.0` Apple Silicon MLX shares the same C ABI.

### Cross-System Comparison (`Ours` vs. Published SOTA)

| Benchmark | System | Approach | Token / Query | `P95 / P99` |
| :--- | :--- | :--- | :---: | :---: |
| **EnterpriseRAG** | **`Ours`** | **`Online Search`** | **`84.5K`** | **`129s / 218s`** |
| EnterpriseRAG | CorpusMap | Offline Graph | `88.1K` | `—` |
| **HERB** | **`Ours`** | **`Light Wiki`** | **`110.7K`** | **`120s / 137s`** |
| HERB | CorpusMap | Offline Graph | `494.7K` | `—` |
| **MuSiQue** | **`Ours`** | **`Online Search`** | **`75.1K`** | **`85s / 113s`** |
| MuSiQue | ReadAgent | Online Search | `80.0K` | `—` |
| **LoCoMo** | **`Ours`** | **`Light Wiki`** | **`65.4K`** | **`77s / 122s`** |
| LoCoMo | LangMem | Offline Memory | `—` | `60s / —` |
| LoCoMo | ContextFact | Pre-Compiled Dense | `—` | `1.9s / —` |
| LoCoMo | Mem0 | Pre-Compiled Dense | `—` | `1.4s / —` |

- **Offline Pre-Compilation vs. Online Search**: `Mem0` and `ContextFact` pre-compile dense embeddings and extracted memories offline (similar systems like `EverMemOS` spend `942K` tokens/conversation during ingestion), trading offline cost for low query latency; AgentRetrieval remains dense-free with light preprocessing and online verification.
- **Universal Core**: All 6 benchmarks share a single prompt (`AGENTS.md`) without per-dataset overfitting.
- **Reference**: `—` denotes unreported metrics; full hardware tables, micro-benchmark charts, and reproduction commands live in [docs/benchmarks.md](docs/benchmarks.md).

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
