<div align="center">

# AgentRetrieval

**Dense-Free, Byte-Anchored Universal Agentic Retrieval Framework**

[![Release](https://img.shields.io/badge/Release-v3.6.4-e11d48.svg)](docs/v3_6_4_all6_995q_parity_and_cache.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

**English** | [简体中文](README_CN.md)

</div>

---

## Why AgentRetrieval

AgentRetrieval is designed for **portable, multi-platform local document retrieval integrated seamlessly with AI Agents** (`CLI`, `MCP`, `Web UI`, and embeddable TypeScript SDK).

- **Dense-Free by Default ("Light Pre-Processing, Heavy Post-Processing")**: Instead of locking corpora into brittle dense embeddings or costly write-time graphs, AgentRetrieval stores lossless UTF-8 text + lexical/learned-sparse indices (`BM25 + ARSPINV1 + ripgrep` + optional single-layer Entity Wiki) and shifts intelligence to query-time retrieval, byte-exact `ReadReceipt`s, and `PreDeliveryEvaluator` + `CleanContextFinalizer` verification—scaling automatically with stronger models without re-indexing.
- **V3 Modular Core + Optional Dense Embeddings**: The refactored V3 architecture exposes standalone [`RetrievalPrimitives`](agent/src/primitives/retrieval-primitives.ts) (`exact / fast / assist / agent` stratified modes), **optional dense vector search** (`--build-dense` via `dense-zvec-channel` + `llama.cpp` / `vLLM` / OpenAI-compatible embeddings), native **Anthropic `/v1/messages` Prompt Caching**, and a zero-PyTorch multi-platform sparse engine across **Linux CUDA/CPU** and **macOS Metal/AMX**.
- **Zero-Overfit Universal Harness**: Benchmark-specific prompt patches were removed (`prompt-anti-overfit-gate` verified); one unified harness beats `v2.2.0` across all **6 public benchmarks (`995Q` exact parity)**, including zero-tuning gains on all 3 held-out Wave-2 suites.

---

## Benchmark Results

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval Benchmark Performance" width="100%"/>
</p>

> **`v3.6 (Haiku)`** (`claude-haiku-5-5 medium`, universal zero-overfit harness) vs. **`v2.2 (Terra)`** (`gpt-6.1-terra medium`): evaluated with identical queries, snapshots, and Dense-Free settings (`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`), with zero benchmark-specific tuning on Wave-2 (`HERB`, `LongMemEval`, `WixQA`).

| Benchmark (`n`) | Official Metric | `v2.2` (`Terra`) | **`v3.6` (`Haiku`)** | Delta | Gate-A (`v2.2` → **`v3.6`**) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **EnterpriseRAG 512K** (`200`) | Official Overall / Binary | `85.71` / `88.50%` | **`89.35`** / **`92.00%`** | **`+3.64`** / **`+3.50pt`** | `92.5%` → **`95.0%`** (`+5`) |
| **LoCoMo Clean** (`245`) | Refined J-Score | `94.38` | **`94.94`** | **`+0.56`** | `93.9%` → **`94.3%`** (`+1`) |
| **MuSiQue 7K LLM-Wiki** (`250`) | Answer F1 / Judge | `75.50` / `83.60%` | **`76.01`** / **`89.20%`** | **`+0.51`** / **`+5.60pt`** | `83.6%` → **`88.0%`** (`+11`) |
| **HERB** (`100`) | Content Quality / LLM | `77.14` / `87.00%` | **`82.59`** / **`92.00%`** | **`+5.45`** / **`+5.00pt`** | `92.0%` → **`96.0%`** (`+4`) |
| **LongMemEval** (`100`, `0-Wiki`) | Overall Acc / LLM | `91.00%` / `89.00%` | **`98.00%`** / **`94.00%`** | **`+7.00pt`** / **`+5.00pt`** | `89.0%` → **`95.0%`** (`+6`) |
| **WixQA** (`100`) | CorpusMap Quality / LLM | `73.69` / `87.00%` | **`75.66`** / **`90.00%`** | **`+1.97`** / **`+3.00pt`** | `76.0%` → **`86.0%`** (`+10`) |
| **Total (`995Q`)** | **Gate-A Overall Pass** | `881 / 995 (88.54%)` | **`918 / 995 (92.26%)`** | **`+37` net (`+3.72pt`)** | `+62 wins / -25 regs` |

---

## Latency (`P95` / `P99`), Token Cost & Model Trade-off (`Terra` → `Haiku`)

### 1. Cross-Version Comparison (`v2.2` vs. `v3.6`)

| Benchmark (`n`) | `v2.2 (Terra)` Tokens | `v2.2 (Terra)` Avg · `P95 / P99` | **`v3.6 (Haiku)` Raw *(Billed)* Tokens** | **`v3.6` Cache Hit** | **`v3.6 (Haiku)` Avg · `P95 / P99`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EnterpriseRAG** (`200`) | `117.5K` | `49.2s` · `123s / 185s` | `527.0K` *(`492.8K`)* | `8.8%` *(pre-cache)* | `206.7s` · `481s / 701s` |
| **LoCoMo** (`245`) | `72.4K` | `26.3s` · `52s / 74s` | `330.9K` *(`236.9K`)* | `34.8%` *(pre-cache)* | `93.4s` · `184s / 239s` |
| **MuSiQue** (`250`) | `73.9K` | `36.2s` · `82s / 116s` | `266.6K` *(`196.5K`)* | `33.1%` *(pre-cache)* | `124.1s` · `285s / 365s` |
| **HERB** (`100`) | `132.6K` | `52.2s` · `99s / 114s` | `678.1K` *(`284.5K`)* | **`74.3%`** | `203.1s` · `338s / 399s` |
| **LongMemEval** (`100`) | `68.5K` | `25.9s` · `46s / 56s` | `288.0K` *(`137.4K`)* | **`69.5%`** | `118.2s` · `254s / 323s` |
| **WixQA** (`100`) | `94.9K` | `51.0s` · `100s / 123s` | `470.6K` *(`208.7K`)* | **`72.8%`** | `180.9s` · `278s / 300s` |

- **Why Accuracy Rose, Prompt Cache Helped, Yet "Cheap" Haiku Only Saved `1.3%` Over `995Q` (`Terra` → `Haiku`)**:
  - **Higher Accuracy Without Overfitting**: Removing overfit rules + universal marginal-gain budgeting and clean-context verification lifted scores on all 6 datasets (`+0.51` to `+7.00pt`).
  - **Official Tiered Cost Reality (`Wave-2`: `$0.0474/Q` vs Terra `$0.0548/Q`, `-13.6%`; `All 995Q`: `-1.3%`)**: Under 2026 official rates (`claude-haiku-5-5` `<=100K`: `$0.10/$0.50` per 1M, `>100K`: `$0.50/$2.50`; `gpt-6.1-terra`: `$1.00/$5.00`), uncached Wave-2 Haiku cost **`+70.8%` MORE** (`$0.0936/Q`), and V3.6.4 Prompt Caching (`72.8%` hit) cut Haiku spend by **`-49.4%`** (`$28.08 → $14.21`), making Wave-2 `-13.6%` cheaper overall (`LongMemEval -36.1%`, `WixQA -34.4%`, `MuSiQue -37.3%`).
  - **The Cheap Lightweight Model Trap**: Despite **`10x` lower** base token prices (`<=100K`), Haiku's **`10x–20x` longer CoT+output tokens** (`6.50M` vs `0.54M`), ~`2x` more search/read turns (`2.9x` fresh writes at `1.25x`), and **`>100K` `5x` pricing cliff** (just **`4.2%` of calls** crossing `100K` consumed **`41.4%` of the entire `995Q` bill**; **`63.5%` on HERB**, leaving HERB `+16.5%` pricier at `$0.0799/Q` vs `$0.0686/Q`) erase most nominal savings and add `2x–4.6x` wall latency. See [docs/v3_6_4_all6_995q_parity_and_cache.md](docs/v3_6_4_all6_995q_parity_and_cache.md).

### 2. Three-Tier End-to-End Latency Breakdown

> **`End-to-End Wall Time ≈ Local Retrieval (~1%–3%) + Remote JEV Rerank (3%–17%) + Upstream LLM Network API (83%–97%)`**

Across both `v2.2.0` and `v3.6.4`, **external network API round-trips and LLM reasoning dominate `~97%–99%` of total wall-clock time** (`995Q` trace audit):

| Layer | Measured Call Speed | Share of E2E Wall Time | Role |
| :--- | :--- | :---: | :--- |
| **1. Local Engine & Storage** (`TS + arspinv_napi.node + rg + SQLite`) | `5–18 ms` (local-only); `105–292 ms` (warm hybrid); `1.15 s` @ 512K (`13.2 ms` N-API Top-50) | **`~1% – 3%`** | Local compute is sub-second (`1.2x–10.5x` faster than Python daemon). |
| **2. Remote JEV Rerank** (`jev-1.14.0 SORT_ONLY`) | `1.56 – 5.34 s` / HTTP call | **`3.4% – 10.4%`** *(v3.6)* / `6.7% – 17.4%` *(v2.2)* | External semantic rerank network call (`4.3–21.4 s/Q` total search+JEV). |
| **3. Upstream LLM API** (`Agent + PDE + Finalizer`) | `89.1 – 195.3 s` / query *(v3.6)* · `22.2 – 48.7 s` *(v2.2)* | **`89.6% – 96.6%`** *(v3.6)* / `82.6% – 93.3%` *(v2.2)* | Dominant bottleneck governed by upstream LLM RTT & reasoning token volume. |

---

## Multi-Platform Lightweight Native Engine (Quantization & Acceleration)

Zero-PyTorch native Learned Sparse encoder (`native/sparse_cuda_engine/`) sharing one unified C ABI across 4 hardware targets ([full breakdown](docs/benchmarks.md)):

| Platform & Hardware | Backend / Precision | Single `512`-Tok Chunk | Batched Amortized (`512`-Tok) | Memory Footprint | Speedup vs. PyTorch Baseline |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Linux GPU** (`RTX 4070 SUPER`, `sm_89`) | CUDA `FP16` / `BF16` | **`3.65 ms`** *(E2E `5.13 ms`)* | **`3.2 ms / chunk`** (`158.4K tok/s`) | **`636 MiB`** VRAM | **`4.3x–13.7x`** E2E · **`3.5x`** batch (no OOM @ `B=1024`) |
| **macOS GPU** (`Apple M4 Max`, `64 GB`) | Metal `FP16` Native | **`34.56 ms`** | **`19.0 ms / chunk`** (`27.0K tok/s`) | **`492 MB`** Unified | **`3.6x`** vs CPU · **`2.6x`** vs PyTorch MPS |
| **macOS CPU** (`Apple M4 Max`) | Accelerate `AMX` | **`125.14 ms`** | **`76.6 ms / chunk`** (`6.7K tok/s`) | **`779 MB`** Unified | **`2.3x`** batch vs PyTorch CPU |
| **Linux CPU** (`i7-8700K`, `AVX2`) | **`INT8` Quantized** | **`435.97 ms`** | **`316.7 ms / chunk`** (`1.6K tok/s`) | **`427 MiB`** RSS | **`2.1x`** single · **`6.5x`** batch · **`7.7x` less RAM** (`3,285 MiB`) |

Achieved via bucketed CUDA Graphs (`L=64/128/256/512`), 0%-pad packed Varlen FlashAttention, L2-resident 105K vocab tiling, Metal FP16 kernels, Apple AMX, and AVX2 `INT8` symmetric quantization.

---

## Refactored Interfaces & Multi-Platform Deployment

### Modular Interfaces (`agent/src/`)
- **Atomic Primitives (`RetrievalPrimitives` & `StratifiedRetrieval`)**: [`agent/src/primitives/`](agent/src/primitives/retrieval-primitives.ts) exposes Harness-free `grep`, `search`, `read`, `inspect`, and stratified modes: **`exact`** (ripgrep/regex), **`fast`** (BM25 + Learned Sparse + optional Dense Zvec), **`assist`** (single-pass grounded synthesis), and **`agent`** (full multi-hop reasoning + verification).
- **Multi-Surface Adapters (`agent/src/adapters/` & `agent/bin/ar.ts`)**: **`ar` CLI**, **`ar mcp`** (stdio MCP server for Codex / Claude Code / IDE clients), **`ar ui`** (local Web UI), and embeddable TypeScript SDK [`createRetrievalAgentSession()`](agent/session-runner.ts).

### Quick Deployment & Usage

```bash
# 1. Install & build native index + sparse engine for your platform
uv sync
cd agent && npm install && npm run build:native
# Pick your sparse acceleration target:
#   npm run build:sparse-cuda    # Linux NVIDIA GPU (CUDA sm_89)
#   npm run build:sparse-cpu     # Linux CPU (AVX2 / INT8)
#   npm run build:sparse-macos   # macOS Apple Silicon (Metal FP16 + AMX)
cd .. && cp .env.example .env

# 2. Configure provider in .env
#   Anthropic native Prompt Cache: AR_LLM_PROVIDER=anthropic_compat, AR_ANTHROPIC_BASE_URL=..., AR_OPENAI_MODEL=claude-haiku-5-5
#   OpenAI-compatible endpoint:    AR_LLM_PROVIDER=openai_compat, AR_OPENAI_BASE_URL=..., AR_OPENAI_MODEL=...
#   Optional dense embeddings:     AR_EMBEDDING_URL=http://localhost:8080/v1, AR_EMBEDDING_MODEL=...

# 3. Verify all deterministic tests (latest: 151 passed, 0 failed, 2 env-skipped)
cd agent && npm test && cd ..

# 4. Portable local document workflow (CLI / MCP / Web UI)
cd agent
npm run ar -- add mydocs /path/to/docs --ext .md,.txt,.ts
npm run ar -- ingest mydocs                     # Dense-Free default (add --build-dense and/or --compile-wiki optionally)
npm run ar -- grep "timeoutMs" --col mydocs      # Exact regex search
npm run ar -- search "prompt cache" --col mydocs --mode fast --auto-read 3
npm run ar -- ask "How does PDE work?" --col mydocs --mode agent
npm run ar -- mcp --default-col mydocs           # Expose as MCP server to external agents
npm run ar -- ui --port 8787                     # Launch local Web UI
```

Full module integration examples & benchmark reproduction commands: [docs/modular-integration.md](docs/modular-integration.md) · [docs/configuration.md](docs/configuration.md) · [docs/benchmarks.md](docs/benchmarks.md).

---

## Overall Agent & Dual-Loop RSI Architecture

```mermaid
flowchart LR
    Docs["Local Folder / Corpus"] --> Ingest["Ingestor & Compiler (SQLite WAL + UTF-8 Bin + Sparse/BM25 + Optional Dense Zvec / Entity Wiki)"]
    Ingest <-->|"In-Process TS + C++17 N-API"| Prim["RetrievalPrimitives (grep · search · read · inspect · stratified fast/assist)"]
    Prim --> Surfaces["Delivery Surfaces (ar CLI · MCP Server · Web UI · Agent Harness)"]
    Surfaces -->|"ReadReceipt + PreDeliveryEvaluator + CleanContextFinalizer"| Ans["Byte-Cited Answer ([doc#Lstart-Lend])"]
    Ans -.->|"Traces + ar eval"| Outer["RSI Outer Loop (Fixed: F1–F5 Attribution + Anti-Overfit Lint + 3-Tier Pareto Gate)"]
    Outer -->|"Priority Failure Clusters"| Inner["RSI Inner Loop (ar evolve / evolve-harness.ts Reflective Optimizer)"]
    Inner -->|"Candidate Harness Diff"| Surfaces
```

| RSI Loop Layer | Modules | Role |
| :--- | :--- | :--- |
| **Outer Loop** *(Deterministic Gate)* | [`attribution.ts`](agent/src/evolution/attribution.ts), [`pareto-gate.ts`](agent/src/evolution/pareto-gate.ts) | Clusters failed traces into `F1`–`F5` buckets, runs `prompt-anti-overfit-gate` linting, and validates candidates across Failing Batch → Guard Batch → Holdout → Pareto frontier. |
| **Inner Loop** *(Reflective Optimizer)* | [`reflector.ts`](agent/src/evolution/reflector.ts), [`orchestrator.ts`](agent/src/evolution/orchestrator.ts) | Proposes generalizable harness edits tested offline via `ar eval` / `ar evolve` or `scripts/evolve-harness.ts` (`--mode analyze-only | dry-run | evolve`). |

---

## Documentation & License

- [docs/v3_6_4_all6_995q_parity_and_cache.md](docs/v3_6_4_all6_995q_parity_and_cache.md) — Complete V3.6.4 `995Q` exact parity, Prompt Cache billing breakdown & `P95/P99` report
- [docs/v3_6_3_haiku55_parity_and_lessons.md](docs/v3_6_3_haiku55_parity_and_lessons.md) — V3.6.3 Wave-1 (`695Q`) root-cause forensics & universal harness fixes
- [docs/architecture.md](docs/architecture.md) · [docs/benchmarks.md](docs/benchmarks.md) · [docs/references-and-acknowledgments.md](docs/references-and-acknowledgments.md)

Released under the [MIT License](LICENSE).
