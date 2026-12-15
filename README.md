<div align="center">

# AgentRetrieval

**Portable, Dense-Free Local Document Retrieval & Agent Runtime**

[![Release](https://img.shields.io/badge/Release-v3.6.8-e11d48.svg)](#changelog)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node >= 22](https://img.shields.io/badge/Node.js-%E2%89%A522_ESM-339933.svg)](agent/package.json)
[![Runtime](https://img.shields.io/badge/Runtime-Zero%20Python-0f766e.svg)](agent/package.json)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-475569.svg)](docs/architecture.md)

**English** | [简体中文](README_CN.md)

</div>

---

## Why AgentRetrieval

**AgentRetrieval** is a **Dense-Free** universal retrieval and reasoning agent framework designed around **minimal fixed offline asset investment ("Light Pre-Processing, Heavy Post-Processing")** and **portable, multi-platform local document integration for AI Agents**. Instead of locking corpora into brittle vector databases or expensive write-time graphs, it pairs lossless UTF-8 storage and lexical/sparse indices (`BM25 + Learned Sparse + ripgrep + optional single-layer Entity Wiki`) with a lightweight local retrieval engine, a zero-PyTorch multi-platform sparse engine, byte-exact `ReadReceipt` provenance, and offline **Dual-Loop Self-Evolution**.

- **Light Pre-Processing, Heavy Post-Processing (Scales with Stronger LLMs)**: Avoids brittle embedding lock-in and costly write-time graph rebuilds; intelligence stays in query-time retrieval and multi-stage verification (`PreDeliveryEvaluator` + `CleanContextFinalizer`), so stronger foundation models lift accuracy without re-indexing—independently converging with Microsoft Research's [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) and [Raw-RAG](https://arxiv.org/abs/2610.30755) (`89.93%`).
- **Portable Multi-Platform Agent Integration (Dense-Free Default + Optional Dense)**: Delivers clean CLI (`ar`), `MCP`, `Web UI`, and TypeScript SDK interfaces so coding and research agents search local corpora out of the box—remaining vector-DB-free by default while optionally supporting `--build-dense` (`llama.cpp` / `vLLM` / OpenAI-compatible) after the V3 modular refactor.
- **Cross-Platform Zero-PyTorch Native Inference**: Lightweight in-process local retrieval paired with a zero-PyTorch Learned Sparse engine sharing one uniform C ABI across **Linux CUDA (`sm_89`)**, **Linux AVX2 `INT8` CPU**, **Apple M4 Max Metal FP16 GPU**, and **Apple M4 Max Accelerate AMX CPU**.
- **Verifiable Byte-Exact Provenance & Zero-Overfit Dual-Loop Evolution**: Every factual claim cites byte-exact `[doc_id#Lstart-Lend]` spans backed by SHA-256 `ReadReceipt`s under one universal harness (all benchmark-specific patches removed); failed traces cluster into deterministic funnel error codes (`F1`–`F5`) to drive anti-overfit, 3-tier-gated harness evolution—independently converging with [GEPA](https://arxiv.org/abs/2507.19457).

---

## Benchmark Performance

<p align="center">
  <img src="docs/assets/benchmark_sota_comparison.svg" alt="AgentRetrieval Benchmark Performance" width="100%"/>
</p>

> - **Evaluation Conditions & Sampled Scope (Reference-Only)**: **`v3.6 (Haiku)`** (`claude-haiku-5-5`, zero-overfit harness + Prompt Cache) vs. **`v2.2 (Terra)`** (`gpt-6.1-terra`), both Dense-Free (`adaptive_hybrid` + `jev-1.14.0` reranker) and scored with official metrics + **LLM-as-a-Judge**. Due to API cost constraints, internal runs evaluate **sampled subsets** (**EnterpriseRAG** `n=200` @ 512K, **LoCoMo** `n=245` audited, **MuSiQue** `n=250` @ 7K pool, **HERB** `n=100`, **WixQA** `n=100`, **LongMemEval** `n=100` `0-Wiki`), while external bars show published paper/leaderboard scores—so cross-system comparisons are **for reference** rather than full-corpus parity.
> - **Chart Abbreviations**: **`CM`** = [CorpusMap](https://arxiv.org/abs/2609.37226) (`CM Top`, `CM Sol`, `CM Terra`, `CM 5.5`; `Raw 5.5` = CorpusMap Raw baseline) · **`Oracle`** = Gold Oracle context (HERB) · **`Hippo2`** = [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG).
> - **Benchmarks**: [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) ([paper](https://arxiv.org/abs/2605.05253)) · [LoCoMo](https://github.com/snap-research/locomo) ([paper](https://arxiv.org/abs/2402.17753), [LoCoMo_refined](https://github.com/mem-eval-suite/LoCoMo_refined), [dial481 audit](https://github.com/dial481/locomo-audit)) · [HERB](https://github.com/SalesforceAIResearch/HERB) ([paper](https://arxiv.org/abs/2506.23139)) · [WixQA](https://huggingface.co/datasets/Wix/WixQA) ([paper](https://arxiv.org/abs/2505.08643)) · [LongMemEval](https://arxiv.org/abs/2410.10813) · [MuSiQue](https://arxiv.org/abs/2108.00573).
> - **Baselines**: [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) · [Onyx](https://github.com/onyx-dot-app/onyx) · [HydraDB](https://hydradb.com) · [Neurond / OpenAI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) · [Linger](https://github.com/simplexai-labs/linger) · [Zep](https://arxiv.org/abs/2501.13956) · [EverOS](https://github.com/EverMind-AI/EverOS) · [Hindsight](https://github.com/vectorize-io/hindsight) · [Mem0](https://github.com/mem0ai/mem0) · [MemGPT](https://github.com/letta-ai/letta) · [Raw-RAG](https://arxiv.org/abs/2610.30755) · [CorpusMap](https://arxiv.org/abs/2609.37226) · [Gemini (HERB)](https://arxiv.org/abs/2506.23139) · [LLM-Wiki](https://arxiv.org/abs/2605.25480) · [LightRAG](https://github.com/HKUDS/LightRAG) · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) · [GraphRAG](https://github.com/microsoft/graphrag) · [RAPTOR](https://github.com/parthsarthi03/raptor).

- **4/6 SOTA + 2/6 Near-SOTA & Beats `v2.2` Across All 6 (`+0.51` to `+7.00pt`)**: Surpasses published baselines on the evaluated subsets of **HERB (`82.59`)**, **WixQA (`75.66`)**, **LongMemEval (`98.0%`, `0-Wiki`)**, and **MuSiQue (`76.01` F1)**, and reaches near-SOTA on **LoCoMo (`94.94` vs. `95.00`)** and **EnterpriseRAG 512K (`89.35` vs. `93.24`)**; overall pass rate rises from `88.5%` to **`92.3%`** (`+37` net queries).
- **Zero Tuning After Overfit Cleanup**: All benchmark-specific prompt patches were removed; `HERB` (`+5.45`), `LongMemEval` (`+7.00pt`), and `WixQA` (`+1.97`) improved straight out of the box.

---

## Changelog

| Version | Key Changes | Accuracy (6 Benchmarks) | Single Query / Chunk Encode | Cost / Query |
| :--- | :--- | :--- | :--- | :--- |
| **`v3.6.8`** | Speed & cost optimization (cache-safe dynamic reasoning routing & guards) | On par w/ `v3.6.4` (`750Q` `90.9%`, beats `v2.2`) | `5–290 ms` / `3.65 ms` | **`$0.027`** (**`-47.9%`** vs. `v2.2 Terra`, **`-47.3%`** vs. `v3.6.4`, **`-20.7%`** vs. `v3.6.6`; P50 **`-34.6%`–`-39.0%`**) |
| **`v3.6.6`** | Context compression & harness optimization | On par w/ `v3.6.4` (`/`) | `5–290 ms` / `3.65 ms` | **`$0.027`** (**`-43.7%`**) |
| **`v3.6.4`** | Zero-overfit cleanup, zero-Python refactor & caching | **`92.3%`** (4/6 SOTA) | `5–290 ms` / `3.65 ms` | **`$0.050`** (Cache **`-49%`**) |
| **`v2.0–v2.2`** | Retrieval engine rewrite, native acceleration & verifier | `88.5%` | `5–290 ms` (`512K` `10–13 ms`) / `3.65 ms` | **`$0.051`** (up to `-31%` tok) |
| **`v1.1`** | Initial Dense-Free baseline | `/` | `1.1–3.2 s` / `22.3 ms` | `/` |

- **`v3.6.8` Speed & Cost Strategy**: Routes queries at Turn-0 by structural complexity (simple lookups start at `low` thinking effort; multi-hop/exhaustive queries start at `medium`), applies dynamic verification tiering with one-shot Pass-2 escalation only on rejection, and enforces box-vs-prose attribution guards—keeping Prompt Cache hit rate intact (`71.6%`) while cutting output tokens (`-21.1%` vs. `v3.6.4`, `-32.1%` vs. `v3.6.6`) and `>100K` high-tier triggers (`-84.4%`). Across `750Q` paired evaluation (`100Q–150Q` per benchmark vs. `v3.6.4`), latency drops sharply through `P85` (`P50 -34.6%` to `84.7s`, `P75 -20.2%`, `P85 -12.9%`, `Mean -18.7%`), while `P90 / P95 / P99` (`276.8s / 372.9s / 490.1s`, `Max -16.1%`) remain near baseline because the hardest `~18%` tail queries intentionally stay on `medium` for accuracy (`82.7%` of `>P90` and `92.1%` of `>P95` are `medium`-routed); on same-prompt `390Q` vs. `v3.6.6`, every percentile drops (`P50 -39.0%`, `Mean -28.7%`, `P90 -15.1%`, `P95 -13.4%`, `P99 -12.6%`). Cost/query drops **`-47.9%`** vs. `v2.2 (Terra)`, **`-47.3%`** vs. `v3.6.4`, and **`-20.7%`** vs. `v3.6.6` with accuracy statistically on par (`90.9%` vs. `92.7%`, `p=0.092`; 6-benchmark LLM avg `91.3%` vs. `92.0%`).

> *Models (`GLM-5.3` → `GPT-6.1-Terra` → `Claude-Haiku-5.5`) changed with API availability; `/` marks non-aligned splits; speeds report local retrieval and single `512`-tok GPU chunk encoding only (excluding network latency).*

---

## Multi-Platform Native Engine (Quantization & Acceleration)

Zero-PyTorch Learned Sparse inference (`native/sparse_cuda_engine/`) for a single `512`-token chunk vs. the original PyTorch baseline ([details](docs/benchmarks.md)):

| Platform & Hardware | Backend / Precision | `512`-Tok Chunk | Memory | Speedup vs. PyTorch |
| :--- | :--- | :---: | :---: | :--- |
| **Linux GPU** (`RTX 4070 SUPER`) | CUDA `FP16` | **`3.65 ms`** | `636 MiB` | **`4.3× – 13.7×`** |
| **macOS GPU** (`M4 Max`) | Metal `FP16` | **`34.6 ms`** | `492 MB` | **`2.6× – 3.6×`** |
| **macOS CPU** (`M4 Max`) | Accelerate `AMX` | **`125 ms`** | `779 MB` | **`2.3×`** |
| **Linux CPU** (`i7-8700K`) | AVX2 `INT8` | **`436 ms`** | `427 MiB` | **`2.1× – 6.5×`** (`7.7×` less RAM) |

---

## Modular Interfaces & Quickstart

- **Retrieval Primitives ([`RetrievalPrimitives`](agent/src/primitives/retrieval-primitives.ts))**: Decoupled `grep / search / read / inspect` plus stratified modes (`exact`, `fast`, `assist`, `agent`) with optional `--build-dense`.
- **Delivery Surfaces (`ar` CLI)**: Standalone CLI (`agent/bin/ar.ts`), MCP stdio server (`ar mcp`), local Web UI (`ar ui`), and TypeScript SDK (`createRetrievalAgentSession()`).

```bash
# 1. Install & build native retrieval / sparse addons (Node.js >= 22 only — zero Python required)
cd agent && npm install && npm run build:native
# Optional sparse acceleration: npm run build:sparse-cuda | build:sparse-cpu | build:sparse-macos
cd .. && cp .env.example .env    # Set AR_LLM_PROVIDER (anthropic_compat | openai_compat), API key, model & optional AR_EMBEDDING_URL

# 2. Verify tests & use on local docs (ingest, snapshot indexing & --compile-wiki all run in pure TS)
cd agent && npm test
npm run ar -- add mydocs /path/to/docs --ext .md,.txt,.ts
npm run ar -- ingest mydocs                     # Dense-Free default (add --build-sparse / --build-dense / --compile-wiki optionally)
npm run ar -- search "prompt cache" --col mydocs --mode fast --auto-read 3
npm run ar -- ask "How does PDE work?" --col mydocs --mode agent
npm run ar -- mcp --default-col mydocs           # Expose over MCP; or `npm run ar -- ui` for Web UI
```

> **Note**: End-user installation, ingestion, indexing, Entity-Wiki compilation, and retrieval require **Node.js ≥ 22** only. Python (`uv sync`, see [`src/agent_retrieval/README.md`](src/agent_retrieval/README.md)) is optional and reserved solely for offline academic dataset normalization (`ar-normalize`), PyTorch sparse reference benchmarks, and chart scripts.

---

## Architecture & Dual-Loop Self-Evolution (RSI)

```mermaid
flowchart LR
    Docs["Local Corpus"] --> Ingest["Ingestor (UTF-8 + BM25/Sparse + Optional Dense / Wiki)"]
    Ingest <-->|"Local Engine"| Prim["RetrievalPrimitives (exact · fast · assist · agent)"]
    Prim --> Surfaces["Surfaces (ar CLI · MCP · Web UI · Agent Harness)"]
    Surfaces -->|"Byte Receipts + Verification"| Ans["Cited Answer"]
    Ans -.->|"ar eval / traces"| Outer["RSI Outer Loop (F1–F5 Attribution + Anti-Overfit + Pareto Gate)"]
    Outer -->|"Failure Clusters"| Inner["RSI Inner Loop (ar evolve Harness Optimizer)"]
    Inner --> Surfaces
```

- **Outer Loop** ([`attribution.ts`](agent/src/evolution/attribution.ts), [`pareto-gate.ts`](agent/src/evolution/pareto-gate.ts)): Clusters failed traces (`F1–F5`), enforces anti-overfit linting, and gates candidates on failing, guard, and holdout sets.
- **Inner Loop** ([`reflector.ts`](agent/src/evolution/reflector.ts), [`orchestrator.ts`](agent/src/evolution/orchestrator.ts)): Generates and verifies generalizable harness edits via `ar eval` / `ar evolve`.

---

## Docs & License

[Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [Modular Integration](docs/modular-integration.md) · [References](docs/references-and-acknowledgments.md) · [MIT License](LICENSE)
