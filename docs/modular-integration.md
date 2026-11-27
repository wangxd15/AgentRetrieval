# Modular Reuse & Integration Guide

AgentRetrieval is structured as four loosely coupled building blocks so you can adopt the full agent loop or embed individual components directly into existing RAG and agent systems.

---

## Module Overview

| Layer | Directory / Entrypoint | External Surface | Dependencies |
| :--- | :--- | :--- | :--- |
| **1. Hybrid Search Daemon** | `src/agent_retrieval/daemon/search_daemon.py` & `agent/src/search/search-daemon-client.ts` | Persistent `stdio JSON-RPC v1.5.0` server & TS client (`SearchDaemonClient`) | Python `3.12`, `zvec`, `ripgrep`, optional CUDA sparse / JEV |
| **2. Byte-Exact Spatial Store** | `src/agent_retrieval/daemon/snapshot_indexer.py` & `agent/src/storage/sqlite-spatial-snapshot.ts` | `SqliteSpatialSnapshotStore`, `raw_utf8.bin`, `ReadReceipt` SHA-256 verification | Node `>= 22` built-in `node:sqlite` |
| **3. Lossless Hippocampal Wiki Compiler** | `src/agent_retrieval/compiler/hippocampal_compiler.py` | 4-Pass + Section-7 backfill CLI & `compile_m1_benchmark()` | OpenAI-compatible Chat Completions endpoint |
| **4. Pi Agent Retrieval Harness** | `agent/session-runner.ts` & `agent/.pi/extensions/retrieval-harness.ts` | `createRetrievalAgentSession()`, `createPreDeliveryEvaluator()` | `@earendil-works/pi-coding-agent` |

---

## 1. Using the Hot-Resident Search Daemon Standalone

Spawn `search_daemon.py` once from TypeScript and issue multiple zero-cold-start searches across snapshots:

```ts
import { SearchDaemonClient } from "./agent/src/search/search-daemon-client.ts";

const client = new SearchDaemonClient({ repoRoot: process.cwd() });
await client.ensureStarted();

await client.openSnapshot("/path/to/var/snapshots/my_corpus/current");

const response = await client.multiConditionSearch({
  snapshot_dir: "/path/to/var/snapshots/my_corpus/current",
  profile: "adaptive_hybrid", // "statistical_bm25_v1" | "neural_sparse_opensearch_v1" | "adaptive_hybrid"
  top_k: 25,
  enable_sag2: true,
  sag2_max_hops: 1,
  enable_jev_rerank: false,   // set true when TYPESAFE_API_KEY / AR_JEV_API_KEY is configured
  apply_score_threshold: false, // SORT_ONLY invariant
  is_followup_search: false,
  original_query: "How do I configure custom domain DNS records?",
  sub_queries: [
    {
      qi_id: "q1",
      qi_text: "custom domain DNS records setup",
      conditions: [
        {
          condition_id: "c1",
          strictness_tier: "MODERATE",
          lexical_chunk_query: "custom domain DNS records",
        },
      ],
    },
  ],
});

console.log(response.matched_wiki_cards, response.results.slice(0, 5));
await client.close();
```

---

## 2. Building Spatial Snapshots & Auditing `ReadReceipt`s

Materialize a canonical JSONL corpus into SQLite WAL + `raw_utf8.bin` + `bm25.zvec` + `rg_docs/` + `term_stats.sqlite`:

```bash
# 1. Build spatial SQLite & binary corpus snapshot from normalized benchmark dir
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/build-spatial-snapshot.ts \
  --benchmark my_corpus \
  --normalized-root /path/to/normalized_benchmarks

# Or call `buildSpatialSnapshotFromJsonl(...)` in `agent/src/storage/sqlite-spatial-snapshot.ts`
# directly when pointing at a standalone `corpus.normalized.jsonl` file.

# 2. Build BM25 (+ automatic rg_docs), term_stats, and optional neural sparse indexes
cd .. && .venv/bin/python -m agent_retrieval.daemon.snapshot_indexer \
  --snapshot-dir /path/to/var/snapshots/my_corpus/current \
  --build-bm25 --build-term-stats --build-sparse
```

In Node/TypeScript, `SqliteSpatialSnapshotStore.readNode(...)` slices `raw_utf8.bin` via pread byte ranges and returns tamper-proof SHA-256 `ReadReceipt` objects paired with exact `[doc_id#Lstart-Lend]` line coordinates.

---

## 3. Running the Hippocampal Entity Wiki Compiler Standalone

Compile sidecar `wiki_entity::*` and `wiki_disambig::*` cards into `corpus.normalized.jsonl` before snapshot building:

```bash
.venv/bin/python -m agent_retrieval.compiler.hippocampal_compiler \
  --benchmark locomo \
  --var-dir ./var \
  --pass1-workers 4 \
  --pass234-workers 2
```

Every emitted Wiki card passes deterministic `LineByteIndex` validation (`Pass 4A`) and receives a `## 7. Supplemental Turn Fact Ledger` backfill pass (`_backfill_uncovered_speaker_facts`) before final output.

---

## 4. Embedding the Autonomous Agent Session in Your Own App

Use `createRetrievalAgentSession()` with `useAutonomousW14: true` (`PRODUCTION_AUTONOMOUS_CONFIG`) and `createPreDeliveryEvaluator()`:

```ts
import { createRetrievalAgentSession } from "./agent/session-runner.ts";
import {
  createConfiguredModelRuntime,
  createPreDeliveryEvaluator,
} from "./agent/src/llm/provider-setup.ts";

const configured = await createConfiguredModelRuntime({
  enableGlm53: true,
  enableJev1140: false, // JEV reranker runs inside search_daemon; online exit veto stays disabled
});

const preDeliveryEvaluatorFn = createPreDeliveryEvaluator({
  thinkingLevel: "medium",
});

const assembled = await createRetrievalAgentSession({
  useAutonomousW14: true,
  snapshotDir: "/path/to/var/snapshots/my_corpus/current",
  blindSandboxMode: true,
  modelRuntime: configured.runtime,
  model: configured.agentModel,
  preDeliveryEvaluatorFn,
  quiet: true,
});

try {
  await assembled.session.prompt(
    "What training activities did Audrey join for her dogs? Put the final answer in \\boxed{...}.",
  );
  console.log(assembled.runtime.getTelemetry());
} finally {
  assembled.session.dispose();
}
```
