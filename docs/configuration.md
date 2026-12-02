# Configuration Guide

AgentRetrieval keeps secrets strictly out of code, manifests, and telemetry traces while exposing clean environment variables and typed TypeScript/Python configuration objects.

---

## 1. Environment Variables (`.env`)

Copy `.env.example` to `.env` at the repository root:

```bash
cp .env.example .env
```

| Variable | Component | Default | Description |
| :--- | :--- | :--- | :--- |
| `AR_VAR_DIR` | Python & TS | `./var` | Runtime directory for snapshots, compiled wikis, caches, and evaluation outputs (must reside on a local POSIX filesystem, not `/mnt/`). |
| `AR_SHARED_DATASETS_DIR` | Normalizers | `./datasets` | Root folder containing raw benchmark datasets. |
| `AR_SPARSE_MODEL_DIR` | Indexer & Daemon | `./models/opensearch-neural-sparse-encoding-multilingual-v1` | Local path to [`opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1) for `neural_sparse_opensearch_v1` / `adaptive_hybrid`. |
| `AR_LLM_PROVIDER` | Python Compiler | `openai_compat` | Provider wire protocol: `openai_compat`, `glm`, or `deepseek`. |
| `AR_OPENAI_BASE_URL` / `OPENAI_BASE_URL` | Python & TS | `https://api.openai.com/v1` | Any OpenAI-compatible Responses / Chat Completions endpoint. |
| `AR_OPENAI_API_KEY` / `OPENAI_API_KEY` | Python & TS | `""` | API key for the primary LLM and Pre-Delivery Evaluator (`AR_OPENAI_KEY_FILE` is also supported for `chmod 600` key files). |
| `AR_OPENAI_MODEL` / `AR_AGENT_MODEL` | Python & TS | `gpt-5` | Main reasoning agent model ID (`gpt-5`, `gpt-5.4`, `o3`, etc.). |
| `AR_OPENAI_PREPROCESS_MODEL` | Python Compiler | Same as `AR_OPENAI_MODEL` | Model ID for Pass-1 sliding-window atomic extraction. |
| `AR_OPENAI_EFFORT` / `AR_OPENAI_PREPROCESS_EFFORT` | Python Compiler | `medium` / `low` | Reasoning effort for Pass 2–4 and Pass 1 (`low` \| `medium` \| `high`). |
| `TYPESAFE_API_KEY` / `AR_JEV_API_KEY` | Python & TS | `""` | Optional key for `jev-1.14.0` `SORT_ONLY` reranking and offline rubric judges (`AR_JEV_KEY_FILE` also supported). |
| `AR_GLM_API_KEY` / `AR_GLM_MODEL` | Python & TS | `""` / `glm-5.3` | Optional Anthropic-wire GLM configuration (`AR_GLM_BASE_URL=https://open.bigmodel.cn/api/anthropic`). |
| `AR_SEARCH_ENGINE` | TS Runtime | `auto` | Search backend selector: `auto` (`TsSearchEngine` + `arspinv_napi.node`), `ts`, or `python` (`search_daemon.py` JSON-RPC fallback). |
| `AR_HARNESS_CANDIDATE_FILE` | Evolution / TS | unset | Optional path to a `HarnessCandidate` JSON file injecting runtime overrides for `system_prompt` and auxiliary evaluator/finalizer prompts inside isolated verification runs. |

> **Downloading the Learned Sparse Model**: AgentRetrieval uses [`opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1). Download it to the default path (gitignored under `models/`) via:
> ```bash
> .venv/bin/hf download opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 \
>   --local-dir ./models/opensearch-neural-sparse-encoding-multilingual-v1
> ```

---

## 2. TypeScript Harness Presets (`agent/src/harness/runtime-config.ts`)

| Preset Constant | Stage | `useSlotGraphFsm` | `enableJevSemanticVerifier` | `enablePreDeliveryEvaluator` | `disableLocalWindow` | `compactEveryNTurns` | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`PRODUCTION_AUTONOMOUS_CONFIG`** *(Default)* | `V4_SELECTIVE_ENHANCEMENTS` | `false` | `false` | `true` | `true` | `4` | Current production profile: pure `AGENTS.md` + inline search tracking + stateless `PreDeliveryEvaluator`. |
| `LEGACY_FLAGSHIP_CONFIG` | `V4_SELECTIVE_ENHANCEMENTS` | `true` | `true` | `false` | `false` | `6` | Legacy SlotGraph FSM + JEV exit veto profile. |
| `BASELINE_MVP_CONFIG` | `V1_MVP_SKILL` | `false` | `false` | `false` | `false` | N/A | Minimal BM25 + `rg` baseline without hybrid reranking or entity wiki. |

> **CLI Toggle (`LocalWindow`)**: `agent/scripts/run-benchmark-eval.ts` defaults to `LocalWindow = OFF` (`disableLocalWindow: true`) in autonomous mode and supports explicit overrides via `--enable-local-window` and `--disable-local-window`.

---

## 3. Global Resource & Wall-Clock Budgets (`GlobalBudgetController`)

Production defaults applied in `agent/scripts/run-benchmark-eval.ts` and `agent/src/contracts/core-schemas.ts`:

- **Max Input Tokens**: `650,000`
- **Max Output Tokens**: `24,000`
- **Max Searches (`bm25_search`)**: `8` per query
- **Max Read Bytes (`read_node`)**: `98,304 Bytes (96 KiB)` per query (`8,192 B` default slice for raw docs, `32,768 B` default slice for `wiki_*` cards)
- **Max JEV Scoring Calls**: `32`
- **Wall-Clock Gentle Wrap-Up**:
  - Remaining `< 25s`: blocks starting new `bm25_search` calls while keeping `read_node` and `compute_helper` open;
  - Remaining `< 14s` with `>= 6` verified read receipts: pauses further reads to preserve synthesis headroom;
  - Remaining `< 28s`: `lateSettleBypassMs` allows immediate settlement without extra Layer-2 revision roundtrips.

---

## 4. Hippocampal Corpus Partition Strategies (`compiler/hippocampal_compiler.py`)

`resolve_partition_plan()` selects strict physical isolation domains to prevent homonym contamination across independent contexts:

| `isolation_mode` | Benchmark / Workload | Partition Key | Isolation Behavior |
| :--- | :--- | :--- | :--- |
| `isolated_conversation` | Multi-session dialogue (`LoCoMo`) | `<benchmark>::<sample_id>` | Coreference and timelines stay strictly inside each conversation group. |
| `isolated_query_haystack` | Per-user personal memory (`LongMemEval`) | `lme::<query_id>` | Each user's haystack is compiled and queried in complete isolation. |
| `isolated_episodic_run` | Sequential episode streams (`MemoryAgentBench`) | `mab::<run_id>` | Fact overwrites/updates apply strictly within one episode sequence. |
| `isolated_document` | Long scientific papers (`QASPER`) | `qasper::<paper_id>` | One research paper per partition; avoids cross-paper metric conflation. |
| `shared_enterprise` | Product workspaces (`HERB`) | `herb::<product>` | Cross-doc resolution (Pass 3) links Slack, PRs, and specs within a product. |
| `shared_kb` | Help centers (`WixQA`) | `wixqa::kb` | Generates explicit `wiki_disambig::*` disambiguation cards for overloaded terms. |
| *(Raw-Corpus-Only)* | Multi-hop encyclopedias / 512K enterprise search (`MuSiQue`, `EnterpriseRAG-Bench`) | *Skipped* | Skips Wiki compilation and runs directly on `term_stats.sqlite` + 5-layer `search_daemon`. |
