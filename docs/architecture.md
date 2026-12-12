# System Architecture

AgentRetrieval implements a **Dense-Free** universal retrieval architecture built on a clean separation between a TypeScript **Control Plane** (`agent/`) and a Hot-Resident Python **Search & Compute Plane** (`src/agent_retrieval/`). Rather than replacing lexical precision with dense vector embeddings, the system combines `BM25`, `OpenSearch Neural Sparse`, `ripgrep` regex/window co-occurrence, pure-body corpus statistics, a deterministic UTF-8 byte-tree store with SHA-256 `ReadReceipt` provenance, and an optional lossless **Hippocampal Entity Wiki** sidecar index.

---

## 1. Dual-Plane System Topology

```mermaid
flowchart TB
    subgraph Offline["Offline Indexing & Hippocampal Compilation Plane"]
        Raw["Normalized Raw Corpus (corpus.normalized.jsonl)"] --> Part["Corpus Partition Planner (6 isolation strategies)"]
        Part --> Comp["hippocampal_compiler.py (Pass 1-4 + Sec 7 Fact Backfill)"]
        Comp -->|"Sidecar wiki_* + Pure-Body Invariant"| Idx["snapshot_indexer.py (SQLite WAL + raw_utf8.bin + Zvec + term_stats + rg_docs)"]
    end

    subgraph Control["Online Control Plane — Node >= 22 TypeScript Harness"]
        Runner["session-runner.ts"] --> Harness[".pi/extensions/retrieval-harness.ts (AGENTS.md + Budget Ledger + srch_N.md Spill Buffer)"]
        Store["sqlite-spatial-snapshot.ts (SHA-256 ReadReceipt pread)"] --> Harness
        Harness -->|"agent_before_settle (L1<=3 repairs, L2<=1 audit)"| Eval["provider-setup.ts PreDeliveryEvaluator (Stateless Same-Tier, 2400-char Citation Window)"]
    end

    subgraph Compute["Hot-Resident Data & Compute Plane — Python 3.12 Daemon"]
        Daemon["search_daemon.py (stdio JSON-RPC v1.5.0, 5-Layer Search)"]
        JEV["jev-1.14.0 Classifier (SORT_ONLY + Top-6 Exact Lexical Protection)"]
        Daemon <-->|"Round-0 + Hop-1 SAG2 Rerank"| JEV
    end

    Idx --> Daemon
    Idx --> Store
    Harness <-->|"stdio JSON-RPC v1.5.0 (Top-40 hits + <=5 wiki_cards)"| Daemon
    Harness -->|"read_node (32 KiB Wiki / 8 KiB Raw)"| Store
```

---

## 2. Offline Hippocampal Entity Wiki Compiler (`compiler/`)

Standard hierarchical community summarization (such as recursive cluster summaries) compresses away rare, single-mention details over multiple summarization hops. AgentRetrieval prevents detail loss via three invariants:

1. **Pure-Body Statistical Isolation (`I3`)**: `term_stats.sqlite` computes TF/DF/IDF strictly over raw documents (`body_len = 0` for derived `wiki_*` cards) so statistical query expansion is never biased by synthetic headings.
2. **Strict Partition & `all()` Subset Scoping (`I5`)**: Corpora are partitioned by isolation boundary (conversation, query haystack, episodic run, paper, enterprise product, or shared KB). Derived `wiki_*` cards sit outside the raw candidate pool in `matched_wiki_cards` and are exposed only when **every** (`all()`) linked source `doc_id` belongs to the active query scope.
3. **4-Pass Compilation + Deterministic Section-7 Backfill**:
   - **Pass 1 (Context-Window Atomic Extraction)**: Extracts pronoun-free atomic facts, resolves relative dates to sortable `YYYY-MM-DD`, indexes `[Shared Image / Photo / Attachment]` turns, and tags assistant suggestions as `[PROPOSAL_ONLY]`.
   - **Pass 2 (Intra-Partition Synthesis)**: Clusters aliases using canonical merge keys and preserves causal origin + recent state (`evo[:16] + evo[-48:]`).
   - **Pass 3 (Cross-Doc Entity Resolution)**: Runs on `shared_enterprise` and `shared_kb` partitions to emit explicit `LINK`, `ADD_DISTINCT`, or `UNRESOLVED` decisions and `wiki_disambig::*` pages.
   - **Pass 4 (Deterministic Pointer Audit + Adversarial Verifier)**: Rejects out-of-scope links or out-of-bounds `[[source: doc#L1-L2 (bytes sb..eb)]]` offsets before an adversarial verifier checks grounding.
   - **Section-7 Atomic Fact Backfill & v1.1 Event Ledger (`enrich_v11.py` -> `kg_events`)**: Deterministically scans Pass-1 facts omitted during Pass-2 synthesis and appends compact dated entries to `## 7. Supplemental Turn Fact Ledger` (capped at `31,200 Bytes`), populates up to `140` BM25 terms prioritizing `## 7` and `## 4`, and emits `kg_events` SQLite rows plus Canonical 10-key metadata anchored to UTF-8 byte coordinates.

---

## 3. Five-Layer Dense-Free Retrieval Funnel (`daemon/search_daemon.py`)

```mermaid
sequenceDiagram
    participant Q as Query / Sandbox
    participant A as Main Agent
    participant H as Retrieval Harness
    participant D as Search Daemon
    participant E as PreDeliveryEvaluator

    Q->>H: before_agent_start: Inject 40-line AGENTS.md + GlobalBudgetController
    A->>H: bm25_search(sub_queries, optional confirmed_facts / missing_gaps)
    H->>D: multi_condition_search (Follow-up Q0 Stripping + Wiki 2-Hop Pooling)
    D-->>H: Top-40 SORT_ONLY hits + <=5 matched_wiki_cards
    H-->>A: Return 13-line Compact File Manifest ONLY (write search_results/srch_N.md)
    loop Pure File-First Progressive Disclosure
        A->>H: read("search_results/srch_N.md", offset=1, limit=180)
        A->>H: read_node(doc_id) -> 32 KiB Wiki or 8 KiB Raw + SHA-256 ReadReceipt
        opt Date / Arithmetic Computation
            A->>H: compute_helper(date_diff / date_offset / sort_events / eval_math)
        end
    end
    A->>H: Emit candidate answer with 0 tool_calls -> triggers agent_before_settle
    H->>H: Layer 1 Deterministic Gate (Completion Guard, TeX box fix, ReadReceipt verify)
    H->>E: Layer 2 Stateless Same-Tier Audit (Top-15 status + Cited Lines 2400-char/doc)
    alt Concrete unread lead / unclosed hop / identity mismatch
        E-->>A: verdict="REVISE" + actionable_guidance -> resume search/read
    else Verified grounded answer (or <=28s bypass)
        E-->>Q: verdict="PASS" -> settled final response
    end
```

1. **L1 Scope & Tri-State Metadata Filtering**: Hard document/corpus isolation plus strict `all()` checking on `matched_wiki_cards`.
2. **L2 Deterministic `ripgrep` & Optional `LocalWindow`**: Narrowing via `term_stats.sqlite` with automatic `ripgrep` multi-format date regex expansion, plus an opt-in LogicalRAG-style (`arXiv:2605.27123`) CNF `LocalWindow` co-occurrence verifier (`must_cooccur_groups`, Wiki-linked canonical alias bridging, quorum fallback, and `[LocalWindow Explain]` diagnostics). In autonomous mode (`PRODUCTION_AUTONOMOUS_CONFIG`), `LocalWindow` defaults to OFF (`disableLocalWindow: true`) and can be enabled on demand via `--enable-local-window`.
3. **L3 Adaptive Hybrid Scoring (`adaptive_hybrid`)**: Dynamically balances `BM25` and `OpenSearch Neural Sparse` using lexical score sharpness (`top1 / top10`) and WordPiece tokenization shatter rate.
4. **L4 Per-Condition Quota RRF, Follow-up `Q0` Decoupling & 2-Hop Wiki Pooling**:
   - Retains lightweight `_q0_anchor` only on single-subquery first turns when lexical coverage is low;
   - **Follow-up `Q0` Stripping**: Removes `Q0` from `jev_query` whenever `is_followup_search=true` or multiple targeted sub-queries exist so Hop-1 docs cannot starve Hop-2/Hop-3 leads;
   - Pools up to `12` primary span coordinates directly from `[[source: ...]]` links across matched Wiki cards.
5. **L5 `SORT_ONLY` Semantic Reranking & Protection**: Small classifiers (`jev-1.14.0`) never drop candidates by score threshold; exact lexical bridges (`norm_lex >= 0.80`) are protected in Top-6 alongside multi-anchor KWIC windows (`~360 chars`).

---

## 4. Progressive File-First Disclosure & Two-Layer Settlement Gate

- **Autonomous Action Surface**: `bm25_search` (with optional inline `confirmed_facts`, `missing_gaps`, `superseded_or_reopened`, and `plan_steps` fields eliminating standalone state-machine turns), `read`, `read_node` (injecting lossless `[Derived Calendar Anchors]` on dated sessions), `compute_helper`, plus conditional `query_entity_ledger` when compiled `kg_events` rows are present in the snapshot.
- **13-Line Manifest, Inline Compact Preview & Context-Pressure Folding**: Full hits spill to disk (`search_results/srch_1.md`) with Top-`K` deduplicated distinct-doc `Preview` cards and stale buffer folding (`state-and-compaction.ts`); when total context exceeds `160,000` characters, stale `read_node` bodies in older turns compress cleanly while preserving recent turns and line/receipt pointers.
- **Layer 1 Deterministic Gate (`agent_before_settle`)**: Blocks premature conversational pauses (`Completion Guard`), repairs escaped `\boxed{Insufficient\ evidence}`, verifies Turn-1 rolling-wave plan decomposition and pre-abstention Top-5 unread docs, closes missing/disguised `\boxed{...}` refusals under `best_effort`, enforces verified `ReadReceipt` SHA-256 pointers + 1-based `#Lstart-Lend` citations, and forbids settling solely on `wiki_*` cards.
- **Layer 2–3 Tool-Equipped `PreDeliveryEvaluator` & Truncation-Guarded `CleanContextFinalizer`**: Builds a `[Cited Lines]` evidence packet (`48,000` chars total for CF, `32,000` chars for PDE) giving main-draft cited docs `3×` weight without dropping tail read docs. Under risk gating (`remainingWallMs >= 55s` with truncation, `[PARTIAL_READ]`, unread high-rank/`same_title`/`read-but-uncited` docs, abstention, or temporal/count queries), `PreDeliveryEvaluator` executes up to 2 read-only audit rounds (`verify_read_doc`, max 4 reads without minting `ReadReceipt`s, plus `verify_compute`), may unlock `+2` search calls (up to `12`) when requesting follow-up verification, and supports decoupled cross-family credentials (`AR_VERIFIER_MODEL`, `AR_VERIFIER_BASE_URL`, `AR_VERIFIER_KEY_FILE`). `CleanContextFinalizer` rejects destructive abstention or truncation-visibility rewrites so incomplete excerpts never overwrite grounded primary claims.

---

## 5. Dual-Loop Reflective Harness Evolution (`agent/src/evolution/`)

Designed from first principles around **minimal fixed offline asset investment ("Light Pre-Processing + Heavy Post-Processing")**—which independently converges with **LazyGraphRAG**, **Raw-RAG** (`arXiv:2610.30755`), and **GEPA** (`arXiv:2507.19457`)—AgentRetrieval separates invariant evaluation gates from mutable online harness components:

- **Fixed Deterministic Outer Loop (`attribution.ts`, `pareto-gate.ts`)**:
  - Parses completed benchmark traces, isolates upstream HTTP 429/5xx blips (`upstream_transport_error`), and assigns every actionable failure to five funnel codes (`F1_LEXICAL_MISS`, `F2_BRIDGE_MISS`, `F3_PRUNED_EARLY`, `F4_SYNTHESIS_OMISSION`, `F5_PREMATURE_OR_LOOP`) plus fine-grained sub-clusters (`unread_high_rank_skip`, `partial_read_omission`, `verbose_boxed_format`, etc.).
  - Enforces **Anti-Overfit Linting** (rejecting leaked query IDs, benchmark names, hardcoded facts, no-ops, or prompt bloat) and **3 progressive verification tiers**: *(Stage 1)* failing error-batch fix rate -> *(Stage 2)* previously passing guard-batch zero regression -> *(Stage 3)* held-out verification + **Pareto Frontier Pool** retention.
- **Mutable Inner Loop & Runtime Injection (`reflector.ts`, `orchestrator.ts`, `session-runner.ts`)**:
  - `DualLoopHarnessEvolver` targets `system_prompt`, `retrieval_skill`, `pre_delivery_evaluator`, `clean_context_finalizer`, `format_guard`, or `hippocampal_wiki_hint` and injects candidate overrides safely in isolated verification runs via `AR_HARNESS_CANDIDATE_FILE` (handled cleanly inside `loadHarnessCandidateOverrides` + `provider-setup.ts`).
