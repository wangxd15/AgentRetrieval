# AgentRetrieval Atomic Primitives Skill (`agent-retrieval-primitives`)

Use AgentRetrieval's standalone **atomic retrieval primitives** directly from **Claude Code, Codex, Cursor, GPT, or Pi** without needing a custom Harness runtime.

## Connection Options

- **Stdio MCP Server** (recommended for IDE/agent tool calls):
  ```bash
  ./scripts/with-node.sh node --experimental-strip-types bin/ar.ts mcp
  ```
- **Direct CLI** (`--json` outputs structured payloads for scripts or agents):
  ```bash
  npm run ar -- search "failover ext:md dir:runbooks" --col my_docs --json
  ```
- **Direct SQLite / Byte Store Inspection**:
  Ingested collections store `spatial.sqlite` (tables `documents`, `doc_tree_nodes`, `spatial_chunks`, `chunk_term_stats`, `entity_mentions`, `kg_events`, `read_receipt_audit`) alongside positional UTF-8 bytes in `raw_utf8.bin`.

## Recommended Atomic Retrieval Workflow (Zero-Harness / Third-Party Models)

1. **Exact Symbol / Literal Lookup (`ar_exact_grep` / `ar grep`) — L0**:
   - Fastest (`< 30ms`, zero LLM calls) via `tgrep` (if installed) or `ripgrep`.
   - Supports Filter DSL inline: `TOKEN_BUCKET_LIMIT ext:ts dir:"src/auth"`.
2. **BM25 / Sparse / Hybrid Search + Batch Preview (`ar_search` / `ar search`) — L1**:
   - Use clean keywords + optional Filter DSL (`col:`, `dir:`, `ext:`, `lang:`, `doc:`, `tag:`, `after:YYYY-MM-DD`, `before:YYYY-MM-DD`, `date:YYYY-MM-DD`).
   - Returns compact deduplicated Top-K document previews (`topDocsSummary` + `sectionMap`).
   - Pass `auto_read_top_k: 3` (or call `ar_batch_read`) to inspect multiple candidate sections in a single turn.
3. **Byte-Exact Progressive Reading (`ar_inspect_doc`, `ar_read_node`, `ar_batch_read`)**:
   - For long documents, call `ar_inspect_doc` first to inspect H1/H2 outlines and navigation hints.
   - Read exact UTF-8 spans with `ar_read_node` (`READ_SECTION_SUBTREE`, `READ_SECTION_SELF`, `READ_MERGED_NEIGHBORS`, `READ_CHUNK`) or `ar_batch_read` (up to 16 parallel reads).
   - Every read issues an unforgeable `ReadReceipt` (`receipt_id`, byte intervals, SHA-256 prefix) that can be checked with `ar_verify_receipt`.
4. **Chronological Timeline Queries (`ar_query_entity_ledger`)**:
   - When a collection has compiled Wiki KG events (`ar ingest --compile-wiki`), call `ar_query_entity_ledger` to trace lifecycle transitions (`PROPOSED`, `COMPLETED_SUCCEEDED`, `SUPERSEDED`) before reading source docs.
5. **Escalating to Stratified Synthesis (`ar_ask` / `ar ask`)**:
   - Stay in atomic `L0`/`L1` mode (`ar_exact_grep`, `ar_search`, `ar_batch_read`) when driving your own reasoning loop.
   - Use `ar_ask(mode="assist")` for quick 1-shot decomposition + synthesis, or `ar_ask(mode="agent")` for full multi-turn L3 Harness verification on deep multi-hop tasks.

## Optional Dense Semantic Channel (`EmbeddingGemma-2` + `@zvec/zvec`)

- Build or update a collection's single-profile `dense.zvec` index via `llama-server` / `vLLM` `/v1/embeddings`:
  ```bash
  npm run ar -- ingest my_docs --build-dense --embedding-url http://127.0.0.1:8090 --embedding-dim 768
  ```
- **C0 Profile Lock**: Each collection locks one `EmbeddingProfile` (`model`, `revision`, `dimension`, `normalized`, `metric`). Switching models or MRL dimensions requires `--rebuild-dense` and never silently mixes incompatible vectors.
- When `AR_EMBEDDING_URL` or `--embedding-url` is present, `L1`/`L2`/`L3` searches fuse **BM25 + L3-TAAT Sparse + Dense Zvec** automatically.

## Local Workbench (`ar ui`) & Private-Corpus RSI (`ar eval` / `ar evolve`)

- **Local Web UI Workbench** (`http://127.0.0.1:4173` loopback-only):
  ```bash
  npm run ar -- ui --port 4173
  ```
  Provides collection/index health inspection (`qmd`), Filter-DSL table search (`dowse`), UTF-8 byte-slice viewer + `ReadReceipt` SHA-256 verification + `vscode://file/` links (`DigUp`), and L2/L3 provenance cards.
- **Evaluate & Evolve on Private `user_eval.jsonl`**:
  ```bash
  npm run ar -- eval --col my_docs --dataset ./user_eval.jsonl --out ./var/private_eval --json
  npm run ar -- evolve --traces ./var/private_eval --out ./var/private_rsi --json
  ```
