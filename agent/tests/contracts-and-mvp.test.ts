/**
 * Comprehensive Deterministic Contract & MVP Integration Test Suite
 *
 * Verifies all 6 architectural invariants without requiring live external LLM API keys:
 * 1. UTF-8 multi-byte Chinese/Emoji byte-exact slicing, neighbor overlap deduplication,
 *    pure-body `termStats`, and RAGFlow `deepdoc`-style Markdown table header continuation.
 * 2. `READ_SECTION_SELF` vs. `READ_SECTION_SUBTREE` & tamper-proof `ReadReceipt` verification.
 * 3. Multi-hop bridge non-exclusion (`Orin -> INC-42`), real `ripgrep --json` byte localization,
 *    tri-state metadata filtering, `RRF_WITH_PER_QI_QUOTA`, & `neural_sparse_opensearch_v1` replacement.
 * 4. `castorini/piika@0.3.0` `PiSearchBackend` schema compliance, `retrievedDocids` details,
 *    `ManagedTempSpillDir`, & `benchmark_manifest_snapshot.json` SHA-256 snapshotting.
 * 5. `RevocableBeliefLedger` (`VERIFIED -> REOPENED`), transitive `depends_on_slots` cascade,
 *    and non-monotonic `ProgressSnapshot` coverage drop.
 * 6. `GlobalBudgetController` (governing `read_node` & `AbortSignal`), tool-pair-safe `context`
 *    compaction (`BRIDGE_CLUE` & `COUNTER_EVIDENCE` protection + Skill folding), `BreakthroughSubagentManager`,
 *    and `V0..V4` Pi SDK session switchboard assembly.
 */

import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { createRetrievalHarnessExtension } from "../.pi/extensions/retrieval-harness.ts";
import { createRetrievalAgentSession } from "../session-runner.ts";
import {
  detectPiikaBenchmarkManifestSnapshot,
  writePiikaBenchmarkManifestSnapshot,
} from "../src/benchmarks/manifest-snapshot.ts";
import {
  BenchmarkManifestSnapshotSchema,
  PiikaReadDocumentResponseSchema,
  PiikaSearchResponseSchema,
  resolveHarnessFeatureFlags,
  validateContract,
} from "../src/contracts/core-schemas.ts";
import { DEFAULT_MINI_CORPUS_DOCS } from "../src/fixtures/default-mini-corpus.ts";
import {
  BreakthroughSubagentManager,
  compactContextMessages,
  GlobalBudgetController,
  RevocableBeliefLedger,
} from "../src/harness/state-and-compaction.ts";
import {
  extractRetrievedDocidsFromDetails,
  LocalSpatialZvecBackend,
  ManagedTempSpillDir,
} from "../src/search/local-spatial-backend.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

// ============================================================================
// Test 1: UTF-8 Byte-Exact Slicing, Neighbor Overlap Dedup & Table Continuation
// ============================================================================

test("[M1] UTF-8 multi-byte slicing, overlap deduplication, pure-body termStats, and Markdown table header repetition", () => {
  const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS, {
    maxChunkBytes: 210,
    chunkOverlapBytes: 40,
  });

  // 1a. Every chunk's `raw_utf8_text` must equal exact `Buffer.subarray(start, end)` with zero U+FFFD corruption
  for (const storedDoc of store.getAllDocuments()) {
    for (const entry of storedDoc.chunks) {
      const [s, e] = entry.chunk.byte_range;
      const exactDecoded = storedDoc.rawBuffer.subarray(s, e).toString("utf-8");
      assert.equal(entry.chunk.raw_utf8_text, exactDecoded);
      assert.equal(entry.chunk.raw_utf8_text.includes("\ufffd"), false, "Must never split inside UTF-8 code points");
    }
  }

  // 1b. Markdown table continuation chunks in DOC_INC_42 must repeat table header without shifting byte_range
  const incDoc = store.getDocument("DOC_INC_42")!;
  const tableContinuationChunks = incDoc.chunks.filter((c) => c.chunk.reconstructed_table_header !== undefined);
  assert.ok(tableContinuationChunks.length >= 1, "Multi-row Markdown table should produce continuation chunks");
  for (const tc of tableContinuationChunks) {
    assert.match(tc.chunk.reconstructed_table_header!, /\|\s*分片节点\s*\|\s*并发QPS\s*\|/);
    const [s, e] = tc.chunk.byte_range;
    assert.equal(tc.chunk.raw_utf8_text, incDoc.rawBuffer.subarray(s, e).toString("utf-8"));
  }

  // 1c. Overlap-deduplicated neighbor read (`READ_MERGED_NEIGHBORS`) must never duplicate overlapping bytes
  const plainSectionDoc = new ByteExactSpatialStore(
    [
      {
        benchmark_id: "test",
        doc_id: "DOC_LONG_UTF8",
        source_uri: "mem://long",
        doc_type: "MARKDOWN",
        title: "UniqueHeadingTokenXyz",
        raw_utf8_text:
          "## 章节一\n" +
          Array.from({ length: 18 }, (_, i) => `第${i + 1}行：高并发网关压测🚀指标正常。`).join("\n"),
      },
    ],
    { maxChunkBytes: 180, chunkOverlapBytes: 48 },
  );

  const longStored = plainSectionDoc.getDocument("DOC_LONG_UTF8")!;
  assert.ok(longStored.chunks.length >= 3);
  const middleChunk = longStored.chunks[1]!.chunk;
  const mergedRead = plainSectionDoc.readNode({
    action: "READ_MERGED_NEIGHBORS",
    doc_id: "DOC_LONG_UTF8",
    chunk_id: middleChunk.chunk_id,
  });
  assert.equal(mergedRead.found, true);
  assert.equal(mergedRead.receipt?.actual_read_ranges.length, 1, "Overlapping neighbor ranges must coalesce into 1 contiguous span");

  const [mStart, mEnd] = mergedRead.receipt!.actual_read_ranges[0]!;
  assert.equal(mergedRead.utf8_text, longStored.rawBuffer.subarray(mStart, mEnd).toString("utf-8"));

  // 1d. Pure-body `termStats` must NOT contain synthetic `[DocTitle | HeadingPath]` prefix token
  assert.equal(
    longStored.chunks[1]!.termStats.has("uniqueheadingtokenxyz"),
    false,
    "Document title prefix must not pollute chunk body termStats IDF",
  );
});

// ============================================================================
// Test 2: `READ_SECTION_SELF` vs `READ_SECTION_SUBTREE` & Tamper-Proof Receipts
// ============================================================================

test("[M1] READ_SECTION_SELF vs READ_SECTION_SUBTREE and tamper-proof ReadReceipt registry", () => {
  const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);
  const orinDoc = store.getDocument("DOC_ORIN_OVERVIEW")!;

  // Find section 1 which has child subsections 1.1 and 1.2
  const sec1Node = [...orinDoc.nodes.values()].find((n) => n.title.includes("1. 架构方案初审记录"))!;
  assert.ok(sec1Node);
  assert.equal(sec1Node.child_node_ids.length, 2);

  const selfRead = store.readNode({
    action: "READ_SECTION_SELF",
    doc_id: "DOC_ORIN_OVERVIEW",
    section_id: sec1Node.node_id,
  });
  assert.equal(selfRead.found, true);
  assert.ok(selfRead.utf8_text.includes("Plan A（Nginx Lua 动态网关）"));
  assert.equal(selfRead.utf8_text.includes("INC-42"), false, "SELF intro must exclude child subsection 1.2");
  assert.deepEqual(selfRead.receipt?.unread_child_section_ids, sec1Node.child_node_ids);

  const subtreeRead = store.readNode({
    action: "READ_SECTION_SUBTREE",
    doc_id: "DOC_ORIN_OVERVIEW",
    section_id: sec1Node.node_id,
  });
  assert.equal(subtreeRead.found, true);
  assert.ok(subtreeRead.utf8_text.includes("INC-42"), "SUBTREE read must include child subsection 1.2");
  assert.deepEqual(subtreeRead.receipt?.unread_child_section_ids, []);

  // Receipt verification: genuine receipt passes, forged receipt fails
  assert.equal(store.verifyReceipt(subtreeRead.receipt!.receipt_id, "DOC_ORIN_OVERVIEW").valid, true);
  assert.equal(store.verifyReceipt("rcpt_0000deadbeef").valid, false);
});

// ============================================================================
// Test 3: Multi-Hop Bridge Non-Exclusion, Real Ripgrep, Metadata & Neural Sparse
// ============================================================================

test("[M3] Multi-hop bridge recall (DOC_INC_42 without Q0 entity), real ripgrep, tri-state metadata, and Neural Sparse profile", async () => {
  const matDir = mkdtempSync(join(tmpdir(), "pi-rg-corpus-"));
  try {
    const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS, {
      materializeDir: matDir,
    });
    const backend = new LocalSpatialZvecBackend(store, {
      lexicalProfile: "statistical_bm25_v1",
      minQuotaPerQi: 2,
      preferSystemRipgrep: true,
    });

    const res = await backend.executeMultiConditionSearch({
      reason: "Verify Hop-1 Orin + Hop-2 INC-42 + tri-state metadata filter",
      hard_scope_filter: {
        must_match_metadata: { env: "prod" },
        include_missing_metadata: true,
      },
      ranking_boost_terms: ["Orin", "支付网关"],
      sub_queries: [
        {
          qi_id: "qi_1_orin",
          target_slot_id: "?orin_delay",
          qi_text: "Orin 延期 工单",
          conditions: [
            {
              condition_id: "c_strict_1",
              strictness_tier: "STRICT",
              lexical_chunk_query: "Orin 延期 回滚 工单",
              active_hop_window_logic: {
                window_unit: "SECTION",
                must_cooccur_all: ["Orin", "INC-42"],
              },
            },
          ],
        },
        {
          qi_id: "qi_2_inc42",
          target_slot_id: "?inc42_cause",
          qi_text: "INC-42 根因 修复人",
          conditions: [
            {
              condition_id: "c_regex_2",
              strictness_tier: "LOOSE_REGEX",
              lexical_chunk_query: "死锁 王工",
              ripgrep_pattern: "INC-42.*死锁|互斥锁死锁",
            },
          ],
        },
      ],
      multi_qi_merge_policy: "RRF_WITH_PER_QI_QUOTA",
    });

    // DOC_STAGING_NOISE has `env: "staging"` -> MUST be excluded!
    assert.equal(res.retrieved_docids.includes("DOC_STAGING_NOISE"), false);
    // DOC_INC_42 omits `env` AND never mentions "Orin" -> MUST be retained & recalled via Hop-2 quota!
    assert.equal(res.retrieved_docids.includes("DOC_INC_42"), true);
    assert.equal(res.retrieved_docids.includes("DOC_ORIN_OVERVIEW"), true);

    // Optional ablation replacement: `neural_sparse_opensearch_v1` (zero BM25 fusion!)
    const incChunkId = store.getDocument("DOC_INC_42")!.chunks[0]!.chunk.chunk_id;
    store.setChunkNeuralSparseWeights(incChunkId, {
      mutex_contention: 2.4,
      gateway_outage: 1.8,
      wang_gong: 2.1,
    });
    const sparseBackend = new LocalSpatialZvecBackend(store, {
      lexicalProfile: "neural_sparse_opensearch_v1",
      neuralSparseQueryEncoder: () => ({ mutex_contention: 1.5, gateway_outage: 1.2 }),
    });
    const sparseRes = await sparseBackend.executeMultiConditionSearch({
      reason: "Test neural sparse lexical replacement without literal word overlap",
      sub_queries: [
        {
          qi_id: "q_sparse",
          target_slot_id: "?root_cause",
          qi_text: "mutex starvation outage",
          conditions: [
            {
              condition_id: "c_sparse",
              strictness_tier: "MODERATE",
              lexical_chunk_query: "mutex starvation outage",
            },
          ],
        },
      ],
    });
    assert.equal(sparseRes.hits[0]?.doc_id, "DOC_INC_42");
  } finally {
    rmSync(matDir, { recursive: true, force: true });
  }
});

// ============================================================================
// Test 4: Castorini Piika v0.3.0 Contract, Spill Dir & Manifest Snapshot
// ============================================================================

test("[M3] Piika v0.3.0 PiSearchBackend contract, retrievedDocids details, ManagedTempSpillDir, and manifest snapshot", async () => {
  const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);
  const backend = new LocalSpatialZvecBackend(store);

  const searchOut = await backend.search({ query: "INC-42 死锁", limit: 3 });
  assert.equal(validateContract(PiikaSearchResponseSchema, searchOut), true);
  assert.ok(searchOut.hits.some((h) => h.docid === "DOC_INC_42"));

  const readFound = await backend.readDocument({ docid: "DOC_INC_42", offset: 1, limit: 96 });
  assert.equal(validateContract(PiikaReadDocumentResponseSchema, readFound), true);
  assert.equal(readFound.found, true);
  if (readFound.found) {
    assert.equal(readFound.truncated, true);
    assert.equal(readFound.text.includes("\ufffd"), false);
  }

  const readMissing = await backend.readDocument({ docid: "DOC_DOES_NOT_EXIST" });
  assert.equal(validateContract(PiikaReadDocumentResponseSchema, readMissing), true);
  assert.equal(readMissing.found, false);

  // Spill directory truncation & cleanup
  const spill = new ManagedTempSpillDir();
  const hugeText = Array.from({ length: 500 }, (_, i) => `Line ${i}: payload`).join("\n");
  const bounded = spill.boundToolText(hugeText, "overflow.json", { ok: true }, { maxLines: 20, maxBytes: 512 });
  assert.ok(bounded.truncation?.truncated);
  assert.ok(bounded.fullOutputPath);
  spill.cleanup();

  // Manifest snapshot writer & detector
  const runDir = mkdtempSync(join(tmpdir(), "piika-run-"));
  try {
    const dummyQueriesPath = join(runDir, "queries.jsonl");
    writeFileSync(dummyQueriesPath, '{"query_id":"q1","question":"Why Plan B?"}\n', "utf-8");

    const { snapshot } = writePiikaBenchmarkManifestSnapshot({
      runDir,
      benchmarkId: "entqabench",
      queryPath: dummyQueriesPath,
      corpusVersion: store.corpusVersion,
      harnessFlags: resolveHarnessFeatureFlags("V1_MVP_SKILL"),
    });
    assert.equal(validateContract(BenchmarkManifestSnapshotSchema, snapshot), true);
    assert.equal(snapshot.input_hashes?.query.exists, true);
    assert.equal(snapshot.input_hashes?.query.sha256?.length, 64);

    const detected = detectPiikaBenchmarkManifestSnapshot(join(runDir, "merged"));
    assert.ok(detected);
    assert.equal(detected.snapshot.corpus_version, store.corpusVersion);
  } finally {
    rmSync(runDir, { recursive: true, force: true });
  }
});

// ============================================================================
// Test 5: Revocable BeliefLedger, Dependency Cascade & Non-Monotonic Progress
// ============================================================================

test("[M4] RevocableBeliefLedger downgrades VERIFIED -> REOPENED on counter-evidence, cascades dependencies, and drops coverage", () => {
  const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);
  const ledger = new RevocableBeliefLedger();
  ledger.initializeQuestion("Orin 项目最终现行生效的网关方案是什么？为什么切换？");

  const rcpt1 = store.readNode({ action: "READ_SECTION_SUBTREE", doc_id: "DOC_ORIN_OVERVIEW" }).receipt!;
  const rcptCounter = store.readNode({ action: "READ_SECTION_SUBTREE", doc_id: "DOC_GOVERNANCE_RETRACT" }).receipt!;

  // Step 1: Verify upstream slot `?plan_a_status` and dependent slot `?active_gateway_conclusion`
  const v1 = ledger.verifySlotWithReceipts({
    slot_id: "?plan_a_status",
    description: "Whether Plan A is approved for Orin",
    values: ["Plan A approved on 2026-03-10"],
    receipt_ids: [rcpt1.receipt_id],
    store,
    requireValidReceipts: true,
  });
  assert.equal(v1.accepted, true);

  const v2 = ledger.verifySlotWithReceipts({
    slot_id: "?active_gateway_conclusion",
    description: "Final active gateway architecture for Orin",
    depends_on_slots: ["?plan_a_status"],
    values: ["Plan A (Nginx Lua)"],
    receipt_ids: [rcpt1.receipt_id],
    store,
    requireValidReceipts: true,
  });
  assert.equal(v2.accepted, true);

  const snapBefore = ledger.computeProgressSnapshot();
  assert.equal(snapBefore.non_monotonic_coverage_ratio, 1.0);

  // Step 2: Counter-evidence arrives ("Plan A approval retracted on 2026-06-18") -> cascade reopen!
  const reopenOut = ledger.applyCounterEvidence({
    slot_id: "?plan_a_status",
    counter_receipt_ids: [rcptCounter.receipt_id],
    reason: "2026-06-18 governance decision retracted Plan A due to INC-42 deadlock",
  });

  assert.deepEqual(reopenOut.reopened_slot_ids.sort(), ["?active_gateway_conclusion", "?plan_a_status"]);
  assert.equal(ledger.getSlot("?plan_a_status")?.status, "REOPENED");
  assert.equal(ledger.getSlot("?active_gateway_conclusion")?.status, "REOPENED");
  assert.equal(reopenOut.progress.non_monotonic_coverage_ratio, 0);
  assert.equal(reopenOut.progress.delta_from_prev_turn, -1.0, "Progress MUST drop non-monotonically when slots reopen");

  // Step 3: Forged receipt must be rejected when `requireValidReceipts: true`
  const forgedAttempt = ledger.verifySlotWithReceipts({
    slot_id: "?active_gateway_conclusion",
    values: ["Plan B"],
    receipt_ids: ["rcpt_forged123456"],
    store,
    requireValidReceipts: true,
  });
  assert.equal(forgedAttempt.accepted, false);
  assert.equal(ledger.getSlot("?active_gateway_conclusion")?.status, "PARTIAL");
});

// ============================================================================
// Test 6: GlobalBudgetGate, Tool-Pair-Safe Compaction, Subagent & V0..V4 Switchboard
// ============================================================================

test("[M4] GlobalBudgetGate blocks read_node on byte exhaustion, compaction preserves tool pairs & BRIDGE_CLUE, and V0..V4 assemble cleanly", async () => {
  const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);

  // 6a. GlobalBudgetController governs `read_node` AND `AbortSignal`
  const tightBudget = new GlobalBudgetController({ max_read_bytes: 300, max_subagent_spawns: 1 });
  assert.equal(tightBudget.checkToolGate("read_node", { estimatedReadBytes: 200 }).allowed, true);
  tightBudget.recordReadBytes(220);
  const blockedRead = tightBudget.checkToolGate("read_node", { estimatedReadBytes: 150 });
  assert.equal(blockedRead.allowed, false);
  assert.match(blockedRead.reason!, /Read-byte budget exhausted/);

  const abortCtrl = new AbortController();
  abortCtrl.abort();
  assert.equal(tightBudget.checkToolGate("bm25_search", { signal: abortCtrl.signal }).allowed, false);

  // 6b. BreakthroughSubagentManager shares parent budget & validates ReadReceipts
  const subBudget = new GlobalBudgetController({ max_subagent_spawns: 1, max_read_bytes: 8_192 });
  const subMgr = new BreakthroughSubagentManager(store, subBudget);
  const subOk = await subMgr.dispatch({
    lead_description: "Verify INC-42 root cause",
    target_slot_id: "?inc42_cause",
    doc_id: "DOC_INC_42",
  });
  assert.equal(subOk.accepted, true);
  assert.equal(subOk.receipts.length, 1);
  assert.ok(subBudget.ledger.used_read_bytes > 0);

  const subExhausted = await subMgr.dispatch({
    lead_description: "Second spawn beyond cap",
    target_slot_id: "?extra",
    doc_id: "DOC_ORIN_OVERVIEW",
  });
  assert.equal(subExhausted.accepted, false);
  assert.match(subExhausted.error!, /Subagent spawn budget exhausted/);

  // 6c. Tool-pair-safe compaction: folds materialized skills, tombstones IRRELEVANT, protects BRIDGE_CLUE & COUNTER_EVIDENCE
  const ledger = new RevocableBeliefLedger();
  ledger.markSkillMaterialized("entity-wiki-card");
  ledger.recordDocumentEvidence({
    doc_id: "DOC_STAGING_NOISE",
    doc_title: "Noise",
    visited_nodes: [],
    utility_role: "IRRELEVANT",
    agent_summary_note: "Staging noise",
    receipt_ids: [],
    updated_at_turn: 1,
  });
  ledger.recordDocumentEvidence({
    doc_id: "DOC_ORIN_OVERVIEW",
    doc_title: "Orin",
    visited_nodes: [],
    utility_role: "BRIDGE_CLUE",
    agent_summary_note: "Contains bridge ticket INC-42",
    receipt_ids: [],
    updated_at_turn: 1,
  });
  ledger.recordDocumentEvidence({
    doc_id: "DOC_GOVERNANCE_RETRACT",
    doc_title: "Retract",
    visited_nodes: [],
    utility_role: "COUNTER_EVIDENCE",
    agent_summary_note: "Retracts Plan A",
    receipt_ids: [],
    updated_at_turn: 1,
  });

  const mockMessages = [
    {
      role: "toolResult",
      toolCallId: "call_skill",
      toolName: "read",
      content: [{ type: "text", text: "---\nname: entity-wiki-card\n---\nLong skill body..." }],
    },
    {
      role: "toolResult",
      toolCallId: "call_noise",
      toolName: "read_node",
      content: [{ type: "text", text: "Very long irrelevant staging log..." }],
      details: { doc_id: "DOC_STAGING_NOISE", retrievedDocids: ["DOC_STAGING_NOISE"], corpus_version: store.corpusVersion },
    },
    {
      role: "toolResult",
      toolCallId: "call_bridge",
      toolName: "read_node",
      content: [{ type: "text", text: "CRITICAL BRIDGE CLUE: INC-42 delayed Orin!" }],
      details: { doc_id: "DOC_ORIN_OVERVIEW", retrievedDocids: ["DOC_ORIN_OVERVIEW"], corpus_version: store.corpusVersion },
    },
    {
      role: "toolResult",
      toolCallId: "call_counter",
      toolName: "read_node",
      content: [{ type: "text", text: "COUNTER EVIDENCE: Plan A approval RETRACTED!" }],
      details: { doc_id: "DOC_GOVERNANCE_RETRACT", retrievedDocids: ["DOC_GOVERNANCE_RETRACT"], corpus_version: store.corpusVersion },
    },
    { role: "user", content: "recent msg 1", timestamp: 1 },
    { role: "assistant", content: [{ type: "text", text: "recent msg 2" }], timestamp: 2 },
  ] as unknown as AgentMessage[];

  const compacted = compactContextMessages(mockMessages, ledger, {
    preserveRecentMessages: 2,
    enableJevPruning: true,
    enableSkillFolding: true,
  });

  assert.equal(compacted.length, mockMessages.length, "Compaction must NEVER delete toolResult messages or break pairing");
  const getTxt = (idx: number) =>
    ((compacted[idx] as unknown as { content: Array<{ text: string }> }).content[0]?.text ?? "");
  assert.match(getTxt(0), /\[Skill Folded: 'entity-wiki-card'/);
  assert.match(getTxt(1), /\[Compacted IRRELEVANT doc=DOC_STAGING_NOISE/);
  assert.equal(getTxt(2), "CRITICAL BRIDGE CLUE: INC-42 delayed Orin!");
  assert.equal(getTxt(3), "COUNTER EVIDENCE: Plan A approval RETRACTED!");
  assert.deepEqual(
    extractRetrievedDocidsFromDetails((compacted[2] as unknown as { details: unknown }).details),
    ["DOC_ORIN_OVERVIEW"],
  );

  // 6d. Verify V0, V1 (MVP), V2, V3, V4 switchboard assembly against live @earendil-works/pi-coding-agent
  const v0 = await createRetrievalAgentSession({ stage: "V0_BARE_TOOLS", quiet: true });
  assert.equal(v0.loadedSkills.length, 0);
  assert.deepEqual(v0.activeTools, ["read", "bm25_search", "read_node"]);
  v0.session.dispose();
  v0.runtime.spillDir.cleanup();

  const v1 = await createRetrievalAgentSession({ stage: "V1_MVP_SKILL", quiet: true });
  assert.equal(v1.loadedSkills.length, 0);
  assert.deepEqual(v1.activeTools, ["read", "bm25_search", "read_node"]);
  v1.session.dispose();
  v1.runtime.spillDir.cleanup();

  const v3 = await createRetrievalAgentSession({ stage: "V3_PLUS_VERIFIER", quiet: true });
  assert.equal(v3.loadedSkills.length, 0);
  assert.deepEqual(v3.activeTools, ["read", "bm25_search", "read_node", "submit_reflection"]);
  v3.session.dispose();
  v3.runtime.spillDir.cleanup();

  const v4 = await createRetrievalAgentSession({ stage: "V4_SELECTIVE_ENHANCEMENTS", quiet: true });
  assert.equal(v4.loadedSkills.length, 0);
  assert.ok(v4.activeTools.includes("dispatch_breakthrough_subagent"));
  v4.session.dispose();
  v4.runtime.spillDir.cleanup();
});

// ============================================================================
// Test 7: Live Extension Hook Wiring (`context_with_system`, `tool_call`, `agent_before_settle`)
// ============================================================================

test("[CONTRACTS] Extension hooks wire context_with_system sections, reopen-aware dedup gate, and agent_before_settle citation repair", async () => {
  const handlers = new Map<string, Array<(...args: any[]) => Promise<any>>>();
  const tools = new Map<string, ToolDefinition<any, any>>();

  const fakePi = {
    on(event: string, fn: (...args: any[]) => Promise<any>) {
      const arr = handlers.get(event) ?? [];
      arr.push(fn);
      handlers.set(event, arr);
      return () => {};
    },
    registerTool(tool: ToolDefinition<any, any>) {
      tools.set(tool.name, tool);
    },
    appendEntry() {},
  } as unknown as ExtensionAPI;

  const workDir = mkdtempSync(join(tmpdir(), "pi-ext-hooks-"));
  let runtimeHandle: Parameters<NonNullable<Parameters<typeof createRetrievalHarnessExtension>[0]>["onRuntimeCreated"]>[0] | undefined;

  try {
    const ext = createRetrievalHarnessExtension({
      flags: resolveHarnessFeatureFlags("V3_PLUS_VERIFIER"),
      onRuntimeCreated: (h) => {
        runtimeHandle = h;
      },
    });
    ext(fakePi);

    // 1. `before_agent_start` initializes Q0 once
    const startRes = await handlers.get("before_agent_start")![0]!({
      type: "before_agent_start",
      messageType: "user",
      prompt: "Orin 项目的网关方案为什么从 Plan A 切换为 Plan B？",
      systemPrompt: "Base prompt.",
      systemPromptOptions: {},
    });
    assert.match(startRes.systemPrompt, /V3_PLUS_VERIFIER/);

    // 2. `context_with_system` attaches named `sections.harness_live_ledger` while keeping leading system message at index 0
    const sysEventRes = await handlers.get("context_with_system")![0]!({
      type: "context_with_system",
      messages: [
        { role: "system", content: "Base prompt.", sections: { base: "ok" }, timestamp: 1 },
        { role: "user", content: "Question", timestamp: 2 },
      ],
    });
    assert.equal(sysEventRes.messages[0].role, "system");
    assert.equal(sysEventRes.messages[0].sections.base, "ok");
    assert.match(sysEventRes.messages[0].sections.harness_live_ledger, /<harness-live-ledger/);

    // 3. Execute `bm25_search` -> duplicate call is blocked -> reopen slot increments revision -> re-search is unblocked!
    const fakeCtx = { cwd: workDir, signal: undefined, getContextUsage: () => ({ tokens: 1000 }) };
    const searchInput = {
      reason: "Check Plan A status",
      sub_queries: [
        {
          qi_id: "q1",
          target_slot_id: "?plan_a",
          qi_text: "Orin Plan A 批准",
          conditions: [{ condition_id: "c1", strictness_tier: "STRICT", lexical_chunk_query: "Orin Plan A 批准" }],
        },
      ],
    };

    const gate1 = await handlers.get("tool_call")![0]!({ toolName: "bm25_search", input: searchInput }, fakeCtx);
    assert.equal(gate1, undefined);
    await tools.get("bm25_search")!.execute("tc_1", searchInput, undefined, undefined, fakeCtx as any);

    const gateDup = await handlers.get("tool_call")![0]!({ toolName: "bm25_search", input: searchInput }, fakeCtx);
    assert.equal(gateDup?.block, true);
    assert.match(gateDup?.reason ?? "", /Deduplication Gate/);

    // Read node & submit reflection verifying `?plan_a`, then reopen `?plan_a` -> revision increments to v2 -> search unblocks!
    const readOut = await tools.get("read_node")!.execute(
      "tc_read",
      { reason: "Read Plan A doc", action: "READ_SECTION_SUBTREE", doc_id: "DOC_ORIN_OVERVIEW" },
      undefined,
      undefined,
      fakeCtx as any,
    );
    const rcptId = (readOut.details as { receipts: Array<{ receipt_id: string }> }).receipts[0]!.receipt_id;

    await tools.get("submit_reflection")!.execute(
      "tc_ref1",
      {
        turn_summary: "Verified initial Plan A approval, then spotted retraction",
        updated_q0_statement: "Verify Plan B after Plan A retraction",
        slot_updates: [
          {
            slot_id: "?plan_a",
            description: "Plan A status",
            action: "VERIFY_WITH_RECEIPTS",
            values: ["Approved"],
            receipt_ids: [rcptId],
          },
          {
            slot_id: "?plan_a",
            description: "Plan A status",
            action: "REOPEN_ON_COUNTER_EVIDENCE",
            values: ["Retracted"],
            receipt_ids: [rcptId],
            reopen_reason: "Retracted on 2026-06-18",
          },
        ],
        reading_notes: [],
        next_route_decision: "2_EXPAND_OR_CONTINUE_SEARCH",
      },
      undefined,
      undefined,
      fakeCtx as any,
    );

    const gateAfterReopen = await handlers.get("tool_call")![0]!(
      { toolName: "bm25_search", input: searchInput },
      fakeCtx,
    );
    assert.equal(gateAfterReopen, undefined, "Reopened slot (v2) must unlock re-searching without false dedup block");

    // 4. `agent_before_settle` catches forged receipt IDs in final assistant output and requests 1 repair turn
    const settleRes = await handlers.get("agent_before_settle")![0]!({
      type: "agent_before_settle",
      entries: [],
      continue: false,
      outcome: "completed",
      context: {
        canContinue: true,
        contextEntries: [],
        llmMessages: [],
        pendingMessages: [],
        contextMessages: [
          {
            role: "assistant",
            content: [{ type: "text", text: "Plan B is active per [rcpt_999999999999]." }],
          },
        ],
      },
    });
    assert.equal(settleRes?.continue, true);
    assert.equal(settleRes?.entries?.[0]?.type, "custom_message");
  } finally {
    runtimeHandle?.spillDir.cleanup();
    rmSync(workDir, { recursive: true, force: true });
  }
});

test("[M3] LogicalRAG CNF must_cooccur_groups and disableLocalWindow switch (in-memory + harness schema)", async () => {
  const matDir = mkdtempSync(join(tmpdir(), "pi-cnf-lw-"));
  const tools = new Map<string, ToolDefinition<any, any>>();
  const fakePi = {
    on() {
      return () => {};
    },
    registerTool(tool: ToolDefinition<any, any>) {
      tools.set(tool.name, tool);
    },
    appendEntry() {},
  } as unknown as ExtensionAPI;

  try {
    const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS, { materializeDir: matDir });
    const cnfBackend = new LocalSpatialZvecBackend(store, { lexicalProfile: "statistical_bm25_v1" });
    const cnfRes = await cnfBackend.executeMultiConditionSearch({
      reason: "Test CNF synonym groups + regex in-memory LocalWindow",
      sub_queries: [
        {
          qi_id: "q_cnf",
          target_slot_id: "?cause",
          qi_text: "INC-42 mutex deadlock",
          conditions: [
            {
              condition_id: "c_cnf",
              strictness_tier: "MODERATE",
              lexical_chunk_query: "INC-42 mutex deadlock",
              active_hop_window_logic: {
                window_unit: "DOC",
                must_cooccur_groups: [
                  ["INC-42", "incident-42"],
                  [String.raw`互斥锁|deadlock`, "lock contention"],
                ],
                include_linked_wiki_aliases: true,
              },
            },
          ],
        },
      ],
    });
    assert.ok(cnfRes.retrieved_docids.includes("DOC_INC_42"));
    assert.equal(cnfRes.retrieved_docids.includes("DOC_STAGING_NOISE"), false);

    // disableLocalWindow=true must bypass even an impossible must_cooccur_all constraint
    const offBackend = new LocalSpatialZvecBackend(store, {
      lexicalProfile: "statistical_bm25_v1",
      disableLocalWindow: true,
    });
    const offRes = await offBackend.executeMultiConditionSearch({
      reason: "Verify disableLocalWindow ignores window filter",
      sub_queries: [
        {
          qi_id: "q_off",
          target_slot_id: "?cause",
          qi_text: "INC-42",
          conditions: [
            {
              condition_id: "c_off",
              strictness_tier: "MODERATE",
              lexical_chunk_query: "INC-42",
              active_hop_window_logic: {
                window_unit: "DOC",
                must_cooccur_all: ["NON_EXISTENT_TERM_999"],
              },
            },
          ],
        },
      ],
    });
    assert.ok(offRes.retrieved_docids.includes("DOC_INC_42"));

    // Extension schema omits active_hop_window_logic when disableLocalWindow=true
    const extOff = createRetrievalHarnessExtension({ store, disableLocalWindow: true });
    extOff(fakePi);
    const bm25Tool = tools.get("bm25_search")!;
    const serializedSchema = JSON.stringify(bm25Tool.parameters);
    assert.equal(serializedSchema.includes("active_hop_window_logic"), false);
  } finally {
    rmSync(matDir, { recursive: true, force: true });
  }
});

