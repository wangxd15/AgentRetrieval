/**
 * W6 Deterministic Unit Tests:
 * 1. HtmlRAG Two-Step Block-Tree Pruning in `JEV_SCORE_DOC_SECTIONS` (>24 sections no tail drop)
 * 2. HtmlRAG-inspired `axtree` `level: 2` landmark sub-blocks with lossless UTF-8 `ReadReceipt`s
 * 3. Neuro-symbolic Parametric-Memory Provenance Guard (`Jay-Z` blocked on Turn 0, allowed
 *    after corpus evidence or as lowercase synonym rewrite) + `[Stop-Loss Hint]` on >=3 reads
 * 4. `agent_before_settle` empty / unfinished mid-thought draft repair
 * 5. Gate A `\boxed{False}` with negative rationale passing `tier1_exact`
 */

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import {
  createRetrievalHarnessExtension,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import { evaluateOutcomeAndFunnelGate } from "../eval/gates/a-gt-and-boolean-judge-gate.ts";
import { evaluateTrajectoryAndReceiptGate } from "../eval/gates/b-trajectory-and-receipt-gate.ts";
import type { RecordedQuerySession } from "../eval/gates/types.ts";
import { assertNoLeakageInSession, summarizeSessionMessages } from "../scripts/run-benchmark-eval.ts";
import {
  createDefaultBudgetLedger,
  resolveHarnessFeatureFlags,
  type NormalizedCorpusDoc,
  type NormalizedEvalQuery,
} from "../src/contracts/core-schemas.ts";
import { SlotGraphFsmController } from "../src/harness/state-and-compaction.ts";
import {
  ByteExactSpatialStore,
  indexDocumentToSpatialRecords,
} from "../src/storage/byte-tree-store.ts";

function createW6HarnessRig(extraOpts: Partial<RetrievalHarnessExtensionOptions> = {}) {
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

  const workDir = mkdtempSync(join(tmpdir(), "pi-w6-rig-"));
  let runtime: RetrievalHarnessRuntimeHandle | undefined;
  const ext = createRetrievalHarnessExtension({
    flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS", {
      enable_revocable_controller: true,
      enable_lightweight_verifier: true,
      enable_entity_wiki_card: true,
    }),
    enableSlotGraphFsm: true,
    enableProvenanceGuard: true,
    ...extraOpts,
    onRuntimeCreated: (h) => {
      runtime = h;
    },
  });
  ext(fakePi);
  if (!runtime) {
    rmSync(workDir, { recursive: true, force: true });
    throw new Error("Harness runtime handle not created");
  }
  const fakeCtx = { cwd: workDir, signal: undefined, getContextUsage: () => ({ tokens: 400 }) };
  return {
    handlers,
    tools,
    runtime,
    workDir,
    fakeCtx,
    cleanup() {
      runtime?.spillDir.cleanup();
      rmSync(workDir, { recursive: true, force: true });
    },
  };
}

test("W6.1 Two-Step Block-Tree Pruning surfaces matching Step 31 out of 35 sections in JEV_SCORE_DOC_SECTIONS", async () => {
  const steps: string[] = [];
  const lineage: NonNullable<NormalizedCorpusDoc["conversation_lineage"]> = [
    {
      msg_id: "t_root",
      parent_msg_id: null,
      role: "user",
      raw_utf8_text: "Goal: Navigate long ServiceNow settings workflow",
    },
  ];
  for (let i = 1; i <= 35; i += 1) {
    const body =
      i === 31
        ? "Thought: Configuring notification webhook billing threshold override rules.\nAction: click('webhook_billing_override')"
        : `Thought: Scrolling generic list view item ${i}.\nAction: noop(${i})`;
    steps.push(`## Step ${i} @ https://example.test/step/${i}\n${body}`);
    lineage.push({
      msg_id: `t_s${i}`,
      parent_msg_id: `t_root`,
      role: "tool_call",
      tool_call_id: `step_${i}`,
      tool_status: "ok",
      raw_utf8_text: body,
    });
  }

  const doc: NormalizedCorpusDoc = {
    benchmark_id: "longmemeval_s",
    doc_id: "traj_long_35",
    source_uri: "lme2://trajectory/traj_long_35",
    doc_type: "AI_CONVERSATION",
    title: "Long Trajectory 35 Steps",
    raw_utf8_text: `# Trajectory traj_long_35\n\n${steps.join("\n\n")}`,
    conversation_lineage: lineage,
  };

  const store = new ByteExactSpatialStore([doc], { corpusVersion: "snap_w6_jev_prune" });

  let scoredIds: string[] = [];
  store.setJevSectionScorer(async ({ sections }) => {
    scoredIds = sections.map((s) => s.id);
    return {
      mode: "mock",
      results: sections.map((s) => ({
        id: s.id,
        jev_score: s.id.endsWith("::qa_31") ? 0.99 : 0.1,
        action: s.id.endsWith("::qa_31") ? ("PROMOTE" as const) : ("KEEP" as const),
      })),
    };
  });

  const res = await store.readNodeAsync({
    action: "JEV_SCORE_DOC_SECTIONS",
    doc_id: "traj_long_35",
    query_context: "webhook billing threshold override",
  });

  assert.equal(res.found, true);
  assert.equal(scoredIds.length, 24);
  assert.ok(
    scoredIds.includes("traj_long_35::qa_31"),
    `Expected Two-Step Pruning to include qa_31 in top-24; got ${JSON.stringify(scoredIds)}`,
  );
  assert.ok(res.utf8_text.includes("traj_long_35::qa_31"));
});

test("W6.2 HtmlRAG axtree UI landmark sub-blocks preserve lossless UTF-8 bytes & pure termStats", () => {
  const navFiller = Array.from({ length: 12 }, (_, i) => `\t\t[${100 + i}] link 'Menu Item ${i} navigation entry', clickable`).join("\n");
  const mainFiller = Array.from({ length: 10 }, (_, i) => `\t\t[${200 + i}] row 'Billing Audit Entry #${i} - quota_threshold_9000ms verified', visible`).join("\n");
  const axStep = [
    "## Step 1 @ https://app.example.test/admin/quotas",
    "Thought: Inspect quotas tab in main content region",
    "Action: click('200')",
    "",
    "[State 0 Accessibility Tree | https://app.example.test/admin/quotas]",
    "RootWebArea 'Quota Console', focused",
    "\t[47] generic, live='polite', atomic, relevant='additions text'",
    "\t[61] navigation 'Primary Menu', visible",
    navFiller,
    "\t[180] main 'Quota Configuration Workspace', visible",
    mainFiller,
  ].join("\n");

  const doc: NormalizedCorpusDoc = {
    benchmark_id: "longmemeval_s",
    doc_id: "traj_ax_ui_1",
    source_uri: "lme2://trajectory/traj_ax_ui_1",
    doc_type: "AI_CONVERSATION",
    title: "Axtree UI Landmarks",
    raw_utf8_text: `# Trajectory traj_ax_ui_1\n\n${axStep}`,
    conversation_lineage: [
      {
        msg_id: "ax_root",
        parent_msg_id: null,
        role: "user",
        raw_utf8_text: "Goal: Check quota configuration",
      },
      {
        msg_id: "ax_s1",
        parent_msg_id: "ax_root",
        role: "tool_call",
        tool_call_id: "step_1",
        tool_status: "ok",
        raw_utf8_text: "Thought: Inspect quotas tab in main content region\nAction: click('200')",
      },
    ],
  };

  const indexed = indexDocumentToSpatialRecords(doc, { maxChunkBytes: 3_200, chunkOverlapBytes: 120 });
  const level2Nodes = indexed.orderedNodeIds
    .map((id) => indexed.nodes.get(id)!)
    .filter((n) => n.parent_node_id === "traj_ax_ui_1::qa_1");

  assert.equal(level2Nodes.length, 2);
  assert.ok(level2Nodes[0]!.title.startsWith("UI navigation"));
  assert.ok(level2Nodes[1]!.title.startsWith("UI main"));

  const qaNode = indexed.nodes.get("traj_ax_ui_1::qa_1")!;
  assert.equal(
    level2Nodes[0]!.full_subtree_byte_range[0],
    qaNode.self_intro_byte_range[1],
    "Parent Step self_intro must end cleanly where first UI landmark begins",
  );
  assert.equal(
    level2Nodes[1]!.full_subtree_byte_range[0],
    level2Nodes[0]!.full_subtree_byte_range[1],
    "UI landmark sub-blocks must partition step bytes contiguously",
  );
  assert.equal(level2Nodes[1]!.full_subtree_byte_range[1], qaNode.full_subtree_byte_range[1]);

  const store = new ByteExactSpatialStore([doc], {
    corpusVersion: "snap_w6_axtree",
    maxChunkBytes: 3_200,
    chunkOverlapBytes: 120,
  });

  const selfRead = store.readNode({
    action: "READ_SECTION_SELF",
    doc_id: "traj_ax_ui_1",
    section_id: "traj_ax_ui_1::qa_1",
  });
  assert.equal(selfRead.found, true);
  assert.equal(selfRead.receipt?.unread_child_section_ids.length, 2);
  assert.equal(store.verifyReceipt(selfRead.receipt!.receipt_id).valid, true);

  const mainRead = store.readNode({
    action: "READ_SECTION_SUBTREE",
    doc_id: "traj_ax_ui_1",
    section_id: level2Nodes[1]!.node_id,
  });
  assert.equal(mainRead.found, true);
  assert.ok(mainRead.utf8_text.includes("quota_threshold_9000ms"));
  assert.equal(store.verifyReceipt(mainRead.receipt!.receipt_id).valid, true);

  // Verify live/atomic ARIA noise is stripped ONLY from indexed_text of the intro chunk, while raw_utf8_text is lossless
  const qaIntroChunk = indexed.chunks.find((c) => c.chunk.section_id === "traj_ax_ui_1::qa_1")!;
  assert.ok(qaIntroChunk.chunk.raw_utf8_text.includes("live='polite'"));
  assert.ok(!qaIntroChunk.chunk.indexed_text.includes("live='polite'"));
  assert.ok((qaIntroChunk.termStats.get("polite") ?? 0) >= 1, "Pure-body termStats invariant preserved");
});

test("W6.3 Provenance Guard blocks Turn-0 parametric memory bridge, allows corpus evidence & lowercase synonyms, and emits Stop-Loss Hint", () => {
  const fsm = new SlotGraphFsmController();
  fsm.recordQuestion("What does the song by the performer of Irreplaceable talk about?");

  // Turn 0 ungrounded named entity from parametric memory -> BLOCKED
  const turn0Guess = fsm.checkSearchQueryProvenance(["Jay-Z song Cry talks about"]);
  assert.equal(turn0Guess.allowed, false);
  assert.ok(turn0Guess.ungroundedEntities.includes("Jay-Z"));
  assert.ok(turn0Guess.reason?.includes("[Provenance Guard]"));

  // Multi-word capitalized album guess from memory -> BLOCKED
  const albumGuess = fsm.checkSearchQueryProvenance(["Dangerously in Love tracklist"]);
  assert.equal(albumGuess.allowed, false);

  // Lowercase descriptive synonym rewrite & generic SaaS/UI noun pairs -> ALLOWED
  const lowercaseSyn = fsm.checkSearchQueryProvenance([
    "performer Irreplaceable song lyrics theme",
    "ephemeral sandbox provisioning jira playbook",
    "Wix Events ticketing configuration dashboard",
    "Wix Velo backend handler",
  ]);
  assert.equal(lowercaseSyn.allowed, true);

  // 5-char stem match against question vocabulary -> ALLOWED
  const stemFsm = new SlotGraphFsmController();
  stemFsm.recordQuestion("Where was the artist from Colombia born?");
  const stemAllowed = stemFsm.checkSearchQueryProvenance(["Colombian Artist biography"]);
  assert.equal(stemAllowed.allowed, true);

  // Once "Jay-Z" appears in retrieved preview OR ReadReceipt -> ALLOWED
  const previewGrounded = fsm.checkSearchQueryProvenance(
    ["Jay-Z song Cry talks about"],
    "Doc Beyonce | Preview: ...collaborated with Jay-Z on several tracks...",
  );
  assert.equal(previewGrounded.allowed, true);
});

test("W6.3b Retrieval harness blocks Turn-0 Jay-Z search via Hook 4 & emits Stop-Loss Hint on >=3 reads", async () => {
  const corpusDocs: NormalizedCorpusDoc[] = [1, 2, 3].map((i) => ({
    benchmark_id: "enterpriserag_bench",
    doc_id: `doc_sl_${i}`,
    source_uri: `erb://doc_sl_${i}`,
    doc_type: "MARKDOWN",
    title: `Service Policy ${i}`,
    raw_utf8_text: `# Section ${i}\n\nPolicy ${i} discusses unrelated maintenance window ${i}.`,
  }));
  const store = new ByteExactSpatialStore(corpusDocs, { corpusVersion: "snap_w6_stoploss" });

  const rig = createW6HarnessRig({ store });
  try {
    await rig.handlers.get("before_agent_start")![0](
      {
        type: "before_agent_start",
        messageType: "user",
        prompt: "What does the song by the performer of Irreplaceable talk about?",
        systemPrompt: "sys",
      },
      rig.fakeCtx,
    );

    const toolCallHook = rig.handlers.get("tool_call")![0];
    const blockedJayZ = await toolCallHook(
      {
        type: "tool_call",
        toolCallId: "tc_search_0",
        toolName: "bm25_search",
        input: {
          reason: "search",
          sub_queries: [
            {
              qi_id: "q1",
              target_slot_id: "?q0_root",
              qi_text: "Jay-Z song Cry",
              conditions: [{ condition_id: "c1", strictness_tier: "MODERATE", lexical_chunk_query: "Jay-Z song Cry" }],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(blockedJayZ?.block, true);
    assert.ok(String(blockedJayZ?.reason).includes("[Provenance Guard]"));

    const readTool = rig.tools.get("read_node")!;
    const r1 = await readTool.execute("tc1", { action: "READ_SECTION_SELF", doc_id: "doc_sl_1" }, undefined, undefined, rig.fakeCtx as any);
    const r2 = await readTool.execute("tc2", { action: "READ_SECTION_SELF", doc_id: "doc_sl_2" }, undefined, undefined, rig.fakeCtx as any);
    const r3 = await readTool.execute("tc3", { action: "READ_SECTION_SELF", doc_id: "doc_sl_3" }, undefined, undefined, rig.fakeCtx as any);

    const t1 = (r1.content[0] as { text: string }).text;
    const t2 = (r2.content[0] as { text: string }).text;
    const t3 = (r3.content[0] as { text: string }).text;

    assert.ok(!t1.includes("[Stop-Loss Hint]"));
    assert.ok(!t2.includes("[Stop-Loss Hint]"));
    assert.ok(t3.includes("[Stop-Loss Hint]"));
  } finally {
    rig.cleanup();
  }
});

test("W6.4 agent_before_settle repairs empty and unfinished procedural mid-thought drafts", async () => {
  const rig = createW6HarnessRig();
  try {
    await rig.handlers.get("before_agent_start")![0](
      {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Which SLA applies?",
        systemPrompt: "sys",
      },
      rig.fakeCtx,
    );

    const settleHook = rig.handlers.get("agent_before_settle")![0];

    const emptyRes = await settleHook(
      {
        type: "agent_before_settle",
        entries: [],
        continue: false,
        outcome: "completed",
        context: {
          canContinue: false,
          contextEntries: [],
          llmMessages: [],
          contextMessages: [{ role: "assistant", content: [{ type: "text", text: "" }] }],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(emptyRes?.continue, true);
    assert.equal(emptyRes?.entries?.[0]?.customType, "verifier-empty-or-unfinished-draft");

    const stubRes = await settleHook(
      {
        type: "agent_before_settle",
        entries: [],
        continue: false,
        outcome: "completed",
        context: {
          canContinue: false,
          contextEntries: [],
          llmMessages: [],
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "Verified three exceptions. Let me re-verify the fourth clause before concluding." }],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(stubRes?.continue, true);
    assert.equal(stubRes?.entries?.[0]?.customType, "verifier-empty-or-unfinished-draft");
  } finally {
    rig.cleanup();
  }
});

test("W6.5 Gate A scores \\boxed{False} with negative rationale as tier1_exact PASS", async () => {
  const query: NormalizedEvalQuery = {
    benchmark_id: "longmemeval_s",
    split: "dev",
    query_id: "f1d8a168",
    question: "Were all five forms submitted successfully?",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["False"],
    gold_nuggets: ["norm_phrase_set_match_ordered|['lowercase', 'strip_punct']"],
    gold_evidence: [],
  };

  const session: RecordedQuerySession = {
    schema_version: "1.5.0",
    benchmark_id: "longmemeval_s",
    corpus_version: "snap_w6_gate",
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "statistical_bm25_v1",
    snapshot_dir: "/tmp/nonexistent",
    query_id: "f1d8a168",
    eval_track: "HYBRID",
    question: query.question,
    final_answer_text:
      "\\boxed{False}\n\nExplanation: Only one form was submitted; there is no corpus evidence that the other four forms were ever submitted.",
    wall_clock_ms: 50,
    aborted_or_timed_out: false,
    turn_count: 1,
    budget_ledger: createDefaultBudgetLedger("V4_SELECTIVE_ENHANCEMENTS"),
    telemetry: {
      duplicateQueryBlocks: 0,
      budgetBlocks: 0,
      controllerBlocks: 0,
      sandboxReadJailBlocks: 0,
      scopeBlocks: 0,
      schemaOrPairingErrors: 0,
      settleRepairCount: 0,
      compactionEvents: 0,
      toolExecutionErrors: [],
      searchTraces: [],
      readTraces: [],
      m3SearchTraces: [],
      llmTokenTurns: [{ turn_index: 0, input: 100, output: 30, cache_read: 0, cache_write: 0, total_tokens: 130 }],
    },
    issued_receipts: [],
    messages_summary: [],
  };

  const gateA = await evaluateOutcomeAndFunnelGate({
    session,
    query,
    judgeMode: "offline",
  });
  assert.equal(gateA.outcome.passed, true);
  assert.equal(gateA.judge_tier, "tier1_exact");
  assert.equal(gateA.funnel_bucket, "NONE");
});

test("W6.6 Gate B passes TEMPORAL_UPDATE queries when all required temporal docs are read without slot reopen", () => {
  const query: NormalizedEvalQuery = {
    benchmark_id: "longmemeval_v1",
    split: "dev",
    query_id: "temporal_direct_read_case",
    question: "How much did my rent change from the old apartment to the new one?",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["$300 increase"],
    gold_nuggets: ["300"],
    gold_evidence: [
      {
        doc_id: "sess_old_rent",
        evidence_role: "TEMPORAL_UPDATE",
        required_for_full_recall: true,
      },
      {
        doc_id: "sess_new_rent",
        evidence_role: "TEMPORAL_UPDATE",
        required_for_full_recall: true,
      },
    ],
  };

  const makeTemporalSession = (readDocIds: string[], reopenedSlotCount: number): RecordedQuerySession => ({
    schema_version: "1.5.0",
    benchmark_id: "longmemeval_v1",
    corpus_version: "snap_w6_gate_b",
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "statistical_bm25_v1",
    snapshot_dir: "/tmp/nonexistent",
    query_id: query.query_id,
    eval_track: "HYBRID",
    question: query.question,
    final_answer_text: "Rent increased by $300.",
    wall_clock_ms: 40,
    aborted_or_timed_out: false,
    turn_count: 2,
    budget_ledger: createDefaultBudgetLedger("V4_SELECTIVE_ENHANCEMENTS"),
    telemetry: {
      duplicateQueryBlocks: 0,
      budgetBlocks: 0,
      controllerBlocks: 0,
      sandboxReadJailBlocks: 0,
      scopeBlocks: 0,
      schemaOrPairingErrors: 0,
      settleRepairCount: 0,
      compactionEvents: 0,
      reopenedSlotCount,
      toolExecutionErrors: [],
      searchTraces: [],
      readTraces: readDocIds.map((doc_id) => ({
        turn_index: 1,
        doc_id,
        section_id: "sec_0",
        start_byte: 0,
        end_byte: 64,
        receipt_id: `rcpt_${doc_id}`,
        found: true,
        cached_hit: false,
      })),
      m3SearchTraces: [],
      llmTokenTurns: [{ turn_index: 0, input: 100, output: 30, cache_read: 0, cache_write: 0, total_tokens: 130 }],
    },
    issued_receipts: [],
    messages_summary: [],
  });

  // (a) All required TEMPORAL_UPDATE docs directly read on Turn 1 without slot reopen -> PASS
  const gateBAllRead = evaluateTrajectoryAndReceiptGate(
    makeTemporalSession(["sess_old_rent", "sess_new_rent"], 0),
    { query },
  );
  assert.equal(gateBAllRead.passed, true);
  assert.equal(gateBAllRead.expected_reopen_triggered, true);
  assert.deepEqual(gateBAllRead.violation_reasons, []);

  // (b) Only 1 of 2 required TEMPORAL_UPDATE docs read and reopenedSlotCount=0 -> FAIL
  const gateBMissingDoc = evaluateTrajectoryAndReceiptGate(
    makeTemporalSession(["sess_old_rent"], 0),
    { query },
  );
  assert.equal(gateBMissingDoc.passed, false);
  assert.equal(gateBMissingDoc.expected_reopen_triggered, false);
  assert.ok(
    gateBMissingDoc.violation_reasons.includes("EXPECTED_TEMPORAL_REOPEN_NOT_TRIGGERED"),
  );

  // (c) Partial read with reopenedSlotCount > 0 still satisfies TEMPORAL_UPDATE reopen check -> PASS
  const gateBReopened = evaluateTrajectoryAndReceiptGate(
    makeTemporalSession(["sess_old_rent"], 1),
    { query },
  );
  assert.equal(gateBReopened.passed, true);
  assert.equal(gateBReopened.expected_reopen_triggered, true);
});

test("W6.7 assertNoLeakageInSession allows corpus API-doc placeholders while blocking secret probes, key-file paths, and error header dumps", () => {
  const baseSession: RecordedQuerySession = {
    schema_version: "1.5.0",
    benchmark_id: "enterpriserag_bench",
    corpus_version: "snap_w6_secret_guard",
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "statistical_bm25_v1",
    snapshot_dir: "/tmp/nonexistent",
    query_id: "qst_0150",
    eval_track: "COVERAGE_NUGGETS",
    question: "What are the required permission scopes for an API key?",
    final_answer_text:
      'Use `curl -H "Authorization: Bearer $REDWOOD_API_KEY"` with `hint=apiKey` and `x-api-key: process.env.RW_KEY` (example: Authorization: Bearer REDACTED-TRIAL-KEY-abc123).',
    wall_clock_ms: 40,
    aborted_or_timed_out: false,
    turn_count: 2,
    budget_ledger: createDefaultBudgetLedger("V4_SELECTIVE_ENHANCEMENTS"),
    telemetry: {
      duplicateQueryBlocks: 0,
      budgetBlocks: 0,
      controllerBlocks: 0,
      sandboxReadJailBlocks: 0,
      scopeBlocks: 0,
      schemaOrPairingErrors: 0,
      settleRepairCount: 0,
      compactionEvents: 0,
      toolExecutionErrors: [],
      searchTraces: [],
      readTraces: [],
      m3SearchTraces: [],
      llmTokenTurns: [],
    },
    issued_receipts: [],
    messages_summary: [
      {
        role: "toolResult",
        textPreview: 'curl -H "Authorization: Bearer $REDWOOD_API_KEY" && hint=apiKey',
      },
    ],
  };

  // Corpus API documentation placeholders must NOT fail assertNoLeakageInSession
  assert.doesNotThrow(() => assertNoLeakageInSession(baseSession));

  // Extra runtime secret probe value in final_answer_text MUST fail
  assert.throws(
    () =>
      assertNoLeakageInSession(
        {
          ...baseSession,
          final_answer_text: "Leaked probe: synthetic_live_probe_99887766",
        },
        ["synthetic_live_probe_99887766"],
      ),
    /Potential secret token pattern detected/,
  );

  // Key-file path mention in messages_summary MUST fail
  assert.throws(
    () =>
      assertNoLeakageInSession({
        ...baseSession,
        messages_summary: [{ role: "assistant", textPreview: "Check openai_api_key.txt" }],
      }),
    /Potential secret token pattern detected/,
  );

  // Error message dumping live auth header MUST fail
  assert.throws(
    () =>
      assertNoLeakageInSession({
        ...baseSession,
        error_message: "Request failed with Authorization: Bearer leaked_runtime_token_abcdef123456",
      }),
    /Potential secret token pattern detected/,
  );
});

test("W6.8 summarizeSessionMessages surfaces absorbed assistant stopReason=error (HTTP 429/5xx) while preferring tool-free final text", () => {
  const errSummary = summarizeSessionMessages([
    { role: "user", content: "What default sort field is shown?" },
    {
      role: "assistant",
      stopReason: "error",
      errorMessage: "429 rate_limit_error",
      content: [],
    },
  ]);
  assert.equal(errSummary.lastAssistantError, "429 rate_limit_error");
  assert.equal(errSummary.fallbackAssistantText, "");

  const cleanSummary = summarizeSessionMessages([
    { role: "user", content: "What default sort field is shown?" },
    {
      role: "assistant",
      stopReason: "toolUse",
      content: [
        { type: "text", text: "Searching..." },
        { type: "toolCall", id: "call_1", name: "bm25_search", arguments: {} },
      ],
    },
    {
      role: "assistant",
      stopReason: "stop",
      content: [{ type: "text", text: "Verified final answer." }],
    },
    {
      role: "assistant",
      stopReason: "toolUse",
      content: [
        { type: "text", text: "Stale intermediate tool call draft." },
        { type: "toolCall", id: "call_2", name: "read_doc_node", arguments: {} },
      ],
    },
  ]);
  assert.equal(cleanSummary.lastAssistantError, undefined);
  assert.equal(cleanSummary.fallbackAssistantText, "Verified final answer.");
});
