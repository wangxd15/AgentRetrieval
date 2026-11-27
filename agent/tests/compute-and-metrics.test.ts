/**
 * W7 Unit Tests:
 * - INSPECT_DOC_CARD (Pi-Serini/SIEVE compact inspection receipt & byte reservation)
 * - compute_helper (date_diff, date_offset, sort_events, safe recursive-descent eval_math & V0..V5 gating)
 * - SlotGraph {slot_id}/#slot_id & depends_on entity substitution + Distinct Top Docs Summary + Unresolved-Hop Guard
 * - LongMemEval rubric alternative expansion + Tier-3 LLM Judge fallback + EM/F1 + Gate (c) streak=5 alignment
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
} from "../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import type { ExtensionAPI, ModelRuntime, ToolDefinition } from "@earendil-works/pi-coding-agent";
import {
  buildDistinctTopDocumentsSummary,
  createRetrievalHarnessExtension,
  executeComputeHelper,
  evaluateSafeMathExpression,
  substituteSlotChainInSearchRequest,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import { createRetrievalAgentSession } from "../session-runner.ts";
import {
  createDefaultBudgetLedger,
  resolveHarnessFeatureFlags,
  type HarnessStagePreset,
  type NormalizedEvalQuery,
} from "../src/contracts/core-schemas.ts";
import {
  computeExactMatchAndTokenF1,
  evaluateOutcomeAndFunnelGate,
  expandRubricGoldAlternatives,
} from "../eval/gates/a-gt-and-boolean-judge-gate.ts";
import { evaluateToolAndLoopGate } from "../eval/gates/c-tool-and-loop-gate.ts";
import type { RecordedQuerySession } from "../eval/gates/types.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

function createW7Rig(
  stage: HarnessStagePreset = "V4_SELECTIVE_ENHANCEMENTS",
  extraOpts: Partial<RetrievalHarnessExtensionOptions> = {},
) {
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

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-w7-rig-"));
  let runtime: RetrievalHarnessRuntimeHandle | undefined;
  const ext = createRetrievalHarnessExtension({
    flags: resolveHarnessFeatureFlags(stage, {
      enable_revocable_controller: stage !== "V0_BARE_TOOLS" && stage !== "V1_MVP_SKILL",
      enable_lightweight_verifier: stage !== "V0_BARE_TOOLS" && stage !== "V1_MVP_SKILL",
      enable_entity_wiki_card:
        stage === "V4_SELECTIVE_ENHANCEMENTS" || stage === "V5_RSI_EVOLUTION",
    }),
    enableSlotGraphFsm: stage === "V4_SELECTIVE_ENHANCEMENTS" || stage === "V5_RSI_EVOLUTION",
    ...extraOpts,
    onRuntimeCreated: (h) => {
      runtime = h;
    },
  });
  ext(fakePi);
  if (!runtime) {
    fs.rmSync(workDir, { recursive: true, force: true });
    throw new Error("W7 harness runtime handle not created");
  }
  return {
    handlers,
    tools,
    runtime,
    workDir,
    fakeCtx: {
      cwd: workDir,
      hasUI: false,
      signal: undefined,
    },
    cleanup() {
      runtime?.spillDir.cleanup();
      fs.rmSync(workDir, { recursive: true, force: true });
    },
  };
}

function makeBaseEvalSession(overrides: Partial<RecordedQuerySession> = {}): RecordedQuerySession {
  return {
    schema_version: "1.5.0",
    benchmark_id: "longmemeval_v1",
    corpus_version: "snap_w7_test",
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "adaptive_hybrid",
    snapshot_dir: "/tmp/nonexistent",
    query_id: "q_w7_1",
    eval_track: "ACCURACY_EXACT",
    question: "How much did the repair cost?",
    final_answer_text: "roughly 120 bucks",
    issued_receipts: [],
    messages_summary: [],
    wall_clock_ms: 120,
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
      searchTraces: [
        {
          turn_index: 0,
          reason: "lookup",
          sub_queries: [{ qi_id: "q1", target_slot_id: "?q0", qi_text: "repair cost" }],
          hit_doc_ids: ["doc_a"],
          hit_chunk_ids: ["doc_a::r::c_0"],
          retrieved_count: 1,
          jev_reranked: false,
          total_candidates: 1,
          layer2_hits: 0,
          timing_ms: 4,
        },
      ],
      readTraces: [
        {
          turn_index: 1,
          doc_id: "doc_a",
          action: "READ_CHUNK",
          receipt_id: "rcpt_1",
          bytes_read: 256,
          found: true,
        },
      ],
      m3SearchTraces: [],
      llmTokenTurns: [{ turn_index: 0, input: 100, output: 20, cache_read: 0, cache_write: 0, total_tokens: 120 }],
    },
    ...overrides,
  };
}

test("[W7.1] INSPECT_DOC_CARD emits DOC_INSPECT_CARD ReadReceipt bounded <= 550/1024 bytes", async () => {
  const longText = "Alpha hardware log ".repeat(80);
  const store = new ByteExactSpatialStore([
    {
      doc_id: "doc_card_1",
      doc_type: "MARKDOWN",
      title: "Reactor Coolant Spec Card",
      source_uri: "confluence://doc_card_1",
      raw_utf8_text: `# Summary\n${longText}\n\n# Safety\nBackup valve B-12 active.`,
      native_metadata: { source: "confluence", team: "core" },
    },
  ]);
  const direct = store.readNode({ action: "INSPECT_DOC_CARD", doc_id: "doc_card_1" });
  assert.equal(direct.found, true);
  assert.equal(direct.receipt.read_scope, "DOC_INSPECT_CARD");
  assert.ok(direct.bytes_read > 0 && direct.bytes_read <= 550);
  assert.ok(Buffer.byteLength(direct.utf8_text, "utf-8") <= 550);
  assert.match(direct.utf8_text, /doc=doc_card_1/);

  const hardCap = store.readNode({
    action: "INSPECT_DOC_CARD",
    doc_id: "doc_card_1",
    max_bytes: 4096,
  });
  assert.ok(hardCap.bytes_read <= 1024);

  const rig = createW7Rig("V4_SELECTIVE_ENHANCEMENTS", { store });
  try {
    const readTool = rig.tools.get("read_node")!;
    const toolRes = await readTool.execute(
      "tc_inspect",
      { action: "INSPECT_DOC_CARD", doc_id: "doc_card_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    assert.equal(toolRes.details.receipts[0].read_scope, "DOC_INSPECT_CARD");
    assert.ok(toolRes.details.bytes_read <= 550);
    assert.ok(rig.runtime.budget.ledger.used_read_bytes <= 550);
  } finally {
    rig.cleanup();
  }
});

test("[W7.2] compute_helper operations & strict stage gating (V0/V1/V3 exclude; V4/V5/flagship include)", async () => {
  // Pure math parser + date arithmetic + sort_events
  const diffRes = executeComputeHelper({
    operation: "date_diff",
    start_date: "2024-02-01",
    end_date: "2024-03-01",
    unit: "days",
  });
  assert.equal(diffRes.ok, true);
  assert.equal(diffRes.details.days, 29);

  const offsetRes1 = executeComputeHelper({
    operation: "date_offset",
    base_date: "2023-01-31",
    delta: 1,
    unit: "months",
  });
  assert.equal(offsetRes1.details.result_date, "2023-02-28");

  const offsetRes2 = executeComputeHelper({
    operation: "date_offset",
    base_date: "2024-01-31",
    delta: 1,
    unit: "months",
  });
  assert.equal(offsetRes2.details.result_date, "2024-02-29");

  const sortRes = executeComputeHelper({
    operation: "sort_events",
    events: [
      { label: "Deploy B", date: "March 10, 2024" },
      { label: "Deploy A", date: "2024-03-01" },
    ],
  });
  assert.equal(sortRes.ok, true);
  const sorted = sortRes.details.sorted_events as Array<{ label: string }>;
  assert.deepEqual(
    sorted.map((s) => s.label),
    ["Deploy A", "Deploy B"],
  );

  assert.deepEqual(evaluateSafeMathExpression("2 + 3 * 4 ^ 2"), { ok: true, value: 50 });
  assert.deepEqual(evaluateSafeMathExpression("sqrt(144) + min(8, 3)"), { ok: true, value: 15 });
  assert.equal(evaluateSafeMathExpression("10 / (5 - 5)").ok, false);
  assert.equal(evaluateSafeMathExpression("process.exit(1)").ok, false);

  for (const st of ["V0_BARE_TOOLS", "V1_MVP_SKILL", "V3_PLUS_VERIFIER"] as const) {
    const sess = await createRetrievalAgentSession({ stage: st, quiet: true });
    try {
      assert.equal(
        sess.activeTools.includes("compute_helper"),
        false,
        `${st} must NOT include compute_helper`,
      );
    } finally {
      sess.session.dispose();
      sess.runtime.spillDir.cleanup();
    }
  }
  for (const opts of [
    { stage: "V4_SELECTIVE_ENHANCEMENTS" as const },
    { stage: "V5_RSI_EVOLUTION" as const },
    { useFlagshipW5: true },
  ]) {
    const sess = await createRetrievalAgentSession({ ...opts, quiet: true });
    try {
      assert.equal(sess.activeTools.includes("compute_helper"), true);
    } finally {
      sess.session.dispose();
      sess.runtime.spillDir.cleanup();
    }
  }
});

test("[W7.3] SlotGraph {slot_id}/#slot_id & depends_on substitution, Distinct Docs summary & Unresolved-Hop Guard", async () => {
  const store = new ByteExactSpatialStore([
    {
      doc_id: "doc_helios_1",
      doc_type: "MARKDOWN",
      title: "HeliosX Subsystem Overview",
      source_uri: "confluence://doc_helios_1",
      raw_utf8_text: "Primary cooling subsystem HeliosX connects reactor bays A and B.",
      native_metadata: { source: "confluence" },
    },
  ]);
  const rig = createW7Rig("V4_SELECTIVE_ENHANCEMENTS", { store });
  try {
    const readTool = rig.tools.get("read_node")!;
    await readTool.execute(
      "tc_ground_hop1",
      { reason: "ground hop 1", action: "READ_CHUNK", doc_id: "doc_helios_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const upd = await rig.runtime.slotGraph.applyUpdate({
      slots: [
        {
          slot_id: "hop_1",
          question_template: "Identify subsystem",
          depends_on: [],
          resolved_entity: "HeliosX",
          status: "resolved",
        },
        {
          slot_id: "hop_2",
          question_template: "Find owner of {hop_1}",
          depends_on: ["hop_1"],
          status: "active",
        },
      ],
    });
    assert.equal(upd.accepted, true, upd.errors.join("; "));

    const sub = substituteSlotChainInSearchRequest(
      {
        reason: "hop 2 probe",
        sub_queries: [
          {
            qi_id: "q_2",
            target_slot_id: "hop_2",
            qi_text: "maintainer of {hop_1}",
            conditions: [
              {
                condition_id: "c_2",
                strictness_tier: "MODERATE",
                lexical_chunk_query: "maintainer owner",
                ripgrep_pattern: "#hop_1",
              },
            ],
          },
        ],
      },
      rig.runtime.slotGraph.getSlots(),
    );
    assert.equal(sub.request.sub_queries[0]!.qi_text, "maintainer of HeliosX");
    assert.match(sub.request.sub_queries[0]!.conditions[0]!.lexical_chunk_query, /HeliosX/);
    assert.equal(sub.request.sub_queries[0]!.conditions[0]!.ripgrep_pattern, "HeliosX");

    const distinctSummary = buildDistinctTopDocumentsSummary([
      { doc_id: "d1", doc_title: "Doc One", section_id: "s1", chunk_id: "c1", rrf_score: 0.9, lexical_score: 4.2 },
      { doc_id: "d1", doc_title: "Doc One", section_id: "s2", chunk_id: "c2", rrf_score: 0.7, lexical_score: 3.1 },
      { doc_id: "d2", doc_title: "Doc Two", section_id: "s1", chunk_id: "c1", rrf_score: 0.8, lexical_score: 3.8 },
    ]);
    assert.match(distinctSummary, /unique_docs=2/);
    assert.match(distinctSummary, /matched_chunks=2/);

    // Unresolved dependent hop blocks non-abstaining settlement, allows explicit abstention
    const settleHook = rig.handlers.get("agent_before_settle")![0]!;
    const makeSettleEvent = (text: string) => ({
      outcome: "completed",
      context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text }] }] },
    });
    const blockedRes = await settleHook(makeSettleEvent("The owner is Bob."), rig.fakeCtx);
    assert.ok(blockedRes?.continue === true);

    const abstainedRes = await settleHook(
      makeSettleEvent("Cannot determine the owner due to insufficient evidence for hop_2."),
      rig.fakeCtx,
    );
    assert.equal(abstainedRes, undefined);
  } finally {
    rig.cleanup();
  }
});

test("[W7.4] LongMemEval alternatives + Tier-3 LLM judge, EM/F1 & Gate (c) streak=5 alignment", async () => {
  const alts = expandRubricGoldAlternatives("New York City (NYC)");
  assert.ok(alts.includes("New York City"));
  assert.ok(alts.includes("NYC"));
  assert.ok(expandRubricGoldAlternatives("$50").includes("50 dollars"));
  assert.ok(expandRubricGoldAlternatives("2023-03-05").includes("March 5, 2023"));

  const emF1Boxed = computeExactMatchAndTokenF1(
    ["the Ada Lovelace"],
    "Verified source says \\boxed{Ada Lovelace [doc1#c1 | bytes=0..25]}",
  );
  assert.equal(emF1Boxed.em, 1);
  assert.equal(emF1Boxed.f1, 1);

  const partialEmF1 = computeExactMatchAndTokenF1(["Ada Lovelace"], "Ada Byron Lovelace");
  assert.equal(partialEmF1.em, 0);
  assert.ok(partialEmF1.f1 > 0.75 && partialEmF1.f1 < 0.85);

  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), "pi-w7-eval-cache-"));
  try {
    let judgeCalled = 0;
    let sawLongMemKey = false;
    const mockRuntime = {
      async classify(_model: ClassifierModel<ClassifierApi>, ctx: ClassifierContext) {
        judgeCalled += 1;
        sawLongMemKey = Boolean(ctx.questions.longmemeval_equivalence);
        return {
          stopReason: "stop" as const,
          answers: {
            longmemeval_equivalence: { type: "bool" as const, probability: 0.92 },
          },
        };
      },
    } as unknown as ModelRuntime;
    const mockModel = { id: "jev-mock-w7" } as ClassifierModel<ClassifierApi>;
    const lmeQuery: NormalizedEvalQuery = {
      benchmark_id: "longmemeval_v1",
      split: "dev",
      query_id: "q_lme_tier3",
      question: "How much did the repair cost?",
      eval_track: "ACCURACY_EXACT",
      is_unanswerable: false,
      gold_answers: ["$120"],
      gold_nuggets: ["norm_phrase_set_match|lower=true|strip_punct=true"],
      gold_evidence: [{ doc_id: "doc_a", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
    };
    const lmeSession = makeBaseEvalSession({ final_answer_text: "one hundred twenty dollars" });
    const out = await evaluateOutcomeAndFunnelGate({
      session: lmeSession,
      query: lmeQuery,
      judgeMode: "jev-1.14.0",
      runtime: mockRuntime,
      jevModel: mockModel,
      cacheDir: tmpCache,
    });
    assert.equal(judgeCalled, 1);
    assert.equal(sawLongMemKey, true);
    assert.equal(out.judge_tier, "tier3_llm_judge");
    assert.equal(out.outcome.passed, true);
  } finally {
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }

  // Gate (c) aligns maxNoProgressStreak <= 5 with SlotGraph STALL_HARD_BLOCK_THRESHOLD = 5
  const makeStreakSession = (streak: number): RecordedQuerySession =>
    makeBaseEvalSession({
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
        searchTraces: Array.from({ length: streak + 1 }, (_, i) => ({
          turn_index: i * 2,
          reason: `probe_${i}`,
          sub_queries: [{ qi_id: `q_${i}`, target_slot_id: "?s", qi_text: `probe ${i}` }],
          hit_doc_ids: i === 0 ? ["doc_a"] : ["doc_a"],
          hit_chunk_ids: ["doc_a::r::c_0"],
          retrieved_count: 1,
          jev_reranked: false,
          total_candidates: 1,
          layer2_hits: 0,
          timing_ms: 2,
        })),
        readTraces: [],
        m3SearchTraces: [],
        llmTokenTurns: [],
      },
    });
  const gateAt5 = evaluateToolAndLoopGate(makeStreakSession(5));
  assert.equal(gateAt5.max_no_progress_streak, 5);
  assert.equal(gateAt5.passed, true);

  const gateAt6 = evaluateToolAndLoopGate(makeStreakSession(6));
  assert.equal(gateAt6.max_no_progress_streak, 6);
  assert.equal(gateAt6.passed, false);
});
