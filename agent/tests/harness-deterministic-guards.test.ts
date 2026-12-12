import assert from "node:assert/strict";
import test from "node:test";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import {
  createRetrievalHarnessExtension,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import {
  resolveHarnessFeatureFlags,
  type NormalizedCorpusDoc,
} from "../src/contracts/core-schemas.ts";
import { buildProportionalVerifiedReadExcerpts } from "../src/harness/clean-context-excerpts.ts";
import { GlobalBudgetController } from "../src/harness/state-and-compaction.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

function createGuardRig(
  docs: NormalizedCorpusDoc[],
  extraOpts: Partial<RetrievalHarnessExtensionOptions> = {},
) {
  const store = new ByteExactSpatialStore(docs, {
    corpusVersion: "snap_guards_unit",
  });
  const handlers = new Map<string, Array<(...args: any[]) => Promise<any>>>();
  const tools = new Map<string, ToolDefinition<any, any>>();
  let runtime!: RetrievalHarnessRuntimeHandle;

  const fakePi = {
    on(event: string, fn: (...args: any[]) => Promise<any>) {
      const list = handlers.get(event) ?? [];
      list.push(fn);
      handlers.set(event, list);
      return () => {};
    },
    registerTool(tool: ToolDefinition<any, any>) {
      tools.set(tool.name, tool);
    },
    appendEntry() {},
  } as unknown as ExtensionAPI;

  const factory = createRetrievalHarnessExtension({
    store,
    flags: resolveHarnessFeatureFlags("V5_RSI_EVOLUTION", {
      disable_local_window: true,
    }),
    enableSlotGraphFsm: false,
    inlineSearchPreviewHits: 20,
    readBatchSize: 8,
    budgetOverrides: { max_wall_clock_ms: 210_000 },
    onRuntimeCreated(rt) {
      runtime = rt;
    },
    ...extraOpts,
  });
  factory(fakePi);

  return {
    store,
    handlers,
    tools,
    get runtime() {
      return runtime;
    },
    fakeCtx: { sessionId: "guard-unit" },
    cleanup() {
      runtime?.spillDir.cleanup();
    },
  };
}

test("[V3.6.2 Guard 1] CleanContextFinalizer rejects raw JSON overwrite, 0-citation overwrite, >60% compression, and boxed prose contradiction", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "unit",
      doc_id: "doc_primary",
      source_uri: "u://doc_primary",
      doc_type: "MARKDOWN",
      title: "Air-gapped Restore Guide",
      raw_utf8_text:
        "Restore requires prerequisite operators installed first.\nStep 1: Verify cluster operators.\nStep 2: Run restore job.",
    },
  ];

  const runFinalizerWithOutput = async (cfOutput: string, draftAnswer: string) => {
    const rig = createGuardRig(docs, {
      cleanContextFinalizerFn: async () => ({ text: cfOutput }),
    });
    try {
      await rig.tools.get("bm25_search")!.execute(
        "tc_s",
        {
          reason: "search restore",
          sub_queries: [
            {
              qi_id: "q1",
              target_slot_id: "s1",
              qi_text: "restore operators",
              conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "restore operators" }],
            },
          ],
        },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      await rig.tools.get("read_node")!.execute(
        "tc_r",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_primary" },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      const settle = rig.handlers.get("agent_before_settle")![0]!;
      const res = await settle(
        {
          outcome: "completed",
          context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draftAnswer }] }] },
        },
        rig.fakeCtx,
      );
      return {
        settleRes: res,
        cleanFinalAnswerText: rig.runtime.cleanFinalAnswerText,
        rejected: rig.runtime.telemetry.cleanFinalizerRejectedGuard ?? 0,
        accepted: rig.runtime.telemetry.cleanFinalizerAccepted ?? 0,
      };
    } finally {
      rig.cleanup();
    }
  };

  const citedSynthesisDraft =
    "Restore does NOT self-bootstrap operators [doc_primary#L1-L3]. " +
    "You must verify prerequisite cluster operators are installed first and then execute the restore job step cleanly. ".repeat(5);

  // 1a. Raw JSON object overwrite must be rejected even with citations or empty citations
  const jsonCase = await runFinalizerWithOutput(
    '{"answer":{"key_point":"Restore does not self-bootstrap [doc_primary#L1-L3]."}}',
    citedSynthesisDraft,
  );
  assert.equal(jsonCase.rejected, 1);
  assert.equal(jsonCase.accepted, 0);
  assert.equal(jsonCase.cleanFinalAnswerText, undefined);

  // 1b. Cited draft overwritten with 0-citation response must be rejected
  const zeroCiteCase = await runFinalizerWithOutput(
    "Restore does not self-bootstrap prerequisite operators before restoring the target cluster cleanly.",
    citedSynthesisDraft,
  );
  assert.equal(zeroCiteCase.rejected, 1);
  assert.equal(zeroCiteCase.accepted, 0);
  assert.equal(zeroCiteCase.cleanFinalAnswerText, undefined);

  // 1c. Destructive >60% non-boxed synthesis compression must be rejected
  const compressedCase = await runFinalizerWithOutput(
    "Verify operators first [doc_primary#L1-L3].",
    citedSynthesisDraft,
  );
  assert.equal(compressedCase.rejected, 1);
  assert.equal(compressedCase.accepted, 0);
  assert.equal(compressedCase.cleanFinalAnswerText, undefined);

  // 1d. Post-finalizer boxed contradiction ("The corpus never states...") must be rejected; AND draft contradiction is caught directly
  const boxedDraft = "\\boxed{The Shire}\n\nVerified from notes [doc_primary#L1-L3].";
  const postCfContradiction = await runFinalizerWithOutput(
    "\\boxed{The Shire}\n\nThe corpus never states that this is preferred [doc_primary#L1-L3].",
    boxedDraft,
  );
  assert.equal(postCfContradiction.rejected, 1);
  assert.equal(postCfContradiction.accepted, 0);

  const directDraftContradiction = await runFinalizerWithOutput(
    boxedDraft,
    "\\boxed{The Shire}\n\nThe corpus never states that this is her favorite [doc_primary#L1-L3].",
  );
  assert.equal(directDraftContradiction.settleRes?.continue, true);
  assert.equal(directDraftContradiction.settleRes?.entries?.[0]?.customType, "verifier-box-prose-contradiction");
});

test("[V3.6.2 Guard 2] Two Layer-1 receipt repairs do NOT starve PreDeliveryEvaluator or CleanContextFinalizer", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "unit",
      doc_id: "doc_alpha",
      source_uri: "u://doc_alpha",
      doc_type: "MARKDOWN",
      title: "Alpha Spec",
      raw_utf8_text: "Alpha retention policy is 30 days.",
    },
    {
      benchmark_id: "unit",
      doc_id: "doc_beta",
      source_uri: "u://doc_beta",
      doc_type: "MARKDOWN",
      title: "Beta Retention Addendum",
      raw_utf8_text: "Alpha retention secondary note.",
    },
  ];
  let pdeCalls = 0;
  let cfCalls = 0;
  const rig = createGuardRig(docs, {
    preDeliveryEvaluatorFn: async () => {
      pdeCalls += 1;
      return { verdict: "PASS" };
    },
    cleanContextFinalizerFn: async () => {
      cfCalls += 1;
      return { text: "Alpha retention policy is 30 days [doc_alpha#L1-L1]." };
    },
  });

  try {
    await rig.tools.get("bm25_search")!.execute(
      "tc_s",
      {
        reason: "retention",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "Alpha retention",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Alpha retention" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    await rig.tools.get("read_node")!.execute(
      "tc_r",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_alpha" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const settle = rig.handlers.get("agent_before_settle")![0]!;

    // Trigger 2 consecutive Layer-1 unread-citation repairs
    const rep1 = await settle(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Alpha is 30 days [doc_unread_1#L1-L1]." }] }] },
      },
      rig.fakeCtx,
    );
    assert.equal(rep1?.entries?.[0]?.customType, "verifier-receipt-repair");

    const rep2 = await settle(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Alpha is 30 days [doc_unread_2#L1-L1]." }] }] },
      },
      rig.fakeCtx,
    );
    assert.equal(rep2?.entries?.[0]?.customType, "verifier-receipt-repair");

    // 3rd attempt with valid citation MUST still run both PDE and CF!
    const finalRes = await settle(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Alpha retention policy is 30 days [doc_alpha#L1-L1]." }] }] },
      },
      rig.fakeCtx,
    );
    assert.equal(finalRes, undefined);
    assert.equal(pdeCalls, 1);
    assert.equal(cfCalls, 1);
    assert.equal(rig.runtime.telemetry.cleanFinalizerAccepted, 1);
  } finally {
    rig.cleanup();
  }
});

test("[V3.6.2 Guard 3+4+5] Broad-fanout soft refusal, overflow distinguishing metadata, and [REFERENCED_BY_READ_DOC] tagging", async () => {
  const docs: NormalizedCorpusDoc[] = [];
  for (let i = 1; i <= 32; i += 1) {
    const pad = String(i).padStart(2, "0");
    if (i === 1) {
      docs.push({
        benchmark_id: "unit",
        doc_id: `doc_${pad}`,
        source_uri: `u://doc_${pad}`,
        doc_type: "MARKDOWN",
        title: `Incident Overview ${pad}`,
        raw_utf8_text:
          "Shared keyword anchoralpha appears here.\nSee also the canonical specification in Detailed Threshold Specification Reference for final limits.",
      });
    } else if (i === 28) {
      docs.push({
        benchmark_id: "unit",
        doc_id: `doc_${pad}`,
        source_uri: `u://doc_${pad}`,
        doc_type: "MARKDOWN",
        title: "Detailed Threshold Specification Reference",
        raw_utf8_text:
          "Shared keyword anchoralpha appears here with exact hard limit 429ms.",
      });
    } else {
      docs.push({
        benchmark_id: "unit",
        doc_id: `doc_${pad}`,
        source_uri: `u://doc_${pad}`,
        doc_type: "MARKDOWN",
        title: `Distractor Runbook ${pad}`,
        raw_utf8_text: `Shared keyword anchoralpha filler paragraph number ${pad}.`,
      });
    }
  }

  let capturedPdeCandidates: any[] = [];
  let pdeSawSoftRefusalToolMode = false;
  const rig = createGuardRig(docs, {
    backendOptions: { maxTotalHits: 32 },
    preDeliveryEvaluatorFn: async (input) => {
      capturedPdeCandidates = input.surfacedCandidates;
      pdeSawSoftRefusalToolMode = Boolean(input.verifierTools);
      return { verdict: "PASS" };
    },
  });

  try {
    const srchRes = await rig.tools.get("bm25_search")!.execute(
      "tc_s1",
      {
        reason: "search anchoralpha",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "anchoralpha",
            top_k_per_condition: 32,
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "anchoralpha" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const srchText = String((srchRes.content as Array<{ text?: string }>)[0]?.text ?? "");
    // Verify overflow section includes anchors & compact snippet for rank >20
    assert.match(srchText, /- #2[1-9] doc_.*anchors=anchoralpha \| Shared keyword/);

    // Read ONLY doc_01 (which references doc_28's title in body text)
    await rig.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_01" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );

    const settle = rig.handlers.get("agent_before_settle")![0]!;
    const softRefusalDraft =
      "The corpus does not confirm the hard limit threshold; sources disagree and none is marked as the final specification [doc_01#L1-L2].";

    // First settle triggers Layer 2b.5 broad-fanout / referenced-doc guard
    const guard1 = await settle(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: softRefusalDraft }] }] },
      },
      rig.fakeCtx,
    );
    assert.equal(guard1?.continue, true);
    assert.equal(guard1?.entries?.[0]?.customType, "broad-fanout-soft-refusal-guard");
    const guardMsg = String(guard1?.entries?.[0]?.content ?? "");
    assert.match(guardMsg, /REFERENCED_BY_READ_DOC/);
    assert.match(guardMsg, /doc_28/);
    assert.match(guardMsg, /must_not_contain/);

    // Second settle (if draft still soft-refuses after 1-shot guard) MUST still invoke PDE with verifierTools & referenced_by_read_doc tag
    const guard2 = await settle(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: softRefusalDraft }] }] },
      },
      rig.fakeCtx,
    );
    assert.equal(guard2, undefined);
    assert.equal(pdeSawSoftRefusalToolMode, true);
    const refCand = capturedPdeCandidates.find((c) => c.doc_id === "doc_28");
    assert.equal(refCand?.referenced_by_read_doc, true);
  } finally {
    rig.cleanup();
  }
});

test("[V3.6.3 Guard 4] GlobalBudgetController Marginal-Gain Dynamic Extension, Zero-Gain Stop-Loss, and PDE Follow-up Headroom", () => {
  // 4a. Without extensionPolicy, tight budgets remain strictly blocking (backwards compatible)
  const strict = new GlobalBudgetController({
    max_llm_output_tokens: 1_000,
    max_search_calls: 2,
    max_read_bytes: 1_000,
  });
  strict.recordLlmTokens(500, 1_000);
  assert.equal(strict.checkToolGate("read_node", { estimatedReadBytes: 256 }).allowed, false);

  // 4b. With extensionPolicy + positive marginal gain, all dimensions extend cleanly up to hard caps
  const dynamic = new GlobalBudgetController(
    {
      max_llm_input_tokens: 1_000,
      max_llm_output_tokens: 1_000,
      max_search_calls: 2,
      max_read_bytes: 1_000,
      max_wall_clock_ms: 100,
    },
    {
      enabled: true,
      hardMaxLlmInputTokens: 3_000,
      hardMaxLlmOutputTokens: 3_000,
      hardMaxSearchCalls: 6,
      hardMaxReadBytes: 4_000,
      hardMaxWallClockMs: 500_000,
      llmInputStepTokens: 1_500,
      llmOutputStepTokens: 1_500,
      searchCallsStep: 2,
      readBytesStep: 1_500,
      wallClockStepMs: 60_000,
      maxConsecutiveZeroGainSteps: 2,
    },
  );
  dynamic.setTurnIndex(1);
  dynamic.recordMarginalGain("search_new_docs", 5);
  dynamic.recordLlmTokens(1_200, 1_200);
  dynamic.recordSearchCall();
  dynamic.recordSearchCall();
  dynamic.recordReadBytes(900);

  assert.equal(dynamic.checkToolGate("bm25_search").allowed, true);
  assert.equal(dynamic.ledger.max_llm_input_tokens, 2_500);
  assert.equal(dynamic.ledger.max_llm_output_tokens, 2_500);
  assert.equal(dynamic.ledger.max_search_calls, 4);

  assert.equal(dynamic.checkToolGate("read_node", { estimatedReadBytes: 500 }).allowed, true);
  assert.equal(dynamic.ledger.max_read_bytes, 2_500);
  assert.ok(dynamic.getExtensionEvents().length >= 4);

  // 4c. Zero-Gain Stop-Loss blocks extension after 2 consecutive zero-gain steps
  dynamic.recordZeroGainStep();
  dynamic.recordZeroGainStep();
  dynamic.recordLlmTokens(2_000, 2_000); // now exceeds 2500 max
  assert.equal(dynamic.hasActiveMarginalGain(), false);
  const blocked = dynamic.checkToolGate("read_node", { estimatedReadBytes: 500 });
  assert.equal(blocked.allowed, false);
  assert.match(blocked.reason ?? "", /LLM input token budget exhausted|output token/);

  // 4d. PDE REVISE follow-up headroom resets stop-loss and grants capacity up to hard caps
  const granted = dynamic.grantPdeFollowupHeadroom();
  assert.ok(granted.length > 0);
  assert.ok(dynamic.ledger.max_llm_output_tokens >= 3_000);
});

test("[V3.6.3 Guard 5] buildProportionalVerifiedReadExcerpts Cited-First Water-Filling eliminates gold truncation", () => {
  const docs: NormalizedCorpusDoc[] = [];
  const goldLineBody = (idx: number) =>
    Array.from({ length: 140 }, (_, k) => `Gold doc ${idx} line ${k}: critical detail parameter=${idx}_${k}.`).join("\n");
  const distractorBody = (idx: number) =>
    Array.from({ length: 100 }, (_, k) => `Distractor doc ${idx} line ${k}: boilerplate text filler.`).join("\n");

  for (let i = 1; i <= 3; i += 1) {
    docs.push({
      benchmark_id: "unit",
      doc_id: `gold_${i}`,
      source_uri: `u://gold_${i}`,
      doc_type: "MARKDOWN",
      title: `Gold Spec ${i}`,
      raw_utf8_text: goldLineBody(i),
    });
  }
  for (let i = 1; i <= 25; i += 1) {
    docs.push({
      benchmark_id: "unit",
      doc_id: `dist_${i}`,
      source_uri: `u://dist_${i}`,
      doc_type: "MARKDOWN",
      title: `Distractor ${i}`,
      raw_utf8_text: distractorBody(i),
    });
  }

  const store = new ByteExactSpatialStore(docs, { corpusVersion: "waterfill_unit" });
  for (const d of docs) {
    store.readNode({ action: "READ_SECTION_SUBTREE", doc_id: d.doc_id, max_bytes: 16_384 });
  }
  const receipts = store.getIssuedReceipts();
  const truncations: string[] = [];
  const excerpts = buildProportionalVerifiedReadExcerpts({
    store,
    receipts,
    assistantText: "Cited [gold_1#L1-L5], [gold_2#L10-L15], and [gold_3#L20-L25].",
    totalBudgetChars: 64_000,
    maxPerPrimaryDocChars: 14_000,
    onTruncate: (ev) => truncations.push(ev.label),
  });

  assert.equal(excerpts.length, 28);
  for (let i = 1; i <= 3; i += 1) {
    const ex = excerpts.find((e) => e.doc_id === `gold_${i}`);
    assert.ok(ex, `missing excerpt for gold_${i}`);
    assert.ok(
      ex.excerpt.length >= 7_000,
      `gold_${i} should NOT be crushed (<7000 chars); got ${ex.excerpt.length}`,
    );
    assert.ok(
      ex.excerpt.includes("[Cited Lines]") && ex.excerpt.includes(`Gold doc ${i} line 139`),
      `gold_${i} should preserve both [Cited Lines] anchor and full body text without truncation`,
    );
    assert.equal(
      truncations.some((lbl) => lbl.includes(`gold_${i}`)),
      false,
      `gold_${i} must suffer zero truncation under Cited-First water-filling`,
    );
  }
});

test("[V3.6.4 Guard 6] preservePrefixCache keeps earlier bm25_search outputs untouched below 240KB", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "unit",
      doc_id: "doc_p1",
      source_uri: "u://doc_p1",
      doc_type: "MARKDOWN",
      title: "Prefix Cache Test Doc",
      raw_utf8_text: "Prefix cache continuity test evidence line.",
    },
  ];
  const rig = createGuardRig(docs, { preservePrefixCache: true });
  try {
    await rig.tools.get("bm25_search")!.execute(
      "tc_s1",
      {
        reason: "s1",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "prefix cache",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "prefix" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    await rig.tools.get("bm25_search")!.execute(
      "tc_s2",
      {
        reason: "s2",
        sub_queries: [
          {
            qi_id: "q2",
            target_slot_id: "s1",
            qi_text: "cache continuity",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "continuity" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );

    const srchBody = "[bm25_search | inline_batch_preview=20]\n" + "hit detail ".repeat(50);
    const messages = [
      { role: "toolResult", toolName: "bm25_search", content: [{ type: "text", text: srchBody }] },
      { role: "assistant", content: [{ type: "text", text: "turn 2" }] },
      { role: "user", content: [{ type: "text", text: "ok" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 3" }] },
      { role: "user", content: [{ type: "text", text: "ok" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 4" }] },
      { role: "user", content: [{ type: "text", text: "ok" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 5" }] },
    ];
    const ctxHook = rig.handlers.get("context")![0]!;
    const res = await ctxHook({ type: "context", messages }, rig.fakeCtx);
    assert.equal(res, undefined, "Earlier bm25_search results must NOT be mutated below 240KB when preservePrefixCache is enabled");
  } finally {
    rig.cleanup();
  }
});
