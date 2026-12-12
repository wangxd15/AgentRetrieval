import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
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
import {
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
  sanitizeBoxedLatex,
} from "../src/harness/auxiliary-verifiers.ts";
import { buildProportionalVerifiedReadExcerpts } from "../src/harness/clean-context-excerpts.ts";
import {
  buildEffectiveHarnessConfig,
  resolveRuntimeEnv,
} from "../src/harness/effective-config.ts";
import { LightweightPlanMonitor } from "../src/harness/plan-state-monitor.ts";
import { buildPromptFingerprintBundle } from "../src/harness/prompt-fingerprint.ts";
import {
  compactContextMessages,
  RevocableBeliefLedger,
} from "../src/harness/state-and-compaction.ts";
import { parseOpenAiChatResponseTextAndUsage } from "../src/shared/openai-wire.ts";
import {
  buildDerivedCalendarAnnotation,
  extractAnchorDateUtc,
  resolveRelativeDateExpressions,
} from "../src/shared/relative-date-resolver.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

function createTestRig(
  docs: NormalizedCorpusDoc[],
  extraOpts: Partial<RetrievalHarnessExtensionOptions> = {},
) {
  const store = new ByteExactSpatialStore(docs, {
    corpusVersion: "snap_v31_plan_monitor",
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
    flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS", {
      disable_local_window: true,
    }),
    enableSlotGraphFsm: false,
    inlineSearchPreviewHits: 20,
    readBatchSize: 8,
    enablePreDeliveryEvaluator: true,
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
    fakeCtx: { sessionId: "v31-plan-unit" },
    cleanup() {
      runtime?.spillDir.cleanup();
    },
  };
}

test("[V3.1-PlanMonitor] silent on success; triggers ONLY on fail, zero-gain follow-up, read failure, or single-search stall", () => {
  const monitor = new LightweightPlanMonitor();

  monitor.applyModelPlanUpdate(
    [
      { id: "step_1", goal: "Find Caroline's camping session", status: "in_progress" },
      { id: "step_2", goal: "Confirm speaker identity & activities", status: "pending" },
    ],
    1,
  );
  monitor.recordSearchOutcome({
    turnIndex: 1,
    hitCount: 5,
    newDocCount: 5,
    totalSearchCalls: 1,
  });
  monitor.recordReadOutcome({
    turnIndex: 1,
    docId: "conv_1",
    found: true,
    isWiki: false,
    readCountSinceLastSearch: 1,
  });

  // Smooth progression must produce ZERO reminder friction
  assert.equal(
    monitor.buildFailureReplanReminderIfNeeded({
      remainingWallMs: 120_000,
      searchCalls: 1,
      readsSinceLastSearch: 1,
    }),
    undefined,
  );

  // Explicit canceled branch alone does not spam when lastSearch/lastRead succeeded and step_1 succeeded
  monitor.applyModelPlanUpdate(
    [
      {
        id: "step_1",
        goal: "Find Caroline's camping session",
        status: "success",
        evidence_cite: "[conv_1#L1-L5]",
      },
      {
        id: "step_2",
        goal: "Check distractor doc",
        status: "canceled",
        failure_reason: "belongs to Melanie",
      },
    ],
    2,
  );
  assert.equal(
    monitor.buildFailureReplanReminderIfNeeded({
      remainingWallMs: 120_000,
      searchCalls: 1,
      readsSinceLastSearch: 2,
    }),
    undefined,
  );
  assert.match(monitor.renderCompactStatusBlock(), /\[x\] step_1: .*\[conv_1#L1-L5\]/);
  assert.match(monitor.renderCompactStatusBlock(), /\[~\] step_2: .*belongs to Melanie/);

  // Trigger 1: Explicit fail step
  monitor.applyModelPlanUpdate(
    [{ id: "step_3", goal: "Verify second hop creator", status: "fail", failure_reason: "doc lacked creator" }],
    3,
  );
  const failMsg = monitor.buildFailureReplanReminderIfNeeded({
    remainingWallMs: 100_000,
    searchCalls: 2,
    readsSinceLastSearch: 1,
  });
  assert.ok(failMsg && failMsg.includes("step 'step_3'") && failMsg.includes("doc lacked creator"));

  // Trigger 2: 0-new-doc follow-up search failure emits AT MOST 1 reminder & does NOT re-fire on subsequent reads
  const monitor2 = new LightweightPlanMonitor();
  monitor2.bootstrapFromSubQueriesIfEmpty([{ qi_id: "q1", qi_text: "test anchor" }], 1);
  monitor2.recordSearchOutcome({ turnIndex: 1, hitCount: 3, newDocCount: 3, totalSearchCalls: 1 });
  monitor2.recordSearchOutcome({ turnIndex: 2, hitCount: 3, newDocCount: 0, totalSearchCalls: 2 });
  const zeroGainMsg = monitor2.buildFailureReplanReminderIfNeeded({
    remainingWallMs: 90_000,
    searchCalls: 2,
    readsSinceLastSearch: 0,
  });
  assert.ok(zeroGainMsg && zeroGainMsg.includes("0 new documents"));
  monitor2.recordReadOutcome({
    turnIndex: 3,
    docId: "doc_after_zero_gain",
    found: true,
    isWiki: false,
    readCountSinceLastSearch: 1,
  });
  assert.equal(
    monitor2.buildFailureReplanReminderIfNeeded({
      remainingWallMs: 90_000,
      searchCalls: 2,
      readsSinceLastSearch: 1,
    }),
    undefined,
  );

  // Trigger 3: Single-turn parallel batch read of 6 docs does NOT trigger stall; 2 distinct read turns DO trigger ONCE
  const monitor3 = new LightweightPlanMonitor();
  monitor3.recordSearchOutcome({ turnIndex: 1, hitCount: 10, newDocCount: 10, totalSearchCalls: 1 });
  for (let i = 1; i <= 6; i += 1) {
    monitor3.recordReadOutcome({
      turnIndex: 2,
      docId: `doc_${i}`,
      found: true,
      isWiki: false,
      readCountSinceLastSearch: i,
    });
    assert.equal(
      monitor3.buildFailureReplanReminderIfNeeded({
        remainingWallMs: 90_000,
        searchCalls: 1,
        readsSinceLastSearch: i,
      }),
      undefined,
    );
  }
  // A second distinct read turn (turnIndex=3) triggers read stall ONCE
  monitor3.recordReadOutcome({
    turnIndex: 3,
    docId: "doc_7",
    found: true,
    isWiki: false,
    readCountSinceLastSearch: 7,
  });
  const stallMsg = monitor3.buildFailureReplanReminderIfNeeded({
    remainingWallMs: 90_000,
    searchCalls: 1,
    readsSinceLastSearch: 7,
  });
  assert.ok(stallMsg && stallMsg.includes("7 reads across 2 turns after 1 search"));
  // Stall reminder fires once per batch, not repeatedly on 8th read
  monitor3.recordReadOutcome({
    turnIndex: 4,
    docId: "doc_8",
    found: true,
    isWiki: false,
    readCountSinceLastSearch: 8,
  });
  assert.equal(
    monitor3.buildFailureReplanReminderIfNeeded({
      remainingWallMs: 90_000,
      searchCalls: 1,
      readsSinceLastSearch: 8,
    }),
    undefined,
  );
  assert.equal(monitor3.getTelemetrySnapshot().planReplanRemindersIssued, 1);
});

test("[V3.1-Config] verifierThinkingLevel defaults to 'medium' even when AR_THINKING_LEVEL=low", () => {
  const resolvedLow = resolveRuntimeEnv(
    {
      AR_AGENT_MODEL: "gpt-6.1-sol",
      AR_THINKING_LEVEL: "low",
    },
    "/repo/test-root",
  );
  assert.equal(resolvedLow.thinkingLevel, "low");
  assert.equal(resolvedLow.verifierModel, "gpt-6.1-sol");
  assert.equal(resolvedLow.verifierThinkingLevel, "medium");

  const resolvedOverride = resolveRuntimeEnv(
    {
      AR_AGENT_MODEL: "gpt-6.1-sol",
      AR_THINKING_LEVEL: "low",
      AR_VERIFIER_MODEL: "gpt-6.1-terra",
      AR_VERIFIER_THINKING_LEVEL: "high",
    },
    "/repo/test-root",
  );
  assert.equal(resolvedOverride.verifierModel, "gpt-6.1-terra");
  assert.equal(resolvedOverride.verifierThinkingLevel, "high");

  const effCfg = buildEffectiveHarnessConfig({
    preset: "PRODUCTION_AUTONOMOUS",
    stagePreset: "V4_SELECTIVE_ENHANCEMENTS",
    lexicalProfile: "adaptive_hybrid",
    agentModel: resolvedOverride.agentModel,
    thinkingLevel: resolvedOverride.thinkingLevel,
    verifierModel: resolvedOverride.verifierModel,
    verifierThinkingLevel: resolvedOverride.verifierThinkingLevel,
    disableLocalWindow: true,
    inlineSearchPreviewHits: 20,
    enableSlotGraphFsm: false,
    enablePreDeliveryEvaluator: true,
    enableCleanContextFinalizer: true,
    enableProvenanceGuard: false,
    enableLegacyWrapUpBlock: false,
    answerableOnly: false,
    prompts: buildPromptFingerprintBundle({
      systemPrompt: { text: "SYS", source: "repo_default" },
      preDeliveryEvaluator: { text: "PDE", source: "repo_default" },
      cleanContextFinalizer: { text: "CNF", source: "repo_default" },
    }),
  });
  assert.equal(effCfg.thinking_level, "low");
  assert.equal(effCfg.verifier_model, "gpt-6.1-terra");
  assert.equal(effCfg.verifier_thinking_level, "high");
});

test("[V3.1-Sanitize] sanitizeBoxedLatex strips stray \\text{} and escaped spaces inside \\boxed{}", () => {
  assert.equal(
    sanitizeBoxedLatex("Answer: \\boxed{\\text{Jay Z}} [doc_1#L1-L1]"),
    "Answer: \\boxed{Jay Z} [doc_1#L1-L1]",
  );
  assert.equal(
    sanitizeBoxedLatex("\\boxed{Insufficient\\ evidence} due to mismatch."),
    "\\boxed{Insufficient evidence} due to mismatch.",
  );
});

test("[V3.1-CompassVerify] PDE parses compass_audit_markdown, unblocks corroborated CF abstention flips, and sanitizes \\text{}", async () => {
  let mockResponse = "";
  let capturedPrompt = "";
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      capturedPrompt = Buffer.concat(chunks).toString("utf8");
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          choices: [{ message: { content: mockResponse } }],
          usage: { prompt_tokens: 100, completion_tokens: 40 },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };

  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "conv_30_s3",
      source_uri: "locomo://conv_30_s3",
      doc_type: "MARKDOWN",
      title: "Gina and Jon Store Chat",
      raw_utf8_text:
        "Gina: I want customers in my clothing store to feel welcome.\nJon: I love your store vibe!",
    },
    {
      benchmark_id: "locomo",
      doc_id: "conv_30_s10",
      source_uri: "locomo://conv_30_s10",
      doc_type: "MARKDOWN",
      title: "Jon Dance Studio",
      raw_utf8_text: "Jon: My dance studio opens next week.",
    },
  ];

  try {
    // 1. Test createPreDeliveryEvaluator extracts compassAuditMarkdown & premiseMismatchDetected
    mockResponse = JSON.stringify({
      compass_audit_markdown:
        "## 1. Question Compass\n- Target Focus: feeling\n## 2. Step-by-Step Evidence Audit\n### Step 1: store owner\n- Receipt: [conv_30_s3#L1-L1]\n- Subject/Premise Match: MISMATCH (Gina owns the store, not Jon)\n- Step Status: PREMISE_REFUTED\n## 3. Unclosed Steps & Verdict Cause\nSpeaker mismatch.",
      brief_audit_notes: "Store belongs to Gina, not Jon.",
      skipped_top_rank_reasons: [],
      premise_mismatch_detected: false, // Even if boolean omitted/false, Section 2 MISMATCH sets it when !answerableOnly
      verdict: "PASS",
      target_doc_ids: [],
      actionable_guidance: "",
    });
    const pdeFn = createPreDeliveryEvaluator({
      modelId: "test-pde",
      baseUrl: `http://127.0.0.1:${addr.port}`,
      apiKey: "test-key",
      thinkingLevel: "medium",
    });
    const cfFn = createCleanContextFinalizer({
      modelId: "test-cf",
      baseUrl: `http://127.0.0.1:${addr.port}`,
      apiKey: "test-key",
      thinkingLevel: "medium",
    });

    const pdeRes = await pdeFn({
      question: "What did Jon want customers to feel in his store?",
      draftText: "\\boxed{welcome} [conv_30_s3#L1-L1]",
      surfacedWikiLeads: [],
      surfacedCandidates: [],
      verifiedReadExcerpts: [{ doc_id: "conv_30_s3", title: "Chat", excerpt: "Gina: my clothing store" }],
      remainingWallMs: 120_000,
      planStateSummary: "[->] step_1: Verify Jon's store",
    });
    assert.match(capturedPrompt, /## Execution Plan State/);
    assert.ok(pdeRes.compassAuditMarkdown?.includes("Subject/Premise Match: MISMATCH"));
    assert.equal(pdeRes.premiseMismatchDetected, true);

    // 2. Corroborated premise mismatch allows CF to flip ungrounded guess -> Insufficient evidence
    const rigAllowed = createTestRig(docs, {
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: () => ({
        verdict: "PASS",
        premiseMismatchDetected: true,
      }),
      enableCleanContextFinalizer: true,
      cleanContextFinalizerFn: () => ({
        text: "\\boxed{\\text{Insufficient\\ evidence}} Gina owns the store, not Jon [conv_30_s3#L1-L1].",
      }),
    });
    try {
      await rigAllowed.handlers.get("before_agent_start")![0]!(
        { type: "before_agent_start", messageType: "user", prompt: "What did Jon want in his store?", systemPrompt: "sys" },
        rigAllowed.fakeCtx,
      );
      await rigAllowed.tools.get("read_node")!.execute(
        "tc_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "conv_30_s3" },
        undefined,
        undefined,
        rigAllowed.fakeCtx as any,
      );
      await rigAllowed.tools.get("read_node")!.execute(
        "tc_r2",
        { action: "READ_SECTION_SUBTREE", doc_id: "conv_30_s10" },
        undefined,
        undefined,
        rigAllowed.fakeCtx as any,
      );
      await rigAllowed.handlers.get("agent_before_settle")![0]!(
        {
          outcome: "completed",
          context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "\\boxed{welcome} [conv_30_s3#L1-L1]" }] }] },
        },
        rigAllowed.fakeCtx,
      );
      assert.equal(rigAllowed.runtime.telemetry.cleanFinalizerRejectedGuard, 0);
      assert.equal(rigAllowed.runtime.telemetry.cleanFinalizerAccepted, 1);
      assert.equal(
        rigAllowed.runtime.cleanFinalAnswerText,
        "\\boxed{Insufficient evidence} Gina owns the store, not Jon [conv_30_s3#L1-L1].",
      );
    } finally {
      rigAllowed.cleanup();
    }

    // 3. Uncorroborated CF abstention flip stays blocked!
    const rigBlocked = createTestRig(docs, {
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: () => ({
        verdict: "PASS",
        premiseMismatchDetected: false,
      }),
      enableCleanContextFinalizer: true,
      cleanContextFinalizerFn: () => ({
        text: "\\boxed{Insufficient evidence} [conv_30_s3#L1-L1]",
      }),
    });
    try {
      await rigBlocked.handlers.get("before_agent_start")![0]!(
        { type: "before_agent_start", messageType: "user", prompt: "What did Gina want in her store?", systemPrompt: "sys" },
        rigBlocked.fakeCtx,
      );
      await rigBlocked.tools.get("read_node")!.execute(
        "tc_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "conv_30_s3" },
        undefined,
        undefined,
        rigBlocked.fakeCtx as any,
      );
      await rigBlocked.handlers.get("agent_before_settle")![0]!(
        {
          outcome: "completed",
          context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "\\boxed{welcome} [conv_30_s3#L1-L1]" }] }] },
        },
        rigBlocked.fakeCtx,
      );
      assert.equal(rigBlocked.runtime.telemetry.cleanFinalizerRejectedGuard, 1);
      assert.equal(rigBlocked.runtime.cleanFinalAnswerText, undefined);
    } finally {
      rigBlocked.cleanup();
    }

    // 4. Dedicated Premise/Subject Mismatch repair guidance when PDE returns REVISE + premiseMismatchDetected
    const rigReviseMismatch = createTestRig(docs, {
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: () => ({
        verdict: "REVISE",
        premiseMismatchDetected: true,
        actionableGuidance: "Step 1 MISMATCH: conv_30_s3 shows Gina owns the clothing store, not Jon.",
      }),
      enableCleanContextFinalizer: false,
    });
    try {
      await rigReviseMismatch.handlers.get("before_agent_start")![0]!(
        { type: "before_agent_start", messageType: "user", prompt: "What did Jon want in his store?", systemPrompt: "sys" },
        rigReviseMismatch.fakeCtx,
      );
      await rigReviseMismatch.tools.get("read_node")!.execute(
        "tc_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "conv_30_s3" },
        undefined,
        undefined,
        rigReviseMismatch.fakeCtx as any,
      );
      await rigReviseMismatch.tools.get("read_node")!.execute(
        "tc_r2",
        { action: "READ_SECTION_SUBTREE", doc_id: "conv_30_s10" },
        undefined,
        undefined,
        rigReviseMismatch.fakeCtx as any,
      );
      const settleRes = await rigReviseMismatch.handlers.get("agent_before_settle")![0]!(
        {
          outcome: "completed",
          context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "\\boxed{welcome} [conv_30_s3#L1-L1]" }] }] },
        },
        rigReviseMismatch.fakeCtx,
      );
      assert.equal(settleRes?.continue, true);
      assert.equal(settleRes?.entries?.[0]?.customType, "pre-delivery-rubric-repair");
      assert.match(String(settleRes?.entries?.[0]?.content ?? ""), /Premise\/Subject Mismatch Detected/);
      assert.match(String(settleRes?.entries?.[0]?.content ?? ""), /\\boxed\{Insufficient evidence\}/);
    } finally {
      rigReviseMismatch.cleanup();
    }

    // Silence unused variable lint
    assert.equal(typeof cfFn, "function");
  } finally {
    server.close();
  }
});

test("[V3.3-RollingWave] granularity fine/coarse + depends_on filters pseudo-steps and fires once for genuine 1-search retrieval milestones", () => {
  const mPseudo = new LightweightPlanMonitor();
  mPseudo.applyModelPlanUpdate(
    [
      { id: "step_1", goal: "Search primary chat", status: "success", granularity: "fine" },
      { id: "step_2", goal: "Verify location and speaker", status: "pending", granularity: "coarse", depends_on: ["step_1"] },
      { id: "step_3", goal: "Extract exact answer span", status: "pending", granularity: "coarse", depends_on: ["step_1"] },
    ],
    1,
  );
  mPseudo.recordSearchOutcome({ turnIndex: 1, hitCount: 3, newDocCount: 3, totalSearchCalls: 1 });
  assert.equal(
    mPseudo.checkWaveBoundaryBeforeSettle({ remainingWallMs: 90_000, draftIsAbstention: false }),
    undefined,
    "Non-retrieval pseudo-steps (Verify/Extract) must not trigger wave expansion",
  );

  const m = new LightweightPlanMonitor();
  m.applyModelPlanUpdate(
    [
      {
        id: "step_1",
        goal: "Search primary owner of store",
        status: "success",
        granularity: "fine",
        evidence_cite: "[doc1#L1-L5]",
      },
      {
        id: "step_2",
        goal: "Search follow-up deployment actions",
        status: "pending",
        granularity: "coarse",
        depends_on: ["step_1"],
      },
    ],
    1,
  );
  m.recordSearchOutcome({
    turnIndex: 1,
    hitCount: 4,
    newDocCount: 4,
    totalSearchCalls: 1,
    confirmedFacts: ["Owner is Entity A"],
  });

  const block = m.renderCompactStatusBlock();
  assert.match(block, /\[x\] step_1: Search primary owner/);
  assert.match(block, /\[ \] step_2 \[coarse\] \[deps=step_1\]: Search follow-up deployment actions/);

  // Premise-refuted abstention must skip wave boundary
  assert.equal(
    m.checkWaveBoundaryBeforeSettle({
      remainingWallMs: 90_000,
      draftIsAbstention: true,
      draftIsPremiseRefutedAbstention: true,
    }),
    undefined,
  );

  // Wave boundary intercepts once on genuine 1-search coarse retrieval milestone when >=45s budget exists
  const waveMsg = m.checkWaveBoundaryBeforeSettle({ remainingWallMs: 90_000, draftIsAbstention: false });
  assert.ok(waveMsg);
  assert.match(waveMsg, /Rolling-Wave Boundary/);
  assert.match(waveMsg, /step_2/);
  assert.match(waveMsg, /Entity A/);

  // Single-shot: never fires a second time
  assert.equal(m.checkWaveBoundaryBeforeSettle({ remainingWallMs: 90_000, draftIsAbstention: false }), undefined);

  // Also never fires when totalSearchCalls >= 2
  const m2 = new LightweightPlanMonitor();
  m2.applyModelPlanUpdate(
    [{ id: "step_2", goal: "Search follow-up deployment actions", status: "pending", granularity: "coarse" }],
    1,
  );
  m2.recordSearchOutcome({ turnIndex: 2, hitCount: 3, newDocCount: 2, totalSearchCalls: 2 });
  assert.equal(m2.checkWaveBoundaryBeforeSettle({ remainingWallMs: 90_000, draftIsAbstention: false }), undefined);

  // Clean coarse -> fine refinement preserves prior success and marks step_2 done
  m.applyModelPlanUpdate(
    [
      { id: "step_2", goal: "Search follow-up deployment actions", status: "success", granularity: "fine" },
    ],
    2,
  );
  assert.equal(m.getUnclosedSteps().length, 0);
});

test("[V3.3-SettleGuards] catches Unable to determine under answerableOnly, blocks box-prose contradiction, and avoids false positives on unboxed prose", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "doc_sg_1",
      source_uri: "locomo://doc_sg_1",
      doc_type: "MARKDOWN",
      title: "Session 1",
      raw_utf8_text: "SpeakerB: Max is 8 years old.\nRunbook: Policy details.",
    },
  ];

  // 1. \boxed{Unable to determine} under answerableOnly: true triggers answerable-only-no-abstain-repair
  const rigAns = createTestRig(docs, { answerableOnly: true });
  try {
    await rigAns.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Who won?", systemPrompt: "sys" },
      rigAns.fakeCtx,
    );
    await rigAns.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_sg_1" },
      undefined,
      undefined,
      rigAns.fakeCtx as any,
    );
    const sAns = await rigAns.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            { role: "assistant", content: [{ type: "text", text: "\\boxed{Unable to determine}\nThe excerpts do not name the team [doc_sg_1#L1-L1]." }] },
          ],
        },
      },
      rigAns.fakeCtx,
    );
    assert.equal(sAns?.continue, true);
    assert.equal(sAns?.entries?.[0]?.customType, "answerable-only-no-abstain-repair");
  } finally {
    rigAns.cleanup();
  }

  // 2. \boxed{Item} + prose "are SpeakerB's pets, not SpeakerA's" triggers verifier-box-prose-contradiction
  const rigContra = createTestRig(docs, { answerableOnly: false });
  try {
    await rigContra.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "How old are SpeakerA's pets?", systemPrompt: "sys" },
      rigContra.fakeCtx,
    );
    await rigContra.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_sg_1" },
      undefined,
      undefined,
      rigContra.fakeCtx as any,
    );
    const sContra = await rigContra.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "\\boxed{8 years old}\nMax is SpeakerB's pet, not SpeakerA's [doc_sg_1#L1-L1]." }],
            },
          ],
        },
      },
      rigContra.fakeCtx,
    );
    assert.equal(sContra?.continue, true);
    assert.equal(sContra?.entries?.[0]?.customType, "verifier-box-prose-contradiction");
  } finally {
    rigContra.cleanup();
  }

  // 3. Unboxed enterprise prose mentioning "does not specify" does NOT false-trigger contradiction guard
  const rigUnboxed = createTestRig(docs, { answerableOnly: false });
  try {
    await rigUnboxed.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "What are the tuning knobs?", systemPrompt: "sys" },
      rigUnboxed.fakeCtx,
    );
    await rigUnboxed.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_sg_1" },
      undefined,
      undefined,
      rigUnboxed.fakeCtx as any,
    );
    const sUnboxed = await rigUnboxed.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "The runbook specifies Policy details, though the excerpt does not specify an optional timeout [doc_sg_1#L2-L2]." }],
            },
          ],
        },
      },
      rigUnboxed.fakeCtx,
    );
    assert.equal(sUnboxed, undefined);
  } finally {
    rigUnboxed.cleanup();
  }

  // 4. Open-ended query (no \boxed{}) does NOT get forced into \boxed{Insufficient evidence} when PDE flags premiseMismatchDetected
  let pdeCalledAfterWave = false;
  const openDocs: NormalizedCorpusDoc[] = [
    ...docs,
    {
      benchmark_id: "enterpriserag_bench",
      doc_id: "doc_sg_2",
      source_uri: "erb://doc_sg_2",
      doc_type: "MARKDOWN",
      title: "Deployment Runbook",
      raw_utf8_text: "Runbook follow-up actions: provision POC sandbox.",
    },
  ];
  const rigOpen = createTestRig(openDocs, {
    answerableOnly: false,
    enablePreDeliveryEvaluator: true,
    preDeliveryEvaluatorFn: () => {
      pdeCalledAfterWave = true;
      return {
        verdict: "REVISE",
        premiseMismatchDetected: true,
        actionableGuidance: "Include hosted POC caveats and primary artifact details.",
      };
    },
  });
  try {
    await rigOpen.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "What are the follow-up deployment actions?", systemPrompt: "sys" },
      rigOpen.fakeCtx,
    );
    await rigOpen.tools.get("bm25_search")!.execute(
      "tc_s1",
      {
        reason: "Find deployment runbook",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "Runbook policy",
            conditions: [{ condition_id: "c1", strictness_tier: "MODERATE", lexical_chunk_query: "Runbook" }],
          },
        ],
        plan_steps: [
          { id: "s1", goal: "Search Runbook policy", status: "success", granularity: "fine" },
          { id: "s2", goal: "Search follow-up deployment actions", status: "pending", granularity: "coarse", depends_on: ["s1"] },
        ],
      },
      undefined,
      undefined,
      rigOpen.fakeCtx as any,
    );
    await rigOpen.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_sg_1" },
      undefined,
      undefined,
      rigOpen.fakeCtx as any,
    );
    const waveSettle = await rigOpen.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Initial steps [doc_sg_1#L1-L2]." }] }] },
      },
      rigOpen.fakeCtx,
    );
    assert.equal(waveSettle?.entries?.[0]?.customType, "rolling-wave-boundary-expansion");
    assert.equal(pdeCalledAfterWave, false);

    // Next settle attempt after wave expansion MUST still reach PDE!
    const pdeSettle = await rigOpen.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Expanded findings [doc_sg_1#L1-L2]." }] }] },
      },
      rigOpen.fakeCtx,
    );
    assert.equal(pdeCalledAfterWave, true);
    assert.equal(pdeSettle?.entries?.[0]?.customType, "pre-delivery-rubric-repair");
    assert.match(String(pdeSettle?.entries?.[0]?.content ?? ""), /Scope\/Terminology Caveat Check/);
    assert.equal(/\\boxed\{Insufficient evidence\}/.test(String(pdeSettle?.entries?.[0]?.content ?? "")), false);
  } finally {
    rigOpen.cleanup();
  }
});

test("[V3.4-Turn1PlanLint] detects omitted Turn-1 plan, broken/cyclic depends_on, and pending fine retrieval steps", () => {
  // 1. Omitted explicit plan on Turn-1 search
  const mOmit = new LightweightPlanMonitor();
  mOmit.bootstrapFromSubQueriesIfEmpty([{ qi_text: "Find doc" }], 1);
  mOmit.recordSearchOutcome({ turnIndex: 1, hitCount: 2, newDocCount: 2, totalSearchCalls: 1 });
  const omitMsg = mOmit.validateTurn1Plan({ searchCalls: 1, remainingWallMs: 90_000 });
  assert.ok(omitMsg);
  assert.match(omitMsg, /Turn-1 Decomposition Required/);
  assert.equal(mOmit.validateTurn1Plan({ searchCalls: 1, remainingWallMs: 90_000 }), undefined);

  // 2. Cyclic depends_on + missing granularity on explicit Turn-1 plan
  const mCycle = new LightweightPlanMonitor();
  mCycle.applyModelPlanUpdate(
    [
      { id: "s1", goal: "Search first hop", status: "in_progress", depends_on: ["s2"] },
      { id: "s2", goal: "Search second hop", status: "pending", granularity: "coarse", depends_on: ["s1", "ghost"] },
    ],
    1,
  );
  mCycle.recordSearchOutcome({ turnIndex: 1, hitCount: 2, newDocCount: 2, totalSearchCalls: 1 });
  const cycleMsg = mCycle.validateTurn1Plan({ searchCalls: 1, remainingWallMs: 90_000 });
  assert.ok(cycleMsg);
  assert.match(cycleMsg, /Turn-1 Plan Static Lint/);
  assert.match(cycleMsg, /granularity/);
  assert.match(cycleMsg, /ghost/);
  assert.match(cycleMsg, /cycle/);

  // 3. Valid Turn-1 plan has zero lint friction + pending `fine` retrieval step triggers wave boundary on 1-search settle
  const mValid = new LightweightPlanMonitor();
  mValid.applyModelPlanUpdate(
    [
      { id: "s1", goal: "Search first owner", status: "success", granularity: "fine" },
      { id: "s2", goal: "Search second owner location", status: "pending", granularity: "fine", depends_on: ["s1"] },
    ],
    1,
  );
  mValid.recordSearchOutcome({ turnIndex: 1, hitCount: 3, newDocCount: 3, totalSearchCalls: 1 });
  assert.equal(mValid.validateTurn1Plan({ searchCalls: 1, remainingWallMs: 90_000 }), undefined);
  const fineWave = mValid.checkWaveBoundaryBeforeSettle({ remainingWallMs: 90_000, draftIsAbstention: false });
  assert.ok(fineWave);
  assert.match(fineWave, /Rolling-Wave Boundary/);
  assert.match(fineWave, /s2/);

  // 4. Read/Inspect/Open/Review pseudo-steps must NOT trigger wave boundary on 1-search settle
  const mReadPseudo = new LightweightPlanMonitor();
  mReadPseudo.applyModelPlanUpdate(
    [
      { id: "s1", goal: "Search primary session", status: "success", granularity: "fine" },
      { id: "s2", goal: "Read primary dialogue and extract exact answer", status: "pending", granularity: "coarse", depends_on: ["s1"] },
    ],
    1,
  );
  mReadPseudo.recordSearchOutcome({ turnIndex: 1, hitCount: 2, newDocCount: 2, totalSearchCalls: 1 });
  assert.equal(mReadPseudo.checkWaveBoundaryBeforeSettle({ remainingWallMs: 90_000, draftIsAbstention: false }), undefined);
});

test("[V3.4-AnswerableConfessionAndSubjectGuard] fires verifier-box-absence-guess-repair under answerableOnly and catches auxiliary/as-not subject contradictions", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "musique",
      doc_id: "doc_v34_1",
      source_uri: "musique://doc_v34_1",
      doc_type: "MARKDOWN",
      title: "Sample Evidence",
      raw_utf8_text: "Caroline told Melanie about the charity race. The painting belongs to Caroline.",
    },
  ];

  // 1. answerableOnly: true + confident \boxed{...} + confession that excerpts do not state/identify -> verifier-box-absence-guess-repair
  const rigAnsGuess = createTestRig(docs, { answerableOnly: true });
  try {
    await rigAnsGuess.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Who founded the group?", systemPrompt: "sys" },
      rigAnsGuess.fakeCtx,
    );
    await rigAnsGuess.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_v34_1" },
      undefined,
      undefined,
      rigAnsGuess.fakeCtx as any,
    );
    const sGuess = await rigAnsGuess.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [
                {
                  type: "text",
                  text: "\\boxed{Gardner Fox}\nAlthough the retrieved excerpts do not state or surface the founder directly, it is most likely Gardner Fox [doc_v34_1#L1-L1].",
                },
              ],
            },
          ],
        },
      },
      rigAnsGuess.fakeCtx,
    );
    assert.equal(sGuess?.continue, true);
    assert.equal(sGuess?.entries?.[0]?.customType, "verifier-box-absence-guess-repair");
  } finally {
    rigAnsGuess.cleanup();
  }

  // 2. Hardcoded verb-list regex overfitting removed: generic named prose without explicit ", not X"
  // negation does NOT rely on fragile English verb blacklists
  const rigNoVerbOverfit = createTestRig(docs, { answerableOnly: false });
  try {
    await rigNoVerbOverfit.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Did Melanie organize a charity race?", systemPrompt: "sys" },
      rigNoVerbOverfit.fakeCtx,
    );
    await rigNoVerbOverfit.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_v34_1" },
      undefined,
      undefined,
      rigNoVerbOverfit.fakeCtx as any,
    );
    const sClean = await rigNoVerbOverfit.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "\\boxed{Yes}\nCaroline told everyone about her charity race [doc_v34_1#L1-L1]." }],
            },
          ],
        },
      },
      rigNoVerbOverfit.fakeCtx,
    );
    assert.equal(sClean, undefined);
  } finally {
    rigNoVerbOverfit.cleanup();
  }

  // 3. Explicit "as Caroline's ..., not Melanie's" pattern triggers verifier-box-prose-contradiction
  const rigAsNot = createTestRig(docs, { answerableOnly: false });
  try {
    await rigAsNot.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "What did Melanie paint?", systemPrompt: "sys" },
      rigAsNot.fakeCtx,
    );
    await rigAsNot.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_v34_1" },
      undefined,
      undefined,
      rigAsNot.fakeCtx as any,
    );
    const sAsNot = await rigAsNot.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "\\boxed{sunset}\nThe text describes it as Caroline's painting, not Melanie's [doc_v34_1#L1-L1]." }],
            },
          ],
        },
      },
      rigAsNot.fakeCtx,
    );
    assert.equal(sAsNot?.continue, true);
    assert.equal(sAsNot?.entries?.[0]?.customType, "verifier-box-prose-contradiction");
  } finally {
    rigAsNot.cleanup();
  }

  // 4. answerableOnly: true catches intervening-clause confession ("excerpt concerns X and does not state Y")
  const rigInterv = createTestRig(docs, { answerableOnly: true });
  try {
    await rigInterv.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Who wrote the work?", systemPrompt: "sys" },
      rigInterv.fakeCtx,
    );
    await rigInterv.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_v34_1" },
      undefined,
      undefined,
      rigInterv.fakeCtx as any,
    );
    const sInterv = await rigInterv.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [
                {
                  type: "text",
                  text: "\\boxed{Gardner Fox}\nThe verified excerpt concerns character appearances in a show and does not state the writer's name [doc_v34_1#L1-L1].",
                },
              ],
            },
          ],
        },
      },
      rigInterv.fakeCtx,
    );
    assert.equal(sInterv?.continue, true);
    assert.equal(sInterv?.entries?.[0]?.customType, "verifier-box-absence-guess-repair");
  } finally {
    rigInterv.cleanup();
  }

  // 5. answerableOnly: false does NOT false-trigger on narrow sub-granularity caveat when boxed span >=3 words,
  // while STILL catching full entity-level absence claims
  const rigSubGran = createTestRig(docs, { answerableOnly: false });
  try {
    await rigSubGran.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Where is the internship?", systemPrompt: "sys" },
      rigSubGran.fakeCtx,
    );
    await rigSubGran.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_v34_1" },
      undefined,
      undefined,
      rigSubGran.fakeCtx as any,
    );
    const sSubGranOk = await rigSubGran.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [
                {
                  type: "text",
                  text: "\\boxed{in the fashion department of an international company}\nThe source does not specify a city or country [doc_v34_1#L1-L1].",
                },
              ],
            },
          ],
        },
      },
      rigSubGran.fakeCtx,
    );
    assert.equal(sSubGranOk, undefined);

    const sEntityMiss = await rigSubGran.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [
                {
                  type: "text",
                  text: "\\boxed{Entity}\nThe excerpts do not state who owns it [doc_v34_1#L1-L1].",
                },
              ],
            },
          ],
        },
      },
      rigSubGran.fakeCtx,
    );
    assert.equal(sEntityMiss?.continue, true);
    assert.equal(sEntityMiss?.entries?.[0]?.customType, "verifier-box-prose-contradiction");
  } finally {
    rigSubGran.cleanup();
  }
});

test("[V3.5-RelativeDateResolver] extracts UTC anchors, resolves weekend/ordinal/deictic dates, and injects derived hints without altering raw bytes or ReadReceipts", async () => {
  const anchorA = extractAnchorDateUtc("conv-47 Session 31 (8:57 pm on 7 November, 2022)");
  assert.deepEqual(anchorA, {
    iso: "2022-11-07",
    year: 2022,
    month: 11,
    day: 7,
    weekday: "Monday",
  });

  const anchorB = extractAnchorDateUtc("conv-50 Session 18 (10:56 am on 13 September, 2023)");
  assert.deepEqual(anchorB, {
    iso: "2023-09-13",
    year: 2023,
    month: 9,
    day: 13,
    weekday: "Wednesday",
  });

  const relA = resolveRelativeDateExpressions(
    "I worked on a project over the weekend.\nWe met last Friday and two weeks ago, on the 2nd time.",
    anchorA!,
    5,
  );
  assert.equal(relA.some((e) => e.line === 5 && e.resolved === "November 5-6, 2022"), true);
  assert.equal(relA.some((e) => e.line === 6 && e.resolved === "November 4, 2022"), true);
  assert.equal(relA.some((e) => e.line === 6 && e.resolved === "October 24, 2022"), true);
  assert.equal(relA.some((e) => e.phrase.includes("2nd")), false, "Non-date ordinal must be excluded");

  const relB = resolveRelativeDateExpressions(
    "My album dropped on the 11th!\nYesterday was awesome.",
    anchorB!,
    5,
  );
  assert.equal(relB.some((e) => e.line === 5 && e.resolved === "September 11, 2023"), true);
  assert.equal(relB.some((e) => e.line === 6 && e.resolved === "September 12, 2023"), true);

  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "doc_date_1",
      source_uri: "locomo://doc_date_1",
      doc_type: "AI_CONVERSATION",
      title: "conv-47 Session 31 (8:57 pm on 7 November, 2022)",
      raw_utf8_text: "[SpeakerA] Hey!\n[SpeakerA] I worked with a developer over the weekend.",
    },
  ];
  const rig = createTestRig(docs, { answerableOnly: false });
  try {
    await rig.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "When did SpeakerA work with a developer?", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    const readRes = await rig.tools.get("read_node")!.execute(
      "tc_r_date",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_date_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const readText = String(readRes.content[0]!.text);
    assert.match(readText, /\[Derived Calendar Anchors \(doc_anchor=2022-11-07 Mon\)/);
    assert.match(readText, /L2 "over the weekend" -> November 5-6, 2022/);
    assert.equal(readText.endsWith(docs[0]!.raw_utf8_text), true, "Raw UTF-8 body after --- must remain bit-identical");

    const receipts = rig.runtime.store.getIssuedReceipts();
    const rcpt = receipts[0]!;
    assert.equal(
      rig.runtime.store.readByteRangeReadOnly("doc_date_1", rcpt.actual_read_ranges[0]![0], rcpt.actual_read_ranges[0]![1]),
      docs[0]!.raw_utf8_text,
    );

    const excerpts = buildProportionalVerifiedReadExcerpts({
      store: rig.runtime.store,
      receipts,
      assistantText: "draft",
    });
    assert.equal(excerpts.length, 1);
    assert.match(excerpts[0]!.excerpt, /November 5-6, 2022/);
  } finally {
    rig.cleanup();
  }
});

test("[V3.5-EvalCliFailFast] rejects unknown --profile CLI flag immediately instead of silently falling back", () => {
  let caughtErr: { status?: number; stderr?: string; message?: string } | undefined;
  try {
    execFileSync(
      "./scripts/with-node.sh",
      ["node", "--experimental-strip-types", "scripts/run-benchmark-eval.ts", "--profile", "adaptive_hybrid"],
      { cwd: process.cwd(), encoding: "utf-8", stdio: "pipe" },
    );
  } catch (err) {
    caughtErr = err as { status?: number; stderr?: string; message?: string };
  }
  assert.ok(caughtErr, "Expected unknown CLI flag to exit non-zero");
  assert.match(`${caughtErr.stderr ?? ""} ${caughtErr.message ?? ""}`, /Unknown CLI flag '--profile'\. Did you mean '--lexical-profile'\?/);
});

test("[V3.5.1-CrossFamilyVerifier] AR_VERIFIER_KEY_FILE + AR_VERIFIER_BASE_URL + AR_VERIFIER_MODEL override main agent creds without leaking secrets", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "v351-verifier-creds-"));
  const verifierKeyPath = path.join(tmpDir, "verifier.key");
  const mainKeyPath = path.join(tmpDir, "main.key");
  fs.writeFileSync(verifierKeyPath, "mock-verifier-secret-token\n", "utf-8");
  fs.writeFileSync(mainKeyPath, "mock-main-secret-token\n", "utf-8");

  const requests: Array<{ path: string; auth?: string; model?: string }> = [];
  let replyText = JSON.stringify({
    compass_audit_markdown:
      "## 1. Question Compass\n- Target Focus: answer\n## 2. Step-by-Step Evidence Audit\n- Receipt: [doc_1#L1-L1]\n- Subject/Premise Match: MATCH\n- Step Status: CONFIRMED\n## 3. Unclosed Steps & Verdict Cause\nComplete.",
    brief_audit_notes: "Grounded.",
    skipped_top_rank_reasons: [],
    premise_mismatch_detected: false,
    verdict: "PASS",
    target_doc_ids: [],
    actionable_guidance: "",
  });

  const verifierServer = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { model?: string };
      requests.push({
        path: req.url ?? "",
        auth: typeof req.headers.authorization === "string" ? req.headers.authorization : undefined,
        model: body.model,
      });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          choices: [{ message: { content: replyText } }],
          usage: { prompt_tokens: 50, completion_tokens: 20 },
        }),
      );
    });
  });

  const mainServer = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          choices: [{ message: { content: replyText } }],
          usage: { prompt_tokens: 10, completion_tokens: 10 },
        }),
      );
    });
  });

  await Promise.all([
    new Promise<void>((resolve) => verifierServer.listen(0, "127.0.0.1", () => resolve())),
    new Promise<void>((resolve) => mainServer.listen(0, "127.0.0.1", () => resolve())),
  ]);
  const verifierPort = (verifierServer.address() as { port: number }).port;
  const mainPort = (mainServer.address() as { port: number }).port;
  const verifierBaseUrl = `http://127.0.0.1:${verifierPort}/v1`;
  const mainBaseUrl = `http://127.0.0.1:${mainPort}/v1`;

  const envKeys = [
    "AR_OPENAI_MODEL",
    "AR_OPENAI_BASE_URL",
    "AR_OPENAI_KEY_FILE",
    "AR_OPENAI_API_KEY",
    "AR_VERIFIER_MODEL",
    "AR_VERIFIER_BASE_URL",
    "AR_VERIFIER_KEY_FILE",
    "AR_VERIFIER_API_KEY",
  ] as const;
  const prevEnv = new Map<string, string | undefined>(envKeys.map((k) => [k, process.env[k]]));

  try {
    delete process.env.AR_OPENAI_API_KEY;
    delete process.env.AR_VERIFIER_API_KEY;
    process.env.AR_OPENAI_MODEL = "claude-haiku-5-5";
    process.env.AR_OPENAI_BASE_URL = mainBaseUrl;
    process.env.AR_OPENAI_KEY_FILE = mainKeyPath;
    process.env.AR_VERIFIER_MODEL = "gpt-5.6-terra";
    process.env.AR_VERIFIER_BASE_URL = verifierBaseUrl;
    process.env.AR_VERIFIER_KEY_FILE = verifierKeyPath;

    const resolved = resolveRuntimeEnv(process.env, process.cwd());
    assert.equal(resolved.agentModel, "claude-haiku-5-5");
    assert.equal(resolved.verifierModel, "gpt-5.6-terra");
    assert.equal(resolved.openaiBaseUrl, mainBaseUrl);
    assert.equal(resolved.verifierBaseUrl, verifierBaseUrl);
    assert.equal(JSON.stringify(resolved).includes("mock-verifier-secret-token"), false);
    assert.equal(JSON.stringify(resolved).includes(verifierKeyPath), false);

    const pde = createPreDeliveryEvaluator({ repoRoot: process.cwd() });
    const pdeRes = await pde({
      question: "Where did Alice work?",
      draftAnswer: "Alice worked at Acme [doc_1#L1-L1].",
      verifiedReadExcerpts: [
        {
          doc_id: "doc_1",
          title: "Doc 1",
          full_doc_read: true,
          excerpt: "L1: Alice worked at Acme.",
        },
      ],
      surfacedWikiLeads: [],
      surfacedCandidates: [],
    });
    assert.equal(pdeRes.verdict, "PASS");

    replyText = "\\boxed{Acme} [doc_1#L1-L1]";
    const cf = createCleanContextFinalizer({ repoRoot: process.cwd() });
    const cfRes = await cf({
      question: "Where did Alice work? Return final answer inside \\boxed{...}.",
      draftAnswer: "\\boxed{Acme} [doc_1#L1-L1]",
      verifiedReadExcerpts: [
        {
          doc_id: "doc_1",
          title: "Doc 1",
          full_doc_read: true,
          excerpt: "L1: Alice worked at Acme.",
        },
      ],
    });
    assert.equal(cfRes.text, "\\boxed{Acme} [doc_1#L1-L1]");

    assert.equal(requests.length, 2, "Expected both PDE and CF calls to route to verifierBaseUrl");
    for (const req of requests) {
      assert.equal(req.auth, "Bearer mock-verifier-secret-token");
      assert.equal(req.model, "gpt-5.6-terra");
    }

    // Verify fallback cleanly routes to main agent creds when AR_VERIFIER_* is unset
    delete process.env.AR_VERIFIER_MODEL;
    delete process.env.AR_VERIFIER_BASE_URL;
    delete process.env.AR_VERIFIER_KEY_FILE;
    const pdeFallback = createPreDeliveryEvaluator({ repoRoot: process.cwd() });
    replyText = JSON.stringify({
      compass_audit_markdown: "## 1. Question Compass\n## 2. Step-by-Step Evidence Audit\n## 3. Unclosed Steps & Verdict Cause",
      brief_audit_notes: "Fallback OK",
      skipped_top_rank_reasons: [],
      premise_mismatch_detected: false,
      verdict: "PASS",
      target_doc_ids: [],
      actionable_guidance: "",
    });
    const fallbackRes = await pdeFallback({
      question: "Where did Alice work?",
      draftAnswer: "Alice worked at Acme [doc_1#L1-L1].",
      verifiedReadExcerpts: [
        { doc_id: "doc_1", title: "Doc 1", full_doc_read: true, excerpt: "L1: Alice worked at Acme." },
      ],
      surfacedWikiLeads: [],
      surfacedCandidates: [],
    });
    assert.equal(fallbackRes.verdict, "PASS");
    assert.equal(requests.length, 2, "Fallback call must go to mainServer, not verifierServer");
  } finally {
    for (const key of envKeys) {
      const prev = prevEnv.get(key);
      if (prev === undefined) delete process.env[key];
      else process.env[key] = prev;
    }
    verifierServer.close();
    mainServer.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[V3.5.1-LoCoMoRefinedGate] blocks uncleaned raw locomo10.json manifests and verifies clean shared dataset when migrated", () => {
  const tmpVar = fs.mkdtempSync(path.join(os.tmpdir(), "v351-locomo-gate-"));
  const locDir = path.join(tmpVar, "normalized_benchmarks", "locomo");
  fs.mkdirSync(locDir, { recursive: true });
  fs.writeFileSync(
    path.join(locDir, "manifest.json"),
    JSON.stringify({ schema_version: "1.5.0", benchmark_id: "locomo" }),
    "utf-8",
  );
  fs.writeFileSync(
    path.join(locDir, "queries.dev.normalized.jsonl"),
    JSON.stringify({
      benchmark_id: "locomo",
      split: "dev",
      query_id: "locomo_conv-26_0001",
      question: "Dummy?",
      eval_track: "ACCURACY_EXACT",
      is_unanswerable: false,
      gold_answers: ["Dummy"],
      scoped_doc_ids: ["conv-26__session_1"],
      gold_doc_count: 1,
      gold_evidence: [{ doc_id: "conv-26__session_1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
    }) + "\n",
    "utf-8",
  );

  try {
    let caughtErr: { status?: number; stderr?: string; message?: string } | undefined;
    try {
      execFileSync(
        "./scripts/with-node.sh",
        [
          "node",
          "--experimental-strip-types",
          "scripts/run-benchmark-eval.ts",
          "--mode",
          "retrieval",
          "--benchmarks",
          "locomo",
          "--max-queries",
          "1",
        ],
        {
          cwd: process.cwd(),
          env: { ...process.env, AR_VAR_DIR: tmpVar },
          encoding: "utf-8",
          stdio: "pipe",
        },
      );
    } catch (err) {
      caughtErr = err as { status?: number; stderr?: string; message?: string };
    }
    assert.ok(caughtErr, "Expected raw uncleaned LoCoMo manifest to exit non-zero");
    assert.match(
      `${caughtErr.stderr ?? ""} ${caughtErr.message ?? ""}`,
      /LoCoMo hard gate rejected raw\/uncleaned dataset/,
    );
  } finally {
    fs.rmSync(tmpVar, { recursive: true, force: true });
  }

  // Part B: Verify actual migrated dataset on disk once AR_VAR_DIR/manifest has refined_clean === true
  const runtimeEnv = resolveRuntimeEnv(process.env, path.resolve(process.cwd(), ".."));
  const sharedManifestPath = path.join(runtimeEnv.varDir, "normalized_benchmarks", "locomo", "manifest.json");
  const auditMapCandidates = [
    path.join(runtimeEnv.sharedDatasetsDir, "locomo-audit/ar_qid_audit_map.json"),
    path.resolve(process.cwd(), "..", "datasets", "locomo-audit/ar_qid_audit_map.json"),
  ];
  const auditMapPath = auditMapCandidates.find((p) => fs.existsSync(p));
  if (fs.existsSync(sharedManifestPath) && auditMapPath) {
    const sharedManifest = JSON.parse(fs.readFileSync(sharedManifestPath, "utf-8")) as {
      refined_clean?: boolean;
    };
    if (sharedManifest.refined_clean === true) {
      const auditMap = JSON.parse(fs.readFileSync(auditMapPath, "utf-8")) as {
        dial481_99_score_corrupting: Record<string, unknown>;
        locomo_refined_by_sample_question: Record<string, unknown>;
      };
      let checked = 0;
      for (const split of ["dev", "holdout", "test"]) {
        const qPath = path.join(runtimeEnv.varDir, "normalized_benchmarks", "locomo", `queries.${split}.normalized.jsonl`);
        const lines = fs.readFileSync(qPath, "utf-8").split(/\r?\n/).filter((l) => l.trim().length > 0);
        for (const line of lines) {
          checked += 1;
          const q = JSON.parse(line) as {
            query_id: string;
            question: string;
            is_unanswerable?: boolean;
            sub_dataset?: string;
          };
          assert.equal(
            Boolean(auditMap.dial481_99_score_corrupting[q.query_id]),
            false,
            `Found dial481_99 corrupted query after migration: ${q.query_id}`,
          );
          const isCat5 = Boolean(q.is_unanswerable || (q.sub_dataset ?? "").toLowerCase().startsWith("cat_5"));
          if (!isCat5) {
            const sampleId = q.query_id.match(/^locomo_(conv-\d+)_/)?.[1] ?? "";
            const key = `${sampleId}||${q.question.trim()}`;
            assert.ok(
              auditMap.locomo_refined_by_sample_question[key],
              `Found LoCoMo_refined-dropped Cat 1-4 query after migration: ${q.query_id}`,
            );
          }
        }
      }
      assert.equal(checked, 1742);
    }
  }
});

test("[V3.6-CitedExcerptBudgetAndCfGuard] weights cited docs higher in CF budget and rejects truncated CF visibility flips", async () => {
  const filler = "Routine telemetry log entry with standard metrics.\n".repeat(120);
  const citedBody =
    Array.from({ length: 120 }, (_, i) =>
      i === 59
        ? "Line60: The provider committed to enabling immutable audit logs with a 12-month retention window for pilot accounts."
        : `Line${i + 1}: General migration status update paragraph without retention details.`,
    ).join("\n");
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "enterpriserag_bench",
      doc_id: "doc_cited_gold",
      source_uri: "erb://doc_cited_gold",
      doc_type: "MARKDOWN",
      title: "Migration Thread",
      raw_utf8_text: citedBody,
    },
    ...Array.from({ length: 13 }, (_, idx) => ({
      benchmark_id: "enterpriserag_bench",
      doc_id: `doc_uncited_${idx + 1}`,
      source_uri: `erb://doc_uncited_${idx + 1}`,
      doc_type: "MARKDOWN" as const,
      title: `Uncited Doc ${idx + 1}`,
      raw_utf8_text: filler,
    })),
  ];

  const rig = createTestRig(docs, {
    answerableOnly: false,
    enablePreDeliveryEvaluator: false,
    enableCleanContextFinalizer: true,
    cleanContextFinalizerFn: () => ({
      text: "The excerpts I can read do not confirm a 12-month audit log retention commitment [doc_cited_gold#L1-L5].",
    }),
  });
  try {
    await rig.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "What retention period was committed?", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    for (const d of docs) {
      await rig.tools.get("read_node")!.execute(
        `tc_${d.doc_id}`,
        { action: "READ_SECTION_SUBTREE", doc_id: d.doc_id },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
    }
    const draft = "The provider committed to a 12-month immutable audit log retention window [doc_cited_gold#L60-L60].";
    const excerpts = buildProportionalVerifiedReadExcerpts({
      store: rig.runtime.store,
      receipts: rig.runtime.store.getIssuedReceipts(),
      assistantText: draft,
      totalBudgetChars: 48_000,
    });
    const citedExcerpt = excerpts.find((e) => e.doc_id === "doc_cited_gold")!;
    const uncitedExcerpt = excerpts.find((e) => e.doc_id === "doc_uncited_1")!;
    assert.ok(citedExcerpt.excerpt.length > uncitedExcerpt.excerpt.length * 2);
    assert.match(citedExcerpt.excerpt, /\[Cited Lines\][\s\S]*12-month retention window/);

    await rig.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft }] }],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(rig.runtime.telemetry.cleanFinalizerRejectedGuard, 1);
    assert.equal(rig.runtime.telemetry.cleanFinalizerAccepted ?? 0, 0);
    assert.equal(rig.runtime.cleanFinalAnswerText, undefined);
  } finally {
    rig.cleanup();
  }
});

test("[V3.6-ContextPressureReadFolding] folds stale head read_node results only when total chars exceed threshold", () => {
  const ledger = new RevocableBeliefLedger();
  const bigReadBody = `READ_SECTION_SUBTREE doc=doc_big_1 doc_cite=[doc_big_1#L1-L200]\n` + "A".repeat(70_000);
  const mkMsgs = (count: number) => [
    ...Array.from({ length: count }, (_, i) => ({
      role: "toolResult",
      toolName: "read_node",
      content: [{ type: "text", text: `${bigReadBody}\nEND_${i}` }],
    })),
    ...Array.from({ length: 6 }, (_, i) => ({
      role: i % 2 === 0 ? "assistant" : "toolResult",
      toolName: i % 2 === 1 ? "read_node" : undefined,
      content: [{ type: "text", text: `RECENT_TAIL_${i} ${"B".repeat(5_000)}` }],
    })),
  ];

  // Under threshold (2 * 70k + 30k = ~170k vs 200k threshold) -> untouched
  const smallMsgs = mkMsgs(2);
  const untouched = compactContextMessages(smallMsgs as any, ledger, {
    preserveRecentMessages: 6,
    enableJevPruning: false,
    enableSearchFolding: false,
    enableSkillFolding: false,
    maxContextCharsForReadFolding: 200_000,
  });
  assert.equal((untouched[0] as any).content[0].text, (smallMsgs[0] as any).content[0].text);

  // Over threshold (4 * 70k + 30k = ~310k > 160k threshold) -> folds stale head, preserves recent tail
  const largeMsgs = mkMsgs(4);
  const folded = compactContextMessages(largeMsgs as any, ledger, {
    preserveRecentMessages: 6,
    enableJevPruning: false,
    enableSearchFolding: false,
    enableSkillFolding: false,
    maxContextCharsForReadFolding: 160_000,
  });
  const foldedHeadText = (folded[0] as any).content[0].text as string;
  assert.match(foldedHeadText, /\[Stale read_node body folded for context budget/);
  assert.ok(foldedHeadText.length < 2_500);
  assert.equal((folded[folded.length - 1] as any).content[0].text, (largeMsgs[largeMsgs.length - 1] as any).content[0].text);
});

test("[V3.6-PdeSearchBudgetExtension] extends max_search_calls by +2 (capped at 12) when PDE REVISE requests follow-up search at cap", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "musique",
      doc_id: "doc_m_1",
      source_uri: "m://doc_m_1",
      doc_type: "MARKDOWN",
      title: "Entity A",
      raw_utf8_text: "Entity A founded Entity B.",
    },
    {
      benchmark_id: "musique",
      doc_id: "doc_m_2",
      source_uri: "m://doc_m_2",
      doc_type: "MARKDOWN",
      title: "Entity C Distractor",
      raw_utf8_text: "Entity C is unrelated.",
    },
  ];
  const rig = createTestRig(docs, {
    answerableOnly: true,
    enablePreDeliveryEvaluator: true,
    enableCleanContextFinalizer: false,
    budgetOverrides: { max_wall_clock_ms: 210_000, max_search_calls: 10 },
    preDeliveryEvaluatorFn: () => ({
      verdict: "REVISE",
      actionableGuidance: "Run 1 more bm25_search for Entity B's headquarters before finalizing.",
    }),
  });
  try {
    await rig.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Where is Entity B located?", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    await rig.tools.get("bm25_search")!.execute(
      "tc_s1",
      {
        reason: "Initial search",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "Entity A",
            conditions: [{ condition_id: "c1", strictness_tier: "MODERATE", lexical_chunk_query: "Entity A" }],
          },
        ],
        plan_steps: [
          { id: "s1", goal: "Find Entity A", status: "success", granularity: "fine" },
          { id: "s2", goal: "Find Entity B", status: "in_progress", granularity: "fine", depends_on: ["s1"] },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    await rig.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_m_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    // Simulate having hit max_search_calls = 10 right as PDE requests a follow-up search
    rig.runtime.budget.ledger.used_search_calls = 10;
    const res = await rig.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "\\boxed{Entity B} [doc_m_1#L1-L1]" }],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(res?.continue, true);
    assert.equal(rig.runtime.budget.ledger.max_search_calls, 12);
  } finally {
    rig.cleanup();
  }
});

test("[V3.6-BestEffortMissingBoxGuard] triggers answerable-only repair when answerableOnly draft refuses in plain prose without \\boxed{}", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "musique",
      doc_id: "doc_b_1",
      source_uri: "m://doc_b_1",
      doc_type: "MARKDOWN",
      title: "Person A",
      raw_utf8_text: "Person A starred in Film X alongside Person B.",
    },
  ];
  const rig = createTestRig(docs, {
    answerableOnly: true,
    enablePreDeliveryEvaluator: false,
    enableCleanContextFinalizer: false,
  });
  try {
    await rig.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Who is Person A's spouse? Put answer in \\boxed{...}.", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    await rig.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_b_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const res1 = await rig.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [
                {
                  type: "text",
                  text: "I searched the corpus and found Person A starred in Film X [doc_b_1#L1-L1], so I have no boxed answer to report here.",
                },
              ],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(res1?.continue, true);
    assert.equal(res1?.entries?.[0]?.customType, "verifier-missing-boxed-answer");

    const res2 = await rig.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [
                {
                  type: "text",
                  text: "I searched the corpus and found Person A starred in Film X [doc_b_1#L1-L1], so I cannot commit a boxed answer.",
                },
              ],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(res2?.continue, true);
    assert.equal(res2?.entries?.[0]?.customType, "answerable-only-no-abstain-repair");
  } finally {
    rig.cleanup();
  }
});

test("[V3.6.1-WireSseToolCalls] reassembles multi-chunk SSE delta.tool_calls and usage cleanly", () => {
  const sseBody = [
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"verify_read","arguments":"{\\"doc_id\\":"}}]}}]}',
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"_doc","arguments":"\\"doc_unread_2\\"}"}}]}}]}',
    'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"verify_compute","arguments":"{\\"operation\\":\\"eval_math\\",\\"expression\\":\\"9+7\\"}"}}]}}]}',
    'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":35,"prompt_tokens_details":{"cached_tokens":40}}}',
    "data: [DONE]",
  ].join("\n");
  const parsed = parseOpenAiChatResponseTextAndUsage(sseBody, "text/event-stream");
  assert.equal(parsed.toolCalls?.length, 2);
  assert.deepEqual(parsed.toolCalls?.[0], {
    id: "call_1",
    name: "verify_read_doc",
    arguments: '{"doc_id":"doc_unread_2"}',
  });
  assert.deepEqual(parsed.toolCalls?.[1], {
    id: "call_2",
    name: "verify_compute",
    arguments: '{"operation":"eval_math","expression":"9+7"}',
  });
  assert.equal(parsed.usage?.inputTokens, 120);
  assert.equal(parsed.usage?.outputTokens, 35);
  assert.equal(parsed.usage?.cacheReadTokens, 40);
});

test("[V3.6.1-TruncatedCfAndBoxedRefusalHardening] blocks read-excerpt withdrawal CF rewrites and catches \\boxed{No verified answer}", async () => {
  const filler = "Routine operational status line without target retention clause.\n".repeat(120);
  const citedBody = Array.from({ length: 120 }, (_, i) =>
    i === 55
      ? "Line56: Pilot accounts receive immutable audit logs retained for 12 months."
      : `Line${i + 1}: General migration note.`,
  ).join("\n");
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "enterpriserag_bench",
      doc_id: "doc_cf_1",
      source_uri: "erb://doc_cf_1",
      doc_type: "MARKDOWN",
      title: "Migration Thread",
      raw_utf8_text: citedBody,
    },
    ...Array.from({ length: 12 }, (_, idx) => ({
      benchmark_id: "enterpriserag_bench",
      doc_id: `doc_cf_extra_${idx}`,
      source_uri: `erb://doc_cf_extra_${idx}`,
      doc_type: "MARKDOWN" as const,
      title: `Extra ${idx}`,
      raw_utf8_text: filler,
    })),
  ];

  for (const badCfReply of [
    "The read excerpts do not show a 12-month audit log retention commitment. No read excerpt supports that figure, so I withdraw it [doc_cf_1#L1-L2].",
    "The read excerpts do not give one update cadence. The corpus does not answer this question [doc_cf_1#L1-L2].",
  ]) {
    const rig = createTestRig(docs, {
      answerableOnly: false,
      enablePreDeliveryEvaluator: false,
      enableCleanContextFinalizer: true,
      cleanContextFinalizerFn: () => ({ text: badCfReply }),
    });
    try {
      await rig.handlers.get("before_agent_start")![0]!(
        { type: "before_agent_start", messageType: "user", prompt: "What retention window applies?", systemPrompt: "sys" },
        rig.fakeCtx,
      );
      for (const d of docs) {
        await rig.tools.get("read_node")!.execute(
          `tc_${d.doc_id}`,
          { action: "READ_SECTION_SUBTREE", doc_id: d.doc_id },
          undefined,
          undefined,
          rig.fakeCtx as any,
        );
      }
      await rig.handlers.get("agent_before_settle")![0]!(
        {
          outcome: "completed",
          context: {
            contextMessages: [
              { role: "assistant", content: [{ type: "text", text: "Retention is 12 months [doc_cf_1#L56-L56]." }] },
            ],
          },
        },
        rig.fakeCtx,
      );
      assert.equal(rig.runtime.telemetry.cleanFinalizerRejectedGuard, 1);
      assert.equal(rig.runtime.cleanFinalAnswerText, undefined);
    } finally {
      rig.cleanup();
    }
  }

  // Test \boxed{No verified answer} triggers answerable-only repair under answerableOnly=true
  const rigBoxRefusal = createTestRig([docs[0]!], {
    answerableOnly: true,
    enablePreDeliveryEvaluator: false,
    enableCleanContextFinalizer: false,
  });
  try {
    await rigBoxRefusal.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "What retention window applies? Use \\boxed{...}.", systemPrompt: "sys" },
      rigBoxRefusal.fakeCtx,
    );
    await rigBoxRefusal.tools.get("read_node")!.execute(
      "tc_r_cf",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_cf_1" },
      undefined,
      undefined,
      rigBoxRefusal.fakeCtx as any,
    );
    const res = await rigBoxRefusal.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            { role: "assistant", content: [{ type: "text", text: "\\boxed{No verified answer} [doc_cf_1#L1-L2]" }] },
          ],
        },
      },
      rigBoxRefusal.fakeCtx,
    );
    assert.equal(res?.continue, true);
    assert.equal(res?.entries?.[0]?.customType, "answerable-only-no-abstain-repair");
  } finally {
    rigBoxRefusal.cleanup();
  }
});

test("[V3.6.1-ToolEquippedVerifierAudit] runs multi-turn verify_read_doc + verify_compute read-only without forging ReadReceipts and fails open if tools unsupported", async () => {
  const capturedBodies: Array<Record<string, any>> = [];
  let rejectToolsMode = false;

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, any>;
      capturedBodies.push(body);
      if (rejectToolsMode && Array.isArray(body.tools) && body.tools.length > 0) {
        res.writeHead(400, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "tools not supported" } }));
        return;
      }
      if (capturedBodies.length === 1) {
        // Return SSE multi-tool call response (verify_read_doc + verify_compute + scope-denied check)
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(
          [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_v1","function":{"name":"verify_read_doc","arguments":"{\\"doc_id\\":\\"doc_unread_gold\\",\\"start_line\\":1,\\"end_line\\":50}"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"tc_v2","function":{"name":"verify_compute","arguments":"{\\"operation\\":\\"date_offset\\",\\"base_date\\":\\"2022-11-07\\",\\"delta\\":-2,\\"unit\\":\\"days\\"}"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":2,"id":"tc_v3","function":{"name":"verify_read_doc","arguments":"{\\"doc_id\\":\\"doc_outside_scope\\"}"}}]}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":40}}',
            "data: [DONE]",
          ].join("\n"),
        );
        return;
      }
      // Round 2: final JSON verdict
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  compass_audit_markdown:
                    "## 1. Question Compass\n- Target Focus: answer\n## 2. Step-by-Step Evidence Audit\n- Receipt: [doc_unread_gold#L1-L2]\n- Subject/Premise Match: MATCH\n- Step Status: CONFIRMED\n## 3. Unclosed Steps & Verdict Cause\nUnread gold proves target.",
                  brief_audit_notes: "verify_read_doc found missing evidence in doc_unread_gold and verify_compute confirmed 2022-11-05.",
                  skipped_top_rank_reasons: [
                    { doc_id: "doc_unread_gold", rank: 2, verdict: "MUST_READ", reason: "verify_read_doc L1-L2 resolves the answer" },
                  ],
                  premise_mismatch_detected: false,
                  verdict: "REVISE",
                  target_doc_ids: ["doc_unread_gold"],
                  actionable_guidance: "Read doc_unread_gold via read_node (L1-L2) and update date to 2022-11-05.",
                }),
              },
            },
          ],
          usage: { prompt_tokens: 300, completion_tokens: 60 },
        }),
      );
    });
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const port = (server.address() as { port: number }).port;

  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "doc_read_1",
      source_uri: "locomo://doc_read_1",
      doc_type: "AI_CONVERSATION",
      title: "Session 1 (2022-11-07)",
      raw_utf8_text: "User: Hi! How many days ago was the launch?",
    },
    {
      benchmark_id: "locomo",
      doc_id: "doc_unread_gold",
      source_uri: "locomo://doc_unread_gold",
      doc_type: "AI_CONVERSATION",
      title: "Session 2 (2022-11-07)",
      raw_utf8_text: "User: The launch happened two days ago on 5 November, 2022.",
    },
    {
      benchmark_id: "locomo",
      doc_id: "doc_outside_scope",
      source_uri: "locomo://doc_outside_scope",
      doc_type: "AI_CONVERSATION",
      title: "Other Scope Session",
      raw_utf8_text: "Secret outside scope.",
    },
  ];

  const rig = createTestRig(docs, {
    answerableOnly: false,
    implicitDocIdScope: ["doc_read_1", "doc_unread_gold"],
    enablePreDeliveryEvaluator: true,
    enableCleanContextFinalizer: false,
    preDeliveryEvaluatorFn: createPreDeliveryEvaluator({
      baseUrl: `http://127.0.0.1:${port}/v1`,
      apiKey: "test-key",
      modelId: "claude-haiku-5-5",
    }),
  });

  try {
    await rig.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "When did the launch happen?", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    await rig.tools.get("bm25_search")!.execute(
      "tc_s1",
      {
        reason: "Search launch date",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "launch date",
            conditions: [{ condition_id: "c1", strictness_tier: "MODERATE", lexical_chunk_query: "launch" }],
          },
        ],
        plan_steps: [{ id: "s1", goal: "Find launch date", status: "success", granularity: "fine" }],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    await rig.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_read_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const receiptsBefore = rig.runtime.store.getIssuedReceipts().length;
    const settleRes = await rig.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            { role: "assistant", content: [{ type: "text", text: "\\boxed{2022-11-06} [doc_read_1#L1-L1]" }] },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(settleRes?.continue, true);
    assert.equal(settleRes?.entries?.[0]?.customType, "pre-delivery-rubric-repair");
    assert.equal(rig.runtime.store.getIssuedReceipts().length, receiptsBefore, "verify_read_doc must NOT mint ReadReceipts");
    assert.equal(rig.runtime.telemetry.preDeliveryAuditToolCalls, 3);
    assert.ok(rig.runtime.telemetry.preDeliveryAuditDocsInspected?.includes("doc_unread_gold"));
    assert.equal(capturedBodies.length, 2);
    const secondMessages = capturedBodies[1]!.messages as Array<{ role: string; content?: string }>;
    const toolMsgs = secondMessages.filter((m) => m.role === "tool");
    assert.equal(toolMsgs.length, 3);
    assert.match(toolMsgs[0]!.content ?? "", /The launch happened two days ago on 5 November, 2022/);
    assert.match(toolMsgs[1]!.content ?? "", /2022-11-05/);
    assert.match(toolMsgs[2]!.content ?? "", /ScopeDenied/);

    // Verify fail-open 1-shot retry when gateway rejects tools payload with HTTP 400
    capturedBodies.length = 0;
    rejectToolsMode = true;
    const pdeDirect = createPreDeliveryEvaluator({
      baseUrl: `http://127.0.0.1:${port}/v1`,
      apiKey: "test-key",
      modelId: "claude-haiku-5-5",
    });
    const fallbackOut = await pdeDirect({
      question: "When did the launch happen?",
      draftText: "\\boxed{2022-11-05} [doc_unread_gold#L1-L1]",
      surfacedWikiLeads: [],
      surfacedCandidates: [],
      verifiedReadExcerpts: [{ doc_id: "doc_unread_gold", title: "S2", excerpt: "L1: The launch happened 5 Nov 2022." }],
      remainingWallMs: 90_000,
      verifierTools: {
        readDocLines: () => "L1: text",
      },
    });
    assert.equal(capturedBodies.length, 2, "Should fallback to 1-shot without tools after HTTP 400");
    assert.equal(fallbackOut.verdict, "REVISE");
  } finally {
    server.close();
    rig.cleanup();
  }
});
