/**
 * W14 Module M3 Unit & Integration Tests:
 * 1. `PRODUCTION_AUTONOMOUS_CONFIG` + `useAutonomousW14: true` exposes strictly
 *    `["read", "bm25_search", "read_node", "compute_helper"]` (`0` SlotGraph/reflection tools,
 *    `0` skills overhead, `AGENTS.md` staged & loaded, `0` JEV semantic exit verifier checks).
 * 2. Default `<15s` gentle wrap-up never locks out `read` / `read_node` / `compute_helper`,
 *    appending `<15s` time notice while gating only brand-new `bm25_search` with `>=1` receipt.
 * 3. `ProvenanceGuard` is off by default on Turn-0 proper-noun queries.
 * 4. `read_node` emits exact 1-based `doc_cite=[doc_id#Lstart-Lend]`; `[doc_id#Lstart-Lend]`
 *    passes `agent_before_settle` + `Gate (b)`, while unread doc line citations trigger repair.
 * 5. `bm25_search` accepts `confirmed_facts`, `missing_gaps`, and `superseded_or_reopened`
 *    (incrementing `reopenedSlotCount` on follow-up searches); deleted `verifier-top1-unread-check`
 *    and `verifier-boxed-contradiction-repair` allow clean settlement.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  ModelRuntime,
  type ExtensionAPI,
  type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import {
  createAssistantMessageEventStream,
  type AssistantMessage,
  type ClassifierApi,
  type ClassifierModel,
  type ToolCall,
} from "../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import {
  createRetrievalHarnessExtension,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import { evaluateTrajectoryAndReceiptGate } from "../eval/gates/b-trajectory-and-receipt-gate.ts";
import { createRetrievalAgentSession } from "../session-runner.ts";
import { resolveHarnessFeatureFlags, type NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import { compactContextMessages, RevocableBeliefLedger } from "../src/harness/state-and-compaction.ts";
import { PRODUCTION_AUTONOMOUS_CONFIG } from "../src/harness/runtime-config.ts";
import { classifyTurn0QueryComplexity } from "../src/harness/dynamic-routing.ts";
import { resolveRuntimeEnv } from "../src/shared/effective-config.ts";
import {
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
  type PreDeliveryEvaluatorInput,
} from "../src/harness/auxiliary-verifiers.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

const __dirname = path.dirname(new URL(import.meta.url).pathname);
const SKELETON_ROOT = path.resolve(__dirname, "..");

function createM3Rig(
  docs: NormalizedCorpusDoc[],
  extraOpts: Partial<RetrievalHarnessExtensionOptions> = {},
) {
  const store = new ByteExactSpatialStore(docs, { corpusVersion: "snap_w14_m3_unit" });
  const handlers = new Map<string, Array<(...args: any[]) => Promise<any>>>();
  const tools = new Map<string, ToolDefinition<any, any>>();
  const thinkingLevelChanges: string[] = [];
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
    setThinkingLevel(level: string) {
      thinkingLevelChanges.push(level);
    },
  } as unknown as ExtensionAPI;

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-w14-m3-rig-"));
  createRetrievalHarnessExtension({
    flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS", {
      ...PRODUCTION_AUTONOMOUS_CONFIG.flagOverrides,
    }),
    enableSlotGraphFsm: false,
    store,
    ...extraOpts,
    onRuntimeCreated: (h) => {
      runtime = h;
    },
  })(fakePi);

  const fakeCtx = {
    cwd: workDir,
    signal: undefined,
    getContextUsage: () => ({ tokens: 600 }),
    isIdle: () => true,
  };
  return {
    store,
    handlers,
    tools,
    thinkingLevelChanges,
    runtime,
    workDir,
    fakeCtx,
    cleanup() {
      runtime.spillDir.cleanup();
      fs.rmSync(workDir, { recursive: true, force: true });
    },
  };
}

test("[W14.M3.1] PRODUCTION_AUTONOMOUS_CONFIG removes bureaucracy, loads clean AGENTS.md, and disables JEV exit veto", async () => {
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.useSlotGraphFsm, false);
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.enableJevSemanticVerifier, false);
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.enableProvenanceGuard, false);
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.enableLegacyWrapUpBlock, false);
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.disableLocalWindow, true);
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.inlineSearchPreviewHits, 20);
  assert.equal(PRODUCTION_AUTONOMOUS_CONFIG.readBatchSize, 8);

  const agentsText = fs.readFileSync(path.join(SKELETON_ROOT, "AGENTS.md"), "utf-8");
  assert.equal(/[\u4e00-\u9fff\u3400-\u4dbf]/.test(agentsText), false, "AGENTS.md must be 100% English");
  assert.equal(
    /\b(?:musique|wixqa|longmemeval_s|enterpriserag_bench)\b/i.test(agentsText),
    false,
    "AGENTS.md must not hardcode benchmark names",
  );

  // Conflict guard rejects combining presets
  await assert.rejects(
    createRetrievalAgentSession({ useFlagshipW5: true, useAutonomousW14: true, quiet: true }),
    /\[ConfigConflict\]/,
  );

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-w14-m3-session-"));
  let runtime: ModelRuntime | undefined;
  let jevClassifyCount = 0;

  try {
    runtime = await ModelRuntime.create({
      authPath: path.join(tmpDir, "auth.json"),
      modelsPath: null,
      allowModelNetwork: false,
      refreshOnCreate: false,
    });

    let turn = 0;
    let capturedSystemPrompt = "";
    runtime.registerProvider("mock-m3", {
      name: "Mock M3 Provider",
      baseUrl: "http://127.0.0.1:0",
      apiKey: "mock-m3-key",
      api: "mock-m3-api",
      authHeader: false,
      models: [
        {
          id: "mock-m3-v1",
          name: "Mock M3 V1",
          api: "mock-m3-api",
          reasoning: false,
          input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 32_000,
          maxTokens: 2048,
        },
      ],
      streamSimple: (model, ctx) => {
        const stream = createAssistantMessageEventStream();
        turn += 1;
        const currentTurn = turn;
        const ctxAny = ctx as {
          systemPrompt?: string;
          messages?: Array<{ role?: string; content?: unknown }>;
        };
        if (typeof ctxAny.systemPrompt === "string" && ctxAny.systemPrompt.length > 0) {
          capturedSystemPrompt = ctxAny.systemPrompt;
        } else if (Array.isArray(ctxAny.messages)) {
          const sysMsg = ctxAny.messages.find((m) => m.role === "system");
          if (sysMsg && typeof sysMsg.content === "string" && sysMsg.content.length > 0) {
            capturedSystemPrompt = sysMsg.content;
          }
        }
        queueMicrotask(() => {
          const baseUsage = {
            input: 100,
            output: 30,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: 130,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          };
          if (currentTurn === 1) {
            const call: ToolCall = {
              type: "toolCall",
              id: "tc_m3_read",
              name: "read_node",
              arguments: {
                reason: "Read INC-42 evidence",
                action: "READ_SECTION_SUBTREE",
                doc_id: "DOC_INC_42",
              },
            };
            const msg: AssistantMessage = {
              role: "assistant",
              content: [call],
              api: model.api,
              provider: model.provider,
              model: model.id,
              usage: baseUsage,
              stopReason: "toolUse",
              timestamp: Date.now(),
            };
            stream.push({ type: "start", partial: msg });
            stream.push({ type: "toolcall_start", contentIndex: 0, partial: msg });
            stream.push({ type: "toolcall_end", contentIndex: 0, toolCall: call, partial: msg });
            stream.push({ type: "done", reason: "toolUse", message: msg });
            stream.end(msg);
            return;
          }
          const draft = "INC-42 root cause was Connection Pool Mutex Deadlock [DOC_INC_42#L1-L5]. \\boxed{Mutex Deadlock}";
          const msg: AssistantMessage = {
            role: "assistant",
            content: [{ type: "text", text: draft }],
            api: model.api,
            provider: model.provider,
            model: model.id,
            usage: baseUsage,
            stopReason: "stop",
            timestamp: Date.now(),
          };
          stream.push({ type: "start", partial: msg });
          stream.push({ type: "text_start", contentIndex: 0, partial: msg });
          stream.push({ type: "text_delta", contentIndex: 0, delta: draft, partial: msg });
          stream.push({ type: "text_end", contentIndex: 0, content: draft, partial: msg });
          stream.push({ type: "done", reason: "stop", message: msg });
          stream.end(msg);
        });
        return stream;
      },
    });

    const mockJevRuntime = {
      async classify() {
        jevClassifyCount += 1;
        return {
          stopReason: "stop" as const,
          answers: { faithfulness: { type: "bool" as const, probability: 0.05 } },
        };
      },
    } as unknown as ModelRuntime;
    const mockJevModel = { id: "jev-mock-blocked" } as ClassifierModel<ClassifierApi>;

    const systemCaptorExtension = (pi: ExtensionAPI) => {
      pi.on("context_with_system", (ev) => {
        const first = ev.messages[0] as { role?: string; content?: unknown; sections?: Record<string, unknown> } | undefined;
        if (first?.role === "system") {
          if (typeof first.content === "string" && first.content.length > 0) {
            capturedSystemPrompt = first.content;
          } else if (first.sections && !capturedSystemPrompt) {
            const vals = Object.values(first.sections).filter((v): v is string => typeof v === "string");
            if (vals.length > 0) {
              capturedSystemPrompt = vals.join("\n\n");
            }
          }
        }
      });
    };

    const assembled = await createRetrievalAgentSession({
      useAutonomousW14: true,
      enableJevClassifier: true,
      blindSandboxMode: true,
      modelRuntime: runtime,
      model: runtime.getModel("mock-m3", "mock-m3-v1"),
      jevRuntime: mockJevRuntime,
      jevModel: mockJevModel,
      extraExtensionFactories: [systemCaptorExtension],
      quiet: true,
    });
    try {
      assert.deepEqual(assembled.activeTools, ["read", "bm25_search", "read_node", "compute_helper"]);
      assert.deepEqual(assembled.loadedSkills, []);
      assert.ok(assembled.sandboxDir);
      assert.equal(fs.existsSync(path.join(assembled.sandboxDir, "AGENTS.md")), true);

      await assembled.session.prompt("What caused INC-42?");
      assert.equal(turn, 2, "Should settle cleanly in 2 turns without JEV veto");
      assert.equal(assembled.runtime.telemetry.semanticVerifierChecks, 0);
      assert.equal(assembled.runtime.telemetry.semanticVerifierRejections, 0);
      assert.equal(jevClassifyCount, 0, "Online JEV exit classifier must NOT be invoked in useAutonomousW14");
      assert.match(capturedSystemPrompt, /6-Stage Investigation Workflow/);
      assert.match(capturedSystemPrompt, /Inline Compact Batch Preview & Batch Read/);
      assert.match(capturedSystemPrompt, /Pre-Delivery Rubric Check/);
      assert.equal(capturedSystemPrompt.includes("update_slot_graph"), false);
      assert.equal(capturedSystemPrompt.includes("submit_reflection"), false);
    } finally {
      assembled.session.dispose();
      assembled.runtime.spillDir.cleanup();
      if (assembled.sandboxDir) {
        fs.rmSync(assembled.sandboxDir, { recursive: true, force: true });
      }
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[W14.M3.2] Default <15s gentle wrap-up never blocks read/read_node/compute_helper, and ProvenanceGuard is off by default", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "herb",
      doc_id: "doc_alpha",
      source_uri: "herb://doc_alpha",
      doc_type: "MARKDOWN",
      title: "Alpha",
      raw_utf8_text: "Line 1 header\nLine 2 REV-42 deployed on 2026-01-10.\nLine 3 stable.",
    },
    {
      benchmark_id: "herb",
      doc_id: "doc_beta",
      source_uri: "herb://doc_beta",
      doc_type: "MARKDOWN",
      title: "Beta",
      raw_utf8_text: "Secondary notes mentioning Jay-Z tracklist and Orion.",
    },
    {
      benchmark_id: "herb",
      doc_id: "doc_gamma",
      source_uri: "herb://doc_gamma",
      doc_type: "MARKDOWN",
      title: "Gamma",
      raw_utf8_text: "Third doc note.",
    },
    {
      benchmark_id: "herb",
      doc_id: "doc_delta",
      source_uri: "herb://doc_delta",
      doc_type: "MARKDOWN",
      title: "Delta",
      raw_utf8_text: "Fourth doc note.",
    },
    {
      benchmark_id: "herb",
      doc_id: "doc_epsilon",
      source_uri: "herb://doc_epsilon",
      doc_type: "MARKDOWN",
      title: "Epsilon",
      raw_utf8_text: "Fifth doc note.",
    },
    {
      benchmark_id: "herb",
      doc_id: "doc_zeta",
      source_uri: "herb://doc_zeta",
      doc_type: "MARKDOWN",
      title: "Zeta",
      raw_utf8_text: "Sixth doc note.",
    },
  ];
  const rig = createM3Rig(docs, {
    budgetOverrides: { max_wall_clock_ms: 210_000 },
  });
  try {
    const startHook = rig.handlers.get("before_agent_start")![0]!;
    await startHook(
      { type: "before_agent_start", messageType: "user", prompt: "What does the song by the performer talk about?", systemPrompt: "sys" },
      rig.fakeCtx,
    );

    // 1. Turn-0 proper-noun query ("Jay-Z", "REV-42") is NOT blocked when enableProvenanceGuard defaults off
    const toolCallHook = rig.handlers.get("tool_call")![0]!;
    const turn0SearchGate = await toolCallHook(
      {
        toolName: "bm25_search",
        input: {
          reason: "Search proper noun bridge freely",
          sub_queries: [
            {
              qi_id: "q1",
              target_slot_id: "s1",
              qi_text: "Jay-Z REV-42",
              conditions: [{ condition_id: "c1", strictness_tier: "MODERATE", lexical_chunk_query: "Jay-Z REV-42" }],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(turn0SearchGate, undefined);

    const readTool = rig.tools.get("read_node")!;
    const computeTool = rig.tools.get("compute_helper")!;
    await readTool.execute("tc_r1", { action: "READ_SECTION_SUBTREE", doc_id: "doc_alpha" }, undefined, undefined, rig.fakeCtx as any);

    // 2. At 50s remaining & 30s remaining (legacy 58s/42s window), ALL tools remain unblocked!
    for (const remainingMs of [50_000, 30_000]) {
      rig.runtime.budget.ledger.elapsed_wall_clock_ms = 210_000 - remainingMs;
      for (const toolName of ["bm25_search", "read", "read_node", "compute_helper"]) {
        const res = await toolCallHook(
          {
            toolName,
            input:
              toolName === "read"
                ? { path: "search_results/srch_1.md" }
                : toolName === "read_node"
                  ? { action: "READ_SECTION_SUBTREE", doc_id: "doc_beta" }
                  : toolName === "bm25_search"
                    ? {
                        reason: "Check time gate",
                        sub_queries: [
                          {
                            qi_id: "q_t",
                            target_slot_id: "s1",
                            qi_text: `probe_${remainingMs}`,
                            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: `probe_${remainingMs}` }],
                          },
                        ],
                      }
                    : { op: "eval_math", expression: "1 + 1" },
          },
          rig.fakeCtx,
        );
        assert.equal(res?.block, undefined, `${toolName} must NOT block with ${remainingMs}ms left`);
      }
    }

    // At 30s remaining (<40s, >=25s), read_node & compute_helper emit ~30s synthesis headroom notice cleanly
    rig.runtime.budget.ledger.elapsed_wall_clock_ms = 210_000 - 30_000;
    const headroomReadOut = await readTool.execute(
      "tc_r_30s",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_beta" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    assert.match(String(headroomReadOut.content[0]!.text), /\[Time Notice: ~30s remaining/);

    const headroomCalcOut = await computeTool.execute(
      "tc_c_30s",
      { op: "eval_math", expression: "2 + 2" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    assert.match(String(headroomCalcOut.content[0]!.text), /\[Time Notice: ~30s remaining/);

    // 3. At 20s and 10s remaining (<25s): read / read_node / compute_helper remain UNBLOCKED and emit <25s notice; only new bm25_search is wrapped up
    for (const remainingMs of [20_000, 10_000]) {
      rig.runtime.budget.ledger.elapsed_wall_clock_ms = 210_000 - remainingMs;
      for (const toolName of ["read", "read_node", "compute_helper"]) {
        const res = await toolCallHook(
          {
            toolName,
            input:
              toolName === "read"
                ? { path: "search_results/srch_1.md" }
                : toolName === "read_node"
                  ? { action: "READ_SECTION_SUBTREE", doc_id: "doc_beta" }
                  : { op: "eval_math", expression: "2 + 3" },
          },
          rig.fakeCtx,
        );
        assert.equal(res?.block, undefined, `${toolName} must remain unblocked at ${remainingMs}ms left`);
      }
    }

    const lateReadOut = await readTool.execute(
      "tc_r_late",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_beta" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    assert.match(String(lateReadOut.content[0]!.text), /\[Time Notice: <25s remaining/);

    const lateCalcOut = await computeTool.execute(
      "tc_c_late",
      { op: "eval_math", expression: "2 + 3" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    assert.match(String(lateCalcOut.content[0]!.text), /\[Time Notice: <25s remaining/);

    const lateSearchRes = await toolCallHook(
      {
        toolName: "bm25_search",
        input: {
          reason: "Late new search",
          sub_queries: [
            {
              qi_id: "q_late",
              target_slot_id: "s1",
              qi_text: "late unique query",
              conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "late unique query" }],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(lateSearchRes?.block, true);
    assert.match(String(lateSearchRes?.reason), /\[Gentle Wrap-Up \(<25s remaining\)\]/);

    // 4. Once >=6 ReadReceipts exist and <=14s remain (10s left), read_node/read trigger Emergency Synthesis Floor while compute_helper stays unblocked
    for (const fillDocId of ["doc_gamma", "doc_delta", "doc_epsilon", "doc_zeta"]) {
      await readTool.execute(
        `tc_r_fill_${fillDocId}`,
        { action: "READ_SECTION_SUBTREE", doc_id: fillDocId },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
    }
    assert.ok(rig.store.getIssuedReceipts().length >= 6);
    rig.runtime.budget.ledger.elapsed_wall_clock_ms = 210_000 - 10_000;
    const emergencyReadRes = await toolCallHook(
      {
        toolName: "read_node",
        input: { action: "READ_SECTION_SUBTREE", doc_id: "doc_beta" },
      },
      rig.fakeCtx,
    );
    assert.equal(emergencyReadRes?.block, true);
    assert.match(String(emergencyReadRes?.reason), /\[Emergency Synthesis Floor \(<14s remaining\)\]/);
    const lateComputeAfter6 = await toolCallHook(
      {
        toolName: "compute_helper",
        input: { op: "eval_math", expression: "3 + 4" },
      },
      rig.fakeCtx,
    );
    assert.equal(lateComputeAfter6?.block, undefined);
  } finally {
    rig.cleanup();
  }
});

test("[W14.M3.3] Exact 1-based doc_cite=[doc#L1-L3], bm25_search reopened telemetry, and removal of Top1/Boxed contradiction traps", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "conv-1__session_1",
      source_uri: "locomo://c1/s1",
      doc_type: "MARKDOWN",
      title: "Session 1",
      raw_utf8_text: "Line one context\nLine two detail: novella is not mentioned here.\nLine three notes: Alice works as a baker.\nLine four closing.",
    },
    {
      benchmark_id: "locomo",
      doc_id: "conv-1__session_2",
      source_uri: "locomo://c1/s2",
      doc_type: "MARKDOWN",
      title: "Session 2",
      raw_utf8_text: "Session 2 update: screenplay is sci-fi and Alice moved to Denver.",
    },
  ];
  const rig = createM3Rig(docs);
  try {
    const startHook = rig.handlers.get("before_agent_start")![0]!;
    await startHook(
      { type: "before_agent_start", messageType: "user", prompt: "What genre and city?", systemPrompt: "sys" },
      rig.fakeCtx,
    );

    const searchTool = rig.tools.get("bm25_search")!;
    const readTool = rig.tools.get("read_node")!;
    const settleHook = rig.handlers.get("agent_before_settle")![0]!;

    // 1. Initial search -> Session 1 is Rank #1, Session 2 is Rank #2
    await searchTool.execute(
      "tc_s1",
      {
        reason: "Find genre and city",
        confirmed_facts: ["checking session records"],
        missing_gaps: ["genre", "city"],
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "?ans",
            qi_text: "screenplay Alice",
            conditions: [{ condition_id: "c1", strictness_tier: "MODERATE", lexical_chunk_query: "screenplay Alice" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );

    // 2. Follow-up search with superseded_or_reopened increments reopenedSlotCount
    await searchTool.execute(
      "tc_s2",
      {
        reason: "Check updated city in Session 2",
        confirmed_facts: ["Session 1 older"],
        missing_gaps: ["latest move"],
        superseded_or_reopened: ["Alice residence updated in Session 2"],
        sub_queries: [
          {
            qi_id: "q2",
            target_slot_id: "?ans",
            qi_text: "Denver moved update",
            conditions: [{ condition_id: "c2", strictness_tier: "MODERATE", lexical_chunk_query: "Denver moved" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    assert.equal(rig.runtime.telemetry.reopenedSlotCount, 1);

    // 3. Read ONLY Rank #2 (`conv-1__session_2`), leaving Rank #1 (`conv-1__session_1`) unread
    const r2 = await readTool.execute(
      "tc_r2",
      { action: "READ_SECTION_SUBTREE", doc_id: "conv-1__session_2" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const r2Text = String(r2.content[0]!.text);
    const r2Rcpt = (r2.details as any).receipts[0];
    assert.match(r2Text, /doc_cite=\[conv-1__session_2#L1-L1\]/);

    // 4. Contrasting draft + single-doc read settles cleanly (deleted verifier-top1-unread-check & verifier-boxed-contradiction-repair)
    const contrastingDraft =
      "Session 1 has no mention of any novella, while Session 2 states the screenplay is sci-fi and Alice moved to Denver [conv-1__session_2#L1-L1]. \\boxed{Denver}";
    const settlePass = await settleHook(
      {
        outcome: "completed",
        context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: contrastingDraft }] }] },
      },
      rig.fakeCtx,
    );
    assert.equal(settlePass, undefined);

    // 5. Evaluate Gate (b) compatibility with [doc_id#L1-L1]
    const gateB = evaluateTrajectoryAndReceiptGate({
      schema_version: "1.5.0",
      benchmark_id: "locomo",
      corpus_version: rig.runtime.store.corpusVersion,
      stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
      lexical_profile: "adaptive_hybrid",
      snapshot_dir: rig.workDir,
      query_id: "q_m3_doc_cite",
      eval_track: "ACCURACY_EXACT",
      question: "Where did Alice move?",
      final_answer_text: contrastingDraft,
      wall_clock_ms: 120,
      aborted_or_timed_out: false,
      turn_count: 3,
      budget_ledger: rig.runtime.budget.ledger,
      telemetry: rig.runtime.telemetry,
      issued_receipts: [r2Rcpt],
      messages_summary: [],
    });
    assert.equal(gateB.passed, true, `Expected Gate (b) pass, got: ${gateB.violation_reasons.join(",")}`);

    // 6. Citing an unread document [conv-1__session_1#L1-L4] triggers verifier-receipt-repair
    const settleUnread = await settleHook(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            {
              role: "assistant",
              content: [{ type: "text", text: "Alice is a baker [conv-1__session_1#L1-L4]. \\boxed{baker}" }],
            },
          ],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(settleUnread?.continue, true);
    assert.equal(settleUnread?.entries?.[0]?.customType, "verifier-receipt-repair");

    // Verify middle line numbers when reading a middle chunk of a multiline doc
    const multiLines: NormalizedCorpusDoc[] = [
      {
        benchmark_id: "herb",
        doc_id: "multi_line_doc",
        source_uri: "herb://ml",
        doc_type: "MARKDOWN",
        title: "Multi",
        raw_utf8_text: "# Top\nalpha line\nbeta line\n\n## Sec Two\ngamma line 5\ndelta line 6\n",
      },
    ];
    const mlRig = createM3Rig(multiLines);
    try {
      const mlDoc = mlRig.store.getDocument("multi_line_doc")!;
      const targetChunk = mlDoc.chunks[mlDoc.chunks.length - 1]!.chunk;
      const mlRead = await mlRig.tools.get("read_node")!.execute(
        "tc_ml",
        { action: "READ_CHUNK", doc_id: "multi_line_doc", chunk_id: targetChunk.chunk_id },
        undefined,
        undefined,
        mlRig.fakeCtx as any,
      );
      assert.match(String(mlRead.content[0]!.text), /doc_cite=\[multi_line_doc#L5-L7\]/);
    } finally {
      mlRig.cleanup();
    }
  } finally {
    rig.cleanup();
  }
});

test("[W14.M3.4] Independent Pre-Delivery Evaluator catches missed Rank #1 unread doc (max 1 round, 0 JEV, 0 abstention coercion) & respects time/single-doc skips", async () => {
  const twoDocs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "memoryagentbench",
      doc_id: "doc_ep_70",
      source_uri: "mab://ep_70",
      doc_type: "MARKDOWN",
      title: "Episode 70 Later Update",
      raw_utf8_text: "Zamperini education update: Zamperini education university is University of Dublin (later supersedes USC).",
    },
    {
      benchmark_id: "memoryagentbench",
      doc_id: "doc_ep_51",
      source_uri: "mab://ep_51",
      doc_type: "MARKDOWN",
      title: "Episode 51 Earlier Record",
      raw_utf8_text: "Earlier note: Zamperini university was USC.",
    },
  ];

  let capturedInput: PreDeliveryEvaluatorInput | undefined;
  let evalCallCount = 0;
  const rigA = createM3Rig(twoDocs, {
    budgetOverrides: { max_wall_clock_ms: 210_000 },
    enablePreDeliveryEvaluator: true,
    preDeliveryEvaluatorFn: (input) => {
      evalCallCount += 1;
      capturedInput = input;
      return {
        verdict: "REVISE",
        rationale: "Rank #1 unread document doc_ep_70 plausibly updates upstream education.",
        actionableGuidance: "Read unread Rank #1 doc_ep_70 to check later updates.",
        targetDocIds: ["doc_ep_70"],
        usage: { inputTokens: 400, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 60 },
      };
    },
  });

  try {
    const startHook = rigA.handlers.get("before_agent_start")![0]!;
    const settleHook = rigA.handlers.get("agent_before_settle")![0]!;
    await startHook(
      { type: "before_agent_start", messageType: "user", prompt: "Where did Zamperini receive education?", systemPrompt: "sys" },
      rigA.fakeCtx,
    );

    const searchTool = rigA.tools.get("bm25_search")!;
    const readTool = rigA.tools.get("read_node")!;
    await searchTool.execute(
      "tc_s1",
      {
        reason: "Find Zamperini education record",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "edu",
            qi_text: "Zamperini education university",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Zamperini education university" }],
          },
        ],
      },
      undefined,
      undefined,
      rigA.fakeCtx as any,
    );
    await readTool.execute("tc_r_51", { action: "READ_SECTION_SUBTREE", doc_id: "doc_ep_51" }, undefined, undefined, rigA.fakeCtx as any);

    const draft1 = "Education institution is USC [doc_ep_51#L1-L1]. \\boxed{USC}";
    const settle1 = await settleHook(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft1 }] }] } },
      rigA.fakeCtx,
    );
    assert.equal(settle1?.continue, true);
    assert.equal(settle1?.entries?.[0]?.customType, "pre-delivery-rubric-repair");
    const repairText = String(settle1?.entries?.[0]?.content ?? "");
    assert.match(repairText, /doc_ep_70/);
    assert.equal(/Insufficient evidence/i.test(repairText), false, "Must NOT coerce abstention");

    assert.equal(evalCallCount, 1);
    assert.equal(rigA.runtime.telemetry.preDeliveryEvaluatorChecks, 1);
    assert.equal(rigA.runtime.telemetry.preDeliveryEvaluatorRevisions, 1);
    assert.equal(rigA.runtime.telemetry.semanticVerifierChecks, 0);
    assert.ok(rigA.runtime.budget.ledger.used_llm_input_tokens >= 400);
    assert.ok(rigA.runtime.budget.ledger.used_llm_output_tokens >= 60);

    const cand70 = capturedInput?.surfacedCandidates.find((c) => c.doc_id === "doc_ep_70");
    const cand51 = capturedInput?.surfacedCandidates.find((c) => c.doc_id === "doc_ep_51");
    assert.equal(cand70?.best_rank, 1);
    assert.equal(cand70?.is_read, false);
    assert.equal(cand51?.is_read, true);
    const exc51 = capturedInput?.verifiedReadExcerpts.find((e) => e.doc_id === "doc_ep_51");
    assert.ok(exc51);
    assert.equal(exc51?.full_doc_read, true);
    assert.ok((exc51?.read_bytes ?? 0) > 0);
    assert.equal(exc51?.total_bytes, twoDocs[1] ? Buffer.byteLength(twoDocs[1].raw_utf8_text, "utf-8") : undefined);

    // Read doc_ep_70 and settle cleanly — evaluator must NOT fire a 2nd time
    await readTool.execute("tc_r_70", { action: "READ_SECTION_SUBTREE", doc_id: "doc_ep_70" }, undefined, undefined, rigA.fakeCtx as any);
    const draft2 = "Episode 70 supersedes USC with University of Dublin [doc_ep_70#L1-L1]. \\boxed{University of Dublin}";
    const settle2 = await settleHook(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft2 }] }] } },
      rigA.fakeCtx,
    );
    assert.equal(settle2, undefined);
    assert.equal(evalCallCount, 1);
    assert.equal(rigA.runtime.telemetry.preDeliveryEvaluatorChecks, 1);
  } finally {
    rigA.cleanup();
  }

  // Case B: Low remaining wall clock (<48s on 210s budget) skips evaluator cleanly
  let lowWallCalls = 0;
  const rigB = createM3Rig(twoDocs, {
    budgetOverrides: { max_wall_clock_ms: 210_000 },
    enablePreDeliveryEvaluator: true,
    preDeliveryEvaluatorFn: () => {
      lowWallCalls += 1;
      return { verdict: "REVISE", actionableGuidance: "Should not run" };
    },
  });
  try {
    await rigB.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Where did Zamperini study?", systemPrompt: "sys" },
      rigB.fakeCtx,
    );
    await rigB.tools.get("bm25_search")!.execute(
      "tc_sb",
      { reason: "search", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "Zamperini", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Zamperini" }] }] },
      undefined,
      undefined,
      rigB.fakeCtx as any,
    );
    await rigB.tools.get("read_node")!.execute("tc_rb", { action: "READ_SECTION_SUBTREE", doc_id: "doc_ep_51" }, undefined, undefined, rigB.fakeCtx as any);
    rigB.runtime.budget.ledger.elapsed_wall_clock_ms = 210_000 - 40_000;
    const settleB = await rigB.handlers.get("agent_before_settle")![0]!(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Answer [doc_ep_51#L1-L1]. \\boxed{USC}" }] }] } },
      rigB.fakeCtx,
    );
    assert.equal(settleB, undefined);
    assert.equal(lowWallCalls, 0);
    assert.equal(rigB.runtime.telemetry.preDeliveryEvaluatorChecks, 0);
  } finally {
    rigB.cleanup();
  }

  // Case C: Single-doc corpus fully read (0 unread candidates, 0 wiki leads) fast-passes without calling evaluator
  let singleDocCalls = 0;
  const rigC = createM3Rig([twoDocs[0]!], {
    budgetOverrides: { max_wall_clock_ms: 210_000 },
    enablePreDeliveryEvaluator: true,
    preDeliveryEvaluatorFn: () => {
      singleDocCalls += 1;
      return { verdict: "PASS" };
    },
  });
  try {
    await rigC.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Where did Zamperini study?", systemPrompt: "sys" },
      rigC.fakeCtx,
    );
    await rigC.tools.get("bm25_search")!.execute(
      "tc_sc",
      { reason: "search", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "Zamperini", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Zamperini" }] }] },
      undefined,
      undefined,
      rigC.fakeCtx as any,
    );
    await rigC.tools.get("read_node")!.execute("tc_rc", { action: "READ_SECTION_SUBTREE", doc_id: "doc_ep_70" }, undefined, undefined, rigC.fakeCtx as any);
    const settleC = await rigC.handlers.get("agent_before_settle")![0]!(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "University of Dublin [doc_ep_70#L1-L1]. \\boxed{University of Dublin}" }] }] } },
      rigC.fakeCtx,
    );
    assert.equal(settleC, undefined);
    assert.equal(singleDocCalls, 0);
    assert.equal(rigC.runtime.telemetry.preDeliveryEvaluatorChecks, 0);
  } finally {
    rigC.cleanup();
  }
});

test("[W17.H1] PreDeliveryEvaluator prioritizes deep cited lines (>1,500B) ahead of wiki cards and repairs escaped abstention box", async () => {
  const paddingLines = Array.from({ length: 18 }, (_, i) => `[D22:${i + 1}] Small talk filler line number ${i + 1} with extra padding words so byte offset exceeds 1500 cleanly.`).join("\n");
  const deepDocText = `${paddingLines}\n[D22:19] [Nate] I watched "Little Women" recently and loved it!\n[D22:20] [Joanna] Sounds great!`;
  const deepDocs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "conv_42__session_22",
      source_uri: "locomo://42/22",
      doc_type: "AI_CONVERSATION",
      title: "Session 22",
      raw_utf8_text: deepDocText,
    },
    {
      benchmark_id: "locomo",
      doc_id: "conv_42__session_10",
      source_uri: "locomo://42/10",
      doc_type: "AI_CONVERSATION",
      title: "Session 10 Unread Candidate",
      raw_utf8_text: "Joanna discussed reading and Little Women mention in passing.",
    },
    {
      benchmark_id: "locomo",
      doc_id: "wiki_entity::conv_42_joanna",
      source_uri: "w14://wiki/joanna",
      doc_type: "MARKDOWN",
      title: "[Entity Wiki] Joanna",
      raw_utf8_text: "# Joanna\n" + "Filler biography line. ".repeat(120),
      native_metadata: { doc_kind: "wiki_card" },
    },
  ];

  let capturedDeepInput: PreDeliveryEvaluatorInput | undefined;
  const rig = createM3Rig(deepDocs, {
    budgetOverrides: { max_wall_clock_ms: 210_000 },
    enablePreDeliveryEvaluator: true,
    preDeliveryEvaluatorFn: (input) => {
      capturedDeepInput = input;
      return { verdict: "PASS" };
    },
  });

  try {
    await rig.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "What movie did Joanna watch?", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    await rig.tools.get("bm25_search")!.execute(
      "tc_deep_s",
      { reason: "search", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "Little Women", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Little Women" }] }] },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    await rig.tools.get("read_node")!.execute("tc_deep_w", { action: "READ_SECTION_SUBTREE", doc_id: "wiki_entity::conv_42_joanna" }, undefined, undefined, rig.fakeCtx as any);
    await rig.tools.get("read_node")!.execute("tc_deep_p", { action: "READ_SECTION_SUBTREE", doc_id: "conv_42__session_22" }, undefined, undefined, rig.fakeCtx as any);

    const escapedDraft = "\\boxed{Insufficient\\ evidence}  Speaker mismatch. [conv_42__session_22#L19-L20]";
    const resEscape = await rig.handlers.get("agent_before_settle")![0]!(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: escapedDraft }] }] } },
      rig.fakeCtx,
    );
    assert.equal(resEscape?.continue, true);
    assert.equal(resEscape?.entries?.[0]?.customType, "verifier-escaped-abstention-box");

    const normalDraft = "\\boxed{Little Women} [conv_42__session_22#L19-L20]";
    const resEval = await rig.handlers.get("agent_before_settle")![0]!(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: normalDraft }] }] } },
      rig.fakeCtx,
    );
    assert.equal(resEval, undefined);
    assert.ok(capturedDeepInput);
    assert.equal(capturedDeepInput.verifiedReadExcerpts[0]?.doc_id, "conv_42__session_22", "Primary doc must precede wiki_card");
    const sessExc = capturedDeepInput.verifiedReadExcerpts[0]!;
    assert.match(sessExc.excerpt, /L19:.*Little Women/, "Deep cited line L19 (>1500B) must appear in evaluator excerpt");
  } finally {
    rig.cleanup();
  }
});

test("[W20] Inline Compact Batch Preview (K=20, readBatchSize=8) & stale inline folding preserve K=0 default", async () => {
  const manyDocs: NormalizedCorpusDoc[] = Array.from({ length: 24 }, (_, idx) => ({
    benchmark_id: "wixqa",
    doc_id: `doc_batch_${String(idx + 1).padStart(2, "0")}`,
    source_uri: `wixqa://doc/${idx + 1}`,
    doc_type: "MARKDOWN",
    title: `Service Billing Article ${idx + 1}`,
    raw_utf8_text: `Service billing discount tier ${idx + 1} applies to recurring membership plans.`,
  }));

  // 1. Default inlineSearchPreviewHits=0 retains pure file manifest behavior
  const rigDefault = createM3Rig(manyDocs, {
    inlineSearchPreviewHits: 0,
    backendOptions: { maxTotalHits: 24 },
  });
  try {
    const startRes0 = await rigDefault.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "membership discount", systemPrompt: "sys" },
      rigDefault.fakeCtx,
    );
    assert.match(String(startRes0?.systemPrompt ?? ""), /Pure File-Based Progressive Disclosure/);
    const srch0 = await rigDefault.tools.get("bm25_search")!.execute(
      "tc_default_srch",
      { reason: "default manifest", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "membership discount", top_k_per_condition: 24, conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "membership discount" }] }] },
      undefined,
      undefined,
      rigDefault.fakeCtx as any,
    );
    const out0 = String((srch0.content as Array<{ text?: string }>)[0]?.text ?? "");
    assert.match(out0, /\[Search File Manifest/);
    assert.equal(out0.includes("inline_batch_preview="), false);
  } finally {
    rigDefault.cleanup();
  }

  // 2. inlineSearchPreviewHits=20, readBatchSize=8 renders Top-20 compact cards inline + spills #21..#24
  const rigInline = createM3Rig(manyDocs, {
    inlineSearchPreviewHits: 20,
    readBatchSize: 8,
    backendOptions: { maxTotalHits: 24 },
  });
  try {
    const startRes = await rigInline.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "membership discount", systemPrompt: "sys" },
      rigInline.fakeCtx,
    );
    const sysText = String(startRes?.systemPrompt ?? "");
    assert.match(sysText, /Inline Compact Batch Preview & Batch Read/);
    assert.match(sysText, /up to 8 distinct docs per batch/);

    const srchRes = await rigInline.tools.get("bm25_search")!.execute(
      "tc_inline_srch",
      { reason: "batch preview", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "membership discount", top_k_per_condition: 24, conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "membership discount" }] }] },
      undefined,
      undefined,
      rigInline.fakeCtx as any,
    );
    const outText = String((srchRes.content as Array<{ text?: string }>)[0]?.text ?? "");
    assert.match(outText, /^\[bm25_search \| inline_batch_preview=Top-20\/24/);
    assert.match(outText, /\| section=doc_batch_01::/);
    assert.match(outText, /INSPECT_DOC_CARD/);
    assert.match(outText, /\[Inline Compact Batch Previews: Top 20 of 24 distinct docs\]/);
    assert.match(outText, /\[Overflow Pool: #21\.\.#24 \(4 more docs\) saved to .*srch_1\.md/);
    assert.match(outText, /do NOT call `read\(.*srch_1\.md\)` for #1\.\.#20/);
    assert.match(outText, /up to 8 docs at once/);
    assert.ok((srchRes.details as { search_buffer_path?: string }).search_buffer_path?.endsWith("srch_1.md"));

    // 3. Stale inline batch preview folding in compactContextMessages
    const ledger = new RevocableBeliefLedger();
    ledger.recordDocumentEvidence("doc_batch_01", "IRRELEVANT", "test probe");
    const fakeMsgs: any[] = [
      { role: "user", content: "q" },
      {
        role: "toolResult",
        toolName: "bm25_search",
        content: [{ type: "text", text: outText }],
        details: srchRes.details,
      },
      { role: "assistant", content: "reading" },
      { role: "toolResult", toolName: "read_node", content: [{ type: "text", text: "primary doc" }], details: { doc_id: "doc_batch_01" } },
      { role: "assistant", content: "step 2" },
      { role: "assistant", content: "step 3" },
      { role: "assistant", content: "step 4" },
      { role: "assistant", content: "step 5" },
      { role: "assistant", content: "step 6" },
    ];
    const compacted = compactContextMessages(fakeMsgs, ledger, {
      preserveRecentMessages: 6,
      enableJevPruning: false,
      enableSearchFolding: true,
    });
    const foldedText = String((compacted[1] as { content: Array<{ text?: string }> }).content[0]?.text ?? "");
    assert.match(foldedText, /^\[Stale Inline Batch Preview Folded:/);
    assert.match(foldedText, /srch_1\.md/);
    assert.equal(String((compacted[3] as { content: Array<{ text?: string }> }).content[0]?.text ?? ""), "primary doc");
  } finally {
    rigInline.cleanup();
  }
});

test("[v2.0] Pre-abstention unread Top-5 guard, abstention REVISE wording & 512-char inline preview", async () => {
  const longText = `${"Alpha evidence header. ".repeat(10)}${"middle context ".repeat(14)}Tail fact at offset 460: TargetEntity.`;
  assert.ok(longText.length > 430 && longText.length <= 512, `len=${longText.length}`);
  const docs: NormalizedCorpusDoc[] = [
    {
      doc_id: "doc_top1",
      title: "Top 1 Unread Record",
      raw_utf8_text: longText,
    },
    {
      doc_id: "doc_top2",
      title: "Top 2 Read Record",
      raw_utf8_text: "Partial background fact only.",
    },
  ];

  let evalCalls = 0;
  const rig = createM3Rig(docs, {
    budgetOverrides: { max_wall_clock_ms: 210_000 },
    inlineSearchPreviewHits: 20,
    readBatchSize: 8,
    enablePreDeliveryEvaluator: true,
    preDeliveryEvaluatorFn: () => {
      evalCalls += 1;
      return {
        verdict: "REVISE",
        rationale: "Read docs close via functional equivalence.",
        actionableGuidance: "Replace the abstention with \\boxed{TargetEntity}.",
        targetDocIds: [],
      };
    },
  });

  try {
    const startHook = rig.handlers.get("before_agent_start")![0]!;
    const settleHook = rig.handlers.get("agent_before_settle")![0]!;
    await startHook(
      { type: "before_agent_start", messageType: "user", prompt: "What is the target entity?", systemPrompt: "sys" },
      rig.fakeCtx,
    );

    const srchRes = await rig.tools.get("bm25_search")!.execute(
      "tc_s_prev512",
      {
        reason: "Check 512-char preview",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "t1",
            qi_text: "TargetEntity Alpha",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Alpha" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const outText = String((srchRes.content as Array<{ text?: string }>)[0]?.text ?? "");
    assert.ok(outText.includes("TargetEntity"), "512-char inline preview must not clip at 360");

    // Read only doc_top2 (if it was #2) or whichever single doc wasn't doc_top1, leaving an unread Top-5 candidate
    await rig.tools.get("read_node")!.execute(
      "tc_r_2",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_top2" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );

    // 1st abstention draft must trigger pre-abstention-unread-top5 BEFORE calling PreDeliveryEvaluator
    const settle1 = await settleHook(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "\\boxed{Insufficient evidence}" }] }] } },
      rig.fakeCtx,
    );
    assert.equal(settle1?.continue, true);
    assert.equal(settle1?.entries?.[0]?.customType, "pre-abstention-unread-top5");
    assert.match(String(settle1?.entries?.[0]?.content ?? ""), /doc_top1/);
    assert.equal(evalCalls, 0);

    // Read doc_top1 so all Top-5 docs are now read
    await rig.tools.get("read_node")!.execute(
      "tc_r_1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_top1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );

    // 2nd abstention draft reaches PreDeliveryEvaluator and emits abstention-aware guidance
    const settle2 = await settleHook(
      { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "\\boxed{Insufficient evidence}" }] }] } },
      rig.fakeCtx,
    );
    assert.equal(settle2?.continue, true);
    assert.equal(settle2?.entries?.[0]?.customType, "pre-delivery-rubric-repair");
    assert.match(String(settle2?.entries?.[0]?.content ?? ""), /Your draft abstained/);
    assert.match(String(settle2?.entries?.[0]?.content ?? ""), /already-read primary sources/i);
    assert.equal(evalCalls, 1);
  } finally {
    rig.cleanup();
  }
});

test("[V3.6.6-Exp1] Cross-search unread chunk dedup (A2) and pre-100K context folding (A4) clear dedup map cleanly", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "wixqa",
      doc_id: "doc_exp1_a",
      source_uri: "wixqa://exp1/a",
      doc_type: "MARKDOWN",
      title: "Token Rate Limiter Guide",
      raw_utf8_text: "# Section 1\nToken bucket burst capacity is 120 requests per minute across gateways.\n\n# Section 2\nFallback queue limit is 64 requests.",
    },
    {
      benchmark_id: "wixqa",
      doc_id: "doc_exp1_b",
      source_uri: "wixqa://exp1/b",
      doc_type: "MARKDOWN",
      title: "Gateway Retry Policy",
      raw_utf8_text: "Retries back off exponentially up to 3 attempts on HTTP 503 responses.",
    },
  ];

  const rig = createM3Rig(docs, {
    inlineSearchPreviewHits: 20,
    readBatchSize: 8,
    preservePrefixCache: true,
  });
  try {
    // 1. First search renders full preview for doc_exp1_a
    const s1 = await rig.tools.get("bm25_search")!.execute(
      "tc_exp1_s1",
      { reason: "search 1", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "token bucket gateway", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "token bucket gateway" }] }] },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const out1 = String((s1.content as Array<{ text?: string }>)[0]?.text ?? "");
    assert.match(out1, /doc=doc_exp1_a/);
    assert.match(out1, /Preview:/);

    // 2. Second search hitting same unread chunk renders 1-line Already Previewed notice
    const s2 = await rig.tools.get("bm25_search")!.execute(
      "tc_exp1_s2",
      { reason: "search 2", sub_queries: [{ qi_id: "q2", target_slot_id: "s2", qi_text: "burst capacity gateway", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "burst capacity gateway" }] }] },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const out2 = String((s2.content as Array<{ text?: string }>)[0]?.text ?? "");
    assert.match(out2, /\[Already Previewed in srch_1: doc_exp1_a#/);

    // 3. Turn-end telemetry below 72K never folds (preserves prefix cache)
    const contextHook = rig.handlers.get("context")![0]!;
    const turnEndHook = rig.handlers.get("turn_end")![0]!;
    await turnEndHook(
      { type: "turn_end", turnIndex: 1, message: { role: "assistant", usage: { input: 5, cacheRead: 40_000, cacheWrite: 5_000, output: 500 } } },
      rig.fakeCtx,
    );
    const msgs: any[] = [
      { role: "user", content: "q" },
      { role: "toolResult", toolName: "bm25_search", content: [{ type: "text", text: out1 }], details: s1.details },
      { role: "toolResult", toolName: "read_node", content: [{ type: "text", text: "A".repeat(2_500) }], details: { doc_id: "doc_old" } },
      { role: "toolResult", toolName: "bm25_search", content: [{ type: "text", text: out2 }], details: s2.details },
      { role: "assistant", content: [{ type: "text", text: "turn 2" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 3" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 4" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 5" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 6" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 7" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 8" }] },
    ];
    const noFold = await contextHook({ type: "context", messages: msgs }, rig.fakeCtx);
    assert.equal(noFold, undefined, "Below 72K tokens must not trigger cache-breaking fold");

    // 4. Turn-end >= 88K triggers Search-Only Epoch #1: folds stale bm25_search, leaves read_node (>2K chars) untouched
    await turnEndHook(
      { type: "turn_end", turnIndex: 2, message: { role: "assistant", usage: { input: 5, cacheRead: 74_000, cacheWrite: 14_000, output: 500 } } },
      rig.fakeCtx,
    );
    const folded = await contextHook({ type: "context", messages: msgs }, rig.fakeCtx);
    assert.ok(folded?.messages);
    const foldedSearchTxt = String(folded.messages[1].content[0].text);
    const preservedReadTxt = String(folded.messages[2].content[0].text);
    assert.match(foldedSearchTxt, /^\[Stale Inline Batch Preview Folded:/);
    assert.equal(preservedReadTxt, "A".repeat(2_500), "Search-Only epoch must leave read_node evidence intact");
    assert.equal(rig.runtime.telemetry.compactionEvents, 1);

    // 5. Next turn drops to 48K and appends 2 new messages (even pushing an un-frozen search at [4] past len-6).
    // Epoch-Frozen replay MUST keep [1] folded without unfolding AND avoid folding newly-slid messages!
    await turnEndHook(
      { type: "turn_end", turnIndex: 3, message: { role: "assistant", usage: { input: 5, cacheRead: 42_000, cacheWrite: 6_000, output: 400 } } },
      rig.fakeCtx,
    );
    const grownMsgs = [
      ...msgs.slice(0, 4),
      { role: "toolResult", toolName: "bm25_search", content: [{ type: "text", text: "[bm25_search | inline_batch_preview=Top-5/5]\n#1 later_doc" }] },
      ...msgs.slice(4),
      { role: "assistant", content: [{ type: "text", text: "turn 9" }] },
      { role: "assistant", content: [{ type: "text", text: "turn 10" }] },
    ];
    const replayed = await contextHook({ type: "context", messages: grownMsgs }, rig.fakeCtx);
    assert.ok(replayed?.messages);
    assert.equal(replayed.messages[1].content[0].text, foldedSearchTxt, "Frozen search must stay folded when post-fold tokens drop <72K");
    assert.equal(replayed.messages[2].content[0].text, "A".repeat(2_500), "read_node evidence must remain intact across replay");
    assert.match(String(replayed.messages[4].content[0].text), /^\[bm25_search \| inline_batch_preview=Top-5\/5\]/, "Non-epoch search crossing len-6 must stay cache-stable");
    assert.equal(rig.runtime.telemetry.compactionEvents, 1, "Zero extra compaction events during prefix replay");

    // Dedup map was cleared when srch_1 folded, so search 3 renders full preview again
    const s3 = await rig.tools.get("bm25_search")!.execute(
      "tc_exp1_s3",
      { reason: "search 3", sub_queries: [{ qi_id: "q3", target_slot_id: "s3", qi_text: "token bucket", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "token bucket" }] }] },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const out3 = String((s3.content as Array<{ text?: string }>)[0]?.text ?? "");
    assert.match(out3, /Preview:/);
    assert.equal(out3.includes("[Already Previewed in srch_1:"), false);
  } finally {
    rig.cleanup();
  }
});

test("[V3.6.7-S3] AR_DYNAMIC_SETTLE_ROUTING=1 routes easy vs hard sessions and forwards per-call effort", async () => {
  const docs: NormalizedCorpusDoc[] = Array.from({ length: 4 }, (_, i) => ({
    benchmark_id: "wixqa",
    doc_id: `doc_dyn_${i + 1}`,
    source_uri: `wixqa://dyn/${i + 1}`,
    doc_type: "MARKDOWN",
    title: `Service Quota Guide ${i + 1}`,
    raw_utf8_text: `Quota entry ${i + 1}: AlphaLimit=${100 + i} requests/sec.`,
  }));

  const prevDyn = process.env.AR_DYNAMIC_SETTLE_ROUTING;
  process.env.AR_DYNAMIC_SETTLE_ROUTING = "1";
  try {
    // 1. Easy session (1 search, 2 read primary docs, confident draft) -> low / easy_low
    const easyPdeLevels: Array<string | undefined> = [];
    const easyCfLevels: Array<string | undefined> = [];
    const easyRig = createM3Rig(docs, {
      budgetOverrides: { max_wall_clock_ms: 210_000 },
      inlineSearchPreviewHits: 20,
      readBatchSize: 8,
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: (input) => {
        easyPdeLevels.push(input.thinkingLevel);
        return { verdict: "PASS", rationale: "Grounded.", targetDocIds: [] };
      },
      cleanContextFinalizerFn: (input) => {
        easyCfLevels.push(input.thinkingLevel);
        return { text: "AlphaLimit is 100 requests/sec [doc_dyn_1#L1-L1]." };
      },
    });
    try {
      const startHook = easyRig.handlers.get("before_agent_start")![0]!;
      const settleHook = easyRig.handlers.get("agent_before_settle")![0]!;
      await startHook(
        { type: "before_agent_start", messageType: "user", prompt: "What is AlphaLimit?", systemPrompt: "sys" },
        easyRig.fakeCtx,
      );
      await easyRig.tools.get("bm25_search")!.execute(
        "tc_dyn_s1",
        { reason: "find quota", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "AlphaLimit", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "AlphaLimit" }] }] },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );
      await easyRig.tools.get("read_node")!.execute(
        "tc_dyn_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_dyn_1" },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );
      await easyRig.tools.get("read_node")!.execute(
        "tc_dyn_r2",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_dyn_2" },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );
      await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "AlphaLimit is 100 requests/sec [doc_dyn_1#L1-L1]." }] }] } },
        easyRig.fakeCtx,
      );
      assert.deepEqual(easyPdeLevels, ["low"]);
      assert.deepEqual(easyCfLevels, ["low"]);
      assert.equal(easyRig.runtime.telemetry.dynamicPdeTier, "easy_low");
      assert.equal(easyRig.runtime.telemetry.dynamicSettleTier, "easy_low");
    } finally {
      easyRig.cleanup();
    }

    // 2. Hard session (>= 4 searches or abstention draft) -> medium / hard_medium
    const hardPdeLevels: Array<string | undefined> = [];
    const hardCfLevels: Array<string | undefined> = [];
    const hardRig = createM3Rig(docs, {
      budgetOverrides: { max_wall_clock_ms: 210_000 },
      inlineSearchPreviewHits: 20,
      readBatchSize: 8,
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: (input) => {
        hardPdeLevels.push(input.thinkingLevel);
        return { verdict: "PASS", rationale: "Checked.", targetDocIds: [] };
      },
      cleanContextFinalizerFn: (input) => {
        hardCfLevels.push(input.thinkingLevel);
        return { text: "AlphaLimit is 100 requests/sec [doc_dyn_1#L1-L1]." };
      },
    });
    try {
      const startHook = hardRig.handlers.get("before_agent_start")![0]!;
      const settleHook = hardRig.handlers.get("agent_before_settle")![0]!;
      await startHook(
        { type: "before_agent_start", messageType: "user", prompt: "What is AlphaLimit across guides?", systemPrompt: "sys" },
        hardRig.fakeCtx,
      );
      for (let i = 1; i <= 4; i += 1) {
        await hardRig.tools.get("bm25_search")!.execute(
          `tc_dyn_hard_s${i}`,
          { reason: `search ${i}`, sub_queries: [{ qi_id: `q${i}`, target_slot_id: `s${i}`, qi_text: `AlphaLimit ${i}`, conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: `Quota entry ${i}` }] }] },
          undefined,
          undefined,
          hardRig.fakeCtx as any,
        );
      }
      await hardRig.tools.get("read_node")!.execute(
        "tc_dyn_hard_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_dyn_1" },
        undefined,
        undefined,
        hardRig.fakeCtx as any,
      );
      await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "AlphaLimit is 100 requests/sec [doc_dyn_1#L1-L1]." }] }] } },
        hardRig.fakeCtx,
      );
      assert.deepEqual(hardPdeLevels, ["medium"]);
      assert.deepEqual(hardCfLevels, ["medium"]);
      assert.equal(hardRig.runtime.telemetry.dynamicPdeTier, "hard_medium");
      assert.equal(hardRig.runtime.telemetry.dynamicSettleTier, "hard_medium");
    } finally {
      hardRig.cleanup();
    }

    // 3. Wire-level check: createPreDeliveryEvaluator & createCleanContextFinalizer pass output_config.effort per call
    const sentEfforts: string[] = [];
    const mockFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? "{}"));
      sentEfforts.push(String(body?.output_config?.effort ?? ""));
      const isPde = String(init?.body ?? "").includes("compass_audit_markdown");
      const textPayload = isPde
        ? JSON.stringify({
            compass_audit_markdown: "## 1",
            brief_audit_notes: "ok",
            skipped_top_rank_reasons: [],
            premise_mismatch_detected: false,
            verdict: "PASS",
            target_doc_ids: [],
            actionable_guidance: "",
          })
        : "Final answer [doc_dyn_1#L1-L1].";
      return new Response(
        JSON.stringify({
          content: [{ type: "text", text: textPayload }],
          usage: { input_tokens: 10, cache_read_input_tokens: 0, cache_creation_input_tokens: 0, output_tokens: 5 },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }) as typeof fetch;

    const pdeFn = createPreDeliveryEvaluator({
      llmProvider: "anthropic_compat",
      modelId: "claude-haiku-5-5",
      baseUrl: "https://example.invalid",
      apiKey: "dummy-unit-test-token",
      thinkingLevel: "medium",
      fetchFn: mockFetch,
    });
    const cfFn = createCleanContextFinalizer({
      llmProvider: "anthropic_compat",
      modelId: "claude-haiku-5-5",
      baseUrl: "https://example.invalid",
      apiKey: "dummy-unit-test-token",
      thinkingLevel: "medium",
      fetchFn: mockFetch,
    });
    await pdeFn({
      question: "Q",
      draftText: "Draft [doc_dyn_1#L1-L1]",
      surfacedWikiLeads: [],
      surfacedCandidates: [],
      verifiedReadExcerpts: [{ doc_id: "doc_dyn_1", title: "Doc 1", excerpt: "AlphaLimit=100", full_doc_read: true }],
      remainingWallMs: 120_000,
      thinkingLevel: "low",
    });
    await cfFn({
      question: "Q",
      verifiedReadExcerpts: [{ doc_id: "doc_dyn_1", title: "Doc 1", excerpt: "AlphaLimit=100", full_doc_read: true }],
      draftAnswer: "Draft [doc_dyn_1#L1-L1]",
      thinkingLevel: "medium",
    });
    assert.deepEqual(sentEfforts, ["low", "medium"]);
  } finally {
    if (prevDyn === undefined) {
      delete process.env.AR_DYNAMIC_SETTLE_ROUTING;
    } else {
      process.env.AR_DYNAMIC_SETTLE_ROUTING = prevDyn;
    }
  }
});

test("[V3.6.8-S4] Turn-0 classifier, tier-coupled PDE tools, and one-shot Pass-2 Main escalation", async () => {
  // 1. Domain-agnostic Turn-0 classifier checks (including benchmark format contract suffix stripping)
  const easyCls = classifyTurn0QueryComplexity("[Current Date: 2023/05/30] What city did Alice visit in May?");
  assert.equal(easyCls.thinkingLevel, "low");
  assert.deepEqual(easyCls.reasons, []);

  const wrappedEasyExactCls = classifyTurn0QueryComplexity(
    "Who founded Acme Corp?\n\n[Benchmark Format Contract: Answerable-Only Exact QA] Every question has a corpus-grounded answer. After reading verified primary sources via read_node, place ONLY the exact minimal plain-text verbatim answer span FIRST on line 1 inside \\boxed{answer} (preserve verbatim wording/numbers/dates; EXCEPT resolve relative time phrases against the source header timestamp via compute_helper into an absolute calendar date/month/year; NO parenthetical aliases/years/unit conversions, NO unrequested qualifiers, NO LaTeX wrappers like \\text{...} or \\$), followed by concise grounded explanation and [doc_id#Lstart-Lend] citations outside \\boxed{}. Do NOT output \\boxed{Insufficient evidence} or \\boxed{Unable to determine}; close corpus-grounded hops cleanly and commit the answer entity.",
  );
  assert.equal(wrappedEasyExactCls.thinkingLevel, "low");
  assert.deepEqual(wrappedEasyExactCls.reasons, []);

  const enumCls = classifyTurn0QueryComplexity("Find features for ServiceX that were discussed but not implemented?");
  assert.equal(enumCls.thinkingLevel, "medium");
  assert.ok(enumCls.reasons.includes("exhaustive_enum"));

  const multiClauseCls = classifyTurn0QueryComplexity(
    "A non-burst tenant is seeing tail latency spikes during another tenant burst window; what should we check first, and when do we reduce caps versus re-routing capacity across regions?",
  );
  assert.equal(multiClauseCls.thinkingLevel, "medium");
  assert.ok(multiClauseCls.reasons.includes("multi_part_question"));

  const docs: NormalizedCorpusDoc[] = Array.from({ length: 4 }, (_, i) => ({
    benchmark_id: "wixqa",
    doc_id: `doc_s4_${i + 1}`,
    source_uri: `wixqa://s4/${i + 1}`,
    doc_type: "MARKDOWN",
    title: `Service Quota Guide ${i + 1}`,
    raw_utf8_text: `Quota entry ${i + 1}: AlphaLimit=${100 + i} requests/sec.\nDetails line 2.`,
  }));

  const prevMain = process.env.AR_DYNAMIC_MAIN_ROUTING;
  const prevSettle = process.env.AR_DYNAMIC_SETTLE_ROUTING;
  const prevTools = process.env.AR_PDE_TOOLS_MODE;
  process.env.AR_DYNAMIC_MAIN_ROUTING = "1";
  process.env.AR_DYNAMIC_SETTLE_ROUTING = "1";
  process.env.AR_PDE_TOOLS_MODE = "risk_only";

  try {
    // 2. Easy query: PDE=low & risk_only hides verifierTools when Top-2 read; PDE REVISE triggers one-shot Pass-2 Main escalation & elevates CF
    let pdeSawTools: boolean[] = [];
    const pdeLevels: Array<string | undefined> = [];
    const cfLevels: Array<string | undefined> = [];
    let pdeCallIdx = 0;
    const easyRig = createM3Rig(docs, {
      budgetOverrides: { max_wall_clock_ms: 210_000 },
      inlineSearchPreviewHits: 20,
      readBatchSize: 8,
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: (input) => {
        pdeCallIdx += 1;
        pdeLevels.push(input.thinkingLevel);
        pdeSawTools.push(Boolean(input.verifierTools));
        if (pdeCallIdx === 1) {
          return {
            verdict: "REVISE",
            rationale: "Missing doc_s4_3 quota verification.",
            actionableGuidance: "Read doc_s4_3 via read_node before finalizing.",
            targetDocIds: ["doc_s4_3"],
          };
        }
        return { verdict: "PASS", rationale: "Verified.", targetDocIds: [] };
      },
      cleanContextFinalizerFn: (input) => {
        cfLevels.push(input.thinkingLevel);
        return { text: "AlphaLimit is 100 requests/sec [doc_s4_1#L1-L1]." };
      },
    });
    try {
      const startHook = easyRig.handlers.get("before_agent_start")![0]!;
      const settleHook = easyRig.handlers.get("agent_before_settle")![0]!;
      await startHook(
        { type: "before_agent_start", messageType: "user", prompt: "What is AlphaLimit?", systemPrompt: "sys" },
        easyRig.fakeCtx,
      );
      assert.equal(easyRig.runtime.telemetry.dynamicTurn0MainLevel, "low");
      assert.deepEqual(easyRig.thinkingLevelChanges, []);

      await easyRig.tools.get("bm25_search")!.execute(
        "tc_s4_s1",
        { reason: "find quota", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "AlphaLimit", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "AlphaLimit" }] }] },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );
      await easyRig.tools.get("read_node")!.execute(
        "tc_s4_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_s4_1" },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );
      await easyRig.tools.get("read_node")!.execute(
        "tc_s4_r2",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_s4_2" },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );

      // 1st settle: PDE runs as easy_low -> risk_only (if no Top2 unread / abstention -> no tools), returns REVISE -> escalates Main one-shot
      const settle1 = await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "AlphaLimit is 100 [doc_s4_1#L1-L1]." }] }] } },
        easyRig.fakeCtx,
      );
      assert.equal(settle1?.continue, true);
      assert.deepEqual(pdeLevels, ["low"]);
      assert.equal(pdeSawTools[0], false, "easy_low under risk_only with Top-2 read must omit PDE tools");
      assert.deepEqual(easyRig.thinkingLevelChanges, ["medium"]);
      assert.equal(easyRig.runtime.telemetry.dynamicMainEscalated, true);
      assert.equal(easyRig.runtime.telemetry.dynamicMainEscalationReason, "pde_revise");

      // After Pass-2 read & settle -> CF receives thinkingLevel === "medium" because session escalated
      await easyRig.tools.get("read_node")!.execute(
        "tc_s4_r3",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_s4_3" },
        undefined,
        undefined,
        easyRig.fakeCtx as any,
      );
      await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "AlphaLimit is 100 requests/sec [doc_s4_1#L1-L1] [doc_s4_3#L1-L1]." }] }] } },
        easyRig.fakeCtx,
      );
      assert.deepEqual(cfLevels, ["medium"]);
      assert.equal(easyRig.runtime.telemetry.dynamicSettleTier, "hard_medium");
    } finally {
      easyRig.cleanup();
    }

    // 3. Turn-0 hard query: calls setThinkingLevel("medium") immediately and restores full PDE verifierTools even under AR_PDE_TOOLS_MODE=risk_only
    let hardPdeSawTools = false;
    let hardPdeLevel: string | undefined;
    const hardRig = createM3Rig(docs, {
      budgetOverrides: { max_wall_clock_ms: 210_000 },
      inlineSearchPreviewHits: 20,
      readBatchSize: 8,
      enablePreDeliveryEvaluator: true,
      preDeliveryEvaluatorFn: (input) => {
        hardPdeLevel = input.thinkingLevel;
        hardPdeSawTools = Boolean(input.verifierTools);
        return { verdict: "PASS", rationale: "Verified.", targetDocIds: [] };
      },
      cleanContextFinalizerFn: () => ({ text: "Features discussed but not implemented: Feature A [doc_s4_1#L1-L1]." }),
    });
    try {
      const startHook = hardRig.handlers.get("before_agent_start")![0]!;
      const settleHook = hardRig.handlers.get("agent_before_settle")![0]!;
      await startHook(
        {
          type: "before_agent_start",
          messageType: "user",
          prompt: "Find features for ServiceX that were discussed but not implemented?",
          systemPrompt: "sys",
        },
        hardRig.fakeCtx,
      );
      assert.equal(hardRig.runtime.telemetry.dynamicTurn0MainLevel, "medium");
      assert.deepEqual(hardRig.runtime.telemetry.dynamicTurn0Reasons, ["exhaustive_enum"]);
      assert.deepEqual(hardRig.thinkingLevelChanges, ["medium"]);

      await hardRig.tools.get("bm25_search")!.execute(
        "tc_s4_hard_s1",
        { reason: "search", sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "AlphaLimit", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "AlphaLimit" }] }] },
        undefined,
        undefined,
        hardRig.fakeCtx as any,
      );
      await hardRig.tools.get("read_node")!.execute(
        "tc_s4_hard_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_s4_1" },
        undefined,
        undefined,
        hardRig.fakeCtx as any,
      );
      await hardRig.tools.get("read_node")!.execute(
        "tc_s4_hard_r2",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_s4_2" },
        undefined,
        undefined,
        hardRig.fakeCtx as any,
      );
      await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Result [doc_s4_1#L1-L1]." }] }] } },
        hardRig.fakeCtx,
      );
      assert.equal(hardPdeLevel, "medium");
      assert.equal(hardPdeSawTools, true, "hard_medium must restore full PDE verifierTools even with AR_PDE_TOOLS_MODE=risk_only");
    } finally {
      hardRig.cleanup();
    }
  } finally {
    if (prevMain === undefined) delete process.env.AR_DYNAMIC_MAIN_ROUTING;
    else process.env.AR_DYNAMIC_MAIN_ROUTING = prevMain;
    if (prevSettle === undefined) delete process.env.AR_DYNAMIC_SETTLE_ROUTING;
    else process.env.AR_DYNAMIC_SETTLE_ROUTING = prevSettle;
    if (prevTools === undefined) delete process.env.AR_PDE_TOOLS_MODE;
    else process.env.AR_PDE_TOOLS_MODE = prevTools;
  }
});

test("[V3.6.8-S4.1] nested_multihop routing, markdown box-prose contradiction guard, and anti-anchoring repair", async () => {
  // 1. Nested multi-hop classifier triggers "medium" without affecting simple 1-hop lookups
  const mh1 = classifyTurn0QueryComplexity(
    "Who is the owner of the record label of the performer of What Kind of Love?",
  );
  assert.equal(mh1.thinkingLevel, "medium");
  assert.ok(mh1.reasons.includes("nested_multihop"));

  const mh2 = classifyTurn0QueryComplexity(
    "When was the Palau de la Generalitat constructed in the city where Martin from the region where Perdiguera is located died?",
  );
  assert.equal(mh2.thinkingLevel, "medium");
  assert.ok(mh2.reasons.includes("nested_multihop"));

  const s1 = classifyTurn0QueryComplexity("What is Joanna's favorite movie trilogy?");
  assert.equal(s1.thinkingLevel, "low");
  assert.deepEqual(s1.reasons, []);

  const s2 = classifyTurn0QueryComplexity("When did Alex move to Seattle?");
  assert.equal(s2.thinkingLevel, "low");
  assert.deepEqual(s2.reasons, []);

  // 2. Markdown bolding & explicit subject attribution errors trigger verifier-box-prose-contradiction
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "doc_s41_1",
      source_uri: "locomo://s41/1",
      doc_type: "MARKDOWN",
      title: "Session 1",
      raw_utf8_text: "Jolene: I designed notebooks inspired by space and engines.",
    },
  ];
  const runSettleDraft = async (draftText: string) => {
    const rig = createM3Rig(docs, {
      inlineSearchPreviewHits: 20,
      readBatchSize: 8,
      enablePreDeliveryEvaluator: false,
      enableCleanContextFinalizer: false,
    });
    try {
      await rig.tools.get("bm25_search")!.execute(
        "tc_s41_s1",
        {
          reason: "search design",
          sub_queries: [
            {
              qi_id: "q1",
              target_slot_id: "s1",
              qi_text: "Deborah design",
              conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "designed notebooks" }],
            },
          ],
        },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      await rig.tools.get("read_node")!.execute(
        "tc_s41_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_s41_1" },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      const settleHook = rig.handlers.get("agent_before_settle")![0]!;
      return await settleHook(
        {
          outcome: "completed",
          context: {
            contextMessages: [
              {
                role: "assistant",
                content: [{ type: "text", text: draftText }],
              },
            ],
          },
        },
        rig.fakeCtx,
      );
    } finally {
      rig.cleanup();
    }
  };

  const boldRes = await runSettleDraft(
    "\\boxed{notebooks}\n\nExplanation: The design sentence belongs to **Jolene**, not Deborah [doc_s41_1#L1-L1].",
  );
  assert.equal(boldRes?.continue, true);
  assert.equal(boldRes?.entries?.[0]?.customType, "verifier-box-prose-contradiction");

  const attrRes = await runSettleDraft(
    "\\boxed{notebooks}\n\nExplanation: Q0's subject attribution is wrong here [doc_s41_1#L1-L1].",
  );
  assert.equal(attrRes?.continue, true);
  assert.equal(attrRes?.entries?.[0]?.customType, "verifier-box-prose-contradiction");

  const validRes = await runSettleDraft(
    "\\boxed{notebooks}\n\nJolene designed notebooks inspired by space and engines [doc_s41_1#L1-L1].",
  );
  assert.equal(validRes, undefined);

  // 3. Default runtime config enables dynamic routing ("low" Turn-0 start, "0" opts back out to "medium")
  assert.equal(resolveRuntimeEnv({}).thinkingLevel, "low");
  assert.equal(resolveRuntimeEnv({ AR_DYNAMIC_MAIN_ROUTING: "0" }).thinkingLevel, "medium");
});
