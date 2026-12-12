import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  ModelRuntime,
  type ExtensionAPI,
  type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import {
  createRetrievalHarnessExtension,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import { createRetrievalAgentSession } from "../session-runner.ts";
import { resolveHarnessFeatureFlags, type NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import {
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
  type PreDeliveryEvaluatorInput,
} from "../src/harness/auxiliary-verifiers.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";
import {
  buildSpatialSnapshotFromJsonl,
  SqliteSpatialSnapshotStore,
} from "../src/storage/sqlite-spatial-snapshot.ts";

function createTestRig(
  docs: NormalizedCorpusDoc[],
  extraOpts: Partial<RetrievalHarnessExtensionOptions> = {},
) {
  const store = new ByteExactSpatialStore(docs, {
    corpusVersion: "snap_f2_f3_unit",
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
    fakeCtx: { sessionId: "f2-f3-unit" },
    cleanup() {
      runtime?.spillDir.cleanup();
    },
  };
}

test("[F2-Fix] createRetrievalAgentSession exposes query_entity_ledger ONLY when snapshot has kg_events", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "f2-session-ledger-"));
  const prevVarDir = process.env.AR_VAR_DIR;
  try {
    const snapshotsRoot = path.join(tmpDir, "snapshots");
    const jsonlWithKg = path.join(tmpDir, "with_kg.jsonl");
    const jsonlNoKg = path.join(tmpDir, "no_kg.jsonl");

    const docsWithKg: NormalizedCorpusDoc[] = [
      {
        benchmark_id: "herb",
        doc_id: "herb_doc_1",
        source_uri: "herb://doc_1",
        doc_type: "MARKDOWN",
        title: "CoachForce Sprint Review",
        raw_utf8_text: "NLP processing was discussed in sprint review and deferred.",
      },
      {
        benchmark_id: "herb",
        doc_id: "wiki_entity::herb_coachforce",
        source_uri: "w14://wiki_entity/coachforce",
        doc_type: "MARKDOWN",
        title: "[Entity Wiki] CoachForce",
        raw_utf8_text: "# CoachForce\n",
        native_metadata: {
          doc_kind: "wiki_card",
          wiki_card_type: "entity_evolution",
          kg_events_json: JSON.stringify([
            {
              event_id: "ev_cf_1",
              partition_key: "herb::CoachForce",
              wiki_doc_id: "wiki_entity::herb_coachforce",
              entity_name: "CoachForce",
              entity_type: "PRODUCT_OR_FEATURE",
              iso_date: "2026-06-01",
              display_time: "2026-06-01",
              lifecycle_state: "PROPOSED",
              actor: "PM",
              summary: "Proposed real-time NLP coaching insights.",
              source_doc_id: "herb_doc_1",
              start_line: 1,
              end_line: 1,
            },
          ]),
        },
      },
    ];

    fs.writeFileSync(jsonlWithKg, docsWithKg.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");
    fs.writeFileSync(jsonlNoKg, JSON.stringify(docsWithKg[0]) + "\n", "utf-8");

    const builtKg = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "herb",
      jsonlPath: jsonlWithKg,
      snapshotsRootDir: snapshotsRoot,
      updateCurrentSymlink: false,
    });
    const builtNoKg = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "musique",
      jsonlPath: jsonlNoKg,
      snapshotsRootDir: snapshotsRoot,
      updateCurrentSymlink: false,
    });

    process.env.AR_VAR_DIR = tmpDir;
    const mockRuntime = await ModelRuntime.create({
      authPath: path.join(tmpDir, "auth.json"),
      modelsPath: null,
      allowModelNetwork: false,
      refreshOnCreate: false,
    });
    mockRuntime.registerProvider("mock-f2", {
      name: "Mock F2 Provider",
      baseUrl: "http://127.0.0.1:0",
      apiKey: "test",
      api: "mock-f2-api",
      authHeader: false,
      models: [
        {
          id: "mock-f2-v1",
          name: "Mock",
          api: "mock-f2-api",
          reasoning: false,
          input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 128_000,
          maxTokens: 4096,
        },
      ],
      streamSimple() {
        throw new Error("not invoked in tool-registration test");
      },
    });
    const model = mockRuntime.getModel("mock-f2", "mock-f2-v1");

    const storeWithKg = new SqliteSpatialSnapshotStore(builtKg.snapshot_dir, { readOnly: true });
    const storeNoKg = new SqliteSpatialSnapshotStore(builtNoKg.snapshot_dir, { readOnly: true });
    const withKgSession = await createRetrievalAgentSession({
      useAutonomousW14: true,
      benchmarkId: "herb",
      store: storeWithKg,
      snapshotDir: builtKg.snapshot_dir,
      modelRuntime: mockRuntime,
      model,
      quiet: true,
    });
    try {
      assert.equal(withKgSession.activeTools.includes("query_entity_ledger"), true);
    } finally {
      withKgSession.session.dispose();
      withKgSession.runtime.spillDir.cleanup();
      storeWithKg.close();
    }

    const noKgSession = await createRetrievalAgentSession({
      useAutonomousW14: true,
      benchmarkId: "musique",
      store: storeNoKg,
      snapshotDir: builtNoKg.snapshot_dir,
      modelRuntime: mockRuntime,
      model,
      quiet: true,
    });
    try {
      assert.equal(noKgSession.activeTools.includes("query_entity_ledger"), false);
    } finally {
      noKgSession.session.dispose();
      noKgSession.runtime.spillDir.cleanup();
      storeNoKg.close();
    }
  } finally {
    if (prevVarDir === undefined) {
      delete process.env.AR_VAR_DIR;
    } else {
      process.env.AR_VAR_DIR = prevVarDir;
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[F2/F3-Fix] bm25_search tags [SAME_TITLE], surfaces Rank #21..#60 overflow titles, Entity Ledger Hint, and Parametric-Anchor Check", async () => {
  const docs: NormalizedCorpusDoc[] = [];
  for (let i = 1; i <= 38; i += 1) {
    const id = `doc_${String(i).padStart(2, "0")}`;
    const isDup = i === 1 || i === 2;
    const grp = i <= 19 ? "batchalpha" : "batchbeta";
    docs.push({
      benchmark_id: "musique",
      doc_id: id,
      source_uri: `mq://${id}`,
      doc_type: "FLAT_TEXT",
      title: isDup ? "Nanjing" : i === 35 ? "Overflow Runbook Target" : `Distractor Article ${i}`,
      raw_utf8_text:
        i === 1
          ? `Nanjing served as imperial capital in Jiangsu ${grp}.`
          : i === 2
            ? `Nanjing remained the provincial capital for about 400 years ${grp}.`
            : `${grp} benchmark filler paragraph ${i} with unique marker ${id}.`,
    });
  }
  const rig = createTestRig(docs, {
    backendOptions: { maxTotalHits: 50 },
  });
  // Emulate a snapshot store with compiled kg_events for testing Entity Ledger Hint
  (rig.store as unknown as { hasKgEvents: () => boolean }).hasKgEvents = () => true;
  try {
    await rig.handlers.get("before_agent_start")![0]!(
      {
        type: "before_agent_start",
        messageType: "user",
        prompt: "How long was Nanjing capital in Jiangsu? List all discussed features not implemented.",
        systemPrompt: "sys",
      },
      rig.fakeCtx,
    );

    const searchTool = rig.tools.get("bm25_search")!;
    const res1 = await searchTool.execute(
      "tc_s1",
      {
        reason: "Search Nanjing and distractor batches",
        sub_queries: [
          {
            qi_id: "q1",
            target_slot_id: "s1",
            qi_text: "Nanjing batchalpha",
            top_k_per_condition: 20,
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Nanjing batchalpha" }],
          },
          {
            qi_id: "q2",
            target_slot_id: "s1",
            qi_text: "batchbeta",
            top_k_per_condition: 20,
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "batchbeta" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const txt1 = String(res1.content?.[0]?.text ?? "");
    assert.match(txt1, /\[SAME_TITLE 1\/2 — distinct doc\]/);
    assert.match(txt1, /\[SAME_TITLE 2\/2 — distinct doc\]/);
    assert.match(txt1, /\[Overflow Pool: #21\.\.#38 \(18 more docs\).*\n(?:- #\d+ doc_.*\n)+- #38 doc_/);
    assert.match(txt1, /\[Entity Ledger Hint\]/);
    assert.match(txt1, /High-rank accountability:/);

    // Search #2 and #3 repeating an unverified parametric multi-word proper noun not in Q0 or receipts
    await searchTool.execute(
      "tc_s2",
      {
        reason: "Guess Warren Harding",
        sub_queries: [
          {
            qi_id: "q2",
            target_slot_id: "s2",
            qi_text: "Warren Harding Blooming Grove",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Warren Harding" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const res3 = await searchTool.execute(
      "tc_s3",
      {
        reason: "Repeat Warren Harding",
        sub_queries: [
          {
            qi_id: "q3",
            target_slot_id: "s2",
            qi_text: "Warren Harding Ohio birthplace",
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Warren Harding Ohio" }],
          },
        ],
      },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    const txt3 = String(res3.content?.[0]?.text ?? "");
    assert.match(txt3, /\[Parametric-Anchor Check\] Repeated search entity "Warren Harding"/);
  } finally {
    rig.cleanup();
  }
});

test("[F3-Fix] PreDeliveryEvaluator enforces skippedTopRankReasons, self-promotes MUST_READ, formats Rank >20 compactly, and harness retries non-compliance once", async () => {
  let capturedPacket = "";
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf-8"));
      capturedPacket = String(body.messages?.[1]?.content ?? "");
      // Intentionally emit verdict=PASS while skipped_top_rank_reasons marks doc_1 MUST_READ
      const payload = JSON.stringify({
        brief_audit_notes: "Draft skipped Rank #1.",
        skipped_top_rank_reasons: [
          {
            doc_id: "doc_01",
            rank: 1,
            verdict: "MUST_READ",
            reason: "Rank #1 Pricing Plans guide plausibly governs subscription payment date rules.",
          },
          {
            doc_id: "doc_02",
            rank: 2,
            verdict: "EXCLUDE",
            reason: "Only describes auto-renewal cancellation.",
          },
        ],
        verdict: "PASS",
        target_doc_ids: [],
        actionable_guidance: "",
      });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ choices: [{ message: { content: payload } }] }));
    });
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };
  try {
    const evaluator = createPreDeliveryEvaluator({
      modelId: "pde-test",
      baseUrl: `http://127.0.0.1:${addr.port}`,
      apiKey: "test-key",
      thinking: "none",
    });

    const evalInput: PreDeliveryEvaluatorInput = {
      question: "Can I extend my subscription payment date?",
      draftText: "Contact support [doc_03#L1-L1].",
      surfacedWikiLeads: [],
      surfacedCandidates: [
        {
          doc_id: "doc_01",
          title: "Pricing Plans: Changing Payment Date",
          best_rank: 1,
          is_read: false,
          skipped_higher_rank: true,
          preview_snippet: "Cannot change payment date snippet",
        },
        {
          doc_id: "doc_02",
          title: "Auto Renewal Guide",
          best_rank: 2,
          is_read: false,
          skipped_higher_rank: true,
          preview_snippet: "Cancel auto renewal snippet",
        },
        {
          doc_id: "doc_03",
          title: "Billing Overview",
          best_rank: 3,
          is_read: true,
          preview_snippet: "Read doc snippet",
        },
        {
          doc_id: "doc_30",
          title: "Overflow Rank 30 Incident",
          best_rank: 30,
          is_read: false,
          preview_snippet: `${"Compact overflow summary ".repeat(5)}TRUNCATE_TAIL_OVER_100_CHARS`,
        },
      ],
      verifiedReadExcerpts: [{ doc_id: "doc_03", title: "Billing Overview", excerpt: "General billing." }],
      remainingWallMs: 120_000,
      searchCallCount: 1,
      hasEntityLedger: false,
      entityLedgerCalls: 0,
    };

    const res = await evaluator(evalInput);
    assert.equal(res.verdict, "REVISE");
    assert.deepEqual(res.targetDocIds, ["doc_01"]);
    assert.equal(res.skippedTopRankReasons?.length, 2);
    assert.match(capturedPacket, /Search Calls: 1 \| Entity Ledger Available: false/);
    assert.match(capturedPacket, /Rank #1 \[UNREAD\]\[SKIPPED_HIGHER_RANK\] doc_01/);
    assert.match(capturedPacket, /Rank #30 \[UNREAD\] doc_30 "Overflow Rank 30 Incident"/);
    assert.match(capturedPacket, /Rank #30 \[UNREAD\] doc_30 "Overflow Rank 30 Incident" \| snippet=Compact overflow summary/);
    assert.equal(capturedPacket.includes("TRUNCATE_TAIL_OVER_100_CHARS"), false);

    // Now test retrieval-harness non-compliance retry when agent ignores PDE REVISE without calling tools
    const twoDocs: NormalizedCorpusDoc[] = [
      {
        benchmark_id: "wixqa",
        doc_id: "doc_01",
        source_uri: "wix://doc_01",
        doc_type: "MARKDOWN",
        title: "Pricing Plans: Changing Payment Date",
        raw_utf8_text: "Wix billing topic Wix billing topic cannot change payment date.",
      },
      {
        benchmark_id: "wixqa",
        doc_id: "doc_03",
        source_uri: "wix://doc_03",
        doc_type: "MARKDOWN",
        title: "Billing Overview",
        raw_utf8_text: "Wix overview contact support for general help.",
      },
    ];
    let pdeCount = 0;
    let capturedDoc1Rank: number | undefined;
    let capturedDoc1Skipped: boolean | undefined;
    const rig = createTestRig(twoDocs, {
      preDeliveryEvaluatorFn: async (inp) => {
        pdeCount += 1;
        const c1 = inp.surfacedCandidates.find((c) => c.doc_id === "doc_01");
        capturedDoc1Rank = c1?.best_rank;
        capturedDoc1Skipped = c1?.skipped_higher_rank;
        return {
          verdict: "REVISE",
          targetDocIds: ["doc_01"],
          skippedTopRankReasons: [
            { doc_id: "doc_01", rank: 1, verdict: "MUST_READ", reason: "Unread Rank #1" },
          ],
          actionableGuidance: "Read unread doc_01 via read_node.",
        };
      },
    });
    try {
      const startHook = rig.handlers.get("before_agent_start")![0]!;
      const settleHook = rig.handlers.get("agent_before_settle")![0]!;
      await startHook(
        { type: "before_agent_start", messageType: "user", prompt: "Extend billing payment date?", systemPrompt: "sys" },
        rig.fakeCtx,
      );
      await rig.tools.get("bm25_search")!.execute(
        "tc_s1",
        {
          reason: "search billing",
          sub_queries: [
            { qi_id: "q1", target_slot_id: "s1", qi_text: "Wix billing topic", conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "Wix billing topic" }] },
          ],
        },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      // Skip doc_01 (Rank 1) and read doc_03 (Rank 2)
      await rig.tools.get("read_node")!.execute(
        "tc_r3",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_03" },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );

      const draft = "Contact support [doc_03#L1-L1].";
      const s1 = await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft }] }] } },
        rig.fakeCtx,
      );
      assert.equal(capturedDoc1Rank, 1);
      assert.equal(capturedDoc1Skipped, true);
      assert.equal(s1?.entries?.[0]?.customType, "pre-delivery-rubric-repair");
      assert.equal(rig.runtime.telemetry.preDeliverySkippedTopRankReasons?.length, 1);

      // Agent ignores REVISE and repeats draft without calling read_node -> caught once by noncompliance retry
      const s2 = await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft }] }] } },
        rig.fakeCtx,
      );
      assert.equal(s2?.continue, true);
      assert.equal(s2?.entries?.[0]?.customType, "pre-delivery-noncompliance-retry");
      assert.equal(rig.runtime.telemetry.preDeliveryNonComplianceRetries, 1);
      assert.equal(pdeCount, 1);

      // Clean settle afterwards does not loop infinitely
      const s3 = await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft }] }] } },
        rig.fakeCtx,
      );
      assert.equal(s3, undefined);
    } finally {
      rig.cleanup();
    }
  } finally {
    server.close();
  }
});

test("[CF-Guard] CleanFinalizer receives draftAnswer and harness rejects destructive abstention flips and bare-boxed stub truncations while accepting additive improvements", async () => {
  let cfResponse = "";
  let capturedUserPrompt = "";
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf-8"));
      capturedUserPrompt = String(body.messages?.[1]?.content ?? "");
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: cfResponse } }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 90, completion_tokens: 20 } })}\n\n`);
      res.write("data: [DONE]\n\n");
      res.end();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };

  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "enterpriserag_bench",
      doc_id: "doc_cf",
      source_uri: "erb://doc_cf",
      doc_type: "MARKDOWN",
      title: "Kyoto Trial Procurement",
      raw_utf8_text: "Kyoto Logistics preferred a one-page Letter of Authorization (LOA) instead of a full purchase order for trial procurement.",
    },
  ];

  const runCase = async (draft: string, responseText: string) => {
    cfResponse = responseText;
    capturedUserPrompt = "";
    const finalizerFn = createCleanContextFinalizer({
      modelId: "test-cf",
      baseUrl: `http://127.0.0.1:${addr.port}`,
      apiKey: "test-key",
      thinkingLevel: "medium",
    });
    const rig = createTestRig(docs, {
      enablePreDeliveryEvaluator: false,
      enableCleanContextFinalizer: true,
      cleanContextFinalizerFn: finalizerFn,
    });
    try {
      const startHook = rig.handlers.get("before_agent_start")![0]!;
      const settleHook = rig.handlers.get("agent_before_settle")![0]!;
      await startHook(
        { type: "before_agent_start", messageType: "user", prompt: "What document did Kyoto Logistics prefer?", systemPrompt: "sys" },
        rig.fakeCtx,
      );
      await rig.tools.get("read_node")!.execute(
        "tc_r1",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_cf" },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      const res = await settleHook(
        { outcome: "completed", context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: draft }] }] } },
        rig.fakeCtx,
      );
      return {
        res,
        capturedUserPrompt,
        cleanFinalAnswerText: rig.runtime.cleanFinalAnswerText,
        telemetry: rig.runtime.telemetry,
      };
    } finally {
      rig.cleanup();
    }
  };

  try {
    const draft =
      "Kyoto Logistics preferred a \\boxed{one-page LOA} rather than a full purchase order for trial procurement [doc_cf#L1-L1].";

    // 1. Reject destructive flip to Insufficient evidence
    const abstainFlip = await runCase(draft, "\\boxed{Insufficient evidence} [doc_cf#L1-L1]");
    assert.match(abstainFlip.capturedUserPrompt, /## Main Agent Draft Answer/);
    assert.match(abstainFlip.capturedUserPrompt, /one-page LOA/);
    assert.equal(abstainFlip.res, undefined);
    assert.equal(abstainFlip.telemetry.cleanFinalizerRejectedGuard, 1);
    assert.equal(abstainFlip.telemetry.cleanFinalizerAccepted, 0);
    assert.equal(abstainFlip.cleanFinalAnswerText, undefined);

    // 2. Reject bare boxed stub truncation (<140 chars & <65% of >=90-char draft)
    const stubTrunc = await runCase(draft, "\\boxed{One-page LOA} [doc_cf#L1-L1]");
    assert.equal(stubTrunc.res, undefined);
    assert.equal(stubTrunc.telemetry.cleanFinalizerRejectedGuard, 1);
    assert.equal(stubTrunc.telemetry.cleanFinalizerAccepted, 0);
    assert.equal(stubTrunc.cleanFinalAnswerText, undefined);

    // 3. Accept non-destructive additive synthesis preserving qualifying context
    const improvedText =
      "\\boxed{one-page LOA} — Kyoto Logistics preferred a one-page Letter of Authorization (LOA) instead of a full purchase order for trial procurement [doc_cf#L1-L1].";
    const accepted = await runCase(draft, improvedText);
    assert.equal(accepted.res, undefined);
    assert.equal(accepted.telemetry.cleanFinalizerRejectedGuard, 0);
    assert.equal(accepted.telemetry.cleanFinalizerAccepted, 1);
    assert.equal(accepted.cleanFinalAnswerText, improvedText);
  } finally {
    server.close();
  }
});

test("[PDE-Tight] skipped_higher_rank caps at Rank #5 on single-search and Rank #3 on multi-search runs", async () => {
  const docs: NormalizedCorpusDoc[] = Array.from({ length: 7 }, (_, idx) => {
    const rankNum = idx + 1;
    const token = `ranktoken${rankNum}`;
    return {
      benchmark_id: "musique",
      doc_id: `doc_0${rankNum}`,
      source_uri: `mq://doc_0${rankNum}`,
      doc_type: "FLAT_TEXT",
      title: `Candidate ${rankNum}`,
      raw_utf8_text: `${token} evidence text for candidate ${rankNum}.`,
    };
  });

  const runWithSearches = async (numSearches: 1 | 2, alsoReadDoc1 = false) => {
    let capturedCandidates: PreDeliveryEvaluatorInput["surfacedCandidates"] = [];
    const rig = createTestRig(docs, {
      preDeliveryEvaluatorFn: async (inp) => {
        capturedCandidates = inp.surfacedCandidates;
        return { verdict: "PASS" };
      },
    });
    try {
      const startHook = rig.handlers.get("before_agent_start")![0]!;
      const settleHook = rig.handlers.get("agent_before_settle")![0]!;
      const searchTool = rig.tools.get("bm25_search")!;
      await startHook(
        { type: "before_agent_start", messageType: "user", prompt: "Verify rank 6 entity?", systemPrompt: "sys" },
        rig.fakeCtx,
      );

      // Search 1 surfaces doc_01..doc_06 in deterministic rank order #1..#6 via ordered single-doc sub-queries
      await searchTool.execute(
        "tc_s1",
        {
          reason: "Rank 1-6 search",
          sub_queries: Array.from({ length: 6 }, (_, idx) => ({
            qi_id: `q${idx + 1}`,
            target_slot_id: "s1",
            qi_text: `ranktoken${idx + 1}`,
            conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: `ranktoken${idx + 1}` }],
          })),
        },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );
      if (numSearches === 2) {
        await searchTool.execute(
          "tc_s2",
          {
            reason: "Second search on auxiliary doc",
            sub_queries: [
              {
                qi_id: "q7",
                target_slot_id: "s2",
                qi_text: "ranktoken7",
                conditions: [{ strictness_tier: "MODERATE", lexical_chunk_query: "ranktoken7" }],
              },
            ],
          },
          undefined,
          undefined,
          rig.fakeCtx as any,
        );
      }

      if (alsoReadDoc1) {
        await rig.tools.get("read_node")!.execute(
          "tc_r1",
          { action: "READ_SECTION_SUBTREE", doc_id: "doc_01" },
          undefined,
          undefined,
          rig.fakeCtx as any,
        );
      }

      // Read doc_06 (leaving ranks 2..5 unread; rank 1 unread unless alsoReadDoc1=true)
      await rig.tools.get("read_node")!.execute(
        "tc_r6",
        { action: "READ_SECTION_SUBTREE", doc_id: "doc_06" },
        undefined,
        undefined,
        rig.fakeCtx as any,
      );

      await settleHook(
        {
          outcome: "completed",
          context: { contextMessages: [{ role: "assistant", content: [{ type: "text", text: "Answer [doc_06#L1-L1]." }] }] },
        },
        rig.fakeCtx,
      );
      return capturedCandidates;
    } finally {
      rig.cleanup();
    }
  };

  const singleSearchCands = await runWithSearches(1);
  const flaggedSingle = singleSearchCands.filter((c) => c.skipped_higher_rank).map((c) => c.doc_id);
  assert.deepEqual(flaggedSingle, ["doc_01", "doc_02", "doc_03", "doc_04", "doc_05"]);

  const multiSearchCands = await runWithSearches(2);
  const flaggedMulti = multiSearchCands.filter((c) => c.skipped_higher_rank).map((c) => c.doc_id);
  assert.deepEqual(flaggedMulti, ["doc_01", "doc_07", "doc_02", "doc_03"]);

  // When Rank #1 (doc_01) AND Rank #6 (doc_06) are read, unread Top-5 distinct docs (doc_02..doc_05) MUST still be audited via skipped_higher_rank
  const readRank1AndRank6Cands = await runWithSearches(1, true);
  const flaggedWhenRank1Read = readRank1AndRank6Cands.filter((c) => c.skipped_higher_rank).map((c) => c.doc_id);
  assert.deepEqual(flaggedWhenRank1Read, ["doc_02", "doc_03", "doc_04", "doc_05"]);
});

test("[MuSiQue-Ans] answerableOnly repairs abstention drafts, propagates flag to PDE/CF, and CF guard rejects short stream fragments", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "musique",
      doc_id: "doc_ans_1",
      source_uri: "mq://doc_ans_1",
      doc_type: "FLAT_TEXT",
      title: "Coolidge Biography",
      raw_utf8_text: "Calvin Coolidge was born in Plymouth Notch, Windsor County, Vermont.",
    },
    {
      benchmark_id: "musique",
      doc_id: "doc_ans_2",
      source_uri: "mq://doc_ans_2",
      doc_type: "FLAT_TEXT",
      title: "Coolidge Timeline",
      raw_utf8_text: "Coolidge grew up in Vermont before studying at Amherst College.",
    },
  ];
  let pdeSawAnswerableOnly: boolean | undefined;
  let cfSawAnswerableOnly: boolean | undefined;
  let cfMockText = "\\(\\";
  const rig = createTestRig(docs, {
    answerableOnly: true,
    enableCleanContextFinalizer: true,
    preDeliveryEvaluatorFn: async (inp) => {
      pdeSawAnswerableOnly = inp.answerableOnly;
      return { verdict: "PASS" };
    },
    cleanContextFinalizerFn: async (inp) => {
      cfSawAnswerableOnly = inp.answerableOnly;
      return { text: cfMockText };
    },
  });
  try {
    const startHook = rig.handlers.get("before_agent_start")![0]!;
    const settleHook = rig.handlers.get("agent_before_settle")![0]!;
    await startHook(
      { type: "before_agent_start", messageType: "user", prompt: "Where was Calvin Coolidge born?", systemPrompt: "sys" },
      rig.fakeCtx,
    );
    await rig.tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_ans_1" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );
    await rig.tools.get("read_node")!.execute(
      "tc_r2",
      { action: "READ_SECTION_SUBTREE", doc_id: "doc_ans_2" },
      undefined,
      undefined,
      rig.fakeCtx as any,
    );

    // 1. Draft abstention triggers answerable-only-no-abstain-repair
    const s1 = await settleHook(
      {
        outcome: "completed",
        context: {
          contextMessages: [{ role: "assistant", content: [{ type: "text", text: "\\boxed{Insufficient evidence}" }] }],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(s1?.continue, true);
    assert.equal(s1?.entries?.[0]?.customType, "answerable-only-no-abstain-repair");

    // 2. Real draft reaches PDE & CF with answerableOnly=true, and short stream fragment "\\(\\" is rejected by CF guard
    const draftOk = "\\boxed{Plymouth Notch, Vermont} Calvin Coolidge was born there [doc_ans_1#L1-L1].";
    const s2 = await settleHook(
      {
        outcome: "completed",
        context: {
          contextMessages: [{ role: "assistant", content: [{ type: "text", text: draftOk }] }],
        },
      },
      rig.fakeCtx,
    );
    assert.equal(s2, undefined);
    assert.equal(pdeSawAnswerableOnly, true);
    assert.equal(cfSawAnswerableOnly, true);
    assert.equal(rig.runtime.telemetry.cleanFinalizerRejectedGuard, 1);
    assert.equal(rig.runtime.cleanFinalAnswerText, undefined);
  } finally {
    rig.cleanup();
  }
});

test("[Format-Guard] rejects TeX wrappers in \\boxed{}, missing \\boxed{} under answerableOnly, and enforces minimal verbatim CF prompt", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "musique",
      doc_id: "doc_fmt_1",
      source_uri: "mq://doc_fmt_1",
      doc_type: "FLAT_TEXT",
      title: "Wettest Year",
      raw_utf8_text: "The wettest year on record was 1905, and developers were limited to five games per year.",
    },
  ];

  // 1. \boxed{5 \text{ games}} triggers verifier-tex-wrapper-in-box
  const rigTex = createTestRig(docs, { answerableOnly: true });
  try {
    await rigTex.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Limit?", systemPrompt: "sys" },
      rigTex.fakeCtx,
    );
    const sTex = await rigTex.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            { role: "assistant", content: [{ type: "text", text: "\\boxed{5 \\text{ games}} Five per year [doc_fmt_1#L1-L1]." }] },
          ],
        },
      },
      rigTex.fakeCtx,
    );
    assert.equal(sTex?.continue, true);
    assert.equal(sTex?.entries?.[0]?.customType, "verifier-tex-wrapper-in-box");
  } finally {
    rigTex.cleanup();
  }

  // 2. Missing \boxed{...} under answerableOnly triggers verifier-missing-boxed-answer
  const rigMissing = createTestRig(docs, { answerableOnly: true });
  try {
    await rigMissing.handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Wettest year?", systemPrompt: "sys" },
      rigMissing.fakeCtx,
    );
    const sMiss = await rigMissing.handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            { role: "assistant", content: [{ type: "text", text: "The wettest year was 1905 [doc_fmt_1#L1-L1]." }] },
          ],
        },
      },
      rigMissing.fakeCtx,
    );
    assert.equal(sMiss?.continue, true);
    assert.equal(sMiss?.entries?.[0]?.customType, "verifier-missing-boxed-answer");
  } finally {
    rigMissing.cleanup();
  }

  // 3. createCleanContextFinalizer includes minimal verbatim plain-text \boxed{} instructions
  let capturedSystem = "";
  let capturedUser = "";
  const cf = createCleanContextFinalizer({
    apiKey: "test-key",
    baseUrl: "https://example.invalid/v1",
    modelId: "gpt-test",
    fetchFn: (async (_url: string | URL | Request, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as { messages?: Array<{ role: string; content: string }> };
      capturedSystem = body.messages?.find((m) => m.role === "system")?.content ?? "";
      capturedUser = body.messages?.find((m) => m.role === "user")?.content ?? "";
      const sse = `data: ${JSON.stringify({ choices: [{ delta: { content: "\\boxed{1905} The wettest year was 1905 [doc_fmt_1#L1-L1]." } }] })}\n\ndata: [DONE]\n`;
      return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
    }) as typeof fetch,
  });
  const cfRes = await cf({
    question: "Wettest year?",
    verifiedReadExcerpts: [
      { doc_id: "doc_fmt_1", title: "Wettest Year", excerpt: "[doc_fmt_1#L1-L1]\nThe wettest year was 1905." },
    ],
    answerableOnly: true,
  });
  assert.match(cfRes.text, /\\boxed\{1905\}/);
  assert.match(capturedSystem, /minimal plain-text verbatim answer span/i);
  assert.match(capturedSystem, /NEVER put parenthetical glosses/i);
  assert.match(capturedUser, /Answerable-Only QA/);
  assert.match(capturedUser, /exact minimal plain-text verbatim answer span/i);
});

