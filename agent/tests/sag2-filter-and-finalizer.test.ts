import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { createRetrievalHarnessExtension, type RetrievalHarnessRuntimeHandle } from "../.pi/extensions/retrieval-harness.ts";
import {
  resolveHarnessFeatureFlags,
  type NormalizedCorpusDoc,
  type ReadReceipt,
} from "../src/contracts/core-schemas.ts";
import {
  buildProportionalVerifiedReadExcerpts,
  validateCleanFinalizerCitations,
} from "../src/harness/clean-context-excerpts.ts";
import { createCleanContextFinalizer } from "../src/harness/auxiliary-verifiers.ts";
import {
  clearSag2FilterCacheForTests,
  filterSag2ExpandedTermsPostExtraction,
  filterSag2ExpandedTermsWithLlm,
  isEnumerationFanoutCandidates,
  isNoiseSag2ExpandedTerm,
  type Sag2LlmFilterConfig,
} from "../src/retrieval/sag2-filter.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

test("isNoiseSag2ExpandedTerm & filterSag2ExpandedTermsPostExtraction preserve tech tokens, names, and IDs", () => {
  const candidates = [
    { term: "we", score: 10 },
    { term: "will", score: 9 },
    { term: "s", score: 8 },
    { term: "06t14", score: 7.5 },
    { term: "into", score: 7 },
    { term: "first", score: 6.5 },
    { term: "x8", score: 6.2 },
    { term: "v2", score: 6.1 },
    { term: "p99", score: 6.0 },
    { term: "1gb", score: 5.9 },
    { term: "emma miller", score: 5.8 },
    { term: "cust-0057", score: 5.7 },
    { term: "20260420-5-f3611", score: 5.6 },
    { term: "major league baseball history first", score: 5.5 },
  ];

  assert.equal(isNoiseSag2ExpandedTerm("06t14"), true);
  assert.equal(isNoiseSag2ExpandedTerm("s"), true);
  assert.equal(isNoiseSag2ExpandedTerm("x8"), false);
  assert.equal(isNoiseSag2ExpandedTerm("p99"), false);
  assert.equal(isNoiseSag2ExpandedTerm("major league baseball history first"), false);

  const kept = filterSag2ExpandedTermsPostExtraction(candidates, 20).map((c) => c.term);
  assert.deepEqual(kept, [
    "x8",
    "v2",
    "p99",
    "1gb",
    "emma miller",
    "cust-0057",
    "20260420-5-f3611",
    "major league baseball history first",
  ]);
});

test("filterSag2ExpandedTermsWithLlm caches, fails open on 500/timeout, and auto-bypasses HERB fanout", async () => {
  clearSag2FilterCacheForTests();
  let calls = 0;
  let mode: "ok" | "error" | "slow" = "ok";

  const server = http.createServer((_req, res) => {
    calls += 1;
    if (mode === "error") {
      res.writeHead(500);
      res.end("boom");
      return;
    }
    if (mode === "slow") {
      setTimeout(() => {
        if (!res.writableEnded) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ choices: [{ message: { content: '{"keep":["alpha","beta","gamma"]}' } }] }));
        }
      }, 300);
      return;
    }
    res.writeHead(200, { "content-type": "text/event-stream" });
    const payload = JSON.stringify({
      keep: ["quant_profile", "fast-approx-v2", "prefetch_size"],
    });
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: payload } }] })}\n\n`);
    res.write("data: [DONE]\n\n");
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };
  const baseConfig: Sag2LlmFilterConfig = {
    modelId: "fast-filter-test",
    baseUrl: `http://127.0.0.1:${addr.port}`,
    apiKey: "test-key",
    timeoutMs: 1_500,
    thinking: "none",
    maxTerms: 10,
  };

  try {
    const cands = [
      { term: "quant_profile" },
      { term: "fast-approx-v2" },
      { term: "optimizer" },
      { term: "prefetch_size" },
      { term: "generic" },
    ];
    const r1 = await filterSag2ExpandedTermsWithLlm({
      question: "Which quant profile handles fast-approx-v2 prefetch?",
      candidates: cands,
      config: baseConfig,
    });
    assert.deepEqual(
      r1?.map((c) => c.term),
      ["quant_profile", "fast-approx-v2", "prefetch_size"],
    );
    assert.equal(calls, 1);

    // Second identical call should hit in-memory LRU cache without HTTP request.
    const r2 = await filterSag2ExpandedTermsWithLlm({
      question: "Which quant profile handles fast-approx-v2 prefetch?",
      candidates: cands,
      config: baseConfig,
    });
    assert.deepEqual(
      r2?.map((c) => c.term),
      ["quant_profile", "fast-approx-v2", "prefetch_size"],
    );
    assert.equal(calls, 1);

    // HERB/enumeration fanout queries must bypass LLM calls automatically.
    const herbCands = [
      { term: "cust-0057" },
      { term: "cust-0115" },
      { term: "20260420-5-f3611" },
      { term: "product_dev_feedbackforce_1" },
      { term: "emma miller" },
    ];
    assert.equal(
      isEnumerationFanoutCandidates(herbCands.map((c) => c.term)),
      true,
    );
    const rHerb = await filterSag2ExpandedTermsWithLlm({
      question: "List all Slack messages for FeedbackForce",
      candidates: herbCands,
      config: baseConfig,
    });
    assert.equal(rHerb, null);
    assert.equal(calls, 1);

    // HTTP 500 fails open cleanly.
    mode = "error";
    const rErr = await filterSag2ExpandedTermsWithLlm({
      question: "Distinct uncached question A",
      candidates: cands,
      config: baseConfig,
    });
    assert.equal(rErr, null);

    // Timeout fails open cleanly.
    mode = "slow";
    const rSlow = await filterSag2ExpandedTermsWithLlm({
      question: "Distinct uncached question B",
      candidates: cands,
      config: { ...baseConfig, timeoutMs: 50 },
    });
    assert.equal(rSlow, null);
  } finally {
    clearSag2FilterCacheForTests();
    server.close();
  }
});

test("buildProportionalVerifiedReadExcerpts includes all 10 read docs without dropping doc #10", () => {
  const docs: NormalizedCorpusDoc[] = Array.from({ length: 10 }, (_, idx) => ({
    doc_id: `doc_${idx + 1}`,
    title: `Service Doc ${idx + 1}`,
    raw_utf8_text:
      `Line 1 header of doc ${idx + 1}\n` +
      `Filler sentence `.repeat(450) +
      (idx === 9 ? "\nKey workaround: sk_poc_helio_dual (v1-hmac + v2-ecdsa, 24h TTL)" : ""),
  }));

  const store = new ByteExactSpatialStore(docs);
  for (const d of docs) {
    store.readNode({
      action: "READ_SECTION_SUBTREE",
      doc_id: d.doc_id,
    });
  }
  const receipts = store.getIssuedReceipts();
  assert.equal(receipts.length, 10);

  const excerpts = buildProportionalVerifiedReadExcerpts({
    store,
    receipts,
    assistantText: "Initial draft citing [doc_1#L1-L1]",
    totalBudgetChars: 24_000,
    minPerPrimaryDocChars: 1_200,
  });

  assert.equal(excerpts.length, 10);
  const doc10 = excerpts.find((e) => e.doc_id === "doc_10");
  assert.ok(doc10, "doc_10 must not be dropped by sequential cap break");
  const doc1 = excerpts.find((e) => e.doc_id === "doc_1");
  assert.match(doc1?.excerpt ?? "", /\[Cited Lines\]/);
});

test("createCleanContextFinalizer & retrieval-harness accept valid citations and fail open on invalid ones", async () => {
  let finalizerMode: "valid" | "bad_cite" = "valid";
  const server = http.createServer((_req, res) => {
    res.writeHead(200, { "content-type": "text/event-stream" });
    const answer =
      finalizerMode === "valid"
        ? "\\boxed{Columbus, Ohio} [doc_city#L1-L1]"
        : "\\boxed{Paris} [nonexistent_doc#L1-L1]";
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: answer } }] })}\n\n`);
    res.write(
      `data: ${JSON.stringify({
        choices: [],
        usage: { prompt_tokens: 120, completion_tokens: 24 },
      })}\n\n`,
    );
    res.write("data: [DONE]\n\n");
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };
  const docs: NormalizedCorpusDoc[] = [
    {
      doc_id: "doc_city",
      title: "City Record",
      raw_utf8_text: "Target company HQ is located in Columbus, Ohio.",
    },
  ];

  const runHarnessWithFinalizer = async () => {
    const store = new ByteExactSpatialStore(docs);
    const handlers = new Map<string, Array<(e: any, ctx: any) => Promise<any> | any>>();
    const tools = new Map<string, ToolDefinition>();
    let runtimeHandle: RetrievalHarnessRuntimeHandle | undefined;

    const fakePi = {
      on(ev: string, fn: any) {
        const list = handlers.get(ev) ?? [];
        list.push(fn);
        handlers.set(ev, list);
      },
      registerTool(def: ToolDefinition) {
        tools.set(def.name, def);
      },
    } as unknown as ExtensionAPI;

    const finalizerFn = createCleanContextFinalizer({
      modelId: "test-finalizer",
      baseUrl: `http://127.0.0.1:${addr.port}`,
      apiKey: "test-key",
      thinkingLevel: "medium",
    });

    createRetrievalHarnessExtension({
      flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS"),
      store,
      budgetOverrides: { max_wall_clock_ms: 210_000 },
      enablePreDeliveryEvaluator: false,
      enableCleanContextFinalizer: true,
      cleanContextFinalizerFn: finalizerFn,
      onRuntimeCreated: (h) => {
        runtimeHandle = h;
      },
    })(fakePi);

    const fakeCtx = {
      sessionManager: {
        getEntries: () => [],
        getBranch: () => [],
      },
      model: undefined,
      modelRegistry: { getApiKey: async () => "k" },
    };

    await handlers.get("before_agent_start")![0]!(
      { type: "before_agent_start", messageType: "user", prompt: "Where is HQ?", systemPrompt: "sys" },
      fakeCtx,
    );
    await tools
      .get("read_node")!
      .execute("tc_r1", { action: "READ_SECTION_SUBTREE", doc_id: "doc_city" }, undefined, undefined, fakeCtx as any);

    const settleRes = await handlers.get("agent_before_settle")![0]!(
      {
        outcome: "completed",
        context: {
          contextMessages: [
            { role: "assistant", content: [{ type: "text", text: "HQ is Columbus [doc_city#L1-L1]." }] },
          ],
        },
      },
      fakeCtx,
    );
    return { settleRes, runtimeHandle, receipts: store.getIssuedReceipts() };
  };

  try {
    assert.equal(validateCleanFinalizerCitations("Ok [doc_a#L1-L2]", [{ doc_id: "doc_a" } as ReadReceipt]), true);
    assert.equal(validateCleanFinalizerCitations("Bad [doc_b#L1-L2]", [{ doc_id: "doc_a" } as ReadReceipt]), false);

    finalizerMode = "valid";
    const okRun = await runHarnessWithFinalizer();
    assert.equal(okRun.settleRes, undefined);
    assert.equal(okRun.runtimeHandle?.cleanFinalAnswerText, "\\boxed{Columbus, Ohio} [doc_city#L1-L1]");
    assert.equal(okRun.runtimeHandle?.telemetry.cleanFinalizerCalls, 1);
    assert.equal(okRun.runtimeHandle?.telemetry.cleanFinalizerAccepted, 1);
    assert.ok((okRun.runtimeHandle?.budget.ledger.used_llm_input_tokens ?? 0) >= 120);

    finalizerMode = "bad_cite";
    const rejectedRun = await runHarnessWithFinalizer();
    assert.equal(rejectedRun.settleRes, undefined);
    assert.equal(rejectedRun.runtimeHandle?.cleanFinalAnswerText, undefined);
    assert.equal(rejectedRun.runtimeHandle?.telemetry.cleanFinalizerCalls, 1);
    assert.equal(rejectedRun.runtimeHandle?.telemetry.cleanFinalizerAccepted, 0);
  } finally {
    server.close();
  }
});
