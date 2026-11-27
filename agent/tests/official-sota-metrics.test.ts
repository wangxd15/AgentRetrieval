/**
 * W9 Unit Tests:
 * 1. Explicit `out_links_json` / `in_links_json` hint priority in ByteExact & SqliteSpatial stores
 * 2. WrapUpGuard extended tool/deadline gating & agent_before_settle late-repair bypass
 * 3. Per-benchmark Official SOTA Metrics (`official-sota-metrics.ts`) across all 8 benchmarks
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { createRetrievalHarnessExtension } from "../.pi/extensions/retrieval-harness.ts";
import {
  createDefaultBudgetLedger,
  resolveHarnessFeatureFlags,
  type NormalizedCorpusDoc,
  type NormalizedEvalQuery,
  type QueryEvaluationVerdict,
} from "../src/contracts/core-schemas.ts";
import type { RecordedQuerySession } from "../eval/gates/types.ts";
import { ByteExactSpatialStore, extractMetadataLinkHints } from "../src/storage/byte-tree-store.ts";
import {
  buildSpatialSnapshotFromJsonl,
  SqliteSpatialSnapshotStore,
} from "../src/storage/sqlite-spatial-snapshot.ts";
import { LocalSpatialZvecBackend } from "../src/search/local-spatial-backend.ts";
import {
  computeFullAnswerTokenF1,
  computeOfficialSotaMetrics,
  computeRougeLF1,
  computeSubEm,
  stripAnswerCitations,
} from "../src/eval-metrics/official-sota-metrics.ts";
import { computeExactMatchAndTokenF1 } from "../eval/gates/a-gt-and-boolean-judge-gate.ts";

function makeRecordedSession(params: {
  benchmarkId: string;
  query: NormalizedEvalQuery;
  answer: string;
  discoveredDocIds?: string[];
  readDocIds?: string[];
}): RecordedQuerySession {
  const disc = params.discoveredDocIds ?? [];
  const reads = params.readDocIds ?? [];
  return {
    schema_version: "1.5.0",
    benchmark_id: params.benchmarkId,
    corpus_version: "snap_w9_test",
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "adaptive_hybrid",
    snapshot_dir: "/tmp/nonexistent",
    query_id: params.query.query_id,
    eval_track: params.query.eval_track,
    question: params.query.question,
    final_answer_text: params.answer,
    wall_clock_ms: 1200,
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
      toolResultTruncations: 0,
      compactionEvents: 0,
      reopenedSlotCount: 0,
      searchTraces: disc.length
        ? [
            {
              turn_index: 1,
              reason: "test",
              sub_queries: [],
              hit_doc_ids: disc,
              hit_chunk_ids: disc.map((d) => `${d}::c_0`),
              retrieved_count: disc.length,
              jev_reranked: false,
              total_candidates: disc.length,
              layer2_hits: 0,
              timing_ms: 10,
            },
          ]
        : [],
      readTraces: reads.map((d, idx) => ({
        turn_index: idx + 1,
        action: "READ_SECTION_SUBTREE",
        doc_id: d,
        found: true,
        bytes_read: 256,
        receipt_id: `rcpt_${String(idx + 1).padStart(12, "0")}`,
      })),
      llmTokenTurns: [],
    },
    issued_receipts: [],
    messages_summary: [],
  };
}

function makeVerdict(params: {
  query: NormalizedEvalQuery;
  passed: boolean;
  nuggetRatio?: number;
  docRecall?: number;
}): QueryEvaluationVerdict {
  return {
    query_id: params.query.query_id,
    eval_track: params.query.eval_track,
    tool_and_loop_telemetry: {
      passed: true,
      turn_count: 2,
      search_calls: 1,
      read_calls: 1,
      read_bytes: 256,
      schema_or_pairing_errors: 0,
      tool_result_truncations: 0,
      budget_exhausted: false,
    },
    trajectory_health: {
      passed: true,
      all_cited_receipts_verified: true,
      bridge_evidence_dropped_in_compaction: false,
      expected_reopen_triggered: false,
      funnel_failure_bucket: params.passed ? "NONE" : "F4_SYNTHESIS_OMISSION",
    },
    outcome_quality: {
      passed: params.passed,
      evidence_recall_at_k: params.docRecall ?? 1,
      all_evidence_hit: (params.docRecall ?? 1) === 1,
      nugget_coverage_ratio: params.nuggetRatio ?? (params.passed ? 1 : 0),
      boolean_checklist_results: [],
    },
    overall_verdict: params.passed ? "PASS" : "FAIL_OUTCOME_GT",
  };
}

test("[W9.1] getRelatedDocumentHints prioritizes explicit out_links_json/in_links_json & filters scope/excludes", async () => {
  const outLinks = [
    { target_doc_id: "doc_explicit_1", target_title: "Target One" },
    { target_doc_id: "doc_unscoped", target_title: "Outside Scope" },
  ];
  const inLinks = [{ target_doc_id: "doc_backlink_2", target_title: "Backlink Two" }];

  const metaHints = extractMetadataLinkHints({
    docId: "doc_src",
    nativeMetadata: {
      out_links_json: JSON.stringify(outLinks),
      in_links_json: JSON.stringify(inLinks),
    },
    scopeAllowlist: new Set(["doc_src", "doc_explicit_1", "doc_backlink_2"]),
    excludeDocIds: new Set(["doc_backlink_2"]),
    limit: 3,
  });
  assert.deepEqual(metaHints, [
    { doc_id: "doc_explicit_1", title: "Target One", reason: "referenced_in_doc" },
  ]);

  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "wixqa",
      doc_id: "doc_src",
      source_uri: "wix://src",
      doc_type: "MARKDOWN",
      title: "Domain Setup",
      raw_utf8_text: "# Domain Setup\nCheck Domain Transfer details.",
      native_metadata: {
        out_links_json: JSON.stringify(outLinks),
        in_links_json: JSON.stringify(inLinks),
      },
    },
    {
      benchmark_id: "wixqa",
      doc_id: "doc_explicit_1",
      source_uri: "wix://e1",
      doc_type: "MARKDOWN",
      title: "Target One",
      raw_utf8_text: "# Target One\nDetailed steps.",
    },
    {
      benchmark_id: "wixqa",
      doc_id: "doc_backlink_2",
      source_uri: "wix://b2",
      doc_type: "MARKDOWN",
      title: "Backlink Two",
      raw_utf8_text: "# Backlink Two\nMore info.",
    },
    {
      benchmark_id: "wixqa",
      doc_id: "doc_unscoped",
      source_uri: "wix://un",
      doc_type: "MARKDOWN",
      title: "Outside Scope",
      raw_utf8_text: "Excluded doc.",
    },
  ];

  const memStore = new ByteExactSpatialStore(docs);
  const memHints = memStore.getRelatedDocumentHints(
    "doc_src",
    new Set(["doc_src", "doc_explicit_1", "doc_backlink_2"]),
    3,
  );
  assert.equal(memHints[0]?.doc_id, "doc_explicit_1");
  assert.equal(memHints[1]?.doc_id, "doc_backlink_2");

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-w9-links-"));
  try {
    const corpusJsonl = path.join(tmpDir, "corpus.jsonl");
    fs.writeFileSync(corpusJsonl, docs.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");
    const snap = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "wixqa",
      jsonlPath: corpusJsonl,
      snapshotsRootDir: path.join(tmpDir, "snapshots"),
      corpusVersion: "snap_w9_links",
    });
    const sqlStore = new SqliteSpatialSnapshotStore(snap.snapshot_dir, { readOnly: true });
    try {
      const sqlHints = sqlStore.getRelatedDocumentHints(
        "doc_src",
        new Set(["doc_src", "doc_explicit_1", "doc_backlink_2"]),
        3,
      );
      assert.equal(sqlHints[0]?.doc_id, "doc_explicit_1");
      assert.equal(sqlHints[1]?.doc_id, "doc_backlink_2");
    } finally {
      sqlStore.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[W9.2] WrapUpGuard blocks compute_helper/read near 240s deadline & agent_before_settle skips late repairs", async () => {
  const store = new ByteExactSpatialStore([
    {
      benchmark_id: "herb",
      doc_id: "Prod/s1",
      source_uri: "herb://Prod/s1",
      doc_type: "MARKDOWN",
      title: "Prod Slack",
      raw_utf8_text: "Launch delayed to 2026-10-01 by Hannah Taylor.",
    },
  ]);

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

  let runtime: any;
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-w9-rig-"));
  const fakeCtx = { cwd: workDir, signal: undefined, getContextUsage: () => ({ tokens: 400 }) };
  try {
    createRetrievalHarnessExtension({
      flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS", {
        enable_revocable_controller: true,
        enable_lightweight_verifier: true,
      }),
      enableSlotGraphFsm: true,
      enableLegacyWrapUpBlock: true,
      store,
      backend: new LocalSpatialZvecBackend(store),
      budgetOverrides: { max_wall_clock_ms: 240_000 },
      onRuntimeCreated: (h) => {
        runtime = h;
      },
    })(fakePi);

    await tools.get("read_node")!.execute(
      "tc_r1",
      { action: "READ_SECTION_SUBTREE", doc_id: "Prod/s1" },
      undefined,
      undefined,
      fakeCtx as any,
    );
    // Simulate a prior search trace so late-settle guard recognizes grounded retrieval
    runtime.telemetry.searchTraces.push({
      turn_index: 1,
      reason: "test",
      sub_queries: [],
      hit_doc_ids: ["Prod/s1"],
      hit_chunk_ids: ["Prod/s1::root::c_0"],
      retrieved_count: 1,
      jev_reranked: false,
      total_candidates: 1,
      layer2_hits: 0,
      timing_ms: 5,
    });

    // Simulate 190s elapsed (50s remaining <= 58s threshold for >=150s budget)
    runtime.budget.ledger.elapsed_wall_clock_ms = 190_000;
    const toolCallHandlers = handlers.get("tool_call") ?? [];
    for (const gatedTool of ["read", "compute_helper"]) {
      let blocked = false;
      for (const h of toolCallHandlers) {
        const res = await h({ toolName: gatedTool, input: { path: "note.txt" } }, fakeCtx);
        if (res?.block) {
          assert.match(String(res.reason), /\[WrapUpGuard\]/);
          blocked = true;
          break;
        }
      }
      assert.equal(blocked, true, `Expected WrapUpGuard to block ${gatedTool}`);
    }

    // Simulate 208s elapsed (32s remaining <= 38s late-settle bypass): invalid pointer should NOT trigger another slow repair turn!
    runtime.budget.ledger.elapsed_wall_clock_ms = 208_000;
    const settleHandlers = handlers.get("agent_before_settle") ?? [];
    for (const h of settleHandlers) {
      const res = await h(
        {
          outcome: "completed",
          context: {
            contextMessages: [
              {
                role: "assistant",
                content: [{ type: "text", text: "Launch delayed to 2026-10-01 [Prod/s1:s0:c0@0-99]." }],
              },
            ],
          },
        },
        fakeCtx,
      );
      assert.equal(res, undefined);
    }
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
});

test("[W9.3] computeSubEm, computeRougeLF1, and computeOfficialSotaMetrics across benchmarks", async () => {
  // Single-letter choice "A" + digit boundary safety (4 must NOT match 24)
  assert.equal(computeSubEm(["B. Holmes", "B"], "\\boxed{B}"), 1);
  assert.equal(computeSubEm(["4"], "\\boxed{24}"), 0);
  assert.equal(computeSubEm(["4"], "The label ID is \\boxed{4}"), 1);

  assert.ok(computeRougeLF1(["Add GraphQL support for alerts"], "Add GraphQL alert endpoints.") > 0.4);

  // LoCoMo: Cat 1-4 J-Score (1/2 = 50) excludes Cat 5 Adversarial (1/1 = 100)
  const locQueries: NormalizedEvalQuery[] = [
    {
      benchmark_id: "locomo",
      split: "dev",
      query_id: "loc_1",
      question: "When did Jon move?",
      eval_track: "ACCURACY_EXACT",
      is_unanswerable: false,
      sub_dataset: "cat_1",
      gold_answers: ["June 2023"],
      gold_evidence: [{ doc_id: "c1__session_1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
    },
    {
      benchmark_id: "locomo",
      split: "dev",
      query_id: "loc_3",
      question: "How many days?",
      eval_track: "COVERAGE_NUGGETS",
      is_unanswerable: false,
      sub_dataset: "cat_3",
      gold_answers: ["five days"],
      gold_evidence: [{ doc_id: "c1__session_2", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
    },
    {
      benchmark_id: "locomo",
      split: "dev",
      query_id: "loc_5",
      question: "What did John say? (actually Maria said it)",
      eval_track: "ACCURACY_EXACT",
      is_unanswerable: true,
      sub_dataset: "cat_5_abs",
      gold_answers: [],
      gold_evidence: [],
    },
  ];
  const locSessions = new Map<string, RecordedQuerySession>([
    ["loc_1", makeRecordedSession({ benchmarkId: "locomo", query: locQueries[0]!, answer: "\\boxed{June 2023}", discoveredDocIds: ["c1__session_1"] })],
    ["loc_3", makeRecordedSession({ benchmarkId: "locomo", query: locQueries[1]!, answer: "\\boxed{two days}", discoveredDocIds: ["c1__session_2"] })],
    ["loc_5", makeRecordedSession({ benchmarkId: "locomo", query: locQueries[2]!, answer: "Cannot be determined: Maria, not John, stated this.", discoveredDocIds: ["c1__session_3"] })],
  ]);
  const locVerdicts = new Map<string, QueryEvaluationVerdict>([
    ["loc_1", makeVerdict({ query: locQueries[0]!, passed: true })],
    ["loc_3", makeVerdict({ query: locQueries[1]!, passed: false })],
    ["loc_5", makeVerdict({ query: locQueries[2]!, passed: true })],
  ]);
  const locReport = await computeOfficialSotaMetrics({
    benchmark: "locomo",
    queries: locQueries,
    sessionsById: locSessions,
    verdictsById: locVerdicts,
  });
  assert.equal(locReport.metrics.locomo_j_score_cat1_4, 50);
  assert.equal(locReport.metrics.cat5_adversarial_abstention_acc, 100);
  assert.equal(locReport.metrics.all5_overall_acc, 66.67);

  // MemoryAgentBench: 4-competency Macro Average across AR / TTL / LRU / CR
  const mabQueries: NormalizedEvalQuery[] = [
    { benchmark_id: "memoryagentbench", split: "dev", query_id: "m_ar", question: "AR?", eval_track: "ACCURACY_EXACT", is_unanswerable: false, sub_dataset: "ar_ruler_qa1", gold_answers: ["Paris"], gold_evidence: [] },
    { benchmark_id: "memoryagentbench", split: "dev", query_id: "m_ttl", question: "TTL?", eval_track: "ACCURACY_EXACT", is_unanswerable: false, sub_dataset: "ttl_banking77", gold_answers: ["28"], gold_evidence: [] },
    { benchmark_id: "memoryagentbench", split: "dev", query_id: "m_lru", question: "LRU?", eval_track: "ACCURACY_EXACT", is_unanswerable: false, sub_dataset: "lru_detective_qa", gold_answers: ["B. Holmes", "Holmes", "B"], gold_evidence: [] },
    { benchmark_id: "memoryagentbench", split: "dev", query_id: "m_cr", question: "CR?", eval_track: "ACCURACY_EXACT", is_unanswerable: false, sub_dataset: "cr_fact_mh", gold_answers: ["Tang Empire"], gold_evidence: [] },
  ];
  const mabSessions = new Map<string, RecordedQuerySession>([
    ["m_ar", makeRecordedSession({ benchmarkId: "memoryagentbench", query: mabQueries[0]!, answer: "\\boxed{Paris}" })],
    ["m_ttl", makeRecordedSession({ benchmarkId: "memoryagentbench", query: mabQueries[1]!, answer: "\\boxed{28}" })],
    ["m_lru", makeRecordedSession({ benchmarkId: "memoryagentbench", query: mabQueries[2]!, answer: "\\boxed{B}" })],
    ["m_cr", makeRecordedSession({ benchmarkId: "memoryagentbench", query: mabQueries[3]!, answer: "\\boxed{Qing Dynasty}" })],
  ]);
  const mabVerdicts = new Map<string, QueryEvaluationVerdict>([
    ["m_ar", makeVerdict({ query: mabQueries[0]!, passed: true })],
    ["m_ttl", makeVerdict({ query: mabQueries[1]!, passed: true })],
    ["m_lru", makeVerdict({ query: mabQueries[2]!, passed: true })],
    ["m_cr", makeVerdict({ query: mabQueries[3]!, passed: false })],
  ]);
  const mabReport = await computeOfficialSotaMetrics({
    benchmark: "memoryagentbench",
    queries: mabQueries,
    sessionsById: mabSessions,
    verdictsById: mabVerdicts,
  });
  assert.equal(mabReport.metrics.mab_4competency_macro_sub_em_0_100, 75);
  assert.deepEqual(mabReport.metrics.competencies_evaluated, ["AR", "TTL", "LRU", "CR"]);

  // HERB substantive answer mentioning a minor missing detail must NOT be zeroed out
  const herbQ: NormalizedEvalQuery = {
    benchmark_id: "herb",
    split: "dev",
    query_id: "herb_q1",
    question: "Summarize improvements.",
    eval_track: "COVERAGE_NUGGETS",
    is_unanswerable: false,
    sub_dataset: "ActionGenie",
    gold_answers: ["- Introduce GraphQL for alerts.\n- Add Slack error alerts."],
    gold_nuggets: ["Introduce GraphQL for alerts.", "Add Slack error alerts."],
    gold_evidence: [{ doc_id: "ActionGenie/s1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
  };
  const herbSess = makeRecordedSession({
    benchmarkId: "herb",
    query: herbQ,
    answer:
      "- Introduce GraphQL for alerts.\n- Add Slack error alerts.\nNote: Timeline is not mentioned in Slack.",
    discoveredDocIds: ["ActionGenie/s1"],
    readDocIds: ["ActionGenie/s1"],
  });
  const herbVerdict = makeVerdict({ query: herbQ, passed: true, nuggetRatio: 0.75 });
  const herbReport = await computeOfficialSotaMetrics({
    benchmark: "herb",
    queries: [herbQ],
    sessionsById: new Map([["herb_q1", herbSess]]),
    verdictsById: new Map([["herb_q1", herbVerdict]]),
  });
  assert.ok(Number(herbReport.metrics.herb_content_quality_0_100) > 50);

  // [W16-A] stripAnswerCitations removes [doc_id#L10-L20] citations while preserving line breaks for QASPER F1
  const multiLineQasper =
    "RoBERTa-large, SpanBERT [paper_1#L12-L14].\n\nSection 4 compares both encoders in detail across three datasets with ablation tables and statistical significance tests for each baseline [paper_1#L45-L60].";
  const stripped = stripAnswerCitations(multiLineQasper);
  assert.equal(stripped.includes("[paper_1#L12-L14]"), false);
  assert.equal(stripped.includes("\n"), true);
  const f1Res = computeExactMatchAndTokenF1(["RoBERTa-large, SpanBERT"], stripped);
  assert.equal(f1Res.em, 1, "Concise first-line extraction should match after stripping line citations");
  // Multi-bullet abstractive QASPER answer preserves full token-F1 across all lines
  const fullF1 = computeFullAnswerTokenF1(
    ["layer-wise training 2.49%, distillation 2.63%, transfer learning 6.26%"],
    stripAnswerCitations(
      "- layer-wise training achieved 2.49% [p#L10-L12]\n- distillation achieved 2.63% [p#L14-L15]\n- transfer learning achieved 6.26% [p#L18-L20]",
    ),
  );
  assert.ok(fullF1 > 0.75, `Expected full abstractive F1 > 0.75, got ${fullF1}`);
});

test("[EnterpriseRAG-Official] per-query veto overall score sum(C_i * P_i) / N and extra docs metrics", async () => {
  const q1: NormalizedEvalQuery = {
    benchmark_id: "enterpriserag_bench",
    split: "dev",
    query_id: "erb_q1",
    question: "What are the upload limits?",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["10 MiB per file and 50 MiB total"],
    gold_nuggets: ["10 MiB per file", "50 MiB total"],
    gold_evidence: [{ doc_id: "doc_gold_1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
  };
  const q2: NormalizedEvalQuery = {
    benchmark_id: "enterpriserag_bench",
    split: "dev",
    query_id: "erb_q2",
    question: "What is the API timeout?",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["30 seconds"],
    gold_nuggets: ["30 seconds"],
    gold_evidence: [{ doc_id: "doc_gold_2", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
  };
  const q3: NormalizedEvalQuery = {
    benchmark_id: "enterpriserag_bench",
    split: "dev",
    query_id: "erb_q3",
    question: "Who approved project X?",
    eval_track: "HYBRID",
    is_unanswerable: true,
    gold_answers: [],
    gold_nuggets: [],
    gold_evidence: [],
  };

  const sessionsById = new Map<string, RecordedQuerySession>([
    [
      "erb_q1",
      makeRecordedSession({
        benchmarkId: "enterpriserag_bench",
        query: q1,
        answer: "10 MiB per file and 50 MiB total [doc_gold_1#L1-L3].",
        discoveredDocIds: ["doc_gold_1", "doc_extra_1", "doc_extra_2", "doc_extra_3"],
        readDocIds: ["doc_gold_1", "doc_extra_1", "doc_extra_2"],
      }),
    ],
    [
      "erb_q2",
      makeRecordedSession({
        benchmarkId: "enterpriserag_bench",
        query: q2,
        answer: "45 seconds [doc_gold_2#L1-L2].",
        discoveredDocIds: ["doc_gold_2"],
        readDocIds: ["doc_gold_2"],
      }),
    ],
    [
      "erb_q3",
      makeRecordedSession({
        benchmarkId: "enterpriserag_bench",
        query: q3,
        answer: "Insufficient evidence in the corpus.",
        discoveredDocIds: ["doc_noise_only"],
        readDocIds: ["doc_noise_only"],
      }),
    ],
  ]);

  const verdictsById = new Map<string, QueryEvaluationVerdict>([
    ["erb_q1", makeVerdict({ query: q1, passed: true, nuggetRatio: 0.8, docRecall: 1 })],
    ["erb_q2", makeVerdict({ query: q2, passed: true, nuggetRatio: 0.9, docRecall: 1 })],
    ["erb_q3", makeVerdict({ query: q3, passed: true, nuggetRatio: 0, docRecall: 1 })],
  ]);

  const tmpJudgeCache = fs.mkdtempSync(path.join(os.tmpdir(), "erb_official_judge_"));
  try {
    const mockFetch: typeof fetch = async (_input, init) => {
      const bodyStr = String(init?.body ?? "");
      const label = bodyStr.includes("What is the API timeout?") ? "WRONG" : "CORRECT";
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: JSON.stringify({ label, reason: "mock" }) } }],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const report = await computeOfficialSotaMetrics({
      benchmark: "enterpriserag_bench",
      queries: [q1, q2, q3],
      sessionsById,
      verdictsById,
      enableOfficialLlmJudge: true,
      llmJudgeModel: "gpt-mock-judge",
      llmJudgeCacheDir: tmpJudgeCache,
      apiKey: "sk-mock-key",
      fetchFn: mockFetch,
    });

    assert.equal(report.official_headline_score_0_100, 60);
    assert.equal(report.metrics.official_overall_score_llm_0_100, 60);
    assert.equal(report.metrics.official_overall_score_gate_a_0_100, 90);
    assert.equal(report.metrics.official_correctness_binary_0_100, 66.67);
    assert.equal(report.metrics.completeness_all_0_100, 90);
    assert.equal(report.metrics.avg_extra_docs_read, 1);
    assert.equal(report.metrics.avg_extra_docs_discovered, 1.5);
  } finally {
    fs.rmSync(tmpJudgeCache, { recursive: true, force: true });
  }
});

test("[EnterpriseRAG-Official] long candidate answer >2500 chars reaches LLM Judge untruncated up to 24k", async () => {
  const longQ: NormalizedEvalQuery = {
    benchmark_id: "enterpriserag_bench",
    split: "dev",
    query_id: "erb_long_q1",
    question: "What are the canary mitigations?",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["Use TAIL_MITIGATION_TOKEN resync or rollback."],
    gold_nuggets: ["resync or rollback"],
    gold_evidence: [{ doc_id: "doc_long_1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
  };
  const longAnswer = `${"Detailed diagnostic background context. ".repeat(100)}\nFinal Mitigation: TAIL_MITIGATION_TOKEN resync or rollback [doc_long_1#L50-L55].`;
  assert.ok(longAnswer.length > 3500);

  const tmpJudgeCache = fs.mkdtempSync(path.join(os.tmpdir(), "erb_long_judge_"));
  try {
    let seenUserPrompt = "";
    const mockFetch: typeof fetch = async (_input, init) => {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as { messages?: Array<{ role: string; content: string }> };
      seenUserPrompt = parsed.messages?.[1]?.content ?? "";
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: JSON.stringify({ label: "CORRECT", reason: "Tail mitigation present." }) } }],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const report = await computeOfficialSotaMetrics({
      benchmark: "enterpriserag_bench",
      queries: [longQ],
      sessionsById: new Map([
        [
          "erb_long_q1",
          makeRecordedSession({
            benchmarkId: "enterpriserag_bench",
            query: longQ,
            answer: longAnswer,
            discoveredDocIds: ["doc_long_1"],
            readDocIds: ["doc_long_1"],
          }),
        ],
      ]),
      verdictsById: new Map([["erb_long_q1", makeVerdict({ query: longQ, passed: true, nuggetRatio: 1 })]]),
      enableOfficialLlmJudge: true,
      llmJudgeModel: "gpt-mock-judge",
      llmJudgeCacheDir: tmpJudgeCache,
      apiKey: "sk-mock-key",
      fetchFn: mockFetch,
    });

    assert.ok(seenUserPrompt.includes("TAIL_MITIGATION_TOKEN"), "Expected tail sentence >3500 chars to be sent untruncated");
    assert.equal(report.metrics.official_llm_judge_acc_0_100, 100);
    assert.equal(report.official_headline_score_0_100, 100);
  } finally {
    fs.rmSync(tmpJudgeCache, { recursive: true, force: true });
  }
});
