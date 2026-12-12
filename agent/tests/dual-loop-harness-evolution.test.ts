import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { EvaluatedQueryRecord, RecordedQuerySession, RunCheckReport } from "../eval/gates/types.ts";
import {
  loadHarnessCandidateOverrides,
} from "../session-runner.ts";
import {
  CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT,
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
} from "../src/harness/auxiliary-verifiers.ts";
import {
  DualLoopHarnessEvolver,
  ParetoFrontierPool,
  applySurgicalPromptPatch,
  buildAttributionReport,
  evaluateThreeTierGates,
  lintMutationProposal,
  mergeParetoCandidates,
  renderAttributionMarkdown,
  sampleStratifiedRandomQueryIds,
  type BenchmarkEvaluatorAdapter,
  type HarnessCandidate,
  type ParetoEntry,
  type ReflectiveProposer,
  type StageEvalMetrics,
} from "../src/evolution/index.ts";

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeRecord(params: {
  queryId: string;
  benchmarkId: string;
  verdict: "PASS" | "FAIL_TOOL_LOOP" | "FAIL_TRAJECTORY" | "FAIL_OUTCOME_GT";
  funnel: "NONE" | "F1_LEXICAL_MISS" | "F2_BRIDGE_MISS" | "F3_PRUNED_EARLY" | "F4_SYNTHESIS_OMISSION" | "F5_PREMATURE_OR_LOOP";
  recall?: number;
  violations?: string[];
  evalTrack?: "ACCURACY_EXACT" | "COVERAGE_NUGGETS" | "HYBRID";
}): EvaluatedQueryRecord {
  const passed = params.verdict === "PASS";
  const resolvedTrack =
    params.evalTrack ?? (params.benchmarkId === "musique" ? "ACCURACY_EXACT" : "COVERAGE_NUGGETS");
  return {
    benchmark_id: params.benchmarkId,
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    corpus_version: "snap_test",
    excluded_from_doc_recall_denominator: false,
    total_llm_tokens: 50_000,
    wall_clock_ms: 25_000,
    verdict: {
      query_id: params.queryId,
      eval_track: resolvedTrack,
      tool_and_loop_telemetry: {
        passed: params.verdict !== "FAIL_TOOL_LOOP",
        turn_count: 5,
        bm25_search_calls: 2,
        read_node_calls: 3,
        total_read_bytes: 2048,
        duplicate_query_blocks: 0,
        schema_or_pairing_errors: 0,
        max_no_progress_streak: 0,
        violation_reasons: params.violations ?? [],
      },
      trajectory_health: {
        passed: params.verdict !== "FAIL_TRAJECTORY" && params.verdict !== "FAIL_TOOL_LOOP",
        all_cited_receipts_verified: true,
        bridge_evidence_dropped_in_compaction: false,
        expected_reopen_triggered: true,
        funnel_failure_bucket: params.funnel,
      },
      outcome_quality: {
        passed,
        evidence_recall_at_k: params.recall ?? (passed ? 1 : 0.5),
        all_evidence_hit: (params.recall ?? (passed ? 1 : 0.5)) >= 1,
        nugget_coverage_ratio: passed ? 1 : 0.3,
        boolean_checklist_results: [
          {
            check_id: params.benchmarkId === "musique" ? "exact_answer_equivalence" : "nugget_1",
            question: "Check",
            passed,
            evidence_quote: "quote",
          },
        ],
      },
      overall_verdict: params.verdict,
    },
  };
}

function makeSession(params: {
  queryId: string;
  benchmarkId: string;
  finalAnswer: string;
  errorMessage?: string;
}): RecordedQuerySession {
  return {
    schema_version: "1.5.0",
    benchmark_id: params.benchmarkId,
    corpus_version: "snap_test",
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "adaptive_hybrid",
    snapshot_dir: "/tmp/snap",
    query_id: params.queryId,
    eval_track: params.benchmarkId === "musique" ? "ACCURACY_EXACT" : "COVERAGE_NUGGETS",
    question: `Sample question for ${params.queryId}?`,
    final_answer_text: params.finalAnswer,
    wall_clock_ms: 25_000,
    aborted_or_timed_out: false,
    ...(params.errorMessage ? { error_message: params.errorMessage } : {}),
    turn_count: 5,
    budget_ledger: {
      max_llm_input_tokens: 650000,
      used_llm_input_tokens: 45000,
      max_llm_output_tokens: 24000,
      used_llm_output_tokens: 1500,
      max_search_calls: 8,
      used_search_calls: 2,
      max_read_bytes: 262144,
      used_read_bytes: 2048,
      max_jev_calls: 32,
      used_jev_calls: 2,
      max_subagent_spawns: 0,
      used_subagent_spawns: 0,
      max_wall_clock_ms: 300000,
      elapsed_wall_clock_ms: 25000,
    },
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
          reason: "search",
          sub_queries: [{ qi_id: "q1", target_slot_id: "s1", qi_text: "bridge entity query" }],
          hit_doc_ids: ["d1"],
          hit_chunk_ids: ["c1"],
          retrieved_count: 1,
          jev_reranked: true,
          total_candidates: 10,
          layer2_hits: 1,
          timing_ms: 15,
        },
      ],
      readTraces: [],
      m3SearchTraces: [],
      llmTokenTurns: [],
    },
    issued_receipts: [],
    messages_summary: [],
  };
}

function writeSyntheticRun(
  rootDir: string,
  benchmarkId: string,
  items: Array<{ rec: EvaluatedQueryRecord; sess: RecordedQuerySession }>,
): void {
  const runDir = path.join(rootDir, `agent_w5_adaptive_hybrid_${benchmarkId}`);
  const sessDir = path.join(runDir, "sessions");
  fs.mkdirSync(sessDir, { recursive: true });
  const passCount = items.filter((i) => i.rec.verdict.overall_verdict === "PASS").length;
  const report: RunCheckReport = {
    ok: true,
    command: "run-check",
    schema_version: "1.5.0",
    run_dir: runDir,
    benchmark_id: benchmarkId,
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    corpus_version: "snap_test",
    judge_mode: "jev-1.14.0",
    total_evaluated: items.length,
    pass_count: passCount,
    pass_rate: passCount / Math.max(1, items.length),
    process_compliance_rate: 1,
    doc_recall_denominator_count: items.length,
    mean_evidence_recall_at_k: 0.9,
    mean_nugget_coverage_ratio: 0.8,
    avg_tokens_per_query: 50_000,
    avg_search_calls_per_query: 2,
    avg_read_node_calls_per_query: 3,
    avg_wall_clock_ms: 25_000,
    verdict_counts: {
      PASS: passCount,
      FAIL_TOOL_LOOP: items.filter((i) => i.rec.verdict.overall_verdict === "FAIL_TOOL_LOOP").length,
      FAIL_TRAJECTORY: items.filter((i) => i.rec.verdict.overall_verdict === "FAIL_TRAJECTORY").length,
      FAIL_OUTCOME_GT: items.filter((i) => i.rec.verdict.overall_verdict === "FAIL_OUTCOME_GT").length,
    },
    funnel_counts: {},
    records: items.map((i) => i.rec),
  };
  fs.writeFileSync(path.join(runDir, "run_check_report.json"), JSON.stringify(report, null, 2));
  for (const item of items) {
    fs.writeFileSync(
      path.join(sessDir, `${item.rec.verdict.query_id}.json`),
      JSON.stringify(item.sess, null, 2),
    );
  }
}

test("[Evolution-1] Outer-loop attribution classifies F1..F5, sub-clusters & prioritizes actionable failures ahead of upstream blips", () => {
  const tmp = makeTempDir("evo-attr-");
  try {
    writeSyntheticRun(tmp, "musique", [
      {
        rec: makeRecord({ queryId: "q_pass_1", benchmarkId: "musique", verdict: "PASS", funnel: "NONE" }),
        sess: makeSession({ queryId: "q_pass_1", benchmarkId: "musique", finalAnswer: "\\boxed{Paris}" }),
      },
      {
        rec: makeRecord({ queryId: "q_abstain", benchmarkId: "musique", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }),
        sess: makeSession({ queryId: "q_abstain", benchmarkId: "musique", finalAnswer: "\\boxed{Insufficient evidence}" }),
      },
      {
        rec: makeRecord({ queryId: "q_tex", benchmarkId: "musique", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }),
        sess: makeSession({ queryId: "q_tex", benchmarkId: "musique", finalAnswer: "\\boxed{5 \\text{ games}}" }),
      },
      {
        rec: makeRecord({
          queryId: "q_upstream",
          benchmarkId: "musique",
          verdict: "FAIL_TOOL_LOOP",
          funnel: "F5_PREMATURE_OR_LOOP",
          violations: ["ABORTED_OR_TRANSPORT_ERROR(timeout)"],
        }),
        sess: makeSession({
          queryId: "q_upstream",
          benchmarkId: "musique",
          finalAnswer: "",
          errorMessage: "upstream stream timeout",
        }),
      },
    ]);
    writeSyntheticRun(tmp, "herb", [
      {
        rec: makeRecord({ queryId: "herb_ok", benchmarkId: "herb", verdict: "PASS", funnel: "NONE" }),
        sess: makeSession({ queryId: "herb_ok", benchmarkId: "herb", finalAnswer: "Complete answer." }),
      },
      {
        rec: makeRecord({ queryId: "herb_miss", benchmarkId: "herb", verdict: "FAIL_OUTCOME_GT", funnel: "F2_BRIDGE_MISS", recall: 0.4 }),
        sess: makeSession({ queryId: "herb_miss", benchmarkId: "herb", finalAnswer: "Partial answer." }),
      },
    ]);

    const attr = buildAttributionReport([tmp], { errorBatchSize: 10, guardBatchSize: 10 });
    assert.equal(attr.total_evaluated, 6);
    assert.equal(attr.total_pass, 2);
    assert.equal(attr.total_fail, 4);
    assert.equal(attr.sub_cluster_histogram.false_abstention, 1);
    assert.equal(attr.sub_cluster_histogram.tex_wrapper_in_box, 1);
    assert.equal(attr.sub_cluster_histogram.upstream_transport_error, 1);
    assert.equal(attr.sub_cluster_histogram.multi_hop_bridge_break, 1);

    // Upstream blip must be ranked below actionable harness failures
    const lastCluster = attr.prioritized_clusters[attr.prioritized_clusters.length - 1]!;
    assert.equal(lastCluster.sub_cluster, "upstream_transport_error");
    assert.equal(lastCluster.actionable_for_harness, false);
    assert.ok(attr.error_focus_query_ids_by_benchmark.musique!.includes("q_abstain"));
    assert.deepEqual(attr.guard_pass_query_ids_by_benchmark.herb, ["herb_ok"]);

    const md = renderAttributionMarkdown(attr);
    assert.match(md, /Prioritized Failure Clusters/);
    assert.match(md, /F2_BRIDGE_MISS::multi_hop_bridge_break/);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("[Evolution-2] Anti-overfit linter blocks leaked QIDs, benchmark names, no-ops & bloat while accepting clean general rules", () => {
  const baseText = "Always read top-ranked unread primary documents before concluding.";

  const leakedQid = lintMutationProposal(
    {
      target_component: "system_prompt",
      diagnosis: "fix",
      change_summary: "leaked",
      proposed_text: `${baseText} Handle query 2hop__1234_5678 specially.`,
    },
    { currentText: baseText, diagnosticQueryIds: ["2hop__1234_5678"] },
  );
  assert.equal(leakedQid.ok, false);
  assert.ok(leakedQid.reasons.some((r) => r.startsWith("LEAKED_QUERY_ID")));

  const benchName = lintMutationProposal(
    {
      target_component: "system_prompt",
      diagnosis: "fix",
      change_summary: "hardcoded bench",
      proposed_text: `${baseText} On MuSiQue always output boxed entities.`,
    },
    { currentText: baseText },
  );
  assert.equal(benchName.ok, false);
  assert.ok(benchName.reasons.some((r) => r.startsWith("HARDCODED_BENCHMARK_NAME:musique")));

  const bloat = lintMutationProposal(
    {
      target_component: "system_prompt",
      diagnosis: "fix",
      change_summary: "bloat",
      proposed_text: `${baseText}\n${"extra rule ".repeat(300)}`,
    },
    { currentText: baseText },
  );
  assert.equal(bloat.ok, false);
  assert.ok(bloat.reasons.some((r) => r.startsWith("PROMPT_BLOAT")));

  const clean = lintMutationProposal(
    {
      target_component: "system_prompt",
      diagnosis: "close bridge hops cleanly",
      change_summary: "require second-hop entity search when bridge gap remains",
      proposed_text: `${baseText} When a multi-hop entity bridge remains unresolved, issue a targeted follow-up search using the newly discovered bridge entity.`,
    },
    { currentText: baseText },
  );
  assert.equal(clean.ok, true, clean.reasons.join(","));
});

test("[Evolution-3] 3-tier verification gates reject Stage-1 non-fixes, rollback Stage-2 regressions & promote valid Stage-3 wins", async () => {
  const tmp = makeTempDir("evo-gates-");
  try {
    const parentCandidate: HarnessCandidate = {
      candidate_id: "cand_0",
      parent_id: null,
      generation: 0,
      created_at: new Date().toISOString(),
      components: { system_prompt: "base" },
    };
    const parentEntry: ParetoEntry = {
      candidate: parentCandidate,
      admitted_at_round: 0,
      scores: {
        macro_pass_rate: 0.85,
        macro_recall: 0.92,
        compliance_rate: 1,
        neg_avg_tokens: -70_000,
        neg_avg_wall_ms: -35_000,
        per_benchmark_pass_rate: { b1: 0.85 },
        per_query_pass: { g1: true },
      },
    };
    const mutated: HarnessCandidate = {
      candidate_id: "cand_1",
      parent_id: "cand_0",
      generation: 1,
      created_at: new Date().toISOString(),
      components: { system_prompt: "base + rule" },
    };

    const failStage1Adapter: BenchmarkEvaluatorAdapter = {
      async evaluateSubset({ stage }): Promise<StageEvalMetrics> {
        return {
          stage,
          total_evaluated: 5,
          pass_count: 0,
          pass_rate: 0,
          compliance_rate: 1,
          mean_recall: 0.9,
          avg_tokens: 60_000,
          avg_wall_ms: 30_000,
          per_benchmark_pass_rate: { b1: 0 },
          per_query_pass: {},
        };
      },
    };
    const g1 = await evaluateThreeTierGates({
      candidate: mutated,
      parentEntry,
      adapter: failStage1Adapter,
      errorFocusQueryIds: { b1: ["e1"] },
      guardPassQueryIds: { b1: ["g1"] },
      generalizationValQueryIds: { b1: ["v1"] },
      outDir: path.join(tmp, "r1"),
    });
    assert.equal(g1.passed, false);
    assert.equal(g1.failed_stage, "error_focus");

    const failStage2Adapter: BenchmarkEvaluatorAdapter = {
      async evaluateSubset({ stage }): Promise<StageEvalMetrics> {
        if (stage === "error_focus") {
          return {
            stage,
            total_evaluated: 4,
            pass_count: 3,
            pass_rate: 0.75,
            compliance_rate: 1,
            mean_recall: 0.95,
            avg_tokens: 60_000,
            avg_wall_ms: 30_000,
            per_benchmark_pass_rate: { b1: 0.75 },
            per_query_pass: { e1: true },
          };
        }
        return {
          stage,
          total_evaluated: 4,
          pass_count: 3, // 1 regression
          pass_rate: 0.75,
          compliance_rate: 1,
          mean_recall: 0.95,
          avg_tokens: 60_000,
          avg_wall_ms: 30_000,
          per_benchmark_pass_rate: { b1: 0.75 },
          per_query_pass: { g1: false },
        };
      },
    };
    const g2 = await evaluateThreeTierGates({
      candidate: mutated,
      parentEntry,
      adapter: failStage2Adapter,
      errorFocusQueryIds: { b1: ["e1"] },
      guardPassQueryIds: { b1: ["g1"] },
      generalizationValQueryIds: { b1: ["v1"] },
      outDir: path.join(tmp, "r2"),
    });
    assert.equal(g2.passed, false);
    assert.equal(g2.failed_stage, "guard_pass");
    assert.equal(g2.regressions_on_guard, 1);

    const passAllAdapter: BenchmarkEvaluatorAdapter = {
      async evaluateSubset({ stage }): Promise<StageEvalMetrics> {
        return {
          stage,
          total_evaluated: 4,
          pass_count: 4,
          pass_rate: 1,
          compliance_rate: 1,
          mean_recall: 0.96,
          avg_tokens: 62_000,
          avg_wall_ms: 28_000,
          per_benchmark_pass_rate: { b1: stage === "generalization_val" ? 0.9 : 1 },
          per_query_pass: { [stage]: true },
        };
      },
    };
    const g3 = await evaluateThreeTierGates({
      candidate: mutated,
      parentEntry,
      adapter: passAllAdapter,
      errorFocusQueryIds: { b1: ["e1"] },
      guardPassQueryIds: { b1: ["g1"] },
      generalizationValQueryIds: { b1: ["v1"] },
      outDir: path.join(tmp, "r3"),
    });
    assert.equal(g3.passed, true);
    assert.equal(g3.regressions_on_guard, 0);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("[Evolution-4] ParetoFrontierPool preserves non-dominated complementary specialists & prunes strictly dominated entries", () => {
  const mkCand = (id: string): HarnessCandidate => ({
    candidate_id: id,
    parent_id: null,
    generation: 0,
    created_at: new Date().toISOString(),
    components: { system_prompt: id },
  });
  const pool = new ParetoFrontierPool([
    {
      candidate: mkCand("c_base"),
      admitted_at_round: 0,
      scores: {
        macro_pass_rate: 0.8,
        macro_recall: 0.9,
        compliance_rate: 1,
        neg_avg_tokens: -80_000,
        neg_avg_wall_ms: -40_000,
        per_benchmark_pass_rate: { b1: 0.8 },
        per_query_pass: { q1: true, q2: false },
      },
    },
  ]);

  // Fast/cheap non-dominated specialist on q2 (keeps both c_base and c_fast)
  const keptFast = pool.addEntry({
    candidate: mkCand("c_fast"),
    admitted_at_round: 1,
    scores: {
      macro_pass_rate: 0.88,
      macro_recall: 0.92,
      compliance_rate: 1,
      neg_avg_tokens: -55_000,
      neg_avg_wall_ms: -25_000,
      per_benchmark_pass_rate: { b1: 0.88 },
      per_query_pass: { q1: false, q2: true },
    },
  });
  assert.equal(keptFast, true);
  assert.equal(pool.getFrontier().length, 2);

  // Strictly dominates both globally AND covers all queries -> prunes both predecessors
  const prunedAll = pool.addEntry({
    candidate: mkCand("c_dominant"),
    admitted_at_round: 2,
    scores: {
      macro_pass_rate: 0.95,
      macro_recall: 0.98,
      compliance_rate: 1,
      neg_avg_tokens: -40_000,
      neg_avg_wall_ms: -20_000,
      per_benchmark_pass_rate: { b1: 0.95 },
      per_query_pass: { q1: true, q2: true },
    },
  });
  assert.equal(prunedAll, true);
  assert.equal(pool.getFrontier().length, 1);
  assert.equal(pool.selectParent().candidate.candidate_id, "c_dominant");
});

test("[Evolution-5] DualLoopHarnessEvolver runs 2 resumable rounds with lint rejection -> clean admission -> state persistence", async () => {
  const runsDir = makeTempDir("evo-runs-");
  const outDir = makeTempDir("evo-out-");
  try {
    writeSyntheticRun(runsDir, "musique", [
      {
        rec: makeRecord({ queryId: "mq_ok", benchmarkId: "musique", verdict: "PASS", funnel: "NONE" }),
        sess: makeSession({ queryId: "mq_ok", benchmarkId: "musique", finalAnswer: "\\boxed{Rome}" }),
      },
      {
        rec: makeRecord({ queryId: "mq_fail", benchmarkId: "musique", verdict: "FAIL_OUTCOME_GT", funnel: "F3_PRUNED_EARLY", recall: 0.5 }),
        sess: makeSession({ queryId: "mq_fail", benchmarkId: "musique", finalAnswer: "\\boxed{Insufficient evidence}" }),
      },
    ]);

    let callCount = 0;
    const proposer: ReflectiveProposer = {
      async proposeMutation(packet) {
        callCount += 1;
        if (callCount === 1) {
          // Round 1 intentionally trips anti-overfit linter
          return {
            target_component: packet.target_component,
            diagnosis: "bad",
            change_summary: "leaks query id",
            proposed_text: `${packet.current_component_text} Always check mq_fail specially.`,
          };
        }
        // Round 2 produces clean general improvement
        return {
          target_component: packet.target_component,
          diagnosis: "unread top-rank candidate skipped before concluding",
          change_summary: "enforce reading top unread candidate before settling",
          proposed_text: `${packet.current_component_text} Before concluding, read unread top-ranked primary documents.`,
        };
      },
    };

    const adapter: BenchmarkEvaluatorAdapter = {
      async evaluateSubset({ stage }): Promise<StageEvalMetrics> {
        return {
          stage,
          total_evaluated: 2,
          pass_count: 2,
          pass_rate: 1,
          compliance_rate: 1,
          mean_recall: 1,
          avg_tokens: 45_000,
          avg_wall_ms: 20_000,
          per_benchmark_pass_rate: { musique: 1 },
          per_query_pass: { mq_ok: true, mq_fail: true },
        };
      },
    };

    const seed: HarnessCandidate = {
      candidate_id: "seed_0",
      parent_id: null,
      generation: 0,
      created_at: new Date().toISOString(),
      components: {
        system_prompt: "Base universal prompt.",
        retrieval_skill: "Base retrieval skill.",
      },
    };

    const evolver = new DualLoopHarnessEvolver({
      mode: "evolve",
      runRoots: [runsDir],
      outDir,
      maxRounds: 2,
      errorBatchSize: 4,
      guardBatchSize: 4,
      seedCandidate: seed,
      proposer,
      adapter,
      rng: () => 0.2,
    });

    const res = await evolver.run();
    assert.equal(res.state.current_round, 2);
    assert.equal(res.state.rounds.length, 2);
    assert.equal(res.state.rounds[0]!.lint_result.ok, false);
    assert.equal(res.state.rounds[0]!.admitted_to_pareto, false);
    assert.equal(res.state.rounds[1]!.lint_result.ok, true);
    assert.equal(res.state.rounds[1]!.gate_result?.passed, true);
    assert.equal(res.state.rounds[1]!.admitted_to_pareto, true);
    assert.equal(fs.existsSync(path.join(outDir, "evolution_state.json")), true);
    assert.equal(fs.existsSync(path.join(outDir, "evolution_ledger.jsonl")), true);
    assert.equal(fs.existsSync(res.attribution_markdown_path), true);

    // Resuming at maxRounds=2 is a clean idempotent no-op
    const resumed = await evolver.run();
    assert.equal(resumed.state.rounds.length, 2);
    assert.equal(callCount, 2);
  } finally {
    fs.rmSync(runsDir, { recursive: true, force: true });
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});

test("[Evolution-6] Candidate override hook safely loads AR_HARNESS_CANDIDATE_FILE & overrides auxiliary system prompts", async () => {
  assert.deepEqual(loadHarnessCandidateOverrides(undefined), {});
  const tmpDir = makeTempDir("evo-hook-");
  try {
    const candPath = path.join(tmpDir, "cand.json");
    fs.writeFileSync(
      candPath,
      JSON.stringify({
        candidate_id: "cand_override_test",
        parent_id: null,
        generation: 1,
        created_at: new Date().toISOString(),
        components: {
          system_prompt: "SANDBOX_AGENTS_OVERRIDE",
          pre_delivery_evaluator: "PDE_SYSTEM_OVERRIDE",
          clean_context_finalizer: "CF_SYSTEM_OVERRIDE",
        },
      }),
    );
    const loaded = loadHarnessCandidateOverrides(candPath);
    assert.equal(loaded.system_prompt, "SANDBOX_AGENTS_OVERRIDE");
    assert.equal(loaded.pre_delivery_evaluator, "PDE_SYSTEM_OVERRIDE");
    assert.equal(loaded.clean_context_finalizer, "CF_SYSTEM_OVERRIDE");

    let pdeSystemSeen = "";
    const pde = createPreDeliveryEvaluator({
      apiKey: "test-key",
      baseUrl: "https://example.invalid/v1",
      systemPromptOverride: loaded.pre_delivery_evaluator,
      fetchFn: (async (_url: string | URL | Request, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          messages?: Array<{ role: string; content: string }>;
        };
        pdeSystemSeen = body.messages?.find((m) => m.role === "system")?.content ?? "";
        const sse = `data: ${JSON.stringify({ choices: [{ delta: { content: '{"verdict":"PASS"}' } }] })}\n\ndata: [DONE]\n`;
        return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
      }) as typeof fetch,
    });
    const pdeOut = await pde({
      question: "Test?",
      draftText: "Draft",
      surfacedWikiLeads: [],
      surfacedCandidates: [],
      verifiedReadExcerpts: [],
      remainingWallMs: 60_000,
    });
    assert.equal(pdeOut.verdict, "PASS");
    assert.equal(pdeSystemSeen, "PDE_SYSTEM_OVERRIDE");

    let cfSystemSeen = "";
    const cf = createCleanContextFinalizer({
      apiKey: "test-key",
      baseUrl: "https://example.invalid/v1",
      systemPromptOverride: loaded.clean_context_finalizer,
      fetchFn: (async (_url: string | URL | Request, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          messages?: Array<{ role: string; content: string }>;
        };
        cfSystemSeen = body.messages?.find((m) => m.role === "system")?.content ?? "";
        const sse = `data: ${JSON.stringify({ choices: [{ delta: { content: "\\boxed{42} Answer is 42 [d1#L1-L1]." } }] })}\n\ndata: [DONE]\n`;
        return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
      }) as typeof fetch,
    });
    const cfOut = await cf({
      question: "Test?",
      verifiedReadExcerpts: [{ doc_id: "d1", title: "T", excerpt: "42" }],
    });
    assert.match(cfOut.text, /42/);
    assert.equal(cfSystemSeen, "CF_SYSTEM_OVERRIDE");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[Evolution-7] Disjoint Stage-3 validation sampling, ASI telemetry hints & GEPA-style Pareto merge", () => {
  const runsDir = makeTempDir("evo-merge-runs-");
  try {
    writeSyntheticRun(runsDir, "locomo", [
      { rec: makeRecord({ queryId: "p1", benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }), sess: makeSession({ queryId: "p1", benchmarkId: "locomo", finalAnswer: "yes" }) },
      { rec: makeRecord({ queryId: "p2", benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }), sess: makeSession({ queryId: "p2", benchmarkId: "locomo", finalAnswer: "yes" }) },
      { rec: makeRecord({ queryId: "f1", benchmarkId: "locomo", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }), sess: makeSession({ queryId: "f1", benchmarkId: "locomo", finalAnswer: "wrong" }) },
      { rec: makeRecord({ queryId: "f2", benchmarkId: "locomo", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }), sess: makeSession({ queryId: "f2", benchmarkId: "locomo", finalAnswer: "wrong 2" }) },
    ]);

    const attr = buildAttributionReport([runsDir], {
      errorBatchSize: 1,
      guardBatchSize: 1,
      valBatchSize: 2,
    });
    assert.deepEqual(attr.error_focus_query_ids_by_benchmark.locomo, ["f1"]);
    assert.deepEqual(attr.guard_pass_query_ids_by_benchmark.locomo, ["p1"]);
    assert.deepEqual(attr.generalization_val_query_ids_by_benchmark?.locomo, ["p2", "f2"]);

    const seed: HarnessCandidate = {
      candidate_id: "seed",
      parent_id: null,
      generation: 0,
      created_at: new Date().toISOString(),
      components: {
        system_prompt: "S0",
        pre_delivery_evaluator: "P0",
        clean_context_finalizer: "C0",
      },
    };
    const parentA: ParetoEntry = {
      admitted_at_round: 1,
      candidate: {
        candidate_id: "candA",
        parent_id: "seed",
        generation: 1,
        created_at: new Date().toISOString(),
        components: { ...seed.components, pre_delivery_evaluator: "P1_better" },
      },
      scores: {
        macro_pass_rate: 0.9,
        macro_recall: 0.95,
        compliance_rate: 1,
        neg_avg_tokens: -60000,
        neg_avg_wall_ms: -20000,
        per_benchmark_pass_rate: { locomo: 0.9 },
        per_query_pass: { p1: true },
      },
    };
    const parentB: ParetoEntry = {
      admitted_at_round: 2,
      candidate: {
        candidate_id: "candB",
        parent_id: "seed",
        generation: 1,
        created_at: new Date().toISOString(),
        components: { ...seed.components, clean_context_finalizer: "C1_better" },
      },
      scores: {
        macro_pass_rate: 0.91,
        macro_recall: 0.94,
        compliance_rate: 1,
        neg_avg_tokens: -58000,
        neg_avg_wall_ms: -19000,
        per_benchmark_pass_rate: { locomo: 0.91 },
        per_query_pass: { p2: true },
      },
    };
    const merged = mergeParetoCandidates({
      parentA,
      parentB,
      seedCandidate: seed,
      candidateId: "cand_merged",
    });
    assert.ok(merged);
    assert.equal(merged.components.pre_delivery_evaluator, "P1_better");
    assert.equal(merged.components.clean_context_finalizer, "C1_better");
    assert.equal(merged.components.system_prompt, "S0");
  } finally {
    fs.rmSync(runsDir, { recursive: true, force: true });
  }
});

test("[Evolution-8] Surgical prompt patching, paired Stage-2 guard re-check & calibrated Stage-3 baseline admission", async () => {
  // 1. Surgical addendum preserves base text & splices before JSON contract on pre_delivery_evaluator
  const pdeBase = 'Base PDE guardrail.\n\nReturn STRICT JSON only:\n{"verdict":"PASS"}';
  const patchedPde = applySurgicalPromptPatch(
    pdeBase,
    "- Check cut-off continuations before accepting.",
    "pre_delivery_evaluator",
    "F3_PRUNED_EARLY::partial_read_omission",
  );
  assert.ok(patchedPde.startsWith("Base PDE guardrail."));
  assert.ok(patchedPde.includes("### Evolved Addendum (F3_PRUNED_EARLY::partial_read_omission)"));
  assert.ok(patchedPde.indexOf("### Evolved Addendum") < patchedPde.indexOf("Return STRICT JSON only:"));

  const cnfPatched = applySurgicalPromptPatch(
    "Base CNF invariant.",
    "Preserve all negative constraints.",
    "clean_context_finalizer",
    "F4_SYNTHESIS_OMISSION::synthesis_mismatch",
  );
  assert.ok(cnfPatched.startsWith("Base CNF invariant."));
  assert.ok(cnfPatched.includes("- Preserve all negative constraints."));

  // 2. Paired Stage-2 re-check exempts baseline flaky guard failure & rejects confirmed regression
  const seed: HarnessCandidate = {
    candidate_id: "seed_0",
    parent_id: null,
    generation: 0,
    created_at: new Date().toISOString(),
    components: {
      system_prompt: "Base prompt.",
      pre_delivery_evaluator: pdeBase,
      clean_context_finalizer: "Base CNF invariant.",
    },
  };
  const cand: HarnessCandidate = {
    ...seed,
    candidate_id: "cand_1",
    parent_id: "seed_0",
    generation: 1,
    components: { ...seed.components, pre_delivery_evaluator: patchedPde },
  };
  const parentEntry: ParetoEntry = {
    candidate: seed,
    admitted_at_round: 0,
    scores: {
      macro_pass_rate: 0.5,
      macro_recall: 1,
      compliance_rate: 1,
      neg_avg_tokens: -50_000,
      neg_avg_wall_ms: -20_000,
      per_benchmark_pass_rate: { locomo: 0.5 },
      per_query_pass: { p2: true, f2: false },
    },
  };

  // Case 2a: flaky guard failure where parent ALSO fails g_flaky live -> exempt & admit at Stage 3
  const flakyAdapter: BenchmarkEvaluatorAdapter = {
    async evaluateSubset({ candidate, stage, queryIdsByBenchmark }): Promise<StageEvalMetrics> {
      const qids = queryIdsByBenchmark.locomo ?? [];
      if (stage === "error_focus") {
        return {
          stage,
          total_evaluated: 1,
          pass_count: 1,
          pass_rate: 1,
          compliance_rate: 1,
          mean_recall: 1,
          avg_tokens: 40_000,
          avg_wall_ms: 15_000,
          per_benchmark_pass_rate: { locomo: 1 },
          per_query_pass: { f1: true },
        };
      }
      if (stage === "guard_pass") {
        if (candidate.candidate_id === "seed_0") {
          return {
            stage,
            total_evaluated: qids.length,
            pass_count: 0,
            pass_rate: 0,
            compliance_rate: 1,
            mean_recall: 1,
            avg_tokens: 30_000,
            avg_wall_ms: 12_000,
            per_benchmark_pass_rate: { locomo: 0 },
            per_query_pass: Object.fromEntries(qids.map((id) => [id, false])),
          };
        }
        return {
          stage,
          total_evaluated: 2,
          pass_count: 1,
          pass_rate: 0.5,
          compliance_rate: 1,
          mean_recall: 1,
          avg_tokens: 35_000,
          avg_wall_ms: 12_000,
          per_benchmark_pass_rate: { locomo: 0.5 },
          per_query_pass: { g_ok: true, g_flaky: false },
        };
      }
      return {
        stage,
        total_evaluated: 2,
        pass_count: 2,
        pass_rate: 1,
        compliance_rate: 1,
        mean_recall: 1,
        avg_tokens: 38_000,
        avg_wall_ms: 14_000,
        per_benchmark_pass_rate: { locomo: 1 },
        per_query_pass: { p2: true, f2: true },
      };
    },
  };

  const gateOut = makeTempDir("evo-recheck-");
  const runsDir = makeTempDir("evo-calib-runs-");
  const outDir = makeTempDir("evo-calib-out-");
  try {
    const passGate = await evaluateThreeTierGates({
      candidate: cand,
      parentEntry,
      adapter: flakyAdapter,
      errorFocusQueryIds: { locomo: ["f1"] },
      guardPassQueryIds: { locomo: ["g_ok", "g_flaky"] },
      generalizationValQueryIds: { locomo: ["p2", "f2"] },
      outDir: path.join(gateOut, "pass_case"),
      thresholds: { enablePairedGuardRecheck: true, maxAllowedRegressions: 0 },
    });
    assert.equal(passGate.passed, true);
    assert.deepEqual(passGate.paired_recheck_exempted_qids, ["g_flaky"]);

    // Case 2b: parent passes g_flaky live -> confirmed regression, rollback
    const strictAdapter: BenchmarkEvaluatorAdapter = {
      async evaluateSubset(params) {
        if (params.stage === "guard_pass" && params.candidate.candidate_id === "seed_0") {
          const qids = params.queryIdsByBenchmark.locomo ?? [];
          return {
            stage: params.stage,
            total_evaluated: qids.length,
            pass_count: qids.length,
            pass_rate: 1,
            compliance_rate: 1,
            mean_recall: 1,
            avg_tokens: 30_000,
            avg_wall_ms: 12_000,
            per_benchmark_pass_rate: { locomo: 1 },
            per_query_pass: Object.fromEntries(qids.map((id) => [id, true])),
          };
        }
        return flakyAdapter.evaluateSubset(params);
      },
    };
    const failGate = await evaluateThreeTierGates({
      candidate: cand,
      parentEntry,
      adapter: strictAdapter,
      errorFocusQueryIds: { locomo: ["f1"] },
      guardPassQueryIds: { locomo: ["g_ok", "g_flaky"] },
      generalizationValQueryIds: { locomo: ["p2", "f2"] },
      outDir: path.join(gateOut, "fail_case"),
      thresholds: { enablePairedGuardRecheck: true, maxAllowedRegressions: 0 },
    });
    assert.equal(failGate.passed, false);
    assert.equal(failGate.failed_stage, "guard_pass");
    assert.equal(failGate.regressions_on_guard, 1);

    // 3. Attribution calibrates generalization_val_baseline_metrics so evolver promotes Gen 0 -> Gen 1 -> Gen 2
    writeSyntheticRun(runsDir, "locomo", [
      { rec: makeRecord({ queryId: "g_ok", benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }), sess: makeSession({ queryId: "g_ok", benchmarkId: "locomo", finalAnswer: "yes" }) },
      { rec: makeRecord({ queryId: "g_flaky", benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }), sess: makeSession({ queryId: "g_flaky", benchmarkId: "locomo", finalAnswer: "2022" }) },
      { rec: makeRecord({ queryId: "p2", benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }), sess: makeSession({ queryId: "p2", benchmarkId: "locomo", finalAnswer: "yes" }) },
      { rec: makeRecord({ queryId: "f1", benchmarkId: "locomo", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }), sess: makeSession({ queryId: "f1", benchmarkId: "locomo", finalAnswer: "wrong" }) },
      { rec: makeRecord({ queryId: "f2", benchmarkId: "locomo", verdict: "FAIL_OUTCOME_GT", funnel: "F3_PRUNED_EARLY", recall: 0.5 }), sess: makeSession({ queryId: "f2", benchmarkId: "locomo", finalAnswer: "wrong" }) },
    ]);
    const attr = buildAttributionReport([runsDir], {
      errorBatchSize: 1,
      guardBatchSize: 2,
      valBatchSize: 2,
    });
    assert.equal(attr.generalization_val_baseline_metrics?.total_evaluated, 2);
    assert.equal(attr.generalization_val_baseline_metrics?.pass_count, 1);
    assert.equal(attr.generalization_val_baseline_metrics?.pass_rate, 0.5);

    let propCount = 0;
    const evolver = new DualLoopHarnessEvolver({
      mode: "evolve",
      runRoots: [runsDir],
      outDir,
      maxRounds: 2,
      errorBatchSize: 1,
      guardBatchSize: 2,
      valBatchSize: 2,
      seedCandidate: seed,
      thresholds: { enablePairedGuardRecheck: true, maxAllowedRegressions: 0 },
      rng: () => 0.99, // biases selectParent toward frontier additions when multiple exist
      proposer: {
        async proposeMutation(packet) {
          propCount += 1;
          return {
            target_component: packet.target_component,
            diagnosis: `diag_${propCount}`,
            change_summary: `add universal rule ${propCount}`,
            proposed_text: applySurgicalPromptPatch(
              packet.current_component_text,
              `- Universal rule ${propCount}`,
              packet.target_component,
              packet.cluster.cluster_key,
            ),
          };
        },
      },
      adapter: {
        async evaluateSubset({ candidate, stage, queryIdsByBenchmark }) {
          if (stage === "guard_pass" && candidate.candidate_id === "seed_0") {
            const qids = queryIdsByBenchmark.locomo ?? [];
            return {
              stage,
              total_evaluated: qids.length,
              pass_count: 0,
              pass_rate: 0,
              compliance_rate: 1,
              mean_recall: 1,
              avg_tokens: 30_000,
              avg_wall_ms: 10_000,
              per_benchmark_pass_rate: { locomo: 0 },
              per_query_pass: Object.fromEntries(qids.map((id) => [id, false])),
            };
          }
          if (stage === "generalization_val") {
            // 1/2 fails vs 0.5 baseline -> wait: return 2/2 = 1.0 > 0.5 baseline!
            return {
              stage,
              total_evaluated: 2,
              pass_count: 2,
              pass_rate: 1,
              compliance_rate: 1,
              mean_recall: 1,
              avg_tokens: 35_000,
              avg_wall_ms: 11_000,
              per_benchmark_pass_rate: { locomo: 1 },
              per_query_pass: { p2: true, f2: true },
            };
          }
          return flakyAdapter.evaluateSubset({ candidate, stage, queryIdsByBenchmark, outDir });
        },
      },
    });
    const evoRes = await evolver.run();
    assert.equal(evoRes.state.rounds.filter((r) => r.admitted_to_pareto).length, 2);
    assert.ok(evoRes.state.frontier.some((f) => f.admitted_at_round >= 1));
  } finally {
    fs.rmSync(gateOut, { recursive: true, force: true });
    fs.rmSync(runsDir, { recursive: true, force: true });
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});

test("[Evolution-9] GEPA Best-of-K Stage-1 screening & scale-aware Stage-2 paired recheck", async () => {
  const runsDir = makeTempDir("evo-bok-runs-");
  const outDir = makeTempDir("evo-bok-out-");
  try {
    const records: Array<{ rec: EvaluatedQueryRecord; sess: RecordedQuerySession }> = [
      { rec: makeRecord({ queryId: "f_err1", benchmarkId: "locomo", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }), sess: makeSession({ queryId: "f_err1", benchmarkId: "locomo", finalAnswer: "bad1" }) },
      { rec: makeRecord({ queryId: "f_val1", benchmarkId: "locomo", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION", recall: 1 }), sess: makeSession({ queryId: "f_val1", benchmarkId: "locomo", finalAnswer: "bad2" }) },
      { rec: makeRecord({ queryId: "p_val1", benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }), sess: makeSession({ queryId: "p_val1", benchmarkId: "locomo", finalAnswer: "ok" }) },
    ];
    for (let i = 1; i <= 12; i += 1) {
      records.push({
        rec: makeRecord({ queryId: `g_${i}`, benchmarkId: "locomo", verdict: "PASS", funnel: "NONE" }),
        sess: makeSession({ queryId: `g_${i}`, benchmarkId: "locomo", finalAnswer: "ok" }),
      });
    }
    writeSyntheticRun(runsDir, "locomo", records);

    const seed: HarnessCandidate = {
      candidate_id: "seed_0",
      parent_id: null,
      generation: 0,
      created_at: new Date().toISOString(),
      components: {
        system_prompt: "Base prompt.",
        clean_context_finalizer: "Base CNF.",
      },
    };

    const stageCalls: Array<{ cand: string; stage: string }> = [];
    let proposalCall = 0;
    const evolver = new DualLoopHarnessEvolver({
      mode: "evolve",
      runRoots: [runsDir],
      outDir,
      maxRounds: 1,
      errorBatchSize: 1,
      guardBatchSize: 12,
      valBatchSize: 2,
      proposalsPerRound: 2,
      seedCandidate: seed,
      thresholds: {
        enablePairedGuardRecheck: true,
        maxAllowedRegressions: 0,
      },
      proposer: {
        async proposeMutation(packet) {
          proposalCall += 1;
          if (proposalCall === 2) {
            // Confirm diversity feedback was passed from k=1 screening
            assert.ok(
              packet.previous_failed_attempts.some((a) => a.reason.includes("DIVERSITY_EXPLORE")),
            );
          }
          return {
            target_component: packet.target_component,
            diagnosis: `d${proposalCall}`,
            change_summary: `rule_${proposalCall}`,
            proposed_text: applySurgicalPromptPatch(
              packet.current_component_text,
              `- Universal rule ${proposalCall}`,
              packet.target_component,
              packet.cluster.cluster_key,
            ),
          };
        },
      },
      adapter: {
        async evaluateSubset({ candidate, stage, queryIdsByBenchmark }) {
          stageCalls.push({ cand: candidate.candidate_id, stage });
          const qids = queryIdsByBenchmark.locomo ?? [];
          if (stage === "error_focus") {
            const wins = candidate.candidate_id.endsWith("_k2") ? 1 : 0;
            return {
              stage,
              total_evaluated: 1,
              pass_count: wins,
              pass_rate: wins,
              compliance_rate: 1,
              mean_recall: 1,
              avg_tokens: 40_000,
              avg_wall_ms: 15_000,
              per_benchmark_pass_rate: { locomo: wins },
              per_query_pass: { f_err1: wins === 1 },
            };
          }
          if (stage === "guard_pass") {
            // 3 failures out of 12 (25% = ceil(0.25*12)=3); parent also fails all 3 -> exempted!
            const perQ = Object.fromEntries(
              qids.map((id, idx) => [id, candidate.candidate_id === "seed_0" ? false : idx >= 3]),
            );
            const passes = Object.values(perQ).filter(Boolean).length;
            return {
              stage,
              total_evaluated: qids.length,
              pass_count: passes,
              pass_rate: passes / Math.max(1, qids.length),
              compliance_rate: 1,
              mean_recall: 1,
              avg_tokens: 35_000,
              avg_wall_ms: 12_000,
              per_benchmark_pass_rate: { locomo: passes / Math.max(1, qids.length) },
              per_query_pass: perQ,
            };
          }
          return {
            stage,
            total_evaluated: 2,
            pass_count: 2,
            pass_rate: 1,
            compliance_rate: 1,
            mean_recall: 1,
            avg_tokens: 38_000,
            avg_wall_ms: 14_000,
            per_benchmark_pass_rate: { locomo: 1 },
            per_query_pass: { p_val1: true, f_val1: true },
          };
        },
      },
    });

    const res = await evolver.run();
    assert.equal(proposalCall, 2);
    assert.equal(res.state.rounds[0]!.candidate_id, "cand_r1_1_k2");
    assert.equal(res.state.rounds[0]!.gate_result?.passed, true);
    assert.equal(res.state.rounds[0]!.admitted_to_pareto, true);
    // k1 stopped after error_focus; k2 did NOT re-run error_focus during evaluateThreeTierGates
    assert.deepEqual(stageCalls, [
      { cand: "cand_r1_1_k1", stage: "error_focus" },
      { cand: "cand_r1_1_k2", stage: "error_focus" },
      { cand: "cand_r1_1_k2", stage: "guard_pass" },
      { cand: "seed_0", stage: "guard_pass" },
      { cand: "cand_r1_1_k2", stage: "generalization_val" },
    ]);

    // Guard against truncated seed AGENTS.md loading in evolve-harness CLI
    const cliSrc = fs.readFileSync(path.resolve("scripts/evolve-harness.ts"), "utf-8");
    assert.equal(cliSrc.includes("agentsText.slice(0, 6_000)"), false);
  } finally {
    fs.rmSync(runsDir, { recursive: true, force: true });
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});

test("[Evolution-10] Seeded stratified random Stage-4 sampler & relative Stage-3 compliance calibration", async () => {
  const runsDir = makeTempDir("evo-s4-runs-");
  const gateOut = makeTempDir("evo-s4-gate-");
  try {
    const recs: Array<{ rec: EvaluatedQueryRecord; sess: RecordedQuerySession }> = [];
    for (let i = 1; i <= 40; i += 1) {
      const passed = i <= 32; // 80% pass rate (32 pass, 8 fail)
      recs.push({
        rec: makeRecord({
          queryId: `lq_${String(i).padStart(2, "0")}`,
          benchmarkId: "locomo",
          verdict: passed ? "PASS" : "FAIL_OUTCOME_GT",
          funnel: passed ? "NONE" : "F4_SYNTHESIS_OMISSION",
        }),
        sess: makeSession({
          queryId: `lq_${String(i).padStart(2, "0")}`,
          benchmarkId: "locomo",
          finalAnswer: passed ? "ok" : "bad",
        }),
      });
    }
    writeSyntheticRun(runsDir, "locomo", recs);

    const sampleA = sampleStratifiedRandomQueryIds([runsDir], { perBenchmark: 10, seed: 20261202 });
    const sampleB = sampleStratifiedRandomQueryIds([runsDir], { perBenchmark: 10, seed: 20261202 });
    const sampleC = sampleStratifiedRandomQueryIds([runsDir], { perBenchmark: 10, seed: 99999 });
    assert.deepEqual(sampleA.queryIdsByBenchmark, sampleB.queryIdsByBenchmark);
    assert.notDeepEqual(sampleA.queryIdsByBenchmark.locomo, sampleC.queryIdsByBenchmark.locomo);
    assert.equal(sampleA.queryIdsByBenchmark.locomo!.length, 10);
    // 80% of 10 => exact 8 PASS + 2 FAIL stratification
    assert.equal(sampleA.baselineMetrics.pass_count, 8);
    assert.equal(sampleA.baselineMetrics.pass_rate, 0.8);
    // Shuffled instead of sequential lq_01..lq_08
    assert.notDeepEqual(
      sampleA.queryIdsByBenchmark.locomo!.slice(0, 8),
      ["lq_01", "lq_02", "lq_03", "lq_04", "lq_05", "lq_06", "lq_07", "lq_08"],
    );

    // Stage-3 compliance check ties baseline compliance 0.9444 (17/18) and admits +deltaPass,
    // while still rejecting if candidate drops BELOW parent compliance (e.g. 0.8889 < 0.9444).
    const seedCand: HarnessCandidate = {
      candidate_id: "seed_0",
      parent_id: null,
      generation: 0,
      created_at: new Date().toISOString(),
      components: { system_prompt: "Base" },
    };
    const cand: HarnessCandidate = {
      ...seedCand,
      candidate_id: "cand_1",
      parent_id: "seed_0",
      generation: 1,
    };
    const parentEntry: ParetoEntry = {
      candidate: seedCand,
      admitted_at_round: 0,
      scores: {
        macro_pass_rate: 0.5,
        macro_recall: 0.8667,
        compliance_rate: 0.9444,
        neg_avg_tokens: -85000,
        neg_avg_wall_ms: -38000,
        per_benchmark_pass_rate: { locomo: 0.5 },
        per_query_pass: { q1: true, q2: false },
      },
    };
    const mkAdapter = (genCompliance: number): BenchmarkEvaluatorAdapter => ({
      async evaluateSubset({ stage }) {
        if (stage === "generalization_val") {
          return {
            stage,
            total_evaluated: 18,
            pass_count: 13,
            pass_rate: 0.7222,
            compliance_rate: genCompliance,
            mean_recall: 0.9333,
            avg_tokens: 83000,
            avg_wall_ms: 40000,
            per_benchmark_pass_rate: { locomo: 0.7222 },
            per_query_pass: { q1: true, q2: true },
          };
        }
        return {
          stage,
          total_evaluated: 2,
          pass_count: 2,
          pass_rate: 1,
          compliance_rate: 1,
          mean_recall: 1,
          avg_tokens: 40000,
          avg_wall_ms: 15000,
          per_benchmark_pass_rate: { locomo: 1 },
          per_query_pass: { g1: true, g2: true },
        };
      },
    });

    const tiedGate = await evaluateThreeTierGates({
      candidate: cand,
      parentEntry,
      adapter: mkAdapter(0.9444),
      errorFocusQueryIds: { locomo: ["e1"] },
      guardPassQueryIds: { locomo: ["g1", "g2"] },
      generalizationValQueryIds: { locomo: ["q1", "q2"] },
      outDir: path.join(gateOut, "tie_ok"),
    });
    assert.equal(tiedGate.passed, true);

    const degradedGate = await evaluateThreeTierGates({
      candidate: cand,
      parentEntry,
      adapter: mkAdapter(0.8889),
      errorFocusQueryIds: { locomo: ["e1"] },
      guardPassQueryIds: { locomo: ["g1", "g2"] },
      generalizationValQueryIds: { locomo: ["q1", "q2"] },
      outDir: path.join(gateOut, "drop_reject"),
    });
    assert.equal(degradedGate.passed, false);
    assert.equal(degradedGate.failed_stage, "generalization_val");
  } finally {
    fs.rmSync(runsDir, { recursive: true, force: true });
    fs.rmSync(gateOut, { recursive: true, force: true });
  }
});

test("[Evolution-11] Unresolved relative-date trajectory tagging & prompt grounding invariants", () => {
  const runsDir = makeTempDir("evo-reldate-");
  try {
    writeSyntheticRun(runsDir, "locomo", [
      {
        rec: makeRecord({ queryId: "rd_1", benchmarkId: "locomo", evalTrack: "ACCURACY_EXACT", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION" }),
        sess: makeSession({ queryId: "rd_1", benchmarkId: "locomo", finalAnswer: "\\boxed{last Friday} [s1#L1-L2]" }),
      },
      {
        rec: makeRecord({ queryId: "rd_2", benchmarkId: "locomo", evalTrack: "ACCURACY_EXACT", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION" }),
        sess: makeSession({ queryId: "rd_2", benchmarkId: "locomo", finalAnswer: "\\boxed{two days ago} [s2#L3-L4]" }),
      },
      {
        rec: makeRecord({ queryId: "ok_abs", benchmarkId: "locomo", evalTrack: "ACCURACY_EXACT", verdict: "PASS", funnel: "NONE" }),
        sess: makeSession({ queryId: "ok_abs", benchmarkId: "locomo", finalAnswer: "\\boxed{October 20, 2023}" }),
      },
      {
        rec: makeRecord({ queryId: "non_rd", benchmarkId: "locomo", evalTrack: "ACCURACY_EXACT", verdict: "FAIL_OUTCOME_GT", funnel: "F4_SYNTHESIS_OMISSION" }),
        sess: makeSession({ queryId: "non_rd", benchmarkId: "locomo", finalAnswer: "\\boxed{4 years}" }),
      },
    ]);

    const attr = buildAttributionReport([runsDir]);
    assert.equal(attr.sub_cluster_histogram.unresolved_relative_date, 2);
    assert.equal(attr.sub_cluster_histogram.synthesis_mismatch, 1);
    const rdCluster = attr.prioritized_clusters.find(
      (c) => c.cluster_key === "F4_SYNTHESIS_OMISSION::unresolved_relative_date",
    );
    assert.ok(rdCluster);
    assert.equal(rdCluster.count, 2);
    assert.deepEqual(rdCluster.recommended_components, [
      "clean_context_finalizer",
      "system_prompt",
      "format_guard",
    ]);

    // Guard against future verbatim-date regressions blocking relative-date resolution
    assert.match(CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT, /relative\/deictic time phrase/i);
    const adapterSrc = fs.readFileSync(
      path.resolve("src/eval-metrics/benchmark-format-adapter.ts"),
      "utf-8",
    );
    assert.match(adapterSrc, /resolve relative time phrases/i);
    const evalCliSrc = fs.readFileSync(path.resolve("scripts/run-benchmark-eval.ts"), "utf-8");
    assert.match(evalCliSrc, /formatBenchmarkQueryPrompt/);
  } finally {
    fs.rmSync(runsDir, { recursive: true, force: true });
  }
});
