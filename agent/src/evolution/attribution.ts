import fs from "node:fs";
import path from "node:path";
import type { EvaluatedQueryRecord, RecordedQuerySession, RunCheckReport } from "../../eval/gates/types.ts";
import { boundedSlice } from "../harness/bounded-slice.ts";
import type {
  AttributionReport,
  BenchmarkRunStats,
  DiscoveredBenchmarkRun,
  FailureClusterSummary,
  FailureSubCluster,
  FailureTraceRecord,
  FunnelErrorCode,
  MutableHarnessComponent,
  StageEvalMetrics,
} from "./contracts.ts";

const ALL_FUNNEL_CODES: readonly FunnelErrorCode[] = [
  "F1_LEXICAL_MISS",
  "F2_BRIDGE_MISS",
  "F3_PRUNED_EARLY",
  "F4_SYNTHESIS_OMISSION",
  "F5_PREMATURE_OR_LOOP",
];

const ALL_SUB_CLUSTERS: readonly FailureSubCluster[] = [
  "upstream_transport_error",
  "budget_or_loop_exhaustion",
  "tex_wrapper_in_box",
  "missing_boxed",
  "false_abstention",
  "lexical_recall_miss",
  "multi_hop_bridge_break",
  "unread_high_rank_skip",
  "partial_read_omission",
  "unresolved_relative_date",
  "verbose_boxed_format",
  "synthesis_mismatch",
];

const ABSTENTION_TEXT_RE =
  /\b(?:insufficient(?:\\?\s+|_)evidence|unanswerable|cannot(?:\\?\s+|_)be(?:\\?\s+|_)(?:determined|answered)|unable to (?:verify|determine)|not enough information|no (?:relevant )?(?:information|evidence) found|do not contain)\b/i;

const TEX_WRAPPER_RE = /\\boxed\{[^}]*(?:\\text\{|\\\$|\\ )/;

const UNRESOLVED_RELATIVE_DATE_RE =
  /^\s*(?:today|yesterday|tomorrow|(?:last|next|previous)\s+(?:night|week|weekend|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|this\s+(?:week|weekend|month|year)|(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|several|a\s+few|few|couple(?:\s+of)?|\d+)\s+(?:day|days|week|weeks|weekend|weekends|month|months|year|years)\s+(?:ago|earlier|later|before|after)|the\s+(?:day|week|month|year|night)\s+(?:before|after))\s*$/i;

function initFunnelCounts(): Record<FunnelErrorCode, number> {
  return {
    F1_LEXICAL_MISS: 0,
    F2_BRIDGE_MISS: 0,
    F3_PRUNED_EARLY: 0,
    F4_SYNTHESIS_OMISSION: 0,
    F5_PREMATURE_OR_LOOP: 0,
  };
}

function initSubClusterCounts(): Record<FailureSubCluster, number> {
  return {
    upstream_transport_error: 0,
    budget_or_loop_exhaustion: 0,
    tex_wrapper_in_box: 0,
    missing_boxed: 0,
    false_abstention: 0,
    lexical_recall_miss: 0,
    multi_hop_bridge_break: 0,
    unread_high_rank_skip: 0,
    partial_read_omission: 0,
    unresolved_relative_date: 0,
    verbose_boxed_format: 0,
    synthesis_mismatch: 0,
  };
}

/**
 * Discover benchmark run directories containing `run_check_report.json`.
 * Accepts either parent campaign roots (containing `agent_w5_*` dirs) or direct run dirs.
 */
export function discoverBenchmarkRuns(runRoots: readonly string[]): DiscoveredBenchmarkRun[] {
  const seenDirs = new Set<string>();
  const discovered: DiscoveredBenchmarkRun[] = [];

  const tryRegister = (dirPath: string) => {
    const resolved = path.resolve(dirPath);
    if (seenDirs.has(resolved) || !fs.existsSync(resolved)) return;
    const reportPath = path.join(resolved, "run_check_report.json");
    if (!fs.existsSync(reportPath)) return;
    try {
      const report = JSON.parse(fs.readFileSync(reportPath, "utf-8")) as Partial<RunCheckReport>;
      if (!Array.isArray(report.records) || typeof report.benchmark_id !== "string") return;
      seenDirs.add(resolved);
      discovered.push({
        benchmark_id: report.benchmark_id,
        run_dir: resolved,
        report_path: reportPath,
        sessions_dir: path.join(resolved, "sessions"),
      });
    } catch {
      // Ignore malformed report directories during discovery
    }
  };

  for (const root of runRoots) {
    const resolvedRoot = path.resolve(root);
    if (!fs.existsSync(resolvedRoot)) continue;
    tryRegister(resolvedRoot);
    const entries = fs.readdirSync(resolvedRoot, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.isDirectory()) {
        tryRegister(path.join(resolvedRoot, entry.name));
      }
    }
  }

  return discovered.sort((a, b) => a.benchmark_id.localeCompare(b.benchmark_id));
}

function normalizeFunnelCode(rawBucket: string, overallVerdict: string): FunnelErrorCode {
  if ((ALL_FUNNEL_CODES as readonly string[]).includes(rawBucket)) {
    return rawBucket as FunnelErrorCode;
  }
  if (overallVerdict === "FAIL_TOOL_LOOP" || overallVerdict === "FAIL_TRAJECTORY") {
    return "F5_PREMATURE_OR_LOOP";
  }
  return "F4_SYNTHESIS_OMISSION";
}

/**
 * Classify an individual failed query into a behavioral sub-cluster using only
 * post-hoc verdict telemetry and recorded session artifacts.
 */
export function classifyFailureSubCluster(
  record: EvaluatedQueryRecord,
  session?: RecordedQuerySession,
): FailureSubCluster {
  const reasons = record.verdict.tool_and_loop_telemetry.violation_reasons;
  const reasonsText = reasons.join(" ");
  const errMsg = session?.error_message ?? "";
  const finalText = (session?.final_answer_text ?? "").trim();

  if (/ABORTED_OR_TRANSPORT_ERROR|EMPTY_FINAL_ANSWER/i.test(reasonsText) || errMsg.length > 0 || finalText.length === 0) {
    if (/upstream|quota|403|429|502|503|中断|timeout|transport/i.test(`${reasonsText} ${errMsg}`)) {
      return "upstream_transport_error";
    }
    if (record.verdict.overall_verdict === "FAIL_TOOL_LOOP") {
      return "budget_or_loop_exhaustion";
    }
  }

  if (record.verdict.overall_verdict === "FAIL_TOOL_LOOP" || /BUDGET|MAX_NO_PROGRESS|LOOP/i.test(reasonsText)) {
    return "budget_or_loop_exhaustion";
  }

  if (record.verdict.eval_track === "ACCURACY_EXACT") {
    if (TEX_WRAPPER_RE.test(finalText)) {
      return "tex_wrapper_in_box";
    }
    const boxedMatch = finalText.match(/\\boxed\{([^}]*)\}/);
    if (finalText.length > 0 && (!boxedMatch || !boxedMatch[1]?.trim())) {
      return "missing_boxed";
    }
    if (boxedMatch && UNRESOLVED_RELATIVE_DATE_RE.test(boxedMatch[1] ?? "")) {
      return "unresolved_relative_date";
    }
  }

  const bucket = record.verdict.trajectory_health.funnel_failure_bucket;
  const recall = record.verdict.outcome_quality.evidence_recall_at_k ?? 0;

  if (ABSTENTION_TEXT_RE.test(finalText)) {
    return "false_abstention";
  }
  if (bucket === "F1_LEXICAL_MISS") {
    return "lexical_recall_miss";
  }
  if (bucket === "F2_BRIDGE_MISS") {
    return "multi_hop_bridge_break";
  }
  if (bucket === "F3_PRUNED_EARLY") {
    return recall < 0.999 ? "unread_high_rank_skip" : "partial_read_omission";
  }
  if (record.verdict.eval_track === "ACCURACY_EXACT" && finalText.includes("\\boxed{")) {
    const exactCheck = record.verdict.outcome_quality.boolean_checklist_results.find(
      (c) => c.check_id === "exact_answer_equivalence",
    );
    if (exactCheck && !exactCheck.passed && recall >= 0.999) {
      return "synthesis_mismatch";
    }
  }
  return "synthesis_mismatch";
}

/**
 * Deterministic credit assignment mapping funnel codes and sub-clusters
 * onto candidate mutable harness components.
 */
export function mapClusterToComponents(
  funnelBucket: FunnelErrorCode,
  subCluster: FailureSubCluster,
): MutableHarnessComponent[] {
  switch (subCluster) {
    case "tex_wrapper_in_box":
    case "missing_boxed":
    case "unresolved_relative_date":
    case "verbose_boxed_format":
      return ["clean_context_finalizer", "system_prompt", "format_guard"];
    case "false_abstention":
      return ["pre_delivery_evaluator", "clean_context_finalizer", "system_prompt"];
    case "unread_high_rank_skip":
    case "partial_read_omission":
      return ["pre_delivery_evaluator", "system_prompt", "retrieval_skill"];
    case "lexical_recall_miss":
      return ["system_prompt", "retrieval_skill", "hippocampal_wiki_hint"];
    case "multi_hop_bridge_break":
      return ["pre_delivery_evaluator", "system_prompt", "retrieval_skill"];
    case "budget_or_loop_exhaustion":
    case "upstream_transport_error":
      return ["system_prompt", "pre_delivery_evaluator"];
    case "synthesis_mismatch":
    default:
      if (funnelBucket === "F1_LEXICAL_MISS" || funnelBucket === "F2_BRIDGE_MISS") {
        return ["pre_delivery_evaluator", "system_prompt", "retrieval_skill"];
      }
      if (funnelBucket === "F3_PRUNED_EARLY") {
        return ["pre_delivery_evaluator", "system_prompt", "retrieval_skill"];
      }
      return ["clean_context_finalizer", "pre_delivery_evaluator", "system_prompt"];
  }
}

function readSessionSafe(sessionsDir: string, queryId: string): RecordedQuerySession | undefined {
  const safeId = queryId.replace(/[^a-zA-Z0-9._-]/g, "_");
  const candidate = path.join(sessionsDir, `${safeId}.json`);
  if (!fs.existsSync(candidate)) return undefined;
  try {
    return JSON.parse(fs.readFileSync(candidate, "utf-8")) as RecordedQuerySession;
  } catch {
    return undefined;
  }
}

export function extractSessionTelemetryHints(session?: RecordedQuerySession): string[] {
  if (!session) return [];
  const tel = session.telemetry as unknown as Record<string, unknown>;
  const hints: string[] = [];
  if (typeof tel.preDeliveryEvaluatorRevisions === "number") {
    hints.push(`pde_revisions=${tel.preDeliveryEvaluatorRevisions}`);
  }
  if (typeof tel.preDeliveryNonComplianceRetries === "number" && tel.preDeliveryNonComplianceRetries > 0) {
    hints.push(`pde_noncompliance_retries=${tel.preDeliveryNonComplianceRetries}`);
  }
  if (Array.isArray(tel.preDeliverySkippedTopRankReasons) && tel.preDeliverySkippedTopRankReasons.length > 0) {
    const items = tel.preDeliverySkippedTopRankReasons as Array<{ verdict?: string }>;
    const mustRead = items.filter((x) => x?.verdict === "MUST_READ").length;
    hints.push(`pde_skip_reasons=${items.length}(MUST_READ=${mustRead})`);
  }
  if (typeof tel.cleanFinalizerAccepted === "number") {
    hints.push(`clean_finalizer_accepted=${tel.cleanFinalizerAccepted}`);
  }
  if (typeof tel.cleanFinalizerRejectedGuard === "number" && tel.cleanFinalizerRejectedGuard > 0) {
    hints.push(`clean_finalizer_rejected_guard=${tel.cleanFinalizerRejectedGuard}`);
  }
  if (typeof tel.cleanFinalizerRejectedReason === "string" && tel.cleanFinalizerRejectedReason.trim()) {
    hints.push(`clean_finalizer_reject=${tel.cleanFinalizerRejectedReason.trim()}`);
  }
  const ledgerCalls =
    typeof tel.queryEntityLedgerCalls === "number"
      ? tel.queryEntityLedgerCalls
      : typeof tel.ledgerToolCalls === "number"
        ? tel.ledgerToolCalls
        : undefined;
  if (ledgerCalls !== undefined) {
    hints.push(`ledger_calls=${ledgerCalls}`);
  }
  if (Array.isArray(tel.truncationEvents) && tel.truncationEvents.length > 0) {
    const events = tel.truncationEvents as Array<{ label?: string }>;
    const uniqueLabels: string[] = [];
    for (const ev of events) {
      const lbl = typeof ev?.label === "string" ? ev.label.trim() : "";
      if (lbl && !uniqueLabels.includes(lbl)) {
        uniqueLabels.push(lbl);
        if (uniqueLabels.length >= 3) break;
      }
    }
    const suffix = uniqueLabels.length > 0 ? `(${uniqueLabels.join(",")})` : "";
    hints.push(`truncations=${events.length}${suffix}`);
  }
  return hints;
}

function selectDisjointValidationIdsByBenchmark(
  passIdsByBench: Record<string, string[]>,
  failIdsByBench: Record<string, string[]>,
  excludedByBench: Record<string, Set<string>>,
  totalCap: number,
): Record<string, string[]> {
  const benches = Array.from(
    new Set([...Object.keys(passIdsByBench), ...Object.keys(failIdsByBench)]),
  ).sort();
  if (benches.length === 0 || totalCap <= 0) return {};
  const perBenchCap = Math.max(1, Math.ceil(totalCap / benches.length));
  const out: Record<string, string[]> = {};
  let remaining = totalCap;

  for (const bench of benches) {
    if (remaining <= 0) break;
    const excl = excludedByBench[bench] ?? new Set<string>();
    const availPass = (passIdsByBench[bench] ?? []).filter((id) => !excl.has(id));
    const availFail = (failIdsByBench[bench] ?? []).filter((id) => !excl.has(id));
    const takeTotal = Math.min(perBenchCap, availPass.length + availFail.length, remaining);
    if (takeTotal <= 0) continue;
    // Interleave remaining passing and failing unseen queries cleanly for Stage 3 balance
    const picked: string[] = [];
    let pi = 0;
    let fi = 0;
    while (picked.length < takeTotal && (pi < availPass.length || fi < availFail.length)) {
      if (pi < availPass.length && picked.length < takeTotal) picked.push(availPass[pi++]!);
      if (fi < availFail.length && picked.length < takeTotal) picked.push(availFail[fi++]!);
    }
    if (picked.length > 0) {
      out[bench] = picked;
      remaining -= picked.length;
    }
  }
  return out;
}

function selectBalancedIdsByBenchmark(
  idsByBench: Record<string, string[]>,
  totalCap: number,
): Record<string, string[]> {
  const benches = Object.keys(idsByBench).sort();
  if (benches.length === 0 || totalCap <= 0) return {};
  const perBenchCap = Math.max(1, Math.ceil(totalCap / benches.length));
  const out: Record<string, string[]> = {};
  let remaining = totalCap;

  for (const bench of benches) {
    if (remaining <= 0) break;
    const take = Math.min(perBenchCap, idsByBench[bench]!.length, remaining);
    if (take > 0) {
      out[bench] = idsByBench[bench]!.slice(0, take);
      remaining -= take;
    }
  }
  return out;
}

interface CachedBaselineRecordOutcome {
  benchmark_id: string;
  query_id: string;
  passed: boolean;
  compliant: boolean;
  recall: number;
  recallCounted: boolean;
  tokens: number;
  wallMs: number;
}

function buildBaselineSubsetMetrics(
  recordsByKey: ReadonlyMap<string, CachedBaselineRecordOutcome>,
  queryIdsByBench: Record<string, string[]>,
): StageEvalMetrics | undefined {
  let totalEvaluated = 0;
  let passCount = 0;
  let compliantCount = 0;
  let recallSum = 0;
  let recallDenom = 0;
  let tokSum = 0;
  let wallSum = 0;
  const perBenchPassRate: Record<string, number> = {};
  const perQueryPass: Record<string, boolean> = {};

  for (const [bench, qids] of Object.entries(queryIdsByBench)) {
    let bEval = 0;
    let bPass = 0;
    for (const qid of qids) {
      const rec = recordsByKey.get(`${bench}::${qid}`);
      if (!rec) continue;
      bEval += 1;
      totalEvaluated += 1;
      if (rec.passed) {
        bPass += 1;
        passCount += 1;
      }
      if (rec.compliant) compliantCount += 1;
      if (rec.recallCounted) {
        recallSum += rec.recall;
        recallDenom += 1;
      }
      tokSum += rec.tokens;
      wallSum += rec.wallMs;
      perQueryPass[qid] = rec.passed;
    }
    if (bEval > 0) {
      perBenchPassRate[bench] = Number((bPass / bEval).toFixed(4));
    }
  }

  if (totalEvaluated === 0) return undefined;
  return {
    stage: "generalization_val",
    total_evaluated: totalEvaluated,
    pass_count: passCount,
    pass_rate: Number((passCount / totalEvaluated).toFixed(4)),
    compliance_rate: Number((compliantCount / totalEvaluated).toFixed(4)),
    mean_recall: Number((recallDenom > 0 ? recallSum / recallDenom : 1).toFixed(4)),
    avg_tokens: Number((tokSum / totalEvaluated).toFixed(1)),
    avg_wall_ms: Number((wallSum / totalEvaluated).toFixed(1)),
    per_benchmark_pass_rate: perBenchPassRate,
    per_query_pass: perQueryPass,
  };
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function deterministicShuffle<T>(items: readonly T[], rng: () => number): T[] {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j]!, arr[i]!];
  }
  return arr;
}

/**
 * Seeded stratified random Stage-4 sampling across completed benchmark runs.
 * Preserves each benchmark's pass/fail stratification while eliminating sequential
 * `.slice(0, N)` conversation/document bias, and returns calibrated baseline metrics
 * over the exact sampled query IDs.
 */
export function sampleStratifiedRandomQueryIds(
  runRoots: readonly string[],
  opts: { perBenchmark: number; seed: number },
): { queryIdsByBenchmark: Record<string, string[]>; baselineMetrics: StageEvalMetrics } {
  const discoveredRuns = discoverBenchmarkRuns(runRoots);
  const rng = mulberry32(opts.seed);
  const passIdsByBench: Record<string, string[]> = {};
  const failIdsByBench: Record<string, string[]> = {};
  const recordsByKey = new Map<string, CachedBaselineRecordOutcome>();

  for (const run of discoveredRuns) {
    const report = JSON.parse(fs.readFileSync(run.report_path, "utf-8")) as RunCheckReport;
    const pList = (passIdsByBench[run.benchmark_id] ??= []);
    const fList = (failIdsByBench[run.benchmark_id] ??= []);
    for (const rec of report.records) {
      const qid = rec.verdict.query_id;
      const passed = rec.verdict.overall_verdict === "PASS";
      const compliant =
        rec.verdict.tool_and_loop_telemetry.passed && rec.verdict.trajectory_health.passed;
      const recallCounted = !rec.excluded_from_doc_recall_denominator;
      const recall = recallCounted ? (rec.verdict.outcome_quality.evidence_recall_at_k ?? 0) : 0;
      recordsByKey.set(`${run.benchmark_id}::${qid}`, {
        benchmark_id: run.benchmark_id,
        query_id: qid,
        passed,
        compliant,
        recall,
        recallCounted,
        tokens: rec.total_llm_tokens ?? 0,
        wallMs: rec.wall_clock_ms ?? 0,
      });
      if (passed) pList.push(qid);
      else fList.push(qid);
    }
  }

  const queryIdsByBenchmark: Record<string, string[]> = {};
  for (const bench of Array.from(
    new Set([...Object.keys(passIdsByBench), ...Object.keys(failIdsByBench)]),
  ).sort()) {
    const pShuffled = deterministicShuffle(passIdsByBench[bench] ?? [], rng);
    const fShuffled = deterministicShuffle(failIdsByBench[bench] ?? [], rng);
    const totalAvail = pShuffled.length + fShuffled.length;
    if (totalAvail === 0) continue;
    const targetN = Math.min(opts.perBenchmark, totalAvail);
    const passTarget = Math.min(
      pShuffled.length,
      Math.round((targetN * pShuffled.length) / totalAvail),
    );
    const failTarget = Math.min(fShuffled.length, targetN - passTarget);
    const remPass = Math.min(pShuffled.length - passTarget, targetN - passTarget - failTarget);
    queryIdsByBenchmark[bench] = [
      ...pShuffled.slice(0, passTarget + remPass),
      ...fShuffled.slice(0, failTarget),
    ];
  }

  const baselineMetrics = buildBaselineSubsetMetrics(recordsByKey, queryIdsByBenchmark) ?? {
    stage: "generalization_val",
    total_evaluated: 0,
    pass_count: 0,
    pass_rate: 0,
    compliance_rate: 1,
    mean_recall: 1,
    avg_tokens: 0,
    avg_wall_ms: 0,
    per_benchmark_pass_rate: {},
    per_query_pass: {},
  };

  return { queryIdsByBenchmark, baselineMetrics };
}

/**
 * Build a unified outer-loop attribution and failure-clustering report across
 * one or more completed benchmark run roots.
 */
export function buildAttributionReport(
  runRoots: readonly string[],
  opts?: {
    errorBatchSize?: number;
    guardBatchSize?: number;
    valBatchSize?: number;
    maxRepresentativeTraces?: number;
  },
): AttributionReport {
  const errorBatchSize = opts?.errorBatchSize ?? 24;
  const guardBatchSize = opts?.guardBatchSize ?? 24;
  const valBatchSize = opts?.valBatchSize ?? guardBatchSize;
  const maxReps = opts?.maxRepresentativeTraces ?? 3;

  const discoveredRuns = discoverBenchmarkRuns(runRoots);
  const perBenchmark: Record<string, BenchmarkRunStats> = {};
  const funnelHistogram = initFunnelCounts();
  const subClusterHistogram = initSubClusterCounts();

  const clusterGroups = new Map<
    string,
    {
      funnel_bucket: FunnelErrorCode;
      sub_cluster: FailureSubCluster;
      traces: FailureTraceRecord[];
      benchmarks: Record<string, number>;
    }
  >();

  const passIdsByBench: Record<string, string[]> = {};
  const failIdsByBenchPriority: Record<string, FailureTraceRecord[]> = {};
  const recordsByKey = new Map<string, CachedBaselineRecordOutcome>();

  let totalEvaluated = 0;
  let totalPass = 0;
  let totalFail = 0;
  let complianceNumerator = 0;
  let recallWeightedSum = 0;
  let recallWeightCount = 0;

  for (const run of discoveredRuns) {
    const report = JSON.parse(fs.readFileSync(run.report_path, "utf-8")) as RunCheckReport;
    const bFunnel = initFunnelCounts();
    let bPass = 0;
    let bFail = 0;
    let bCompliant = 0;
    let bRecallSum = 0;
    let bRecallDenom = 0;
    let bTokenSum = 0;
    let bWallSum = 0;

    passIdsByBench[run.benchmark_id] = passIdsByBench[run.benchmark_id] ?? [];
    failIdsByBenchPriority[run.benchmark_id] = failIdsByBenchPriority[run.benchmark_id] ?? [];

    for (const rec of report.records) {
      totalEvaluated += 1;
      bTokenSum += rec.total_llm_tokens ?? 0;
      bWallSum += rec.wall_clock_ms ?? 0;

      const compliant =
        rec.verdict.tool_and_loop_telemetry.passed && rec.verdict.trajectory_health.passed;
      if (compliant) {
        bCompliant += 1;
        complianceNumerator += 1;
      }

      const recallCounted = !rec.excluded_from_doc_recall_denominator;
      const recall = recallCounted ? (rec.verdict.outcome_quality.evidence_recall_at_k ?? 0) : 0;
      if (recallCounted) {
        bRecallSum += recall;
        bRecallDenom += 1;
        recallWeightedSum += recall;
        recallWeightCount += 1;
      }

      const passed = rec.verdict.overall_verdict === "PASS";
      recordsByKey.set(`${run.benchmark_id}::${rec.verdict.query_id}`, {
        benchmark_id: run.benchmark_id,
        query_id: rec.verdict.query_id,
        passed,
        compliant,
        recall,
        recallCounted,
        tokens: rec.total_llm_tokens ?? 0,
        wallMs: rec.wall_clock_ms ?? 0,
      });

      if (passed) {
        bPass += 1;
        totalPass += 1;
        passIdsByBench[run.benchmark_id]!.push(rec.verdict.query_id);
        continue;
      }

      bFail += 1;
      totalFail += 1;

      const funnelCode = normalizeFunnelCode(
        rec.verdict.trajectory_health.funnel_failure_bucket,
        rec.verdict.overall_verdict,
      );
      bFunnel[funnelCode] += 1;
      funnelHistogram[funnelCode] += 1;

      const session = readSessionSafe(run.sessions_dir, rec.verdict.query_id);
      const subCluster = classifyFailureSubCluster(rec, session);
      subClusterHistogram[subCluster] += 1;

      const components = mapClusterToComponents(funnelCode, subCluster);
      const trace: FailureTraceRecord = {
        benchmark_id: run.benchmark_id,
        query_id: rec.verdict.query_id,
        eval_track: rec.verdict.eval_track,
        overall_verdict: rec.verdict.overall_verdict,
        funnel_bucket: funnelCode,
        sub_cluster: subCluster,
        evidence_recall_at_k: rec.verdict.outcome_quality.evidence_recall_at_k,
        nugget_coverage_ratio: rec.verdict.outcome_quality.nugget_coverage_ratio,
        turn_count: rec.verdict.tool_and_loop_telemetry.turn_count,
        search_calls: rec.verdict.tool_and_loop_telemetry.bm25_search_calls,
        read_calls: rec.verdict.tool_and_loop_telemetry.read_node_calls,
        wall_clock_ms: rec.wall_clock_ms,
        total_llm_tokens: rec.total_llm_tokens,
        violation_reasons: rec.verdict.tool_and_loop_telemetry.violation_reasons,
        telemetry_hints: extractSessionTelemetryHints(session),
        error_message: session?.error_message,
        question: session?.question,
        final_answer_excerpt: session?.final_answer_text
          ? boundedSlice(session.final_answer_text.replace(/\s+/g, " ").trim(), {
              maxChars: 240,
              label: "trace_final_answer_excerpt",
              mode: "tail_marker",
            }).text
          : undefined,
        search_queries: (session?.telemetry.searchTraces ?? []).flatMap((st) =>
          st.sub_queries.map((sq) => sq.qi_text),
        ),
        target_components: components,
      };
      failIdsByBenchPriority[run.benchmark_id]!.push(trace);

      const clusterKey = `${funnelCode}::${subCluster}`;
      const existing = clusterGroups.get(clusterKey) ?? {
        funnel_bucket: funnelCode,
        sub_cluster: subCluster,
        traces: [],
        benchmarks: {},
      };
      existing.traces.push(trace);
      existing.benchmarks[run.benchmark_id] = (existing.benchmarks[run.benchmark_id] ?? 0) + 1;
      clusterGroups.set(clusterKey, existing);
    }

    const n = Math.max(1, report.records.length);
    perBenchmark[run.benchmark_id] = {
      benchmark_id: run.benchmark_id,
      run_dir: run.run_dir,
      total_evaluated: report.records.length,
      pass_count: bPass,
      fail_count: bFail,
      pass_rate: Number((bPass / n).toFixed(4)),
      process_compliance_rate: Number((bCompliant / n).toFixed(4)),
      mean_evidence_recall: Number((bRecallDenom > 0 ? bRecallSum / bRecallDenom : 1).toFixed(4)),
      avg_tokens_per_query: Number((bTokenSum / n).toFixed(1)),
      avg_wall_clock_ms: Number((bWallSum / n).toFixed(1)),
      funnel_counts: bFunnel,
    };
  }

  const prioritizedClusters: FailureClusterSummary[] = [...clusterGroups.entries()]
    .map(([clusterKey, group]) => {
      const actionable = group.sub_cluster !== "upstream_transport_error";
      const priorityScore = actionable ? group.traces.length * 10 : group.traces.length;
      return {
        cluster_key: clusterKey,
        funnel_bucket: group.funnel_bucket,
        sub_cluster: group.sub_cluster,
        count: group.traces.length,
        share_of_failures: Number((totalFail > 0 ? group.traces.length / totalFail : 0).toFixed(4)),
        benchmarks: group.benchmarks,
        priority_score: priorityScore,
        actionable_for_harness: actionable,
        recommended_components: mapClusterToComponents(group.funnel_bucket, group.sub_cluster),
        representative_traces: group.traces.slice(0, maxReps),
      };
    })
    .sort((a, b) => b.priority_score - a.priority_score || b.count - a.count);

  const actionableFailIdsByBench: Record<string, string[]> = {};
  for (const [bench, traces] of Object.entries(failIdsByBenchPriority)) {
    const sortedTraces = [...traces].sort((a, b) => {
      const aAct = a.sub_cluster === "upstream_transport_error" ? 1 : 0;
      const bAct = b.sub_cluster === "upstream_transport_error" ? 1 : 0;
      return aAct - bAct;
    });
    actionableFailIdsByBench[bench] = sortedTraces.map((t) => t.query_id);
  }

  // Filter empty sub-clusters if caller inspects ALL_SUB_CLUSTERS; keep full zero-filled histogram.
  for (const sc of ALL_SUB_CLUSTERS) {
    subClusterHistogram[sc] = subClusterHistogram[sc] ?? 0;
  }

  const errorFocus = selectBalancedIdsByBenchmark(actionableFailIdsByBench, errorBatchSize);
  const guardPass = selectBalancedIdsByBenchmark(passIdsByBench, guardBatchSize);
  const excludedByBench: Record<string, Set<string>> = {};
  for (const bench of new Set([...Object.keys(errorFocus), ...Object.keys(guardPass)])) {
    excludedByBench[bench] = new Set([
      ...(errorFocus[bench] ?? []),
      ...(guardPass[bench] ?? []),
    ]);
  }
  const genVal = selectDisjointValidationIdsByBenchmark(
    passIdsByBench,
    actionableFailIdsByBench,
    excludedByBench,
    valBatchSize,
  );
  const genValBaselineMetrics = buildBaselineSubsetMetrics(recordsByKey, genVal);

  return {
    schema_version: "1.0.0",
    generated_at: new Date().toISOString(),
    run_roots: [...runRoots],
    discovered_runs: discoveredRuns,
    total_evaluated: totalEvaluated,
    total_pass: totalPass,
    total_fail: totalFail,
    overall_pass_rate: Number((totalEvaluated > 0 ? totalPass / totalEvaluated : 0).toFixed(4)),
    overall_compliance_rate: Number(
      (totalEvaluated > 0 ? complianceNumerator / totalEvaluated : 0).toFixed(4),
    ),
    mean_evidence_recall: Number(
      (recallWeightCount > 0 ? recallWeightedSum / recallWeightCount : 1).toFixed(4),
    ),
    per_benchmark: perBenchmark,
    funnel_histogram: funnelHistogram,
    sub_cluster_histogram: subClusterHistogram,
    prioritized_clusters: prioritizedClusters,
    error_focus_query_ids_by_benchmark: errorFocus,
    guard_pass_query_ids_by_benchmark: guardPass,
    generalization_val_query_ids_by_benchmark: genVal,
    ...(genValBaselineMetrics
      ? { generalization_val_baseline_metrics: genValBaselineMetrics }
      : {}),
  };
}

/**
 * Render a concise, human-readable Markdown attribution report for diagnostics.
 */
export function renderAttributionMarkdown(report: AttributionReport): string {
  const lines: string[] = [
    "# Dual-Loop Attribution & Failure-Clustering Report",
    "",
    `- Generated: ${report.generated_at}`,
    `- Evaluated: **${report.total_evaluated}** (${report.total_pass} PASS / ${report.total_fail} FAIL, Pass Rate **${(report.overall_pass_rate * 100).toFixed(2)}%**, Compliance **${(report.overall_compliance_rate * 100).toFixed(2)}%**, Recall **${(report.mean_evidence_recall * 100).toFixed(2)}%**)`,
    "",
    "## Per-Benchmark Summary",
    "",
    "| Benchmark | N | PASS | Pass Rate | Recall | Avg Tokens | Avg Wall (ms) | F1 | F2 | F3 | F4 | F5 |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];

  for (const stats of Object.values(report.per_benchmark)) {
    lines.push(
      `| ${stats.benchmark_id} | ${stats.total_evaluated} | ${stats.pass_count} | ${(stats.pass_rate * 100).toFixed(2)}% | ${(stats.mean_evidence_recall * 100).toFixed(2)}% | ${stats.avg_tokens_per_query} | ${stats.avg_wall_clock_ms} | ${stats.funnel_counts.F1_LEXICAL_MISS} | ${stats.funnel_counts.F2_BRIDGE_MISS} | ${stats.funnel_counts.F3_PRUNED_EARLY} | ${stats.funnel_counts.F4_SYNTHESIS_OMISSION} | ${stats.funnel_counts.F5_PREMATURE_OR_LOOP} |`,
    );
  }

  lines.push(
    "",
    "## Prioritized Failure Clusters",
    "",
    "| Priority | Cluster (`Funnel::SubCluster`) | Count | Share | Actionable | Recommended Component(s) | Benchmarks |",
    "| ---: | :--- | ---: | ---: | :---: | :--- | :--- |",
  );

  report.prioritized_clusters.forEach((c, idx) => {
    const benchStr = Object.entries(c.benchmarks)
      .map(([k, v]) => `${k}:${v}`)
      .join(", ");
    lines.push(
      `| ${idx + 1} | \`${c.cluster_key}\` | ${c.count} | ${(c.share_of_failures * 100).toFixed(1)}% | ${c.actionable_for_harness ? "YES" : "NO"} | ${c.recommended_components.join(", ")} | ${benchStr} |`,
    );
  });

  return lines.join("\n") + "\n";
}
