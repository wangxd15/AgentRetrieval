/**
 * Core contracts for AgentRetrieval's Dual-Loop Reflective Harness Evolution.
 *
 * Outer loop (fixed & deterministic): ingests completed benchmark runs, groups
 * failures into F1..F5 funnel buckets and fine-grained behavioral sub-clusters,
 * computes priority credit assignment, and enforces 3-tier anti-overfit gates.
 *
 * Inner loop (mutable harness optimization): proposes targeted, general updates
 * to system prompts, skills, pre-delivery verifiers, format guards, or wiki cues,
 * screens them against anti-overfit lint rules, and maintains a multi-objective
 * Pareto frontier of verified harness candidates.
 */

import type { PromptFingerprintBundle } from "../shared/prompt-fingerprint.ts";

export interface EvalQueryRecordLike {
  benchmark_id: string;
  excluded_from_doc_recall_denominator?: boolean;
  total_llm_tokens: number;
  wall_clock_ms: number;
  verdict: {
    query_id: string;
    eval_track: "ACCURACY_EXACT" | "COVERAGE_NUGGETS" | "HYBRID";
    overall_verdict: string;
    tool_and_loop_telemetry: {
      passed: boolean;
      turn_count: number;
      bm25_search_calls: number;
      read_node_calls: number;
      violation_reasons: string[];
    };
    trajectory_health: {
      passed: boolean;
      funnel_failure_bucket: string;
    };
    outcome_quality: {
      evidence_recall_at_k: number | null;
      nugget_coverage_ratio?: number;
      boolean_checklist_results: Array<{
        check_id: string;
        passed: boolean;
      }>;
    };
  };
}

export interface EvalSessionRecordLike {
  question?: string;
  final_answer_text?: string;
  error_message?: string;
  telemetry: {
    searchTraces: Array<{
      sub_queries: Array<{ qi_text: string }>;
    }>;
    [key: string]: unknown;
  };
}

export interface EvalRunCheckReportLike {
  benchmark_id?: string;
  records: EvalQueryRecordLike[];
}

export type FunnelErrorCode =
  | "F1_LEXICAL_MISS"
  | "F2_BRIDGE_MISS"
  | "F3_PRUNED_EARLY"
  | "F4_SYNTHESIS_OMISSION"
  | "F5_PREMATURE_OR_LOOP";

export type FailureSubCluster =
  | "upstream_transport_error"
  | "budget_or_loop_exhaustion"
  | "tex_wrapper_in_box"
  | "missing_boxed"
  | "false_abstention"
  | "lexical_recall_miss"
  | "multi_hop_bridge_break"
  | "unread_high_rank_skip"
  | "partial_read_omission"
  | "unresolved_relative_date"
  | "verbose_boxed_format"
  | "synthesis_mismatch";

export type MutableHarnessComponent =
  | "system_prompt"
  | "retrieval_skill"
  | "pre_delivery_evaluator"
  | "clean_context_finalizer"
  | "format_guard"
  | "hippocampal_wiki_hint";

export interface HarnessCandidate {
  candidate_id: string;
  parent_id: string | null;
  generation: number;
  created_at: string;
  rationale?: string;
  /** Mapping from mutable component key to its full prompt/rule text or patch summary. */
  components: Partial<Record<MutableHarnessComponent, string>>;
}

export interface DiscoveredBenchmarkRun {
  benchmark_id: string;
  run_dir: string;
  report_path: string;
  sessions_dir: string;
}

export interface FailureTraceRecord {
  benchmark_id: string;
  query_id: string;
  eval_track: "ACCURACY_EXACT" | "COVERAGE_NUGGETS" | "HYBRID";
  overall_verdict: "FAIL_TOOL_LOOP" | "FAIL_TRAJECTORY" | "FAIL_OUTCOME_GT";
  funnel_bucket: FunnelErrorCode;
  sub_cluster: FailureSubCluster;
  evidence_recall_at_k: number;
  nugget_coverage_ratio: number;
  turn_count: number;
  search_calls: number;
  read_calls: number;
  wall_clock_ms: number;
  total_llm_tokens: number;
  violation_reasons: string[];
  telemetry_hints?: string[];
  error_message?: string;
  question?: string;
  final_answer_excerpt?: string;
  search_queries: string[];
  target_components: MutableHarnessComponent[];
}

export interface FailureClusterSummary {
  cluster_key: string;
  funnel_bucket: FunnelErrorCode;
  sub_cluster: FailureSubCluster;
  count: number;
  share_of_failures: number;
  benchmarks: Record<string, number>;
  /** Higher priority values indicate actionable harness/prompt failures ahead of infra blips. */
  priority_score: number;
  actionable_for_harness: boolean;
  recommended_components: MutableHarnessComponent[];
  representative_traces: FailureTraceRecord[];
}

export interface BenchmarkRunStats {
  benchmark_id: string;
  run_dir: string;
  total_evaluated: number;
  pass_count: number;
  fail_count: number;
  pass_rate: number;
  process_compliance_rate: number;
  mean_evidence_recall: number;
  avg_tokens_per_query: number;
  avg_wall_clock_ms: number;
  funnel_counts: Record<FunnelErrorCode, number>;
}

export interface AttributionReport {
  schema_version: "1.0.0";
  generated_at: string;
  run_roots: string[];
  discovered_runs: DiscoveredBenchmarkRun[];
  total_evaluated: number;
  total_pass: number;
  total_fail: number;
  overall_pass_rate: number;
  overall_compliance_rate: number;
  mean_evidence_recall: number;
  per_benchmark: Record<string, BenchmarkRunStats>;
  funnel_histogram: Record<FunnelErrorCode, number>;
  sub_cluster_histogram: Record<FailureSubCluster, number>;
  prioritized_clusters: FailureClusterSummary[];
  /** Stratified high-priority failing QIDs per benchmark for Stage 1 fast screening. */
  error_focus_query_ids_by_benchmark: Record<string, string[]>;
  /** Stratified passing QIDs per benchmark for Stage 2 anti-regression guard. */
  guard_pass_query_ids_by_benchmark: Record<string, string[]>;
  /** Disjoint mixed holdout QIDs per benchmark for Stage 3 generalization gate. */
  generalization_val_query_ids_by_benchmark?: Record<string, string[]>;
  /** Exact baseline metrics restricted to `generalization_val_query_ids_by_benchmark` for calibrated Stage 3 comparison. */
  generalization_val_baseline_metrics?: StageEvalMetrics;
}

export interface MutationProposal {
  target_component: MutableHarnessComponent;
  diagnosis: string;
  proposed_text: string;
  change_summary: string;
  expected_cluster_key?: string;
}

export interface AntiOverfitLintResult {
  ok: boolean;
  reasons: string[];
}

export interface StageEvalMetrics {
  stage: "error_focus" | "guard_pass" | "generalization_val";
  total_evaluated: number;
  pass_count: number;
  pass_rate: number;
  compliance_rate: number;
  mean_recall: number;
  avg_tokens: number;
  avg_wall_ms: number;
  per_benchmark_pass_rate: Record<string, number>;
  per_query_pass: Record<string, boolean>;
  attribution?: AttributionReport;
}

export interface StageGateResult {
  passed: boolean;
  failed_stage?: "error_focus" | "guard_pass" | "generalization_val";
  reason: string;
  error_fixes: number;
  regressions_on_guard: number;
  paired_recheck_exempted_qids?: string[];
  stage1?: StageEvalMetrics;
  stage2?: StageEvalMetrics;
  stage3?: StageEvalMetrics;
}

export interface CandidateScoreVector {
  macro_pass_rate: number;
  macro_recall: number;
  compliance_rate: number;
  neg_avg_tokens: number;
  neg_avg_wall_ms: number;
  per_benchmark_pass_rate: Record<string, number>;
  per_query_pass: Record<string, boolean>;
}

export interface ParetoEntry {
  candidate: HarnessCandidate;
  scores: CandidateScoreVector;
  admitted_at_round: number;
}

export interface EvolutionRoundRecord {
  round: number;
  parent_candidate_id: string;
  candidate_id: string;
  cluster_key: string;
  target_component: MutableHarnessComponent;
  lint_result: AntiOverfitLintResult;
  gate_result?: StageGateResult;
  prompt_fingerprints?: PromptFingerprintBundle;
  admitted_to_pareto: boolean;
  timestamp: string;
}

export interface EvolutionCampaignState {
  schema_version: "1.0.0";
  mode: "analyze-only" | "dry-run" | "evolve";
  started_at: string;
  updated_at: string;
  current_round: number;
  seed_prompt_fingerprints?: PromptFingerprintBundle;
  effective_config?: Record<string, unknown>;
  frontier: ParetoEntry[];
  rounds: EvolutionRoundRecord[];
}

export interface ReflectionPacket {
  candidate_id: string;
  target_component: MutableHarnessComponent;
  current_component_text: string;
  cluster: FailureClusterSummary;
  previous_failed_attempts: Array<{ reason: string; change_summary: string }>;
}

export interface ReflectiveProposer {
  proposeMutation(packet: ReflectionPacket): Promise<MutationProposal>;
}

export interface BenchmarkEvaluatorAdapter {
  evaluateSubset(params: {
    candidate: HarnessCandidate;
    stage: "error_focus" | "guard_pass" | "generalization_val";
    queryIdsByBenchmark: Record<string, string[]>;
    outDir: string;
  }): Promise<StageEvalMetrics>;
}

export interface TraceSource {
  discoverRuns(): DiscoveredBenchmarkRun[];
  loadRunCheckReport(run: DiscoveredBenchmarkRun): EvalRunCheckReportLike | undefined;
}

export interface PatchTarget {
  readonly component: MutableHarnessComponent;
  read(): string;
  write(nextText: string): void;
}
