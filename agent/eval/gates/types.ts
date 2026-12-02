/**
 * Evaluation Gate Artifact Types (`eval/gates/types.ts`)
 *
 * Strict Blindness Invariant:
 * `RecordedQuerySession` NEVER contains `gold_answers`, `gold_evidence`, `gold_nuggets`,
 * or `is_unanswerable`. Ground truth is joined only post-hoc inside `retrieval-eval run-check`.
 */

import type {
  GlobalBudgetLedger,
  HarnessStagePreset,
  LexicalProfileId,
  NormalizedEvalQuery,
  QueryEvaluationVerdict,
  ReadReceipt,
} from "../../src/contracts/core-schemas.ts";
import type { TruncationEvent } from "../../src/harness/bounded-slice.ts";
import type { EffectiveHarnessConfig } from "../../src/harness/effective-config.ts";
import type { PromptFingerprintBundle } from "../../src/harness/prompt-fingerprint.ts";

export interface RecordedToolCallSummary {
  id: string;
  name: string;
  docId?: string;
  action?: string;
}

export interface RecordedToolResultSummary {
  toolCallId: string;
  toolName: string;
  isError: boolean;
  retrievedDocids: string[];
  receiptIds: string[];
  textPreview?: string;
}

export interface RecordedMessageSummary {
  role: string;
  textPreview?: string;
  toolCalls?: RecordedToolCallSummary[];
  toolResult?: RecordedToolResultSummary;
}

export interface RecordedSearchTrace {
  turn_index: number;
  reason: string;
  sub_queries: Array<{ qi_id: string; target_slot_id: string; qi_text: string }>;
  hit_doc_ids: string[];
  hit_chunk_ids: string[];
  retrieved_count: number;
  jev_reranked: boolean;
  total_candidates: number;
  layer2_hits: number;
  timing_ms: number;
}

export interface RecordedReadTrace {
  turn_index: number;
  action: string;
  doc_id: string;
  chunk_id?: string;
  section_id?: string;
  receipt_id?: string;
  bytes_read: number;
  found: boolean;
}

export interface RecordedM3Trace {
  reason: string;
  sub_query_count: number;
  jev_reranked: boolean;
  total_candidates: number;
  layer2_hits: number;
  hit_doc_ids: string[];
  hit_chunk_ids: string[];
  timing_ms: number;
}

export interface RecordedLlmTokenTurn {
  turn_index: number;
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  total_tokens: number;
}

export interface RecordedHarnessTelemetry {
  duplicateQueryBlocks: number;
  budgetBlocks: number;
  controllerBlocks: number;
  sandboxReadJailBlocks: number;
  scopeBlocks: number;
  schemaOrPairingErrors: number;
  settleRepairCount: number;
  compactionEvents: number;
  toolExecutionErrors: string[];
  searchTraces: RecordedSearchTrace[];
  readTraces: RecordedReadTrace[];
  m3SearchTraces: RecordedM3Trace[];
  llmTokenTurns: RecordedLlmTokenTurn[];
  reopenedSlotCount?: number;
  truncationEvents?: TruncationEvent[];
}

export interface RecordedQuerySession {
  schema_version: "1.5.0";
  benchmark_id: string;
  corpus_version: string;
  stage_preset: HarnessStagePreset;
  lexical_profile: LexicalProfileId;
  snapshot_dir: string;
  query_id: string;
  eval_track: "ACCURACY_EXACT" | "COVERAGE_NUGGETS" | "HYBRID";
  question: string;
  final_answer_text: string;
  wall_clock_ms: number;
  aborted_or_timed_out: boolean;
  error_message?: string;
  turn_count: number;
  budget_ledger: GlobalBudgetLedger;
  telemetry: RecordedHarnessTelemetry;
  issued_receipts: ReadReceipt[];
  messages_summary: RecordedMessageSummary[];
  prompt_fingerprints?: PromptFingerprintBundle;
}

export interface RunManifest {
  schema_version: "1.5.0";
  benchmark_id: string;
  stage_preset: HarnessStagePreset;
  lexical_profile: LexicalProfileId;
  snapshot_dir: string;
  queries_jsonl_path: string;
  corpus_version: string;
  seed?: number;
  disable_local_window?: boolean;
  inline_preview_k?: number;
  read_batch_size?: number;
  effective_config?: EffectiveHarnessConfig;
  created_at: string;
}

export type RatchetMode = "LOCKED_PASS" | "FRONTIER_DIAGNOSTIC";

export interface RatchetCaseFile {
  schema_version: "1.5.0";
  case_id: string;
  benchmark_id: string;
  ratchet_mode: RatchetMode;
  baseline_v0_verdict?: string;
  expected_v1_verdict?: string;
  created_at: string;
  notes?: string;
  query: NormalizedEvalQuery;
  session: RecordedQuerySession;
}

export interface EvaluatedQueryRecord {
  verdict: QueryEvaluationVerdict;
  benchmark_id: string;
  stage_preset: HarnessStagePreset;
  corpus_version: string;
  excluded_from_doc_recall_denominator: boolean;
  total_llm_tokens: number;
  wall_clock_ms: number;
}

export interface RunCheckReport {
  ok: boolean;
  command: "run-check";
  schema_version: "1.5.0";
  run_dir: string;
  benchmark_id: string;
  stage_preset: HarnessStagePreset;
  corpus_version: string;
  judge_mode: "jev-1.14.0" | "offline";
  total_evaluated: number;
  pass_count: number;
  pass_rate: number;
  process_compliance_rate: number;
  doc_recall_denominator_count: number;
  mean_evidence_recall_at_k: number | null;
  mean_nugget_coverage_ratio: number;
  avg_tokens_per_query: number;
  avg_search_calls_per_query: number;
  avg_read_node_calls_per_query: number;
  avg_wall_clock_ms: number;
  verdict_counts: Record<"PASS" | "FAIL_TOOL_LOOP" | "FAIL_TRAJECTORY" | "FAIL_OUTCOME_GT", number>;
  funnel_counts: Record<string, number>;
  effective_config?: EffectiveHarnessConfig;
  records: EvaluatedQueryRecord[];
}
