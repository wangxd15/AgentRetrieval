/**
 * Benchmark & Evaluation Verdict Contracts (`contracts/eval-schemas.ts`)
 *
 * Isolated here during Step 1.1 so domain modules avoid eval coupling,
 * ready for migration into the standalone `eval/` domain in Step 1.6.
 */

import { Type, StringEnum, type Static } from "./deps.ts";
import { HarnessFeatureFlagsSchema } from "./policy.ts";

export const GoldEvidenceUnitSchema = Type.Object({
  doc_id: Type.String(),
  section_id: Type.Optional(Type.String()),
  byte_range: Type.Optional(Type.Tuple([Type.Number(), Type.Number()])),
  evidence_role: StringEnum(["DIRECT_ANSWER", "BRIDGE_CLUE", "TEMPORAL_UPDATE"] as const),
  required_for_full_recall: Type.Boolean(),
});
export type GoldEvidenceUnit = Static<typeof GoldEvidenceUnitSchema>;

export const GoldDecompositionStepSchema = Type.Object({
  step_id: Type.String(),
  sub_question: Type.String(),
  gold_answer: Type.String(),
  support_doc_id: Type.Optional(Type.String()),
  depends_on: Type.Optional(Type.Array(Type.String())),
});
export type GoldDecompositionStep = Static<typeof GoldDecompositionStepSchema>;

export const NormalizedEvalQuerySchema = Type.Object({
  benchmark_id: Type.String(),
  split: StringEnum(["dev", "holdout", "test"] as const),
  query_id: Type.String(),
  question: Type.String(),
  question_time: Type.Optional(Type.String()),
  eval_track: StringEnum(["ACCURACY_EXACT", "COVERAGE_NUGGETS", "HYBRID"] as const),
  is_unanswerable: Type.Boolean(),
  gold_answers: Type.Array(Type.String()),
  gold_nuggets: Type.Optional(Type.Array(Type.String())),
  gold_negative_explanations: Type.Optional(
    Type.Array(Type.String(), {
      description: "Raw gold negative/abstention explanations for Tier-3 Judge grounding",
    }),
  ),
  scoped_doc_ids: Type.Optional(
    Type.Array(Type.String(), {
      description: "Optional per-query candidate document scope",
    }),
  ),
  question_decomposition: Type.Optional(
    Type.Array(GoldDecompositionStepSchema, {
      description: "Step-by-step multi-hop Golden Chain ground truth",
    }),
  ),
  sub_dataset: Type.Optional(Type.String()),
  gold_doc_count: Type.Optional(Type.Integer({ minimum: 0 })),
  gold_evidence: Type.Array(GoldEvidenceUnitSchema),
});
export type NormalizedEvalQuery = Static<typeof NormalizedEvalQuerySchema>;

export const BenchmarkManifestInputHashSchema = Type.Object({
  exists: Type.Boolean(),
  algorithm: Type.Optional(Type.Literal("sha256")),
  sha256: Type.Optional(Type.String()),
  bytes: Type.Optional(Type.Integer({ minimum: 0 })),
});

export const BenchmarkManifestSnapshotSchema = Type.Object({
  benchmark_id: Type.String(),
  benchmark_display_name: Type.String(),
  dataset_id: Type.String(),
  query_set_id: Type.String(),
  prompt_variant: Type.String(),
  query_path: Type.String(),
  qrels_path: Type.String(),
  secondary_qrels_path: Type.Optional(Type.String()),
  ground_truth_path: Type.Optional(Type.String()),
  index_path: Type.String(),
  corpus_version: Type.String(),
  harness_flags: HarnessFeatureFlagsSchema,
  input_hashes: Type.Optional(
    Type.Object({
      query: BenchmarkManifestInputHashSchema,
      qrels: BenchmarkManifestInputHashSchema,
      secondary_qrels: Type.Optional(BenchmarkManifestInputHashSchema),
      ground_truth: Type.Optional(BenchmarkManifestInputHashSchema),
    }),
  ),
  created_at: Type.String(),
});
export type BenchmarkManifestSnapshot = Static<typeof BenchmarkManifestSnapshotSchema>;

export const FunnelFailureBucketSchema = StringEnum([
  "NONE",
  "F1_LEXICAL_MISS",
  "F2_BRIDGE_MISS",
  "F3_PRUNED_EARLY",
  "F4_SYNTHESIS_OMISSION",
  "F5_PREMATURE_OR_LOOP",
] as const);
export type FunnelFailureBucket = Static<typeof FunnelFailureBucketSchema>;

export const QueryEvaluationVerdictSchema = Type.Object(
  {
    query_id: Type.String({ minLength: 1 }),
    eval_track: StringEnum(["ACCURACY_EXACT", "COVERAGE_NUGGETS", "HYBRID"] as const),
    tool_and_loop_telemetry: Type.Object(
      {
        passed: Type.Boolean(),
        turn_count: Type.Integer({ minimum: 0 }),
        bm25_search_calls: Type.Integer({ minimum: 0 }),
        read_node_calls: Type.Integer({ minimum: 0 }),
        total_read_bytes: Type.Integer({ minimum: 0 }),
        duplicate_query_blocks: Type.Integer({ minimum: 0 }),
        schema_or_pairing_errors: Type.Integer({ minimum: 0 }),
        max_no_progress_streak: Type.Integer({ minimum: 0 }),
        violation_reasons: Type.Array(Type.String()),
      },
      { additionalProperties: false },
    ),
    trajectory_health: Type.Object(
      {
        passed: Type.Boolean(),
        all_cited_receipts_verified: Type.Boolean(),
        bridge_evidence_dropped_in_compaction: Type.Boolean(),
        expected_reopen_triggered: Type.Boolean(),
        funnel_failure_bucket: FunnelFailureBucketSchema,
      },
      { additionalProperties: false },
    ),
    outcome_quality: Type.Object(
      {
        passed: Type.Boolean(),
        evidence_recall_at_k: Type.Number({ minimum: 0, maximum: 1 }),
        all_evidence_hit: Type.Boolean(),
        nugget_coverage_ratio: Type.Number({ minimum: 0, maximum: 1 }),
        boolean_checklist_results: Type.Array(
          Type.Object(
            {
              check_id: Type.String({ minLength: 1 }),
              question: Type.String({ minLength: 1 }),
              passed: Type.Boolean(),
              evidence_quote: Type.String(),
            },
            { additionalProperties: false },
          ),
        ),
      },
      { additionalProperties: false },
    ),
    overall_verdict: StringEnum([
      "PASS",
      "FAIL_TOOL_LOOP",
      "FAIL_TRAJECTORY",
      "FAIL_OUTCOME_GT",
    ] as const),
  },
  { additionalProperties: false },
);
export type QueryEvaluationVerdict = Static<typeof QueryEvaluationVerdictSchema>;

export const BatchNextActionPrescriptionSchema = Type.Object(
  {
    corpus_version: Type.String({ minLength: 1 }),
    stage_preset: Type.String({ minLength: 1 }),
    pass_rate: Type.Number({ minimum: 0, maximum: 1 }),
    process_compliance_rate: Type.Number({ minimum: 0, maximum: 1 }),
    avg_tokens_per_query: Type.Number({ minimum: 0 }),
    avg_search_calls_per_query: Type.Number({ minimum: 0 }),
    dominant_failure_bucket: StringEnum([
      "F1_LEXICAL_MISS",
      "F2_BRIDGE_MISS",
      "F3_PRUNED_EARLY",
      "F4_SYNTHESIS_OMISSION",
      "F5_PREMATURE_OR_LOOP",
      "CLEAN",
    ] as const),
    allowed_edit_whitelist: Type.Array(Type.String()),
    forbidden_edit_paths: Type.Array(Type.String()),
    new_ratchet_case_candidates: Type.Array(Type.String()),
  },
  { additionalProperties: false },
);
export type BatchNextActionPrescription = Static<typeof BatchNextActionPrescriptionSchema>;
