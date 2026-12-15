/**
 * Harness Session, Belief Ledger, SlotGraph & Verifier Contracts (`contracts/harness.ts`)
 */

import { Type, StringEnum, type Static } from "./deps.ts";
import { EntityWikiCardSchema, EvidenceUtilityRoleSchema } from "./storage.ts";

export const BeliefSlotStatusSchema = StringEnum([
  "NULL",        // Unexplored
  "PARTIAL",     // Incomplete or K-branch candidate pending narrowing
  "VERIFIED",    // Grounded by ReadReceipt (and optional Layer-2 NLI)
  "CONTESTED",   // Conflicting active sources found; requires resolution
  "REOPENED",    // Previously VERIFIED, downgraded due to COUNTER_EVIDENCE or SUPERSEDED/RETRACTED update
] as const);
export type BeliefSlotStatus = Static<typeof BeliefSlotStatusSchema>;

export const BeliefSlotSchema = Type.Object({
  slot_id: Type.String(),
  description: Type.String(),
  depends_on_slots: Type.Array(Type.String(), {
    description: "Upstream slot IDs; if an upstream slot becomes REOPENED/CONTESTED, dependent slots auto-downgrade to REOPENED",
  }),
  status: BeliefSlotStatusSchema,
  k_candidate_values: Type.Array(Type.String(), {
    maxItems: 6,
    description: "Bounded multi-case values (target 1..3, hard cap 6)",
  }),
  supporting_receipt_ids: Type.Array(Type.String()),
  counter_receipt_ids: Type.Array(Type.String()),
  verifier_verdict: StringEnum(["SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "UNCHECKED"] as const),
  search_attempts: Type.Integer({ minimum: 0 }),
  no_progress_rounds: Type.Integer({ minimum: 0 }),
  revision_version: Type.Integer({ minimum: 1 }),
  last_reopened_reason: Type.Optional(Type.String()),
});
export type BeliefSlot = Static<typeof BeliefSlotSchema>;

export const ProgressSnapshotSchema = Type.Object({
  total_slots: Type.Integer({ minimum: 0 }),
  verified_slots: Type.Integer({ minimum: 0 }),
  reopened_or_contested_slots: Type.Integer({ minimum: 0 }),
  non_monotonic_coverage_ratio: Type.Number({
    minimum: 0,
    maximum: 1,
    description: "Computed dynamically from current active plan; CAN DECREASE when new counter-evidence reopens a slot",
  }),
  delta_from_prev_turn: Type.Number(),
});
export type ProgressSnapshot = Static<typeof ProgressSnapshotSchema>;

export const ProgressiveDisclosureActionSchema = StringEnum([
  "READ_CHUNK",
  "READ_PREV_CHUNK",
  "READ_NEXT_CHUNK",
  "READ_MERGED_NEIGHBORS",
  "READ_SECTION_SELF",
  "READ_SECTION_SUBTREE",
  "JEV_SCORE_DOC_SECTIONS",
  "INSPECT_DOC_CARD",
] as const);
export type ProgressiveDisclosureAction = Static<typeof ProgressiveDisclosureActionSchema>;

export const ProgressiveDisclosureSchema = Type.Object({
  reason: Type.String({
    maxLength: 200,
    description: "Concise reason why expanding this chunk, neighbor window, or section is needed",
  }),
  action: ProgressiveDisclosureActionSchema,
  doc_id: Type.String({ description: "Target document ID" }),
  chunk_id: Type.Optional(Type.String({ description: "Target chunk ID (for chunk/neighbor actions)" })),
  section_id: Type.Optional(
    Type.String({ description: "Target section node ID (for READ_SECTION_SELF / READ_SECTION_SUBTREE)" }),
  ),
  max_bytes: Type.Optional(
    Type.Integer({ minimum: 64, maximum: 32_768, description: "Optional UTF-8 byte ceiling (default 8192)" }),
  ),
  query_context: Type.Optional(
    Type.String({ description: "Optional query or slot context for JEV_SCORE_DOC_SECTIONS section ranking" }),
  ),
});
export type ProgressiveDisclosureInput = Static<typeof ProgressiveDisclosureSchema>;

export const InformationGainLevelSchema = StringEnum([
  "HIGH",
  "LOW",
  "NONE",
  "CONTRADICTION_OR_UPDATE",
] as const);
export type InformationGainLevel = Static<typeof InformationGainLevelSchema>;

export const GapDiagnosisSchema = StringEnum([
  "RETRIEVAL_GAP",
  "UTILIZATION_GAP",
  "NONE",
] as const);
export type GapDiagnosis = Static<typeof GapDiagnosisSchema>;

export const DiscourseStatusSchema = StringEnum([
  "CONFIRMED_FACT",
  "PROPOSAL_ONLY",
  "RETRACTED",
] as const);
export type DiscourseStatus = Static<typeof DiscourseStatusSchema>;

export const SubmitReflectionSchema = Type.Object({
  turn_summary: Type.String({ description: "Concise summary of findings from the latest search/read cycle" }),
  updated_q0_statement: Type.String({
    description: "Evolved main question statement Q0' reflecting current active slots",
  }),
  information_gain: Type.Optional(InformationGainLevelSchema),
  gap_diagnosis: Type.Optional(GapDiagnosisSchema),
  specific_missing_fact: Type.Optional(
    Type.String({ description: "Exact missing fact required to break out of a Utilization Gap" }),
  ),
  newly_failed_hypotheses: Type.Optional(
    Type.Array(Type.String(), { description: "Dead-end search hypotheses to exclude in subsequent turns" }),
  ),
  discourse_status: Type.Optional(DiscourseStatusSchema),
  slot_updates: Type.Optional(
    Type.Array(
      Type.Object({
        slot_id: Type.String(),
        description: Type.String(),
        depends_on_slots: Type.Optional(Type.Array(Type.String())),
        action: StringEnum(["OPEN_OR_PARTIAL", "VERIFY_WITH_RECEIPTS", "REOPEN_ON_COUNTER_EVIDENCE"] as const),
        values: Type.Array(Type.String(), { maxItems: 6 }),
        receipt_ids: Type.Array(Type.String(), {
          description: "Tool-issued ReadReceipt IDs ('rcpt_...') grounding this update",
        }),
        reopen_reason: Type.Optional(Type.String()),
      }),
    ),
  ),
  reading_notes: Type.Array(
    Type.Object({
      doc_id: Type.String(),
      doc_title: Type.String(),
      visited_nodes: Type.Array(Type.String()),
      utility_role: EvidenceUtilityRoleSchema,
      discourse_status: Type.Optional(DiscourseStatusSchema),
      receipt_ids: Type.Array(Type.String()),
      agent_summary_note: Type.String(),
    }),
  ),
  wiki_cards: Type.Optional(Type.Array(EntityWikiCardSchema)),
  next_route_decision: StringEnum([
    "1_CLARIFY_ENTITY_WIKI_CARD",
    "2_EXPAND_OR_CONTINUE_SEARCH",
    "3_RELAX_OR_PIVOT_SAME_QUERY",
    "4_GENERATE_NEW_SUB_QUESTIONS",
    "5_PROCEED_NEXT_OR_FINALIZE",
  ] as const),
});
export type SubmitReflectionInput = Static<typeof SubmitReflectionSchema>;

export const CompactEntityResolutionSchema = Type.Object(
  {
    entity_name: Type.String({ minLength: 1 }),
    canonical_id: Type.Optional(Type.String()),
    aliases: Type.Array(Type.String()),
    evidence_doc_ids: Type.Array(Type.String()),
    confidence: Type.Number({ minimum: 0, maximum: 1 }),
    ambiguity_status: StringEnum(["resolved", "ambiguous", "unresolved"] as const),
  },
  { additionalProperties: false },
);
export type CompactEntityResolution = Static<typeof CompactEntityResolutionSchema>;

export const SlotGraphNodeSchema = Type.Object(
  {
    slot_id: Type.String({ minLength: 1 }),
    surface_form: Type.Optional(Type.String()),
    question_template: Type.String({ minLength: 1 }),
    depends_on: Type.Array(Type.String()),
    expected_type: Type.Optional(Type.String()),
    resolved_entity: Type.Optional(Type.String()),
    status: StringEnum(["pending", "active", "resolved", "blocked"] as const),
    evidence_pointers: Type.Optional(Type.Array(Type.String())),
  },
  { additionalProperties: false },
);
export type SlotGraphNode = Static<typeof SlotGraphNodeSchema>;

export const UpdateSlotGraphSchema = Type.Object(
  {
    question: Type.Optional(Type.String()),
    slots: Type.Array(SlotGraphNodeSchema, { minItems: 1, maxItems: 6 }),
    active_slot_id: Type.Optional(Type.String()),
    resolutions: Type.Optional(Type.Array(CompactEntityResolutionSchema)),
  },
  { additionalProperties: false },
);
export type UpdateSlotGraph = Static<typeof UpdateSlotGraphSchema>;

export const ValidateSlotGraphRequestSchema = Type.Object(
  {
    question: Type.String({ minLength: 1 }),
    slots: Type.Array(SlotGraphNodeSchema, { minItems: 1, maxItems: 6 }),
    evidence_context: Type.Optional(Type.String()),
  },
  { additionalProperties: false },
);
export type ValidateSlotGraphRequest = Static<typeof ValidateSlotGraphRequestSchema>;

export const ValidateSlotGraphResponseSchema = Type.Object(
  {
    valid: Type.Boolean(),
    errors: Type.Array(Type.String()),
    active_slot_id: Type.Optional(Type.String()),
    ready_slot_ids: Type.Array(Type.String()),
  },
  { additionalProperties: false },
);
export type ValidateSlotGraphResponse = Static<typeof ValidateSlotGraphResponseSchema>;

export interface PreDeliveryEvaluatorCandidate {
  doc_id: string;
  title: string;
  best_rank: number;
  is_read: boolean;
  meta_badge?: string;
  nav_hint?: string;
  preview_snippet?: string;
  skipped_higher_rank?: boolean;
  same_title_as_read?: boolean;
  referenced_by_read_doc?: boolean;
}

export interface PreDeliveryEvaluatorWikiLead {
  doc_id: string;
  title: string;
  wiki_type: string;
  is_read: boolean;
  linked_doc_ids: string[];
  preview: string;
}

export interface PreDeliveryEvaluatorReadExcerpt {
  doc_id: string;
  title: string;
  excerpt: string;
  full_doc_read?: boolean;
  read_bytes?: number;
  total_bytes?: number;
}

export const PlanStepStatusSchema = StringEnum([
  "pending",
  "in_progress",
  "success",
  "fail",
  "canceled",
] as const);
export type PlanStepStatus = Static<typeof PlanStepStatusSchema>;

export const PlanStepGranularitySchema = StringEnum(["fine", "coarse"] as const);
export type PlanStepGranularity = Static<typeof PlanStepGranularitySchema>;

export const PlanStepInputSchema = Type.Object(
  {
    id: Type.String({ minLength: 1, maxLength: 48 }),
    goal: Type.String({ minLength: 1, maxLength: 240 }),
    status: PlanStepStatusSchema,
    granularity: Type.Optional(PlanStepGranularitySchema),
    depends_on: Type.Optional(Type.Array(Type.String({ minLength: 1, maxLength: 48 }), { maxItems: 4 })),
    evidence_cite: Type.Optional(Type.String({ maxLength: 160 })),
    failure_reason: Type.Optional(Type.String({ maxLength: 200 })),
  },
  { additionalProperties: false },
);
export type PlanStepInput = Static<typeof PlanStepInputSchema>;

export interface PlanStepEntry {
  id: string;
  goal: string;
  status: PlanStepStatus;
  granularity?: PlanStepGranularity;
  depends_on?: string[];
  evidence_cite?: string;
  failure_reason?: string;
  updated_at_turn: number;
}

export interface PreDeliveryVerifierTools {
  readDocLines: (params: {
    doc_id: string;
    start_line?: number;
    end_line?: number;
    reason?: string;
  }) => Promise<string> | string;
  compute?: (input: Record<string, unknown>) => Promise<string> | string;
}

export interface PreDeliveryEvaluatorInput {
  question: string;
  draftText: string;
  surfacedWikiLeads: PreDeliveryEvaluatorWikiLead[];
  surfacedCandidates: PreDeliveryEvaluatorCandidate[];
  verifiedReadExcerpts: PreDeliveryEvaluatorReadExcerpt[];
  remainingWallMs: number;
  searchCallCount?: number;
  hasEntityLedger?: boolean;
  entityLedgerCalls?: number;
  planStateSummary?: string;
  answerableOnly?: boolean;
  readButUncitedDocs?: Array<{ doc_id: string; title: string }>;
  truncatedExcerptDocIds?: string[];
  verifierTools?: PreDeliveryVerifierTools;
  thinkingLevel?: "low" | "medium" | "high" | "max";
  signal?: AbortSignal;
}

export interface PreDeliveryEvaluatorSkippedReason {
  doc_id: string;
  rank?: number;
  verdict: "EXCLUDE" | "MUST_READ";
  reason: string;
}

export interface PreDeliveryEvaluatorResult {
  verdict: "PASS" | "REVISE";
  rationale?: string;
  actionableGuidance?: string;
  targetDocIds?: string[];
  skippedTopRankReasons?: PreDeliveryEvaluatorSkippedReason[];
  compassAuditMarkdown?: string;
  premiseMismatchDetected?: boolean;
  auditToolCalls?: number;
  auditDocsInspected?: string[];
  parseFallback?: boolean;
  timedOut?: boolean;
  usage?: {
    inputTokens: number;
    cacheReadTokens: number;
    cacheWriteTokens: number;
    outputTokens: number;
  };
  usageTurns?: Array<{
    inputTokens: number;
    cacheReadTokens: number;
    cacheWriteTokens: number;
    outputTokens: number;
  }>;
}
