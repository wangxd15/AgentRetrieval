/**
 * Standalone atomic tool/primitive TypeBox schemas & normalizers (`primitives/schemas.ts`).
 *
 * Shared across `L2.5 RetrievalPrimitives`, CLI/MCP adapters, third-party agents,
 * and the stateful `L3` Pi Harness extension without pulling in Pi or Harness dependencies.
 */

import { Type, StringEnum, type Static } from "../contracts/deps.ts";
import {
  ConcurrentSearchRequestSchema,
  LocalWindowLogicSchema,
  type ConcurrentSearchRequest,
} from "../contracts/retrieval.ts";
import {
  PlanStepInputSchema,
  ProgressiveDisclosureSchema,
  SubmitReflectionSchema,
  UpdateSlotGraphSchema,
  type PlanStepInput,
  type ProgressiveDisclosureInput,
  type SubmitReflectionInput,
  type UpdateSlotGraph,
} from "../contracts/harness.ts";

export {
  ConcurrentSearchRequestSchema,
  LocalWindowLogicSchema,
  PlanStepInputSchema,
  ProgressiveDisclosureSchema,
  SubmitReflectionSchema,
  UpdateSlotGraphSchema,
  type ConcurrentSearchRequest,
  type PlanStepInput,
  type ProgressiveDisclosureInput,
  type SubmitReflectionInput,
  type UpdateSlotGraph,
};

export const DispatchBreakthroughSubagentSchema = Type.Object({
  lead_description: Type.String({ maxLength: 240 }),
  target_slot_id: Type.String(),
  doc_id: Type.String(),
  section_id: Type.Optional(Type.String()),
  chunk_id: Type.Optional(Type.String()),
});
export type DispatchBreakthroughSubagentInput = Static<typeof DispatchBreakthroughSubagentSchema>;

const bm25ConditionBaseFields = {
  condition_id: Type.Optional(Type.String()),
  strictness_tier: Type.Optional(StringEnum(["STRICT", "MODERATE", "LOOSE_REGEX"] as const)),
  lexical_chunk_query: Type.Optional(Type.String()),
  title_terms: Type.Optional(Type.Array(Type.String())),
  must_not_contain: Type.Optional(Type.Array(Type.String())),
  ripgrep_pattern: Type.Optional(Type.String()),
};

const Bm25ConditionInputSchema = Type.Object({
  ...bm25ConditionBaseFields,
  active_hop_window_logic: Type.Optional(LocalWindowLogicSchema),
});

const Bm25ConditionNoLwInputSchema = Type.Object(bm25ConditionBaseFields);

function makeBm25SearchToolInputSchema(
  conditionSchema: typeof Bm25ConditionInputSchema | typeof Bm25ConditionNoLwInputSchema,
) {
  const subQuerySchema = Type.Object({
    qi_id: Type.Optional(Type.String()),
    target_slot_id: Type.Optional(Type.String()),
    qi_text: Type.Optional(Type.String()),
    channel_preference: Type.Optional(StringEnum(["auto", "bm25", "sparse", "hybrid"] as const)),
    conditions: Type.Optional(Type.Array(conditionSchema, { minItems: 1, maxItems: 10 })),
    top_k_per_condition: Type.Optional(Type.Integer({ minimum: 1, maximum: 20 })),
  });
  return Type.Object({
    reason: Type.String({ maxLength: 360 }),
    hard_scope_filter: ConcurrentSearchRequestSchema.properties.hard_scope_filter,
    ranking_boost_terms: ConcurrentSearchRequestSchema.properties.ranking_boost_terms,
    sub_queries: Type.Array(subQuerySchema, { minItems: 1, maxItems: 6 }),
    multi_qi_merge_policy: ConcurrentSearchRequestSchema.properties.multi_qi_merge_policy,
    enable_entity_expansion: ConcurrentSearchRequestSchema.properties.enable_entity_expansion,
    confirmed_facts: Type.Optional(Type.Array(Type.String({ maxLength: 240 }), { maxItems: 10 })),
    missing_gaps: Type.Optional(Type.Array(Type.String({ maxLength: 240 }), { maxItems: 10 })),
    superseded_or_reopened: Type.Optional(
      Type.Array(Type.String({ maxLength: 240 }), { maxItems: 6 }),
    ),
    plan_steps: Type.Optional(
      Type.Array(PlanStepInputSchema, { maxItems: 10 }),
    ),
  });
}

export const Bm25SearchToolInputSchema = makeBm25SearchToolInputSchema(Bm25ConditionInputSchema);
export const Bm25SearchToolNoLwInputSchema = makeBm25SearchToolInputSchema(Bm25ConditionNoLwInputSchema);
export type Bm25SearchToolInput = Static<typeof Bm25SearchToolInputSchema>;

const UpdateSlotGraphNodeInputSchema = Type.Object(
  {
    slot_id: Type.String({ minLength: 1 }),
    surface_form: Type.Optional(Type.String()),
    question_template: Type.String({ minLength: 1 }),
    depends_on: Type.Optional(Type.Array(Type.String())),
    expected_type: Type.Optional(Type.String()),
    resolved_entity: Type.Optional(Type.String()),
    status: Type.Optional(StringEnum(["pending", "active", "resolved", "blocked"] as const)),
    evidence_pointers: Type.Optional(Type.Array(Type.String())),
  },
  { additionalProperties: false },
);

const CompactEntityResolutionInputSchema = Type.Object(
  {
    entity_name: Type.String({ minLength: 1 }),
    canonical_id: Type.Optional(Type.String()),
    aliases: Type.Optional(Type.Array(Type.String())),
    evidence_doc_ids: Type.Optional(Type.Array(Type.String())),
    confidence: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
    ambiguity_status: Type.Optional(StringEnum(["resolved", "ambiguous", "unresolved"] as const)),
  },
  { additionalProperties: false },
);

export const UpdateSlotGraphToolInputSchema = Type.Object(
  {
    question: Type.Optional(Type.String()),
    slots: Type.Array(UpdateSlotGraphNodeInputSchema, { minItems: 1, maxItems: 6 }),
    active_slot_id: Type.Optional(Type.String()),
    resolutions: Type.Optional(Type.Array(CompactEntityResolutionInputSchema)),
  },
  { additionalProperties: false },
);
export type UpdateSlotGraphToolInput = Static<typeof UpdateSlotGraphToolInputSchema>;

// Atomic primitive schemas for standalone CLI / MCP / third-party agent consumers
export const BatchReadInputSchema = Type.Object({
  reads: Type.Array(ProgressiveDisclosureSchema, { minItems: 1, maxItems: 16 }),
});
export type BatchReadInput = Static<typeof BatchReadInputSchema>;

export const InspectDocInputSchema = Type.Object({
  doc_id: Type.String({ minLength: 1 }),
});
export type InspectDocInput = Static<typeof InspectDocInputSchema>;

export const QueryEntityLedgerInputSchema = Type.Object({
  entity: Type.Optional(Type.String()),
  predicate: Type.Optional(Type.String()),
  object_value: Type.Optional(Type.String()),
  doc_id: Type.Optional(Type.String()),
  source_type: Type.Optional(Type.String()),
  date_from: Type.Optional(Type.String()),
  date_to: Type.Optional(Type.String()),
  status: Type.Optional(StringEnum(["active", "all", "superseded_or_cancelled", "dead_end"] as const)),
  limit: Type.Optional(Type.Integer({ minimum: 1, maximum: 100 })),
});
export type QueryEntityLedgerInput = Static<typeof QueryEntityLedgerInputSchema>;

export const ExactGrepInputSchema = Type.Object({
  pattern: Type.String({ minLength: 1 }),
  is_regex: Type.Optional(Type.Boolean()),
  case_sensitive: Type.Optional(Type.Boolean()),
  max_results: Type.Optional(Type.Integer({ minimum: 1, maximum: 500 })),
  dirs: Type.Optional(Type.Array(Type.String())),
  extensions: Type.Optional(Type.Array(Type.String())),
});
export type ExactGrepInput = Static<typeof ExactGrepInputSchema>;

export function normalizeSearchToolInput(
  raw: Bm25SearchToolInput | ConcurrentSearchRequest,
  defaultSlotId?: string,
): ConcurrentSearchRequest {
  const reason = (raw.reason ?? "").trim() || "retrieval";
  const fallbackSlot = defaultSlotId?.trim() || "?q0_root";
  const subQueries = (Array.isArray(raw.sub_queries) ? raw.sub_queries : []).map((sq, sqIdx) => {
    const rawConds = Array.isArray(sq.conditions) && sq.conditions.length > 0 ? sq.conditions : [{}];
    const baseText = (sq.qi_text ?? "").trim() || reason;
    const conditions = rawConds.map((c, cIdx) => ({
      condition_id: (c.condition_id ?? "").trim() || `c_${cIdx}`,
      strictness_tier: c.strictness_tier ?? ("MODERATE" as const),
      lexical_chunk_query: (c.lexical_chunk_query ?? "").trim() || baseText,
      ...(Array.isArray(c.title_terms) && c.title_terms.length > 0 ? { title_terms: c.title_terms } : {}),
      ...(Array.isArray(c.must_not_contain) && c.must_not_contain.length > 0
        ? { must_not_contain: c.must_not_contain }
        : {}),
      ...(c.ripgrep_pattern !== undefined ? { ripgrep_pattern: c.ripgrep_pattern } : {}),
      ...(c.active_hop_window_logic !== undefined
        ? { active_hop_window_logic: c.active_hop_window_logic }
        : {}),
    }));
    const qiText = (sq.qi_text ?? "").trim() || conditions[0]!.lexical_chunk_query || reason;
    return {
      qi_id: (sq.qi_id ?? "").trim() || `qi_${sqIdx}`,
      target_slot_id: (sq.target_slot_id ?? "").trim() || fallbackSlot,
      qi_text: qiText,
      ...(sq.channel_preference !== undefined ? { channel_preference: sq.channel_preference } : {}),
      conditions,
      ...(sq.top_k_per_condition !== undefined ? { top_k_per_condition: sq.top_k_per_condition } : {}),
    };
  });
  return {
    reason,
    ...(raw.hard_scope_filter !== undefined ? { hard_scope_filter: raw.hard_scope_filter } : {}),
    ...(raw.ranking_boost_terms !== undefined ? { ranking_boost_terms: raw.ranking_boost_terms } : {}),
    sub_queries: subQueries,
    ...(raw.multi_qi_merge_policy !== undefined ? { multi_qi_merge_policy: raw.multi_qi_merge_policy } : {}),
    ...(raw.enable_entity_expansion !== undefined
      ? { enable_entity_expansion: raw.enable_entity_expansion }
      : {}),
  };
}

export function normalizeUpdateSlotGraphInput(
  raw: UpdateSlotGraphToolInput | UpdateSlotGraph,
): UpdateSlotGraph {
  return {
    ...(raw.question !== undefined ? { question: raw.question } : {}),
    slots: (Array.isArray(raw.slots) ? raw.slots : []).map((slot) => ({
      slot_id: slot.slot_id,
      ...(slot.surface_form !== undefined ? { surface_form: slot.surface_form } : {}),
      question_template: slot.question_template,
      depends_on: Array.isArray(slot.depends_on) ? slot.depends_on : [],
      ...(slot.expected_type !== undefined ? { expected_type: slot.expected_type } : {}),
      ...(slot.resolved_entity !== undefined ? { resolved_entity: slot.resolved_entity } : {}),
      status: slot.status ?? (slot.resolved_entity?.trim() ? ("resolved" as const) : ("pending" as const)),
      ...(slot.evidence_pointers !== undefined ? { evidence_pointers: slot.evidence_pointers } : {}),
    })),
    ...(raw.active_slot_id !== undefined ? { active_slot_id: raw.active_slot_id } : {}),
    ...(Array.isArray(raw.resolutions)
      ? {
          resolutions: raw.resolutions.map((res) => ({
            entity_name: res.entity_name,
            ...(res.canonical_id !== undefined ? { canonical_id: res.canonical_id } : {}),
            aliases: Array.isArray(res.aliases) ? res.aliases : [],
            evidence_doc_ids: Array.isArray(res.evidence_doc_ids) ? res.evidence_doc_ids : [],
            confidence: typeof res.confidence === "number" ? res.confidence : 0.9,
            ambiguity_status: res.ambiguity_status ?? ("resolved" as const),
          })),
        }
      : {}),
  };
}

export function normalizeBracketChunkId(rawChunkId: string): string {
  if (rawChunkId.endsWith("::section")) {
    return "section";
  }
  if (rawChunkId.endsWith("::root")) {
    return "root";
  }
  return rawChunkId;
}

export function parseBracketBytePointerBody(
  body: string,
): { docId: string; sectionId: string; chunkId: string } | null {
  const parts = body.split(/(?<!:):(?!:)/);
  if (parts.length === 3 && parts[0] && parts[1] && parts[2]) {
    return {
      docId: parts[0],
      sectionId: parts[1],
      chunkId: normalizeBracketChunkId(parts[2]),
    };
  }
  if (parts.length === 2 && parts[0] && parts[1] && parts[1].includes("::")) {
    const idx = parts[1].lastIndexOf("::");
    if (idx > 0) {
      return {
        docId: parts[0],
        sectionId: parts[1].slice(0, idx),
        chunkId: normalizeBracketChunkId(parts[1]),
      };
    }
  }
  if (parts.length === 1 && parts[0]) {
    const firstIdx = parts[0].indexOf("::");
    const lastIdx = parts[0].lastIndexOf("::");
    if (firstIdx > 0 && lastIdx > firstIdx) {
      return {
        docId: parts[0].slice(0, firstIdx),
        sectionId: parts[0].slice(0, lastIdx),
        chunkId: normalizeBracketChunkId(parts[0]),
      };
    }
  }
  return null;
}
