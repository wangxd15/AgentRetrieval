/**
 * Single Source of Truth: Cross-Module Core Schemas & Piika Contracts (v1.5.0)
 *
 * All 6 modules (M1..M6), `castorini/piika`-compatible search adapters, benchmark
 * manifest snapshots, `eval/` judge verdicts, Python M3 RPC protocol, and Pi Harness extensions
 * reference these TypeBox schemas.
 *
 * Key Contract Guarantees:
 * 1. UTF-8 Byte-Exact Addressing: All offsets are half-open UTF-8 byte intervals [start_byte, end_byte)
 *    sliced strictly via Buffer.subarray(), never JS UTF-16 string.slice().
 * 2. Immutable Corpus Snapshot: Every read/search binds to an immutable `corpus_version` + `lexical_profile`.
 * 3. Revocable Belief vs. Non-Monotonic Progress: Confirmed slots can be downgraded to REOPENED/CONTESTED
 *    upon counter-evidence or temporal supersession, cascading to dependent slots.
 * 4. 3-Tier Search Scope & 4-Layer Retrieval Separation: Separates hard filters, active-hop LocalWindow
 *    co-occurrence (via ripgrep/inverted positions), and soft Q0' ranking boosts.
 * 5. 4-Class Evidence Role: Protects BRIDGE_CLUE and COUNTER_EVIDENCE from JEV pruning and compaction.
 * 6. Piika v0.3.0 Contract Alignment: Compatible with `PiSearchBackend`, `retrievedDocids` typed details,
 *    `piSearchFailure` repair metadata, and `benchmark_manifest_snapshot.json`.
 */

import { Type, Value, StringEnum, type Static, type TSchema } from "./deps.ts";

export { Value };

export const SCHEMA_VERSION = "1.5.0" as const;

export function validateContract<T extends TSchema>(schema: T, payload: unknown): payload is Static<T> {
  return Value.Check(schema, payload);
}

// ============================================================================
// 0. Pre-Development Phase: Unified Dataset Normalization & Benchmark Manifest
//    (Aligned with castorini/piika v0.3.0 BenchmarkManifestSnapshot & BEIR)
// ============================================================================

export const ConversationMessageNodeSchema = Type.Object({
  msg_id: Type.String(),
  parent_msg_id: Type.Union([Type.String(), Type.Null()]),
  role: StringEnum(["system", "user", "assistant", "tool_call", "tool_result"] as const),
  timestamp: Type.Optional(Type.String()),
  epistemic_hint: Type.Optional(
    StringEnum(["CONFIRMED_FACT", "PROPOSAL_ONLY", "USER_QUERY", "TOOL_ERROR_OR_ROLLBACK"] as const),
  ),
  tool_call_id: Type.Optional(Type.String()),
  tool_status: Type.Optional(StringEnum(["ok", "error", "aborted", "rolled_back"] as const)),
  raw_utf8_text: Type.String(),
});
export type ConversationMessageNode = Static<typeof ConversationMessageNodeSchema>;

export const NormalizedCorpusDocSchema = Type.Object({
  benchmark_id: Type.String({
    description:
      "Dataset identifier, e.g. 'musique', 'wixqa', 'qasper', 'longmemeval_s', 'enterpriserag_bench', 'entqabench'",
  }),
  doc_id: Type.String(),
  source_uri: Type.String(),
  doc_type: StringEnum(["MARKDOWN", "FLAT_TEXT", "JSON_DOC", "AI_CONVERSATION"] as const),
  title: Type.String(),
  raw_utf8_text: Type.String({
    description: "Canonical UTF-8 text serialized into Buffer for [start_byte, end_byte) addressing",
  }),
  source_byte_map_json: Type.Optional(
    Type.String({
      description: "Optional offset map from formatted JSON/HTML view back to raw source bytes",
    }),
  ),
  conversation_lineage: Type.Optional(
    Type.Array(ConversationMessageNodeSchema, {
      description:
        "Preserves exact role, parent_msg_id, tool_call pairing, and rollback state; QA_TURN_PAIR is a derived reading view only",
    }),
  ),
  native_metadata: Type.Optional(
    Type.Record(Type.String(), Type.Union([Type.String(), Type.Number(), Type.Boolean(), Type.Null()])),
  ),
});
export type NormalizedCorpusDoc = Static<typeof NormalizedCorpusDocSchema>;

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
      description: "Raw gold negative/abstention explanations (e.g. LongMemEval-v2 -abs reference notes) for Tier-3 Judge grounding",
    }),
  ),
  scoped_doc_ids: Type.Optional(
    Type.Array(Type.String(), {
      description: "Optional per-query candidate document scope (e.g. MuSiQue unanswerable 20-paragraph pool or LongMemEval haystack)",
    }),
  ),
  question_decomposition: Type.Optional(
    Type.Array(GoldDecompositionStepSchema, {
      description: "Step-by-step multi-hop Golden Chain ground truth (e.g. MuSiQue question_decomposition)",
    }),
  ),
  sub_dataset: Type.Optional(Type.String()),
  gold_doc_count: Type.Optional(Type.Integer({ minimum: 0 })),
  gold_evidence: Type.Array(GoldEvidenceUnitSchema),
});
export type NormalizedEvalQuery = Static<typeof NormalizedEvalQuerySchema>;

// ============================================================================
// 1. Corpus Snapshot, Spatial Tree (M1) & Unforgeable Read Receipt (M4)
// ============================================================================

export const SnapshotIndexProfileIdSchema = StringEnum([
  "statistical_bm25_v1",
  "neural_sparse_opensearch_v1",
] as const);
export type SnapshotIndexProfileId = Static<typeof SnapshotIndexProfileIdSchema>;

export const LexicalProfileIdSchema = StringEnum([
  "statistical_bm25_v1",
  "neural_sparse_opensearch_v1",
  "adaptive_hybrid",
] as const);
export type LexicalProfileId = Static<typeof LexicalProfileIdSchema>;

export const CorpusSnapshotManifestSchema = Type.Object({
  corpus_version: Type.String({ description: "Immutable snapshot version, e.g. 'snap_20261111_a1b2c3'" }),
  created_at: Type.String(),
  sqlite_db_relpath: Type.String(),
  active_lexical_profiles: Type.Record(
    SnapshotIndexProfileIdSchema,
    Type.Object({
      zvec_index_relpath: Type.String(),
      model_or_tokenizer_id: Type.String(),
      vocab_checksum: Type.String(),
      ready: Type.Boolean(),
    }),
  ),
  doc_count: Type.Number(),
  chunk_count: Type.Number(),
});
export type CorpusSnapshotManifest = Static<typeof CorpusSnapshotManifestSchema>;

export const ByteRangeSchema = Type.Tuple([
  Type.Integer({ minimum: 0, description: "Inclusive UTF-8 start byte offset" }),
  Type.Integer({ minimum: 0, description: "Exclusive UTF-8 end byte offset" }),
]);
export type ByteRange = Static<typeof ByteRangeSchema>;

export const DocTreeNodeSchema = Type.Object({
  node_id: Type.String(),
  doc_id: Type.String(),
  doc_version: Type.String(),
  node_type: StringEnum(["DOCUMENT_ROOT", "SECTION", "SUB_SECTION", "QA_TURN_PAIR", "FLAT_BLOCK"] as const),
  title: Type.String(),
  heading_path: Type.String(),
  parent_node_id: Type.Union([Type.String(), Type.Null()]),
  prev_sibling_id: Type.Union([Type.String(), Type.Null()]),
  next_sibling_id: Type.Union([Type.String(), Type.Null()]),
  child_node_ids: Type.Array(Type.String()),
  child_chunk_ids: Type.Array(Type.String()),
  is_derived: Type.Boolean(),
  summary: Type.Optional(Type.String()),
  self_intro_byte_range: ByteRangeSchema,
  full_subtree_byte_range: ByteRangeSchema,
  metadata: Type.Record(Type.String(), Type.Any()),
});
export type DocTreeNode = Static<typeof DocTreeNodeSchema>;

export const SpatialChunkSchema = Type.Object({
  chunk_id: Type.String(),
  doc_id: Type.String(),
  doc_version: Type.String(),
  section_id: Type.String(),
  ord_in_section: Type.Integer({ minimum: 0 }),
  heading_path: Type.String(),
  raw_utf8_text: Type.String({
    description: "Decoded strictly from Buffer.from(raw_bytes).subarray(start_byte, end_byte).toString('utf-8')",
  }),
  indexed_text: Type.String({
    description: "'[DocTitle | HeadingPath]\\n' + optional repeated table header + raw_utf8_text",
  }),
  reconstructed_table_header: Type.Optional(
    Type.String({
      description:
        "Markdown table header + separator row repeated for continuation chunks (RAGFlow deepdoc pattern); never shifts raw byte_range",
    }),
  ),
  byte_range: ByteRangeSchema,
  epistemic_hint: Type.Optional(
    StringEnum(["CONFIRMED_FACT", "PROPOSAL_ONLY", "USER_QUERY", "TOOL_ERROR_OR_ROLLBACK"] as const),
  ),
  spatial_links: Type.Object({
    prev_chunk_id: Type.Union([Type.String(), Type.Null()]),
    next_chunk_id: Type.Union([Type.String(), Type.Null()]),
    section_node_id: Type.String(),
    doc_id: Type.String(),
  }),
});
export type SpatialChunk = Static<typeof SpatialChunkSchema>;

export const ReadReceiptSchema = Type.Object({
  receipt_id: Type.String({ description: "Tool-generated deterministic receipt ID, never LLM-authored" }),
  corpus_version: Type.String(),
  doc_id: Type.String(),
  doc_version: Type.String(),
  section_id: Type.Optional(Type.String()),
  read_scope: StringEnum([
    "CHUNK",
    "ADJACENT_CHUNK",
    "MERGED_NEIGHBOR_WINDOW",
    "SECTION_SELF_INTRO",
    "SECTION_FULL_SUBTREE",
    "BOUNDED_WINDOW",
    "JEV_SECTION_SCORES",
    "DOC_INSPECT_CARD",
  ] as const),
  actual_read_ranges: Type.Array(ByteRangeSchema),
  unread_child_section_ids: Type.Array(Type.String()),
  is_truncated: Type.Boolean(),
  sha256_prefix: Type.String({
    description: "First 12 hex chars of SHA-256 over read bytes for tamper-proof verification",
  }),
});
export type ReadReceipt = Static<typeof ReadReceiptSchema>;

// ============================================================================
// 2. 4-Class Evidence Utility Role & 5-Dimension Entity Wiki Card (M2/M3/M5)
// ============================================================================

export const EvidenceUtilityRoleSchema = StringEnum([
  "DIRECT_ANSWER",      // Directly answers or verifies a required slot
  "BRIDGE_CLUE",        // Provides next-hop entity, code, or pointer (EXEMPT from pruning/compaction!)
  "COUNTER_EVIDENCE",   // Contradicts, retracts, or supersedes an earlier belief (EXEMPT from pruning/compaction!)
  "IRRELEVANT",         // Safe to prune or tombstone outside recent sliding window
] as const);
export type EvidenceUtilityRole = Static<typeof EvidenceUtilityRoleSchema>;

export const EntityWikiCardSchema = Type.Object({
  canonical_entity_id: Type.String(),
  canonical_name: Type.String(),
  entity_type: StringEnum([
    "Project",
    "ArchitecturePlan",
    "Component",
    "PolicyOrClause",
    "PersonOrPersona",
    "IncidentOrEvent",
  ] as const),
  observed_aliases: Type.Array(Type.String(), {
    description: "Strictly co-referent surface forms / abbreviations of THIS SAME entity (never put distinct linked tickets here)",
  }),
  related_entities: Type.Array(
    Type.Object({
      target_name: Type.String(),
      target_type: Type.String(),
      relation: Type.String({ description: "e.g. 'delayed_by_incident', 'replaces_plan', 'owned_by_team'" }),
      source_receipt_id: Type.String(),
    }),
    { description: "Distinct linked entities (e.g. Project Orin -> delayed_by_incident -> INC-42)" },
  ),
  resolution_decision: StringEnum(["LINK", "ADD", "UNRESOLVED"] as const),
  disambiguation_note: Type.String(),
  overview: Type.String(),
  spatial_and_project_scope: Type.Object({
    locations_or_regions: Type.Array(Type.String()),
    affiliated_projects: Type.Array(Type.String()),
    gateway_or_module_links: Type.Array(Type.String()),
  }),
  version_and_timeline_events: Type.Array(
    Type.Object({
      event_timestamp: Type.String(),
      version_or_phase: Type.Optional(Type.String()),
      fact_or_state_change: Type.String(),
      epistemic_and_version_status: StringEnum([
        "CURRENT_ACTIVE",
        "SUPERSEDED",
        "PROPOSAL_ONLY",
        "RETRACTED",
      ] as const),
      superseded_by_event_timestamp: Type.Optional(Type.String()),
      source_receipt_ids: Type.Array(Type.String()),
    }),
  ),
  preferences_and_decision_rationale: Type.Array(
    Type.Object({
      aspect_or_topic: Type.String(),
      previous_stance_or_plan: Type.Optional(Type.String()),
      current_stance_or_plan: Type.String(),
      transition_reason: Type.String(),
      epistemic_status: StringEnum(["CONFIRMED_FACT", "PROPOSAL_ONLY", "SUPERSEDED"] as const),
      source_receipt_ids: Type.Array(Type.String()),
    }),
  ),
});
export type EntityWikiCard = Static<typeof EntityWikiCardSchema>;

// ============================================================================
// 3. 3-Tier Scope & 4-Layer Search Contract (M2 -> M3)
// ============================================================================

export const LocalWindowLogicSchema = Type.Object({
  window_unit: StringEnum(["DOC", "SECTION", "SLIDING_3_CHUNKS"] as const, {
    description:
      "Scope where co-occurrence holds: DOC (whole document/thread), SECTION (single section subtree), or SLIDING_3_CHUNKS (tight local neighborhood).",
  }),
  must_cooccur_groups: Type.Optional(
    Type.Array(Type.Array(Type.String(), { minItems: 1, maxItems: 24 }), {
      maxItems: 6,
      description:
        "LogicalRAG CNF filter: AND across groups, OR within each group. Split query into 2-3 orthogonal facets and expand each group with 5-15 synonyms/abbreviations/jargon/regexes (e.g. [['SaaS','subscription','B2B'],['p95','p99','latency','TTFT','SLA']]).",
    }),
  ),
  min_groups_matched: Type.Optional(
    Type.Integer({
      minimum: 1,
      maximum: 6,
      description:
        "Optional k-of-N group quorum. Defaults to all groups with automatic graceful relaxation when 0 docs match.",
    }),
  ),
  include_linked_wiki_aliases: Type.Optional(
    Type.Boolean({
      default: true,
      description:
        "Include canonical entity/alias text from linked wiki_entity cards when evaluating doc-level co-occurrence (bridges colloquial conversations to canonical entities).",
    }),
  ),
  must_cooccur_all: Type.Optional(
    Type.Array(Type.String(), { description: "Strict deterministic AND of literal substrings within window" }),
  ),
  must_cooccur_any: Type.Optional(
    Type.Array(Type.String(), { description: "Single OR group within window" }),
  ),
  must_exclude: Type.Optional(
    Type.Array(Type.String(), { description: "Deterministic NOT exclusion terms within window" }),
  ),
});
export type LocalWindowLogic = Static<typeof LocalWindowLogicSchema>;

export const SearchConditionSchema = Type.Object({
  condition_id: Type.String(),
  strictness_tier: StringEnum(["STRICT", "MODERATE", "LOOSE_REGEX"] as const),
  lexical_chunk_query: Type.String({
    description:
      "Clean single-chunk relevance query for BM25 or Neural Sparse (do NOT embed raw boolean operators when using neural_sparse)",
  }),
  title_terms: Type.Optional(
    Type.Array(Type.String(), {
      description: "Optional LogicalRAG-style title/heading boost terms (title:...)",
    }),
  ),
  must_not_contain: Type.Optional(
    Type.Array(Type.String(), {
      description: "Optional LogicalRAG-style distractor exclusion terms (NOT ...)",
    }),
  ),
  ripgrep_pattern: Type.Optional(
    Type.String({
      description: "Exact literal, phrase, or regex pattern executed by ripgrep for byte-level anchor localization",
    }),
  ),
  active_hop_window_logic: Type.Optional(LocalWindowLogicSchema),
});
export type SearchCondition = Static<typeof SearchConditionSchema>;

export const SearchChannelPreferenceSchema = StringEnum([
  "auto",
  "bm25",
  "sparse",
  "hybrid",
] as const);
export type SearchChannelPreference = Static<typeof SearchChannelPreferenceSchema>;

export const ConcurrentSearchRequestSchema = Type.Object({
  reason: Type.String({ maxLength: 200 }),
  hard_scope_filter: Type.Optional(
    Type.Object({
      doc_ids: Type.Optional(Type.Array(Type.String())),
      time_range: Type.Optional(
        Type.Tuple([Type.Union([Type.String(), Type.Null()]), Type.Union([Type.String(), Type.Null()])]),
      ),
      must_match_metadata: Type.Optional(
        Type.Record(Type.String(), Type.Union([Type.String(), Type.Number(), Type.Boolean()])),
      ),
      include_missing_metadata: Type.Optional(
        Type.Boolean({
          default: true,
          description: "Tri-state metadata filter: docs lacking metadata fields are retained by default",
        }),
      ),
    }),
  ),
  ranking_boost_terms: Type.Optional(
    Type.Array(Type.String(), {
      description: "Global Q0' context terms used ONLY as soft ranking boost, NEVER as hard exclusion filter on multi-hop docs",
    }),
  ),
  sub_queries: Type.Array(
    Type.Object({
      qi_id: Type.String(),
      target_slot_id: Type.String({
        description: "Binding to an OPEN/REOPENED/PARTIAL slot (or '?q0_root' in V0/V1)",
      }),
      qi_text: Type.String(),
      conditions: Type.Array(SearchConditionSchema, { minItems: 1, maxItems: 10 }),
      top_k_per_condition: Type.Optional(Type.Integer({ minimum: 1, maximum: 20 })),
      channel_preference: Type.Optional(SearchChannelPreferenceSchema),
    }),
    { minItems: 1, maxItems: 6 },
  ),
  multi_qi_merge_policy: Type.Optional(
    StringEnum(["RRF_WITH_PER_QI_QUOTA", "PER_QI_ROUND_ROBIN"] as const),
  ),
  enable_entity_expansion: Type.Optional(Type.Boolean()),
});
export type ConcurrentSearchRequest = Static<typeof ConcurrentSearchRequestSchema>;

// ============================================================================
// 4. Castorini Piika v0.3.0 Pluggable Search Backend & Tool Detail Contracts
//    (Mirrors src/pi-search/searcher/contract/schemas.ts & tool_result_details.ts)
// ============================================================================

export const PiikaTimingMsSchema = Type.Object(
  {
    request: Type.Optional(Type.Number()),
    backendInit: Type.Optional(Type.Number()),
    backendUptime: Type.Optional(Type.Number()),
  },
  { additionalProperties: false },
);
export type PiikaTimingMs = Static<typeof PiikaTimingMsSchema>;

export const PiikaSearchBackendCapabilitiesSchema = Type.Object(
  {
    backendId: Type.String(),
    supportsScore: Type.Boolean(),
    supportsSnippets: Type.Boolean(),
    supportsExactTotalHits: Type.Boolean(),
    maxPageSize: Type.Optional(Type.Number({ minimum: 1 })),
    maxReadLimit: Type.Optional(Type.Number({ minimum: 1 })),
  },
  { additionalProperties: false },
);
export type PiikaSearchBackendCapabilities = Static<typeof PiikaSearchBackendCapabilitiesSchema>;

export const PiikaSearchRequestSchema = Type.Object(
  {
    query: Type.String({ minLength: 1 }),
    offset: Type.Optional(Type.Number({ minimum: 1 })),
    limit: Type.Number({ minimum: 1 }),
  },
  { additionalProperties: false },
);
export type PiikaSearchRequest = Static<typeof PiikaSearchRequestSchema>;

export const PiikaSearchHitSchema = Type.Object(
  {
    docid: Type.String({ minLength: 1 }),
    score: Type.Optional(Type.Number()),
    title: Type.Optional(Type.Union([Type.String(), Type.Null()])),
    snippet: Type.Optional(Type.String()),
    snippetTruncated: Type.Optional(Type.Boolean()),
    metadata: Type.Optional(Type.Record(Type.String(), Type.Unknown())),
  },
  { additionalProperties: false },
);
export type PiikaSearchHit = Static<typeof PiikaSearchHitSchema>;

export const PiikaSearchResponseSchema = Type.Object(
  {
    hits: Type.Array(PiikaSearchHitSchema),
    totalHits: Type.Optional(Type.Number({ minimum: 0 })),
    nextOffset: Type.Optional(Type.Number({ minimum: 1 })),
    hasMore: Type.Boolean(),
    timingMs: Type.Optional(PiikaTimingMsSchema),
  },
  { additionalProperties: false },
);
export type PiikaSearchResponse = Static<typeof PiikaSearchResponseSchema>;

export const PiikaReadDocumentRequestSchema = Type.Object(
  {
    docid: Type.String({ minLength: 1 }),
    offset: Type.Optional(Type.Number({ minimum: 1 })),
    limit: Type.Optional(Type.Number({ minimum: 1 })),
  },
  { additionalProperties: false },
);
export type PiikaReadDocumentRequest = Static<typeof PiikaReadDocumentRequestSchema>;

export const PiikaReadDocumentFoundResponseSchema = Type.Object(
  {
    found: Type.Literal(true),
    docid: Type.String({ minLength: 1 }),
    text: Type.String(),
    title: Type.Optional(Type.Union([Type.String(), Type.Null()])),
    offset: Type.Number({ minimum: 1 }),
    limit: Type.Number({ minimum: 1 }),
    totalUnits: Type.Optional(Type.Number({ minimum: 0 })),
    returnedOffsetStart: Type.Optional(Type.Number({ minimum: 1 })),
    returnedOffsetEnd: Type.Optional(Type.Number({ minimum: 1 })),
    truncated: Type.Boolean(),
    nextOffset: Type.Optional(Type.Number({ minimum: 1 })),
    metadata: Type.Optional(Type.Record(Type.String(), Type.Unknown())),
    timingMs: Type.Optional(PiikaTimingMsSchema),
  },
  { additionalProperties: false },
);

export const PiikaReadDocumentNotFoundResponseSchema = Type.Object(
  {
    found: Type.Literal(false),
    docid: Type.String({ minLength: 1 }),
    timingMs: Type.Optional(PiikaTimingMsSchema),
  },
  { additionalProperties: false },
);

export const PiikaReadDocumentResponseSchema = Type.Union([
  PiikaReadDocumentNotFoundResponseSchema,
  PiikaReadDocumentFoundResponseSchema,
]);
export type PiikaReadDocumentResponse = Static<typeof PiikaReadDocumentResponseSchema>;

export interface PiSearchBackend {
  readonly capabilities: PiikaSearchBackendCapabilities;
  search(request: PiikaSearchRequest, signal?: AbortSignal): Promise<PiikaSearchResponse>;
  readDocument(request: PiikaReadDocumentRequest, signal?: AbortSignal): Promise<PiikaReadDocumentResponse>;
  close?(): Promise<void>;
}

export const PiikaFailureMetadataSchema = Type.Object(
  {
    code: StringEnum([
      "malformed_json",
      "invalid_tool_arguments",
      "invalid_tool_result",
      "tool_execution_failed",
    ] as const),
    toolName: Type.Optional(Type.String()),
    target: Type.Optional(StringEnum(["arguments", "result", "payload"] as const)),
    schemaName: Type.Optional(Type.String()),
    fieldPath: Type.Optional(Type.String()),
  },
  { additionalProperties: false },
);
export type PiikaFailureMetadata = Static<typeof PiikaFailureMetadataSchema>;

export const PiikaToolResultDetailsSchema = Type.Object(
  {
    retrievedDocids: Type.Array(Type.String(), {
      description: "Consumed directly by piika downstream retrieval evaluators (no rendered-text scraping)",
    }),
    previewedDocids: Type.Optional(Type.Array(Type.String())),
    corpus_version: Type.String(),
    receipts: Type.Optional(Type.Array(ReadReceiptSchema)),
    piSearchFailure: Type.Optional(PiikaFailureMetadataSchema),
  },
  { additionalProperties: true },
);
export type PiikaToolResultDetails = Static<typeof PiikaToolResultDetailsSchema>;

// ============================================================================
// 5. Revocable Belief Ledger, Non-Monotonic Progress, Global Budget & Flags (M5/M6)
// ============================================================================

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

export const GlobalBudgetLedgerSchema = Type.Object({
  max_llm_input_tokens: Type.Integer(),
  used_llm_input_tokens: Type.Integer(),
  max_llm_output_tokens: Type.Integer(),
  used_llm_output_tokens: Type.Integer(),
  max_search_calls: Type.Integer(),
  used_search_calls: Type.Integer(),
  max_read_bytes: Type.Integer(),
  used_read_bytes: Type.Integer(),
  max_jev_calls: Type.Integer(),
  used_jev_calls: Type.Integer(),
  max_subagent_spawns: Type.Integer(),
  used_subagent_spawns: Type.Integer(),
  max_wall_clock_ms: Type.Integer(),
  elapsed_wall_clock_ms: Type.Integer(),
});
export type GlobalBudgetLedger = Static<typeof GlobalBudgetLedgerSchema>;

export const HarnessStagePresetSchema = StringEnum([
  "V0_BARE_TOOLS",
  "V1_MVP_SKILL",
  "V2_PLUS_CONTROLLER",
  "V3_PLUS_VERIFIER",
  "V4_SELECTIVE_ENHANCEMENTS",
  "V5_RSI_EVOLUTION",
] as const);
export type HarnessStagePreset = Static<typeof HarnessStagePresetSchema>;

export const HarnessFeatureFlagsSchema = Type.Object({
  stage_preset: HarnessStagePresetSchema,
  lexical_profile: LexicalProfileIdSchema,
  enable_retrieval_skill: Type.Boolean(),
  enable_revocable_controller: Type.Boolean(),
  enable_lightweight_verifier: Type.Boolean(),
  enable_entity_wiki_card: Type.Boolean(),
  enable_breakthrough_subagent: Type.Boolean(),
  enable_jev_compaction: Type.Boolean(),
  enable_entity_expansion: Type.Boolean(),
});
export type HarnessFeatureFlags = Static<typeof HarnessFeatureFlagsSchema>;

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

// ============================================================================
// 6. Stage Preset Factory & Default Budget Factory (V0..V5 Switchboard)
// ============================================================================

export const STAGE_PRESET_FLAGS: Readonly<Record<HarnessStagePreset, HarnessFeatureFlags>> = {
  V0_BARE_TOOLS: {
    stage_preset: "V0_BARE_TOOLS",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: false,
    enable_revocable_controller: false,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: false,
    enable_entity_expansion: false,
  },
  V1_MVP_SKILL: {
    stage_preset: "V1_MVP_SKILL",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: false,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: false,
    enable_entity_expansion: false,
  },
  V2_PLUS_CONTROLLER: {
    stage_preset: "V2_PLUS_CONTROLLER",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: true,
    enable_entity_expansion: false,
  },
  V3_PLUS_VERIFIER: {
    stage_preset: "V3_PLUS_VERIFIER",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: true,
    enable_entity_expansion: false,
  },
  V4_SELECTIVE_ENHANCEMENTS: {
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: true,
    enable_breakthrough_subagent: true,
    enable_jev_compaction: true,
    enable_entity_expansion: true,
  },
  V5_RSI_EVOLUTION: {
    stage_preset: "V5_RSI_EVOLUTION",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: true,
    enable_breakthrough_subagent: true,
    enable_jev_compaction: true,
    enable_entity_expansion: true,
  },
};

export function resolveHarnessFeatureFlags(
  stage: HarnessStagePreset = "V1_MVP_SKILL",
  overrides?: Partial<Omit<HarnessFeatureFlags, "stage_preset">>,
): HarnessFeatureFlags {
  return {
    ...STAGE_PRESET_FLAGS[stage],
    ...overrides,
    stage_preset: stage,
  };
}

export function createDefaultBudgetLedger(
  overrides?: Partial<GlobalBudgetLedger>,
): GlobalBudgetLedger {
  return {
    max_llm_input_tokens: 200_000,
    used_llm_input_tokens: 0,
    max_llm_output_tokens: 24_000,
    used_llm_output_tokens: 0,
    max_search_calls: 12,
    used_search_calls: 0,
    max_read_bytes: 96_000,
    used_read_bytes: 0,
    max_jev_calls: 16,
    used_jev_calls: 0,
    max_subagent_spawns: 2,
    used_subagent_spawns: 0,
    max_wall_clock_ms: 180_000,
    elapsed_wall_clock_ms: 0,
    ...overrides,
  };
}

// ============================================================================
// 7. v1.5.0 Frozen Tool Contracts, Eval Verdicts & M3 Bridge RPC Protocol
// ============================================================================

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

export const M3BridgeRpcMethodSchema = StringEnum([
  "ping",
  "open_snapshot",
  "multi_condition_search",
  "jev_score_sections",
  "encode_neural_sparse",
  "extract_entities",
  "validate_slot_graph",
] as const);
export type M3BridgeRpcMethod = Static<typeof M3BridgeRpcMethodSchema>;

export const M3BridgeRpcRequestSchema = Type.Object(
  {
    rpc_version: Type.Literal(SCHEMA_VERSION),
    request_id: Type.String({ minLength: 1 }),
    method: M3BridgeRpcMethodSchema,
    params: Type.Record(Type.String(), Type.Unknown()),
  },
  { additionalProperties: false },
);
export type M3BridgeRpcRequest = Static<typeof M3BridgeRpcRequestSchema>;

export const M3BridgeRpcResponseSchema = Type.Object(
  {
    rpc_version: Type.Literal(SCHEMA_VERSION),
    request_id: Type.String({ minLength: 1 }),
    ok: Type.Boolean(),
    result: Type.Optional(Type.Unknown()),
    error: Type.Optional(
      Type.Object(
        {
          code: Type.String({ minLength: 1 }),
          message: Type.String(),
        },
        { additionalProperties: false },
      ),
    ),
    timing_ms: Type.Number({ minimum: 0 }),
  },
  { additionalProperties: false },
);
export type M3BridgeRpcResponse = Static<typeof M3BridgeRpcResponseSchema>;
