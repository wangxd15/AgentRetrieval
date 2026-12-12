/**
 * Storage, Spatial Tree, Read Receipt & Entity Wiki Card Schemas (`contracts/storage.ts`)
 */

import { Type, StringEnum, type Static } from "./deps.ts";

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
      "Dataset or collection identifier (e.g. corpus/benchmark name)",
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
