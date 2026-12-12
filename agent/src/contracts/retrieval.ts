/**
 * Retrieval, Piika Backend, Bridge RPC & Exact Search Contracts (`contracts/retrieval.ts`)
 */

import { Type, StringEnum, type Static } from "./deps.ts";
import { SCHEMA_VERSION } from "./common.ts";
import { ReadReceiptSchema } from "./storage.ts";

/**
 * Domain-neutral corpus/query scope filter usable across benchmarks, local folders, and collections.
 */
export interface ScopeFilter {
  collections?: readonly string[];
  docIds?: readonly string[];
  dirs?: readonly string[];
  extensions?: readonly string[];
  languages?: readonly string[];
  tags?: readonly string[];
  updatedAfter?: string;
  updatedBefore?: string;
}

export interface ExactSearchRequest {
  pattern: string;
  isRegex?: boolean;
  caseSensitive?: boolean;
  maxResults?: number;
  scope?: ScopeFilter;
}

export interface ExactSearchMatch {
  docId?: string;
  path: string;
  line: number;
  byteStart: number;
  byteEnd: number;
  preview: string;
}

export interface ExactSearchBackend {
  readonly name: "tgrep" | "rg";
  isAvailable(): boolean;
  search(request: ExactSearchRequest, signal?: AbortSignal): Promise<ExactSearchMatch[]>;
}

/**
 * Single dense embedding profile locked per Zvec index (ToolRun C0 invariant:
 * never mix vectors from different models, revisions, dimensions, or metrics).
 */
export interface EmbeddingProfile {
  model: string;
  revision: string;
  dimension: number;
  normalized: boolean;
  metric?: "cosine" | "ip" | "l2";
  indexType?: "flat" | "hnsw" | "hnsw_rabitq";
  queryPrefix?: string;
  documentPrefix?: string;
  engine?: "llama" | "vllm" | "openai_compat";
  matryoshkaDim?: number;
}

export interface EmbeddingMultimodalInput {
  text?: string;
  imagePath?: string;
}

export interface EmbeddingProvider {
  readonly profile: EmbeddingProfile;
  encode(
    texts: readonly string[],
    options: { kind: "query" | "document"; signal?: AbortSignal },
  ): Promise<Float32Array[]>;
  encodeMultimodal?(
    items: readonly EmbeddingMultimodalInput[],
    options?: { signal?: AbortSignal },
  ): Promise<Float32Array[]>;
}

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
        Type.Unsafe<[string | null, string | null]>({
          type: "array",
          items: { anyOf: [{ type: "string" }, { type: "null" }] },
          minItems: 2,
          maxItems: 2,
        }),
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
