/**
 * Module 3 + Castorini Piika v0.3.0 Pluggable Search Backend (`LocalSpatialZvecBackend`)
 *
 * Implements BOTH:
 * 1. `PiSearchBackend` (`search` + `readDocument` + `capabilities`) — 1:1 compatible with
 *    `castorini/piika/src/pi-search/searcher/contract/interface.ts` so `piika` can swap
 *    Java Anserini `Bm25Server` for this TypeScript/Zvec/ripgrep backend without touching
 *    benchmark orchestration or evaluation code.
 * 2. `executeMultiConditionSearch(ConcurrentSearchRequest)` — our 4-layer retrieval engine:
 *    - Layer 1: Hard scope & tri-state metadata filter (`include_missing_metadata: true`)
 *    - Layer 2: Real `ripgrep --json` UTF-8 byte-offset anchor locator + `LocalWindow` (`DOC` | `SECTION` | `SLIDING_3_CHUNKS`) deterministic `AND/OR/NOT`
 *    - Layer 3: Clean single-chunk lexical scoring (`statistical_bm25_v1` OR `neural_sparse_opensearch_v1` replacement, zero fusion!) + soft `ranking_boost_terms`
 *    - Layer 4: `RRF_WITH_PER_QI_QUOTA` multi-Qi merger + Dual-Window Preview + `ManagedTempSpillDir` overflow protection
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path, { dirname, join } from "node:path";
import type { ZVecCollection } from "@zvec/zvec";
import {
  DEFAULT_MAX_BYTES,
  DEFAULT_MAX_LINES,
  formatSize,
  truncateHead,
  type TruncationResult,
} from "@earendil-works/pi-coding-agent";
import {
  PiikaToolResultDetailsSchema,
  validateContract,
  type ByteRange,
  type ConcurrentSearchRequest,
  type EmbeddingProfile,
  type EmbeddingProvider,
  type LexicalProfileId,
  type LocalWindowLogic,
  type PiikaReadDocumentRequest,
  type PiikaReadDocumentResponse,
  type PiikaSearchBackendCapabilities,
  type PiikaSearchRequest,
  type PiikaSearchResponse,
  type PiSearchBackend,
} from "../contracts/core-schemas.ts";
import {
  alignUtf8Floor,
  ByteExactSpatialStore,
  mergeByteRanges,
  tokenizeLexicalText,
  type IndexedChunkEntry,
  type StoredCorpusDocument,
} from "../storage/byte-tree-store.ts";
import {
  DENSE_ZVEC_DIRNAME,
  EmbeddingProfileMismatchError,
  hasDenseIndex,
  profilesCompatible,
  queryDenseZvecCollection,
  readDenseProfileSidecar,
} from "../retrieval/dense-zvec-channel.ts";
import { openZvecReadOnly } from "../retrieval/snapshot-handle.ts";

// ============================================================================
// 1. ManagedTempSpillDir (Aligned with castorini/piika/src/pi-search/spill.ts)
// ============================================================================

export class ManagedTempSpillDir {
  readonly rootDir: string;
  private cleaned = false;

  constructor(prefix = "pi-retrieval-spill-", baseDir?: string) {
    const parent = baseDir ?? tmpdir();
    mkdirSync(parent, { recursive: true });
    this.rootDir = mkdtempSync(join(parent, prefix));
  }

  spillJson(category: string, fileName: string, payload: unknown): string {
    const filePath = join(this.rootDir, category, fileName);
    mkdirSync(dirname(filePath), { recursive: true });
    writeFileSync(filePath, JSON.stringify(payload, null, 2), "utf-8");
    return filePath;
  }

  spillText(category: string, fileName: string, content: string): string {
    const filePath = join(this.rootDir, category, fileName);
    mkdirSync(dirname(filePath), { recursive: true });
    writeFileSync(filePath, content, "utf-8");
    return filePath;
  }

  boundToolText(
    text: string,
    spillFileName: string,
    fullPayload: unknown,
    limits?: { maxLines?: number; maxBytes?: number },
  ): { text: string; truncation?: TruncationResult; fullOutputPath?: string } {
    const truncation = truncateHead(text, {
      maxLines: limits?.maxLines ?? DEFAULT_MAX_LINES,
      maxBytes: limits?.maxBytes ?? DEFAULT_MAX_BYTES,
    });
    if (!truncation.truncated) {
      return { text };
    }
    const fullOutputPath = this.spillJson("search", spillFileName, fullPayload);
    const omittedLines = truncation.totalLines - truncation.outputLines;
    const omittedBytes = truncation.totalBytes - truncation.outputBytes;
    const footer = [
      "",
      `[Output truncated: showing ${truncation.outputLines}/${truncation.totalLines} lines (${formatSize(truncation.outputBytes)}/${formatSize(truncation.totalBytes)}); ${omittedLines} lines (${formatSize(omittedBytes)}) omitted. Full JSON spilled to: ${fullOutputPath}]`,
      "Use read_node(doc_id, chunk_id | section_id) to inspect exact UTF-8 byte slices.",
    ].join("\n");
    return {
      text: `${truncation.content}${footer}`,
      truncation,
      fullOutputPath,
    };
  }

  cleanup(): void {
    if (this.cleaned) return;
    this.cleaned = true;
    rmSync(this.rootDir, { recursive: true, force: true });
  }
}

// ============================================================================
// 2. Pluggable Neural Sparse Encoder Interface (Optional Replacement for BM25)
// ============================================================================

export type NeuralSparseQueryEncoder = (queryText: string) => Record<string, number>;

export function extractRetrievedDocidsFromDetails(details: unknown): string[] {
  if (!validateContract(PiikaToolResultDetailsSchema, details)) {
    return [];
  }
  return details.retrievedDocids;
}

// ============================================================================
// 3. Multi-Condition Search Hit & Response Types
// ============================================================================

export interface RankedSpatialChunkHit {
  qi_ids: string[];
  target_slot_ids: string[];
  doc_id: string;
  doc_title: string;
  section_id: string;
  heading_path: string;
  chunk_id: string;
  byte_range: ByteRange;
  matched_condition_id: string;
  strictness_tier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
  lexical_score: number;
  norm_lexical_score?: number;
  jev_score?: number;
  rrf_score: number;
  matched_anchors: string[];
  preview_snippet: string;
  epistemic_hint?: string;
}

export interface MultiConditionSearchResult {
  corpus_version: string;
  lexical_profile: LexicalProfileId;
  lexical_profile_id?: string;
  hits: RankedSpatialChunkHit[];
  retrieved_docids: string[];
  previewed_docids: string[];
  section_outlines_by_doc: Record<string, string[]>;
  timing_ms: number;
  jev_reranked?: boolean;
  threshold_applied?: boolean;
  qualified_candidates?: number;
  total_candidates?: number;
  layer2_hits?: number;
  local_window_hits?: number;
  local_window_explain?: string[];
  sag2_used?: boolean;
  sag2_hops_executed?: number;
  expanded_terms?: string[];
  protected_seed_doc_ids?: string[];
  matched_wiki_cards?: import("./search-daemon-client.ts").M3MatchedWikiCard[];
  jev_band_counts?: import("./search-daemon-client.ts").M3JevBandCounts;
}

export interface M3SearchTraceEvent {
  reason: string;
  sub_query_count: number;
  jev_reranked: boolean;
  total_candidates: number;
  layer2_hits: number;
  local_window_hits?: number;
  local_window_explain?: string[];
  sag2_used?: boolean;
  sag2_hops_executed?: number;
  expanded_terms?: string[];
  protected_seed_doc_ids?: string[];
  lexical_profile_id?: string;
  hit_doc_ids: string[];
  hit_chunk_ids: string[];
  timing_ms: number;
}

export function sanitizeNeuralSparseQuery(queryText: string): string {
  if (!queryText) return "";
  return queryText
    .replace(/\bmetadata\s*[:.]\s*(?:[A-Za-z0-9_.-]+\s*[:=]\s*)?(?:"[^"]*"|'[^']*'|[^\s()]+)/gi, " ")
    .replace(/\bmetadata\s*:/gi, " ")
    .replace(/&&|\|\||[(){}\[\]"]/g, " ")
    .replace(/(?<!\w)'|'(?!\w)/g, " ")
    .replace(/\b(?:AND|OR|NOT)\b/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export type M3ChannelMode =
  | "bm25_plus_rg"
  | "bm25_plus_rg_plus_local_window"
  | "neural_sparse"
  | "hybrid"
  | "adaptive_hybrid";

export interface LocalSpatialZvecBackendOptions {
  lexicalProfile?: LexicalProfileId;
  neuralSparseQueryEncoder?: NeuralSparseQueryEncoder;
  /** Optional static or learned entity-alias dictionary used ONLY when `enable_entity_expansion` is true */
  entityAliasDictionary?: Record<string, string[]>;
  bm25K1?: number;
  bm25B?: number;
  minQuotaPerQi?: number;
  maxTotalHits?: number;
  preferSystemRipgrep?: boolean;
  /** Optional persistent Python M3 daemon RPC client (`W1.2b`). */
  m3Client?: import("./search-daemon-client.ts").M3BridgeClient;
  snapshotDir?: string;
  ownsM3Client?: boolean;
  denseIndex?: { snapshotDir: string; provider: EmbeddingProvider };
  enableJevRerank?: boolean;
  jevTopK?: number;
  applyScoreThreshold?: boolean;
  minJevScore?: number;
  minLexicalRatio?: number;
  minRawLexicalScore?: number;
  enableSag2?: boolean;
  sag2MaxHops?: number;
  cleanSag2Expansion?: boolean;
  originalQuery?: string;
  originalQueryResolver?: () => string | undefined;
  mockJevScores?: Record<string, number>;
  m3ChannelMode?: M3ChannelMode;
  disableLocalWindow?: boolean;
  implicitDocIdScope?: Set<string> | string[];
  shouldAllowJevRerank?: () => boolean;
  onM3SearchTrace?: (trace: M3SearchTraceEvent) => void;
}

// ============================================================================
// 4. LocalSpatialZvecBackend Implementation
// ============================================================================

export class LocalSpatialZvecBackend implements PiSearchBackend {
  readonly store: import("../storage/byte-tree-store.ts").SpatialStore;
  readonly capabilities: PiikaSearchBackendCapabilities;
  readonly lexicalProfile: LexicalProfileId;

  private readonly neuralSparseQueryEncoder?: NeuralSparseQueryEncoder;
  private readonly entityAliasDictionary: Record<string, string[]>;
  private readonly bm25K1: number;
  private readonly bm25B: number;
  private readonly minQuotaPerQi: number;
  private readonly maxTotalHits: number;
  private readonly preferSystemRipgrep: boolean;
  private readonly m3Client?: import("./search-daemon-client.ts").M3BridgeClient;
  private readonly snapshotDir?: string;
  private readonly ownsM3Client: boolean;
  private readonly denseIndex?: { snapshotDir: string; provider: EmbeddingProvider };
  private denseCol: ZVecCollection | null = null;
  private denseProfile: EmbeddingProfile | null = null;
  private readonly enableJevRerank: boolean;
  private readonly jevTopK?: number;
  private readonly applyScoreThreshold: boolean;
  private readonly minJevScore?: number;
  private readonly minLexicalRatio?: number;
  private readonly minRawLexicalScore?: number;
  private readonly enableSag2?: boolean;
  private readonly sag2MaxHops?: number;
  private readonly cleanSag2Expansion?: boolean;
  private readonly originalQuery?: string;
  private readonly originalQueryResolver?: () => string | undefined;
  private readonly mockJevScores?: Record<string, number>;
  private readonly m3ChannelMode?: M3ChannelMode;
  private readonly disableLocalWindow: boolean;
  private readonly implicitDocIdScope?: Set<string>;
  private readonly shouldAllowJevRerank?: () => boolean;
  private readonly onM3SearchTrace?: (trace: M3SearchTraceEvent) => void;
  private m3SnapshotOpened = false;
  private readonly initTimeMs: number;

  constructor(
    store: import("../storage/byte-tree-store.ts").SpatialStore,
    options: LocalSpatialZvecBackendOptions = {},
  ) {
    const t0 = performance.now();
    this.store = store;
    this.lexicalProfile = options.lexicalProfile ?? "statistical_bm25_v1";
    this.neuralSparseQueryEncoder = options.neuralSparseQueryEncoder;
    this.entityAliasDictionary = options.entityAliasDictionary ?? {};
    this.bm25K1 = options.bm25K1 ?? 1.2;
    this.bm25B = options.bm25B ?? 0.75;
    this.minQuotaPerQi = options.minQuotaPerQi ?? 2;
    this.maxTotalHits = options.maxTotalHits ?? 10;
    this.preferSystemRipgrep = options.preferSystemRipgrep ?? true;
    this.m3Client = options.m3Client;
    this.snapshotDir = options.snapshotDir;
    this.ownsM3Client = options.ownsM3Client ?? false;
    this.denseIndex = options.denseIndex;
    this.enableJevRerank = options.enableJevRerank ?? false;
    this.jevTopK = options.jevTopK;
    this.applyScoreThreshold = options.applyScoreThreshold ?? false;
    this.minJevScore = options.minJevScore;
    this.minLexicalRatio = options.minLexicalRatio;
    this.minRawLexicalScore = options.minRawLexicalScore;
    this.enableSag2 = options.enableSag2;
    this.sag2MaxHops = options.sag2MaxHops;
    this.cleanSag2Expansion = options.cleanSag2Expansion;
    this.originalQuery = options.originalQuery;
    this.originalQueryResolver = options.originalQueryResolver;
    this.mockJevScores = options.mockJevScores;
    this.m3ChannelMode = options.m3ChannelMode;
    this.disableLocalWindow = Boolean(options.disableLocalWindow);
    this.implicitDocIdScope = options.implicitDocIdScope
      ? new Set(options.implicitDocIdScope)
      : undefined;
    this.shouldAllowJevRerank = options.shouldAllowJevRerank;
    this.onM3SearchTrace = options.onM3SearchTrace;
    this.initTimeMs = Number((performance.now() - t0).toFixed(2));

    this.capabilities = {
      backendId: `zvec-spatial-${this.lexicalProfile}`,
      supportsScore: true,
      supportsSnippets: true,
      supportsExactTotalHits: true,
      maxPageSize: 50,
      maxReadLimit: 32_768,
    };
  }

  // --------------------------------------------------------------------------
  // Piika v0.3.0 `PiSearchBackend` Contract Methods
  // --------------------------------------------------------------------------

  async search(request: PiikaSearchRequest, signal?: AbortSignal): Promise<PiikaSearchResponse> {
    this.throwIfAborted(signal);
    const t0 = performance.now();
    const multiRes = await this.executeMultiConditionSearch(
      {
        reason: "Piika standard single-query adapter call",
        sub_queries: [
          {
            qi_id: "qi_piika",
            target_slot_id: "?piika_query",
            qi_text: request.query,
            conditions: [
              {
                condition_id: "c_piika",
                strictness_tier: "MODERATE",
                lexical_chunk_query: request.query,
              },
            ],
            top_k_per_condition: Math.min(50, (request.offset ?? 1) + request.limit + 10),
          },
        ],
        enable_entity_expansion: false,
      },
      signal,
    );

    // Aggregate chunk hits to document-level ranked list for Piika standard `search()`
    const docBest = new Map<string, RankedSpatialChunkHit>();
    for (const h of multiRes.hits) {
      if (!docBest.has(h.doc_id)) {
        docBest.set(h.doc_id, h);
      }
    }
    const allDocHits = [...docBest.values()];
    const startIdx = Math.max(0, (request.offset ?? 1) - 1);
    const page = allDocHits.slice(startIdx, startIdx + request.limit);
    const hasMore = startIdx + request.limit < allDocHits.length;

    return {
      hits: page.map((h) => ({
        docid: h.doc_id,
        score: h.lexical_score,
        title: h.doc_title,
        snippet: h.preview_snippet,
        snippetTruncated: true,
        metadata: {
          chunk_id: h.chunk_id,
          section_id: h.section_id,
          byte_range: h.byte_range,
          corpus_version: this.store.corpusVersion,
        },
      })),
      totalHits: allDocHits.length,
      nextOffset: hasMore ? startIdx + request.limit + 1 : undefined,
      hasMore,
      timingMs: {
        request: Number((performance.now() - t0).toFixed(2)),
        backendInit: this.initTimeMs,
      },
    };
  }

  async readDocument(
    request: PiikaReadDocumentRequest,
    signal?: AbortSignal,
  ): Promise<PiikaReadDocumentResponse> {
    this.throwIfAborted(signal);
    const t0 = performance.now();
    const offset = request.offset ?? 1;
    const limit = Math.min(this.capabilities.maxReadLimit ?? 32_768, request.limit ?? 4_096);
    const res = this.store.readByteWindow(request.docid, offset, limit);

    if (!res.found) {
      return {
        found: false,
        docid: request.docid,
        timingMs: { request: Number((performance.now() - t0).toFixed(2)) },
      };
    }

    return {
      found: true,
      docid: request.docid,
      text: res.text ?? "",
      title: res.title ?? null,
      offset,
      limit,
      totalUnits: res.totalBytes,
      returnedOffsetStart: res.returnedStart,
      returnedOffsetEnd: res.returnedEnd,
      truncated: Boolean(res.truncated),
      nextOffset: res.nextOffset,
      metadata: {
        corpus_version: this.store.corpusVersion,
        receipt: res.receipt,
      },
      timingMs: {
        request: Number((performance.now() - t0).toFixed(2)),
      },
    };
  }

  async close(): Promise<void> {
    if (this.denseCol) {
      try {
        this.denseCol.closeSync();
      } catch {
        // ignore close error
      }
      this.denseCol = null;
      this.denseProfile = null;
    }
    if (this.ownsM3Client && this.m3Client) {
      await this.m3Client.close();
    }
  }

  private async queryDenseScoresByChunkId(
    queryText: string,
    topK: number,
    signal?: AbortSignal,
  ): Promise<Map<string, { score: number; rank: number }>> {
    const out = new Map<string, { score: number; rank: number }>();
    if (!this.denseIndex || !queryText.trim()) return out;
    if (!hasDenseIndex(this.denseIndex.snapshotDir)) return out;

    const sidecar = this.denseProfile ?? readDenseProfileSidecar(this.denseIndex.snapshotDir);
    if (!sidecar) return out;
    if (!profilesCompatible(sidecar, this.denseIndex.provider.profile)) {
      throw new EmbeddingProfileMismatchError(
        sidecar,
        this.denseIndex.provider.profile,
        "LocalSpatialZvecBackend.queryDenseScoresByChunkId",
      );
    }
    this.denseProfile = sidecar;

    if (!this.denseCol) {
      this.denseCol = openZvecReadOnly(path.join(this.denseIndex.snapshotDir, DENSE_ZVEC_DIRNAME));
    }

    const [qVec] = await this.denseIndex.provider.encode([queryText.trim()], {
      kind: "query",
      signal,
    });
    if (!qVec) return out;

    const hits = await queryDenseZvecCollection(this.denseCol, qVec, {
      topK,
      metric: sidecar.metric,
    });
    hits.forEach((h, rank) => {
      if (h.chunkId) {
        out.set(h.chunkId, { score: h.score, rank });
      }
    });
    return out;
  }

  private mergeHardScopeFilter(
    hardScope?: ConcurrentSearchRequest["hard_scope_filter"],
  ): ConcurrentSearchRequest["hard_scope_filter"] {
    if (!this.implicitDocIdScope || this.implicitDocIdScope.size === 0) {
      return hardScope;
    }
    const requestedIds = hardScope?.doc_ids;
    const scopedIds =
      requestedIds && requestedIds.length > 0
        ? requestedIds.filter((id) => this.implicitDocIdScope!.has(id))
        : [...this.implicitDocIdScope];
    return {
      ...(hardScope ?? {}),
      doc_ids: scopedIds.length > 0 ? scopedIds : ["__NO_MATCHING_DOC_IN_SCOPE__"],
    };
  }

  private async executeViaM3Daemon(
    request: ConcurrentSearchRequest,
    t0: number,
    signal?: AbortSignal,
    extraOptions?: { isFollowupSearch?: boolean },
  ): Promise<MultiConditionSearchResult> {
    const client = this.m3Client!;
    this.throwIfAborted(signal);
    const effectiveProfile =
      this.m3ChannelMode === "hybrid"
        ? "hybrid"
        : this.m3ChannelMode === "adaptive_hybrid"
          ? "adaptive_hybrid"
          : this.m3ChannelMode === "neural_sparse"
            ? "neural_sparse_opensearch_v1"
            : (request.lexical_profile ?? this.lexicalProfile);
    const lwDisabled = this.disableLocalWindow || this.m3ChannelMode === "bm25_plus_rg";
    const effectiveSubQueries = lwDisabled
      ? request.sub_queries.map((sq) => ({
          ...sq,
          conditions: sq.conditions.map((c) => {
            const { active_hop_window_logic: _omitted, ...rest } = c;
            return rest;
          }),
        }))
      : request.sub_queries;

    if (this.snapshotDir && !this.m3SnapshotOpened) {
      await client.openSnapshot(
        {
          snapshot_dir: this.snapshotDir,
          open_sparse:
            effectiveProfile === "neural_sparse_opensearch_v1" ||
            effectiveProfile === "hybrid" ||
            effectiveProfile === "adaptive_hybrid",
        },
        signal,
      );
      this.m3SnapshotOpened = true;
    }

    const allowJevRerank =
      this.enableJevRerank && (this.shouldAllowJevRerank ? this.shouldAllowJevRerank() : true);
    const effectiveOriginalQuery = this.originalQuery ?? this.originalQueryResolver?.();

    const rpcRes = await client.multiConditionSearch(
      {
        ...request,
        sub_queries: effectiveSubQueries,
        ...(this.snapshotDir ? { snapshot_dir: this.snapshotDir } : {}),
        profile: effectiveProfile,
        top_k: this.maxTotalHits,
        per_qi_quota: this.minQuotaPerQi,
        enable_jev_rerank: allowJevRerank,
        ...(this.jevTopK !== undefined ? { jev_top_k: this.jevTopK } : {}),
        ...(this.applyScoreThreshold ? { apply_score_threshold: true } : {}),
        ...(this.minJevScore !== undefined ? { min_jev_score: this.minJevScore } : {}),
        ...(this.minLexicalRatio !== undefined ? { min_lexical_ratio: this.minLexicalRatio } : {}),
        ...(this.minRawLexicalScore !== undefined
          ? { min_raw_lexical_score: this.minRawLexicalScore }
          : {}),
        ...(this.enableSag2 !== undefined ? { enable_sag2: this.enableSag2 } : {}),
        ...(this.sag2MaxHops !== undefined ? { sag2_max_hops: this.sag2MaxHops } : {}),
        ...(this.cleanSag2Expansion !== undefined
          ? { clean_sag2_expansion: this.cleanSag2Expansion }
          : {}),
        ...(lwDisabled ? { disable_local_window: true } : {}),
        ...(effectiveOriginalQuery !== undefined ? { original_query: effectiveOriginalQuery } : {}),
        ...(extraOptions?.isFollowupSearch ? { is_followup_search: true } : {}),
        ...(this.mockJevScores !== undefined ? { mock_jev_scores: this.mockJevScores } : {}),
      },
      signal,
    );

    const qiToSlot = new Map<string, string>();
    for (const sq of request.sub_queries) {
      qiToSlot.set(sq.qi_id, sq.target_slot_id);
    }
    const fallbackSlotId = request.sub_queries[0]?.target_slot_id ?? "?q0";
    const fallbackConditionId = request.sub_queries[0]?.conditions[0]?.condition_id ?? "cond_0";

    const retrievedDocids: string[] = [];
    const seenDocs = new Set<string>();
    const outlinesByDoc: Record<string, string[]> = {};
    const hits: RankedSpatialChunkHit[] = rpcRes.results.map((h) => {
      if (!seenDocs.has(h.doc_id)) {
        seenDocs.add(h.doc_id);
        retrievedDocids.push(h.doc_id);
        outlinesByDoc[h.doc_id] = this.store.getSectionOutline(h.doc_id);
      }
      const qiIds = Array.isArray(h.matched_qi_ids) ? h.matched_qi_ids : [];
      const targetSlotIds = [
        ...new Set(qiIds.map((q) => qiToSlot.get(q)).filter((v): v is string => Boolean(v))),
      ];
      return {
        qi_ids: qiIds,
        target_slot_ids: targetSlotIds.length > 0 ? targetSlotIds : [fallbackSlotId],
        matched_condition_id: h.matched_condition_id ?? fallbackConditionId,
        chunk_id: h.chunk_id,
        doc_id: h.doc_id,
        doc_title: h.doc_title,
        section_id: h.section_id,
        heading_path: h.heading_path,
        byte_range: h.byte_range,
        strictness_tier: h.strictness_tier,
        lexical_score: h.lexical_score,
        ...(h.norm_lexical_score !== undefined ? { norm_lexical_score: h.norm_lexical_score } : {}),
        ...(h.jev_score !== undefined ? { jev_score: h.jev_score } : {}),
        rrf_score: h.rrf_score,
        matched_anchors: h.matched_anchors,
        preview_snippet: h.preview_snippet,
        ...(h.epistemic_hint !== undefined ? { epistemic_hint: h.epistemic_hint } : {}),
      };
    });

    const extRes = rpcRes as typeof rpcRes & {
      sag2_used?: boolean;
      sag2_hops_executed?: number;
      expanded_terms?: string[];
      protected_seed_doc_ids?: string[];
      local_window_hits?: number;
      local_window_explain?: string[];
      lexical_profile_id?: string;
      threshold_applied?: boolean;
      qualified_candidates?: number;
      matched_wiki_cards?: import("./search-daemon-client.ts").M3MatchedWikiCard[];
      jev_band_counts?: import("./search-daemon-client.ts").M3JevBandCounts;
    };
    const resolvedLexicalProfile: LexicalProfileId =
      effectiveProfile === "neural_sparse_opensearch_v1"
        ? "neural_sparse_opensearch_v1"
        : effectiveProfile === "adaptive_hybrid"
          ? "adaptive_hybrid"
          : this.lexicalProfile;

    const timingMs = Number((performance.now() - t0).toFixed(2));
    this.onM3SearchTrace?.({
      reason: request.reason,
      sub_query_count: request.sub_queries.length,
      jev_reranked: Boolean(rpcRes.jev_reranked),
      total_candidates: rpcRes.total_candidates ?? hits.length,
      layer2_hits: rpcRes.layer2_hits ?? 0,
      ...(extRes.local_window_hits !== undefined
        ? { local_window_hits: extRes.local_window_hits }
        : {}),
      ...(Array.isArray(extRes.local_window_explain) && extRes.local_window_explain.length > 0
        ? { local_window_explain: extRes.local_window_explain }
        : {}),
      ...(extRes.sag2_used !== undefined ? { sag2_used: extRes.sag2_used } : {}),
      ...(extRes.sag2_hops_executed !== undefined
        ? { sag2_hops_executed: extRes.sag2_hops_executed }
        : {}),
      ...(Array.isArray(extRes.expanded_terms) ? { expanded_terms: extRes.expanded_terms } : {}),
      ...(Array.isArray(extRes.protected_seed_doc_ids)
        ? { protected_seed_doc_ids: extRes.protected_seed_doc_ids }
        : {}),
      lexical_profile_id: extRes.lexical_profile_id ?? effectiveProfile,
      hit_doc_ids: hits.map((h) => h.doc_id),
      hit_chunk_ids: hits.map((h) => h.chunk_id),
      timing_ms: timingMs,
    });

    return {
      corpus_version: this.store.corpusVersion,
      lexical_profile: resolvedLexicalProfile,
      lexical_profile_id: extRes.lexical_profile_id ?? effectiveProfile,
      hits,
      retrieved_docids: retrievedDocids,
      previewed_docids: retrievedDocids,
      section_outlines_by_doc: outlinesByDoc,
      timing_ms: timingMs,
      jev_reranked: Boolean(rpcRes.jev_reranked),
      threshold_applied: extRes.threshold_applied ?? this.applyScoreThreshold,
      qualified_candidates: extRes.qualified_candidates ?? hits.length,
      total_candidates: rpcRes.total_candidates ?? hits.length,
      layer2_hits: rpcRes.layer2_hits ?? 0,
      ...(extRes.local_window_hits !== undefined
        ? { local_window_hits: extRes.local_window_hits }
        : {}),
      ...(Array.isArray(extRes.local_window_explain) && extRes.local_window_explain.length > 0
        ? { local_window_explain: extRes.local_window_explain }
        : {}),
      ...(extRes.sag2_used !== undefined ? { sag2_used: extRes.sag2_used } : {}),
      ...(extRes.sag2_hops_executed !== undefined
        ? { sag2_hops_executed: extRes.sag2_hops_executed }
        : {}),
      ...(Array.isArray(extRes.expanded_terms) ? { expanded_terms: extRes.expanded_terms } : {}),
      ...(Array.isArray(extRes.protected_seed_doc_ids)
        ? { protected_seed_doc_ids: extRes.protected_seed_doc_ids }
        : {}),
      ...(Array.isArray(extRes.matched_wiki_cards) && extRes.matched_wiki_cards.length > 0
        ? { matched_wiki_cards: extRes.matched_wiki_cards }
        : {}),
      ...(extRes.jev_band_counts ? { jev_band_counts: extRes.jev_band_counts } : {}),
    };
  }

  // --------------------------------------------------------------------------
  // 4-Layer Multi-Condition Concurrent Retrieval (`bm25_search` Core)
  // --------------------------------------------------------------------------

  async executeMultiConditionSearch(
    request: ConcurrentSearchRequest,
    signal?: AbortSignal,
    extraOptions?: { isFollowupSearch?: boolean },
  ): Promise<MultiConditionSearchResult> {
    this.throwIfAborted(signal);
    const t0 = performance.now();

    const effectiveHardScope = this.mergeHardScopeFilter(request.hard_scope_filter);
    const scopedRequest: ConcurrentSearchRequest = effectiveHardScope
      ? { ...request, hard_scope_filter: effectiveHardScope }
      : request;

    if (this.m3Client) {
      return this.executeViaM3Daemon(scopedRequest, t0, signal, extraOptions);
    }
    if (!(this.store instanceof ByteExactSpatialStore)) {
      throw new Error(
        "LocalSpatialZvecBackend requires m3Client when backed by SqliteSpatialSnapshotStore.",
      );
    }

    // Layer 1: Hard Scope & Tri-State Metadata Filter (`include_missing_metadata: true` by default)
    const eligibleDocIds = this.filterEligibleDocuments(effectiveHardScope);
    const softBoostTokens = request.ranking_boost_terms
      ? tokenizeLexicalText(request.ranking_boost_terms.join(" "))
      : [];

    interface QiCandidate {
      qiId: string;
      targetSlotId: string;
      entry: IndexedChunkEntry;
      docTitle: string;
      conditionId: string;
      strictnessTier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
      score: number;
      matchedAnchors: string[];
      hasL2: boolean;
    }

    const perQiRankedLists = new Map<string, QiCandidate[]>();

    for (const sq of request.sub_queries) {
      this.throwIfAborted(signal);
      const topKPerCond = sq.top_k_per_condition ?? 8;
      const bestByChunkForQi = new Map<string, QiCandidate>();

      for (const cond of sq.conditions) {
        this.throwIfAborted(signal);
        const expandedQuery = request.enable_entity_expansion
          ? this.expandAliases(cond.lexical_chunk_query)
          : cond.lexical_chunk_query;

        // Layer 2a: Execute ripgrep (if pattern provided) to get exact UTF-8 byte spans per doc
        const rgSpansByDoc = cond.ripgrep_pattern
          ? this.locateRipgrepByteSpans(cond.ripgrep_pattern, eligibleDocIds)
          : null;

        // Layer 3b: Optional Dense Semantic Channel (`dense.zvec` + `EmbeddingProvider`)
        const denseByChunkId =
          sq.channel_preference !== "bm25" && sq.channel_preference !== "sparse"
            ? await this.queryDenseScoresByChunkId(
                expandedQuery,
                Math.max(topKPerCond * 2, 24),
                signal,
              )
            : new Map<string, { score: number; rank: number }>();

        const condCandidates: QiCandidate[] = [];

        for (const docId of eligibleDocIds) {
          const storedDoc = this.store.getDocument(docId);
          if (!storedDoc) continue;

          // If `LOOSE_REGEX` has a ripgrep_pattern and zero regex matches in doc, skip early
          if (cond.strictness_tier === "LOOSE_REGEX" && rgSpansByDoc && !rgSpansByDoc.has(docId)) {
            continue;
          }

          for (const entry of storedDoc.chunks) {
            if (cond.must_not_contain && cond.must_not_contain.length > 0) {
              const chunkLower = `${storedDoc.doc.title} ${entry.chunk.raw_utf8_text}`.toLowerCase();
              if (cond.must_not_contain.some((ex) => ex.trim() && chunkLower.includes(ex.trim().toLowerCase()))) {
                continue;
              }
            }
            // Layer 2b: Deterministic LocalWindow co-occurrence check (`DOC` | `SECTION` | `SLIDING_3_CHUNKS`)
            const lwEnabled = !this.disableLocalWindow && this.m3ChannelMode !== "bm25_plus_rg";
            if (
              lwEnabled &&
              cond.active_hop_window_logic &&
              !this.passesLocalWindow(storedDoc, entry, cond.active_hop_window_logic)
            ) {
              continue;
            }

            // Layer 3: Clean single-chunk lexical scoring (BM25 OR Neural Sparse replacement — never fused!)
            const { score: baseLexicalScore, matchedTerms } = this.scoreChunkLexical(
              entry,
              expandedQuery,
            );
            let titleBonus = 0;
            if (cond.title_terms && cond.title_terms.length > 0) {
              const headingLower = `${storedDoc.doc.title} ${entry.chunk.heading_path}`.toLowerCase();
              const tHits = cond.title_terms.filter((t) => t.trim() && headingLower.includes(t.trim().toLowerCase())).length;
              if (tHits > 0) {
                titleBonus = 0.25 * (tHits / cond.title_terms.length);
              }
            }

            // Check ripgrep byte-interval overlap with this chunk
            const docRgSpans = rgSpansByDoc?.get(docId) ?? [];
            const overlappingRgTexts: string[] = [];
            for (const [rgStart, rgEnd, matchedText] of docRgSpans) {
              if (rgStart < entry.chunk.byte_range[1] && rgEnd > entry.chunk.byte_range[0]) {
                overlappingRgTexts.push(matchedText);
              }
            }

            const denseMatch = denseByChunkId.get(entry.chunk.chunk_id);
            if (
              baseLexicalScore <= 0 &&
              overlappingRgTexts.length === 0 &&
              titleBonus <= 0 &&
              !denseMatch
            ) {
              continue;
            }

            // Soft Q0' boost (never excludes zero-overlap multi-hop bridge chunks!)
            let softBoost = 0;
            if (softBoostTokens.length > 0) {
              let hits = 0;
              for (const bt of softBoostTokens) {
                if (entry.termStats.has(bt)) hits += 1;
              }
              softBoost = 0.12 * (hits / softBoostTokens.length);
            }

            const tierBonus =
              cond.strictness_tier === "STRICT"
                ? 0.06
                : cond.strictness_tier === "MODERATE"
                  ? 0.03
                  : 0.01;
            const rgBonus = overlappingRgTexts.length > 0 ? 0.35 : 0;
            const denseBonus = denseMatch
              ? 0.75 * Math.max(0.01, denseMatch.score) + 1.0 / (60.0 + denseMatch.rank + 1.0)
              : 0;
            const totalScore = Number(
              (baseLexicalScore + titleBonus + softBoost + tierBonus + rgBonus + denseBonus).toFixed(4),
            );

            const anchors = [...new Set([...overlappingRgTexts, ...matchedTerms])].slice(0, 6);
            condCandidates.push({
              qiId: sq.qi_id,
              targetSlotId: sq.target_slot_id,
              entry,
              docTitle: storedDoc.doc.title,
              conditionId: cond.condition_id,
              strictnessTier: cond.strictness_tier,
              score: totalScore,
              matchedAnchors: anchors,
              hasL2:
                overlappingRgTexts.length > 0 ||
                Boolean(cond.active_hop_window_logic) ||
                Boolean(denseMatch && denseMatch.score > 0.15),
            });
          }
        }

        condCandidates.sort((a, b) => b.score - a.score);
        for (const cand of condCandidates.slice(0, topKPerCond)) {
          const prev = bestByChunkForQi.get(cand.entry.chunk.chunk_id);
          if (!prev || cand.score > prev.score) {
            bestByChunkForQi.set(cand.entry.chunk.chunk_id, cand);
          }
        }
      }

      const rankedForQi = [...bestByChunkForQi.values()].sort((a, b) => b.score - a.score);
      perQiRankedLists.set(sq.qi_id, rankedForQi);
    }

    // Layer 4: Multi-Qi Fair Merger (`RRF_WITH_PER_QI_QUOTA` or `PER_QI_ROUND_ROBIN`)
    const mergedHits = this.mergeAcrossSubQueries(
      perQiRankedLists,
      request.multi_qi_merge_policy ?? "RRF_WITH_PER_QI_QUOTA",
    );

    const retrievedDocids = [...new Set(mergedHits.map((h) => h.doc_id))];
    const sectionOutlinesByDoc: Record<string, string[]> = {};
    for (const docId of retrievedDocids) {
      sectionOutlinesByDoc[docId] = this.store.getSectionOutline(docId);
    }

    return {
      corpus_version: this.store.corpusVersion,
      lexical_profile: this.lexicalProfile,
      hits: mergedHits,
      retrieved_docids: retrievedDocids,
      previewed_docids: retrievedDocids,
      section_outlines_by_doc: sectionOutlinesByDoc,
      timing_ms: Number((performance.now() - t0).toFixed(2)),
      threshold_applied: this.applyScoreThreshold,
      qualified_candidates: mergedHits.length,
    };
  }

  // --------------------------------------------------------------------------
  // Internal Scoring, Ripgrep, LocalWindow & RRF Helpers
  // --------------------------------------------------------------------------

  private filterEligibleDocuments(
    hardScope?: ConcurrentSearchRequest["hard_scope_filter"],
  ): Set<string> {
    const allowed = new Set<string>();
    const allowedDocIdSet =
      hardScope?.doc_ids && hardScope.doc_ids.length > 0 ? new Set(hardScope.doc_ids) : null;
    const includeMissing = hardScope?.include_missing_metadata ?? true;

    for (const stored of this.store.getAllDocuments()) {
      const doc = stored.doc;
      if (allowedDocIdSet && !allowedDocIdSet.has(doc.doc_id)) {
        continue;
      }

      const meta = doc.native_metadata ?? {};
      if (hardScope?.time_range) {
        const [minT, maxT] = hardScope.time_range;
        const docTime = typeof meta.timestamp === "string" ? meta.timestamp : undefined;
        if (docTime) {
          if (minT && docTime < minT) continue;
          if (maxT && docTime > maxT) continue;
        } else if (!includeMissing) {
          continue;
        }
      }

      if (hardScope?.must_match_metadata) {
        let metaPass = true;
        for (const [k, expectedVal] of Object.entries(hardScope.must_match_metadata)) {
          const actualVal = meta[k];
          if (actualVal === undefined || actualVal === null) {
            if (!includeMissing) {
              metaPass = false;
              break;
            }
          } else if (actualVal !== expectedVal) {
            metaPass = false;
            break;
          }
        }
        if (!metaPass) continue;
      }

      allowed.add(doc.doc_id);
    }
    return allowed;
  }

  private matchesWindowTerm(windowText: string, windowTextLower: string, rawTerm: string): boolean {
    const term = rawTerm.trim();
    if (!term) return false;
    const isPrefixed = term.startsWith("re:");
    const pat = isPrefixed ? term.slice(3).trim() : term;
    if (!pat) return false;
    const hasRegexMeta = isPrefixed || /(\.\*|\.\+|\[[^\]]+\]|\\[dwsb]|\\b|\([^)]*\|[^)]*\)|\S\|\S)/i.test(pat);
    if (hasRegexMeta) {
      try {
        return new RegExp(pat, "i").test(windowText);
      } catch {
        // Fall back to literal substring check on invalid regex syntax
      }
    }
    return windowTextLower.includes(pat.toLowerCase());
  }

  private passesLocalWindow(
    stored: StoredCorpusDocument,
    entry: IndexedChunkEntry,
    logic: LocalWindowLogic,
  ): boolean {
    let windowText: string;
    if (logic.window_unit === "DOC") {
      windowText = stored.doc.raw_utf8_text;
    } else if (logic.window_unit === "SECTION") {
      const secNode = stored.nodes.get(entry.chunk.section_id);
      if (secNode) {
        const [s, e] = secNode.full_subtree_byte_range;
        windowText = stored.rawBuffer.subarray(s, e).toString("utf-8");
      } else {
        windowText = entry.chunk.raw_utf8_text;
      }
    } else {
      // SLIDING_3_CHUNKS
      const prevId = entry.chunk.spatial_links.prev_chunk_id;
      const nextId = entry.chunk.spatial_links.next_chunk_id;
      const ranges: ByteRange[] = [
        ...(prevId && this.store.getChunkEntry(prevId)
          ? [this.store.getChunkEntry(prevId)!.chunk.byte_range]
          : []),
        entry.chunk.byte_range,
        ...(nextId && this.store.getChunkEntry(nextId)
          ? [this.store.getChunkEntry(nextId)!.chunk.byte_range]
          : []),
      ];
      const merged = mergeByteRanges(ranges);
      windowText = merged
        .map(([s, e]) => stored.rawBuffer.subarray(s, e).toString("utf-8"))
        .join("\n");
    }
    const windowTextLower = windowText.toLowerCase();

    if (logic.must_cooccur_all && logic.must_cooccur_all.length > 0) {
      for (const kw of logic.must_cooccur_all) {
        if (!this.matchesWindowTerm(windowText, windowTextLower, kw)) return false;
      }
    }
    if (logic.must_cooccur_any && logic.must_cooccur_any.length > 0) {
      const anyHit = logic.must_cooccur_any.some((kw) =>
        this.matchesWindowTerm(windowText, windowTextLower, kw),
      );
      if (!anyHit) return false;
    }
    if (logic.must_cooccur_groups && logic.must_cooccur_groups.length > 0) {
      const validGroups = logic.must_cooccur_groups.filter((g) => Array.isArray(g) && g.length > 0);
      if (validGroups.length > 0) {
        let matchedGroups = 0;
        for (const group of validGroups) {
          if (group.some((kw) => this.matchesWindowTerm(windowText, windowTextLower, kw))) {
            matchedGroups += 1;
          }
        }
        const required = Math.max(
          1,
          Math.min(validGroups.length, logic.min_groups_matched ?? validGroups.length),
        );
        if (matchedGroups < required) return false;
      }
    }
    if (logic.must_exclude && logic.must_exclude.length > 0) {
      for (const kw of logic.must_exclude) {
        if (this.matchesWindowTerm(windowText, windowTextLower, kw)) return false;
      }
    }
    return true;
  }

  private scoreChunkLexical(
    entry: IndexedChunkEntry,
    queryText: string,
  ): { score: number; matchedTerms: string[] } {
    if (this.lexicalProfile === "neural_sparse_opensearch_v1" && entry.neuralSparseWeights) {
      const cleanQuery = sanitizeNeuralSparseQuery(queryText);
      if (!cleanQuery) return { score: 0, matchedTerms: [] };
      const qWeights = this.neuralSparseQueryEncoder
        ? this.neuralSparseQueryEncoder(cleanQuery)
        : Object.fromEntries(tokenizeLexicalText(cleanQuery).map((t) => [t, 1.0]));
      let dot = 0;
      const matched: string[] = [];
      for (const [term, qw] of Object.entries(qWeights)) {
        const dw = entry.neuralSparseWeights[term];
        if (dw !== undefined && dw > 0 && qw > 0) {
          dot += qw * dw;
          matched.push(term);
        }
      }
      return { score: dot, matchedTerms: matched };
    }

    // Default `statistical_bm25_v1`: Okapi BM25 over pure-body `entry.termStats`
    const uniqueQueryTerms = [...new Set(tokenizeLexicalText(queryText))];
    if (uniqueQueryTerms.length === 0) return { score: 0, matchedTerms: [] };

    const N = Math.max(1, this.store.totalChunks);
    const avgdl = Math.max(1, this.store.avgChunkTokenLength);
    const dl = Math.max(1, entry.bodyTokenLength);

    let bm25 = 0;
    const matchedTerms: string[] = [];

    for (const term of uniqueQueryTerms) {
      const tf = entry.termStats.get(term) ?? 0;
      if (tf <= 0) continue;
      matchedTerms.push(term);
      const df = this.store.docFreq.get(term) ?? 1;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      const denom = tf + this.bm25K1 * (1 - this.bm25B + this.bm25B * (dl / avgdl));
      bm25 += idf * ((tf * (this.bm25K1 + 1)) / denom);
    }

    return { score: bm25, matchedTerms };
  }

  /**
   * Locates exact UTF-8 `[start_byte, end_byte, matched_text]` spans per document.
   * Uses real `rg --json` when `store.materializeDir` is set; seamlessly falls back to
   * UTF-8 byte-accurate Buffer/RegExp scan when running in-memory.
   */
  private locateRipgrepByteSpans(
    pattern: string,
    eligibleDocIds: Set<string>,
  ): Map<string, Array<[number, number, string]>> {
    const result = new Map<string, Array<[number, number, string]>>();

    if (this.preferSystemRipgrep && this.store.materializeDir) {
      try {
        const stdout = execFileSync(
          "rg",
          ["--json", "-i", "--max-count", "32", "--", pattern, this.store.materializeDir],
          { encoding: "utf-8", maxBuffer: 4 * 1024 * 1024, stdio: ["ignore", "pipe", "ignore"] },
        );
        for (const line of stdout.split("\n")) {
          if (!line.trim()) continue;
          const parsed = JSON.parse(line) as {
            type?: string;
            data?: {
              path?: { text?: string };
              absolute_offset?: number;
              submatches?: Array<{ start: number; end: number; match?: { text?: string } }>;
            };
          };
          if (parsed.type !== "match" || !parsed.data?.path?.text) continue;
          const fileName = parsed.data.path.text.split("/").pop() ?? "";
          if (!fileName.endsWith(".utf8.txt")) continue;
          const docId = decodeURIComponent(fileName.slice(0, -".utf8.txt".length));
          if (!eligibleDocIds.has(docId)) continue;
          const lineAbsOffset = parsed.data.absolute_offset ?? 0;
          const list = result.get(docId) ?? [];
          for (const sm of parsed.data.submatches ?? []) {
            list.push([lineAbsOffset + sm.start, lineAbsOffset + sm.end, sm.match?.text ?? ""]);
          }
          result.set(docId, list);
        }
        return result;
      } catch (err) {
        // Exit code 1 from `rg` simply means 0 matches found!
        if (err && typeof err === "object" && "status" in err && (err as { status?: number }).status === 1) {
          return result;
        }
        // Any other error (e.g., `rg` missing or PCRE syntax) falls through to pure-Node UTF-8 regex
      }
    }

    let regex: RegExp;
    try {
      regex = new RegExp(pattern, "giu");
    } catch {
      return result;
    }

    for (const docId of eligibleDocIds) {
      const stored = this.store.getDocument(docId);
      if (!stored) continue;
      const text = stored.doc.raw_utf8_text;
      const spans: Array<[number, number, string]> = [];
      let count = 0;
      for (const m of text.matchAll(regex)) {
        if (m.index === undefined || m[0].length === 0) continue;
        const startByte = Buffer.byteLength(text.slice(0, m.index), "utf-8");
        const matchBytes = Buffer.byteLength(m[0], "utf-8");
        spans.push([startByte, startByte + matchBytes, m[0]]);
        count += 1;
        if (count >= 32) break;
      }
      if (spans.length > 0) {
        result.set(docId, spans);
      }
    }

    return result;
  }

  private mergeAcrossSubQueries(
    perQiRankedLists: Map<
      string,
      Array<{
        qiId: string;
        targetSlotId: string;
        entry: IndexedChunkEntry;
        docTitle: string;
        conditionId: string;
        strictnessTier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
        score: number;
        matchedAnchors: string[];
        hasL2?: boolean;
      }>
    >,
    policy: "RRF_WITH_PER_QI_QUOTA" | "PER_QI_ROUND_ROBIN",
  ): RankedSpatialChunkHit[] {
    interface AggregatedHit {
      entry: IndexedChunkEntry;
      docTitle: string;
      qiIds: Set<string>;
      targetSlotIds: Set<string>;
      bestConditionId: string;
      bestStrictnessTier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
      bestLexicalScore: number;
      rrfScore: number;
      anchors: Set<string>;
      hasL2: boolean;
    }

    const aggByChunk = new Map<string, AggregatedHit>();
    for (const [qiId, list] of perQiRankedLists.entries()) {
      list.forEach((cand, idx) => {
        const rrfContrib = 1 / (60 + idx + 1);
        const cid = cand.entry.chunk.chunk_id;
        const existing = aggByChunk.get(cid);
        if (!existing) {
          aggByChunk.set(cid, {
            entry: cand.entry,
            docTitle: cand.docTitle,
            qiIds: new Set([qiId]),
            targetSlotIds: new Set([cand.targetSlotId]),
            bestConditionId: cand.conditionId,
            bestStrictnessTier: cand.strictnessTier,
            bestLexicalScore: cand.score,
            rrfScore: rrfContrib,
            anchors: new Set(cand.matchedAnchors),
            hasL2: Boolean(cand.hasL2),
          });
        } else {
          existing.qiIds.add(qiId);
          existing.targetSlotIds.add(cand.targetSlotId);
          existing.rrfScore += rrfContrib;
          if (cand.hasL2) existing.hasL2 = true;
          for (const a of cand.matchedAnchors) existing.anchors.add(a);
          if (cand.score > existing.bestLexicalScore) {
            existing.bestLexicalScore = cand.score;
            existing.bestConditionId = cand.conditionId;
            existing.bestStrictnessTier = cand.strictnessTier;
          }
        }
      });
    }

    const selectedChunkIds: string[] = [];
    const selectedSet = new Set<string>();

    // Step 1: Guarantee Per-Qi Quota (or full Round-Robin) so high-IDF Qi_1 NEVER starves Qi_2!
    const maxRounds =
      policy === "PER_QI_ROUND_ROBIN" ? this.maxTotalHits : this.minQuotaPerQi;
    for (let round = 0; round < maxRounds; round += 1) {
      for (const list of perQiRankedLists.values()) {
        if (selectedChunkIds.length >= this.maxTotalHits) break;
        for (const cand of list) {
          const cid = cand.entry.chunk.chunk_id;
          if (!selectedSet.has(cid)) {
            selectedSet.add(cid);
            selectedChunkIds.push(cid);
            break;
          }
        }
      }
    }

    // Step 2: Fill remaining capacity up to `maxTotalHits` by RRF score (tie-breaking on lexical score)
    if (selectedChunkIds.length < this.maxTotalHits) {
      const remaining = [...aggByChunk.entries()]
        .filter(([cid]) => !selectedSet.has(cid))
        .sort(([, a], [, b]) =>
          b.rrfScore !== a.rrfScore ? b.rrfScore - a.rrfScore : b.bestLexicalScore - a.bestLexicalScore,
        );
      for (const [cid] of remaining) {
        if (selectedChunkIds.length >= this.maxTotalHits) break;
        selectedSet.add(cid);
        selectedChunkIds.push(cid);
      }
    }

    const maxLex = Math.max(
      0,
      ...selectedChunkIds.map((cid) => aggByChunk.get(cid)!.bestLexicalScore),
    );
    const minRatio = this.minLexicalRatio ?? 0.35;
    const minRaw = this.minRawLexicalScore ?? (this.store.totalChunks >= 50 ? 1.2 : 0.25);
    const admittedChunkIds = this.applyScoreThreshold
      ? selectedChunkIds.filter((cid) => {
          const agg = aggByChunk.get(cid)!;
          const lexRatio = maxLex > 0 ? agg.bestLexicalScore / maxLex : 0;
          return (agg.bestLexicalScore >= minRaw && lexRatio >= minRatio) || agg.hasL2;
        })
      : selectedChunkIds;

    const finalMaxLex = Math.max(
      maxLex,
      ...admittedChunkIds.map((cid) => aggByChunk.get(cid)!.bestLexicalScore),
    );

    return admittedChunkIds.map((cid) => {
      const agg = aggByChunk.get(cid)!;
      const anchors = [...agg.anchors].slice(0, 6);
      const normLex = finalMaxLex > 0 ? Number((agg.bestLexicalScore / finalMaxLex).toFixed(4)) : 0;
      return {
        qi_ids: [...agg.qiIds],
        target_slot_ids: [...agg.targetSlotIds],
        doc_id: agg.entry.chunk.doc_id,
        doc_title: agg.docTitle,
        section_id: agg.entry.chunk.section_id,
        heading_path: agg.entry.chunk.heading_path,
        chunk_id: agg.entry.chunk.chunk_id,
        byte_range: agg.entry.chunk.byte_range,
        matched_condition_id: agg.bestConditionId,
        strictness_tier: agg.bestStrictnessTier,
        lexical_score: Number(agg.bestLexicalScore.toFixed(4)),
        norm_lexical_score: normLex,
        rrf_score: Number(agg.rrfScore.toFixed(5)),
        matched_anchors: anchors,
        preview_snippet: this.buildByteSafePreviewSnippet(agg.entry, anchors),
        epistemic_hint: agg.entry.chunk.epistemic_hint,
      };
    });
  }

  private buildByteSafePreviewSnippet(entry: IndexedChunkEntry, anchors: string[]): string {
    const rawBuf = Buffer.from(entry.chunk.raw_utf8_text, "utf-8");
    const safeEnd = alignUtf8Floor(rawBuf, Math.min(rawBuf.length, 480), 0);
    let snippet = rawBuf.subarray(0, safeEnd).toString("utf-8").replace(/\s+/g, " ").trim();
    if (safeEnd < rawBuf.length) snippet += " ...";

    for (const anchor of anchors.slice(0, 3)) {
      if (anchor.length < 2) continue;
      const escaped = anchor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      snippet = snippet.replace(new RegExp(`(${escaped})`, "i"), "<<MATCH>>$1<</MATCH>>");
    }
    return snippet;
  }

  private expandAliases(queryText: string): string {
    const lower = queryText.toLowerCase();
    const extras: string[] = [];
    for (const [key, aliases] of Object.entries(this.entityAliasDictionary)) {
      if (lower.includes(key.toLowerCase())) {
        extras.push(...aliases);
      }
    }
    return extras.length > 0 ? `${queryText} ${extras.join(" ")}` : queryText;
  }

  private throwIfAborted(signal?: AbortSignal): void {
    if (signal?.aborted) {
      throw new Error("Search operation aborted via AbortSignal.");
    }
  }
}
