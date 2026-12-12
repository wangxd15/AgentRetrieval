/**
 * Standalone L2.5 Retrieval Primitives (`primitives/retrieval-primitives.ts`).
 *
 * Stateless/atomic facade exposing exact grep, multi-condition hybrid search, progressive
 * read, batch read, document card inspection, KG entity ledger queries, receipt verification,
 * and batch-preview formatting directly over `SpatialStore` + `LocalSpatialZvecBackend` +
 * `ExactSearchBackend`.
 *
 * Intentionally carries ZERO imports from `harness/`, `llm/`, `evolution/`, `.pi/`, `eval/`,
 * or `scripts/`, enabling standalone consumption by CLI, MCP, or external agents (GPT / Codex /
 * Claude Code) with no Harness coupling.
 */

import type { ReadReceipt } from "../contracts/storage.ts";
import type {
  ConcurrentSearchRequest,
  ExactSearchBackend,
  ExactSearchMatch,
  ExactSearchRequest,
  ScopeFilter,
} from "../contracts/retrieval.ts";
import { resolveExactSearchBackend } from "../retrieval/exact-backend.ts";
import {
  LocalSpatialZvecBackend,
  type LocalSpatialZvecBackendOptions,
  type MultiConditionSearchResult,
} from "../search/local-spatial-backend.ts";
import type {
  KgEventQueryFilter,
  KgEventRecord,
  ReadNodeRequest,
  ReadNodeResult,
  SpatialStore,
  Stage1DocNavigationInfo,
} from "../storage/types.ts";
import {
  buildDistinctTopDocumentsSummary,
  buildInducedDocumentSectionMap,
} from "./batch-preview.ts";
import { normalizeSearchToolInput, type Bm25SearchToolInput } from "./schemas.ts";

export interface RetrievalPrimitivesOptions {
  store: SpatialStore;
  backend?: LocalSpatialZvecBackend;
  backendOptions?: LocalSpatialZvecBackendOptions;
  exactBackend?: ExactSearchBackend;
  exactPreference?: "auto" | "tgrep" | "rg";
  defaultRoot?: string;
  exactTimeoutMs?: number;
}

export interface SearchPrimitiveOptions {
  defaultSlotId?: string;
  signal?: AbortSignal;
  isFollowupSearch?: boolean;
  scope?: ScopeFilter;
}

export interface InspectDocResult {
  doc_id: string;
  doc_title?: string;
  card_text: string;
  section_outline: string[];
  stage1_info?: Stage1DocNavigationInfo;
  read_result: ReadNodeResult;
}

/**
 * Atomic, Harness-free retrieval facade for `SpatialStore` + `LocalSpatialZvecBackend` + `ExactSearchBackend`.
 */
export class RetrievalPrimitives {
  readonly store: SpatialStore;
  readonly backend: LocalSpatialZvecBackend;
  readonly exactBackend: ExactSearchBackend;

  constructor(options: RetrievalPrimitivesOptions) {
    this.store = options.store;
    this.backend = options.backend ?? new LocalSpatialZvecBackend(options.store, options.backendOptions);
    this.exactBackend =
      options.exactBackend ??
      resolveExactSearchBackend(options.exactPreference ?? "auto", {
        defaultRoot: options.defaultRoot,
        timeoutMs: options.exactTimeoutMs,
      });
  }

  /** Direct filesystem exact/regex search via `tgrep` (if installed) or `ripgrep`. */
  async exactGrep(request: ExactSearchRequest, signal?: AbortSignal): Promise<ExactSearchMatch[]> {
    return this.exactBackend.search(request, signal);
  }

  /** Execute structured multi-condition BM25 / Neural-Sparse / SAG2 search. */
  async search(
    request: ConcurrentSearchRequest | Bm25SearchToolInput,
    options?: SearchPrimitiveOptions,
  ): Promise<MultiConditionSearchResult> {
    const normalized = normalizeSearchToolInput(request, options?.defaultSlotId);
    const scopeDocIds = options?.scope?.docIds;
    const effectiveRequest: ConcurrentSearchRequest =
      scopeDocIds && scopeDocIds.length > 0 && !normalized.hard_scope_filter?.doc_ids
        ? {
            ...normalized,
            hard_scope_filter: {
              ...normalized.hard_scope_filter,
              doc_ids: [...scopeDocIds],
            },
          }
        : normalized;

    return this.backend.executeMultiConditionSearch(effectiveRequest, options?.signal, {
      isFollowupSearch: options?.isFollowupSearch,
    });
  }

  /** Byte-exact progressive disclosure read of a single node / chunk / byte window. */
  async readNode(request: ReadNodeRequest, signal?: AbortSignal): Promise<ReadNodeResult> {
    return this.store.readNodeAsync(request, signal);
  }

  /** Concurrent batch read of multiple nodes/windows, preserving request order. */
  async batchRead(
    requests: ReadonlyArray<ReadNodeRequest>,
    signal?: AbortSignal,
  ): Promise<ReadNodeResult[]> {
    return Promise.all(requests.map((req) => this.store.readNodeAsync(req, signal)));
  }

  /** Zero-fluff inspection of a document's structural card, outlines, and Stage-1 navigation metadata. */
  async inspectDoc(docId: string, signal?: AbortSignal): Promise<InspectDocResult> {
    const readResult = await this.store.readNodeAsync(
      {
        action: "INSPECT_DOC_CARD",
        doc_id: docId,
      },
      signal,
    );
    return {
      doc_id: docId,
      doc_title: readResult.doc_title ?? this.store.getDocumentTitle?.(docId),
      card_text: readResult.utf8_text ?? "",
      section_outline: this.store.getSectionOutline(docId),
      stage1_info: this.store.getDocumentStage1Info?.(docId),
      read_result: readResult,
    };
  }

  /** Structured chronological/entity lookup over indexed KG events (if present). */
  queryEntityLedger(filter?: KgEventQueryFilter): KgEventRecord[] {
    if (!this.store.queryKgEvents) {
      return [];
    }
    return this.store.queryKgEvents(filter);
  }

  /** Verify a tamper-proof ReadReceipt issued by the backing store. */
  verifyReceipt(
    receiptId: string,
    expectedDocId?: string,
  ): { valid: boolean; receipt?: ReadReceipt; reason?: string } {
    return this.store.verifyReceipt(receiptId, expectedDocId);
  }

  /** Verify a byte-range citation pointer against issued primary read receipts. */
  verifyByteCitationPointer(ptr: {
    doc_id: string;
    section_id: string;
    chunk_id: string;
    start_byte: number;
    end_byte: number;
  }): { valid: boolean; matching_receipt_id?: string; reason?: string } {
    return this.store.verifyByteCitationPointer(ptr);
  }

  /** Return all ReadReceipts issued through the backing store so far. */
  getIssuedReceipts(): ReadReceipt[] {
    return this.store.getIssuedReceipts();
  }

  /** Format compact L0/L1 navigation previews from a multi-condition search result. */
  formatBatchPreview(
    result: MultiConditionSearchResult,
    opts?: {
      readDocIds?: ReadonlySet<string>;
      implicitScopeSet?: ReadonlySet<string>;
      maxSummaryDocs?: number;
      maxOutlineDocs?: number;
      maxSectionsPerDoc?: number;
    },
  ): { topDocsSummary: string; sectionMap: string } {
    const topDocsSummary = buildDistinctTopDocumentsSummary(
      result.hits,
      opts?.maxSummaryDocs ?? 8,
      this.store,
    );
    const sectionMap = buildInducedDocumentSectionMap({
      sectionOutlinesByDoc: result.section_outlines_by_doc,
      hits: result.hits,
      store: this.store,
      readDocIds: opts?.readDocIds,
      implicitScopeSet: opts?.implicitScopeSet,
      maxDocs: opts?.maxOutlineDocs ?? 3,
      maxSectionsPerDoc: opts?.maxSectionsPerDoc ?? 8,
    });
    return { topDocsSummary, sectionMap };
  }
}
