/**
 * In-Memory ByteExactSpatialStore Implementation (`storage/spatial-store.ts`)
 */

import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type {
  CorpusSnapshotManifest,
  NormalizedCorpusDoc,
  ReadReceipt,
} from "../contracts/storage.ts";
import { formatSectionOutline, verifyReceiptRecord } from "./byte-utils.ts";
import {
  buildRelatedTitleCatalog,
  extractMetadataLinkHints,
  extractStage1DocNavigationInfo,
  findRelatedDocumentHintsFromCatalog,
  inferStructuralThreadNeighbors,
  type RelatedTitleCatalog,
} from "./navigation.ts";
import { indexDocumentToSpatialRecords } from "./parsers/registry.ts";
import {
  executeReadByteWindowWithAccessor,
  executeReadNodeWithAccessor,
  executeReadNodeWithAccessorAsync,
  verifyByteCitationWithLookup,
} from "./read-node-executor.ts";
import type {
  IndexedChunkEntry,
  JevSectionScorer,
  ReadNodeRequest,
  ReadNodeResult,
  RelatedDocumentHint,
  SpatialSliceAccessor,
  SpatialStore,
  SpatialStoreBuildOptions,
  Stage1DocNavigationInfo,
  StoredCorpusDocument,
} from "./types.ts";

export class ByteExactSpatialStore implements SpatialStore {
  readonly corpusVersion: string;
  readonly maxChunkBytes: number;
  readonly chunkOverlapBytes: number;
  readonly materializeDir?: string;

  private readonly documents = new Map<string, StoredCorpusDocument>();
  private readonly chunksById = new Map<string, IndexedChunkEntry>();
  private readonly receiptRegistry = new Map<string, ReadReceipt>();
  private jevScorer?: JevSectionScorer;
  private relatedCatalog?: RelatedTitleCatalog | null;

  /** Corpus-wide BM25 statistics over pure-body `termStats` */
  readonly docFreq = new Map<string, number>();
  totalChunks = 0;
  avgChunkTokenLength = 1;

  constructor(docs: readonly NormalizedCorpusDoc[], options: SpatialStoreBuildOptions = {}) {
    this.maxChunkBytes = options.maxChunkBytes ?? 720;
    this.chunkOverlapBytes = options.chunkOverlapBytes ?? 80;
    this.materializeDir = options.materializeDir;

    const hashBuilder = createHash("sha256");
    for (const d of docs) {
      hashBuilder.update(d.doc_id).update("\0").update(d.raw_utf8_text).update("\0");
    }
    const contentDigest = hashBuilder.digest("hex").slice(0, 10);
    this.corpusVersion = options.corpusVersion ?? `snap_${contentDigest}`;

    if (this.materializeDir) {
      mkdirSync(this.materializeDir, { recursive: true });
    }

    let totalTokenLen = 0;
    for (const doc of docs) {
      const stored = indexDocumentToSpatialRecords(doc, {
        maxChunkBytes: this.maxChunkBytes,
        chunkOverlapBytes: this.chunkOverlapBytes,
        parserRegistry: options.parserRegistry,
      });
      this.documents.set(doc.doc_id, stored);
      if (this.materializeDir) {
        const safeFileName = `${encodeURIComponent(doc.doc_id)}.utf8.txt`;
        writeFileSync(join(this.materializeDir, safeFileName), stored.rawBuffer);
      }
      for (const entry of stored.chunks) {
        this.chunksById.set(entry.chunk.chunk_id, entry);
        this.totalChunks += 1;
        totalTokenLen += entry.bodyTokenLength;
        for (const term of entry.termStats.keys()) {
          this.docFreq.set(term, (this.docFreq.get(term) ?? 0) + 1);
        }
      }
    }

    this.avgChunkTokenLength = this.totalChunks > 0 ? Math.max(1, totalTokenLen / this.totalChunks) : 1;
  }

  getManifest(): CorpusSnapshotManifest {
    return {
      corpus_version: this.corpusVersion,
      created_at: new Date().toISOString(),
      sqlite_db_relpath: `snapshots/${this.corpusVersion}/spatial_tree.sqlite`,
      active_lexical_profiles: {
        statistical_bm25_v1: {
          zvec_index_relpath: `snapshots/${this.corpusVersion}/bm25.zvec`,
          model_or_tokenizer_id: "bilingual_ascii_cjk_bigram_v1",
          vocab_checksum: createHash("sha256")
            .update([...this.docFreq.keys()].sort().join(","))
            .digest("hex")
            .slice(0, 12),
          ready: true,
        },
        neural_sparse_opensearch_v1: {
          zvec_index_relpath: `snapshots/${this.corpusVersion}/neural_sparse.zvec`,
          model_or_tokenizer_id: "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1",
          vocab_checksum: "pluggable_provider",
          ready: [...this.chunksById.values()].some((c) => c.neuralSparseWeights !== undefined),
        },
      },
      doc_count: this.documents.size,
      chunk_count: this.totalChunks,
    };
  }

  getDocument(docId: string): StoredCorpusDocument | undefined {
    return this.documents.get(docId);
  }

  getAllDocuments(): IterableIterator<StoredCorpusDocument> {
    return this.documents.values();
  }

  getChunkEntry(chunkId: string): IndexedChunkEntry | undefined {
    return this.chunksById.get(chunkId);
  }

  getAllChunkEntries(): IterableIterator<IndexedChunkEntry> {
    return this.chunksById.values();
  }

  /** Attaches precomputed neural sparse token weights for `neural_sparse_opensearch_v1` ablation. */
  setChunkNeuralSparseWeights(chunkId: string, weights: Record<string, number>): void {
    const entry = this.chunksById.get(chunkId);
    if (entry) {
      entry.neuralSparseWeights = weights;
    }
  }

  /** Verifies that `receiptId` was genuinely issued by this store under the current `corpusVersion`. */
  verifyReceipt(receiptId: string, expectedDocId?: string): { valid: boolean; receipt?: ReadReceipt; reason?: string } {
    return verifyReceiptRecord(this.receiptRegistry.get(receiptId), this.corpusVersion, expectedDocId, receiptId);
  }

  /** Verifies that a cited `[doc_id:section_id:chunk_id@start-end]` pointer is backed by an issued ReadReceipt. */
  verifyByteCitationPointer(ptr: {
    doc_id: string;
    section_id: string;
    chunk_id: string;
    start_byte: number;
    end_byte: number;
  }): { valid: boolean; matching_receipt_id?: string; reason?: string } {
    const stored = this.documents.get(ptr.doc_id);
    return verifyByteCitationWithLookup({
      corpusVersion: this.corpusVersion,
      ptr,
      docTotalBytes: stored?.rawBuffer.length,
      hasNode: (sid) => (stored ? stored.nodes.has(sid) : false),
      getChunk: (cid) => this.chunksById.get(cid)?.chunk,
      listReceiptsForDoc: () => this.receiptRegistry.values(),
    });
  }

  getIssuedReceipts(): ReadReceipt[] {
    return [...this.receiptRegistry.values()];
  }

  /** Builds a compact structural `SectionTreeWindow` outline for a document. */
  getSectionOutline(docId: string): string[] {
    const stored = this.documents.get(docId);
    if (!stored) return [];
    return formatSectionOutline(stored.orderedNodeIds, (nid) => stored.nodes.get(nid));
  }

  getDocumentTitle(docId: string): string | undefined {
    return this.documents.get(docId)?.doc.title;
  }

  getDocumentByteLength(docId: string): number | undefined {
    return this.documents.get(docId)?.rawBuffer.length;
  }

  readByteRangeReadOnly(docId: string, startByte: number, endByte: number): string {
    const stored = this.documents.get(docId);
    if (!stored) return "";
    const total = stored.rawBuffer.length;
    const clampedStart = Math.max(0, Math.min(startByte, total));
    const clampedEnd = Math.max(clampedStart, Math.min(endByte, total));
    if (clampedEnd <= clampedStart) return "";
    return stored.rawBuffer.subarray(clampedStart, clampedEnd).toString("utf-8");
  }

  getDocumentStage1Info(docId: string): Stage1DocNavigationInfo | undefined {
    const stored = this.documents.get(docId);
    if (!stored) return undefined;
    const base = extractStage1DocNavigationInfo({
      docId,
      nativeMetadata: stored.doc.native_metadata,
      docExists: (id) => this.documents.has(id),
    });
    if (base?.next_in_thread_doc_id || base?.prev_in_thread_doc_id) {
      return base;
    }
    const inferred = inferStructuralThreadNeighbors({
      docId,
      title: stored.doc.title,
      listSamePrefixDocs: (prefix) => {
        const prefixDash = `${prefix}-`;
        const matches: Array<{ doc_id: string; title: string }> = [];
        for (const [id, entry] of this.documents.entries()) {
          if (id.startsWith(prefixDash)) {
            matches.push({ doc_id: id, title: entry.doc.title });
          }
        }
        return matches;
      },
      docExists: (id) => this.documents.has(id),
    });
    if (!inferred) return base;
    return { ...(base ?? {}), ...inferred };
  }

  getRelatedDocumentHints(
    docId: string,
    scopeAllowlist?: ReadonlySet<string>,
    limit = 3,
    excludeDocIds?: ReadonlySet<string>,
  ): RelatedDocumentHint[] {
    const stored = this.documents.get(docId);
    if (!stored || limit <= 0) return [];
    const explicitHints = extractMetadataLinkHints({
      docId,
      nativeMetadata: stored.doc.native_metadata,
      scopeAllowlist,
      excludeDocIds,
      limit,
      docExists: (id) => this.documents.has(id),
    });
    if (explicitHints.length >= limit) {
      return explicitHints.slice(0, limit);
    }
    const mergedExclude = new Set<string>(excludeDocIds ?? []);
    for (const h of explicitHints) mergedExclude.add(h.doc_id);
    if (this.relatedCatalog === undefined) {
      this.relatedCatalog = buildRelatedTitleCatalog(
        [...this.documents.values()].map((s) => ({ doc_id: s.doc.doc_id, title: s.doc.title })),
      );
    }
    const catalogHints = findRelatedDocumentHintsFromCatalog({
      catalog: this.relatedCatalog,
      docId,
      title: stored.doc.title,
      bodyText: stored.doc.raw_utf8_text,
      scopeAllowlist,
      excludeDocIds: mergedExclude,
      limit: limit - explicitHints.length,
    });
    return [...explicitHints, ...catalogHints];
  }

  private buildAccessor(docId: string): SpatialSliceAccessor | undefined {
    const stored = this.documents.get(docId);
    if (!stored) return undefined;
    return {
      doc: stored.doc,
      docVersion: stored.docVersion,
      rootNodeId: stored.rootNodeId,
      totalBytes: stored.rawBuffer.length,
      orderedNodeIds: stored.orderedNodeIds,
      getNode: (nid) => stored.nodes.get(nid),
      getChunk: (cid) => this.chunksById.get(cid)?.chunk,
      getFirstChunk: () => stored.chunks[0]?.chunk,
      readSlice: (startByte, endByte) => stored.rawBuffer.subarray(startByte, endByte),
    };
  }

  // --------------------------------------------------------------------------
  // Spatial Progressive Disclosure Reader + Unforgeable ReadReceipt Issuer
  // --------------------------------------------------------------------------

  setJevSectionScorer(scorer: JevSectionScorer | undefined): void {
    this.jevScorer = scorer;
  }

  readNode(req: ReadNodeRequest): ReadNodeResult {
    return executeReadNodeWithAccessor({
      accessor: this.buildAccessor(req.doc_id),
      corpusVersion: this.corpusVersion,
      req,
      persistReceipt: (receipt) => {
        this.receiptRegistry.set(receipt.receipt_id, receipt);
      },
    });
  }

  async readNodeAsync(req: ReadNodeRequest, signal?: AbortSignal): Promise<ReadNodeResult> {
    return executeReadNodeWithAccessorAsync({
      accessor: this.buildAccessor(req.doc_id),
      corpusVersion: this.corpusVersion,
      req,
      persistReceipt: (receipt) => {
        this.receiptRegistry.set(receipt.receipt_id, receipt);
      },
      jevScorer: this.jevScorer,
      signal,
    });
  }

  /** Paginated document reader used directly by `PiSearchBackend.readDocument()`. */
  readByteWindow(docId: string, offsetOneBased = 1, limitBytes = 4_096): ReturnType<SpatialStore["readByteWindow"]> {
    return executeReadByteWindowWithAccessor({
      accessor: this.buildAccessor(docId),
      corpusVersion: this.corpusVersion,
      offsetOneBased,
      limitBytes,
      persistReceipt: (receipt) => {
        this.receiptRegistry.set(receipt.receipt_id, receipt);
      },
    });
  }
}
