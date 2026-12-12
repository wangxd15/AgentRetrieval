/**
 * Storage Domain Interfaces & ReadNode Contracts (`storage/types.ts`)
 */

import type {
  CorpusSnapshotManifest,
  DocTreeNode,
  NormalizedCorpusDoc,
  ReadReceipt,
  SpatialChunk,
} from "../contracts/storage.ts";
import type { ProgressiveDisclosureAction } from "../contracts/harness.ts";

export interface IndexedChunkEntry {
  chunk: SpatialChunk;
  /** Pure-body (+ repeated table header) term frequencies; excludes synthetic heading prefix! */
  termStats: Map<string, number>;
  bodyTokenLength: number;
  /** Optional precomputed sparse weights for `neural_sparse_opensearch_v1` */
  neuralSparseWeights?: Record<string, number>;
}

export interface StoredCorpusDocument {
  doc: NormalizedCorpusDoc;
  docVersion: string;
  rawBuffer: Buffer;
  rootNodeId: string;
  nodes: Map<string, DocTreeNode>;
  orderedNodeIds: string[];
  chunks: IndexedChunkEntry[];
}

export type ReadNodeAction = ProgressiveDisclosureAction;

export interface ReadNodeRequest {
  action: ReadNodeAction;
  doc_id: string;
  chunk_id?: string;
  section_id?: string;
  max_bytes?: number;
  query_context?: string;
  reason?: string;
}

export interface ReadNodeResult {
  found: boolean;
  doc_id: string;
  doc_title: string;
  heading_path: string;
  utf8_text: string;
  reconstructed_table_header?: string;
  bytes_read: number;
  receipt?: ReadReceipt;
  section_outline: string[];
  error_message?: string;
}

export interface DocumentParserRegistryLike {
  resolve(doc: NormalizedCorpusDoc): {
    readonly name: string;
    canParse(doc: NormalizedCorpusDoc): boolean;
    parse(
      rawBuffer: Buffer,
      doc: NormalizedCorpusDoc,
      rootNodeId: string,
    ): {
      sections: Array<{
        nodeId: string;
        nodeType: DocTreeNode["node_type"];
        level: number;
        title: string;
        startByte: number;
        endByte: number;
        parentNodeId: string;
        isDerived: boolean;
        extraMetadata?: Record<string, unknown>;
      }>;
      bodyStartByte?: number;
      frontmatterMeta?: Record<string, unknown>;
      sourceByteMapJson?: string;
      skipRootIntroChunking?: boolean;
      lineageSpans?: Array<{
        msg: NonNullable<NormalizedCorpusDoc["conversation_lineage"]>[number];
        lineStartByte: number;
        matchStartByte: number;
        matchEndByte: number;
        logicalEndByte: number;
        effectiveHint?: SpatialChunk["epistemic_hint"];
      }>;
    };
  };
}

export interface SpatialStoreBuildOptions {
  corpusVersion?: string;
  maxChunkBytes?: number;
  chunkOverlapBytes?: number;
  /** Optional directory where canonical `.utf8.txt` files are materialized for real `ripgrep` scans */
  materializeDir?: string;
  /** Optional custom parser registry for pluggable document ingestion */
  parserRegistry?: DocumentParserRegistryLike;
}

export interface JevSectionScoreInput {
  id: string;
  doc_id: string;
  title: string;
  heading_path: string;
  text: string;
}

export interface JevSectionScoreItem {
  id: string;
  jev_score: number;
  action: "PROMOTE" | "KEEP" | "DEMOTE";
  status?: string;
}

export type JevSectionScorer = (params: {
  query: string;
  corpus_version: string;
  sections: JevSectionScoreInput[];
  evidence?: JevSectionScoreInput[];
  signal?: AbortSignal;
}) => Promise<{ mode?: string; results: JevSectionScoreItem[] }>;

/** Stage W1 JEV section reranking trigger: `nodes >= 4 || doc_bytes >= 6000`. */
export function shouldAutoTriggerJevSections(params: {
  sectionCount: number;
  docBytes: number;
}): boolean {
  return params.sectionCount >= 4 || params.docBytes >= 6_000;
}

export interface RelatedDocumentHint {
  doc_id: string;
  title: string;
  reason: "referenced_in_doc" | "related_topic" | "same_thread_or_channel";
}

export interface KgEventRecord {
  event_id: string;
  corpus_version: string;
  partition_key: string;
  wiki_doc_id: string;
  entity_name: string;
  entity_type: string;
  iso_date: string;
  display_time: string;
  lifecycle_state: string;
  actor: string;
  summary: string;
  rationale: string;
  source_doc_id: string;
  start_line: number;
  end_line: number;
  start_byte: number;
  end_byte: number;
}

export interface KgEventQueryFilter {
  partitionKey?: string;
  entityQuery?: string;
  actor?: string;
  lifecycleState?: string;
  dateFrom?: string;
  dateTo?: string;
  allowedDocIds?: ReadonlySet<string>;
  limit?: number;
}

export interface CanonicalMetadataSummary {
  partition_key?: string;
  source_type?: string;
  container?: string;
  created_date?: string;
  author?: string;
  owner?: string;
  participants?: string[];
  project_scope?: string;
  native_status?: string;
  ref_ids?: string[];
  badge_line: string;
}

export interface KgTimelineSummary {
  event_count: number;
  date_span?: string;
  earliest_doc_id?: string;
  earliest_date?: string;
  latest_doc_id?: string;
  latest_date?: string;
  dead_end_count: number;
  summary_line: string;
}

export interface Stage1DocNavigationInfo {
  summary?: string;
  applicability_scope?: string;
  core_entities?: string[];
  explicit_abstractions?: string[];
  global_concepts?: string[];
  section_highlights?: Array<{ heading: string; role: string }>;
  section_summaries?: Array<{ heading: string; summary: string }>;
  episodic_facts?: Array<{ timestamp?: string; actor?: string; fact: string; state?: string }>;
  temporal_or_status?: string;
  thread_id?: string;
  thread_range?: string;
  next_in_thread_doc_id?: string;
  prev_in_thread_doc_id?: string;
  thread_opener_doc_id?: string;
  doc_kind?: string;
  wiki_card_type?: string;
  linked_doc_ids?: string[];
  related_docs?: Array<{ target_doc_id: string; target_title: string; relation?: string }>;
  canonical_metadata?: CanonicalMetadataSummary;
  kg_timeline_summary?: KgTimelineSummary;
}

export interface SpatialStore {
  readonly corpusVersion: string;
  getManifest(): CorpusSnapshotManifest;
  readNode(req: ReadNodeRequest): ReadNodeResult;
  readNodeAsync(req: ReadNodeRequest, signal?: AbortSignal): Promise<ReadNodeResult>;
  setJevSectionScorer(scorer: JevSectionScorer | undefined): void;
  getRelatedDocumentHints?(
    docId: string,
    scopeAllowlist?: ReadonlySet<string>,
    limit?: number,
    excludeDocIds?: ReadonlySet<string>,
  ): RelatedDocumentHint[];
  hasKgEvents?(): boolean;
  queryKgEvents?(filter?: KgEventQueryFilter): KgEventRecord[];
  getDocumentStage1Info?(docId: string): Stage1DocNavigationInfo | undefined;
  getDocumentTitle?(docId: string): string | undefined;
  getDocumentByteLength?(docId: string): number | undefined;
  readByteRangeReadOnly?(docId: string, startByte: number, endByte: number): string;
  readByteWindow(
    docId: string,
    offsetOneBased?: number,
    limitBytes?: number,
  ): {
    found: boolean;
    title?: string;
    text?: string;
    totalBytes?: number;
    returnedStart?: number;
    returnedEnd?: number;
    truncated?: boolean;
    nextOffset?: number;
    receipt?: ReadReceipt;
  };
  verifyReceipt(receiptId: string, expectedDocId?: string): { valid: boolean; receipt?: ReadReceipt; reason?: string };
  verifyByteCitationPointer(ptr: {
    doc_id: string;
    section_id: string;
    chunk_id: string;
    start_byte: number;
    end_byte: number;
  }): { valid: boolean; matching_receipt_id?: string; reason?: string };
  getIssuedReceipts(): ReadReceipt[];
  getSectionOutline(docId: string): string[];
}

export interface SpatialSliceAccessor {
  doc: Pick<NormalizedCorpusDoc, "doc_id" | "title">;
  docVersion: string;
  rootNodeId: string;
  totalBytes: number;
  orderedNodeIds: readonly string[];
  getNode: (nodeId: string) => DocTreeNode | undefined;
  getChunk: (chunkId: string) => SpatialChunk | undefined;
  getFirstChunk: () => SpatialChunk | undefined;
  readSlice: (startByte: number, endByte: number) => Buffer;
}
