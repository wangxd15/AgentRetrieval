/**
 * Module 1 & Module 4: UTF-8 Byte-Exact Spatial Tree Store & Unforgeable ReadReceipt Registry
 *
 * Enforces:
 * 1. Half-open UTF-8 byte intervals `[start_byte, end_byte)` sliced strictly via `Buffer.subarray()`.
 * 2. Exact separation of `self_intro_byte_range` vs. `full_subtree_byte_range` on `DocTreeNode`.
 * 3. RAGFlow `deepdoc`-style Markdown table header + separator row repetition across split chunks
 *    without shifting raw byte offsets.
 * 4. Pure-body `term_stats` (excluding synthetic `[DocTitle | HeadingPath]` prefixes) to avoid IDF pollution.
 * 5. Overlap-deduplicated neighbor chunk merging and tamper-proof SHA-256 `ReadReceipt` issuance.
 */

import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type {
  ByteRange,
  CorpusSnapshotManifest,
  DocTreeNode,
  NormalizedCorpusDoc,
  ProgressiveDisclosureAction,
  ReadReceipt,
  SpatialChunk,
} from "../contracts/core-schemas.ts";

// ============================================================================
// 1. UTF-8 Boundary & Tokenization Helpers
// ============================================================================

/** Returns true if `byte` is a UTF-8 continuation byte (`10xxxxxx`). */
export function isUtf8ContinuationByte(byte: number): boolean {
  return (byte & 0b1100_0000) === 0b1000_0000;
}

/** Clamps `offset` backward to the nearest valid UTF-8 code-point boundary in `[minOffset, buf.length]`. */
export function alignUtf8Floor(buf: Buffer, offset: number, minOffset = 0): number {
  let pos = Math.max(minOffset, Math.min(offset, buf.length));
  while (pos > minOffset && pos < buf.length && isUtf8ContinuationByte(buf[pos]!)) {
    pos -= 1;
  }
  return pos;
}

/** Finds a clean paragraph/line/sentence UTF-8 split point near `targetEnd` within `(start, maxEnd]`. */
function chooseNaturalUtf8Split(buf: Buffer, start: number, targetEnd: number, maxEnd: number): number {
  const safeEnd = alignUtf8Floor(buf, Math.min(targetEnd, maxEnd), start + 1);
  if (safeEnd >= maxEnd) {
    return alignUtf8Floor(buf, maxEnd, start + 1);
  }
  const minBacktrack = start + Math.max(1, Math.floor((safeEnd - start) * 0.55));

  // 1. Prefer paragraph breaks (`\n\n` or `\r\n\r\n`) in the upper 45% of the chunk window
  for (let i = safeEnd; i >= Math.max(minBacktrack, start + 2); i -= 1) {
    if (buf[i - 1] === 0x0a && buf[i - 2] === 0x0a) {
      return alignUtf8Floor(buf, i, start + 1);
    }
    if (
      i >= start + 4 &&
      buf[i - 1] === 0x0a &&
      buf[i - 2] === 0x0d &&
      buf[i - 3] === 0x0a &&
      buf[i - 4] === 0x0d
    ) {
      return alignUtf8Floor(buf, i, start + 1);
    }
  }

  // 2. Next prefer splitting right after a single newline `\n` (0x0a)
  for (let i = safeEnd; i > minBacktrack; i -= 1) {
    if (buf[i - 1] === 0x0a) {
      return alignUtf8Floor(buf, i, start + 1);
    }
  }

  // 3. Next prefer CJK or ASCII sentence punctuation boundaries
  for (let i = safeEnd; i > minBacktrack; i -= 1) {
    if (i >= start + 3) {
      const b0 = buf[i - 3]!;
      const b1 = buf[i - 2]!;
      const b2 = buf[i - 1]!;
      if (
        (b0 === 0xe3 && b1 === 0x80 && b2 === 0x82) || // 。
        (b0 === 0xef && b1 === 0xbc && (b2 === 0x81 || b2 === 0x9f || b2 === 0x9b)) // ！ ？ ；
      ) {
        return alignUtf8Floor(buf, i, start + 1);
      }
    }
    if (i >= start + 2 && (buf[i - 1] === 0x20 || buf[i - 1] === 0x09)) {
      const punct = buf[i - 2]!;
      if (punct === 0x2e || punct === 0x21 || punct === 0x3f || punct === 0x3b) {
        return alignUtf8Floor(buf, i, start + 1);
      }
    }
  }

  return safeEnd;
}

/** Merges overlapping or contiguous `[start, end)` byte intervals into disjoint sorted intervals. */
export function mergeByteRanges(ranges: readonly ByteRange[]): ByteRange[] {
  if (ranges.length === 0) return [];
  const sorted = [...ranges]
    .filter(([s, e]) => e >= s)
    .sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  if (sorted.length === 0) return [];
  const merged: ByteRange[] = [[sorted[0]![0], sorted[0]![1]]];
  for (let i = 1; i < sorted.length; i += 1) {
    const [curS, curE] = sorted[i]!;
    const last = merged[merged.length - 1]!;
    if (curS <= last[1]) {
      last[1] = Math.max(last[1], curE);
    } else {
      merged.push([curS, curE]);
    }
  }
  return merged;
}

const CJK_CHAR_RE = /[\u4e00-\u9fff\u3400-\u4dbf]/;
const ASCII_TOKEN_RE = /[a-z0-9]+(?:[-_][a-z0-9]+)*/gi;

/**
 * Bilingual lexical tokenizer for `statistical_bm25_v1`:
 * - Extracts lowercase ASCII/alphanumeric identifiers (plus sub-parts around `-`/`_`, e.g. `inc-42` -> `inc-42`, `inc`, `42`)
 * - Extracts CJK bigrams (and single CJK chars for 1-char runs) without external native dependencies.
 */
export function tokenizeLexicalText(text: string): string[] {
  const tokens: string[] = [];
  const lower = text.toLowerCase();

  for (const m of lower.matchAll(ASCII_TOKEN_RE)) {
    const full = m[0];
    tokens.push(full);
    if (full.includes("-") || full.includes("_")) {
      for (const part of full.split(/[-_]/)) {
        if (part.length >= 2 || /^\d+$/.test(part)) {
          tokens.push(part);
        }
      }
    }
  }

  // Extract contiguous CJK runs -> overlapping bigrams + unigrams for short words
  let cjkRun = "";
  const flushCjk = () => {
    if (!cjkRun) return;
    if (cjkRun.length === 1) {
      tokens.push(cjkRun);
    } else {
      for (let i = 0; i < cjkRun.length - 1; i += 1) {
        tokens.push(cjkRun.slice(i, i + 2));
      }
    }
    cjkRun = "";
  };

  for (const ch of lower) {
    if (CJK_CHAR_RE.test(ch)) {
      cjkRun += ch;
    } else {
      flushCjk();
    }
  }
  flushCjk();

  return tokens;
}

export function buildTermFrequencyMap(text: string): Map<string, number> {
  const tf = new Map<string, number>();
  for (const tok of tokenizeLexicalText(text)) {
    tf.set(tok, (tf.get(tok) ?? 0) + 1);
  }
  return tf;
}

// ============================================================================
// 2. Markdown Table Detection (RAGFlow `deepdoc` Header Continuation Pattern)
// ============================================================================

function isMarkdownTableRow(line: string): boolean {
  const trimmed = line.trim();
  return trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length >= 3;
}

function isMarkdownTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|[\s:-]+(\|[\s:-]+)+\|$/.test(trimmed);
}

interface LineByteSpan {
  text: string;
  startByte: number;
  endByte: number;
}

function splitBufferIntoLines(buf: Buffer, rangeStart: number, rangeEnd: number): LineByteSpan[] {
  const lines: LineByteSpan[] = [];
  let lineStart = rangeStart;
  for (let i = rangeStart; i < rangeEnd; i += 1) {
    if (buf[i] === 0x0a) {
      const endByte = i + 1;
      lines.push({
        text: buf.subarray(lineStart, endByte).toString("utf-8"),
        startByte: lineStart,
        endByte,
      });
      lineStart = endByte;
    }
  }
  if (lineStart < rangeEnd) {
    lines.push({
      text: buf.subarray(lineStart, rangeEnd).toString("utf-8"),
      startByte: lineStart,
      endByte: rangeEnd,
    });
  }
  return lines;
}

// ============================================================================
// 3. Stored Document Record & ReadNode Types
// ============================================================================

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

export interface SpatialStoreBuildOptions {
  corpusVersion?: string;
  maxChunkBytes?: number;
  chunkOverlapBytes?: number;
  /** Optional directory where canonical `.utf8.txt` files are materialized for real `ripgrep` scans */
  materializeDir?: string;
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

const RELATED_TITLE_STOPWORDS = new Set([
  "the", "and", "for", "with", "from", "into", "about", "that", "this", "your", "you",
  "how", "can", "are", "was", "were", "what", "when", "where", "why", "wix", "site",
  "page", "pages", "using", "session", "help", "guide", "overview", "faq", "faqs",
]);

export interface RelatedTitleCatalogEntry {
  doc_id: string;
  title: string;
  titleLower: string;
  prefix: string;
  tokens: string[];
}

export interface RelatedTitleCatalog {
  entries: Map<string, RelatedTitleCatalogEntry>;
  byRareToken: Map<string, string[]>;
  byPrefix: Map<string, string[]>;
}

function extractRelatedTitleTokens(raw: string): string[] {
  const toks = raw.toLowerCase().match(/[a-z0-9.]{3,}/g) ?? [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const t of toks) {
    const clean = t.replace(/^\.+|\.+$/g, "");
    if (clean.length < 3 || RELATED_TITLE_STOPWORDS.has(clean) || seen.has(clean)) continue;
    seen.add(clean);
    out.push(clean);
  }
  return out;
}

/** Build a lightweight bounded catalog for zero-cost cross-article hints during `read_node`. */
export function buildRelatedTitleCatalog(
  docs: Iterable<{ doc_id: string; title: string }>,
  maxDocs = 25_000,
): RelatedTitleCatalog | null {
  const entries = new Map<string, RelatedTitleCatalogEntry>();
  const tokenDf = new Map<string, string[]>();
  const byPrefix = new Map<string, string[]>();
  let count = 0;
  for (const d of docs) {
    count += 1;
    if (count > maxDocs) {
      return null;
    }
    const title = (d.title ?? "").trim();
    const titleLower = title.toLowerCase();
    const colonIdx = title.indexOf(":");
    const prefix = colonIdx > 0 && colonIdx <= 36 ? titleLower.slice(0, colonIdx).trim() : "";
    const tokens = extractRelatedTitleTokens(title);
    entries.set(d.doc_id, { doc_id: d.doc_id, title, titleLower, prefix, tokens });
    if (prefix) {
      const pList = byPrefix.get(prefix) ?? [];
      if (pList.length < 150) {
        pList.push(d.doc_id);
        byPrefix.set(prefix, pList);
      }
    }
    for (const tok of tokens) {
      const list = tokenDf.get(tok) ?? [];
      list.push(d.doc_id);
      tokenDf.set(tok, list);
    }
  }
  const byRareToken = new Map<string, string[]>();
  for (const [tok, docIds] of tokenDf.entries()) {
    if (docIds.length >= 1 && docIds.length <= 50) {
      byRareToken.set(tok, docIds);
    }
  }
  return { entries, byRareToken, byPrefix };
}

/** Surface unread corpus articles explicitly mentioned in `bodyText` or sharing rare title/prefix tokens. */
export function findRelatedDocumentHintsFromCatalog(params: {
  catalog: RelatedTitleCatalog | null;
  docId: string;
  title: string;
  bodyText: string;
  scopeAllowlist?: ReadonlySet<string>;
  excludeDocIds?: ReadonlySet<string>;
  limit?: number;
}): RelatedDocumentHint[] {
  const { catalog, docId, title, bodyText, scopeAllowlist, excludeDocIds, limit = 3 } = params;
  if (!catalog || limit <= 0) return [];
  const textLower = bodyText.slice(0, 32_768).toLowerCase();
  const headingTokens = new Set(extractRelatedTitleTokens(title));
  const candidates = new Set<string>();

  for (const tok of textLower.match(/[a-z0-9._-]{3,}/g) ?? []) {
    const clean = tok.replace(/^\.+|\.+$/g, "");
    for (const did of catalog.byRareToken.get(clean) ?? []) {
      candidates.add(did);
    }
  }
  const sourceEntry = catalog.entries.get(docId);
  if (sourceEntry?.prefix) {
    for (const did of catalog.byPrefix.get(sourceEntry.prefix) ?? []) {
      candidates.add(did);
    }
  }
  for (const hTok of headingTokens) {
    for (const did of catalog.byRareToken.get(hTok) ?? []) {
      candidates.add(did);
    }
  }

  const scored: Array<{
    doc_id: string;
    title: string;
    reason: RelatedDocumentHint["reason"];
    score: number;
  }> = [];
  for (const candId of candidates) {
    if (candId === docId) continue;
    if (excludeDocIds?.has(candId)) continue;
    if (scopeAllowlist && !scopeAllowlist.has(candId)) continue;
    const cand = catalog.entries.get(candId);
    if (!cand) continue;

    let score = 0;
    let reason: RelatedDocumentHint["reason"] = "related_topic";
    if (cand.titleLower.length >= 14 && cand.tokens.length >= 3 && textLower.includes(cand.titleLower)) {
      score += 10.0;
      reason = "referenced_in_doc";
    }
    if (score >= 3.0) {
      scored.push({ doc_id: cand.doc_id, title: cand.title, reason, score });
    }
  }

  scored.sort((a, b) => b.score - a.score || a.title.localeCompare(b.title));
  return scored.slice(0, limit).map(({ doc_id, title: t, reason }) => ({ doc_id, title: t, reason }));
}

/** Extract explicit `out_links_json` / `stage1_related_docs_json` / `in_links_json` hints from `native_metadata`. */
export function extractMetadataLinkHints(params: {
  docId: string;
  docTitle?: string;
  nativeMetadata: Record<string, unknown> | undefined;
  scopeAllowlist?: ReadonlySet<string>;
  excludeDocIds?: ReadonlySet<string>;
  limit?: number;
  docExists?: (id: string) => boolean;
}): RelatedDocumentHint[] {
  const { docId, docTitle, nativeMetadata, scopeAllowlist, excludeDocIds, limit = 3, docExists } = params;
  if (!nativeMetadata || limit <= 0) return [];
  const docTitleNorm = (docTitle ?? "").trim().toLowerCase();
  const hints: RelatedDocumentHint[] = [];
  const seen = new Set<string>();

  const parseField = (
    raw: unknown,
    reason: RelatedDocumentHint["reason"],
    includeRelation = false,
    predicate?: (relation: string, baseTitle: string) => boolean,
  ) => {
    if (typeof raw !== "string" || !raw.trim()) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      return;
    }
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (hints.length >= limit) break;
      if (!item || typeof item !== "object") continue;
      const obj = item as {
        target_doc_id?: unknown;
        doc_id?: unknown;
        target_title?: unknown;
        title?: unknown;
        relation?: unknown;
      };
      const candId = String(obj.target_doc_id ?? obj.doc_id ?? "").trim();
      const baseTitle = String(obj.target_title ?? obj.title ?? candId).trim() || candId;
      const rawRel = typeof obj.relation === "string" ? obj.relation.trim() : "";
      if (predicate && !predicate(rawRel, baseTitle)) continue;
      const relStr = includeRelation && rawRel ? ` (${rawRel})` : "";
      const candTitle = `${baseTitle}${relStr}`;
      if (!candId || candId === docId || seen.has(candId)) continue;
      if (excludeDocIds?.has(candId)) continue;
      if (scopeAllowlist && !scopeAllowlist.has(candId) && !candId.startsWith("wiki_")) continue;
      if (docExists && !docExists(candId)) continue;
      seen.add(candId);
      hints.push({ doc_id: candId, title: candTitle, reason });
    }
  };

  const isThreadRelation = (rel: string): boolean =>
    rel === "thread_sibling" ||
    rel === "next_in_thread" ||
    rel === "prev_in_thread" ||
    rel === "thread_opener";

  const isGroundedRelation = (rel: string): boolean =>
    isThreadRelation(rel) ||
    rel.startsWith("entity:") ||
    rel.startsWith("entity_wiki:") ||
    rel.startsWith("shared_concept:");

  parseField(
    nativeMetadata.stage1_related_docs_json,
    "same_thread_or_channel",
    true,
    (rel, baseTitle) =>
      isThreadRelation(rel) ||
      (Boolean(docTitleNorm) &&
        isGroundedRelation(rel) &&
        baseTitle.trim().toLowerCase() === docTitleNorm),
  );
  if (hints.length < limit) {
    parseField(nativeMetadata.entity_links_json, "referenced_in_doc", true);
  }
  if (hints.length < limit) {
    parseField(nativeMetadata.out_links_json, "referenced_in_doc", false);
  }
  if (hints.length < limit) {
    parseField(nativeMetadata.in_links_json, "related_topic", false);
  }
  if (hints.length < limit) {
    parseField(
      nativeMetadata.stage1_related_docs_json,
      "related_topic",
      true,
      (rel) => isGroundedRelation(rel),
    );
  }
  return hints;
}

/** Parse Stage-1 structural/semantic navigation metadata stored inside `native_metadata`. */
export function extractStage1DocNavigationInfo(params: {
  docId: string;
  nativeMetadata: Record<string, unknown> | undefined;
  docExists?: (id: string) => boolean;
}): Stage1DocNavigationInfo | undefined {
  const { docId, nativeMetadata, docExists } = params;
  if (!nativeMetadata) return undefined;

  let metaObj: Record<string, unknown> | undefined;
  if (typeof nativeMetadata.stage1_meta_json === "string" && nativeMetadata.stage1_meta_json.trim()) {
    try {
      const parsed = JSON.parse(nativeMetadata.stage1_meta_json) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        metaObj = parsed as Record<string, unknown>;
      }
    } catch {
      metaObj = undefined;
    }
  }

  const relatedDocs: Array<{ target_doc_id: string; target_title: string; relation?: string }> = [];
  if (
    typeof nativeMetadata.stage1_related_docs_json === "string" &&
    nativeMetadata.stage1_related_docs_json.trim()
  ) {
    try {
      const parsedRel = JSON.parse(nativeMetadata.stage1_related_docs_json) as unknown;
      if (Array.isArray(parsedRel)) {
        const seen = new Set<string>();
        for (const item of parsedRel) {
          if (!item || typeof item !== "object") continue;
          const obj = item as Record<string, unknown>;
          const tid = String(obj.target_doc_id ?? "").trim();
          const ttitle = String(obj.target_title ?? tid).trim() || tid;
          const rel = typeof obj.relation === "string" && obj.relation.trim() ? obj.relation.trim() : undefined;
          if (!tid || tid === docId || seen.has(tid)) continue;
          if (docExists && !docExists(tid)) continue;
          seen.add(tid);
          relatedDocs.push({
            target_doc_id: tid,
            target_title: ttitle,
            ...(rel ? { relation: rel } : {}),
          });
        }
      }
    } catch {
      // Ignore malformed stage1_related_docs_json
    }
  }

  const docKind =
    typeof nativeMetadata.doc_kind === "string" && nativeMetadata.doc_kind.trim()
      ? nativeMetadata.doc_kind.trim()
      : undefined;
  const wikiCardType =
    typeof nativeMetadata.wiki_card_type === "string" && nativeMetadata.wiki_card_type.trim()
      ? nativeMetadata.wiki_card_type.trim()
      : undefined;
  const nextThreadId =
    typeof nativeMetadata.next_in_thread_doc_id === "string" && nativeMetadata.next_in_thread_doc_id.trim()
      ? nativeMetadata.next_in_thread_doc_id.trim()
      : undefined;
  const prevThreadId =
    typeof nativeMetadata.prev_in_thread_doc_id === "string" && nativeMetadata.prev_in_thread_doc_id.trim()
      ? nativeMetadata.prev_in_thread_doc_id.trim()
      : undefined;
  const openerThreadId =
    typeof nativeMetadata.thread_opener_doc_id === "string" && nativeMetadata.thread_opener_doc_id.trim()
      ? nativeMetadata.thread_opener_doc_id.trim()
      : undefined;
  let linkedDocIds: string[] | undefined;
  if (typeof nativeMetadata.linked_doc_ids_json === "string" && nativeMetadata.linked_doc_ids_json.trim()) {
    try {
      const parsedLinked = JSON.parse(nativeMetadata.linked_doc_ids_json) as unknown;
      if (Array.isArray(parsedLinked)) {
        linkedDocIds = parsedLinked.map((x) => String(x ?? "").trim()).filter(Boolean);
      }
    } catch {
      linkedDocIds = undefined;
    }
  } else if (Array.isArray(nativeMetadata.linked_doc_ids)) {
    linkedDocIds = nativeMetadata.linked_doc_ids.map((x) => String(x ?? "").trim()).filter(Boolean);
  }
  if (
    (!linkedDocIds || linkedDocIds.length === 0) &&
    typeof nativeMetadata.out_links_json === "string" &&
    nativeMetadata.out_links_json.trim()
  ) {
    try {
      const parsedOutLinks = JSON.parse(nativeMetadata.out_links_json) as unknown;
      if (Array.isArray(parsedOutLinks)) {
        const extracted = parsedOutLinks
          .map((x) =>
            x && typeof x === "object" ? String((x as Record<string, unknown>).target_doc_id ?? "").trim() : "",
          )
          .filter(Boolean);
        if (extracted.length > 0) {
          linkedDocIds = extracted;
        }
      }
    } catch {
      // Ignore malformed out_links_json
    }
  }

  let canonicalMetadata: CanonicalMetadataSummary | undefined;
  const rawCanon = nativeMetadata.canonical_metadata_json;
  let canonObj: Record<string, unknown> | undefined;
  if (typeof rawCanon === "string" && rawCanon.trim()) {
    try {
      const parsedCanon = JSON.parse(rawCanon) as unknown;
      if (parsedCanon && typeof parsedCanon === "object" && !Array.isArray(parsedCanon)) {
        canonObj = parsedCanon as Record<string, unknown>;
      }
    } catch {
      canonObj = undefined;
    }
  } else if (rawCanon && typeof rawCanon === "object" && !Array.isArray(rawCanon)) {
    canonObj = rawCanon as Record<string, unknown>;
  }
  if (canonObj) {
    const strField = (k: string): string | undefined => {
      const v = canonObj?.[k];
      return typeof v === "string" && v.trim() ? v.trim() : undefined;
    };
    const arrField = (k: string): string[] | undefined => {
      const v = canonObj?.[k];
      if (!Array.isArray(v)) return undefined;
      const items = v.map((x) => String(x ?? "").trim()).filter(Boolean);
      return items.length > 0 ? items : undefined;
    };
    const sourceType = strField("source_type");
    const createdDate = strField("created_date");
    const author = strField("author");
    const owner = strField("owner");
    const container = strField("container");
    const projectScope = strField("project_scope");
    const nativeStatus = strField("native_status");
    const partitionKey = strField("partition_key");
    const participants = arrField("participants");
    const refIds = arrField("ref_ids");

    const badgeParts: string[] = [];
    if (sourceType && sourceType !== "agent_session") badgeParts.push(`type=${sourceType}`);
    if (nativeStatus && nativeStatus !== "unknown") badgeParts.push(`status=${nativeStatus}`);
    if (createdDate) badgeParts.push(`date=${createdDate}`);
    if (participants?.length) badgeParts.push(`actors=${participants.slice(0, 3).join(",")}`);
    else if (author) badgeParts.push(`author=${author}`);
    if (container && !(sourceType === "agent_session" && docId.includes(container))) {
      badgeParts.push(`container=${container}`);
    }
    if (refIds?.length) badgeParts.push(`refs=${refIds.slice(0, 2).join(",")}`);
    const badgeLine = truncateUtf8Safe(badgeParts.join(" | "), 120);
    if (badgeLine) {
      canonicalMetadata = {
        ...(partitionKey ? { partition_key: partitionKey } : {}),
        ...(sourceType ? { source_type: sourceType } : {}),
        ...(container ? { container } : {}),
        ...(createdDate ? { created_date: createdDate } : {}),
        ...(author ? { author } : {}),
        ...(owner ? { owner } : {}),
        ...(participants ? { participants } : {}),
        ...(projectScope ? { project_scope: projectScope } : {}),
        ...(nativeStatus ? { native_status: nativeStatus } : {}),
        ...(refIds ? { ref_ids: refIds } : {}),
        badge_line: badgeLine,
      };
    }
  }
  const rawSourceType =
    typeof nativeMetadata.source_type === "string" && nativeMetadata.source_type.trim()
      ? nativeMetadata.source_type.trim()
      : undefined;
  if (!canonicalMetadata && rawSourceType && rawSourceType !== "agent_session") {
    canonicalMetadata = {
      source_type: rawSourceType,
      badge_line: `source=${rawSourceType}`,
    };
  }

  let kgTimelineSummary: KgTimelineSummary | undefined;
  const rawKg = nativeMetadata.kg_events_json;
  let kgArr: unknown[] | undefined;
  if (typeof rawKg === "string" && rawKg.trim()) {
    try {
      const parsedKg = JSON.parse(rawKg) as unknown;
      if (Array.isArray(parsedKg)) kgArr = parsedKg;
    } catch {
      kgArr = undefined;
    }
  } else if (Array.isArray(rawKg)) {
    kgArr = rawKg;
  }
  if (kgArr && kgArr.length > 0) {
    const dated: Array<{ iso: string; docId: string; state: string }> = [];
    let deadEndCount = 0;
    for (const item of kgArr) {
      if (!item || typeof item !== "object") continue;
      const ev = item as Record<string, unknown>;
      const iso = String(ev.iso_date ?? "").trim();
      const sdoc = String(ev.source_doc_id ?? "").trim();
      const st = String(ev.lifecycle_state ?? "").trim().toUpperCase();
      if (st === "ATTEMPT_FAILED" || st === "REPEATED_FAILURE" || st === "SUPERSEDED" || st === "FAILED") {
        deadEndCount += 1;
      }
      if (iso && iso !== "0000-00-00") {
        dated.push({ iso, docId: sdoc, state: st });
      }
    }
    dated.sort((a, b) => a.iso.localeCompare(b.iso));
    const earliest = dated[0];
    const latest = dated[dated.length - 1];
    const dateSpan =
      earliest && latest
        ? earliest.iso === latest.iso
          ? earliest.iso
          : `${earliest.iso}..${latest.iso}`
        : undefined;
    const summaryParts: string[] = [
      `${kgArr.length} events${dateSpan ? ` (${dateSpan})` : ""}`,
    ];
    if (earliest?.docId) {
      summaryParts.push(`earliest=${earliest.iso} [${earliest.docId}]`);
    }
    if (latest?.docId && (latest.docId !== earliest?.docId || latest.iso !== earliest?.iso)) {
      summaryParts.push(`latest=${latest.iso} [${latest.docId}]`);
    }
    if (deadEndCount > 0) {
      summaryParts.push(`dead_ends=${deadEndCount}`);
    }
    kgTimelineSummary = {
      event_count: kgArr.length,
      ...(dateSpan ? { date_span: dateSpan } : {}),
      ...(earliest?.docId ? { earliest_doc_id: earliest.docId } : {}),
      ...(earliest?.iso ? { earliest_date: earliest.iso } : {}),
      ...(latest?.docId ? { latest_doc_id: latest.docId } : {}),
      ...(latest?.iso ? { latest_date: latest.iso } : {}),
      dead_end_count: deadEndCount,
      summary_line: truncateUtf8Safe(summaryParts.join(" | "), 180),
    };
  }

  if (
    !metaObj &&
    relatedDocs.length === 0 &&
    !docKind &&
    !nextThreadId &&
    !prevThreadId &&
    !openerThreadId &&
    !linkedDocIds?.length &&
    !canonicalMetadata &&
    !kgTimelineSummary
  ) {
    return undefined;
  }

  const toStrArray = (raw: unknown): string[] | undefined =>
    Array.isArray(raw)
      ? raw.map((x) => String(x ?? "").trim()).filter(Boolean)
      : undefined;

  const sectionHighlights: Array<{ heading: string; role: string }> = [];
  if (Array.isArray(metaObj?.section_highlights)) {
    for (const h of metaObj.section_highlights) {
      if (!h || typeof h !== "object") continue;
      const obj = h as Record<string, unknown>;
      const heading = String(obj.heading ?? "").trim();
      const role = String(obj.role ?? "").trim();
      if (heading && role) {
        sectionHighlights.push({ heading, role });
      }
    }
  }

  const sectionSummaries: Array<{ heading: string; summary: string }> = [];
  if (Array.isArray(metaObj?.section_summaries)) {
    for (const s of metaObj.section_summaries) {
      if (!s || typeof s !== "object") continue;
      const obj = s as Record<string, unknown>;
      const heading = String(obj.heading ?? "").trim();
      const sum = String(obj.summary ?? "").trim();
      if (heading && sum) {
        sectionSummaries.push({ heading, summary: sum });
      }
    }
  }

  const episodicFacts: Array<{ timestamp?: string; actor?: string; fact: string; state?: string }> = [];
  if (Array.isArray(metaObj?.episodic_facts)) {
    for (const ef of metaObj.episodic_facts) {
      if (!ef || typeof ef !== "object") continue;
      const obj = ef as Record<string, unknown>;
      const fact = String(obj.fact ?? "").trim();
      if (!fact) continue;
      const ts = typeof obj.timestamp === "string" && obj.timestamp.trim() ? obj.timestamp.trim() : undefined;
      const actor = typeof obj.actor === "string" && obj.actor.trim() ? obj.actor.trim() : undefined;
      const st = typeof obj.state === "string" && obj.state.trim() ? obj.state.trim() : undefined;
      episodicFacts.push({
        ...(ts ? { timestamp: ts } : {}),
        ...(actor ? { actor } : {}),
        fact,
        ...(st ? { state: st } : {}),
      });
    }
  }

  const summary =
    typeof metaObj?.summary === "string" && metaObj.summary.trim() ? metaObj.summary.trim() : undefined;
  const applicabilityScope =
    typeof metaObj?.applicability_scope === "string" && metaObj.applicability_scope.trim()
      ? metaObj.applicability_scope.trim()
      : undefined;
  const temporalOrStatus =
    typeof metaObj?.temporal_or_status === "string" && metaObj.temporal_or_status.trim()
      ? metaObj.temporal_or_status.trim()
      : undefined;
  const threadId =
    typeof metaObj?.thread_id === "string" && metaObj.thread_id.trim()
      ? metaObj.thread_id.trim()
      : typeof nativeMetadata.thread_id === "string" && nativeMetadata.thread_id.trim()
        ? nativeMetadata.thread_id.trim()
        : undefined;
  const threadRange =
    typeof metaObj?.thread_range === "string" && metaObj.thread_range.trim()
      ? metaObj.thread_range.trim()
      : undefined;

  return {
    ...(summary ? { summary } : {}),
    ...(applicabilityScope ? { applicability_scope: applicabilityScope } : {}),
    ...(toStrArray(metaObj?.core_entities)?.length ? { core_entities: toStrArray(metaObj?.core_entities) } : {}),
    ...(toStrArray(metaObj?.explicit_abstractions)?.length
      ? { explicit_abstractions: toStrArray(metaObj?.explicit_abstractions) }
      : {}),
    ...(toStrArray(metaObj?.global_concepts)?.length
      ? { global_concepts: toStrArray(metaObj?.global_concepts) }
      : {}),
    ...(sectionHighlights.length > 0 ? { section_highlights: sectionHighlights } : {}),
    ...(sectionSummaries.length > 0 ? { section_summaries: sectionSummaries } : {}),
    ...(episodicFacts.length > 0 ? { episodic_facts: episodicFacts } : {}),
    ...(temporalOrStatus ? { temporal_or_status: temporalOrStatus } : {}),
    ...(threadId ? { thread_id: threadId } : {}),
    ...(threadRange ? { thread_range: threadRange } : {}),
    ...(nextThreadId ? { next_in_thread_doc_id: nextThreadId } : {}),
    ...(prevThreadId ? { prev_in_thread_doc_id: prevThreadId } : {}),
    ...(openerThreadId ? { thread_opener_doc_id: openerThreadId } : {}),
    ...(docKind ? { doc_kind: docKind } : {}),
    ...(wikiCardType ? { wiki_card_type: wikiCardType } : {}),
    ...(linkedDocIds?.length ? { linked_doc_ids: linkedDocIds } : {}),
    ...(relatedDocs.length > 0 ? { related_docs: relatedDocs } : {}),
    ...(canonicalMetadata ? { canonical_metadata: canonicalMetadata } : {}),
    ...(kgTimelineSummary ? { kg_timeline_summary: kgTimelineSummary } : {}),
  };
}

const HERB_SLACK_ID_RE = /^([^/]+\/\d{8})-(\d+)-[a-f0-9]+$/i;
const SESSION_ID_RE = /^(.+__session_)(\d+)$/;

/** Infer structural Slack thread / session sequential neighbors directly from doc_id & channel title. */
export function inferStructuralThreadNeighbors(params: {
  docId: string;
  title: string;
  listSamePrefixDocs: (prefix: string) => Array<{ doc_id: string; title: string }>;
  docExists: (id: string) => boolean;
}): {
  prev_in_thread_doc_id?: string;
  next_in_thread_doc_id?: string;
  thread_opener_doc_id?: string;
} | undefined {
  const { docId, title, listSamePrefixDocs, docExists } = params;

  const herbMatch = docId.match(HERB_SLACK_ID_RE);
  if (herbMatch) {
    const prefix = herbMatch[1]!;
    const myIdx = Number.parseInt(herbMatch[2]!, 10);
    const peers: Array<{ doc_id: string; idx: number }> = [];
    for (const row of listSamePrefixDocs(prefix)) {
      if (row.title !== title) continue;
      const pm = row.doc_id.match(HERB_SLACK_ID_RE);
      if (pm && pm[1] === prefix) {
        peers.push({ doc_id: row.doc_id, idx: Number.parseInt(pm[2]!, 10) });
      }
    }
    if (peers.length <= 1) return undefined;
    peers.sort((a, b) => a.idx - b.idx || a.doc_id.localeCompare(b.doc_id));
    const prev = [...peers].reverse().find((p) => p.idx < myIdx)?.doc_id;
    const next = peers.find((p) => p.idx > myIdx)?.doc_id;
    const opener = peers[0]?.doc_id;
    if (!prev && !next) return undefined;
    return {
      ...(prev ? { prev_in_thread_doc_id: prev } : {}),
      ...(next ? { next_in_thread_doc_id: next } : {}),
      ...(opener && opener !== docId ? { thread_opener_doc_id: opener } : {}),
    };
  }

  const sessMatch = docId.match(SESSION_ID_RE);
  if (sessMatch) {
    const prefix = sessMatch[1]!;
    const idx = Number.parseInt(sessMatch[2]!, 10);
    const prevCand = idx > 1 ? `${prefix}${idx - 1}` : undefined;
    const nextCand = `${prefix}${idx + 1}`;
    const prev = prevCand && docExists(prevCand) ? prevCand : undefined;
    const next = docExists(nextCand) ? nextCand : undefined;
    if (!prev && !next) return undefined;
    return {
      ...(prev ? { prev_in_thread_doc_id: prev } : {}),
      ...(next ? { next_in_thread_doc_id: next } : {}),
    };
  }

  return undefined;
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

export function alignOffsetBackward(
  readSlice: (startByte: number, endByte: number) => Buffer,
  totalBytes: number,
  offset: number,
  minOffset: number,
): number {
  const clamped = Math.max(minOffset, Math.min(offset, totalBytes));
  if (clamped <= minOffset || clamped >= totalBytes) {
    return clamped;
  }
  const peekStart = Math.max(minOffset, clamped - 3);
  const peekEnd = Math.min(totalBytes, clamped + 1);
  const peekBuf = readSlice(peekStart, peekEnd);
  return peekStart + alignUtf8Floor(peekBuf, clamped - peekStart, 0);
}

export function formatSectionOutline(
  orderedNodeIds: readonly string[],
  getNode: (nodeId: string) => DocTreeNode | undefined,
): string[] {
  const out: string[] = [];
  for (const nid of orderedNodeIds) {
    const n = getNode(nid);
    if (!n) continue;
    const [s, e] = n.full_subtree_byte_range;
    out.push(`[${n.node_id}] (${n.node_type}) ${n.heading_path} @bytes[${s},${e}) chunks=${n.child_chunk_ids.length}`);
  }
  return out;
}

export function computeReadReceipt(params: {
  corpusVersion: string;
  docId: string;
  docVersion: string;
  sectionId?: string;
  readScope: ReadReceipt["read_scope"];
  actualRanges: ByteRange[];
  unreadChildSectionIds: string[];
  isTruncated: boolean;
  rawBuffers: Buffer[];
}): ReadReceipt {
  const contentHasher = createHash("sha256");
  for (const b of params.rawBuffers) {
    contentHasher.update(b);
  }
  const sha256Prefix = contentHasher.digest("hex").slice(0, 12);
  const idSeed = `${params.corpusVersion}|${params.docId}|${params.docVersion}|${params.sectionId ?? ""}|${params.readScope}|${JSON.stringify(params.actualRanges)}|${sha256Prefix}`;
  const receiptId = `rcpt_${createHash("sha256").update(idSeed).digest("hex").slice(0, 12)}`;

  return {
    receipt_id: receiptId,
    corpus_version: params.corpusVersion,
    doc_id: params.docId,
    doc_version: params.docVersion,
    section_id: params.sectionId,
    read_scope: params.readScope,
    actual_read_ranges: params.actualRanges,
    unread_child_section_ids: params.unreadChildSectionIds,
    is_truncated: params.isTruncated,
    sha256_prefix: sha256Prefix,
  };
}

export function verifyReceiptRecord(
  receipt: ReadReceipt | undefined,
  expectedCorpusVersion: string,
  expectedDocId?: string,
  lookupId = "",
): { valid: boolean; receipt?: ReadReceipt; reason?: string } {
  if (!receipt) {
    return { valid: false, reason: `Unknown or forged receipt_id '${lookupId}'` };
  }
  if (receipt.corpus_version !== expectedCorpusVersion) {
    return {
      valid: false,
      receipt,
      reason: `Receipt corpus_version '${receipt.corpus_version}' mismatches active '${expectedCorpusVersion}'`,
    };
  }
  if (expectedDocId && receipt.doc_id !== expectedDocId) {
    return {
      valid: false,
      receipt,
      reason: `Receipt doc_id '${receipt.doc_id}' mismatches claimed '${expectedDocId}'`,
    };
  }
  return { valid: true, receipt };
}

export function verifyByteCitationWithLookup(params: {
  corpusVersion: string;
  ptr: {
    doc_id: string;
    section_id: string;
    chunk_id: string;
    start_byte: number;
    end_byte: number;
  };
  docTotalBytes: number | undefined;
  hasNode: (sectionId: string) => boolean;
  getChunk: (chunkId: string) => SpatialChunk | undefined;
  listReceiptsForDoc: (docId: string) => readonly ReadReceipt[];
}): { valid: boolean; matching_receipt_id?: string; reason?: string } {
  const { corpusVersion, ptr, docTotalBytes } = params;
  if (docTotalBytes === undefined) {
    return { valid: false, reason: `Unknown doc_id '${ptr.doc_id}' in byte citation.` };
  }
  if (!Number.isInteger(ptr.start_byte) || !Number.isInteger(ptr.end_byte)) {
    return { valid: false, reason: `Non-integer byte bounds @${ptr.start_byte}-${ptr.end_byte}.` };
  }
  if (ptr.start_byte < 0 || ptr.end_byte <= ptr.start_byte || ptr.end_byte > docTotalBytes) {
    return {
      valid: false,
      reason: `Out-of-bounds byte range [${ptr.start_byte}, ${ptr.end_byte}) for doc '${ptr.doc_id}' (length=${docTotalBytes}).`,
    };
  }

  let resolvedSectionId = ptr.section_id;
  const nodeExists = params.hasNode(resolvedSectionId);
  if (ptr.chunk_id !== "section" && ptr.chunk_id !== "root") {
    let chunk = params.getChunk(ptr.chunk_id);
    if (
      !chunk &&
      ptr.section_id.startsWith(`${ptr.doc_id}::`) &&
      ptr.chunk_id.startsWith(`${ptr.doc_id}::c_`)
    ) {
      chunk = params.getChunk(`${ptr.section_id}::${ptr.chunk_id.slice(ptr.doc_id.length + 2)}`);
    }
    if (!chunk || chunk.doc_id !== ptr.doc_id) {
      return {
        valid: false,
        reason: `Unknown or cross-document chunk_id '${ptr.chunk_id}' for doc '${ptr.doc_id}'.`,
      };
    }
    if (!nodeExists && chunk.section_id !== resolvedSectionId) {
      return {
        valid: false,
        reason: `Unknown section_id '${resolvedSectionId}' for doc '${ptr.doc_id}'.`,
      };
    }
    if (nodeExists && chunk.section_id !== resolvedSectionId) {
      return {
        valid: false,
        reason: `Chunk '${ptr.chunk_id}' belongs to section '${chunk.section_id}', not '${resolvedSectionId}'.`,
      };
    }
    resolvedSectionId = chunk.section_id;
  } else if (!nodeExists) {
    return {
      valid: false,
      reason: `Unknown section_id '${resolvedSectionId}' for doc '${ptr.doc_id}'.`,
    };
  }

  for (const receipt of params.listReceiptsForDoc(ptr.doc_id)) {
    if (receipt.corpus_version !== corpusVersion || receipt.doc_id !== ptr.doc_id) {
      continue;
    }
    const covered = receipt.actual_read_ranges.some(
      ([rs, re]) => rs <= ptr.start_byte && ptr.end_byte <= re,
    );
    if (covered) {
      return { valid: true, matching_receipt_id: receipt.receipt_id };
    }
  }

  return {
    valid: false,
    reason: `Unread byte citation [${ptr.doc_id}:${resolvedSectionId}:${ptr.chunk_id}@${ptr.start_byte}-${ptr.end_byte}]: no issued ReadReceipt covers [${ptr.start_byte}, ${ptr.end_byte}).`,
  };
}

export function sliceMergedRangesWithAccessor(
  accessor: SpatialSliceAccessor,
  ranges: readonly ByteRange[],
  maxBytes: number,
): {
  slicedText: string;
  actualRanges: ByteRange[];
  rawBuffers: Buffer[];
  bytesRead: number;
  truncated: boolean;
} {
  let remaining = maxBytes;
  const actualRanges: ByteRange[] = [];
  const rawBuffers: Buffer[] = [];
  const pieces: string[] = [];
  let truncated = false;

  for (const [rawStart, rawEnd] of ranges) {
    const start = alignOffsetBackward(accessor.readSlice, accessor.totalBytes, rawStart, 0);
    const fullEnd = alignOffsetBackward(accessor.readSlice, accessor.totalBytes, rawEnd, start);
    if (fullEnd <= start) {
      if (ranges.length === 1) {
        actualRanges.push([start, start]);
      }
      continue;
    }
    if (remaining <= 0) {
      truncated = true;
      break;
    }
    const spanLen = fullEnd - start;
    const end =
      spanLen <= remaining
        ? fullEnd
        : alignOffsetBackward(accessor.readSlice, accessor.totalBytes, start + remaining, start + 1);
    const sliceBuf = accessor.readSlice(start, end);
    actualRanges.push([start, end]);
    rawBuffers.push(sliceBuf);
    pieces.push(sliceBuf.toString("utf-8"));
    remaining -= end - start;
    if (spanLen > end - start) {
      truncated = true;
      break;
    }
  }

  const bytesRead = actualRanges.reduce((acc, [s, e]) => acc + (e - s), 0);
  return {
    slicedText: pieces.join("\n"),
    actualRanges,
    rawBuffers,
    bytesRead,
    truncated,
  };
}

function truncateUtf8Safe(text: string, maxBytes: number): string {
  const buf = Buffer.from(text, "utf-8");
  if (buf.length <= maxBytes) return text;
  let end = Math.max(0, maxBytes);
  while (end > 0 && (buf[end]! & 0b1100_0000) === 0b1000_0000) {
    end -= 1;
  }
  return buf.subarray(0, end).toString("utf-8");
}

function buildInspectDocCard(
  accessor: SpatialSliceAccessor,
  queryRaw: string,
  inspectBudget: number,
): string {
  const rootNode = accessor.getNode(accessor.rootNodeId);
  const metaPairs: string[] = [];
  if (rootNode?.metadata) {
    const s1Nav = extractStage1DocNavigationInfo({
      docId: accessor.doc.doc_id,
      nativeMetadata: rootNode.metadata,
    });
    if (s1Nav?.canonical_metadata?.badge_line) {
      metaPairs.push(s1Nav.canonical_metadata.badge_line);
    } else {
      const preferredKeys = [
        "session_date",
        "date",
        "speaker",
        "role",
        "source",
        "category",
        "author",
        "topic",
        "created_at",
        "updated_at",
      ];
      for (const key of preferredKeys) {
        const val = rootNode.metadata[key];
        if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") {
          const cleanVal = String(val).replace(/\s+/g, " ").trim();
          if (cleanVal.length > 0 && cleanVal.length <= 40) {
            metaPairs.push(`${key}=${cleanVal}`);
          }
        }
        if (metaPairs.length >= 4) break;
      }
    }
  }
  const metaStr = metaPairs.length > 0 ? ` | ${truncateUtf8Safe(metaPairs.join(","), 90)}` : "";
  const rawDocTitle =
    accessor.doc.title ??
    (accessor.doc as { doc_title?: string }).doc_title ??
    accessor.doc.doc_id ??
    "";
  const titleTrimmed = truncateUtf8Safe(rawDocTitle.replace(/\s+/g, " ").trim(), 64);
  const headerLine = `[DOC_CARD] doc=${accessor.doc.doc_id} | title="${titleTrimmed}" | bytes=${accessor.totalBytes} | secs=${accessor.orderedNodeIds.length}${metaStr}`;

  const outlineItems: string[] = [];
  for (const nid of accessor.orderedNodeIds.slice(0, 8)) {
    const n = accessor.getNode(nid);
    if (!n) continue;
    const [s, e] = n.full_subtree_byte_range;
    const rawNodeTitle = n.title ?? n.node_id ?? "";
    const label = truncateUtf8Safe(rawNodeTitle.replace(/\s+/g, " ").trim(), 22);
    outlineItems.push(`${n.node_id}@${s}-${e}(c=${n.child_chunk_ids.length}:${label})`);
  }
  const outlineLine = `Outline: ${truncateUtf8Safe(outlineItems.join("; "), Math.max(80, Math.floor(inspectBudget * 0.28)))}`;

  const docChunks: SpatialChunk[] = [];
  const seenChunkIds = new Set<string>();
  for (const nid of accessor.orderedNodeIds) {
    const node = accessor.getNode(nid);
    if (!node) continue;
    for (const cid of node.child_chunk_ids) {
      if (seenChunkIds.has(cid)) continue;
      const chunk = accessor.getChunk(cid);
      if (chunk) {
        seenChunkIds.add(cid);
        docChunks.push(chunk);
      }
    }
  }
  if (docChunks.length === 0) {
    const fc = accessor.getFirstChunk();
    if (fc) docChunks.push(fc);
  }

  const qTokens = [
    ...new Set(
      tokenizeLexicalText(queryRaw).filter(
        (t) => (t.length >= 2 || /^\d+$/.test(t)) && !PRUNE_STOPWORDS.has(t),
      ),
    ),
  ];

  const baseUsed = Buffer.byteLength(`${headerLine}\n${outlineLine}\n`, "utf-8");
  const remainingForSnippets = Math.max(96, inspectBudget - baseUsed);
  const snippetSlotCount = Math.min(3, Math.max(1, docChunks.length || 3));
  const perSnippetBudget = Math.max(60, Math.floor((remainingForSnippets - snippetSlotCount * 4) / snippetSlotCount));

  const snippetLines: string[] = [];
  if (docChunks.length > 0) {
    const scoredChunks = docChunks.map((chunk, idx) => {
      const [cs, ce] = chunk.byte_range;
      const readEnd = alignOffsetBackward(
        accessor.readSlice,
        accessor.totalBytes,
        Math.min(ce, cs + 2048),
        cs,
      );
      const rawText = readEnd > cs ? accessor.readSlice(cs, readEnd).toString("utf-8") : "";
      const cTokens = new Set(tokenizeLexicalText(rawText));
      let hits = 0;
      let firstHitTerm = "";
      for (const qt of qTokens) {
        if (cTokens.has(qt)) {
          hits += 1;
          if (!firstHitTerm) firstHitTerm = qt;
        }
      }
      return { chunk, idx, hits, firstHitTerm, rawText };
    });

    let chosen: typeof scoredChunks;
    const anyHit = scoredChunks.some((s) => s.hits > 0);
    if (anyHit) {
      scoredChunks.sort((a, b) => b.hits - a.hits || a.idx - b.idx);
      chosen = scoredChunks.slice(0, 3);
    } else if (scoredChunks.length <= 3) {
      chosen = scoredChunks;
    } else {
      const mid = Math.floor(scoredChunks.length / 2);
      chosen = [scoredChunks[0]!, scoredChunks[mid]!, scoredChunks[scoredChunks.length - 1]!];
    }

    for (const item of chosen) {
      const collapsed = item.rawText.replace(/\s+/g, " ").trim();
      let excerpt = collapsed;
      if (item.firstHitTerm && collapsed.length > 0) {
        const lower = collapsed.toLowerCase();
        const pos = lower.indexOf(item.firstHitTerm.toLowerCase());
        if (pos > 24) {
          const sliceStart = Math.max(0, pos - 24);
          excerpt = `...${collapsed.slice(sliceStart)}`;
        }
      }
      const prefix = `[${item.chunk.chunk_id} @${item.chunk.byte_range[0]}-${item.chunk.byte_range[1]}] `;
      const textBudget = Math.max(24, perSnippetBudget - Buffer.byteLength(prefix, "utf-8"));
      snippetLines.push(`${prefix}${truncateUtf8Safe(excerpt, textBudget)}`);
    }
  } else if (accessor.totalBytes > 0) {
    const offsets =
      accessor.totalBytes > 512
        ? [0, Math.floor(accessor.totalBytes / 2), Math.max(0, accessor.totalBytes - 256)]
        : [0];
    for (const rawStart of offsets) {
      const s = alignOffsetBackward(accessor.readSlice, accessor.totalBytes, rawStart, 0);
      const e = alignOffsetBackward(
        accessor.readSlice,
        accessor.totalBytes,
        Math.min(accessor.totalBytes, s + 256),
        s,
      );
      if (e <= s) continue;
      const collapsed = accessor.readSlice(s, e).toString("utf-8").replace(/\s+/g, " ").trim();
      const prefix = `[bytes @${s}-${e}] `;
      const textBudget = Math.max(24, perSnippetBudget - Buffer.byteLength(prefix, "utf-8"));
      snippetLines.push(`${prefix}${truncateUtf8Safe(collapsed, textBudget)}`);
    }
  }

  return truncateUtf8Safe([headerLine, outlineLine, ...snippetLines].join("\n"), inspectBudget);
}

export function executeReadNodeWithAccessor(params: {
  accessor: SpatialSliceAccessor | undefined;
  corpusVersion: string;
  req: ReadNodeRequest;
  persistReceipt: (receipt: ReadReceipt) => void;
}): ReadNodeResult {
  const { accessor, corpusVersion, req, persistReceipt } = params;
  if (!accessor) {
    return {
      found: false,
      doc_id: req.doc_id,
      doc_title: "",
      heading_path: "",
      utf8_text: "",
      bytes_read: 0,
      section_outline: [],
      error_message: `Document '${req.doc_id}' not found in snapshot '${corpusVersion}'.`,
    };
  }

  const sectionOutline = formatSectionOutline(accessor.orderedNodeIds, accessor.getNode);
  const maxBytes = Math.max(64, req.max_bytes ?? 8_192);

  if (req.action === "INSPECT_DOC_CARD") {
    const safeDocTitle =
      accessor.doc.title ??
      (accessor.doc as { doc_title?: string }).doc_title ??
      accessor.doc.doc_id ??
      "";
    const inspectBudget =
      req.max_bytes !== undefined ? Math.max(128, Math.min(req.max_bytes, 1024)) : 550;
    const queryRaw = req.query_context ?? req.reason ?? safeDocTitle;
    const cardText = buildInspectDocCard(accessor, queryRaw, inspectBudget);
    const cardBuf = Buffer.from(cardText, "utf-8");
    const childSectionIds = accessor.orderedNodeIds.filter((nid) => nid !== accessor.rootNodeId);
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: accessor.rootNodeId,
      readScope: "DOC_INSPECT_CARD",
      actualRanges: [],
      unreadChildSectionIds: childSectionIds.slice(0, 24),
      isTruncated: cardBuf.length < accessor.totalBytes || childSectionIds.length > 0,
      rawBuffers: [cardBuf],
    });
    persistReceipt(receipt);
    return {
      found: true,
      doc_id: accessor.doc.doc_id,
      doc_title: safeDocTitle,
      heading_path: safeDocTitle,
      utf8_text: cardText,
      bytes_read: cardBuf.length,
      receipt,
      section_outline: sectionOutline,
    };
  }

  if (req.action === "JEV_SCORE_DOC_SECTIONS") {
    const qSet = new Set(tokenizeLexicalText(req.query_context ?? req.reason ?? accessor.doc.title));
    const scored = accessor.orderedNodeIds
      .map((nid, idx) => {
        const node = accessor.getNode(nid);
        if (!node) return null;
        const [s, e] = node.self_intro_byte_range;
        let introPreview = "";
        if (s < e) {
          const previewEnd = alignOffsetBackward(
            accessor.readSlice,
            accessor.totalBytes,
            Math.min(e, s + 512),
            s,
          );
          if (previewEnd > s) {
            introPreview = accessor.readSlice(s, previewEnd).toString("utf-8");
          }
        }
        const docTokens = new Set(tokenizeLexicalText(`${node.heading_path} ${introPreview}`));
        let matches = 0;
        for (const qt of qSet) {
          if (docTokens.has(qt)) matches += 1;
        }
        const headingTokens = new Set(tokenizeLexicalText(node.heading_path));
        let headingMatches = 0;
        for (const qt of qSet) {
          if (headingTokens.has(qt)) headingMatches += 1;
        }
        const rawScore =
          qSet.size > 0 ? (matches + 0.5 * headingMatches) / (qSet.size * 1.5) : Math.max(0.1, 1 / (idx + 1));
        return {
          node,
          score: Number(Math.min(0.99, Math.max(0.01, rawScore)).toFixed(4)),
          idx,
        };
      })
      .filter((x): x is { node: DocTreeNode; score: number; idx: number } => x !== null);

    scored.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.idx - b.idx));
    const topSections = scored.slice(0, 3);
    const summaryLines = topSections.map((item, rank) => {
      const [s, e] = item.node.full_subtree_byte_range;
      return `#${rank + 1} [score=${item.score} (lexical_w0_placeholder)] section=${item.node.node_id} "${item.node.heading_path}" @bytes[${s},${e}) chunks=${item.node.child_chunk_ids.length}`;
    });
    const summaryText = summaryLines.join("\n");
    const summaryBuf = Buffer.from(summaryText, "utf-8");
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: topSections[0]?.node.node_id ?? accessor.rootNodeId,
      readScope: "JEV_SECTION_SCORES",
      actualRanges: [],
      unreadChildSectionIds: topSections.map((s) => s.node.node_id),
      isTruncated: accessor.orderedNodeIds.length > topSections.length,
      rawBuffers: [summaryBuf],
    });
    persistReceipt(receipt);
    return {
      found: true,
      doc_id: accessor.doc.doc_id,
      doc_title: accessor.doc.title,
      heading_path: topSections[0]?.node.heading_path ?? accessor.doc.title,
      utf8_text: summaryText,
      bytes_read: 0,
      receipt,
      section_outline: sectionOutline,
    };
  }

  if (
    req.action === "READ_CHUNK" ||
    req.action === "READ_PREV_CHUNK" ||
    req.action === "READ_NEXT_CHUNK" ||
    req.action === "READ_MERGED_NEIGHBORS"
  ) {
    const anchorChunk = req.chunk_id ? accessor.getChunk(req.chunk_id) : accessor.getFirstChunk();
    if (!anchorChunk || anchorChunk.doc_id !== accessor.doc.doc_id) {
      return {
        found: false,
        doc_id: req.doc_id,
        doc_title: accessor.doc.title,
        heading_path: "",
        utf8_text: "",
        bytes_read: 0,
        section_outline: sectionOutline,
        error_message: `Chunk '${req.chunk_id ?? "(none)"}' not found in document '${req.doc_id}'.`,
      };
    }

    let targetChunks: SpatialChunk[] = [anchorChunk];
    let readScope: ReadReceipt["read_scope"] = "CHUNK";

    if (req.action === "READ_PREV_CHUNK") {
      const prevId = anchorChunk.spatial_links.prev_chunk_id;
      const prevChunk = prevId ? accessor.getChunk(prevId) : undefined;
      if (prevChunk) {
        targetChunks = [prevChunk];
        readScope = "ADJACENT_CHUNK";
      }
    } else if (req.action === "READ_NEXT_CHUNK") {
      const nextId = anchorChunk.spatial_links.next_chunk_id;
      const nextChunk = nextId ? accessor.getChunk(nextId) : undefined;
      if (nextChunk) {
        targetChunks = [nextChunk];
        readScope = "ADJACENT_CHUNK";
      }
    } else if (req.action === "READ_MERGED_NEIGHBORS") {
      const prevId = anchorChunk.spatial_links.prev_chunk_id;
      const nextId = anchorChunk.spatial_links.next_chunk_id;
      const prevChunk = prevId ? accessor.getChunk(prevId) : undefined;
      const nextChunk = nextId ? accessor.getChunk(nextId) : undefined;
      targetChunks = [
        ...(prevChunk ? [prevChunk] : []),
        anchorChunk,
        ...(nextChunk ? [nextChunk] : []),
      ];
      readScope = "MERGED_NEIGHBOR_WINDOW";
    }

    const mergedRanges = mergeByteRanges(targetChunks.map((c) => c.byte_range));
    const { slicedText, actualRanges, rawBuffers, bytesRead, truncated } = sliceMergedRangesWithAccessor(
      accessor,
      mergedRanges,
      maxBytes,
    );

    const primaryChunk = targetChunks[0]!;
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: primaryChunk.section_id,
      readScope,
      actualRanges,
      unreadChildSectionIds: [],
      isTruncated: truncated,
      rawBuffers,
    });
    persistReceipt(receipt);

    const tableHeader = targetChunks.length === 1 ? primaryChunk.reconstructed_table_header : undefined;
    return {
      found: true,
      doc_id: accessor.doc.doc_id,
      doc_title: accessor.doc.title,
      heading_path: primaryChunk.heading_path,
      utf8_text: slicedText,
      reconstructed_table_header: tableHeader,
      bytes_read: bytesRead,
      receipt,
      section_outline: sectionOutline,
    };
  }

  const sectionId = req.section_id ?? accessor.rootNodeId;
  const node = accessor.getNode(sectionId);
  if (!node) {
    return {
      found: false,
      doc_id: accessor.doc.doc_id,
      doc_title: accessor.doc.title,
      heading_path: "",
      utf8_text: "",
      bytes_read: 0,
      section_outline: sectionOutline,
      error_message: `Section '${sectionId}' not found in document '${accessor.doc.doc_id}'.`,
    };
  }

  const isSelfOnly = req.action === "READ_SECTION_SELF";
  const requestedRange: ByteRange = isSelfOnly ? node.self_intro_byte_range : node.full_subtree_byte_range;
  const readScope: ReadReceipt["read_scope"] = isSelfOnly ? "SECTION_SELF_INTRO" : "SECTION_FULL_SUBTREE";
  const { slicedText, actualRanges, rawBuffers, bytesRead, truncated } = sliceMergedRangesWithAccessor(
    accessor,
    [requestedRange],
    maxBytes,
  );

  const readEndByte = actualRanges.length > 0 ? actualRanges[actualRanges.length - 1]![1] : requestedRange[0];
  const unreadChildIds = isSelfOnly
    ? [...node.child_node_ids]
    : node.child_node_ids.filter((cid) => {
        const child = accessor.getNode(cid);
        return child ? child.full_subtree_byte_range[1] > readEndByte : false;
      });

  const receipt = computeReadReceipt({
    corpusVersion,
    docId: accessor.doc.doc_id,
    docVersion: accessor.docVersion,
    sectionId: node.node_id,
    readScope,
    actualRanges,
    unreadChildSectionIds: unreadChildIds,
    isTruncated: truncated,
    rawBuffers,
  });
  persistReceipt(receipt);

  return {
    found: true,
    doc_id: accessor.doc.doc_id,
    doc_title: accessor.doc.title,
    heading_path: node.heading_path,
    utf8_text: slicedText,
    bytes_read: bytesRead,
    receipt,
    section_outline: sectionOutline,
  };
}

const PRUNE_STOPWORDS = new Set([
  "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "by", "for", "from", "to",
  "with", "what", "who", "where", "when", "why", "how", "which", "is", "are", "was", "were",
  "do", "does", "did", "have", "has", "had", "that", "this", "these", "those", "it", "its",
]);

function selectJevCandidateNodes(
  accessor: SpatialSliceAccessor,
  query: string,
  limit = 24,
): { candidateNodes: DocTreeNode[]; sectionInputs: JevSectionScoreInput[] } {
  const entries: Array<{
    docOrder: number;
    node: DocTreeNode;
    preview: string;
    sectionInput: JevSectionScoreInput;
  }> = [];

  for (let i = 0; i < accessor.orderedNodeIds.length; i += 1) {
    const nid = accessor.orderedNodeIds[i]!;
    const node = accessor.getNode(nid);
    if (!node) continue;
    const [introS, introE] = node.self_intro_byte_range;
    const [subS, subE] = node.full_subtree_byte_range;
    const sliceStart = introE > introS ? introS : subS;
    const sliceEndRaw = introE > introS ? introE : subE;
    let preview = "";
    if (sliceEndRaw > sliceStart) {
      const alignedEnd = alignOffsetBackward(
        accessor.readSlice,
        accessor.totalBytes,
        Math.min(sliceEndRaw, sliceStart + 1_200),
        sliceStart,
      );
      if (alignedEnd > sliceStart) {
        preview = accessor.readSlice(sliceStart, alignedEnd).toString("utf-8");
      }
    }
    entries.push({
      docOrder: i,
      node,
      preview,
      sectionInput: {
        id: node.node_id,
        doc_id: accessor.doc.doc_id,
        title: accessor.doc.title,
        heading_path: node.heading_path,
        text: preview || node.title,
      },
    });
  }

  if (entries.length <= limit) {
    return {
      candidateNodes: entries.map((e) => e.node),
      sectionInputs: entries.map((e) => e.sectionInput),
    };
  }

  // Two-Step Block-Tree Coarse Pruning (HtmlRAG-inspired): lexically shortlist top-24 blocks
  // across the full trajectory/document before Step-2 JEV neural scoring, preventing tail blindness.
  const qTokens = [
    ...new Set(
      tokenizeLexicalText(query).filter(
        (t) => (t.length >= 2 || /^\d+$/.test(t)) && !PRUNE_STOPWORDS.has(t),
      ),
    ),
  ];

  const selected =
    qTokens.length === 0
      ? entries.slice(0, limit)
      : entries
          .map((e) => {
            const nodeToks = new Set(
              tokenizeLexicalText(`${e.node.heading_path}\n${e.preview || e.node.title}`),
            );
            const headingLower = e.node.heading_path.toLowerCase();
            let score = 0;
            for (const qt of qTokens) {
              if (nodeToks.has(qt)) score += 1;
              if (qt.length >= 4 && headingLower.includes(qt)) score += 0.5;
            }
            return { entry: e, score };
          })
          .sort((a, b) => b.score - a.score || a.entry.docOrder - b.entry.docOrder)
          .slice(0, limit)
          .map((x) => x.entry)
          .sort((a, b) => a.docOrder - b.docOrder);

  return {
    candidateNodes: selected.map((e) => e.node),
    sectionInputs: selected.map((e) => e.sectionInput),
  };
}

export async function executeReadNodeWithAccessorAsync(params: {
  accessor: SpatialSliceAccessor | undefined;
  corpusVersion: string;
  req: ReadNodeRequest;
  persistReceipt: (receipt: ReadReceipt) => void;
  jevScorer?: JevSectionScorer;
  signal?: AbortSignal;
}): Promise<ReadNodeResult> {
  const { accessor, corpusVersion, req, persistReceipt, jevScorer, signal } = params;
  if (signal?.aborted) {
    throw new Error("read_node aborted via AbortSignal.");
  }
  if (req.action !== "JEV_SCORE_DOC_SECTIONS" || !jevScorer || !accessor) {
    return executeReadNodeWithAccessor({ accessor, corpusVersion, req, persistReceipt });
  }

  const sectionOutline = formatSectionOutline(accessor.orderedNodeIds, accessor.getNode);
  const query = req.query_context ?? req.reason ?? accessor.doc.title;
  const { candidateNodes, sectionInputs } = selectJevCandidateNodes(accessor, query, 24);

  if (sectionInputs.length === 0) {
    return executeReadNodeWithAccessor({ accessor, corpusVersion, req, persistReceipt });
  }

  const jevRes = await jevScorer({
    query,
    corpus_version: corpusVersion,
    sections: sectionInputs,
    signal,
  });
  if (signal?.aborted) {
    throw new Error("read_node aborted via AbortSignal.");
  }

  const nodeById = new Map(candidateNodes.map((n, idx) => [n.node_id, { node: n, idx }]));
  const scored = jevRes.results
    .map((item) => {
      const found = nodeById.get(item.id);
      if (!found) return null;
      return { item, node: found.node, idx: found.idx };
    })
    .filter((x): x is { item: JevSectionScoreItem; node: DocTreeNode; idx: number } => x !== null);

  if (scored.length === 0) {
    return executeReadNodeWithAccessor({ accessor, corpusVersion, req, persistReceipt });
  }

  scored.sort((a, b) => {
    const aDemote = a.item.action === "DEMOTE" ? 1 : 0;
    const bDemote = b.item.action === "DEMOTE" ? 1 : 0;
    if (aDemote !== bDemote) return aDemote - bDemote;
    if (b.item.jev_score !== a.item.jev_score) return b.item.jev_score - a.item.jev_score;
    return a.idx - b.idx;
  });

  const promotedCount = scored.filter((s) => s.item.action === "PROMOTE").length;
  const topLimit = Math.min(scored.length, Math.max(3, Math.min(8, promotedCount || 3)));
  const topSections = scored.slice(0, topLimit);
  const modeTag = `jev_${jevRes.mode ?? "live"}`;
  const summaryLines = topSections.map((entry, rank) => {
    const [s, e] = entry.node.full_subtree_byte_range;
    return `#${rank + 1} [score=${entry.item.jev_score} action=${entry.item.action} (${modeTag})] section=${entry.node.node_id} "${entry.node.heading_path}" @bytes[${s},${e}) chunks=${entry.node.child_chunk_ids.length}`;
  });
  const summaryText = summaryLines.join("\n");
  const summaryBuf = Buffer.from(summaryText, "utf-8");

  const receipt = computeReadReceipt({
    corpusVersion,
    docId: accessor.doc.doc_id,
    docVersion: accessor.docVersion,
    sectionId: topSections[0]?.node.node_id ?? accessor.rootNodeId,
    readScope: "JEV_SECTION_SCORES",
    actualRanges: [],
    unreadChildSectionIds: topSections.map((s) => s.node.node_id),
    isTruncated: accessor.orderedNodeIds.length > topSections.length,
    rawBuffers: [summaryBuf],
  });
  persistReceipt(receipt);

  return {
    found: true,
    doc_id: accessor.doc.doc_id,
    doc_title: accessor.doc.title,
    heading_path: topSections[0]?.node.heading_path ?? accessor.doc.title,
    utf8_text: summaryText,
    bytes_read: 0,
    receipt,
    section_outline: sectionOutline,
  };
}

export function executeReadByteWindowWithAccessor(params: {
  accessor: SpatialSliceAccessor | undefined;
  corpusVersion: string;
  offsetOneBased?: number;
  limitBytes?: number;
  persistReceipt: (receipt: ReadReceipt) => void;
}): ReturnType<SpatialStore["readByteWindow"]> {
  const { accessor, corpusVersion, offsetOneBased = 1, limitBytes = 4_096, persistReceipt } = params;
  if (!accessor) return { found: false };
  const totalBytes = accessor.totalBytes;
  if (totalBytes === 0) {
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: accessor.rootNodeId,
      readScope: "BOUNDED_WINDOW",
      actualRanges: [[0, 0]],
      unreadChildSectionIds: [],
      isTruncated: false,
      rawBuffers: [Buffer.alloc(0)],
    });
    persistReceipt(receipt);
    return {
      found: true,
      title: accessor.doc.title,
      text: "",
      totalBytes: 0,
      returnedStart: 1,
      returnedEnd: 1,
      truncated: false,
      receipt,
    };
  }

  const startByte = alignOffsetBackward(accessor.readSlice, totalBytes, Math.max(0, offsetOneBased - 1), 0);
  const rawTargetEnd = Math.min(totalBytes, startByte + Math.max(1, limitBytes));
  const endByte =
    rawTargetEnd >= totalBytes
      ? totalBytes
      : alignOffsetBackward(accessor.readSlice, totalBytes, rawTargetEnd, startByte + 1);
  const slice = accessor.readSlice(startByte, endByte);
  const truncated = endByte < totalBytes;

  const receipt = computeReadReceipt({
    corpusVersion,
    docId: accessor.doc.doc_id,
    docVersion: accessor.docVersion,
    sectionId: accessor.rootNodeId,
    readScope: "BOUNDED_WINDOW",
    actualRanges: [[startByte, endByte]],
    unreadChildSectionIds: [],
    isTruncated: truncated,
    rawBuffers: [slice],
  });
  persistReceipt(receipt);

  return {
    found: true,
    title: accessor.doc.title,
    text: slice.toString("utf-8"),
    totalBytes,
    returnedStart: startByte + 1,
    returnedEnd: endByte,
    truncated,
    nextOffset: truncated ? endByte + 1 : undefined,
    receipt,
  };
}

// ============================================================================
// 4. ByteExactSpatialStore Implementation
// ============================================================================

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

// ============================================================================
// 5. Pure Document Parsers & Spatial Indexing Pipeline (`M1`)
// ============================================================================

interface PlannedSectionEntry {
  nodeId: string;
  nodeType: DocTreeNode["node_type"];
  level: number;
  title: string;
  startByte: number;
  endByte: number;
  parentNodeId: string;
  isDerived: boolean;
  extraMetadata?: Record<string, unknown>;
}

interface ResolvedLineageSpan {
  msg: NonNullable<NormalizedCorpusDoc["conversation_lineage"]>[number];
  lineStartByte: number;
  matchStartByte: number;
  matchEndByte: number;
  logicalEndByte: number;
  effectiveHint?: SpatialChunk["epistemic_hint"];
}

const EPISTEMIC_PRIORITY: Record<NonNullable<SpatialChunk["epistemic_hint"]>, number> = {
  TOOL_ERROR_OR_ROLLBACK: 4,
  PROPOSAL_ONLY: 3,
  CONFIRMED_FACT: 2,
  USER_QUERY: 1,
};

function findLineStartByte(buf: Buffer, offset: number): number {
  let pos = Math.max(0, Math.min(offset, buf.length));
  while (pos > 0 && buf[pos - 1] !== 0x0a) {
    pos -= 1;
  }
  return pos;
}

function unquoteYamlScalar(raw: string): string {
  const trimmed = raw.trim();
  if (
    trimmed.length >= 2 &&
    ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
      (trimmed.startsWith("'") && trimmed.endsWith("'")))
  ) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function extractYamlFrontmatter(
  rawBuffer: Buffer,
  rootNodeId: string,
  doc: NormalizedCorpusDoc,
): { frontmatterMeta: Record<string, unknown>; bodyStartByte: number } {
  if (rawBuffer.length < 7) {
    return { frontmatterMeta: {}, bodyStartByte: 0 };
  }
  const head = rawBuffer.subarray(0, Math.min(rawBuffer.length, 4_096)).toString("utf-8");
  if (!head.startsWith("---\n") && !head.startsWith("---\r\n")) {
    return { frontmatterMeta: {}, bodyStartByte: 0 };
  }

  const lines = splitBufferIntoLines(rawBuffer, 0, Math.min(rawBuffer.length, 4_096));
  if (lines.length < 2 || lines[0]!.text.trim() !== "---") {
    return { frontmatterMeta: {}, bodyStartByte: 0 };
  }

  const frontmatterMeta: Record<string, unknown> = {};
  for (let i = 1; i < lines.length; i += 1) {
    const trimmed = lines[i]!.text.trim();
    if (trimmed === "---" || trimmed === "...") {
      for (let j = 1; j < i; j += 1) {
        const kv = /^([A-Za-z0-9_.-]+)\s*:\s*(.*)$/.exec(lines[j]!.text.replace(/\r?\n$/, ""));
        if (kv && kv[1]) {
          frontmatterMeta[kv[1]] = unquoteYamlScalar(kv[2] ?? "");
        }
      }
      void rootNodeId;
      void doc;
      return { frontmatterMeta, bodyStartByte: lines[i]!.endByte };
    }
  }

  return { frontmatterMeta: {}, bodyStartByte: 0 };
}

function parseMarkdownSections(
  doc: NormalizedCorpusDoc,
  rawBuffer: Buffer,
  rootNodeId: string,
  bodyStartByte: number,
): PlannedSectionEntry[] {
  const entries: PlannedSectionEntry[] = [];
  const headingStack: Array<{ level: number; nodeId: string; title: string }> = [
    { level: 0, nodeId: rootNodeId, title: doc.title },
  ];

  let secCounter = 0;
  let activeFence: { char: "`" | "~"; len: number } | null = null;
  let lineStart = bodyStartByte;

  while (lineStart < rawBuffer.length) {
    let lfPos = rawBuffer.indexOf(0x0a, lineStart);
    const lineEnd = lfPos >= 0 ? lfPos + 1 : rawBuffer.length;
    const text = rawBuffer.subarray(lineStart, lineEnd).toString("utf-8");
    const trimmed = text.trim();

    const fenceMatch = /^(`{3,}|~{3,})(.*)$/.exec(trimmed);
    if (fenceMatch) {
      const fenceChar = fenceMatch[1]![0] as "`" | "~";
      const fenceLen = fenceMatch[1]!.length;
      const rest = fenceMatch[2] ?? "";
      if (!activeFence) {
        if (!(fenceChar === "`" && rest.includes("`"))) {
          activeFence = { char: fenceChar, len: fenceLen };
        }
        lineStart = lineEnd;
        continue;
      } else if (fenceChar === activeFence.char && fenceLen >= activeFence.len && rest.trim() === "") {
        activeFence = null;
        lineStart = lineEnd;
        continue;
      }
    }

    if (!activeFence) {
      const m = /^(#{1,6})\s+(.+?)\s*$/.exec(text);
      if (m) {
        secCounter += 1;
        const level = m[1]!.length;
        const title = m[2]!.trim();
        while (headingStack.length > 1 && headingStack[headingStack.length - 1]!.level >= level) {
          headingStack.pop();
        }
        const parent = headingStack[headingStack.length - 1]!;
        const nodeId = `${doc.doc_id}::sec_${secCounter}`;
        entries.push({
          nodeId,
          nodeType: level <= 2 ? "SECTION" : "SUB_SECTION",
          level,
          title,
          startByte: lineStart,
          endByte: rawBuffer.length,
          parentNodeId: parent.nodeId,
          isDerived: false,
        });
        headingStack.push({ level, nodeId, title });
      }
    }

    lineStart = lineEnd;
  }

  for (let i = 0; i < entries.length; i += 1) {
    const cur = entries[i]!;
    for (let j = i + 1; j < entries.length; j += 1) {
      if (entries[j]!.level <= cur.level) {
        cur.endByte = entries[j]!.startByte;
        break;
      }
    }
  }

  return entries;
}

function skipJsonWhitespace(buf: Buffer, pos: number): number {
  let p = pos;
  while (p < buf.length) {
    const b = buf[p]!;
    if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
      p += 1;
    } else {
      break;
    }
  }
  return p;
}

function scanJsonStringEnd(buf: Buffer, pos: number): number {
  let p = pos + 1;
  while (p < buf.length) {
    const b = buf[p]!;
    if (b === 0x5c) {
      p += 2;
      continue;
    }
    if (b === 0x22) {
      return p + 1;
    }
    p += 1;
  }
  return buf.length;
}

function scanJsonValueEnd(buf: Buffer, pos: number): number {
  if (pos >= buf.length) return buf.length;
  const first = buf[pos]!;
  if (first === 0x22) {
    return scanJsonStringEnd(buf, pos);
  }
  if (first === 0x7b || first === 0x5b) {
    let depth = 1;
    let p = pos + 1;
    while (p < buf.length && depth > 0) {
      const b = buf[p]!;
      if (b === 0x22) {
        p = scanJsonStringEnd(buf, p);
        continue;
      }
      if (b === 0x7b || b === 0x5b) {
        depth += 1;
      } else if (b === 0x7d || b === 0x5d) {
        depth -= 1;
      }
      p += 1;
    }
    return p;
  }
  let p = pos;
  while (p < buf.length) {
    const b = buf[p]!;
    if (b === 0x2c || b === 0x7d || b === 0x5d || b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
      break;
    }
    p += 1;
  }
  return p;
}

function parseJsonDocSections(
  doc: NormalizedCorpusDoc,
  rawBuffer: Buffer,
  rootNodeId: string,
): {
  entries: PlannedSectionEntry[];
  sourceByteMapJson?: string;
} {
  try {
    const parsed = JSON.parse(rawBuffer.toString("utf-8")) as unknown;
    if (typeof parsed !== "object" || parsed === null) {
      return { entries: [] };
    }
  } catch {
    return { entries: [] };
  }

  interface RawJsonEntry {
    key: string;
    entryStartByte: number;
    valueStartByte: number;
    valueEndByte: number;
  }

  const rawEntries: RawJsonEntry[] = [];
  let p = skipJsonWhitespace(rawBuffer, 0);
  if (p >= rawBuffer.length) {
    return { entries: [] };
  }

  const rootByte = rawBuffer[p]!;
  if (rootByte === 0x7b) {
    p = skipJsonWhitespace(rawBuffer, p + 1);
    let idx = 0;
    while (p < rawBuffer.length && rawBuffer[p] !== 0x7d) {
      if (rawBuffer[p] !== 0x22) {
        return { entries: [] };
      }
      const keyStart = p;
      const keyEnd = scanJsonStringEnd(rawBuffer, p);
      let keyLabel = `field_${idx}`;
      try {
        const decoded = JSON.parse(rawBuffer.subarray(keyStart, keyEnd).toString("utf-8"));
        if (typeof decoded === "string" && decoded.length > 0) {
          keyLabel = decoded;
        }
      } catch {
        keyLabel = `field_${idx}`;
      }
      p = skipJsonWhitespace(rawBuffer, keyEnd);
      if (rawBuffer[p] !== 0x3a) {
        return { entries: [] };
      }
      const valStart = skipJsonWhitespace(rawBuffer, p + 1);
      const valEnd = scanJsonValueEnd(rawBuffer, valStart);
      rawEntries.push({
        key: keyLabel,
        entryStartByte: keyStart,
        valueStartByte: valStart,
        valueEndByte: valEnd,
      });
      idx += 1;
      p = skipJsonWhitespace(rawBuffer, valEnd);
      if (rawBuffer[p] === 0x2c) {
        p = skipJsonWhitespace(rawBuffer, p + 1);
      } else {
        break;
      }
    }
  } else if (rootByte === 0x5b) {
    p = skipJsonWhitespace(rawBuffer, p + 1);
    let idx = 0;
    while (p < rawBuffer.length && rawBuffer[p] !== 0x5d) {
      const elemStart = p;
      const elemEnd = scanJsonValueEnd(rawBuffer, elemStart);
      if (elemEnd <= elemStart) break;
      rawEntries.push({
        key: `item_${idx}`,
        entryStartByte: elemStart,
        valueStartByte: elemStart,
        valueEndByte: elemEnd,
      });
      idx += 1;
      p = skipJsonWhitespace(rawBuffer, elemEnd);
      if (rawBuffer[p] === 0x2c) {
        p = skipJsonWhitespace(rawBuffer, p + 1);
      } else {
        break;
      }
    }
  }

  if (rawEntries.length === 0) {
    return { entries: [] };
  }

  const byteMap = rawEntries.map((item, idx) => {
    const endByte = idx + 1 < rawEntries.length ? rawEntries[idx + 1]!.entryStartByte : item.valueEndByte;
    return {
      node_id: `${doc.doc_id}::json_${idx + 1}`,
      key: item.key,
      entry_bytes: [item.entryStartByte, endByte] as [number, number],
      value_bytes: [item.valueStartByte, item.valueEndByte] as [number, number],
    };
  });

  const entries: PlannedSectionEntry[] = rawEntries.map((item, idx) => {
    const mapEntry = byteMap[idx]!;
    return {
      nodeId: mapEntry.node_id,
      nodeType: "SECTION",
      level: 1,
      title: item.key,
      startByte: mapEntry.entry_bytes[0],
      endByte: mapEntry.entry_bytes[1],
      parentNodeId: rootNodeId,
      isDerived: false,
      extraMetadata: {
        source_byte_map_json: JSON.stringify(mapEntry),
      },
    };
  });

  return {
    entries,
    sourceByteMapJson: JSON.stringify(byteMap),
  };
}

function resolveMessageEffectiveHint(
  msg: NonNullable<NormalizedCorpusDoc["conversation_lineage"]>[number],
): SpatialChunk["epistemic_hint"] | undefined {
  let best: SpatialChunk["epistemic_hint"] | undefined = msg.epistemic_hint;
  if (msg.tool_status === "error" || msg.tool_status === "rollback") {
    best = "TOOL_ERROR_OR_ROLLBACK";
  }
  return best;
}

const AXTREE_LANDMARK_DEPTH1_RE =
  /^\t(?:\[\d+\]\s+)?(navigation|main|Iframe|dialog|table|form|tablist|tabpanel|region|complementary|banner|contentinfo|Section|grid)\b(.*)$/;
const AXTREE_LANDMARK_DEPTH12_RE =
  /^\t{1,2}(?:\[\d+\]\s+)?(navigation|main|Iframe|dialog|table|form|tablist|tabpanel|region|complementary|banner|contentinfo|Section|grid)\b(.*)$/;

function formatAxtreeLandmarkTitle(role: string, tail: string): string {
  const cleanedTail = tail
    .replace(/,?\s*(?:live|atomic|relevant|describedby|controls|expanded|visible|clickable|focused|multiline|readonly|required|checked|selected|pressed|disabled|multiselectable|orientation|modal|level|valuetext|valuemin|valuemax|valuenow)(?:='[^']*'|=\S+)?/g, "")
    .replace(/\s+/g, " ")
    .trim();
  const base = cleanedTail ? `UI ${role} ${cleanedTail}` : `UI ${role}`;
  return base.slice(0, 72);
}

/**
 * HtmlRAG-inspired Block-Tree sub-section extractor for `[State k Accessibility Tree]` steps.
 * Partitions semantic ARIA landmarks into `level: 2` child sections using exact UTF-8 byte offsets,
 * preserving lossless `raw_utf8.bin` slicing and `ReadReceipt` invariants.
 */
function extractAxtreeLandmarkSubBlocks(
  rawBuffer: Buffer,
  parentNodeId: string,
  stepStart: number,
  stepEnd: number,
): PlannedSectionEntry[] {
  const stepSlice = rawBuffer.subarray(stepStart, stepEnd);
  if (stepSlice.length < 1_024 || !stepSlice.includes("Accessibility Tree")) {
    return [];
  }

  let inAxtree = false;
  const depth1Raw: Array<{ startByte: number; title: string }> = [];
  const depth12Raw: Array<{ startByte: number; title: string }> = [];

  let pos = stepStart;
  while (pos < stepEnd) {
    const lf = rawBuffer.indexOf(0x0a, pos);
    const lineEnd = lf >= 0 && lf < stepEnd ? lf + 1 : stepEnd;
    if (!inAxtree) {
      const lineStr = rawBuffer.subarray(pos, lineEnd).toString("utf-8");
      if (/^\[State\s+\d+\s+Accessibility Tree\b/.test(lineStr.trim())) {
        inAxtree = true;
      }
    } else if (rawBuffer[pos] === 0x09) {
      // Only decode indented lines whose leading byte is `\t`
      const lineStr = rawBuffer.subarray(pos, lineEnd).toString("utf-8").replace(/\r?\n$/, "");
      const m1 = AXTREE_LANDMARK_DEPTH1_RE.exec(lineStr);
      if (m1) {
        const hit = { startByte: pos, title: formatAxtreeLandmarkTitle(m1[1]!, m1[2] ?? "") };
        depth1Raw.push(hit);
        depth12Raw.push(hit);
      } else {
        const m2 = AXTREE_LANDMARK_DEPTH12_RE.exec(lineStr);
        if (m2) {
          depth12Raw.push({ startByte: pos, title: formatAxtreeLandmarkTitle(m2[1]!, m2[2] ?? "") });
        }
      }
    }
    pos = lineEnd;
  }

  const filterSpacedBlocks = (
    candidates: Array<{ startByte: number; title: string }>,
  ): Array<{ startByte: number; title: string }> => {
    const accepted: Array<{ startByte: number; title: string }> = [];
    for (const cand of candidates) {
      if (stepEnd - cand.startByte < 256) break;
      if (accepted.length === 0 || cand.startByte - accepted[accepted.length - 1]!.startByte >= 256) {
        accepted.push(cand);
      }
    }
    return accepted;
  };

  let chosen = filterSpacedBlocks(depth1Raw);
  if (chosen.length < 2) {
    chosen = filterSpacedBlocks(depth12Raw);
  }
  if (chosen.length < 2) {
    return [];
  }

  return chosen.map((blk, bIdx) => ({
    nodeId: `${parentNodeId}_b${bIdx + 1}`,
    nodeType: "SECTION",
    level: 2,
    title: blk.title,
    startByte: blk.startByte,
    endByte: bIdx + 1 < chosen.length ? chosen[bIdx + 1]!.startByte : stepEnd,
    parentNodeId,
    isDerived: true,
  }));
}

function parseAiConversationSections(
  doc: NormalizedCorpusDoc,
  rawBuffer: Buffer,
  rootNodeId: string,
): {
  entries: PlannedSectionEntry[];
  resolvedLineage: ResolvedLineageSpan[];
} {
  const resolvedLineage: ResolvedLineageSpan[] = [];
  let searchCursor = 0;

  for (const msg of doc.conversation_lineage ?? []) {
    if (!msg.raw_utf8_text) continue;
    const fullNeedle = Buffer.from(msg.raw_utf8_text, "utf-8");
    let idx = fullNeedle.length > 0 ? rawBuffer.indexOf(fullNeedle, searchCursor) : -1;
    let matchedLen = fullNeedle.length;
    let truncatedMatch = false;

    if (idx < 0 && msg.raw_utf8_text.includes("\n")) {
      const firstLine = msg.raw_utf8_text
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find((l) => l.length > 0);
      if (firstLine && Buffer.byteLength(firstLine, "utf-8") >= 12) {
        const lineNeedle = Buffer.from(firstLine, "utf-8");
        idx = rawBuffer.indexOf(lineNeedle, searchCursor);
        matchedLen = lineNeedle.length;
        truncatedMatch = true;
      }
    }

    if (idx >= 0) {
      const lineStartByte = findLineStartByte(rawBuffer, idx);
      const matchEndByte = idx + matchedLen;
      resolvedLineage.push({
        msg,
        lineStartByte,
        matchStartByte: idx,
        matchEndByte,
        logicalEndByte: truncatedMatch ? matchEndByte : matchEndByte,
        effectiveHint: resolveMessageEffectiveHint(msg),
      });
      searchCursor = matchEndByte;
    }
  }

  for (let i = 0; i < resolvedLineage.length; i += 1) {
    const cur = resolvedLineage[i]!;
    const nextStart = i + 1 < resolvedLineage.length ? resolvedLineage[i + 1]!.lineStartByte : rawBuffer.length;
    if (cur.logicalEndByte < nextStart && cur.msg.raw_utf8_text.includes("\n")) {
      cur.logicalEndByte = nextStart;
    }
  }

  // Fast byte-level scan for `## Step` trajectory turn headings without allocating strings for every line
  const stepHeadings: Array<{ startByte: number; title: string }> = [];
  let lineStart = 0;
  while (lineStart < rawBuffer.length) {
    const lfPos = rawBuffer.indexOf(0x0a, lineStart);
    const lineEnd = lfPos >= 0 ? lfPos + 1 : rawBuffer.length;
    if (
      lineEnd - lineStart >= 7 &&
      rawBuffer[lineStart] === 0x23 &&
      rawBuffer[lineStart + 1] === 0x23 &&
      rawBuffer[lineStart + 2] === 0x20
    ) {
      const lineText = rawBuffer.subarray(lineStart, lineEnd).toString("utf-8").trim();
      if (/^##\s+Step\b/.test(lineText)) {
        stepHeadings.push({
          startByte: lineStart,
          title: lineText.replace(/^##\s+/, "").trim().slice(0, 80),
        });
      }
    }
    lineStart = lineEnd;
  }

  const userTurns: ResolvedLineageSpan[] = [];
  let lastUserStart = -1;
  for (const span of resolvedLineage) {
    if (span.msg.role === "user" && span.lineStartByte > lastUserStart) {
      userTurns.push(span);
      lastUserStart = span.lineStartByte;
    }
  }

  const entries: PlannedSectionEntry[] = [];
  if (userTurns.length >= 1 && (userTurns.length >= 2 || stepHeadings.length === 0)) {
    for (let i = 0; i < userTurns.length; i += 1) {
      const cur = userTurns[i]!;
      const endByte = i + 1 < userTurns.length ? userTurns[i + 1]!.lineStartByte : rawBuffer.length;
      const snippet = cur.msg.raw_utf8_text.split(/\r?\n/)[0]!.trim().slice(0, 64);
      entries.push({
        nodeId: `${doc.doc_id}::qa_${i + 1}`,
        nodeType: "QA_TURN_PAIR",
        level: 1,
        title: `Turn ${i + 1}: ${snippet}`,
        startByte: cur.lineStartByte,
        endByte,
        parentNodeId: rootNodeId,
        isDerived: true,
      });
    }
  } else if (stepHeadings.length > 0) {
    for (let i = 0; i < stepHeadings.length; i += 1) {
      const cur = stepHeadings[i]!;
      const endByte = i + 1 < stepHeadings.length ? stepHeadings[i + 1]!.startByte : rawBuffer.length;
      const stepNodeId = `${doc.doc_id}::qa_${i + 1}`;
      entries.push({
        nodeId: stepNodeId,
        nodeType: "QA_TURN_PAIR",
        level: 1,
        title: cur.title,
        startByte: cur.startByte,
        endByte,
        parentNodeId: rootNodeId,
        isDerived: true,
      });
      entries.push(...extractAxtreeLandmarkSubBlocks(rawBuffer, stepNodeId, cur.startByte, endByte));
    }
  }

  return { entries, resolvedLineage };
}

function resolveChunkEpistemicHint(
  doc: NormalizedCorpusDoc,
  resolvedLineage: readonly ResolvedLineageSpan[],
  startByte: number,
  endByte: number,
  rawUtf8Text: string,
): SpatialChunk["epistemic_hint"] {
  let bestHint: SpatialChunk["epistemic_hint"];
  let bestScore = 0;

  const consider = (candidate: SpatialChunk["epistemic_hint"] | undefined): void => {
    if (!candidate) return;
    const score = EPISTEMIC_PRIORITY[candidate];
    if (score > bestScore) {
      bestScore = score;
      bestHint = candidate;
    }
  };

  for (const span of resolvedLineage) {
    if (span.lineStartByte < endByte && span.logicalEndByte > startByte) {
      consider(span.effectiveHint);
    }
  }

  if (!bestHint && doc.conversation_lineage) {
    for (const msg of doc.conversation_lineage) {
      const hint = resolveMessageEffectiveHint(msg);
      if (hint && msg.raw_utf8_text && rawUtf8Text.includes(msg.raw_utf8_text.slice(0, 24))) {
        consider(hint);
      }
    }
  }

  if (!bestHint && doc.doc_type === "AI_CONVERSATION") {
    for (const tag of ["TOOL_ERROR_OR_ROLLBACK", "PROPOSAL_ONLY", "CONFIRMED_FACT", "USER_QUERY"] as const) {
      if (rawUtf8Text.includes(tag)) {
        consider(tag);
      }
    }
  }

  return bestHint;
}

function makeChunkEntry(
  doc: NormalizedCorpusDoc,
  docVersion: string,
  buf: Buffer,
  node: DocTreeNode,
  startByte: number,
  endByte: number,
  ord: number,
  resolvedLineage: readonly ResolvedLineageSpan[],
  reconstructedTableHeader?: string,
): IndexedChunkEntry {
  const rawUtf8Text = buf.subarray(startByte, endByte).toString("utf-8");
  const chunkId = `${node.node_id}::c_${ord}`;
  const bodyWithTableContext = reconstructedTableHeader
    ? `${reconstructedTableHeader}\n${rawUtf8Text}`
    : rawUtf8Text;
  const bodyForIndexedText =
    doc.doc_type === "AI_CONVERSATION" && (rawUtf8Text.includes("Accessibility Tree") || rawUtf8Text.includes("\t["))
      ? bodyWithTableContext
          .replace(/,?\s*live='(?:polite|assertive|off)'/g, "")
          .replace(/,?\s*atomic(?:='(?:true|false)')?/g, "")
          .replace(/,?\s*relevant='[^']*'/g, "")
      : bodyWithTableContext;
  const indexedText = `[${doc.title} | ${node.heading_path}]\n${bodyForIndexedText}`;

  // Pure-body `termStats` excludes synthetic `[doc.title | node.heading_path]` prefix!
  const tokens = tokenizeLexicalText(bodyWithTableContext);
  const termStats = new Map<string, number>();
  for (const t of tokens) {
    termStats.set(t, (termStats.get(t) ?? 0) + 1);
  }

  const epistemicHint = resolveChunkEpistemicHint(doc, resolvedLineage, startByte, endByte, rawUtf8Text);

  return {
    chunk: {
      chunk_id: chunkId,
      doc_id: doc.doc_id,
      doc_version: docVersion,
      section_id: node.node_id,
      ord_in_section: ord,
      heading_path: node.heading_path,
      raw_utf8_text: rawUtf8Text,
      indexed_text: indexedText,
      reconstructed_table_header: reconstructedTableHeader,
      byte_range: [startByte, endByte],
      epistemic_hint: epistemicHint,
      spatial_links: {
        prev_chunk_id: null,
        next_chunk_id: null,
        section_node_id: node.node_id,
        doc_id: doc.doc_id,
      },
    },
    termStats,
    bodyTokenLength: tokens.length,
  };
}

function chunkPlainSpan(
  doc: NormalizedCorpusDoc,
  docVersion: string,
  buf: Buffer,
  node: DocTreeNode,
  spanStart: number,
  spanEnd: number,
  startOrd: number,
  maxChunkBytes: number,
  chunkOverlapBytes: number,
  resolvedLineage: readonly ResolvedLineageSpan[],
): IndexedChunkEntry[] {
  const entries: IndexedChunkEntry[] = [];
  let cursor = alignUtf8Floor(buf, spanStart, spanStart);
  let ord = startOrd;

  while (cursor < spanEnd) {
    const end =
      spanEnd - cursor <= maxChunkBytes
        ? spanEnd
        : chooseNaturalUtf8Split(buf, cursor, cursor + maxChunkBytes, spanEnd);

    entries.push(makeChunkEntry(doc, docVersion, buf, node, cursor, end, ord++, resolvedLineage));
    if (end >= spanEnd) break;

    const effectiveOverlap = Math.min(chunkOverlapBytes, Math.max(0, maxChunkBytes - 16));
    const rawNextStart = Math.max(cursor + 1, end - effectiveOverlap);
    cursor = alignUtf8Floor(buf, rawNextStart, cursor + 1);
  }

  return entries;
}

function chunkByteInterval(
  doc: NormalizedCorpusDoc,
  docVersion: string,
  buf: Buffer,
  node: DocTreeNode,
  rangeStart: number,
  rangeEnd: number,
  maxChunkBytes: number,
  chunkOverlapBytes: number,
  resolvedLineage: readonly ResolvedLineageSpan[],
): IndexedChunkEntry[] {
  if (doc.doc_type !== "MARKDOWN" || rangeEnd - rangeStart <= maxChunkBytes) {
    return chunkPlainSpan(
      doc,
      docVersion,
      buf,
      node,
      rangeStart,
      rangeEnd,
      0,
      maxChunkBytes,
      chunkOverlapBytes,
      resolvedLineage,
    );
  }

  const lines = splitBufferIntoLines(buf, rangeStart, rangeEnd);
  let tableHeaderBlock: { headerText: string; firstDataLineIdx: number; lastTableLineIdx: number } | null = null;
  for (let i = 0; i + 1 < lines.length; i += 1) {
    if (isMarkdownTableRow(lines[i]!.text) && isMarkdownTableSeparator(lines[i + 1]!.text)) {
      let endIdx = i + 1;
      while (endIdx + 1 < lines.length && isMarkdownTableRow(lines[endIdx + 1]!.text)) {
        endIdx += 1;
      }
      if (endIdx > i + 1) {
        tableHeaderBlock = {
          headerText: `${lines[i]!.text.trimEnd()}\n${lines[i + 1]!.text.trimEnd()}`,
          firstDataLineIdx: i + 2,
          lastTableLineIdx: endIdx,
        };
        break;
      }
    }
  }

  if (!tableHeaderBlock) {
    return chunkPlainSpan(
      doc,
      docVersion,
      buf,
      node,
      rangeStart,
      rangeEnd,
      0,
      maxChunkBytes,
      chunkOverlapBytes,
      resolvedLineage,
    );
  }

  const entries: IndexedChunkEntry[] = [];
  let ord = 0;
  const tableStartByte = lines[tableHeaderBlock.firstDataLineIdx - 2]!.startByte;
  const tableEndByte = lines[tableHeaderBlock.lastTableLineIdx]!.endByte;

  if (tableStartByte > rangeStart) {
    entries.push(
      ...chunkPlainSpan(
        doc,
        docVersion,
        buf,
        node,
        rangeStart,
        tableStartByte,
        ord,
        maxChunkBytes,
        chunkOverlapBytes,
        resolvedLineage,
      ),
    );
    ord = entries.length;
  }

  let curStart = tableStartByte;
  let curEnd = lines[tableHeaderBlock.firstDataLineIdx - 1]!.endByte;
  let isContinuation = false;

  for (let idx = tableHeaderBlock.firstDataLineIdx; idx <= tableHeaderBlock.lastTableLineIdx; idx += 1) {
    const row = lines[idx]!;
    if (curEnd > curStart && row.endByte - curStart > maxChunkBytes && idx > tableHeaderBlock.firstDataLineIdx) {
      entries.push(
        makeChunkEntry(
          doc,
          docVersion,
          buf,
          node,
          curStart,
          curEnd,
          ord++,
          resolvedLineage,
          isContinuation ? tableHeaderBlock.headerText : undefined,
        ),
      );
      curStart = row.startByte;
      curEnd = row.endByte;
      isContinuation = true;
    } else {
      curEnd = row.endByte;
    }
  }
  if (curEnd > curStart) {
    entries.push(
      makeChunkEntry(
        doc,
        docVersion,
        buf,
        node,
        curStart,
        curEnd,
        ord++,
        resolvedLineage,
        isContinuation ? tableHeaderBlock.headerText : undefined,
      ),
    );
  }

  if (tableEndByte < rangeEnd) {
    entries.push(
      ...chunkPlainSpan(
        doc,
        docVersion,
        buf,
        node,
        tableEndByte,
        rangeEnd,
        ord,
        maxChunkBytes,
        chunkOverlapBytes,
        resolvedLineage,
      ),
    );
  }
  return entries;
}

/**
 * Pure deterministic 4-type parser & UTF-8 spatial chunker (`MARKDOWN`, `FLAT_TEXT`, `JSON_DOC`, `AI_CONVERSATION`).
 * Preserves half-open `Buffer.subarray()` byte invariants and enforces section-scoped chunk neighbor links.
 */
export function indexDocumentToSpatialRecords(
  doc: NormalizedCorpusDoc,
  options: { maxChunkBytes?: number; chunkOverlapBytes?: number } = {},
): StoredCorpusDocument {
  const maxChunkBytes = options.maxChunkBytes ?? 3_200;
  const chunkOverlapBytes = options.chunkOverlapBytes ?? 240;

  const rawBuffer = Buffer.from(doc.raw_utf8_text, "utf-8");
  const docVersion = `dv_${createHash("sha256").update(rawBuffer).digest("hex").slice(0, 10)}`;
  const nodes = new Map<string, DocTreeNode>();
  const orderedNodeIds: string[] = [];
  const rootNodeId = `${doc.doc_id}::root`;

  let bodyStartByte = 0;
  const docMetadata: Record<string, unknown> = { ...(doc.native_metadata ?? {}) };
  let plannedSections: PlannedSectionEntry[] = [];
  let resolvedLineage: ResolvedLineageSpan[] = [];
  let skipRootIntroChunking = false;

  if (doc.doc_type === "MARKDOWN") {
    const fm = extractYamlFrontmatter(rawBuffer, rootNodeId, doc);
    Object.assign(docMetadata, fm.frontmatterMeta, doc.native_metadata ?? {});
    bodyStartByte = fm.bodyStartByte < rawBuffer.length ? fm.bodyStartByte : 0;
    plannedSections = parseMarkdownSections(doc, rawBuffer, rootNodeId, bodyStartByte);
  } else if (doc.doc_type === "JSON_DOC") {
    const parsedJson = parseJsonDocSections(doc, rawBuffer, rootNodeId);
    plannedSections = parsedJson.entries;
    if (parsedJson.sourceByteMapJson) {
      docMetadata.source_byte_map_json = parsedJson.sourceByteMapJson;
      skipRootIntroChunking = plannedSections.length > 0;
    }
  } else if (doc.doc_type === "AI_CONVERSATION") {
    const conv = parseAiConversationSections(doc, rawBuffer, rootNodeId);
    plannedSections = conv.entries;
    resolvedLineage = conv.resolvedLineage;
  }

  const firstChildOfRootStart =
    plannedSections.length > 0 ? Math.max(bodyStartByte, plannedSections[0]!.startByte) : rawBuffer.length;
  const rootSelfIntroRange: ByteRange = skipRootIntroChunking
    ? [0, 0]
    : [bodyStartByte, firstChildOfRootStart];

  const rootNode: DocTreeNode = {
    node_id: rootNodeId,
    doc_id: doc.doc_id,
    doc_version: docVersion,
    node_type: "DOCUMENT_ROOT",
    title: doc.title,
    heading_path: doc.title,
    parent_node_id: null,
    prev_sibling_id: null,
    next_sibling_id: null,
    child_node_ids: [],
    child_chunk_ids: [],
    is_derived: false,
    self_intro_byte_range: rootSelfIntroRange,
    full_subtree_byte_range: [0, rawBuffer.length],
    metadata: docMetadata,
  };
  nodes.set(rootNodeId, rootNode);
  orderedNodeIds.push(rootNodeId);

  for (const s of plannedSections) {
    const parentNode = nodes.get(s.parentNodeId)!;
    parentNode.child_node_ids.push(s.nodeId);
    const headingPath = `${parentNode.heading_path} > ${s.title}`;
    const nodeMeta: Record<string, unknown> = s.extraMetadata
      ? { ...docMetadata, ...s.extraMetadata }
      : { ...docMetadata };
    const node: DocTreeNode = {
      node_id: s.nodeId,
      doc_id: doc.doc_id,
      doc_version: docVersion,
      node_type: s.nodeType,
      title: s.title,
      heading_path: headingPath,
      parent_node_id: s.parentNodeId,
      prev_sibling_id: null,
      next_sibling_id: null,
      child_node_ids: [],
      child_chunk_ids: [],
      is_derived: s.isDerived,
      self_intro_byte_range: [s.startByte, s.endByte],
      full_subtree_byte_range: [s.startByte, s.endByte],
      metadata: nodeMeta,
    };
    nodes.set(s.nodeId, node);
    orderedNodeIds.push(s.nodeId);
  }

  for (const node of nodes.values()) {
    const cids = node.child_node_ids;
    for (let i = 0; i < cids.length; i += 1) {
      const child = nodes.get(cids[i]!)!;
      child.prev_sibling_id = i > 0 ? cids[i - 1]! : null;
      child.next_sibling_id = i + 1 < cids.length ? cids[i + 1]! : null;
    }
    if (cids.length > 0 && !(node.node_id === rootNodeId && skipRootIntroChunking)) {
      const firstChild = nodes.get(cids[0]!)!;
      const introStart = node.node_id === rootNodeId ? bodyStartByte : node.full_subtree_byte_range[0];
      node.self_intro_byte_range = [introStart, Math.max(introStart, firstChild.full_subtree_byte_range[0])];
    }
  }

  const allChunks: IndexedChunkEntry[] = [];
  for (const nodeId of orderedNodeIds) {
    const node = nodes.get(nodeId)!;
    const [introStart, introEnd] = node.self_intro_byte_range;
    if (introEnd <= introStart) continue;
    const introPreview = rawBuffer.subarray(introStart, Math.min(introEnd, introStart + 256)).toString("utf-8");
    if (introPreview.trim().length === 0 && node.child_node_ids.length > 0) continue;

    const nodeChunks = chunkByteInterval(
      doc,
      docVersion,
      rawBuffer,
      node,
      introStart,
      introEnd,
      maxChunkBytes,
      chunkOverlapBytes,
      resolvedLineage,
    );
    for (const entry of nodeChunks) {
      node.child_chunk_ids.push(entry.chunk.chunk_id);
      allChunks.push(entry);
    }
  }

  if (allChunks.length === 0 && rawBuffer.length === 0) {
    const emptyChunkId = `${doc.doc_id}::c_0`;
    rootNode.child_chunk_ids.push(emptyChunkId);
    allChunks.push({
      chunk: {
        chunk_id: emptyChunkId,
        doc_id: doc.doc_id,
        doc_version: docVersion,
        section_id: rootNodeId,
        ord_in_section: 0,
        heading_path: doc.title,
        raw_utf8_text: "",
        indexed_text: `[${doc.title}]\n`,
        byte_range: [0, 0],
        spatial_links: {
          prev_chunk_id: null,
          next_chunk_id: null,
          section_node_id: rootNodeId,
          doc_id: doc.doc_id,
        },
      },
      termStats: new Map(),
      bodyTokenLength: 0,
    });
  }

  // Wire prev_chunk_id / next_chunk_id strictly within each section (`null` across section boundaries!)
  for (let i = 0; i < allChunks.length; i += 1) {
    const cur = allChunks[i]!.chunk;
    const prev = i > 0 ? allChunks[i - 1]!.chunk : null;
    const next = i + 1 < allChunks.length ? allChunks[i + 1]!.chunk : null;
    cur.spatial_links.prev_chunk_id =
      prev && prev.section_id === cur.section_id ? prev.chunk_id : null;
    cur.spatial_links.next_chunk_id =
      next && next.section_id === cur.section_id ? next.chunk_id : null;
  }

  return {
    doc,
    docVersion,
    rawBuffer,
    rootNodeId,
    nodes,
    orderedNodeIds,
    chunks: allChunks,
  };
}
