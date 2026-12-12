/**
 * Read-only SnapshotHandle, Spatial/TermStats SQLite readers, `raw_utf8.bin` pread reader,
 * KWIC preview builder, and tri-state metadata filter (`snapshot-handle.ts`).
 *
 * Strictly opens `spatial.sqlite`, `term_stats.sqlite`, `bm25.zvec`, `neural_sparse.inv`,
 * and `neural_sparse.zvec` in READ-ONLY mode so concurrent benchmarks remain safe.
 */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  ZVecInitialize,
  ZVecLogLevel,
  ZVecOpen,
  type ZVecCollection,
} from "@zvec/zvec";
import type { EmbeddingProfile } from "../contracts/retrieval.ts";
import { ArspinvIndex } from "./arspinv-index.ts";
import { intersectSorted, sag2Tokens } from "./sag2-analyzer.ts";

export interface ChunkMeta {
  chunk_ord: number;
  chunk_id: string;
  doc_id: string;
  section_id: string;
  ord_in_section: number;
  title: string;
  heading_path: string;
  start_byte: number;
  end_byte: number;
  raw_bin_offset: number;
  raw_byte_length: number;
  prev_chunk_id: string | null;
  next_chunk_id: string | null;
  epistemic_hint: string | null;
}

export interface DocMeta {
  doc_id: string;
  title: string;
  raw_bin_offset: number;
  raw_byte_length: number;
  created_at: string;
  native_metadata: Record<string, unknown>;
  chunk_ords: number[];
  chunk_starts: number[];
  section_chunk_ords: Record<string, number[]>;
}

export const KWIC_STOPWORDS = new Set([
  "the",
  "and",
  "for",
  "with",
  "from",
  "into",
  "about",
  "that",
  "this",
  "these",
  "those",
  "what",
  "when",
  "where",
  "which",
  "while",
  "have",
  "has",
  "had",
  "was",
  "were",
  "are",
  "under",
  "over",
  "between",
  "find",
  "locate",
  "documents",
  "document",
  "mentioning",
  "containing",
  "literally",
  "explicit",
  "statement",
]);

const EMPTY_META: Record<string, unknown> = Object.freeze({});
let zvecInitialized = false;

export function ensureZvecInitialized(): void {
  if (zvecInitialized) return;
  zvecInitialized = true;
  try {
    ZVecInitialize({ logLevel: ZVecLogLevel.ERROR });
  } catch {
    // Already initialized
  }
}

export function openZvecReadOnly(colPath: string): ZVecCollection {
  ensureZvecInitialized();
  return ZVecOpen(colPath, { readOnly: true, enableMMAP: true });
}

export function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function parseLinkedDocIds(meta: Record<string, unknown>): string[] {
  const raw = meta.linked_doc_ids;
  if (Array.isArray(raw)) {
    const vals = raw.map((x) => String(x ?? "").trim()).filter(Boolean);
    if (vals.length > 0) return vals;
  }
  const rawJson = meta.linked_doc_ids_json;
  if (typeof rawJson === "string" && rawJson.trim()) {
    try {
      const parsed = JSON.parse(rawJson);
      if (Array.isArray(parsed)) {
        const vals = parsed.map((x) => String(x ?? "").trim()).filter(Boolean);
        if (vals.length > 0) return vals;
      }
    } catch {
      // ignore malformed JSON
    }
  }
  const rawOut = meta.out_links_json;
  if (typeof rawOut === "string" && rawOut.trim()) {
    try {
      const parsedOut = JSON.parse(rawOut);
      if (Array.isArray(parsedOut)) {
        const out: string[] = [];
        for (const x of parsedOut) {
          if (x && typeof x === "object") {
            const tid = String((x as Record<string, unknown>).target_doc_id ?? "").trim();
            if (tid) out.push(tid);
          }
        }
        return out;
      }
    } catch {
      // ignore malformed JSON
    }
  }
  return [];
}

function parseCanonicalMeta(meta: Record<string, unknown>): Record<string, unknown> {
  const raw = meta.canonical_metadata_json;
  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    return raw as Record<string, unknown>;
  }
  if (typeof raw === "string" && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      // ignore
    }
  }
  return {};
}

function metaScalarEq(actual: unknown, expected: unknown): boolean {
  if (typeof actual === "string" && typeof expected === "string") {
    return actual.trim().toLowerCase() === expected.trim().toLowerCase();
  }
  return actual === expected;
}

function metaValueMatches(actual: unknown, expected: unknown): boolean {
  if (Array.isArray(actual)) {
    const expItems = Array.isArray(expected) ? expected : [expected];
    return actual.some((item) => expItems.some((exp) => metaScalarEq(item, exp)));
  }
  if (Array.isArray(expected)) {
    return expected.some((exp) => metaScalarEq(actual, exp));
  }
  return metaScalarEq(actual, expected);
}

export function matchesTriStateFilter(
  doc: DocMeta,
  params: {
    timeRange?: unknown[] | null;
    mustMatchMetadata?: Record<string, unknown> | null;
    includeMissingMetadata: boolean;
  },
): boolean {
  const meta = doc.native_metadata;
  const { timeRange, mustMatchMetadata, includeMissingMetadata } = params;
  const canon = timeRange || mustMatchMetadata ? parseCanonicalMeta(meta) : {};

  if (Array.isArray(timeRange) && timeRange.length >= 2) {
    const startS = String(timeRange[0]);
    const endS = String(timeRange[1]);
    const ts =
      meta.timestamp ??
      meta.created_at ??
      meta.date ??
      meta.created_date ??
      canon.created_date;
    const tsStr = ts !== undefined && ts !== null ? String(ts).trim() : "";
    if (!tsStr || tsStr === "0000-00-00") {
      if (!includeMissingMetadata) return false;
    } else if (tsStr < startS || tsStr > endS) {
      return false;
    }
  }

  if (mustMatchMetadata) {
    for (const [key, expected] of Object.entries(mustMatchMetadata)) {
      const rawVal = meta[key];
      const hasRaw =
        key in meta &&
        rawVal !== undefined &&
        rawVal !== null &&
        rawVal !== "" &&
        !(Array.isArray(rawVal) && rawVal.length === 0);
      const actual = hasRaw ? rawVal : canon[key];
      if (
        actual === undefined ||
        actual === null ||
        actual === "" ||
        (Array.isArray(actual) && actual.length === 0)
      ) {
        if (!includeMissingMetadata) return false;
        continue;
      }
      if (!metaValueMatches(actual, expected)) {
        return false;
      }
    }
  }
  return true;
}

export class SnapshotHandle {
  readonly snapshotDir: string;
  readonly sqlitePath: string;
  readonly rawBinPath: string;
  readonly manifest: Record<string, unknown>;
  readonly corpusVersion: string;
  readonly chunks: ChunkMeta[];
  readonly chunkIdToOrd: Map<string, number>;
  readonly docs: Map<string, DocMeta>;
  readonly rgDocIds: string[];
  readonly rgDocsDir: string | null;
  readonly rgDocIdToOrd: Map<string, number>;
  termStatsPath: string | null;
  bm25Col: ZVecCollection | null = null;
  sparseCol: ZVecCollection | null = null;
  sparseInv: ArspinvIndex | null = null;
  denseCol: ZVecCollection | null = null;
  denseProfile: EmbeddingProfile | null = null;

  private rawFd: number | null = null;
  private termStatsConn: DatabaseSync | null = null;
  private readonly chunkTokensCache = new Map<number, readonly string[]>();
  private readonly docSpansCache = new Map<string, Array<[number, number, string]>>();
  private wikiAliasesByDoc: Map<string, string> | null = null;

  constructor(init: {
    snapshotDir: string;
    sqlitePath: string;
    rawBinPath: string;
    manifest: Record<string, unknown>;
    corpusVersion: string;
    chunks: ChunkMeta[];
    chunkIdToOrd: Map<string, number>;
    docs: Map<string, DocMeta>;
    rgDocIds: string[];
    rgDocsDir: string | null;
    rgDocIdToOrd: Map<string, number>;
    termStatsPath: string | null;
    bm25Col: ZVecCollection | null;
    sparseCol: ZVecCollection | null;
    sparseInv: ArspinvIndex | null;
  }) {
    this.snapshotDir = init.snapshotDir;
    this.sqlitePath = init.sqlitePath;
    this.rawBinPath = init.rawBinPath;
    this.manifest = init.manifest;
    this.corpusVersion = init.corpusVersion;
    this.chunks = init.chunks;
    this.chunkIdToOrd = init.chunkIdToOrd;
    this.docs = init.docs;
    this.rgDocIds = init.rgDocIds;
    this.rgDocsDir = init.rgDocsDir;
    this.rgDocIdToOrd = init.rgDocIdToOrd;
    this.termStatsPath = init.termStatsPath;
    this.bm25Col = init.bm25Col;
    this.sparseCol = init.sparseCol;
    this.sparseInv = init.sparseInv;
  }

  static openFromDisk(snapshotDir: string, options: { openSparse?: boolean } = {}): SnapshotHandle {
    const resolvedDir = path.resolve(snapshotDir);
    const sqlitePath = path.join(resolvedDir, "spatial.sqlite");
    const rawBinPath = path.join(resolvedDir, "raw_utf8.bin");
    const manifestPath = path.join(resolvedDir, "manifest.json");
    if (!fs.existsSync(sqlitePath) || !fs.existsSync(rawBinPath) || !fs.existsSync(manifestPath)) {
      throw new Error(
        `Snapshot at ${resolvedDir} must contain spatial.sqlite, raw_utf8.bin, and manifest.json`,
      );
    }

    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as Record<string, unknown>;
    const corpusVersion = String(manifest.corpus_version ?? path.basename(resolvedDir));

    const conn = new DatabaseSync(sqlitePath, { readOnly: true });
    const docs = new Map<string, DocMeta>();
    const maxOrdRow = conn
      .prepare("SELECT COALESCE(MAX(chunk_ord) + 1, 0) AS n FROM spatial_chunks")
      .get() as { n: number } | undefined;
    const preallocSize = Math.max(0, Number(maxOrdRow?.n ?? 0));
    // Pre-allocate dense FixedArray so out-of-order SQLite chunk_ord inserts avoid V8 DictionaryElements
    const chunks: ChunkMeta[] = preallocSize > 0 ? new Array<ChunkMeta>(preallocSize) : [];
    const chunkIdToOrd = new Map<string, number>();

    try {
      const docStmt = conn.prepare(
        "SELECT doc_id, title, raw_bin_offset, raw_byte_length, native_metadata_json, created_at FROM documents",
      );
      docStmt.setReturnArrays(true);
      for (const row of docStmt.iterate() as IterableIterator<
        [string, string, number, number, string, string]
      >) {
        const docId = String(row[0]);
        const metaJson = row[4];
        let nativeMeta: Record<string, unknown> = EMPTY_META;
        if (metaJson && metaJson !== "{}") {
          try {
            const parsed = JSON.parse(metaJson);
            if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
              nativeMeta = parsed as Record<string, unknown>;
            }
          } catch {
            nativeMeta = EMPTY_META;
          }
        }
        docs.set(docId, {
          doc_id: docId,
          title: String(row[1]),
          raw_bin_offset: Number(row[2]),
          raw_byte_length: Number(row[3]),
          created_at: String(row[5]),
          native_metadata: nativeMeta,
          chunk_ords: [],
          chunk_starts: [],
          section_chunk_ords: {},
        });
      }

      // Sequential table scan avoids 1.11M random B-tree lookups from ORDER BY chunk_ord ASC
      const chunkStmt = conn.prepare(
        "SELECT chunk_ord, chunk_id, doc_id, section_id, ord_in_section, " +
          "heading_path, start_byte, end_byte, prev_chunk_id, next_chunk_id, epistemic_hint " +
          "FROM spatial_chunks",
      );
      chunkStmt.setReturnArrays(true);
      for (const row of chunkStmt.iterate() as IterableIterator<
        [number, string, string, string, number, string, number, number, string | null, string | null, string | null]
      >) {
        const chunkOrd = Number(row[0]);
        const chunkId = String(row[1]);
        const docId = String(row[2]);
        const d = docs.get(docId);
        if (!d) continue;

        const meta: ChunkMeta = {
          chunk_ord: chunkOrd,
          chunk_id: chunkId,
          doc_id: docId,
          section_id: String(row[3]),
          ord_in_section: Number(row[4]),
          title: d.title,
          heading_path: String(row[5]),
          start_byte: Number(row[6]),
          end_byte: Number(row[7]),
          raw_bin_offset: d.raw_bin_offset,
          raw_byte_length: d.raw_byte_length,
          prev_chunk_id: row[8] ? String(row[8]) : null,
          next_chunk_id: row[9] ? String(row[9]) : null,
          epistemic_hint: row[10] ? String(row[10]) : null,
        };
        chunks[chunkOrd] = meta;
        chunkIdToOrd.set(chunkId, chunkOrd);
        d.chunk_ords.push(chunkOrd);
        d.chunk_starts.push(meta.start_byte);
        const secArr = d.section_chunk_ords[meta.section_id];
        if (secArr) secArr.push(chunkOrd);
        else d.section_chunk_ords[meta.section_id] = [chunkOrd];
      }

      // Restore ascending chunk_ord order per doc & section (matching ORDER BY chunk_ord ASC)
      for (const d of docs.values()) {
        if (d.chunk_ords.length > 1) {
          let needsSort = false;
          for (let i = 1; i < d.chunk_ords.length; i++) {
            if (d.chunk_ords[i]! < d.chunk_ords[i - 1]!) {
              needsSort = true;
              break;
            }
          }
          if (needsSort) {
            d.chunk_ords.sort((a, b) => a - b);
            d.chunk_starts.length = 0;
            d.section_chunk_ords = {};
            for (const cord of d.chunk_ords) {
              const m = chunks[cord]!;
              d.chunk_starts.push(m.start_byte);
              const secArr = d.section_chunk_ords[m.section_id];
              if (secArr) secArr.push(cord);
              else d.section_chunk_ords[m.section_id] = [cord];
            }
          }
        }
      }
    } finally {
      conn.close();
    }

    let rgDocsDir: string | null = null;
    let rgDocIds: string[] = Array.from(docs.keys());
    const docOrdsFile = path.join(resolvedDir, "rg_docs", "doc_ords.json");
    if (fs.existsSync(docOrdsFile)) {
      rgDocsDir = path.join(resolvedDir, "rg_docs");
      const payload = JSON.parse(fs.readFileSync(docOrdsFile, "utf-8")) as {
        doc_ids?: unknown[];
      };
      if (Array.isArray(payload.doc_ids)) {
        rgDocIds = payload.doc_ids.map((x) => String(x));
      }
    }

    let bm25Col: ZVecCollection | null = null;
    const bm25Dir = path.join(resolvedDir, "bm25.zvec");
    if (fs.existsSync(bm25Dir)) {
      bm25Col = openZvecReadOnly(bm25Dir);
    }

    let sparseInv: ArspinvIndex | null = null;
    let sparseCol: ZVecCollection | null = null;
    if (options.openSparse ?? true) {
      const invPath = path.join(resolvedDir, "neural_sparse.inv");
      const sparseDir = path.join(resolvedDir, "neural_sparse.zvec");
      if (fs.existsSync(invPath)) {
        sparseInv = ArspinvIndex.openReadOnly(invPath);
      } else if (fs.existsSync(sparseDir)) {
        sparseCol = openZvecReadOnly(sparseDir);
      }
    }

    const termStatsFile = path.join(resolvedDir, "term_stats.sqlite");
    const termStatsPath = fs.existsSync(termStatsFile) ? termStatsFile : null;
    const rgDocIdToOrd = new Map<string, number>();
    rgDocIds.forEach((did, idx) => rgDocIdToOrd.set(did, idx));

    return new SnapshotHandle({
      snapshotDir: resolvedDir,
      sqlitePath,
      rawBinPath,
      manifest,
      corpusVersion,
      chunks,
      chunkIdToOrd,
      docs,
      rgDocIds,
      rgDocsDir,
      rgDocIdToOrd,
      termStatsPath,
      bm25Col,
      sparseCol,
      sparseInv,
    });
  }

  openTermStats(): DatabaseSync | null {
    if (this.termStatsConn !== null) {
      return this.termStatsConn;
    }
    if (this.termStatsPath === null) {
      const cand = path.join(this.snapshotDir, "term_stats.sqlite");
      if (fs.existsSync(cand)) {
        this.termStatsPath = cand;
      }
    }
    if (this.termStatsPath === null || !fs.existsSync(this.termStatsPath)) {
      return null;
    }
    this.termStatsConn = new DatabaseSync(this.termStatsPath, { readOnly: true });
    return this.termStatsConn;
  }

  readBytes(offset: number, length: number): Buffer {
    if (length <= 0) return Buffer.alloc(0);
    if (this.rawFd === null) {
      this.rawFd = fs.openSync(this.rawBinPath, "r");
    }
    const buf = Buffer.allocUnsafe(length);
    let totalRead = 0;
    while (totalRead < length) {
      const n = fs.readSync(this.rawFd, buf, totalRead, length - totalRead, offset + totalRead);
      if (n <= 0) break;
      totalRead += n;
    }
    return totalRead === length ? buf : buf.subarray(0, totalRead);
  }

  readChunkText(meta: ChunkMeta): string {
    const length = Math.max(0, meta.end_byte - meta.start_byte);
    if (length === 0) return "";
    return this.readBytes(meta.raw_bin_offset + meta.start_byte, length).toString("utf-8");
  }

  readWindowText(meta: ChunkMeta, windowUnit: string): string {
    const doc = this.docs.get(meta.doc_id);
    if (!doc) return "";
    if (windowUnit === "DOC") {
      const raw = this.readBytes(doc.raw_bin_offset, doc.raw_byte_length).toString("utf-8");
      return `${doc.title}\n${raw}`;
    }
    if (windowUnit === "SECTION") {
      const secOrds = doc.section_chunk_ords[meta.section_id] ?? [meta.chunk_ord];
      const firstC = this.chunks[secOrds[0]!]!;
      const lastC = this.chunks[secOrds[secOrds.length - 1]!]!;
      const raw = this.readBytes(
        doc.raw_bin_offset + firstC.start_byte,
        Math.max(0, lastC.end_byte - firstC.start_byte),
      ).toString("utf-8");
      return `${doc.title} | ${meta.heading_path}\n${raw}`;
    }
    // SLIDING_3_CHUNKS
    const parts: string[] = [doc.title, meta.heading_path];
    if (meta.prev_chunk_id) {
      const pOrd = this.chunkIdToOrd.get(meta.prev_chunk_id);
      if (pOrd !== undefined) parts.push(this.readChunkText(this.chunks[pOrd]!));
    }
    parts.push(this.readChunkText(meta));
    if (meta.next_chunk_id) {
      const nOrd = this.chunkIdToOrd.get(meta.next_chunk_id);
      if (nOrd !== undefined) parts.push(this.readChunkText(this.chunks[nOrd]!));
    }
    return parts.join("\n");
  }

  findChunkForOffset(docId: string, byteOffset: number): number | null {
    const doc = this.docs.get(docId);
    if (!doc || doc.chunk_ords.length === 0) return null;
    // bisect_right(doc.chunk_starts, byteOffset) - 1
    let lo = 0;
    let hi = doc.chunk_starts.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (doc.chunk_starts[mid]! <= byteOffset) lo = mid + 1;
      else hi = mid;
    }
    const pos = lo - 1;
    const idx = Math.max(0, Math.min(pos, doc.chunk_ords.length - 1));
    const candOrd = doc.chunk_ords[idx]!;
    const cand = this.chunks[candOrd]!;
    if (cand.start_byte <= byteOffset && byteOffset < cand.end_byte) {
      return candOrd;
    }
    for (const ordVal of doc.chunk_ords) {
      const c = this.chunks[ordVal]!;
      if (c.start_byte <= byteOffset && byteOffset < c.end_byte) {
        return ordVal;
      }
    }
    return doc.chunk_ords[0]!;
  }

  getChunkTokens(cord: number): readonly string[] {
    const cached = this.chunkTokensCache.get(cord);
    if (cached !== undefined) return cached;
    const toks = sag2Tokens(this.readChunkText(this.chunks[cord]!));
    if (this.chunkTokensCache.size < 16_384) {
      this.chunkTokensCache.set(cord, toks);
    }
    return toks;
  }

  isWikiCardOrd(cord: number): boolean {
    if (cord < 0 || cord >= this.chunks.length) return false;
    const d = this.docs.get(this.chunks[cord]!.doc_id);
    return Boolean(d && d.native_metadata.wiki_card_type);
  }

  isHubOrWikiOrd(cord: number): boolean {
    if (cord < 0 || cord >= this.chunks.length) return false;
    const d = this.docs.get(this.chunks[cord]!.doc_id);
    if (!d) return false;
    const nm = d.native_metadata;
    return Boolean(nm.wiki_card_type || nm.source_type === "corpusmap_hub");
  }

  getWikiAliasesByDoc(): Map<string, string> {
    if (this.wikiAliasesByDoc !== null) {
      return this.wikiAliasesByDoc;
    }
    const aliasesByDoc = new Map<string, string[]>();
    for (const doc of this.docs.values()) {
      const nm = doc.native_metadata;
      if (!(nm.wiki_card_type || nm.doc_kind === "wiki_card")) continue;
      const linkedIds = parseLinkedDocIds(nm);
      if (linkedIds.length === 0) continue;
      const parts: string[] = [];
      if (doc.title) parts.push(doc.title);
      for (const key of ["canonical_name", "entity_name", "aliases", "aliases_json"] as const) {
        const val = nm[key];
        if (Array.isArray(val)) {
          for (const v of val) {
            const s = String(v ?? "").trim();
            if (s) parts.push(s);
          }
        } else if (typeof val === "string" && val.trim()) {
          parts.push(val.trim());
        }
      }
      if (doc.chunk_ords.length > 0) {
        parts.push(this.readChunkText(this.chunks[doc.chunk_ords[0]!]!).slice(0, 360));
      }
      const cardText = Array.from(new Set(parts)).join(" | ").slice(0, 600);
      if (!cardText) continue;
      for (const lid of linkedIds) {
        let bucket = aliasesByDoc.get(lid);
        if (!bucket) {
          bucket = [];
          aliasesByDoc.set(lid, bucket);
        }
        if (bucket.length < 4) bucket.push(cardText);
      }
    }
    const out = new Map<string, string>();
    for (const [lid, vals] of aliasesByDoc.entries()) {
      out.set(lid, vals.join("\n").slice(0, 1200));
    }
    this.wikiAliasesByDoc = out;
    return out;
  }

  resolveChunkJevContext(meta: ChunkMeta): string {
    const docMeta = this.docs.get(meta.doc_id);
    if (!docMeta) return "";
    let spans = this.docSpansCache.get(meta.doc_id);
    if (spans === undefined) {
      const parsedSpans: Array<[number, number, string]> = [];
      const rawSpans = docMeta.native_metadata.stage1_section_spans_json;
      let spanObjs: unknown = null;
      if (typeof rawSpans === "string" && rawSpans.trim()) {
        try {
          spanObjs = JSON.parse(rawSpans);
        } catch {
          spanObjs = null;
        }
      } else if (Array.isArray(rawSpans)) {
        spanObjs = rawSpans;
      }
      if (Array.isArray(spanObjs)) {
        for (const item of spanObjs) {
          if (!item || typeof item !== "object") continue;
          const rec = item as Record<string, unknown>;
          const sb = Number(rec.start_byte ?? 0);
          const eb = Number(rec.end_byte ?? 0);
          const ctx = String(rec.context_line ?? "").trim();
          if (Number.isFinite(sb) && Number.isFinite(eb) && eb >= sb && ctx) {
            parsedSpans.push([Math.trunc(sb), Math.trunc(eb), ctx]);
          }
        }
      }
      spans = parsedSpans;
      this.docSpansCache.set(meta.doc_id, spans);
    }
    if (spans.length > 0) {
      let bestCtx = "";
      let bestOverlap = 0;
      for (const [sb, eb, ctx] of spans) {
        const overlap = Math.min(meta.end_byte, eb) - Math.max(meta.start_byte, sb);
        if (overlap > bestOverlap) {
          bestOverlap = overlap;
          bestCtx = ctx;
        }
      }
      if (bestOverlap > 0 && bestCtx) return bestCtx;
      const mid = meta.start_byte + Math.max(0, Math.floor((meta.end_byte - meta.start_byte) / 2));
      for (const [sb, eb, ctx] of spans) {
        if (sb <= mid && mid < eb) return ctx;
      }
    }
    const sourceType = String(docMeta.native_metadata.source_type ?? "");
    if (docMeta.chunk_ords.length > 1 && sourceType !== "slack") {
      return "";
    }
    return String(docMeta.native_metadata.stage1_context_line ?? "").trim();
  }

  close(): void {
    try {
      this.bm25Col?.closeSync();
    } catch {
      // ignore
    }
    this.bm25Col = null;
    try {
      this.sparseCol?.closeSync();
    } catch {
      // ignore
    }
    this.sparseCol = null;
    try {
      this.sparseInv?.close();
    } catch {
      // ignore
    }
    this.sparseInv = null;
    try {
      this.denseCol?.closeSync();
    } catch {
      // ignore
    }
    this.denseCol = null;
    this.denseProfile = null;
    if (this.rawFd !== null) {
      try {
        fs.closeSync(this.rawFd);
      } catch {
        // ignore
      }
      this.rawFd = null;
    }
    if (this.termStatsConn !== null) {
      try {
        this.termStatsConn.close();
      } catch {
        // ignore
      }
      this.termStatsConn = null;
    }
    this.chunkTokensCache.clear();
    this.docSpansCache.clear();
    this.wikiAliasesByDoc = null;
  }
}

// ============================================================================
// TermStats SQLite Helpers (`storage/sidecar.py` + `search_daemon.py`)
// ============================================================================

export function readTermStatsMeta(conn: DatabaseSync): Record<string, number> {
  const out: Record<string, number> = {};
  const stmt = conn.prepare("SELECT key, value FROM meta");
  stmt.setReturnArrays(true);
  for (const row of stmt.iterate() as IterableIterator<[string, string | number]>) {
    out[String(row[0])] = Number(row[1]);
  }
  return out;
}

export function dfBodyMap(conn: DatabaseSync, terms: readonly string[]): Record<string, number> {
  const wanted = Array.from(new Set(terms));
  const found: Record<string, number> = {};
  for (let start = 0; start < wanted.length; start += 500) {
    const part = wanted.slice(start, start + 500);
    const ph = part.map(() => "?").join(",");
    const stmt = conn.prepare(`SELECT term, df_body FROM term WHERE term IN (${ph})`);
    stmt.setReturnArrays(true);
    for (const row of stmt.all(...part) as Array<[string, number]>) {
      found[String(row[0])] = Number(row[1]);
    }
  }
  const out: Record<string, number> = {};
  for (const t of wanted) {
    out[t] = found[t] ?? 0;
  }
  return out;
}

export function sqlPhraseBodyCandidates(
  conn: DatabaseSync,
  toks: readonly string[],
  dfMap?: Record<string, number>,
): number[] {
  const uniq = Array.from(new Set(toks));
  if (uniq.length === 0) return [];
  const localDf = dfMap ?? dfBodyMap(conn, uniq);
  if (uniq.some((t) => (localDf[t] ?? 0) === 0)) return [];
  const ordered = [...uniq].sort((a, b) => {
    const da = localDf[a] ?? 0;
    const db = localDf[b] ?? 0;
    if (da !== db) return da - db;
    return a < b ? -1 : a > b ? 1 : 0;
  });
  if (ordered.length === 1) {
    const stmt = conn.prepare("SELECT chunk_ord FROM tf WHERE term = ? AND tf_body > 0");
    stmt.setReturnArrays(true);
    return (stmt.all(ordered[0]!) as Array<[number]>).map((r) => Number(r[0]));
  }
  const existsSql = ordered
    .slice(1)
    .map(
      () =>
        "EXISTS (SELECT 1 FROM tf b WHERE b.chunk_ord = a.chunk_ord AND b.term = ? AND b.tf_body > 0)",
    )
    .join(" AND ");
  const stmt = conn.prepare(
    `SELECT a.chunk_ord FROM tf a WHERE a.term = ? AND a.tf_body > 0 AND ${existsSql}`,
  );
  stmt.setReturnArrays(true);
  return (stmt.all(...ordered) as Array<[number]>).map((r) => Number(r[0]));
}

export function sqlPhraseBodyCountCapped(
  conn: DatabaseSync,
  toks: readonly string[],
  limit: number,
  dfMap: Record<string, number>,
): number {
  const uniq = Array.from(new Set(toks));
  if (uniq.length === 0 || uniq.some((t) => (dfMap[t] ?? 0) === 0)) return 0;
  const ordered = [...uniq].sort((a, b) => {
    const da = dfMap[a] ?? 0;
    const db = dfMap[b] ?? 0;
    if (da !== db) return da - db;
    return a < b ? -1 : a > b ? 1 : 0;
  });
  if (ordered.length === 1) {
    return Math.min(dfMap[ordered[0]!] ?? 0, limit + 1);
  }
  const existsSql = ordered
    .slice(1)
    .map(
      () =>
        "EXISTS (SELECT 1 FROM tf b WHERE b.chunk_ord = a.chunk_ord AND b.term = ? AND b.tf_body > 0)",
    )
    .join(" AND ");
  const stmt = conn.prepare(
    `SELECT COUNT(*) FROM (SELECT 1 FROM tf a WHERE a.term = ? AND a.tf_body > 0 AND ${existsSql} LIMIT ?)`,
  );
  stmt.setReturnArrays(true);
  const row = stmt.get(...ordered, limit + 1) as [number] | undefined;
  return row ? Number(row[0]) : 0;
}

export function bodyOrds(conn: DatabaseSync, term: string): number[] {
  const stmt = conn.prepare("SELECT chunk_ord FROM tf WHERE term = ? AND tf_body > 0 ORDER BY chunk_ord");
  stmt.setReturnArrays(true);
  return (stmt.all(term) as Array<[number]>).map((r) => Number(r[0]));
}

export function bodyCandidatesSmall(conn: DatabaseSync, phrase: readonly string[]): number[] {
  let candidates: number[] | null = null;
  for (const term of Array.from(new Set(phrase))) {
    const found = bodyOrds(conn, term);
    if (found.length === 0) return [];
    candidates = candidates === null ? found : intersectSorted([candidates, found]);
    if (candidates.length === 0) return [];
  }
  return candidates ?? [];
}

// ============================================================================
// KWIC Preview Snippet Builder
// ============================================================================

function alignUtf8Preview(rawBytes: Buffer, maxBytes = 280): { text: string; truncated: boolean } {
  const truncated = rawBytes.byteLength > maxBytes;
  if (!truncated) {
    return { text: rawBytes.toString("utf-8"), truncated: false };
  }
  let end = maxBytes;
  while (end > 0 && (rawBytes[end]! & 0b1100_0000) === 0b1000_0000) {
    end -= 1;
  }
  return { text: rawBytes.subarray(0, end).toString("utf-8"), truncated: true };
}

function highlightPreviewTerms(snippet: string, terms: readonly string[]): string {
  if (!snippet || terms.length === 0) return snippet;
  const sortedTerms = Array.from(new Set(terms.filter((t) => t.length >= 2))).sort(
    (a, b) => b.length - a.length,
  );
  if (sortedTerms.length === 0) return snippet;
  const pat = new RegExp(
    sortedTerms
      .slice(0, 6)
      .map((t) => escapeRegExp(t))
      .join("|"),
    "gi",
  );
  const outParts: string[] = [];
  let last = 0;
  let matchedCount = 0;
  for (const m of snippet.matchAll(pat)) {
    const start = m.index ?? 0;
    if (start < last) continue;
    outParts.push(snippet.slice(last, start));
    outParts.push(`<<MATCH>>${m[0]}<</MATCH>>`);
    last = start + m[0].length;
    matchedCount++;
    if (matchedCount >= 6) break;
  }
  outParts.push(snippet.slice(last));
  return outParts.join("");
}

function snapKwicBounds(normText: string, rawStart: number, rawEnd: number): [number, number] {
  let s = Math.max(0, rawStart);
  let e = Math.min(normText.length, rawEnd);
  if (s > 0) {
    const prevSp = normText.lastIndexOf(" ", s);
    if (prevSp >= 0 && s - prevSp <= 18) s = prevSp + 1;
    else if (s < 16) s = 0;
  }
  if (e < normText.length) {
    const nextSp = normText.indexOf(" ", e);
    if (nextSp >= 0 && nextSp - e <= 18) e = nextSp;
    else if (normText.length - e <= 16) e = normText.length;
  }
  return [s, e];
}

export function buildPreviewSnippet(
  handle: SnapshotHandle,
  meta: ChunkMeta,
  anchors: readonly string[],
  queryTerms: readonly string[] = [],
): string {
  const fullText = handle.readChunkText(meta);
  const normText = fullText.trim().split(/\s+/).filter(Boolean).join(" ");
  if (!normText) return "";

  const candTerms: string[] = [];
  const seenLower = new Set<string>();
  const stripEdgeRe = /^["'.,:;!?()[\]{}]+|["'.,:;!?()[\]{}]+$/g;
  for (const rawT of [...anchors, ...queryTerms]) {
    const cleaned = String(rawT ?? "").trim().replace(stripEdgeRe, "");
    const low = cleaned.toLowerCase();
    if (low.length < 2 || KWIC_STOPWORDS.has(low) || seenLower.has(low)) continue;
    seenLower.add(low);
    candTerms.push(cleaned);
  }

  candTerms.sort((a, b) => {
    const aDig = /\d/.test(a) ? 0 : 1;
    const bDig = /\d/.test(b) ? 0 : 1;
    if (aDig !== bDig) return aDig - bDig;
    const aUp = /[A-Z]/.test(a) ? 0 : 1;
    const bUp = /[A-Z]/.test(b) ? 0 : 1;
    if (aUp !== bUp) return aUp - bUp;
    const aSp = a.includes(" ") ? 0 : 1;
    const bSp = b.includes(" ") ? 0 : 1;
    if (aSp !== bSp) return aSp - bSp;
    return b.length - a.length;
  });

  if (normText.length <= 512) {
    return highlightPreviewTerms(normText, candTerms.slice(0, 6));
  }

  const windows: Array<[number, number, string]> = [];
  const coveredTerms = new Set<string>();
  for (const term of candTerms.slice(0, 10)) {
    const pat = new RegExp(`(?<![\\p{L}\\p{N}_])${escapeRegExp(term)}(?![\\p{L}\\p{N}_])`, "iu");
    let m = pat.exec(normText);
    if (m === null && term.length >= 3) {
      m = new RegExp(escapeRegExp(term), "i").exec(normText);
    }
    if (m === null) continue;
    const [s, e] = snapKwicBounds(normText, m.index - 42, m.index + m[0].length + 48);
    if (windows.some(([ws, we]) => s >= ws - 12 && e <= we + 12)) {
      coveredTerms.add(term);
      continue;
    }
    windows.push([s, e, term]);
    coveredTerms.add(term);
    if (windows.length >= 4) break;
  }

  if (windows.length === 0) {
    const raw = handle.readBytes(
      meta.raw_bin_offset + meta.start_byte,
      Math.min(Math.max(0, meta.end_byte - meta.start_byte), 560),
    );
    const { text: prefix, truncated } = alignUtf8Preview(raw, 480);
    let snippet = prefix.trim().split(/\s+/).filter(Boolean).join(" ");
    if (truncated || meta.end_byte - meta.start_byte > raw.byteLength) {
      snippet = `${snippet} ...`;
    }
    return highlightPreviewTerms(snippet, candTerms.slice(0, 3));
  }

  windows.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const merged: Array<[number, number]> = [];
  for (const [s, e] of windows) {
    if (merged.length > 0 && s <= merged[merged.length - 1]![1] + 24) {
      merged[merged.length - 1]![1] = Math.max(merged[merged.length - 1]![1], e);
    } else {
      merged.push([s, e]);
    }
  }

  if (merged[0]![0] > 75 && merged.length <= 3) {
    const [leadS, leadE] = snapKwicBounds(normText, 0, 52);
    if (leadE < merged[0]![0] - 12) {
      merged.unshift([leadS, leadE]);
    }
  }

  const parts: string[] = [];
  merged.forEach(([s, e], idx) => {
    let frag = normText.slice(s, e).trim();
    if (!frag) return;
    if (idx === 0 && s > 0) frag = `... ${frag}`;
    parts.push(frag);
  });
  let snippet = parts.join(" ... ");
  if (merged[merged.length - 1]![1] < normText.length) {
    snippet = `${snippet} ...`;
  }
  if (snippet.length > 512) {
    const head = snippet.slice(0, 507);
    const sp = head.lastIndexOf(" ");
    snippet = `${sp >= 0 ? head.slice(0, sp) : head} ...`;
  }
  const hlTerms = Array.from(new Set([...coveredTerms, ...candTerms.slice(0, 6)]));
  return highlightPreviewTerms(snippet, hlTerms);
}
