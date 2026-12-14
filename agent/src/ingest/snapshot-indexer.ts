/**
 * Pure TypeScript Snapshot Indexer (`ingest/snapshot-indexer.ts`).
 *
 * Replaces `src/agent_retrieval/daemon/snapshot_indexer.py` with zero Python runtime dependency.
 * Given a Stage W1.1 snapshot directory (`spatial.sqlite`, `raw_utf8.bin`, `manifest.json`),
 * atomically builds:
 * - `rg_docs/`: sharded raw document UTF-8 files (`<doc_ord // 1000>/<doc_ord>.txt`) + `doc_ords.json`
 * - `bm25.zvec`: SAG2-tokenized 2x title / 2x heading / 1x body Zvec FTS index keyed by `chunk_ord`
 * - `term_stats.sqlite`: pure-body corpus IDF/DF/TF sidecar compatible with `sidecar.py` & `rg-adapter.ts`
 * - `neural_sparse.inv`: `ARSPINV1` binary CSC/BMW inverted index encoded via `SparseDocumentEncoderBackend`
 */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  ZVecCollectionSchema,
  ZVecCreateAndOpen,
  ZVecDataType,
  ZVecIndexType,
  type ZVecCollection,
  type ZVecDocInput,
  type ZVecStatus,
} from "@zvec/zvec";
import { writeArspinvIndex } from "../retrieval/arspinv-writer.ts";
import {
  ANALYZER_VERSION,
  sag2Tokens,
  STOPWORDS_SHA256,
} from "../retrieval/sag2-analyzer.ts";
import { ensureZvecInitialized, SnapshotHandle } from "../retrieval/snapshot-handle.ts";
import {
  tryCreateNativeSparseDocEncoder,
  type SparseDocumentEncoderBackend,
  type SparseDocumentVector,
} from "../retrieval/sparse-doc-encoder.ts";
import { resolveRepoRoot } from "../shared/runtime-paths.ts";

const BM25_INSERT_BATCH = 1024;
const DEFAULT_SPARSE_BATCH_SIZE = 64;
const DEFAULT_SPARSE_MAX_LENGTH = 512;
const DEFAULT_SPARSE_TOP_K_TERMS = 256;
const AXTREE_NOISE_RE = /\b(?:live|atomic|relevant)=(?:'[^']*'|"[^"]*")\s*/g;

const TERM_STATS_SCHEMA_SQL = `
CREATE TABLE meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE chunk (
  ord INTEGER PRIMARY KEY,
  chunk_id TEXT UNIQUE NOT NULL,
  index_len INTEGER NOT NULL,
  body_len INTEGER NOT NULL
);
CREATE TABLE term (
  term TEXT PRIMARY KEY,
  df_all INTEGER NOT NULL,
  df_body INTEGER NOT NULL
);
CREATE TABLE tf (
  chunk_ord INTEGER NOT NULL,
  term TEXT NOT NULL,
  tf_all INTEGER NOT NULL,
  tf_title INTEGER NOT NULL DEFAULT 0,
  tf_heading INTEGER NOT NULL DEFAULT 0,
  tf_body INTEGER NOT NULL,
  PRIMARY KEY (chunk_ord, term)
);
`;

const TERM_STATS_LATE_INDEXES_SQL = `
CREATE INDEX IF NOT EXISTS idx_tf_term ON tf(term);
CREATE INDEX IF NOT EXISTS idx_chunk_id ON chunk(chunk_id);
`;

export interface RgDocsBuildTelemetry {
  doc_count: number;
  bytes_total: number;
  elapsed_s: number;
}

export interface Bm25BuildTelemetry {
  chunk_count: number;
  analyzer: string;
  stopwords_sha256: string;
  elapsed_s: number;
  index_bytes: number;
}

export interface TermStatsBuildTelemetry {
  n_docs: number;
  n_chunks: number;
  index_total_len: number;
  body_total_len: number;
  unique_terms: number;
  tf_rows: number;
  elapsed_s: number;
  db_bytes: number;
}

export interface SparseBuildTelemetry {
  chunk_count: number;
  vocab_size: number;
  total_nnz: number;
  total_blocks: number;
  avg_nnz: number;
  batch_size: number;
  max_length: number;
  top_k_terms: number;
  elapsed_s: number;
  inv_bytes: number;
  model_dir?: string;
}

export interface BuildSnapshotIndexesOptions {
  buildBm25?: boolean;
  buildRg?: boolean;
  buildTermStats?: boolean;
  buildSparse?: boolean;
  force?: boolean;
  sparseModelDir?: string;
  sparseEncoder?: SparseDocumentEncoderBackend;
  preferredBackend?: "auto" | "cuda" | "cpu";
  deviceId?: number;
  batchSize?: number;
  maxLength?: number;
  topKTerms?: number;
  sparseVocabSize?: number;
  repoRoot?: string;
}

export interface SnapshotIndexBuildReport {
  snapshotDir: string;
  corpusVersion: string;
  docCount: number;
  chunkCount: number;
  bm25Built: boolean;
  rgDocsBuilt: boolean;
  termStatsBuilt: boolean;
  sparseBuilt: boolean;
  bm25Telemetry: Bm25BuildTelemetry | null;
  rgTelemetry: RgDocsBuildTelemetry | null;
  termStatsTelemetry: TermStatsBuildTelemetry | null;
  sparseTelemetry: SparseBuildTelemetry | null;
}

function writeJsonAtomic(filePath: string, payload: unknown): void {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${filePath}.tmp.${process.pid}.${Date.now()}`;
  try {
    fs.writeFileSync(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, "utf-8");
    const fd = fs.openSync(tmpPath, "r");
    try {
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(tmpPath, filePath);
  } catch (err) {
    if (fs.existsSync(tmpPath)) {
      try {
        fs.unlinkSync(tmpPath);
      } catch {
        // ignore cleanup failure
      }
    }
    throw err;
  }
}

function swapDirectoryAtomic(stagingDir: string, finalDir: string): void {
  const backupDir = `${finalDir}.bak.${process.pid}.${Date.now()}`;
  let movedOldToBackup = false;
  try {
    if (fs.existsSync(finalDir)) {
      fs.renameSync(finalDir, backupDir);
      movedOldToBackup = true;
    }
    fs.renameSync(stagingDir, finalDir);
    if (movedOldToBackup && fs.existsSync(backupDir)) {
      fs.rmSync(backupDir, { recursive: true, force: true });
    }
  } catch (err) {
    if (movedOldToBackup && !fs.existsSync(finalDir) && fs.existsSync(backupDir)) {
      try {
        fs.renameSync(backupDir, finalDir);
      } catch {
        // best effort rollback
      }
    }
    throw err;
  }
}

function dirSizeBytes(targetPath: string): number {
  if (!fs.existsSync(targetPath)) return 0;
  const st = fs.statSync(targetPath);
  if (st.isFile()) return st.size;
  if (!st.isDirectory()) return 0;
  let total = 0;
  for (const entry of fs.readdirSync(targetPath, { withFileTypes: true })) {
    const full = path.join(targetPath, entry.name);
    if (entry.isDirectory()) {
      total += dirSizeBytes(full);
    } else if (entry.isFile()) {
      total += fs.statSync(full).size;
    }
  }
  return total;
}

function cleanAxtreeNoise(text: string): string {
  return text.replace(AXTREE_NOISE_RE, "");
}

function countTermFreq(tokens: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const tok of tokens) {
    counts.set(tok, (counts.get(tok) ?? 0) + 1);
  }
  return counts;
}

function extractHeadingSubpath(title: string, headingPath: string): string {
  if (!headingPath || headingPath === title) {
    return "";
  }
  const prefix = `${title} > `;
  if (headingPath.startsWith(prefix)) {
    return headingPath.slice(prefix.length);
  }
  return headingPath;
}

type Stage1SectionSpan = readonly [number, number, string];

function parseDocStage1Spans(nativeMetadata: Record<string, unknown>): {
  fallbackTerms: string;
  spans: Stage1SectionSpan[];
} {
  const rawFb = nativeMetadata.stage1_index_terms;
  const fallbackTerms = typeof rawFb === "string" && rawFb.trim() ? rawFb.trim() : "";

  const rawSpans = nativeMetadata.stage1_section_spans_json;
  let spansList: unknown = null;
  if (typeof rawSpans === "string" && rawSpans.trim()) {
    try {
      spansList = JSON.parse(rawSpans);
    } catch {
      spansList = null;
    }
  } else if (Array.isArray(rawSpans)) {
    spansList = rawSpans;
  }

  const spans: Stage1SectionSpan[] = [];
  if (Array.isArray(spansList)) {
    for (const item of spansList) {
      if (!item || typeof item !== "object" || Array.isArray(item)) continue;
      const rec = item as Record<string, unknown>;
      const sb = Number(rec.start_byte ?? 0);
      const eb = Number(rec.end_byte ?? 0);
      if (!Number.isFinite(sb) || !Number.isFinite(eb)) continue;
      const terms = typeof rec.index_terms === "string" ? rec.index_terms.trim() : "";
      if (eb >= sb && terms) {
        spans.push([Math.trunc(sb), Math.trunc(eb), terms]);
      }
    }
  }
  return { fallbackTerms, spans };
}

function resolveChunkStage1Terms(
  fallbackTerms: string,
  spans: readonly Stage1SectionSpan[],
  startByte: number,
  endByte: number,
): string {
  const sb = Math.trunc(startByte);
  const eb = Math.trunc(endByte);
  if (spans.length === 0) {
    return sb === 0 ? fallbackTerms : "";
  }
  let bestTerms = "";
  let bestOverlap = 0;
  for (const [sStart, sEnd, terms] of spans) {
    if (!terms) continue;
    const overlap = Math.min(eb, sEnd) - Math.max(sb, sStart);
    if (overlap > bestOverlap) {
      bestOverlap = overlap;
      bestTerms = terms;
    }
  }
  if (bestOverlap > 0 && bestTerms) {
    return bestTerms;
  }
  const mid = sb + Math.max(0, Math.floor((eb - sb) / 2));
  for (const [sStart, sEnd, terms] of spans) {
    if (terms && sStart <= mid && mid < sEnd) {
      return terms;
    }
  }
  for (const [, , terms] of spans) {
    if (terms) return terms;
  }
  return fallbackTerms;
}

function resolveDefaultSparseModelDir(explicitDir: string | undefined, repoRoot: string): string | undefined {
  if (explicitDir && explicitDir.trim()) {
    return path.resolve(explicitDir.trim());
  }
  const envDir = process.env.AR_SPARSE_MODEL_DIR?.trim();
  if (envDir) {
    return path.resolve(envDir);
  }
  const candidates = [
    path.join(repoRoot, "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
    path.join(repoRoot, "var", "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
  ];
  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  return candidates[0];
}

export function buildRgDocs(snapshotDir: string, handle: SnapshotHandle): RgDocsBuildTelemetry {
  const started = performance.now();
  const finalDir = path.join(snapshotDir, "rg_docs");
  const stagingDir = path.join(snapshotDir, `rg_docs.tmp.${process.pid}.${Date.now()}`);
  fs.mkdirSync(stagingDir, { recursive: true });

  let bytesTotal = 0;
  const docIds: string[] = [];
  const docTitles: string[] = [];
  const docByteLengths: number[] = [];
  try {
    let docOrd = 0;
    for (const [docId, doc] of handle.docs.entries()) {
      docIds.push(docId);
      docTitles.push(doc.title);
      docByteLengths.push(doc.raw_byte_length);
      const shardDir = path.join(stagingDir, String(Math.floor(docOrd / 1000)).padStart(4, "0"));
      fs.mkdirSync(shardDir, { recursive: true });
      const rawBuf = handle.readBytes(doc.raw_bin_offset, doc.raw_byte_length);
      const filePath = path.join(shardDir, `${docOrd}.txt`);
      fs.writeFileSync(filePath, rawBuf);
      bytesTotal += rawBuf.byteLength;
      docOrd += 1;
    }
    writeJsonAtomic(path.join(stagingDir, "doc_ords.json"), {
      doc_count: docIds.length,
      doc_ids: docIds,
      doc_titles: docTitles,
      doc_byte_lengths: docByteLengths,
    });
    swapDirectoryAtomic(stagingDir, finalDir);
  } catch (err) {
    if (fs.existsSync(stagingDir)) {
      fs.rmSync(stagingDir, { recursive: true, force: true });
    }
    throw err;
  }

  const telemetry: RgDocsBuildTelemetry = {
    doc_count: docIds.length,
    bytes_total: bytesTotal,
    elapsed_s: Number(((performance.now() - started) / 1000).toFixed(3)),
  };
  writeJsonAtomic(path.join(snapshotDir, "rg_build_telemetry.json"), telemetry);
  return telemetry;
}

export function buildBm25Index(snapshotDir: string, handle: SnapshotHandle): Bm25BuildTelemetry {
  const started = performance.now();
  ensureZvecInitialized();

  const finalDir = path.join(snapshotDir, "bm25.zvec");
  const stagingDir = path.join(snapshotDir, `bm25.zvec.tmp.${process.pid}.${Date.now()}`);
  let col: ZVecCollection | null = null;
  try {
    const schema = new ZVecCollectionSchema({
      name: "chunks_fts",
      fields: [
        {
          name: "text",
          dataType: ZVecDataType.STRING,
          nullable: false,
          indexParams: {
            indexType: ZVecIndexType.FTS,
            tokenizerName: "whitespace",
            filters: ["lowercase"],
          },
        },
        {
          name: "chunk_ord",
          dataType: ZVecDataType.INT64,
          nullable: false,
          indexParams: { indexType: ZVecIndexType.INVERT },
        },
      ],
    });
    col = ZVecCreateAndOpen(stagingDir, schema, { readOnly: false, enableMMAP: true });

    let batchDocs: ZVecDocInput[] = [];
    const flushBatch = () => {
      if (batchDocs.length === 0) return;
      const statusesRaw = col!.insertSync(batchDocs);
      const statuses: ZVecStatus[] = Array.isArray(statusesRaw) ? statusesRaw : [statusesRaw];
      for (let i = 0; i < statuses.length; i += 1) {
        const st = statuses[i]!;
        if (!st.ok) {
          throw new Error(
            `Zvec BM25 insert failed for chunk_ord=${batchDocs[i]?.id}: ${st.code} ${st.message}`,
          );
        }
      }
      batchDocs = [];
    };

    const stage1Cache = new Map<string, ReturnType<typeof parseDocStage1Spans>>();
    for (const meta of handle.chunks) {
      if (!meta) continue;
      let s1Info = stage1Cache.get(meta.doc_id);
      if (!s1Info) {
        const docMeta = handle.docs.get(meta.doc_id)?.native_metadata ?? {};
        s1Info = parseDocStage1Spans(docMeta);
        stage1Cache.set(meta.doc_id, s1Info);
      }
      const s1Raw = resolveChunkStage1Terms(
        s1Info.fallbackTerms,
        s1Info.spans,
        meta.start_byte,
        meta.end_byte,
      );
      const stage1Toks = s1Raw ? sag2Tokens(s1Raw) : [];
      const titleToks = sag2Tokens(meta.title);
      const headingSub = extractHeadingSubpath(meta.title, meta.heading_path);
      const headingToks = headingSub ? sag2Tokens(headingSub) : [];
      const bodyRaw = cleanAxtreeNoise(handle.readChunkText(meta));
      const bodyToks = sag2Tokens(bodyRaw);
      const text = [
        ...titleToks,
        ...titleToks,
        ...headingToks,
        ...headingToks,
        ...bodyToks,
        ...stage1Toks,
      ].join(" ");
      batchDocs.push({
        id: String(meta.chunk_ord),
        fields: {
          text,
          chunk_ord: meta.chunk_ord,
        },
      });
      if (batchDocs.length >= BM25_INSERT_BATCH) {
        flushBatch();
      }
    }
    flushBatch();

    col.optimizeSync();
    col.closeSync();
    col = null;

    swapDirectoryAtomic(stagingDir, finalDir);
  } catch (err) {
    if (col) {
      try {
        col.closeSync();
      } catch {
        // ignore close failure on abort
      }
    }
    if (fs.existsSync(stagingDir)) {
      fs.rmSync(stagingDir, { recursive: true, force: true });
    }
    throw err;
  }

  const telemetry: Bm25BuildTelemetry = {
    chunk_count: handle.chunks.length,
    analyzer: ANALYZER_VERSION,
    stopwords_sha256: STOPWORDS_SHA256,
    elapsed_s: Number(((performance.now() - started) / 1000).toFixed(3)),
    index_bytes: dirSizeBytes(finalDir),
  };
  writeJsonAtomic(path.join(snapshotDir, "bm25_build_telemetry.json"), telemetry);
  return telemetry;
}

export function buildTermStatsDb(
  snapshotDir: string,
  handle: SnapshotHandle,
): TermStatsBuildTelemetry {
  const started = performance.now();
  const finalPath = path.join(snapshotDir, "term_stats.sqlite");
  const stagingPath = path.join(snapshotDir, `term_stats.sqlite.tmp.${process.pid}.${Date.now()}`);
  let db: DatabaseSync | null = null;
  let indexTotalLen = 0;
  let bodyTotalLen = 0;
  let uniqueTerms = 0;
  let tfRows = 0;

  const nDocs = handle.docs.size;

  try {
    db = new DatabaseSync(stagingPath);
    db.exec("PRAGMA journal_mode = OFF;");
    db.exec("PRAGMA synchronous = OFF;");
    db.exec("PRAGMA temp_store = MEMORY;");
    db.exec(TERM_STATS_SCHEMA_SQL);

    const insertChunk = db.prepare(
      "INSERT INTO chunk (ord, chunk_id, index_len, body_len) VALUES (?, ?, ?, ?)",
    );
    const insertTf = db.prepare(
      "INSERT INTO tf (chunk_ord, term, tf_all, tf_title, tf_heading, tf_body) VALUES (?, ?, ?, ?, ?, ?)",
    );
    const upsertMeta = db.prepare(
      "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    );

    db.exec("BEGIN");
    try {
      for (const meta of handle.chunks) {
        if (!meta) continue;
        const doc = handle.docs.get(meta.doc_id);
        const isWikiCard = Boolean(
          doc && (doc.native_metadata.wiki_card_type || doc.native_metadata.doc_kind === "wiki_card"),
        );
        if (isWikiCard) {
          insertChunk.run(meta.chunk_ord, meta.chunk_id, 0, 0);
          continue;
        }

        const titleToks = sag2Tokens(meta.title);
        const headingSub = extractHeadingSubpath(meta.title, meta.heading_path);
        const headingToks = headingSub ? sag2Tokens(headingSub) : [];
        // Keep raw body tokenization (without AXTREE stripping) to match Python _build_term_stats_db
        const bodyRaw = handle.readChunkText(meta);
        const bodyToks = sag2Tokens(bodyRaw);

        const indexLen = 2 * titleToks.length + 2 * headingToks.length + bodyToks.length;
        const bodyLen = bodyToks.length;
        indexTotalLen += indexLen;
        bodyTotalLen += bodyLen;

        insertChunk.run(meta.chunk_ord, meta.chunk_id, indexLen, bodyLen);

        const titleFreq = countTermFreq(titleToks);
        const headingFreq = countTermFreq(headingToks);
        const bodyFreq = countTermFreq(bodyToks);
        const terms = new Set<string>();
        for (const t of titleFreq.keys()) terms.add(t);
        for (const t of headingFreq.keys()) terms.add(t);
        for (const t of bodyFreq.keys()) terms.add(t);
        for (const term of terms) {
          const tfTitle = titleFreq.get(term) ?? 0;
          const tfHeading = headingFreq.get(term) ?? 0;
          const tfBody = bodyFreq.get(term) ?? 0;
          const tfAll = 2 * tfTitle + 2 * tfHeading + tfBody;
          insertTf.run(meta.chunk_ord, term, tfAll, tfTitle, tfHeading, tfBody);
          tfRows += 1;
        }
      }

      const metaPairs: Array<[string, number]> = [
        ["body_total_len", bodyTotalLen],
        ["index_total_len", indexTotalLen],
        ["n_chunks", handle.chunks.length],
        ["n_docs", nDocs],
      ];
      for (const [k, v] of metaPairs) {
        upsertMeta.run(k, v);
      }

      db.exec(
        "INSERT INTO term (term, df_all, df_body) " +
          "SELECT term, COUNT(*), COALESCE(SUM(tf_body > 0), 0) FROM tf GROUP BY term",
      );
      db.exec(TERM_STATS_LATE_INDEXES_SQL);
      db.exec("COMMIT");
    } catch (err) {
      db.exec("ROLLBACK");
      throw err;
    }

    const row = db.prepare("SELECT COUNT(*) AS cnt FROM term").get() as { cnt: number };
    uniqueTerms = Number(row.cnt ?? 0);
    const check = db.prepare("PRAGMA quick_check").get() as { quick_check?: string };
    if (check.quick_check !== "ok") {
      throw new Error(`term_stats.sqlite integrity check failed: ${check.quick_check}`);
    }
    db.close();
    db = null;

    fs.renameSync(stagingPath, finalPath);
  } catch (err) {
    if (db) {
      try {
        db.close();
      } catch {
        // ignore close failure on abort
      }
    }
    if (fs.existsSync(stagingPath)) {
      try {
        fs.unlinkSync(stagingPath);
      } catch {
        // ignore cleanup failure
      }
    }
    throw err;
  }

  const dbBytes = fs.statSync(finalPath).size;
  const telemetry: TermStatsBuildTelemetry = {
    n_docs: nDocs,
    n_chunks: handle.chunks.length,
    index_total_len: indexTotalLen,
    body_total_len: bodyTotalLen,
    unique_terms: uniqueTerms,
    tf_rows: tfRows,
    elapsed_s: Number(((performance.now() - started) / 1000).toFixed(3)),
    db_bytes: dbBytes,
  };
  writeJsonAtomic(path.join(snapshotDir, "term_stats_build_telemetry.json"), telemetry);
  return telemetry;
}

export async function buildSparseIndex(
  snapshotDir: string,
  handle: SnapshotHandle,
  options: {
    sparseEncoder?: SparseDocumentEncoderBackend;
    sparseModelDir?: string;
    preferredBackend?: "auto" | "cuda" | "cpu";
    deviceId?: number;
    batchSize?: number;
    maxLength?: number;
    topKTerms?: number;
    vocabSize?: number;
    repoRoot?: string;
  } = {},
): Promise<SparseBuildTelemetry> {
  const started = performance.now();
  const repoRoot = options.repoRoot ?? resolveRepoRoot();
  const batchSize = Math.max(1, Math.trunc(options.batchSize ?? DEFAULT_SPARSE_BATCH_SIZE));
  const maxLength = Math.max(2, Math.trunc(options.maxLength ?? DEFAULT_SPARSE_MAX_LENGTH));
  const topKTerms = Math.max(1, Math.trunc(options.topKTerms ?? DEFAULT_SPARSE_TOP_K_TERMS));

  let ownedEncoder: SparseDocumentEncoderBackend | null = null;
  let encoder: SparseDocumentEncoderBackend | null = options.sparseEncoder ?? null;
  let resolvedModelDir: string | undefined = options.sparseModelDir;

  if (!encoder) {
    resolvedModelDir = resolveDefaultSparseModelDir(options.sparseModelDir, repoRoot);
    if (!resolvedModelDir || !fs.existsSync(resolvedModelDir)) {
      throw new Error(
        `Sparse model directory not found (${resolvedModelDir ?? "unset"}). Pass --sparse-model-dir <dir> or set AR_SPARSE_MODEL_DIR.`,
      );
    }
    const created = tryCreateNativeSparseDocEncoder({
      modelDir: resolvedModelDir,
      preferredBackend: options.preferredBackend ?? "auto",
      deviceId: options.deviceId,
    });
    if (!created.encoder) {
      throw new Error(
        `Cannot build neural_sparse.inv in pure TypeScript without native sparse encoder: ${created.reason ?? "unavailable"}`,
      );
    }
    encoder = created.encoder;
    ownedEncoder = created.encoder;
  }

  try {
    const numDocs = handle.chunks.length;
    const postings: SparseDocumentVector[] = new Array(numDocs);
    const texts: string[] = new Array(numDocs);
    const stage1Cache = new Map<string, ReturnType<typeof parseDocStage1Spans>>();
    for (let i = 0; i < numDocs; i += 1) {
      const meta = handle.chunks[i];
      if (!meta) {
        texts[i] = "";
        postings[i] = {};
        continue;
      }
      let s1Info = stage1Cache.get(meta.doc_id);
      if (!s1Info) {
        const docMeta = handle.docs.get(meta.doc_id)?.native_metadata ?? {};
        s1Info = parseDocStage1Spans(docMeta);
        stage1Cache.set(meta.doc_id, s1Info);
      }
      const s1Terms = resolveChunkStage1Terms(
        s1Info.fallbackTerms,
        s1Info.spans,
        meta.start_byte,
        meta.end_byte,
      );
      const cleanBody = cleanAxtreeNoise(handle.readChunkText(meta));
      const headingSub = extractHeadingSubpath(meta.title, meta.heading_path);
      let header = headingSub ? `${meta.title} | ${headingSub}` : meta.title;
      if (s1Terms) {
        header = header ? `${header}\n[Concepts: ${s1Terms}]` : `[Concepts: ${s1Terms}]`;
      }
      texts[i] = header ? `${header}\n${cleanBody}` : cleanBody;
    }

    for (let start = 0; start < numDocs; start += batchSize) {
      const end = Math.min(numDocs, start + batchSize);
      const batchTexts = texts.slice(start, end);
      const batchVecs = await encoder.encodeDocumentsBatch(batchTexts, {
        topKTerms,
        maxLength,
      });
      if (batchVecs.length !== batchTexts.length) {
        throw new Error(
          `Sparse encoder returned ${batchVecs.length} vectors for batch of ${batchTexts.length} chunks`,
        );
      }
      for (let j = 0; j < batchVecs.length; j += 1) {
        postings[start + j] = batchVecs[j] ?? {};
      }
    }

    const invPath = path.join(snapshotDir, "neural_sparse.inv");
    const invRes = writeArspinvIndex({
      outputPath: invPath,
      numDocs,
      ...(options.vocabSize !== undefined ? { vocabSize: options.vocabSize } : {}),
      postings,
    });

    const telemetry: SparseBuildTelemetry = {
      chunk_count: numDocs,
      vocab_size: invRes.vocabSize,
      total_nnz: invRes.totalNnz,
      total_blocks: invRes.totalBlocks,
      avg_nnz: Number((invRes.totalNnz / Math.max(1, numDocs)).toFixed(2)),
      batch_size: batchSize,
      max_length: maxLength,
      top_k_terms: topKTerms,
      elapsed_s: Number(((performance.now() - started) / 1000).toFixed(3)),
      inv_bytes: invRes.fileBytes,
      ...(resolvedModelDir ? { model_dir: resolvedModelDir } : {}),
    };
    writeJsonAtomic(path.join(snapshotDir, "sparse_build_telemetry.json"), telemetry);
    return telemetry;
  } finally {
    if (ownedEncoder) {
      await ownedEncoder.dispose();
    }
  }
}

function updateManifestLexicalProfiles(snapshotDir: string): void {
  const manifestPath = path.join(snapshotDir, "manifest.json");
  if (!fs.existsSync(manifestPath)) return;
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as Record<string, unknown>;
  const existingProfiles =
    manifest.active_lexical_profiles && typeof manifest.active_lexical_profiles === "object"
      ? { ...(manifest.active_lexical_profiles as Record<string, unknown>) }
      : {};

  if (fs.existsSync(path.join(snapshotDir, "bm25.zvec"))) {
    existingProfiles.statistical_bm25_v1 = {
      status: "ready",
      analyzer: ANALYZER_VERSION,
      stopwords_sha256: STOPWORDS_SHA256,
      bm25_dir: "bm25.zvec",
    };
  }
  if (fs.existsSync(path.join(snapshotDir, "neural_sparse.inv"))) {
    existingProfiles.neural_sparse_opensearch_v1 = {
      status: "ready",
      format: "arspinv1",
      inv_file: "neural_sparse.inv",
    };
  }

  manifest.active_lexical_profiles = existingProfiles;
  manifest.analyzer_version = ANALYZER_VERSION;
  manifest.stopwords_sha256 = STOPWORDS_SHA256;
  manifest.indexes_updated_at = new Date().toISOString();
  writeJsonAtomic(manifestPath, manifest);
}

/**
 * Atomically build derived lexical/sparse snapshot indexes (`bm25.zvec`, `rg_docs/`,
 * `term_stats.sqlite`, and optional `neural_sparse.inv`) inside `snapshotDir`.
 */
export async function buildSnapshotIndexes(
  snapshotDir: string,
  options: BuildSnapshotIndexesOptions = {},
): Promise<SnapshotIndexBuildReport> {
  const resolvedDir = path.resolve(fs.existsSync(snapshotDir) ? fs.realpathSync(snapshotDir) : snapshotDir);
  const buildBm25 = options.buildBm25 ?? true;
  const buildRg = options.buildRg ?? true;
  const buildTermStats = options.buildTermStats ?? (buildBm25 || buildRg);
  const buildSparse = options.buildSparse ?? false;
  const force = options.force ?? false;

  const handle = SnapshotHandle.openFromDisk(resolvedDir, { openSparse: false });
  let bm25Built = false;
  let rgDocsBuilt = false;
  let termStatsBuilt = false;
  let sparseBuilt = false;
  let bm25Telemetry: Bm25BuildTelemetry | null = null;
  let rgTelemetry: RgDocsBuildTelemetry | null = null;
  let termStatsTelemetry: TermStatsBuildTelemetry | null = null;
  let sparseTelemetry: SparseBuildTelemetry | null = null;

  try {
    if (buildRg && (force || !fs.existsSync(path.join(resolvedDir, "rg_docs", "doc_ords.json")))) {
      rgTelemetry = buildRgDocs(resolvedDir, handle);
      rgDocsBuilt = true;
    }

    if (buildBm25 && (force || !fs.existsSync(path.join(resolvedDir, "bm25.zvec")))) {
      bm25Telemetry = buildBm25Index(resolvedDir, handle);
      bm25Built = true;
    }

    if (buildTermStats && (force || !fs.existsSync(path.join(resolvedDir, "term_stats.sqlite")))) {
      termStatsTelemetry = buildTermStatsDb(resolvedDir, handle);
      termStatsBuilt = true;
    }

    if (buildSparse && (force || !fs.existsSync(path.join(resolvedDir, "neural_sparse.inv")))) {
      sparseTelemetry = await buildSparseIndex(resolvedDir, handle, {
        sparseEncoder: options.sparseEncoder,
        sparseModelDir: options.sparseModelDir,
        preferredBackend: options.preferredBackend,
        deviceId: options.deviceId,
        batchSize: options.batchSize,
        maxLength: options.maxLength,
        topKTerms: options.topKTerms,
        vocabSize: options.sparseVocabSize,
        repoRoot: options.repoRoot,
      });
      sparseBuilt = true;
    }

    if (rgDocsBuilt || bm25Built || termStatsBuilt || sparseBuilt) {
      updateManifestLexicalProfiles(resolvedDir);
    }

    return {
      snapshotDir: resolvedDir,
      corpusVersion: handle.corpusVersion,
      docCount: handle.docs.size,
      chunkCount: handle.chunks.length,
      bm25Built,
      rgDocsBuilt,
      termStatsBuilt,
      sparseBuilt,
      bm25Telemetry,
      rgTelemetry,
      termStatsTelemetry,
      sparseTelemetry,
    };
  } finally {
    handle.close();
  }
}
