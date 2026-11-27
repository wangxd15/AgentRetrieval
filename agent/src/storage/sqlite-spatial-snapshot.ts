/**
 * Module 1: 6-Table SQLite WAL Spatial Snapshot Store + Positional `raw_utf8.bin` Pread Reader
 *
 * Persists normalized corpora processed by `indexDocumentToSpatialRecords()` into immutable,
 * `corpus_version`-scoped snapshots:
 *   `<snapshotsRootDir>/<benchmarkId>/<corpusVersion>/{spatial.sqlite, raw_utf8.bin, manifest.json}`
 * with an atomic `<benchmarkId>/current -> <corpusVersion>` relative symlink.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { DatabaseSync, type StatementSync } from "node:sqlite";
import {
  CorpusSnapshotManifestSchema,
  type CorpusSnapshotManifest,
  type DocTreeNode,
  NormalizedCorpusDocSchema,
  type NormalizedCorpusDoc,
  type ReadReceipt,
  type SpatialChunk,
  validateContract,
} from "../contracts/core-schemas.ts";
import {
  buildRelatedTitleCatalog,
  executeReadByteWindowWithAccessor,
  executeReadNodeWithAccessor,
  extractMetadataLinkHints,
  extractStage1DocNavigationInfo,
  findRelatedDocumentHintsFromCatalog,
  formatSectionOutline,
  indexDocumentToSpatialRecords,
  inferStructuralThreadNeighbors,
  type KgEventQueryFilter,
  type KgEventRecord,
  type ReadNodeRequest,
  type ReadNodeResult,
  type RelatedDocumentHint,
  type RelatedTitleCatalog,
  type SpatialSliceAccessor,
  type SpatialStore,
  type Stage1DocNavigationInfo,
  verifyByteCitationWithLookup,
  verifyReceiptRecord,
} from "./byte-tree-store.ts";

// ============================================================================
// 1. Public Types & Constants
// ============================================================================

export type { KgEventQueryFilter, KgEventRecord };

export const SNAPSHOT_SQLITE_TABLES = [
  "documents",
  "doc_tree_nodes",
  "spatial_chunks",
  "chunk_term_stats",
  "entity_mentions",
  "kg_events",
  "read_receipt_audit",
] as const;

export interface BuildSpatialSnapshotOptions {
  benchmarkId: string;
  jsonlPath: string;
  snapshotsRootDir: string;
  corpusVersion?: string;
  corpusVersionPrefix?: string;
  maxChunkBytes?: number;
  chunkOverlapBytes?: number;
  allowedDocIds?: ReadonlySet<string>;
  updateCurrentSymlink?: boolean;
}

export interface BuildSpatialSnapshotResult {
  benchmark_id: string;
  corpus_version: string;
  snapshot_dir: string;
  sqlite_path: string;
  raw_bin_path: string;
  manifest_path: string;
  doc_count: number;
  node_count: number;
  chunk_count: number;
  raw_bin_bytes: number;
  sqlite_bytes: number;
  duration_ms: number;
  manifest: CorpusSnapshotManifest;
  manifest_valid: boolean;
}

export interface EntityMentionInput {
  doc_id: string;
  chunk_id: string;
  entity_text: string;
  entity_label: string;
  start_byte: number;
  end_byte: number;
  confidence: number;
  source_engine: string;
}

export interface StoredDocumentMeta {
  doc_id: string;
  corpus_version: string;
  benchmark_id: string;
  doc_version: string;
  source_uri: string;
  doc_type: NormalizedCorpusDoc["doc_type"];
  title: string;
  raw_bin_offset: number;
  raw_byte_length: number;
  root_node_id: string;
  native_metadata: Record<string, unknown>;
  created_at: string;
}

// ============================================================================
// 2. DDL Schema (6 Tables + Indexes)
// ============================================================================

function initializeSpatialSqliteSchema(db: DatabaseSync): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS documents (
      doc_id TEXT PRIMARY KEY,
      corpus_version TEXT NOT NULL,
      benchmark_id TEXT NOT NULL,
      doc_version TEXT NOT NULL,
      source_uri TEXT NOT NULL,
      doc_type TEXT NOT NULL,
      title TEXT NOT NULL,
      raw_bin_offset INTEGER NOT NULL,
      raw_byte_length INTEGER NOT NULL,
      root_node_id TEXT NOT NULL,
      native_metadata_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS doc_tree_nodes (
      node_id TEXT PRIMARY KEY,
      corpus_version TEXT NOT NULL,
      doc_id TEXT NOT NULL,
      doc_version TEXT NOT NULL,
      ord_in_doc INTEGER NOT NULL,
      node_type TEXT NOT NULL,
      title TEXT NOT NULL,
      heading_path TEXT NOT NULL,
      parent_node_id TEXT,
      prev_sibling_id TEXT,
      next_sibling_id TEXT,
      child_node_ids_json TEXT NOT NULL,
      child_chunk_ids_json TEXT NOT NULL,
      is_derived INTEGER NOT NULL,
      summary TEXT,
      self_intro_start_byte INTEGER NOT NULL,
      self_intro_end_byte INTEGER NOT NULL,
      subtree_start_byte INTEGER NOT NULL,
      subtree_end_byte INTEGER NOT NULL,
      metadata_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_doc_tree_nodes_doc_ord ON doc_tree_nodes (doc_id, ord_in_doc);

    CREATE TABLE IF NOT EXISTS spatial_chunks (
      chunk_id TEXT PRIMARY KEY,
      chunk_ord INTEGER NOT NULL UNIQUE,
      corpus_version TEXT NOT NULL,
      doc_id TEXT NOT NULL,
      doc_version TEXT NOT NULL,
      section_id TEXT NOT NULL,
      ord_in_section INTEGER NOT NULL,
      heading_path TEXT NOT NULL,
      start_byte INTEGER NOT NULL,
      end_byte INTEGER NOT NULL,
      indexed_text TEXT NOT NULL,
      reconstructed_table_header TEXT,
      epistemic_hint TEXT,
      prev_chunk_id TEXT,
      next_chunk_id TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_spatial_chunks_doc_ord ON spatial_chunks (doc_id, chunk_ord);
    CREATE INDEX IF NOT EXISTS idx_spatial_chunks_section ON spatial_chunks (section_id, ord_in_section);

    CREATE TABLE IF NOT EXISTS chunk_term_stats (
      chunk_id TEXT PRIMARY KEY,
      corpus_version TEXT NOT NULL,
      doc_id TEXT NOT NULL,
      body_token_length INTEGER NOT NULL,
      unique_term_count INTEGER NOT NULL,
      term_freqs_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_chunk_term_stats_doc ON chunk_term_stats (doc_id);

    CREATE TABLE IF NOT EXISTS entity_mentions (
      mention_id INTEGER PRIMARY KEY AUTOINCREMENT,
      corpus_version TEXT NOT NULL,
      doc_id TEXT NOT NULL,
      chunk_id TEXT NOT NULL,
      entity_text TEXT NOT NULL,
      entity_label TEXT NOT NULL,
      start_byte INTEGER NOT NULL,
      end_byte INTEGER NOT NULL,
      confidence REAL NOT NULL,
      source_engine TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_entity_mentions_entity ON entity_mentions (entity_text);
    CREATE INDEX IF NOT EXISTS idx_entity_mentions_chunk ON entity_mentions (chunk_id);

    CREATE TABLE IF NOT EXISTS kg_events (
      event_id TEXT PRIMARY KEY,
      corpus_version TEXT NOT NULL,
      partition_key TEXT NOT NULL,
      wiki_doc_id TEXT NOT NULL,
      entity_name TEXT NOT NULL,
      entity_type TEXT NOT NULL,
      iso_date TEXT NOT NULL,
      display_time TEXT NOT NULL,
      lifecycle_state TEXT NOT NULL,
      actor TEXT NOT NULL,
      summary TEXT NOT NULL,
      rationale TEXT NOT NULL,
      source_doc_id TEXT NOT NULL,
      start_line INTEGER NOT NULL,
      end_line INTEGER NOT NULL,
      start_byte INTEGER NOT NULL,
      end_byte INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_kg_events_partition_entity ON kg_events (partition_key, entity_name);
    CREATE INDEX IF NOT EXISTS idx_kg_events_state ON kg_events (lifecycle_state);
    CREATE INDEX IF NOT EXISTS idx_kg_events_date ON kg_events (iso_date);
    CREATE INDEX IF NOT EXISTS idx_kg_events_source_doc ON kg_events (source_doc_id);

    CREATE TABLE IF NOT EXISTS read_receipt_audit (
      receipt_id TEXT PRIMARY KEY,
      corpus_version TEXT NOT NULL,
      doc_id TEXT NOT NULL,
      doc_version TEXT NOT NULL,
      section_id TEXT,
      read_scope TEXT NOT NULL,
      actual_read_ranges_json TEXT NOT NULL,
      unread_child_section_ids_json TEXT NOT NULL,
      is_truncated INTEGER NOT NULL,
      sha256_prefix TEXT NOT NULL,
      issued_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_read_receipt_doc ON read_receipt_audit (doc_id, corpus_version);
  `);
}

// ============================================================================
// 3. Streaming Snapshot Builder
// ============================================================================

function writeFullBufferSync(fd: number, buf: Buffer): void {
  let offset = 0;
  while (offset < buf.length) {
    offset += fs.writeSync(fd, buf, offset, buf.length - offset);
  }
}

/**
 * Streams a normalized JSONL corpus file into a 6-table SQLite WAL snapshot + `raw_utf8.bin`
 * with atomic directory promotion and `current` symlink switching.
 */
export async function buildSpatialSnapshotFromJsonl(
  options: BuildSpatialSnapshotOptions,
): Promise<BuildSpatialSnapshotResult> {
  const startedAt = Date.now();
  const maxChunkBytes = options.maxChunkBytes ?? 3_200;
  const chunkOverlapBytes = options.chunkOverlapBytes ?? 240;
  const benchmarkDir = path.join(options.snapshotsRootDir, options.benchmarkId);
  fs.mkdirSync(benchmarkDir, { recursive: true });

  const stagingDir = path.join(
    benchmarkDir,
    `.staging_${process.pid}_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`,
  );
  fs.mkdirSync(stagingDir, { recursive: true });

  const stagingSqlitePath = path.join(stagingDir, "spatial.sqlite");
  const stagingBinPath = path.join(stagingDir, "raw_utf8.bin");
  const placeholderVersion = options.corpusVersion ?? `snap_${options.benchmarkId}_pending`;
  const createdAt = new Date().toISOString();

  let db: DatabaseSync | undefined;
  let binFd: number | undefined;
  let inTx = false;

  try {
    db = new DatabaseSync(stagingSqlitePath);
    db.exec("PRAGMA journal_mode = WAL;");
    db.exec("PRAGMA synchronous = NORMAL;");
    db.exec("PRAGMA temp_store = MEMORY;");
    db.exec("PRAGMA foreign_keys = ON;");
    initializeSpatialSqliteSchema(db);

    binFd = fs.openSync(stagingBinPath, "w");

    const insertDocStmt = db.prepare(`
      INSERT INTO documents (
        doc_id, corpus_version, benchmark_id, doc_version, source_uri, doc_type, title,
        raw_bin_offset, raw_byte_length, root_node_id, native_metadata_json, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    const insertNodeStmt = db.prepare(`
      INSERT INTO doc_tree_nodes (
        node_id, corpus_version, doc_id, doc_version, ord_in_doc, node_type, title, heading_path,
        parent_node_id, prev_sibling_id, next_sibling_id, child_node_ids_json, child_chunk_ids_json,
        is_derived, summary, self_intro_start_byte, self_intro_end_byte,
        subtree_start_byte, subtree_end_byte, metadata_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    const insertChunkStmt = db.prepare(`
      INSERT INTO spatial_chunks (
        chunk_id, chunk_ord, corpus_version, doc_id, doc_version, section_id, ord_in_section,
        heading_path, start_byte, end_byte, indexed_text, reconstructed_table_header,
        epistemic_hint, prev_chunk_id, next_chunk_id
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    const insertStatsStmt = db.prepare(`
      INSERT INTO chunk_term_stats (
        chunk_id, corpus_version, doc_id, body_token_length, unique_term_count, term_freqs_json
      ) VALUES (?, ?, ?, ?, ?, ?)
    `);

    const insertKgEventStmt = db.prepare(`
      INSERT OR REPLACE INTO kg_events (
        event_id, corpus_version, partition_key, wiki_doc_id, entity_name, entity_type,
        iso_date, display_time, lifecycle_state, actor, summary, rationale,
        source_doc_id, start_line, end_line, start_byte, end_byte
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    const rollingDocHash = createHash("sha256");
    rollingDocHash.update(options.benchmarkId).update("\0").update(String(maxChunkBytes)).update("\0").update(String(chunkOverlapBytes));
    const vocabSample = new Set<string>();
    const vocabHasher = createHash("sha256");

    let docCount = 0;
    let nodeCount = 0;
    let chunkCount = 0;
    let rawBinOffset = 0;
    let batchDocs = 0;
    let batchBytes = 0;

    const beginBatch = () => {
      db!.exec("BEGIN");
      inTx = true;
    };
    const commitBatch = () => {
      if (inTx) {
        db!.exec("COMMIT");
        inTx = false;
      }
      batchDocs = 0;
      batchBytes = 0;
    };

    beginBatch();

    const fileStream = fs.createReadStream(options.jsonlPath, { encoding: "utf-8" });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    for await (const rawLine of rl) {
      const line = rawLine.trim();
      if (!line) continue;
      const parsed = JSON.parse(line) as unknown;
      if (!validateContract(NormalizedCorpusDocSchema, parsed)) {
        throw new Error(`Invalid NormalizedCorpusDoc in '${options.jsonlPath}' at doc index ${docCount}.`);
      }
      const doc = parsed as NormalizedCorpusDoc;
      if (options.allowedDocIds && !options.allowedDocIds.has(doc.doc_id)) {
        continue;
      }

      const stored = indexDocumentToSpatialRecords(doc, { maxChunkBytes, chunkOverlapBytes });
      rollingDocHash.update(doc.doc_id).update("\0").update(stored.docVersion).update("\0");

      if (stored.rawBuffer.length > 0) {
        writeFullBufferSync(binFd, stored.rawBuffer);
      }

      insertDocStmt.run(
        doc.doc_id,
        placeholderVersion,
        doc.benchmark_id,
        stored.docVersion,
        doc.source_uri,
        doc.doc_type,
        doc.title,
        rawBinOffset,
        stored.rawBuffer.length,
        stored.rootNodeId,
        JSON.stringify(doc.native_metadata ?? {}),
        createdAt,
      );

      for (let ordInDoc = 0; ordInDoc < stored.orderedNodeIds.length; ordInDoc += 1) {
        const nid = stored.orderedNodeIds[ordInDoc]!;
        const node = stored.nodes.get(nid)!;
        insertNodeStmt.run(
          node.node_id,
          placeholderVersion,
          node.doc_id,
          node.doc_version,
          ordInDoc,
          node.node_type,
          node.title,
          node.heading_path,
          node.parent_node_id,
          node.prev_sibling_id,
          node.next_sibling_id,
          JSON.stringify(node.child_node_ids),
          JSON.stringify(node.child_chunk_ids),
          node.is_derived ? 1 : 0,
          node.summary ?? null,
          node.self_intro_byte_range[0],
          node.self_intro_byte_range[1],
          node.full_subtree_byte_range[0],
          node.full_subtree_byte_range[1],
          JSON.stringify(node.metadata ?? {}),
        );
        nodeCount += 1;
      }

      for (const entry of stored.chunks) {
        const c = entry.chunk;
        insertChunkStmt.run(
          c.chunk_id,
          chunkCount,
          placeholderVersion,
          c.doc_id,
          c.doc_version,
          c.section_id,
          c.ord_in_section,
          c.heading_path,
          c.byte_range[0],
          c.byte_range[1],
          c.indexed_text,
          c.reconstructed_table_header ?? null,
          c.epistemic_hint ?? null,
          c.spatial_links.prev_chunk_id,
          c.spatial_links.next_chunk_id,
        );

        const freqObj: Record<string, number> = {};
        for (const [term, tf] of entry.termStats.entries()) {
          freqObj[term] = tf;
          if (!vocabSample.has(term)) {
            if (vocabSample.size < 250_000) {
              vocabSample.add(term);
            }
            vocabHasher.update(term).update("\0");
          }
        }
        insertStatsStmt.run(
          c.chunk_id,
          placeholderVersion,
          c.doc_id,
          entry.bodyTokenLength,
          entry.termStats.size,
          JSON.stringify(freqObj),
        );
        chunkCount += 1;
      }

      rawBinOffset += stored.rawBuffer.length;
      docCount += 1;
      batchDocs += 1;
      batchBytes += stored.rawBuffer.length;

      const rawKgEventsJson = (doc.native_metadata as Record<string, unknown> | undefined)?.kg_events_json;
      let parsedKgEvents: unknown[] = [];
      if (typeof rawKgEventsJson === "string" && rawKgEventsJson.trim()) {
        try {
          const parsed = JSON.parse(rawKgEventsJson) as unknown;
          if (Array.isArray(parsed)) parsedKgEvents = parsed;
        } catch {
          parsedKgEvents = [];
        }
      } else if (Array.isArray(rawKgEventsJson)) {
        parsedKgEvents = rawKgEventsJson;
      }
      for (const item of parsedKgEvents) {
        if (!item || typeof item !== "object") continue;
        const ev = item as Record<string, unknown>;
        const eventId = String(ev.event_id ?? "").trim();
        const entityName = String(ev.entity_name ?? "").trim();
        const summary = String(ev.summary ?? "").trim();
        if (!eventId || !entityName || !summary) continue;
        insertKgEventStmt.run(
          eventId,
          placeholderVersion,
          String(ev.partition_key ?? ""),
          String(ev.wiki_doc_id ?? doc.doc_id),
          entityName,
          String(ev.entity_type ?? "CONCEPT"),
          String(ev.iso_date ?? ""),
          String(ev.display_time ?? ""),
          String(ev.lifecycle_state ?? "CONFIRMED_FACT"),
          String(ev.actor ?? ""),
          summary,
          String(ev.rationale ?? ""),
          String(ev.source_doc_id ?? doc.doc_id),
          Number(ev.start_line ?? 1) || 1,
          Number(ev.end_line ?? 1) || 1,
          Number(ev.start_byte ?? 0) || 0,
          Number(ev.end_byte ?? 0) || 0,
        );
      }

      if (batchDocs >= 250 || batchBytes >= 16 * 1024 * 1024) {
        commitBatch();
        beginBatch();
      }
    }

    commitBatch();

    const digestHex = rollingDocHash.digest("hex").slice(0, 10);
    const customPrefix = options.corpusVersionPrefix?.trim();
    const versionPrefix = customPrefix
      ? customPrefix.includes(options.benchmarkId)
        ? customPrefix
        : `snap_${options.benchmarkId}_${customPrefix.replace(/^snap_?/, "")}`
      : `snap_${options.benchmarkId}`;
    const finalCorpusVersion = options.corpusVersion ?? `${versionPrefix}_${digestHex}`;

    if (finalCorpusVersion !== placeholderVersion) {
      db.exec("BEGIN");
      inTx = true;
      db.prepare("UPDATE documents SET corpus_version = ?").run(finalCorpusVersion);
      db.prepare("UPDATE doc_tree_nodes SET corpus_version = ?").run(finalCorpusVersion);
      db.prepare("UPDATE spatial_chunks SET corpus_version = ?").run(finalCorpusVersion);
      db.prepare("UPDATE chunk_term_stats SET corpus_version = ?").run(finalCorpusVersion);
      db.prepare("UPDATE kg_events SET corpus_version = ?").run(finalCorpusVersion);
      db.exec("COMMIT");
      inTx = false;
    }

    db.exec("PRAGMA wal_checkpoint(TRUNCATE);");
    db.close();
    db = undefined;
    fs.closeSync(binFd);
    binFd = undefined;

    const vocabChecksum =
      vocabSample.size < 250_000
        ? createHash("sha256").update([...vocabSample].sort().join(",")).digest("hex").slice(0, 12)
        : vocabHasher.digest("hex").slice(0, 12);

    const manifest: CorpusSnapshotManifest = {
      corpus_version: finalCorpusVersion,
      created_at: createdAt,
      sqlite_db_relpath: `snapshots/${options.benchmarkId}/${finalCorpusVersion}/spatial.sqlite`,
      active_lexical_profiles: {
        statistical_bm25_v1: {
          zvec_index_relpath: `snapshots/${options.benchmarkId}/${finalCorpusVersion}/bm25.zvec`,
          model_or_tokenizer_id: "bilingual_ascii_cjk_bigram_v1",
          vocab_checksum: vocabChecksum,
          ready: true,
        },
        neural_sparse_opensearch_v1: {
          zvec_index_relpath: `snapshots/${options.benchmarkId}/${finalCorpusVersion}/neural_sparse.zvec`,
          model_or_tokenizer_id: "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1",
          vocab_checksum: "pluggable_provider",
          ready: false,
        },
      },
      doc_count: docCount,
      chunk_count: chunkCount,
    };

    const manifestValid = validateContract(CorpusSnapshotManifestSchema, manifest);
    if (!manifestValid) {
      throw new Error("Generated CorpusSnapshotManifest failed TypeBox schema validation.");
    }

    const stagingManifestPath = path.join(stagingDir, "manifest.json");
    fs.writeFileSync(stagingManifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf-8");

    const finalDir = path.join(benchmarkDir, finalCorpusVersion);
    if (fs.existsSync(finalDir)) {
      fs.rmSync(finalDir, { recursive: true, force: true });
    }
    fs.renameSync(stagingDir, finalDir);

    if (options.updateCurrentSymlink !== false) {
      const tmpLink = path.join(
        benchmarkDir,
        `.current_tmp_${process.pid}_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`,
      );
      fs.symlinkSync(finalCorpusVersion, tmpLink, "dir");
      fs.renameSync(tmpLink, path.join(benchmarkDir, "current"));
    }

    const sqlitePath = path.join(finalDir, "spatial.sqlite");
    const rawBinPath = path.join(finalDir, "raw_utf8.bin");
    const manifestPath = path.join(finalDir, "manifest.json");

    return {
      benchmark_id: options.benchmarkId,
      corpus_version: finalCorpusVersion,
      snapshot_dir: finalDir,
      sqlite_path: sqlitePath,
      raw_bin_path: rawBinPath,
      manifest_path: manifestPath,
      doc_count: docCount,
      node_count: nodeCount,
      chunk_count: chunkCount,
      raw_bin_bytes: rawBinOffset,
      sqlite_bytes: fs.statSync(sqlitePath).size,
      duration_ms: Date.now() - startedAt,
      manifest,
      manifest_valid: manifestValid,
    };
  } catch (err) {
    try {
      if (inTx && db) {
        db.exec("ROLLBACK");
      }
    } catch {
      // Ignore rollback failures during teardown
    }
    try {
      db?.close();
    } catch {
      // Ignore DB close errors
    }
    try {
      if (binFd !== undefined) {
        fs.closeSync(binFd);
      }
    } catch {
      // Ignore FD close errors
    }
    fs.rmSync(stagingDir, { recursive: true, force: true });
    throw err;
  }
}

// ============================================================================
// 4. SQLite WAL + `raw_utf8.bin` Pread Spatial Store Implementation
// ============================================================================

interface RawDocRow {
  doc_id: string;
  corpus_version: string;
  benchmark_id: string;
  doc_version: string;
  source_uri: string;
  doc_type: NormalizedCorpusDoc["doc_type"];
  title: string;
  raw_bin_offset: number;
  raw_byte_length: number;
  root_node_id: string;
  native_metadata_json: string;
  created_at: string;
}

interface RawNodeRow {
  node_id: string;
  corpus_version: string;
  doc_id: string;
  doc_version: string;
  ord_in_doc: number;
  node_type: DocTreeNode["node_type"];
  title: string;
  heading_path: string;
  parent_node_id: string | null;
  prev_sibling_id: string | null;
  next_sibling_id: string | null;
  child_node_ids_json: string;
  child_chunk_ids_json: string;
  is_derived: number;
  summary: string | null;
  self_intro_start_byte: number;
  self_intro_end_byte: number;
  subtree_start_byte: number;
  subtree_end_byte: number;
  metadata_json: string;
}

interface RawChunkRow {
  chunk_id: string;
  chunk_ord: number;
  corpus_version: string;
  doc_id: string;
  doc_version: string;
  section_id: string;
  ord_in_section: number;
  heading_path: string;
  start_byte: number;
  end_byte: number;
  indexed_text: string;
  reconstructed_table_header: string | null;
  epistemic_hint: SpatialChunk["epistemic_hint"] | null;
  prev_chunk_id: string | null;
  next_chunk_id: string | null;
}

interface RawReceiptRow {
  receipt_id: string;
  corpus_version: string;
  doc_id: string;
  doc_version: string;
  section_id: string | null;
  read_scope: ReadReceipt["read_scope"];
  actual_read_ranges_json: string;
  unread_child_section_ids_json: string;
  is_truncated: number;
  sha256_prefix: string;
  issued_at: string;
}

function rowToDocTreeNode(row: RawNodeRow): DocTreeNode {
  return {
    node_id: row.node_id,
    doc_id: row.doc_id,
    doc_version: row.doc_version,
    node_type: row.node_type,
    title: row.title,
    heading_path: row.heading_path,
    parent_node_id: row.parent_node_id,
    prev_sibling_id: row.prev_sibling_id,
    next_sibling_id: row.next_sibling_id,
    child_node_ids: JSON.parse(row.child_node_ids_json) as string[],
    child_chunk_ids: JSON.parse(row.child_chunk_ids_json) as string[],
    is_derived: Boolean(row.is_derived),
    ...(row.summary !== null ? { summary: row.summary } : {}),
    self_intro_byte_range: [row.self_intro_start_byte, row.self_intro_end_byte],
    full_subtree_byte_range: [row.subtree_start_byte, row.subtree_end_byte],
    metadata: JSON.parse(row.metadata_json) as Record<string, unknown>,
  };
}

function rowToReadReceipt(row: RawReceiptRow): ReadReceipt {
  return {
    receipt_id: row.receipt_id,
    corpus_version: row.corpus_version,
    doc_id: row.doc_id,
    doc_version: row.doc_version,
    ...(row.section_id !== null ? { section_id: row.section_id } : {}),
    read_scope: row.read_scope,
    actual_read_ranges: JSON.parse(row.actual_read_ranges_json) as Array<[number, number]>,
    unread_child_section_ids: JSON.parse(row.unread_child_section_ids_json) as string[],
    is_truncated: Boolean(row.is_truncated),
    sha256_prefix: row.sha256_prefix,
  };
}

export class SqliteSpatialSnapshotStore implements SpatialStore {
  readonly snapshotDir: string;
  readonly corpusVersion: string;
  readonly readOnly: boolean;

  private readonly manifest: CorpusSnapshotManifest;
  private readonly db: DatabaseSync;
  private readonly rawBinFd: number;
  private closed = false;
  private readonly readOnlyReceipts = new Map<string, ReadReceipt>();

  private readonly stmtGetDoc: StatementSync;
  private readonly stmtListDocsByPrefixRange: StatementSync;
  private readonly stmtGetNode: StatementSync;
  private readonly stmtGetNodesByDoc: StatementSync;
  private readonly stmtGetChunk: StatementSync;
  private readonly stmtGetFirstChunkOfDoc: StatementSync;
  private readonly stmtGetChunkStats: StatementSync;
  private readonly stmtGetReceipt: StatementSync;
  private readonly stmtGetReceiptsByDoc: StatementSync;
  private readonly stmtGetAllReceipts: StatementSync;
  private readonly stmtInsertReceipt?: StatementSync;
  private readonly stmtInsertMention?: StatementSync;

  constructor(
    snapshotDir: string,
    options: { expectedCorpusVersion?: string; readOnly?: boolean } = {},
  ) {
    this.snapshotDir = fs.realpathSync(snapshotDir);
    this.readOnly = Boolean(options.readOnly);

    const manifestPath = path.join(this.snapshotDir, "manifest.json");
    const parsedManifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as unknown;
    if (!validateContract(CorpusSnapshotManifestSchema, parsedManifest)) {
      throw new Error(`Invalid CorpusSnapshotManifest at '${manifestPath}'.`);
    }
    this.manifest = parsedManifest;
    this.corpusVersion = options.expectedCorpusVersion ?? this.manifest.corpus_version;

    const sqlitePath = path.join(this.snapshotDir, "spatial.sqlite");
    const rawBinPath = path.join(this.snapshotDir, "raw_utf8.bin");
    this.rawBinFd = fs.openSync(rawBinPath, "r");
    this.db = new DatabaseSync(sqlitePath, { readOnly: this.readOnly });

    if (!this.readOnly) {
      this.db.exec("PRAGMA journal_mode = WAL;");
      this.db.exec("PRAGMA synchronous = NORMAL;");
    }
    this.db.exec("PRAGMA foreign_keys = ON;");

    this.stmtGetDoc = this.db.prepare("SELECT * FROM documents WHERE doc_id = ?");
    this.stmtListDocsByPrefixRange = this.db.prepare(
      "SELECT doc_id, title FROM documents WHERE doc_id >= ? AND doc_id < ? AND title = ?",
    );
    this.stmtGetNode = this.db.prepare("SELECT * FROM doc_tree_nodes WHERE node_id = ?");
    this.stmtGetNodesByDoc = this.db.prepare(
      "SELECT * FROM doc_tree_nodes WHERE doc_id = ? ORDER BY ord_in_doc ASC",
    );
    this.stmtGetChunk = this.db.prepare("SELECT * FROM spatial_chunks WHERE chunk_id = ?");
    this.stmtGetFirstChunkOfDoc = this.db.prepare(
      "SELECT * FROM spatial_chunks WHERE doc_id = ? ORDER BY chunk_ord ASC LIMIT 1",
    );
    this.stmtGetChunkStats = this.db.prepare("SELECT * FROM chunk_term_stats WHERE chunk_id = ?");
    this.stmtGetReceipt = this.db.prepare("SELECT * FROM read_receipt_audit WHERE receipt_id = ?");
    this.stmtGetReceiptsByDoc = this.db.prepare(
      "SELECT * FROM read_receipt_audit WHERE doc_id = ? AND corpus_version = ?",
    );
    this.stmtGetAllReceipts = this.db.prepare(
      "SELECT * FROM read_receipt_audit WHERE corpus_version = ? ORDER BY rowid ASC",
    );

    if (!this.readOnly) {
      this.stmtInsertReceipt = this.db.prepare(`
        INSERT OR IGNORE INTO read_receipt_audit (
          receipt_id, corpus_version, doc_id, doc_version, section_id, read_scope,
          actual_read_ranges_json, unread_child_section_ids_json, is_truncated, sha256_prefix, issued_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);
      this.stmtInsertMention = this.db.prepare(`
        INSERT INTO entity_mentions (
          corpus_version, doc_id, chunk_id, entity_text, entity_label, start_byte, end_byte, confidence, source_engine
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);
    }
  }

  getManifest(): CorpusSnapshotManifest {
    return this.manifest;
  }

  listTables(): string[] {
    const rows = this.db
      .prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name ASC")
      .all() as Array<{ name: string }>;
    return rows.map((r) => r.name);
  }

  private cachedHasKgEvents?: boolean;

  hasKgEvents(): boolean {
    if (this.cachedHasKgEvents !== undefined) {
      return this.cachedHasKgEvents;
    }
    const hasTable = this.db
      .prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'kg_events'")
      .get();
    if (!hasTable) {
      this.cachedHasKgEvents = false;
      return false;
    }
    const hasRow = this.db.prepare("SELECT 1 FROM kg_events LIMIT 1").get();
    this.cachedHasKgEvents = Boolean(hasRow);
    return this.cachedHasKgEvents;
  }

  /**
   * Read-only structured timeline query over `kg_events` (gracefully returns `[]` on legacy 6-table snapshots).
   */
  queryKgEvents(filter: KgEventQueryFilter = {}): KgEventRecord[] {
    if (!this.hasKgEvents()) {
      return [];
    }

    const clauses: string[] = [];
    const params: Array<string | number> = [];

    if (filter.partitionKey?.trim()) {
      clauses.push("partition_key = ?");
      params.push(filter.partitionKey.trim());
    }
    if (filter.entityQuery?.trim()) {
      const needle = `%${filter.entityQuery.trim().toLowerCase()}%`;
      clauses.push("(LOWER(entity_name) LIKE ? OR LOWER(summary) LIKE ?)");
      params.push(needle, needle);
    }
    if (filter.actor?.trim()) {
      clauses.push("LOWER(actor) LIKE ?");
      params.push(`%${filter.actor.trim().toLowerCase()}%`);
    }
    if (filter.lifecycleState?.trim()) {
      clauses.push("UPPER(lifecycle_state) = ?");
      params.push(filter.lifecycleState.trim().toUpperCase());
    }
    if (filter.dateFrom?.trim()) {
      clauses.push("iso_date >= ?");
      params.push(filter.dateFrom.trim());
    }
    if (filter.dateTo?.trim()) {
      clauses.push("iso_date <= ?");
      params.push(filter.dateTo.trim());
    }

    const limit = Math.max(1, Math.min(filter.limit ?? 50, 200));
    const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
    const fetchLimit = filter.allowedDocIds ? Math.min(500, limit * 4) : limit;
    const sql = `SELECT * FROM kg_events ${whereSql} ORDER BY iso_date ASC, rowid ASC LIMIT ?`;
    const rows = this.db.prepare(sql).all(...params, fetchLimit) as unknown as KgEventRecord[];
    if (!filter.allowedDocIds) {
      return rows;
    }
    const allowed = filter.allowedDocIds;
    return rows.filter((r) => allowed.has(r.source_doc_id) || allowed.has(r.wiki_doc_id)).slice(0, limit);
  }

  getJournalMode(): string {
    const row = this.db.prepare("PRAGMA journal_mode;").get() as { journal_mode?: string } | undefined;
    return String(row?.journal_mode ?? "");
  }

  getDocumentMeta(docId: string): StoredDocumentMeta | undefined {
    const row = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    if (!row) return undefined;
    return {
      doc_id: row.doc_id,
      corpus_version: row.corpus_version,
      benchmark_id: row.benchmark_id,
      doc_version: row.doc_version,
      source_uri: row.source_uri,
      doc_type: row.doc_type,
      title: row.title,
      raw_bin_offset: row.raw_bin_offset,
      raw_byte_length: row.raw_byte_length,
      root_node_id: row.root_node_id,
      native_metadata: JSON.parse(row.native_metadata_json) as Record<string, unknown>,
      created_at: row.created_at,
    };
  }

  getDocNodes(docId: string): DocTreeNode[] {
    const rows = this.stmtGetNodesByDoc.all(docId) as unknown as RawNodeRow[];
    return rows.map(rowToDocTreeNode);
  }

  getChunk(chunkId: string): SpatialChunk | undefined {
    const row = this.stmtGetChunk.get(chunkId) as RawChunkRow | undefined;
    if (!row) return undefined;
    const docRow = this.stmtGetDoc.get(row.doc_id) as RawDocRow | undefined;
    if (!docRow) return undefined;
    return this.materializeChunkRow(row, docRow);
  }

  getChunkTermStats(chunkId: string): {
    body_token_length: number;
    unique_term_count: number;
    term_freqs: Record<string, number>;
  } | undefined {
    const row = this.stmtGetChunkStats.get(chunkId) as
      | { body_token_length: number; unique_term_count: number; term_freqs_json: string }
      | undefined;
    if (!row) return undefined;
    return {
      body_token_length: row.body_token_length,
      unique_term_count: row.unique_term_count,
      term_freqs: JSON.parse(row.term_freqs_json) as Record<string, number>,
    };
  }

  insertEntityMentions(mentions: readonly EntityMentionInput[]): number {
    if (!this.stmtInsertMention) {
      throw new Error("Cannot insert entity mentions into a read-only SqliteSpatialSnapshotStore.");
    }
    this.db.exec("BEGIN");
    try {
      for (const m of mentions) {
        this.stmtInsertMention.run(
          this.corpusVersion,
          m.doc_id,
          m.chunk_id,
          m.entity_text,
          m.entity_label,
          m.start_byte,
          m.end_byte,
          m.confidence,
          m.source_engine,
        );
      }
      this.db.exec("COMMIT");
      return mentions.length;
    } catch (err) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback failure
      }
      throw err;
    }
  }

  verifyReceipt(receiptId: string, expectedDocId?: string): { valid: boolean; receipt?: ReadReceipt; reason?: string } {
    const fromMem = this.readOnlyReceipts.get(receiptId);
    if (fromMem) {
      return verifyReceiptRecord(fromMem, this.corpusVersion, expectedDocId, receiptId);
    }
    const row = this.stmtGetReceipt.get(receiptId) as RawReceiptRow | undefined;
    const receipt = row ? rowToReadReceipt(row) : undefined;
    return verifyReceiptRecord(receipt, this.corpusVersion, expectedDocId, receiptId);
  }

  verifyByteCitationPointer(ptr: {
    doc_id: string;
    section_id: string;
    chunk_id: string;
    start_byte: number;
    end_byte: number;
  }): { valid: boolean; matching_receipt_id?: string; reason?: string } {
    const docRow = this.stmtGetDoc.get(ptr.doc_id) as RawDocRow | undefined;
    return verifyByteCitationWithLookup({
      corpusVersion: this.corpusVersion,
      ptr,
      docTotalBytes: docRow?.raw_byte_length,
      hasNode: (sid) => {
        const nodeRow = this.stmtGetNode.get(sid) as RawNodeRow | undefined;
        return Boolean(nodeRow && nodeRow.doc_id === ptr.doc_id);
      },
      getChunk: (cid) => this.getChunk(cid),
      listReceiptsForDoc: (did) => {
        const rows = this.stmtGetReceiptsByDoc.all(did, this.corpusVersion) as unknown as RawReceiptRow[];
        const dbReceipts = rows.map(rowToReadReceipt);
        for (const r of this.readOnlyReceipts.values()) {
          if (r.doc_id === did && r.corpus_version === this.corpusVersion) {
            dbReceipts.push(r);
          }
        }
        return dbReceipts;
      },
    });
  }

  getIssuedReceipts(): ReadReceipt[] {
    const rows = this.stmtGetAllReceipts.all(this.corpusVersion) as unknown as RawReceiptRow[];
    const list = rows.map(rowToReadReceipt);
    for (const r of this.readOnlyReceipts.values()) {
      if (r.corpus_version === this.corpusVersion) {
        list.push(r);
      }
    }
    return list;
  }

  /** Clear in-memory session ReadReceipts (used when reusing a read-only snapshot handle across eval sessions). */
  clearSessionReceipts(): void {
    this.readOnlyReceipts.clear();
  }

  getSectionOutline(docId: string): string[] {
    const nodes = this.getDocNodes(docId);
    if (nodes.length === 0) return [];
    const byId = new Map<string, DocTreeNode>(nodes.map((n) => [n.node_id, n]));
    return formatSectionOutline(
      nodes.map((n) => n.node_id),
      (nid) => byId.get(nid),
    );
  }

  getDocumentTitle(docId: string): string | undefined {
    const docRow = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    return docRow?.title;
  }

  getDocumentByteLength(docId: string): number | undefined {
    const docRow = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    return docRow?.raw_byte_length;
  }

  readByteRangeReadOnly(docId: string, startByte: number, endByte: number): string {
    const docRow = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    if (!docRow) return "";
    const buf = this.readRawDocSlice(
      docRow.raw_bin_offset,
      docRow.raw_byte_length,
      startByte,
      endByte,
    );
    return buf.toString("utf-8");
  }

  getDocumentStage1Info(docId: string): Stage1DocNavigationInfo | undefined {
    const docRow = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    if (!docRow) return undefined;
    let nativeMetadata: Record<string, unknown> | undefined;
    try {
      nativeMetadata = JSON.parse(docRow.native_metadata_json) as Record<string, unknown>;
    } catch {
      nativeMetadata = undefined;
    }
    const base = extractStage1DocNavigationInfo({
      docId,
      nativeMetadata,
      docExists: (id) => Boolean(this.stmtGetDoc.get(id)),
    });
    if (base?.next_in_thread_doc_id || base?.prev_in_thread_doc_id) {
      return base;
    }
    const inferred = inferStructuralThreadNeighbors({
      docId,
      title: docRow.title,
      listSamePrefixDocs: (prefix) =>
        this.stmtListDocsByPrefixRange.all(
          `${prefix}-`,
          `${prefix}.`,
          docRow.title,
        ) as Array<{ doc_id: string; title: string }>,
      docExists: (id) => Boolean(this.stmtGetDoc.get(id)),
    });
    if (!inferred) return base;
    return { ...(base ?? {}), ...inferred };
  }

  private jevScorer?: import("./byte-tree-store.ts").JevSectionScorer;
  private relatedCatalog?: RelatedTitleCatalog | null;

  setJevSectionScorer(scorer: import("./byte-tree-store.ts").JevSectionScorer | undefined): void {
    this.jevScorer = scorer;
  }

  getRelatedDocumentHints(
    docId: string,
    scopeAllowlist?: ReadonlySet<string>,
    limit = 3,
    excludeDocIds?: ReadonlySet<string>,
  ): RelatedDocumentHint[] {
    const docRow = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    if (!docRow || limit <= 0) return [];
    let nativeMetadata: Record<string, unknown> | undefined;
    try {
      nativeMetadata = JSON.parse(docRow.native_metadata_json) as Record<string, unknown>;
    } catch {
      nativeMetadata = undefined;
    }
    const explicitHints = extractMetadataLinkHints({
      docId,
      docTitle: docRow.title,
      nativeMetadata,
      scopeAllowlist,
      excludeDocIds,
      limit,
      docExists: (id) => Boolean(this.stmtGetDoc.get(id)),
    });
    if (explicitHints.length >= limit) {
      return explicitHints.slice(0, limit);
    }

    if (this.relatedCatalog === undefined) {
      if (this.manifest.doc_count > 25_000) {
        this.relatedCatalog = null;
      } else {
        const rows = this.db
          .prepare("SELECT doc_id, title FROM documents ORDER BY rowid ASC")
          .all() as Array<{ doc_id: string; title: string }>;
        this.relatedCatalog = buildRelatedTitleCatalog(rows, 25_000);
      }
    }
    if (!this.relatedCatalog) return explicitHints;

    const mergedExclude = new Set<string>(excludeDocIds ?? []);
    for (const h of explicitHints) mergedExclude.add(h.doc_id);
    const bodyText = this.readRawDocSlice(
      docRow.raw_bin_offset,
      docRow.raw_byte_length,
      0,
      Math.min(docRow.raw_byte_length, 32_768),
    ).toString("utf-8");
    const catalogHints = findRelatedDocumentHintsFromCatalog({
      catalog: this.relatedCatalog,
      docId,
      title: docRow.title,
      bodyText,
      scopeAllowlist,
      excludeDocIds: mergedExclude,
      limit: limit - explicitHints.length,
    });
    return [...explicitHints, ...catalogHints];
  }

  readNode(req: ReadNodeRequest): ReadNodeResult {
    return executeReadNodeWithAccessor({
      accessor: this.buildAccessor(req.doc_id),
      corpusVersion: this.corpusVersion,
      req,
      persistReceipt: (receipt) => this.persistReceipt(receipt),
    });
  }

  async readNodeAsync(req: ReadNodeRequest, signal?: AbortSignal): Promise<ReadNodeResult> {
    const { executeReadNodeWithAccessorAsync } = await import("./byte-tree-store.ts");
    return executeReadNodeWithAccessorAsync({
      accessor: this.buildAccessor(req.doc_id),
      corpusVersion: this.corpusVersion,
      req,
      persistReceipt: (receipt) => this.persistReceipt(receipt),
      jevScorer: this.jevScorer,
      signal,
    });
  }

  readByteWindow(docId: string, offsetOneBased = 1, limitBytes = 4_096): ReturnType<SpatialStore["readByteWindow"]> {
    return executeReadByteWindowWithAccessor({
      accessor: this.buildAccessor(docId),
      corpusVersion: this.corpusVersion,
      offsetOneBased,
      limitBytes,
      persistReceipt: (receipt) => this.persistReceipt(receipt),
    });
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.db.close();
    } finally {
      fs.closeSync(this.rawBinFd);
    }
  }

  // --------------------------------------------------------------------------
  // Internal Positional Pread & Row Hydration
  // --------------------------------------------------------------------------

  private readRawDocSlice(rawBinOffset: number, rawByteLength: number, startByte: number, endByte: number): Buffer {
    const clampedStart = Math.max(0, Math.min(startByte, rawByteLength));
    const clampedEnd = Math.max(clampedStart, Math.min(endByte, rawByteLength));
    const len = clampedEnd - clampedStart;
    if (len <= 0) return Buffer.alloc(0);

    const buf = Buffer.allocUnsafe(len);
    let totalRead = 0;
    while (totalRead < len) {
      const n = fs.readSync(
        this.rawBinFd,
        buf,
        totalRead,
        len - totalRead,
        rawBinOffset + clampedStart + totalRead,
      );
      if (n <= 0) break;
      totalRead += n;
    }
    return totalRead === len ? buf : buf.subarray(0, totalRead);
  }

  private materializeChunkRow(row: RawChunkRow, docRow: RawDocRow): SpatialChunk {
    const rawUtf8Text = this.readRawDocSlice(
      docRow.raw_bin_offset,
      docRow.raw_byte_length,
      row.start_byte,
      row.end_byte,
    ).toString("utf-8");

    return {
      chunk_id: row.chunk_id,
      doc_id: row.doc_id,
      doc_version: row.doc_version,
      section_id: row.section_id,
      ord_in_section: row.ord_in_section,
      heading_path: row.heading_path,
      raw_utf8_text: rawUtf8Text,
      indexed_text: row.indexed_text,
      ...(row.reconstructed_table_header !== null
        ? { reconstructed_table_header: row.reconstructed_table_header }
        : {}),
      byte_range: [row.start_byte, row.end_byte],
      ...(row.epistemic_hint !== null ? { epistemic_hint: row.epistemic_hint } : {}),
      spatial_links: {
        prev_chunk_id: row.prev_chunk_id,
        next_chunk_id: row.next_chunk_id,
        section_node_id: row.section_id,
        doc_id: row.doc_id,
      },
    };
  }

  private buildAccessor(docId: string): SpatialSliceAccessor | undefined {
    const docRow = this.stmtGetDoc.get(docId) as RawDocRow | undefined;
    if (!docRow) return undefined;

    const docNodes = this.getDocNodes(docId);
    const nodesById = new Map<string, DocTreeNode>(docNodes.map((n) => [n.node_id, n]));
    const orderedNodeIds = docNodes.map((n) => n.node_id);

    return {
      doc: { doc_id: docRow.doc_id, title: docRow.title },
      docVersion: docRow.doc_version,
      rootNodeId: docRow.root_node_id,
      totalBytes: docRow.raw_byte_length,
      orderedNodeIds,
      getNode: (nid) => nodesById.get(nid),
      getChunk: (cid) => {
        const row = this.stmtGetChunk.get(cid) as RawChunkRow | undefined;
        return row ? this.materializeChunkRow(row, docRow) : undefined;
      },
      getFirstChunk: () => {
        const row = this.stmtGetFirstChunkOfDoc.get(docId) as RawChunkRow | undefined;
        return row ? this.materializeChunkRow(row, docRow) : undefined;
      },
      readSlice: (startByte, endByte) =>
        this.readRawDocSlice(docRow.raw_bin_offset, docRow.raw_byte_length, startByte, endByte),
    };
  }

  private persistReceipt(receipt: ReadReceipt): void {
    if (!this.stmtInsertReceipt) {
      this.readOnlyReceipts.set(receipt.receipt_id, receipt);
      return;
    }
    this.stmtInsertReceipt.run(
      receipt.receipt_id,
      receipt.corpus_version,
      receipt.doc_id,
      receipt.doc_version,
      receipt.section_id ?? null,
      receipt.read_scope,
      JSON.stringify(receipt.actual_read_ranges),
      JSON.stringify(receipt.unread_child_section_ids),
      receipt.is_truncated ? 1 : 0,
      receipt.sha256_prefix,
      new Date().toISOString(),
    );
  }
}
