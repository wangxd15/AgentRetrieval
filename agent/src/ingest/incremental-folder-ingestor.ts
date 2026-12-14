/**
 * Standalone Incremental Folder Ingestor & Collection Opener (`ingest/incremental-folder-ingestor.ts`).
 *
 * Scans local directories/files, performs fast `(mtime + size + sha256)` delta detection,
 * emits canonical `NormalizedCorpusDoc` JSONL + optional pure TypeScript 4-pass Entity-Wiki
 * compilation + byte-exact `SpatialSnapshot` (`spatial.sqlite` + `raw_utf8.bin` + `manifest.json`),
 * derived lexical/sparse indexes, and opens standalone `L2.5 RetrievalPrimitives` over any collection.
 */

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { EmbeddingProfile, EmbeddingProvider } from "../contracts/retrieval.ts";
import type { NormalizedCorpusDoc } from "../contracts/storage.ts";
import { RetrievalPrimitives } from "../primitives/retrieval-primitives.ts";
import {
  buildOrUpdateDenseZvecIndex,
  DENSE_ZVEC_DIRNAME,
  EmbeddingProfileMismatchError,
  hasDenseIndex,
  profilesCompatible,
  readDenseProfileSidecar,
  type DenseIndexChunkInput,
} from "../retrieval/dense-zvec-channel.ts";
import {
  createEmbeddingGemma2Profile,
  OpenAICompatibleEmbeddingProvider,
  resolveEmbeddingProviderFromEnv,
} from "../retrieval/embedding-provider.ts";
import { SnapshotHandle } from "../retrieval/snapshot-handle.ts";
import type { SparseDocumentEncoderBackend } from "../retrieval/sparse-doc-encoder.ts";
import { M3BridgeClient } from "../search/search-daemon-client.ts";
import { LocalSpatialZvecBackend } from "../search/local-spatial-backend.ts";
import { resolveRepoRoot } from "../shared/runtime-paths.ts";
import { ByteExactSpatialStore } from "../storage/byte-tree-store.ts";
import {
  buildSpatialSnapshotFromJsonl,
  SqliteSpatialSnapshotStore,
} from "../storage/sqlite-spatial-snapshot.ts";
import type { SpatialStore } from "../storage/types.ts";
import {
  CollectionRegistry,
  type CollectionConfig,
  type IngestFileState,
} from "./collection-registry.ts";
import {
  buildSnapshotIndexes,
  type SnapshotIndexBuildReport,
} from "./snapshot-indexer.ts";
import {
  compileWikiBenchmark,
  type CompileWikiOptions,
  type CompileWikiReport,
} from "../wiki/index.ts";

export const DEFAULT_INGEST_EXTENSIONS = new Set([
  ".md",
  ".mdx",
  ".txt",
  ".rst",
  ".tex",
  ".org",
  ".json",
  ".jsonl",
  ".yaml",
  ".yml",
  ".toml",
  ".csv",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".mjs",
  ".cjs",
  ".py",
  ".rs",
  ".go",
  ".cpp",
  ".cc",
  ".cxx",
  ".c",
  ".h",
  ".hpp",
  ".java",
  ".sh",
  ".sql",
  ".pdf",
]);

export const DEFAULT_IGNORE_DIRS = new Set([
  ".git",
  "node_modules",
  ".venv",
  "venv",
  "dist",
  "build",
  "__pycache__",
  ".next",
  ".cache",
  "target",
  ".codegraph",
]);

const DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024;

const EXT_TO_LANG: Record<string, string> = {
  ".md": "markdown",
  ".mdx": "markdown",
  ".txt": "text",
  ".rst": "rst",
  ".tex": "latex",
  ".org": "org",
  ".json": "json",
  ".jsonl": "jsonl",
  ".yaml": "yaml",
  ".yml": "yaml",
  ".toml": "toml",
  ".csv": "csv",
  ".ts": "typescript",
  ".tsx": "typescript",
  ".js": "javascript",
  ".jsx": "javascript",
  ".mjs": "javascript",
  ".cjs": "javascript",
  ".py": "python",
  ".rs": "rust",
  ".go": "go",
  ".cpp": "cpp",
  ".cc": "cpp",
  ".cxx": "cpp",
  ".c": "c",
  ".h": "c",
  ".hpp": "cpp",
  ".java": "java",
  ".sh": "shell",
  ".sql": "sql",
  ".pdf": "pdf",
};

export interface SkippedFileNotice {
  absPath: string;
  reason: string;
}

export {
  createEmbeddingGemma2Profile,
  hasDenseIndex,
  OpenAICompatibleEmbeddingProvider,
  readDenseProfileSidecar,
  resolveEmbeddingProviderFromEnv,
};

export interface IngestCollectionOptions {
  force?: boolean;
  compileWiki?: boolean;
  wiki?: Partial<CompileWikiOptions>;
  buildSparse?: boolean;
  sparseModelDir?: string;
  sparseEncoder?: SparseDocumentEncoderBackend;
  skipLexicalIndexes?: boolean;
  maxChunkBytes?: number;
  chunkOverlapBytes?: number;
  repoRoot?: string;
  dense?: {
    provider: EmbeddingProvider;
    rebuild?: boolean;
  };
  signal?: AbortSignal;
}

export interface IngestCollectionResult {
  collection: string;
  skipped: boolean;
  added: number;
  updated: number;
  unchanged: number;
  removed: number;
  docCount: number;
  chunkCount: number;
  corpusJsonlPath: string;
  snapshotDir: string;
  corpusVersion: string;
  wikiOutputDir?: string;
  wikiReport?: CompileWikiReport;
  denseIndexedCount?: number;
  denseProfile?: EmbeddingProfile;
  indexBuildReport?: SnapshotIndexBuildReport;
  skippedFiles: SkippedFileNotice[];
  durationMs: number;
}

interface DiscoveredFile {
  relPath: string;
  absPath: string;
  ext: string;
  mtimeMs: number;
  size: number;
}

function normalizeRelPath(p: string): string {
  return p.split(path.sep).join("/");
}

function normalizeExtensionsSet(exts?: ReadonlyArray<string>): Set<string> {
  if (!exts || exts.length === 0) return DEFAULT_INGEST_EXTENSIONS;
  return new Set(
    exts.map((e) => {
      const clean = e.trim().toLowerCase();
      return clean.startsWith(".") ? clean : `.${clean}`;
    }),
  );
}

function scanCollectionFiles(
  roots: ReadonlyArray<string>,
  allowedExts: ReadonlySet<string>,
  ignoreDirs: ReadonlySet<string>,
  maxFileBytes: number,
  skippedFiles: SkippedFileNotice[],
): DiscoveredFile[] {
  const discovered: DiscoveredFile[] = [];
  const multiRoot = roots.length > 1;
  const seenRel = new Set<string>();

  const walk = (absTarget: string, rootBase: string, rootIdx: number) => {
    let st: fs.Stats;
    try {
      st = fs.statSync(absTarget);
    } catch {
      skippedFiles.push({ absPath: absTarget, reason: "stat_failed" });
      return;
    }
    if (st.isDirectory()) {
      const base = path.basename(absTarget);
      if (absTarget !== rootBase && ignoreDirs.has(base)) {
        return;
      }
      const entries = fs.readdirSync(absTarget, { withFileTypes: true });
      entries.sort((a, b) => a.name.localeCompare(b.name));
      for (const ent of entries) {
        walk(path.join(absTarget, ent.name), rootBase, rootIdx);
      }
      return;
    }
    if (!st.isFile()) return;

    const ext = path.extname(absTarget).toLowerCase();
    if (!allowedExts.has(ext)) {
      return;
    }
    if (st.size > maxFileBytes) {
      skippedFiles.push({ absPath: absTarget, reason: `exceeds_max_bytes(${st.size})` });
      return;
    }
    const relInsideRoot =
      absTarget === rootBase
        ? path.basename(absTarget)
        : normalizeRelPath(path.relative(rootBase, absTarget));
    const relPath = multiRoot ? `root_${rootIdx}/${relInsideRoot}` : relInsideRoot;
    if (seenRel.has(relPath)) return;
    seenRel.add(relPath);
    discovered.push({
      relPath,
      absPath: absTarget,
      ext,
      mtimeMs: Math.trunc(st.mtimeMs),
      size: st.size,
    });
  };

  roots.forEach((rawRoot, idx) => {
    const absRoot = path.resolve(rawRoot);
    walk(absRoot, absRoot, idx);
  });

  return discovered.sort((a, b) => a.relPath.localeCompare(b.relPath));
}

function runPdftotext(pdfPath: string): Promise<{ ok: boolean; text: string; reason?: string }> {
  return new Promise((resolve) => {
    let settled = false;
    const done = (res: { ok: boolean; text: string; reason?: string }) => {
      if (settled) return;
      settled = true;
      resolve(res);
    };
    const child = spawn("pdftotext", ["-layout", pdfPath, "-"], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    const chunks: Buffer[] = [];
    child.stdout.on("data", (buf: Buffer) => chunks.push(buf));
    child.on("error", () => done({ ok: false, text: "", reason: "pdftotext_unavailable" }));
    child.on("close", (code) => {
      if (code !== 0) {
        done({ ok: false, text: "", reason: `pdftotext_exit_${code ?? "err"}` });
        return;
      }
      done({ ok: true, text: Buffer.concat(chunks).toString("utf-8") });
    });
  });
}

function extractDocumentTitle(rawText: string, relPath: string, docType: NormalizedCorpusDoc["doc_type"]): string {
  if (docType === "MARKDOWN") {
    for (const line of rawText.split(/\r?\n/, 30)) {
      const m = /^\s*#\s+(.+?)\s*$/.exec(line);
      if (m?.[1]) return m[1].trim().slice(0, 120);
    }
  }
  return path.basename(relPath);
}

function inferDocType(ext: string): NormalizedCorpusDoc["doc_type"] {
  if (ext === ".md" || ext === ".mdx") return "MARKDOWN";
  if (ext === ".json") return "JSON_DOC";
  return "FLAT_TEXT";
}

async function compileCollectionWiki(params: {
  collectionName: string;
  colDir: string;
  corpusJsonlPath: string;
  repoRoot: string;
  wikiOptions?: Partial<CompileWikiOptions>;
}): Promise<{ outputDir: string; compiledJsonlPath: string; report: CompileWikiReport }> {
  const targetWikiDir = path.join(params.colDir, "wiki");
  const report = await compileWikiBenchmark({
    benchmark: params.collectionName,
    varDir: path.join(params.colDir, ".wiki-var"),
    inputDir: params.colDir,
    sourceJsonl: params.corpusJsonlPath,
    outputDir: targetWikiDir,
    repoRoot: params.repoRoot,
    ...(params.wikiOptions ?? {}),
  });
  return {
    outputDir: targetWikiDir,
    compiledJsonlPath: path.join(targetWikiDir, "corpus.normalized.jsonl"),
    report,
  };
}

async function buildDenseForSnapshotDir(params: {
  snapshotDir: string;
  provider: EmbeddingProvider;
  rebuild?: boolean;
  signal?: AbortSignal;
}): Promise<{ indexedCount: number; denseDir: string; profile: EmbeddingProfile }> {
  const snapHandle = SnapshotHandle.openFromDisk(params.snapshotDir, { openSparse: false });
  try {
    const chunks: DenseIndexChunkInput[] = snapHandle.chunks.map((meta) => ({
      chunkOrd: meta.chunk_ord,
      chunkId: meta.chunk_id,
      docId: meta.doc_id,
      text: `${meta.title}${meta.heading_path ? ` | ${meta.heading_path}` : ""}\n${snapHandle.readChunkText(meta)}`,
    }));
    const built = await buildOrUpdateDenseZvecIndex({
      snapshotDir: params.snapshotDir,
      chunks,
      provider: params.provider,
      rebuild: params.rebuild,
      signal: params.signal,
    });
    return {
      indexedCount: built.indexedCount,
      denseDir: built.denseDir,
      profile: built.profile,
    };
  } finally {
    snapHandle.close();
  }
}

/**
 * Incrementally scan and index a registered collection into `corpus.normalized.jsonl` +
 * a byte-exact `SpatialSnapshot` (`spatial.sqlite` + `raw_utf8.bin` + `manifest.json`).
 */
export async function ingestCollection(
  registry: CollectionRegistry,
  collectionName: string,
  options: IngestCollectionOptions = {},
): Promise<IngestCollectionResult> {
  const startedAt = Date.now();
  const col = registry.getCollection(collectionName);
  if (!col) {
    throw new Error(`Unknown collection '${collectionName}'. Call addCollection first.`);
  }

  // ToolRun C0 invariant guard up front before mutating any state
  if (
    options.dense &&
    col.denseProfile &&
    !options.dense.rebuild &&
    !profilesCompatible(col.denseProfile, options.dense.provider.profile)
  ) {
    throw new EmbeddingProfileMismatchError(
      col.denseProfile,
      options.dense.provider.profile,
      `ingestCollection('${col.name}')`,
    );
  }

  const colDir = registry.getCollectionDir(col.name);
  const snapshotsRootDir = path.join(colDir, "snapshots");
  const currentSnapshotDir = path.join(snapshotsRootDir, col.name, "current");
  const corpusJsonlPath = path.join(colDir, "corpus.normalized.jsonl");
  const prevState = registry.loadIngestState(col.name);

  const allowedExts = normalizeExtensionsSet(col.extensions);
  const ignoreDirs = new Set([...DEFAULT_IGNORE_DIRS, ...(col.ignoreDirs ?? [])]);
  const maxFileBytes = col.maxFileBytes ?? DEFAULT_MAX_FILE_BYTES;
  const skippedFiles: SkippedFileNotice[] = [];

  const discovered = scanCollectionFiles(
    col.roots,
    allowedExts,
    ignoreDirs,
    maxFileBytes,
    skippedFiles,
  );

  // Load previously emitted corpus docs so unchanged files do not need re-hashing unless changed
  const prevDocsById = new Map<string, NormalizedCorpusDoc>();
  if (fs.existsSync(corpusJsonlPath)) {
    for (const line of fs.readFileSync(corpusJsonlPath, "utf-8").split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        const doc = JSON.parse(line) as NormalizedCorpusDoc;
        prevDocsById.set(doc.doc_id, doc);
      } catch {
        // Ignore malformed legacy line
      }
    }
  }

  let added = 0;
  let updated = 0;
  let unchanged = 0;
  const seenRelPaths = new Set<string>();
  const nextFilesState: Record<string, IngestFileState> = {};
  const nextDocs: NormalizedCorpusDoc[] = [];

  for (const file of discovered) {
    seenRelPaths.add(file.relPath);
    const prev = prevState.files[file.relPath];
    const docId = `${col.name}::${file.relPath}`;
    const prevDoc = prevDocsById.get(docId);

    if (
      !options.force &&
      prev &&
      prevDoc &&
      prev.mtimeMs === file.mtimeMs &&
      prev.size === file.size
    ) {
      unchanged += 1;
      nextFilesState[file.relPath] = prev;
      nextDocs.push(prevDoc);
      continue;
    }

    let rawBuf: Buffer;
    try {
      rawBuf = fs.readFileSync(file.absPath);
    } catch {
      skippedFiles.push({ absPath: file.absPath, reason: "read_failed" });
      continue;
    }

    const sha256 = createHash("sha256").update(rawBuf).digest("hex");
    if (!options.force && prev && prevDoc && prev.sha256 === sha256) {
      unchanged += 1;
      nextFilesState[file.relPath] = {
        ...prev,
        mtimeMs: file.mtimeMs,
        size: file.size,
      };
      nextDocs.push(prevDoc);
      continue;
    }

    let utf8Text: string;
    if (file.ext === ".pdf") {
      const pdfRes = await runPdftotext(file.absPath);
      if (!pdfRes.ok) {
        skippedFiles.push({ absPath: file.absPath, reason: pdfRes.reason ?? "pdftotext_failed" });
        continue;
      }
      utf8Text = pdfRes.text;
    } else {
      if (rawBuf.includes(0)) {
        skippedFiles.push({ absPath: file.absPath, reason: "binary_nul_byte" });
        continue;
      }
      utf8Text = rawBuf.toString("utf-8");
    }

    if (prev) {
      updated += 1;
    } else {
      added += 1;
    }

    const docType = inferDocType(file.ext);
    const dirRel = normalizeRelPath(path.dirname(file.relPath));
    const extClean = file.ext.replace(/^\./, "");
    const lang = EXT_TO_LANG[file.ext] ?? extClean;
    const mtimeIso = new Date(file.mtimeMs).toISOString();
    const doc: NormalizedCorpusDoc = {
      benchmark_id: col.name,
      doc_id: docId,
      source_uri: file.absPath,
      doc_type: docType,
      title: extractDocumentTitle(utf8Text, file.relPath, docType),
      raw_utf8_text: utf8Text,
      native_metadata: {
        collection: col.name,
        rel_path: file.relPath,
        abs_path: file.absPath,
        dir: dirRel === "." ? "" : dirRel,
        ext: extClean,
        lang,
        mtime_iso: mtimeIso,
        sha256,
        size_bytes: file.size,
      },
    };
    nextDocs.push(doc);
    nextFilesState[file.relPath] = {
      relPath: file.relPath,
      absPath: file.absPath,
      docId,
      sha256,
      mtimeMs: file.mtimeMs,
      size: file.size,
      updatedAt: new Date().toISOString(),
    };
  }

  let removed = 0;
  for (const prevRel of Object.keys(prevState.files)) {
    if (!seenRelPaths.has(prevRel)) {
      removed += 1;
    }
  }

  const snapshotManifestExists = fs.existsSync(path.join(currentSnapshotDir, "manifest.json"));
  const corpusExists = fs.existsSync(corpusJsonlPath);
  const existingWikiReportPath = path.join(colDir, "wiki", "w14_m1_build_report.json");
  const needsDeferredWiki = Boolean(options.compileWiki) && !fs.existsSync(existingWikiReportPath);

  if (!options.force && !needsDeferredWiki && added === 0 && updated === 0 && removed === 0 && corpusExists && snapshotManifestExists) {
    const resolvedSnapDir = fs.realpathSync(currentSnapshotDir);
    let indexBuildReport: SnapshotIndexBuildReport | undefined;
    const needsLexical =
      !options.skipLexicalIndexes &&
      (!fs.existsSync(path.join(resolvedSnapDir, "bm25.zvec")) ||
        !fs.existsSync(path.join(resolvedSnapDir, "rg_docs", "doc_ords.json")) ||
        !fs.existsSync(path.join(resolvedSnapDir, "term_stats.sqlite")));
    const needsSparse =
      Boolean(options.buildSparse) &&
      !fs.existsSync(path.join(resolvedSnapDir, "neural_sparse.inv"));
    if (needsLexical || needsSparse) {
      indexBuildReport = await buildSnapshotIndexes(resolvedSnapDir, {
        buildBm25: !options.skipLexicalIndexes,
        buildRg: !options.skipLexicalIndexes,
        buildTermStats: !options.skipLexicalIndexes,
        buildSparse: Boolean(options.buildSparse),
        sparseModelDir: options.sparseModelDir,
        sparseEncoder: options.sparseEncoder,
        repoRoot: options.repoRoot,
      });
    }

    let denseIndexedCount: number | undefined;
    let denseProfile: EmbeddingProfile | undefined = col.denseProfile;
    if (options.dense) {
      const existingDenseReady = hasDenseIndex(resolvedSnapDir);
      if (existingDenseReady && !options.dense.rebuild) {
        const sidecar = readDenseProfileSidecar(resolvedSnapDir);
        if (sidecar && !profilesCompatible(sidecar, options.dense.provider.profile)) {
          throw new EmbeddingProfileMismatchError(
            sidecar,
            options.dense.provider.profile,
            `ingestCollection('${col.name}')`,
          );
        }
        denseIndexedCount = 0;
        denseProfile = sidecar ?? denseProfile;
      } else {
        const built = await buildDenseForSnapshotDir({
          snapshotDir: resolvedSnapDir,
          provider: options.dense.provider,
          rebuild: options.dense.rebuild ?? true,
          signal: options.signal,
        });
        denseIndexedCount = built.indexedCount;
        denseProfile = built.profile;
        registry.updateCollectionMetadata(col.name, {
          denseProfile: built.profile,
          denseIndexDir: path.join(currentSnapshotDir, DENSE_ZVEC_DIRNAME),
        });
      }
    }
    return {
      collection: col.name,
      skipped: true,
      added: 0,
      updated: 0,
      unchanged,
      removed: 0,
      docCount: col.lastDocCount ?? nextDocs.length,
      chunkCount: col.lastChunkCount ?? 0,
      corpusJsonlPath,
      snapshotDir: currentSnapshotDir,
      corpusVersion: col.corpusVersion ?? "",
      ...(col.wikiOutputDir ? { wikiOutputDir: col.wikiOutputDir } : {}),
      ...(denseIndexedCount !== undefined ? { denseIndexedCount } : {}),
      ...(denseProfile ? { denseProfile } : {}),
      ...(indexBuildReport ? { indexBuildReport } : {}),
      skippedFiles,
      durationMs: Date.now() - startedAt,
    };
  }

  fs.mkdirSync(colDir, { recursive: true });
  const tmpCorpus = `${corpusJsonlPath}.tmp.${process.pid}.${Date.now()}`;
  fs.writeFileSync(
    tmpCorpus,
    nextDocs.map((d) => JSON.stringify(d)).join("\n") + (nextDocs.length > 0 ? "\n" : ""),
    "utf-8",
  );
  fs.renameSync(tmpCorpus, corpusJsonlPath);

  let wikiOutputDir: string | undefined = col.wikiOutputDir;
  let wikiReport: CompileWikiReport | undefined;
  let snapshotInputJsonlPath = corpusJsonlPath;
  if (options.compileWiki) {
    const compiled = await compileCollectionWiki({
      collectionName: col.name,
      colDir,
      corpusJsonlPath,
      repoRoot: options.repoRoot ?? resolveRepoRoot(),
      wikiOptions: options.wiki,
    });
    wikiOutputDir = compiled.outputDir;
    wikiReport = compiled.report;
    if (fs.existsSync(compiled.compiledJsonlPath)) {
      snapshotInputJsonlPath = compiled.compiledJsonlPath;
    }
  } else if (
    col.wikiOutputDir &&
    fs.existsSync(path.join(col.wikiOutputDir, "corpus.normalized.jsonl"))
  ) {
    snapshotInputJsonlPath = path.join(col.wikiOutputDir, "corpus.normalized.jsonl");
  }

  const snapRes = await buildSpatialSnapshotFromJsonl({
    benchmarkId: col.name,
    jsonlPath: snapshotInputJsonlPath,
    snapshotsRootDir,
    maxChunkBytes: options.maxChunkBytes,
    chunkOverlapBytes: options.chunkOverlapBytes,
    updateCurrentSymlink: true,
  });

  const nowIso = new Date().toISOString();
  registry.saveIngestState(col.name, {
    schemaVersion: "1.0.0",
    collection: col.name,
    updatedAt: nowIso,
    files: nextFilesState,
  });

  let indexBuildReport: SnapshotIndexBuildReport | undefined;
  if (!options.skipLexicalIndexes || options.buildSparse) {
    indexBuildReport = await buildSnapshotIndexes(snapRes.snapshot_dir, {
      buildBm25: !options.skipLexicalIndexes,
      buildRg: !options.skipLexicalIndexes,
      buildTermStats: !options.skipLexicalIndexes,
      buildSparse: Boolean(options.buildSparse),
      force: true,
      sparseModelDir: options.sparseModelDir,
      sparseEncoder: options.sparseEncoder,
      repoRoot: options.repoRoot,
    });
  }

  let denseIndexedCount: number | undefined;
  let denseProfile: EmbeddingProfile | undefined = col.denseProfile;
  if (options.dense) {
    const built = await buildDenseForSnapshotDir({
      snapshotDir: snapRes.snapshot_dir,
      provider: options.dense.provider,
      rebuild: options.dense.rebuild ?? true,
      signal: options.signal,
    });
    denseIndexedCount = built.indexedCount;
    denseProfile = built.profile;
  }

  registry.updateCollectionMetadata(col.name, {
    lastIngestAt: nowIso,
    lastDocCount: snapRes.doc_count,
    lastChunkCount: snapRes.chunk_count,
    corpusVersion: snapRes.corpus_version,
    snapshotDir: currentSnapshotDir,
    corpusJsonlPath,
    ...(wikiOutputDir ? { wikiOutputDir } : {}),
    ...(denseIndexedCount !== undefined && denseProfile
      ? {
          denseProfile,
          denseIndexDir: path.join(currentSnapshotDir, DENSE_ZVEC_DIRNAME),
        }
      : {}),
  });

  return {
    collection: col.name,
    skipped: false,
    added,
    updated,
    unchanged,
    removed,
    docCount: snapRes.doc_count,
    chunkCount: snapRes.chunk_count,
    corpusJsonlPath,
    snapshotDir: currentSnapshotDir,
    corpusVersion: snapRes.corpus_version,
    ...(wikiOutputDir ? { wikiOutputDir } : {}),
    ...(wikiReport ? { wikiReport } : {}),
    ...(denseIndexedCount !== undefined ? { denseIndexedCount } : {}),
    ...(denseProfile ? { denseProfile } : {}),
    ...(indexBuildReport ? { indexBuildReport } : {}),
    skippedFiles,
    durationMs: Date.now() - startedAt,
  };
}

export interface OpenedCollectionHandle {
  collection: CollectionConfig;
  store: SpatialStore;
  primitives: RetrievalPrimitives;
  docsMetadata: ReadonlyMap<string, Record<string, unknown> | undefined>;
  close(): Promise<void>;
}

export function loadCollectionDocsMetadata(
  corpusJsonlPath: string,
): Map<string, Record<string, unknown> | undefined> {
  const map = new Map<string, Record<string, unknown> | undefined>();
  if (!fs.existsSync(corpusJsonlPath)) {
    return map;
  }
  for (const line of fs.readFileSync(corpusJsonlPath, "utf-8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    try {
      const doc = JSON.parse(line) as NormalizedCorpusDoc;
      map.set(doc.doc_id, doc.native_metadata as Record<string, unknown> | undefined);
    } catch {
      // Ignore malformed line
    }
  }
  return map;
}

/**
 * Open a previously ingested collection into standalone `RetrievalPrimitives`.
 * Automatically picks `SqliteSpatialSnapshotStore` + `M3BridgeClient({ engine: "ts" })` when
 * Zvec/sparse artifacts exist on disk, or fast zero-Python `ByteExactSpatialStore` otherwise.
 */
export async function openCollectionPrimitives(
  registry: CollectionRegistry,
  collectionName: string,
  options: { exactPreference?: "auto" | "tgrep" | "rg"; embeddingProvider?: EmbeddingProvider } = {},
): Promise<OpenedCollectionHandle> {
  const col = registry.getCollection(collectionName);
  if (!col) {
    throw new Error(`Unknown collection '${collectionName}'.`);
  }
  const colDir = registry.getCollectionDir(col.name);
  const rawCorpusJsonlPath = col.corpusJsonlPath ?? path.join(colDir, "corpus.normalized.jsonl");
  const wikiCorpusJsonlPath = col.wikiOutputDir
    ? path.join(col.wikiOutputDir, "corpus.normalized.jsonl")
    : undefined;
  const corpusJsonlPath =
    wikiCorpusJsonlPath && fs.existsSync(wikiCorpusJsonlPath)
      ? wikiCorpusJsonlPath
      : rawCorpusJsonlPath;
  if (!fs.existsSync(corpusJsonlPath)) {
    throw new Error(
      `Collection '${col.name}' has not been ingested yet (missing ${corpusJsonlPath}). Run ingestCollection first.`,
    );
  }
  const snapshotDir = col.snapshotDir ?? path.join(colDir, "snapshots", col.name, "current");
  const resolvedSnapDir = fs.existsSync(snapshotDir) ? fs.realpathSync(snapshotDir) : snapshotDir;
  const docsMetadata = loadCollectionDocsMetadata(corpusJsonlPath);
  const hasM3Index =
    fs.existsSync(resolvedSnapDir) &&
    (fs.existsSync(path.join(resolvedSnapDir, "bm25.zvec")) ||
      fs.existsSync(path.join(resolvedSnapDir, "neural_sparse.inv")));
  const effectiveEmbeddingProvider =
    options.embeddingProvider ??
    (col.denseProfile || hasDenseIndex(resolvedSnapDir)
      ? resolveEmbeddingProviderFromEnv(
          col.denseProfile
            ? {
                model: col.denseProfile.model,
                revision: col.denseProfile.revision,
                dimension: col.denseProfile.dimension,
                matryoshkaDim: col.denseProfile.matryoshkaDim,
                engine: col.denseProfile.engine,
              }
            : {},
        )
      : undefined);

  if (hasM3Index) {
    const store = new SqliteSpatialSnapshotStore(resolvedSnapDir, { readOnly: true });
    const m3Client = new M3BridgeClient({
      engine: "ts",
      ...(effectiveEmbeddingProvider ? { embeddingProvider: effectiveEmbeddingProvider } : {}),
    });
    await m3Client.openSnapshot({ snapshot_dir: resolvedSnapDir, open_sparse: true });
    const backend = new LocalSpatialZvecBackend(store, {
      m3Client,
      snapshotDir: resolvedSnapDir,
      ownsM3Client: true,
      ...(effectiveEmbeddingProvider && hasDenseIndex(resolvedSnapDir)
        ? { m3ChannelMode: "hybrid" as const }
        : {}),
    });
    const primitives = new RetrievalPrimitives({
      store,
      backend,
      exactPreference: options.exactPreference ?? "auto",
      defaultRoot: col.roots[0],
    });
    return {
      collection: col,
      store,
      primitives,
      docsMetadata,
      close: async () => {
        await backend.close();
        store.close();
      },
    };
  }

  const docs: NormalizedCorpusDoc[] = [];
  for (const line of fs.readFileSync(corpusJsonlPath, "utf-8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    docs.push(JSON.parse(line) as NormalizedCorpusDoc);
  }
  const store = new ByteExactSpatialStore(docs, {
    corpusVersion: col.corpusVersion ?? `col_${col.name}`,
  });
  const backend = new LocalSpatialZvecBackend(store, {
    ...(effectiveEmbeddingProvider && hasDenseIndex(resolvedSnapDir)
      ? {
          denseIndex: {
            snapshotDir: resolvedSnapDir,
            provider: effectiveEmbeddingProvider,
          },
        }
      : {}),
  });
  const primitives = new RetrievalPrimitives({
    store,
    backend,
    exactPreference: options.exactPreference ?? "auto",
    defaultRoot: col.roots[0],
  });
  return {
    collection: col,
    store,
    primitives,
    docsMetadata,
    close: async () => {
      await backend.close();
    },
  };
}
