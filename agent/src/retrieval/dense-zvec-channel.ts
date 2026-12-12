/**
 * Dense Vector Zvec Store & Channel (`retrieval/dense-zvec-channel.ts`)
 *
 * Manages per-snapshot `@zvec/zvec` `VECTOR_FP32` collections (`dense.zvec` + `dense_profile.json`),
 * enforcing ToolRun's C0 invariant (strict single `EmbeddingProfile` lock per index; never mix
 * vectors across models/dimensions), bounded `INSERT_BATCH = 1000` atomic staging writes, and
 * `DenseZvecChannel` implementing `RetrieverChannel`.
 */

import fs from "node:fs";
import path from "node:path";
import {
  ZVecCollectionSchema,
  ZVecCreateAndOpen,
  ZVecDataType,
  ZVecIndexType,
  ZVecMetricType,
  type ZVecCollection,
  type ZVecDocInput,
  type ZVecQuery,
  type ZVecStatus,
  type ZVecVectorSchema,
} from "@zvec/zvec";
import type { EmbeddingProfile, EmbeddingProvider } from "../contracts/retrieval.ts";
import type { ZvecHit } from "./arspinv-index.ts";
import type { ChannelSearchRequest, RetrieverChannel } from "./channels.ts";
import { MAX_TOPK } from "./query-utils.ts";
import {
  ensureZvecInitialized,
  openZvecReadOnly,
  type SnapshotHandle,
} from "./snapshot-handle.ts";

export const DENSE_ZVEC_DIRNAME = "dense.zvec";
export const DENSE_PROFILE_FILENAME = "dense_profile.json";
export const DENSE_VECTOR_FIELD = "vec";
export const DENSE_DOC_ID_FIELD = "doc_id";
export const DENSE_CHUNK_ID_FIELD = "chunk_id";
export const DENSE_CHUNK_ORD_FIELD = "chunk_ord";
export const DENSE_INSERT_BATCH = 1000;

export class DenseZvecError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DenseZvecError";
  }
}

export class EmbeddingProfileMismatchError extends Error {
  readonly expected: EmbeddingProfile;
  readonly actual: EmbeddingProfile;

  constructor(expected: EmbeddingProfile, actual: EmbeddingProfile, context?: string) {
    super(
      `${context ? `${context}: ` : ""}EmbeddingProfile mismatch (expected model=${expected.model}, rev=${expected.revision}, dim=${expected.dimension}, norm=${expected.normalized}, metric=${expected.metric ?? "cosine"}; actual model=${actual.model}, rev=${actual.revision}, dim=${actual.dimension}, norm=${actual.normalized}, metric=${actual.metric ?? "cosine"}). Rebuild with --rebuild-dense before switching profiles.`,
    );
    this.name = "EmbeddingProfileMismatchError";
    this.expected = expected;
    this.actual = actual;
  }
}

export function profilesCompatible(a: EmbeddingProfile, b: EmbeddingProfile): boolean {
  return (
    a.model === b.model &&
    a.revision === b.revision &&
    a.dimension === b.dimension &&
    a.normalized === b.normalized &&
    (a.metric ?? "cosine") === (b.metric ?? "cosine")
  );
}

export function readDenseProfileSidecar(snapshotDir: string): EmbeddingProfile | null {
  const sidecarPath = path.join(snapshotDir, DENSE_PROFILE_FILENAME);
  if (!fs.existsSync(sidecarPath)) {
    return null;
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(sidecarPath, "utf-8")) as Partial<EmbeddingProfile>;
    if (
      !parsed ||
      typeof parsed.model !== "string" ||
      typeof parsed.revision !== "string" ||
      typeof parsed.dimension !== "number" ||
      typeof parsed.normalized !== "boolean"
    ) {
      return null;
    }
    return {
      model: parsed.model,
      revision: parsed.revision,
      dimension: parsed.dimension,
      normalized: parsed.normalized,
      ...(parsed.metric ? { metric: parsed.metric } : {}),
      ...(parsed.indexType ? { indexType: parsed.indexType } : {}),
      ...(parsed.engine ? { engine: parsed.engine } : {}),
      ...(parsed.matryoshkaDim !== undefined ? { matryoshkaDim: parsed.matryoshkaDim } : {}),
    };
  } catch {
    return null;
  }
}

export function hasDenseIndex(snapshotDir: string): boolean {
  const denseDir = path.join(snapshotDir, DENSE_ZVEC_DIRNAME);
  const profilePath = path.join(snapshotDir, DENSE_PROFILE_FILENAME);
  return fs.existsSync(denseDir) && fs.existsSync(profilePath);
}

function toZvecMetric(metric: EmbeddingProfile["metric"]): ZVecMetricType {
  if (metric === "ip") return ZVecMetricType.IP;
  if (metric === "l2") return ZVecMetricType.L2;
  return ZVecMetricType.COSINE;
}

export function resolveEffectiveDenseIndexType(
  requested?: EmbeddingProfile["indexType"],
  arch: string = process.arch,
): "flat" | "hnsw" | "hnsw_rabitq" {
  // @zvec/zvec RaBitQ quantizer is x86_64-only (throws ZVEC_NOT_SUPPORTED on arm64/Apple Silicon)
  if (requested === "hnsw_rabitq" && arch !== "x64") {
    return "hnsw";
  }
  return requested ?? "flat";
}

function toVectorIndexParams(profile: EmbeddingProfile): ZVecVectorSchema["indexParams"] {
  const metricType = toZvecMetric(profile.metric);
  const indexType = resolveEffectiveDenseIndexType(profile.indexType);
  if (indexType === "hnsw") {
    return { indexType: ZVecIndexType.HNSW, metricType };
  }
  if (indexType === "hnsw_rabitq") {
    return { indexType: ZVecIndexType.HNSW_RABITQ, metricType };
  }
  return { indexType: ZVecIndexType.FLAT, metricType };
}

function distanceOrScoreToSimilarity(
  rawScore: number,
  metric: EmbeddingProfile["metric"],
): number {
  if (metric === "ip") return rawScore;
  if (metric === "l2") return 1.0 / (1.0 + Math.max(0, rawScore));
  // ZVec COSINE returns cosine distance (1 - cos_sim)
  return 1.0 - rawScore;
}

export interface DenseIndexChunkInput {
  chunkOrd: number;
  chunkId: string;
  docId: string;
  text: string;
}

export interface BuildDenseZvecIndexOptions {
  snapshotDir: string;
  chunks: ReadonlyArray<DenseIndexChunkInput>;
  provider: EmbeddingProvider;
  rebuild?: boolean;
  signal?: AbortSignal;
}

export interface BuildDenseZvecIndexResult {
  snapshotDir: string;
  denseDir: string;
  profilePath: string;
  indexedCount: number;
  skippedEmptyCount: number;
  profile: EmbeddingProfile;
}

export async function buildOrUpdateDenseZvecIndex(
  options: BuildDenseZvecIndexOptions,
): Promise<BuildDenseZvecIndexResult> {
  const snapshotDir = path.resolve(options.snapshotDir);
  fs.mkdirSync(snapshotDir, { recursive: true });

  const existingProfile = readDenseProfileSidecar(snapshotDir);
  if (existingProfile && !options.rebuild && !profilesCompatible(existingProfile, options.provider.profile)) {
    throw new EmbeddingProfileMismatchError(existingProfile, options.provider.profile, "buildOrUpdateDenseZvecIndex");
  }

  const nonEmptyChunks: DenseIndexChunkInput[] = [];
  let skippedEmptyCount = 0;
  for (const ch of options.chunks) {
    if (!ch.text || ch.text.trim().length === 0) {
      skippedEmptyCount += 1;
      continue;
    }
    nonEmptyChunks.push(ch);
  }

  const vectors =
    nonEmptyChunks.length > 0
      ? await options.provider.encode(
          nonEmptyChunks.map((c) => c.text),
          { kind: "document", signal: options.signal },
        )
      : [];

  if (vectors.length !== nonEmptyChunks.length) {
    throw new DenseZvecError(
      `Embedding provider returned ${vectors.length} vectors for ${nonEmptyChunks.length} chunks`,
    );
  }

  const effectiveIndexType = resolveEffectiveDenseIndexType(options.provider.profile.indexType);
  const profile: EmbeddingProfile = {
    ...options.provider.profile,
    indexType: effectiveIndexType,
  };
  ensureZvecInitialized();

  const stagingDir = path.join(snapshotDir, `${DENSE_ZVEC_DIRNAME}.tmp.${process.pid}.${Date.now()}`);
  const finalDir = path.join(snapshotDir, DENSE_ZVEC_DIRNAME);
  const backupDir = path.join(snapshotDir, `${DENSE_ZVEC_DIRNAME}.bak.${process.pid}.${Date.now()}`);
  const profilePath = path.join(snapshotDir, DENSE_PROFILE_FILENAME);
  const stagingProfilePath = `${profilePath}.tmp.${process.pid}.${Date.now()}`;

  let col: ZVecCollection | null = null;
  let movedOldToBackup = false;
  try {
    const schema = new ZVecCollectionSchema({
      name: "dense_chunks",
      fields: [
        {
          name: DENSE_DOC_ID_FIELD,
          dataType: ZVecDataType.STRING,
          nullable: false,
          indexParams: { indexType: ZVecIndexType.INVERT },
        },
        {
          name: DENSE_CHUNK_ID_FIELD,
          dataType: ZVecDataType.STRING,
          nullable: false,
          indexParams: { indexType: ZVecIndexType.INVERT },
        },
        {
          name: DENSE_CHUNK_ORD_FIELD,
          dataType: ZVecDataType.INT64,
          nullable: false,
          indexParams: { indexType: ZVecIndexType.INVERT },
        },
      ],
      vectors: {
        name: DENSE_VECTOR_FIELD,
        dataType: ZVecDataType.VECTOR_FP32,
        dimension: profile.dimension,
        indexParams: toVectorIndexParams(profile),
      },
    });

    col = ZVecCreateAndOpen(stagingDir, schema, { readOnly: false, enableMMAP: true });

    for (let start = 0; start < nonEmptyChunks.length; start += DENSE_INSERT_BATCH) {
      const end = Math.min(nonEmptyChunks.length, start + DENSE_INSERT_BATCH);
      const batchDocs: ZVecDocInput[] = [];
      for (let idx = start; idx < end; idx += 1) {
        const ch = nonEmptyChunks[idx]!;
        const vec = vectors[idx]!;
        if (vec.length !== profile.dimension) {
          throw new DenseZvecError(
            `Chunk ${ch.chunkId} vector dim ${vec.length} does not match profile dim ${profile.dimension}`,
          );
        }
        batchDocs.push({
          id: String(ch.chunkOrd),
          fields: {
            [DENSE_DOC_ID_FIELD]: ch.docId,
            [DENSE_CHUNK_ID_FIELD]: ch.chunkId,
            [DENSE_CHUNK_ORD_FIELD]: ch.chunkOrd,
          },
          vectors: {
            [DENSE_VECTOR_FIELD]: vec,
          },
        });
      }

      const statusesRaw = col.upsertSync(batchDocs);
      const statuses: ZVecStatus[] = Array.isArray(statusesRaw) ? statusesRaw : [statusesRaw];
      for (let i = 0; i < statuses.length; i += 1) {
        const st = statuses[i]!;
        if (!st.ok) {
          throw new DenseZvecError(
            `Zvec upsert failed for chunk_ord=${batchDocs[i]?.id}: ${st.code} ${st.message}`,
          );
        }
      }
    }

    col.optimizeSync();
    col.closeSync();
    col = null;

    if (fs.existsSync(finalDir)) {
      fs.renameSync(finalDir, backupDir);
      movedOldToBackup = true;
    }
    fs.renameSync(stagingDir, finalDir);
    fs.writeFileSync(stagingProfilePath, `${JSON.stringify(profile, null, 2)}\n`, "utf-8");
    fs.renameSync(stagingProfilePath, profilePath);
    if (movedOldToBackup && fs.existsSync(backupDir)) {
      fs.rmSync(backupDir, { recursive: true, force: true });
    }

    return {
      snapshotDir,
      denseDir: finalDir,
      profilePath,
      indexedCount: nonEmptyChunks.length,
      skippedEmptyCount,
      profile,
    };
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
    if (fs.existsSync(stagingProfilePath)) {
      fs.rmSync(stagingProfilePath, { force: true });
    }
    if (movedOldToBackup && !fs.existsSync(finalDir) && fs.existsSync(backupDir)) {
      fs.renameSync(backupDir, finalDir);
    }
    throw err;
  }
}

export interface DenseZvecHit extends ZvecHit {
  docId?: string;
  chunkId?: string;
}

export async function queryDenseZvecCollection(
  collection: ZVecCollection,
  queryVector: Float32Array | number[],
  options: {
    topK: number;
    allowedChunkOrds?: Set<number> | null;
    allowedZvecFilter?: string | null;
    metric?: EmbeddingProfile["metric"];
  },
): Promise<DenseZvecHit[]> {
  for (let i = 0; i < queryVector.length; i += 1) {
    if (!Number.isFinite(queryVector[i])) {
      throw new DenseZvecError("Dense query vector contains non-finite values");
    }
  }
  if (options.allowedChunkOrds !== undefined && options.allowedChunkOrds !== null && options.allowedChunkOrds.size === 0) {
    return [];
  }
  if (collection.stats.docCount === 0) {
    return [];
  }

  const useExactFilter = options.allowedChunkOrds == null || Boolean(options.allowedZvecFilter);
  const overfetch = useExactFilter
    ? Math.max(1, options.topK)
    : Math.min(MAX_TOPK, Math.max(options.topK * 25, 2000));

  const queryParams: ZVecQuery = {
    fieldName: DENSE_VECTOR_FIELD,
    vector: queryVector,
    topk: overfetch,
    ...(options.allowedZvecFilter ? { filter: options.allowedZvecFilter } : {}),
    outputFields: [DENSE_DOC_ID_FIELD, DENSE_CHUNK_ID_FIELD, DENSE_CHUNK_ORD_FIELD],
  };

  const docs = await collection.query(queryParams);
  let hits: DenseZvecHit[] = docs.map((d) => {
    const rawOrd = d.fields?.[DENSE_CHUNK_ORD_FIELD];
    const pk = typeof rawOrd === "number" ? rawOrd : Number.parseInt(d.id, 10);
    const docId = typeof d.fields?.[DENSE_DOC_ID_FIELD] === "string" ? d.fields[DENSE_DOC_ID_FIELD] : undefined;
    const chunkId = typeof d.fields?.[DENSE_CHUNK_ID_FIELD] === "string" ? d.fields[DENSE_CHUNK_ID_FIELD] : undefined;
    return {
      pk,
      score: distanceOrScoreToSimilarity(d.score, options.metric),
      ...(docId ? { docId } : {}),
      ...(chunkId ? { chunkId } : {}),
    };
  });

  if (options.allowedChunkOrds != null && !options.allowedZvecFilter) {
    hits = hits.filter((h) => options.allowedChunkOrds!.has(h.pk));
  }
  hits.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.pk - b.pk));
  return hits.slice(0, options.topK);
}

export class DenseZvecChannel implements RetrieverChannel {
  readonly name = "dense_zvec" as const;
  readonly provider: EmbeddingProvider;

  constructor(provider: EmbeddingProvider) {
    this.provider = provider;
  }

  isAvailable(handle: SnapshotHandle): boolean {
    if (!hasDenseIndex(handle.snapshotDir)) {
      return false;
    }
    const sidecar = handle.denseProfile ?? readDenseProfileSidecar(handle.snapshotDir);
    if (!sidecar) {
      return false;
    }
    return profilesCompatible(sidecar, this.provider.profile);
  }

  async search(handle: SnapshotHandle, req: ChannelSearchRequest): Promise<ZvecHit[]> {
    const denseDir = path.join(handle.snapshotDir, DENSE_ZVEC_DIRNAME);
    const sidecar = handle.denseProfile ?? readDenseProfileSidecar(handle.snapshotDir);
    if (!fs.existsSync(denseDir) || !sidecar) {
      throw new DenseZvecError(
        `dense.zvec index not built for ${handle.corpusVersion}; run 'ar ingest <col> --build-dense'`,
      );
    }
    handle.denseProfile = sidecar;
    if (!profilesCompatible(sidecar, this.provider.profile)) {
      throw new EmbeddingProfileMismatchError(sidecar, this.provider.profile, "DenseZvecChannel.search");
    }

    const qText = req.queryText.trim();
    if (!qText) return [];
    if (req.allowedChunkOrds !== null && req.allowedChunkOrds.size === 0) {
      return [];
    }

    if (handle.denseCol === null) {
      handle.denseCol = openZvecReadOnly(denseDir);
    }

    const [queryVec] = await this.provider.encode([qText], { kind: "query" });
    if (!queryVec) return [];

    return queryDenseZvecCollection(handle.denseCol, queryVec, {
      topK: req.topK,
      allowedChunkOrds: req.allowedChunkOrds,
      allowedZvecFilter: req.allowedZvecFilter,
      metric: sidecar.metric,
    });
  }
}
