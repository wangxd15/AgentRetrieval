/**
 * Pluggable Retriever Channels & Sparse Encoder Runtime (`retrieval/channels.ts`)
 *
 * Encapsulates BM25 FTS (`bm25.zvec`), Learned Sparse (`neural_sparse.inv` / `.zvec`),
 * and `SparseEncoderRuntime`, exposing clean `RetrieverChannel` interfaces.
 */

import fs from "node:fs";
import path from "node:path";
import { ZVecIndexType } from "@zvec/zvec";
import { ArspinvIndex, type ZvecHit } from "./arspinv-index.ts";
import { resolveJevConfig } from "./jev-client.ts";
import {
  lruGet,
  lruSet,
  MAX_TOPK,
  sanitizeNeuralSparseQuery,
  SPARSE_QUERY_CACHE_MAX,
} from "./query-utils.ts";
import { sag2Tokens } from "./sag2-analyzer.ts";
import { openZvecReadOnly, SnapshotHandle } from "./snapshot-handle.ts";
import {
  tryCreateNativeSparseDocEncoder,
  type SparseDocumentEncoderBackend,
} from "./sparse-doc-encoder.ts";
import {
  SparseQueryEncoder,
  type SparseQueryVector,
} from "./sparse-query-encoder.ts";

export interface ChannelSearchRequest {
  profile: "statistical_bm25_v1" | "neural_sparse_opensearch_v1" | "dense_zvec_v1";
  queryText: string;
  strictnessTier?: string;
  topK: number;
  allowedChunkOrds: Set<number> | null;
  allowedZvecFilter: string | null;
}

export interface RetrieverChannel {
  readonly name: "bm25" | "sparse_taat" | "dense_zvec";
  isAvailable(handle: SnapshotHandle): boolean;
  search(handle: SnapshotHandle, req: ChannelSearchRequest): Promise<ZvecHit[]>;
}

export function hasSparseIndex(snapshotDir: string): boolean {
  return (
    fs.existsSync(path.join(snapshotDir, "neural_sparse.inv")) ||
    fs.existsSync(path.join(snapshotDir, "neural_sparse.zvec"))
  );
}

export class SparseEncoderRuntime {
  private readonly repoRoot: string;
  private readonly customEnv?: Record<string, string | undefined>;
  private readonly explicitSparseModelDir?: string;

  private sparseEncoder: SparseQueryEncoder | null = null;
  private sparseDocEncoder: SparseDocumentEncoderBackend | null = null;
  private sparseQueryCache = new Map<string, SparseQueryVector>();
  private wpShatterCache = new Map<string, number>();

  constructor(options: {
    repoRoot: string;
    env?: Record<string, string | undefined>;
    sparseModelDir?: string;
    sparseDocEncoder?: SparseDocumentEncoderBackend | null;
  }) {
    this.repoRoot = options.repoRoot;
    this.customEnv = options.env;
    this.explicitSparseModelDir = options.sparseModelDir;
    this.sparseDocEncoder = options.sparseDocEncoder ?? null;
  }

  get isQueryEncoderLoaded(): boolean {
    return this.sparseEncoder !== null;
  }

  resolveSparseModelDir(): string {
    const candidates: string[] = [];
    if (this.explicitSparseModelDir) candidates.push(this.explicitSparseModelDir);
    const envDir =
      this.customEnv?.AR_SPARSE_MODEL_DIR?.trim() || process.env.AR_SPARSE_MODEL_DIR?.trim();
    if (envDir) candidates.push(envDir);

    const jevCfg = resolveJevConfig(this.repoRoot, this.customEnv);
    const varDir = path.dirname(jevCfg.cacheDir);
    candidates.push(
      path.join(this.repoRoot, "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
      path.join(varDir, "..", "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
      path.resolve(
        this.repoRoot,
        "..",
        `${path.basename(this.repoRoot)}-shared`,
        "models",
        "opensearch-neural-sparse-encoding-multilingual-v1",
      ),
    );
    for (const c of candidates) {
      if (c && fs.existsSync(c)) return path.resolve(c);
    }
    throw new Error(
      "Sparse model directory unavailable; set AR_SPARSE_MODEL_DIR or mount shared models",
    );
  }

  getSparseEncoder(): SparseQueryEncoder {
    if (this.sparseEncoder === null) {
      this.sparseEncoder = new SparseQueryEncoder(this.resolveSparseModelDir());
    }
    return this.sparseEncoder;
  }

  getSparseQueryVector(cleanQuery: string): SparseQueryVector {
    const cached = lruGet(this.sparseQueryCache, cleanQuery);
    if (cached !== undefined) return cached;
    const vec = this.getSparseEncoder().encodeQueryTyped(cleanQuery);
    lruSet(this.sparseQueryCache, cleanQuery, vec, SPARSE_QUERY_CACHE_MAX);
    return vec;
  }

  countWpShatter(queryText: string): number {
    const cleaned = sanitizeNeuralSparseQuery(queryText);
    if (!cleaned) return 0;
    const cached = lruGet(this.wpShatterCache, cleaned);
    if (cached !== undefined) return cached;
    try {
      const shatter = this.getSparseEncoder().countWpShatter(cleaned);
      lruSet(this.wpShatterCache, cleaned, shatter, SPARSE_QUERY_CACHE_MAX);
      return shatter;
    } catch {
      return 0;
    }
  }

  async encodeNeuralSparse(params: {
    texts: string[];
    mode?: "query" | "document";
    top_k_terms?: number;
    max_length?: number;
  }): Promise<{
    mode: "query" | "document";
    model_ref: string;
    device: string | null;
    vectors: Array<Record<string, number>>;
  }> {
    const texts = (params.texts ?? []).map((t) => String(t ?? ""));
    const mode = (params.mode ?? "query") as "query" | "document";
    if (mode !== "query" && mode !== "document") {
      throw new Error(`Unsupported encode_neural_sparse mode: ${String(mode)}`);
    }
    const topKTerms = Math.trunc(Number(params.top_k_terms ?? 256));
    const maxLength = Math.trunc(Number(params.max_length ?? 512));

    if (mode === "query") {
      const encoder = this.getSparseEncoder();
      const vectors = texts.map((t) => {
        const raw = encoder.encodeQueryDict(t);
        const out: Record<string, number> = {};
        for (const [k, v] of Object.entries(raw)) {
          out[String(k)] = v;
        }
        return out;
      });
      return {
        mode: "query",
        model_ref: encoder.modelRef,
        device: "cpu",
        vectors,
      };
    }

    if (this.sparseDocEncoder === null) {
      const modelDir = this.resolveSparseModelDir();
      const probed = tryCreateNativeSparseDocEncoder({
        modelDir,
        tokenizer: this.getSparseEncoder(),
      });
      if (!probed.encoder) {
        throw new Error(
          probed.reason ??
            "Native V3.5 document sparse encoder (libsparse_cuda_engine.so) unavailable.",
        );
      }
      this.sparseDocEncoder = probed.encoder;
    }

    const rawVecs = await this.sparseDocEncoder.encodeDocumentsBatch(texts, {
      topKTerms,
      maxLength,
    });
    const vectors = rawVecs.map((vec) => {
      const out: Record<string, number> = {};
      for (const [k, v] of Object.entries(vec)) {
        out[String(k)] = v;
      }
      return out;
    });
    return {
      mode: "document",
      model_ref: this.sparseDocEncoder.capabilities.modelRef,
      device: this.sparseDocEncoder.capabilities.device,
      vectors,
    };
  }

  close(): void {
    this.sparseQueryCache.clear();
    this.wpShatterCache.clear();
    if (this.sparseDocEncoder) {
      try {
        void this.sparseDocEncoder.dispose();
      } catch {
        // ignore
      }
      this.sparseDocEncoder = null;
    }
  }
}

export async function queryZvecChannel(
  handle: SnapshotHandle,
  sparseRuntime: SparseEncoderRuntime,
  params: {
    profile: string;
    queryText: string;
    strictnessTier: string;
    allowedChunkOrds: Set<number> | null;
    allowedZvecFilter: string | null;
    topk: number;
  },
): Promise<ZvecHit[]> {
  if (params.allowedChunkOrds !== null && params.allowedChunkOrds.size === 0) {
    return [];
  }
  const useExact = params.allowedChunkOrds === null || params.allowedZvecFilter !== null;
  const overfetch = useExact
    ? params.topk
    : Math.min(MAX_TOPK, Math.max(params.topk * 25, 2000));

  if (params.profile === "neural_sparse_opensearch_v1") {
    if (handle.sparseInv === null && handle.sparseCol === null) {
      const invPath = path.join(handle.snapshotDir, "neural_sparse.inv");
      const sparseDir = path.join(handle.snapshotDir, "neural_sparse.zvec");
      if (fs.existsSync(invPath)) {
        handle.sparseInv = ArspinvIndex.openReadOnly(invPath);
      } else if (fs.existsSync(sparseDir)) {
        handle.sparseCol = openZvecReadOnly(sparseDir);
      } else {
        throw new Error(
          `neural_sparse index not built for ${handle.corpusVersion}; run snapshot_indexer --build-sparse`,
        );
      }
    }

    const cleanQuery = sanitizeNeuralSparseQuery(params.queryText);
    if (!cleanQuery) return [];
    const qVec = sparseRuntime.getSparseQueryVector(cleanQuery);
    if (qVec.termIds.length === 0) return [];

    if (handle.sparseInv !== null) {
      return handle.sparseInv.queryAsync(qVec, params.topk, params.allowedChunkOrds);
    }

    const sparseObj: Record<number, number> = {};
    for (let i = 0; i < qVec.termIds.length; i++) {
      sparseObj[qVec.termIds[i]!] = qVec.weights[i]!;
    }
    const docs = await handle.sparseCol!.query({
      fieldName: "sparse_vec",
      vector: sparseObj,
      topk: overfetch,
      ...(params.allowedZvecFilter ? { filter: params.allowedZvecFilter } : {}),
      outputFields: [],
    });
    let hits: ZvecHit[] = docs.map((d) => ({ pk: Number.parseInt(d.id, 10), score: d.score }));
    if (params.allowedChunkOrds !== null && params.allowedZvecFilter === null) {
      hits = hits.filter((h) => params.allowedChunkOrds!.has(h.pk));
    }
    return hits.slice(0, params.topk);
  }

  // statistical_bm25_v1
  if (handle.bm25Col === null) {
    const bm25Dir = path.join(handle.snapshotDir, "bm25.zvec");
    if (!fs.existsSync(bm25Dir)) {
      throw new Error(
        `bm25.zvec not built for ${handle.corpusVersion}; run snapshot_indexer --build-bm25`,
      );
    }
    handle.bm25Col = openZvecReadOnly(bm25Dir);
  }
  const terms = Array.from(new Set(sag2Tokens(params.queryText)));
  if (terms.length === 0) return [];
  const matchStr = terms.join(" ");
  const op =
    params.strictnessTier === "STRICT" && terms.length >= 1 && terms.length <= 4 ? "AND" : "OR";

  let docs = await handle.bm25Col.query({
    fieldName: "text",
    fts: { matchString: matchStr },
    params: { indexType: ZVecIndexType.FTS, defaultOperator: op },
    topk: overfetch,
    ...(params.allowedZvecFilter ? { filter: params.allowedZvecFilter } : {}),
    outputFields: [],
  });
  if (op === "AND" && docs.length < Math.min(3, params.topk)) {
    docs = await handle.bm25Col.query({
      fieldName: "text",
      fts: { matchString: matchStr },
      params: { indexType: ZVecIndexType.FTS, defaultOperator: "OR" },
      topk: overfetch,
      ...(params.allowedZvecFilter ? { filter: params.allowedZvecFilter } : {}),
      outputFields: [],
    });
  }
  let hits: ZvecHit[] = docs.map((d) => ({ pk: Number.parseInt(d.id, 10), score: d.score }));
  if (params.allowedChunkOrds !== null && params.allowedZvecFilter === null) {
    hits = hits.filter((h) => params.allowedChunkOrds!.has(h.pk));
  }
  return hits.slice(0, params.topk);
}

export class Bm25ZvecChannel implements RetrieverChannel {
  readonly name = "bm25" as const;
  private readonly sparseRuntime: SparseEncoderRuntime;

  constructor(sparseRuntime: SparseEncoderRuntime) {
    this.sparseRuntime = sparseRuntime;
  }

  isAvailable(handle: SnapshotHandle): boolean {
    return (
      handle.bm25Col !== null || fs.existsSync(path.join(handle.snapshotDir, "bm25.zvec"))
    );
  }

  search(handle: SnapshotHandle, req: ChannelSearchRequest): Promise<ZvecHit[]> {
    return queryZvecChannel(handle, this.sparseRuntime, {
      profile: "statistical_bm25_v1",
      queryText: req.queryText,
      strictnessTier: req.strictnessTier ?? "MODERATE",
      allowedChunkOrds: req.allowedChunkOrds,
      allowedZvecFilter: req.allowedZvecFilter,
      topk: req.topK,
    });
  }
}

export class SparseTaatChannel implements RetrieverChannel {
  readonly name = "sparse_taat" as const;
  private readonly sparseRuntime: SparseEncoderRuntime;

  constructor(sparseRuntime: SparseEncoderRuntime) {
    this.sparseRuntime = sparseRuntime;
  }

  isAvailable(handle: SnapshotHandle): boolean {
    return (
      handle.sparseInv !== null ||
      handle.sparseCol !== null ||
      hasSparseIndex(handle.snapshotDir)
    );
  }

  search(handle: SnapshotHandle, req: ChannelSearchRequest): Promise<ZvecHit[]> {
    return queryZvecChannel(handle, this.sparseRuntime, {
      profile: "neural_sparse_opensearch_v1",
      queryText: req.queryText,
      strictnessTier: req.strictnessTier ?? "MODERATE",
      allowedChunkOrds: req.allowedChunkOrds,
      allowedZvecFilter: req.allowedZvecFilter,
      topk: req.topK,
    });
  }
}
