/**
 * TypeScript wrapper for the native C++17 N-API `ARSPINV1` mmap inverted index (`arspinv_napi.node`).
 */

import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import type { SparseQueryVector } from "./sparse-query-encoder.ts";

export interface ZvecHit {
  pk: number;
  score: number;
}

export interface ArspinvStats {
  blockSize: number;
  numDocs: number;
  vocabSize: number;
  totalNnz: number;
  totalBlocks: number;
  flags: number;
}

interface NativeArspinvBinding {
  open(filePath: string): unknown;
  close(handle: unknown): void;
  stats(handle: unknown): ArspinvStats;
  query(
    handle: unknown,
    termIds: Int32Array,
    weights: Float32Array,
    topk: number,
    allowedOrds?: Int32Array | null,
  ): { ids: Int32Array; scores: Float32Array };
  queryAsync(
    handle: unknown,
    termIds: Int32Array,
    weights: Float32Array,
    topk: number,
    allowedOrds?: Int32Array | null,
  ): Promise<{ ids: Int32Array; scores: Float32Array }>;
}

const MAX_TOPK = 100_000;

let cachedBinding: NativeArspinvBinding | null = null;

function resolveRepoRoot(startDir: string): string {
  let cur = path.resolve(startDir);
  for (let i = 0; i < 8; i++) {
    if (
      fs.existsSync(path.join(cur, "native", "arspinv_napi")) &&
      fs.existsSync(path.join(cur, "agent"))
    ) {
      return cur;
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return path.resolve(startDir, "../../..");
}

function loadBinding(): NativeArspinvBinding {
  if (cachedBinding !== null) {
    return cachedBinding;
  }
  const repoRoot = resolveRepoRoot(import.meta.dirname);
  const addonPath = path.join(repoRoot, "native", "arspinv_napi", "build", "arspinv_napi.node");
  if (!fs.existsSync(addonPath)) {
    throw new Error(
      `Missing native addon at ${addonPath}. Run './native/arspinv_napi/build.sh' first.`,
    );
  }
  const require = createRequire(import.meta.url);
  cachedBinding = require(addonPath) as NativeArspinvBinding;
  return cachedBinding;
}

function toTypedQuery(
  queryVec: SparseQueryVector | Record<number, number>,
  vocabSize: number,
): { termIds: Int32Array; weights: Float32Array } {
  if ("termIds" in queryVec && "weights" in queryVec) {
    const src = queryVec as SparseQueryVector;
    // Filter out-of-vocab or non-positive entries if needed
    let allValid = src.termIds.length === src.weights.length;
    if (allValid) {
      for (let i = 0; i < src.termIds.length; i++) {
        const tid = src.termIds[i]!;
        const w = src.weights[i]!;
        if (tid < 0 || tid >= vocabSize || !(w > 0)) {
          allValid = false;
          break;
        }
      }
    }
    if (allValid) {
      return { termIds: src.termIds, weights: src.weights };
    }
    const tids: number[] = [];
    const wts: number[] = [];
    for (let i = 0; i < Math.min(src.termIds.length, src.weights.length); i++) {
      const tid = src.termIds[i]!;
      const w = src.weights[i]!;
      if (tid >= 0 && tid < vocabSize && w > 0) {
        tids.push(tid);
        wts.push(w);
      }
    }
    return { termIds: Int32Array.from(tids), weights: Float32Array.from(wts) };
  }

  const pairs: Array<[number, number]> = [];
  for (const [k, v] of Object.entries(queryVec)) {
    const tid = Number(k);
    const w = Number(v);
    if (Number.isInteger(tid) && tid >= 0 && tid < vocabSize && w > 0) {
      pairs.push([tid, w]);
    }
  }
  pairs.sort((a, b) => a[0] - b[0]);
  const termIds = new Int32Array(pairs.length);
  const weights = new Float32Array(pairs.length);
  for (let i = 0; i < pairs.length; i++) {
    termIds[i] = pairs[i]![0];
    weights[i] = pairs[i]![1];
  }
  return { termIds, weights };
}

function toAllowedArray(
  allowedOrds: Set<number> | readonly number[] | Int32Array | null | undefined,
  numDocs: number,
): Int32Array | null {
  if (allowedOrds === undefined || allowedOrds === null) {
    return null;
  }
  if (allowedOrds instanceof Int32Array) {
    return allowedOrds;
  }
  const arr: number[] = [];
  for (const d of allowedOrds) {
    if (d >= 0 && d < numDocs) {
      arr.push(d);
    }
  }
  if (arr.length === 0) {
    return new Int32Array(0);
  }
  arr.sort((a, b) => a - b);
  return Int32Array.from(arr);
}

function unpackHits(res: { ids: Int32Array; scores: Float32Array }): ZvecHit[] {
  const n = res.ids.length;
  const hits: ZvecHit[] = new Array(n);
  for (let i = 0; i < n; i++) {
    hits[i] = { pk: res.ids[i]!, score: res.scores[i]! };
  }
  return hits;
}

export class ArspinvIndex {
  readonly path: string;
  readonly stats: ArspinvStats;
  private readonly binding: NativeArspinvBinding;
  private handle: unknown | null;

  private constructor(filePath: string, binding: NativeArspinvBinding, handle: unknown) {
    this.path = path.resolve(filePath);
    this.binding = binding;
    this.handle = handle;
    this.stats = binding.stats(handle);
  }

  static openReadOnly(filePath: string): ArspinvIndex {
    const binding = loadBinding();
    const resolved = path.resolve(filePath);
    const handle = binding.open(resolved);
    return new ArspinvIndex(resolved, binding, handle);
  }

  get isOpen(): boolean {
    return this.handle !== null;
  }

  query(
    queryVec: SparseQueryVector | Record<number, number>,
    topk: number,
    allowedChunkOrds?: Set<number> | readonly number[] | Int32Array | null,
  ): ZvecHit[] {
    if (this.handle === null) {
      throw new Error("ArspinvIndex is closed");
    }
    if (topk < 1 || topk > MAX_TOPK) {
      throw new Error(`topk ${topk} is outside 1..${MAX_TOPK}`);
    }
    if (this.stats.numDocs === 0 || this.stats.totalNnz === 0) {
      return [];
    }
    const { termIds, weights } = toTypedQuery(queryVec, this.stats.vocabSize);
    if (termIds.length === 0) {
      return [];
    }
    const allowedArr = toAllowedArray(allowedChunkOrds, this.stats.numDocs);
    if (allowedArr !== null && allowedArr.length === 0) {
      return [];
    }
    const res = this.binding.query(this.handle, termIds, weights, topk, allowedArr);
    return unpackHits(res);
  }

  async queryAsync(
    queryVec: SparseQueryVector | Record<number, number>,
    topk: number,
    allowedChunkOrds?: Set<number> | readonly number[] | Int32Array | null,
  ): Promise<ZvecHit[]> {
    if (this.handle === null) {
      throw new Error("ArspinvIndex is closed");
    }
    if (topk < 1 || topk > MAX_TOPK) {
      throw new Error(`topk ${topk} is outside 1..${MAX_TOPK}`);
    }
    if (this.stats.numDocs === 0 || this.stats.totalNnz === 0) {
      return [];
    }
    const { termIds, weights } = toTypedQuery(queryVec, this.stats.vocabSize);
    if (termIds.length === 0) {
      return [];
    }
    const allowedArr = toAllowedArray(allowedChunkOrds, this.stats.numDocs);
    if (allowedArr !== null && allowedArr.length === 0) {
      return [];
    }
    const res = await this.binding.queryAsync(this.handle, termIds, weights, topk, allowedArr);
    return unpackHits(res);
  }

  close(): void {
    if (this.handle !== null) {
      this.binding.close(this.handle);
      this.handle = null;
    }
  }
}
