/**
 * Pure TypeScript `ARSPINV1` Binary Inverted Index Writer (`arspinv-writer.ts`).
 *
 * Writes memory-mapped Block-Max WAND / TAAT CSC inverted indexes (`neural_sparse.inv`)
 * directly consumable by `native/arspinv_napi/arspinv_napi.cc` (`ArspinvIndex`), eliminating
 * any Python dependency when building `neural_sparse` snapshot artifacts.
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const ARSPINV_MAGIC = "ARSPINV1";
export const ARSPINV_FORMAT_VERSION = 1;
export const ARSPINV_DEFAULT_BLOCK_SIZE = 128;
export const ARSPINV_HEADER_BYTES = 64;

export type SparsePostingVector = Readonly<Record<number, number>>;

export interface SparsePostingDocEntry {
  docOrd: number;
  vector: SparsePostingVector;
}

export interface ArspinvWriteOptions {
  outputPath: string;
  numDocs: number;
  vocabSize?: number;
  blockSize?: number;
  flags?: number;
  /**
   * Sparse document vectors either indexed `0..numDocs-1` as an array,
   * or provided as an iterable of `{ docOrd, vector }` items.
   */
  postings: ReadonlyArray<SparsePostingVector> | Iterable<SparsePostingDocEntry>;
}

export interface ArspinvWriteResult {
  outputPath: string;
  numDocs: number;
  vocabSize: number;
  blockSize: number;
  totalNnz: number;
  totalBlocks: number;
  fileBytes: number;
}

function align8(offset: number): number {
  return (offset + 7) & ~7;
}

function isPostingVectorArray(
  postings: ReadonlyArray<SparsePostingVector> | Iterable<SparsePostingDocEntry>,
): postings is ReadonlyArray<SparsePostingVector> {
  if (!Array.isArray(postings)) return false;
  if (postings.length === 0) return true;
  const first = postings[0] as unknown;
  if (
    typeof first === "object" &&
    first !== null &&
    typeof (first as { docOrd?: unknown }).docOrd === "number" &&
    "vector" in first
  ) {
    return false;
  }
  return true;
}

interface ValidTermPosting {
  termId: number;
  weight: number;
}

function extractValidTerms(vec: SparsePostingVector | undefined | null): {
  terms: ValidTermPosting[];
  maxTermId: number;
} {
  if (!vec) return { terms: [], maxTermId: -1 };
  const terms: ValidTermPosting[] = [];
  let maxTermId = -1;
  for (const rawKey of Object.keys(vec)) {
    const termId = Number(rawKey);
    if (!Number.isInteger(termId) || termId < 0) continue;
    const rawWeight = (vec as Record<string, number>)[rawKey];
    if (typeof rawWeight !== "number" || !Number.isFinite(rawWeight) || rawWeight <= 0) continue;
    const f32Weight = Math.fround(rawWeight);
    if (f32Weight <= 0) continue;
    terms.push({ termId, weight: f32Weight });
    if (termId > maxTermId) maxTermId = termId;
  }
  return { terms, maxTermId };
}

function normalizeEntries(
  numDocs: number,
  postings: ReadonlyArray<SparsePostingVector> | Iterable<SparsePostingDocEntry>,
): { docs: SparsePostingDocEntry[]; maxTermId: number } {
  const docs: SparsePostingDocEntry[] = [];
  let maxTermId = -1;
  let prevDocOrd = -1;
  let needsSort = false;
  let hasDuplicates = false;

  if (isPostingVectorArray(postings)) {
    const limit = Math.min(numDocs, postings.length);
    for (let docOrd = 0; docOrd < limit; docOrd += 1) {
      const vec = postings[docOrd];
      if (!vec) continue;
      for (const rawKey of Object.keys(vec)) {
        const termId = Number(rawKey);
        if (!Number.isInteger(termId) || termId < 0) continue;
        const w = (vec as Record<string, number>)[rawKey];
        if (typeof w === "number" && Number.isFinite(w) && Math.fround(w) > 0 && termId > maxTermId) {
          maxTermId = termId;
        }
      }
      docs.push({ docOrd, vector: vec });
    }
    return { docs, maxTermId };
  }

  for (const item of postings) {
    if (!item || !Number.isInteger(item.docOrd) || item.docOrd < 0 || item.docOrd >= numDocs) {
      continue;
    }
    if (item.docOrd === prevDocOrd) {
      hasDuplicates = true;
    } else if (item.docOrd < prevDocOrd) {
      needsSort = true;
    }
    prevDocOrd = item.docOrd;
    for (const rawKey of Object.keys(item.vector ?? {})) {
      const termId = Number(rawKey);
      if (!Number.isInteger(termId) || termId < 0) continue;
      const w = (item.vector as Record<string, number>)[rawKey];
      if (typeof w === "number" && Number.isFinite(w) && Math.fround(w) > 0 && termId > maxTermId) {
        maxTermId = termId;
      }
    }
    docs.push({ docOrd: item.docOrd, vector: item.vector });
  }

  if (needsSort) {
    docs.sort((a, b) => a.docOrd - b.docOrd);
    for (let i = 1; i < docs.length; i += 1) {
      if (docs[i]!.docOrd === docs[i - 1]!.docOrd) {
        hasDuplicates = true;
        break;
      }
    }
  }

  if (hasDuplicates && docs.length > 1) {
    const deduped: SparsePostingDocEntry[] = [];
    for (const entry of docs) {
      const last = deduped[deduped.length - 1];
      if (last && last.docOrd === entry.docOrd) {
        last.vector = entry.vector;
      } else {
        deduped.push({ docOrd: entry.docOrd, vector: entry.vector });
      }
    }
    return { docs: deduped, maxTermId };
  }

  return { docs, maxTermId };
}

function writeTypedArrayLe(fd: number, arr: ArrayBufferView, offsetStart: number): number {
  let off = offsetStart;
  const aligned = align8(off);
  if (aligned > off) {
    fs.writeSync(fd, Buffer.alloc(aligned - off));
    off = aligned;
  }
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  if (bytes.byteLength > 0) {
    const chunkSize = 16 * 1024 * 1024;
    for (let pos = 0; pos < bytes.byteLength; pos += chunkSize) {
      const slice = bytes.subarray(pos, Math.min(bytes.byteLength, pos + chunkSize));
      let written = 0;
      while (written < slice.byteLength) {
        written += fs.writeSync(fd, slice, written, slice.byteLength - written);
      }
    }
    off += bytes.byteLength;
  }
  return off;
}

/**
 * Build and atomically write an `ARSPINV1` little-endian binary sparse inverted index.
 */
export function writeArspinvIndex(options: ArspinvWriteOptions): ArspinvWriteResult {
  if (os.endianness() !== "LE") {
    throw new Error(`writeArspinvIndex requires little-endian host CPU, got ${os.endianness()}`);
  }
  const numDocs = Math.trunc(options.numDocs);
  const blockSize = Math.trunc(options.blockSize ?? ARSPINV_DEFAULT_BLOCK_SIZE);
  const flags = Math.trunc(options.flags ?? 0);
  if (!Number.isInteger(numDocs) || numDocs < 0) {
    throw new Error(`Invalid numDocs for ARSPINV1: ${options.numDocs}`);
  }
  if (!Number.isInteger(blockSize) || blockSize < 1) {
    throw new Error(`Invalid blockSize for ARSPINV1: ${options.blockSize}`);
  }

  const outputPath = path.resolve(options.outputPath);
  const parentDir = path.dirname(outputPath);
  fs.mkdirSync(parentDir, { recursive: true });

  const { docs, maxTermId } = normalizeEntries(numDocs, options.postings);
  const requestedVocab = Math.max(0, Math.trunc(options.vocabSize ?? 0));
  const vocabSize = Math.max(requestedVocab, maxTermId >= 0 ? maxTermId + 1 : 0);

  // Pass 1: count posting lengths per term across ascending docOrd entries.
  const termCounts = new Int32Array(vocabSize);
  let totalNnz = 0;
  for (const entry of docs) {
    const { terms } = extractValidTerms(entry.vector);
    for (const t of terms) {
      termCounts[t.termId] = (termCounts[t.termId] ?? 0) + 1;
      totalNnz += 1;
    }
  }

  const indptr = new BigInt64Array(vocabSize + 1);
  const blockPtr = new BigInt64Array(vocabSize + 1);
  const writePos = new BigInt64Array(vocabSize);

  let nnzAcc = 0n;
  let blockAcc = 0n;
  for (let t = 0; t < vocabSize; t += 1) {
    indptr[t] = nnzAcc;
    writePos[t] = nnzAcc;
    blockPtr[t] = blockAcc;
    const count = termCounts[t] ?? 0;
    nnzAcc += BigInt(count);
    if (count > 0) {
      blockAcc += BigInt(Math.ceil(count / blockSize));
    }
  }
  indptr[vocabSize] = nnzAcc;
  blockPtr[vocabSize] = blockAcc;

  const totalBlocks = Number(blockAcc);
  const outDocIds = new Int32Array(totalNnz);
  const outWeights = new Float32Array(totalNnz);

  // Pass 2: scatter ascending docOrd postings into CSC contiguous slices.
  for (const entry of docs) {
    const { terms } = extractValidTerms(entry.vector);
    for (const t of terms) {
      const pos = Number(writePos[t.termId]!);
      writePos[t.termId] = BigInt(pos + 1);
      outDocIds[pos] = entry.docOrd;
      outWeights[pos] = t.weight;
    }
  }

  const blockMaxDoc = new Int32Array(totalBlocks);
  const blockMaxWeight = new Float32Array(totalBlocks);
  for (let t = 0; t < vocabSize; t += 1) {
    const start = Number(indptr[t]!);
    const end = Number(indptr[t + 1]!);
    if (end <= start) continue;
    let bIdx = Number(blockPtr[t]!);
    for (let pos = start; pos < end; pos += blockSize) {
      const bEnd = Math.min(end, pos + blockSize);
      blockMaxDoc[bIdx] = outDocIds[bEnd - 1]!;
      let maxW = 0;
      for (let p = pos; p < bEnd; p += 1) {
        const w = outWeights[p]!;
        if (w > maxW) maxW = w;
      }
      blockMaxWeight[bIdx] = maxW;
      bIdx += 1;
    }
  }

  const tmpPath = `${outputPath}.tmp.${process.pid}.${Date.now()}`;
  const header = Buffer.alloc(ARSPINV_HEADER_BYTES);
  header.write(ARSPINV_MAGIC, 0, "ascii");
  header.writeUInt32LE(ARSPINV_FORMAT_VERSION, 8);
  header.writeUInt32LE(blockSize, 12);
  header.writeUInt32LE(numDocs, 16);
  header.writeUInt32LE(vocabSize, 20);
  header.writeBigUInt64LE(BigInt(totalNnz), 24);
  header.writeBigUInt64LE(BigInt(totalBlocks), 32);
  header.writeUInt32LE(flags >>> 0, 40);

  let fd: number | null = null;
  try {
    fd = fs.openSync(tmpPath, "w");
    fs.writeSync(fd, header);
    let offset = ARSPINV_HEADER_BYTES;
    offset = writeTypedArrayLe(fd, indptr, offset);
    offset = writeTypedArrayLe(fd, blockPtr, offset);
    offset = writeTypedArrayLe(fd, outDocIds, offset);
    offset = writeTypedArrayLe(fd, outWeights, offset);
    offset = writeTypedArrayLe(fd, blockMaxDoc, offset);
    offset = writeTypedArrayLe(fd, blockMaxWeight, offset);
    const finalSize = align8(offset);
    if (finalSize > offset) {
      fs.writeSync(fd, Buffer.alloc(finalSize - offset));
    }
    fs.fsyncSync(fd);
    fs.closeSync(fd);
    fd = null;
    fs.renameSync(tmpPath, outputPath);
    return {
      outputPath,
      numDocs,
      vocabSize,
      blockSize,
      totalNnz,
      totalBlocks,
      fileBytes: finalSize,
    };
  } catch (err) {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        // ignore close failure on cleanup
      }
    }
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
