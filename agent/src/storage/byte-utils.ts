/**
 * UTF-8 Byte-Exact Utilities, Lexical Tokenization, Markdown Table Helpers & ReadReceipt Crypto (`storage/byte-utils.ts`)
 */

import { createHash } from "node:crypto";
import type { ByteRange, DocTreeNode, ReadReceipt } from "../contracts/storage.ts";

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
export function chooseNaturalUtf8Split(
  buf: Buffer,
  start: number,
  targetEnd: number,
  maxEnd: number,
): number {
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

export function isMarkdownTableRow(line: string): boolean {
  const trimmed = line.trim();
  return trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length >= 3;
}

export function isMarkdownTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|[\s:-]+(\|[\s:-]+)+\|$/.test(trimmed);
}

export interface LineByteSpan {
  text: string;
  startByte: number;
  endByte: number;
}

export function splitBufferIntoLines(
  buf: Buffer,
  rangeStart: number,
  rangeEnd: number,
): LineByteSpan[] {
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

export function truncateUtf8Safe(text: string, maxBytes: number): string {
  const buf = Buffer.from(text, "utf-8");
  if (buf.length <= maxBytes) return text;
  let end = Math.max(0, maxBytes);
  while (end > 0 && (buf[end]! & 0b1100_0000) === 0b1000_0000) {
    end -= 1;
  }
  return buf.subarray(0, end).toString("utf-8");
}
