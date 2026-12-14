/**
 * Shared constants, lifecycle state taxonomy, UTF-8 line/byte index, JSON helpers, and
 * bounded-concurrency executor for the pure TypeScript Hippocampal Wiki compiler (`wiki/common.ts`).
 */

import fs from "node:fs";
import path from "node:path";
import { extractOutermostJsonObject } from "../shared/openai-wire.ts";

export const PASS1_DEFAULT_EFFORT = "low" as const;
export const PASS234_DEFAULT_EFFORT = "medium" as const;
export const DEFAULT_RETRY_BACKOFF_MS: readonly number[] = [2000, 4000, 8000, 15000, 25000, 35000];
export const RETRYABLE_STATUS_CODES = new Set([429, 500, 502, 503, 504, 524, 529]);

export const VALID_STATES = new Set([
  "CONFIRMED_FACT",
  "DECIDED",
  "COMPLETED_SUCCEEDED",
  "FAILED",
  "OPEN_TODO",
  "PROPOSAL_ONLY",
  "SUPERSEDED",
  "PROPOSED",
  "IN_PROGRESS",
  "ATTEMPT_FAILED",
  "REPEATED_FAILURE",
]);

const LIFECYCLE_STATE_MAP: Record<string, string> = {
  PROPOSAL_ONLY: "PROPOSED",
  PROPOSED: "PROPOSED",
  OPEN_TODO: "IN_PROGRESS",
  IN_PROGRESS: "IN_PROGRESS",
  FAILED: "ATTEMPT_FAILED",
  ATTEMPT_FAILED: "ATTEMPT_FAILED",
  REPEATED_FAILURE: "REPEATED_FAILURE",
  SUPERSEDED: "SUPERSEDED",
  COMPLETED_SUCCEEDED: "COMPLETED_SUCCEEDED",
  DECIDED: "DECIDED",
  CONFIRMED_FACT: "CONFIRMED_FACT",
};

export const FAILURE_STATES = new Set(["FAILED", "ATTEMPT_FAILED", "REPEATED_FAILURE"]);
export const DEAD_END_STATES = new Set(["FAILED", "ATTEMPT_FAILED", "REPEATED_FAILURE", "SUPERSEDED"]);

export function normalizeLifecycleState(
  rawState: string | undefined,
  options: { repeatedFailureCount?: number } = {},
): string {
  const s = (rawState ?? "CONFIRMED_FACT").trim().toUpperCase();
  const mapped = LIFECYCLE_STATE_MAP[s] ?? (VALID_STATES.has(s) ? s : "CONFIRMED_FACT");
  if (FAILURE_STATES.has(mapped) && (options.repeatedFailureCount ?? 0) >= 2) {
    return "REPEATED_FAILURE";
  }
  return mapped;
}

const MONTHS: Record<string, number> = {
  january: 1,
  jan: 1,
  february: 2,
  feb: 2,
  march: 3,
  mar: 3,
  april: 4,
  apr: 4,
  may: 5,
  june: 6,
  jun: 6,
  july: 7,
  jul: 7,
  august: 8,
  aug: 8,
  september: 9,
  sep: 9,
  sept: 9,
  october: 10,
  oct: 10,
  november: 11,
  nov: 11,
  december: 12,
  dec: 12,
};

export const GENERIC_RESOLUTION_STOPWORDS = new Set([
  "the",
  "and",
  "for",
  "with",
  "from",
  "into",
  "about",
  "wix",
  "user",
  "users",
  "site",
  "page",
  "project",
  "feature",
  "product",
  "system",
  "service",
  "issue",
  "article",
  "team",
  "app",
  "plan",
  "account",
  "data",
  "settings",
  "option",
  "options",
  "management",
  "support",
  "help",
  "guide",
  "how",
  "session",
  "meeting",
  "slack",
  "pull",
  "request",
  "thread",
]);

export const BOILERPLATE_SKIP_LINE_RE = /^(?:-\s*Product Navigation Map:|\[Chronological Context:)/i;
export const TURN_LINE_RE = /^(?:\[D\d+:\d+\]\s+\[|\[(?:USER|ASSISTANT)\s*\|)/;
export const NUMBERED_FACT_RE = /^(\d+)\.\s+(.+)$/;
export const SRC_CITE_RE = /\[\[source:\s*([^\]#]+)#L(\d+)-L(\d+)\s*\(bytes\s+(\d+)\.\.(\d+)\)\]\]/g;
export const SHARED_MEDIA_LINE_RE = /\[(?:Shared\s+Image|Image|Photo|Attachment)\s*:\s*([^\]]+)\]/i;

const MONTH_PATTERN = Object.keys(MONTHS).join("|");
const ISO_YMD_RE = /\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b/;
const DMY_MONTH_RE = new RegExp(`\\b(\\d{1,2})\\s+(${MONTH_PATTERN}),?\\s+(\\d{4})\\b`, "i");
const MONTH_DY_RE = new RegExp(`\\b(${MONTH_PATTERN})\\s+(\\d{1,2}),?\\s+(\\d{4})\\b`, "i");
const MONTH_Y_RE = new RegExp(`\\b(${MONTH_PATTERN})\\s+(\\d{4})\\b`, "i");
const YM_RE = /\b(\d{4})-(\d{2})\b/;
const YEAR_RE = /\b((?:19|20)\d{2})\b/;

export function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Python-compatible Unicode code-point string slice (`s[start:end]`). */
export function pySlice(text: string, start?: number, end?: number): string {
  if (!/[\uD800-\uDFFF]/.test(text)) {
    return text.slice(start, end);
  }
  return Array.from(text).slice(start, end).join("");
}

/** Python-compatible Unicode code-point string length (`len(s)`). */
export function pyLen(text: string): number {
  if (!/[\uD800-\uDFFF]/.test(text)) {
    return text.length;
  }
  return Array.from(text).length;
}

/** Python-compatible lexicographical code-point string comparator (`(a > b) - (a < b)`). */
export function pyCmpStr(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function slugify(text: string, maxLen = 44): string {
  const s = text
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return (s.slice(0, maxLen) || "item").replace(/^_+|_+$/g, "") || "item";
}

export function normPhrase(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function dumpJsonlLine(obj: unknown): string {
  const raw = JSON.stringify(obj);
  return `${raw.replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029")}\n`;
}

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function pad4(n: number): string {
  return String(n).padStart(4, "0");
}

function pad5(n: number): string {
  return String(n).padStart(5, "0");
}

function formatUtcYmd(ms: number): string {
  const dt = new Date(ms);
  return `${pad4(dt.getUTCFullYear())}-${pad2(dt.getUTCMonth() + 1)}-${pad2(dt.getUTCDate())}`;
}

export function parseSortableIsoDate(rawExpr: string, anchorIso = ""): string {
  const s = (rawExpr || "").trim();
  if (!s) {
    return anchorIso || "0000-00-00";
  }

  let m = ISO_YMD_RE.exec(s);
  if (m) {
    const y = Number(m[1]);
    const mo = Number(m[2]);
    const d = Number(m[3]);
    if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  m = DMY_MONTH_RE.exec(s);
  if (m) {
    const d = Number(m[1]);
    const mo = MONTHS[m[2]!.toLowerCase()]!;
    const y = Number(m[3]);
    if (d >= 1 && d <= 31) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  m = MONTH_DY_RE.exec(s);
  if (m) {
    const mo = MONTHS[m[1]!.toLowerCase()]!;
    const d = Number(m[2]);
    const y = Number(m[3]);
    if (d >= 1 && d <= 31) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  m = MONTH_Y_RE.exec(s);
  if (m) {
    const mo = MONTHS[m[1]!.toLowerCase()]!;
    const y = Number(m[2]);
    return `${pad4(y)}-${pad2(mo)}-01`;
  }

  m = YM_RE.exec(s);
  if (m) {
    const y = Number(m[1]);
    const mo = Number(m[2]);
    if (mo >= 1 && mo <= 12) {
      return `${pad4(y)}-${pad2(mo)}-01`;
    }
  }

  const anchorMatch = /^(\d{4})-(\d{2})-(\d{2})$/.exec(anchorIso);
  if (anchorMatch) {
    const ay = Number(anchorMatch[1]);
    const am = Number(anchorMatch[2]);
    const ad = Number(anchorMatch[3]);
    const anchorDate = new Date(Date.UTC(ay, am - 1, ad));
    if (
      anchorDate.getUTCFullYear() === ay &&
      anchorDate.getUTCMonth() + 1 === am &&
      anchorDate.getUTCDate() === ad
    ) {
      const baseMs = anchorDate.getTime();
      const DAY_MS = 86_400_000;
      const low = s.toLowerCase();
      if (low.includes("yesterday")) return formatUtcYmd(baseMs - DAY_MS);
      if (low.includes("tomorrow")) return formatUtcYmd(baseMs + DAY_MS);
      if (low.includes("next month")) {
        const y = ay + (am === 12 ? 1 : 0);
        const mo = am === 12 ? 1 : am + 1;
        return `${pad4(y)}-${pad2(mo)}-01`;
      }
      if (low.includes("last month")) {
        const y = ay - (am === 1 ? 1 : 0);
        const mo = am === 1 ? 12 : am - 1;
        return `${pad4(y)}-${pad2(mo)}-01`;
      }
      if (low.includes("last week")) return formatUtcYmd(baseMs - 7 * DAY_MS);
      if (low.includes("next week")) return formatUtcYmd(baseMs + 7 * DAY_MS);
      if (low.includes("last year")) return `${pad4(ay - 1)}-01-01`;
    }
  }

  m = /ep(?:isode)?[_-]?0*(\d+)/i.exec(s);
  if (m) {
    return `ep-${pad5(Number(m[1]))}`;
  }

  m = YEAR_RE.exec(s);
  if (m) {
    return `${m[1]}-01-01`;
  }

  return anchorIso || "0000-00-00";
}

export class LineByteIndex {
  readonly lines: readonly string[];
  readonly lineStarts: readonly number[]; // 1-based; slot 0 unused
  readonly lineEnds: readonly number[]; // 1-based; slot 0 unused
  readonly totalBytes: number;

  constructor(
    lines: readonly string[],
    lineStarts: readonly number[],
    lineEnds: readonly number[],
    totalBytes: number,
  ) {
    this.lines = lines;
    this.lineStarts = lineStarts;
    this.lineEnds = lineEnds;
    this.totalBytes = totalBytes;
  }

  get numLines(): number {
    return this.lines.length;
  }

  spanBytes(startLine: number, endLine: number): [number, number] {
    if (this.numLines === 0) return [0, 0];
    const l1 = Math.max(1, Math.min(Math.trunc(startLine), this.numLines));
    const l2 = Math.max(l1, Math.min(Math.trunc(endLine), this.numLines));
    return [this.lineStarts[l1]!, this.lineEnds[l2]!];
  }

  lineForByte(bytePos: number): number {
    if (this.numLines === 0) return 1;
    const pos = Math.max(0, Math.min(Math.trunc(bytePos), Math.max(0, this.totalBytes - 1)));
    let lo = 1;
    let hi = this.numLines;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (pos < this.lineEnds[mid]!) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    return lo;
  }
}

export function computeLineByteIndex(rawText: string): LineByteIndex {
  const rawBytesLen = Buffer.byteLength(rawText, "utf-8");
  if (!rawText) {
    return new LineByteIndex([""], [0, 0], [0, 0], 0);
  }
  const plainLines: string[] = [];
  const starts: number[] = [0];
  const ends: number[] = [0];
  let offset = 0;

  let cursor = 0;
  while (cursor < rawText.length) {
    const lf = rawText.indexOf("\n", cursor);
    const cr = rawText.indexOf("\r", cursor);
    let lineEndIdx: number;
    let eolLen: number;
    if (cr !== -1 && (lf === -1 || cr < lf)) {
      lineEndIdx = cr;
      eolLen = rawText[cr + 1] === "\n" ? 2 : 1;
    } else if (lf !== -1) {
      lineEndIdx = lf;
      eolLen = 1;
    } else {
      lineEndIdx = rawText.length;
      eolLen = 0;
    }
    const rawSegment = rawText.slice(cursor, lineEndIdx + eolLen);
    const bLen = Buffer.byteLength(rawSegment, "utf-8");
    starts.push(offset);
    offset += bLen;
    ends.push(offset);
    plainLines.push(rawText.slice(cursor, lineEndIdx));
    cursor = lineEndIdx + eolLen;
  }

  if (offset !== rawBytesLen) {
    throw new Error(`UTF-8 byte accumulation mismatch: ${offset} != ${rawBytesLen}`);
  }
  return new LineByteIndex(plainLines, starts, ends, offset);
}

export function atomicWriteFile(filePath: string, content: string): void {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${filePath}.tmp.${process.pid}.${Date.now()}.${Math.random().toString(16).slice(2, 8)}`;
  try {
    fs.writeFileSync(tmpPath, content, "utf-8");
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

function sortJsonValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortJsonValue);
  }
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const k of Object.keys(obj).sort()) {
      const v = obj[k];
      if (v !== undefined) {
        sorted[k] = sortJsonValue(v);
      }
    }
    return sorted;
  }
  return value;
}

export function canonicalJson(value: unknown): string {
  return JSON.stringify(sortJsonValue(value));
}

export function parseJsonObject(raw: string): Record<string, unknown> | undefined {
  let trimmed = (raw || "").trim();
  if (!trimmed) return undefined;
  const fenceMatch = /^```(?:json)?\s*\n?([\s\S]*?)\n?```$/i.exec(trimmed);
  if (fenceMatch) {
    trimmed = fenceMatch[1]!.trim();
  }
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // fall through to outermost extraction
  }
  return extractOutermostJsonObject(trimmed);
}

export async function mapWithConcurrency<T, R>(
  items: readonly T[],
  maxWorkers: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const workers = Math.max(1, Math.min(Math.trunc(maxWorkers) || 1, items.length));
  const out = new Array<R>(items.length);
  if (workers === 1) {
    for (let i = 0; i < items.length; i += 1) {
      out[i] = await fn(items[i]!, i);
    }
    return out;
  }

  let nextIdx = 0;
  const runWorker = async (): Promise<void> => {
    while (true) {
      const idx = nextIdx;
      nextIdx += 1;
      if (idx >= items.length) return;
      out[idx] = await fn(items[idx]!, idx);
    }
  };

  await Promise.all(Array.from({ length: workers }, () => runWorker()));
  return out;
}
