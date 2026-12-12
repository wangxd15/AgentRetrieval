/**
 * Retrieval Constants, Query Sanitization, Adaptive Channel Weighting & Candidate Aggregation (`retrieval/query-utils.ts`)
 */

import type { ZvecHit } from "./arspinv-index.ts";

export const RPC_VERSION = "1.5.0";
export const MAX_TOPK = 100_000;
export const SPARSE_QUERY_CACHE_MAX = 512;
export const JEV_SESSION_CACHE_MAX = 32_768;

// Pinned SAG2/JEV constants (strategy/jev_config.py)
export const JEV_POOL = 100;
export const JEV_PROTECTED = 5;
export const JEV_SEED_K = 10;
export const JEV_TERM_LIMIT = 20;
export const JEV_PHRASE_CANDIDATE_LIMIT = 2000;
export const JEV_PER_PHRASE_CANDIDATE_LIMIT = 1457;
export const JEV_MAX_DEPTH = 1000;
export const JEV_FUSION_OFFSET = 61;
export const JEV_RANKING_TERM_LIMIT = 80;

export const CAPITALIZED_ENTITY_RE = /\b(?:[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,}){0,3})\b/g;
export const QUOTED_ENTITY_RE = /"([^"\n]{2,64})"|'([^'\n]{2,64})'/;
export const METADATA_EXPR_RE =
  /\bmetadata\s*[:.]\s*(?:[A-Za-z0-9_.-]+\s*[:=]\s*)?(?:"[^"]*"|'[^']*'|[^\s()]+)/gi;
export const METADATA_BARE_RE = /\bmetadata\s*:/gi;
export const SPARSE_OP_SYMBOLS_RE = /&&|\|\||[(){}\[\]"]/g;
export const BOUNDARY_SINGLE_QUOTE_RE = /(?<!\w)'|'(?!\w)/g;
export const BOOLEAN_KEYWORD_RE = /\b(?:AND|OR|NOT)\b/g;
export const CODE_OR_DATE_RE =
  /(?:\b[A-Z]{2,}[_-]?\d+\b|\b[a-z]+\d+[a-z0-9_-]*\b|\b\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|\b(?:0x)?[0-9a-f]{6,}\b|\bv?\d+\.\d+(?:\.\d+)?\b|`[^`]+`|\b[a-z]+_[a-z0-9_]+\b)/;
export const DIGIT_TOKEN_RE = /\b\d+(?:\.\d+)?\b/;
export const HEX_ID_RE = /\b[0-9a-fA-F]{24,64}\b/g;
export const HEX_ID_FULL_RE = /^[0-9a-fA-F]{24,64}$/;
export const WIKI_SOURCE_PTR_RE =
  /\[\[source:\s*([^#\]]+?)(?:#L\d+(?:-L\d+)?)?\s*\(bytes\s+(\d+)\.\.(\d+)\)\]\]/g;
export const RM3_OPAQUE_ID_RE =
  /(?:\beid_[0-9a-z_-]{2,24}\b|\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8,23}\b|\b[0-9a-f]{24,64}\b)/i;
export const RM3_OPAQUE_ID_FULL_RE =
  /^(?:\beid_[0-9a-z_-]{2,24}\b|(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8,23}|[0-9a-f]{24,64})$/i;

export const INSTRUCTION_PREFIX_RE =
  /^(?:please\s+)?(?:find|locate|search(?:\s+for)?|look\s+up|retrieve)\s+(?:(?:all|any|explicit|relevant|exact|specific)\s+)*(?:documents?|passages?|sections?|docs?|articles?|chunks?|explicit\s+statements?|explicit\s+mentions?|mentions?|a\s+dedicated\s+doc(?:ument)?|an?\s+explicit\s+mention)(?:\s+(?:that|which|literally|explicitly|co-locating|mentioning|containing|with|of|about|on|for))*\s+/i;

export const ISO_OR_SLASH_DATE_RE = /\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b/g;
export const TEXTUAL_DATE_RE =
  /\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b/gi;

export const LEADING_STARTER_RE =
  /^\s*(?:What|Who|Where|When|Which|Why|How|Whose|Whom|Is|Are|Was|Were|Did|Does|Do|Can|Could|Should|Would|Find|Identify|Determine|Locate|Check|Verify|List|Compare|Extract|Search|Resolve|Confirm|Calculate|Count|Name)\b\s*/;

const MONTH_INFO: Record<number, [string, string]> = {
  1: ["January", "Jan"],
  2: ["February", "Feb"],
  3: ["March", "Mar"],
  4: ["April", "Apr"],
  5: ["May", "May"],
  6: ["June", "Jun"],
  7: ["July", "Jul"],
  8: ["August", "Aug"],
  9: ["September", "Sep"],
  10: ["October", "Oct"],
  11: ["November", "Nov"],
  12: ["December", "Dec"],
};

const MONTH_NAME_TO_NUM: Record<string, number> = (() => {
  const m: Record<string, number> = {};
  for (const [numStr, [full, abbr]] of Object.entries(MONTH_INFO)) {
    const num = Number(numStr);
    m[full.toLowerCase()] = num;
    m[abbr.toLowerCase()] = num;
    if (num === 9) m["sept"] = 9;
  }
  return m;
})();

export function roundNum(val: number, digits: number): number {
  return Number(val.toFixed(digits));
}

export function lruGet<K, V>(map: Map<K, V>, key: K): V | undefined {
  const val = map.get(key);
  if (val !== undefined) {
    map.delete(key);
    map.set(key, val);
  }
  return val;
}

export function lruSet<K, V>(map: Map<K, V>, key: K, val: V, maxSize: number): void {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= maxSize) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
  map.set(key, val);
}

export function sanitizeNeuralSparseQuery(queryText: string): string {
  if (!queryText) return "";
  return String(queryText)
    .replace(METADATA_EXPR_RE, " ")
    .replace(METADATA_BARE_RE, " ")
    .replace(SPARSE_OP_SYMBOLS_RE, " ")
    .replace(BOUNDARY_SINGLE_QUOTE_RE, " ")
    .replace(BOOLEAN_KEYWORD_RE, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .join(" ");
}

export function stripQueryInstructionPrefix(queryText: string): string {
  const raw = String(queryText || "").trim();
  if (!raw) return "";
  const stripped = raw.replace(INSTRUCTION_PREFIX_RE, "").trim();
  if (stripped && stripped.split(/\s+/).length >= 2) {
    return stripped;
  }
  return raw;
}

export function buildScopedDateRegex(text: string): string | null {
  if (!text) return null;
  const cleaned = text.replace(/\[?\bcurrent\s+date\s*:[^\]\n]*\]?/gi, " ");
  const dates: Array<[number, number, number]> = [];
  for (const m of cleaned.matchAll(ISO_OR_SLASH_DATE_RE)) {
    const y = Number(m[1]);
    const mo = Number(m[2]);
    const d = Number(m[3]);
    if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) dates.push([y, mo, d]);
  }
  for (const m of cleaned.matchAll(TEXTUAL_DATE_RE)) {
    const mo = MONTH_NAME_TO_NUM[m[1]!.toLowerCase().replace(/\.$/, "")] ?? 0;
    const d = Number(m[2]);
    const y = Number(m[3]);
    if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) dates.push([y, mo, d]);
  }
  if (dates.length === 0) return null;
  const [y, mo, d] = dates[0]!;
  const mPad = mo < 10 ? `0?${mo}` : String(mo);
  const dPad = d < 10 ? `0?${d}` : String(d);
  const [fullM, abbrM] = MONTH_INFO[mo]!;
  let monthPat = fullM !== abbrM ? `(?:${fullM}|${abbrM}\\.?)` : fullM;
  if (mo === 9) monthPat = "(?:September|Sept?\\.?)";
  return `(?:\\b${y}[-/]${mPad}[-/]${dPad}\\b|\\b${monthPat}\\s+${dPad}(?:st|nd|rd|th)?,?\\s+${y}\\b)`;
}

export function computeBm25Sharpness(hits: readonly ZvecHit[]): number {
  if (hits.length === 0) return 1.0;
  if (hits.length < 5) return 1.5;
  const top1 = hits[0]!.score;
  const k = Math.min(10, hits.length);
  let sum = 0;
  for (let i = 0; i < k; i++) sum += hits[i]!.score;
  const meanTopK = sum / k;
  return top1 / Math.max(meanTopK, 1e-6);
}

export function computeAdaptiveChannelWeights(params: {
  queryText: string;
  bm25Hits: readonly ZvecHit[];
  sparseHits: readonly ZvecHit[] | null;
  wpShatter: number;
  preference: string;
  sparseAvailable: boolean;
}): [number, number] {
  const pref = (params.preference || "auto").trim().toLowerCase();
  if (pref === "bm25" || !params.sparseAvailable) return [1.0, 0.0];
  if (pref === "sparse") return [0.0, 1.0];
  if (pref === "hybrid") return [0.55, 0.45];

  const bSharp = computeBm25Sharpness(params.bm25Hits);
  const qt = params.queryText || "";
  const hasCodeOrDate = CODE_OR_DATE_RE.test(qt);
  if (hasCodeOrDate || params.wpShatter >= 2) {
    return [0.78, 0.22];
  }
  if (params.sparseHits === null) {
    if (bSharp < 1.28) return [0.2, 0.8];
    if (params.wpShatter >= 1 || DIGIT_TOKEN_RE.test(qt) || QUOTED_ENTITY_RE.test(qt)) {
      return [0.58, 0.42];
    }
    return [0.45, 0.55];
  }
  const sSharp = computeBm25Sharpness(params.sparseHits);
  const eb = Math.max(0.04, bSharp - 1.0);
  const es = Math.max(0.04, sSharp - 1.0);
  let wB = eb / (eb + es);
  if (params.wpShatter >= 1 || QUOTED_ENTITY_RE.test(qt)) {
    wB += 0.12;
  }
  wB = roundNum(Math.min(0.84, Math.max(0.16, wB)), 4);
  return [wB, roundNum(1.0 - wB, 4)];
}

export function buildZvecOrdFilter(chunkOrds: Set<number> | null): string | null {
  if (chunkOrds === null || chunkOrds.size === 0 || chunkOrds.size > 2048) {
    return null;
  }
  const sorted = Array.from(chunkOrds).sort((a, b) => a - b);
  return `chunk_ord in (${sorted.join(", ")})`;
}

export class CandAgg {
  readonly chunkOrd: number;
  bestScore = 0.0;
  bestTier: "STRICT" | "MODERATE" | "LOOSE_REGEX" = "MODERATE";
  matchedConditionId: string | null = null;
  qiIds: string[] = [];
  anchors: string[] = [];
  layer2Hits = 0;
  rrfScore = 0.0;

  constructor(chunkOrd: number) {
    this.chunkOrd = chunkOrd;
  }

  recordScore(score: number, condId: string): void {
    if (condId && (this.matchedConditionId === null || score >= this.bestScore)) {
      this.matchedConditionId = condId;
    }
    if (score > this.bestScore) {
      this.bestScore = score;
    }
  }
}
