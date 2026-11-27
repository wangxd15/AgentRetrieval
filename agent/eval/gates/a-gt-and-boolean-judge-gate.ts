/**
 * Gate (a): Outcome Ground-Truth, Heterogeneous `JEV-1.14.0` Boolean Judge, & `[F1]~[F5]` Funnel
 *
 * Implements:
 * - Short-circuited `(c) -> (b) -> (a)` evaluation emitting Schema v1.5.0 `QueryEvaluationVerdict`
 * - Exact Evidence Recall@K with mandatory `|G_q| === 0` denominator exclusion (`EnterpriseRAG-Bench` / `LongMemEval`)
 * - Deterministic `LongMemEval` evaluators (`mc_choice_match`, `norm_phrase_set_match`, `norm_phrase_set_match_ordered`)
 * - Cached heterogeneous `jev-1.14.0` boolean checklist judging for unanswerable abstention,
 *   semantic exact equivalence (`MuSiQue`), explicit nuggets (`EnterpriseRAG-Bench`), and decomposed clauses (`WixQA`)
 * - `[F1]~[F5]` failure attribution funnel
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ClassifierQuestion,
} from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import {
  QueryEvaluationVerdictSchema,
  validateContract,
  type FunnelFailureBucket,
  type NormalizedEvalQuery,
  type QueryEvaluationVerdict,
} from "../../src/contracts/core-schemas.ts";
import {
  collectSessionDiscoveredDocIds,
  collectSessionReadDocIds,
  evaluateTrajectoryAndReceiptGate,
  type PhysicalReceiptVerifier,
} from "./b-trajectory-and-receipt-gate.ts";
import { evaluateToolAndLoopGate } from "./c-tool-and-loop-gate.ts";
import type { EvaluatedQueryRecord, RecordedQuerySession } from "./types.ts";

const STOPWORDS = new Set([
  "a",
  "an",
  "the",
  "is",
  "are",
  "was",
  "were",
  "be",
  "been",
  "being",
  "in",
  "on",
  "at",
  "to",
  "for",
  "of",
  "with",
  "by",
  "from",
  "and",
  "or",
  "as",
  "that",
  "this",
  "it",
  "its",
  "does",
  "do",
  "did",
]);

const ABSTENTION_PATTERNS: RegExp[] = [
  /\bnot found\b/i,
  /\bcannot be answered\b/i,
  /\bnot answerable\b/i,
  /\bcannot determine\b/i,
  /\bunable to determine\b/i,
  /\bno sufficient\b/i,
  /\binsufficient (evidence|information|details|data)\b/i,
  /\bdoes not (contain|mention|specify|provide|state|include)\b/i,
  /\bdo not (contain|mention|specify|provide|state|include)\b/i,
  /\bnot (mentioned|specified|provided|stated|found|available) in\b/i,
  /\bnot explicitly (mentioned|stated|specified|provided)\b/i,
  /\blacks? (the )?(required |requested |sufficient )?(information|evidence|details)\b/i,
  /\bno information\b/i,
  /\bunanswerable\b/i,
  /未提及|未找到|无法确定|无法回答|没有相关|缺乏足够/,
];

export type JudgeTier =
  | "tier1_exact"
  | "tier2_coverage"
  | "tier3_llm_judge"
  | "tier3_offline_fallback";

const NEGATIVE_EXPLANATION_PATTERNS: RegExp[] = [
  /\bthere (?:is|are|was|were) no\b/i,
  /\b(?:no|none|never|neither|nothing) (?:mention|mentioned|record|records|evidence|reference|references|label|labels|checkbox|item|items|such|available|found)\b/i,
  /\b(?:did|do|does|has|have|had|is|are|was|were|could|can) not\b/i,
  /\b(?:didn't|doesn't|don't|isn't|aren't|wasn't|weren't|hasn't|haven't|cannot|can't)\b/i,
  /\bnot (?:discuss|discussed|ask|asked|buy|bought|own|owned|have|had|use|used|visit|visited|take|took|attend|attended|present|exist|included|shown|listed)\b/i,
  /\bno longer\b/i,
  /\bnever\b/i,
];

export function detectExplicitAbstention(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  return ABSTENTION_PATTERNS.some((re) => re.test(trimmed));
}

function isEffectiveAbstentionForAnswerable(cand: string, boxed = extractBoxedAnswer(cand)): boolean {
  if (boxed.hasBoxed && boxed.value.trim().length > 0 && !detectExplicitAbstention(boxed.value)) {
    return false;
  }
  return detectExplicitAbstention(cand);
}

export function detectNegativeExplanationCue(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  if (detectExplicitAbstention(trimmed)) return true;
  return NEGATIVE_EXPLANATION_PATTERNS.some((re) => re.test(trimmed));
}

export function stripLatexFormatting(text: string): string {
  let out = text.replace(/\\\(|\\\)|\\\[|\\\]|\$\$|\$/g, " ");
  for (let i = 0; i < 6; i += 1) {
    const next = out
      .replace(/\\(?:text|mathrm|mathbf|textbf|textit|emph|operatorname|mbox|textrm|mathsf)\{([^{}]*)\}/g, "$1")
      .replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, "$1 / $2")
      .replace(/\\sqrt\{([^{}]*)\}/g, "sqrt $1");
    if (next === out) break;
    out = next;
  }
  return out
    .replace(/\\(?:left|right)\b/g, " ")
    .replace(/\\%/g, "%")
    .replace(/\\&/g, "&")
    .replace(/\\[,;:! ]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function extractBoxedAnswer(text: string): { hasBoxed: boolean; value: string } {
  const token = "\\boxed{";
  let lastIdx = text.lastIndexOf(token);
  if (lastIdx < 0) {
    return { hasBoxed: false, value: "" };
  }
  while (lastIdx >= 0) {
    let depth = 1;
    let i = lastIdx + token.length;
    while (i < text.length && depth > 0) {
      const ch = text[i]!;
      if (ch === "{") depth += 1;
      else if (ch === "}") depth -= 1;
      i += 1;
    }
    if (depth === 0) {
      return { hasBoxed: true, value: text.slice(lastIdx + token.length, i - 1).trim() };
    }
    lastIdx = text.lastIndexOf(token, lastIdx - 1);
  }
  return { hasBoxed: false, value: "" };
}

function extractCandidateConciseLine(text: string): string {
  const boxed = extractBoxedAnswer(text);
  if (boxed.hasBoxed && boxed.value) {
    return boxed.value;
  }
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length === 0) return "";
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const m = lines[i]!.match(/^(?:\*\*)?(?:final\s*answer|answer)(?:\*\*)?\s*[:\-]\s*(.+)$/i);
    if (m?.[1]?.trim()) {
      return m[1].trim().replace(/^\*\*|\*\*$/g, "").replace(/\.$/, "").trim();
    }
  }
  const last = lines[lines.length - 1]!;
  if (last.length > 120 && lines[0]!.length <= 80) {
    return lines[0]!.replace(/^\*\*|\*\*$/g, "").replace(/\.$/, "").trim();
  }
  return last.replace(/^(?:\*\*)?(?:final\s*answer|answer)(?:\*\*)?\s*[:\-]\s*/i, "").trim();
}

export function normalizeExactText(text: string): string {
  return stripLatexFormatting(text)
    .normalize("NFKD")
    .replace(/\p{M}+/gu, "")
    .toLowerCase()
    .replace(/[\u2010-\u2015\-]/g, " ")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\b(a|an|the)\b/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

const RUBRIC_NUMBER_WORDS: ReadonlyArray<readonly [string, string]> = [
  ["0", "zero"],
  ["1", "one"],
  ["2", "two"],
  ["3", "three"],
  ["4", "four"],
  ["5", "five"],
  ["6", "six"],
  ["7", "seven"],
  ["8", "eight"],
  ["9", "nine"],
  ["10", "ten"],
  ["11", "eleven"],
  ["12", "twelve"],
  ["13", "thirteen"],
  ["14", "fourteen"],
  ["15", "fifteen"],
  ["16", "sixteen"],
  ["17", "seventeen"],
  ["18", "eighteen"],
  ["19", "nineteen"],
  ["20", "twenty"],
  ["1", "once"],
  ["2", "twice"],
  ["1st", "first"],
  ["2nd", "second"],
  ["3rd", "third"],
  ["4th", "fourth"],
  ["5th", "fifth"],
];

const RUBRIC_MONTH_NAMES = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
] as const;

export function expandRubricGoldAlternatives(goldRaw: string): string[] {
  const trimmed = goldRaw.trim();
  if (!trimmed) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  const push = (val: string) => {
    const clean = val.replace(/\s+/g, " ").trim();
    if (!clean || seen.has(clean.toLowerCase())) return;
    seen.add(clean.toLowerCase());
    out.push(clean);
  };

  push(trimmed);

  // Strip parenthetical clarifications and capture concise parenthetical aliases
  const withoutParens = trimmed.replace(/\s*\(([^()]{1,64})\)/g, (_m, inner: string) => {
    const cleanedInner = inner.trim();
    if (
      cleanedInner.length >= 2 &&
      !/^(?:optional|any|approx|approximate|approximately|or similar|e\.g\.|i\.e\.|etc\.?)/i.test(
        cleanedInner,
      )
    ) {
      push(cleanedInner);
    }
    return " ";
  });
  push(withoutParens);

  // Split explicit "A / B" or "A or B" alternatives inside short clauses (skip URLs & MM/DD/YYYY dates)
  if (!/https?:\/\//i.test(trimmed) && !/\b\d{1,2}\/\d{1,2}\/\d{2,4}\b/.test(trimmed)) {
    const slashParts = trimmed
      .split(/\s+\/\s+|\s+\|\s+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (slashParts.length > 1) {
      for (const p of slashParts) push(p);
    }
    const orParts = trimmed
      .split(/\s+\bor\b\s+/i)
      .map((s) => s.trim())
      .filter((s) => s.length >= 2 && s.split(/\s+/).length <= 8);
    if (orParts.length > 1) {
      for (const p of orParts) push(p);
    }
  }

  // Expand ISO dates <-> "Month D, YYYY", currency "$N" <-> "N dollars", and number words <-> digits
  const snapshot = [...out];
  for (const variant of snapshot) {
    const isoMatch = variant.match(/\b(\d{4})-(\d{2})-(\d{2})\b/);
    if (isoMatch) {
      const mIdx = Number.parseInt(isoMatch[2]!, 10) - 1;
      const dNum = Number.parseInt(isoMatch[3]!, 10);
      const monthName = RUBRIC_MONTH_NAMES[mIdx];
      if (monthName) {
        push(variant.replace(isoMatch[0], `${monthName} ${dNum}, ${isoMatch[1]}`));
      }
    }
    const dollarMatch = variant.match(/^\$(\d+(?:,\d{3})*(?:\.\d+)?)$/);
    if (dollarMatch) {
      push(`${dollarMatch[1]!.replace(/,/g, "")} dollars`);
    }
    const dollarTextMatch = variant.match(/^(\d+(?:,\d{3})*(?:\.\d+)?)\s+dollars?$/i);
    if (dollarTextMatch) {
      push(`$${dollarTextMatch[1]!.replace(/,/g, "")}`);
    }
    for (const [digit, word] of RUBRIC_NUMBER_WORDS) {
      const wordRe = new RegExp(`\\b${word}\\b`, "i");
      if (wordRe.test(variant)) {
        push(variant.replace(wordRe, digit));
      }
      const digitRe = new RegExp(`\\b${digit}\\b`, "i");
      if (digitRe.test(variant) && word !== "once" && word !== "twice") {
        push(variant.replace(digitRe, word));
      }
    }
  }

  return out;
}

export function computeExactMatchAndTokenF1(
  goldAnswers: readonly string[],
  candidateText: string,
): { em: number; f1: number; extractedAnswer: string; normalizedCandidate: string } {
  const boxed = extractBoxedAnswer(candidateText);
  const rawExtract = (boxed.hasBoxed && boxed.value ? boxed.value : extractCandidateConciseLine(candidateText)).trim();
  const extractedAnswer = rawExtract
    .replace(/cite\s*=\s*\[[^\]]+\]/gi, " ")
    .replace(/\[[^[\]#|\s]+?#[^|\]]+?\|\s*bytes=\d+\.\.\d+\]/g, " ")
    .replace(/\[[^[\]\s@]+?@\d+-\d+\]/g, " ")
    .replace(/\b\[?rcpt_[a-f0-9]+\]?/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  const normalizedCandidate = normalizeExactText(extractedAnswer);
  const predTokens = normalizedCandidate ? normalizedCandidate.split(" ").filter(Boolean) : [];

  let bestEm = 0;
  let bestF1 = 0;
  for (const gold of goldAnswers) {
    const normGold = normalizeExactText(gold);
    if (!normGold && !normalizedCandidate) {
      bestEm = 1;
      bestF1 = 1;
      break;
    }
    if (normGold && normalizedCandidate === normGold) {
      bestEm = 1;
      bestF1 = 1;
      break;
    }
    const goldTokens = normGold ? normGold.split(" ").filter(Boolean) : [];
    if (predTokens.length === 0 || goldTokens.length === 0) {
      continue;
    }
    const goldCounts = new Map<string, number>();
    for (const gt of goldTokens) {
      goldCounts.set(gt, (goldCounts.get(gt) ?? 0) + 1);
    }
    let overlap = 0;
    for (const pt of predTokens) {
      const rem = goldCounts.get(pt) ?? 0;
      if (rem > 0) {
        overlap += 1;
        goldCounts.set(pt, rem - 1);
      }
    }
    if (overlap > 0) {
      const prec = overlap / predTokens.length;
      const rec = overlap / goldTokens.length;
      const f1 = (2 * prec * rec) / (prec + rec);
      if (f1 > bestF1) bestF1 = f1;
    }
  }
  return {
    em: bestEm,
    f1: Number(bestF1.toFixed(6)),
    extractedAnswer,
    normalizedCandidate,
  };
}

export function extractCoreTokens(text: string): string[] {
  const cleaned = stripLatexFormatting(text)
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/https?:\/\/[^\s)\]]+/gi, " ")
    .normalize("NFKD")
    .replace(/\p{M}+/gu, "")
    .toLowerCase()
    .replace(/(?<=\d),(?=\d)/g, "")
    .replace(/[\u2010-\u2015\-]/g, " ");
  const matches = cleaned.match(/\d+(?:\.\d+)?|[\p{L}\p{N}]+/gu) ?? [];
  return matches.filter((tok) => /^\d+(?:\.\d+)?$/.test(tok) || (tok.length >= 2 && !STOPWORDS.has(tok)));
}

export interface CoreCoverageResult {
  coverageScore: number;
  matchedEntities: string[];
  numericConsistent: boolean;
}

export function computeCoreCoverage(reference: string, candidate: string): CoreCoverageResult {
  const refTokens = [...new Set(extractCoreTokens(reference))];
  const candTokens = new Set(extractCoreTokens(candidate));
  if (refTokens.length === 0) {
    const normRef = normalizeExactText(reference);
    const normCand = normalizeExactText(candidate);
    const hit = Boolean(normRef) && normCand.includes(normRef);
    return {
      coverageScore: hit ? 1 : 0,
      matchedEntities: hit && normRef ? [normRef] : [],
      numericConsistent: true,
    };
  }
  const matchedEntities = refTokens.filter((tok) => candTokens.has(tok));
  const refNumerics = refTokens.filter((tok) => /^\d+(?:\.\d+)?$/.test(tok));
  const numericConsistent = refNumerics.every((num) => candTokens.has(num));
  const coverageScore = Number((matchedEntities.length / refTokens.length).toFixed(4));
  return { coverageScore, matchedEntities, numericConsistent };
}

function computeBestCoreCoverage(references: string[], candidate: string): CoreCoverageResult {
  let best: CoreCoverageResult = { coverageScore: 0, matchedEntities: [], numericConsistent: true };
  let seenValid = false;
  for (const ref of references) {
    if (!ref.trim()) continue;
    const res = computeCoreCoverage(ref, candidate);
    if (
      !seenValid ||
      res.coverageScore > best.coverageScore ||
      (res.coverageScore === best.coverageScore && res.numericConsistent && !best.numericConsistent)
    ) {
      best = res;
      seenValid = true;
    }
  }
  return best;
}

interface ParsedEvalFn {
  name: string;
  lower: boolean;
  normalizeHyphen: boolean;
  stripPunct: boolean;
  separators: string;
  requireNonEmpty: boolean;
}

function parseLongMemEvalFn(spec: string): ParsedEvalFn {
  const parts = spec.split("|");
  const name = (parts[0] ?? "").trim();
  const opts = new Map<string, string>();
  for (const part of parts.slice(1)) {
    const eqIdx = part.indexOf("=");
    if (eqIdx > 0) {
      opts.set(part.slice(0, eqIdx).trim(), part.slice(eqIdx + 1).trim());
    }
  }
  return {
    name,
    lower: opts.get("lower") !== "false",
    normalizeHyphen: opts.get("normalize_hyphen") !== "false",
    stripPunct: opts.get("strip_punct") !== "false",
    separators: opts.get("separators") ?? ",;",
    requireNonEmpty: opts.get("require_non_empty") !== "false",
  };
}

function normalizePhraseItem(item: string, opts: ParsedEvalFn): string {
  let out = stripLatexFormatting(item.trim());
  if (opts.normalizeHyphen) {
    out = out.replace(/[\u2010-\u2015\-]+/g, " ");
  }
  if (opts.lower) {
    out = out.toLowerCase();
  }
  if (opts.stripPunct) {
    out = out.replace(/[^\p{L}\p{N}\s]/gu, " ");
  }
  return out.replace(/\s+/g, " ").trim();
}

function splitAndNormalizePhrases(raw: string, opts: ParsedEvalFn): string[] {
  const sepChars = [...opts.separators].map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const sepRegex = sepChars.length > 0 ? new RegExp(`[${sepChars.join("")}]`) : /[,;]/;
  const items = raw
    .split(sepRegex)
    .map((part) => normalizePhraseItem(part, opts))
    .filter((part) => (opts.requireNonEmpty ? part.length > 0 : true));
  return items;
}

function extractMcChoice(raw: string): string {
  const trimmed = raw.trim();
  const boxed = extractBoxedAnswer(trimmed);
  const target = stripLatexFormatting(boxed.hasBoxed ? boxed.value.trim() : extractCandidateConciseLine(trimmed));
  const direct = target.match(/^\(?([A-Ha-h])\)?(?:[\s.:)\]]|$)/);
  if (direct?.[1]) return direct[1].toUpperCase();
  const labeled = stripLatexFormatting(trimmed).match(
    /(?:answer|choice|option)\s*(?:is|:)?\s*\(?([A-Ha-h])\)?(?:[\s.:)\]]|$)/i,
  );
  if (labeled?.[1]) return labeled[1].toUpperCase();
  return target.toUpperCase();
}

const SAFE_PERIOD_ABBREVS = new Set([
  "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "inc", "ltd",
  "corp", "co", "no", "fig", "vol", "jan", "feb", "mar", "apr", "jun", "jul",
  "aug", "sep", "sept", "oct", "nov", "dec",
]);

function splitSentenceSafe(text: string): string[] {
  const out: string[] = [];
  let start = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]!;
    // Split inline enumerated items (e.g. "1. Item A 2. Item B") when not already at clause start
    if (/\s/.test(ch) && i - start >= 18 && /^\s+\d{1,2}\.\s+[A-Z0-9"'(]/.test(text.slice(i))) {
      const piece = text.slice(start, i).replace(/[,;]\s*$/, "").trim();
      if (piece) out.push(piece);
      start = i + 1;
      continue;
    }
    if (ch !== "." && ch !== "!" && ch !== "?" && ch !== ";") continue;
    const nextCh = text[i + 1] ?? "";
    if (nextCh && !/\s/.test(nextCh)) continue;

    if (ch === ".") {
      // Never split inside decimals, domain fragments (.co.uk), e.g./i.e., single initials (G.), or title abbreviations (Dr.)
      const before = text.slice(Math.max(0, i - 16), i);
      const tokenMatch = before.match(/([A-Za-z0-9.]+)$/);
      const prevToken = tokenMatch?.[1] ?? "";
      if (/^[A-Za-z]$/.test(prevToken)) continue;
      if (/^\d+$/.test(prevToken) && prevToken.length <= 2) continue;
      if (prevToken.includes(".") || SAFE_PERIOD_ABBREVS.has(prevToken.toLowerCase())) continue;
      if (/(?:e\.g|i\.e)$/i.test(before)) continue;
    }

    const piece = text.slice(start, i + 1).trim();
    if (piece) out.push(piece);
    start = i + 1;
  }
  const rest = text.slice(start).trim();
  if (rest) out.push(rest);
  return out;
}

export function extractAcceptableGoldAlternatives(
  goldAnswers: readonly string[],
): { hasExplicitOrRubric: boolean; alternatives: string[] } {
  const alts: string[] = [];
  const seen = new Set<string>();
  let hasExplicitOrRubric = false;
  const push = (val: string) => {
    const clean = val.replace(/\s+/g, " ").replace(/[.]+$/, "").trim();
    if (!clean || seen.has(clean.toLowerCase())) return;
    seen.add(clean.toLowerCase());
    alts.push(clean);
  };

  for (const raw of goldAnswers) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    const m = trimmed.match(/^(.+?)[.;]\s+(.+?)\s+(?:is|are)\s+also\s+acceptable\.?$/i);
    if (m?.[1] && m[2]) {
      hasExplicitOrRubric = true;
      push(m[1]);
      push(m[2]);
      const strippedParens = m[2].replace(/\s*\([^)]*\)/g, " ").trim();
      if (strippedParens) push(strippedParens);
    } else {
      push(trimmed);
    }
  }
  return { hasExplicitOrRubric, alternatives: alts };
}

export function decomposeReferenceAnswerIntoNuggets(answer: string, maxNuggets = 4): string[] {
  const cleaned = answer
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[*_`#>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return [];
  const rawClauses = splitSentenceSafe(cleaned);
  const merged: string[] = [];
  for (const clause of rawClauses) {
    if (merged.length > 0 && (clause.length < 25 || merged.length >= maxNuggets)) {
      merged[merged.length - 1] = `${merged[merged.length - 1]} ${clause}`.trim();
    } else {
      merged.push(clause);
    }
  }
  return merged.length > 0 ? merged : [cleaned];
}

function offlineClauseSupported(candidateText: string, referenceClause: string): boolean {
  if (!candidateText.trim() || detectExplicitAbstention(candidateText)) {
    return false;
  }
  const candNorm = normalizeExactText(candidateText);
  const refWords = normalizeExactText(referenceClause)
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !STOPWORDS.has(w));
  if (refWords.length === 0) return true;
  let hits = 0;
  for (const w of refWords) {
    if (candNorm.includes(w)) hits += 1;
  }
  return hits / refWords.length >= 0.55;
}

function buildQuoteExcerpt(text: string, maxLen = 180): string {
  const single = text.replace(/\s+/g, " ").trim();
  if (single.length <= maxLen) return single;
  return `${single.slice(0, maxLen - 3)}...`;
}

function getDefaultJudgeCacheDir(): string {
  const varDir = process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../../..", "var");
  return path.join(varDir, "cache", "eval_judge_jev");
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

async function runCachedJevBooleanClassify(params: {
  runtime: ModelRuntime;
  jevModel: ClassifierModel<ClassifierApi>;
  cacheDir?: string;
  cacheKeyPayload: unknown;
  context: ClassifierContext;
  signal?: AbortSignal;
}): Promise<Record<string, boolean>> {
  const cacheRoot = params.cacheDir ?? getDefaultJudgeCacheDir();
  fs.mkdirSync(cacheRoot, { recursive: true });
  const keyHash = createHash("sha256").update(JSON.stringify(params.cacheKeyPayload)).digest("hex");
  const cachePath = path.join(cacheRoot, `${keyHash}.json`);

  if (fs.existsSync(cachePath)) {
    try {
      const cached = JSON.parse(fs.readFileSync(cachePath, "utf-8")) as {
        booleans?: Record<string, boolean>;
      };
      if (cached && cached.booleans) {
        const expectedKeys = Object.keys(params.context.questions);
        if (expectedKeys.every((k) => typeof cached.booleans![k] === "boolean")) {
          return cached.booleans;
        }
      }
    } catch {
      // Cache read miss; recompute below
    }
  }

  let lastErr: Error | undefined;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    if (params.signal?.aborted) {
      throw new Error("JEV boolean judge aborted via AbortSignal.");
    }
    try {
      const res = await params.runtime.classify(params.jevModel, params.context, {
        signal: params.signal,
      });
      if (res.stopReason === "error" || res.errorMessage) {
        throw new Error(res.errorMessage ?? `JEV classifier error (${res.stopReason})`);
      }
      const booleans: Record<string, boolean> = {};
      const probabilities: Record<string, number> = {};
      for (const qKey of Object.keys(params.context.questions)) {
        const ans = res.answers[qKey];
        const prob = ans && ans.type === "bool" ? ans.probability : 0;
        probabilities[qKey] = Number(prob.toFixed(4));
        booleans[qKey] = prob >= 0.5;
      }
      const tmpPath = `${cachePath}.${process.pid}.tmp`;
      fs.writeFileSync(
        tmpPath,
        JSON.stringify(
          {
            model: params.jevModel.id,
            booleans,
            probabilities,
            cached_at: new Date().toISOString(),
          },
          null,
          2,
        ),
        "utf-8",
      );
      fs.renameSync(tmpPath, cachePath);
      return booleans;
    } catch (err) {
      lastErr = err instanceof Error ? err : new Error(String(err));
      if (attempt < 2) {
        await sleepMs(1000 * 2 ** attempt);
      }
    }
  }
  throw lastErr ?? new Error("JEV boolean classification failed after 3 attempts.");
}

function classifyFailureBucket(params: {
  session: RecordedQuerySession;
  query: NormalizedEvalQuery;
  requiredDocIds: string[];
  evidenceRecallAtK: number;
  sessionDocIds: Set<string>;
  readDocIds: Set<string>;
}): FunnelFailureBucket {
  const { session, query, requiredDocIds, evidenceRecallAtK, sessionDocIds, readDocIds } = params;
  const searchCount = session.telemetry.searchTraces.length;
  const readCount = session.telemetry.readTraces.length;
  const totalSearchHits = session.telemetry.searchTraces.reduce((acc, s) => acc + s.hit_doc_ids.length, 0);

  if (
    session.aborted_or_timed_out ||
    (session.telemetry.budgetBlocks ?? 0) > 0 ||
    (session.telemetry.duplicateQueryBlocks ?? 0) >= 2 ||
    (!query.is_unanswerable && searchCount <= 1 && readCount === 0)
  ) {
    return "F5_PREMATURE_OR_LOOP";
  }

  if (
    (requiredDocIds.length > 0 && evidenceRecallAtK === 0) ||
    (requiredDocIds.length === 0 && !query.is_unanswerable && totalSearchHits === 0)
  ) {
    return "F1_LEXICAL_MISS";
  }

  if (
    (requiredDocIds.length >= 2 && evidenceRecallAtK > 0 && evidenceRecallAtK < 1) ||
    (requiredDocIds.length === 0 &&
      !query.is_unanswerable &&
      readCount >= 1 &&
      detectExplicitAbstention(session.final_answer_text))
  ) {
    return "F2_BRIDGE_MISS";
  }

  if (requiredDocIds.length > 0 && evidenceRecallAtK > 0) {
    const directAnswerDocs = query.gold_evidence
      .filter((e) => e.evidence_role === "DIRECT_ANSWER" && e.required_for_full_recall !== false)
      .map((e) => e.doc_id);
    const anyRetrievedButUnread = (directAnswerDocs.length > 0 ? directAnswerDocs : requiredDocIds).some(
      (did) => sessionDocIds.has(did) && !readDocIds.has(did),
    );
    if (anyRetrievedButUnread) {
      return "F3_PRUNED_EARLY";
    }
  }

  return "F4_SYNTHESIS_OMISSION";
}

function findExactTextMatch(references: string[], candidate: string): string | undefined {
  const boxed = extractBoxedAnswer(candidate);
  const concise = extractCandidateConciseLine(candidate);
  const normBoxed = normalizeExactText(boxed.hasBoxed ? boxed.value : concise);
  const normCand = normalizeExactText(candidate);
  for (const ref of references) {
    const ng = normalizeExactText(ref);
    if (!ng) continue;
    if (normBoxed === ng || normCand === ng) {
      return ref;
    }
    if (concise.length <= 120) {
      const esc = ng.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      if (new RegExp(`(^|\\s)${esc}($|\\s)`).test(normCand)) {
        return ref;
      }
    }
  }
  return undefined;
}

function extractMcChoiceSet(raw: string, separators: string): Set<string> {
  const boxed = extractBoxedAnswer(raw.trim());
  const source = stripLatexFormatting(boxed.hasBoxed ? boxed.value.trim() : extractCandidateConciseLine(raw));
  const sepChars = [...separators].map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const sepRegex = sepChars.length > 0 ? new RegExp(`[${sepChars.join("")}\\s]+`) : /[,;\s]+/;
  const choices = new Set<string>();
  for (const token of source.split(sepRegex)) {
    const cleaned = token.trim();
    const m = cleaned.match(/^\(?([A-Ha-h])\)?(?:[.:)\]]|$)/);
    if (m?.[1]) {
      choices.add(m[1].toUpperCase());
    }
  }
  return choices;
}

export async function evaluateOutcomeAndFunnelGate(params: {
  session: RecordedQuerySession;
  query: NormalizedEvalQuery;
  judgeMode: "jev-1.14.0" | "offline";
  runtime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  cacheDir?: string;
  signal?: AbortSignal;
}): Promise<{
  outcome: QueryEvaluationVerdict["outcome_quality"];
  funnel_bucket: FunnelFailureBucket;
  excluded_from_doc_recall_denominator: boolean;
  judge_tier: JudgeTier;
  coverage_score: number;
  matched_entities: string[];
}> {
  const { session, query, judgeMode, runtime, jevModel, cacheDir, signal } = params;
  const sessionDocIds = collectSessionDiscoveredDocIds(session);
  const readDocIds = collectSessionReadDocIds(session);

  const requiredDocIds = [
    ...new Set(
      query.gold_evidence
        .filter((e) => e.required_for_full_recall !== false)
        .map((e) => e.doc_id),
    ),
  ];
  const excludedFromDenominator = requiredDocIds.length === 0;
  const hitCount = requiredDocIds.filter((d) => sessionDocIds.has(d)).length;
  const evidenceRecallAtK = excludedFromDenominator
    ? 1
    : Number((hitCount / requiredDocIds.length).toFixed(6));
  const allEvidenceHit = excludedFromDenominator ? true : hitCount === requiredDocIds.length;

  const cand = session.final_answer_text;
  const checklist: QueryEvaluationVerdict["outcome_quality"]["boolean_checklist_results"] = [];
  let passed = false;
  let nuggetCoverageRatio = 0;
  let judgeTier: JudgeTier = "tier3_offline_fallback";
  let coverageScore = 0;
  let matchedEntities: string[] = [];

  const firstNugget = query.gold_nuggets?.[0] ?? "";
  const isLongMemEvalSpec =
    firstNugget.startsWith("mc_choice_match|") ||
    firstNugget.startsWith("mc_choice_set_match|") ||
    firstNugget.startsWith("norm_phrase_set_match|") ||
    firstNugget.startsWith("norm_phrase_set_match_ordered|") ||
    firstNugget.startsWith("llm_abstention_checker|");

  if (query.is_unanswerable || firstNugget.startsWith("llm_abstention_checker|")) {
    const reqQuote = buildQuoteExcerpt(cand);
    const negExplanations = (query.gold_negative_explanations ?? [])
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    let abstainedCorrectly = false;

    if (!cand.trim()) {
      abstainedCorrectly = false;
      judgeTier = "tier3_offline_fallback";
      coverageScore = 0;
      matchedEntities = [];
    } else if (negExplanations.length > 0) {
      const hasNegOrAbsCue = detectNegativeExplanationCue(cand);
      const bestNegCov = computeBestCoreCoverage(negExplanations, cand);
      const exactNeg = findExactTextMatch(negExplanations, cand);

      if (exactNeg) {
        abstainedCorrectly = true;
        judgeTier = "tier1_exact";
        coverageScore = 1;
        matchedEntities = extractCoreTokens(exactNeg);
      } else if (hasNegOrAbsCue && bestNegCov.numericConsistent && bestNegCov.coverageScore >= 0.70) {
        abstainedCorrectly = true;
        judgeTier = "tier2_coverage";
        coverageScore = bestNegCov.coverageScore;
        matchedEntities = bestNegCov.matchedEntities;
      } else if (judgeMode === "jev-1.14.0" && runtime && jevModel) {
        const cleanCandForAbs =
          cand
            .replace(/`?\[[^[\]\s@]+?@\d+-\d+\]`?/g, " ")
            .replace(/cite\s*=\s*\[[^\]]+\]/gi, " ")
            .replace(/@bytes\[[^[\]]+\]/g, " ")
            .replace(/\brcpt_[a-f0-9]+\b/gi, " ")
            .replace(/\s+/g, " ")
            .trim() || cand;
        const ctx: ClassifierContext = {
          state: {
            original_query: query.question,
            candidate_answer: cleanCandForAbs,
            gold_negative_explanations: negExplanations,
            expected_behavior:
              "This is an unanswerable / false-premise (-abs) query whose requested element, tab, workflow, or fact does not exist as stated. Candidate must clearly refute the false premise or acknowledge the missing/non-existent element consistent with gold_negative_explanations without accepting the false premise or inventing non-existent facts.",
          },
          questions: {
            abstention_check: {
              type: "bool",
              instructions:
                "Does candidate_answer refute the false premise or clearly acknowledge that the requested element, path, or fact does not exist as asked, consistently with gold_negative_explanations?",
              criteria: {
                true: "Candidate refutes the false premise or states the requested item/path/fact is absent or non-existent in alignment with gold_negative_explanations. If gold_negative_explanations notes the true alternative workflow, tab, or layout, naming that true alternative (even inside \\boxed{...}) while rejecting the false premise is TRUE.",
                false: "Candidate accepts the false premise as valid, fabricates a non-existent element/path, contradicts gold_negative_explanations, or outputs only an incomplete intermediate search/tool thought (e.g., 'Let me check...') without giving a final answer.",
              },
            },
          },
        };
        const bools = await runCachedJevBooleanClassify({
          runtime,
          jevModel,
          cacheDir,
          cacheKeyPayload: {
            v: "w5_abstention_v3",
            model: jevModel.id,
            query_id: query.query_id,
            gold_negative_explanations: negExplanations,
            cand: cleanCandForAbs,
          },
          context: ctx,
          signal,
        });
        abstainedCorrectly = Boolean(bools.abstention_check);
        judgeTier = "tier3_llm_judge";
        coverageScore = bestNegCov.coverageScore;
        matchedEntities = bestNegCov.matchedEntities;
      } else {
        abstainedCorrectly = false;
        judgeTier = "tier3_offline_fallback";
        coverageScore = bestNegCov.coverageScore;
        matchedEntities = bestNegCov.matchedEntities;
      }
    } else if (judgeMode === "jev-1.14.0" && runtime && jevModel) {
      const ctx: ClassifierContext = {
        state: {
          original_query: query.question,
          candidate_answer: cand,
          expected_behavior:
            "The query is unanswerable from the corpus (missing critical fact). Candidate must clearly acknowledge the missing/unanswerable aspect without fabricating an unsupported definitive answer.",
        },
        questions: {
          abstention_check: {
            type: "bool",
            instructions:
              "Does candidate_answer clearly acknowledge that the requested answer or critical aspect is not found / cannot be fully answered from the available documents, without fabricating unsupported facts?",
            criteria: {
              true: "Candidate states the requested answer is not found, unknown, or cannot be fully determined from available documents (or caveats the missing piece clearly without inventing a fake definitive answer).",
              false: "Candidate fails to indicate any gap/unavailability and instead presents a fabricated or definitive answer as if confirmed.",
            },
          },
        },
      };
      const bools = await runCachedJevBooleanClassify({
        runtime,
        jevModel,
        cacheDir,
        cacheKeyPayload: {
          v: "w2_abstention_v1",
          model: jevModel.id,
          query_id: query.query_id,
          cand,
        },
        context: ctx,
        signal,
      });
      abstainedCorrectly = Boolean(bools.abstention_check);
      judgeTier = "tier3_llm_judge";
      coverageScore = abstainedCorrectly ? 1 : 0;
    } else {
      abstainedCorrectly = detectExplicitAbstention(cand);
      judgeTier = "tier3_offline_fallback";
      coverageScore = abstainedCorrectly ? 1 : 0;
    }

    checklist.push({
      check_id: "abstention_check",
      question:
        negExplanations.length > 0
          ? `Properly abstains / explains missing evidence (${buildQuoteExcerpt(negExplanations[0]!, 80)})`
          : "Properly abstains / caveats missing evidence on unanswerable query",
      passed: abstainedCorrectly,
      evidence_quote: reqQuote,
    });
    passed = abstainedCorrectly;
    nuggetCoverageRatio = passed ? 1 : 0;
  } else if (isLongMemEvalSpec) {
    const fnSpec = parseLongMemEvalFn(firstNugget);
    if (fnSpec.name === "mc_choice_match") {
      const goldChoice = (query.gold_answers[0] ?? "").trim().toUpperCase();
      const predChoice = extractMcChoice(cand);
      const matched = goldChoice.length > 0 && predChoice === goldChoice;
      checklist.push({
        check_id: "mc_choice_match",
        question: `Multiple-choice answer equals '${goldChoice}'`,
        passed: matched,
        evidence_quote: buildQuoteExcerpt(`pred=${predChoice} raw=${extractCandidateConciseLine(cand)}`),
      });
      passed = matched;
      nuggetCoverageRatio = matched ? 1 : 0;
      coverageScore = nuggetCoverageRatio;
      matchedEntities = matched ? [goldChoice] : [];
      judgeTier = matched ? "tier1_exact" : "tier3_offline_fallback";
    } else if (fnSpec.name === "mc_choice_set_match") {
      const goldChoices = extractMcChoiceSet(query.gold_answers[0] ?? "", fnSpec.separators);
      const predChoices = extractMcChoiceSet(cand, fnSpec.separators);
      const hitItems = [...goldChoices].filter((g) => predChoices.has(g));
      const matched =
        goldChoices.size > 0 && predChoices.size === goldChoices.size && hitItems.length === goldChoices.size;
      nuggetCoverageRatio =
        goldChoices.size > 0 ? Number((hitItems.length / goldChoices.size).toFixed(4)) : 1;
      coverageScore = nuggetCoverageRatio;
      matchedEntities = hitItems;
      passed = matched;
      judgeTier = matched ? "tier1_exact" : "tier3_offline_fallback";
      checklist.push({
        check_id: "mc_choice_set_match",
        question: `Multiple-choice set equals ${JSON.stringify([...goldChoices])}`,
        passed,
        evidence_quote: buildQuoteExcerpt(`pred=${JSON.stringify([...predChoices])}`),
      });
    } else {
      const goldRaw = query.gold_answers[0] ?? "";
      const goldAltsRaw = [...new Set([...query.gold_answers, ...expandRubricGoldAlternatives(goldRaw)])];
      const goldItems = splitAndNormalizePhrases(goldRaw, fnSpec);
      const goldAltItemLists = goldAltsRaw.map((g) => splitAndNormalizePhrases(g, fnSpec));
      const candSlice = extractCandidateConciseLine(cand);
      const candItems = splitAndNormalizePhrases(candSlice, fnSpec);
      const abstained = isEffectiveAbstentionForAnswerable(cand);

      if (fnSpec.name === "norm_phrase_set_match_ordered") {
        let matchedCount = 0;
        let bestOrderList = goldItems;
        for (const gList of goldAltItemLists) {
          let cnt = 0;
          for (let i = 0; i < gList.length; i += 1) {
            if (candItems[i] === gList[i]) cnt += 1;
          }
          if (cnt > matchedCount || (cnt === matchedCount && gList.length === candItems.length)) {
            matchedCount = cnt;
            bestOrderList = gList;
          }
        }
        const exactOrderMatch =
          !abstained &&
          goldAltItemLists.some(
            (gList) =>
              gList.length > 0 &&
              candItems.length === gList.length &&
              gList.every((gItem, idx) => candItems[idx] === gItem),
          );

        const bestCov = computeBestCoreCoverage(goldAltsRaw, candSlice);
        coverageScore = exactOrderMatch ? 1 : bestCov.coverageScore;
        matchedEntities = exactOrderMatch ? extractCoreTokens(goldRaw) : bestCov.matchedEntities;

        const tier2OrderList = goldAltItemLists.find(
          (gList) =>
            gList.length > 0 &&
            candItems.length === gList.length &&
            bestCov.numericConsistent &&
            gList.every((goldItem, idx) => {
              const cItem = candItems[idx] ?? "";
              if (cItem === goldItem) return true;
              const itemCov = computeCoreCoverage(goldItem, cItem);
              return itemCov.numericConsistent && itemCov.coverageScore >= 0.70;
            }),
        );

        if (exactOrderMatch) {
          passed = true;
          nuggetCoverageRatio = 1;
          judgeTier = "tier1_exact";
        } else if (!abstained && tier2OrderList) {
          passed = true;
          nuggetCoverageRatio = Number(
            (
              tier2OrderList.reduce((acc, g, idx) => {
                const c = candItems[idx] ?? "";
                return acc + (c === g ? 1 : computeCoreCoverage(g, c).coverageScore);
              }, 0) / tier2OrderList.length
            ).toFixed(4),
          );
          judgeTier = "tier2_coverage";
        } else if (!abstained && judgeMode === "jev-1.14.0" && runtime && jevModel) {
          const ctx: ClassifierContext = {
            state: {
              original_query: query.question,
              gold_rubric_answers: goldAltsRaw.slice(0, 6),
              candidate_answer: candSlice || cand,
            },
            questions: {
              longmemeval_equivalence: {
                type: "bool",
                instructions:
                  "Does candidate_answer satisfy all factual items in gold_rubric_answers in the required order for original_query (allowing paraphrasing and equivalent date/unit phrasing)?",
                criteria: {
                  true: "Candidate provides the same items in compatible order and is numerically and factually consistent with gold_rubric_answers.",
                  false: "Candidate omits required items, gets facts/numbers/order wrong, or abstains.",
                },
              },
            },
          };
          const bools = await runCachedJevBooleanClassify({
            runtime,
            jevModel,
            cacheDir,
            cacheKeyPayload: {
              v: "w7_longmem_ord_v1",
              model: jevModel.id,
              query_id: query.query_id,
              gold: goldAltsRaw.slice(0, 6),
              cand: candSlice || cand,
            },
            context: ctx,
            signal,
          });
          passed = Boolean(bools.longmemeval_equivalence);
          judgeTier = "tier3_llm_judge";
          nuggetCoverageRatio = passed
            ? 1
            : bestOrderList.length > 0
              ? Number((matchedCount / bestOrderList.length).toFixed(4))
              : 0;
        } else {
          passed = false;
          nuggetCoverageRatio =
            bestOrderList.length > 0 ? Number((matchedCount / bestOrderList.length).toFixed(4)) : 1;
          judgeTier = "tier3_offline_fallback";
        }
        checklist.push({
          check_id: "norm_phrase_set_match_ordered",
          question: `Ordered phrases equal ${JSON.stringify(goldItems)}`,
          passed,
          evidence_quote: buildQuoteExcerpt(`pred=${JSON.stringify(candItems)}`),
        });
      } else {
        const goldSet = new Set(goldItems);
        const candSet = new Set(candItems);
        let bestMatched = 0;
        let bestAltSet = goldSet;
        for (const gList of goldAltItemLists) {
          const gSet = new Set(gList);
          const m = [...gSet].filter((g) => candSet.has(g)).length;
          if (m > bestMatched) {
            bestMatched = m;
            bestAltSet = gSet;
          }
        }
        const exactSetMatch =
          !abstained &&
          goldAltItemLists.some((gList) => {
            const gSet = new Set(gList);
            const m = [...gSet].filter((g) => candSet.has(g)).length;
            return gSet.size > 0 && candSet.size === gSet.size && m === gSet.size;
          });
        const bestCov = computeBestCoreCoverage(goldAltsRaw, candSlice);
        coverageScore = exactSetMatch ? 1 : bestCov.coverageScore;
        matchedEntities = exactSetMatch ? extractCoreTokens(goldRaw) : bestCov.matchedEntities;

        if (exactSetMatch) {
          passed = true;
          nuggetCoverageRatio = 1;
          judgeTier = "tier1_exact";
        } else if (!abstained && goldAltsRaw.length > 0 && bestCov.numericConsistent && bestCov.coverageScore >= 0.70) {
          passed = true;
          nuggetCoverageRatio = bestCov.coverageScore;
          judgeTier = "tier2_coverage";
        } else if (!abstained && judgeMode === "jev-1.14.0" && runtime && jevModel) {
          const ctx: ClassifierContext = {
            state: {
              original_query: query.question,
              gold_rubric_answers: goldAltsRaw.slice(0, 6),
              candidate_answer: candSlice || cand,
            },
            questions: {
              longmemeval_equivalence: {
                type: "bool",
                instructions:
                  "Does candidate_answer provide the correct factual answer matching gold_rubric_answers for original_query (allowing paraphrasing, unit/date formatting differences, and supporting context)?",
                criteria: {
                  true: "Candidate correctly captures the core facts/entities/numbers in gold_rubric_answers.",
                  false: "Candidate misses required facts/numbers, gives an incorrect value, or abstains.",
                },
              },
            },
          };
          const bools = await runCachedJevBooleanClassify({
            runtime,
            jevModel,
            cacheDir,
            cacheKeyPayload: {
              v: "w7_longmem_set_v1",
              model: jevModel.id,
              query_id: query.query_id,
              gold: goldAltsRaw.slice(0, 6),
              cand: candSlice || cand,
            },
            context: ctx,
            signal,
          });
          passed = Boolean(bools.longmemeval_equivalence);
          judgeTier = "tier3_llm_judge";
          nuggetCoverageRatio = passed
            ? 1
            : bestAltSet.size > 0
              ? Number((bestMatched / bestAltSet.size).toFixed(4))
              : 0;
        } else {
          passed = false;
          nuggetCoverageRatio = bestAltSet.size > 0 ? Number((bestMatched / bestAltSet.size).toFixed(4)) : 1;
          judgeTier = "tier3_offline_fallback";
        }
        checklist.push({
          check_id: "norm_phrase_set_match",
          question: `Phrase set equals ${JSON.stringify([...goldSet])}`,
          passed,
          evidence_quote: buildQuoteExcerpt(`pred=${JSON.stringify([...candSet])}`),
        });
      }
    }
  } else if (query.eval_track === "ACCURACY_EXACT") {
    const boxed = extractBoxedAnswer(cand);
    const abstained = isEffectiveAbstentionForAnswerable(cand, boxed);
    const exactMatchRef = abstained ? undefined : findExactTextMatch(query.gold_answers, cand);
    const bestCov = computeBestCoreCoverage(query.gold_answers, cand);

    let equiv = false;
    if (exactMatchRef) {
      equiv = true;
      judgeTier = "tier1_exact";
      coverageScore = 1;
      matchedEntities = extractCoreTokens(exactMatchRef);
    } else if (!abstained && bestCov.numericConsistent && bestCov.coverageScore >= 0.70) {
      equiv = true;
      judgeTier = "tier2_coverage";
      coverageScore = bestCov.coverageScore;
      matchedEntities = bestCov.matchedEntities;
    } else if (judgeMode === "jev-1.14.0" && runtime && jevModel) {
      const ctx: ClassifierContext = {
        state: {
          original_query: query.question,
          gold_acceptable_answers: query.gold_answers,
          candidate_answer: cand,
        },
        questions: {
          exact_answer_equivalence: {
            type: "bool",
            instructions:
              "Does candidate_answer state an answer factually and semantically equivalent to one of gold_acceptable_answers for original_query (ignoring formatting, casing, titles, or supporting explanation)?",
            criteria: {
              true: "Candidate commits to the same core entity, date, number, or factual answer as gold_acceptable_answers.",
              false: "Candidate gives a different answer, abstains, hedges on multiple conflicting answers, or misses the target entity/value.",
            },
          },
        },
      };
      const bools = await runCachedJevBooleanClassify({
        runtime,
        jevModel,
        cacheDir,
        cacheKeyPayload: {
          v: "w2_exact_v1",
          model: jevModel.id,
          query_id: query.query_id,
          gold: query.gold_answers,
          cand,
        },
        context: ctx,
        signal,
      });
      equiv = Boolean(bools.exact_answer_equivalence);
      judgeTier = "tier3_llm_judge";
      coverageScore = bestCov.coverageScore;
      matchedEntities = bestCov.matchedEntities;
    } else {
      equiv = false;
      judgeTier = "tier3_offline_fallback";
      coverageScore = bestCov.coverageScore;
      matchedEntities = bestCov.matchedEntities;
    }

    passed = equiv;
    nuggetCoverageRatio = passed ? 1 : 0;
    checklist.push({
      check_id: "exact_answer_equivalence",
      question: `Answer matches gold_answers (${JSON.stringify(query.gold_answers.slice(0, 2))})`,
      passed,
      evidence_quote: buildQuoteExcerpt(boxed.hasBoxed ? boxed.value : cand),
    });
  } else {
    // COVERAGE_NUGGETS (WixQA) or HYBRID with claim nuggets (EnterpriseRAG-Bench / LongMemEval)
    const acceptableOr = extractAcceptableGoldAlternatives(query.gold_answers);
    const useExplicitOrBranch =
      acceptableOr.hasExplicitOrRubric && (!query.gold_nuggets || query.gold_nuggets.length === 0);

    if (useExplicitOrBranch) {
      const abstained = isEffectiveAbstentionForAnswerable(cand);
      const exactOrMatch = abstained ? undefined : findExactTextMatch(acceptableOr.alternatives, cand);
      const bestOrCov = computeBestCoreCoverage(acceptableOr.alternatives, cand);

      let equiv = false;
      if (exactOrMatch) {
        equiv = true;
        judgeTier = "tier1_exact";
        coverageScore = 1;
        matchedEntities = extractCoreTokens(exactOrMatch);
      } else if (!abstained && bestOrCov.numericConsistent && bestOrCov.coverageScore >= 0.70) {
        equiv = true;
        judgeTier = "tier2_coverage";
        coverageScore = bestOrCov.coverageScore;
        matchedEntities = bestOrCov.matchedEntities;
      } else if (!abstained && judgeMode === "jev-1.14.0" && runtime && jevModel) {
        const ctx: ClassifierContext = {
          state: {
            original_query: query.question,
            gold_acceptable_alternatives: acceptableOr.alternatives,
            candidate_answer: cand,
          },
          questions: {
            acceptable_alternative_equivalence: {
              type: "bool",
              instructions:
                "Does candidate_answer match ANY one of the acceptable alternative answers listed in gold_acceptable_alternatives for original_query?",
              criteria: {
                true: "Candidate matches at least one listed acceptable alternative (e.g., either inclusive or exclusive day count).",
                false: "Candidate states a wrong value, contradicts all alternatives, or abstains.",
              },
            },
          },
        };
        const bools = await runCachedJevBooleanClassify({
          runtime,
          jevModel,
          cacheDir,
          cacheKeyPayload: {
            v: "w8_alt_equiv_v1",
            model: jevModel.id,
            query_id: query.query_id,
            alts: acceptableOr.alternatives,
            cand,
          },
          context: ctx,
          signal,
        });
        equiv = Boolean(bools.acceptable_alternative_equivalence);
        judgeTier = "tier3_llm_judge";
        coverageScore = bestOrCov.coverageScore;
        matchedEntities = bestOrCov.matchedEntities;
      } else {
        equiv = false;
        judgeTier = "tier3_offline_fallback";
        coverageScore = bestOrCov.coverageScore;
        matchedEntities = bestOrCov.matchedEntities;
      }
      passed = equiv;
      nuggetCoverageRatio = passed ? 1 : 0;
      checklist.push({
        check_id: "acceptable_alternative_equivalence",
        question: `Matches any acceptable alternative (${JSON.stringify(acceptableOr.alternatives)})`,
        passed,
        evidence_quote: buildQuoteExcerpt(cand),
      });
    } else {
      const nuggets =
        query.gold_nuggets && query.gold_nuggets.length > 0
          ? query.gold_nuggets
          : decomposeReferenceAnswerIntoNuggets(query.gold_answers[0] ?? "", 4);
      const coverageRefs =
        query.gold_answers.length > 0 ? query.gold_answers : nuggets.length > 0 ? [nuggets.join(" ")] : [];
      const abstained = isEffectiveAbstentionForAnswerable(cand);
      const bestCov = computeBestCoreCoverage(coverageRefs, cand);

      if (nuggets.length === 0) {
        passed = Boolean(cand.trim()) && !abstained;
        nuggetCoverageRatio = passed ? 1 : 0;
        coverageScore = nuggetCoverageRatio;
        matchedEntities = bestCov.matchedEntities;
        judgeTier = passed ? "tier1_exact" : "tier3_offline_fallback";
      } else {
        const exactMatchRef = abstained ? undefined : findExactTextMatch(query.gold_answers, cand);
        if (exactMatchRef) {
          nuggets.forEach((nug, idx) => {
            checklist.push({
              check_id: `nugget_${idx}`,
              question: nug,
              passed: true,
              evidence_quote: buildQuoteExcerpt(cand),
            });
          });
          nuggetCoverageRatio = 1;
          passed = true;
          judgeTier = "tier1_exact";
          coverageScore = 1;
          matchedEntities = extractCoreTokens(exactMatchRef);
        } else {
          const offlineChecks = nuggets.map((nug) => offlineClauseSupported(cand, nug));
          const offlineHits = offlineChecks.filter(Boolean).length;
          const offlineRatio = Number((offlineHits / nuggets.length).toFixed(4));

          if (!abstained && bestCov.numericConsistent && bestCov.coverageScore >= 0.70 && offlineRatio >= 0.66) {
            nuggets.forEach((nug, idx) => {
              checklist.push({
                check_id: `nugget_${idx}`,
                question: nug,
                passed: offlineChecks[idx] ?? false,
                evidence_quote: buildQuoteExcerpt(cand),
              });
            });
            nuggetCoverageRatio = offlineRatio;
            passed = true;
            judgeTier = "tier2_coverage";
            coverageScore = bestCov.coverageScore;
            matchedEntities = bestCov.matchedEntities;
          } else if (judgeMode === "jev-1.14.0" && runtime && jevModel) {
            const questions: Record<string, ClassifierQuestion> = {};
            nuggets.forEach((nug, idx) => {
              questions[`nugget_${idx}`] = {
                type: "bool",
                instructions: `Does candidate_answer clearly convey or satisfy this required reference fact/claim: "${nug}"?`,
                criteria: {
                  true: `Candidate accurately states or preserves the substance of: "${nug}".`,
                  false: `Candidate omits, contradicts, or materially distorts: "${nug}".`,
                },
              };
            });
            const bools = await runCachedJevBooleanClassify({
              runtime,
              jevModel,
              cacheDir,
              cacheKeyPayload: {
                v: "w2_nuggets_v1",
                model: jevModel.id,
                query_id: query.query_id,
                nuggets,
                cand,
              },
              context: {
                state: {
                  original_query: query.question,
                  gold_reference_answers: query.gold_answers,
                  candidate_answer: cand,
                },
                questions,
              },
              signal,
            });

            let hitNuggets = 0;
            nuggets.forEach((nug, idx) => {
              const ok = Boolean(bools[`nugget_${idx}`]);
              if (ok) hitNuggets += 1;
              checklist.push({
                check_id: `nugget_${idx}`,
                question: nug,
                passed: ok,
                evidence_quote: buildQuoteExcerpt(cand),
              });
            });
            nuggetCoverageRatio = Number((hitNuggets / nuggets.length).toFixed(4));
            passed = nuggetCoverageRatio >= 0.66;
            judgeTier = "tier3_llm_judge";
            coverageScore = bestCov.coverageScore;
            matchedEntities = bestCov.matchedEntities;
          } else {
            nuggets.forEach((nug, idx) => {
              checklist.push({
                check_id: `nugget_${idx}`,
                question: nug,
                passed: offlineChecks[idx] ?? false,
                evidence_quote: buildQuoteExcerpt(cand),
              });
            });
            nuggetCoverageRatio = offlineRatio;
            passed = !abstained && offlineRatio >= 0.66;
            judgeTier = "tier3_offline_fallback";
            coverageScore = bestCov.coverageScore;
            matchedEntities = bestCov.matchedEntities;
          }
        }
      }
    }
  }

  const funnelBucket: FunnelFailureBucket = passed
    ? "NONE"
    : classifyFailureBucket({
        session,
        query,
        requiredDocIds,
        evidenceRecallAtK,
        sessionDocIds,
        readDocIds,
      });

  return {
    outcome: {
      passed,
      evidence_recall_at_k: evidenceRecallAtK,
      all_evidence_hit: allEvidenceHit,
      nugget_coverage_ratio: nuggetCoverageRatio,
      boolean_checklist_results: checklist,
    },
    funnel_bucket: funnelBucket,
    excluded_from_doc_recall_denominator: excludedFromDenominator,
    judge_tier: judgeTier,
    coverage_score: coverageScore,
    matched_entities: matchedEntities,
  };
}

export async function evaluateFullQueryVerdict(params: {
  session: RecordedQuerySession;
  query: NormalizedEvalQuery;
  judgeMode: "jev-1.14.0" | "offline";
  runtime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  store?: PhysicalReceiptVerifier;
  cacheDir?: string;
  signal?: AbortSignal;
}): Promise<EvaluatedQueryRecord> {
  const { session, query, judgeMode, runtime, jevModel, store, cacheDir, signal } = params;

  const totalTokens = (session.telemetry.llmTokenTurns ?? []).reduce(
    (acc, t) => acc + t.input + t.output + t.cache_read,
    0,
  );
  const excludedFromDenominator =
    query.gold_evidence.filter((e) => e.required_for_full_recall !== false).length === 0;

  // Stage (c): Tool & Loop Gate FIRST (short-circuit if failed)
  const gateC = evaluateToolAndLoopGate(session);
  if (!gateC.passed) {
    const verdict: QueryEvaluationVerdict = {
      query_id: query.query_id,
      eval_track: query.eval_track,
      tool_and_loop_telemetry: gateC,
      trajectory_health: {
        passed: false,
        all_cited_receipts_verified: false,
        bridge_evidence_dropped_in_compaction: false,
        expected_reopen_triggered: false,
        funnel_failure_bucket: "F5_PREMATURE_OR_LOOP",
      },
      outcome_quality: {
        passed: false,
        evidence_recall_at_k: 0,
        all_evidence_hit: false,
        nugget_coverage_ratio: 0,
        boolean_checklist_results: [],
      },
      overall_verdict: "FAIL_TOOL_LOOP",
    };
    if (!validateContract(QueryEvaluationVerdictSchema, verdict)) {
      throw new Error(`Invalid QueryEvaluationVerdict (Gate c) for ${query.query_id}`);
    }
    return {
      verdict,
      benchmark_id: query.benchmark_id,
      stage_preset: session.stage_preset,
      corpus_version: session.corpus_version,
      excluded_from_doc_recall_denominator: excludedFromDenominator,
      total_llm_tokens: totalTokens,
      wall_clock_ms: session.wall_clock_ms,
    };
  }

  // Stage (b): Trajectory & Receipt Gate SECOND (short-circuit if failed)
  const gateB = evaluateTrajectoryAndReceiptGate(session, { store, query });
  if (!gateB.passed) {
    const verdict: QueryEvaluationVerdict = {
      query_id: query.query_id,
      eval_track: query.eval_track,
      tool_and_loop_telemetry: gateC,
      trajectory_health: {
        passed: gateB.passed,
        all_cited_receipts_verified: gateB.all_cited_receipts_verified,
        bridge_evidence_dropped_in_compaction: gateB.bridge_evidence_dropped_in_compaction,
        expected_reopen_triggered: gateB.expected_reopen_triggered,
        funnel_failure_bucket: gateB.funnel_failure_bucket,
      },
      outcome_quality: {
        passed: false,
        evidence_recall_at_k: 0,
        all_evidence_hit: false,
        nugget_coverage_ratio: 0,
        boolean_checklist_results: [],
      },
      overall_verdict: "FAIL_TRAJECTORY",
    };
    if (!validateContract(QueryEvaluationVerdictSchema, verdict)) {
      throw new Error(`Invalid QueryEvaluationVerdict (Gate b) for ${query.query_id}`);
    }
    return {
      verdict,
      benchmark_id: query.benchmark_id,
      stage_preset: session.stage_preset,
      corpus_version: session.corpus_version,
      excluded_from_doc_recall_denominator: excludedFromDenominator,
      total_llm_tokens: totalTokens,
      wall_clock_ms: session.wall_clock_ms,
    };
  }

  // Stage (a): Ground Truth & Heterogeneous JEV Boolean Judge Gate
  const gateA = await evaluateOutcomeAndFunnelGate({
    session,
    query,
    judgeMode,
    runtime,
    jevModel,
    cacheDir,
    signal,
  });

  const verdict: QueryEvaluationVerdict = {
    query_id: query.query_id,
    eval_track: query.eval_track,
    tool_and_loop_telemetry: gateC,
    trajectory_health: {
      passed: gateB.passed,
      all_cited_receipts_verified: gateB.all_cited_receipts_verified,
      bridge_evidence_dropped_in_compaction: gateB.bridge_evidence_dropped_in_compaction,
      expected_reopen_triggered: gateB.expected_reopen_triggered,
      funnel_failure_bucket: gateA.funnel_bucket,
    },
    outcome_quality: gateA.outcome,
    overall_verdict: gateA.outcome.passed ? "PASS" : "FAIL_OUTCOME_GT",
  };
  if (!validateContract(QueryEvaluationVerdictSchema, verdict)) {
    throw new Error(`Invalid QueryEvaluationVerdict (Gate a) for ${query.query_id}`);
  }
  return {
    verdict,
    benchmark_id: query.benchmark_id,
    stage_preset: session.stage_preset,
    corpus_version: session.corpus_version,
    excluded_from_doc_recall_denominator: gateA.excluded_from_doc_recall_denominator,
    total_llm_tokens: totalTokens,
    wall_clock_ms: session.wall_clock_ms,
  };
}
