/**
 * Native TypeScript port of:
 * - `sag2_v1.py` (`sag2-analyzer-v1` using MIT Jieba v0.42.1 dict/HMM tables + pinned stopwords)
 * - `phrase.py` (`containsPhrase`, `intersectSorted`)
 * - `strategy/decompose.py` (`validateSlotGraphDecompose` & provenance regexes)
 * - `strategy/expand.py` (`runExpandTerms` statistical term selection)
 *
 * Zero Python dependency at runtime; 100% token-for-token parity with Python.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

export const ANALYZER_VERSION = "sag2-analyzer-v1";
export const STOPWORDS_SHA256 = "d4d472134cb017829a70b592120908c26675649f54f75089f6a5571da39efb8f";
export const STOPWORDS_COUNT = 61;

const CACHE_SIZE = 8192;
const MIN_FLOAT = -3.14e100;

const HAS_SEPARATOR = /[._-]/;
const SEPARATORS = /[._-]/;
const HAS_LATIN = /[a-z]/;
const HAS_CONTENT = /[\p{L}\p{N}]/u;
const ASCII_WHITESPACE = /[ \t\n\v\f\r]/;

// Jieba patterns (with sag2_v1's finalseg.re_skip patch)
const JIEBA_RE_HAN = /([\u4E00-\u9FD5a-zA-Z0-9+#&._%\-]+)/;
const JIEBA_RE_SKIP = /(\r\n|\s)/;
const FINALSEG_RE_HAN = /([\u4E00-\u9FD5]+)/;
const FINALSEG_RE_SKIP = /([a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*%?)/;

const PREV_STATUS: Record<string, readonly string[]> = {
  B: ["E", "S"],
  M: ["M", "B"],
  S: ["S", "E"],
  E: ["B", "M"],
};
const STATES = ["B", "M", "S", "E"] as const;

interface HmmTables {
  start: Record<string, number>;
  trans: Record<string, Record<string, number>>;
  emit: Record<string, Record<string, number>>;
}

function defaultDataDir(): string {
  return path.resolve(import.meta.dirname, "data");
}

export function normalizeSag2(text: string): string {
  return text.normalize("NFKC").toLowerCase();
}

export function loadSag2Stopwords(filePath?: string): ReadonlySet<string> {
  const source = filePath ?? path.join(defaultDataDir(), "stopwords_sag2_v1.txt");
  const data = fs.readFileSync(source);
  const digest = createHash("sha256").update(data).digest("hex");
  if (digest !== STOPWORDS_SHA256) {
    throw new Error(`${source}: sha256 ${digest} != ${STOPWORDS_SHA256} pinned by ${ANALYZER_VERSION}`);
  }
  const words = data
    .toString("utf-8")
    .split(/\r?\n/)
    .filter((line) => line.length > 0 && !line.startsWith("#"));
  if (words.length !== STOPWORDS_COUNT) {
    throw new Error(`${source}: ${words.length} words, expected ${STOPWORDS_COUNT}`);
  }
  return new Set(words);
}

export class Sag2Analyzer {
  private readonly dataDir: string;
  private stopwordSet: ReadonlySet<string>;
  private freqMap: Map<string, number> | null = null;
  private totalFreq = 0;
  private hmm: HmmTables | null = null;
  private readonly cache = new Map<string, readonly string[]>();

  constructor(dataDir?: string) {
    this.dataDir = dataDir ?? defaultDataDir();
    this.stopwordSet = loadSag2Stopwords(path.join(this.dataDir, "stopwords_sag2_v1.txt"));
  }

  get stopwords(): ReadonlySet<string> {
    return this.stopwordSet;
  }

  replaceStopwords(words: ReadonlySet<string>): void {
    this.stopwordSet = new Set(words);
    this.cache.clear();
  }

  warmup(): void {
    this.ensureInitialized();
  }

  hasFreq(term: string): boolean {
    this.ensureInitialized();
    return (this.freqMap!.get(term) ?? 0) > 0;
  }

  private ensureInitialized(): void {
    if (this.freqMap !== null && this.hmm !== null) {
      return;
    }
    const dictRaw = zlib
      .gunzipSync(fs.readFileSync(path.join(this.dataDir, "jieba_dict.txt.gz")))
      .toString("utf-8");
    const freqMap = new Map<string, number>();
    let total = 0;
    for (const line of dictRaw.split("\n")) {
      if (!line) continue;
      const sp = line.indexOf(" ");
      if (sp <= 0) continue;
      const word = line.slice(0, sp);
      const freq = Number.parseInt(line.slice(sp + 1), 10);
      freqMap.set(word, freq);
      total += freq;
      for (let len = word.length - 1; len >= 1; len--) {
        const frag = word.slice(0, len);
        if (freqMap.has(frag)) {
          break;
        }
        freqMap.set(frag, 0);
      }
    }
    this.freqMap = freqMap;
    this.totalFreq = total;

    const hmmRaw = zlib
      .gunzipSync(fs.readFileSync(path.join(this.dataDir, "jieba_finalseg.json.gz")))
      .toString("utf-8");
    this.hmm = JSON.parse(hmmRaw) as HmmTables;
  }

  private getDag(sentence: string): number[][] {
    const freqMap = this.freqMap!;
    const n = sentence.length;
    const dag: number[][] = new Array(n);
    for (let k = 0; k < n; k++) {
      const tmplist: number[] = [];
      let i = k;
      let frag = sentence[k]!;
      while (i < n) {
        const val = freqMap.get(frag);
        if (val === undefined) {
          break;
        }
        if (val > 0) {
          tmplist.push(i);
        }
        i += 1;
        if (i < n) {
          frag = sentence.slice(k, i + 1);
        }
      }
      if (tmplist.length === 0) {
        tmplist.push(k);
      }
      dag[k] = tmplist;
    }
    return dag;
  }

  private calcRoute(sentence: string, dag: number[][]): number[] {
    const freqMap = this.freqMap!;
    const n = sentence.length;
    const routeProb = new Float64Array(n + 1);
    const routeNext = new Int32Array(n + 1);
    routeProb[n] = 0;
    routeNext[n] = 0;
    const logTotal = Math.log(this.totalFreq);

    for (let idx = n - 1; idx >= 0; idx--) {
      let bestProb = -Infinity;
      let bestX = idx;
      for (const x of dag[idx]!) {
        const word = sentence.slice(idx, x + 1);
        const f = freqMap.get(word) || 1;
        const p = Math.log(f) - logTotal + routeProb[x + 1]!;
        if (p > bestProb || (p === bestProb && x > bestX)) {
          bestProb = p;
          bestX = x;
        }
      }
      routeProb[idx] = bestProb;
      routeNext[idx] = bestX;
    }
    return Array.from(routeNext);
  }

  private viterbiCut(sentence: string): string[] {
    const hmm = this.hmm!;
    const n = sentence.length;
    if (n === 0) return [];

    let prevProb: Record<string, number> = {};
    let paths: Record<string, string[]> = {};
    const ch0 = sentence[0]!;
    for (const y of STATES) {
      const em = hmm.emit[y]?.[ch0] ?? MIN_FLOAT;
      prevProb[y] = (hmm.start[y] ?? MIN_FLOAT) + em;
      paths[y] = [y];
    }

    for (let t = 1; t < n; t++) {
      const ch = sentence[t]!;
      const curProb: Record<string, number> = {};
      const newPaths: Record<string, string[]> = {};
      for (const y of STATES) {
        const emP = hmm.emit[y]?.[ch] ?? MIN_FLOAT;
        let bestProb = -Infinity;
        let bestState = "";
        for (const y0 of PREV_STATUS[y]!) {
          const p = prevProb[y0]! + (hmm.trans[y0]?.[y] ?? MIN_FLOAT) + emP;
          if (p > bestProb || (p === bestProb && y0 > bestState)) {
            bestProb = p;
            bestState = y0;
          }
        }
        curProb[y] = bestProb;
        newPaths[y] = [...paths[bestState]!, y];
      }
      prevProb = curProb;
      paths = newPaths;
    }

    const endE = prevProb["E"]!;
    const endS = prevProb["S"]!;
    const bestFinalState = endS >= endE ? "S" : "E";
    const posList = paths[bestFinalState]!;

    const out: string[] = [];
    let begin = 0;
    let nexti = 0;
    for (let i = 0; i < n; i++) {
      const pos = posList[i]!;
      if (pos === "B") {
        begin = i;
      } else if (pos === "E") {
        out.push(sentence.slice(begin, i + 1));
        nexti = i + 1;
      } else if (pos === "S") {
        out.push(sentence[i]!);
        nexti = i + 1;
      }
    }
    if (nexti < n) {
      out.push(sentence.slice(nexti));
    }
    return out;
  }

  private finalsegCut(sentence: string): string[] {
    const out: string[] = [];
    const blocks = sentence.split(FINALSEG_RE_HAN);
    for (const blk of blocks) {
      if (!blk) continue;
      if (FINALSEG_RE_HAN.test(blk)) {
        for (const w of this.viterbiCut(blk)) {
          out.push(w);
        }
      } else {
        for (const x of blk.split(FINALSEG_RE_SKIP)) {
          if (x) {
            out.push(x);
          }
        }
      }
    }
    return out;
  }

  private cutDagHmm(sentence: string): string[] {
    const freqMap = this.freqMap!;
    const dag = this.getDag(sentence);
    const routeNext = this.calcRoute(sentence, dag);
    const out: string[] = [];
    const n = sentence.length;
    let x = 0;
    let buf = "";

    const flushBuf = () => {
      if (!buf) return;
      if (buf.length === 1) {
        out.push(buf);
      } else if (!freqMap.get(buf)) {
        for (const t of this.finalsegCut(buf)) {
          out.push(t);
        }
      } else {
        for (const elem of buf) {
          out.push(elem);
        }
      }
      buf = "";
    };

    while (x < n) {
      const y = routeNext[x]! + 1;
      const lWord = sentence.slice(x, y);
      if (y - x === 1) {
        buf += lWord;
      } else {
        flushBuf();
        out.push(lWord);
      }
      x = y;
    }
    flushBuf();
    return out;
  }

  private jiebaCut(sentence: string): string[] {
    this.ensureInitialized();
    const out: string[] = [];
    const blocks = sentence.split(JIEBA_RE_HAN);
    for (const blk of blocks) {
      if (!blk) continue;
      if (JIEBA_RE_HAN.test(blk)) {
        for (const w of this.cutDagHmm(blk)) {
          out.push(w);
        }
      } else {
        for (const x of blk.split(JIEBA_RE_SKIP)) {
          if (!x) continue;
          if (JIEBA_RE_SKIP.test(x)) {
            out.push(x);
          } else {
            for (const ch of x) {
              out.push(ch);
            }
          }
        }
      }
    }
    return out;
  }

  /**
   * Tokenize text with exact `sag2_v1.tokens(text)` parity (order preserved, duplicates kept).
   */
  tokens(text: string): string[] {
    const cached = this.cache.get(text);
    if (cached !== undefined) {
      // Maintain LRU order (delete + re-insert)
      this.cache.delete(text);
      this.cache.set(text, cached);
      return [...cached];
    }

    this.ensureInitialized();
    const freqMap = this.freqMap!;
    const stopwordSet = this.stopwordSet;
    const norm = normalizeSag2(text);
    const words: string[] = [];

    for (const word of this.jiebaCut(norm)) {
      if (HAS_SEPARATOR.test(word)) {
        for (const part of word.split(SEPARATORS)) {
          if (part.length >= 2 && HAS_LATIN.test(part)) {
            words.push(part);
          }
        }
      }
      const cpChars = Array.from(word);
      for (const length of [2, 3] as const) {
        if (cpChars.length > length) {
          for (let i = 0; i <= cpChars.length - length; i++) {
            const sub = cpChars.slice(i, i + length).join("");
            if ((freqMap.get(sub) ?? 0) > 0) {
              words.push(sub);
            }
          }
        }
      }
      words.push(word);
    }

    const result = words.filter((w) => HAS_CONTENT.test(w) && !stopwordSet.has(w));
    for (const token of result) {
      if (!token) {
        throw new Error("empty token");
      }
      if (ASCII_WHITESPACE.test(token)) {
        throw new Error(`token contains ASCII whitespace: ${JSON.stringify(token)}`);
      }
      if (token !== normalizeSag2(token)) {
        throw new Error(`token is not NFKC-lowercased: ${JSON.stringify(token)}`);
      }
    }

    if (this.cache.size >= CACHE_SIZE) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey !== undefined) {
        this.cache.delete(oldestKey);
      }
    }
    this.cache.set(text, result);
    return [...result];
  }
}

let sharedAnalyzer: Sag2Analyzer | null = null;

export function getSharedSag2Analyzer(): Sag2Analyzer {
  if (!sharedAnalyzer) {
    sharedAnalyzer = new Sag2Analyzer();
  }
  return sharedAnalyzer;
}

export function sag2Tokens(text: string): string[] {
  return getSharedSag2Analyzer().tokens(text);
}

// ============================================================================
// Phrase Utilities (`storage/phrase.py`)
// ============================================================================

export function containsPhrase(stream: readonly string[], phrase: readonly string[]): boolean {
  const width = phrase.length;
  if (width === 0 || width > stream.length) {
    return false;
  }
  const first = phrase[0]!;
  for (let i = 0; i <= stream.length - width; i++) {
    if (stream[i] === first) {
      let ok = true;
      for (let j = 1; j < width; j++) {
        if (stream[i + j] !== phrase[j]) {
          ok = false;
          break;
        }
      }
      if (ok) return true;
    }
  }
  return false;
}

function binarySearchContains(arr: readonly number[], target: number): boolean {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = arr[mid]!;
    if (v === target) return true;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return false;
}

export function intersectSorted(lists: readonly (readonly number[])[]): number[] {
  if (lists.length === 0) return [];
  const ordered = [...lists].sort((a, b) => a.length - b.length);
  const base = ordered[0]!;
  const others = ordered.slice(1);
  if (others.length === 0) {
    return [...base];
  }
  const out: number[] = [];
  for (const val of base) {
    let allHold = true;
    for (const other of others) {
      if (!binarySearchContains(other, val)) {
        allHold = false;
        break;
      }
    }
    if (allHold) {
      out.push(val);
    }
  }
  return out;
}

// ============================================================================
// Slot Graph Decomposition Validation (`strategy/decompose.py`)
// ============================================================================

export const DECOMPOSE_REF_RE = /\?[A-Za-z][A-Za-z0-9_]*/g;
export const DECOMPOSE_WORD_RE = /[\p{L}\p{N}]+(?:[-'\u2019][\p{L}\p{N}]+)*/gu;
export const DECOMPOSE_CAPITAL_RE =
  /(?<![\p{L}\p{N}_?])[A-Z][\p{L}\p{N}_'\u2019]*(?:[-\u2013][A-Z][\p{L}\p{N}_'\u2019]*)*(?:\s+(?:[A-Z][\p{L}\p{N}_'\u2019]*|of|the|and|del|de))*/gu;
export const DECOMPOSE_QUOTED_RE =
  /"([^"\n]+)"|\u201c([^\u201d\n]+)\u201d|(?<![\p{L}\p{N}_])'([^'\n]+)'(?![\p{L}\p{N}_])|\u2018([^\u2019\n]+)\u2019|`([^`\n]+)`|\u00ab([^\u00bb\n]+)\u00bb/gu;
export const DECOMPOSE_CJK_RE = /[\u3400-\u9fff]/;

export const DECOMPOSE_GRAMMAR = new Set([
  "a",
  "an",
  "the",
  "of",
  "in",
  "on",
  "at",
  "to",
  "for",
  "from",
  "by",
  "with",
  "and",
  "or",
  "is",
  "are",
  "was",
  "were",
  "be",
  "been",
  "being",
  "do",
  "does",
  "did",
  "has",
  "have",
  "had",
  "it",
  "its",
  "their",
  "that",
  "which",
  "who",
  "what",
  "where",
  "when",
  "why",
  "how",
  "this",
  "those",
  "these",
  "then",
  "as",
  "into",
  "through",
  "whose",
  "find",
  "identify",
  "determine",
  "whether",
]);

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function isSourced(value: string, sources: readonly string[]): boolean {
  const pat = new RegExp(`(?<![\\p{L}\\p{N}_])${escapeRegExp(value)}(?![\\p{L}\\p{N}_])`, "u");
  return sources.some((src) => pat.test(src));
}

export interface DecomposeSlot {
  slot_id: string;
  target_type: "entity" | "location" | "reason" | "event" | "number" | "yes_no";
  description: string;
  depends_on: string[];
  question_spans: string[];
}

export interface DecomposeSlotGraph {
  action: "decompose" | "single_slot";
  slots: DecomposeSlot[];
  terminal_slot: string;
}

export function validateDecomposeGraph(question: string, graph: DecomposeSlotGraph): string[] {
  const errors = new Set<string>();
  const slots = graph.slots;
  const ids = slots.map((s) => s.slot_id);
  if (slots.length < 1 || slots.length > 4) {
    return ["slot_count"];
  }
  if (new Set(ids).size !== ids.length) {
    errors.add("duplicate_slot");
  }
  const refFullRe = /^\?[A-Za-z][A-Za-z0-9_]*$/;
  if (ids.some((id) => !refFullRe.test(id))) {
    errors.add("slot_id");
  }
  if ((graph.action === "single_slot") !== (slots.length === 1)) {
    errors.add("action");
  }
  const mapping = new Map<string, DecomposeSlot>();
  for (const s of slots) {
    mapping.set(s.slot_id, s);
  }

  const ancestors = (slotId: string, visited: Set<string> = new Set()): Set<string> => {
    if (visited.has(slotId)) {
      errors.add("cycle");
      return new Set();
    }
    const slot = mapping.get(slotId);
    if (!slot) return new Set();
    const nextVisited = new Set(visited);
    nextVisited.add(slotId);
    const res = new Set<string>();
    for (const dep of slot.depends_on) {
      res.add(dep);
      for (const a of ancestors(dep, nextVisited)) {
        res.add(a);
      }
    }
    return res;
  };

  for (let index = 0; index < slots.length; index++) {
    const slot = slots[index]!;
    if (
      slot.question_spans.length === 0 ||
      slot.question_spans.some((span) => !span.trim() || !question.includes(span))
    ) {
      errors.add("question_spans");
    }
    if (slot.depends_on.some((dep) => !mapping.has(dep))) {
      errors.add("unknown_dependency");
    }
    const priorIds = new Set(ids.slice(0, index));
    if (slot.depends_on.some((dep) => mapping.has(dep) && !priorIds.has(dep))) {
      errors.add("forward_reference");
    }
    if (new Set(slot.depends_on).size !== slot.depends_on.length) {
      errors.add("duplicate_dependency");
    }
    const parents = ancestors(slot.slot_id);
    parents.delete(slot.slot_id);

    const sources = slot.question_spans.filter((span) => span && question.includes(span));
    for (const priorSlot of slots.slice(0, index)) {
      if (parents.has(priorSlot.slot_id)) {
        sources.push(priorSlot.description);
      }
    }

    const text = slot.description.replace(DECOMPOSE_REF_RE, " ");
    if (!slot.description.trim()) {
      errors.add("description");
    }
    const depSet = new Set(slot.depends_on);
    for (const ref of slot.description.match(DECOMPOSE_REF_RE) ?? []) {
      if (!depSet.has(ref)) {
        errors.add("unbound_reference");
      }
    }
    const qHasCjk = DECOMPOSE_CJK_RE.test(question);
    const dHasCjk = DECOMPOSE_CJK_RE.test(slot.description);
    if (!qHasCjk && dHasCjk) errors.add("language");
    if (qHasCjk && !dHasCjk) errors.add("language");

    const phrases: string[] = [];
    for (const m of text.matchAll(DECOMPOSE_CAPITAL_RE)) {
      phrases.push(m[0]);
    }
    for (const m of text.matchAll(DECOMPOSE_QUOTED_RE)) {
      for (let gi = 1; gi < m.length; gi++) {
        if (m[gi] !== undefined) {
          phrases.push(m[gi]!);
          break;
        }
      }
    }
    for (const phrase of phrases) {
      if (!isSourced(phrase, sources)) {
        errors.add("provenance");
      }
    }
    for (const m of text.matchAll(DECOMPOSE_WORD_RE)) {
      const word = m[0];
      if (!DECOMPOSE_GRAMMAR.has(word.toLowerCase()) && !isSourced(word, sources)) {
        errors.add("provenance");
      }
    }
  }

  const termAncestors = ancestors(graph.terminal_slot);
  const nonTerminalIds = new Set(ids);
  nonTerminalIds.delete(graph.terminal_slot);
  let termValid = mapping.has(graph.terminal_slot) && termAncestors.size === nonTerminalIds.size;
  if (termValid) {
    for (const id of nonTerminalIds) {
      if (!termAncestors.has(id)) {
        termValid = false;
        break;
      }
    }
  }
  if (!termValid) {
    errors.add("terminal_slot");
  }
  return Array.from(errors).sort();
}

// ============================================================================
// SAG2 Statistical Term Expansion (`strategy/expand.py`)
// ============================================================================

const NAME_WORD_PATTERN = "(?:\\p{Lu}\\.|\\p{Lu}[\\p{L}\\p{M}]*(?:[-’']\\p{Lu}[\\p{L}\\p{M}]*)*)";
export const EXPAND_NAMES_RE = new RegExp(
  `(?<![\\p{L}\\p{N}])${NAME_WORD_PATTERN}(?:[ \\t]+${NAME_WORD_PATTERN})+(?![\\p{L}\\p{N}])`,
  "gu",
);
export const EXPAND_SENTENCES_RE = /(?<!\b[A-Z])[.!?]\s+|[。！？]+\s*|\n+/;

export interface ExpansionSeedInput {
  chunk_id: string;
  body: string;
  score: number;
}

export interface ExpansionTermOutput {
  term: string;
  kind: "word" | "name_phrase";
  tokens: string[];
  surface: string | null;
  score: number;
  unweighted_score: number;
  seed_weight: number;
  seed_chunk_id: string;
  seed_score: number;
  tf: number;
  df: number;
  query_context_score: number;
}

export interface ExpandTermsDeps {
  nChunks: number;
  analyze: (text: string) => string[];
  termDf: (terms: string[]) => Record<string, number>;
  phraseDf: (
    phrases: string[][],
    maxCandidateChunks: number | null,
  ) => { ok: true; df: number[] } | { ok: false; errorCode: string };
  maxCandidatesPerPhrase?: number | null;
  phraseCandidateCounts?: (phrases: Set<string>) => Record<string, number>;
}

export interface ExpandTermsParams {
  question: string;
  seeds: ExpansionSeedInput[];
  limit: number;
  maxCandidateChunks: number | null;
}

interface SeedScan {
  words: string[];
  sentences: Array<{ words: string[]; contextTokens: string[] }>;
  phrases: Set<string>;
  surfaces: Map<string, string>;
}

interface SeedScoring {
  seed: ExpansionSeedInput;
  scan: SeedScan;
  counts: Map<string, number>;
  contexts: Map<string, number>;
  weight: number;
}

function compareCodePoints(a: string, b: string): number {
  const itA = a[Symbol.iterator]();
  const itB = b[Symbol.iterator]();
  while (true) {
    const rA = itA.next();
    const rB = itB.next();
    if (rA.done && rB.done) return 0;
    if (rA.done) return -1;
    if (rB.done) return 1;
    const cpA = rA.value.codePointAt(0)!;
    const cpB = rB.value.codePointAt(0)!;
    if (cpA !== cpB) return cpA - cpB;
  }
}

function nextafterPlusInf(x: number): number {
  if (Number.isNaN(x) || x === Number.POSITIVE_INFINITY) return x;
  if (x === 0) return Number.MIN_VALUE;
  const buf = new ArrayBuffer(8);
  const view = new DataView(buf);
  view.setFloat64(0, x, false);
  let bits = view.getBigUint64(0, false);
  bits = x > 0 ? bits + 1n : bits - 1n;
  view.setBigUint64(0, bits, false);
  return view.getFloat64(0, false);
}

function computeIdf(nChunks: number, df: number): number {
  return Math.log(1 + (nChunks - df + 0.5) / (df + 0.5));
}

function scanSeed(seed: ExpansionSeedInput, analyze: (text: string) => string[]): SeedScan {
  const words: string[] = [];
  const sentences: Array<{ words: string[]; contextTokens: string[] }> = [];
  const phrases = new Set<string>();
  const surfaces = new Map<string, string>();

  for (const text of seed.body.split(EXPAND_SENTENCES_RE)) {
    if (!text) continue;
    let ungrouped = "";
    let end = 0;
    const sentenceNames: string[] = [];
    for (const match of text.matchAll(EXPAND_NAMES_RE)) {
      const mText = match[0];
      const mStart = match.index ?? 0;
      const tokens = analyze(mText);
      if (tokens.length === 0) continue;
      const term = tokens.join(" ");
      if (tokens.length >= 2) {
        if (!surfaces.has(term)) surfaces.set(term, mText);
        phrases.add(term);
      }
      sentenceNames.push(term);
      ungrouped += `${text.slice(end, mStart)} `;
      end = mStart + mText.length;
    }
    const remainder = analyze(ungrouped + text.slice(end));
    const sentenceWords = [...remainder, ...sentenceNames];
    const contextTokens = analyze(text);
    for (const w of sentenceWords) words.push(w);
    sentences.push({ words: sentenceWords, contextTokens });
  }
  return { words, sentences, phrases, surfaces };
}

function computeContexts(
  scan: SeedScan,
  questionIdf: Map<string, number>,
): Map<string, number> {
  const out = new Map<string, number>();
  for (const sent of scan.sentences) {
    let total = 0.0;
    const seen = new Set<string>();
    for (const tok of sent.contextTokens) {
      if (seen.has(tok)) continue;
      seen.add(tok);
      const idfVal = questionIdf.get(tok);
      if (idfVal !== undefined) {
        total += idfVal;
      }
    }
    for (const w of sent.words) {
      const prev = out.get(w) ?? 0.0;
      if (total > prev) {
        out.set(w, total);
      } else if (!out.has(w)) {
        out.set(w, 0.0);
      }
    }
  }
  return out;
}

function scoreTerms(
  scoring: readonly SeedScoring[],
  dfMap: ReadonlyMap<string, number>,
  original: ReadonlySet<string>,
  nChunks: number,
): Map<string, ExpansionTermOutput> {
  const best = new Map<string, ExpansionTermOutput>();
  for (const item of scoring) {
    const { seed, scan, counts, contexts, weight } = item;
    for (const [term, tf] of counts.entries()) {
      const termDf = dfMap.get(term) ?? 0;
      const tokens = term.split(" ");
      if (termDf === 0 || tokens.every((t) => original.has(t))) {
        continue;
      }
      const context = contexts.get(term) ?? 0;
      const idf = computeIdf(nChunks, termDf);
      const unweighted = (1 + Math.log(tf)) * idf * (1 + context);
      const candidate: ExpansionTermOutput = {
        term,
        kind: scan.phrases.has(term) ? "name_phrase" : "word",
        tokens,
        surface: scan.surfaces.get(term) ?? null,
        score: unweighted * weight,
        unweighted_score: unweighted,
        seed_weight: weight,
        seed_chunk_id: seed.chunk_id,
        seed_score: seed.score,
        tf,
        df: termDf,
        query_context_score: context,
      };
      const current = best.get(term);
      if (current === undefined || candidate.score > current.score) {
        best.set(term, candidate);
      }
    }
  }
  return best;
}

export function runExpandTerms(
  params: ExpandTermsParams,
  deps: ExpandTermsDeps,
): { ok: true; terms: ExpansionTermOutput[] } | { ok: false; errorCode: string } {
  const nChunks = deps.nChunks;
  const original = new Set(deps.analyze(params.question));
  if (params.seeds.length === 0) {
    return { ok: true, terms: [] };
  }

  const scans = params.seeds.map((s) => scanSeed(s, deps.analyze));
  const wordSet = new Set<string>(original);
  const phraseTerms = new Set<string>();
  for (const scan of scans) {
    for (const w of scan.words) wordSet.add(w);
    for (const p of scan.phrases) phraseTerms.add(p);
  }
  const sortedWords = Array.from(wordSet).sort(compareCodePoints);
  const rawDf = sortedWords.length > 0 ? deps.termDf(sortedWords) : {};

  const questionIdf = new Map<string, number>();
  for (const w of original) {
    questionIdf.set(w, computeIdf(nChunks, rawDf[w] ?? 0));
  }

  let maxSeedScore = 0.0;
  for (const s of params.seeds) {
    if (s.score > maxSeedScore) maxSeedScore = s.score;
  }

  const scoring: SeedScoring[] = params.seeds.map((seed, idx) => {
    const scan = scans[idx]!;
    const counts = new Map<string, number>();
    for (const w of scan.words) {
      counts.set(w, (counts.get(w) ?? 0) + 1);
    }
    const contexts = computeContexts(scan, questionIdf);
    const weight = 0.5 + 0.5 * (maxSeedScore > 0 ? seed.score / maxSeedScore : 0);
    return { seed, scan, counts, contexts, weight };
  });

  const wordDf = new Map<string, number>();
  for (const [term, val] of Object.entries(rawDf)) {
    if (!phraseTerms.has(term)) {
      wordDf.set(term, val);
    }
  }

  const wordBest = scoreTerms(scoring, wordDf, original, nChunks);
  const wordScores = Array.from(wordBest.values())
    .map((t) => t.score)
    .sort((a, b) => b - a);
  let cutoff = wordScores.length >= params.limit ? wordScores[params.limit - 1]! : -Infinity;
  if (
    scoring.some((item) => !Number.isFinite(item.weight)) ||
    wordScores.some((s) => !Number.isFinite(s))
  ) {
    cutoff = -Infinity;
  }

  let eligible = new Set<string>();
  for (const item of scoring) {
    for (const term of item.scan.phrases) {
      if (term.split(" ").every((t) => original.has(t))) {
        continue;
      }
      const ctx = item.contexts.get(term) ?? 0;
      if (
        nChunks < 1 ||
        !Number.isFinite(cutoff) ||
        !Number.isFinite(item.weight) ||
        item.weight < 0 ||
        !Number.isFinite(ctx) ||
        ctx < 0
      ) {
        eligible.add(term);
        continue;
      }
      const tf = item.counts.get(term) ?? 0;
      const unweighted = (1 + Math.log(tf)) * computeIdf(nChunks, 1) * (1 + ctx);
      const upper = nextafterPlusInf(unweighted * item.weight);
      if (upper >= cutoff) {
        eligible.add(term);
      }
    }
  }

  if (deps.maxCandidatesPerPhrase !== null && deps.maxCandidatesPerPhrase !== undefined && eligible.size > 0 && deps.phraseCandidateCounts) {
    const counts = deps.phraseCandidateCounts(eligible);
    const kept = new Set<string>();
    for (const p of eligible) {
      if ((counts[p] ?? 0) <= deps.maxCandidatesPerPhrase) {
        kept.add(p);
      }
    }
    eligible = kept;
  }

  const orderedPhrases = Array.from(eligible)
    .sort(compareCodePoints)
    .map((term) => term.split(" "));
  const phraseDfMap = new Map<string, number>();
  if (orderedPhrases.length > 0) {
    const phRes = deps.phraseDf(orderedPhrases, params.maxCandidateChunks);
    if (!phRes.ok) {
      return { ok: false, errorCode: phRes.errorCode };
    }
    for (let i = 0; i < orderedPhrases.length; i++) {
      phraseDfMap.set(orderedPhrases[i]!.join(" "), phRes.df[i]!);
    }
  }

  const combinedDf = new Map<string, number>(wordDf);
  for (const [k, v] of phraseDfMap.entries()) {
    combinedDf.set(k, v);
  }
  const finalBest = scoreTerms(scoring, combinedDf, original, nChunks);
  const ranked = Array.from(finalBest.values()).sort((a, b) => {
    if (a.score !== b.score) return b.score - a.score;
    return compareCodePoints(a.term, b.term);
  });
  return { ok: true, terms: ranked.slice(0, params.limit) };
}
