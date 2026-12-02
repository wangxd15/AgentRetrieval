/**
 * V3.0 In-Process TypeScript + Native C++17 N-API Retrieval Engine (`ts-search-engine.ts`).
 *
 * Replaces the live Python `search_daemon.py` child process with an in-process engine supporting
 * all 7 M3Bridge RPC operations (`ping`, `open_snapshot`, `multi_condition_search`,
 * `jev_score_sections`, `encode_neural_sparse`, `extract_entities`, `validate_slot_graph`)
 * with zero Python runtime dependency and 100% snapshot compatibility.
 */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { ZVecIndexType } from "@zvec/zvec";
import type { ValidateSlotGraphResponse } from "../contracts/core-schemas.ts";
import { resolveRepoRoot } from "../llm/provider-setup.ts";
import { ArspinvIndex, type ZvecHit } from "./arspinv-index.ts";
import {
  DEFAULT_JEV_RULES,
  SAG2_JEV_RULES,
  resolveJevConfig,
  scoreJevSections,
  type JevEngineConfig,
  type JevRulesConfig,
  type JevScoreSectionsResult,
  type JevSectionInput,
} from "./jev-client.ts";
import {
  compileSafeRegex,
  RG_EXECUTABLE,
  runLayer2LocalWindow,
  termDfMap,
  titleCandidateDocIds,
} from "./rg-adapter.ts";
import {
  ANALYZER_VERSION,
  containsPhrase,
  DECOMPOSE_CAPITAL_RE,
  DECOMPOSE_CJK_RE,
  DECOMPOSE_QUOTED_RE,
  DECOMPOSE_REF_RE,
  getSharedSag2Analyzer,
  isSourced,
  runExpandTerms,
  sag2Tokens,
  validateDecomposeGraph,
  type DecomposeSlot,
  type ExpansionSeedInput,
} from "./sag2-analyzer.ts";
import {
  filterSag2ExpandedTermsPostExtraction,
  filterSag2ExpandedTermsWithLlm,
  resolveSag2FilterConfig,
  SAG2_CANDIDATE_POOL_LIMIT,
  type Sag2LlmFilterConfig,
} from "./sag2-filter.ts";
import {
  bodyCandidatesSmall,
  buildPreviewSnippet,
  dfBodyMap,
  escapeRegExp,
  KWIC_STOPWORDS,
  matchesTriStateFilter,
  openZvecReadOnly,
  parseLinkedDocIds,
  readTermStatsMeta,
  SnapshotHandle,
  sqlPhraseBodyCandidates,
  sqlPhraseBodyCountCapped,
} from "./snapshot-handle.ts";
import {
  tryCreateNativeSparseDocEncoder,
  type SparseDocumentEncoderBackend,
} from "./sparse-doc-encoder.ts";
import {
  SparseQueryEncoder,
  type SparseQueryVector,
} from "./sparse-query-encoder.ts";

const RPC_VERSION = "1.5.0";
const MAX_TOPK = 100_000;
const SPARSE_QUERY_CACHE_MAX = 512;
const JEV_SESSION_CACHE_MAX = 32_768;

// Pinned SAG2/JEV constants (strategy/jev_config.py)
const JEV_POOL = 100;
const JEV_PROTECTED = 5;
const JEV_SEED_K = 10;
const JEV_TERM_LIMIT = 20;
const JEV_PHRASE_CANDIDATE_LIMIT = 2000;
const JEV_PER_PHRASE_CANDIDATE_LIMIT = 1457;
const JEV_MAX_DEPTH = 1000;
const JEV_FUSION_OFFSET = 61;
const JEV_RANKING_TERM_LIMIT = 80;

const CAPITALIZED_ENTITY_RE = /\b(?:[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,}){0,3})\b/g;
const QUOTED_ENTITY_RE = /"([^"\n]{2,64})"|'([^'\n]{2,64})'/;
const METADATA_EXPR_RE =
  /\bmetadata\s*[:.]\s*(?:[A-Za-z0-9_.-]+\s*[:=]\s*)?(?:"[^"]*"|'[^']*'|[^\s()]+)/gi;
const METADATA_BARE_RE = /\bmetadata\s*:/gi;
const SPARSE_OP_SYMBOLS_RE = /&&|\|\||[(){}\[\]"]/g;
const BOUNDARY_SINGLE_QUOTE_RE = /(?<!\w)'|'(?!\w)/g;
const BOOLEAN_KEYWORD_RE = /\b(?:AND|OR|NOT)\b/g;
const CODE_OR_DATE_RE =
  /(?:\b[A-Z]{2,}[_-]?\d+\b|\b[a-z]+\d+[a-z0-9_-]*\b|\b\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|\b(?:0x)?[0-9a-f]{6,}\b|\bv?\d+\.\d+(?:\.\d+)?\b|`[^`]+`|\b[a-z]+_[a-z0-9_]+\b)/;
const DIGIT_TOKEN_RE = /\b\d+(?:\.\d+)?\b/;
const HEX_ID_RE = /\b[0-9a-fA-F]{24,64}\b/g;
const HEX_ID_FULL_RE = /^[0-9a-fA-F]{24,64}$/;
const WIKI_SOURCE_PTR_RE =
  /\[\[source:\s*([^#\]]+?)(?:#L\d+(?:-L\d+)?)?\s*\(bytes\s+(\d+)\.\.(\d+)\)\]\]/g;
const RM3_OPAQUE_ID_RE =
  /(?:\beid_[0-9a-z_-]{2,24}\b|\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8,23}\b|\b[0-9a-f]{24,64}\b)/i;
const RM3_OPAQUE_ID_FULL_RE =
  /^(?:\beid_[0-9a-z_-]{2,24}\b|(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8,23}|[0-9a-f]{24,64})$/i;

const INSTRUCTION_PREFIX_RE =
  /^(?:please\s+)?(?:find|locate|search(?:\s+for)?|look\s+up|retrieve)\s+(?:(?:all|any|explicit|relevant|exact|specific)\s+)*(?:documents?|passages?|sections?|docs?|articles?|chunks?|explicit\s+statements?|explicit\s+mentions?|mentions?|a\s+dedicated\s+doc(?:ument)?|an?\s+explicit\s+mention)(?:\s+(?:that|which|literally|explicitly|co-locating|mentioning|containing|with|of|about|on|for))*\s+/i;

const ISO_OR_SLASH_DATE_RE = /\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b/g;
const TEXTUAL_DATE_RE =
  /\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b/gi;

const LEADING_STARTER_RE =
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

function roundNum(val: number, digits: number): number {
  return Number(val.toFixed(digits));
}

function lruGet<K, V>(map: Map<K, V>, key: K): V | undefined {
  const val = map.get(key);
  if (val !== undefined) {
    map.delete(key);
    map.set(key, val);
  }
  return val;
}

function lruSet<K, V>(map: Map<K, V>, key: K, val: V, maxSize: number): void {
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

function stripQueryInstructionPrefix(queryText: string): string {
  const raw = String(queryText || "").trim();
  if (!raw) return "";
  const stripped = raw.replace(INSTRUCTION_PREFIX_RE, "").trim();
  if (stripped && stripped.split(/\s+/).length >= 2) {
    return stripped;
  }
  return raw;
}

function buildScopedDateRegex(text: string): string | null {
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

function computeBm25Sharpness(hits: readonly ZvecHit[]): number {
  if (hits.length === 0) return 1.0;
  if (hits.length < 5) return 1.5;
  const top1 = hits[0]!.score;
  const k = Math.min(10, hits.length);
  let sum = 0;
  for (let i = 0; i < k; i++) sum += hits[i]!.score;
  const meanTopK = sum / k;
  return top1 / Math.max(meanTopK, 1e-6);
}

function computeAdaptiveChannelWeights(params: {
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

function buildZvecOrdFilter(chunkOrds: Set<number> | null): string | null {
  if (chunkOrds === null || chunkOrds.size === 0 || chunkOrds.size > 2048) {
    return null;
  }
  const sorted = Array.from(chunkOrds).sort((a, b) => a - b);
  return `chunk_ord in (${sorted.join(", ")})`;
}

class CandAgg {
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

interface CompiledPatternSpec {
  order: number;
  name: string;
  type: string;
  regex: RegExp;
  nsRule: string;
  nsTemplate: string | null;
  nsValue: string | null;
  keyGroup: number | null;
}

export interface TsSearchEngineOptions {
  repoRoot?: string;
  sparseModelDir?: string;
  env?: Record<string, string | undefined>;
  sparseDocEncoder?: SparseDocumentEncoderBackend;
  sag2FilterConfig?: Sag2LlmFilterConfig | null;
  enableSag2PostClean?: boolean;
}

export class TsSearchEngine {
  readonly repoRoot: string;
  private readonly customEnv?: Record<string, string | undefined>;
  private readonly explicitSparseModelDir?: string;
  private readonly snapshots = new Map<string, SnapshotHandle>();
  private activeSnapshotKey: string | null = null;

  private sparseEncoder: SparseQueryEncoder | null = null;
  private sparseDocEncoder: SparseDocumentEncoderBackend | null = null;
  private readonly sag2FilterConfig: Sag2LlmFilterConfig | null;
  private readonly defaultEnableSag2PostClean: boolean;
  private sparseQueryCache = new Map<string, SparseQueryVector>();
  private wpShatterCache = new Map<string, number>();
  private jevScoreCache = new Map<string, number>();
  private entityPatternsCache: CompiledPatternSpec[] | null = null;
  private closed = false;

  constructor(options: TsSearchEngineOptions = {}) {
    this.repoRoot = options.repoRoot ?? resolveRepoRoot();
    this.customEnv = options.env;
    this.explicitSparseModelDir = options.sparseModelDir;
    this.sparseDocEncoder = options.sparseDocEncoder ?? null;
    this.sag2FilterConfig =
      options.sag2FilterConfig !== undefined
        ? options.sag2FilterConfig
        : resolveSag2FilterConfig(this.repoRoot, this.customEnv);
    const postCleanEnv =
      this.customEnv?.AR_SAG2_POST_CLEAN?.trim() ?? process.env.AR_SAG2_POST_CLEAN?.trim();
    this.defaultEnableSag2PostClean =
      options.enableSag2PostClean ?? (postCleanEnv === "1" || postCleanEnv === "true");
  }

  private resolveSparseModelDir(): string {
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

  private getSparseEncoder(): SparseQueryEncoder {
    if (this.sparseEncoder === null) {
      this.sparseEncoder = new SparseQueryEncoder(this.resolveSparseModelDir());
    }
    return this.sparseEncoder;
  }

  private getSparseQueryVector(cleanQuery: string): SparseQueryVector {
    const cached = lruGet(this.sparseQueryCache, cleanQuery);
    if (cached !== undefined) return cached;
    const vec = this.getSparseEncoder().encodeQueryTyped(cleanQuery);
    lruSet(this.sparseQueryCache, cleanQuery, vec, SPARSE_QUERY_CACHE_MAX);
    return vec;
  }

  private countWpShatter(queryText: string): number {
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

  private static hasSparseIndex(snapshotDir: string): boolean {
    return (
      fs.existsSync(path.join(snapshotDir, "neural_sparse.inv")) ||
      fs.existsSync(path.join(snapshotDir, "neural_sparse.zvec"))
    );
  }

  private resolveSnapshot(params: Record<string, unknown>): SnapshotHandle {
    const snapDir = params.snapshot_dir;
    if (snapDir) {
      const resolved = path.resolve(String(snapDir));
      const existing = this.snapshots.get(resolved);
      if (existing) return existing;
      this.openSnapshot({ snapshot_dir: resolved });
      return this.snapshots.get(resolved)!;
    }
    if (this.activeSnapshotKey) {
      const active = this.snapshots.get(this.activeSnapshotKey);
      if (active) return active;
    }
    throw new Error("No snapshot is currently open; call open_snapshot first or pass snapshot_dir");
  }

  // ------------------------------------------------------------------
  // 1. ping
  // ------------------------------------------------------------------

  ping(): {
    status: string;
    pid: number;
    rpc_version: string;
    loaded_snapshots: string[];
    sparse_model_loaded: boolean;
    rg_executable: string;
  } {
    return {
      status: "ok",
      pid: process.pid,
      rpc_version: RPC_VERSION,
      loaded_snapshots: Array.from(this.snapshots.keys()),
      sparse_model_loaded: this.sparseEncoder !== null,
      rg_executable: RG_EXECUTABLE,
    };
  }

  // ------------------------------------------------------------------
  // 2. open_snapshot
  // ------------------------------------------------------------------

  openSnapshot(params: {
    snapshot_dir: string;
    open_sparse?: boolean;
    preload_sparse?: boolean;
    force_reload?: boolean;
  }): {
    snapshot_dir: string;
    corpus_version: string;
    doc_count: number;
    chunk_count: number;
    bm25_ready: boolean;
    neural_sparse_ready: boolean;
    rg_docs_ready: boolean;
    term_stats_ready: boolean;
    active_lexical_profiles: Record<string, unknown>;
  } {
    if (!params.snapshot_dir) {
      throw new Error("open_snapshot requires 'snapshot_dir'");
    }
    const resolvedDir = path.resolve(String(params.snapshot_dir));
    const forceReload = Boolean(params.force_reload ?? false);
    const openSparse = Boolean(params.open_sparse ?? true);
    const preloadSparse = Boolean(params.preload_sparse ?? false);

    getSharedSag2Analyzer().warmup();

    let handle = !forceReload ? this.snapshots.get(resolvedDir) : undefined;
    if (!handle) {
      const prev = this.snapshots.get(resolvedDir);
      if (prev) {
        prev.close();
        this.snapshots.delete(resolvedDir);
      }
      handle = SnapshotHandle.openFromDisk(resolvedDir, { openSparse });
      this.snapshots.set(resolvedDir, handle);
    }

    this.activeSnapshotKey = resolvedDir;
    if (openSparse && handle.sparseInv === null && handle.sparseCol === null) {
      const invPath = path.join(resolvedDir, "neural_sparse.inv");
      const sparseDir = path.join(resolvedDir, "neural_sparse.zvec");
      if (fs.existsSync(invPath)) {
        handle.sparseInv = ArspinvIndex.openReadOnly(invPath);
      } else if (fs.existsSync(sparseDir)) {
        handle.sparseCol = openZvecReadOnly(sparseDir);
      }
    }

    if (preloadSparse) {
      this.getSparseEncoder();
    }

    return {
      snapshot_dir: handle.snapshotDir,
      corpus_version: handle.corpusVersion,
      doc_count: handle.docs.size,
      chunk_count: handle.chunks.length,
      bm25_ready: handle.bm25Col !== null,
      neural_sparse_ready: handle.sparseInv !== null || handle.sparseCol !== null,
      rg_docs_ready: handle.rgDocsDir !== null,
      term_stats_ready:
        handle.termStatsPath !== null ||
        fs.existsSync(path.join(handle.snapshotDir, "term_stats.sqlite")),
      active_lexical_profiles:
        (handle.manifest.active_lexical_profiles as Record<string, unknown>) ?? {},
    };
  }

  // ------------------------------------------------------------------
  // Zvec BM25 / Neural Sparse Channel Query
  // ------------------------------------------------------------------

  private async queryZvecChannel(
    handle: SnapshotHandle,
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
      const qVec = this.getSparseQueryVector(cleanQuery);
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

  // ------------------------------------------------------------------
  // SAG2 Expansion + Hoisted Ranking + DPP Diversity
  // ------------------------------------------------------------------

  private async expandAndRetrieveHop(
    handle: SnapshotHandle,
    params: {
      origQuery: string;
      seedOrds: number[];
      seedScores: Map<number, number>;
      seenOrds: Set<number>;
      useSparse: boolean;
      allowedChunkOrds: Set<number> | null;
      allowedZvecFilter: string | null;
      aggByOrd: Map<number, CandAgg>;
      r1Depth: number;
      cleanSag2Expansion?: boolean;
    },
  ): Promise<{
    expandedTerms: string[];
    hopSortedOrds: number[];
    hopBestHits: Map<number, number>;
  }> {
    const { origQuery, seedOrds, seedScores, seenOrds, aggByOrd, r1Depth } = params;
    if (seedOrds.length === 0 || !origQuery) {
      return { expandedTerms: [], hopSortedOrds: [], hopBestHits: new Map() };
    }

    const seeds: ExpansionSeedInput[] = seedOrds.map((cord) => {
      const meta = handle.chunks[cord]!;
      const agg = aggByOrd.get(cord)!;
      const sc = seedScores.get(cord) ?? Math.max(agg.rrfScore, agg.bestScore, 1e-6);
      return {
        chunk_id: meta.chunk_id,
        body: handle.readChunkText(meta),
        score: sc,
      };
    });

    const tsConn = handle.openTermStats();
    const perPhraseLimit =
      handle.chunks.length > 20_000 ? 250 : JEV_PER_PHRASE_CANDIDATE_LIMIT;

    let fallbackDf: Record<string, number> | null = null;
    const ensureFallbackDf = (): Record<string, number> => {
      if (fallbackDf !== null) return fallbackDf;
      const counts: Record<string, number> = {};
      for (const meta of handle.chunks) {
        const toks = new Set(sag2Tokens(handle.readChunkText(meta)));
        for (const t of toks) {
          counts[t] = (counts[t] ?? 0) + 1;
        }
      }
      fallbackDf = counts;
      return fallbackDf;
    };

    const makeExpandDeps = (disablePhrases: boolean) => ({
      nChunks: tsConn
        ? Number(readTermStatsMeta(tsConn).n_chunks ?? handle.chunks.length)
        : handle.chunks.length,
      analyze: (txt: string) => sag2Tokens(txt),
      termDf: (terms: string[]) => {
        if (tsConn) return dfBodyMap(tsConn, terms);
        const fb = ensureFallbackDf();
        const out: Record<string, number> = {};
        for (const t of terms) out[t] = fb[t] ?? 0;
        return out;
      },
      phraseDf: (phrases: string[][], maxCandidateChunks: number | null) => {
        if (disablePhrases) {
          return { ok: true as const, df: phrases.map(() => 0) };
        }
        if (tsConn) {
          let limitCap = maxCandidateChunks;
          if (
            handle.chunks.length > 20_000 &&
            limitCap !== null &&
            limitCap >= JEV_PHRASE_CANDIDATE_LIMIT
          ) {
            limitCap = Math.max(limitCap, 4_000);
          } else if (handle.chunks.length > 20_000 && limitCap === null) {
            limitCap = 4_000;
          }
          const candidates = new Map<number, string[][]>();
          if (handle.chunks.length > 20_000) {
            const allPhToks = Array.from(new Set(phrases.flat()));
            const phDfMap = allPhToks.length > 0 ? dfBodyMap(tsConn, allPhToks) : {};
            const phCandsMap = phrases.map((ph) => sqlPhraseBodyCandidates(tsConn, ph, phDfMap));
            if (limitCap !== null) {
              const unionSet = new Set<number>();
              for (const ords of phCandsMap) {
                for (const o of ords) unionSet.add(o);
              }
              if (unionSet.size > limitCap) {
                return { ok: false as const, errorCode: "budget_exhausted" };
              }
            }
            phrases.forEach((ph, idx) => {
              for (const ord of phCandsMap[idx]!) {
                let list = candidates.get(ord);
                if (!list) {
                  list = [];
                  candidates.set(ord, list);
                }
                list.push(ph);
              }
            });
          } else {
            const phCandsMap = phrases.map((ph) => bodyCandidatesSmall(tsConn, ph));
            if (limitCap !== null) {
              const unionSet = new Set<number>();
              for (const ords of phCandsMap) {
                for (const o of ords) unionSet.add(o);
              }
              if (unionSet.size > limitCap) {
                return { ok: false as const, errorCode: "budget_exhausted" };
              }
            }
            phrases.forEach((ph, idx) => {
              for (const ord of phCandsMap[idx]!) {
                let list = candidates.get(ord);
                if (!list) {
                  list = [];
                  candidates.set(ord, list);
                }
                list.push(ph);
              }
            });
          }
          const counts = new Map<string, number>();
          for (const ph of phrases) counts.set(ph.join(" "), 0);
          for (const [candOrd, candPhrases] of candidates.entries()) {
            if (candOrd >= 0 && candOrd < handle.chunks.length) {
              const stream = handle.getChunkTokens(candOrd);
              for (const ph of candPhrases) {
                if (containsPhrase(stream, ph)) {
                  const key = ph.join(" ");
                  counts.set(key, (counts.get(key) ?? 0) + 1);
                }
              }
            }
          }
          return {
            ok: true as const,
            df: phrases.map((ph) => counts.get(ph.join(" ")) ?? 0),
          };
        }
        const counts = new Map<string, number>();
        for (const ph of phrases) counts.set(ph.join(" "), 0);
        for (let cord = 0; cord < handle.chunks.length; cord++) {
          const stream = handle.getChunkTokens(cord);
          for (const ph of phrases) {
            if (containsPhrase(stream, ph)) {
              const key = ph.join(" ");
              counts.set(key, (counts.get(key) ?? 0) + 1);
            }
          }
        }
        return {
          ok: true as const,
          df: phrases.map((ph) => counts.get(ph.join(" ")) ?? 0),
        };
      },
      maxCandidatesPerPhrase: disablePhrases ? 0 : perPhraseLimit,
      phraseCandidateCounts: (phraseStrs: Set<string>) => {
        if (disablePhrases) {
          const out: Record<string, number> = {};
          for (const p of phraseStrs) out[p] = 0;
          return out;
        }
        if (!tsConn) {
          const out: Record<string, number> = {};
          for (const p of phraseStrs) out[p] = 1;
          return out;
        }
        const counts: Record<string, number> = {};
        if (handle.chunks.length > 20_000) {
          const tokMap = new Map<string, string[]>();
          const allToks = new Set<string>();
          for (const pStr of phraseStrs) {
            const toks = sag2Tokens(pStr);
            tokMap.set(pStr, toks);
            if (toks.length >= 2) {
              for (const t of toks) allToks.add(t);
            }
          }
          const dfMap = allToks.size > 0 ? dfBodyMap(tsConn, Array.from(allToks)) : {};
          for (const [pStr, toks] of tokMap.entries()) {
            counts[pStr] =
              toks.length < 2
                ? 0
                : sqlPhraseBodyCountCapped(tsConn, toks, perPhraseLimit, dfMap);
          }
        } else {
          for (const pStr of phraseStrs) {
            const toks = sag2Tokens(pStr);
            counts[pStr] = toks.length < 2 ? 0 : bodyCandidatesSmall(tsConn, toks).length;
          }
        }
        return counts;
      },
    });

    const usePostClean = Boolean(params.cleanSag2Expansion || this.defaultEnableSag2PostClean);
    const useLlmFilter = Boolean(this.sag2FilterConfig);
    const expandPoolLimit =
      usePostClean || useLlmFilter ? Math.max(JEV_TERM_LIMIT, SAG2_CANDIDATE_POOL_LIMIT) : JEV_TERM_LIMIT;
    let expandRes = runExpandTerms(
      {
        question: origQuery,
        seeds,
        limit: expandPoolLimit,
        maxCandidateChunks: JEV_PHRASE_CANDIDATE_LIMIT,
      },
      makeExpandDeps(false),
    );
    if (!expandRes.ok && expandRes.errorCode === "budget_exhausted") {
      expandRes = runExpandTerms(
        {
          question: origQuery,
          seeds,
          limit: expandPoolLimit,
          maxCandidateChunks: null,
        },
        makeExpandDeps(true),
      );
    }

    const validRawExpanded = (expandRes.ok ? expandRes.terms : []).filter((t) => {
      HEX_ID_RE.lastIndex = 0;
      if (HEX_ID_RE.test(t.term)) return false;
      if (RM3_OPAQUE_ID_RE.test(t.term)) return false;
      const low = t.term.toLowerCase();
      return low !== "wiki" && low !== "msgs" && low !== "refs";
    });
    const cleanExpandedPool =
      usePostClean || useLlmFilter
        ? filterSag2ExpandedTermsPostExtraction(validRawExpanded, expandPoolLimit)
        : validRawExpanded;
    let expandedObjs = cleanExpandedPool.slice(0, JEV_TERM_LIMIT);
    if (this.sag2FilterConfig && cleanExpandedPool.length > 0) {
      const llmPicked = await filterSag2ExpandedTermsWithLlm({
        question: origQuery,
        candidates: cleanExpandedPool,
        config: this.sag2FilterConfig,
      });
      if (llmPicked && llmPicked.length >= 3) {
        expandedObjs = llmPicked;
      }
    }
    const expandedTerms = expandedObjs.map((t) => t.term);
    if (expandedObjs.length === 0) {
      return { expandedTerms: [], hopSortedOrds: [], hopBestHits: new Map() };
    }
    if (params.allowedChunkOrds !== null && params.allowedChunkOrds.size === 0) {
      return { expandedTerms, hopSortedOrds: [], hopBestHits: new Map() };
    }

    const cleanedOrigForRank = origQuery.replace(HEX_ID_RE, " ").trim();
    const rankingTokens = Array.from(
      new Set([
        ...sag2Tokens(cleanedOrigForRank),
        ...expandedObjs
          .flatMap((t) => t.tokens)
          .filter((tok) => !HEX_ID_FULL_RE.test(tok) && !RM3_OPAQUE_ID_FULL_RE.test(tok)),
      ]),
    ).slice(0, JEV_RANKING_TERM_LIMIT);
    const rankingText = rankingTokens.length > 0 ? rankingTokens.join(" ") : cleanedOrigForRank;
    const combinedSparseQuery = `${cleanedOrigForRank} ${expandedTerms.slice(0, 10).join(" ")}`.trim();

    const smallScopeOrds =
      params.allowedChunkOrds !== null && params.allowedChunkOrds.size <= 512
        ? Array.from(params.allowedChunkOrds).sort((a, b) => a - b)
        : null;
    let scopedDocsForR1: ReturnType<SnapshotHandle["docs"]["get"]>[] = [];
    let allowedDocIdsForTitle: Set<string> | null = null;
    if (params.allowedChunkOrds !== null && params.allowedChunkOrds.size <= 1024) {
      const docIdsSet = new Set<string>();
      for (const c of params.allowedChunkOrds) {
        if (c >= 0 && c < handle.chunks.length) docIdsSet.add(handle.chunks[c]!.doc_id);
      }
      allowedDocIdsForTitle = docIdsSet;
      scopedDocsForR1 = Array.from(docIdsSet)
        .map((d) => handle.docs.get(d))
        .filter((d): d is NonNullable<typeof d> => d !== undefined);
    } else {
      scopedDocsForR1 = Array.from(handle.docs.values());
    }

    const hasTermStatsDb = tsConn !== null;
    const sharedOverfetch = Math.min(MAX_TOPK, Math.max(Math.max(r1Depth * 4, 400) * 25, 2000));
    const extBm25Topk = Math.min(MAX_TOPK, r1Depth + seenOrds.size);
    const sharedBm25Topk = Math.max(sharedOverfetch, extBm25Topk);

    const dfByTok = new Map<string, number>();
    if (hasTermStatsDb && params.allowedChunkOrds === null && tsConn) {
      const wordToks = Array.from(
        new Set(
          expandedObjs
            .filter((et) => et.kind === "word" && et.tokens.length > 0)
            .map((et) => et.tokens[0]!),
        ),
      );
      if (wordToks.length > 0) {
        try {
          const ph = wordToks.map(() => "?").join(",");
          const stmt = tsConn.prepare(`SELECT term, df_body FROM term WHERE term IN (${ph})`);
          stmt.setReturnArrays(true);
          for (const row of stmt.all(...wordToks) as Array<[string, number]>) {
            dfByTok.set(String(row[0]), Number(row[1]));
          }
        } catch {
          // ignore
        }
      }
    }

    const fastHighDfIndices: Array<[number, string]> = [];
    const otherExpandedIndices: Array<[number, (typeof expandedObjs)[number]]> = [];
    const highDfCutoff = 2048 + seenOrds.size;

    expandedObjs.forEach((et, idx) => {
      if (
        hasTermStatsDb &&
        params.allowedChunkOrds === null &&
        et.kind === "word" &&
        et.tokens.length > 0 &&
        (dfByTok.get(et.tokens[0]!) ?? 0) > highDfCutoff
      ) {
        fastHighDfIndices.push([idx, et.tokens[0]!]);
      } else {
        otherExpandedIndices.push([idx, et]);
      }
    });

    const needsSharedRanking =
      hasTermStatsDb && (params.allowedChunkOrds === null || otherExpandedIndices.length > 0);
    const sharedRankingPromise: Promise<ZvecHit[]> | null = needsSharedRanking
      ? this.queryZvecChannel(handle, {
          profile: "statistical_bm25_v1",
          queryText: rankingText,
          strictnessTier: "MODERATE",
          allowedChunkOrds: null,
          allowedZvecFilter: null,
          topk: sharedBm25Topk,
        })
      : null;

    const sparseExistsForHop = params.useSparse && TsSearchEngine.hasSparseIndex(handle.snapshotDir);
    const reuseSharedForExtBm25 =
      sharedRankingPromise !== null && params.allowedChunkOrds === null && extBm25Topk >= 3;
    const extBm25Promise: Promise<ZvecHit[]> | null = reuseSharedForExtBm25
      ? null
      : this.queryZvecChannel(handle, {
          profile: "statistical_bm25_v1",
          queryText: rankingText,
          strictnessTier: "MODERATE",
          allowedChunkOrds: params.allowedChunkOrds,
          allowedZvecFilter: params.allowedZvecFilter,
          topk: extBm25Topk,
        });
    const extSparsePromise: Promise<ZvecHit[]> | null = sparseExistsForHop
      ? this.queryZvecChannel(handle, {
          profile: "neural_sparse_opensearch_v1",
          queryText: combinedSparseQuery,
          strictnessTier: "MODERATE",
          allowedChunkOrds: params.allowedChunkOrds,
          allowedZvecFilter: params.allowedZvecFilter,
          topk: extBm25Topk,
        })
      : null;

    const discoverForExpandedObj = async (
      et: (typeof expandedObjs)[number],
    ): Promise<ZvecHit[]> => {
      if (tsConn) {
        let termCands = new Set<number>();
        if (et.kind === "word" && et.tokens.length > 0) {
          const tok = et.tokens[0]!;
          if (smallScopeOrds !== null) {
            const phQ = smallScopeOrds.map(() => "?").join(",");
            const stmt = tsConn.prepare(
              `SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0) AND chunk_ord IN (${phQ})`,
            );
            stmt.setReturnArrays(true);
            for (const row of stmt.all(tok, ...smallScopeOrds) as Array<[number]>) {
              termCands.add(Number(row[0]));
            }
          } else {
            const stmt = tsConn.prepare(
              "SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
            );
            stmt.setReturnArrays(true);
            for (const row of stmt.all(tok) as Array<[number]>) {
              termCands.add(Number(row[0]));
            }
          }
        } else {
          const tokTuple = et.tokens;
          const rawCands =
            handle.chunks.length > 20_000
              ? sqlPhraseBodyCandidates(tsConn, tokTuple)
              : bodyCandidatesSmall(tsConn, tokTuple);
          for (const c of rawCands) {
            if (params.allowedChunkOrds === null || params.allowedChunkOrds.has(c)) {
              termCands.add(c);
            }
          }
          const verifiedPhraseCands = new Set<number>();
          for (const candOrd of termCands) {
            if (candOrd >= 0 && candOrd < handle.chunks.length) {
              const stream = sag2Tokens(handle.readChunkText(handle.chunks[candOrd]!));
              if (containsPhrase(stream, tokTuple)) verifiedPhraseCands.add(candOrd);
            }
          }
          const etLower = et.term.toLowerCase();
          const titleCands = titleCandidateDocIds(handle, tokTuple, {
            isRegex: false,
            allowedDocIds: allowedDocIdsForTitle,
          });
          const titleDocsIter =
            titleCands !== null
              ? Array.from(titleCands)
                  .map((d) => handle.docs.get(d))
                  .filter((d): d is NonNullable<typeof d> => d !== undefined)
              : scopedDocsForR1;
          for (const doc of titleDocsIter) {
            if (doc && doc.title.toLowerCase().includes(etLower)) {
              for (const c of doc.chunk_ords) verifiedPhraseCands.add(c);
            }
          }
          termCands = verifiedPhraseCands;
        }

        if (params.allowedChunkOrds !== null) {
          for (const c of termCands) {
            if (!params.allowedChunkOrds.has(c)) termCands.delete(c);
          }
        }
        for (const s of seenOrds) termCands.delete(s);
        if (termCands.size === 0) return [];

        let zh: ZvecHit[];
        if (termCands.size <= 2048) {
          zh = await this.queryZvecChannel(handle, {
            profile: "statistical_bm25_v1",
            queryText: rankingText,
            strictnessTier: "MODERATE",
            allowedChunkOrds: termCands,
            allowedZvecFilter: buildZvecOrdFilter(termCands),
            topk: r1Depth,
          });
        } else if (sharedRankingPromise !== null) {
          zh = (await sharedRankingPromise).slice(0, sharedOverfetch);
        } else {
          zh = await this.queryZvecChannel(handle, {
            profile: "statistical_bm25_v1",
            queryText: rankingText,
            strictnessTier: "MODERATE",
            allowedChunkOrds: termCands,
            allowedZvecFilter: null,
            topk: Math.min(MAX_TOPK, Math.max(r1Depth * 4, 400)),
          });
        }
        return zh.filter((h) => termCands.has(h.pk)).slice(0, r1Depth);
      }

      const zh = await this.queryZvecChannel(handle, {
        profile: "statistical_bm25_v1",
        queryText: et.tokens.join(" ") || et.term,
        strictnessTier: "MODERATE",
        allowedChunkOrds: params.allowedChunkOrds,
        allowedZvecFilter: params.allowedZvecFilter,
        topk: Math.min(MAX_TOPK, r1Depth + seenOrds.size),
      });
      return zh.filter((h) => !seenOrds.has(h.pk)).slice(0, r1Depth);
    };

    const otherPromises = otherExpandedIndices.map(async ([idx, et]) => ({
      idx,
      hits: await discoverForExpandedObj(et),
    }));

    const resultsByIdx: ZvecHit[][] = Array.from({ length: expandedObjs.length }, () => []);

    if (fastHighDfIndices.length > 0 && sharedRankingPromise !== null) {
      const sharedHits = (await sharedRankingPromise).slice(0, sharedOverfetch);
      const candHits = sharedHits.filter((h) => !seenOrds.has(h.pk));
      const uniqueFastToks = Array.from(new Set(fastHighDfIndices.map(([, tok]) => tok)));
      const hitsByTok = new Map<string, ZvecHit[]>();
      for (const tok of uniqueFastToks) hitsByTok.set(tok, []);

      if (tsConn && candHits.length > 0) {
        let offset = 0;
        const batchSizes = [128, 256, 512];
        let bIdx = 0;
        const totalCand = candHits.length;
        while (offset < totalCand) {
          const remToks = uniqueFastToks.filter((t) => hitsByTok.get(t)!.length < r1Depth);
          if (remToks.length === 0) break;
          const step = bIdx < batchSizes.length ? batchSizes[bIdx]! : 512;
          bIdx++;
          const batch = candHits.slice(offset, offset + step);
          offset += step;
          const phO = batch.map(() => "?").join(",");
          const phT = remToks.map(() => "?").join(",");
          const matchedByOrd = new Map<number, Set<string>>();
          const stmt = tsConn.prepare(
            `SELECT chunk_ord, term FROM tf WHERE chunk_ord IN (${phO}) AND term IN (${phT}) AND (tf_title > 0 OR tf_body > 0)`,
          );
          stmt.setReturnArrays(true);
          for (const row of stmt.all(
            ...batch.map((h) => h.pk),
            ...remToks,
          ) as Array<[number, string]>) {
            const c = Number(row[0]);
            let set = matchedByOrd.get(c);
            if (!set) {
              set = new Set();
              matchedByOrd.set(c, set);
            }
            set.add(String(row[1]));
          }
          for (const h of batch) {
            const mTerms = matchedByOrd.get(h.pk);
            if (!mTerms) continue;
            for (const tok of remToks) {
              const bucket = hitsByTok.get(tok)!;
              if (mTerms.has(tok) && bucket.length < r1Depth) {
                bucket.push(h);
              }
            }
          }
        }
      }
      for (const [idx, tok] of fastHighDfIndices) {
        resultsByIdx[idx] = [...hitsByTok.get(tok)!];
      }
    }

    const [otherResolved, extBm25Raw, extSparseRaw] = await Promise.all([
      Promise.all(otherPromises),
      reuseSharedForExtBm25 && sharedRankingPromise
        ? sharedRankingPromise.then((hits) => hits.slice(0, extBm25Topk))
        : extBm25Promise!,
      extSparsePromise ?? Promise.resolve(null),
    ]);

    for (const { idx, hits } of otherResolved) {
      resultsByIdx[idx] = hits;
    }

    const perTermLists: ZvecHit[][] = [...resultsByIdx];
    perTermLists.push(extBm25Raw.filter((h) => !seenOrds.has(h.pk)).slice(0, r1Depth));
    if (extSparseRaw !== null) {
      perTermLists.push(extSparseRaw.filter((h) => !seenOrds.has(h.pk)).slice(0, r1Depth));
    }

    const takenHop = new Set<number>(seenOrds);
    const hopInterleaved: ZvecHit[] = [];
    for (let rankIdx = 0; rankIdx < r1Depth; rankIdx++) {
      for (const rows of perTermLists) {
        if (rankIdx >= rows.length) continue;
        const zh = rows[rankIdx]!;
        if (takenHop.has(zh.pk) || zh.pk < 0 || zh.pk >= handle.chunks.length) continue;
        if (handle.isWikiCardOrd(zh.pk)) continue;
        takenHop.add(zh.pk);
        hopInterleaved.push(zh);
        if (hopInterleaved.length >= r1Depth) break;
      }
      if (hopInterleaved.length >= r1Depth) break;
    }

    const hopScores = new Map<number, number>();
    const hopBestHits = new Map<number, number>();
    hopInterleaved.forEach((zh, i) => {
      const hopRank = i + 1;
      const cord = zh.pk;
      hopScores.set(cord, (hopScores.get(cord) ?? 0.0) + 1.0 / (JEV_FUSION_OFFSET + hopRank));
      const prevBest = hopBestHits.get(cord) ?? 0.0;
      if (zh.score > prevBest) hopBestHits.set(cord, zh.score);
    });

    const hopSortedOrds = Array.from(hopScores.entries())
      .sort((a, b) => {
        if (b[1] !== a[1]) return b[1] - a[1];
        const ba = hopBestHits.get(a[0]) ?? 0.0;
        const bb = hopBestHits.get(b[0]) ?? 0.0;
        if (bb !== ba) return bb - ba;
        return a[0] - b[0];
      })
      .map(([cord]) => cord);

    for (const cord of hopSortedOrds) {
      let agg = aggByOrd.get(cord);
      if (!agg) {
        agg = new CandAgg(cord);
        aggByOrd.set(cord, agg);
      }
      agg.recordScore(hopBestHits.get(cord) ?? 0.0, "sag2_r1");
      if (!agg.qiIds.includes("sag2_r1")) agg.qiIds.push("sag2_r1");
      for (const t of expandedTerms.slice(0, 3)) {
        if (!agg.anchors.includes(t)) agg.anchors.push(t);
      }
    }

    return { expandedTerms, hopSortedOrds, hopBestHits };
  }

  private buildChunkTokenSet(handle: SnapshotHandle, cord: number): Set<string> {
    const meta = handle.chunks[cord]!;
    const txt = `${meta.title} ${handle.readChunkText(meta).slice(0, 800)}`;
    return new Set(sag2Tokens(txt));
  }

  private selectDocDiverseOrds(
    handle: SnapshotHandle,
    poolOrds: readonly number[],
    limit: number,
  ): number[] {
    if (limit <= 0 || poolOrds.length === 0) return [];
    const chosen: number[] = [];
    const chosenSet = new Set<number>();
    const seenDocs = new Set<string>();
    for (const cord of poolOrds) {
      if (chosen.length >= limit) break;
      const did = handle.chunks[cord]!.doc_id;
      if (!seenDocs.has(did)) {
        seenDocs.add(did);
        chosen.push(cord);
        chosenSet.add(cord);
      }
    }
    if (chosen.length < limit) {
      for (const cord of poolOrds) {
        if (chosen.length >= limit) break;
        if (!chosenSet.has(cord)) {
          chosen.push(cord);
          chosenSet.add(cord);
        }
      }
    }
    return chosen;
  }

  private rankDpp(
    handle: SnapshotHandle,
    poolOrds: readonly number[],
    params: {
      protectedHead: readonly number[];
      relScores: Map<number, number>;
      aggByOrd: Map<number, CandAgg>;
      topK: number;
    },
  ): number[] {
    const effHead =
      params.protectedHead.length > 0
        ? this.selectDocDiverseOrds(
            handle,
            params.protectedHead,
            Math.min(params.topK, params.protectedHead.length),
          )
        : [];
    const protectedSet = new Set(effHead);
    const remK = Math.max(0, params.topK - effHead.length);
    const docCounts = new Map<string, number>();
    const selectedTokens: Set<string>[] = [];

    for (const cord of effHead) {
      const did = handle.chunks[cord]!.doc_id;
      docCounts.set(did, (docCounts.get(did) ?? 0) + 1);
      selectedTokens.push(this.buildChunkTokenSet(handle, cord));
    }

    const candidates = poolOrds
      .filter((c) => !protectedSet.has(c))
      .sort((a, b) => {
        const ra = params.relScores.get(a) ?? 0.0;
        const rb = params.relScores.get(b) ?? 0.0;
        if (rb !== ra) return rb - ra;
        const rrfA = params.aggByOrd.get(a)!.rrfScore;
        const rrfB = params.aggByOrd.get(b)!.rrfScore;
        if (rrfB !== rrfA) return rrfB - rrfA;
        return a - b;
      })
      .slice(0, Math.max(60, params.topK * 5));

    const tokCache = new Map<number, Set<string>>();
    const tokLen = new Map<number, number>();
    for (const c of candidates) {
      const ts = this.buildChunkTokenSet(handle, c);
      tokCache.set(c, ts);
      tokLen.set(c, ts.size);
    }

    let headDiverseSlots = 0;
    if (params.protectedHead.length === 0) {
      const strongDocs = new Set<string>();
      for (const c of candidates) {
        if ((params.relScores.get(c) ?? 0.0) >= 0.25) {
          strongDocs.add(handle.chunks[c]!.doc_id);
        }
      }
      headDiverseSlots = Math.min(4, params.topK, strongDocs.size);
    }

    const maxJaccByCord = new Map<number, number>();
    for (const cord of candidates) {
      const cToks = tokCache.get(cord)!;
      const cLen = tokLen.get(cord)!;
      let maxJacc = 0.0;
      if (cToks.size > 0) {
        for (const sToks of selectedTokens) {
          if (sToks.size === 0) continue;
          let inter = 0;
          for (const t of cToks) {
            if (sToks.has(t)) inter++;
          }
          if (inter > 0) {
            const jacc = inter / (cLen + sToks.size - inter);
            if (jacc > maxJacc) maxJacc = jacc;
          }
        }
      }
      maxJaccByCord.set(cord, maxJacc);
    }

    const chosen: number[] = [];
    const remaining = [...candidates];
    for (let step = 0; step < remK; step++) {
      if (remaining.length === 0) break;
      let bestC: number | null = null;
      let bestUtil = -Infinity;
      let bestRrf = -Infinity;
      let bestNegCord = -Infinity;

      for (const cord of remaining) {
        const did = handle.chunks[cord]!.doc_id;
        const cnt = docCounts.get(did) ?? 0;
        let docPenalty: number;
        if (cnt === 0) {
          docPenalty = 1.0;
        } else if (params.protectedHead.length === 0 && chosen.length < headDiverseSlots) {
          docPenalty = 0.42 ** cnt;
        } else if (params.protectedHead.length === 0 && cnt === 1) {
          docPenalty = 0.75;
        } else {
          docPenalty = 0.2 ** cnt;
        }
        const maxJacc = maxJaccByCord.get(cord)!;
        const util = (params.relScores.get(cord) ?? 0.0) * docPenalty * (1.0 - 0.15 * maxJacc);
        const rrf = params.aggByOrd.get(cord)!.rrfScore;
        const negCord = -cord;

        if (
          bestC === null ||
          util > bestUtil ||
          (util === bestUtil && (rrf > bestRrf || (rrf === bestRrf && negCord > bestNegCord)))
        ) {
          bestC = cord;
          bestUtil = util;
          bestRrf = rrf;
          bestNegCord = negCord;
        }
      }

      if (bestC === null) break;
      chosen.push(bestC);
      const rmIdx = remaining.indexOf(bestC);
      if (rmIdx >= 0) remaining.splice(rmIdx, 1);

      const bestDid = handle.chunks[bestC]!.doc_id;
      docCounts.set(bestDid, (docCounts.get(bestDid) ?? 0) + 1);
      const bestToks = tokCache.get(bestC)!;
      if (bestToks.size > 0) {
        const bestLen = tokLen.get(bestC)!;
        for (const cord of remaining) {
          const cToks = tokCache.get(cord)!;
          if (cToks.size === 0) continue;
          let inter = 0;
          for (const t of cToks) {
            if (bestToks.has(t)) inter++;
          }
          if (inter > 0) {
            const jacc = inter / (tokLen.get(cord)! + bestLen - inter);
            if (jacc > maxJaccByCord.get(cord)!) {
              maxJaccByCord.set(cord, jacc);
            }
          }
        }
      }
    }

    return [...effHead, ...chosen].slice(0, params.topK);
  }

  private poolPrimaryOrdsFromWikiCands(
    handle: SnapshotHandle,
    params: {
      wikiCands: readonly number[];
      existingOrds: readonly number[];
      aggByOrd: Map<number, CandAgg>;
      maxLexForWiki: number;
      origQuery: string;
      qiJoined: string;
      allowedChunkOrds: Set<number> | null;
      maxPooled?: number;
    },
  ): number[] {
    const maxPooled = params.maxPooled ?? 12;
    if (params.wikiCands.length === 0 || params.maxLexForWiki <= 0.0) return [];
    const qFull = `${params.origQuery} ${params.qiJoined}`.trim();
    const qLow = qFull.toLowerCase();
    const qToks = new Set(sag2Tokens(qFull));

    const mentionedHerbProds = new Set<string>();
    for (const did of handle.docs.keys()) {
      if (did.startsWith("herb_map/")) {
        const prod = did.slice("herb_map/".length);
        if (qLow.includes(prod.toLowerCase())) mentionedHerbProds.add(prod);
      }
    }
    const prodLows = new Set(Array.from(mentionedHerbProds).map((p) => p.toLowerCase()));
    const qInfoToks = new Set(
      Array.from(qToks).filter(
        (t) => t.length >= 3 && !KWIC_STOPWORDS.has(t) && !prodLows.has(t),
      ),
    );
    const existingHead = new Set(params.existingOrds.slice(0, 10));
    const pooledOrds: number[] = [];
    const seenPooled = new Set<number>();

    const docQueryRelevanceKey = (did: string): [number, number, number] | null => {
      const dmeta = handle.docs.get(did);
      if (!dmeta || dmeta.chunk_ords.length === 0) return null;
      const docToks = new Set(sag2Tokens(dmeta.title));
      for (const c of dmeta.chunk_ords.slice(0, 3)) {
        for (const t of handle.getChunkTokens(c)) docToks.add(t);
      }
      let ov = 0;
      for (const t of qInfoToks) {
        if (docToks.has(t)) ov++;
      }
      let inR0 = 0.0;
      for (const c of dmeta.chunk_ords) {
        const a = params.aggByOrd.get(c);
        if (a && a.rrfScore > inR0) inR0 = a.rrfScore;
      }
      const dnm = dmeta.native_metadata;
      const tmsgIdx = Number.parseInt(String(dnm.thread_msg_index ?? 0), 10) || 0;
      const c0 = handle.chunks[dmeta.chunk_ords[0]!]!;
      const isSubstantiveReply =
        dnm.source_type === "slack" && tmsgIdx > 0 && c0.end_byte - c0.start_byte >= 180 ? 1 : 0;
      return [-ov, -isSubstantiveReply, -inR0];
    };

    const rankLinkedDocs = (linkedIds: string[], limitDocs: number): string[] => {
      if (linkedIds.length <= 2 || qInfoToks.size === 0) return linkedIds.slice(0, limitDocs);
      const scored: Array<[number, number, number, number, string]> = [];
      linkedIds.slice(0, 24).forEach((lid, idx) => {
        const rk = docQueryRelevanceKey(lid);
        if (rk !== null) scored.push([rk[0], rk[1], rk[2], idx, lid]);
      });
      if (scored.length === 0) return linkedIds.slice(0, limitDocs);
      scored.sort((a, b) => {
        for (let i = 0; i < 4; i++) {
          if (a[i]! !== b[i]!) return (a[i] as number) - (b[i] as number);
        }
        return a[4] < b[4] ? -1 : a[4] > b[4] ? 1 : 0;
      });
      return scored.slice(0, limitDocs).map((x) => x[4]);
    };

    const rankCitedSpans = (rawText: string, limitSpans: number): Array<[string, number, number]> => {
      const dedup: Array<[string, number, number]> = [];
      const seenSpans = new Set<string>();
      for (const m of rawText.matchAll(WIKI_SOURCE_PTR_RE)) {
        const srcDid = m[1]!.trim();
        if (!srcDid) continue;
        if (
          mentionedHerbProds.size > 0 &&
          !Array.from(mentionedHerbProds).some((p) => srcDid.startsWith(`${p}/`))
        ) {
          continue;
        }
        const sb = Number.parseInt(m[2]!, 10);
        const eb = Number.parseInt(m[3]!, 10);
        const spanKey = `${srcDid}\0${sb}\0${eb}`;
        if (seenSpans.has(spanKey)) continue;
        seenSpans.add(spanKey);
        dedup.push([srcDid, sb, eb]);
      }
      if (dedup.length <= 1 || qInfoToks.size === 0) return dedup.slice(0, limitSpans);
      const scoredSpans: Array<[number, number, number, number, [string, number, number]]> = [];
      dedup.forEach(([srcDid, sb, eb], idx) => {
        const dmeta = handle.docs.get(srcDid);
        if (!dmeta || dmeta.chunk_ords.length === 0) return;
        let chunkOv = 0;
        for (const c of dmeta.chunk_ords) {
          const ch = handle.chunks[c]!;
          if (ch.start_byte < eb && ch.end_byte > sb) {
            const cToks = new Set(handle.getChunkTokens(c));
            let ov = 0;
            for (const t of qInfoToks) {
              if (cToks.has(t)) ov++;
            }
            if (ov > chunkOv) chunkOv = ov;
          }
        }
        const bk = docQueryRelevanceKey(srcDid);
        if (!bk) return;
        const combinedOv = -(chunkOv * 2 + -bk[0]);
        scoredSpans.push([combinedOv, bk[1], bk[2], idx, [srcDid, sb, eb]]);
      });
      if (scoredSpans.length === 0) return dedup.slice(0, limitSpans);
      scoredSpans.sort((a, b) => {
        for (let i = 0; i < 4; i++) {
          if (a[i]! !== b[i]!) return (a[i] as number) - (b[i] as number);
        }
        return 0;
      });
      return scoredSpans.slice(0, limitSpans).map((x) => x[4]);
    };

    const pickChunksForDoc = (did: string, startB = 0, endB = 0): number[] => {
      const dmeta = handle.docs.get(did);
      if (!dmeta || dmeta.chunk_ords.length === 0) return [];
      const permitted = dmeta.chunk_ords.filter(
        (c) =>
          !handle.isWikiCardOrd(c) &&
          (params.allowedChunkOrds === null || params.allowedChunkOrds.has(c)),
      );
      if (permitted.length === 0) return [];
      if (endB > startB) {
        const overlaps: Array<[number, number]> = [];
        for (const c of permitted) {
          const ch = handle.chunks[c]!;
          if (ch.start_byte < endB && ch.end_byte > startB) {
            overlaps.push([Math.min(ch.end_byte, endB) - Math.max(ch.start_byte, startB), c]);
          }
        }
        if (overlaps.length > 0) {
          overlaps.sort((a, b) => (b[0] !== a[0] ? b[0] - a[0] : a[1] - b[1]));
          return overlaps.slice(0, 2).map((x) => x[1]);
        }
      }
      const inAgg = permitted.filter((c) => params.aggByOrd.has(c));
      if (inAgg.length > 0) {
        inAgg.sort((a, b) => {
          const aa = params.aggByOrd.get(a)!;
          const ab = params.aggByOrd.get(b)!;
          if (ab.rrfScore !== aa.rrfScore) return ab.rrfScore - aa.rrfScore;
          if (ab.bestScore !== aa.bestScore) return ab.bestScore - aa.bestScore;
          return a - b;
        });
        return [inAgg[0]!];
      }
      if (qToks.size > 0 && permitted.length > 1) {
        let bestC = permitted[0]!;
        let bestOv = -1;
        for (const c of permitted.slice(0, 24)) {
          const unionToks = new Set([
            ...sag2Tokens(handle.chunks[c]!.heading_path),
            ...handle.getChunkTokens(c),
          ]);
          let ov = 0;
          for (const t of qToks) {
            if (unionToks.has(t)) ov++;
          }
          if (ov > bestOv) {
            bestOv = ov;
            bestC = c;
          }
        }
        return [bestC];
      }
      return [permitted[0]!];
    };

    const allowedWikiTypes = new Set([
      "episodic_section",
      "entity_evolution",
      "homonym_disambiguation",
      "issue_directory",
    ]);
    let inspected = 0;
    for (const wcord of params.wikiCands) {
      if (inspected >= 8 || pooledOrds.length >= maxPooled) break;
      const wagg = params.aggByOrd.get(wcord)!;
      const wLex = wagg.bestScore;
      if (wLex < 2.0 || wLex / params.maxLexForWiki < 0.32) continue;
      const wdid = handle.chunks[wcord]!.doc_id;
      const wdoc = handle.docs.get(wdid);
      const wnm = wdoc ? wdoc.native_metadata : {};
      const wtype = String(wnm.wiki_card_type ?? "");
      if (!allowedWikiTypes.has(wtype)) continue;
      inspected++;

      const targetCords: number[] = [];
      if (wtype === "episodic_section") {
        const tgtDid = String(wnm.target_doc_id ?? "");
        const tStart = Number.parseInt(String(wnm.target_start_byte ?? 0), 10) || 0;
        const tEnd = Number.parseInt(String(wnm.target_end_byte ?? 0), 10) || 0;
        const linked = parseLinkedDocIds(wnm);
        let allMembers = Array.from(new Set([...(tgtDid ? [tgtDid] : []), ...linked]));
        if (mentionedHerbProds.size > 0 && allMembers.length > 0) {
          allMembers = allMembers.filter((lid) =>
            Array.from(mentionedHerbProds).some((p) => lid.startsWith(`${p}/`)),
          );
        }
        if (allMembers.length > 1) {
          for (const lid of rankLinkedDocs(allMembers, 4)) {
            targetCords.push(...pickChunksForDoc(lid));
          }
        } else if (allMembers.length > 0 && tgtDid && allMembers[0] === tgtDid) {
          targetCords.push(...pickChunksForDoc(tgtDid, tStart, tEnd));
        } else if (allMembers.length > 0) {
          targetCords.push(...pickChunksForDoc(allMembers[0]!));
        }
      } else {
        let linked = parseLinkedDocIds(wnm);
        if (mentionedHerbProds.size > 0 && linked.length > 0) {
          linked = linked.filter((lid) =>
            Array.from(mentionedHerbProds).some((p) => lid.startsWith(`${p}/`)),
          );
        }
        const wRawTxt =
          wdoc && wdoc.chunk_ords.length > 0
            ? wdoc.chunk_ords.map((c) => handle.readChunkText(handle.chunks[c]!)).join("\n")
            : handle.readChunkText(handle.chunks[wcord]!);
        for (const [srcDid, sb, eb] of rankCitedSpans(wRawTxt, 6)) {
          targetCords.push(...pickChunksForDoc(srcDid, sb, eb));
        }
        for (const lid of rankLinkedDocs(linked, 5)) {
          targetCords.push(...pickChunksForDoc(lid));
        }
      }

      for (const pcord of targetCords) {
        if (
          existingHead.has(pcord) ||
          seenPooled.has(pcord) ||
          handle.isWikiCardOrd(pcord) ||
          (params.allowedChunkOrds !== null && !params.allowedChunkOrds.has(pcord))
        ) {
          continue;
        }
        seenPooled.add(pcord);
        const existing = params.aggByOrd.get(pcord);
        if (!existing) {
          const pagg = new CandAgg(pcord);
          pagg.bestScore = roundNum(0.65 * wLex, 4);
          pagg.bestTier = wagg.bestTier;
          pagg.matchedConditionId = wagg.matchedConditionId;
          pagg.qiIds = [...wagg.qiIds];
          pagg.anchors = [...wagg.anchors];
          pagg.layer2Hits = Math.max(1, wagg.layer2Hits);
          pagg.rrfScore = 0.55 * wagg.rrfScore;
          params.aggByOrd.set(pcord, pagg);
        } else {
          existing.layer2Hits = Math.max(1, existing.layer2Hits);
          existing.rrfScore = Math.max(existing.rrfScore, 0.55 * wagg.rrfScore);
        }
        pooledOrds.push(pcord);
        if (pooledOrds.length >= maxPooled) break;
      }
    }
    return pooledOrds;
  }

  private protectTopExactLexicalBridges(
    handle: SnapshotHandle,
    params: {
      finalOrds: number[];
      r0SourcePool: number[];
      admittedPool: number[];
      allJevScores: Map<number, number>;
      relScores: Map<number, number>;
      aggByOrd: Map<number, CandAgg>;
      maxPoolLex: number;
      topK: number;
      isMockJev: boolean;
      applyScoreThreshold: boolean;
    },
  ): number[] {
    if (params.maxPoolLex <= 0.0 || params.finalOrds.length === 0) return params.finalOrds;
    const strongJevCnt = params.finalOrds
      .slice(0, 4)
      .filter((c) => (params.allJevScores.get(c) ?? 0.0) >= 0.35).length;

    let minNorm: number;
    let maxRescue: number;
    let topGuardN: number;
    let basePos: number;
    if (params.isMockJev) {
      if (strongJevCnt >= 3) return params.finalOrds;
      minNorm = 0.85;
      maxRescue = 1;
      topGuardN = 5;
      basePos = 3;
    } else {
      if (strongJevCnt >= 3 && params.applyScoreThreshold) return params.finalOrds;
      minNorm = 0.8;
      maxRescue = 2;
      topGuardN = 6;
      basePos = strongJevCnt < 3 ? 3 : 4;
    }

    const admittedSet = new Set(params.admittedPool);
    let topSet = new Set(params.finalOrds.slice(0, topGuardN));
    let topDocs = new Set(
      params.finalOrds.slice(0, topGuardN).map((c) => handle.chunks[c]!.doc_id),
    );
    const bridgeCands = params.r0SourcePool
      .slice(0, 6)
      .filter(
        (c) =>
          admittedSet.has(c) &&
          !handle.isWikiCardOrd(c) &&
          params.aggByOrd.get(c)!.bestScore / params.maxPoolLex >= minNorm,
      )
      .sort((a, b) => {
        const ba = params.aggByOrd.get(a)!.bestScore;
        const bb = params.aggByOrd.get(b)!.bestScore;
        if (bb !== ba) return bb - ba;
        const ra = params.relScores.get(a) ?? 0.0;
        const rb = params.relScores.get(b) ?? 0.0;
        if (rb !== ra) return rb - ra;
        return a - b;
      });

    let out = [...params.finalOrds];
    let rescued = 0;
    for (const bc of bridgeCands) {
      if (rescued >= maxRescue) break;
      const bdoc = handle.chunks[bc]!.doc_id;
      if (!topSet.has(bc) && !topDocs.has(bdoc)) {
        const withoutBc = out.filter((c) => c !== bc);
        const insPos = Math.min(basePos + rescued, withoutBc.length);
        out = [...withoutBc.slice(0, insPos), bc, ...withoutBc.slice(insPos)].slice(
          0,
          params.topK,
        );
        topSet = new Set(out.slice(0, topGuardN));
        topDocs = new Set(out.slice(0, topGuardN).map((c) => handle.chunks[c]!.doc_id));
        rescued++;
      }
    }
    return out;
  }

  private selectLargeScaleJevPool(
    handle: SnapshotHandle,
    primaryPool: readonly number[],
    protectedOrds: readonly number[],
    params: {
      bm25Ords: readonly number[];
      sparseOrds: readonly number[];
      l2Ords: readonly number[];
      limit: number;
    },
  ): { selected: number[]; filteredCount: number } {
    if (params.limit <= 0 || primaryPool.length === 0) return { selected: [], filteredCount: 0 };
    const poolSet = new Set(primaryPool);
    const nChunks = handle.chunks.length;
    const selected: number[] = [];
    const selectedSet = new Set<number>();
    const seenDocs = new Set<string>();

    const addOrd = (cord: number): boolean => {
      if (
        selected.length >= params.limit ||
        selectedSet.has(cord) ||
        !poolSet.has(cord) ||
        cord < 0 ||
        cord >= nChunks
      ) {
        return false;
      }
      selectedSet.add(cord);
      selected.push(cord);
      seenDocs.add(handle.chunks[cord]!.doc_id);
      return true;
    };

    const addUniqueDocs = (cands: readonly number[], maxAdd: number): void => {
      let added = 0;
      for (const cord of cands) {
        if (selected.length >= params.limit || added >= maxAdd) break;
        if (selectedSet.has(cord) || !poolSet.has(cord) || cord < 0 || cord >= nChunks) continue;
        const did = handle.chunks[cord]!.doc_id;
        if (seenDocs.has(did)) continue;
        if (addOrd(cord)) added++;
      }
    };

    for (const cord of protectedOrds) {
      if (selected.length >= params.limit) break;
      addOrd(cord);
    }
    addUniqueDocs(params.sparseOrds, 16);
    addUniqueDocs(params.bm25Ords, 16);
    addUniqueDocs(params.l2Ords, 8);
    addUniqueDocs(primaryPool, params.limit - selected.length);

    for (const cord of primaryPool) {
      if (selected.length >= params.limit) break;
      addOrd(cord);
    }

    const poolPrefix = primaryPool.slice(0, params.limit);
    const filteredCount = poolPrefix.filter((c) => !selectedSet.has(c)).length;
    return { selected: selected.slice(0, params.limit), filteredCount: Math.max(0, filteredCount) };
  }

  private async scoreChunkOrdsWithJev(
    handle: SnapshotHandle,
    params: {
      query: string;
      chunkOrds: readonly number[];
      evidenceOrds: readonly number[];
      mockScores?: Record<string, number>;
      rules: JevRulesConfig;
      jevStats: { cacheHits: number; scoredCount: number };
      signal?: AbortSignal;
    },
  ): Promise<Map<number, number>> {
    const out = new Map<number, number>();
    if (params.chunkOrds.length === 0 || !params.query) return out;

    const useCache = params.mockScores === undefined;
    const uncachedOrds: number[] = [];
    const rulesSig = `${params.rules.version}|${params.rules.criterion}`;
    const evKey = params.evidenceOrds.join(",");

    if (useCache) {
      for (const cord of params.chunkOrds) {
        const ckey = `${handle.corpusVersion}\0${params.query}\0${evKey}\0${rulesSig}\0${cord}`;
        const cached = lruGet(this.jevScoreCache, ckey);
        if (cached !== undefined) {
          out.set(cord, cached);
          params.jevStats.cacheHits += 1;
        } else {
          uncachedOrds.push(cord);
        }
      }
    } else {
      uncachedOrds.push(...params.chunkOrds);
    }

    if (uncachedOrds.length === 0) return out;

    const jevHeading = (meta: (typeof handle.chunks)[number]): string => {
      const ctxLine = handle.resolveChunkJevContext(meta);
      return ctxLine ? `${meta.heading_path} | Context: ${ctxLine}` : meta.heading_path;
    };

    const secInputs: JevSectionInput[] = [];
    const cidToOrd = new Map<string, number>();
    for (const cord of uncachedOrds) {
      const meta = handle.chunks[cord]!;
      cidToOrd.set(meta.chunk_id, cord);
      secInputs.push({
        id: meta.chunk_id,
        chunk_id: meta.chunk_id,
        doc_id: meta.doc_id,
        title: meta.title,
        heading_path: jevHeading(meta),
        text: handle.readChunkText(meta),
      });
    }

    const evInputs: JevSectionInput[] = params.evidenceOrds.map((cord) => {
      const meta = handle.chunks[cord]!;
      return {
        id: meta.chunk_id,
        chunk_id: meta.chunk_id,
        doc_id: meta.doc_id,
        title: meta.title,
        heading_path: jevHeading(meta),
        text: handle.readChunkText(meta),
      };
    });

    const jevOut = await this.jevScoreSections(
      {
        query: params.query,
        sections: secInputs,
        evidence: evInputs,
        mock_scores: params.mockScores,
        rules: params.rules,
      },
      params.signal,
    );

    for (const entry of jevOut.results) {
      if (entry.status === "judged") {
        const cord = cidToOrd.get(entry.id);
        if (cord !== undefined) {
          const scoreVal = entry.jev_score;
          out.set(cord, scoreVal);
          params.jevStats.scoredCount += 1;
          if (useCache) {
            const ckey = `${handle.corpusVersion}\0${params.query}\0${evKey}\0${rulesSig}\0${cord}`;
            lruSet(this.jevScoreCache, ckey, scoreVal, JEV_SESSION_CACHE_MAX);
          }
        }
      }
    }
    return out;
  }

  private async runSag2Round1AndFuse(
    handle: SnapshotHandle,
    params: {
      origQuery: string;
      profilesToRun: readonly string[];
      allowedChunkOrds: Set<number> | null;
      allowedZvecFilter: string | null;
      r0RankedPool: number[];
      aggByOrd: Map<number, CandAgg>;
      topK: number;
      cleanSag2Expansion?: boolean;
    },
  ): Promise<{
    expandedTerms: string[];
    protectedOrds: number[];
    r1NewOrds: number[];
    finalOrds: number[];
  }> {
    const protectedOrds = this.selectDocDiverseOrds(handle, params.r0RankedPool, JEV_PROTECTED);
    const seedOrds = this.selectDocDiverseOrds(handle, params.r0RankedPool, JEV_SEED_K);
    if (seedOrds.length === 0 || !params.origQuery) {
      const fallback = this.selectDocDiverseOrds(handle, params.r0RankedPool, params.topK);
      return { expandedTerms: [], protectedOrds, r1NewOrds: [], finalOrds: fallback };
    }

    const useSparse = params.profilesToRun.includes("neural_sparse_opensearch_v1");
    const { expandedTerms, hopSortedOrds } = await this.expandAndRetrieveHop(handle, {
      origQuery: params.origQuery,
      seedOrds,
      seedScores: new Map(),
      seenOrds: new Set(params.r0RankedPool),
      useSparse,
      allowedChunkOrds: params.allowedChunkOrds,
      allowedZvecFilter: params.allowedZvecFilter,
      aggByOrd: params.aggByOrd,
      r1Depth: Math.max(params.topK * 2, JEV_POOL),
      cleanSag2Expansion: params.cleanSag2Expansion,
    });

    if (expandedTerms.length === 0 || hopSortedOrds.length === 0) {
      const fallback = this.selectDocDiverseOrds(handle, params.r0RankedPool, params.topK);
      return { expandedTerms, protectedOrds, r1NewOrds: [], finalOrds: fallback };
    }

    const r0RankByOrd = new Map<number, number>();
    params.r0RankedPool.forEach((c, idx) => r0RankByOrd.set(c, idx + 1));
    const r1RankByOrd = new Map<number, number>();
    hopSortedOrds.forEach((c, idx) => r1RankByOrd.set(c, idx + 1));

    const poolOrds = Array.from(new Set([...params.r0RankedPool, ...hopSortedOrds]));
    const fusedScores = new Map<number, number>();
    for (const cord of poolOrds) {
      const r0R = r0RankByOrd.get(cord);
      const r1R = r1RankByOrd.get(cord);
      const r0Part = r0R !== undefined ? 1.0 / (JEV_FUSION_OFFSET + r0R) : 0.0;
      const r1Part = r1R !== undefined ? 0.88 / (JEV_FUSION_OFFSET + r1R) : 0.0;
      fusedScores.set(cord, r0Part + r1Part);
    }

    const protectedHead = protectedOrds.slice(0, Math.min(JEV_PROTECTED, params.topK));
    const fusedFinalOrds = this.rankDpp(handle, poolOrds, {
      protectedHead,
      relScores: fusedScores,
      aggByOrd: params.aggByOrd,
      topK: params.topK,
    });
    return {
      expandedTerms,
      protectedOrds,
      r1NewOrds: hopSortedOrds,
      finalOrds: fusedFinalOrds,
    };
  }

  // ------------------------------------------------------------------
  // 3. multi_condition_search
  // ------------------------------------------------------------------

  async multiConditionSearch(
    params: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<Record<string, unknown>> {
    if (signal?.aborted) {
      throw new Error("multi_condition_search aborted via AbortSignal");
    }
    const started = performance.now();
    const handle = this.resolveSnapshot(params);
    const subQueries = Array.isArray(params.sub_queries)
      ? (params.sub_queries as Array<Record<string, unknown>>)
      : [];
    if (subQueries.length === 0) {
      throw new Error("multi_condition_search requires at least one entry in 'sub_queries'");
    }

    const profile = String(params.profile ?? "statistical_bm25_v1");
    if (
      profile !== "statistical_bm25_v1" &&
      profile !== "neural_sparse_opensearch_v1" &&
      profile !== "hybrid" &&
      profile !== "adaptive_hybrid"
    ) {
      throw new Error(`Unsupported lexical profile: ${JSON.stringify(profile)}`);
    }

    const topK = Math.max(1, Math.min(Math.trunc(Number(params.top_k ?? 12)), 200));
    const mergePolicy = String(params.multi_qi_merge_policy ?? "RRF_WITH_PER_QI_QUOTA");
    const enableSag2 = Boolean(params.enable_entity_expansion || params.enable_sag2);
    const cleanSag2Expansion = Boolean(params.clean_sag2_expansion);
    const perQiQuota = Math.trunc(Number(params.per_qi_quota ?? 2));
    const rankingBoostTerms = Array.isArray(params.ranking_boost_terms)
      ? params.ranking_boost_terms.map((t) => String(t ?? "").trim()).filter(Boolean)
      : [];

    // Layer 1: Metadata pre-filter
    const hardFilter = params.hard_scope_filter as Record<string, unknown> | undefined;
    let allowedDocIds: Set<string> | null = null;
    let allowedChunkOrds: Set<number> | null = null;
    let allowedZvecFilter: string | null = null;

    if (
      hardFilter &&
      typeof hardFilter === "object" &&
      (hardFilter.doc_ids !== undefined ||
        hardFilter.time_range !== undefined ||
        hardFilter.must_match_metadata !== undefined)
    ) {
      const explicitDocs = hardFilter.doc_ids;
      const explicitSet = Array.isArray(explicitDocs)
        ? new Set(explicitDocs.map((d) => String(d)))
        : null;
      const timeRange = Array.isArray(hardFilter.time_range) ? hardFilter.time_range : null;
      const mustMatch =
        hardFilter.must_match_metadata && typeof hardFilter.must_match_metadata === "object"
          ? (hardFilter.must_match_metadata as Record<string, unknown>)
          : null;
      const includeMissing = Boolean(hardFilter.include_missing_metadata ?? true);

      allowedDocIds = new Set<string>();
      allowedChunkOrds = new Set<number>();
      for (const [docId, doc] of handle.docs.entries()) {
        if (explicitSet !== null && !explicitSet.has(docId)) {
          let isScopedWiki = false;
          if (doc.native_metadata.doc_kind === "wiki_card") {
            const linkedIds = parseLinkedDocIds(doc.native_metadata);
            if (linkedIds.length > 0 && linkedIds.every((lid) => explicitSet.has(lid))) {
              isScopedWiki = true;
            }
          }
          if (!isScopedWiki) continue;
        }
        if (
          !matchesTriStateFilter(doc, {
            timeRange,
            mustMatchMetadata: mustMatch,
            includeMissingMetadata: includeMissing,
          })
        ) {
          continue;
        }
        allowedDocIds.add(docId);
        for (const c of doc.chunk_ords) allowedChunkOrds.add(c);
      }
      allowedZvecFilter = buildZvecOrdFilter(allowedChunkOrds);
    }

    const sparseAvailable = TsSearchEngine.hasSparseIndex(handle.snapshotDir);
    let profilesToRun: string[];
    if (profile === "hybrid" || profile === "adaptive_hybrid") {
      profilesToRun = sparseAvailable
        ? ["statistical_bm25_v1", "neural_sparse_opensearch_v1"]
        : ["statistical_bm25_v1"];
    } else {
      profilesToRun = [profile];
    }

    const aggByOrd = new Map<number, CandAgg>();
    const perQiRanked: number[][] = [];
    const bm25ChannelOrds: number[] = [];
    const sparseChannelOrds: number[] = [];
    const l2ChannelOrds: number[] = [];
    let layer2TotalHits = 0;
    let localWindowHits = 0;
    const localWindowExplain: string[] = [];
    const disableLocalWindow = Boolean(params.disable_local_window ?? false);
    const adaptiveWeightsTrace: Array<Record<string, unknown>> = [];
    let usedSparseInR0 = false;

    const enableJevRerank = Boolean(params.enable_jev_rerank ?? false);
    const applyScoreThreshold = Boolean(params.apply_score_threshold ?? false);
    const minJevScore = Number(params.min_jev_score ?? 0.15);
    const minLexicalRatio = Number(params.min_lexical_ratio ?? 0.35);
    const minRawLexicalScore = Number(params.min_raw_lexical_score ?? 1.2);
    const largeScale = handle.chunks.length > 200_000;
    let jevPoolLimit = Math.max(
      JEV_SEED_K,
      Math.min(Math.trunc(Number(params.jev_top_k ?? JEV_POOL)), JEV_MAX_DEPTH),
    );
    if (largeScale) {
      jevPoolLimit = Math.min(JEV_MAX_DEPTH, Math.max(jevPoolLimit, 72));
    }
    let effectiveTopK = largeScale ? Math.max(topK, jevPoolLimit) : topK;
    effectiveTopK = Math.min(effectiveTopK, 200);
    const r1JevPoolLimit = largeScale ? Math.min(jevPoolLimit, 30) : jevPoolLimit;

    const matchesMustNot = (cord: number, terms: readonly string[] | Set<string>): boolean => {
      if ((terms instanceof Set ? terms.size : terms.length) === 0) return false;
      const metaEx = handle.chunks[cord]!;
      const cLow = `${metaEx.doc_id} ${metaEx.title} ${handle.readChunkText(metaEx)}`.toLowerCase();
      for (const ex of terms) {
        if (cLow.includes(ex)) return true;
      }
      return false;
    };

    const accumulateZvecHits = (
      zHits: readonly ZvecHit[],
      chWeight: number,
      ctx: {
        condId: string;
        tier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
        qiId: string;
        anchors: readonly string[];
        mustNot: readonly string[];
        titleBoost: readonly string[];
        cScores: Map<number, number>;
        channelSink?: number[];
        channelCap?: number;
      },
    ): void => {
      const cap = ctx.channelCap ?? 30;
      let sinkAdded = 0;
      zHits.forEach((zh, rankIdx) => {
        const cord = zh.pk;
        if (cord < 0 || cord >= handle.chunks.length) return;
        if (matchesMustNot(cord, ctx.mustNot)) return;
        if (ctx.channelSink && sinkAdded < cap) {
          ctx.channelSink.push(cord);
          sinkAdded++;
        }
        let agg = aggByOrd.get(cord);
        if (!agg) {
          agg = new CandAgg(cord);
          aggByOrd.set(cord, agg);
        }
        agg.recordScore(zh.score, ctx.condId);
        if (ctx.tier === "STRICT" || agg.bestTier !== "STRICT") {
          agg.bestTier = ctx.tier;
        }
        if (!agg.qiIds.includes(ctx.qiId)) agg.qiIds.push(ctx.qiId);
        for (const tok of ctx.anchors) {
          if (!agg.anchors.includes(tok)) agg.anchors.push(tok);
        }
        let titleBonus = 0.0;
        if (ctx.titleBoost.length > 0) {
          const ch = handle.chunks[cord]!;
          const tLow = `${ch.title} ${ch.heading_path}`.toLowerCase();
          let tHits = 0;
          for (const tt of ctx.titleBoost) {
            if (tLow.includes(tt)) tHits++;
          }
          if (tHits > 0) titleBonus = 0.008 * (tHits / ctx.titleBoost.length);
        }
        const rrContrib = chWeight / (60.0 + rankIdx + 1.0) + titleBonus;
        ctx.cScores.set(cord, (ctx.cScores.get(cord) ?? 0.0) + rrContrib);
      });
    };

    const origQuery = String(
      params.original_query ||
        subQueries
          .map((sq) => String(sq.qi_text ?? ""))
          .filter((s) => s.trim().length > 0)
          .join(" "),
    ).trim();
    const isFollowupSearch = Boolean(params.is_followup_search || params.decouple_q0);
    const userQiTexts = subQueries
      .map((sq) => String(sq.qi_text ?? "").trim())
      .filter(Boolean);
    const qiJoined = Array.from(new Set(userQiTexts)).join("; ");
    const jevQuery =
      isFollowupSearch && qiJoined
        ? qiJoined
        : origQuery && qiJoined && qiJoined.toLowerCase() !== origQuery.toLowerCase()
          ? `${origQuery}\nCurrent retrieval focus: ${qiJoined}`
          : origQuery || qiJoined;

    const effectiveSubQueries: Array<Record<string, unknown>> = [...subQueries];
    const cleanedOrigQuery = origQuery.replace(HEX_ID_RE, " ").trim();
    if (
      cleanedOrigQuery &&
      !isFollowupSearch &&
      subQueries.length === 1 &&
      !params.disable_q0_anchor
    ) {
      const uniqueOrigToks = Array.from(
        new Set(
          sag2Tokens(cleanedOrigQuery).filter((t) => t.length >= 3 && !KWIC_STOPWORDS.has(t)),
        ),
      );
      if (uniqueOrigToks.length >= 2) {
        const coveredQiToks = new Set<string>();
        for (const qt of userQiTexts) {
          for (const tok of sag2Tokens(qt.replace(HEX_ID_RE, " "))) coveredQiToks.add(tok);
        }
        for (const sq of subQueries) {
          for (const cond of (sq.conditions as Array<Record<string, unknown>>) ?? []) {
            const lcq = String(cond.lexical_chunk_query ?? "").trim();
            if (lcq) {
              for (const tok of sag2Tokens(lcq.replace(HEX_ID_RE, " "))) coveredQiToks.add(tok);
            }
          }
        }
        const coverage =
          uniqueOrigToks.filter((tok) => coveredQiToks.has(tok)).length / uniqueOrigToks.length;
        if (coverage < 0.75) {
          const q0QueryText = cleanedOrigQuery
            .split(/\s+/)
            .filter((w) => !HEX_ID_FULL_RE.test(w))
            .join(" ")
            .trim();
          if (q0QueryText) {
            effectiveSubQueries.push({
              qi_id: "_q0_anchor",
              qi_text: q0QueryText,
              weight: 0.85,
              top_k_per_condition: Math.max(topK, 16),
              conditions: [
                {
                  condition_id: "_q0_lexical_anchor",
                  strictness_tier: "MODERATE",
                  lexical_chunk_query: q0QueryText,
                },
              ],
            });
          }
        }
      }
    }

    const perQiWeights: number[] = [];
    const allMustNotTerms = new Set<string>();

    for (const sq of effectiveSubQueries) {
      perQiWeights.push(Number(sq.weight ?? 1.0));
      const qiId = String(sq.qi_id ?? `qi_${perQiRanked.length}`);
      const qiText = String(sq.qi_text ?? "");
      const chanPref = String(sq.channel_preference ?? "auto").trim().toLowerCase();
      const conditions = Array.isArray(sq.conditions)
        ? (sq.conditions as Array<Record<string, unknown>>)
        : [];
      let perCondK = Math.max(
        1,
        Math.min(Math.trunc(Number(sq.top_k_per_condition ?? 20)), largeScale ? 250 : 100),
      );
      if (enableSag2) {
        perCondK = Math.max(
          perCondK,
          topK,
          JEV_SEED_K,
          enableJevRerank ? jevPoolLimit : 30,
        );
      }
      if (largeScale) perCondK = Math.max(perCondK, 120);

      const qiLocalScores = new Map<number, number>();
      for (const cond of conditions) {
        const condId = String(cond.condition_id ?? "").trim();
        const tier = String(cond.strictness_tier ?? "MODERATE") as
          | "STRICT"
          | "MODERATE"
          | "LOOSE_REGEX";
        const rawLexQuery = String(cond.lexical_chunk_query ?? qiText).trim();
        const lexQuery = stripQueryInstructionPrefix(rawLexQuery);
        const rgPat = cond.ripgrep_pattern;
        const windowLogic =
          disableLocalWindow || !cond.active_hop_window_logic
            ? null
            : (cond.active_hop_window_logic as Record<string, unknown>);
        const mustNotTerms = Array.isArray(cond.must_not_contain)
          ? cond.must_not_contain.map((t) => String(t ?? "").trim().toLowerCase()).filter(Boolean)
          : [];
        for (const t of mustNotTerms) allMustNotTerms.add(t);
        const effCondK =
          mustNotTerms.length > 0 ? Math.min(MAX_TOPK, perCondK * 2) : perCondK;
        const titleBoostTerms = Array.isArray(cond.title_terms)
          ? cond.title_terms.map((t) => String(t ?? "").trim().toLowerCase()).filter(Boolean)
          : [];

        let effRgPat = rgPat ? String(rgPat).trim() : null;
        let autoDateRg = false;
        if (effRgPat && !effRgPat.includes("|")) {
          const dateAlt = buildScopedDateRegex(effRgPat);
          if (dateAlt) effRgPat = dateAlt;
        } else if (
          !effRgPat &&
          !windowLogic &&
          allowedDocIds !== null &&
          allowedDocIds.size <= 500
        ) {
          const dateAlt = buildScopedDateRegex(lexQuery);
          if (dateAlt) {
            effRgPat = dateAlt;
            autoDateRg = true;
          }
        }

        let condAllowedOrds = allowedChunkOrds;
        let condZvecFilter = allowedZvecFilter;

        if (effRgPat || windowLogic) {
          const condExplain: string[] = [];
          const { hits: l2Hits, passingChunkOrds: l2PassingOrds } = await runLayer2LocalWindow(
            handle,
            effRgPat ?? "",
            {
              strictnessTier: tier,
              allowedDocIds,
              windowLogic,
              limit: Math.max(perCondK * 2, topK * 2, largeScale ? 120 : 60),
              explainOut: windowLogic ? condExplain : undefined,
              rankQuery: lexQuery,
              queryBm25BroadCap: (qText, topkBroad) =>
                this.queryZvecChannel(handle, {
                  profile: "statistical_bm25_v1",
                  queryText: qText,
                  strictnessTier: "MODERATE",
                  allowedChunkOrds: null,
                  allowedZvecFilter: null,
                  topk: topkBroad,
                }),
            },
          );
          for (const exMsg of condExplain) {
            localWindowExplain.push(`cond=${condId || "c_0"} ${exMsg}`);
          }
          layer2TotalHits += l2Hits.length;

          let l2Weight: number;
          if (windowLogic) {
            localWindowHits += l2Hits.length;
            l2Weight = 0.65;
            const usesCnfGroups = Boolean(
              Array.isArray(windowLogic.must_cooccur_groups) &&
                windowLogic.must_cooccur_groups.length > 0,
            );
            if (l2PassingOrds !== null && (l2PassingOrds.size > 0 || !usesCnfGroups)) {
              if (allowedChunkOrds !== null) {
                const inter = new Set<number>();
                for (const c of allowedChunkOrds) {
                  if (l2PassingOrds.has(c)) inter.add(c);
                }
                condAllowedOrds = inter;
              } else {
                condAllowedOrds = l2PassingOrds;
              }
              condZvecFilter = buildZvecOrdFilter(condAllowedOrds);
            }
          } else if (autoDateRg) {
            l2Weight = 0.12;
          } else if (l2Hits.length <= 8) {
            l2Weight = 0.45;
          } else if (l2Hits.length <= 20) {
            l2Weight = 0.25;
          } else {
            l2Weight = 0.1;
          }

          let l2SinkAdded = 0;
          l2Hits.forEach(([cord, l2Sc, anchors], rankIdx) => {
            if (matchesMustNot(cord, mustNotTerms)) return;
            if (l2SinkAdded < 15) {
              l2ChannelOrds.push(cord);
              l2SinkAdded++;
            }
            let agg = aggByOrd.get(cord);
            if (!agg) {
              agg = new CandAgg(cord);
              aggByOrd.set(cord, agg);
            }
            agg.layer2Hits += 1;
            agg.recordScore(l2Sc, condId);
            agg.bestTier = tier;
            if (!agg.qiIds.includes(qiId)) agg.qiIds.push(qiId);
            for (const a of anchors) {
              if (!agg.anchors.includes(a)) agg.anchors.push(a);
            }
            qiLocalScores.set(
              cord,
              (qiLocalScores.get(cord) ?? 0.0) + l2Weight / (60.0 + rankIdx + 1.0),
            );
          });
        }

        const anchorTokens = sag2Tokens(lexQuery).slice(0, 6);

        if (profile === "adaptive_hybrid") {
          const runBm25 = chanPref !== "sparse";
          const runSparse = sparseAvailable && chanPref !== "bm25";
          const [bm25Hits, sparseHits] = await Promise.all([
            runBm25
              ? this.queryZvecChannel(handle, {
                  profile: "statistical_bm25_v1",
                  queryText: lexQuery,
                  strictnessTier: tier,
                  allowedChunkOrds: condAllowedOrds,
                  allowedZvecFilter: condZvecFilter,
                  topk: effCondK,
                })
              : Promise.resolve<ZvecHit[]>([]),
            runSparse
              ? this.queryZvecChannel(handle, {
                  profile: "neural_sparse_opensearch_v1",
                  queryText: lexQuery,
                  strictnessTier: tier,
                  allowedChunkOrds: condAllowedOrds,
                  allowedZvecFilter: condZvecFilter,
                  topk: effCondK,
                })
              : Promise.resolve<ZvecHit[]>([]),
          ]);
          const cleanForShatter = sanitizeNeuralSparseQuery(lexQuery || qiText);
          const wpShatter =
            sparseAvailable && chanPref === "auto" ? this.countWpShatter(cleanForShatter) : 0;
          const [wBm25, wSparse] = computeAdaptiveChannelWeights({
            queryText: cleanForShatter,
            bm25Hits,
            sparseHits: sparseAvailable ? sparseHits : null,
            wpShatter,
            preference: chanPref,
            sparseAvailable,
          });
          adaptiveWeightsTrace.push({
            qi_id: qiId,
            condition_id: condId,
            preference: chanPref,
            wp_shatter: wpShatter,
            b_sharp: roundNum(computeBm25Sharpness(bm25Hits), 4),
            s_sharp: roundNum(computeBm25Sharpness(sparseHits), 4),
            w_bm25: wBm25,
            w_sparse: wSparse,
          });
          if (wBm25 > 0.0 && bm25Hits.length > 0) {
            accumulateZvecHits(bm25Hits, wBm25, {
              condId,
              tier,
              qiId,
              anchors: anchorTokens,
              mustNot: mustNotTerms,
              titleBoost: titleBoostTerms,
              cScores: qiLocalScores,
              channelSink: bm25ChannelOrds,
            });
          }
          if (wSparse > 0.0 && sparseHits.length > 0) {
            usedSparseInR0 = true;
            accumulateZvecHits(sparseHits, wSparse, {
              condId,
              tier,
              qiId,
              anchors: anchorTokens,
              mustNot: mustNotTerms,
              titleBoost: titleBoostTerms,
              cScores: qiLocalScores,
              channelSink: sparseChannelOrds,
            });
          }
        } else {
          const hitsList = await Promise.all(
            profilesToRun.map((prof) =>
              this.queryZvecChannel(handle, {
                profile: prof,
                queryText: lexQuery,
                strictnessTier: tier,
                allowedChunkOrds: condAllowedOrds,
                allowedZvecFilter: condZvecFilter,
                topk: effCondK,
              }),
            ),
          );
          profilesToRun.forEach((prof, pIdx) => {
            if (prof === "neural_sparse_opensearch_v1") usedSparseInR0 = true;
            accumulateZvecHits(hitsList[pIdx]!, 1.0, {
              condId,
              tier,
              qiId,
              anchors: anchorTokens,
              mustNot: mustNotTerms,
              titleBoost: titleBoostTerms,
              cScores: qiLocalScores,
              channelSink:
                prof === "neural_sparse_opensearch_v1" ? sparseChannelOrds : bm25ChannelOrds,
            });
          });
        }
      }

      const orderedQi = Array.from(qiLocalScores.entries())
        .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0] - b[0]))
        .map(([cord]) => cord);
      perQiRanked.push(orderedQi);
    }

    // Layer 4: Fair Multi-Qi Merge
    const quotaSelected: Record<number, number[]> = {};
    for (let i = 0; i < perQiRanked.length; i++) quotaSelected[i] = [];
    const poolTarget = Math.max(topK * 5, JEV_POOL, largeScale ? 250 : 0);
    let finalOrds: number[] = [];
    const selectedSet = new Set<number>();

    if (mergePolicy === "PER_QI_ROUND_ROBIN") {
      const cursors = new Array<number>(perQiRanked.length).fill(0);
      while (
        finalOrds.length < poolTarget &&
        perQiRanked.some((lst, i) => cursors[i]! < lst.length)
      ) {
        for (let qiIdx = 0; qiIdx < perQiRanked.length; qiIdx++) {
          const lst = perQiRanked[qiIdx]!;
          while (cursors[qiIdx]! < lst.length) {
            const cord = lst[cursors[qiIdx]!]!;
            cursors[qiIdx]!++;
            if (handle.isWikiCardOrd(cord)) continue;
            if (!selectedSet.has(cord)) {
              selectedSet.add(cord);
              finalOrds.push(cord);
              if (quotaSelected[qiIdx]!.length < perQiQuota) {
                quotaSelected[qiIdx]!.push(cord);
              }
              break;
            }
          }
          if (finalOrds.length >= poolTarget) break;
        }
      }
      finalOrds.forEach((cord, idx) => {
        aggByOrd.get(cord)!.rrfScore = 1.0 / (60.0 + idx + 1);
      });
    } else {
      const kRrf = 60.0;
      perQiRanked.forEach((lst, qiIdx) => {
        const wQi = qiIdx < perQiWeights.length ? perQiWeights[qiIdx]! : 1.0;
        lst.forEach((cord, idx) => {
          aggByOrd.get(cord)!.rrfScore += wQi / (kRrf + idx + 1);
        });
      });

      if (rankingBoostTerms.length > 0) {
        const boostLower = rankingBoostTerms.map((t) => t.toLowerCase());
        for (const [cord, agg] of aggByOrd.entries()) {
          const meta = handle.chunks[cord]!;
          const sample = `${meta.title} ${handle.readChunkText(meta).slice(0, 1000)}`.toLowerCase();
          let hitsCount = 0;
          for (const bt of boostLower) {
            if (sample.includes(bt)) hitsCount++;
          }
          if (hitsCount > 0) {
            agg.rrfScore += 0.005 * (hitsCount / boostLower.length);
          }
        }
      }

      const effQuota = Math.max(0, perQiQuota);
      if (effQuota > 0 && perQiRanked.length > 0) {
        const cursors = new Array<number>(perQiRanked.length).fill(0);
        for (let round = 0; round < effQuota; round++) {
          for (let qiIdx = 0; qiIdx < perQiRanked.length; qiIdx++) {
            if (finalOrds.length >= poolTarget) break;
            const lst = perQiRanked[qiIdx]!;
            while (cursors[qiIdx]! < lst.length) {
              const cord = lst[cursors[qiIdx]!]!;
              cursors[qiIdx]!++;
              if (handle.isWikiCardOrd(cord)) continue;
              if (!selectedSet.has(cord)) {
                selectedSet.add(cord);
                finalOrds.push(cord);
                quotaSelected[qiIdx]!.push(cord);
                break;
              }
            }
          }
          if (finalOrds.length >= poolTarget) break;
        }
      }

      const globallyRanked = Array.from(aggByOrd.values())
        .filter((a) => !handle.isWikiCardOrd(a.chunkOrd))
        .sort((a, b) => {
          if (b.rrfScore !== a.rrfScore) return b.rrfScore - a.rrfScore;
          if (b.bestScore !== a.bestScore) return b.bestScore - a.bestScore;
          return a.chunkOrd - b.chunkOrd;
        });
      for (const agg of globallyRanked) {
        if (finalOrds.length >= poolTarget) break;
        if (!selectedSet.has(agg.chunkOrd)) {
          selectedSet.add(agg.chunkOrd);
          finalOrds.push(agg.chunkOrd);
        }
      }

      const sortByConsensus = (ords: number[]) =>
        [...ords].sort((a, b) => {
          const aa = aggByOrd.get(a)!;
          const ab = aggByOrd.get(b)!;
          if (ab.rrfScore !== aa.rrfScore) return ab.rrfScore - aa.rrfScore;
          if (ab.bestScore !== aa.bestScore) return ab.bestScore - aa.bestScore;
          return a - b;
        });

      const consensusSorted = sortByConsensus(finalOrds);
      const quotaOrds = sortByConsensus(
        Object.keys(quotaSelected)
          .map(Number)
          .sort((a, b) => a - b)
          .flatMap((idx) => quotaSelected[idx]!),
      );

      const orderedFinal: number[] = [];
      const seenFinal = new Set<number>();
      const leadN = Math.min(consensusSorted.length, topK >= 8 ? 3 : 1);
      for (const cord of consensusSorted.slice(0, leadN)) {
        if (!seenFinal.has(cord)) {
          seenFinal.add(cord);
          orderedFinal.push(cord);
        }
      }
      for (const cord of quotaOrds) {
        if (!seenFinal.has(cord)) {
          seenFinal.add(cord);
          orderedFinal.push(cord);
        }
      }
      for (const cord of consensusSorted) {
        if (!seenFinal.has(cord)) {
          seenFinal.add(cord);
          orderedFinal.push(cord);
        }
      }
      finalOrds = orderedFinal.slice(0, poolTarget);
    }

    // Sidecar Wiki Card Separation + Pre-JEV Candidate Pooling
    const wikiCands = Array.from(aggByOrd.keys())
      .filter((c) => handle.isWikiCardOrd(c))
      .sort((a, b) => {
        const aa = aggByOrd.get(a)!;
        const ab = aggByOrd.get(b)!;
        if (ab.rrfScore !== aa.rrfScore) return ab.rrfScore - aa.rrfScore;
        if (ab.bestScore !== aa.bestScore) return ab.bestScore - aa.bestScore;
        return a - b;
      });
    let maxLexForWiki = 0.0;
    for (const a of aggByOrd.values()) {
      if (a.bestScore > maxLexForWiki) maxLexForWiki = a.bestScore;
    }
    finalOrds = finalOrds.filter((c) => !handle.isWikiCardOrd(c)).slice(0, poolTarget);

    const pooledPrimaryOrds = this.poolPrimaryOrdsFromWikiCands(handle, {
      wikiCands,
      existingOrds: finalOrds,
      aggByOrd,
      maxLexForWiki,
      origQuery,
      qiJoined,
      allowedChunkOrds,
      maxPooled: 12,
    });
    for (const pcord of pooledPrimaryOrds) {
      if (!finalOrds.includes(pcord)) finalOrds.push(pcord);
    }

    // SAG2 / JEV orchestration
    let sag2Used = false;
    let expandedTerms: string[] = [];
    let protectedOrds: number[] = [];
    const r1NewOrds: number[] = [];
    let jevReranked = false;
    const allJevScores = new Map<number, number>();
    const sag2MaxHops = Math.max(1, Math.min(Math.trunc(Number(params.sag2_max_hops ?? 1)), 2));
    let sag2HopsExecuted = 0;
    const mockJevScores =
      params.mock_jev_scores && typeof params.mock_jev_scores === "object"
        ? (params.mock_jev_scores as Record<string, number>)
        : undefined;

    let preJevFiltered = 0;
    const reqJevStats = { cacheHits: 0, scoredCount: 0 };
    const l2JevFloor = minJevScore >= 0.15 ? 0.1 : 0.02;

    const preGateForJev = (
      candidateOrds: number[],
      protectedList: number[],
      limit: number,
      useChannelProtection = false,
    ): { selected: number[]; filteredCount: number } => {
      if (
        largeScale &&
        useChannelProtection &&
        mockJevScores === undefined &&
        !applyScoreThreshold
      ) {
        return this.selectLargeScaleJevPool(handle, candidateOrds, protectedList, {
          bm25Ords: bm25ChannelOrds,
          sparseOrds: sparseChannelOrds,
          l2Ords: l2ChannelOrds,
          limit,
        });
      }
      if (!applyScoreThreshold || mockJevScores !== undefined || candidateOrds.length <= 12) {
        return { selected: candidateOrds.slice(0, limit), filteredCount: 0 };
      }
      let maxLexVal = 0.0;
      for (const c of candidateOrds) {
        const bs = aggByOrd.get(c)!.bestScore;
        if (bs > maxLexVal) maxLexVal = bs;
      }
      const selected: number[] = [];
      const selectedLocal = new Set<number>();
      for (const c of [...protectedList, ...candidateOrds.slice(0, Math.min(10, limit))]) {
        if (aggByOrd.has(c) && !selectedLocal.has(c)) {
          selectedLocal.add(c);
          selected.push(c);
          if (selected.length >= limit) break;
        }
      }
      if (selected.length < limit) {
        for (const c of candidateOrds.slice(Math.min(10, limit))) {
          if (selectedLocal.has(c)) continue;
          const aggC = aggByOrd.get(c)!;
          const rawC = aggC.bestScore;
          const ratioC = maxLexVal > 0.0 ? rawC / maxLexVal : 0.0;
          if (aggC.layer2Hits > 0 || (ratioC >= 0.28 && rawC >= 1.0)) {
            selectedLocal.add(c);
            selected.push(c);
            if (selected.length >= limit) break;
          }
        }
      }
      const poolPrefix = candidateOrds.slice(0, limit);
      const filteredCount = poolPrefix.filter((c) => !selectedLocal.has(c)).length;
      return { selected: selected.slice(0, limit), filteredCount: Math.max(0, filteredCount) };
    };

    const filterByThreshold = (
      candidateOrds: number[],
      maxLexVal: number,
      isJev: boolean,
    ): number[] => {
      if (!applyScoreThreshold) return candidateOrds;
      const out: number[] = [];
      for (const cord of candidateOrds) {
        const agg = aggByOrd.get(cord)!;
        const rawLex = agg.bestScore;
        const lexRatio = maxLexVal > 0.0 ? rawLex / maxLexVal : 0.0;
        const hasL2 = agg.layer2Hits > 0;
        const jevProb = allJevScores.get(cord);
        if (isJev) {
          if (jevProb !== undefined && jevProb >= minJevScore) {
            out.push(cord);
          } else if (jevProb !== undefined && jevProb >= l2JevFloor && hasL2) {
            out.push(cord);
          }
        } else if ((rawLex >= minRawLexicalScore && lexRatio >= minLexicalRatio) || hasL2) {
          out.push(cord);
        }
      }
      return out;
    };

    const fuseJevRelScores = (
      cands: number[],
      jevScores: Map<number, number>,
      maxLexVal: number,
      maxRrfVal: number,
    ): Map<number, number> => {
      const lexD = maxLexVal > 0.0 ? maxLexVal : 1.0;
      const rrfD = maxRrfVal > 0.0 ? maxRrfVal : 1.0;
      const outScores = new Map<number, number>();
      for (const cord of cands) {
        const agg = aggByOrd.get(cord)!;
        const nlex = agg.bestScore / lexD;
        const rrfR = agg.rrfScore / rrfD;
        const jv = jevScores.get(cord);
        if (jv !== undefined) {
          if (jv >= 0.35) {
            outScores.set(cord, jv + 0.012 * nlex + 0.012 * rrfR);
          } else {
            const scale = Math.max(0.0, 1.0 - jv / 0.35);
            const rawLow =
              0.72 * jv + (0.012 + 0.2 * scale) * nlex + (0.012 + 0.038 * scale) * rrfR;
            outScores.set(cord, Math.min(0.349, rawLow));
          }
        } else {
          outScores.set(cord, Math.min(0.349, 0.2 * nlex + 0.05 * rrfR));
        }
      }
      return outScores;
    };

    if (enableSag2 && enableJevRerank && finalOrds.length > 0 && jevQuery) {
      sag2Used = true;
      const r0Pool = [...finalOrds];
      protectedOrds = this.selectDocDiverseOrds(handle, r0Pool, JEV_PROTECTED);
      if (mockJevScores === undefined && pooledPrimaryOrds.length > 0) {
        for (const pcord of pooledPrimaryOrds.slice(0, 4)) {
          if (!protectedOrds.includes(pcord)) protectedOrds.push(pcord);
        }
      }
      const r0Gate = preGateForJev(r0Pool, protectedOrds, jevPoolLimit, true);
      preJevFiltered += r0Gate.filteredCount;
      const r0JevScores = await this.scoreChunkOrdsWithJev(handle, {
        query: jevQuery,
        chunkOrds: r0Gate.selected,
        evidenceOrds: [],
        mockScores: mockJevScores,
        rules: SAG2_JEV_RULES,
        jevStats: reqJevStats,
        signal,
      });

      if (r0JevScores.size > 0) {
        jevReranked = true;
        const r0RankPos = new Map<number, number>();
        r0Pool.forEach((c, idx) => r0RankPos.set(c, idx));
        for (const [c, sc] of r0JevScores.entries()) allJevScores.set(c, sc);

        const nonHubQualified = Array.from(r0JevScores.entries())
          .filter(([c, sc]) => sc >= minJevScore && !handle.isHubOrWikiOrd(c))
          .map(([c]) => c);
        const seedCands =
          nonHubQualified.length >= 2
            ? Array.from(r0JevScores.keys()).filter((c) => !handle.isHubOrWikiOrd(c))
            : Array.from(r0JevScores.keys());
        let seedOrds = seedCands
          .sort((a, b) => {
            const sa = r0JevScores.get(a)!;
            const sb = r0JevScores.get(b)!;
            if (sb !== sa) return sb - sa;
            const ra = r0RankPos.get(a) ?? 1e9;
            const rb = r0RankPos.get(b) ?? 1e9;
            if (ra !== rb) return ra - rb;
            return a - b;
          })
          .slice(0, JEV_SEED_K);

        const expandedSeedOrds = new Set<number>(seedOrds);
        let evidenceOrds = [...seedOrds];
        const allSeenOrds = new Set<number>(r0Pool);
        const poolOrds = [...r0Pool];
        const useSparseSag2 = usedSparseInR0 && sparseAvailable;

        for (let hop = 0; hop < sag2MaxHops; hop++) {
          if (seedOrds.length === 0) break;
          const hopSeedScores = new Map<number, number>();
          for (const c of seedOrds) {
            hopSeedScores.set(c, Math.max(allJevScores.get(c) ?? 1e-6, 1e-6));
          }
          const hopOrigQuery = isFollowupSearch && qiJoined ? qiJoined : origQuery || qiJoined;
          const hopRes = await this.expandAndRetrieveHop(handle, {
            origQuery: hopOrigQuery,
            seedOrds,
            seedScores: hopSeedScores,
            seenOrds: allSeenOrds,
            useSparse: useSparseSag2,
            allowedChunkOrds,
            allowedZvecFilter,
            aggByOrd,
            r1Depth: Math.max(topK * 2, r1JevPoolLimit),
            cleanSag2Expansion,
          });
          for (const t of hopRes.expandedTerms) {
            if (!expandedTerms.includes(t)) expandedTerms.push(t);
          }
          let hopNewOrds = hopRes.hopSortedOrds;
          if (allMustNotTerms.size > 0 && hopNewOrds.length > 0) {
            hopNewOrds = hopNewOrds.filter((c) => !matchesMustNot(c, allMustNotTerms));
          }
          if (hopNewOrds.length === 0) break;
          sag2HopsExecuted++;
          for (const c of hopNewOrds) {
            allSeenOrds.add(c);
            if (!poolOrds.includes(c)) poolOrds.push(c);
            r1NewOrds.push(c);
          }

          const bridgeEvidence = Array.from(
            new Set([...evidenceOrds, ...hopNewOrds.slice(0, JEV_SEED_K)]),
          ).slice(0, JEV_SEED_K * 2);
          const hopCandsForEval =
            largeScale && mockJevScores === undefined
              ? this.selectDocDiverseOrds(handle, hopNewOrds, hopNewOrds.length)
              : hopNewOrds;
          const hopGate = preGateForJev(hopCandsForEval, [], r1JevPoolLimit);
          preJevFiltered += hopGate.filteredCount;

          const evalCap = Math.max(r1JevPoolLimit + JEV_PROTECTED + JEV_SEED_K, JEV_POOL);
          const evalCands = Array.from(
            new Set([...protectedOrds, ...evidenceOrds, ...hopGate.selected]),
          ).slice(0, evalCap);
          if (evalCands.length > 0) {
            const hopJev = await this.scoreChunkOrdsWithJev(handle, {
              query: jevQuery,
              chunkOrds: evalCands,
              evidenceOrds: bridgeEvidence,
              mockScores: mockJevScores,
              rules: SAG2_JEV_RULES,
              jevStats: reqJevStats,
              signal,
            });
            for (const [c, sc] of hopJev.entries()) allJevScores.set(c, sc);
          }

          const unexpandedRaw = poolOrds.filter((c) => !expandedSeedOrds.has(c));
          const nonHubUnexp = unexpandedRaw.filter(
            (c) => (allJevScores.get(c) ?? 0.0) >= minJevScore && !handle.isHubOrWikiOrd(c),
          );
          const unexpandedCands =
            nonHubUnexp.length >= 2
              ? unexpandedRaw.filter((c) => !handle.isHubOrWikiOrd(c))
              : unexpandedRaw;
          seedOrds = unexpandedCands
            .sort((a, b) => {
              const ja = allJevScores.get(a) ?? 0.0;
              const jb = allJevScores.get(b) ?? 0.0;
              if (jb !== ja) return jb - ja;
              const ra = aggByOrd.get(a)!.rrfScore;
              const rb = aggByOrd.get(b)!.rrfScore;
              if (rb !== ra) return rb - ra;
              return a - b;
            })
            .slice(0, JEV_SEED_K);
          for (const s of seedOrds) expandedSeedOrds.add(s);
          evidenceOrds = poolOrds
            .filter((c) => allJevScores.has(c))
            .sort((a, b) => {
              const ja = allJevScores.get(a)!;
              const jb = allJevScores.get(b)!;
              if (jb !== ja) return jb - ja;
              const ra = aggByOrd.get(a)!.rrfScore;
              const rb = aggByOrd.get(b)!.rrfScore;
              if (rb !== ra) return rb - ra;
              return a - b;
            })
            .slice(0, JEV_SEED_K * 2);
        }

        let maxPoolLex = 0.0;
        for (const c of poolOrds) {
          const bs = aggByOrd.get(c)!.bestScore;
          if (bs > maxPoolLex) maxPoolLex = bs;
        }
        const admittedPool = filterByThreshold(poolOrds, maxPoolLex, true);
        let maxRrf = 0.0;
        for (const c of admittedPool) {
          const r = aggByOrd.get(c)!.rrfScore;
          if (r > maxRrf) maxRrf = r;
        }
        if (maxRrf <= 0) maxRrf = 1.0;

        const relScores = fuseJevRelScores(admittedPool, allJevScores, maxPoolLex, maxRrf);
        finalOrds = this.rankDpp(handle, admittedPool, {
          protectedHead: [],
          relScores,
          aggByOrd,
          topK: effectiveTopK,
        });
        finalOrds = this.protectTopExactLexicalBridges(handle, {
          finalOrds,
          r0SourcePool: r0Pool,
          admittedPool,
          allJevScores,
          relScores,
          aggByOrd,
          maxPoolLex,
          topK: effectiveTopK,
          isMockJev: mockJevScores !== undefined,
          applyScoreThreshold,
        });
      } else {
        let maxR0Lex = 0.0;
        for (const c of r0Pool) {
          const bs = aggByOrd.get(c)!.bestScore;
          if (bs > maxR0Lex) maxR0Lex = bs;
        }
        finalOrds = filterByThreshold(r0Pool, maxR0Lex, false).slice(0, effectiveTopK);
      }
    } else if (enableSag2 && finalOrds.length > 0) {
      sag2Used = true;
      const r1Res = await this.runSag2Round1AndFuse(handle, {
        origQuery: isFollowupSearch && qiJoined ? qiJoined : origQuery,
        profilesToRun,
        allowedChunkOrds,
        allowedZvecFilter,
        r0RankedPool: finalOrds,
        aggByOrd,
        topK: effectiveTopK,
        cleanSag2Expansion,
      });
      expandedTerms = r1Res.expandedTerms;
      protectedOrds = r1Res.protectedOrds;
      r1NewOrds.push(...r1Res.r1NewOrds);
      finalOrds = r1Res.finalOrds;
      if (r1NewOrds.length > 0) sag2HopsExecuted = 1;
      if (applyScoreThreshold && finalOrds.length > 0) {
        let maxSagLex = 0.0;
        for (const c of finalOrds) {
          const bs = aggByOrd.get(c)!.bestScore;
          if (bs > maxSagLex) maxSagLex = bs;
        }
        finalOrds = filterByThreshold(finalOrds, maxSagLex, false).slice(0, effectiveTopK);
      }
    } else if (enableJevRerank && finalOrds.length > 0) {
      const poolForJev = [...finalOrds];
      let jevTopK = Math.max(
        1,
        Math.min(
          Math.trunc(
            Number(params.jev_top_k ?? (largeScale ? jevPoolLimit : poolForJev.length)),
          ),
          poolForJev.length,
        ),
      );
      if (largeScale) jevTopK = Math.min(poolForJev.length, Math.max(jevTopK, jevPoolLimit));
      const pooledProt = mockJevScores === undefined ? pooledPrimaryOrds.slice(0, 3) : [];
      const gate = preGateForJev(poolForJev, pooledProt, jevTopK, true);
      preJevFiltered += gate.filteredCount;

      if (jevQuery && gate.selected.length > 0) {
        const jevMap = await this.scoreChunkOrdsWithJev(handle, {
          query: jevQuery,
          chunkOrds: gate.selected,
          evidenceOrds: [],
          mockScores: mockJevScores,
          rules: DEFAULT_JEV_RULES,
          jevStats: reqJevStats,
          signal,
        });
        if (jevMap.size > 0) {
          for (const [c, sc] of jevMap.entries()) allJevScores.set(c, sc);
          jevReranked = true;
          let maxPoolLex = 0.0;
          for (const c of poolForJev) {
            const bs = aggByOrd.get(c)!.bestScore;
            if (bs > maxPoolLex) maxPoolLex = bs;
          }
          const head = filterByThreshold(gate.selected, maxPoolLex, true);
          let maxRrf = 0.0;
          for (const c of head) {
            const r = aggByOrd.get(c)!.rrfScore;
            if (r > maxRrf) maxRrf = r;
          }
          if (maxRrf <= 0) maxRrf = 1.0;

          const relScores = fuseJevRelScores(head, jevMap, maxPoolLex, maxRrf);
          const rankedHead = this.rankDpp(handle, head, {
            protectedHead: [],
            relScores,
            aggByOrd,
            topK: Math.min(effectiveTopK, head.length),
          });
          const tail = applyScoreThreshold ? [] : poolForJev.slice(jevTopK);
          finalOrds = [...rankedHead, ...tail].slice(0, effectiveTopK);
          if (mockJevScores === undefined) {
            finalOrds = this.protectTopExactLexicalBridges(handle, {
              finalOrds,
              r0SourcePool: poolForJev,
              admittedPool: finalOrds,
              allJevScores,
              relScores,
              aggByOrd,
              maxPoolLex,
              topK: effectiveTopK,
              isMockJev: false,
              applyScoreThreshold,
            });
          }
        } else {
          let maxPoolLex = 0.0;
          for (const c of poolForJev) {
            const bs = aggByOrd.get(c)!.bestScore;
            if (bs > maxPoolLex) maxPoolLex = bs;
          }
          finalOrds = filterByThreshold(poolForJev, maxPoolLex, false).slice(0, effectiveTopK);
        }
      } else {
        let maxPoolLex = 0.0;
        for (const c of poolForJev) {
          const bs = aggByOrd.get(c)!.bestScore;
          if (bs > maxPoolLex) maxPoolLex = bs;
        }
        finalOrds = filterByThreshold(poolForJev, maxPoolLex, false).slice(0, effectiveTopK);
      }
    } else {
      const selectedPool = this.selectDocDiverseOrds(
        handle,
        finalOrds,
        applyScoreThreshold ? finalOrds.length : effectiveTopK,
      );
      let maxSelLex = 0.0;
      for (const c of selectedPool) {
        const bs = aggByOrd.get(c)!.bestScore;
        if (bs > maxSelLex) maxSelLex = bs;
      }
      finalOrds = filterByThreshold(selectedPool, maxSelLex, false).slice(0, effectiveTopK);
    }

    const protectedSeedDocIds = sag2Used
      ? Array.from(new Set(protectedOrds.map((c) => handle.chunks[c]!.doc_id)))
      : [];
    finalOrds = finalOrds.filter((c) => !handle.isWikiCardOrd(c));

    // Wiki card surfacing
    const matchedWikiCards: Array<Record<string, unknown>> = [];
    const seenWikiDocs = new Set<string>();
    if (wikiCands.length > 0) {
      const qFull = `${origQuery} ${qiJoined}`.trim();
      const qLow = qFull.toLowerCase();
      const mentionedHerbProds = new Set<string>();
      for (const did of handle.docs.keys()) {
        if (did.startsWith("herb_map/")) {
          const prod = did.slice("herb_map/".length);
          if (qLow.includes(prod.toLowerCase())) mentionedHerbProds.add(prod);
        }
      }
      const mentionedProdsLow = new Set(Array.from(mentionedHerbProds).map((p) => p.toLowerCase()));
      const qToks = new Set(sag2Tokens(qFull));
      const admittedDocIds = new Set(
        finalOrds.slice(0, effectiveTopK).map((c) => handle.chunks[c]!.doc_id),
      );
      const strongDocIds = new Set(
        finalOrds
          .slice(0, 6)
          .filter((c) => (allJevScores.get(c) ?? 0.0) >= 0.4)
          .map((c) => handle.chunks[c]!.doc_id),
      );
      const zeroQualified = finalOrds.length === 0;
      const allowedWikiTypes = new Set(
        zeroQualified
          ? ["entity_evolution", "homonym_disambiguation", "issue_directory"]
          : ["entity_evolution", "homonym_disambiguation"],
      );

      for (const wcord of wikiCands) {
        const wmeta = handle.chunks[wcord]!;
        const wdid = wmeta.doc_id;
        if (seenWikiDocs.has(wdid)) continue;
        seenWikiDocs.add(wdid);
        const wdoc = handle.docs.get(wdid);
        const wnm = wdoc ? wdoc.native_metadata : {};
        const wtype = String(wnm.wiki_card_type ?? "");
        if (!allowedWikiTypes.has(wtype)) continue;
        const wagg = aggByOrd.get(wcord)!;
        const wLex = wagg.bestScore;
        const wRatio = maxLexForWiki > 0.0 ? wLex / maxLexForWiki : 0.0;
        if (wLex < 2.0 || wRatio < 0.28) continue;
        let linked = parseLinkedDocIds(wnm);
        if (mentionedHerbProds.size > 0 && linked.length > 0) {
          linked = linked.filter((lid) =>
            Array.from(mentionedHerbProds).some((p) => lid.startsWith(`${p}/`)),
          );
          if (linked.length === 0) continue;
        }
        if (jevReranked) {
          let cleanTitle = String(wmeta.title || "").replace(
            /^(?:#+\s*)?(?:\[Entity Wiki\]|\[Disambiguation\]\s*'?|\[Issue Directory\]|Disambiguation:|Entity Wiki:)\s*/i,
            "",
          );
          cleanTitle = cleanTitle.replace(/'\s*Tracks\s*&\s*Scopes$/, "").trim();
          const coreTitle = cleanTitle.replace(/\s*\([^)]*\)\s*$/, "").trim();
          const entToks = sag2Tokens(coreTitle || cleanTitle).filter(
            (t) =>
              t !== "wix" &&
              t !== "herb" &&
              t !== "force" &&
              t !== "the" &&
              t !== "and" &&
              !mentionedProdsLow.has(t),
          );
          const titleOverlap = entToks.filter((t) => qToks.has(t)).length;
          const hasTitleMatch =
            entToks.length > 0 &&
            (titleOverlap === entToks.length ||
              (titleOverlap >= 1 && wRatio >= 0.35) ||
              titleOverlap >= 2);
          const strongLinks = linked.filter(
            (lid) => strongDocIds.has(lid) || admittedDocIds.has(lid),
          ).length;
          const highLexMatch = wRatio >= 0.5 && wLex >= 3.5;
          const highConfRescue = zeroQualified && wRatio >= 0.4;
          if (!(hasTitleMatch || strongLinks >= 1 || highLexMatch || highConfRescue)) continue;
        }
        const rawTxt = handle.readChunkText(wmeta).trim();
        let preview = rawTxt;
        if (rawTxt.length > 700) {
          const head = rawTxt.slice(0, 695);
          const sp = head.lastIndexOf(" ");
          preview = `${sp >= 0 ? head.slice(0, sp) : head} ...`;
        }
        matchedWikiCards.push({
          doc_id: wdid,
          doc_title: wmeta.title,
          wiki_card_type: wtype,
          preview,
          linked_doc_ids: linked.slice(0, 12),
          lexical_score: roundNum(wLex, 4),
        });
        if (matchedWikiCards.length >= 5) break;
      }
    }

    let finalMaxLex = 0.0;
    const maxSrc = finalOrds.length > 0 ? finalOrds : Array.from(aggByOrd.keys());
    for (const c of maxSrc) {
      const bs = aggByOrd.get(c)!.bestScore;
      if (bs > finalMaxLex) finalMaxLex = bs;
    }

    const kwicQueryTokens = origQuery ? Array.from(new Set(sag2Tokens(origQuery))) : [];
    const results = finalOrds.slice(0, effectiveTopK).map((cord) => {
      const meta = handle.chunks[cord]!;
      const agg = aggByOrd.get(cord)!;
      const normLex = finalMaxLex > 0.0 ? roundNum(agg.bestScore / finalMaxLex, 4) : 0.0;
      const jevSc = allJevScores.get(cord);
      return {
        chunk_id: meta.chunk_id,
        doc_id: meta.doc_id,
        doc_title: meta.title,
        section_id: meta.section_id,
        heading_path: meta.heading_path,
        byte_range: [meta.start_byte, meta.end_byte],
        matched_qi_ids: agg.qiIds,
        ...(agg.matchedConditionId !== null
          ? { matched_condition_id: agg.matchedConditionId }
          : {}),
        strictness_tier: agg.bestTier,
        lexical_score: roundNum(agg.bestScore, 4),
        norm_lexical_score: normLex,
        ...(jevSc !== undefined ? { jev_score: roundNum(jevSc, 4) } : {}),
        rrf_score: roundNum(agg.rrfScore, 6),
        matched_anchors: agg.anchors.slice(0, 6),
        preview_snippet: buildPreviewSnippet(handle, meta, agg.anchors, kwicQueryTokens),
        ...(meta.epistemic_hint !== null ? { epistemic_hint: meta.epistemic_hint } : {}),
      };
    });

    let strongGe05 = 0;
    let moderate02505 = 0;
    let weak015025 = 0;
    let noiseLt015 = 0;
    for (const sc of allJevScores.values()) {
      if (sc >= 0.5) strongGe05++;
      else if (sc >= 0.25) moderate02505++;
      else if (sc >= 0.15) weak015025++;
      else noiseLt015++;
    }

    const quotaSelectedChunkIds: Record<string, string[]> = {};
    for (const [qiIdxStr, cids] of Object.entries(quotaSelected)) {
      quotaSelectedChunkIds[qiIdxStr] = cids
        .slice(0, effectiveTopK)
        .map((c) => handle.chunks[c]!.chunk_id);
    }

    const elapsedMs = performance.now() - started;
    return {
      corpus_version: handle.corpusVersion,
      profile,
      lexical_profile_id: profile,
      merge_policy: mergePolicy,
      top_k: effectiveTopK,
      total_candidates: aggByOrd.size,
      layer2_hits: layer2TotalHits,
      local_window_hits: localWindowHits,
      ...(localWindowExplain.length > 0 ? { local_window_explain: localWindowExplain } : {}),
      jev_reranked: jevReranked,
      threshold_applied: applyScoreThreshold,
      qualified_candidates: results.length,
      sag2_used: sag2Used,
      sag2_hops_executed: sag2HopsExecuted,
      expanded_terms: expandedTerms,
      protected_seed_doc_ids: protectedSeedDocIds,
      matched_wiki_cards: matchedWikiCards,
      jev_band_counts: {
        strong_ge_05: strongGe05,
        moderate_025_05: moderate02505,
        weak_015_025: weak015025,
        noise_lt_015: noiseLt015,
        pre_jev_filtered: preJevFiltered,
        jev_cache_hits: reqJevStats.cacheHits,
        jev_scored_count: reqJevStats.scoredCount,
      },
      fusion_trace: {
        top1_protected: false,
        sag2_used: sag2Used,
        sag2_max_hops: sag2Used ? sag2MaxHops : 0,
        sag2_hops_executed: sag2HopsExecuted,
        sag2_protected_count: sag2Used ? JEV_PROTECTED : 0,
        sag2_expanded_count: expandedTerms.length,
        sag2_r1_new_candidates: r1NewOrds.length,
        protected_seed_chunk_ids: protectedOrds.map((c) => handle.chunks[c]!.chunk_id),
        per_qi_counts: perQiRanked.map((lst) => lst.length),
        ...(adaptiveWeightsTrace.length > 0
          ? { adaptive_channel_weights: adaptiveWeightsTrace }
          : {}),
        quota_selected_chunk_ids: quotaSelectedChunkIds,
      },
      results,
      latency_ms: roundNum(elapsedMs, 2),
    };
  }

  // ------------------------------------------------------------------
  // 4. jev_score_sections
  // ------------------------------------------------------------------

  async jevScoreSections(
    params: {
      query: string;
      corpus_version?: string;
      sections: JevSectionInput[];
      evidence?: JevSectionInput[];
      threshold_promote?: number;
      threshold_demote?: number;
      mock_scores?: Record<string, number>;
      rules?: Partial<JevRulesConfig>;
    },
    signal?: AbortSignal,
  ): Promise<JevScoreSectionsResult> {
    const cfg: JevEngineConfig = resolveJevConfig(this.repoRoot, this.customEnv);
    return scoreJevSections(params, cfg, signal);
  }

  // ------------------------------------------------------------------
  // 5. encode_neural_sparse
  // ------------------------------------------------------------------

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

  // ------------------------------------------------------------------
  // 6. extract_entities
  // ------------------------------------------------------------------

  private getEntityPatterns(): CompiledPatternSpec[] {
    if (this.entityPatternsCache !== null) return this.entityPatternsCache;
    const schemasDir = path.join(this.repoRoot, "src", "agent_retrieval", "compiler", "schemas");
    const out: CompiledPatternSpec[] = [];
    if (fs.existsSync(schemasDir)) {
      const files = fs
        .readdirSync(schemasDir)
        .filter((f) => f.endsWith(".json"))
        .sort();
      if (files.length > 0) {
        const schema = JSON.parse(
          fs.readFileSync(path.join(schemasDir, files[0]!), "utf-8"),
        ) as {
          patterns?: Array<{
            name: string;
            type: string;
            regex: string;
            namespace?: { rule?: string; template?: string; value?: string };
            key_group?: number | null;
          }>;
        };
        (schema.patterns ?? []).forEach((p, order) => {
          const cre = compileSafeRegex(p.regex, "g");
          if (!cre) return;
          out.push({
            order,
            name: p.name,
            type: p.type,
            regex: cre,
            nsRule: p.namespace?.rule ?? "name_fallback",
            nsTemplate: p.namespace?.template ?? null,
            nsValue: p.namespace?.value ?? null,
            keyGroup: p.key_group ?? null,
          });
        });
      }
    }
    this.entityPatternsCache = out;
    return out;
  }

  private extractEntitiesFromText(text: string): Array<{
    entity_text: string;
    entity_label: string;
    start_byte: number;
    end_byte: number;
    confidence: number;
    source_engine: string;
  }> {
    const rawByteLen = Buffer.byteLength(text, "utf-8");
    const toByteOffset = (charPos: number): number => Buffer.byteLength(text.slice(0, charPos), "utf-8");

    // 1. Packaged regex patterns (longest span wins, then schema order)
    const cands: Array<{
      order: number;
      name: string;
      type: string;
      start: number;
      end: number;
      surface: string;
    }> = [];
    for (const spec of this.getEntityPatterns()) {
      const re = new RegExp(spec.regex.source, spec.regex.flags);
      for (const m of text.matchAll(re)) {
        const groups = m.slice(1);
        if (spec.keyGroup !== null && groups.slice(spec.keyGroup).some((g) => g !== undefined)) {
          continue;
        }
        const whole = m[0];
        const mStart = m.index ?? 0;
        const mEnd = mStart + whole.length;
        const lead = whole.length - whole.trimStart().length;
        const start = mStart + lead;
        const surface = whole.trim();
        if (!surface) continue;
        cands.push({ order: spec.order, name: spec.name, type: spec.type, start, end: mEnd, surface });
      }
    }
    cands.sort((a, b) => {
      const la = a.end - a.start;
      const lb = b.end - b.start;
      if (lb !== la) return lb - la;
      if (a.order !== b.order) return a.order - b.order;
      return a.start - b.start;
    });
    const keptPatterns: typeof cands = [];
    for (const hit of cands) {
      if (keptPatterns.every((k) => hit.end <= k.start || hit.start >= k.end)) {
        keptPatterns.push(hit);
      }
    }
    keptPatterns.sort((a, b) => (a.start !== b.start ? a.start - b.start : a.end - b.end));

    const mentions: Array<{
      entity_text: string;
      entity_label: string;
      start_byte: number;
      end_byte: number;
      confidence: number;
      source_engine: string;
    }> = [];
    const seenSpans = new Set<string>();

    for (const hit of keptPatterns) {
      const bStart = toByteOffset(hit.start);
      const bEnd = toByteOffset(hit.end);
      const key = `${bStart}\0${bEnd}\0${hit.surface}`;
      if (seenSpans.has(key) || bEnd > rawByteLen) continue;
      seenSpans.add(key);
      mentions.push({
        entity_text: hit.surface,
        entity_label: hit.type || "PATTERN_ENTITY",
        start_byte: bStart,
        end_byte: bEnd,
        confidence: 0.92,
        source_engine: `pattern:${hit.name}`,
      });
    }

    // 2. Proper-noun multi-word capitalized phrases
    const skipWords = new Set([
      "the",
      "this",
      "that",
      "these",
      "those",
      "when",
      "where",
      "what",
      "which",
    ]);
    for (const m of text.matchAll(CAPITALIZED_ENTITY_RE)) {
      const surface = m[0].trim();
      if (surface.length < 3 || skipWords.has(surface.toLowerCase())) continue;
      const mStart = m.index ?? 0;
      const bStart = toByteOffset(mStart);
      const bEnd = toByteOffset(mStart + m[0].length);
      const key = `${bStart}\0${bEnd}\0${surface}`;
      if (seenSpans.has(key)) continue;
      seenSpans.add(key);
      mentions.push({
        entity_text: surface,
        entity_label: "PROPER_ENTITY",
        start_byte: bStart,
        end_byte: bEnd,
        confidence: 0.78,
        source_engine: "deterministic_proper_noun",
      });
    }

    mentions.sort((a, b) =>
      a.start_byte !== b.start_byte ? a.start_byte - b.start_byte : b.end_byte - a.end_byte,
    );
    return mentions.slice(0, 64);
  }

  extractEntities(params: Record<string, unknown>): {
    mode: string;
    doc_id: string;
    chunk_id: string;
    mentions: Array<{
      entity_text: string;
      entity_label: string;
      start_byte: number;
      end_byte: number;
      confidence: number;
      source_engine: string;
    }>;
    persisted_count: number;
  } {
    const mode = String(params.mode ?? "patterns");
    if (mode !== "patterns" && mode !== "auto" && mode !== "gliner") {
      throw new Error(`Unsupported extract_entities mode: ${JSON.stringify(mode)}`);
    }
    if (mode === "gliner") {
      throw new Error(
        "GLiNER model directory unavailable; set AR_GLINER_MODEL_DIR or mount gliner2_test",
      );
    }

    let text = params.text !== undefined && params.text !== null ? String(params.text) : undefined;
    let docId = String(params.doc_id ?? "");
    const chunkId = String(params.chunk_id ?? "");
    let handle: SnapshotHandle | null = null;
    if (params.snapshot_dir || this.activeSnapshotKey) {
      handle = this.resolveSnapshot(params);
      if (text === undefined && chunkId && handle.chunkIdToOrd.has(chunkId)) {
        const meta = handle.chunks[handle.chunkIdToOrd.get(chunkId)!]!;
        if (!docId) docId = meta.doc_id;
        text = handle.readChunkText(meta);
      }
    }

    const textStr = text ?? "";
    const mentions = this.extractEntitiesFromText(textStr);
    let persisted = 0;

    if (
      Boolean(params.persist_to_sqlite ?? false) &&
      handle !== null &&
      mentions.length > 0 &&
      Boolean(docId) &&
      Boolean(chunkId)
    ) {
      // Only open writable when explicitly requested on test/mutable snapshots
      const wConn = new DatabaseSync(handle.sqlitePath, { readOnly: false });
      try {
        wConn.exec("BEGIN");
        const ins = wConn.prepare(
          "INSERT INTO entity_mentions (" +
            "corpus_version, doc_id, chunk_id, entity_text, entity_label, " +
            "start_byte, end_byte, confidence, source_engine" +
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        );
        for (const m of mentions) {
          ins.run(
            handle.corpusVersion,
            docId,
            chunkId,
            m.entity_text,
            m.entity_label,
            m.start_byte,
            m.end_byte,
            m.confidence,
            m.source_engine,
          );
        }
        wConn.exec("COMMIT");
        persisted = mentions.length;
      } catch (err) {
        try {
          wConn.exec("ROLLBACK");
        } catch {
          // ignore
        }
        throw err;
      } finally {
        wConn.close();
      }
    }

    return {
      mode,
      doc_id: docId,
      chunk_id: chunkId,
      mentions,
      persisted_count: persisted,
    };
  }

  // ------------------------------------------------------------------
  // 7. validate_slot_graph
  // ------------------------------------------------------------------

  validateSlotGraph(params: Record<string, unknown>): ValidateSlotGraphResponse {
    const question = typeof params.question === "string" ? params.question.trim() : "";
    const evidenceContext =
      typeof params.evidence_context === "string" ? params.evidence_context.trim() : "";
    const rawSlots = params.slots;

    const errors = new Set<string>();
    if (!question) errors.add("empty_question");
    if (!Array.isArray(rawSlots) || rawSlots.length < 1 || rawSlots.length > 6) {
      errors.add("slot_count");
      return {
        valid: false,
        errors: Array.from(errors).sort(),
        ready_slot_ids: [],
      };
    }

    const validStatuses = new Set(["pending", "active", "resolved", "blocked"]);
    const validTargetTypes = new Set(["entity", "location", "reason", "event", "number", "yes_no"]);
    const slotIdRe = /^\??[A-Za-z][A-Za-z0-9_-]*$/;
    const braceRefRe = /\{([A-Za-z0-9_?-]+)\}/g;

    interface ParsedSlot {
      slot_id: string;
      surface_form: string | null;
      question_template: string;
      depends_on: string[];
      expected_type: "entity" | "location" | "reason" | "event" | "number" | "yes_no";
      resolved_entity: string | null;
      status: string;
    }

    const parsedSlots: ParsedSlot[] = [];
    const seenIds = new Set<string>();
    for (const raw of rawSlots) {
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
        errors.add("invalid_slot");
        continue;
      }
      const r = raw as Record<string, unknown>;
      const sid = String(r.slot_id ?? "").trim();
      if (!sid || !slotIdRe.test(sid)) errors.add("slot_id");
      if (seenIds.has(sid)) errors.add("duplicate_slot");
      seenIds.add(sid);

      const status = r.status;
      if (typeof status !== "string" || !validStatuses.has(status)) {
        errors.add("invalid_status");
      }

      const qTemplate = String(r.question_template ?? "").trim();
      if (!qTemplate) errors.add("description");

      const sfRaw = r.surface_form;
      let surfaceForm: string | null = null;
      if (sfRaw !== undefined && sfRaw !== null) {
        if (typeof sfRaw !== "string" || !sfRaw.trim()) {
          errors.add("surface_form");
        } else {
          surfaceForm = sfRaw.trim();
        }
      }

      const expRaw = r.expected_type;
      let expectedType: ParsedSlot["expected_type"] = "entity";
      if (expRaw !== undefined && expRaw !== null) {
        if (typeof expRaw !== "string" || !expRaw.trim()) {
          errors.add("expected_type");
        } else if (validTargetTypes.has(expRaw.trim())) {
          expectedType = expRaw.trim() as ParsedSlot["expected_type"];
        }
      }

      const resRaw = r.resolved_entity;
      const resolvedEntity =
        typeof resRaw === "string" && resRaw.trim() ? resRaw.trim() : null;

      const depsRaw = r.depends_on === undefined || r.depends_on === null ? [] : r.depends_on;
      let dependsOn: string[] = [];
      if (!Array.isArray(depsRaw) || depsRaw.some((d) => typeof d !== "string")) {
        errors.add("invalid_depends_on");
      } else {
        dependsOn = (depsRaw as string[]).map((d) => d.trim());
        if (new Set(dependsOn).size !== dependsOn.length) {
          errors.add("duplicate_dependency");
        }
      }

      parsedSlots.push({
        slot_id: sid,
        surface_form: surfaceForm,
        question_template: qTemplate,
        depends_on: dependsOn,
        expected_type: expectedType,
        resolved_entity: resolvedEntity,
        status: typeof status === "string" ? status : "pending",
      });
    }

    const ids = parsedSlots.map((s) => s.slot_id);
    const mapping = new Map<string, ParsedSlot>();
    for (const s of parsedSlots) mapping.set(s.slot_id, s);

    const ancestors = (sid: string, visited: Set<string> = new Set()): Set<string> => {
      if (visited.has(sid)) {
        errors.add("cycle");
        return new Set();
      }
      const entry = mapping.get(sid);
      if (!entry) return new Set();
      const nextVisited = new Set(visited);
      nextVisited.add(sid);
      const res = new Set<string>();
      for (const dep of entry.depends_on) {
        res.add(dep);
        for (const a of ancestors(dep, nextVisited)) res.add(a);
      }
      return res;
    };

    parsedSlots.forEach((slot, idx) => {
      const sid = slot.slot_id;
      const deps = slot.depends_on;
      if (deps.some((dep) => !mapping.has(dep))) errors.add("unknown_dependency");
      const priorIds = new Set(ids.slice(0, idx));
      if (deps.some((dep) => mapping.has(dep) && !priorIds.has(dep))) {
        errors.add("forward_reference");
      }

      const parents = ancestors(sid);
      parents.delete(sid);
      const sources: string[] = question ? [question] : [];
      if (evidenceContext) sources.push(evidenceContext);
      for (const ancSlot of parsedSlots.slice(0, idx)) {
        if (parents.has(ancSlot.slot_id)) {
          if (ancSlot.resolved_entity) sources.push(ancSlot.resolved_entity);
          if (ancSlot.surface_form) sources.push(ancSlot.surface_form);
          if (ancSlot.question_template) sources.push(ancSlot.question_template);
        }
      }

      const depBare = new Set(deps.map((d) => d.replace(/^\?+/, "")));
      const depQ = new Set(deps.map((d) => (d.startsWith("?") ? d : `?${d}`)));
      const depSet = new Set(deps);
      const qTmpl = slot.question_template;

      for (const ref of qTmpl.match(DECOMPOSE_REF_RE) ?? []) {
        if (!depQ.has(ref)) errors.add("unbound_reference");
      }
      for (const m of qTmpl.matchAll(braceRefRe)) {
        const bRef = m[1]!;
        if (!depSet.has(bRef) && !depBare.has(bRef.replace(/^\?+/, ""))) {
          errors.add("unbound_reference");
        }
      }

      let cleanedTmpl = qTmpl.replace(DECOMPOSE_REF_RE, " ");
      cleanedTmpl = cleanedTmpl.replace(braceRefRe, (whole, refName: string) =>
        depSet.has(refName) || depBare.has(refName.replace(/^\?+/, "")) ? " " : whole,
      );

      const sf = slot.surface_form;
      if (sf !== null && question) {
        const strippedSf = sf.replace(LEADING_STARTER_RE, "");
        if (!question.includes(sf) && !isSourced(sf, sources)) {
          const sfPhrases: string[] = [];
          for (const m of strippedSf.matchAll(DECOMPOSE_CAPITAL_RE)) sfPhrases.push(m[0]);
          for (const m of strippedSf.matchAll(DECOMPOSE_QUOTED_RE)) {
            for (let gi = 1; gi < m.length; gi++) {
              if (m[gi] !== undefined) {
                sfPhrases.push(m[gi]!);
                break;
              }
            }
          }
          if (sfPhrases.some((ph) => !isSourced(ph, sources))) {
            errors.add("provenance");
          }
        }
      }

      if (question && cleanedTmpl.trim()) {
        const hasCjkInSources = sources.some((s) => DECOMPOSE_CJK_RE.test(s));
        if (
          !DECOMPOSE_CJK_RE.test(question) &&
          DECOMPOSE_CJK_RE.test(cleanedTmpl) &&
          !hasCjkInSources
        ) {
          errors.add("language");
        }
        if (DECOMPOSE_CJK_RE.test(question) && !DECOMPOSE_CJK_RE.test(cleanedTmpl)) {
          errors.add("language");
        }
        const strippedTmpl = cleanedTmpl.replace(LEADING_STARTER_RE, "");
        const phrases: string[] = [];
        for (const m of strippedTmpl.matchAll(DECOMPOSE_CAPITAL_RE)) phrases.push(m[0]);
        for (const m of strippedTmpl.matchAll(DECOMPOSE_QUOTED_RE)) {
          for (let gi = 1; gi < m.length; gi++) {
            if (m[gi] !== undefined) {
              phrases.push(m[gi]!);
              break;
            }
          }
        }
        for (const phrase of phrases) {
          if (!isSourced(phrase, sources)) errors.add("provenance");
        }
      }
    });

    if (
      question &&
      parsedSlots.length >= 1 &&
      parsedSlots.length <= 4 &&
      !errors.has("slot_id") &&
      !errors.has("duplicate_slot")
    ) {
      const normIdMap = new Map<string, string>();
      for (const slot of parsedSlots) {
        const bare = slot.slot_id.replace(/^\?+/, "").replace(/-/g, "_");
        normIdMap.set(slot.slot_id, `?${bare}`);
      }
      if (new Set(normIdMap.values()).size === parsedSlots.length) {
        const adaptedSlots: DecomposeSlot[] = parsedSlots.map((slot) => {
          const normSid = normIdMap.get(slot.slot_id)!;
          const normDeps = slot.depends_on.map(
            (d) => normIdMap.get(d) ?? `?${d.replace(/^\?+/, "")}`,
          );
          const depSet = new Set(slot.depends_on);
          const depBare = new Set(slot.depends_on.map((d) => d.replace(/^\?+/, "")));
          let desc = slot.question_template.replace(braceRefRe, (whole, refName: string) =>
            depSet.has(refName) || depBare.has(refName.replace(/^\?+/, ""))
              ? normIdMap.get(refName) ?? `?${refName.replace(/^\?+/, "")}`
              : whole,
          );
          for (const refTok of desc.match(DECOMPOSE_REF_RE) ?? []) {
            const repl = normIdMap.get(refTok);
            if (repl) desc = desc.split(refTok).join(repl);
          }
          const sf = slot.surface_form;
          const spans = sf && question.includes(sf) && sf !== question ? [question, sf] : [question];
          return {
            slot_id: normSid,
            target_type: slot.expected_type,
            description: desc || "empty",
            depends_on: normDeps,
            question_spans: spans,
          };
        });
        const decErrors = validateDecomposeGraph(question, {
          action: adaptedSlots.length === 1 ? "single_slot" : "decompose",
          slots: adaptedSlots,
          terminal_slot: adaptedSlots[adaptedSlots.length - 1]!.slot_id,
        });
        for (const decErr of decErrors) {
          if (decErr === "terminal_slot" || decErr === "provenance" || decErr === "language") {
            continue;
          }
          errors.add(decErr);
        }
      }
    }

    const isValid = errors.size === 0;
    let readySlotIds: string[] = [];
    let activeSlotId: string | undefined;
    if (isValid) {
      readySlotIds = parsedSlots
        .filter(
          (slot) =>
            (slot.status === "pending" || slot.status === "active") &&
            slot.depends_on.every((dep) => mapping.get(dep)?.status === "resolved"),
        )
        .map((s) => s.slot_id);
      const activeSlots = parsedSlots.filter((s) => s.status === "active").map((s) => s.slot_id);
      const readyActive = activeSlots.filter((sid) => readySlotIds.includes(sid));
      if (readyActive.length > 0) activeSlotId = readyActive[0];
      else if (activeSlots.length > 0) activeSlotId = activeSlots[0];
      else if (readySlotIds.length > 0) activeSlotId = readySlotIds[0];
    }

    const resp: ValidateSlotGraphResponse = {
      valid: isValid,
      errors: Array.from(errors).sort(),
      ready_slot_ids: readySlotIds,
    };
    if (activeSlotId) {
      resp.active_slot_id = activeSlotId;
    }
    return resp;
  }

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  get isClosed(): boolean {
    return this.closed;
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    for (const snap of this.snapshots.values()) {
      snap.close();
    }
    this.snapshots.clear();
    this.activeSnapshotKey = null;
    this.sparseQueryCache.clear();
    this.wpShatterCache.clear();
    this.jevScoreCache.clear();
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
