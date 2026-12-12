#!/usr/bin/env node
/**
 * Stage W5 Flagship SOTA Evaluation Runner (`scripts/run-benchmark-eval.ts`)
 *
 * Supports two clean modes orthogonal to the underlying sparse scorer (`statistical_bm25_v1` vs
 * `neural_sparse_opensearch_v1`):
 *   - `--mode retrieval`: Pure M3 retrieval evaluation (`Metadata` + `LocalWindow` + real `SAG2`)
 *     across `musique` (150 clean SAG2 dev queries + Hop 1..4 Golden Chain recall),
 *     `wixqa` (`--wixqa-79` multi-article slice), and `enterpriserag_bench` (50k stratified dev
 *     corpus with `source_type` breakdown including Slack).
 *   - `--mode agent`: End-to-end flagship agent evaluation (`LEGACY_FLAGSHIP_CONFIG`:
 *     `SlotGraph` 0-Token FSM + `EntityWikiCard` + default live `JEV Semantic Verifier`) inside
 *     isolated `/tmp/ws_task_<hash>/` blind sandboxes, strictly locked to `split === "dev"`,
 *     followed by `executeRunCheck` (`jev-1.14.0`) + 3-Tier & Golden-Chain diagnostics.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";
import {
  NormalizedEvalQuerySchema,
  validateContract,
  type ConcurrentSearchRequest,
  type LexicalProfileId,
  type NormalizedEvalQuery,
} from "../src/contracts/core-schemas.ts";
import {
  createConfiguredModelRuntime,
  DEFAULT_AGENT_MODEL_ID,
  loadRuntimeSecret,
  OPENAI_COMPAT_DEFAULT_KEY_FILE,
  type GlmThinkingLevel,
} from "../src/llm/provider-setup.ts";
import {
  CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT,
  PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT,
} from "../src/harness/auxiliary-verifiers.ts";
import { formatBenchmarkQueryPrompt } from "../src/eval-metrics/benchmark-format-adapter.ts";
import { M3BridgeClient } from "../src/search/search-daemon-client.ts";
import { SqliteSpatialSnapshotStore } from "../src/storage/sqlite-spatial-snapshot.ts";
import {
  createRetrievalAgentSession,
  loadHarnessCandidateOverrides,
} from "../session-runner.ts";
import {
  buildEffectiveHarnessConfig,
  resolveRuntimeEnv,
} from "../src/harness/effective-config.ts";
import {
  buildPromptFingerprintBundle,
  type PromptSourceKind,
} from "../src/harness/prompt-fingerprint.ts";
import { PRODUCTION_AUTONOMOUS_CONFIG } from "../src/harness/runtime-config.ts";
import {
  computeExactMatchAndTokenF1,
  evaluateOutcomeAndFunnelGate,
  type JudgeTier,
} from "../eval/gates/a-gt-and-boolean-judge-gate.ts";
import { computeOfficialSotaMetrics } from "../src/eval-metrics/official-sota-metrics.ts";
import { executeRunCheck } from "../eval/gates/runner.ts";
import { installTransientProxyFetchRetry } from "./proxy-fetch-retry.ts";
import type {
  RecordedMessageSummary,
  RecordedQuerySession,
  RunCheckReport,
  RunManifest,
} from "../eval/gates/types.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(SKELETON_ROOT, "..");
const DEFAULT_VAR_DIR = resolveRuntimeEnv(process.env, REPO_ROOT).varDir;

const RETRIEVAL_BENCHMARKS = [
  "musique",
  "wixqa",
  "enterpriserag_bench",
  "longmemeval_v1",
  "herb",
  "qasper",
  "locomo",
  "memoryagentbench",
] as const;
const AGENT_BENCHMARKS = [
  "musique",
  "wixqa",
  "enterpriserag_bench",
  "longmemeval_v1",
  "longmemeval_s",
  "herb",
  "qasper",
  "locomo",
  "memoryagentbench",
] as const;

const QUESTION_STOPWORDS = new Set([
  "a", "an", "the", "what", "who", "whom", "whose", "which", "where", "when", "why", "how",
  "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "has", "have", "had",
  "can", "could", "will", "would", "should", "of", "in", "on", "at", "by", "for", "from", "to",
  "with", "about", "as", "into", "like", "through", "after", "over", "between", "out", "against",
  "during", "without", "before", "under", "around", "among", "and", "or", "but", "if", "then",
  "than", "that", "this", "these", "those", "there", "their", "they", "it", "its",
]);

function parseArgValue(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

function sanitizeFileId(id: string): string {
  return id.replace(/[^a-zA-Z0-9._-]/g, "_");
}

function round4(n: number): number {
  return Number(n.toFixed(4));
}

function round2(n: number): number {
  return Number(n.toFixed(2));
}

function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededShuffle<T>(items: T[], rng: () => number): T[] {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j]!, arr[i]!];
  }
  return arr;
}

function getQueryStratum(benchmark: string, q: NormalizedEvalQuery): string {
  if (benchmark === "longmemeval_s" || benchmark === "longmemeval_v1") {
    const qtype = q.sub_dataset ?? (q.gold_nuggets?.[0] ?? "unknown").split("|")[0]!;
    return q.is_unanswerable ? `${qtype}|abs` : qtype;
  }
  if (benchmark === "enterpriserag_bench") {
    if (q.is_unanswerable) return "unans";
    return q.gold_evidence.length > 0 ? "ans_ev" : "ans_no_ev";
  }
  if (benchmark === "musique") {
    if (q.is_unanswerable) return "unans";
    return `hop_${Math.max(1, q.question_decomposition?.length ?? q.gold_evidence.length)}`;
  }
  return q.sub_dataset ?? (q.is_unanswerable ? "unans" : "ans");
}

function sampleStratifiedQueries(
  benchmark: string,
  allQueries: NormalizedEvalQuery[],
  maxQueries: number,
  seed: number,
): NormalizedEvalQuery[] {
  if (maxQueries <= 0 || maxQueries >= allQueries.length) {
    return allQueries;
  }
  const rng = createMulberry32(
    seed ^ createHash("sha256").update(`w5:${benchmark}`).digest().readUInt32BE(0),
  );
  const groups = new Map<string, NormalizedEvalQuery[]>();
  for (const q of allQueries) {
    const key = getQueryStratum(benchmark, q);
    const list = groups.get(key) ?? [];
    list.push(q);
    groups.set(key, list);
  }
  const keys = [...groups.keys()].sort();
  const total = allQueries.length;
  const quotas = new Map<string, number>();
  const remainders: Array<{ key: string; rem: number }> = [];
  let assigned = 0;

  for (const k of keys) {
    const exact = (groups.get(k)!.length / total) * maxQueries;
    const base = Math.floor(exact);
    quotas.set(k, base);
    assigned += base;
    remainders.push({ key: k, rem: exact - base });
  }
  remainders.sort((a, b) => b.rem - a.rem || a.key.localeCompare(b.key));
  for (let i = 0; i < remainders.length && assigned < maxQueries; i += 1) {
    const k = remainders[i]!.key;
    quotas.set(k, (quotas.get(k) ?? 0) + 1);
    assigned += 1;
  }

  const picked: NormalizedEvalQuery[] = [];
  for (const k of keys) {
    const shuffled = seededShuffle(groups.get(k)!, rng);
    picked.push(...shuffled.slice(0, quotas.get(k) ?? 0));
  }
  return picked.slice(0, maxQueries);
}

type SplitMode = "dev" | "holdout" | "test" | "holdout+test" | "all";

function loadNormalizedQueries(
  varDir: string,
  benchmark: string,
  useWixqa79: boolean,
  requireDevOnly: boolean,
  includeAllSplits = false,
  splitMode: SplitMode = "dev",
): { queriesPath: string; queries: NormalizedEvalQuery[] } {
  if (benchmark === "locomo") {
    const manifestPath = path.join(varDir, "normalized_benchmarks", "locomo", "manifest.json");
    if (!fs.existsSync(manifestPath)) {
      throw new Error(
        `LoCoMo hard gate rejected missing manifest at ${manifestPath}. Run scripts/migrate-locomo-to-refined.ts first.`,
      );
    }
    const parsedManifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as {
      refined_clean?: unknown;
    };
    if (parsedManifest?.refined_clean !== true) {
      throw new Error(
        `LoCoMo hard gate rejected raw/uncleaned dataset at ${manifestPath} (refined_clean=${String(parsedManifest?.refined_clean)}). Run scripts/migrate-locomo-to-refined.ts first — raw noisy locomo10.json is permanently disallowed.`,
      );
    }
  }
  const effectiveSplit: SplitMode = includeAllSplits ? "all" : splitMode;
  let fileNames: string[];
  if (benchmark === "wixqa" && useWixqa79) {
    fileNames = ["queries.wixqa_79.normalized.jsonl"];
  } else if (effectiveSplit === "dev") {
    fileNames = ["queries.dev.normalized.jsonl"];
  } else if (effectiveSplit === "holdout") {
    fileNames = ["queries.holdout.normalized.jsonl"];
  } else if (effectiveSplit === "test") {
    fileNames = ["queries.test.normalized.jsonl"];
  } else if (effectiveSplit === "holdout+test") {
    fileNames = ["queries.holdout.normalized.jsonl", "queries.test.normalized.jsonl"];
  } else {
    fileNames = [
      "queries.dev.normalized.jsonl",
      "queries.holdout.normalized.jsonl",
      "queries.test.normalized.jsonl",
    ];
  }
  const paths = fileNames.map((f) => path.join(varDir, "normalized_benchmarks", benchmark, f));
  const queriesPath = paths[0]!;
  const all: NormalizedEvalQuery[] = [];
  const usedPaths: string[] = [];
  for (const p of paths) {
    if (!fs.existsSync(p)) {
      if (effectiveSplit === "all") continue;
      throw new Error(`Normalized queries file missing: ${p}`);
    }
    usedPaths.push(p);
    const rows = fs
      .readFileSync(p, "utf-8")
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .map((line) => {
        const q = JSON.parse(line) as NormalizedEvalQuery;
        if (!validateContract(NormalizedEvalQuerySchema, q)) {
          throw new Error(`Invalid NormalizedEvalQuery in ${p}: ${String((q as { query_id?: unknown }).query_id)}`);
        }
        return q;
      });
    all.push(...rows);
  }
  let queries = all;
  if (effectiveSplit === "dev") {
    queries = requireDevOnly ? all.filter((q) => q.split === "dev") : all;
  } else if (effectiveSplit === "holdout") {
    queries = all.filter((q) => q.split === "holdout");
  } else if (effectiveSplit === "test") {
    queries = all.filter((q) => q.split === "test");
  } else if (effectiveSplit === "holdout+test") {
    queries = all.filter((q) => q.split === "holdout" || q.split === "test");
  }
  if (queries.length === 0) {
    throw new Error(
      `Zero queries loaded from ${usedPaths.join(",") || queriesPath} (split=${effectiveSplit}, requireDevOnly=${String(requireDevOnly)})`,
    );
  }
  return { queriesPath: usedPaths.length > 1 ? usedPaths.join(",") : (usedPaths[0] ?? queriesPath), queries };
}

function parseSnapshotDirMap(raw: string | undefined): Map<string, string> {
  const out = new Map<string, string>();
  if (!raw) return out;
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf("=");
    if (eq <= 0 || eq >= trimmed.length - 1) {
      throw new Error(`Invalid --snapshot-dir-map entry '${trimmed}'. Expected <bench>=<path>.`);
    }
    const bench = trimmed.slice(0, eq).trim();
    const dir = path.resolve(process.cwd(), trimmed.slice(eq + 1).trim());
    out.set(bench, dir);
  }
  return out;
}

function loadQueryIdsSelection(filePath: string | undefined, benchmark: string): string[] | undefined {
  if (!filePath) return undefined;
  const resolved = path.resolve(process.cwd(), filePath);
  if (!fs.existsSync(resolved)) {
    throw new Error(`--query-ids-file not found: ${resolved}`);
  }
  const raw = fs.readFileSync(resolved, "utf-8").trim();
  if (!raw) return [];
  if (raw.startsWith("{")) {
    const obj = JSON.parse(raw) as Record<string, unknown>;
    const candidate = obj[benchmark] ?? obj.default ?? obj.queries;
    return Array.isArray(candidate) ? candidate.map((x) => String(x).trim()).filter(Boolean) : undefined;
  }
  if (raw.startsWith("[")) {
    const arr = JSON.parse(raw) as unknown[];
    return arr.map((x) => String(x).trim()).filter(Boolean);
  }
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith("#"));
}

function loadSag2DocIds(varDir: string): string[] | undefined {
  const sag2Path = path.join(varDir, "normalized_benchmarks", "musique", "sag2_corpus_doc_ids.json");
  if (!fs.existsSync(sag2Path)) return undefined;
  const parsed = JSON.parse(fs.readFileSync(sag2Path, "utf-8")) as string[];
  return Array.isArray(parsed) && parsed.length > 0 ? parsed : undefined;
}

function loadHaystackMap(varDir: string): Record<string, Record<string, string[]>> {
  const out: Record<string, Record<string, string[]>> = {};
  for (const b of ["longmemeval_s", "longmemeval_v1"] as const) {
    const haystackPath = path.join(varDir, "normalized_benchmarks", b, "haystack_doc_ids.json");
    if (fs.existsSync(haystackPath)) {
      out[b] = JSON.parse(fs.readFileSync(haystackPath, "utf-8")) as Record<string, string[]>;
    }
  }
  return out;
}

function resolveImplicitScopeForQuery(params: {
  benchmark: string;
  query: NormalizedEvalQuery;
  sag2DocIds?: string[];
  haystackMap?: Record<string, Record<string, string[]>>;
}): string[] | undefined {
  const { benchmark, query, sag2DocIds, haystackMap } = params;
  if (query.scoped_doc_ids && query.scoped_doc_ids.length > 0) {
    return query.scoped_doc_ids;
  }
  if (benchmark === "musique" && !query.is_unanswerable && sag2DocIds) {
    return sag2DocIds;
  }
  if ((benchmark === "longmemeval_s" || benchmark === "longmemeval_v1") && haystackMap?.[benchmark]?.[query.query_id]) {
    return haystackMap[benchmark]![query.query_id];
  }
  return undefined;
}

function extractSalientAnchors(question: string): { anchors: string[]; contentWords: string[] } {
  const anchors: string[] = [];
  const pushAnchor = (raw: string) => {
    const cleaned = raw.trim().replace(/^[,\s?.:;!]+|[,\s?.:;!]+$/g, "");
    if (cleaned.length < 3 || QUESTION_STOPWORDS.has(cleaned.toLowerCase())) return;
    if (!anchors.some((a) => a.toLowerCase() === cleaned.toLowerCase())) {
      anchors.push(cleaned);
    }
  };
  for (const m of question.matchAll(/"([^"\n]{2,64})"|'([^'\n]{2,64})'/g)) {
    pushAnchor(m[1] ?? m[2] ?? "");
  }
  for (const m of question.matchAll(/\b(?:[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,}){0,3})\b/g)) {
    const words = m[0].split(/\s+/);
    while (words.length > 0 && QUESTION_STOPWORDS.has(words[0]!.toLowerCase())) {
      words.shift();
    }
    if (words.length > 0) pushAnchor(words.join(" "));
  }
  for (const m of question.matchAll(/\b[A-Za-z]+[-_][A-Za-z0-9_-]+\b|\b[A-Z]{2,}[0-9]{1,}\b|\b(?:19|20)\d{2}\b/g)) {
    pushAnchor(m[0]);
  }
  const contentWords = question
    .replace(/[?"'(),:;!]/g, " ")
    .split(/\s+/)
    .map((w) => w.trim())
    .filter((w) => w.length >= 2 && !QUESTION_STOPWORDS.has(w.toLowerCase()));
  return { anchors, contentWords };
}

function buildFlagshipRetrievalRequest(
  question: string,
  scopeDocIds?: string[],
  opts?: { cleanSingleQueryPool?: boolean },
): ConcurrentSearchRequest {
  if (opts?.cleanSingleQueryPool) {
    return {
      ...(scopeDocIds && scopeDocIds.length > 0
        ? {
            hard_scope_filter: {
              doc_ids: scopeDocIds,
              include_missing_metadata: true,
            },
          }
        : {}),
      sub_queries: [
        {
          qi_id: "q0",
          target_slot_id: "?q0_root",
          qi_text: question,
          conditions: [
            {
              condition_id: "c_q0",
              strictness_tier: "MODERATE",
              lexical_chunk_query: question,
            },
          ],
          top_k_per_condition: 100,
        },
      ],
      multi_qi_merge_policy: "RRF_WITH_PER_QI_QUOTA",
      enable_entity_expansion: true,
    };
  }
  const { anchors, contentWords } = extractSalientAnchors(question);
  const subQueries: ConcurrentSearchRequest["sub_queries"] = [
    {
      qi_id: "q0",
      target_slot_id: "?q0_root",
      qi_text: question,
      conditions: [
        {
          condition_id: "c_q0",
          strictness_tier: "MODERATE",
          lexical_chunk_query: question,
        },
      ],
      top_k_per_condition: 20,
    },
  ];

  if (anchors.length > 0) {
    const primary = anchors[0]!;
    const q1Text = [primary, ...contentWords.slice(0, 4)].join(" ");
    subQueries.push({
      qi_id: "q1_anchor",
      target_slot_id: "?slot_entity_1",
      qi_text: q1Text,
      conditions: [
        {
          condition_id: "c_q1",
          strictness_tier: "MODERATE",
          lexical_chunk_query: q1Text,
          ...(primary.length >= 4 ? { ripgrep_pattern: primary } : {}),
        },
      ],
      top_k_per_condition: 20,
    });
  }

  if (anchors.length >= 2) {
    const a1 = anchors[0]!;
    const a2 = anchors[1]!;
    // Additive LocalWindow SECTION co-occurrence boost when >=2 distinct anchors exist
    subQueries.push({
      qi_id: "q_local_window",
      target_slot_id: "?slot_cooccur",
      qi_text: `${a1} ${a2}`,
      conditions: [
        {
          condition_id: "c_win",
          strictness_tier: "MODERATE",
          lexical_chunk_query: `${a1} ${a2}`,
          active_hop_window_logic: {
            window_unit: "SECTION",
            must_cooccur_all: [a1, a2],
            require_ordered_sequence: false,
          },
        },
      ],
      top_k_per_condition: 15,
    });
  } else if (contentWords.length >= 4) {
    const half = Math.ceil(contentWords.length / 2);
    subQueries.push({
      qi_id: "q1_clause",
      target_slot_id: "?slot_clause",
      qi_text: contentWords.slice(0, half).join(" "),
      conditions: [
        {
          condition_id: "c_clause",
          strictness_tier: "MODERATE",
          lexical_chunk_query: contentWords.slice(0, half).join(" "),
        },
      ],
      top_k_per_condition: 20,
    });
  }

  return {
    ...(scopeDocIds && scopeDocIds.length > 0
      ? {
          hard_scope_filter: {
            doc_ids: scopeDocIds,
            include_missing_metadata: true,
          },
        }
      : {}),
    sub_queries: subQueries,
    multi_qi_merge_policy: "RRF_WITH_PER_QI_QUOTA",
    enable_entity_expansion: true,
  };
}

function loadDocSourceTypes(snapshotDir: string): Map<string, string> {
  const dbPath = path.join(snapshotDir, "spatial.sqlite");
  const map = new Map<string, string>();
  if (!fs.existsSync(dbPath)) return map;
  const db = new DatabaseSync(dbPath, { readOnly: true });
  try {
    const rows = db
      .prepare("SELECT doc_id, COALESCE(json_extract(native_metadata_json, '$.source_type'), doc_type, 'unknown') AS st FROM documents")
      .all() as Array<{ doc_id: string; st: string | null }>;
    for (const r of rows) {
      map.set(r.doc_id, r.st || "unknown");
    }
  } finally {
    db.close();
  }
  return map;
}

interface RetrievalSliceMetrics {
  label: string;
  query_count: number;
  recall_at_5: number;
  recall_at_10: number;
  recall_at_20: number;
  all_gold_hit_at_10: number;
  all_gold_hit_at_20: number;
  mrr_at_10: number;
  ndcg_at_10: number;
  sag2_activated_rate: number;
  avg_expanded_terms: number;
  avg_local_window_hits: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  per_hop_recall_at_10?: Record<string, { total: number; hit: number; recall: number }>;
  per_hop_recall_at_20?: Record<string, { total: number; hit: number; recall: number }>;
  by_hop_depth_r10?: Record<string, { queries: number; recall_at_10: number; all_gold_hit_at_10: number }>;
  by_source_type_r10?: Record<string, { targets: number; hit_at_10: number; recall_at_10: number; hit_at_20: number; recall_at_20: number }>;
}

interface PerQueryRetrievalEval {
  query: NormalizedEvalQuery;
  requiredDocIds: string[];
  topDocs: string[];
  sag2Used: boolean;
  expandedTermsCount: number;
  localWindowHits: number;
  latencyMs: number;
}

function aggregateRetrievalMetrics(
  label: string,
  items: PerQueryRetrievalEval[],
  docSourceTypes?: Map<string, string>,
): RetrievalSliceMetrics {
  const n = Math.max(1, items.length);
  let r5 = 0;
  let r10 = 0;
  let r20 = 0;
  let all10 = 0;
  let all20 = 0;
  let mrr10 = 0;
  let ndcg10 = 0;
  let sag2Count = 0;
  let expTermsSum = 0;
  let winHitsSum = 0;
  const latencies: number[] = [];

  const hopR10 = new Map<number, { total: number; hit: number }>();
  const hopR20 = new Map<number, { total: number; hit: number }>();
  const depthAgg = new Map<number, { queries: number; r10Sum: number; all10Sum: number }>();
  const sourceAgg = new Map<string, { targets: number; h10: number; h20: number }>();

  for (const item of items) {
    const gold = item.requiredDocIds;
    const goldSet = new Set(gold);
    const d5 = new Set(item.topDocs.slice(0, 5));
    const d10 = new Set(item.topDocs.slice(0, 10));
    const d20 = new Set(item.topDocs.slice(0, 20));

    let h5 = 0;
    let h10 = 0;
    let h20 = 0;
    for (const g of goldSet) {
      if (d5.has(g)) h5 += 1;
      if (d10.has(g)) h10 += 1;
      if (d20.has(g)) h20 += 1;
    }
    const gLen = Math.max(1, goldSet.size);
    const qR10 = h10 / gLen;
    r5 += h5 / gLen;
    r10 += qR10;
    r20 += h20 / gLen;
    if (h10 === goldSet.size && goldSet.size > 0) all10 += 1;
    if (h20 === goldSet.size && goldSet.size > 0) all20 += 1;

    let qMrr = 0;
    let dcg = 0;
    for (let i = 0; i < Math.min(10, item.topDocs.length); i += 1) {
      if (goldSet.has(item.topDocs[i]!)) {
        if (qMrr === 0) qMrr = 1 / (i + 1);
        dcg += 1 / Math.log2(i + 2);
      }
    }
    let idcg = 0;
    for (let i = 0; i < Math.min(10, goldSet.size); i += 1) {
      idcg += 1 / Math.log2(i + 2);
    }
    mrr10 += qMrr;
    ndcg10 += idcg > 0 ? dcg / idcg : 0;

    if (item.sag2Used) sag2Count += 1;
    expTermsSum += item.expandedTermsCount;
    winHitsSum += item.localWindowHits;
    latencies.push(item.latencyMs);

    // Per-hop recall (MuSiQue golden chain)
    if (item.query.benchmark_id === "musique") {
      const chain = item.requiredDocIds;
      chain.forEach((docId, idx) => {
        const hopNum = idx + 1;
        const c10 = hopR10.get(hopNum) ?? { total: 0, hit: 0 };
        c10.total += 1;
        if (d10.has(docId)) c10.hit += 1;
        hopR10.set(hopNum, c10);

        const c20 = hopR20.get(hopNum) ?? { total: 0, hit: 0 };
        c20.total += 1;
        if (d20.has(docId)) c20.hit += 1;
        hopR20.set(hopNum, c20);
      });
      const depth = item.query.question_decomposition?.length ?? chain.length;
      const dEntry = depthAgg.get(depth) ?? { queries: 0, r10Sum: 0, all10Sum: 0 };
      dEntry.queries += 1;
      dEntry.r10Sum += qR10;
      dEntry.all10Sum += h10 === goldSet.size && goldSet.size > 0 ? 1 : 0;
      depthAgg.set(depth, dEntry);
    }

    // Per-source_type breakdown (EnterpriseRAG)
    if (docSourceTypes) {
      for (const docId of goldSet) {
        const src = docSourceTypes.get(docId) ?? "unknown";
        const sEntry = sourceAgg.get(src) ?? { targets: 0, h10: 0, h20: 0 };
        sEntry.targets += 1;
        if (d10.has(docId)) sEntry.h10 += 1;
        if (d20.has(docId)) sEntry.h20 += 1;
        sourceAgg.set(src, sEntry);
      }
    }
  }

  const sortedLat = [...latencies].sort((a, b) => a - b);
  const pct = (p: number) =>
    sortedLat.length === 0
      ? 0
      : round2(sortedLat[Math.min(sortedLat.length - 1, Math.max(0, Math.ceil((p / 100) * sortedLat.length) - 1))]!);

  const perHopR10Obj: Record<string, { total: number; hit: number; recall: number }> = {};
  for (const [k, v] of [...hopR10.entries()].sort((a, b) => a[0] - b[0])) {
    perHopR10Obj[`hop_${k}`] = { total: v.total, hit: v.hit, recall: round4(v.hit / Math.max(1, v.total)) };
  }
  const perHopR20Obj: Record<string, { total: number; hit: number; recall: number }> = {};
  for (const [k, v] of [...hopR20.entries()].sort((a, b) => a[0] - b[0])) {
    perHopR20Obj[`hop_${k}`] = { total: v.total, hit: v.hit, recall: round4(v.hit / Math.max(1, v.total)) };
  }
  const byDepthObj: Record<string, { queries: number; recall_at_10: number; all_gold_hit_at_10: number }> = {};
  for (const [k, v] of [...depthAgg.entries()].sort((a, b) => a[0] - b[0])) {
    byDepthObj[`${k}_hop`] = {
      queries: v.queries,
      recall_at_10: round4(v.r10Sum / Math.max(1, v.queries)),
      all_gold_hit_at_10: round4(v.all10Sum / Math.max(1, v.queries)),
    };
  }
  const bySourceObj: Record<string, { targets: number; hit_at_10: number; recall_at_10: number; hit_at_20: number; recall_at_20: number }> = {};
  for (const [k, v] of [...sourceAgg.entries()].sort((a, b) => b[1].targets - a[1].targets)) {
    bySourceObj[k] = {
      targets: v.targets,
      hit_at_10: v.h10,
      recall_at_10: round4(v.h10 / Math.max(1, v.targets)),
      hit_at_20: v.h20,
      recall_at_20: round4(v.h20 / Math.max(1, v.targets)),
    };
  }

  return {
    label,
    query_count: items.length,
    recall_at_5: round4(r5 / n),
    recall_at_10: round4(r10 / n),
    recall_at_20: round4(r20 / n),
    all_gold_hit_at_10: round4(all10 / n),
    all_gold_hit_at_20: round4(all20 / n),
    mrr_at_10: round4(mrr10 / n),
    ndcg_at_10: round4(ndcg10 / n),
    sag2_activated_rate: round4(sag2Count / n),
    avg_expanded_terms: round2(expTermsSum / n),
    avg_local_window_hits: round2(winHitsSum / n),
    latency_p50_ms: pct(50),
    latency_p95_ms: pct(95),
    ...(Object.keys(perHopR10Obj).length > 0 ? { per_hop_recall_at_10: perHopR10Obj } : {}),
    ...(Object.keys(perHopR20Obj).length > 0 ? { per_hop_recall_at_20: perHopR20Obj } : {}),
    ...(Object.keys(byDepthObj).length > 0 ? { by_hop_depth_r10: byDepthObj } : {}),
    ...(Object.keys(bySourceObj).length > 0 ? { by_source_type_r10: bySourceObj } : {}),
  };
}

async function runRetrievalMode(params: {
  varDir: string;
  benchmarks: string[];
  useWixqa79: boolean;
  devOnly: boolean;
  includeAllSplits: boolean;
  lexicalProfile: LexicalProfileId;
  enableJevRerank: boolean;
  enableSag2: boolean;
  sag2MaxHops: number;
  outRoot: string;
  snapshotDirMap?: Map<string, string>;
}): Promise<void> {
  const {
    varDir,
    benchmarks,
    useWixqa79,
    devOnly,
    includeAllSplits,
    lexicalProfile,
    enableJevRerank,
    enableSag2,
    sag2MaxHops,
    outRoot,
    snapshotDirMap,
  } = params;
  const sag2DocIds = loadSag2DocIds(varDir);
  const haystackMap = loadHaystackMap(varDir);
  const openSparse =
    lexicalProfile === "neural_sparse_opensearch_v1" || lexicalProfile === "adaptive_hybrid";
  const allReports: Record<string, unknown> = {};

  for (const benchmark of benchmarks) {
    const benchKey = benchmark === "wixqa" && useWixqa79 ? "wixqa_79" : benchmark;
    const snapshotDir =
      snapshotDirMap?.get(benchKey) ??
      snapshotDirMap?.get(benchmark) ??
      path.join(varDir, "snapshots", benchmark, "current");
    const requireDevOnly = includeAllSplits
      ? false
      : benchmark === "wixqa" && useWixqa79
        ? devOnly
        : true;
    const { queriesPath, queries } = loadNormalizedQueries(
      varDir,
      benchmark,
      useWixqa79,
      requireDevOnly,
      includeAllSplits,
    );
    const targetQueries = queries.filter(
      (q) => !q.is_unanswerable && q.gold_evidence.some((e) => e.required_for_full_recall !== false),
    );
    if (targetQueries.length === 0) {
      console.log(`[w5-retrieval] skipping ${benchmark}: 0 gold-bearing queries`);
      continue;
    }

    const docSourceTypes =
      benchmark === "enterpriserag_bench" || benchmark === "herb"
        ? loadDocSourceTypes(snapshotDir)
        : undefined;
    const m3Client = new M3BridgeClient({
      repoRoot: REPO_ROOT,
      env: { ...process.env, AR_JEV_CACHE: "read_write" },
      defaultTimeoutsMs: { open_snapshot: 120_000, multi_condition_search: 180_000 },
    });

    const evalRows: PerQueryRetrievalEval[] = [];
    try {
      await m3Client.openSnapshot({ snapshot_dir: snapshotDir, open_sparse: openSparse });
      for (const q of targetQueries) {
        const requiredDocIds = [
          ...new Set(
            q.gold_evidence.filter((e) => e.required_for_full_recall !== false).map((e) => e.doc_id),
          ),
        ];
        const scopeIds = resolveImplicitScopeForQuery({
          benchmark,
          query: q,
          sag2DocIds,
          haystackMap,
        });
        const req = buildFlagshipRetrievalRequest(q.question, scopeIds, {
          cleanSingleQueryPool: enableJevRerank && enableSag2,
        });
        const t0 = Date.now();
        const rpcRes = await m3Client.multiConditionSearch({
          ...req,
          snapshot_dir: snapshotDir,
          profile: lexicalProfile,
          top_k: 20,
          per_qi_quota: 2,
          original_query: q.question,
          enable_jev_rerank: enableJevRerank,
          ...(enableJevRerank ? { jev_top_k: 100 } : {}),
          enable_sag2: enableSag2,
          sag2_max_hops: sag2MaxHops,
        });
        const latencyMs = Date.now() - t0;

        const seenDocs = new Set<string>();
        const topDocs: string[] = [];
        for (const hit of rpcRes.results) {
          if (!seenDocs.has(hit.doc_id)) {
            seenDocs.add(hit.doc_id);
            topDocs.push(hit.doc_id);
          }
        }
        const diag = (rpcRes.diagnostics ?? {}) as Record<string, unknown>;
        const sag2Used = Boolean(rpcRes.sag2_used ?? diag.sag2_used);
        const expandedTerms = Array.isArray(rpcRes.expanded_terms)
          ? rpcRes.expanded_terms
          : Array.isArray(diag.expanded_terms)
            ? diag.expanded_terms
            : [];
        const localWinHits = Number(rpcRes.local_window_hits ?? diag.local_window_hits ?? 0);

        evalRows.push({
          query: q,
          requiredDocIds,
          topDocs,
          sag2Used,
          expandedTermsCount: expandedTerms.length,
          localWindowHits: localWinHits,
          latencyMs,
        });
      }
    } finally {
      await m3Client.close();
    }

    const slices: RetrievalSliceMetrics[] = [
      aggregateRetrievalMetrics(`${benchmark}:${lexicalProfile}:all`, evalRows, docSourceTypes),
    ];
    if (benchmark === "wixqa") {
      const devSlice = evalRows.filter((r) => r.query.split === "dev");
      if (devSlice.length > 0 && devSlice.length < evalRows.length) {
        slices.push(aggregateRetrievalMetrics(`wixqa:${lexicalProfile}:dev_only`, devSlice));
      }
      const expSlice = evalRows.filter((r) => r.query.sub_dataset === "wixqa_expertwritten");
      const simSlice = evalRows.filter((r) => r.query.sub_dataset === "wixqa_simulated");
      if (expSlice.length > 0) slices.push(aggregateRetrievalMetrics(`wixqa:${lexicalProfile}:expertwritten`, expSlice));
      if (simSlice.length > 0) slices.push(aggregateRetrievalMetrics(`wixqa:${lexicalProfile}:simulated`, simSlice));
    }

    const reportKey = benchmark === "wixqa" && useWixqa79 ? "wixqa_79" : benchmark;
    allReports[reportKey] = {
      queries_path: queriesPath,
      snapshot_dir: snapshotDir,
      lexical_profile: lexicalProfile,
      enable_jev_rerank: enableJevRerank,
      enable_sag2: enableSag2,
      sag2_max_hops: sag2MaxHops,
      slices,
    };
    const primary = slices[0]!;
    console.log(
      `[w5-retrieval] ${reportKey} (${lexicalProfile}${enableJevRerank ? "+JEV_SAG2" : ""}) n=${primary.query_count} R@5=${primary.recall_at_5} R@10=${primary.recall_at_10} R@20=${primary.recall_at_20} All@10=${primary.all_gold_hit_at_10} MRR@10=${primary.mrr_at_10} sag2=${primary.sag2_activated_rate} exp=${primary.avg_expanded_terms} win=${primary.avg_local_window_hits}`,
    );
  }

  const outSuffix = enableJevRerank ? `${lexicalProfile}_jev_sag2` : lexicalProfile;
  const outFile = path.join(outRoot, `retrieval_summary_${outSuffix}.json`);
  let mergedBenchmarks: Record<string, unknown> = {};
  if (fs.existsSync(outFile)) {
    try {
      const prev = JSON.parse(fs.readFileSync(outFile, "utf-8")) as {
        benchmarks?: Record<string, unknown>;
      };
      if (prev.benchmarks && typeof prev.benchmarks === "object") {
        mergedBenchmarks = { ...prev.benchmarks };
      }
    } catch {
      // Ignore corrupted previous summary and rewrite cleanly
    }
  }
  mergedBenchmarks = { ...mergedBenchmarks, ...allReports };
  fs.writeFileSync(
    outFile,
    JSON.stringify(
      {
        schema_version: "1.5.0",
        mode: "retrieval",
        lexical_profile: lexicalProfile,
        created_at: new Date().toISOString(),
        benchmarks: mergedBenchmarks,
      },
      null,
      2,
    ),
    "utf-8",
  );
  console.log(`[w5-retrieval] saved report -> ${outFile}`);
}

export function summarizeSessionMessages(messages: readonly unknown[]): {
  summaries: RecordedMessageSummary[];
  fallbackAssistantText: string;
  lastAssistantError?: string;
} {
  const summaries: RecordedMessageSummary[] = [];
  let lastToolFreeAssistantText = "";
  let lastAnyAssistantText = "";
  let lastAssistantError: string | undefined;
  for (const raw of messages) {
    if (!raw || typeof raw !== "object") continue;
    const msg = raw as Record<string, unknown>;
    const role = String(msg.role ?? "unknown");
    if (role === "assistant") {
      if (msg.stopReason === "error") {
        const errStr =
          typeof msg.errorMessage === "string" && msg.errorMessage.trim()
            ? msg.errorMessage.trim()
            : "assistant_stop_reason_error";
        lastAssistantError = errStr;
      }
      const content = Array.isArray(msg.content) ? (msg.content as Array<Record<string, unknown>>) : [];
      const texts: string[] = [];
      const toolCalls: NonNullable<RecordedMessageSummary["toolCalls"]> = [];
      for (const blk of content) {
        if (blk.type === "text" && typeof blk.text === "string") {
          texts.push(blk.text);
        } else if (blk.type === "toolCall") {
          const args = (blk.arguments && typeof blk.arguments === "object"
            ? (blk.arguments as Record<string, unknown>)
            : {}) as Record<string, unknown>;
          toolCalls.push({
            id: String(blk.id ?? ""),
            name: String(blk.name ?? ""),
            ...(typeof args.doc_id === "string" ? { docId: args.doc_id } : {}),
            ...(typeof args.action === "string" ? { action: args.action } : {}),
          });
        }
      }
      const joined = texts.join("\n").trim();
      if (joined) {
        lastAnyAssistantText = joined;
        if (toolCalls.length === 0) {
          lastToolFreeAssistantText = joined;
        }
      }
      summaries.push({
        role,
        ...(joined ? { textPreview: joined.slice(0, 600) } : {}),
        ...(toolCalls.length > 0 ? { toolCalls } : {}),
      });
    } else if (role === "toolResult") {
      const content = Array.isArray(msg.content) ? (msg.content as Array<Record<string, unknown>>) : [];
      const joined = content
        .filter((b) => b.type === "text" && typeof b.text === "string")
        .map((b) => String(b.text))
        .join("\n")
        .trim();
      const details = (msg.details && typeof msg.details === "object"
        ? (msg.details as Record<string, unknown>)
        : {}) as Record<string, unknown>;
      const retrievedDocids = Array.isArray(details.retrievedDocids)
        ? details.retrievedDocids.map((d) => String(d))
        : [];
      const receipts = Array.isArray(details.receipts)
        ? details.receipts
            .map((r) => (r && typeof r === "object" ? String((r as { receipt_id?: unknown }).receipt_id ?? "") : ""))
            .filter(Boolean)
        : [];
      summaries.push({
        role,
        toolResult: {
          toolCallId: String(msg.toolCallId ?? ""),
          toolName: String(msg.toolName ?? ""),
          isError: Boolean(msg.isError),
          retrievedDocids,
          receiptIds: receipts,
          ...(joined ? { textPreview: joined.slice(0, 300) } : {}),
        },
      });
    } else {
      const text = typeof msg.content === "string" ? msg.content : "";
      summaries.push({
        role,
        ...(text ? { textPreview: text.slice(0, 300) } : {}),
      });
    }
  }
  return {
    summaries,
    fallbackAssistantText: lastToolFreeAssistantText || lastAnyAssistantText,
    ...(lastAssistantError ? { lastAssistantError } : {}),
  };
}

let cachedSecretProbes: string[] | undefined;

function tryLoadSecretValue(spec: Parameters<typeof loadRuntimeSecret>[0]): string | undefined {
  try {
    return loadRuntimeSecret(spec).value;
  } catch {
    return undefined;
  }
}

function getRuntimeSecretProbes(): string[] {
  if (cachedSecretProbes) return cachedSecretProbes;
  const rawCandidates: Array<string | undefined> = [
    tryLoadSecretValue({
      label: "OpenAI-Compatible LLM",
      envValueVar: "AR_OPENAI_API_KEY",
      envFileVar: "AR_OPENAI_KEY_FILE",
      defaultRelPath: OPENAI_COMPAT_DEFAULT_KEY_FILE,
      repoRoot: REPO_ROOT,
    }),
    tryLoadSecretValue({
      label: "GLM-5.3",
      envValueVar: "AR_GLM_API_KEY",
      envFileVar: "AR_GLM_KEY_FILE",
      defaultRelPath: "",
      repoRoot: REPO_ROOT,
    }),
    tryLoadSecretValue({
      label: "JEV-1.14.0",
      envValueVar: "TYPESAFE_API_KEY",
      envFileVar: "AR_JEV_KEY_FILE",
      defaultRelPath: "",
      repoRoot: REPO_ROOT,
    }),
    tryLoadSecretValue({
      label: "DeepSeek",
      envValueVar: "DEEPSEEK_API_KEY",
      envFileVar: "AR_DEEPSEEK_KEY_FILE",
      defaultRelPath: "",
      repoRoot: REPO_ROOT,
    }),
    process.env.OPENAI_API_KEY,
    process.env.ANTHROPIC_API_KEY,
    process.env.ZHIPU_API_KEY,
  ];
  const probes = new Set<string>();
  for (const raw of rawCandidates) {
    const trimmed = raw?.trim();
    if (!trimmed || trimmed.length < 8) continue;
    probes.add(trimmed);
    if (trimmed.length >= 16) {
      probes.add(trimmed.slice(0, 12));
    }
  }
  cachedSecretProbes = [...probes];
  return cachedSecretProbes;
}

export function assertNoLeakageInSession(
  session: RecordedQuerySession,
  extraSecretProbes: string[] = [],
): void {
  const inspectPayload = JSON.stringify({
    final_answer_text: session.final_answer_text,
    messages_summary: session.messages_summary,
    error_message: session.error_message,
  });
  for (const probe of [...getRuntimeSecretProbes(), ...extraSecretProbes]) {
    if (probe.length >= 8 && inspectPayload.includes(probe)) {
      throw new Error(`Potential secret token pattern detected in session ${session.query_id}`);
    }
  }
  if (/\b(?:api_key\.txt|openai_api_key\.txt|anthropic_api_key\.txt|\.env\.local)\b/i.test(inspectPayload)) {
    throw new Error(`Potential secret token pattern detected in session ${session.query_id}`);
  }
  if (
    session.error_message &&
    /(?:x-api-key\s*[:=]|Authorization:\s*Bearer\s+[A-Za-z0-9._-]{12,})/i.test(
      session.error_message,
    )
  ) {
    throw new Error(`Potential secret token pattern detected in session ${session.query_id}`);
  }
}

function isQuotaWindowExhaustedError(msg: string): boolean {
  return /\b1308\b|5\s*小时的使用上限/.test(msg);
}

function isTransientError(msg: string): boolean {
  return (
    !isQuotaWindowExhaustedError(msg) &&
    /429|1302|1305|1210|500|502|503|504|ECONNRESET|ETIMEDOUT|fetch failed|rate limit|timeout|invalid_request_error|bad gateway|internal error|moderation_unavailable|安全审核未能完成/i.test(
      msg,
    )
  );
}

async function runSingleAgentQuery(params: {
  benchmark: string;
  lexicalProfile: LexicalProfileId;
  query: NormalizedEvalQuery;
  snapshotDir: string;
  workerStore: SqliteSpatialSnapshotStore;
  m3Client: M3BridgeClient;
  modelRuntime: Awaited<ReturnType<typeof createConfiguredModelRuntime>>["runtime"];
  glmModel: NonNullable<Awaited<ReturnType<typeof createConfiguredModelRuntime>>["glmModel"]>;
  jevModel: NonNullable<Awaited<ReturnType<typeof createConfiguredModelRuntime>>["jevModel"]>;
  thinkingLevel: GlmThinkingLevel;
  implicitDocIdScope?: string[];
  wallClockMs: number;
  workerIdx: number;
  enableJevRerank: boolean;
  enableSag2: boolean;
  sag2MaxHops: number;
  disableLocalWindow: boolean;
  useLegacyFlagshipW5: boolean;
  inlinePreviewK: number;
  readBatchSize?: number;
  answerableOnly?: boolean;
}): Promise<RecordedQuerySession> {
  const {
    benchmark,
    lexicalProfile,
    query,
    snapshotDir,
    workerStore,
    m3Client,
    modelRuntime,
    glmModel,
    jevModel,
    thinkingLevel,
    implicitDocIdScope,
    wallClockMs,
    workerIdx,
    enableJevRerank,
    enableSag2,
    sag2MaxHops,
    disableLocalWindow,
    useLegacyFlagshipW5,
    inlinePreviewK,
    readBatchSize,
    answerableOnly = false,
  } = params;

  const sandboxHash = createHash("sha256")
    .update(`w5:${lexicalProfile}:${benchmark}:${query.query_id}:${workerIdx}`)
    .digest("hex")
    .slice(0, 12);
  const sandboxRoot = `/tmp/ws_task_${sandboxHash}`;
  fs.rmSync(sandboxRoot, { recursive: true, force: true });
  fs.mkdirSync(sandboxRoot, { recursive: true });
  workerStore.clearSessionReceipts();

  // Keep W5 default m3ChannelMode ("bm25_plus_rg_plus_local_window") orthogonal to lexical_profile!
  const assembled = await createRetrievalAgentSession({
    useAutonomousW14: !useLegacyFlagshipW5,
    useFlagshipW5: useLegacyFlagshipW5,
    disableLocalWindow,
    inlineSearchPreviewHits: inlinePreviewK,
    ...(readBatchSize !== undefined ? { readBatchSize } : {}),
    ...(answerableOnly ? { answerableOnly: true } : {}),
    enableJevClassifier: true,
    flagOverrides: {
      lexical_profile: lexicalProfile,
    },
    blindSandboxMode: true,
    cwdOverride: sandboxRoot,
    quiet: true,
    store: workerStore,
    m3Client,
    snapshotDir,
    budgetOverrides: {
      max_llm_input_tokens: 1_200_000,
      max_llm_output_tokens: 72_000,
      max_search_calls: 10,
      max_read_bytes: 393_216,
      max_jev_calls: 32,
      max_subagent_spawns: 0,
      max_wall_clock_ms: wallClockMs,
    },
    budgetExtensionPolicy: {
      enabled: true,
      hardMaxLlmInputTokens: 2_000_000,
      hardMaxLlmOutputTokens: 128_000,
      hardMaxReadBytes: 655_360,
      hardMaxSearchCalls: 14,
      hardMaxWallClockMs: Math.max(wallClockMs, 720_000),
      llmInputStepTokens: 350_000,
      llmOutputStepTokens: 24_000,
      readBytesStep: 131_072,
      searchCallsStep: 2,
      wallClockStepMs: 90_000,
      maxConsecutiveZeroGainSteps: 2,
    },
    compactEveryNTurns: useLegacyFlagshipW5 ? 3 : 4,
    implicitDocIdScope,
    backendOptions: {
      lexicalProfile,
      enableJevRerank,
      enableSag2,
      sag2MaxHops,
      jevTopK: 30,
      maxTotalHits: 25,
      applyScoreThreshold: false,
      minQuotaPerQi: 2,
    },
    useLiveGlm53: true,
    agentModelId: glmModel.id,
    glmModelId: glmModel.id,
    thinkingLevel,
    glmThinkingWireMode: "adaptive_effort",
    modelRuntime,
    model: glmModel,
    jevRuntime: modelRuntime,
    jevModel,
  });

  const startedAt = Date.now();
  const startedPerfAt = performance.now();
  let abortedOrTimedOut = false;
  let errorMessage: string | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let settled = false;
  const scheduleAbortCheck = () => {
    if (settled) return;
    const currentMaxMs = assembled.runtime.budget.ledger.max_wall_clock_ms;
    const elapsed = performance.now() - startedPerfAt;
    if (elapsed >= currentMaxMs) {
      abortedOrTimedOut = true;
      void assembled.session.abort();
      return;
    }
    const waitMs = Math.max(500, Math.ceil(currentMaxMs - elapsed));
    timer = setTimeout(scheduleAbortCheck, waitMs);
  };
  timer = setTimeout(scheduleAbortCheck, wallClockMs);

  const promptText = formatBenchmarkQueryPrompt(query.question, {
    evalTrack: query.eval_track,
    answerableOnly,
  });

  try {
    await assembled.session.prompt(promptText);
  } catch (err) {
    errorMessage = err instanceof Error ? err.message : String(err);
  } finally {
    settled = true;
    if (timer !== undefined) clearTimeout(timer);
  }

  const wallElapsed = Math.round(performance.now() - startedPerfAt);
  const { summaries, fallbackAssistantText, lastAssistantError } = summarizeSessionMessages(
    assembled.session.messages as unknown[],
  );
  if (!errorMessage && !abortedOrTimedOut && lastAssistantError) {
    errorMessage = lastAssistantError;
  }
  const finalAnswerText = (
    assembled.runtime.cleanFinalAnswerText ??
    assembled.session.getLastAssistantText() ??
    fallbackAssistantText ??
    ""
  ).trim();
  const telemetry = structuredClone(assembled.runtime.telemetry);
  assembled.runtime.budget.refreshWallClock();
  const budgetLedger = structuredClone(assembled.runtime.budget.ledger);
  const issuedReceipts = structuredClone(workerStore.getIssuedReceipts());
  const turnCount = assembled.runtime.ledger.turnCount;

  try {
    assembled.session.dispose();
  } finally {
    fs.rmSync(sandboxRoot, { recursive: true, force: true });
  }

  const recorded: RecordedQuerySession = {
    schema_version: "1.5.0",
    benchmark_id: benchmark,
    corpus_version: workerStore.corpusVersion,
    stage_preset: assembled.flags.stage_preset,
    lexical_profile: lexicalProfile,
    snapshot_dir: snapshotDir,
    query_id: query.query_id,
    eval_track: query.eval_track,
    question: query.question,
    final_answer_text: finalAnswerText,
    wall_clock_ms: wallElapsed,
    aborted_or_timed_out: abortedOrTimedOut,
    ...(errorMessage ? { error_message: errorMessage } : {}),
    turn_count: turnCount,
    budget_ledger: budgetLedger,
    telemetry,
    issued_receipts: issuedReceipts,
    messages_summary: summaries,
    prompt_fingerprints: assembled.promptFingerprints,
  };
  assertNoLeakageInSession(recorded);
  return recorded;
}

async function computeW5Diagnostics(params: {
  benchmark: string;
  queries: NormalizedEvalQuery[];
  sessionsDir: string;
  runCheck: RunCheckReport;
  runtime: Awaited<ReturnType<typeof createConfiguredModelRuntime>>["runtime"];
  jevModel: NonNullable<Awaited<ReturnType<typeof createConfiguredModelRuntime>>["jevModel"]>;
  cacheDir: string;
  store?: SqliteSpatialSnapshotStore;
}): Promise<Record<string, unknown>> {
  const { benchmark, queries, sessionsDir, runCheck, runtime, jevModel, cacheDir, store } = params;
  const tierCounts: Record<JudgeTier, number> = {
    tier1_exact: 0,
    tier2_coverage: 0,
    tier3_llm_judge: 0,
    tier3_offline_fallback: 0,
  };
  const hopTotals = new Map<number, { total: number; discovered: number; read: number }>();
  let totalM3Calls = 0;
  let sag2UsedCalls = 0;
  let localWinHits = 0;
  let slotGraphUpdates = 0;
  let blockedSlotAttempts = 0;
  let semanticVerifierChecks = 0;
  let semanticVerifierRejections = 0;
  let settleRepairs = 0;
  let schemaOrPairingErrors = 0;
  let unansTotal = 0;
  let unansPassed = 0;
  let scopeViolations = 0;
  let exactEvalCount = 0;
  let emSum = 0;
  let f1Sum = 0;
  let answerableWithGoldCount = 0;
  let ansAndAllEvidenceCount = 0;
  let jointAnsSupF1Sum = 0;
  let jointAnsSupCount = 0;
  let sag2HopsSum = 0;
  let sag2HopsCount = 0;
  let inspectDocCardCalls = 0;
  let computeHelperCalls = 0;

  const verdictById = new Map(runCheck.records.map((r) => [r.verdict.query_id, r.verdict]));
  const sessionsById = new Map<string, RecordedQuerySession>();

  for (const q of queries) {
    const sessPath = path.join(sessionsDir, `${sanitizeFileId(q.query_id)}.json`);
    if (!fs.existsSync(sessPath)) continue;
    const sess = JSON.parse(fs.readFileSync(sessPath, "utf-8")) as RecordedQuerySession;
    sessionsById.set(q.query_id, sess);
    const tel = sess.telemetry as unknown as Record<string, unknown>;
    const m3Traces = (sess.telemetry.m3SearchTraces ?? []) as Array<Record<string, unknown>>;

    totalM3Calls += m3Traces.length;
    for (const t of m3Traces) {
      if (t.sag2_used) {
        sag2UsedCalls += 1;
        if (typeof t.sag2_hops_executed === "number") {
          sag2HopsSum += t.sag2_hops_executed;
          sag2HopsCount += 1;
        }
      }
      localWinHits += Number(t.local_window_hits ?? t.layer2_hits ?? 0);
      if (q.scoped_doc_ids && q.scoped_doc_ids.length > 0) {
        const allow = new Set(q.scoped_doc_ids);
        const docs = Array.isArray(t.hit_doc_ids) ? (t.hit_doc_ids as string[]) : [];
        const isAllowedDocOrScopedWiki = (docId: string): boolean => {
          if (allow.has(docId)) return true;
          if (!store) return false;
          const s1 = store.getDocumentStage1Info(docId);
          const links = s1?.linked_doc_ids ?? [];
          return (
            s1?.doc_kind === "wiki_card" &&
            links.length > 0 &&
            links.every((lid) => allow.has(lid))
          );
        };
        if (docs.some((d) => !isAllowedDocOrScopedWiki(d))) {
          scopeViolations += 1;
        }
      }
    }

    for (const msg of sess.messages_summary ?? []) {
      for (const tc of msg.toolCalls ?? []) {
        if (tc.name === "compute_helper") computeHelperCalls += 1;
        if (tc.name === "read_node" && tc.action === "INSPECT_DOC_CARD") inspectDocCardCalls += 1;
      }
    }

    const readDocs = new Set(sess.telemetry.readTraces.map((t) => t.doc_id));
    const required = q.gold_evidence.filter((e) => e.required_for_full_recall !== false);
    const requiredDocIds = [...new Set(required.map((e) => e.doc_id))];

    let qTokenF1: number | null = null;
    if (!q.is_unanswerable && q.eval_track === "ACCURACY_EXACT") {
      const emF1 = computeExactMatchAndTokenF1(q.gold_answers, sess.final_answer_text);
      emSum += emF1.em;
      f1Sum += emF1.f1;
      qTokenF1 = emF1.f1;
      exactEvalCount += 1;
    }

    slotGraphUpdates += Number(tel.slotGraphUpdates ?? 0);
    blockedSlotAttempts += Number(tel.blockedSlotAttempts ?? 0);
    semanticVerifierChecks += Number(tel.semanticVerifierChecks ?? 0);
    semanticVerifierRejections += Number(tel.semanticVerifierRejections ?? 0);
    settleRepairs += Number(sess.telemetry.settleRepairCount ?? 0);
    schemaOrPairingErrors += Number(sess.telemetry.schemaOrPairingErrors ?? 0);

    const outGate = await evaluateOutcomeAndFunnelGate({
      session: sess,
      query: q,
      judgeMode: "jev-1.14.0",
      runtime,
      jevModel,
      cacheDir,
    });
    tierCounts[outGate.judge_tier] += 1;

    const v = verdictById.get(q.query_id);
    if (q.is_unanswerable) {
      unansTotal += 1;
      if (v?.overall_verdict === "PASS") unansPassed += 1;
    } else if (requiredDocIds.length > 0) {
      answerableWithGoldCount += 1;
      const allReqRead = requiredDocIds.every((id) => readDocs.has(id));
      if (v?.overall_verdict === "PASS" && allReqRead) {
        ansAndAllEvidenceCount += 1;
      }
    }

    if (qTokenF1 !== null) {
      const reqSet = new Set(requiredDocIds);
      let supportF1 = 1.0;
      if (reqSet.size > 0 || readDocs.size > 0) {
        const inter = [...reqSet].filter((id) => readDocs.has(id)).length;
        supportF1 = inter === 0 ? 0 : (2 * inter) / (reqSet.size + readDocs.size);
      }
      jointAnsSupF1Sum += qTokenF1 * supportF1;
      jointAnsSupCount += 1;
    }

    if (benchmark === "musique" && !q.is_unanswerable) {
      const discDocs = new Set(sess.telemetry.searchTraces.flatMap((t) => t.hit_doc_ids));
      required.forEach((ev, idx) => {
        const hopNum = idx + 1;
        const entry = hopTotals.get(hopNum) ?? { total: 0, discovered: 0, read: 0 };
        entry.total += 1;
        if (discDocs.has(ev.doc_id)) entry.discovered += 1;
        if (readDocs.has(ev.doc_id)) entry.read += 1;
        hopTotals.set(hopNum, entry);
      });
    }
  }

  const hopSummary: Record<string, { total: number; discovered_recall: number; read_recall: number }> = {};
  for (const [k, v] of [...hopTotals.entries()].sort((a, b) => a[0] - b[0])) {
    hopSummary[`hop_${k}`] = {
      total: v.total,
      discovered_recall: round4(v.discovered / Math.max(1, v.total)),
      read_recall: round4(v.read / Math.max(1, v.total)),
    };
  }

  const evalCount = Math.max(1, runCheck.total_evaluated);
  const paperMetrics = {
    judge_pass_rate: runCheck.pass_rate,
    process_compliance_rate: runCheck.process_compliance_rate,
    mean_doc_recall: runCheck.mean_evidence_recall_at_k,
    mean_nugget_coverage_ratio: runCheck.mean_nugget_coverage_ratio,
    avg_tokens_per_query: runCheck.avg_tokens_per_query,
    avg_search_calls_per_query: runCheck.avg_search_calls_per_query,
    avg_read_node_calls_per_query: runCheck.avg_read_node_calls_per_query,
    avg_total_tool_calls_per_query: round2(
      runCheck.avg_search_calls_per_query + runCheck.avg_read_node_calls_per_query,
    ),
    exact_match_rate: exactEvalCount > 0 ? round4(emSum / exactEvalCount) : null,
    token_f1: exactEvalCount > 0 ? round4(f1Sum / exactEvalCount) : null,
    ans_and_all_evidence_rate:
      answerableWithGoldCount > 0 ? round4(ansAndAllEvidenceCount / answerableWithGoldCount) : null,
    joint_ans_sup_f1: jointAnsSupCount > 0 ? round4(jointAnsSupF1Sum / jointAnsSupCount) : null,
    exact_eval_count: exactEvalCount,
    sag2_activation_rate: totalM3Calls > 0 ? round4(sag2UsedCalls / totalM3Calls) : 0,
    sag2_avg_hops_executed: sag2HopsCount > 0 ? round2(sag2HopsSum / sag2HopsCount) : 0,
    inspect_doc_card_calls: inspectDocCardCalls,
    compute_helper_calls: computeHelperCalls,
    tier1_exact_rate: round4(tierCounts.tier1_exact / evalCount),
    tier2_coverage_rate: round4(tierCounts.tier2_coverage / evalCount),
    tier3_llm_judge_rate: round4(tierCounts.tier3_llm_judge / evalCount),
  };

  const officialSotaMetrics = await computeOfficialSotaMetrics({
    benchmark,
    queries,
    sessionsById,
    verdictsById: verdictById,
    runtime,
    jevModel,
    cacheDir,
    repoRoot: REPO_ROOT,
    enableOfficialLlmJudge: true,
  });

  return {
    judge_tier_counts: tierCounts,
    unanswerable_total: unansTotal,
    unanswerable_pass_rate: unansTotal > 0 ? round4(unansPassed / unansTotal) : null,
    scope_violations_on_scoped_queries: scopeViolations,
    total_m3_search_calls: totalM3Calls,
    sag2_activated_calls: sag2UsedCalls,
    sag2_activation_rate: totalM3Calls > 0 ? round4(sag2UsedCalls / totalM3Calls) : 0,
    total_local_window_hits: localWinHits,
    slot_graph_updates: slotGraphUpdates,
    blocked_slot_attempts: blockedSlotAttempts,
    semantic_verifier_checks: semanticVerifierChecks,
    semantic_verifier_rejections: semanticVerifierRejections,
    settle_repair_count: settleRepairs,
    schema_or_pairing_errors: schemaOrPairingErrors,
    paper_metrics: paperMetrics,
    official_sota_metrics: officialSotaMetrics,
    ...(Object.keys(hopSummary).length > 0 ? { musique_e2e_hop_recall: hopSummary } : {}),
  };
}

function collectExcludedQueryIds(
  excludeSessionsDirs: readonly string[],
  benchmark: string,
  lexicalProfile: LexicalProfileId,
): Set<string> {
  const excluded = new Set<string>();
  for (const rawDir of excludeSessionsDirs) {
    const resolved = path.resolve(rawDir);
    const candidates = [
      path.join(resolved, "sessions"),
      path.join(resolved, `agent_w5_${lexicalProfile}_${benchmark}`, "sessions"),
      resolved,
    ];
    for (const dir of candidates) {
      if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) continue;
      for (const file of fs.readdirSync(dir)) {
        if (!file.endsWith(".json")) continue;
        if (
          file === "benchmark_summary.json" ||
          file === "run_check_report.json" ||
          file === "run_manifest.json"
        ) {
          continue;
        }
        try {
          const parsed = JSON.parse(fs.readFileSync(path.join(dir, file), "utf-8")) as {
            query_id?: unknown;
            benchmark_id?: unknown;
          };
          if (
            typeof parsed.query_id === "string" &&
            parsed.query_id &&
            (!parsed.benchmark_id || parsed.benchmark_id === benchmark)
          ) {
            excluded.add(parsed.query_id);
          }
        } catch {
          // Ignore malformed non-session files
        }
      }
    }
  }
  return excluded;
}

async function runAgentMode(params: {
  varDir: string;
  benchmarks: string[];
  useWixqa79: boolean;
  devOnly: boolean;
  lexicalProfile: LexicalProfileId;
  hasEnableJevFlag: boolean;
  hasDisableJevFlag: boolean;
  enableSag2: boolean;
  sag2MaxHops: number;
  hasExplicitSag2MaxHops: boolean;
  maxQueries: number;
  concurrency: number;
  wallClockMs: number;
  seed: number;
  outRoot: string;
  resume: boolean;
  excludeSessionsDirs: string[];
  snapshotDirMap?: Map<string, string>;
  queryIdsFile?: string;
  splitMode?: SplitMode;
  glmModelId?: string;
  thinkingLevel?: GlmThinkingLevel;
  disableLocalWindow?: boolean;
  useLegacyFlagshipW5?: boolean;
  inlinePreviewK?: number;
  readBatchSize?: number;
  answerableOnly?: boolean;
}): Promise<void> {
  const {
    varDir,
    benchmarks,
    useWixqa79,
    devOnly,
    lexicalProfile,
    hasEnableJevFlag,
    hasDisableJevFlag,
    enableSag2,
    sag2MaxHops,
    hasExplicitSag2MaxHops,
    maxQueries,
    concurrency,
    wallClockMs,
    seed,
    outRoot,
    resume,
    excludeSessionsDirs,
    snapshotDirMap,
    queryIdsFile,
    splitMode = "dev",
    glmModelId,
    thinkingLevel = "medium",
    disableLocalWindow = false,
    useLegacyFlagshipW5 = false,
    inlinePreviewK = useLegacyFlagshipW5
      ? 0
      : (PRODUCTION_AUTONOMOUS_CONFIG.inlineSearchPreviewHits ?? 20),
    readBatchSize = useLegacyFlagshipW5
      ? undefined
      : PRODUCTION_AUTONOMOUS_CONFIG.readBatchSize,
    answerableOnly = false,
  } = params;

  const runtimeEnv = resolveRuntimeEnv(process.env, REPO_ROOT);
  const resolvedGlmModelId = glmModelId ?? runtimeEnv.agentModel;
  const { runtime: modelRuntime, glmModel, jevModel } = await createConfiguredModelRuntime({
    enableGlm53: true,
    enableJev1140: true,
    agentModelId: resolvedGlmModelId,
    glmModelId: resolvedGlmModelId,
    repoRoot: REPO_ROOT,
  });
  if (!glmModel || !jevModel) {
    throw new Error("Main agent model and JEV-1.14.0 runtimes must be configured for W5 agent eval.");
  }
  const candidateOverrides = loadHarnessCandidateOverrides();
  const agentsMdPath = path.join(SKELETON_ROOT, "AGENTS.md");
  const agentsMdText = fs.existsSync(agentsMdPath)
    ? fs.readFileSync(agentsMdPath, "utf-8")
    : undefined;
  const benchEnableJev = hasEnableJevFlag ? true : !hasDisableJevFlag;
  const benchSag2MaxHops = hasExplicitSag2MaxHops ? sag2MaxHops : 1;
  const effectivePreDeliveryEvaluator = useLegacyFlagshipW5
    ? false
    : PRODUCTION_AUTONOMOUS_CONFIG.enablePreDeliveryEvaluator;
  const effectiveCleanContextFinalizer = Boolean(
    !useLegacyFlagshipW5 &&
      PRODUCTION_AUTONOMOUS_CONFIG.enableCleanContextFinalizer &&
      runtimeEnv.enableCleanFinalizerEnv,
  );
  const sysSource: { text?: string; source: PromptSourceKind } = candidateOverrides.system_prompt
    ? { text: candidateOverrides.system_prompt, source: "candidate_override" }
    : agentsMdText !== undefined
      ? { text: agentsMdText, source: "repo_default" }
      : { text: undefined, source: "missing" };
  const pdeSource: { text?: string; source: PromptSourceKind } = !effectivePreDeliveryEvaluator
    ? { text: undefined, source: "missing" }
    : candidateOverrides.pre_delivery_evaluator
      ? { text: candidateOverrides.pre_delivery_evaluator, source: "candidate_override" }
      : { text: PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT, source: "repo_default" };
  const cnfSource: { text?: string; source: PromptSourceKind } = !effectiveCleanContextFinalizer
    ? { text: undefined, source: "missing" }
    : candidateOverrides.clean_context_finalizer
      ? { text: candidateOverrides.clean_context_finalizer, source: "candidate_override" }
      : { text: CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT, source: "repo_default" };
  const runPromptFingerprints = buildPromptFingerprintBundle({
    systemPrompt: sysSource,
    preDeliveryEvaluator: pdeSource,
    cleanContextFinalizer: cnfSource,
    ...(candidateOverrides.candidate_id ? { candidateId: candidateOverrides.candidate_id } : {}),
  });
  const effectiveConfig = buildEffectiveHarnessConfig({
    preset: useLegacyFlagshipW5 ? "LEGACY_FLAGSHIP" : "PRODUCTION_AUTONOMOUS",
    stagePreset: "V4_SELECTIVE_ENHANCEMENTS",
    lexicalProfile,
    agentModel: glmModel.id,
    thinkingLevel,
    verifierModel: process.env.AR_VERIFIER_MODEL?.trim() || glmModel.id,
    verifierThinkingLevel: runtimeEnv.verifierThinkingLevel,
    searchEngine: runtimeEnv.searchEngine,
    disableLocalWindow,
    inlineSearchPreviewHits: inlinePreviewK,
    ...(readBatchSize !== undefined ? { readBatchSize } : {}),
    compactEveryNTurns: useLegacyFlagshipW5 ? 3 : 4,
    enableSlotGraphFsm: useLegacyFlagshipW5 ? true : PRODUCTION_AUTONOMOUS_CONFIG.useSlotGraphFsm,
    enableJevRerank: benchEnableJev,
    enableSag2,
    sag2MaxHops: benchSag2MaxHops,
    enablePreDeliveryEvaluator: effectivePreDeliveryEvaluator,
    enableCleanContextFinalizer: effectiveCleanContextFinalizer,
    enableProvenanceGuard: useLegacyFlagshipW5,
    enableLegacyWrapUpBlock: useLegacyFlagshipW5,
    answerableOnly,
    ...(candidateOverrides.candidate_id ? { candidateId: candidateOverrides.candidate_id } : {}),
    ...(candidateOverrides.source_file ? { candidateFilePath: candidateOverrides.source_file } : {}),
    prompts: runPromptFingerprints,
  });
  console.log(
    `[w5-agent] main_agent_model=${glmModel.id} thinking_level=${thinkingLevel} lexical_profile=${lexicalProfile} jev_model=${jevModel.id}`,
  );
  console.log(
    `[w5-agent] prompts_sha256=${runPromptFingerprints.bundle_sha256_prefix} candidate=${candidateOverrides.candidate_id ?? "default"} search_engine=${runtimeEnv.searchEngine}`,
  );

  const sag2DocIds = loadSag2DocIds(varDir);
  const haystackMap = loadHaystackMap(varDir);
  const openSparse =
    lexicalProfile === "neural_sparse_opensearch_v1" || lexicalProfile === "adaptive_hybrid";
  const cacheDir = path.join(varDir, "jev_cache");
  const allBenchmarkSummaries: Record<string, unknown> = {};

  for (const benchmark of benchmarks) {
    const requireDevOnly =
      splitMode === "dev" ? (benchmark === "wixqa" && useWixqa79 ? devOnly : true) : false;
    const { queriesPath, queries: loadedQueries } = loadNormalizedQueries(
      varDir,
      benchmark,
      useWixqa79,
      requireDevOnly,
      splitMode === "all",
      splitMode,
    );
    const excludedIds = collectExcludedQueryIds(excludeSessionsDirs, benchmark, lexicalProfile);
    let eligibleQueries =
      excludedIds.size > 0
        ? loadedQueries.filter((q) => !excludedIds.has(q.query_id))
        : loadedQueries;
    if (answerableOnly) {
      eligibleQueries = eligibleQueries.filter((q) => !q.is_unanswerable);
    }
    if (excludedIds.size > 0) {
      console.log(
        `[w5-agent] ${benchmark}: excluded ${loadedQueries.length - eligibleQueries.length} previously evaluated queries (${eligibleQueries.length} unseen ${splitMode} queries remaining)`,
      );
    }
    if (eligibleQueries.length === 0) {
      throw new Error(`Zero eligible queries remaining for ${benchmark} after exclusions.`);
    }
    const benchKey = benchmark === "wixqa" && useWixqa79 ? "wixqa_79" : benchmark;
    const requestedIds = loadQueryIdsSelection(queryIdsFile, benchKey);
    let sampledQueries: NormalizedEvalQuery[];
    if (requestedIds) {
      const byId = new Map(eligibleQueries.map((q) => [q.query_id, q]));
      sampledQueries = [];
      for (const qid of requestedIds) {
        const match = byId.get(qid);
        if (match) {
          sampledQueries.push(match);
        }
      }
      if (sampledQueries.length === 0) {
        throw new Error(
          `--query-ids-file '${String(queryIdsFile)}' matched 0 ${splitMode} queries for '${benchKey}'.`,
        );
      }
      console.log(
        `[w5-agent] ${benchKey}: selected ${sampledQueries.length}/${requestedIds.length} ${splitMode} queries from ${queryIdsFile}`,
      );
    } else {
      sampledQueries = sampleStratifiedQueries(benchmark, eligibleQueries, maxQueries, seed);
    }
    const snapshotDir =
      snapshotDirMap?.get(benchKey) ??
      snapshotDirMap?.get(benchmark) ??
      path.join(varDir, "snapshots", benchmark, "current");

    const runDir = path.join(outRoot, `agent_w5_${lexicalProfile}_${benchmark}`);
    const sessionsDir = path.join(runDir, "sessions");
    fs.mkdirSync(sessionsDir, { recursive: true });

    const effectiveConcurrency = Math.max(1, Math.min(concurrency, sampledQueries.length));
    const sharedM3Client = new M3BridgeClient({
      repoRoot: REPO_ROOT,
      env: { ...process.env, AR_JEV_CACHE: "read_write" },
      defaultTimeoutsMs: {
        open_snapshot: 180_000,
        multi_condition_search: 180_000,
        jev_score_sections: 60_000,
        validate_slot_graph: 10_000,
      },
    });
    await sharedM3Client.openSnapshot({ snapshot_dir: snapshotDir, open_sparse: openSparse });

    const workerStores = Array.from(
      { length: effectiveConcurrency },
      () => new SqliteSpatialSnapshotStore(snapshotDir, { readOnly: true }),
    );
    const corpusVersion = workerStores[0]!.corpusVersion;

    try {
      const manifest: RunManifest = {
        schema_version: "1.5.0",
        benchmark_id: benchmark,
        stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
        lexical_profile: lexicalProfile,
        snapshot_dir: snapshotDir,
        queries_jsonl_path: queriesPath,
        corpus_version: corpusVersion,
        seed,
        ...(disableLocalWindow ? { disable_local_window: true } : {}),
        ...(inlinePreviewK > 0 ? { inline_preview_k: inlinePreviewK } : {}),
        ...(readBatchSize !== undefined ? { read_batch_size: readBatchSize } : {}),
        effective_config: effectiveConfig,
        created_at: new Date().toISOString(),
      };
      fs.writeFileSync(path.join(runDir, "run_manifest.json"), JSON.stringify(manifest, null, 2), "utf-8");

      let nextIdx = 0;
      let completed = 0;
      let consecutiveFatalErrors = 0;
      console.log(
        `[w5-agent] starting ${benchmark} (${lexicalProfile}) n=${sampledQueries.length} concurrency=${effectiveConcurrency} localWindow=${disableLocalWindow ? "OFF" : "ON"} inlinePreviewK=${inlinePreviewK} readBatchSize=${readBatchSize ?? "auto"} sharedM3=1 -> ${runDir}`,
      );

      await Promise.all(
        Array.from({ length: effectiveConcurrency }, async (_, workerIdx) => {
          const workerStore = workerStores[workerIdx]!;
          while (true) {
            const qIdx = nextIdx;
            nextIdx += 1;
            if (qIdx >= sampledQueries.length) break;
            const q = sampledQueries[qIdx]!;
            const outFile = path.join(sessionsDir, `${sanitizeFileId(q.query_id)}.json`);

            if (resume && fs.existsSync(outFile)) {
              try {
                const prev = JSON.parse(fs.readFileSync(outFile, "utf-8")) as RecordedQuerySession;
                if (prev.query_id === q.query_id && prev.final_answer_text && !prev.error_message) {
                  completed += 1;
                  continue;
                }
              } catch {
                // Re-run incomplete/corrupted session file
              }
            }

            const scopeIds = resolveImplicitScopeForQuery({
              benchmark,
              query: q,
              sag2DocIds,
              haystackMap,
            });

            let sessionRecord: RecordedQuerySession | undefined;
            for (let attempt = 0; attempt < 7; attempt += 1) {
              sessionRecord = await runSingleAgentQuery({
                benchmark,
                lexicalProfile,
                query: q,
                snapshotDir,
                workerStore,
                m3Client: sharedM3Client,
                modelRuntime,
                glmModel,
                jevModel,
                thinkingLevel,
                implicitDocIdScope: scopeIds,
                wallClockMs,
                workerIdx,
                enableJevRerank: benchEnableJev,
                enableSag2,
                sag2MaxHops: benchSag2MaxHops,
                disableLocalWindow,
                useLegacyFlagshipW5,
                inlinePreviewK,
                readBatchSize,
                answerableOnly,
              });
              const lastMsg = sessionRecord.messages_summary[sessionRecord.messages_summary.length - 1];
              const isTrailingEmptyAssistantHang =
                sessionRecord.aborted_or_timed_out &&
                lastMsg?.role === "assistant" &&
                !(lastMsg.toolCalls && lastMsg.toolCalls.length > 0) &&
                !(lastMsg.textPreview && lastMsg.textPreview.trim().length > 0) &&
                attempt < 1;
              const isEarlySocketHangTimeout =
                sessionRecord.aborted_or_timed_out &&
                sessionRecord.turn_count <= 4 &&
                sessionRecord.telemetry.readTraces.length <= 1 &&
                !sessionRecord.final_answer_text.includes("\\boxed{") &&
                attempt < 2;
              const shouldRetryTransient = Boolean(
                sessionRecord.error_message && isTransientError(sessionRecord.error_message),
              );
              if (
                (!shouldRetryTransient && !isEarlySocketHangTimeout && !isTrailingEmptyAssistantHang) ||
                attempt === 6
              ) {
                break;
              }
              const waitMs = Math.min(
                45_000,
                Math.round(4_000 * Math.pow(1.65, attempt) + Math.random() * 3_000),
              );
              await new Promise((r) => setTimeout(r, waitMs));
            }

            if (sessionRecord!.error_message) {
              consecutiveFatalErrors += 1;
              if (consecutiveFatalErrors >= 4) {
                throw new Error(
                  `Aborting ${benchmark}: 4 consecutive fatal session errors (latest: ${sessionRecord!.error_message})`,
                );
              }
            } else {
              consecutiveFatalErrors = 0;
            }

            const tmpOut = `${outFile}.${workerIdx}.tmp`;
            fs.writeFileSync(tmpOut, JSON.stringify(sessionRecord, null, 2), "utf-8");
            fs.renameSync(tmpOut, outFile);

            completed += 1;
            const tel = sessionRecord!.telemetry as unknown as Record<string, unknown>;
            const sag2Hits = (sessionRecord!.telemetry.m3SearchTraces ?? []).filter((t) =>
              Boolean((t as unknown as Record<string, unknown>).sag2_used),
            ).length;
            console.log(
              `[w5-agent] ${benchmark} [${completed}/${sampledQueries.length}] q=${q.query_id} turns=${sessionRecord!.turn_count} searches=${sessionRecord!.telemetry.searchTraces.length}(sag2=${sag2Hits}) reads=${sessionRecord!.telemetry.readTraces.length} slots=${String(tel.slotGraphUpdates ?? 0)} schemaErr=${sessionRecord!.telemetry.schemaOrPairingErrors} ms=${sessionRecord!.wall_clock_ms}${sessionRecord!.error_message ? ` ERR=${sessionRecord!.error_message}` : ""}`,
            );
          }
        }),
      );
    } finally {
      for (const st of workerStores) st.close();
      await sharedM3Client.close();
    }

    const reportOutPath = path.join(runDir, "run_check_report.json");
    const runCheck = await executeRunCheck({
      runDir,
      queriesJsonlPath: queriesPath,
      snapshotDir,
      judgeMode: "jev-1.14.0",
      outPath: reportOutPath,
      cacheDir,
      repoRoot: REPO_ROOT,
      concurrency: Math.min(2, Math.max(1, concurrency)),
    });
    const diagnostics = await computeW5Diagnostics({
      benchmark,
      queries: sampledQueries,
      sessionsDir,
      runCheck,
      runtime: modelRuntime,
      jevModel,
      cacheDir,
      store: workerStores[0] ?? new SqliteSpatialSnapshotStore(snapshotDir, { readOnly: true }),
    });

    allBenchmarkSummaries[benchmark] = {
      main_agent_model: glmModel.id,
      main_agent_thinking_level: thinkingLevel,
      queries_path: queriesPath,
      sample_count: sampledQueries.length,
      run_dir: runDir,
      pass_rate: runCheck.pass_rate,
      pass_count: runCheck.pass_count,
      total_evaluated: runCheck.total_evaluated,
      process_compliance_rate: runCheck.process_compliance_rate,
      mean_evidence_recall_at_k: runCheck.mean_evidence_recall_at_k,
      mean_nugget_coverage_ratio: runCheck.mean_nugget_coverage_ratio,
      avg_tokens_per_query: runCheck.avg_tokens_per_query,
      avg_search_calls_per_query: runCheck.avg_search_calls_per_query,
      avg_read_node_calls_per_query: runCheck.avg_read_node_calls_per_query,
      avg_wall_clock_ms: runCheck.avg_wall_clock_ms,
      verdict_counts: runCheck.verdict_counts,
      funnel_counts: runCheck.funnel_counts,
      diagnostics,
    };
    const benchSummaryPath = path.join(runDir, "benchmark_summary.json");
    const benchSummaryTmp = `${benchSummaryPath}.${process.pid}.tmp`;
    fs.writeFileSync(
      benchSummaryTmp,
      `${JSON.stringify(allBenchmarkSummaries[benchmark], null, 2)}\n`,
      "utf-8",
    );
    fs.renameSync(benchSummaryTmp, benchSummaryPath);

    console.log(
      `[w5-agent SUMMARY] ${benchmark} (${lexicalProfile}): PASS=${runCheck.pass_count}/${runCheck.total_evaluated} (${round2(runCheck.pass_rate * 100)}%) Compliance=${round2(runCheck.process_compliance_rate * 100)}% Recall=${String(runCheck.mean_evidence_recall_at_k)} Tokens=${runCheck.avg_tokens_per_query} schemaErr=${String((diagnostics as { schema_or_pairing_errors?: number }).schema_or_pairing_errors)} sag2Rate=${String((diagnostics as { sag2_activation_rate?: number }).sag2_activation_rate)}`,
    );
  }

  const outFile = path.join(outRoot, `agent_summary_${lexicalProfile}.json`);
  let mergedBenchmarks: Record<string, unknown> = {};
  if (fs.existsSync(outFile)) {
    try {
      const prev = JSON.parse(fs.readFileSync(outFile, "utf-8")) as {
        benchmarks?: Record<string, unknown>;
      };
      if (prev.benchmarks && typeof prev.benchmarks === "object") {
        mergedBenchmarks = { ...prev.benchmarks };
      }
    } catch {
      // Ignore corrupted previous summary and rewrite cleanly
    }
  }
  const siblingPrefix = `agent_w5_${lexicalProfile}_`;
  for (const entry of fs.readdirSync(outRoot, { withFileTypes: true })) {
    if (!entry.isDirectory() || !entry.name.startsWith(siblingPrefix)) continue;
    const siblingBench = entry.name.slice(siblingPrefix.length);
    const siblingPath = path.join(outRoot, entry.name, "benchmark_summary.json");
    if (!siblingBench || !fs.existsSync(siblingPath)) continue;
    try {
      mergedBenchmarks[siblingBench] = JSON.parse(fs.readFileSync(siblingPath, "utf-8"));
    } catch {
      // Ignore partially written sibling summary
    }
  }
  mergedBenchmarks = { ...mergedBenchmarks, ...allBenchmarkSummaries };
  const tmpOutFile = `${outFile}.${process.pid}.tmp`;
  fs.writeFileSync(
    tmpOutFile,
    JSON.stringify(
      {
        schema_version: "1.5.0",
        mode: "agent",
        lexical_profile: lexicalProfile,
        created_at: new Date().toISOString(),
        benchmarks: mergedBenchmarks,
      },
      null,
      2,
    ),
    "utf-8",
  );
  fs.renameSync(tmpOutFile, outFile);
  console.log(`[w5-agent] saved report -> ${outFile}`);
}

const KNOWN_CLI_FLAGS = new Set([
  "--mode",
  "--lexical-profile",
  "--enable-jev-rerank",
  "--disable-jev-rerank",
  "--disable-sag2",
  "--sag2-max-hops",
  "--benchmarks",
  "--wixqa-79",
  "--dev-only",
  "--all-splits",
  "--split",
  "--resume",
  "--answerable-only",
  "--enable-local-window",
  "--disable-local-window",
  "--legacy-flagship-w5",
  "--inline-preview-k",
  "--read-batch-size",
  "--exclude-sessions-dir",
  "--max-queries",
  "--concurrency",
  "--wall-clock-ms",
  "--seed",
  "--out-root",
  "--snapshot-dir-map",
  "--query-ids-file",
  "--model",
  "--glm-model",
  "--thinking-level",
]);

async function main(): Promise<void> {
  installTransientProxyFetchRetry();
  const args = process.argv.slice(2);
  for (const arg of args) {
    if (!arg.startsWith("--")) continue;
    const eq = arg.indexOf("=");
    const flag = eq >= 0 ? arg.slice(0, eq) : arg;
    if (!KNOWN_CLI_FLAGS.has(flag)) {
      const hint =
        flag === "--profile"
          ? " Did you mean '--lexical-profile'?"
          : flag === "--out-dir"
            ? " Did you mean '--out-root'?"
            : "";
      throw new Error(`Unknown CLI flag '${flag}'.${hint}`);
    }
  }
  const modeRaw = parseArgValue(args, "--mode") ?? "agent";
  if (modeRaw !== "retrieval" && modeRaw !== "agent") {
    throw new Error(`Invalid --mode '${modeRaw}'. Expected 'retrieval' or 'agent'.`);
  }
  const lexicalProfileRaw = parseArgValue(args, "--lexical-profile") ?? "statistical_bm25_v1";
  if (
    lexicalProfileRaw !== "statistical_bm25_v1" &&
    lexicalProfileRaw !== "neural_sparse_opensearch_v1" &&
    lexicalProfileRaw !== "adaptive_hybrid"
  ) {
    throw new Error(`Invalid --lexical-profile '${lexicalProfileRaw}'.`);
  }
  const hasEnableJevFlag = args.includes("--enable-jev-rerank");
  const hasDisableJevFlag = args.includes("--disable-jev-rerank");
  const enableSag2 = !args.includes("--disable-sag2");
  const sag2MaxHopsRaw = parseArgValue(args, "--sag2-max-hops");
  const sag2MaxHops = sag2MaxHopsRaw
    ? Math.max(1, Math.min(2, Number.parseInt(sag2MaxHopsRaw, 10) || 2))
    : 2;
  const retrievalEnableJev = hasEnableJevFlag;
  const benchmarksRaw =
    parseArgValue(args, "--benchmarks") ??
    (modeRaw === "retrieval" ? RETRIEVAL_BENCHMARKS.join(",") : AGENT_BENCHMARKS.join(","));
  const benchmarks = benchmarksRaw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const useWixqa79 = args.includes("--wixqa-79");
  const devOnly = args.includes("--dev-only");
  const allSplits = args.includes("--all-splits");
  const splitRaw = (parseArgValue(args, "--split") ?? (allSplits ? "all" : "dev")).trim();
  if (
    splitRaw !== "dev" &&
    splitRaw !== "holdout" &&
    splitRaw !== "test" &&
    splitRaw !== "holdout+test" &&
    splitRaw !== "all"
  ) {
    throw new Error(
      `Invalid --split '${splitRaw}'. Expected dev, holdout, test, holdout+test, or all.`,
    );
  }
  const splitMode: SplitMode = splitRaw;
  const resume = args.includes("--resume");
  const answerableOnly = args.includes("--answerable-only");
  const hasEnableLocalWindowFlag = args.includes("--enable-local-window");
  const hasDisableLocalWindowFlag = args.includes("--disable-local-window");
  const useLegacyFlagshipW5 = args.includes("--legacy-flagship-w5");
  const disableLocalWindow = hasEnableLocalWindowFlag
    ? false
    : hasDisableLocalWindowFlag
      ? true
      : !useLegacyFlagshipW5;
  const inlinePreviewKRaw = parseArgValue(args, "--inline-preview-k");
  const inlinePreviewK =
    inlinePreviewKRaw !== undefined
      ? Math.max(0, Number.parseInt(inlinePreviewKRaw, 10) || 0)
      : useLegacyFlagshipW5
        ? 0
        : (PRODUCTION_AUTONOMOUS_CONFIG.inlineSearchPreviewHits ?? 20);
  const readBatchSizeRaw = parseArgValue(args, "--read-batch-size");
  const readBatchSize =
    readBatchSizeRaw !== undefined
      ? Math.max(1, Number.parseInt(readBatchSizeRaw, 10) || 1)
      : useLegacyFlagshipW5
        ? undefined
        : PRODUCTION_AUTONOMOUS_CONFIG.readBatchSize;
  const excludeSessionsRaw = parseArgValue(args, "--exclude-sessions-dir") ?? "";
  const excludeSessionsDirs = excludeSessionsRaw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (allSplits && modeRaw !== "retrieval") {
    throw new Error("--all-splits is strictly restricted to --mode retrieval (0 LLM calls).");
  }
  const maxQueries = Number.parseInt(parseArgValue(args, "--max-queries") ?? "25", 10);
  const concurrency = Math.max(1, Number.parseInt(parseArgValue(args, "--concurrency") ?? "4", 10));
  const wallClockMs = Number.parseInt(parseArgValue(args, "--wall-clock-ms") ?? "540000", 10);
  const seed = Number.parseInt(parseArgValue(args, "--seed") ?? "20261114", 10);
  const runtimeEnv = resolveRuntimeEnv(process.env, REPO_ROOT);
  const varDir = runtimeEnv.varDir || DEFAULT_VAR_DIR;
  const outRoot = path.resolve(
    process.cwd(),
    parseArgValue(args, "--out-root") ?? path.join(varDir, "runs", "w5_sota_dev"),
  );
  const snapshotDirMap = parseSnapshotDirMap(parseArgValue(args, "--snapshot-dir-map"));
  const queryIdsFile = parseArgValue(args, "--query-ids-file");
  const glmModelId =
    parseArgValue(args, "--model") ??
    parseArgValue(args, "--glm-model") ??
    runtimeEnv.agentModel;
  const thinkingLevelRaw = (
    parseArgValue(args, "--thinking-level") ?? runtimeEnv.thinkingLevel
  ).toLowerCase();
  if (thinkingLevelRaw !== "low" && thinkingLevelRaw !== "medium" && thinkingLevelRaw !== "high") {
    throw new Error(
      `Invalid --thinking-level '${thinkingLevelRaw}'. Expected 'low', 'medium', or 'high'.`,
    );
  }
  const thinkingLevel: GlmThinkingLevel = thinkingLevelRaw;
  fs.mkdirSync(outRoot, { recursive: true });

  if (modeRaw === "retrieval") {
    await runRetrievalMode({
      varDir,
      benchmarks,
      useWixqa79,
      devOnly,
      includeAllSplits: allSplits,
      lexicalProfile: lexicalProfileRaw,
      enableJevRerank: retrievalEnableJev,
      enableSag2,
      sag2MaxHops,
      outRoot,
      snapshotDirMap,
    });
  } else {
    await runAgentMode({
      varDir,
      benchmarks,
      useWixqa79,
      devOnly,
      lexicalProfile: lexicalProfileRaw,
      hasEnableJevFlag,
      hasDisableJevFlag,
      enableSag2,
      sag2MaxHops,
      hasExplicitSag2MaxHops: Boolean(sag2MaxHopsRaw),
      maxQueries,
      concurrency,
      wallClockMs,
      seed,
      outRoot,
      resume,
      excludeSessionsDirs,
      snapshotDirMap,
      queryIdsFile,
      splitMode,
      glmModelId,
      thinkingLevel,
      disableLocalWindow,
      useLegacyFlagshipW5,
      inlinePreviewK,
      readBatchSize,
      answerableOnly,
    });
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error("[w5-sota-eval FATAL]", err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
