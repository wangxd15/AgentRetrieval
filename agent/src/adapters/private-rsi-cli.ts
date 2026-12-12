/**
 * Productized Private-Corpus RSI Adapter (`adapters/private-rsi-cli.ts`)
 *
 * Bridges any user collection (`ingest/`) and private evaluation JSONL (`user_eval.jsonl`)
 * to the decoupled Dual-Loop RSI package (`evolution/`), producing `TraceSource`-compatible
 * `run_check_report.json` + `sessions/*.json` artifacts and actionable attribution reports
 * (`ar eval` / `ar evolve`).
 */

import fs from "node:fs";
import path from "node:path";
import type { EmbeddingProvider, ScopeFilter } from "../contracts/retrieval.ts";
import {
  buildAttributionReport,
  renderAttributionMarkdown,
  type AttributionReport,
  type EvalQueryRecordLike,
  type EvalSessionRecordLike,
  type FailureClusterSummary,
} from "../evolution/index.ts";
import { CollectionRegistry } from "../ingest/collection-registry.ts";
import { openCollectionPrimitives } from "../ingest/incremental-folder-ingestor.ts";
import { mergeScopeFilters, parseFilterDsl, resolveScopedDocIds } from "../primitives/filter-dsl.ts";
import {
  executeStratifiedQuery,
  type RetrievalMode,
} from "../primitives/stratified-retrieval.ts";
import { createL3AgentRunner, loadRepoDotEnvSafely } from "./l3-agent-runner.ts";

export interface PrivateEvalQueryItem {
  query_id: string;
  question: string;
  expected_answer?: string;
  expected_doc_ids?: string[];
  scope?: ScopeFilter;
}

export interface PrivateEvalOptions {
  collectionName: string;
  datasetPath: string;
  dataDir?: string;
  mode?: RetrievalMode;
  modelId?: string;
  topK?: number;
  autoReadTopK?: number;
  exactPreference?: "auto" | "tgrep" | "rg";
  embeddingProvider?: EmbeddingProvider;
  outDir?: string;
}

export interface PrivateEvalQueryOutcome {
  queryId: string;
  passed: boolean;
  overallVerdict: "PASS" | "FAIL_OUTCOME_GT";
  funnelBucket: "NONE" | "F1_LEXICAL_MISS" | "F3_PRUNED_EARLY" | "F4_SYNTHESIS_OMISSION";
  docRecallAtK: number | null;
  exactMatch: boolean | null;
  tokenF1: number | null;
  retrievedDocIds: string[];
  readDocIds: string[];
  receiptVerified: boolean;
  timingMs: number;
}

export interface PrivateEvalSummary {
  collection: string;
  mode: RetrievalMode;
  datasetPath: string;
  totalQueries: number;
  passCount: number;
  passRate: number;
  meanDocRecallAtK: number | null;
  meanExactMatch: number | null;
  meanTokenF1: number | null;
  receiptsVerifiedCount: number;
  funnelHistogram: Record<string, number>;
  outDir?: string;
  outcomes: PrivateEvalQueryOutcome[];
}

export interface PrivateRsiEvolveOptions {
  traceDirs: ReadonlyArray<string>;
  outDir?: string;
  errorBatchSize?: number;
  guardBatchSize?: number;
}

export interface PrivateRsiRecommendation {
  clusterKey: string;
  funnelBucket: string;
  subCluster: string;
  count: number;
  targetComponents: string[];
  suggestion: string;
}

export interface PrivateRsiReport {
  report: AttributionReport;
  markdown: string;
  recommendations: PrivateRsiRecommendation[];
  jsonOutPath?: string;
  markdownOutPath?: string;
}

function normalizeEvalText(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenizeNormalized(norm: string): string[] {
  return norm ? norm.split(" ").filter(Boolean) : [];
}

function computeTokenF1(predicted: string, expected: string): { exactMatch: boolean; tokenF1: number } {
  const normPred = normalizeEvalText(predicted);
  const normExp = normalizeEvalText(expected);
  const exactMatch = normExp.length > 0 && normPred === normExp;
  const predToks = tokenizeNormalized(normPred);
  const expToks = tokenizeNormalized(normExp);
  if (predToks.length === 0 && expToks.length === 0) {
    return { exactMatch: true, tokenF1: 1.0 };
  }
  if (predToks.length === 0 || expToks.length === 0) {
    return { exactMatch: false, tokenF1: 0.0 };
  }
  const expCounts = new Map<string, number>();
  for (const t of expToks) {
    expCounts.set(t, (expCounts.get(t) ?? 0) + 1);
  }
  let overlap = 0;
  for (const t of predToks) {
    const rem = expCounts.get(t) ?? 0;
    if (rem > 0) {
      overlap += 1;
      expCounts.set(t, rem - 1);
    }
  }
  if (overlap === 0) return { exactMatch, tokenF1: 0.0 };
  const prec = overlap / predToks.length;
  const rec = overlap / expToks.length;
  return {
    exactMatch,
    tokenF1: Number(((2 * prec * rec) / (prec + rec)).toFixed(4)),
  };
}

const EVAL_ABSTENTION_RE = /\b(?:insufficient\s+evidence|cannot\s+be\s+determined|not\s+found\s+in)\b/i;

function hasContiguousTokenSubsequence(haystack: readonly string[], needle: readonly string[]): boolean {
  if (needle.length === 0 || needle.length > haystack.length) return false;
  for (let i = 0; i <= haystack.length - needle.length; i += 1) {
    let matched = true;
    for (let j = 0; j < needle.length; j += 1) {
      if (haystack[i + j] !== needle[j]) {
        matched = false;
        break;
      }
    }
    if (matched) return true;
  }
  return false;
}

export function evaluatePredictedAnswer(
  predicted: string,
  expected: string,
): { exactMatch: boolean; tokenF1: number; spanMatch: boolean; passed: boolean } {
  const boxedMatch = /\\boxed\{([^}]*)\}/.exec(predicted);
  const candidate = boxedMatch?.[1]?.trim() ? boxedMatch[1].trim() : predicted;
  const { exactMatch, tokenF1 } = computeTokenF1(candidate, expected);
  const predToks = tokenizeNormalized(normalizeEvalText(candidate));
  const expToks = tokenizeNormalized(normalizeEvalText(expected));
  const spanMatch = hasContiguousTokenSubsequence(predToks, expToks);
  const isAbstention = EVAL_ABSTENTION_RE.test(candidate) && !EVAL_ABSTENTION_RE.test(expected);
  const passed = !isAbstention && (exactMatch || tokenF1 >= 0.5 || spanMatch);
  return { exactMatch, tokenF1, spanMatch, passed };
}

export function loadPrivateEvalDataset(datasetPath: string): PrivateEvalQueryItem[] {
  const resolved = path.resolve(datasetPath);
  if (!fs.existsSync(resolved)) {
    throw new Error(`Private eval dataset not found: ${resolved}`);
  }
  const items: PrivateEvalQueryItem[] = [];
  const lines = fs.readFileSync(resolved, "utf-8").split(/\r?\n/);
  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(trimmed) as Record<string, unknown>;
    } catch (err) {
      throw new Error(
        `Invalid JSONL at line ${idx + 1} of ${resolved}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const question = String(parsed.question ?? parsed.query ?? "").trim();
    if (!question) {
      throw new Error(`Missing non-empty 'question' at line ${idx + 1} of ${resolved}`);
    }
    const queryId = String(parsed.query_id ?? parsed.id ?? `q_${items.length + 1}`).trim();
    const expectedAnswer =
      typeof parsed.expected_answer === "string"
        ? parsed.expected_answer
        : typeof parsed.answer === "string"
          ? parsed.answer
          : undefined;
    const expectedDocIds = Array.isArray(parsed.expected_doc_ids)
      ? parsed.expected_doc_ids.map(String).filter(Boolean)
      : Array.isArray(parsed.gold_doc_ids)
        ? parsed.gold_doc_ids.map(String).filter(Boolean)
        : undefined;
    items.push({
      query_id: queryId,
      question,
      ...(expectedAnswer !== undefined ? { expected_answer: expectedAnswer } : {}),
      ...(expectedDocIds && expectedDocIds.length > 0 ? { expected_doc_ids: expectedDocIds } : {}),
      ...(parsed.scope && typeof parsed.scope === "object"
        ? { scope: parsed.scope as ScopeFilter }
        : {}),
    });
  });
  return items;
}

export async function runPrivateCollectionEval(
  options: PrivateEvalOptions,
): Promise<PrivateEvalSummary> {
  loadRepoDotEnvSafely();
  const mode: RetrievalMode = options.mode ?? "fast";
  const topK = options.topK ?? 10;
  const autoReadTopK = options.autoReadTopK ?? 3;
  const dataset = loadPrivateEvalDataset(options.datasetPath);
  const registry = new CollectionRegistry(options.dataDir);

  const opened = await openCollectionPrimitives(registry, options.collectionName, {
    exactPreference: options.exactPreference ?? "auto",
    ...(options.embeddingProvider ? { embeddingProvider: options.embeddingProvider } : {}),
  });

  const outDir = options.outDir ? path.resolve(options.outDir) : undefined;
  const sessionsDir = outDir ? path.join(outDir, "sessions") : undefined;
  if (sessionsDir) {
    fs.mkdirSync(sessionsDir, { recursive: true });
  }

  const records: EvalQueryRecordLike[] = [];
  const outcomes: PrivateEvalQueryOutcome[] = [];
  const funnelHistogram: Record<string, number> = {
    NONE: 0,
    F1_LEXICAL_MISS: 0,
    F3_PRUNED_EARLY: 0,
    F4_SYNTHESIS_OMISSION: 0,
  };
  let receiptsVerifiedCount = 0;

  try {
    for (const item of dataset) {
      const parsed = parseFilterDsl(item.question);
      const effectiveScope = mergeScopeFilters(parsed.scope, item.scope);
      const scopedDocIds = resolveScopedDocIds(opened.docsMetadata, effectiveScope);

      const res = await executeStratifiedQuery(opened.primitives, {
        query: item.question,
        mode,
        scope: effectiveScope,
        docsMetadata: opened.docsMetadata,
        maxResults: topK,
        autoReadTopK,
        synthesizeAnswer: mode === "assist" || mode === "agent",
        ...(options.modelId ? { llm: { modelId: options.modelId } } : {}),
        ...(mode === "agent"
          ? {
              agentRunner: createL3AgentRunner({
                store: opened.store,
                backend: opened.primitives.backend,
                modelId: options.modelId,
                implicitDocIdScope: scopedDocIds,
              }),
            }
          : {}),
      });

      const retrievedSet = new Set<string>();
      for (const did of res.searchResult?.retrieved_docids ?? []) retrievedSet.add(did);
      for (const hit of res.searchResult?.hits ?? []) retrievedSet.add(hit.doc_id);
      for (const m of res.exactMatches ?? []) {
        if (m.docId) retrievedSet.add(m.docId);
      }
      const retrievedDocIds = [...retrievedSet];
      const readResults = res.readResults ?? [];
      const readDocIds = [...new Set(readResults.map((r) => r.doc_id))];

      let allReceiptsOk = true;
      for (const rr of readResults) {
        if (rr.receipt) {
          const check = opened.primitives.verifyReceipt(rr.receipt.receipt_id, rr.doc_id);
          if (check.valid) {
            receiptsVerifiedCount += 1;
          } else {
            allReceiptsOk = false;
          }
        }
      }

      let docRecallAtK: number | null = null;
      if (item.expected_doc_ids && item.expected_doc_ids.length > 0) {
        let matched = 0;
        for (const gold of item.expected_doc_ids) {
          if (retrievedSet.has(gold)) matched += 1;
        }
        docRecallAtK = Number((matched / item.expected_doc_ids.length).toFixed(4));
      }

      let exactMatch: boolean | null = null;
      let tokenF1: number | null = null;
      let answerContainedInEvidence = false;
      let predictedAnswerPass = false;
      if (item.expected_answer !== undefined) {
        const expNorm = normalizeEvalText(item.expected_answer);
        const evidenceCorpus = normalizeEvalText(
          [
            ...(readResults.map((r) => r.utf8_text) ?? []),
            ...(res.searchResult?.hits.map((h) => h.preview_snippet) ?? []),
            ...(res.exactMatches?.map((m) => m.preview) ?? []),
          ].join(" "),
        );
        answerContainedInEvidence = expNorm.length > 0 && evidenceCorpus.includes(expNorm);

        if (res.answer !== undefined) {
          const evalRes = evaluatePredictedAnswer(res.answer, item.expected_answer);
          exactMatch = evalRes.exactMatch;
          tokenF1 = evalRes.tokenF1;
          predictedAnswerPass = evalRes.passed;
        } else {
          exactMatch = answerContainedInEvidence;
          tokenF1 = answerContainedInEvidence ? 1.0 : 0.0;
          predictedAnswerPass = answerContainedInEvidence;
        }
      }

      const docsPass = docRecallAtK === null || docRecallAtK >= 1.0;
      const answerPass = item.expected_answer === undefined ? true : predictedAnswerPass;
      const passed = docsPass && answerPass && allReceiptsOk;

      let funnelBucket: PrivateEvalQueryOutcome["funnelBucket"] = "NONE";
      if (!passed) {
        if (docRecallAtK !== null && docRecallAtK === 0) {
          funnelBucket = "F1_LEXICAL_MISS";
        } else if (retrievedDocIds.length === 0) {
          funnelBucket = "F1_LEXICAL_MISS";
        } else if (!docsPass || (item.expected_answer !== undefined && res.answer === undefined)) {
          funnelBucket = "F3_PRUNED_EARLY";
        } else {
          funnelBucket = "F4_SYNTHESIS_OMISSION";
        }
      }
      funnelHistogram[funnelBucket] = (funnelHistogram[funnelBucket] ?? 0) + 1;

      const overallVerdict: PrivateEvalQueryOutcome["overallVerdict"] = passed
        ? "PASS"
        : "FAIL_OUTCOME_GT";

      const record: EvalQueryRecordLike = {
        benchmark_id: options.collectionName,
        total_llm_tokens: 0,
        wall_clock_ms: res.timingMs,
        verdict: {
          query_id: item.query_id,
          eval_track: "HYBRID",
          overall_verdict: overallVerdict,
          tool_and_loop_telemetry: {
            passed: allReceiptsOk,
            turn_count: 1,
            bm25_search_calls: res.searchResult ? 1 : 0,
            read_node_calls: readResults.length,
            violation_reasons: allReceiptsOk ? [] : ["RECEIPT_VERIFICATION_FAILED"],
          },
          trajectory_health: {
            passed: funnelBucket === "NONE",
            funnel_failure_bucket: funnelBucket,
          },
          outcome_quality: {
            evidence_recall_at_k: docRecallAtK ?? (retrievedDocIds.length > 0 ? 1 : 0),
            ...(tokenF1 !== null ? { nugget_coverage_ratio: tokenF1 } : {}),
            boolean_checklist_results: [
              { check_id: "doc_recall", passed: docsPass },
              ...(item.expected_answer !== undefined
                ? [{ check_id: "answer_match", passed: answerPass }]
                : []),
            ],
          },
        },
      };
      records.push(record);
      outcomes.push({
        queryId: item.query_id,
        passed,
        overallVerdict,
        funnelBucket,
        docRecallAtK,
        exactMatch,
        tokenF1,
        retrievedDocIds,
        readDocIds,
        receiptVerified: allReceiptsOk,
        timingMs: res.timingMs,
      });

      if (sessionsDir) {
        const safeId = item.query_id.replace(/[^a-zA-Z0-9._-]/g, "_");
        const sessionPayload: EvalSessionRecordLike = {
          question: item.question,
          ...(res.answer ? { final_answer_text: res.answer } : {}),
          telemetry: {
            searchTraces: [
              {
                sub_queries: (res.decomposedSubQueries ?? [res.cleanQuery]).map((q) => ({
                  qi_text: q,
                })),
              },
            ],
          },
        };
        fs.writeFileSync(
          path.join(sessionsDir, `${safeId}.json`),
          `${JSON.stringify(sessionPayload, null, 2)}\n`,
          "utf-8",
        );
      }
    }
  } finally {
    await opened.close();
  }

  const passCount = outcomes.filter((o) => o.passed).length;
  const recallVals = outcomes.map((o) => o.docRecallAtK).filter((v): v is number => v !== null);
  const emVals = outcomes.map((o) => o.exactMatch).filter((v): v is boolean => v !== null);
  const f1Vals = outcomes.map((o) => o.tokenF1).filter((v): v is number => v !== null);

  const summary: PrivateEvalSummary = {
    collection: options.collectionName,
    mode,
    datasetPath: path.resolve(options.datasetPath),
    totalQueries: outcomes.length,
    passCount,
    passRate: outcomes.length > 0 ? Number((passCount / outcomes.length).toFixed(4)) : 0,
    meanDocRecallAtK:
      recallVals.length > 0
        ? Number((recallVals.reduce((a, b) => a + b, 0) / recallVals.length).toFixed(4))
        : null,
    meanExactMatch:
      emVals.length > 0
        ? Number((emVals.filter(Boolean).length / emVals.length).toFixed(4))
        : null,
    meanTokenF1:
      f1Vals.length > 0
        ? Number((f1Vals.reduce((a, b) => a + b, 0) / f1Vals.length).toFixed(4))
        : null,
    receiptsVerifiedCount,
    funnelHistogram,
    ...(outDir ? { outDir } : {}),
    outcomes,
  };

  if (outDir) {
    fs.writeFileSync(
      path.join(outDir, "run_check_report.json"),
      `${JSON.stringify({ schema_version: "1.0.0", benchmark_id: options.collectionName, records }, null, 2)}\n`,
      "utf-8",
    );
    fs.writeFileSync(
      path.join(outDir, "private_eval_summary.json"),
      `${JSON.stringify(summary, null, 2)}\n`,
      "utf-8",
    );
  }

  return summary;
}

function buildClusterRecommendation(cluster: FailureClusterSummary): string {
  switch (cluster.funnel_bucket) {
    case "F1_LEXICAL_MISS":
      return "Lexical/initial retrieval missed ground-truth documents: enable dense semantic indexing (--build-dense with EmbeddingGemma-2), expand domain synonyms, or escalate queries to assist/agent mode.";
    case "F2_BRIDGE_MISS":
      return "Multi-hop entity bridge broke: compile collection Wiki (--compile-wiki) for entity alias cards or use L3 agent mode with SlotGraph multi-hop decomposition.";
    case "F3_PRUNED_EARLY":
      return "Relevant document was found but pruned before verification: increase --auto-read or topK, or use batch_read / inspect_doc before settling.";
    case "F4_SYNTHESIS_OMISSION":
      return "Evidence was retrieved & read but synthesis failed: inspect PreDeliveryEvaluator / CleanContextFinalizer prompts or switch from fast to assist/agent mode.";
    case "F5_PREMATURE_OR_LOOP":
    default:
      return "Agent exhausted turn/loop budget or stopped early: review stop-loss thresholds, readBatchSize, and prompt instructions for the affected component.";
  }
}

export function runPrivateRsiEvolve(options: PrivateRsiEvolveOptions): PrivateRsiReport {
  if (options.traceDirs.length === 0) {
    throw new Error("runPrivateRsiEvolve requires at least one trace directory.");
  }
  const report = buildAttributionReport(options.traceDirs, {
    ...(options.errorBatchSize !== undefined ? { errorBatchSize: options.errorBatchSize } : {}),
    ...(options.guardBatchSize !== undefined ? { guardBatchSize: options.guardBatchSize } : {}),
  });
  const markdown = renderAttributionMarkdown(report);
  const recommendations: PrivateRsiRecommendation[] = report.prioritized_clusters.map((cluster) => ({
    clusterKey: cluster.cluster_key,
    funnelBucket: cluster.funnel_bucket,
    subCluster: cluster.sub_cluster,
    count: cluster.count,
    targetComponents: [...cluster.recommended_components],
    suggestion: buildClusterRecommendation(cluster),
  }));

  let jsonOutPath: string | undefined;
  let markdownOutPath: string | undefined;
  if (options.outDir) {
    const outDir = path.resolve(options.outDir);
    fs.mkdirSync(outDir, { recursive: true });
    jsonOutPath = path.join(outDir, "rsi_attribution_report.json");
    markdownOutPath = path.join(outDir, "rsi_attribution_report.md");
    fs.writeFileSync(
      jsonOutPath,
      `${JSON.stringify({ report, recommendations }, null, 2)}\n`,
      "utf-8",
    );
    fs.writeFileSync(markdownOutPath, markdown, "utf-8");
  }

  return {
    report,
    markdown,
    recommendations,
    ...(jsonOutPath ? { jsonOutPath } : {}),
    ...(markdownOutPath ? { markdownOutPath } : {}),
  };
}
