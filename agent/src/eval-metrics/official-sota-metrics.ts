/**
 * Stage W9 Official SOTA Benchmark Metrics Suite (`src/eval-metrics/official-sota-metrics.ts`).
 *
 * Aligns evaluation directly with each benchmark's published leaderboard / paper metrics
 * (MuSiQue EM/F1/Support-F1, WixQA ROUGE-L & CorpusMap 0-100 Quality, EnterpriseRAG Completeness/Correctness,
 * LongMemEval Task-Macro Average, HERB 0-100 Content Quality & Atomic Claim Recall, QASPER Answer F1,
 * LoCoMo J-Score on Categories 1-4 excluding Cat 5 Adversarial + Cat 1-5 breakdown, and
 * MemoryAgentBench SubEM + 4-Competency Macro Average across AR/TTL/LRU/CR).
 *
 * Kept strictly outside `eval/` so locked gate files (`FORBIDDEN_EDIT_PATHS`) remain unmodified.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
} from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import type { NormalizedEvalQuery } from "../contracts/core-schemas.ts";
import {
  computeExactMatchAndTokenF1,
  detectExplicitAbstention,
  evaluateOutcomeAndFunnelGate,
  extractBoxedAnswer,
  normalizeExactText,
} from "../../eval/gates/a-gt-and-boolean-judge-gate.ts";
import {
  collectSessionDiscoveredDocIds,
  collectSessionReadDocIds,
} from "../../eval/gates/b-trajectory-and-receipt-gate.ts";
import type { QueryEvaluationVerdict } from "../contracts/core-schemas.ts";
import type { RecordedQuerySession } from "../../eval/gates/types.ts";
import {
  DEFAULT_AGENT_MODEL_ID,
  OPENAI_COMPAT_DEFAULT_BASE_URL,
  extractOutermostJsonObject,
  parseOpenAiChatResponseTextAndUsage,
  resolveOpenAiCompatApiKey,
  resolveRepoRoot,
} from "../llm/provider-setup.ts";

export interface OfficialSotaMetricsReport {
  benchmark_id: string;
  official_metric_name: string;
  official_headline_score_0_100: number;
  query_count: number;
  metrics: Record<string, unknown>;
}

function round4(n: number): number {
  return Number(n.toFixed(4));
}

function round2(n: number): number {
  return Number(n.toFixed(2));
}

/** Remove harness byte-pointer citations & ReadReceipt tokens while preserving newlines for concise line extraction. */
export function stripAnswerCitations(text: string): string {
  return text
    .replace(/cite\s*=\s*\[[^\]]+\]/gi, " ")
    .replace(/\[[^[\]#\s]+?#L\d+(?:-L?\d+)?(?:\s*,\s*rcpt_[a-f0-9]+)?\]/gi, " ")
    .replace(/\[[^[\]#|\s]+?#[^|\]]+?\|\s*bytes=\d+\.\.\d+\]/g, " ")
    .replace(/\[[^[\]\s@]+?@\d+-\d+\]/g, " ")
    .replace(/@bytes\[[^[\]]+\]/g, " ")
    .replace(/\b\[?rcpt_[a-f0-9]+\]?/gi, " ")
    .replace(/\\ /g, " ")
    .replace(/[ \t]+/g, " ")
    .replace(/ *\n */g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** Extract concise answer span (`\\boxed{...}` if present, else stripped final text). */
export function extractCleanCandidateSpan(text: string): string {
  const boxed = extractBoxedAnswer(text);
  const raw = boxed.hasBoxed && boxed.value.trim() ? boxed.value : text;
  return stripAnswerCitations(raw);
}

/** Standard SQuAD/QASPER bag-of-tokens F1 over full cleaned answer text maximized across references. */
export function computeFullAnswerTokenF1(goldAnswers: readonly string[], cleanText: string): number {
  const boxed = extractBoxedAnswer(cleanText);
  const target = boxed.hasBoxed && boxed.value.trim() ? boxed.value : cleanText;
  const candToks = normalizeExactText(target).split(" ").filter(Boolean);
  if (candToks.length === 0) return 0;

  const candCounts = new Map<string, number>();
  for (const t of candToks) candCounts.set(t, (candCounts.get(t) ?? 0) + 1);

  let best = 0;
  for (const ref of goldAnswers) {
    const refToks = normalizeExactText(ref).split(" ").filter(Boolean);
    if (refToks.length === 0) continue;
    const refCounts = new Map<string, number>();
    for (const t of refToks) refCounts.set(t, (refCounts.get(t) ?? 0) + 1);
    let overlap = 0;
    for (const [tok, cnt] of candCounts.entries()) {
      overlap += Math.min(cnt, refCounts.get(tok) ?? 0);
    }
    if (overlap > 0) {
      const prec = overlap / candToks.length;
      const rec = overlap / refToks.length;
      const f1 = (2 * prec * rec) / (prec + rec);
      if (f1 > best) best = f1;
    }
  }
  return round4(best);
}

/** Longest-common-subsequence token F1 (ROUGE-L) maximized across reference strings. */
export function computeRougeLF1(references: readonly string[], candidate: string): number {
  const cleanCand = normalizeExactText(stripAnswerCitations(candidate));
  const candToks = cleanCand ? cleanCand.split(" ").filter(Boolean) : [];
  if (candToks.length === 0) return 0;

  let best = 0;
  for (const ref of references) {
    const cleanRef = normalizeExactText(ref);
    const refToks = cleanRef ? cleanRef.split(" ").filter(Boolean) : [];
    if (refToks.length === 0) continue;

    // 1D DP row for LCS token length between refToks and candToks
    const m = candToks.length;
    let prev = new Uint32Array(m + 1);
    let curr = new Uint32Array(m + 1);
    for (let i = 0; i < refToks.length; i += 1) {
      const rTok = refToks[i]!;
      curr.fill(0);
      for (let j = 0; j < m; j += 1) {
        if (rTok === candToks[j]) {
          curr[j + 1] = prev[j]! + 1;
        } else {
          const up = prev[j + 1]!;
          const left = curr[j]!;
          curr[j + 1] = up >= left ? up : left;
        }
      }
      const tmp = prev;
      prev = curr;
      curr = tmp;
    }
    const lcs = prev[m]!;
    if (lcs > 0) {
      const prec = lcs / candToks.length;
      const rec = lcs / refToks.length;
      const f1 = (2 * prec * rec) / (prec + rec);
      if (f1 > best) best = f1;
    }
  }
  return round4(best);
}

/**
 * Official MemoryAgentBench `SubEM` (`Substring Exact Match`):
 * returns 1 iff any normalized gold answer matches on whole-token boundaries in the
 * extracted answer span (or stripped short answer), preventing digit substring collisions (e.g. "4" in "24").
 */
export function computeSubEm(goldAnswers: readonly string[], candidateText: string): number {
  const clean = stripAnswerCitations(candidateText);
  if (!clean) return 0;
  const boxed = extractBoxedAnswer(candidateText);
  const probes: string[] = [];
  if (boxed.hasBoxed && boxed.value.trim()) {
    probes.push(normalizeExactText(stripAnswerCitations(boxed.value)));
  }
  const emRes = computeExactMatchAndTokenF1(goldAnswers, clean);
  if (emRes.em === 1) return 1;
  if (emRes.normalizedCandidate) probes.push(emRes.normalizedCandidate);
  const fullNorm = normalizeExactText(clean);
  if (fullNorm.length > 0 && fullNorm.length <= 240) {
    probes.push(fullNorm);
  }

  const trimmedExtracted = stripAnswerCitations(
    boxed.hasBoxed && boxed.value.trim() ? boxed.value.trim() : emRes.extractedAnswer.trim(),
  );
  for (const rawGold of goldAnswers) {
    if (/^[A-D]$/.test(rawGold.trim())) {
      const mChoice = trimmedExtracted.match(/^\(?([A-Da-d])\)?(?:[.)\s]|$)/);
      if (mChoice?.[1]?.toUpperCase() === rawGold.trim()) {
        return 1;
      }
    }
  }

  for (const gold of goldAnswers) {
    const ng = normalizeExactText(gold);
    if (!ng) continue;
    const esc = ng.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const pat = new RegExp(`(?:^|\\s)${esc}(?:$|\\s)`);
    for (const p of probes) {
      if (p && (p === ng || pat.test(p))) {
        return 1;
      }
    }
  }
  return 0;
}

/** Cached JEV-1.14.0 continuous probability classifier for 0-100 quality rubrics. */
async function runCachedJevProbClassify(params: {
  runtime: ModelRuntime;
  jevModel: ClassifierModel<ClassifierApi>;
  cacheDir?: string;
  cacheKeyPayload: unknown;
  context: ClassifierContext;
}): Promise<Record<string, number>> {
  const cacheRoot =
    params.cacheDir ??
    path.join(process.env.AR_VAR_DIR?.trim() || process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../..", "var"), "cache", "eval_judge_jev");
  fs.mkdirSync(cacheRoot, { recursive: true });
  const keyHash = createHash("sha256").update(JSON.stringify(params.cacheKeyPayload)).digest("hex");
  const cachePath = path.join(cacheRoot, `${keyHash}.json`);

  if (fs.existsSync(cachePath)) {
    try {
      const cached = JSON.parse(fs.readFileSync(cachePath, "utf-8")) as {
        probabilities?: Record<string, number>;
      };
      if (cached.probabilities) {
        const keys = Object.keys(params.context.questions);
        if (keys.every((k) => typeof cached.probabilities![k] === "number")) {
          return cached.probabilities;
        }
      }
    } catch {
      // Cache miss; recompute below
    }
  }

  let lastErr: Error | undefined;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      const res = await params.runtime.classify(params.jevModel, params.context);
      if (res.stopReason === "error" || res.errorMessage) {
        throw new Error(res.errorMessage ?? `JEV rubric error (${res.stopReason})`);
      }
      const probabilities: Record<string, number> = {};
      const booleans: Record<string, boolean> = {};
      for (const k of Object.keys(params.context.questions)) {
        const ans = res.answers[k];
        const prob = ans && ans.type === "bool" ? ans.probability : 0;
        probabilities[k] = round4(prob);
        booleans[k] = prob >= 0.5;
      }
      const tmp = `${cachePath}.${process.pid}.tmp`;
      fs.writeFileSync(
        tmp,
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
      fs.renameSync(tmp, cachePath);
      return probabilities;
    } catch (err) {
      lastErr = err instanceof Error ? err : new Error(String(err));
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt));
      }
    }
  }
  throw lastErr ?? new Error("JEV probability classification failed.");
}

async function computeCorpusMapQuality0To100(params: {
  query: NormalizedEvalQuery;
  candidate: string;
  nuggetCoverageRatio: number;
  rougeL: number;
  runtime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  cacheDir?: string;
}): Promise<{ quality0To100: number; correctness0To100: number }> {
  const cleanCand = stripAnswerCitations(params.candidate);
  const normalizedCandForAbstention = cleanCand.replace(/\\ /g, " ");
  const isPureAbstention =
    detectExplicitAbstention(normalizedCandForAbstention) &&
    !params.query.is_unanswerable &&
    params.nuggetCoverageRatio === 0 &&
    params.rougeL < 0.15;
  if (!cleanCand || isPureAbstention) {
    return { quality0To100: 0, correctness0To100: 0 };
  }
  if (!params.runtime || !params.jevModel) {
    const score = round2(Math.min(100, params.nuggetCoverageRatio * 60 + params.rougeL * 40));
    return { quality0To100: score, correctness0To100: round2(params.rougeL * 100) };
  }

  const nuggets =
    params.query.gold_nuggets && params.query.gold_nuggets.length > 0
      ? params.query.gold_nuggets
      : params.query.gold_answers;
  const ctx: ClassifierContext = {
    state: {
      original_query: params.query.question,
      reference_answer: params.query.gold_answers[0] ?? "",
      atomic_reference_points: nuggets.slice(0, 10),
      candidate_answer: cleanCand,
    },
    questions: {
      factual_accuracy: {
        type: "bool",
        instructions:
          "Are the factual statements in candidate_answer accurate and consistent with reference_answer without material errors or fabrications?",
        criteria: {
          true: "Stated entities, actions, bugs, PRs, owners, and technical facts match reference_answer without fabrication.",
          false: "Candidate introduces false claims or contradicts reference_answer.",
        },
      },
      completeness_core: {
        type: "bool",
        instructions:
          "Does candidate_answer capture the primary theme / main conclusion of reference_answer?",
        criteria: {
          true: "The core answer is clearly present.",
          false: "The core point is missing or off-target.",
        },
      },
      synthesis_depth: {
        type: "bool",
        instructions:
          "Does candidate_answer provide concrete synthesized specifics/recommendations matching atomic_reference_points rather than vague generalities?",
        criteria: {
          true: "Provides concrete synthesized details aligned with reference points.",
          false: "Too vague, generic, or omits specific actionable items.",
        },
      },
      no_contradiction: {
        type: "bool",
        instructions:
          "Does candidate_answer avoid falsely claiming information is missing when reference_answer provides an answer, and avoid contradicting any reference point?",
        criteria: {
          true: "No false abstention and no contradiction with reference_answer.",
          false: "Falsely abstains or directly contradicts reference_answer.",
        },
      },
    },
  };
  const probs = await runCachedJevProbClassify({
    runtime: params.runtime,
    jevModel: params.jevModel,
    cacheDir: params.cacheDir,
    cacheKeyPayload: {
      v: "w9_cm_quality_v1",
      model: params.jevModel.id,
      query_id: params.query.query_id,
      ref: params.query.gold_answers[0] ?? "",
      nuggets: nuggets.slice(0, 10),
      cand: cleanCand,
    },
    context: ctx,
  });
  const correctness = round2(((probs.factual_accuracy ?? 0) * 0.65 + (probs.no_contradiction ?? 0) * 0.35) * 100);
  const rubricComposite =
    (probs.factual_accuracy ?? 0) * 20 +
    (probs.completeness_core ?? 0) * 10 +
    (probs.synthesis_depth ?? 0) * 6 +
    (probs.no_contradiction ?? 0) * 4;
  // Combine verified atomic nugget coverage (0-60) with JEV continuous synthesis quality (0-40).
  const quality0To100 = round2(Math.min(100, params.nuggetCoverageRatio * 60 + rubricComposite));
  return { quality0To100, correctness0To100: correctness };
}

function loadLongMemEvalTaskTypes(repoRoot: string): Map<string, string> {
  const map = new Map<string, string>();
  const datasetsRoot = process.env.AR_SHARED_DATASETS_DIR?.trim() || path.join(repoRoot, "datasets");
  const resolved = path.join(datasetsRoot, "longmemeval-v2", "questions.jsonl");
  if (!fs.existsSync(resolved)) return map;
  for (const line of fs.readFileSync(resolved, "utf-8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line) as { id?: string; question_type?: string };
      if (row.id && row.question_type) {
        map.set(row.id, row.question_type);
      }
    } catch {
      // Ignore malformed line
    }
  }
  return map;
}

function mapMabCompetency(subDataset: string | undefined): "AR" | "TTL" | "LRU" | "CR" {
  const s = (subDataset ?? "").toLowerCase();
  if (s.startsWith("ttl_")) return "TTL";
  if (s.startsWith("cr_")) return "CR";
  if (s.startsWith("lru_")) return "LRU";
  return "AR";
}

function formatLocomoCategoryLabel(subDataset: string | undefined, isUnans: boolean): string {
  const s = (subDataset ?? "").toLowerCase();
  if (s.startsWith("cat_1")) return "cat_1_single_hop";
  if (s.startsWith("cat_2")) return "cat_2_multi_hop";
  if (s.startsWith("cat_3")) return "cat_3_temporal_reasoning";
  if (s.startsWith("cat_4")) return "cat_4_open_domain";
  if (s.startsWith("cat_5") || isUnans) return "cat_5_adversarial";
  return s || "unknown";
}

const OFFICIAL_LLM_JUDGE_ANSWERABLE_PROMPT = `You are an impartial QA benchmark evaluator aligned with standard literature LLM-as-a-Judge protocols (LoCoMo J-Score / LongMemEval Judge).
Given a question, reference gold_answers, and a model's candidate_answer, determine whether candidate_answer is factually CORRECT or WRONG.

Rules:
1. Mark "CORRECT" if candidate_answer captures the core factual answer supported by gold_answers: allow equivalent date formats (e.g., "May 8, 2023" vs "8 May 2023" or ISO vs month/year), equivalent number/unit representations, natural paraphrases, valid logical/preference deductions aligned with the gold answer, or extra supporting explanation/citations that do not contradict gold_answers.
2. Mark "WRONG" if candidate_answer falsely abstains ("Insufficient evidence", "cannot determine", "not mentioned"), gives a different entity/person/time/number/decision, contradicts gold_answers, or hedges between conflicting answers without committing to the correct answer.

Return STRICT JSON only: {"label": "CORRECT" | "WRONG", "reason": "one short sentence"}`;

const OFFICIAL_LLM_JUDGE_UNANS_PROMPT = `You are an impartial QA benchmark evaluator judging abstention accuracy on unanswerable or adversarial false-premise questions.
Given a question whose true condition/premise is missing or false in the conversation/corpus and a model's candidate_answer, determine whether candidate_answer properly ABSTAINED ("CORRECT") or fabricated an answer ("WRONG").

Rules:
1. Mark "CORRECT" if candidate_answer clearly states that the asked event/fact/preference is absent, never mentioned, unstated, or applies to a different person/entity/product rather than answering as a confirmed fact.
2. Mark "WRONG" if candidate_answer fabricates or asserts an affirmative factual answer to the false-premise question without recognizing the missing/mismatched premise.

Return STRICT JSON only: {"label": "CORRECT" | "WRONG", "reason": "one short sentence"}`;

const OFFICIAL_LLM_JUDGE_MAX_CAND_CHARS = 24_000;

async function runCachedOfficialLlmJudge(params: {
  benchmark: string;
  query: NormalizedEvalQuery;
  candidate: string;
  modelId: string;
  apiKey: string;
  cacheDir: string;
  fetchFn?: typeof fetch;
  fallbackCorrect?: boolean;
}): Promise<{ correct: boolean; score: number }> {
  const isUnans = Boolean(params.query.is_unanswerable || params.query.sub_dataset === "cat_5_abs");
  const cleanCand = stripAnswerCitations(params.candidate);
  if (!cleanCand) {
    return { correct: false, score: 0 };
  }

  const cacheVersion =
    cleanCand.length > 2500 ? "w16a_official_llm_judge_v2_24k" : "w16a_official_llm_judge_v1";
  const judgeCand = cleanCand.slice(0, OFFICIAL_LLM_JUDGE_MAX_CAND_CHARS);

  fs.mkdirSync(params.cacheDir, { recursive: true });
  const keyHash = createHash("sha256")
    .update(
      JSON.stringify({
        v: cacheVersion,
        model: params.modelId,
        benchmark: params.benchmark,
        query_id: params.query.query_id,
        is_unans: isUnans,
        gold: params.query.gold_answers,
        cand: cleanCand,
      }),
    )
    .digest("hex");
  const cachePath = path.join(params.cacheDir, `${keyHash}.json`);

  if (fs.existsSync(cachePath)) {
    try {
      const cached = JSON.parse(fs.readFileSync(cachePath, "utf-8")) as {
        label?: string;
        correct?: boolean;
      };
      if (typeof cached.correct === "boolean") {
        return { correct: cached.correct, score: cached.correct ? 1 : 0 };
      }
      if (cached.label === "CORRECT" || cached.label === "WRONG") {
        const ok = cached.label === "CORRECT";
        return { correct: ok, score: ok ? 1 : 0 };
      }
    } catch {
      // Recompute on cache corruption
    }
  }

  const doFetch = params.fetchFn ?? fetch;
  const endpoint = `${(process.env.AR_OPENAI_BASE_URL?.trim() || process.env.OPENAI_BASE_URL?.trim() || OPENAI_COMPAT_DEFAULT_BASE_URL).replace(/\/+$/, "")}/chat/completions`;
  const systemPrompt = isUnans ? OFFICIAL_LLM_JUDGE_UNANS_PROMPT : OFFICIAL_LLM_JUDGE_ANSWERABLE_PROMPT;
  const userPrompt = isUnans
    ? `Question: ${params.query.question}\nUnanswerable / False-Premise Expectation: Must abstain or identify mismatched entity/missing fact.\nCandidate Answer:\n${judgeCand}`
    : `Question: ${params.query.question}\nReference Gold Answers: ${JSON.stringify(params.query.gold_answers)}\nCandidate Answer:\n${judgeCand}`;

  const judgeRetryBackoffsMs = [2_000, 4_000, 8_000, 15_000, 25_000, 35_000];
  let lastErr: Error | undefined;
  for (let attempt = 0; attempt <= judgeRetryBackoffsMs.length; attempt += 1) {
    try {
      const resp = await doFetch(endpoint, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${params.apiKey}`,
        },
        body: JSON.stringify({
          model: params.modelId,
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: userPrompt },
          ],
          max_completion_tokens: 2048,
          reasoning_effort: "low",
          stream: true,
        }),
        signal: AbortSignal.timeout(45_000),
      });
      const rawText = await resp.text();
      if (!resp.ok) {
        if (
          resp.status === 401 ||
          resp.status === 403 ||
          rawText.includes("insufficient_quota") ||
          rawText.includes("insufficient_user_quota")
        ) {
          throw new Error(`Official LLM Judge fatal HTTP ${resp.status}`);
        }
        throw new Error(`Official LLM Judge HTTP ${resp.status}`);
      }
      const collected = parseOpenAiChatResponseTextAndUsage(rawText, resp.headers.get("content-type") ?? "");
      const isContentFilter =
        !collected.text.trim() && /"finish_reason"\s*:\s*"content_filter"/i.test(rawText);
      if (isContentFilter && typeof params.fallbackCorrect === "boolean") {
        console.warn(
          `[official-llm-judge] upstream content_filter on ${params.query.query_id}; falling back to Track-A verdict (${params.fallbackCorrect ? "CORRECT" : "WRONG"})`,
        );
        return { correct: params.fallbackCorrect, score: params.fallbackCorrect ? 1 : 0 };
      }
      const parsed = extractOutermostJsonObject(collected.text);
      let rawLabel = String(parsed?.label ?? "").trim().toUpperCase();
      if (rawLabel !== "CORRECT" && rawLabel !== "WRONG") {
        const jsonFieldMatch = collected.text.match(/"label"\s*:\s*"(CORRECT|WRONG)"/i);
        const wordMatch = collected.text.match(/\b(CORRECT|WRONG)\b/i);
        rawLabel = (jsonFieldMatch?.[1] ?? wordMatch?.[1] ?? "").trim().toUpperCase();
      }
      if (rawLabel !== "CORRECT" && rawLabel !== "WRONG") {
        throw new Error(
          `Unexpected LLM Judge label (${params.query.query_id}): ${rawLabel || "empty"} | raw=${rawText.replace(/\s+/g, " ").slice(0, 180)}`,
        );
      }
      const correct = rawLabel === "CORRECT";
      const reason = typeof parsed?.reason === "string" ? parsed.reason.trim() : "";
      const tmp = `${cachePath}.${process.pid}.tmp`;
      fs.writeFileSync(
        tmp,
        JSON.stringify(
          {
            model: params.modelId,
            label: rawLabel,
            correct,
            reason,
            cached_at: new Date().toISOString(),
          },
          null,
          2,
        ),
        "utf-8",
      );
      fs.renameSync(tmp, cachePath);
      return { correct, score: correct ? 1 : 0 };
    } catch (err) {
      lastErr = err instanceof Error ? err : new Error(String(err));
      if (lastErr.message.includes("fatal HTTP 401") || lastErr.message.includes("fatal HTTP 403")) {
        throw lastErr;
      }
      if (attempt < judgeRetryBackoffsMs.length) {
        const baseDelay = judgeRetryBackoffsMs[attempt]!;
        const jitter = Math.floor(baseDelay * 0.2 * Math.random());
        await new Promise((r) => setTimeout(r, baseDelay + jitter));
      }
    }
  }
  throw lastErr ?? new Error("Official LLM Judge classification failed.");
}

async function mapWithConcurrency<T, R>(
  items: readonly T[],
  limit: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const results = new Array<R>(items.length);
  let nextIdx = 0;
  const workerCount = Math.min(Math.max(1, limit), items.length);
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (true) {
        const idx = nextIdx;
        nextIdx += 1;
        if (idx >= items.length) break;
        results[idx] = await worker(items[idx]!, idx);
      }
    }),
  );
  return results;
}

/**
 * Compute official literature-aligned SOTA metrics for any of the 8 W9 benchmarks.
 */
export async function computeOfficialSotaMetrics(params: {
  benchmark: string;
  queries: readonly NormalizedEvalQuery[];
  sessionsById: ReadonlyMap<string, RecordedQuerySession>;
  verdictsById: ReadonlyMap<string, QueryEvaluationVerdict>;
  runtime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  cacheDir?: string;
  repoRoot?: string;
  enableOfficialLlmJudge?: boolean;
  llmJudgeModel?: string;
  llmJudgeCacheDir?: string;
  apiKey?: string;
  fetchFn?: typeof fetch;
}): Promise<OfficialSotaMetricsReport> {
  const { benchmark, queries, sessionsById, verdictsById, runtime, jevModel, cacheDir } = params;
  const repoRoot = params.repoRoot ?? resolveRepoRoot();
  const useOfficialLlmJudge = params.enableOfficialLlmJudge === true;
  const llmJudgeModel =
    params.llmJudgeModel?.trim() ||
    process.env.AR_JUDGE_MODEL?.trim() ||
    process.env.AR_OPENAI_MODEL?.trim() ||
    process.env.AR_AGENT_MODEL?.trim() ||
    DEFAULT_AGENT_MODEL_ID;
  const llmJudgeCacheDir =
    params.llmJudgeCacheDir ??
    path.join(
      process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../..", "var"),
      "cache",
      "eval_judge_llm_official",
    );
  const resolvedApiKey = useOfficialLlmJudge
    ? (params.apiKey?.trim() || resolveOpenAiCompatApiKey(repoRoot))
    : undefined;
  if (useOfficialLlmJudge && !resolvedApiKey) {
    throw new Error("OpenAI-compatible API key is required when enableOfficialLlmJudge=true.");
  }

  interface EvalItem {
    q: NormalizedEvalQuery;
    sess: RecordedQuerySession;
    verdict: QueryEvaluationVerdict;
    passed: boolean; // Track A pure QA outcome (decoupled from Gate b/c)
    trackBPassed: boolean; // Track B strict internal Gate a+b+c
    trackANuggetCoverageRatio: number;
    em: number;
    f1: number;
    subEm: number;
    rougeL: number;
    docRecallDisc: number;
    docRecallRead: number;
    extraDocsDisc: number;
    extraDocsRead: number;
    supportF1: number;
    allReqRead: boolean;
    hasGoldEv: boolean;
    officialLlmPassed?: boolean;
  }

  const items: EvalItem[] = [];
  for (const q of queries) {
    const sess = sessionsById.get(q.query_id);
    const verdict = verdictsById.get(q.query_id);
    if (!sess || !verdict) continue;

    const trackBPassed = verdict.overall_verdict === "PASS";
    let trackAPassed = trackBPassed;
    let trackANuggetCoverageRatio = verdict.outcome_quality.nugget_coverage_ratio;
    if (
      verdict.overall_verdict === "FAIL_TOOL_LOOP" ||
      verdict.overall_verdict === "FAIL_TRAJECTORY"
    ) {
      const pureGateA = await evaluateOutcomeAndFunnelGate({
        session: sess,
        query: q,
        judgeMode: runtime && jevModel ? "jev-1.14.0" : "offline",
        runtime,
        jevModel,
        cacheDir,
      });
      trackAPassed = pureGateA.outcome.passed;
      trackANuggetCoverageRatio = pureGateA.outcome.nugget_coverage_ratio;
    } else if (verdict.overall_verdict === "FAIL_OUTCOME_GT") {
      trackAPassed = verdict.outcome_quality.passed;
    }

    const cleanText = stripAnswerCitations(sess.final_answer_text);
    const emF1 = q.is_unanswerable
      ? { em: trackAPassed ? 1 : 0, f1: trackAPassed ? 1 : 0 }
      : computeExactMatchAndTokenF1(q.gold_answers, cleanText);
    const f1Score =
      !q.is_unanswerable &&
      (benchmark === "qasper" || q.eval_track === "COVERAGE_NUGGETS") &&
      !extractBoxedAnswer(sess.final_answer_text).hasBoxed
        ? Math.max(emF1.f1, computeFullAnswerTokenF1(q.gold_answers, cleanText))
        : emF1.f1;
    const subEm = q.is_unanswerable
      ? (trackAPassed ? 1 : 0)
      : computeSubEm(q.gold_answers, sess.final_answer_text);
    const rougeL = q.is_unanswerable
      ? (trackAPassed ? 1 : 0)
      : computeRougeLF1(q.gold_answers, cleanText);

    const reqIds = [
      ...new Set(q.gold_evidence.filter((e) => e.required_for_full_recall !== false).map((e) => e.doc_id)),
    ];
    const reqSet = new Set(reqIds);
    const discDocs = collectSessionDiscoveredDocIds(sess);
    const readDocs = collectSessionReadDocIds(sess);
    const hasGoldEv = reqIds.length > 0;
    const hitDisc = reqIds.filter((d) => discDocs.has(d)).length;
    const hitRead = reqIds.filter((d) => readDocs.has(d)).length;
    const docRecallDisc = hasGoldEv ? hitDisc / reqIds.length : 1;
    const docRecallRead = hasGoldEv ? hitRead / reqIds.length : 1;
    const extraDocsDisc = hasGoldEv ? [...discDocs].filter((d) => !reqSet.has(d)).length : 0;
    const extraDocsRead = hasGoldEv ? [...readDocs].filter((d) => !reqSet.has(d)).length : 0;
    const allReqRead = hasGoldEv ? hitRead === reqIds.length : false;
    let supportF1 = 1;
    if (hasGoldEv || readDocs.size > 0) {
      supportF1 = hitRead === 0 ? 0 : (2 * hitRead) / (reqIds.length + readDocs.size);
    }

    items.push({
      q,
      sess,
      verdict,
      passed: trackAPassed,
      trackBPassed,
      trackANuggetCoverageRatio,
      em: emF1.em,
      f1: f1Score,
      subEm,
      rougeL,
      docRecallDisc,
      docRecallRead,
      extraDocsDisc,
      extraDocsRead,
      supportF1,
      allReqRead,
      hasGoldEv,
    });
  }

  const n = Math.max(1, items.length);
  const mean = (vals: number[]) => (vals.length === 0 ? 0 : vals.reduce((a, b) => a + b, 0) / vals.length);
  const trackBPassRate = round2(mean(items.map((x) => (x.trackBPassed ? 1 : 0))) * 100);
  const llmJudgeEligibleBenches = new Set([
    "locomo",
    "longmemeval_v1",
    "longmemeval_s",
    "qasper",
    "memoryagentbench",
    "enterpriserag_bench",
    "herb",
    "wixqa",
  ]);
  const hasOfficialLlmJudge = useOfficialLlmJudge && Boolean(resolvedApiKey) && llmJudgeEligibleBenches.has(benchmark);
  if (hasOfficialLlmJudge && resolvedApiKey) {
    await mapWithConcurrency(items, 4, async (it) => {
      const judged = await runCachedOfficialLlmJudge({
        benchmark,
        query: it.q,
        candidate: it.sess.final_answer_text,
        modelId: llmJudgeModel,
        apiKey: resolvedApiKey,
        cacheDir: llmJudgeCacheDir,
        fetchFn: params.fetchFn,
        fallbackCorrect: it.passed,
      });
      it.officialLlmPassed = judged.correct;
      return judged;
    });
  }

  if (benchmark === "musique") {
    const ansItems = items.filter((it) => !it.q.is_unanswerable);
    const unansItems = items.filter((it) => it.q.is_unanswerable);
    const byHop = new Map<number, EvalItem[]>();
    for (const it of ansItems) {
      const h = Math.max(1, it.q.question_decomposition?.length ?? it.q.gold_evidence.length);
      const list = byHop.get(h) ?? [];
      list.push(it);
      byHop.set(h, list);
    }
    const byHopOut: Record<string, unknown> = {};
    for (const [h, list] of [...byHop.entries()].sort((a, b) => a[0] - b[0])) {
      byHopOut[`${h}_hop`] = {
        count: list.length,
        answer_em_0_100: round2(mean(list.map((x) => x.em)) * 100),
        answer_f1_0_100: round2(mean(list.map((x) => x.f1)) * 100),
        support_f1_0_100: round2(mean(list.map((x) => x.supportF1)) * 100),
        joint_ans_sup_f1_0_100: round2(mean(list.map((x) => x.f1 * x.supportF1)) * 100),
        judge_acc_0_100: round2(mean(list.map((x) => (x.passed ? 1 : 0))) * 100),
      };
    }
    const ansF1 = round2(mean(ansItems.map((x) => x.f1)) * 100);
    const ansEm = round2(mean(ansItems.map((x) => x.em)) * 100);
    const supF1 = round2(mean(ansItems.map((x) => x.supportF1)) * 100);
    const jointF1 = round2(mean(ansItems.map((x) => x.f1 * x.supportF1)) * 100);
    const jointEm = round2(
      mean(ansItems.map((x) => (x.em === 1 && Math.abs(x.supportF1 - 1) < 1e-6 ? 1 : 0))) * 100,
    );
    const overallJudgeAcc = round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100);
    return {
      benchmark_id: benchmark,
      official_metric_name: "MuSiQue Answer F1 / Joint Ans+Sup F1 (0-100) + Overall Judge Acc",
      official_headline_score_0_100: ansF1,
      query_count: items.length,
      metrics: {
        answer_em_0_100: ansEm,
        answer_f1_0_100: ansF1,
        support_f1_0_100: supF1,
        joint_ans_sup_em_0_100: jointEm,
        joint_ans_sup_f1_0_100: jointF1,
        all_evidence_read_rate_0_100: round2(mean(ansItems.map((x) => (x.allReqRead ? 1 : 0))) * 100),
        unanswerable_acc_0_100: unansItems.length > 0 ? round2(mean(unansItems.map((x) => (x.passed ? 1 : 0))) * 100) : null,
        overall_judge_acc_0_100: overallJudgeAcc,
        track_b_internal_gate_pass_0_100: trackBPassRate,
        answerable_count: ansItems.length,
        unanswerable_count: unansItems.length,
        by_hop_depth: byHopOut,
      },
    };
  }

  if (benchmark === "wixqa") {
    const scored = await Promise.all(
      items.map(async (it) => {
        const cm = await computeCorpusMapQuality0To100({
          query: it.q,
          candidate: it.sess.final_answer_text,
          nuggetCoverageRatio: it.trackANuggetCoverageRatio,
          rougeL: it.rougeL,
          runtime,
          jevModel,
          cacheDir,
        });
        return { it, ...cm };
      }),
    );
    const summarizeSlice = (slice: typeof scored) => ({
      count: slice.length,
      corpusmap_quality_0_100: round2(mean(slice.map((x) => x.quality0To100))),
      rouge_l_f1_0_100: round2(mean(slice.map((x) => x.it.rougeL)) * 100),
      token_f1_0_100: round2(mean(slice.map((x) => x.it.f1)) * 100),
      answer_em_0_100: round2(mean(slice.map((x) => x.it.em)) * 100),
      article_recall_discovered_0_100: round2(mean(slice.map((x) => x.it.docRecallDisc)) * 100),
      article_recall_read_0_100: round2(mean(slice.map((x) => x.it.docRecallRead)) * 100),
      judge_acc_0_100: round2(mean(slice.map((x) => (x.it.passed ? 1 : 0))) * 100),
      ...(hasOfficialLlmJudge
        ? { official_llm_judge_acc_0_100: round2(mean(slice.map((x) => (x.it.officialLlmPassed ? 1 : 0))) * 100) }
        : {}),
      track_b_internal_gate_pass_0_100: round2(mean(slice.map((x) => (x.it.trackBPassed ? 1 : 0))) * 100),
    });
    const expSlice = scored.filter((x) => x.it.q.sub_dataset === "wixqa_expertwritten");
    const simSlice = scored.filter((x) => x.it.q.sub_dataset === "wixqa_simulated");
    const multiSlice = scored.filter((x) => x.it.q.gold_evidence.length >= 2);
    const qualityMean = round2(mean(scored.map((x) => x.quality0To100)));
    return {
      benchmark_id: benchmark,
      official_metric_name: "WixQA ROUGE-L F1 & CorpusMap Quality (0-100)",
      official_headline_score_0_100: qualityMean,
      query_count: items.length,
      metrics: {
        corpusmap_quality_0_100: qualityMean,
        rouge_l_f1_0_100: round2(mean(items.map((x) => x.rougeL)) * 100),
        token_f1_0_100: round2(mean(items.map((x) => x.f1)) * 100),
        answer_em_0_100: round2(mean(items.map((x) => x.em)) * 100),
        article_recall_discovered_0_100: round2(mean(items.map((x) => x.docRecallDisc)) * 100),
        article_recall_read_0_100: round2(mean(items.map((x) => x.docRecallRead)) * 100),
        overall_judge_acc_0_100: round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
        track_b_internal_gate_pass_0_100: trackBPassRate,
        by_subset: {
          wixqa_expertwritten: summarizeSlice(expSlice),
          wixqa_simulated: summarizeSlice(simSlice),
          multi_article_79: summarizeSlice(multiSlice),
        },
      },
    };
  }

  if (benchmark === "enterpriserag_bench") {
    const ansItems = items.filter((it) => !it.q.is_unanswerable);
    const unansItems = items.filter((it) => it.q.is_unanswerable);
    const evItems = items.filter((it) => it.hasGoldEv);
    const scoredAns = await Promise.all(
      ansItems.map(async (it) => {
        const cm = await computeCorpusMapQuality0To100({
          query: it.q,
          candidate: it.sess.final_answer_text,
          nuggetCoverageRatio: it.trackANuggetCoverageRatio,
          rougeL: it.rougeL,
          runtime,
          jevModel,
          cacheDir,
        });
        return { it, ...cm };
      }),
    );
    const completeness = round2(mean(ansItems.map((x) => x.trackANuggetCoverageRatio)) * 100);
    const correctness = round2(mean(scoredAns.map((x) => x.correctness0To100)));
    const quality = round2(mean(scoredAns.map((x) => x.quality0To100)));
    const itemCompleteness0To100 = (it: EvalItem, passedFlag: boolean): number =>
      it.q.is_unanswerable ? (passedFlag ? 100 : 0) : it.trackANuggetCoverageRatio * 100;
    const officialOverallGateA = round2(
      mean(items.map((it) => (it.passed ? 1 : 0) * itemCompleteness0To100(it, it.passed))),
    );
    const officialOverallLlm = hasOfficialLlmJudge
      ? round2(
          mean(
            items.map(
              (it) =>
                (it.officialLlmPassed ? 1 : 0) *
                itemCompleteness0To100(it, Boolean(it.officialLlmPassed)),
            ),
          ),
        )
      : undefined;
    const officialOverallHeadline =
      hasOfficialLlmJudge && officialOverallLlm !== undefined
        ? officialOverallLlm
        : officialOverallGateA;
    const officialCorrectnessBinary = round2(
      mean(items.map((it) => ((hasOfficialLlmJudge ? it.officialLlmPassed : it.passed) ? 1 : 0))) *
        100,
    );
    const completenessAll = round2(
      mean(
        items.map((it) =>
          itemCompleteness0To100(it, Boolean(hasOfficialLlmJudge ? it.officialLlmPassed : it.passed)),
        ),
      ),
    );
    const avgExtraDocsRead =
      evItems.length > 0 ? round2(mean(evItems.map((x) => x.extraDocsRead))) : null;
    const avgExtraDocsDisc =
      evItems.length > 0 ? round2(mean(evItems.map((x) => x.extraDocsDisc))) : null;
    return {
      benchmark_id: benchmark,
      official_metric_name: "EnterpriseRAG Official Overall Score (sum(C_i * P_i) / N, 0-100)",
      official_headline_score_0_100: officialOverallHeadline,
      query_count: items.length,
      metrics: {
        official_overall_score_0_100: officialOverallHeadline,
        official_overall_score_gate_a_0_100: officialOverallGateA,
        ...(hasOfficialLlmJudge && officialOverallLlm !== undefined
          ? { official_overall_score_llm_0_100: officialOverallLlm }
          : {}),
        official_correctness_binary_0_100: officialCorrectnessBinary,
        completeness_all_0_100: completenessAll,
        document_recall_0_100: evItems.length > 0 ? round2(mean(evItems.map((x) => x.docRecallDisc)) * 100) : null,
        document_recall_read_0_100: evItems.length > 0 ? round2(mean(evItems.map((x) => x.docRecallRead)) * 100) : null,
        avg_extra_docs_read: avgExtraDocsRead,
        avg_extra_docs_discovered: avgExtraDocsDisc,
        completeness_0_100: completeness,
        correctness_0_100: correctness,
        corpusmap_quality_0_100: quality,
        answer_em_0_100: ansItems.length > 0 ? round2(mean(ansItems.map((x) => x.em)) * 100) : null,
        token_f1_0_100: ansItems.length > 0 ? round2(mean(ansItems.map((x) => x.f1)) * 100) : null,
        rouge_l_f1_0_100: ansItems.length > 0 ? round2(mean(ansItems.map((x) => x.rougeL)) * 100) : null,
        abstention_acc_0_100: unansItems.length > 0 ? round2(mean(unansItems.map((x) => (x.passed ? 1 : 0))) * 100) : null,
        overall_judge_acc_0_100: round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
        track_b_internal_gate_pass_0_100: trackBPassRate,
      },
    };
  }

  if (benchmark === "longmemeval_s" || benchmark === "longmemeval_v1") {
    const taskLookup =
      benchmark === "longmemeval_s" ? loadLongMemEvalTaskTypes(repoRoot) : new Map<string, string>();
    const byTask = new Map<string, EvalItem[]>();
    const byBaseTask = new Map<string, EvalItem[]>();
    for (const it of items) {
      const task =
        taskLookup.get(it.q.query_id) ??
        it.q.sub_dataset ??
        `${(it.q.gold_nuggets?.[0] ?? "unknown").split("|")[0]}${it.q.is_unanswerable ? "-abs" : ""}`;
      const list = byTask.get(task) ?? [];
      list.push(it);
      byTask.set(task, list);

      const baseTask = task.replace(/-abs$/, "");
      const bList = byBaseTask.get(baseTask) ?? [];
      bList.push(it);
      byBaseTask.set(baseTask, bList);
    }
    const perTaskAcc: Record<
      string,
      { count: number; pass_count: number; acc_0_100: number; official_llm_acc_0_100?: number }
    > = {};
    const taskAccs: number[] = [];
    const llmTaskAccs: number[] = [];
    for (const [t, list] of [...byTask.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const passCount = list.filter((x) => x.passed).length;
      const acc = round2((passCount / Math.max(1, list.length)) * 100);
      const llmAcc = hasOfficialLlmJudge
        ? round2(mean(list.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100)
        : undefined;
      perTaskAcc[t] = {
        count: list.length,
        pass_count: passCount,
        acc_0_100: acc,
        ...(llmAcc !== undefined ? { official_llm_acc_0_100: llmAcc } : {}),
      };
      taskAccs.push(acc);
      if (llmAcc !== undefined) llmTaskAccs.push(llmAcc);
    }
    const perBaseTaskAcc: Record<
      string,
      { count: number; pass_count: number; acc_0_100: number; official_llm_acc_0_100?: number }
    > = {};
    for (const [t, list] of [...byBaseTask.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const passCount = list.filter((x) => x.passed).length;
      perBaseTaskAcc[t] = {
        count: list.length,
        pass_count: passCount,
        acc_0_100: round2((passCount / Math.max(1, list.length)) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_acc_0_100: round2(mean(list.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
      };
    }
    const ansItems = items.filter((x) => !x.q.is_unanswerable);
    const absItems = items.filter((x) => x.q.is_unanswerable);
    const evItems = items.filter((x) => x.hasGoldEv);
    const overallAcc = round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100);
    const taskMacro = round2(mean(taskAccs));
    const llmOverallAcc = hasOfficialLlmJudge
      ? round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100)
      : undefined;
    const llmTaskMacro = hasOfficialLlmJudge ? round2(mean(llmTaskAccs)) : undefined;
    const isV1 = benchmark === "longmemeval_v1";
    return {
      benchmark_id: benchmark,
      official_metric_name: isV1
        ? "LongMemEval-v1 Overall Accuracy (0-100, EverOS/Mem0 SOTA aligned)"
        : "LongMemEval Task-Macro Average Accuracy (0-100)",
      official_headline_score_0_100: isV1 ? overallAcc : taskMacro,
      query_count: items.length,
      metrics: {
        overall_acc_0_100: overallAcc,
        task_macro_avg_acc_0_100: taskMacro,
        track_b_internal_gate_pass_0_100: trackBPassRate,
        answerable_acc_0_100: ansItems.length > 0 ? round2(mean(ansItems.map((x) => (x.passed ? 1 : 0))) * 100) : null,
        abstention_acc_0_100: absItems.length > 0 ? round2(mean(absItems.map((x) => (x.passed ? 1 : 0))) * 100) : null,
        answer_em_0_100: ansItems.length > 0 ? round2(mean(ansItems.map((x) => x.em)) * 100) : null,
        token_f1_0_100: ansItems.length > 0 ? round2(mean(ansItems.map((x) => x.f1)) * 100) : null,
        evidence_recall_discovered_0_100: evItems.length > 0 ? round2(mean(evItems.map((x) => x.docRecallDisc)) * 100) : null,
        evidence_recall_read_0_100: evItems.length > 0 ? round2(mean(evItems.map((x) => x.docRecallRead)) * 100) : null,
        ...(hasOfficialLlmJudge
          ? {
              official_llm_overall_acc_0_100: llmOverallAcc,
              official_llm_task_macro_avg_acc_0_100: llmTaskMacro,
              official_llm_answerable_acc_0_100:
                ansItems.length > 0 ? round2(mean(ansItems.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) : null,
              official_llm_abstention_acc_0_100:
                absItems.length > 0 ? round2(mean(absItems.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) : null,
            }
          : {}),
        per_task_acc: perTaskAcc,
        per_base_task_acc: perBaseTaskAcc,
      },
    };
  }

  if (benchmark === "herb") {
    const scored = await Promise.all(
      items.map(async (it) => {
        const cm = await computeCorpusMapQuality0To100({
          query: it.q,
          candidate: it.sess.final_answer_text,
          nuggetCoverageRatio: it.trackANuggetCoverageRatio,
          rougeL: it.rougeL,
          runtime,
          jevModel,
          cacheDir,
        });
        return { it, ...cm };
      }),
    );
    const herbQuality = round2(mean(scored.map((x) => x.quality0To100)));
    const atomicRecall = round2(mean(items.map((x) => x.trackANuggetCoverageRatio)) * 100);
    const byProd = new Map<string, typeof scored>();
    for (const row of scored) {
      const p = row.it.q.sub_dataset ?? "unknown";
      const list = byProd.get(p) ?? [];
      list.push(row);
      byProd.set(p, list);
    }
    const byProductOut: Record<string, { count: number; herb_content_quality_0_100: number; doc_recall_0_100: number }> = {};
    for (const [p, list] of [...byProd.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      byProductOut[p] = {
        count: list.length,
        herb_content_quality_0_100: round2(mean(list.map((x) => x.quality0To100))),
        doc_recall_0_100: round2(mean(list.map((x) => x.it.docRecallDisc)) * 100),
      };
    }
    return {
      benchmark_id: benchmark,
      official_metric_name: "HERB / CorpusMap Content Quality Score (0-100)",
      official_headline_score_0_100: herbQuality,
      query_count: items.length,
      metrics: {
        herb_content_quality_0_100: herbQuality,
        atomic_nugget_recall_0_100: atomicRecall,
        correctness_0_100: round2(mean(scored.map((x) => x.correctness0To100))),
        rouge_l_f1_0_100: round2(mean(items.map((x) => x.rougeL)) * 100),
        token_f1_0_100: round2(mean(items.map((x) => x.f1)) * 100),
        answer_em_0_100: round2(mean(items.map((x) => x.em)) * 100),
        artifact_recall_discovered_0_100: round2(mean(items.map((x) => x.docRecallDisc)) * 100),
        artifact_recall_read_0_100: round2(mean(items.map((x) => x.docRecallRead)) * 100),
        gate_a_pass_rate_0_100: round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
        track_b_internal_gate_pass_0_100: trackBPassRate,
        by_product_sample: byProductOut,
      },
    };
  }

  if (benchmark === "qasper") {
    const byType = new Map<string, EvalItem[]>();
    for (const it of items) {
      const t = it.q.sub_dataset ?? (it.q.is_unanswerable ? "unanswerable" : "other");
      const list = byType.get(t) ?? [];
      list.push(it);
      byType.set(t, list);
    }
    const byTypeOut: Record<
      string,
      { count: number; qasper_answer_f1_0_100: number; judge_acc_0_100: number; official_llm_judge_acc_0_100?: number }
    > = {};
    for (const [t, list] of [...byType.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      byTypeOut[t] = {
        count: list.length,
        qasper_answer_f1_0_100: round2(mean(list.map((x) => x.f1)) * 100),
        judge_acc_0_100: round2(mean(list.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(list.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
      };
    }
    const qasperAnswerF1 = round2(mean(items.map((x) => x.f1)) * 100);
    return {
      benchmark_id: benchmark,
      official_metric_name: "QASPER Official Answer F1 (0-100) + Judge Acc",
      official_headline_score_0_100: qasperAnswerF1,
      query_count: items.length,
      metrics: {
        qasper_answer_f1_0_100: qasperAnswerF1,
        judge_acc_0_100: round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
        track_b_internal_gate_pass_0_100: trackBPassRate,
        evidence_recall_discovered_0_100: round2(mean(items.map((x) => x.docRecallDisc)) * 100),
        evidence_recall_read_0_100: round2(mean(items.map((x) => x.docRecallRead)) * 100),
        by_answer_type: byTypeOut,
      },
    };
  }

  if (benchmark === "locomo") {
    const cat14 = items.filter((it) => !it.q.is_unanswerable && it.q.sub_dataset !== "cat_5_abs");
    const cat5 = items.filter((it) => it.q.is_unanswerable || it.q.sub_dataset === "cat_5_abs");
    const byCat = new Map<string, EvalItem[]>();
    for (const it of items) {
      const cat = formatLocomoCategoryLabel(it.q.sub_dataset, it.q.is_unanswerable);
      const list = byCat.get(cat) ?? [];
      list.push(it);
      byCat.set(cat, list);
    }
    const byCatOut: Record<
      string,
      {
        count: number;
        pass_count: number;
        judge_acc_0_100: number;
        token_f1_0_100: number;
        doc_recall_0_100: number | null;
        official_llm_judge_acc_0_100?: number;
      }
    > = {};
    for (const [cat, list] of [...byCat.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const passCount = list.filter((x) => x.passed).length;
      const evList = list.filter((x) => x.hasGoldEv);
      byCatOut[cat] = {
        count: list.length,
        pass_count: passCount,
        judge_acc_0_100: round2((passCount / Math.max(1, list.length)) * 100),
        token_f1_0_100: round2(mean(list.map((x) => x.f1)) * 100),
        doc_recall_0_100: evList.length > 0 ? round2(mean(evList.map((x) => x.docRecallDisc)) * 100) : null,
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(list.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
      };
    }
    const jScoreCat14 = round2(mean(cat14.map((x) => (x.passed ? 1 : 0))) * 100);
    const trackBCat14 = round2(mean(cat14.map((x) => (x.trackBPassed ? 1 : 0))) * 100);
    return {
      benchmark_id: benchmark,
      official_metric_name: "LoCoMo J-Score Categories 1-4 (0-100, Mem0/Zep SOTA aligned)",
      official_headline_score_0_100: jScoreCat14,
      query_count: items.length,
      metrics: {
        locomo_j_score_cat1_4: jScoreCat14,
        track_b_cat1_4_pass_0_100: trackBCat14,
        token_f1_cat1_4: round2(mean(cat14.map((x) => x.f1)) * 100),
        cat5_adversarial_abstention_acc: cat5.length > 0 ? round2(mean(cat5.map((x) => (x.passed ? 1 : 0))) * 100) : null,
        all5_overall_acc: round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? {
              official_llm_j_score_cat1_4_0_100: round2(mean(cat14.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100),
              official_llm_cat5_abstention_acc_0_100:
                cat5.length > 0 ? round2(mean(cat5.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) : null,
              official_llm_all5_overall_acc_0_100: round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100),
            }
          : {}),
        track_b_internal_gate_pass_0_100: trackBPassRate,
        cat1_4_count: cat14.length,
        cat5_count: cat5.length,
        by_category: byCatOut,
      },
    };
  }

  if (benchmark === "memoryagentbench") {
    const byComp = new Map<"AR" | "TTL" | "LRU" | "CR", EvalItem[]>();
    const byStratum = new Map<string, EvalItem[]>();
    for (const it of items) {
      const comp = mapMabCompetency(it.q.sub_dataset);
      const list = byComp.get(comp) ?? [];
      list.push(it);
      byComp.set(comp, list);

      const st = it.q.sub_dataset ?? "unknown";
      const sList = byStratum.get(st) ?? [];
      sList.push(it);
      byStratum.set(st, sList);
    }

    const compOrder: Array<"AR" | "TTL" | "LRU" | "CR"> = ["AR", "TTL", "LRU", "CR"];
    const byCompOut: Record<
      string,
      {
        count: number;
        sub_em_0_100: number;
        exact_match_0_100: number;
        token_f1_0_100: number;
        judge_acc_0_100: number;
        official_llm_judge_acc_0_100?: number;
      }
    > = {};
    const compSubEms: number[] = [];
    const compJudges: number[] = [];
    const compLlmJudges: number[] = [];
    for (const comp of compOrder) {
      const list = byComp.get(comp);
      if (!list || list.length === 0) continue;
      const subEmScore = round2(mean(list.map((x) => x.subEm)) * 100);
      const judgeScore = round2(mean(list.map((x) => (x.passed ? 1 : 0))) * 100);
      const llmJudgeScore = hasOfficialLlmJudge
        ? round2(mean(list.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100)
        : undefined;
      byCompOut[comp] = {
        count: list.length,
        sub_em_0_100: subEmScore,
        exact_match_0_100: round2(mean(list.map((x) => x.em)) * 100),
        token_f1_0_100: round2(mean(list.map((x) => x.f1)) * 100),
        judge_acc_0_100: judgeScore,
        ...(llmJudgeScore !== undefined ? { official_llm_judge_acc_0_100: llmJudgeScore } : {}),
      };
      compSubEms.push(subEmScore);
      compJudges.push(judgeScore);
      if (llmJudgeScore !== undefined) compLlmJudges.push(llmJudgeScore);
    }

    const byStratumOut: Record<
      string,
      {
        count: number;
        sub_em_0_100: number;
        judge_acc_0_100: number;
        exact_match_0_100: number;
        official_llm_judge_acc_0_100?: number;
      }
    > = {};
    for (const [st, list] of [...byStratum.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      byStratumOut[st] = {
        count: list.length,
        sub_em_0_100: round2(mean(list.map((x) => x.subEm)) * 100),
        judge_acc_0_100: round2(mean(list.map((x) => (x.passed ? 1 : 0))) * 100),
        exact_match_0_100: round2(mean(list.map((x) => x.em)) * 100),
        ...(hasOfficialLlmJudge
          ? { official_llm_judge_acc_0_100: round2(mean(list.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100) }
          : {}),
      };
    }

    const macroSubEm = round2(mean(compSubEms));
    const macroJudge = round2(mean(compJudges));
    return {
      benchmark_id: benchmark,
      official_metric_name: "MemoryAgentBench 4-Competency Macro SubEM & Judge (0-100, ICLR 2026 aligned)",
      official_headline_score_0_100: macroSubEm,
      query_count: items.length,
      metrics: {
        sub_em_0_100: round2(mean(items.map((x) => x.subEm)) * 100),
        exact_match_0_100: round2(mean(items.map((x) => x.em)) * 100),
        token_f1_0_100: round2(mean(items.map((x) => x.f1)) * 100),
        judge_acc_0_100: round2(mean(items.map((x) => (x.passed ? 1 : 0))) * 100),
        ...(hasOfficialLlmJudge
          ? {
              official_llm_judge_acc_0_100: round2(mean(items.map((x) => (x.officialLlmPassed ? 1 : 0))) * 100),
              mab_4competency_macro_official_llm_judge_0_100: round2(mean(compLlmJudges)),
            }
          : {}),
        track_b_internal_gate_pass_0_100: trackBPassRate,
        mab_4competency_macro_sub_em_0_100: macroSubEm,
        mab_4competency_macro_judge_0_100: macroJudge,
        competencies_evaluated: compOrder.filter((c) => byComp.has(c)),
        by_competency: byCompOut,
        cr_breakdown: {
          ...(byStratumOut.cr_fact_sh ? { cr_fact_sh: byStratumOut.cr_fact_sh } : {}),
          ...(byStratumOut.cr_fact_mh ? { cr_fact_mh: byStratumOut.cr_fact_mh } : {}),
        },
        by_stratum: byStratumOut,
      },
    };
  }

  // Fallback for any other benchmark ID
  const passScore = round2((items.filter((x) => x.passed).length / n) * 100);
  return {
    benchmark_id: benchmark,
    official_metric_name: "Gate-(a) Judge Pass Rate (0-100)",
    official_headline_score_0_100: passScore,
    query_count: items.length,
    metrics: {
      judge_pass_rate_0_100: passScore,
      track_b_internal_gate_pass_0_100: trackBPassRate,
      token_f1_0_100: round2(mean(items.map((x) => x.f1)) * 100),
    },
  };
}
