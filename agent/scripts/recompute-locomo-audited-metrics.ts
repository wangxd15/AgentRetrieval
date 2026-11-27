#!/usr/bin/env node
/**
 * Recompute Audited LoCoMo Metrics (`dial481/locomo-audit` 99-Error & `LoCoMo_refined` 1,382-Aligned).
 *
 * Preserves immutable normalized benchmark files (`queries.*.normalized.jsonl`) untouched and
 * computes three transparent tracks over existing E2E LoCoMo run results (`--dev-only`):
 *   1. `raw_unfiltered`: Original 1,540-aligned LoCoMo baseline.
 *   2. `dial481_everos_audit`:
 *      - `filter_out_1441_aligned`: Zero-cost EverOS-style filtering removing the 99 audited errors.
 *      - `rejudged_with_audited_gold`: Re-judging those items against `dial481` `correct_answer` text.
 *   3. `locomo_refined_1382_aligned`: Filtering dropped Cat 1-4 items & re-judging updated answers
 *      per `mem-eval-suite/LoCoMo_refined`.
 *
 * Usage:
 *   ./scripts/with-node.sh node --experimental-strip-types scripts/recompute-locomo-audited-metrics.ts \
 *     --runs-dir ${AR_VAR_DIR:-./var}/runs/w17_stage1_w6_w16_errors
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  NormalizedEvalQuerySchema,
  validateContract,
  type NormalizedEvalQuery,
  type QueryEvaluationVerdict,
} from "../src/contracts/core-schemas.ts";
import { createConfiguredModelRuntime } from "../src/llm/provider-setup.ts";
import {
  computeOfficialSotaMetrics,
  type OfficialSotaMetricsReport,
} from "../src/eval-metrics/official-sota-metrics.ts";
import { evaluateOutcomeAndFunnelGate } from "../eval/gates/a-gt-and-boolean-judge-gate.ts";
import type { RecordedQuerySession, RunCheckReport } from "../eval/gates/types.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(SKELETON_ROOT, "..");
const DEFAULT_VAR_DIR = process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../..", "var");
const DEFAULT_AUDIT_MAP_PATH = path.join(
  process.env.AR_SHARED_DATASETS_DIR?.trim() || path.resolve(REPO_ROOT, "datasets"),
  "locomo-audit/ar_qid_audit_map.json",
);

interface Dial481AuditEntry {
  question_id: string;
  error_type: string;
  category?: number;
  question?: string;
  golden_answer?: unknown;
  correct_answer?: string;
  reasoning?: string;
}

interface RefinedEntry {
  qa_id?: string;
  sample_id: string;
  qa_index?: number;
  category?: string;
  question: string;
  answer: string[];
}

interface LocomoAuditMapFile {
  dial481_99_score_corrupting: Record<string, Dial481AuditEntry>;
  dial481_57_wrong_citation: Record<string, Dial481AuditEntry>;
  locomo_refined_by_sample_question: Record<string, RefinedEntry>;
}

function parseArgValue(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

function findLocomoRunDir(runsDir: string): string {
  const entries = fs.readdirSync(runsDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.includes("locomo")) continue;
    const candidate = path.join(runsDir, entry.name);
    if (
      fs.existsSync(path.join(candidate, "sessions")) &&
      fs.existsSync(path.join(candidate, "run_check_report.json"))
    ) {
      return candidate;
    }
  }
  if (
    fs.existsSync(path.join(runsDir, "sessions")) &&
    fs.existsSync(path.join(runsDir, "run_check_report.json"))
  ) {
    return runsDir;
  }
  throw new Error(`No LoCoMo run subdirectory found inside: ${runsDir}`);
}

function sanitizeAuditAnswer(raw: string): string {
  return raw
    .replace(/\s*\(D\d+:\d+(?:,\s*D\d+:\d+)*\)/g, "")
    .replace(/\s*\(from D\d+:\d+[^)]*\)/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

function extractSampleId(queryId: string): string {
  const m = queryId.match(/^locomo_(conv-\d+)_/);
  return m?.[1] ?? "";
}

function isCat5Query(q: NormalizedEvalQuery): boolean {
  return Boolean(q.is_unanswerable || (q.sub_dataset ?? "").toLowerCase().startsWith("cat_5"));
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const runsDir = path.resolve(
    process.cwd(),
    parseArgValue(args, "--runs-dir") ?? path.join(DEFAULT_VAR_DIR, "runs", "w17_stage1_w6_w16_errors"),
  );
  const outPath = path.resolve(
    process.cwd(),
    parseArgValue(args, "--out-path") ?? path.join(runsDir, "locomo_audited_summary.json"),
  );
  const auditMapPath = path.resolve(
    process.cwd(),
    parseArgValue(args, "--audit-map") ?? DEFAULT_AUDIT_MAP_PATH,
  );
  const varDir = process.env.AR_VAR_DIR?.trim() || DEFAULT_VAR_DIR;
  const cacheDir = path.join(varDir, "jev_cache");
  const enableOfficialLlmJudge = !args.includes("--no-llm-judge");

  const auditMap = JSON.parse(fs.readFileSync(auditMapPath, "utf-8")) as LocomoAuditMapFile;
  const locomoRunDir = findLocomoRunDir(runsDir);
  const sessionsDir = path.join(locomoRunDir, "sessions");
  const runCheck = JSON.parse(fs.readFileSync(path.join(locomoRunDir, "run_check_report.json"), "utf-8")) as RunCheckReport;

  const sessionsById = new Map<string, RecordedQuerySession>();
  for (const file of fs.readdirSync(sessionsDir)) {
    if (!file.endsWith(".json")) continue;
    const sess = JSON.parse(fs.readFileSync(path.join(sessionsDir, file), "utf-8")) as RecordedQuerySession;
    if (sess.query_id) {
      sessionsById.set(sess.query_id, sess);
    }
  }

  const splitFiles = [
    "queries.dev.normalized.jsonl",
    "queries.holdout.normalized.jsonl",
    "queries.test.normalized.jsonl",
  ];
  const devQueries: NormalizedEvalQuery[] = [];
  for (const fname of splitFiles) {
    const qPath = path.join(varDir, "normalized_benchmarks", "locomo", fname);
    if (!fs.existsSync(qPath)) continue;
    const rows = fs
      .readFileSync(qPath, "utf-8")
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l) as NormalizedEvalQuery)
      .filter((q) => validateContract(NormalizedEvalQuerySchema, q) && sessionsById.has(q.query_id));
    devQueries.push(...rows);
  }

  const baseVerdicts = new Map<string, QueryEvaluationVerdict>(
    runCheck.records.map((r) => [r.verdict.query_id, structuredClone(r.verdict)]),
  );

  const { runtime, jevModel } = await createConfiguredModelRuntime({
    enableGlm53: false,
    enableJev1140: true,
    repoRoot: REPO_ROOT,
  });
  if (!jevModel) {
    throw new Error("JEV-1.14.0 runtime required for LoCoMo audited metrics recomputation.");
  }

  // Track 1: Raw unfiltered
  const rawReport = await computeOfficialSotaMetrics({
    benchmark: "locomo",
    queries: devQueries,
    sessionsById,
    verdictsById: baseVerdicts,
    runtime,
    jevModel,
    cacheDir,
    repoRoot: REPO_ROOT,
    enableOfficialLlmJudge,
  });

  // Track 2A: dial481/locomo-audit zero-cost filter-out (1,441-aligned)
  const dial481Excluded = devQueries.filter((q) => Boolean(auditMap.dial481_99_score_corrupting[q.query_id]));
  const dial481CleanQueries = devQueries.filter((q) => !auditMap.dial481_99_score_corrupting[q.query_id]);
  const dial481FilteredReport = await computeOfficialSotaMetrics({
    benchmark: "locomo",
    queries: dial481CleanQueries,
    sessionsById,
    verdictsById: baseVerdicts,
    runtime,
    jevModel,
    cacheDir,
    repoRoot: REPO_ROOT,
    enableOfficialLlmJudge,
  });

  // Track 2B: dial481/locomo-audit re-judged against audited correct_answer text
  const dialRejudgeQueries: NormalizedEvalQuery[] = [];
  const dialRejudgeVerdicts = new Map<string, QueryEvaluationVerdict>();
  const dialRejudgeDiffs: Array<{
    query_id: string;
    error_type: string;
    orig_gold: string[];
    audited_correct_answer: string;
    before_verdict: string;
    after_verdict: string;
    candidate_answer: string;
  }> = [];

  for (const q of devQueries) {
    const oldVerdict = baseVerdicts.get(q.query_id);
    if (!oldVerdict) continue;
    const audit = auditMap.dial481_99_score_corrupting[q.query_id];
    const sess = sessionsById.get(q.query_id);
    if (!audit || !audit.correct_answer || !sess) {
      dialRejudgeQueries.push(q);
      dialRejudgeVerdicts.set(q.query_id, structuredClone(oldVerdict));
      continue;
    }
    const cleanCorrect = sanitizeAuditAnswer(audit.correct_answer);
    const goldList =
      cleanCorrect && cleanCorrect !== audit.correct_answer
        ? [cleanCorrect, audit.correct_answer]
        : [cleanCorrect || audit.correct_answer];
    const modQuery: NormalizedEvalQuery = {
      ...structuredClone(q),
      eval_track: cleanCorrect.split(/\s+/).length > 4 ? "COVERAGE_NUGGETS" : q.eval_track,
      gold_answers: goldList,
      gold_nuggets: [cleanCorrect || audit.correct_answer],
    };
    const nextVerdict = structuredClone(oldVerdict);
    if (nextVerdict.overall_verdict === "PASS" || nextVerdict.overall_verdict === "FAIL_OUTCOME_GT") {
      const gateA = await evaluateOutcomeAndFunnelGate({
        session: sess,
        query: modQuery,
        judgeMode: "jev-1.14.0",
        runtime,
        jevModel,
        cacheDir,
      });
      nextVerdict.outcome_quality = gateA.outcome;
      nextVerdict.overall_verdict = gateA.outcome.passed ? "PASS" : "FAIL_OUTCOME_GT";
      nextVerdict.trajectory_health.funnel_failure_bucket = gateA.funnel_bucket;
    }
    dialRejudgeQueries.push(modQuery);
    dialRejudgeVerdicts.set(q.query_id, nextVerdict);
    dialRejudgeDiffs.push({
      query_id: q.query_id,
      error_type: audit.error_type,
      orig_gold: q.gold_answers,
      audited_correct_answer: audit.correct_answer,
      before_verdict: oldVerdict.overall_verdict,
      after_verdict: nextVerdict.overall_verdict,
      candidate_answer: sess.final_answer_text.slice(0, 220),
    });
  }
  const dial481RejudgedReport = await computeOfficialSotaMetrics({
    benchmark: "locomo",
    queries: dialRejudgeQueries,
    sessionsById,
    verdictsById: dialRejudgeVerdicts,
    runtime,
    jevModel,
    cacheDir,
    repoRoot: REPO_ROOT,
    enableOfficialLlmJudge,
  });

  // Track 3: mem-eval-suite/LoCoMo_refined (1,382-aligned Cat 1-4)
  const refinedFilteredQueries: NormalizedEvalQuery[] = [];
  const refinedRejudgedQueries: NormalizedEvalQuery[] = [];
  const refinedRejudgedVerdicts = new Map<string, QueryEvaluationVerdict>();
  const refinedDroppedIds: string[] = [];
  const refinedRelabeledDiffs: Array<{
    query_id: string;
    orig_gold: string[];
    refined_gold: string[];
    before_verdict: string;
    after_verdict: string;
  }> = [];

  for (const q of devQueries) {
    const oldVerdict = baseVerdicts.get(q.query_id);
    const sess = sessionsById.get(q.query_id);
    if (!oldVerdict || !sess) continue;
    if (isCat5Query(q)) {
      refinedFilteredQueries.push(q);
      refinedRejudgedQueries.push(q);
      refinedRejudgedVerdicts.set(q.query_id, structuredClone(oldVerdict));
      continue;
    }
    const key = `${extractSampleId(q.query_id)}||${q.question.trim()}`;
    const ref = auditMap.locomo_refined_by_sample_question[key];
    if (!ref) {
      refinedDroppedIds.push(q.query_id);
      continue;
    }
    refinedFilteredQueries.push(q);
    const sameAnswers =
      ref.answer.length === q.gold_answers.length &&
      ref.answer.every((val, i) => val === q.gold_answers[i]);
    if (sameAnswers || ref.answer.length === 0) {
      refinedRejudgedQueries.push(q);
      refinedRejudgedVerdicts.set(q.query_id, structuredClone(oldVerdict));
      continue;
    }
    const modQuery: NormalizedEvalQuery = {
      ...structuredClone(q),
      gold_answers: [...ref.answer],
      gold_nuggets: [...ref.answer],
    };
    const nextVerdict = structuredClone(oldVerdict);
    if (nextVerdict.overall_verdict === "PASS" || nextVerdict.overall_verdict === "FAIL_OUTCOME_GT") {
      const gateA = await evaluateOutcomeAndFunnelGate({
        session: sess,
        query: modQuery,
        judgeMode: "jev-1.14.0",
        runtime,
        jevModel,
        cacheDir,
      });
      nextVerdict.outcome_quality = gateA.outcome;
      nextVerdict.overall_verdict = gateA.outcome.passed ? "PASS" : "FAIL_OUTCOME_GT";
      nextVerdict.trajectory_health.funnel_failure_bucket = gateA.funnel_bucket;
    }
    refinedRejudgedQueries.push(modQuery);
    refinedRejudgedVerdicts.set(q.query_id, nextVerdict);
    refinedRelabeledDiffs.push({
      query_id: q.query_id,
      orig_gold: q.gold_answers,
      refined_gold: ref.answer,
      before_verdict: oldVerdict.overall_verdict,
      after_verdict: nextVerdict.overall_verdict,
    });
  }

  const refinedFilteredReport = await computeOfficialSotaMetrics({
    benchmark: "locomo",
    queries: refinedFilteredQueries,
    sessionsById,
    verdictsById: baseVerdicts,
    runtime,
    jevModel,
    cacheDir,
    repoRoot: REPO_ROOT,
    enableOfficialLlmJudge,
  });
  const refinedRejudgedReport = await computeOfficialSotaMetrics({
    benchmark: "locomo",
    queries: refinedRejudgedQueries,
    sessionsById,
    verdictsById: refinedRejudgedVerdicts,
    runtime,
    jevModel,
    cacheDir,
    repoRoot: REPO_ROOT,
    enableOfficialLlmJudge,
  });

  // Breakdown of residual raw failures against both public audits
  const residualFailures = devQueries
    .filter((q) => (baseVerdicts.get(q.query_id)?.overall_verdict ?? "FAIL") !== "PASS")
    .map((q) => {
      const key = `${extractSampleId(q.query_id)}||${q.question.trim()}`;
      const d99 = auditMap.dial481_99_score_corrupting[q.query_id];
      const d57 = auditMap.dial481_57_wrong_citation[q.query_id];
      const ref = isCat5Query(q) ? undefined : auditMap.locomo_refined_by_sample_question[key];
      const refinedStatus = isCat5Query(q)
        ? "cat_5_adversarial"
        : !ref
          ? "DROPPED_IN_LOCOMO_REFINED"
          : JSON.stringify(ref.answer) !== JSON.stringify(q.gold_answers)
            ? "RELABELED_IN_LOCOMO_REFINED"
            : "KEPT_UNCHANGED";
      return {
        query_id: q.query_id,
        category: q.sub_dataset ?? "unknown",
        question: q.question,
        orig_gold: q.gold_answers,
        dial481_99_error_type: d99?.error_type ?? null,
        dial481_57_citation_error: Boolean(d57),
        dial481_correct_answer: d99?.correct_answer ?? d57?.correct_answer ?? null,
        locomo_refined_status: refinedStatus,
        locomo_refined_answer: ref?.answer ?? null,
        candidate_answer: sessionsById.get(q.query_id)?.final_answer_text.slice(0, 220) ?? "",
      };
    });

  const payload = {
    generated_at: new Date().toISOString(),
    runs_dir: runsDir,
    locomo_run_dir: locomoRunDir,
    audit_map_path: auditMapPath,
    counts: {
      evaluated_total: devQueries.length,
      dial481_excluded_99_count: dial481Excluded.length,
      dial481_clean_count: dial481CleanQueries.length,
      refined_dropped_cat1_4_count: refinedDroppedIds.length,
      refined_kept_total: refinedFilteredQueries.length,
      residual_raw_failures_count: residualFailures.length,
    },
    tracks: {
      raw_unfiltered: rawReport,
      dial481_everos_audit: {
        filter_out_1441_aligned: {
          excluded_query_ids: dial481Excluded.map((q) => q.query_id),
          report: dial481FilteredReport,
        },
        rejudged_with_audited_gold: {
          diffs: dialRejudgeDiffs,
          report: dial481RejudgedReport,
        },
      },
      locomo_refined_1382_aligned: {
        dropped_query_ids: refinedDroppedIds,
        filtered_only_report: refinedFilteredReport,
        rejudged_diffs: refinedRelabeledDiffs,
        rejudged_report: refinedRejudgedReport,
      },
    },
    residual_failures_audit_breakdown: residualFailures,
  };

  fs.writeFileSync(outPath, `${JSON.stringify(payload, null, 2)}\n`, "utf-8");

  const r1 = (rep: OfficialSotaMetricsReport) => {
    const m = rep.metrics as Record<string, unknown>;
    return `n=${rep.query_count} cat1_4=${String(m.cat1_4_count)} | J-Score(Cat1-4)=${String(m.locomo_j_score_cat1_4)} | OfficialLLM(Cat1-4)=${String(m.official_llm_j_score_cat1_4_0_100)} | All5=${String(m.all5_overall_acc)} | TrackB=${String(m.track_b_internal_gate_pass_0_100)}`;
  };
  console.log(`[locomo-audit] ${runsDir}`);
  console.log(`  1. raw_unfiltered            : ${r1(rawReport)}`);
  console.log(`  2a. dial481 filter-out (1441): ${r1(dial481FilteredReport)} (excluded ${dial481Excluded.length})`);
  console.log(`  2b. dial481 re-judged        : ${r1(dial481RejudgedReport)} (rejudged ${dialRejudgeDiffs.length})`);
  console.log(`  3a. LoCoMo_refined filtered  : ${r1(refinedFilteredReport)} (dropped ${refinedDroppedIds.length})`);
  console.log(`  3b. LoCoMo_refined re-judged : ${r1(refinedRejudgedReport)} (relabeled ${refinedRelabeledDiffs.length})`);
  console.log(`[locomo-audit] saved -> ${outPath}`);
}

main().catch((err) => {
  console.error("[locomo-audit FATAL]", err);
  process.exit(1);
});
