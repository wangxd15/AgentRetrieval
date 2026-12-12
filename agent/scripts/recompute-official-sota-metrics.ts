#!/usr/bin/env node
/**
 * Recompute Official SOTA Metrics over Existing E2E Agent Runs (Zero GLM-5.3 Cost).
 *
 * Usage:
 *   ./scripts/with-node.sh node --experimental-strip-types scripts/recompute-official-sota-metrics.ts \
 *     --runs-dir ${AR_VAR_DIR:-./var}/runs/w85_universal_validation \
 *     --out-path ${AR_VAR_DIR:-./var}/runs/w85_universal_validation/official_sota_summary.json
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
import { computeOfficialSotaMetrics } from "../src/eval-metrics/official-sota-metrics.ts";
import { evaluateOutcomeAndFunnelGate } from "../eval/gates/a-gt-and-boolean-judge-gate.ts";
import type { RecordedQuerySession, RunCheckReport } from "../eval/gates/types.ts";
import { installTransientProxyFetchRetry } from "./proxy-fetch-retry.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(SKELETON_ROOT, "..");
const DEFAULT_VAR_DIR = process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../..", "var");

function parseArgValue(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

async function main(): Promise<void> {
  installTransientProxyFetchRetry();
  const args = process.argv.slice(2);
  const runsDir = path.resolve(
    process.cwd(),
    parseArgValue(args, "--runs-dir") ?? path.join(DEFAULT_VAR_DIR, "runs", "w85_universal_validation"),
  );
  const outPath = path.resolve(
    process.cwd(),
    parseArgValue(args, "--out-path") ?? path.join(runsDir, "official_sota_summary.json"),
  );
  const varDir = process.env.AR_VAR_DIR?.trim() || DEFAULT_VAR_DIR;
  const cacheDir = path.join(varDir, "jev_cache");
  const rescoreNuggets = args.includes("--rescore-nuggets");
  const enableOfficialLlmJudge = !args.includes("--no-llm-judge");
  const benchFilterRaw = parseArgValue(args, "--benchmarks");
  const benchFilter = benchFilterRaw
    ? new Set(benchFilterRaw.split(",").map((s) => s.trim()).filter(Boolean))
    : undefined;

  const { runtime, jevModel } = await createConfiguredModelRuntime({
    enableGlm53: false,
    enableJev1140: true,
    repoRoot: REPO_ROOT,
  });
  if (!jevModel) {
    throw new Error("JEV-1.14.0 runtime required to compute cached official SOTA rubrics.");
  }

  const results: Record<string, unknown> = {};
  const entries = fs.readdirSync(runsDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith("agent_w5_")) continue;
    const runDir = path.join(runsDir, entry.name);
    const sessionsDir = path.join(runDir, "sessions");
    const reportPath = path.join(runDir, "run_check_report.json");
    if (!fs.existsSync(sessionsDir) || !fs.existsSync(reportPath)) continue;

    const runCheck = JSON.parse(fs.readFileSync(reportPath, "utf-8")) as RunCheckReport;
    const sessionsById = new Map<string, RecordedQuerySession>();
    let benchmark = runCheck.benchmark_id;
    if (benchFilter && !benchFilter.has(benchmark)) continue;

    for (const file of fs.readdirSync(sessionsDir)) {
      if (!file.endsWith(".json")) continue;
      const sess = JSON.parse(fs.readFileSync(path.join(sessionsDir, file), "utf-8")) as RecordedQuerySession;
      if (sess.query_id) {
        sessionsById.set(sess.query_id, sess);
        benchmark = sess.benchmark_id || benchmark;
      }
    }

    const splitFiles = [
      "queries.dev.normalized.jsonl",
      "queries.holdout.normalized.jsonl",
      "queries.test.normalized.jsonl",
    ];
    const seenQueryIds = new Set<string>();
    const devQueries: NormalizedEvalQuery[] = [];
    for (const splitFile of splitFiles) {
      const qPath = path.join(varDir, "normalized_benchmarks", benchmark, splitFile);
      if (!fs.existsSync(qPath)) continue;
      const rows = fs
        .readFileSync(qPath, "utf-8")
        .split(/\r?\n/)
        .filter((l) => l.trim().length > 0)
        .map((l) => JSON.parse(l) as NormalizedEvalQuery)
        .filter((q) => validateContract(NormalizedEvalQuerySchema, q) && sessionsById.has(q.query_id));
      for (const q of rows) {
        if (seenQueryIds.has(q.query_id)) continue;
        seenQueryIds.add(q.query_id);
        devQueries.push(q);
      }
    }
    if (devQueries.length === 0) continue;

    const verdictsById = new Map<string, QueryEvaluationVerdict>(
      runCheck.records.map((r) => [r.verdict.query_id, structuredClone(r.verdict)]),
    );

    if (rescoreNuggets && benchmark === "herb") {
      for (const q of devQueries) {
        const sess = sessionsById.get(q.query_id);
        const existing = verdictsById.get(q.query_id);
        if (!sess || !existing) continue;
        if (existing.overall_verdict === "FAIL_TOOL_LOOP" || existing.overall_verdict === "FAIL_TRAJECTORY") {
          continue;
        }
        const gateA = await evaluateOutcomeAndFunnelGate({
          session: sess,
          query: q,
          judgeMode: "jev-1.14.0",
          runtime,
          jevModel,
          cacheDir,
        });
        existing.outcome_quality = gateA.outcome;
        existing.overall_verdict = gateA.outcome.passed ? "PASS" : "FAIL_OUTCOME_GT";
      }
    }

    const report = await computeOfficialSotaMetrics({
      benchmark,
      queries: devQueries,
      sessionsById,
      verdictsById,
      runtime,
      jevModel,
      cacheDir,
      repoRoot: REPO_ROOT,
      enableOfficialLlmJudge,
    });
    results[benchmark] = {
      gate_a_pass_rate: runCheck.pass_rate,
      process_compliance_rate: runCheck.process_compliance_rate,
      mean_evidence_recall_at_k: runCheck.mean_evidence_recall_at_k,
      official_sota_metrics: report,
    };
    const m = report.metrics as Record<string, unknown>;
    const llmHighlight =
      m.official_llm_j_score_cat1_4_0_100 ??
      m.official_llm_overall_acc_0_100 ??
      m.official_llm_task_macro_avg_acc_0_100 ??
      m.official_llm_judge_acc_0_100 ??
      undefined;
    const llmSuffix = llmHighlight !== undefined ? ` | official_llm=${String(llmHighlight)}` : "";
    console.log(
      `[recompute-sota] ${benchmark} (n=${report.query_count}): ${report.official_metric_name} = ${report.official_headline_score_0_100}${llmSuffix}`,
    );
  }

  fs.writeFileSync(
    outPath,
    `${JSON.stringify({ generated_at: new Date().toISOString(), runs_dir: runsDir, benchmarks: results }, null, 2)}\n`,
    "utf-8",
  );
  console.log(`[recompute-sota] saved -> ${outPath}`);
}

main().catch((err) => {
  console.error("[recompute-sota FATAL]", err);
  process.exit(1);
});
