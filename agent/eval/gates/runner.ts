/**
 * Control CLI Gate Runner (`eval/gates/runner.ts`)
 *
 * Powers `retrieval-eval run-check`, `retrieval-eval triage`, and `retrieval-eval ratchet`.
 */

import fs from "node:fs";
import path from "node:path";
import type {
  BatchNextActionPrescription,
  FunnelFailureBucket,
  NormalizedEvalQuery,
} from "../../src/contracts/core-schemas.ts";
import {
  BatchNextActionPrescriptionSchema,
  NormalizedEvalQuerySchema,
  validateContract,
} from "../../src/contracts/core-schemas.ts";
import { createConfiguredModelRuntime } from "../../src/llm/provider-setup.ts";
import { SqliteSpatialSnapshotStore } from "../../src/storage/sqlite-spatial-snapshot.ts";
import { evaluateFullQueryVerdict } from "./a-gt-and-boolean-judge-gate.ts";
import type {
  EvaluatedQueryRecord,
  RatchetCaseFile,
  RecordedQuerySession,
  RunCheckReport,
  RunManifest,
} from "./types.ts";

function sanitizeFileId(id: string): string {
  return id.replace(/[^a-zA-Z0-9._-]/g, "_");
}

export function resolveSnapshotDir(snapshotDir?: string, corpusVersion?: string): string | undefined {
  if (!snapshotDir) return undefined;
  const trimmed = snapshotDir.replace(/[\\/]+$/, "");
  if (path.basename(trimmed) === "current" && corpusVersion?.trim()) {
    const versionedDir = path.join(path.dirname(trimmed), corpusVersion.trim());
    if (fs.existsSync(path.join(versionedDir, "spatial.sqlite"))) {
      return versionedDir;
    }
  }
  return snapshotDir;
}

function loadQueriesMap(jsonlPath: string): Map<string, NormalizedEvalQuery> {
  const paths = jsonlPath
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  if (paths.length === 0) {
    throw new Error("Normalized queries path list is empty.");
  }
  const map = new Map<string, NormalizedEvalQuery>();
  for (const singlePath of paths) {
    if (!fs.existsSync(singlePath)) {
      throw new Error(`Normalized queries file not found: ${singlePath}`);
    }
    const raw = fs.readFileSync(singlePath, "utf-8");
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const obj = JSON.parse(trimmed) as NormalizedEvalQuery;
      if (!validateContract(NormalizedEvalQuerySchema, obj)) {
        throw new Error(`Invalid NormalizedEvalQuery row for query_id=${String((obj as { query_id?: unknown }).query_id)}`);
      }
      map.set(obj.query_id, obj);
    }
  }
  return map;
}

function loadRunManifest(runDir: string): RunManifest | undefined {
  const manifestPath = path.join(runDir, "run_manifest.json");
  if (!fs.existsSync(manifestPath)) return undefined;
  return JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as RunManifest;
}

function loadSessionFiles(runDir: string): RecordedQuerySession[] {
  const sessionsDir = path.join(runDir, "sessions");
  if (!fs.existsSync(sessionsDir)) {
    throw new Error(`Sessions directory not found: ${sessionsDir}`);
  }
  const files = fs
    .readdirSync(sessionsDir)
    .filter((f) => f.endsWith(".json"))
    .sort();
  if (files.length === 0) {
    throw new Error(`No recorded session JSON files found in: ${sessionsDir}`);
  }
  return files.map(
    (f) => JSON.parse(fs.readFileSync(path.join(sessionsDir, f), "utf-8")) as RecordedQuerySession,
  );
}

async function mapWithConcurrency<T, R>(
  items: T[],
  limit: number,
  worker: (item: T, idx: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let cursor = 0;
  const nWorkers = Math.max(1, Math.min(limit, items.length || 1));
  await Promise.all(
    Array.from({ length: nWorkers }, async () => {
      while (true) {
        const idx = cursor;
        cursor += 1;
        if (idx >= items.length) break;
        results[idx] = await worker(items[idx]!, idx);
      }
    }),
  );
  return results;
}

export async function executeRunCheck(options: {
  runDir: string;
  queriesJsonlPath?: string;
  snapshotDir?: string;
  judgeMode: "jev-1.14.0" | "offline";
  outPath?: string;
  cacheDir?: string;
  repoRoot: string;
  concurrency?: number;
}): Promise<RunCheckReport> {
  const manifest = loadRunManifest(options.runDir);
  const queriesPath = options.queriesJsonlPath ?? manifest?.queries_jsonl_path;
  if (!queriesPath) {
    throw new Error("--queries-jsonl is required when run_manifest.json is absent or lacks queries_jsonl_path.");
  }
  const sessions = loadSessionFiles(options.runDir);
  const rawSnapshotDir = options.snapshotDir ?? manifest?.snapshot_dir;
  const snapshotDir = options.snapshotDir
    ? rawSnapshotDir
    : resolveSnapshotDir(rawSnapshotDir, manifest?.corpus_version ?? sessions[0]?.corpus_version);
  const queriesMap = loadQueriesMap(queriesPath);

  const jevSetup =
    options.judgeMode === "jev-1.14.0"
      ? await createConfiguredModelRuntime({
          enableGlm53: false,
          enableJev1140: true,
          repoRoot: options.repoRoot,
        })
      : undefined;

  let store: SqliteSpatialSnapshotStore | undefined;
  if (snapshotDir && fs.existsSync(path.join(snapshotDir, "spatial.sqlite"))) {
    store = new SqliteSpatialSnapshotStore(snapshotDir, { readOnly: true });
  }

  let records: EvaluatedQueryRecord[];
  try {
    records = await mapWithConcurrency(
      sessions,
      options.judgeMode === "jev-1.14.0" ? (options.concurrency ?? 4) : 1,
      async (session) => {
        const query = queriesMap.get(session.query_id);
        if (!query) {
          throw new Error(
            `Query ID '${session.query_id}' from session artifact not found in ${queriesPath}`,
          );
        }
        return evaluateFullQueryVerdict({
          session,
          query,
          judgeMode: options.judgeMode,
          runtime: jevSetup?.runtime,
          jevModel: jevSetup?.jevModel,
          store,
          cacheDir: options.cacheDir,
        });
      },
    );
  } finally {
    store?.close();
  }

  const total = records.length;
  const passCount = records.filter((r) => r.verdict.overall_verdict === "PASS").length;
  const complianceCount = records.filter(
    (r) => r.verdict.tool_and_loop_telemetry.passed && r.verdict.trajectory_health.passed,
  ).length;
  const docRecallItems = records.filter((r) => !r.excluded_from_doc_recall_denominator);
  const meanDocRecall =
    docRecallItems.length > 0
      ? Number(
          (
            docRecallItems.reduce((acc, r) => acc + r.verdict.outcome_quality.evidence_recall_at_k, 0) /
            docRecallItems.length
          ).toFixed(4),
        )
      : null;

  const meanNugget = Number(
    (
      records.reduce((acc, r) => acc + r.verdict.outcome_quality.nugget_coverage_ratio, 0) / total
    ).toFixed(4),
  );
  const avgTokens = Number(
    (records.reduce((acc, r) => acc + r.total_llm_tokens, 0) / total).toFixed(1),
  );
  const avgSearch = Number(
    (
      records.reduce((acc, r) => acc + r.verdict.tool_and_loop_telemetry.bm25_search_calls, 0) /
      total
    ).toFixed(2),
  );
  const avgRead = Number(
    (
      records.reduce((acc, r) => acc + r.verdict.tool_and_loop_telemetry.read_node_calls, 0) /
      total
    ).toFixed(2),
  );
  const avgWallClockMs = Number(
    (records.reduce((acc, r) => acc + r.wall_clock_ms, 0) / total).toFixed(1),
  );

  const verdictCounts: RunCheckReport["verdict_counts"] = {
    PASS: 0,
    FAIL_TOOL_LOOP: 0,
    FAIL_TRAJECTORY: 0,
    FAIL_OUTCOME_GT: 0,
  };
  const funnelCounts: Record<string, number> = {
    NONE: 0,
    F1_LEXICAL_MISS: 0,
    F2_BRIDGE_MISS: 0,
    F3_PRUNED_EARLY: 0,
    F4_SYNTHESIS_OMISSION: 0,
    F5_PREMATURE_OR_LOOP: 0,
  };
  for (const r of records) {
    verdictCounts[r.verdict.overall_verdict] += 1;
    const b = r.verdict.trajectory_health.funnel_failure_bucket;
    funnelCounts[b] = (funnelCounts[b] ?? 0) + 1;
  }

  const first = sessions[0]!;
  const report: RunCheckReport = {
    ok: true,
    command: "run-check",
    schema_version: "1.5.0",
    run_dir: options.runDir,
    benchmark_id: manifest?.benchmark_id ?? first.benchmark_id,
    stage_preset: manifest?.stage_preset ?? first.stage_preset,
    corpus_version: manifest?.corpus_version ?? first.corpus_version,
    judge_mode: options.judgeMode,
    total_evaluated: total,
    pass_count: passCount,
    pass_rate: Number((passCount / total).toFixed(4)),
    process_compliance_rate: Number((complianceCount / total).toFixed(4)),
    doc_recall_denominator_count: docRecallItems.length,
    mean_evidence_recall_at_k: meanDocRecall,
    mean_nugget_coverage_ratio: meanNugget,
    avg_tokens_per_query: avgTokens,
    avg_search_calls_per_query: avgSearch,
    avg_read_node_calls_per_query: avgRead,
    avg_wall_clock_ms: avgWallClockMs,
    verdict_counts: verdictCounts,
    funnel_counts: funnelCounts,
    ...(manifest?.effective_config ? { effective_config: manifest.effective_config } : {}),
    records,
  };

  const outFile = options.outPath ?? path.join(options.runDir, "verdicts.json");
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  fs.writeFileSync(outFile, JSON.stringify(report, null, 2), "utf-8");
  return report;
}

const WHITELIST_BY_BUCKET: Record<
  BatchNextActionPrescription["dominant_failure_bucket"],
  string[]
> = {
  CLEAN: [],
  F1_LEXICAL_MISS: [
    "agent/src/retrieval/ts-search-engine.ts",
    "agent/src/retrieval/multi-condition-orchestrator.ts",
    "agent/src/search/local-spatial-backend.ts",
    "agent/.pi/skills/retrieval-decomposition/SKILL.md",
  ],
  F2_BRIDGE_MISS: [
    "agent/src/search/local-spatial-backend.ts",
    "agent/.pi/skills/query-decomposition/SKILL.md",
    "agent/.pi/skills/retrieval-decomposition/SKILL.md",
  ],
  F3_PRUNED_EARLY: [
    "agent/src/harness/state-and-compaction.ts",
    "agent/src/storage/byte-tree-store.ts",
  ],
  F4_SYNTHESIS_OMISSION: [
    "agent/.pi/skills/retrieval-decomposition/SKILL.md",
    "agent/.pi/skills/conflict-and-synthesis/SKILL.md",
    "agent/AGENTS.md",
  ],
  F5_PREMATURE_OR_LOOP: [
    "agent/.pi/extensions/retrieval-harness.ts",
    "agent/src/harness/state-and-compaction.ts",
    "agent/AGENTS.md",
  ],
};

const FORBIDDEN_EDIT_PATHS = [
  "agent/src/contracts/core-schemas.ts",
  "agent/eval/",
  "背景说明.txt",
  "queries.holdout.normalized.jsonl",
  "queries.test.normalized.jsonl",
];

export function executeTriage(options: {
  runDir: string;
  verdictsPath?: string;
  outPath?: string;
}): BatchNextActionPrescription & {
  ok: true;
  command: "triage";
  benchmark_id: string;
  funnel_counts: Record<string, number>;
  out_file: string;
} {
  const verdictsFile = options.verdictsPath ?? path.join(options.runDir, "verdicts.json");
  if (!fs.existsSync(verdictsFile)) {
    throw new Error(`verdicts.json not found at ${verdictsFile}. Run 'retrieval-eval run-check' first.`);
  }
  const report = JSON.parse(fs.readFileSync(verdictsFile, "utf-8")) as RunCheckReport;

  const bucketPriority: Array<Exclude<FunnelFailureBucket, "NONE">> = [
    "F5_PREMATURE_OR_LOOP",
    "F1_LEXICAL_MISS",
    "F2_BRIDGE_MISS",
    "F3_PRUNED_EARLY",
    "F4_SYNTHESIS_OMISSION",
  ];

  let dominant: BatchNextActionPrescription["dominant_failure_bucket"] = "CLEAN";
  let bestCount = 0;
  for (const b of bucketPriority) {
    const count = report.funnel_counts[b] ?? 0;
    if (count > bestCount) {
      bestCount = count;
      dominant = b;
    }
  }

  const failedIds = report.records
    .filter((r) => r.verdict.overall_verdict !== "PASS")
    .map((r) => r.verdict.query_id);
  const passedIds = report.records
    .filter((r) => r.verdict.overall_verdict === "PASS")
    .map((r) => r.verdict.query_id);
  const candidates = [...failedIds.slice(0, 10), ...passedIds.slice(0, 5)];

  const prescription: BatchNextActionPrescription = {
    corpus_version: report.corpus_version,
    stage_preset: report.stage_preset,
    pass_rate: report.pass_rate,
    process_compliance_rate: report.process_compliance_rate,
    avg_tokens_per_query: report.avg_tokens_per_query,
    avg_search_calls_per_query: report.avg_search_calls_per_query,
    dominant_failure_bucket: dominant,
    allowed_edit_whitelist: WHITELIST_BY_BUCKET[dominant],
    forbidden_edit_paths: FORBIDDEN_EDIT_PATHS,
    new_ratchet_case_candidates: candidates,
  };

  if (!validateContract(BatchNextActionPrescriptionSchema, prescription)) {
    throw new Error("Triage output failed BatchNextActionPrescriptionSchema validation.");
  }

  const outFile = options.outPath ?? path.join(options.runDir, "triage_prescription.json");
  fs.writeFileSync(outFile, JSON.stringify(prescription, null, 2), "utf-8");
  return {
    ok: true,
    command: "triage",
    benchmark_id: report.benchmark_id,
    funnel_counts: report.funnel_counts,
    out_file: outFile,
    ...prescription,
  };
}

export function executeRatchetAddFromRun(options: {
  runDir: string;
  compareBaselineRunDir?: string;
  queriesJsonlPath?: string;
  verdictsPath?: string;
  casesDir: string;
  maxLocked?: number;
  maxFrontier?: number;
}): {
  ok: true;
  command: "ratchet";
  action: "add-from-run";
  cases_dir: string;
  added_locked: string[];
  added_frontier: string[];
} {
  const manifest = loadRunManifest(options.runDir);
  const queriesPath = options.queriesJsonlPath ?? manifest?.queries_jsonl_path;
  if (!queriesPath) {
    throw new Error("--queries-jsonl is required when run_manifest.json lacks queries_jsonl_path.");
  }
  const verdictsFile = options.verdictsPath ?? path.join(options.runDir, "verdicts.json");
  if (!fs.existsSync(verdictsFile)) {
    throw new Error(`verdicts.json not found at ${verdictsFile}. Run 'retrieval-eval run-check' first.`);
  }
  const report = JSON.parse(fs.readFileSync(verdictsFile, "utf-8")) as RunCheckReport;
  const baselineMap = new Map<string, EvaluatedQueryRecord>();
  if (options.compareBaselineRunDir) {
    const baseVerdictsFile = path.join(options.compareBaselineRunDir, "verdicts.json");
    if (fs.existsSync(baseVerdictsFile)) {
      const baseReport = JSON.parse(fs.readFileSync(baseVerdictsFile, "utf-8")) as RunCheckReport;
      for (const r of baseReport.records) {
        baselineMap.set(r.verdict.query_id, r);
      }
    }
  }

  const queriesMap = loadQueriesMap(queriesPath);
  const sessions = loadSessionFiles(options.runDir);
  const sessionByQid = new Map<string, RecordedQuerySession>(
    sessions.map((s) => [s.query_id, s]),
  );

  const maxLocked = options.maxLocked ?? 4;
  const maxFrontier = options.maxFrontier ?? 2;

  // Score LOCKED_PASS candidates: prioritize V0->V1 wins, then unanswerable/multihop/coverage passes
  const passRecords = report.records
    .filter((r) => r.verdict.overall_verdict === "PASS")
    .sort((a, b) => {
      const aBase = baselineMap.get(a.verdict.query_id);
      const bBase = baselineMap.get(b.verdict.query_id);
      const aWin = aBase && aBase.verdict.overall_verdict !== "PASS" ? 1 : 0;
      const bWin = bBase && bBase.verdict.overall_verdict !== "PASS" ? 1 : 0;
      if (aWin !== bWin) return bWin - aWin;
      const qa = queriesMap.get(a.verdict.query_id);
      const qb = queriesMap.get(b.verdict.query_id);
      const aMulti = qa && (qa.gold_evidence.length >= 2 || qa.is_unanswerable) ? 1 : 0;
      const bMulti = qb && (qb.gold_evidence.length >= 2 || qb.is_unanswerable) ? 1 : 0;
      if (aMulti !== bMulti) return bMulti - aMulti;
      return a.verdict.query_id.localeCompare(b.verdict.query_id);
    });

  // Select diverse LOCKED_PASS subset (including both answerable & unanswerable if available)
  const selectedLocked: EvaluatedQueryRecord[] = [];
  const chosenIds = new Set<string>();
  const unansPass = passRecords.find((r) => queriesMap.get(r.verdict.query_id)?.is_unanswerable);
  if (unansPass && maxLocked >= 2) {
    selectedLocked.push(unansPass);
    chosenIds.add(unansPass.verdict.query_id);
  }
  for (const r of passRecords) {
    if (selectedLocked.length >= maxLocked) break;
    if (chosenIds.has(r.verdict.query_id)) continue;
    selectedLocked.push(r);
    chosenIds.add(r.verdict.query_id);
  }

  // Select diverse FRONTIER_DIAGNOSTIC failures covering distinct [F1]..[F5] buckets
  const failRecords = report.records
    .filter((r) => r.verdict.overall_verdict !== "PASS")
    .sort((a, b) => a.verdict.query_id.localeCompare(b.verdict.query_id));
  const selectedFrontier: EvaluatedQueryRecord[] = [];
  const seenBuckets = new Set<string>();
  for (const r of failRecords) {
    if (selectedFrontier.length >= maxFrontier) break;
    const b = r.verdict.trajectory_health.funnel_failure_bucket;
    if (!seenBuckets.has(b)) {
      seenBuckets.add(b);
      selectedFrontier.push(r);
      chosenIds.add(r.verdict.query_id);
    }
  }
  for (const r of failRecords) {
    if (selectedFrontier.length >= maxFrontier) break;
    if (!chosenIds.has(r.verdict.query_id)) {
      selectedFrontier.push(r);
      chosenIds.add(r.verdict.query_id);
    }
  }

  fs.mkdirSync(options.casesDir, { recursive: true });
  const addedLocked: string[] = [];
  const addedFrontier: string[] = [];

  const writeCase = (rec: EvaluatedQueryRecord, mode: RatchetCaseFile["ratchet_mode"]): string => {
    const query = queriesMap.get(rec.verdict.query_id);
    const session = sessionByQid.get(rec.verdict.query_id);
    if (!query || !session) {
      throw new Error(`Missing query or session for ${rec.verdict.query_id}`);
    }
    const baseRec = baselineMap.get(rec.verdict.query_id);
    const caseId = `${report.benchmark_id}__${sanitizeFileId(rec.verdict.query_id)}`;
    const filePayload: RatchetCaseFile = {
      schema_version: "1.5.0",
      case_id: caseId,
      benchmark_id: report.benchmark_id,
      ratchet_mode: mode,
      ...(baseRec ? { baseline_v0_verdict: baseRec.verdict.overall_verdict } : {}),
      expected_v1_verdict: rec.verdict.overall_verdict,
      created_at: new Date().toISOString(),
      notes:
        mode === "LOCKED_PASS"
          ? `Regression lock from ${report.stage_preset} (${report.corpus_version})`
          : `Frontier diagnostic bucket=${rec.verdict.trajectory_health.funnel_failure_bucket}`,
      query,
      session,
    };
    const outPath = path.join(options.casesDir, `${caseId}.json`);
    fs.writeFileSync(outPath, JSON.stringify(filePayload, null, 2), "utf-8");
    return caseId;
  };

  for (const r of selectedLocked) {
    addedLocked.push(writeCase(r, "LOCKED_PASS"));
  }
  for (const r of selectedFrontier) {
    addedFrontier.push(writeCase(r, "FRONTIER_DIAGNOSTIC"));
  }

  return {
    ok: true,
    command: "ratchet",
    action: "add-from-run",
    cases_dir: options.casesDir,
    added_locked: addedLocked,
    added_frontier: addedFrontier,
  };
}

export async function executeRatchetVerifyAll(options: {
  casesDir: string;
  judgeMode: "jev-1.14.0" | "offline";
  minCases: number;
  cacheDir?: string;
  repoRoot: string;
  candidateRunDirs?: string[];
  allowPartialCandidates?: boolean;
}): Promise<{
  ok: boolean;
  command: "ratchet";
  action: "verify-all";
  cases_dir: string;
  judge_mode: "jev-1.14.0" | "offline";
  total_cases: number;
  locked_pass_count: number;
  locked_regressions: number;
  frontier_diagnostic_count: number;
  frontier_resolved_count: number;
  schema_errors: number;
  regression_details: Array<{ case_id: string; verdict: string; bucket: string }>;
  frontier_buckets: Record<string, number>;
  missing_candidates: string[];
}> {
  if (!fs.existsSync(options.casesDir)) {
    throw new Error(`Ratchet cases directory not found: ${options.casesDir}`);
  }
  const files = fs
    .readdirSync(options.casesDir)
    .filter((f) => f.endsWith(".json"))
    .sort();

  const hasCandidateDirs = Boolean(options.candidateRunDirs && options.candidateRunDirs.length > 0);
  const candidateMap = hasCandidateDirs ? new Map<string, RecordedQuerySession>() : undefined;
  if (candidateMap && options.candidateRunDirs) {
    for (const dir of options.candidateRunDirs) {
      for (const sess of loadSessionFiles(dir)) {
        candidateMap.set(`${sess.benchmark_id}::${sess.query_id}`, sess);
      }
    }
  }

  const jevSetup =
    options.judgeMode === "jev-1.14.0"
      ? await createConfiguredModelRuntime({
          enableGlm53: false,
          enableJev1140: true,
          repoRoot: options.repoRoot,
        })
      : undefined;

  let lockedCount = 0;
  let lockedRegressions = 0;
  let frontierCount = 0;
  let frontierResolved = 0;
  let schemaErrors = 0;
  const regressionDetails: Array<{ case_id: string; verdict: string; bucket: string }> = [];
  const frontierBuckets: Record<string, number> = {};
  const missingCandidates: string[] = [];
  const storesBySnapshot = new Map<string, SqliteSpatialSnapshotStore>();

  const getStoreForSession = (session: RecordedQuerySession): SqliteSpatialSnapshotStore | undefined => {
    const snapDir = resolveSnapshotDir(session.snapshot_dir, session.corpus_version);
    if (!snapDir || !fs.existsSync(path.join(snapDir, "spatial.sqlite"))) {
      return undefined;
    }
    const existing = storesBySnapshot.get(snapDir);
    if (existing) return existing;
    const opened = new SqliteSpatialSnapshotStore(snapDir, { readOnly: true });
    storesBySnapshot.set(snapDir, opened);
    return opened;
  };

  let evaluated;
  try {
    evaluated = await mapWithConcurrency(
      files,
      options.judgeMode === "jev-1.14.0" ? 4 : 1,
      async (fileName) => {
        const fullPath = path.join(options.casesDir, fileName);
        const rc = JSON.parse(fs.readFileSync(fullPath, "utf-8")) as RatchetCaseFile;
        if (!validateContract(NormalizedEvalQuerySchema, rc.query)) {
          return { rc, schemaError: true as const, missingCandidate: false };
        }
        const candKey = `${rc.benchmark_id}::${rc.query.query_id}`;
        const candidateSession = candidateMap?.get(candKey);
        const missingCandidate = Boolean(candidateMap && !candidateSession);
        const effectiveSession = candidateSession ?? rc.session;
        const store = getStoreForSession(effectiveSession);
        const res = await evaluateFullQueryVerdict({
          session: effectiveSession,
          query: rc.query,
          judgeMode: options.judgeMode,
          runtime: jevSetup?.runtime,
          jevModel: jevSetup?.jevModel,
          store,
          cacheDir: options.cacheDir,
        });
        return { rc, schemaError: false as const, missingCandidate, res };
      },
    );
  } finally {
    for (const store of storesBySnapshot.values()) {
      store.close();
    }
  }

  for (const item of evaluated) {
    if (item.schemaError) {
      schemaErrors += 1;
      continue;
    }
    const { rc, missingCandidate, res } = item;
    if (missingCandidate) {
      missingCandidates.push(rc.case_id);
    }
    if (rc.ratchet_mode === "LOCKED_PASS") {
      lockedCount += 1;
      if (res.verdict.overall_verdict !== "PASS") {
        lockedRegressions += 1;
        regressionDetails.push({
          case_id: rc.case_id,
          verdict: res.verdict.overall_verdict,
          bucket: res.verdict.trajectory_health.funnel_failure_bucket,
        });
      }
    } else {
      frontierCount += 1;
      const b = res.verdict.trajectory_health.funnel_failure_bucket;
      frontierBuckets[b] = (frontierBuckets[b] ?? 0) + 1;
      if (res.verdict.overall_verdict === "PASS") {
        frontierResolved += 1;
      }
    }
  }

  const total = files.length;
  const ok =
    total >= options.minCases &&
    lockedRegressions === 0 &&
    schemaErrors === 0 &&
    (!hasCandidateDirs || Boolean(options.allowPartialCandidates) || missingCandidates.length === 0);
  return {
    ok,
    command: "ratchet",
    action: "verify-all",
    cases_dir: options.casesDir,
    judge_mode: options.judgeMode,
    total_cases: total,
    locked_pass_count: lockedCount,
    locked_regressions: lockedRegressions,
    frontier_diagnostic_count: frontierCount,
    frontier_resolved_count: frontierResolved,
    schema_errors: schemaErrors,
    regression_details: regressionDetails,
    frontier_buckets: frontierBuckets,
    missing_candidates: missingCandidates,
  };
}
