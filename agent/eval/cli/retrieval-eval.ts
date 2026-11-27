/**
 * Evaluation & Control CLI (`eval/cli/retrieval-eval.ts`)
 *
 * Subcommands locked in Stage W0:
 * - `preflight [--json]`                             Verify Node, Pi SDK + Schema v1.5.0, Python preflight, GPU, stat-only key presence, $AR_VAR_DIR, and normalized benchmark manifests.
 * - `module-gate [--module <ALL|M1|M3|M4|CONTRACTS>] [--json]`  Execute deterministic module test gates and report structured counts.
 * - `run-check` | `ratchet` | `triage`               Reserved W2..W4 control-CLI commands (exit code 2 until implemented).
 */

import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SCHEMA_VERSION } from "../../src/contracts/core-schemas.ts";
import {
  executeRatchetAddFromRun,
  executeRatchetVerifyAll,
  executeRunCheck,
  executeTriage,
} from "../gates/runner.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = path.resolve(__dirname, "../..");
const REPO_ROOT = path.resolve(SKELETON_ROOT, "..");
const DEFAULT_VAR_DIR = path.resolve(import.meta.dirname, "../../..", "var");
const BENCHMARKS = ["musique", "wixqa", "longmemeval_s", "enterpriserag_bench"] as const;
const MAX_CORPUS_FULL_HASH_BYTES = 50 * 1024 * 1024;

type GateModule = "ALL" | "M1" | "M3" | "M4" | "M6" | "CONTRACTS";
const VALID_MODULES: readonly GateModule[] = ["ALL", "M1", "M3", "M4", "M6", "CONTRACTS"];

interface CheckResult {
  ok: boolean;
  detail: string;
}

interface BenchmarkCheckResult {
  ok: boolean;
  manifest_path: string;
  schema_version?: string;
  corpus_doc_count?: number;
  doc_recall_denominator_total?: number;
  verified_sizes: number;
  verified_sha256: number;
  errors: string[];
}

function parseFlagValue(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

function sha256File(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = createHash("sha256");
    const stream = fs.createReadStream(filePath);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolve(hash.digest("hex")));
  });
}

function resolveKeyPath(envVarName: string, fallbackRelativePath: string): string {
  const override = process.env[envVarName]?.trim();
  if (override) {
    return path.isAbsolute(override) ? override : path.resolve(REPO_ROOT, override);
  }
  return path.join(REPO_ROOT, fallbackRelativePath);
}

function statKeyFileNonEmpty(filePath: string): CheckResult {
  try {
    const st = fs.statSync(filePath);
    if (!st.isFile()) {
      return { ok: false, detail: `Not a regular file: ${filePath}` };
    }
    if (st.size <= 0) {
      return { ok: false, detail: `Empty file (0 bytes): ${filePath}` };
    }
    return { ok: true, detail: `present (${st.size} bytes, mode ${(st.mode & 0o777).toString(8)})` };
  } catch (err) {
    return { ok: false, detail: `Missing or inaccessible (${filePath}): ${err instanceof Error ? err.message : String(err)}` };
  }
}

async function runPreflight(jsonOutput: boolean): Promise<number> {
  const startedAt = Date.now();
  const checks: Record<string, CheckResult> = {};

  // 1. Node version >= 24
  const majorNode = Number.parseInt(process.versions.node.split(".")[0] ?? "0", 10);
  checks.node = {
    ok: majorNode >= 24,
    detail: `Node v${process.versions.node}`,
  };

  // 2. Pi SDK load + frozen SCHEMA_VERSION === "1.5.0"
  try {
    const piMod = await import("@earendil-works/pi-coding-agent");
    const hasSessionFactory = typeof piMod.createAgentSession === "function";
    checks.pi_sdk_and_schema = {
      ok: hasSessionFactory && SCHEMA_VERSION === "1.5.0",
      detail: `SCHEMA_VERSION=${SCHEMA_VERSION}, createAgentSession=${String(hasSessionFactory)}`,
    };
  } catch (err) {
    checks.pi_sdk_and_schema = {
      ok: false,
      detail: `Import failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  // 3. Repo root ./scripts/preflight
  try {
    const envWithUv = {
      ...process.env,
      PATH: `${process.env.HOME ? `${process.env.HOME}/.local/bin:` : ""}${process.env.PATH ?? ""}`,
    };
    const stdout = execFileSync(path.join(REPO_ROOT, "scripts", "preflight"), [], {
      cwd: REPO_ROOT,
      env: envWithUv,
      encoding: "utf-8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    const passLines = stdout
      .split("\n")
      .filter((line) => line.startsWith("PASS ")).length;
    checks.python_preflight = {
      ok: true,
      detail: `scripts/preflight exited 0 (${passLines} PASS lines)`,
    };
  } catch (err) {
    checks.python_preflight = {
      ok: false,
      detail: `scripts/preflight failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  // 4. GPU visibility via nvidia-smi
  try {
    const gpuOut = execFileSync(
      "nvidia-smi",
      ["--query-gpu=name,memory.total", "--format=csv,noheader"],
      { encoding: "utf-8", stdio: ["ignore", "pipe", "pipe"] },
    ).trim();
    checks.gpu = {
      ok: gpuOut.length > 0,
      detail: gpuOut.replace(/\s+/g, " "),
    };
  } catch (err) {
    checks.gpu = {
      ok: false,
      detail: `nvidia-smi failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  // 5. Stat-only API key / env presence checks (NEVER read key contents!)
  const hasOpenAiEnv = Boolean(
    process.env.AR_OPENAI_API_KEY?.trim() || process.env.OPENAI_API_KEY?.trim(),
  );
  const openAiKeyCheck = hasOpenAiEnv
    ? { ok: true, detail: "configured via env" }
    : process.env.AR_OPENAI_KEY_FILE?.trim()
      ? statKeyFileNonEmpty(resolveKeyPath("AR_OPENAI_KEY_FILE", ""))
      : { ok: false, detail: "Missing (set AR_OPENAI_API_KEY / OPENAI_API_KEY or AR_OPENAI_KEY_FILE)" };
  const hasJevEnv = Boolean(
    process.env.TYPESAFE_API_KEY?.trim() || process.env.AR_JEV_API_KEY?.trim(),
  );
  const jevKeyCheck = hasJevEnv
    ? { ok: true, detail: "configured via env" }
    : process.env.AR_JEV_KEY_FILE?.trim()
      ? statKeyFileNonEmpty(resolveKeyPath("AR_JEV_KEY_FILE", ""))
      : { ok: false, detail: "Missing (set TYPESAFE_API_KEY / AR_JEV_API_KEY or AR_JEV_KEY_FILE)" };
  checks.key_files_stat = {
    ok: openAiKeyCheck.ok && jevKeyCheck.ok,
    detail: `openai_compat=${openAiKeyCheck.detail}; jev=${jevKeyCheck.detail}`,
  };

  // 6. $AR_VAR_DIR writability & W-1 live probe report
  const varDir = process.env.AR_VAR_DIR?.trim() || DEFAULT_VAR_DIR;
  let varWritable = false;
  try {
    fs.accessSync(varDir, fs.constants.R_OK | fs.constants.W_OK);
    varWritable = true;
  } catch {
    varWritable = false;
  }
  checks.var_dir = {
    ok: varWritable,
    detail: varWritable ? `writable (${varDir})` : `not writable (${varDir})`,
  };

  const probeReportPath = path.join(varDir, "runs", "w-1-probes-report.json");
  try {
    const report = JSON.parse(fs.readFileSync(probeReportPath, "utf-8")) as {
      overall_passed?: boolean;
      generated_at?: string;
    };
    checks.w1_live_probe_report = {
      ok: report.overall_passed === true,
      detail: `overall_passed=${String(report.overall_passed)} (${probeReportPath})`,
    };
  } catch (err) {
    checks.w1_live_probe_report = {
      ok: false,
      detail: `Missing/invalid probe report (${probeReportPath}): ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  // 7. Normalized benchmark manifests (size_bytes + sha256 verification)
  const normRoot = path.join(varDir, "normalized_benchmarks");
  const benchmarks: Record<string, BenchmarkCheckResult> = {};

  for (const benchmarkId of BENCHMARKS) {
    const dir = path.join(normRoot, benchmarkId);
    const manifestPath = path.join(dir, "manifest.json");
    const entryResult: BenchmarkCheckResult = {
      ok: false,
      manifest_path: manifestPath,
      verified_sizes: 0,
      verified_sha256: 0,
      errors: [],
    };

    try {
      const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as {
        schema_version?: string;
        benchmark_id?: string;
        corpus_doc_count?: number;
        doc_recall_denominator_total?: number;
        files?: Record<string, { size_bytes: number; sha256: string }>;
      };
      entryResult.schema_version = manifest.schema_version;
      entryResult.corpus_doc_count = manifest.corpus_doc_count;
      entryResult.doc_recall_denominator_total = manifest.doc_recall_denominator_total;

      if (manifest.schema_version !== SCHEMA_VERSION) {
        entryResult.errors.push(`schema_version=${String(manifest.schema_version)} !== ${SCHEMA_VERSION}`);
      }
      if (manifest.benchmark_id !== benchmarkId) {
        entryResult.errors.push(`benchmark_id=${String(manifest.benchmark_id)} !== ${benchmarkId}`);
      }
      const files = manifest.files ?? {};
      if (Object.keys(files).length === 0) {
        entryResult.errors.push("manifest.files is empty");
      }

      for (const [fileName, meta] of Object.entries(files)) {
        const filePath = path.join(dir, fileName);
        if (!fs.existsSync(filePath)) {
          entryResult.errors.push(`Missing file: ${fileName}`);
          continue;
        }
        const st = fs.statSync(filePath);
        if (st.size !== meta.size_bytes) {
          entryResult.errors.push(`${fileName} size mismatch: disk=${st.size} !== manifest=${meta.size_bytes}`);
          continue;
        }
        entryResult.verified_sizes += 1;

        const isQueryFile = fileName.startsWith("queries.") && fileName.endsWith(".normalized.jsonl");
        const isSmallCorpusOrSlice =
          fileName === "corpus.dev_slice.normalized.jsonl" ||
          (fileName === "corpus.normalized.jsonl" && st.size <= MAX_CORPUS_FULL_HASH_BYTES);

        if (isQueryFile || isSmallCorpusOrSlice) {
          const actualSha = await sha256File(filePath);
          if (actualSha !== meta.sha256) {
            entryResult.errors.push(`${fileName} sha256 mismatch: disk=${actualSha} !== manifest=${meta.sha256}`);
          } else {
            entryResult.verified_sha256 += 1;
          }
        }
      }
    } catch (err) {
      entryResult.errors.push(err instanceof Error ? err.message : String(err));
    }

    entryResult.ok = entryResult.errors.length === 0;
    benchmarks[benchmarkId] = entryResult;
  }

  const allChecksPassed = Object.values(checks).every((c) => c.ok);
  const allBenchmarksPassed = Object.values(benchmarks).every((b) => b.ok);
  const ok = allChecksPassed && allBenchmarksPassed;
  const payload = {
    ok,
    command: "preflight",
    schema_version: SCHEMA_VERSION,
    checks,
    benchmarks,
    duration_ms: Date.now() - startedAt,
  };

  if (jsonOutput) {
    console.log(JSON.stringify(payload, null, 2));
  } else {
    console.log(`[retrieval-eval preflight] ok=${ok} schema=${SCHEMA_VERSION} (${payload.duration_ms}ms)`);
    for (const [name, res] of Object.entries(checks)) {
      console.log(`  ${res.ok ? "PASS" : "FAIL"} ${name}: ${res.detail}`);
    }
    for (const [id, b] of Object.entries(benchmarks)) {
      console.log(
        `  ${b.ok ? "PASS" : "FAIL"} benchmark:${id} docs=${b.corpus_doc_count ?? "?"} sizes=${b.verified_sizes} sha256=${b.verified_sha256}${b.errors.length ? ` errors=${b.errors.join("; ")}` : ""}`,
      );
    }
  }

  return ok ? 0 : 1;
}

function filterMatchingTestFiles(testFiles: string[], patternSource: string): string[] {
  const pattern = new RegExp(patternSource);
  const matching = testFiles.filter((relPath) =>
    pattern.test(fs.readFileSync(path.join(SKELETON_ROOT, relPath), "utf-8")),
  );
  return matching.length > 0 ? matching : testFiles;
}

function buildModuleTestArgs(mod: GateModule): string[] {
  const base = ["--experimental-strip-types", "--test", "--test-reporter=tap"];
  const allTestFiles = fs
    .readdirSync(path.join(SKELETON_ROOT, "tests"))
    .filter((f) => f.endsWith(".test.ts"))
    .sort()
    .map((f) => path.join("tests", f));

  const patterns: Record<Exclude<GateModule, "ALL">, string> = {
    CONTRACTS: "\\[CONTRACTS\\]|core-schemas|lifecycle hook|Extension hooks",
    M1: "\\[M1\\]|UTF-8|ReadReceipt|byte-citation",
    M3: "\\[M3\\]|Multi-hop|Piika",
    M4: "\\[M4\\]|RevocableBeliefLedger|GlobalBudgetGate|GlobalBudgetController|AbortSignal",
    M6: "\\[M6\\]",
  };

  if (mod === "ALL") {
    return [...base, ...allTestFiles];
  }
  const pat = patterns[mod];
  return [...base, "--test-name-pattern", pat, ...filterMatchingTestFiles(allTestFiles, pat)];
}

function parseTapCounts(tapOutput: string): { total: number; passed: number; failed: number } {
  const matchCount = (pattern: RegExp): number => {
    const m = tapOutput.match(pattern);
    return m?.[1] ? Number.parseInt(m[1], 10) : 0;
  };
  return {
    total: matchCount(/^#\s*tests\s+(\d+)/m),
    passed: matchCount(/^#\s*pass\s+(\d+)/m),
    failed: matchCount(/^#\s*fail\s+(\d+)/m),
  };
}

function runModuleGate(modRaw: string | undefined, jsonOutput: boolean): number {
  const startedAt = Date.now();
  const mod = (modRaw ?? "ALL").toUpperCase() as GateModule;
  if (!VALID_MODULES.includes(mod)) {
    const errPayload = {
      ok: false,
      command: "module-gate",
      error: `Invalid --module '${String(modRaw)}'. Allowed: ${VALID_MODULES.join(", ")}`,
    };
    console.error(jsonOutput ? JSON.stringify(errPayload, null, 2) : errPayload.error);
    return 1;
  }

  const testArgs = buildModuleTestArgs(mod);
  const proc = spawnSync(process.execPath, testArgs, {
    cwd: SKELETON_ROOT,
    encoding: "utf-8",
    stdio: ["ignore", "pipe", "pipe"],
  });

  const combined = `${proc.stdout ?? ""}\n${proc.stderr ?? ""}`;
  const counts = parseTapCounts(combined);
  const ok = proc.status === 0 && counts.failed === 0 && counts.passed > 0;

  const payload = {
    ok,
    command: "module-gate",
    module: mod,
    schema_version: SCHEMA_VERSION,
    total: counts.total,
    passed: counts.passed,
    failed: counts.failed,
    exit_code: proc.status ?? 1,
    duration_ms: Date.now() - startedAt,
    ...(ok ? {} : { diagnostic_tail: combined.trim().split("\n").slice(-25).join("\n") }),
  };

  if (jsonOutput) {
    console.log(JSON.stringify(payload, null, 2));
  } else {
    console.log(
      `[retrieval-eval module-gate] module=${mod} ok=${ok} passed=${counts.passed}/${counts.total} failed=${counts.failed} (${payload.duration_ms}ms)`,
    );
    if (!ok) {
      console.error(combined);
    }
  }

  return ok ? 0 : 1;
}

function printUsage(): void {
  console.log(
    [
      "Usage: retrieval-eval <command> [options]",
      "",
      "Commands:",
      "  preflight [--json]                                  Verify Node26, Pi SDK, Schema v1.5.0, Python preflight, GPU, stat-only keys, and normalized benchmarks",
      "  module-gate [--module ALL|M1|M3|M4|M6|CONTRACTS] [--json]  Execute deterministic contract & module verification suites",
      "  run-check --run-dir <dir> [--queries-jsonl <path>] [--snapshot-dir <dir>] [--judge-model jev-1.14.0|offline] [--out <file>] [--json]",
      "  triage --run-dir <dir> [--verdicts <file>] [--out <file>] [--json]",
      "  ratchet --add-from-run <dir> [--compare-v0-run-dir <dir>] [--cases-dir <dir>] [--max-locked <n>] [--max-frontier <n>] [--json]",
      "  ratchet --verify-all [--cases-dir <dir>] [--judge-model jev-1.14.0|offline] [--min-cases <n>] [--candidate-runs <d1,d2,...>] [--allow-partial-candidates] [--json]",
    ].join("\n"),
  );
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const command = args[0];
  const rest = args.slice(1);

  if (!command || command === "--help" || command === "-h") {
    printUsage();
    process.exit(0);
  }

  const jsonOutput = args.includes("--json");

  if (command === "preflight") {
    process.exit(await runPreflight(jsonOutput));
  }

  if (command === "module-gate") {
    const mod = parseFlagValue(rest, "--module");
    process.exit(runModuleGate(mod, jsonOutput));
  }

  if (command === "run-check") {
    const runDirRaw = parseFlagValue(rest, "--run-dir");
    if (!runDirRaw) {
      console.error("Missing required flag: --run-dir <dir>");
      process.exit(1);
    }
    const runDir = path.resolve(process.cwd(), runDirRaw);
    const queriesJsonlRaw = parseFlagValue(rest, "--queries-jsonl");
    const snapshotDirRaw = parseFlagValue(rest, "--snapshot-dir");
    const outRaw = parseFlagValue(rest, "--out");
    const cacheDirRaw = parseFlagValue(rest, "--cache-dir");
    const judgeRaw = parseFlagValue(rest, "--judge-model") ?? "jev-1.14.0";
    if (judgeRaw !== "jev-1.14.0" && judgeRaw !== "offline") {
      console.error(`Invalid --judge-model '${judgeRaw}'. Expected 'jev-1.14.0' or 'offline'.`);
      process.exit(1);
    }
    const concRaw = parseFlagValue(rest, "--concurrency");
    const concurrency = concRaw ? Math.max(1, Number.parseInt(concRaw, 10)) : 4;
    const report = await executeRunCheck({
      runDir,
      queriesJsonlPath: queriesJsonlRaw ? path.resolve(process.cwd(), queriesJsonlRaw) : undefined,
      snapshotDir: snapshotDirRaw ? path.resolve(process.cwd(), snapshotDirRaw) : undefined,
      judgeMode: judgeRaw,
      outPath: outRaw ? path.resolve(process.cwd(), outRaw) : undefined,
      cacheDir: cacheDirRaw ? path.resolve(process.cwd(), cacheDirRaw) : undefined,
      repoRoot: REPO_ROOT,
      concurrency,
    });
    if (jsonOutput) {
      const { records: _omitRecords, ...summary } = report;
      console.log(JSON.stringify(summary, null, 2));
    } else {
      console.log(
        `[run-check] ${report.benchmark_id} (${report.stage_preset}) pass=${report.pass_count}/${report.total_evaluated} (${(report.pass_rate * 100).toFixed(1)}%) process_compliance=${(report.process_compliance_rate * 100).toFixed(1)}% doc_recall=${report.mean_evidence_recall_at_k} nuggets=${report.mean_nugget_coverage_ratio}`,
      );
    }
    process.exit(0);
  }

  if (command === "triage") {
    const runDirRaw = parseFlagValue(rest, "--run-dir");
    if (!runDirRaw) {
      console.error("Missing required flag: --run-dir <dir>");
      process.exit(1);
    }
    const runDir = path.resolve(process.cwd(), runDirRaw);
    const verdictsRaw = parseFlagValue(rest, "--verdicts");
    const outRaw = parseFlagValue(rest, "--out");
    const res = executeTriage({
      runDir,
      verdictsPath: verdictsRaw ? path.resolve(process.cwd(), verdictsRaw) : undefined,
      outPath: outRaw ? path.resolve(process.cwd(), outRaw) : undefined,
    });
    if (jsonOutput) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      console.log(
        `[triage] ${res.benchmark_id} (${res.stage_preset}) dominant=${res.dominant_failure_bucket} pass_rate=${(res.pass_rate * 100).toFixed(1)}% whitelist=${JSON.stringify(res.allowed_edit_whitelist)}`,
      );
    }
    process.exit(0);
  }

  if (command === "ratchet") {
    const addFromRunRaw = parseFlagValue(rest, "--add-from-run");
    const verifyAll = rest.includes("--verify-all");
    const casesDirRaw = parseFlagValue(rest, "--cases-dir");
    const casesDir = casesDirRaw
      ? path.resolve(process.cwd(), casesDirRaw)
      : path.join(SKELETON_ROOT, "eval", "ratchet_cases");

    if (addFromRunRaw) {
      const runDir = path.resolve(process.cwd(), addFromRunRaw);
      const compareRaw = parseFlagValue(rest, "--compare-v0-run-dir");
      const queriesRaw = parseFlagValue(rest, "--queries-jsonl");
      const verdictsRaw = parseFlagValue(rest, "--verdicts");
      const maxLockedRaw = parseFlagValue(rest, "--max-locked");
      const maxFrontierRaw = parseFlagValue(rest, "--max-frontier");
      const res = executeRatchetAddFromRun({
        runDir,
        compareBaselineRunDir: compareRaw ? path.resolve(process.cwd(), compareRaw) : undefined,
        queriesJsonlPath: queriesRaw ? path.resolve(process.cwd(), queriesRaw) : undefined,
        verdictsPath: verdictsRaw ? path.resolve(process.cwd(), verdictsRaw) : undefined,
        casesDir,
        maxLocked: maxLockedRaw ? Number.parseInt(maxLockedRaw, 10) : undefined,
        maxFrontier: maxFrontierRaw ? Number.parseInt(maxFrontierRaw, 10) : undefined,
      });
      if (jsonOutput) {
        console.log(JSON.stringify(res, null, 2));
      } else {
        console.log(
          `[ratchet add] ${res.cases_dir}: +${res.added_locked.length} LOCKED_PASS, +${res.added_frontier.length} FRONTIER_DIAGNOSTIC`,
        );
      }
      process.exit(0);
    }

    if (verifyAll) {
      const judgeRaw = parseFlagValue(rest, "--judge-model") ?? "jev-1.14.0";
      if (judgeRaw !== "jev-1.14.0" && judgeRaw !== "offline") {
        console.error(`Invalid --judge-model '${judgeRaw}'.`);
        process.exit(1);
      }
      const minCasesRaw = parseFlagValue(rest, "--min-cases");
      const minCases = minCasesRaw ? Number.parseInt(minCasesRaw, 10) : 20;
      const cacheDirRaw = parseFlagValue(rest, "--cache-dir");
      const candidateRunsRaw = parseFlagValue(rest, "--candidate-runs");
      const candidateRunDirs = candidateRunsRaw
        ? candidateRunsRaw
            .split(",")
            .map((d) => d.trim())
            .filter(Boolean)
            .map((d) => path.resolve(process.cwd(), d))
        : undefined;
      const allowPartialCandidates = rest.includes("--allow-partial-candidates");
      const res = await executeRatchetVerifyAll({
        casesDir,
        judgeMode: judgeRaw,
        minCases,
        cacheDir: cacheDirRaw ? path.resolve(process.cwd(), cacheDirRaw) : undefined,
        repoRoot: REPO_ROOT,
        candidateRunDirs,
        allowPartialCandidates,
      });
      if (jsonOutput) {
        console.log(JSON.stringify(res, null, 2));
      } else {
        console.log(
          `[ratchet verify-all] ok=${res.ok} cases=${res.total_cases} locked=${res.locked_pass_count} regressions=${res.locked_regressions} frontier=${res.frontier_diagnostic_count}`,
        );
      }
      process.exit(res.ok ? 0 : 1);
    }

    console.error("ratchet requires either --add-from-run <dir> or --verify-all");
    process.exit(1);
  }

  console.error(`Unknown subcommand '${command}'. Run with --help for usage.`);
  process.exit(1);
}

main().catch((err) => {
  console.error("[retrieval-eval FATAL]", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
