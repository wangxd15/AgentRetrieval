#!/usr/bin/env node
/**
 * Dual-Loop Reflective Harness Evolution CLI (`scripts/evolve-harness.ts`).
 *
 * Supports three modes:
 * - `analyze-only`: zero-API-cost failure clustering, priority attribution & 3-tier split sampling.
 * - `dry-run`: runs outer-loop attribution + inner-loop reflective mutation + anti-overfit linting without live benchmark runs.
 * - `evolve`: executes full outer + inner dual-loop evolution across 3 verification tiers & Pareto selection.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  DualLoopHarnessEvolver,
  createOpenAiReflectiveProposer,
  createSubprocessEvalAdapter,
  type HarnessCandidate,
} from "../src/evolution/index.ts";
import { assertUnboundedPrompt } from "../src/harness/bounded-slice.ts";
import {
  CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT,
  PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT,
} from "../src/harness/auxiliary-verifiers.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const AGENT_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(AGENT_ROOT, "..");

function loadDotEnvIfPresent(envPath: string): void {
  if (!fs.existsSync(envPath)) return;
  const lines = fs.readFileSync(envPath, "utf-8").split(/\r?\n/);
  for (const raw of lines) {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq <= 0) continue;
    const key = trimmed.slice(0, eq).trim();
    if (!key || process.env[key] !== undefined) continue;
    let val = trimmed.slice(eq + 1).trim();
    if (
      (val.startsWith("\"") && val.endsWith("\"")) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    process.env[key] = val;
  }
}

function parseFlagValue(args: readonly string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

function parseIntFlag(raw: string | undefined, fallback: number, label: string): number {
  if (raw === undefined) return fallback;
  const val = Number.parseInt(raw, 10);
  if (!Number.isInteger(val) || val < 0) {
    throw new Error(`Invalid integer for ${label}: '${raw}'`);
  }
  return val;
}

function printHelp(): void {
  console.log(
    [
      "Usage: evolve-harness.ts [options]",
      "",
      "Options:",
      "  --mode <analyze-only|dry-run|evolve>   Execution mode (default: analyze-only)",
      "  --run-roots <dir1,dir2,...>            Comma-separated run root directories or direct benchmark dirs",
      "  --out-dir <dir>                        Output workspace directory (required)",
      "  --max-rounds <int>                     Maximum evolution rounds (default: 3)",
      "  --error-batch-size <int>               Stage-1 failing query subset cap (default: 24)",
      "  --guard-batch-size <int>               Stage-2 anti-regression guard cap (default: 24)",
      "  --val-batch-size <int>                 Stage-3 disjoint validation cap (default: same as guard)",
      "  --concurrency <int>                    Subprocess eval concurrency (default: 4)",
      "  --max-regressions <int>                Stage-2 allowed guard regressions (default: 0)",
      "  --proposals-per-round <int>            Stage-1 Best-of-K mutation proposals per round (default: 1)",
      "  --paired-guard-recheck                 Re-run parent on flagged Stage-2 failures to filter sampling variance",
      "  --max-recheck-failures <int>           Max Stage-2 failures eligible for paired re-check (default: ceil(0.25*N))",
      "  --mutation-mode <surgical_patch|full_rewrite>  Reflector edit mode (default: surgical_patch)",
      "  --disable-jev-rerank                   Disable JEV SORT_ONLY in subprocess runs",
      "  --enable-pareto-merge                  Attempt GEPA-style modular Pareto merge across frontier peers",
      "  --reflector-model <id>                 Optional override model ID for reflective mutation",
      "  --seed-candidate-file <path>           Optional JSON file for initial HarnessCandidate",
      "  --json                                 Emit machine-readable JSON summary",
      "  --help                                 Show help",
    ].join("\n"),
  );
}

function loadSeedCandidate(seedFile?: string): HarnessCandidate {
  if (seedFile && fs.existsSync(seedFile)) {
    return JSON.parse(fs.readFileSync(seedFile, "utf-8")) as HarnessCandidate;
  }
  const agentsPath = path.join(AGENT_ROOT, "AGENTS.md");
  const agentsText = fs.existsSync(agentsPath)
    ? assertUnboundedPrompt(fs.readFileSync(agentsPath, "utf-8"), "AGENTS.md", 500)
    : "";
  return {
    candidate_id: "seed_v2_2_0",
    parent_id: null,
    generation: 0,
    created_at: new Date().toISOString(),
    rationale: "Current verified baseline harness configuration",
    components: {
      system_prompt: agentsText,
      pre_delivery_evaluator: assertUnboundedPrompt(
        PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT,
        "PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT",
        500,
      ),
      clean_context_finalizer: assertUnboundedPrompt(
        CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT,
        "CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT",
        500,
      ),
    },
  };
}

async function main(): Promise<void> {
  loadDotEnvIfPresent(path.join(REPO_ROOT, ".env"));
  const args = process.argv.slice(2);
  if (args.includes("--help") || args.includes("-h")) {
    printHelp();
    process.exit(0);
  }

  const modeRaw = parseFlagValue(args, "--mode") ?? "analyze-only";
  if (modeRaw !== "analyze-only" && modeRaw !== "dry-run" && modeRaw !== "evolve") {
    throw new Error(`Unsupported --mode '${modeRaw}'. Expected analyze-only | dry-run | evolve.`);
  }

  const runRootsRaw = parseFlagValue(args, "--run-roots") ?? "";
  const runRoots = runRootsRaw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (runRoots.length === 0) {
    throw new Error("--run-roots <dir1,dir2,...> is required.");
  }

  const outDir = parseFlagValue(args, "--out-dir");
  if (!outDir) {
    throw new Error("--out-dir <dir> is required.");
  }

  const maxRounds = parseIntFlag(parseFlagValue(args, "--max-rounds"), 3, "--max-rounds");
  const errorBatchSize = parseIntFlag(
    parseFlagValue(args, "--error-batch-size"),
    24,
    "--error-batch-size",
  );
  const guardBatchSize = parseIntFlag(
    parseFlagValue(args, "--guard-batch-size"),
    24,
    "--guard-batch-size",
  );
  const valBatchSize = parseIntFlag(
    parseFlagValue(args, "--val-batch-size"),
    guardBatchSize,
    "--val-batch-size",
  );
  const concurrency = Math.max(1, parseIntFlag(parseFlagValue(args, "--concurrency"), 4, "--concurrency"));
  const maxAllowedRegressions = parseIntFlag(
    parseFlagValue(args, "--max-regressions"),
    0,
    "--max-regressions",
  );
  const proposalsPerRound = Math.max(
    1,
    parseIntFlag(parseFlagValue(args, "--proposals-per-round"), 1, "--proposals-per-round"),
  );
  const maxRecheckRaw = parseFlagValue(args, "--max-recheck-failures");
  const maxRecheckGuardFailures =
    maxRecheckRaw !== undefined
      ? parseIntFlag(maxRecheckRaw, 6, "--max-recheck-failures")
      : undefined;
  const enablePairedGuardRecheck = args.includes("--paired-guard-recheck");
  const mutationModeRaw = parseFlagValue(args, "--mutation-mode") ?? "surgical_patch";
  if (mutationModeRaw !== "surgical_patch" && mutationModeRaw !== "full_rewrite") {
    throw new Error(
      `Unsupported --mutation-mode '${mutationModeRaw}'. Expected surgical_patch | full_rewrite.`,
    );
  }
  const enableJevRerank = !args.includes("--disable-jev-rerank");
  const enableParetoMerge = args.includes("--enable-pareto-merge");
  const reflectorModel = parseFlagValue(args, "--reflector-model");
  const seedFile = parseFlagValue(args, "--seed-candidate-file");
  const jsonOut = args.includes("--json");

  const seedCandidate = loadSeedCandidate(seedFile);
  const evolver = new DualLoopHarnessEvolver({
    mode: modeRaw,
    runRoots,
    outDir: path.resolve(outDir),
    maxRounds,
    errorBatchSize,
    guardBatchSize,
    valBatchSize,
    proposalsPerRound,
    seedCandidate,
    enableParetoMerge,
    thresholds: {
      maxAllowedRegressions,
      enablePairedGuardRecheck,
      ...(maxRecheckGuardFailures !== undefined ? { maxRecheckGuardFailures } : {}),
    },
    ...(modeRaw !== "analyze-only"
      ? {
          proposer: createOpenAiReflectiveProposer({
            modelId: reflectorModel,
            mutationMode: mutationModeRaw,
          }),
        }
      : {}),
    ...(modeRaw === "evolve"
      ? {
          adapter: createSubprocessEvalAdapter({
            agentRootDir: AGENT_ROOT,
            concurrency,
            enableJevRerank,
            baselineRunRoots: runRoots,
          }),
        }
      : {}),
  });

  const result = await evolver.run();

  if (jsonOut) {
    console.log(
      JSON.stringify(
        {
          ok: true,
          mode: modeRaw,
          out_dir: path.resolve(outDir),
          attribution_markdown_path: result.attribution_markdown_path,
          total_evaluated: result.latest_attribution.total_evaluated,
          total_pass: result.latest_attribution.total_pass,
          total_fail: result.latest_attribution.total_fail,
          overall_pass_rate: result.latest_attribution.overall_pass_rate,
          overall_compliance_rate: result.latest_attribution.overall_compliance_rate,
          mean_evidence_recall: result.latest_attribution.mean_evidence_recall,
          funnel_histogram: result.latest_attribution.funnel_histogram,
          sub_cluster_histogram: result.latest_attribution.sub_cluster_histogram,
          top_clusters: result.latest_attribution.prioritized_clusters.slice(0, 6).map((c) => ({
            cluster_key: c.cluster_key,
            count: c.count,
            share: c.share_of_failures,
            actionable: c.actionable_for_harness,
            recommended_components: c.recommended_components,
            benchmarks: c.benchmarks,
          })),
          rounds_executed: result.state.rounds.length,
          frontier_size: result.state.frontier.length,
        },
        null,
        2,
      ),
    );
  } else {
    console.log(
      `[evolve-harness] mode=${modeRaw} evaluated=${result.latest_attribution.total_evaluated} pass=${result.latest_attribution.total_pass} fail=${result.latest_attribution.total_fail} report=${result.attribution_markdown_path}`,
    );
  }
}

main().catch((err) => {
  console.error("[evolve-harness FATAL]", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
