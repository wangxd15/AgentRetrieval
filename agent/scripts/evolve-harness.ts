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

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const AGENT_ROOT = path.resolve(__dirname, "..");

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
  const agentsText = fs.existsSync(agentsPath) ? fs.readFileSync(agentsPath, "utf-8") : "";
  return {
    candidate_id: "seed_v2_2_0",
    parent_id: null,
    generation: 0,
    created_at: new Date().toISOString(),
    rationale: "Current verified baseline harness configuration",
    components: {
      system_prompt: agentsText.slice(0, 6_000),
    },
  };
}

async function main(): Promise<void> {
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
    seedCandidate,
    ...(modeRaw !== "analyze-only"
      ? { proposer: createOpenAiReflectiveProposer({ modelId: reflectorModel }) }
      : {}),
    ...(modeRaw === "evolve"
      ? { adapter: createSubprocessEvalAdapter({ agentRootDir: AGENT_ROOT }) }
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
