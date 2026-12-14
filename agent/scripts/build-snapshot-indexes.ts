#!/usr/bin/env node
/**
 * Standalone Pure TypeScript Snapshot Indexer CLI (`agent/scripts/build-snapshot-indexes.ts`).
 *
 * Zero-Python replacement for `python -m agent_retrieval.daemon.snapshot_indexer`.
 */

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { buildSnapshotIndexes } from "../src/ingest/snapshot-indexer.ts";
import { resolveRepoRoot } from "../src/shared/runtime-paths.ts";

function takeFlagValue(args: string[], flag: string): string | undefined {
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i]!;
    if (a === flag && i + 1 < args.length) {
      const val = args[i + 1]!;
      args.splice(i, 2);
      return val;
    }
    if (a.startsWith(`${flag}=`)) {
      const val = a.slice(flag.length + 1);
      args.splice(i, 1);
      return val;
    }
  }
  return undefined;
}

function takeBooleanFlag(args: string[], flag: string): boolean {
  const idx = args.indexOf(flag);
  if (idx >= 0) {
    args.splice(idx, 1);
    return true;
  }
  return false;
}

function printUsage(): void {
  process.stdout.write(
    [
      "Usage: build-snapshot-indexes.ts --snapshot-dir <dir[,dir2]> [options]",
      "",
      "Options:",
      "  --snapshot-dir <dir>        Snapshot directory (or comma-separated list)",
      "  --benchmark <id>            Resolve <var-dir>/snapshots/<id>/current",
      "  --var-dir <dir>             Root var directory (default: AR_VAR_DIR or <repo>/var)",
      "  --build-bm25                Build bm25.zvec",
      "  --build-rg                  Build rg_docs/",
      "  --no-build-rg               Skip rg_docs/",
      "  --build-term-stats          Build term_stats.sqlite",
      "  --build-sparse              Build neural_sparse.inv (ARSPINV1)",
      "  --sparse-model-dir <dir>    Sparse model directory (or AR_SPARSE_MODEL_DIR)",
      "  --backend <auto|cuda|cpu>   Native sparse encoder backend (default: auto)",
      "  --device-id <n>             CUDA device ordinal",
      "  --batch-size <n>            Sparse encode batch size (default: 64)",
      "  --max-length <n>            Sparse sequence max length (default: 512)",
      "  --top-k-terms <n>           Sparse Top-K terms per chunk (default: 256)",
      "  --force                     Rebuild existing indexes",
      "  --json                      Print JSON report",
      "",
    ].join("\n"),
  );
}

function resolveTargets(args: string[]): {
  targets: string[];
  buildBm25: boolean;
  buildRg: boolean;
  buildTermStats: boolean;
  buildSparse: boolean;
  force: boolean;
  sparseModelDir?: string;
  preferredBackend: "auto" | "cuda" | "cpu";
  deviceId?: number;
  batchSize?: number;
  maxLength?: number;
  topKTerms?: number;
  jsonMode: boolean;
  repoRoot: string;
} {
  const repoRoot = resolveRepoRoot();
  const varDir = path.resolve(
    takeFlagValue(args, "--var-dir") ?? process.env.AR_VAR_DIR ?? path.join(repoRoot, "var"),
  );
  const snapshotDirArg = takeFlagValue(args, "--snapshot-dir");
  const benchmarkArg = takeFlagValue(args, "--benchmark");
  const buildBm25Flag = takeBooleanFlag(args, "--build-bm25");
  const buildRgFlag = takeBooleanFlag(args, "--build-rg");
  const noBuildRgFlag = takeBooleanFlag(args, "--no-build-rg");
  const buildTermStatsFlag = takeBooleanFlag(args, "--build-term-stats");
  const buildSparse = takeBooleanFlag(args, "--build-sparse");
  const force = takeBooleanFlag(args, "--force");
  const jsonMode = takeBooleanFlag(args, "--json");
  const sparseModelDir = takeFlagValue(args, "--sparse-model-dir");
  const backendRaw = takeFlagValue(args, "--backend") ?? "auto";
  const deviceIdRaw = takeFlagValue(args, "--device-id");
  const batchSizeRaw = takeFlagValue(args, "--batch-size");
  const maxLengthRaw = takeFlagValue(args, "--max-length");
  const topKTermsRaw = takeFlagValue(args, "--top-k-terms");

  const anyExplicit = buildBm25Flag || buildRgFlag || buildTermStatsFlag || buildSparse;
  const buildBm25 = buildBm25Flag || !anyExplicit;
  const buildRg = noBuildRgFlag ? false : buildRgFlag || !anyExplicit || buildBm25;
  const buildTermStats = buildTermStatsFlag || buildBm25 || buildRg;

  const rawTargets = snapshotDirArg
    ? snapshotDirArg.split(",").map((s) => s.trim()).filter(Boolean)
    : benchmarkArg
      ? benchmarkArg.split(",").map((s) => s.trim()).filter(Boolean)
      : [];

  const targets = rawTargets.map((target) => {
    const asDir = path.resolve(target);
    if (fs.existsSync(path.join(asDir, "spatial.sqlite"))) {
      return asDir;
    }
    const snapCurrent = path.join(varDir, "snapshots", target, "current");
    if (fs.existsSync(path.join(snapCurrent, "spatial.sqlite"))) {
      return fs.realpathSync(snapCurrent);
    }
    throw new Error(`Snapshot directory not found or missing spatial.sqlite: ${target}`);
  });

  const preferredBackend =
    backendRaw === "cuda" || backendRaw === "cpu" ? backendRaw : "auto";

  return {
    targets,
    buildBm25,
    buildRg,
    buildTermStats,
    buildSparse,
    force,
    ...(sparseModelDir ? { sparseModelDir } : {}),
    preferredBackend,
    ...(deviceIdRaw !== undefined ? { deviceId: Number.parseInt(deviceIdRaw, 10) } : {}),
    ...(batchSizeRaw !== undefined ? { batchSize: Number.parseInt(batchSizeRaw, 10) } : {}),
    ...(maxLengthRaw !== undefined ? { maxLength: Number.parseInt(maxLengthRaw, 10) } : {}),
    ...(topKTermsRaw !== undefined ? { topKTerms: Number.parseInt(topKTermsRaw, 10) } : {}),
    jsonMode,
    repoRoot,
  };
}

export async function runBuildSnapshotIndexesCli(argv: string[]): Promise<number> {
  const args = [...argv];
  if (args.includes("-h") || args.includes("--help") || args.length === 0) {
    printUsage();
    return args.length === 0 ? 2 : 0;
  }

  const opts = resolveTargets(args);
  if (opts.targets.length === 0) {
    process.stderr.write("Missing --snapshot-dir or --benchmark.\n");
    printUsage();
    return 2;
  }

  const reports = [];
  for (const dir of opts.targets) {
    reports.push(
      await buildSnapshotIndexes(dir, {
        buildBm25: opts.buildBm25,
        buildRg: opts.buildRg,
        buildTermStats: opts.buildTermStats,
        buildSparse: opts.buildSparse,
        force: opts.force,
        sparseModelDir: opts.sparseModelDir,
        preferredBackend: opts.preferredBackend,
        deviceId: opts.deviceId,
        batchSize: opts.batchSize,
        maxLength: opts.maxLength,
        topKTerms: opts.topKTerms,
        repoRoot: opts.repoRoot,
      }),
    );
  }

  if (opts.jsonMode) {
    process.stdout.write(`${JSON.stringify({ ok: true, reports }, null, 2)}\n`);
  } else {
    for (const r of reports) {
      process.stdout.write(
        `[ts-snapshot-indexer] ${r.corpusVersion} docs=${r.docCount} chunks=${r.chunkCount} bm25=${r.bm25Built} rg=${r.rgDocsBuilt} term_stats=${r.termStatsBuilt} sparse=${r.sparseBuilt}\n`,
      );
    }
  }
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  runBuildSnapshotIndexesCli(process.argv.slice(2)).then(
    (code) => {
      process.exitCode = code;
    },
    (err) => {
      process.stderr.write(`${err instanceof Error ? err.message : String(err)}\n`);
      process.exitCode = 1;
    },
  );
}
