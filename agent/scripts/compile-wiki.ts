#!/usr/bin/env node
/**
 * Standalone Pure TypeScript Entity-Wiki Compiler CLI (`agent/scripts/compile-wiki.ts`).
 *
 * Zero-Python replacement for `python -m agent_retrieval.wiki.cli`.
 */

import path from "node:path";
import { pathToFileURL } from "node:url";
import { resolveRepoRoot } from "../src/shared/runtime-paths.ts";
import { compileWikiBenchmark } from "../src/wiki/compiler.ts";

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

function parseCsvSet(raw: string | undefined): Set<string> | undefined {
  if (!raw || !raw.trim()) return undefined;
  const items = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return items.length > 0 ? new Set(items) : undefined;
}

function printUsage(): void {
  process.stdout.write(
    [
      "Usage: compile-wiki.ts --benchmark <id> [options]",
      "",
      "Options:",
      "  --benchmark <id>            Benchmark or collection identifier (alias: --collection)",
      "  --collection <id>           Alias for --benchmark",
      "  --var-dir <dir>             Root var directory (default: AR_VAR_DIR or <repo>/var)",
      "  --input-dir <dir>           Input directory containing corpus.normalized.jsonl",
      "  --source-jsonl <file>       Explicit path to input corpus.normalized.jsonl",
      "  --output-dir <dir>          Output directory for compiled corpus.normalized.jsonl & report",
      "  --scope-query-ids <ids>     Comma-separated query_ids",
      "  --scope-products <names>    Comma-separated HERB product names",
      "  --scope-runs <prefixes>     Comma-separated MAB run prefixes",
      "  --pass1-workers <n>         Pass 1 concurrency (default: 4)",
      "  --pass234-workers <n>       Pass 2/3/4 concurrency (default: 2)",
      "  --pass1-model <id>          Override Pass 1 model",
      "  --pass234-model <id>        Override Pass 2/3/4 model",
      "  --json                      Print compact JSON summary",
      "",
    ].join("\n"),
  );
}

export async function runCompileWikiCli(argv: string[]): Promise<number> {
  const args = [...argv];
  if (args.includes("-h") || args.includes("--help") || args.length === 0) {
    printUsage();
    return args.length === 0 ? 2 : 0;
  }

  const benchmark = takeFlagValue(args, "--benchmark") ?? takeFlagValue(args, "--collection");
  if (!benchmark) {
    process.stderr.write("Missing required --benchmark <id> or --collection <id>.\n");
    printUsage();
    return 2;
  }

  const repoRoot = resolveRepoRoot();
  const varDir = path.resolve(
    takeFlagValue(args, "--var-dir") ?? process.env.AR_VAR_DIR ?? path.join(repoRoot, "var"),
  );
  const inputDir = takeFlagValue(args, "--input-dir");
  const sourceJsonl = takeFlagValue(args, "--source-jsonl");
  const outputDir = takeFlagValue(args, "--output-dir");
  const scopeQueryIds = parseCsvSet(takeFlagValue(args, "--scope-query-ids"));
  const scopeProducts = parseCsvSet(takeFlagValue(args, "--scope-products"));
  const scopeRuns = parseCsvSet(takeFlagValue(args, "--scope-runs"));
  const pass1WorkersRaw = takeFlagValue(args, "--pass1-workers");
  const pass234WorkersRaw = takeFlagValue(args, "--pass234-workers");
  const pass1Model = takeFlagValue(args, "--pass1-model");
  const pass234Model = takeFlagValue(args, "--pass234-model");
  const jsonMode = takeBooleanFlag(args, "--json");

  const report = await compileWikiBenchmark({
    benchmark,
    varDir,
    ...(inputDir ? { inputDir: path.resolve(inputDir) } : {}),
    ...(sourceJsonl ? { sourceJsonl: path.resolve(sourceJsonl) } : {}),
    ...(outputDir ? { outputDir: path.resolve(outputDir) } : {}),
    ...(scopeQueryIds ? { scopeQueryIds } : {}),
    ...(scopeProducts ? { scopeProducts } : {}),
    ...(scopeRuns ? { scopeRuns } : {}),
    ...(pass1WorkersRaw ? { pass1Workers: Number.parseInt(pass1WorkersRaw, 10) } : {}),
    ...(pass234WorkersRaw ? { pass234Workers: Number.parseInt(pass234WorkersRaw, 10) } : {}),
    ...(pass1Model ? { pass1Model } : {}),
    ...(pass234Model ? { pass234Model } : {}),
    repoRoot,
  });

  if (jsonMode) {
    process.stdout.write(`${JSON.stringify({ ok: true, report }, null, 2)}\n`);
  } else {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  }
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  runCompileWikiCli(process.argv.slice(2)).then(
    (code) => {
      process.exitCode = code;
    },
    (err) => {
      process.stderr.write(`${err instanceof Error ? err.message : String(err)}\n`);
      process.exitCode = 1;
    },
  );
}
