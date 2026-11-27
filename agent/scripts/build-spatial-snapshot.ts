/**
 * Offline Spatial Tree Snapshot CLI (`scripts/build-spatial-snapshot.ts`)
 *
 * Builds immutable 6-table SQLite WAL + `raw_utf8.bin` spatial snapshots for normalized
 * benchmarks (`musique`, `wixqa`, `longmemeval_s`, `enterpriserag_bench`, or `all-dev`)
 * under `$AR_VAR_DIR/snapshots/<benchmark_id>/<corpus_version>/`.
 */

import fs from "node:fs";
import path from "node:path";
import { buildSpatialSnapshotFromJsonl } from "../src/storage/sqlite-spatial-snapshot.ts";

const DEFAULT_VAR_DIR = process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../..", "var");
const BENCHMARKS = [
  "musique",
  "wixqa",
  "longmemeval_v1",
  "longmemeval_s",
  "enterpriserag_bench",
  "herb",
  "qasper",
  "locomo",
  "memoryagentbench",
] as const;
const OPTIONAL_PILOT_BENCHMARKS = [
  "wixqa_pilot160_clean",
  "wixqa_pilot160_linkgraph",
  "wixqa_pilot160_corpusmap",
] as const;
type BenchmarkId = (typeof BENCHMARKS)[number] | (typeof OPTIONAL_PILOT_BENCHMARKS)[number];

function parseFlagValue(args: readonly string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

function parsePositiveInt(raw: string | undefined, fallback: number, name: string): number {
  if (raw === undefined) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`Invalid integer value for ${name}: '${raw}'`);
  }
  return parsed;
}

function loadHaystackAllowedDocIds(benchmarkDir: string): Set<string> | undefined {
  const haystackPath = path.join(benchmarkDir, "haystack_doc_ids.json");
  if (!fs.existsSync(haystackPath)) {
    return undefined;
  }
  const raw = JSON.parse(fs.readFileSync(haystackPath, "utf-8")) as Record<string, unknown>;
  const allowed = new Set<string>();
  for (const val of Object.values(raw)) {
    if (Array.isArray(val)) {
      for (const item of val) {
        if (typeof item === "string" && item.length > 0) {
          allowed.add(item);
        }
      }
    }
  }
  return allowed;
}

function printHelp(): void {
  console.log(
    [
      "Usage: build-spatial-snapshot --benchmark <musique|wixqa|longmemeval_v1|longmemeval_s|enterpriserag_bench|all-dev> [options]",
      "",
      "Options:",
      "  --dev-slice                    Use corpus.dev_slice.normalized.jsonl or haystack_doc_ids.json filter when present",
      "  --normalized-root <dir>        Override <varDir>/normalized_benchmarks root directory",
      "  --corpus-version-prefix <str>  Override snapshot directory prefix (e.g., snap_s1 -> snap_<bench>_s1_<hash>)",
      "  --no-update-current            Build immutable snapshot without modifying <benchmark>/current symlink",
      "  --max-chunk-bytes <int>        Maximum UTF-8 bytes per chunk (default: 3200)",
      "  --overlap-bytes <int>          UTF-8 byte overlap between adjacent intra-section chunks (default: 240)",
      "  --json                         Emit machine-readable JSON summary",
    ].join("\n"),
  );
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  if (args.includes("--help") || args.includes("-h")) {
    printHelp();
    process.exit(0);
  }

  const benchmarkArg = parseFlagValue(args, "--benchmark") ?? "all-dev";
  const devSlice = args.includes("--dev-slice");
  const jsonOutput = args.includes("--json");
  const normalizedRootOverride = parseFlagValue(args, "--normalized-root");
  const corpusVersionPrefix = parseFlagValue(args, "--corpus-version-prefix");
  const updateCurrentSymlink = !args.includes("--no-update-current");
  const maxChunkBytes = parsePositiveInt(
    parseFlagValue(args, "--max-chunk-bytes"),
    3_200,
    "--max-chunk-bytes",
  );
  const overlapBytes = parsePositiveInt(
    parseFlagValue(args, "--overlap-bytes"),
    240,
    "--overlap-bytes",
  );

  let targets: BenchmarkId[];
  if (benchmarkArg === "all-dev") {
    targets = [...BENCHMARKS];
  } else if (
    (BENCHMARKS as readonly string[]).includes(benchmarkArg) ||
    (OPTIONAL_PILOT_BENCHMARKS as readonly string[]).includes(benchmarkArg)
  ) {
    targets = [benchmarkArg as BenchmarkId];
  } else {
    throw new Error(
      `Unsupported --benchmark '${benchmarkArg}'. Expected one of: ${[...BENCHMARKS, ...OPTIONAL_PILOT_BENCHMARKS].join(", ")}, all-dev`,
    );
  }

  const varDir = process.env.AR_VAR_DIR?.trim() || DEFAULT_VAR_DIR;
  const normalizedRoot = normalizedRootOverride
    ? path.resolve(process.cwd(), normalizedRootOverride)
    : path.join(varDir, "normalized_benchmarks");
  const snapshotsRoot = path.join(varDir, "snapshots");
  const startedAll = Date.now();

  const summaries: Array<{
    benchmark_id: string;
    source_jsonl: string;
    corpus_version: string;
    doc_count: number;
    node_count: number;
    chunk_count: number;
    raw_bin_bytes: number;
    sqlite_bytes: number;
    duration_ms: number;
    manifest_valid: boolean;
    snapshot_dir: string;
  }> = [];

  for (const benchmarkId of targets) {
    const benchDir = path.join(normalizedRoot, benchmarkId);
    const devSliceJsonl = path.join(benchDir, "corpus.dev_slice.normalized.jsonl");
    const fullJsonl = path.join(benchDir, "corpus.normalized.jsonl");
    const jsonlPath = devSlice && fs.existsSync(devSliceJsonl) ? devSliceJsonl : fullJsonl;
    if (!fs.existsSync(jsonlPath)) {
      throw new Error(`Normalized corpus JSONL not found: ${jsonlPath}`);
    }

    const allowedDocIds = devSlice ? loadHaystackAllowedDocIds(benchDir) : undefined;
    const res = await buildSpatialSnapshotFromJsonl({
      benchmarkId,
      jsonlPath,
      snapshotsRootDir: snapshotsRoot,
      ...(corpusVersionPrefix ? { corpusVersionPrefix } : {}),
      maxChunkBytes,
      chunkOverlapBytes: overlapBytes,
      allowedDocIds,
      updateCurrentSymlink,
    });

    const summary = {
      benchmark_id: res.benchmark_id,
      source_jsonl: path.basename(jsonlPath),
      corpus_version: res.corpus_version,
      doc_count: res.doc_count,
      node_count: res.node_count,
      chunk_count: res.chunk_count,
      raw_bin_bytes: res.raw_bin_bytes,
      sqlite_bytes: res.sqlite_bytes,
      duration_ms: res.duration_ms,
      manifest_valid: res.manifest_valid,
      snapshot_dir: res.snapshot_dir,
    };
    summaries.push(summary);

    if (!jsonOutput) {
      console.log(
        `[snapshot] ${summary.benchmark_id} source=${summary.source_jsonl} version=${summary.corpus_version} docs=${summary.doc_count} chunks=${summary.chunk_count} raw_bytes=${summary.raw_bin_bytes} sqlite_bytes=${summary.sqlite_bytes} valid=${summary.manifest_valid} (${summary.duration_ms}ms)`,
      );
    }
  }

  const allValid = summaries.every((s) => s.manifest_valid && s.doc_count > 0 && s.chunk_count > 0);
  if (jsonOutput) {
    console.log(
      JSON.stringify(
        {
          ok: allValid,
          dev_slice: devSlice,
          max_chunk_bytes: maxChunkBytes,
          overlap_bytes: overlapBytes,
          snapshots_root: snapshotsRoot,
          total_duration_ms: Date.now() - startedAll,
          snapshots: summaries,
        },
        null,
        2,
      ),
    );
  }
  if (!allValid) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error("[build-spatial-snapshot FATAL]", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
