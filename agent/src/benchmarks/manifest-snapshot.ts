/**
 * Castorini Piika v0.3.0 Compatible Benchmark Manifest Snapshot Writer & Reader
 *
 * Aligns with `castorini/piika/src/benchmarks/run_manifest.ts` (`benchmark_manifest_snapshot.json`)
 * so benchmark runs record reproducible SHA-256 input hashes, `corpus_version`, and `HarnessFeatureFlags`.
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import {
  BenchmarkManifestSnapshotSchema,
  validateContract,
  type BenchmarkManifestSnapshot,
  type HarnessFeatureFlags,
} from "../contracts/core-schemas.ts";

function hashFileIfPresent(filePath?: string): {
  exists: boolean;
  algorithm?: "sha256";
  sha256?: string;
  bytes?: number;
} {
  if (!filePath) return { exists: false };
  const abs = resolve(filePath);
  if (!existsSync(abs)) return { exists: false };
  const buf = readFileSync(abs);
  return {
    exists: true,
    algorithm: "sha256",
    sha256: createHash("sha256").update(buf).digest("hex"),
    bytes: buf.length,
  };
}

export interface WriteBenchmarkSnapshotParams {
  runDir: string;
  benchmarkId: string;
  benchmarkDisplayName?: string;
  datasetId?: string;
  querySetId?: string;
  promptVariant?: string;
  queryPath?: string;
  qrelsPath?: string;
  secondaryQrelsPath?: string;
  groundTruthPath?: string;
  indexPath?: string;
  corpusVersion: string;
  harnessFlags: HarnessFeatureFlags;
}

export function writePiikaBenchmarkManifestSnapshot(
  params: WriteBenchmarkSnapshotParams,
): { snapshotPath: string; snapshot: BenchmarkManifestSnapshot } {
  mkdirSync(params.runDir, { recursive: true });
  const snapshotPath = resolve(params.runDir, "benchmark_manifest_snapshot.json");

  const snapshot: BenchmarkManifestSnapshot = {
    benchmark_id: params.benchmarkId,
    benchmark_display_name: params.benchmarkDisplayName ?? params.benchmarkId,
    dataset_id: params.datasetId ?? params.benchmarkId,
    query_set_id: params.querySetId ?? "dev",
    prompt_variant: params.promptVariant ?? "universal_evidence_investigator_v1",
    query_path: params.queryPath ?? `data/normalized/${params.benchmarkId}/queries.jsonl`,
    qrels_path: params.qrelsPath ?? `data/normalized/${params.benchmarkId}/qrels.tsv`,
    secondary_qrels_path: params.secondaryQrelsPath,
    ground_truth_path: params.groundTruthPath,
    index_path: params.indexPath ?? `snapshots/${params.corpusVersion}`,
    corpus_version: params.corpusVersion,
    harness_flags: params.harnessFlags,
    input_hashes: {
      query: hashFileIfPresent(params.queryPath),
      qrels: hashFileIfPresent(params.qrelsPath),
      ...(params.secondaryQrelsPath
        ? { secondary_qrels: hashFileIfPresent(params.secondaryQrelsPath) }
        : {}),
      ...(params.groundTruthPath
        ? { ground_truth: hashFileIfPresent(params.groundTruthPath) }
        : {}),
    },
    created_at: new Date().toISOString(),
  };

  writeFileSync(snapshotPath, JSON.stringify(snapshot, null, 2), "utf-8");
  return { snapshotPath, snapshot };
}

export function detectPiikaBenchmarkManifestSnapshot(
  runPath: string,
): { runRoot: string; snapshotPath: string; snapshot: BenchmarkManifestSnapshot } | null {
  const resolved = resolve(runPath);
  const runRoot = basename(resolved) === "merged" ? dirname(resolved) : resolved;
  const snapshotPath = resolve(runRoot, "benchmark_manifest_snapshot.json");
  if (!existsSync(snapshotPath)) return null;

  const raw = JSON.parse(readFileSync(snapshotPath, "utf-8")) as unknown;
  if (!validateContract(BenchmarkManifestSnapshotSchema, raw)) {
    return null;
  }
  return { runRoot, snapshotPath, snapshot: raw };
}
