/**
 * Streaming Stage W-1 TypeBox Validator for Normalized Benchmarks.
 *
 * Uses `readline.createInterface` over `fs.createReadStream` so large corpora
 * (e.g. EnterpriseRAG-Bench 511,962 docs) validate strictly line-by-line with
 * constant heap usage and zero secret access.
 *
 * Usage:
 *   ./scripts/with-node.sh node --experimental-strip-types scripts/validate-normalized-benchmarks.ts
 */

import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { Value } from "../src/contracts/deps.ts";
import {
  NormalizedCorpusDocSchema,
  NormalizedEvalQuerySchema,
} from "../src/contracts/core-schemas.ts";

const DEFAULT_VAR_DIR = process.env.AR_VAR_DIR?.trim() || path.resolve(import.meta.dirname, "../..", "var");
const BENCHMARKS = [
  "musique",
  "wixqa",
  "longmemeval_s",
  "longmemeval_v1",
  "enterpriserag_bench",
  "herb",
  "qasper",
  "locomo",
  "memoryagentbench",
] as const;
const SPLITS = ["dev", "holdout", "test"] as const;

interface ManifestShape {
  schema_version: string;
  benchmark_id: string;
  corpus_doc_count: number;
  query_split_counts: Record<"dev" | "holdout" | "test", number>;
  doc_recall_denominator_by_split: Record<"dev" | "holdout" | "test", number>;
  doc_recall_denominator_total: number;
  dev_slice_doc_count?: number;
  wixqa_79_query_count?: number;
  dev_slice_target_docs?: number;
  dev_slice_source_distribution?: Record<string, number>;
}

async function streamValidateJsonl(
  filePath: string,
  onRow: (row: unknown, lineNum: number) => void,
): Promise<number> {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Missing required normalized JSONL file: ${filePath}`);
  }
  const stream = fs.createReadStream(filePath, { encoding: "utf-8" });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  let count = 0;
  try {
    let lineNum = 0;
    for await (const rawLine of rl) {
      lineNum += 1;
      const line = rawLine.trim();
      if (!line) continue;
      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch (err) {
        throw new Error(`Invalid JSON at ${filePath}:${lineNum}: ${String(err)}`);
      }
      count += 1;
      onRow(parsed, lineNum);
    }
  } finally {
    rl.close();
    stream.destroy();
  }
  return count;
}

function formatSchemaErrors(schema: Parameters<typeof Value.Errors>[0], value: unknown): string {
  const firstErrors = [...Value.Errors(schema, value)].slice(0, 5);
  return firstErrors.map((e) => `${e.path || "<root>"}: ${e.message}`).join("; ");
}

async function validateBenchmark(normRoot: string, benchmarkId: (typeof BENCHMARKS)[number]): Promise<void> {
  const dir = path.join(normRoot, benchmarkId);
  const manifestPath = path.join(dir, "manifest.json");
  if (!fs.existsSync(manifestPath)) {
    throw new Error(`Missing manifest.json for ${benchmarkId}: ${manifestPath}`);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as ManifestShape;
  if (manifest.benchmark_id !== benchmarkId) {
    throw new Error(`Manifest benchmark_id mismatch: expected ${benchmarkId}, got ${manifest.benchmark_id}`);
  }

  const corpusDocIds = new Set<string>();
  const corpusPath = path.join(dir, "corpus.normalized.jsonl");
  const corpusCount = await streamValidateJsonl(corpusPath, (row, lineNum) => {
    if (!Value.Check(NormalizedCorpusDocSchema, row)) {
      throw new Error(
        `NormalizedCorpusDocSchema failed at ${corpusPath}:${lineNum}: ${formatSchemaErrors(NormalizedCorpusDocSchema, row)}`,
      );
    }
    if (row.benchmark_id !== benchmarkId) {
      throw new Error(`Unexpected benchmark_id=${row.benchmark_id} in ${corpusPath}:${lineNum}`);
    }
    if (corpusDocIds.has(row.doc_id)) {
      throw new Error(`Duplicate doc_id=${row.doc_id} in ${corpusPath}:${lineNum}`);
    }
    corpusDocIds.add(row.doc_id);
  });

  if (corpusCount !== manifest.corpus_doc_count) {
    throw new Error(
      `[${benchmarkId}] corpus count mismatch: counted=${corpusCount}, manifest=${manifest.corpus_doc_count}`,
    );
  }

  const devSlicePath = path.join(dir, "corpus.dev_slice.normalized.jsonl");
  const devSliceDocIds = new Set<string>();
  const devSliceSourceCounts: Record<string, number> = {};
  let devSliceCount = 0;
  if (fs.existsSync(devSlicePath)) {
    devSliceCount = await streamValidateJsonl(devSlicePath, (row, lineNum) => {
      if (!Value.Check(NormalizedCorpusDocSchema, row)) {
        throw new Error(
          `NormalizedCorpusDocSchema failed at ${devSlicePath}:${lineNum}: ${formatSchemaErrors(NormalizedCorpusDocSchema, row)}`,
        );
      }
      if (!corpusDocIds.has(row.doc_id)) {
        throw new Error(`dev_slice references unknown doc_id=${row.doc_id} at ${devSlicePath}:${lineNum}`);
      }
      if (devSliceDocIds.has(row.doc_id)) {
        throw new Error(`Duplicate doc_id=${row.doc_id} in ${devSlicePath}:${lineNum}`);
      }
      devSliceDocIds.add(row.doc_id);
      const rawSourceType = (row.native_metadata as { source_type?: unknown } | undefined)?.source_type;
      const sourceType = typeof rawSourceType === "string" && rawSourceType.trim() ? rawSourceType.trim() : "unknown";
      devSliceSourceCounts[sourceType] = (devSliceSourceCounts[sourceType] ?? 0) + 1;
    });
    if (
      manifest.dev_slice_doc_count !== undefined &&
      devSliceCount !== manifest.dev_slice_doc_count
    ) {
      throw new Error(
        `[${benchmarkId}] dev_slice count mismatch: counted=${devSliceCount}, manifest=${manifest.dev_slice_doc_count}`,
      );
    }
    if (benchmarkId === "enterpriserag_bench") {
      if (devSliceCount !== 50000) {
        throw new Error(
          `[enterpriserag_bench] expected dev_slice_doc_count === 50000, got ${devSliceCount}`,
        );
      }
      const slackCount = devSliceSourceCounts["slack"] ?? 0;
      const slackRatio = devSliceCount > 0 ? slackCount / devSliceCount : 0;
      if (slackRatio < 0.53 || slackRatio > 0.59) {
        throw new Error(
          `[enterpriserag_bench] slack ratio out of bounds [0.53, 0.59]: ${slackRatio.toFixed(4)} (${slackCount}/${devSliceCount})`,
        );
      }
    }
  } else if (benchmarkId === "enterpriserag_bench") {
    throw new Error(`[enterpriserag_bench] missing stratified corpus.dev_slice.normalized.jsonl: ${devSlicePath}`);
  }

  let totalQueries = 0;
  let totalWithEvidence = 0;
  let musiqueUnansCount = 0;
  let musiqueDecompCount = 0;
  let lmeAbsCount = 0;
  let lmeAbsExplainedCount = 0;
  const seenQueryIds = new Set<string>();

  for (const split of SPLITS) {
    const qPath = path.join(dir, `queries.${split}.normalized.jsonl`);
    let splitWithEv = 0;
    const splitCount = await streamValidateJsonl(qPath, (row, lineNum) => {
      if (!Value.Check(NormalizedEvalQuerySchema, row)) {
        throw new Error(
          `NormalizedEvalQuerySchema failed at ${qPath}:${lineNum}: ${formatSchemaErrors(NormalizedEvalQuerySchema, row)}`,
        );
      }
      if (row.benchmark_id !== benchmarkId || row.split !== split) {
        throw new Error(
          `Split/benchmark mismatch at ${qPath}:${lineNum}: got ${row.benchmark_id}/${row.split}`,
        );
      }
      if (seenQueryIds.has(row.query_id)) {
        throw new Error(
          `Duplicate query_id=${row.query_id} across splits in ${benchmarkId} (${qPath}:${lineNum})`,
        );
      }
      seenQueryIds.add(row.query_id);

      if (row.scoped_doc_ids) {
        for (const scopedDocId of row.scoped_doc_ids) {
          if (!corpusDocIds.has(scopedDocId)) {
            throw new Error(
              `Broken scoped_doc_ids referential integrity in ${qPath}:${lineNum}: query_id=${row.query_id} references missing doc_id=${scopedDocId}`,
            );
          }
        }
      }

      if (row.gold_doc_count !== undefined && row.gold_doc_count !== row.gold_evidence.length) {
        throw new Error(
          `gold_doc_count mismatch in ${qPath}:${lineNum}: query_id=${row.query_id}, gold_doc_count=${row.gold_doc_count}, gold_evidence.length=${row.gold_evidence.length}`,
        );
      }

      if (row.gold_evidence.length > 0) {
        splitWithEv += 1;
        for (const ev of row.gold_evidence) {
          if (!corpusDocIds.has(ev.doc_id)) {
            throw new Error(
              `Broken referential integrity in ${qPath}:${lineNum}: query_id=${row.query_id} references missing doc_id=${ev.doc_id}`,
            );
          }
          if (benchmarkId === "enterpriserag_bench" && devSliceDocIds.size > 0 && !devSliceDocIds.has(ev.doc_id)) {
            throw new Error(
              `[enterpriserag_bench] gold doc_id=${ev.doc_id} for query_id=${row.query_id} missing from 50k dev_slice`,
            );
          }
        }
      }

      if (benchmarkId === "musique") {
        if (row.query_id.endsWith("__unans") || row.is_unanswerable) {
          musiqueUnansCount += 1;
          if (!row.is_unanswerable) {
            throw new Error(`[musique] __unans query missing is_unanswerable=true: ${row.query_id}`);
          }
          if (!row.gold_nuggets?.[0]?.startsWith("llm_abstention_checker|")) {
            throw new Error(`[musique] __unans query missing llm_abstention_checker eval_fn: ${row.query_id}`);
          }
          if (!Array.isArray(row.scoped_doc_ids) || row.scoped_doc_ids.length !== 20) {
            throw new Error(
              `[musique] __unans query expected 20 scoped_doc_ids, got ${row.scoped_doc_ids?.length ?? 0}: ${row.query_id}`,
            );
          }
        } else if (Array.isArray(row.question_decomposition) && row.question_decomposition.length > 0) {
          musiqueDecompCount += 1;
        }
      }

      if (
        (benchmarkId === "longmemeval_s" || benchmarkId === "longmemeval_v1") &&
        (row.query_id.endsWith("_abs") ||
          row.query_id.endsWith("-abs") ||
          row.gold_nuggets?.[0]?.startsWith("llm_abstention_checker|"))
      ) {
        lmeAbsCount += 1;
        const hasNonEmptyExplanation =
          Array.isArray(row.gold_negative_explanations) &&
          row.gold_negative_explanations.some((s) => typeof s === "string" && s.trim().length > 0);
        if (!hasNonEmptyExplanation) {
          throw new Error(
            `[${benchmarkId}] -abs query missing non-empty gold_negative_explanations: ${row.query_id}`,
          );
        }
        lmeAbsExplainedCount += 1;
      }
    });

    if (splitCount !== manifest.query_split_counts[split]) {
      throw new Error(
        `[${benchmarkId}/${split}] query count mismatch: counted=${splitCount}, manifest=${manifest.query_split_counts[split]}`,
      );
    }
    if (splitWithEv !== manifest.doc_recall_denominator_by_split[split]) {
      throw new Error(
        `[${benchmarkId}/${split}] gold_evidence denominator mismatch: counted=${splitWithEv}, manifest=${manifest.doc_recall_denominator_by_split[split]}`,
      );
    }
    totalQueries += splitCount;
    totalWithEvidence += splitWithEv;
  }

  if (totalWithEvidence !== manifest.doc_recall_denominator_total) {
    throw new Error(
      `[${benchmarkId}] doc_recall_denominator_total mismatch: counted=${totalWithEvidence}, manifest=${manifest.doc_recall_denominator_total}`,
    );
  }
  if (benchmarkId === "enterpriserag_bench" && totalWithEvidence !== 470) {
    throw new Error(
      `[enterpriserag_bench] expected doc_recall_denominator_total === 470, got ${totalWithEvidence}`,
    );
  }

  if (benchmarkId === "musique") {
    const sag2DocIdsPath = path.join(dir, "sag2_corpus_doc_ids.json");
    if (fs.existsSync(sag2DocIdsPath)) {
      const sag2DocIds = JSON.parse(fs.readFileSync(sag2DocIdsPath, "utf-8")) as string[];
      if (sag2DocIds.length !== 11656) {
        throw new Error(`[musique] expected sag2_corpus_doc_ids.json length === 11656, got ${sag2DocIds.length}`);
      }
      for (const docId of sag2DocIds) {
        if (!corpusDocIds.has(docId)) {
          throw new Error(`[musique] sag2_corpus_doc_ids references missing doc_id=${docId}`);
        }
      }
      if (musiqueUnansCount !== 300) {
        throw new Error(`[musique] expected 300 __unans queries alongside SAG2, got ${musiqueUnansCount}`);
      }
      const answerableCount = totalQueries - musiqueUnansCount;
      if (musiqueDecompCount !== answerableCount) {
        throw new Error(
          `[musique] expected question_decomposition on 100% of answerable SAG2 queries (${musiqueDecompCount}/${answerableCount})`,
        );
      }
    }
  }

  let wixqa79Count: number | undefined;
  if (benchmarkId === "wixqa") {
    const wixqa79Path = path.join(dir, "queries.wixqa_79.normalized.jsonl");
    if (!fs.existsSync(wixqa79Path)) {
      throw new Error(`[wixqa] missing multi-article slice file: ${wixqa79Path}`);
    }
    const wixqa79Ids = new Set<string>();
    wixqa79Count = await streamValidateJsonl(wixqa79Path, (row, lineNum) => {
      if (!Value.Check(NormalizedEvalQuerySchema, row)) {
        throw new Error(
          `NormalizedEvalQuerySchema failed at ${wixqa79Path}:${lineNum}: ${formatSchemaErrors(NormalizedEvalQuerySchema, row)}`,
        );
      }
      if (row.benchmark_id !== "wixqa") {
        throw new Error(`Unexpected benchmark_id=${row.benchmark_id} in ${wixqa79Path}:${lineNum}`);
      }
      if (row.sub_dataset !== "wixqa_expertwritten" && row.sub_dataset !== "wixqa_simulated") {
        throw new Error(
          `[wixqa_79] unexpected sub_dataset=${String(row.sub_dataset)} for ${row.query_id}`,
        );
      }
      if (row.gold_evidence.length < 2) {
        throw new Error(
          `[wixqa_79] expected >= 2 gold docs, got ${row.gold_evidence.length} for ${row.query_id}`,
        );
      }
      if (row.gold_doc_count !== row.gold_evidence.length) {
        throw new Error(
          `[wixqa_79] gold_doc_count mismatch for ${row.query_id}: ${row.gold_doc_count} vs ${row.gold_evidence.length}`,
        );
      }
      if (wixqa79Ids.has(row.query_id)) {
        throw new Error(`[wixqa_79] duplicate query_id=${row.query_id}`);
      }
      wixqa79Ids.add(row.query_id);
      for (const ev of row.gold_evidence) {
        if (!corpusDocIds.has(ev.doc_id)) {
          throw new Error(
            `[wixqa_79] missing doc_id=${ev.doc_id} for query_id=${row.query_id}`,
          );
        }
      }
    });
    if (wixqa79Count !== 79) {
      throw new Error(`[wixqa] expected queries.wixqa_79.normalized.jsonl count === 79, got ${wixqa79Count}`);
    }
    if (manifest.wixqa_79_query_count !== undefined && manifest.wixqa_79_query_count !== 79) {
      throw new Error(
        `[wixqa] manifest.wixqa_79_query_count mismatch: expected 79, got ${manifest.wixqa_79_query_count}`,
      );
    }
  }

  const summary: Record<string, unknown> = {
    benchmark_id: benchmarkId,
    corpus_docs: corpusCount,
    queries_total: totalQueries,
    query_split_counts: manifest.query_split_counts,
    doc_recall_denominator_total: totalWithEvidence,
    valid: true,
  };
  if (benchmarkId === "enterpriserag_bench") {
    summary.dev_slice_docs = devSliceCount;
    summary.slack_ratio = Number(((devSliceSourceCounts["slack"] ?? 0) / Math.max(1, devSliceCount)).toFixed(4));
  }
  if (benchmarkId === "wixqa") {
    summary.wixqa_79_count = wixqa79Count;
  }
  if (benchmarkId === "musique") {
    summary.musique_unans_count = musiqueUnansCount;
    summary.musique_decomp_count = musiqueDecompCount;
  }
  if (benchmarkId === "longmemeval_s" || benchmarkId === "longmemeval_v1") {
    summary.abs_queries = lmeAbsCount;
    summary.abs_negative_explanations_verified = lmeAbsExplainedCount;
  }

  console.log(JSON.stringify(summary));
}

async function main(): Promise<void> {
  const varDir = process.env.AR_VAR_DIR?.trim() || DEFAULT_VAR_DIR;
  const normRoot = path.join(varDir, "normalized_benchmarks");
  const args = process.argv.slice(2);
  const bIdx = args.indexOf("--benchmarks");
  const requested =
    bIdx >= 0 && args[bIdx + 1]
      ? args[bIdx + 1]!
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      : BENCHMARKS.filter((b) => fs.existsSync(path.join(normRoot, b, "manifest.json")));
  for (const benchmarkId of requested) {
    await validateBenchmark(normRoot, benchmarkId as (typeof BENCHMARKS)[number]);
  }
  console.log(`[W-1 Normalizer Validation] All ${requested.length} benchmarks passed TypeBox & referential integrity checks.`);
}

main().catch((err) => {
  console.error("[W-1 Normalizer Validation ERROR]", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
