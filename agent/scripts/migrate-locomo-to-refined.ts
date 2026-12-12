#!/usr/bin/env node
/**
 * Permanent LoCoMo Normalization Migration (`mem-eval-suite/LoCoMo_refined` + `dial481/locomo-audit`).
 *
 * Replaces raw noisy `locomo10.json`-derived queries (`1,986`) under
 * `<varDir>/normalized_benchmarks/locomo/queries.{dev,holdout,test}.normalized.jsonl`
 * with the clean audited subset (`1,742` queries: `1,296` LoCoMo_refined Cat 1-4 + `446` Cat 5):
 *   1. Drops ALL 99 `dial481_99_score_corrupting` errors.
 *   2. Drops all Cat 1-4 items removed by `LoCoMo_refined` (145 additional noisy items, 158 total Cat 1-4 dropped).
 *   3. Updates `gold_answers` (and `gold_nuggets`) of retained Cat 1-4 items to `LoCoMo_refined` human-audited answers.
 *   4. Sets `manifest.refined_clean = true` so `run-benchmark-eval.ts` hard-gate accepts the dataset.
 *   5. Preserves `<varDir>/runs/` historical trajectories untouched.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  NormalizedEvalQuerySchema,
  validateContract,
  type NormalizedEvalQuery,
} from "../src/contracts/core-schemas.ts";
import { resolveRuntimeEnv } from "../src/harness/effective-config.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(SKELETON_ROOT, "..");

interface Dial481AuditEntry {
  question_id: string;
  error_type: string;
}

interface RefinedEntry {
  qa_id?: string;
  sample_id: string;
  qa_index?: number;
  category?: string;
  question: string;
  answer: string[];
}

interface LocomoAuditMapFile {
  dial481_99_score_corrupting: Record<string, Dial481AuditEntry>;
  dial481_57_wrong_citation?: Record<string, Dial481AuditEntry>;
  locomo_refined_by_sample_question: Record<string, RefinedEntry>;
}

function parseArgValue(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length && !args[idx + 1]!.startsWith("--")) {
    return args[idx + 1];
  }
  const eq = args.find((a) => a.startsWith(`${flag}=`));
  return eq ? eq.slice(flag.length + 1) : undefined;
}

function resolveDefaultAuditMapPath(): string {
  const runtimeEnv = resolveRuntimeEnv(process.env, REPO_ROOT);
  const candidates = [
    path.join(runtimeEnv.sharedDatasetsDir, "locomo-audit/ar_qid_audit_map.json"),
    path.join(REPO_ROOT, "datasets", "locomo-audit/ar_qid_audit_map.json"),
  ];
  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  return candidates[0]!;
}

function extractSampleId(queryId: string): string {
  const m = queryId.match(/^locomo_(conv-\d+)_/);
  return m?.[1] ?? "";
}

function isCat5Query(q: NormalizedEvalQuery): boolean {
  return Boolean(q.is_unanswerable || (q.sub_dataset ?? "").toLowerCase().startsWith("cat_5"));
}

function sha256File(filePath: string): { size_bytes: number; sha256: string } {
  const buf = fs.readFileSync(filePath);
  return {
    size_bytes: buf.byteLength,
    sha256: createHash("sha256").update(buf).digest("hex"),
  };
}

function atomicWriteFileSync(targetPath: string, content: string): void {
  const tmpPath = `${targetPath}.tmp.${process.pid}.${Date.now()}`;
  fs.writeFileSync(tmpPath, content, "utf-8");
  fs.renameSync(tmpPath, targetPath);
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const runtimeEnv = resolveRuntimeEnv(process.env, REPO_ROOT);
  const varDir = path.resolve(process.cwd(), parseArgValue(args, "--var-dir") ?? runtimeEnv.varDir);
  const auditMapPath = path.resolve(process.cwd(), parseArgValue(args, "--audit-map") ?? resolveDefaultAuditMapPath());
  const dryRun = args.includes("--dry-run");

  const locomoDir = path.join(varDir, "normalized_benchmarks", "locomo");
  const manifestPath = path.join(locomoDir, "manifest.json");
  if (!fs.existsSync(manifestPath)) {
    throw new Error(`LoCoMo manifest not found: ${manifestPath}`);
  }
  if (!fs.existsSync(auditMapPath)) {
    throw new Error(`LoCoMo audit map not found: ${auditMapPath}`);
  }

  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as Record<string, any>;
  const auditMap = JSON.parse(fs.readFileSync(auditMapPath, "utf-8")) as LocomoAuditMapFile;

  const splits = ["dev", "holdout", "test"] as const;
  let rawTotal = 0;
  let keptTotal = 0;
  let cat14Kept = 0;
  let cat5Kept = 0;
  let droppedDial48199 = 0;
  let droppedLocomoRefinedOnly = 0;
  let relabeledGoldAnswers = 0;

  const splitOutputs = new Map<string, { path: string; lines: string[]; kept: NormalizedEvalQuery[] }>();
  const querySplitCounts: Record<string, number> = {};
  const docRecallDenominatorBySplit: Record<string, number> = {};
  const categoryCounts: Record<string, number> = {};

  for (const split of splits) {
    const splitPath = path.join(locomoDir, `queries.${split}.normalized.jsonl`);
    if (!fs.existsSync(splitPath)) {
      throw new Error(`Missing LoCoMo split file: ${splitPath}`);
    }
    const rawLines = fs
      .readFileSync(splitPath, "utf-8")
      .split(/\r?\n/)
      .filter((line) => line.trim().length > 0);
    const keptQueries: NormalizedEvalQuery[] = [];
    const outputLines: string[] = [];

    for (const line of rawLines) {
      rawTotal += 1;
      const q = JSON.parse(line) as NormalizedEvalQuery;
      if (!validateContract(NormalizedEvalQuerySchema, q)) {
        throw new Error(`Invalid input NormalizedEvalQuery in ${splitPath}: ${String((q as any).query_id)}`);
      }
      if (auditMap.dial481_99_score_corrupting[q.query_id]) {
        droppedDial48199 += 1;
        continue;
      }

      let nextQuery: NormalizedEvalQuery = q;
      const isCat5 = isCat5Query(q);
      if (isCat5) {
        cat5Kept += 1;
      } else {
        const key = `${extractSampleId(q.query_id)}||${q.question.trim()}`;
        const ref = auditMap.locomo_refined_by_sample_question[key];
        if (!ref) {
          droppedLocomoRefinedOnly += 1;
          continue;
        }
        cat14Kept += 1;
        if (ref.answer.length > 0) {
          const sameAnswers =
            ref.answer.length === q.gold_answers.length &&
            ref.answer.every((val, i) => val === q.gold_answers[i]);
          if (!sameAnswers) {
            relabeledGoldAnswers += 1;
            nextQuery = {
              ...q,
              gold_answers: [...ref.answer],
              ...(q.gold_nuggets !== undefined || q.eval_track === "COVERAGE_NUGGETS"
                ? { gold_nuggets: [...ref.answer] }
                : {}),
            };
          }
        }
      }

      if (!validateContract(NormalizedEvalQuerySchema, nextQuery)) {
        throw new Error(`Migrated query failed NormalizedEvalQuerySchema validation: ${nextQuery.query_id}`);
      }
      keptTotal += 1;
      keptQueries.push(nextQuery);
      outputLines.push(JSON.stringify(nextQuery));
      const catKey = nextQuery.sub_dataset ?? (isCat5 ? "cat_5_abs" : "unknown");
      categoryCounts[catKey] = (categoryCounts[catKey] ?? 0) + 1;
    }

    querySplitCounts[split] = keptQueries.length;
    docRecallDenominatorBySplit[split] = keptQueries.filter(
      (q) => !q.is_unanswerable && q.gold_evidence.length > 0,
    ).length;
    splitOutputs.set(split, { path: splitPath, lines: outputLines, kept: keptQueries });
  }

  const docRecallDenominatorTotal = Object.values(docRecallDenominatorBySplit).reduce((a, b) => a + b, 0);

  if (!dryRun) {
    for (const [, entry] of splitOutputs) {
      atomicWriteFileSync(entry.path, entry.lines.join("\n") + "\n");
    }

    const corpusPath = path.join(locomoDir, "corpus.normalized.jsonl");
    const filesMeta: Record<string, { size_bytes: number; sha256: string }> = {};
    if (fs.existsSync(corpusPath)) {
      filesMeta["corpus.normalized.jsonl"] = sha256File(corpusPath);
    }
    for (const split of splits) {
      const fname = `queries.${split}.normalized.jsonl`;
      filesMeta[fname] = sha256File(path.join(locomoDir, fname));
    }

    const existingSources: string[] = Array.isArray(manifest.raw_sources) ? [...manifest.raw_sources] : [];
    const refinedRef = "mem-eval-suite/LoCoMo_refined (questions.jsonl)";
    if (!existingSources.includes(refinedRef)) existingSources.push(refinedRef);
    if (!existingSources.includes(auditMapPath)) existingSources.push(auditMapPath);

    const nextManifest = {
      ...manifest,
      refined_clean: true,
      refined_migrated_at: new Date().toISOString(),
      refined_source: "mem-eval-suite/LoCoMo_refined + dial481/locomo-audit(99 excluded)",
      refined_stats: {
        raw_total: rawTotal,
        kept_total: keptTotal,
        cat1_4_kept: cat14Kept,
        cat5_kept: cat5Kept,
        dropped_dial481_99: droppedDial48199,
        dropped_locomo_refined_only: droppedLocomoRefinedOnly,
        relabeled_gold_answers: relabeledGoldAnswers,
      },
      raw_sources: existingSources,
      query_split_counts: querySplitCounts,
      doc_recall_denominator_by_split: docRecallDenominatorBySplit,
      doc_recall_denominator_total: docRecallDenominatorTotal,
      files: {
        ...(manifest.files ?? {}),
        ...filesMeta,
      },
      category_counts: categoryCounts,
    };
    atomicWriteFileSync(manifestPath, JSON.stringify(nextManifest, null, 2) + "\n");
  }

  console.log(
    JSON.stringify(
      {
        dry_run: dryRun,
        locomo_dir: locomoDir,
        audit_map: auditMapPath,
        raw_total: rawTotal,
        kept_total: keptTotal,
        cat1_4_kept: cat14Kept,
        cat5_kept: cat5Kept,
        dropped_dial481_99: droppedDial48199,
        dropped_locomo_refined_only: droppedLocomoRefinedOnly,
        relabeled_gold_answers: relabeledGoldAnswers,
        query_split_counts: querySplitCounts,
        doc_recall_denominator_by_split: docRecallDenominatorBySplit,
        doc_recall_denominator_total: docRecallDenominatorTotal,
        category_counts: categoryCounts,
        refined_clean: !dryRun ? true : Boolean(manifest.refined_clean),
      },
      null,
      2,
    ),
  );
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
