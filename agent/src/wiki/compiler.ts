/**
 * End-to-end 4-pass Hippocampal Entity-Wiki compiler orchestrator (`wiki/compiler.ts`).
 */

import fs from "node:fs";
import path from "node:path";
import { resolveRepoRoot } from "../shared/runtime-paths.ts";
import { atomicWriteFile, computeLineByteIndex, dumpJsonlLine, type LineByteIndex } from "./common.ts";
import { type ModelUsageStats, WikiCachedLlmClient } from "./llm-client.ts";
import type { WikiCorpusDoc } from "./models.ts";
import { backfillUncoveredSpeakerFacts } from "./passes/backfill.ts";
import { runPass1Extraction } from "./passes/pass1-extract.ts";
import { runPass2PartitionCompilation } from "./passes/pass2-compile.ts";
import { runPass3CrossDocResolution } from "./passes/pass3-resolve.ts";
import {
  type Pass4VerifierStats,
  runPass4DeterministicAndAdversarialVerifier,
} from "./passes/pass4-verify.ts";
import { buildSlidingWindows, type QueryLike, resolvePartitionPlan } from "./planner.ts";
import {
  attachPrimaryDocMetadata,
  renderDisambigCardDoc,
  renderWikiCardDoc,
} from "./render.ts";

export interface CompileWikiOptions {
  benchmark: string;
  varDir?: string;
  inputDir?: string;
  sourceJsonl?: string;
  outputDir?: string;
  scopeQueryIds?: ReadonlySet<string>;
  scopeProducts?: ReadonlySet<string>;
  scopeRuns?: ReadonlySet<string>;
  pass1Workers?: number;
  pass234Workers?: number;
  pass1Model?: string;
  pass234Model?: string;
  apiKey?: string;
  baseUrl?: string;
  provider?: string;
  retryBackoffMs?: readonly number[];
  fetchFn?: typeof fetch;
  llmClient?: WikiCachedLlmClient;
  repoRoot?: string;
}

export interface CompileWikiReport {
  schema_version: "w14.m1.v1";
  benchmark: string;
  isolation_mode: string;
  partitions_compiled: number;
  target_docs_compiled: number;
  total_input_docs: number;
  sliding_windows: number;
  local_nodes_total: number;
  verified_wiki_cards: number;
  entity_cards: number;
  disambig_cards: number;
  episodic_section_cards: number;
  pass3_resolutions_logged: number;
  pass4_verifier: Pass4VerifierStats;
  w17_backfill_stats: { cards_updated: number; facts_backfilled: number };
  llm_usage_by_stage: Record<string, ModelUsageStats>;
  elapsed_s: number;
  copied_side_files: string[];
  output_dir: string;
}

function readJsonl<T>(filePath: string): T[] {
  const out: T[] = [];
  if (!fs.existsSync(filePath)) return out;
  for (const line of fs.readFileSync(filePath, "utf-8").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    out.push(JSON.parse(trimmed) as T);
  }
  return out;
}

export async function compileWikiBenchmark(
  options: CompileWikiOptions,
): Promise<CompileWikiReport> {
  const startedMs = performance.now();
  const repoRoot = options.repoRoot ?? resolveRepoRoot();
  const varDir = path.resolve(options.varDir ?? path.join(repoRoot, "var"));
  const inDir = path.resolve(
    options.inputDir ??
      (options.sourceJsonl
        ? path.dirname(path.resolve(options.sourceJsonl))
        : path.join(varDir, "normalized_benchmarks", options.benchmark)),
  );
  const outDir = path.resolve(
    options.outputDir ?? path.join(varDir, "normalized_benchmarks_w14m1", options.benchmark),
  );
  const corpusIn = path.resolve(options.sourceJsonl ?? path.join(inDir, "corpus.normalized.jsonl"));
  if (!fs.existsSync(corpusIn)) {
    throw new Error(`Missing corpus JSONL: ${corpusIn}`);
  }

  const docs = readJsonl<WikiCorpusDoc>(corpusIn);
  const docsById = new Map<string, WikiCorpusDoc>();
  for (const d of docs) {
    docsById.set(String(d.doc_id), d);
  }

  const queries = readJsonl<QueryLike>(path.join(inDir, "queries.dev.normalized.jsonl"));

  const plan = resolvePartitionPlan({
    benchmark: options.benchmark,
    docs,
    queries,
    scopeQueryIds: options.scopeQueryIds ?? null,
    scopeProducts: options.scopeProducts ?? null,
    scopeRuns: options.scopeRuns ?? null,
  });

  const lineIndexes = new Map<string, LineByteIndex>();
  for (const did of plan.targetDocIds) {
    const doc = docsById.get(did);
    lineIndexes.set(did, computeLineByteIndex(String(doc?.raw_utf8_text ?? "")));
  }

  const { windows, parsedFactCache } = buildSlidingWindows({
    plan,
    docsById,
    lineIndexes,
  });

  const ownsClient = !options.llmClient;
  const client =
    options.llmClient ??
    new WikiCachedLlmClient({
      cacheDir: path.join(varDir, "cache", "w14_m1_llm"),
      apiKey: options.apiKey,
      baseUrl: options.baseUrl,
      provider: options.provider,
      retryBackoffMs: options.retryBackoffMs,
      fetchFn: options.fetchFn,
      repoRoot,
    });

  let localNodesTotal = 0;
  let resLogCount = 0;
  let verifierStats: Pass4VerifierStats;
  let verifiedCards: WikiCorpusDoc[];
  let backfillStats: { cards_updated: number; facts_backfilled: number };

  try {
    const pass1Results = await runPass1Extraction({
      windows,
      client,
      lineIndexes,
      maxWorkers: options.pass1Workers ?? 4,
      model: options.pass1Model ?? client.pass1DefaultModel,
    });

    const { nodesByPk, linksByPk } = await runPass2PartitionCompilation({
      plan,
      windows,
      pass1Results,
      parsedFactCache,
      lineIndexes,
      docsById,
      client,
      maxWorkers: options.pass234Workers ?? 2,
      model: options.pass234Model ?? client.defaultModel,
    });

    for (const v of nodesByPk.values()) {
      localNodesTotal += v.length;
    }

    const { finalNodesByPk, disambigByPk, resolutionAuditLog } = await runPass3CrossDocResolution({
      plan,
      nodesByPk,
      client,
      model: options.pass234Model ?? client.defaultModel,
      maxWorkers: options.pass234Workers ?? 2,
    });
    resLogCount = resolutionAuditLog.length;

    const candidateCards: WikiCorpusDoc[] = [];
    const seenCardIds = new Set<string>(docsById.keys());
    const allocCardId = (doc: WikiCorpusDoc): WikiCorpusDoc => {
      const baseId = String(doc.doc_id);
      let uid = baseId;
      let suf = 2;
      while (seenCardIds.has(uid)) {
        uid = `${baseId}_${suf}`;
        suf += 1;
      }
      seenCardIds.add(uid);
      return { ...doc, doc_id: uid };
    };

    for (const pk of Array.from(finalNodesByPk.keys()).sort()) {
      for (const nd of finalNodesByPk.get(pk) ?? []) {
        candidateCards.push(allocCardId(renderWikiCardDoc(nd)));
      }
      const sg = String(plan.partitionMeta[pk]?.scope_group ?? "");
      for (const grp of disambigByPk.get(pk) ?? []) {
        candidateCards.push(allocCardId(renderDisambigCardDoc(pk, sg, grp)));
      }
    }

    const p4 = await runPass4DeterministicAndAdversarialVerifier({
      cards: candidateCards,
      plan,
      lineIndexes,
      client,
      model: options.pass234Model ?? client.defaultModel,
      maxWorkers: options.pass234Workers ?? 2,
    });
    verifiedCards = p4.verifiedCards;
    verifierStats = p4.verifierStats;

    backfillStats = backfillUncoveredSpeakerFacts({
      verifiedCards,
      plan,
      windows,
      pass1Results,
      lineIndexes,
      docsById,
    });

    attachPrimaryDocMetadata({
      docsById,
      plan,
      windows,
      pass1Results,
      resolvedLinksByPk: linksByPk,
      finalCards: verifiedCards,
      lineIndexes,
    });
  } finally {
    if (ownsClient) {
      client.close();
    }
  }

  fs.mkdirSync(outDir, { recursive: true });
  const outCorpusPath = path.join(outDir, "corpus.normalized.jsonl");
  const linesOut = [
    ...docs.map((d) => dumpJsonlLine(d)),
    ...verifiedCards.map((c) => dumpJsonlLine(c)),
  ].join("");
  atomicWriteFile(outCorpusPath, linesOut);

  const copiedSideFiles: string[] = [];
  if (inDir !== outDir) {
    for (const fname of [
      "queries.dev.normalized.jsonl",
      "queries.wixqa_79.normalized.jsonl",
      "manifest.json",
      "haystack_doc_ids.json",
      "sag2_corpus_doc_ids.json",
    ]) {
      const src = path.join(inDir, fname);
      if (fs.existsSync(src) && fs.statSync(src).isFile()) {
        fs.copyFileSync(src, path.join(outDir, fname));
        copiedSideFiles.push(fname);
      }
    }
  }

  const entityCardsCount = verifiedCards.filter(
    (c) => c.native_metadata?.wiki_card_type === "entity_evolution",
  ).length;
  const disambigCardsCount = verifiedCards.filter(
    (c) => c.native_metadata?.wiki_card_type === "homonym_disambiguation",
  ).length;

  const report: CompileWikiReport = {
    schema_version: "w14.m1.v1",
    benchmark: options.benchmark,
    isolation_mode: plan.isolationMode,
    partitions_compiled: Object.keys(plan.partitions).length,
    target_docs_compiled: plan.targetDocIds.size,
    total_input_docs: docs.length,
    sliding_windows: windows.length,
    local_nodes_total: localNodesTotal,
    verified_wiki_cards: verifiedCards.length,
    entity_cards: entityCardsCount,
    disambig_cards: disambigCardsCount,
    episodic_section_cards: 0,
    pass3_resolutions_logged: resLogCount,
    pass4_verifier: verifierStats,
    w17_backfill_stats: backfillStats,
    llm_usage_by_stage: client.summaryDict(),
    elapsed_s: Number(((performance.now() - startedMs) / 1000).toFixed(2)),
    copied_side_files: copiedSideFiles,
    output_dir: outDir,
  };

  atomicWriteFile(
    path.join(outDir, "w14_m1_build_report.json"),
    `${JSON.stringify(report, null, 2)}\n`,
  );
  return report;
}

export class WikiCompiler {
  readonly varDir?: string;
  readonly llmClient?: WikiCachedLlmClient;

  constructor(options: { varDir?: string; llmClient?: WikiCachedLlmClient } = {}) {
    this.varDir = options.varDir;
    this.llmClient = options.llmClient;
  }

  async compile(
    options: Omit<CompileWikiOptions, "benchmark"> & { collectionName: string },
  ): Promise<CompileWikiReport> {
    const { collectionName, ...rest } = options;
    return compileWikiBenchmark({
      benchmark: collectionName,
      varDir: rest.varDir ?? this.varDir,
      llmClient: rest.llmClient ?? this.llmClient,
      ...rest,
    });
  }
}
