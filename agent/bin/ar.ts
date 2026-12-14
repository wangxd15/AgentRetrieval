#!/usr/bin/env node
/**
 * Thin `ar` CLI (`agent/bin/ar.ts`)
 *
 * Delivery shell exposing collection ingest, Filter-DSL atomic retrieval primitives
 * (`grep`, `search`, `read`, `inspect`), stratified Q&A (`ask` across L0..L3),
 * and the stdio MCP server (`ar mcp`).
 */

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { createL3AgentRunner, loadRepoDotEnvSafely } from "../src/adapters/l3-agent-runner.ts";
import { startMcpStdioServer } from "../src/adapters/mcp-server.ts";
import {
  runPrivateCollectionEval,
  runPrivateRsiEvolve,
} from "../src/adapters/private-rsi-cli.ts";
import { createWebUiServer } from "../src/adapters/web-ui-server.ts";
import { CollectionRegistry } from "../src/ingest/collection-registry.ts";
import {
  hasDenseIndex,
  ingestCollection,
  openCollectionPrimitives,
  readDenseProfileSidecar,
  resolveEmbeddingProviderFromEnv,
} from "../src/ingest/incremental-folder-ingestor.ts";
import type { EmbeddingProvider } from "../src/contracts/retrieval.ts";
import { parseFilterDsl, resolveScopedDocIds, mergeScopeFilters } from "../src/primitives/filter-dsl.ts";
import {
  executeStratifiedQuery,
  type RetrievalMode,
} from "../src/primitives/stratified-retrieval.ts";
import type { ReadNodeAction } from "../src/storage/types.ts";

export interface CliIo {
  stdout(line: string): void;
  stderr(line: string): void;
}

const DEFAULT_IO: CliIo = {
  stdout: (line) => process.stdout.write(`${line}\n`),
  stderr: (line) => process.stderr.write(`${line}\n`),
};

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

function usageText(): string {
  return [
    "AgentRetrieval (`ar`) CLI — Standalone Folder Ingest, Atomic Primitives & Stratified Search",
    "",
    "Usage:",
    "  ar add <name> <path...> [--ext .md,.ts] [--data-dir <dir>] [--json]",
    "  ar list [--data-dir <dir>] [--json]",
    "  ar status <name> [--data-dir <dir>] [--json]",
    "  ar remove <name> [--delete-data] [--data-dir <dir>] [--json]",
    "  ar ingest <name> [--force] [--compile-wiki] [--wiki-model <id>] [--wiki-pass1-model <id>] [--build-sparse] [--sparse-model-dir <dir>] [--build-dense] [--rebuild-dense] [--embedding-url <url>] [--embedding-model <id>] [--embedding-dim <n>] [--embedding-mrl-dim <n>] [--embedding-engine <llama|vllm|openai_compat>] [--embedding-concurrency <n>] [--data-dir <dir>] [--json]",
    "  ar grep <pattern> --col <name> [--dir <d>] [--ext <e>] [--regex] [--max <n>] [--data-dir <dir>] [--json]",
    "  ar search <query> --col <name> [--mode exact|fast|assist] [--embedding-url <url>] [--embedding-model <id>] [--embedding-dim <n>] [--top <k>] [--auto-read <n>] [--model <id>] [--data-dir <dir>] [--json]",
    "  ar read <doc_id> --col <name> [--action READ_SECTION_SUBTREE|READ_CHUNK|INSPECT_DOC_CARD] [--section <id>] [--chunk <id>] [--max-bytes <n>] [--data-dir <dir>] [--json]",
    "  ar inspect <doc_id> --col <name> [--data-dir <dir>] [--json]",
    "  ar ask <question> --col <name> [--mode exact|fast|assist|agent] [--embedding-url <url>] [--embedding-model <id>] [--embedding-dim <n>] [--model <id>] [--top <k>] [--data-dir <dir>] [--json]",
    "  ar mcp [--data-dir <dir>] [--default-col <name>]",
    "  ar ui [--port <n>] [--host <addr>] [--allow-remote] [--embedding-url <url>] [--embedding-model <id>] [--embedding-dim <n>] [--data-dir <dir>]",
    "  ar eval --col <name> --dataset <file.jsonl> [--mode fast|assist|agent] [--model <id>] [--top <k>] [--auto-read <n>] [--embedding-url <url>] [--out <dir>] [--data-dir <dir>] [--json]",
    "  ar evolve --traces <dir1[,dir2]> [--out <dir>] [--json]",
  ].join("\n");
}

function takeEmbeddingProviderFlags(args: string[]): EmbeddingProvider | undefined {
  const baseUrl = takeFlagValue(args, "--embedding-url");
  const model = takeFlagValue(args, "--embedding-model");
  const dimRaw = takeFlagValue(args, "--embedding-dim");
  const mrlRaw = takeFlagValue(args, "--embedding-mrl-dim");
  const concRaw = takeFlagValue(args, "--embedding-concurrency");
  const engine = takeFlagValue(args, "--embedding-engine") as
    | "llama"
    | "vllm"
    | "openai_compat"
    | undefined;
  const dimension = dimRaw ? Number.parseInt(dimRaw, 10) : undefined;
  const matryoshkaDim = mrlRaw ? Number.parseInt(mrlRaw, 10) : undefined;
  const concurrency = concRaw ? Number.parseInt(concRaw, 10) : undefined;
  return resolveEmbeddingProviderFromEnv({
    baseUrl,
    model,
    dimension,
    matryoshkaDim,
    concurrency,
    engine,
  });
}

function emitResult(io: CliIo, jsonMode: boolean, payload: unknown, humanText: string): number {
  io.stdout(jsonMode ? JSON.stringify(payload, null, 2) : humanText);
  return 0;
}

export async function runArCli(rawArgv: ReadonlyArray<string>, io: CliIo = DEFAULT_IO): Promise<number> {
  const args = [...rawArgv];
  const cmd = args.shift();
  if (!cmd || cmd === "-h" || cmd === "--help" || cmd === "help") {
    io.stdout(usageText());
    return 0;
  }

  const jsonMode = takeBooleanFlag(args, "--json");
  const dataDir = takeFlagValue(args, "--data-dir");
  const registry = new CollectionRegistry(dataDir);

  if (cmd === "add") {
    const extRaw = takeFlagValue(args, "--ext");
    const name = args.shift();
    const roots = args.filter((a) => !a.startsWith("--"));
    if (!name || roots.length === 0) {
      io.stderr("Usage: ar add <name> <path...> [--ext .md,.ts] [--data-dir <dir>] [--json]");
      return 2;
    }
    const extensions = extRaw
      ? extRaw
          .split(",")
          .map((e) => e.trim())
          .filter(Boolean)
      : undefined;
    const col = registry.addCollection({ name, roots, extensions });
    return emitResult(
      io,
      jsonMode,
      col,
      `Added collection '${col.name}' with roots=${col.roots.join(", ")}`,
    );
  }

  if (cmd === "list") {
    const collections = registry.listCollections();
    const lines =
      collections.length === 0
        ? "(no collections registered)"
        : collections
            .map(
              (c) =>
                `${c.name}\tdocs=${c.lastDocCount ?? 0}\tchunks=${c.lastChunkCount ?? 0}\troots=${c.roots.join(",")}`,
            )
            .join("\n");
    return emitResult(io, jsonMode, { collections }, lines);
  }

  if (cmd === "status") {
    const name = args.shift();
    if (!name) {
      io.stderr("Usage: ar status <name>");
      return 2;
    }
    const col = registry.getCollection(name);
    if (!col) {
      io.stderr(`Unknown collection '${name}'.`);
      return 1;
    }
    const state = registry.loadIngestState(col.name);
    const snapExists = Boolean(col.snapshotDir && fs.existsSync(path.join(col.snapshotDir, "manifest.json")));
    const denseReady = Boolean(col.snapshotDir && hasDenseIndex(col.snapshotDir));
    const denseProfile =
      (col.snapshotDir ? readDenseProfileSidecar(col.snapshotDir) : null) ?? col.denseProfile ?? null;
    const payload = {
      collection: col,
      trackedFiles: Object.keys(state.files).length,
      snapshotExists: snapExists,
      denseReady,
      denseProfile,
    };
    const denseSummary = denseReady && denseProfile
      ? ` dense=${denseProfile.model}(${denseProfile.dimension}d/${denseProfile.metric ?? "cosine"})`
      : " dense=off";
    return emitResult(
      io,
      jsonMode,
      payload,
      `${col.name}: docs=${col.lastDocCount ?? 0} tracked=${payload.trackedFiles} snapshotReady=${payload.snapshotExists}${denseSummary}`,
    );
  }

  if (cmd === "remove") {
    const deleteData = takeBooleanFlag(args, "--delete-data");
    const name = args.shift();
    if (!name) {
      io.stderr("Usage: ar remove <name> [--delete-data]");
      return 2;
    }
    const removed = registry.removeCollection(name, { deleteData });
    return emitResult(
      io,
      jsonMode,
      { name, removed, deletedData: deleteData },
      removed ? `Removed collection '${name}'.` : `Collection '${name}' not found.`,
    );
  }

  if (cmd === "ingest") {
    loadRepoDotEnvSafely();
    const force = takeBooleanFlag(args, "--force");
    const compileWiki = takeBooleanFlag(args, "--compile-wiki");
    const wikiModel = takeFlagValue(args, "--wiki-model");
    const wikiPass1Model = takeFlagValue(args, "--wiki-pass1-model");
    const buildSparse = takeBooleanFlag(args, "--build-sparse");
    const sparseModelDir = takeFlagValue(args, "--sparse-model-dir");
    const buildDenseFlag = takeBooleanFlag(args, "--build-dense");
    const rebuildDenseFlag = takeBooleanFlag(args, "--rebuild-dense");
    const embeddingProvider = takeEmbeddingProviderFlags(args);
    const name = args.shift();
    if (!name) {
      io.stderr(
        "Usage: ar ingest <name> [--force] [--compile-wiki] [--wiki-model <id>] [--wiki-pass1-model <id>] [--build-sparse] [--sparse-model-dir <dir>] [--build-dense] [--rebuild-dense]",
      );
      return 2;
    }
    if ((buildDenseFlag || rebuildDenseFlag) && !embeddingProvider) {
      io.stderr(
        "Dense indexing requires --embedding-url <url> or AR_EMBEDDING_URL (e.g. http://127.0.0.1:8090).",
      );
      return 2;
    }
    const wikiOpts =
      wikiModel || wikiPass1Model
        ? {
            ...(wikiModel ? { pass234Model: wikiModel } : {}),
            ...(wikiPass1Model ? { pass1Model: wikiPass1Model } : {}),
          }
        : undefined;
    const res = await ingestCollection(registry, name, {
      force,
      compileWiki,
      ...(wikiOpts ? { wiki: wikiOpts } : {}),
      buildSparse,
      ...(sparseModelDir ? { sparseModelDir } : {}),
      ...((buildDenseFlag || rebuildDenseFlag) && embeddingProvider
        ? { dense: { provider: embeddingProvider, rebuild: rebuildDenseFlag } }
        : {}),
    });
    const wikiInfo = res.wikiReport
      ? ` wikiCards=${res.wikiReport.verified_wiki_cards}`
      : "";
    const sparseInfo = res.indexBuildReport?.sparseBuilt
      ? ` sparse=built(${res.indexBuildReport.sparseTelemetry?.total_nnz ?? 0})`
      : "";
    const denseInfo =
      res.denseIndexedCount !== undefined
        ? ` denseIndexed=${res.denseIndexedCount}`
        : "";
    return emitResult(
      io,
      jsonMode,
      res,
      `[ingest ${res.collection}] skipped=${res.skipped} added=${res.added} updated=${res.updated} unchanged=${res.unchanged} removed=${res.removed} docs=${res.docCount} chunks=${res.chunkCount}${wikiInfo}${sparseInfo}${denseInfo} (${res.durationMs}ms)`,
    );
  }

  if (cmd === "mcp") {
    const defaultCol = takeFlagValue(args, "--default-col");
    await startMcpStdioServer({ dataDir, defaultCollection: defaultCol });
    return 0;
  }

  if (cmd === "ui") {
    loadRepoDotEnvSafely();
    const host = takeFlagValue(args, "--host");
    const portRaw = takeFlagValue(args, "--port");
    const allowRemote = takeBooleanFlag(args, "--allow-remote");
    const embeddingProvider = takeEmbeddingProviderFlags(args);
    const serverHandle = await createWebUiServer({
      dataDir,
      ...(host ? { host } : {}),
      ...(portRaw ? { port: Number.parseInt(portRaw, 10) } : {}),
      allowRemote,
      ...(embeddingProvider ? { embeddingProvider } : {}),
    });
    io.stdout(
      jsonMode
        ? JSON.stringify({ url: serverHandle.url, host: serverHandle.host, port: serverHandle.port })
        : `AgentRetrieval V3 Workbench listening at ${serverHandle.url} (Ctrl+C to stop)`,
    );
    await new Promise<void>((resolve) => {
      const stop = () => {
        process.off("SIGINT", stop);
        process.off("SIGTERM", stop);
        void serverHandle.close().finally(resolve);
      };
      process.on("SIGINT", stop);
      process.on("SIGTERM", stop);
    });
    return 0;
  }

  if (cmd === "evolve") {
    const traceDirs: string[] = [];
    while (true) {
      const raw = takeFlagValue(args, "--traces");
      if (!raw) break;
      for (const part of raw.split(",")) {
        const clean = part.trim();
        if (clean) traceDirs.push(clean);
      }
    }
    for (const pos of args) {
      if (!pos.startsWith("--") && pos.trim()) {
        traceDirs.push(pos.trim());
      }
    }
    const outDir = takeFlagValue(args, "--out");
    if (traceDirs.length === 0) {
      io.stderr("Usage: ar evolve --traces <dir1[,dir2]> [--out <dir>] [--json]");
      return 2;
    }
    const res = runPrivateRsiEvolve({
      traceDirs,
      ...(outDir ? { outDir } : {}),
    });
    const humanLines = [
      res.markdown.trim(),
      ...(res.recommendations.length > 0
        ? [
            "",
            "Actionable Recommendations:",
            ...res.recommendations.map(
              (r, i) => `  ${i + 1}. [${r.clusterKey} x${r.count}] ${r.suggestion}`,
            ),
          ]
        : []),
    ].join("\n");
    return emitResult(io, jsonMode, res, humanLines);
  }

  const colName = takeFlagValue(args, "--col") ?? takeFlagValue(args, "--collection");
  if (!colName) {
    io.stderr(`Command '${cmd}' requires --col <collection_name>.`);
    return 2;
  }

  if (cmd === "eval") {
    const datasetPath = takeFlagValue(args, "--dataset");
    if (!datasetPath) {
      io.stderr(
        "Usage: ar eval --col <name> --dataset <file.jsonl> [--mode fast|assist|agent] [--out <dir>] [--json]",
      );
      return 2;
    }
    const mode = (takeFlagValue(args, "--mode") ?? "fast") as RetrievalMode;
    const modelId = takeFlagValue(args, "--model");
    const topRaw = takeFlagValue(args, "--top");
    const autoReadRaw = takeFlagValue(args, "--auto-read");
    const outDir = takeFlagValue(args, "--out");
    const embeddingProvider = takeEmbeddingProviderFlags(args);

    const summary = await runPrivateCollectionEval({
      collectionName: colName,
      datasetPath,
      dataDir,
      mode,
      ...(modelId ? { modelId } : {}),
      ...(topRaw ? { topK: Number.parseInt(topRaw, 10) } : {}),
      ...(autoReadRaw ? { autoReadTopK: Number.parseInt(autoReadRaw, 10) } : {}),
      ...(outDir ? { outDir } : {}),
      ...(embeddingProvider ? { embeddingProvider } : {}),
    });
    return emitResult(
      io,
      jsonMode,
      summary,
      `[eval ${summary.collection} mode=${summary.mode}] pass=${summary.passCount}/${summary.totalQueries} (${(summary.passRate * 100).toFixed(1)}%) recall=${summary.meanDocRecallAtK ?? "n/a"} f1=${summary.meanTokenF1 ?? "n/a"} receipts=${summary.receiptsVerifiedCount}`,
    );
  }

  if (cmd === "grep") {
    const dir = takeFlagValue(args, "--dir");
    const ext = takeFlagValue(args, "--ext");
    const isRegex = takeBooleanFlag(args, "--regex");
    const caseSensitive = takeBooleanFlag(args, "--case");
    const maxRaw = takeFlagValue(args, "--max");
    const maxResults = maxRaw ? Number.parseInt(maxRaw, 10) : 25;
    const rawPattern = args.join(" ").trim();
    if (!rawPattern) {
      io.stderr("Usage: ar grep <pattern> --col <name> [--dir <d>] [--ext <e>] [--regex]");
      return 2;
    }
    const opened = await openCollectionPrimitives(registry, colName);
    try {
      const parsed = parseFilterDsl(rawPattern);
      const scope = mergeScopeFilters(parsed.scope, {
        ...(dir ? { dirs: [dir] } : {}),
        ...(ext ? { extensions: ext.split(",").map((e) => e.trim()) } : {}),
      });
      const matches = await opened.primitives.exactGrep({
        pattern: parsed.cleanQuery || rawPattern,
        isRegex,
        caseSensitive,
        maxResults,
        scope,
      });
      const text =
        matches.length === 0
          ? "(0 exact matches)"
          : matches.map((m) => `${m.path}:${m.line} [${m.byteStart}..${m.byteEnd}]: ${m.preview}`).join("\n");
      return emitResult(
        io,
        jsonMode,
        { backend: opened.primitives.exactBackend.name, matches },
        text,
      );
    } finally {
      await opened.close();
    }
  }

  if (cmd === "inspect") {
    const docId = args.shift();
    if (!docId) {
      io.stderr("Usage: ar inspect <doc_id> --col <name>");
      return 2;
    }
    const opened = await openCollectionPrimitives(registry, colName);
    try {
      const res = await opened.primitives.inspectDoc(docId);
      const human = [
        `[${res.doc_id}] "${res.doc_title ?? res.doc_id}"`,
        `Outlines (${res.section_outline.length}):`,
        ...res.section_outline.map((l) => `  ${l}`),
      ].join("\n");
      return emitResult(io, jsonMode, res, human);
    } finally {
      await opened.close();
    }
  }

  if (cmd === "read") {
    const action = (takeFlagValue(args, "--action") ?? "READ_SECTION_SUBTREE") as ReadNodeAction;
    const sectionId = takeFlagValue(args, "--section");
    const chunkId = takeFlagValue(args, "--chunk");
    const maxBytesRaw = takeFlagValue(args, "--max-bytes");
    const docId = args.shift();
    if (!docId) {
      io.stderr("Usage: ar read <doc_id> --col <name> [--action ...] [--section <id>] [--chunk <id>]");
      return 2;
    }
    const opened = await openCollectionPrimitives(registry, colName);
    try {
      const res = await opened.primitives.readNode({
        action,
        doc_id: docId,
        ...(sectionId ? { section_id: sectionId } : {}),
        ...(chunkId ? { chunk_id: chunkId } : {}),
        ...(maxBytesRaw ? { max_bytes: Number.parseInt(maxBytesRaw, 10) } : {}),
      });
      const human = res.found
        ? `[${res.doc_id} | receipt=${res.receipt?.receipt_id ?? "none"} | bytes=${res.bytes_read}]\n${res.utf8_text}`
        : `[NOT_FOUND] ${res.error_message ?? docId}`;
      return emitResult(io, jsonMode, res, human);
    } finally {
      await opened.close();
    }
  }

  if (cmd === "search" || cmd === "ask") {
    loadRepoDotEnvSafely();
    const defaultMode: RetrievalMode = cmd === "search" ? "fast" : "assist";
    const mode = (takeFlagValue(args, "--mode") ?? defaultMode) as RetrievalMode;
    const modelId = takeFlagValue(args, "--model");
    const topRaw = takeFlagValue(args, "--top");
    const autoReadRaw = takeFlagValue(args, "--auto-read");
    const embeddingProvider = takeEmbeddingProviderFlags(args);
    const query = args.join(" ").trim();
    if (!query) {
      io.stderr(`Usage: ar ${cmd} <query> --col <name> [--mode exact|fast|assist|agent]`);
      return 2;
    }
    const opened = await openCollectionPrimitives(registry, colName, {
      ...(embeddingProvider ? { embeddingProvider } : {}),
    });
    try {
      const parsed = parseFilterDsl(query);
      const scopedDocIds = resolveScopedDocIds(opened.docsMetadata, parsed.scope);
      const res = await executeStratifiedQuery(opened.primitives, {
        query,
        mode,
        docsMetadata: opened.docsMetadata,
        maxResults: topRaw ? Number.parseInt(topRaw, 10) : 10,
        autoReadTopK: autoReadRaw ? Number.parseInt(autoReadRaw, 10) : cmd === "ask" ? 3 : 0,
        synthesizeAnswer: cmd === "ask",
        ...(modelId ? { llm: { modelId } } : {}),
        ...(mode === "agent"
          ? {
              agentRunner: createL3AgentRunner({
                store: opened.store,
                backend: opened.primitives.backend,
                modelId,
                implicitDocIdScope: scopedDocIds,
              }),
            }
          : {}),
      });

      const humanParts: string[] = [
        `[${cmd} mode=${res.effectiveMode}${res.fallbackReason ? ` (fallback=${res.fallbackReason})` : ""} | ${res.timingMs}ms]`,
      ];
      if (res.exactMatches) {
        humanParts.push(
          res.exactMatches.map((m) => `${m.path}:${m.line}: ${m.preview}`).join("\n") || "(0 exact matches)",
        );
      }
      if (res.batchPreview?.topDocsSummary) {
        humanParts.push(res.batchPreview.topDocsSummary);
      }
      if (res.answer) {
        humanParts.push(`Answer:\n${res.answer}`);
      }
      return emitResult(io, jsonMode, res, humanParts.join("\n\n"));
    } finally {
      await opened.close();
    }
  }

  io.stderr(`Unknown command '${cmd}'. Run 'ar --help' for usage.`);
  return 2;
}

const isDirectRun =
  typeof process.argv[1] === "string" &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isDirectRun) {
  runArCli(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((err) => {
      process.stderr.write(`${err instanceof Error ? err.stack ?? err.message : String(err)}\n`);
      process.exitCode = 1;
    });
}
