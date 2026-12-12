#!/usr/bin/env node
/**
 * Cross-Platform EmbeddingGemma-2 + `@zvec/zvec` Profiling Harness (`scripts/profile-embeddinggemma2-zvec.ts`)
 *
 * Benchmarks Linux (CUDA / CPU) and macOS (Apple Silicon Metal / CPU) end-to-end across:
 * 1. Single-query embedding latency (warmup + P50/P95/P99/mean/QPS)
 * 2. Batch document throughput across (batchSize x concurrency) matrix
 * 3. `@zvec/zvec` index build time, disk size, unfiltered/filtered ANN latency, and Recall@10
 *    across MRL dimensions (768d, 512d, 256d) x index types (flat, hnsw, hnsw_rabitq).
 */

import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import type { EmbeddingProvider } from "../src/contracts/retrieval.ts";
import {
  buildOrUpdateDenseZvecIndex,
  DENSE_ZVEC_DIRNAME,
  queryDenseZvecCollection,
} from "../src/retrieval/dense-zvec-channel.ts";
import {
  createEmbeddingGemma2Profile,
  OpenAICompatibleEmbeddingProvider,
} from "../src/retrieval/embedding-provider.ts";
import { openZvecReadOnly } from "../src/retrieval/snapshot-handle.ts";

interface CliArgs {
  url?: string;
  modelPath?: string;
  llamaServerBin?: string;
  parallel: number;
  queries: number;
  docs: number;
  zvecScale: number;
  outMd?: string;
  outJson?: string;
  modelName: string;
}

function parseArgs(argv: readonly string[]): CliArgs {
  const args = [...argv];
  const take = (flag: string): string | undefined => {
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
  };
  return {
    url: take("--url"),
    modelPath: take("--model-path") ?? process.env.AR_EMBEDDING_MODEL_PATH?.trim(),
    llamaServerBin: take("--llama-server"),
    parallel: Number.parseInt(take("--parallel") ?? "4", 10),
    queries: Number.parseInt(take("--queries") ?? "40", 10),
    docs: Number.parseInt(take("--docs") ?? "256", 10),
    zvecScale: Number.parseInt(take("--zvec-scale") ?? "4000", 10),
    outMd: take("--out-md"),
    outJson: take("--out-json"),
    modelName: take("--model-name") ?? "embeddinggemma-2",
  };
}

function resolveLlamaServerBinary(explicit?: string): string {
  if (explicit) return explicit;
  const home = os.homedir();
  const candidates = [
    path.join(home, ".local", "bin", "llama-server"),
    "/opt/homebrew/bin/llama-server",
    "/usr/local/bin/llama-server",
    "/home/linuxbrew/.linuxbrew/bin/llama-server",
  ];
  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  return "llama-server";
}

function detectAccelerator(llamaBin: string): { gpu: string; llamaVersion: string } {
  let gpu = "CPU-only / Unknown";
  const plat = os.platform();
  if (plat === "linux") {
    try {
      const out = execFileSync(
        "nvidia-smi",
        ["--query-gpu=name,memory.total", "--format=csv,noheader"],
        { encoding: "utf-8", timeout: 3000 },
      ).trim();
      if (out) gpu = `NVIDIA CUDA (${out.replace(/\r?\n/g, "; ")})`;
    } catch {
      // no nvidia-smi
    }
  } else if (plat === "darwin") {
    try {
      const out = execFileSync("system_profiler", ["SPDisplaysDataType"], {
        encoding: "utf-8",
        timeout: 4000,
      });
      const chip = /Chipset Model:\s*(.+)/i.exec(out)?.[1]?.trim();
      const cores = /Total Number of Cores:\s*(.+)/i.exec(out)?.[1]?.trim();
      gpu = chip ? `Apple Metal (${chip}${cores ? `, ${cores} GPU cores` : ""})` : "Apple Metal";
    } catch {
      gpu = "Apple Metal (unknown)";
    }
  }

  let llamaVersion = "unknown";
  try {
    const out = execFileSync(llamaBin, ["--version"], { encoding: "utf-8", timeout: 3000 }).trim();
    llamaVersion = out.split(/\r?\n/)[0]?.trim() || "unknown";
  } catch {
    llamaVersion = "unavailable";
  }
  return { gpu, llamaVersion };
}

async function allocateLoopbackPort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => reject(new Error("Failed to allocate port")));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

function checkLoopbackHealth(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.request(
      { hostname: "127.0.0.1", port, path: "/health", method: "GET", timeout: 1500 },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      },
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
    req.end();
  });
}

async function startEphemeralLlamaServer(params: {
  llamaBin: string;
  modelPath: string;
  modelName: string;
  parallel: number;
}): Promise<{ baseUrl: string; stop: () => Promise<void> }> {
  if (!fs.existsSync(params.modelPath)) {
    throw new Error(`GGUF model file not found: ${params.modelPath}`);
  }
  const port = await allocateLoopbackPort();
  const logLines: string[] = [];
  const child: ChildProcess = spawn(
    params.llamaBin,
    [
      "-m",
      params.modelPath,
      "--embeddings",
      "--host",
      "127.0.0.1",
      "--port",
      String(port),
      "-ngl",
      "99",
      "-np",
      String(params.parallel),
      "-c",
      String(Math.max(4096, params.parallel * 1024)),
      "-b",
      "2048",
      "-ub",
      "2048",
      "--alias",
      params.modelName,
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  const pushLog = (chunk: Buffer) => {
    for (const line of chunk.toString("utf-8").split(/\r?\n/)) {
      if (line.trim()) {
        logLines.push(line);
        if (logLines.length > 40) logLines.shift();
      }
    }
  };
  child.stdout?.on("data", pushLog);
  child.stderr?.on("data", pushLog);

  const stop = async () => {
    if (child.exitCode === null) {
      child.kill("SIGTERM");
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          if (child.exitCode === null) child.kill("SIGKILL");
          resolve();
        }, 4000);
        child.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
  };

  for (let attempt = 0; attempt < 90; attempt += 1) {
    if (child.exitCode !== null) {
      throw new Error(
        `llama-server exited early (code=${child.exitCode}):\n${logLines.slice(-12).join("\n")}`,
      );
    }
    if (await checkLoopbackHealth(port)) {
      return { baseUrl: `http://127.0.0.1:${port}`, stop };
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  await stop();
  throw new Error(`Timed out waiting for llama-server /health:\n${logLines.slice(-12).join("\n")}`);
}

function quantile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * q)));
  return Number(sorted[idx]!.toFixed(2));
}

function summarizeLatencies(samples: readonly number[]) {
  const sorted = [...samples].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, x) => acc + x, 0);
  const mean = sorted.length > 0 ? sum / sorted.length : 0;
  return {
    count: sorted.length,
    totalMs: Number(sum.toFixed(1)),
    minMs: Number((sorted[0] ?? 0).toFixed(2)),
    p50Ms: quantile(sorted, 0.5),
    p95Ms: quantile(sorted, 0.95),
    p99Ms: quantile(sorted, 0.99),
    meanMs: Number(mean.toFixed(2)),
    qps: sum > 0 ? Number(((sorted.length * 1000) / sum).toFixed(2)) : 0,
  };
}

function buildSyntheticCorpora(queryCount: number, docCount: number): {
  queries: string[];
  docs: string[];
} {
  const seeds = [
    "quorum loss standby cluster promotion latency SLA",
    "C++17 L3-TAAT inverted index seek_ge pruning optimization",
    "Matryoshka representation learning 256d truncation cosine similarity",
    "PostgreSQL connection pool exhaustion timeout circuit breaker",
    "跨模态本地检索引擎增量哈希缓存与字节级 ReadReceipt 校验",
    "Kubernetes pod OOMKilled cgroup memory limit diagnostic procedure",
    "EmbeddingGemma-2 quantization Q8_0 llama-server Metal CUDA throughput",
    "distributed consensus Raft leader lease clock skew safety",
  ];
  const queries = Array.from({ length: queryCount }, (_, i) => {
    const base = seeds[i % seeds.length]!;
    return i % 3 === 0 ? `${base} variant-${i}` : `${base} scenario ${i} with extra context tokens`;
  });

  const docs = Array.from({ length: docCount }, (_, i) => {
    const topic = seeds[i % seeds.length]!;
    const repeat = 1 + (i % 6);
    const body = Array.from(
      { length: repeat },
      (_, r) => `Paragraph ${r + 1} for chunk #${i}: ${topic}. Metric value ${(i * 17 + r * 31) % 997}ms.`,
    ).join(" ");
    return `[Doc ${i} | Section ${(i % 12) + 1}]\n${body}`;
  });
  return { queries, docs };
}

function truncateAndRenorm(vec: Float32Array, dim: number): Float32Array {
  const out = new Float32Array(dim);
  let sumSq = 0;
  for (let i = 0; i < dim; i += 1) {
    const v = vec[i] ?? 0;
    out[i] = v;
    sumSq += v * v;
  }
  const inv = sumSq > 0 ? 1 / Math.sqrt(sumSq) : 1;
  for (let i = 0; i < dim; i += 1) {
    out[i] = out[i]! * inv;
  }
  return out;
}

function scaleVectorsToTarget(baseVecs: readonly Float32Array[], targetCount: number, fullDim: number): Float32Array[] {
  const out: Float32Array[] = [];
  for (let i = 0; i < targetCount; i += 1) {
    const src = baseVecs[i % baseVecs.length]!;
    if (i < baseVecs.length) {
      out.push(src);
      continue;
    }
    const copy = new Float32Array(fullDim);
    copy.set(src);
    // Deterministic small rotation across 4 lanes to keep realistic distinct neighbors
    const slotA = (i * 13) % fullDim;
    const slotB = (i * 29 + 7) % fullDim;
    const delta = 0.08 + ((i % 19) * 0.01);
    copy[slotA] = copy[slotA]! + delta;
    copy[slotB] = copy[slotB]! - delta * 0.5;
    let sumSq = 0;
    for (let k = 0; k < fullDim; k += 1) sumSq += copy[k]! * copy[k]!;
    const inv = sumSq > 0 ? 1 / Math.sqrt(sumSq) : 1;
    for (let k = 0; k < fullDim; k += 1) copy[k] = copy[k]! * inv;
    out.push(copy);
  }
  return out;
}

function dirSizeBytes(dirPath: string): number {
  if (!fs.existsSync(dirPath)) return 0;
  let total = 0;
  for (const ent of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, ent.name);
    if (ent.isDirectory()) total += dirSizeBytes(full);
    else if (ent.isFile()) total += fs.statSync(full).size;
  }
  return total;
}

async function runProfile() {
  const cli = parseArgs(process.argv.slice(2));
  const llamaBin = resolveLlamaServerBinary(cli.llamaServerBin);
  const hw = detectAccelerator(llamaBin);

  let serverHandle: { baseUrl: string; stop: () => Promise<void> } | null = null;
  let baseUrl = cli.url;
  if (!baseUrl) {
    if (!cli.modelPath) {
      throw new Error("Provide either --url <http://...> or --model-path <path/to/model.gguf>");
    }
    serverHandle = await startEphemeralLlamaServer({
      llamaBin,
      modelPath: cli.modelPath,
      modelName: cli.modelName,
      parallel: cli.parallel,
    });
    baseUrl = serverHandle.baseUrl;
  }

  const onSig = () => {
    if (serverHandle) {
      void serverHandle.stop().finally(() => process.exit(130));
    } else {
      process.exit(130);
    }
  };
  process.once("SIGINT", onSig);
  process.once("SIGTERM", onSig);

  const zvecWorkDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-zvec-prof-"));
  try {
    const { queries, docs } = buildSyntheticCorpora(cli.queries, cli.docs);
    const baseProfile = createEmbeddingGemma2Profile({
      model: cli.modelName,
      revision: "q8_0",
      dimension: 768,
      queryPrefix: "task: search result | query: ",
      documentPrefix: "title: none | text: ",
    });

    // Stage 1: Single-Query Latency
    const queryProvider = new OpenAICompatibleEmbeddingProvider({
      baseUrl,
      profile: baseProfile,
      batchSize: 1,
      concurrency: 1,
    });
    for (let w = 0; w < 3; w += 1) {
      await queryProvider.encode([queries[w % queries.length]!], { kind: "query" });
    }
    const queryVectorsFull: Float32Array[] = [];
    const singleLatencies: number[] = [];
    for (const q of queries) {
      const t0 = performance.now();
      const [vec] = await queryProvider.encode([q], { kind: "query" });
      singleLatencies.push(performance.now() - t0);
      queryVectorsFull.push(vec!);
    }
    const stage1 = summarizeLatencies(singleLatencies);

    // Stage 2: Batch Document Throughput Matrix
    const batchMatrix = [
      { batchSize: 1, concurrency: 1 },
      { batchSize: 8, concurrency: 1 },
      { batchSize: 16, concurrency: 1 },
      { batchSize: 16, concurrency: 4 },
      { batchSize: 32, concurrency: 4 },
    ];
    let baselineDocsPerSec = 0;
    let cachedDocVectorsFull: Float32Array[] = [];
    const stage2Rows: Array<{
      batchSize: number;
      concurrency: number;
      docs: number;
      totalMs: number;
      docsPerSec: number;
      msPerDoc: number;
      speedup: number;
    }> = [];

    for (const cfg of batchMatrix) {
      const p = new OpenAICompatibleEmbeddingProvider({
        baseUrl,
        profile: baseProfile,
        batchSize: cfg.batchSize,
        concurrency: cfg.concurrency,
      });
      // Quick warmup batch
      await p.encode(docs.slice(0, Math.min(cfg.batchSize, docs.length)), { kind: "document" });
      const t0 = performance.now();
      const encoded = await p.encode(docs, { kind: "document" });
      const totalMs = performance.now() - t0;
      if (cachedDocVectorsFull.length === 0) cachedDocVectorsFull = encoded;
      const docsPerSec = (docs.length * 1000) / totalMs;
      const msPerDoc = totalMs / docs.length;
      if (cfg.batchSize === 1 && cfg.concurrency === 1) {
        baselineDocsPerSec = docsPerSec;
      }
      stage2Rows.push({
        batchSize: cfg.batchSize,
        concurrency: cfg.concurrency,
        docs: docs.length,
        totalMs: Number(totalMs.toFixed(1)),
        docsPerSec: Number(docsPerSec.toFixed(2)),
        msPerDoc: Number(msPerDoc.toFixed(2)),
        speedup: Number((docsPerSec / (baselineDocsPerSec || docsPerSec)).toFixed(2)),
      });
    }

    // Stage 3: @zvec/zvec MRL (768d/512d/256d) x Index Type (flat/hnsw/hnsw_rabitq)
    const scaledDocsFull = scaleVectorsToTarget(cachedDocVectorsFull, cli.zvecScale, 768);
    const scaledQueriesFull = Array.from({ length: 100 }, (_, i) =>
      queryVectorsFull[i % queryVectorsFull.length]!,
    );
    const selectivityCutoff = Math.max(10, Math.floor(cli.zvecScale * 0.1));
    const scalarFilter = `chunk_ord < ${selectivityCutoff}`;
    const chunksInput = scaledDocsFull.map((_, idx) => ({
      chunkOrd: idx,
      chunkId: `c_${idx}`,
      docId: `d_${Math.floor(idx / 4)}`,
      text: `chunk ${idx}`,
    }));

    let flat768Top10: Array<Set<number>> | null = null;
    const stage3Rows: Array<{
      dim: number;
      indexType: "flat" | "hnsw" | "hnsw_rabitq";
      status: string;
      buildMs?: number;
      sizeMiB?: number;
      unfilteredP50Ms?: number;
      unfilteredP95Ms?: number;
      filteredP50Ms?: number;
      filteredP95Ms?: number;
      recallAt10?: number;
    }> = [];

    for (const dim of [768, 512, 256] as const) {
      const dimDocVecs = scaledDocsFull.map((v) => (dim === 768 ? v : truncateAndRenorm(v, dim)));
      const dimQueryVecs = scaledQueriesFull.map((v) =>
        dim === 768 ? v : truncateAndRenorm(v, dim),
      );
      for (const indexType of ["flat", "hnsw", "hnsw_rabitq"] as const) {
        const snapDir = path.join(zvecWorkDir, `snap_${dim}_${indexType}`);
        const memProvider: EmbeddingProvider = {
          profile: createEmbeddingGemma2Profile({
            model: `${cli.modelName}-${dim}d`,
            revision: "q8_0",
            dimension: dim,
            matryoshkaDim: dim === 768 ? undefined : dim,
            indexType,
            metric: "cosine",
          }),
          async encode(texts) {
            return texts.map((_, i) => dimDocVecs[i]!);
          },
        };

        try {
          const tBuild0 = performance.now();
          await buildOrUpdateDenseZvecIndex({
            snapshotDir: snapDir,
            chunks: chunksInput,
            provider: memProvider,
            rebuild: true,
          });
          const buildMs = performance.now() - tBuild0;
          const sizeMiB = dirSizeBytes(path.join(snapDir, DENSE_ZVEC_DIRNAME)) / (1024 * 1024);

          const col = openZvecReadOnly(path.join(snapDir, DENSE_ZVEC_DIRNAME));
          const unfLat: number[] = [];
          const filtLat: number[] = [];
          const top10Sets: Array<Set<number>> = [];

          try {
            // Warmup 5 queries
            for (let w = 0; w < 5; w += 1) {
              await queryDenseZvecCollection(col, dimQueryVecs[w % dimQueryVecs.length]!, {
                topK: 10,
                metric: "cosine",
              });
            }
            for (const qVec of dimQueryVecs) {
              const t0 = performance.now();
              const hits = await queryDenseZvecCollection(col, qVec, {
                topK: 10,
                metric: "cosine",
              });
              unfLat.push(performance.now() - t0);
              top10Sets.push(new Set(hits.map((h) => h.pk)));

              const tf0 = performance.now();
              await queryDenseZvecCollection(col, qVec, {
                topK: 10,
                allowedZvecFilter: scalarFilter,
                metric: "cosine",
              });
              filtLat.push(performance.now() - tf0);
            }
          } finally {
            col.closeSync();
          }

          if (dim === 768 && indexType === "flat") {
            flat768Top10 = top10Sets;
          }
          let recallAt10 = 1.0;
          if (flat768Top10) {
            let sumRec = 0;
            for (let i = 0; i < top10Sets.length; i += 1) {
              const gt = flat768Top10[i]!;
              let inter = 0;
              for (const pk of top10Sets[i]!) {
                if (gt.has(pk)) inter += 1;
              }
              sumRec += gt.size > 0 ? inter / gt.size : 1;
            }
            recallAt10 = sumRec / top10Sets.length;
          }

          const unfSum = summarizeLatencies(unfLat);
          const filtSum = summarizeLatencies(filtLat);
          stage3Rows.push({
            dim,
            indexType,
            status: "OK",
            buildMs: Number(buildMs.toFixed(1)),
            sizeMiB: Number(sizeMiB.toFixed(2)),
            unfilteredP50Ms: unfSum.p50Ms,
            unfilteredP95Ms: unfSum.p95Ms,
            filteredP50Ms: filtSum.p50Ms,
            filteredP95Ms: filtSum.p95Ms,
            recallAt10: Number(recallAt10.toFixed(4)),
          });
        } catch (err) {
          stage3Rows.push({
            dim,
            indexType,
            status: `ERR: ${err instanceof Error ? err.message.slice(0, 80) : String(err)}`,
          });
        }
      }
    }

    const report = {
      generatedAt: new Date().toISOString(),
      environment: {
        platform: os.platform(),
        arch: os.arch(),
        cpuModel: os.cpus()[0]?.model ?? "unknown",
        cpuCores: os.cpus().length,
        totalMemGiB: Number((os.totalmem() / 1024 ** 3).toFixed(1)),
        gpu: hw.gpu,
        llamaVersion: hw.llamaVersion,
        endpoint: baseUrl,
        parallelSlots: cli.parallel,
        zvecScale: cli.zvecScale,
      },
      stage1SingleQuery: stage1,
      stage2BatchThroughput: stage2Rows,
      stage3ZvecMatrix: stage3Rows,
    };

    const mdLines = [
      `# EmbeddingGemma-2 + @zvec/zvec Cross-Platform Profiling Report`,
      ``,
      `- **Platform**: \`${report.environment.platform} / ${report.environment.arch}\``,
      `- **CPU / RAM**: \`${report.environment.cpuModel}\` (${report.environment.cpuCores} cores, ${report.environment.totalMemGiB} GiB)`,
      `- **Accelerator**: \`${report.environment.gpu}\``,
      `- **llama-server**: \`${report.environment.llamaVersion}\` (\`-np ${cli.parallel}\`)`,
      ``,
      `## Stage 1: Single-Query Latency (${stage1.count} queries, cold 3 warmup excluded)`,
      ``,
      `| Min (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | QPS |`,
      `| ---: | ---: | ---: | ---: | ---: | ---: |`,
      `| ${stage1.minMs} | ${stage1.p50Ms} | ${stage1.p95Ms} | ${stage1.p99Ms} | ${stage1.meanMs} | ${stage1.qps} |`,
      ``,
      `## Stage 2: Batch Document Encoding Throughput (${cli.docs} chunks)`,
      ``,
      `| batchSize | concurrency | Wall (ms) | Throughput (docs/s) | Latency (ms/doc) | Speedup vs (1,1) |`,
      `| ---: | ---: | ---: | ---: | ---: | ---: |`,
      ...stage2Rows.map(
        (r) =>
          `| ${r.batchSize} | ${r.concurrency} | ${r.totalMs} | ${r.docsPerSec} | ${r.msPerDoc} | ${r.speedup}x |`,
      ),
      ``,
      `## Stage 3: @zvec/zvec MRL x Index Matrix (${cli.zvecScale} chunks, 100 queries, filter selectivity=10%)`,
      ``,
      `| Dim | Index | Build+Opt (ms) | Size (MiB) | Unfilt P50 (ms) | Unfilt P95 (ms) | Filter P50 (ms) | Filter P95 (ms) | Recall@10 vs FLAT-768 |`,
      `| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`,
      ...stage3Rows.map((r) =>
        r.status === "OK"
          ? `| ${r.dim}d | ${r.indexType} | ${r.buildMs} | ${r.sizeMiB} | ${r.unfilteredP50Ms} | ${r.unfilteredP95Ms} | ${r.filteredP50Ms} | ${r.filteredP95Ms} | ${(r.recallAt10! * 100).toFixed(2)}% |`
          : `| ${r.dim}d | ${r.indexType} | - | - | - | - | - | - | ${r.status} |`,
      ),
      ``,
    ];
    const markdown = mdLines.join("\n");
    process.stdout.write(`${markdown}\n`);

    if (cli.outMd) {
      fs.mkdirSync(path.dirname(path.resolve(cli.outMd)), { recursive: true });
      fs.writeFileSync(path.resolve(cli.outMd), markdown, "utf-8");
    }
    if (cli.outJson) {
      fs.mkdirSync(path.dirname(path.resolve(cli.outJson)), { recursive: true });
      fs.writeFileSync(path.resolve(cli.outJson), `${JSON.stringify(report, null, 2)}\n`, "utf-8");
    }
  } finally {
    process.off("SIGINT", onSig);
    process.off("SIGTERM", onSig);
    fs.rmSync(zvecWorkDir, { recursive: true, force: true });
    if (serverHandle) {
      await serverHandle.stop();
    }
  }
}

runProfile().catch((err) => {
  process.stderr.write(`[profile-embeddinggemma2-zvec FATAL] ${err instanceof Error ? err.stack ?? err.message : String(err)}\n`);
  process.exitCode = 1;
});
