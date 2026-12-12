import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runArCli } from "../bin/ar.ts";
import type { EmbeddingProfile, EmbeddingProvider } from "../src/contracts/retrieval.ts";
import { CollectionRegistry } from "../src/ingest/collection-registry.ts";
import {
  ingestCollection,
  openCollectionPrimitives,
} from "../src/ingest/incremental-folder-ingestor.ts";
import { executeStratifiedQuery } from "../src/primitives/stratified-retrieval.ts";
import {
  buildOrUpdateDenseZvecIndex,
  DENSE_ZVEC_DIRNAME,
  EmbeddingProfileMismatchError,
  hasDenseIndex,
  queryDenseZvecCollection,
  readDenseProfileSidecar,
  resolveEffectiveDenseIndexType,
} from "../src/retrieval/dense-zvec-channel.ts";
import {
  createEmbeddingGemma2Profile,
  EmbeddingRequestError,
  OpenAICompatibleEmbeddingProvider,
} from "../src/retrieval/embedding-provider.ts";
import { openZvecReadOnly } from "../src/retrieval/snapshot-handle.ts";
import { TsSearchEngine } from "../src/retrieval/ts-search-engine.ts";
import { buildSpatialSnapshotFromJsonl } from "../src/storage/sqlite-spatial-snapshot.ts";

function unitVec(raw: number[]): number[] {
  const norm = Math.sqrt(raw.reduce((acc, x) => acc + x * x, 0));
  return raw.map((x) => x / (norm || 1));
}

function semanticEmbedText(text: string, dim = 4): number[] {
  const lower = text.toLowerCase();
  if (
    lower.includes("quantum") ||
    lower.includes("entanglement") ||
    lower.includes("lattice") ||
    lower.includes("zero knowledge") ||
    lower.includes("cryptograph")
  ) {
    return unitVec(dim === 4 ? [0.95, 0.05, 0.0, 0.0] : [0.95, 0.05, 0, 0, 0, 0, 0, 0]);
  }
  if (lower.includes("database") || lower.includes("sql") || lower.includes("btree")) {
    return unitVec(dim === 4 ? [0.0, 0.95, 0.05, 0.0] : [0, 0.95, 0.05, 0, 0, 0, 0, 0]);
  }
  if (lower.includes("recipe") || lower.includes("pasta") || lower.includes("garlic")) {
    return unitVec(dim === 4 ? [0.0, 0.0, 0.95, 0.05] : [0, 0, 0.95, 0.05, 0, 0, 0, 0]);
  }
  return unitVec(dim === 4 ? [0.25, 0.25, 0.25, 0.85] : [0.25, 0.25, 0.25, 0.85, 0, 0, 0, 0]);
}

function createFakeEmbeddingProvider(profileOverrides: Partial<EmbeddingProfile> = {}): EmbeddingProvider {
  const profile: EmbeddingProfile = createEmbeddingGemma2Profile({
    model: "fake-dense-4d",
    revision: "v1",
    dimension: 4,
    normalized: true,
    metric: "cosine",
    ...profileOverrides,
  });
  return {
    profile,
    async encode(texts) {
      return texts.map((t) => new Float32Array(semanticEmbedText(t, profile.dimension)));
    },
  };
}

async function startMockEmbeddingsServer(
  handler: (body: Record<string, unknown>, req: http.IncomingMessage, res: http.ServerResponse) => void,
): Promise<{ url: string; close: () => Promise<void> }> {
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(Buffer.concat(chunks).toString("utf-8")) as Record<string, unknown>;
      } catch {
        // pass empty body
      }
      handler(body, req, res);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  assert.ok(addr && typeof addr === "object");
  return {
    url: `http://127.0.0.1:${addr.port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

test("[Phase3-Provider-1] loopback proxy bypass, length-bucketing, MRL truncation, and validation guards", async () => {
  const seenPayloads: Array<{ auth?: string; input?: unknown; messages?: unknown }> = [];
  let mode: "normal" | "mrl8" | "redirect" | "bad_dim" | "non_unit" | "nan_val" = "normal";

  const mock = await startMockEmbeddingsServer((body, req, res) => {
    seenPayloads.push({
      auth: req.headers.authorization,
      input: body.input,
      messages: body.messages,
    });
    if (mode === "redirect") {
      res.statusCode = 302;
      res.setHeader("location", "https://evil.example.com/steal");
      res.end();
      return;
    }
    const inputs = Array.isArray(body.input) ? body.input : [body.messages];
    // Return rows intentionally in reverse index order to verify re-ordering
    const rows = inputs
      .map((item, idx) => {
        const text = typeof item === "string" ? item : JSON.stringify(item);
        if (mode === "bad_dim") {
          return { index: idx, embedding: [1, 0] };
        }
        if (mode === "non_unit") {
          return { index: idx, embedding: [2, 0, 0, 0] };
        }
        if (mode === "nan_val") {
          return { index: idx, embedding: [1, 0, 0, null] };
        }
        if (mode === "mrl8") {
          return { index: idx, embedding: [3, 4, 0, 0, 9, 9, 9, 9] };
        }
        return { index: idx, embedding: semanticEmbedText(text, 4) };
      })
      .reverse();

    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ model: body.model, data: rows }));
  });

  const prevProxy = process.env.HTTP_PROXY;
  process.env.HTTP_PROXY = "http://127.0.0.1:9";
  try {
    const provider = new OpenAICompatibleEmbeddingProvider({
      baseUrl: mock.url,
      profile: createEmbeddingGemma2Profile({
        model: "mock-gemma2",
        revision: "q8",
        dimension: 4,
        normalized: true,
      }),
      apiKey: "secret-token-xyz",
      batchSize: 2,
      queryPrefix: "Q: ",
      documentPrefix: "D: ",
    });

    assert.equal(provider.toString().includes("secret-token-xyz"), false);

    // Input texts intentionally unsorted by length so length-bucketing batches differently from input order
    const vecs = await provider.encode(
      [
        "longer database SQL indexing architecture paragraph",
        "quantum",
        "medium pasta recipe",
      ],
      { kind: "document" },
    );
    assert.equal(vecs.length, 3);
    assert.ok(vecs[0]![1]! > 0.9, "expected database vector at original index 0");
    assert.ok(vecs[1]![0]! > 0.9, "expected quantum vector at original index 1");
    assert.ok(vecs[2]![2]! > 0.9, "expected recipe vector at original index 2");

    // Verify shortest items were bucketed first
    assert.equal(seenPayloads.length, 2);
    assert.deepEqual(seenPayloads[0]!.input, ["D: quantum", "D: medium pasta recipe"]);
    assert.deepEqual(seenPayloads[1]!.input, ["D: longer database SQL indexing architecture paragraph"]);

    // Matryoshka MRL truncation (8d server -> 4d L2-renormalized [0.6, 0.8, 0, 0])
    mode = "mrl8";
    const mrlProvider = new OpenAICompatibleEmbeddingProvider({
      baseUrl: `${mock.url}/v1`,
      profile: createEmbeddingGemma2Profile({
        model: "mock-gemma2",
        revision: "mrl",
        dimension: 4,
        matryoshkaDim: 4,
        normalized: true,
      }),
    });
    const [mrlVec] = await mrlProvider.encode(["quantum"], { kind: "query" });
    assert.equal(mrlVec!.length, 4);
    assert.ok(Math.abs(mrlVec![0]! - 0.6) < 1e-5);
    assert.ok(Math.abs(mrlVec![1]! - 0.8) < 1e-5);

    // Reject 302 redirects and never leak Bearer secret in errors
    mode = "redirect";
    await assert.rejects(
      () => provider.encode(["quantum"], { kind: "query" }),
      (err: unknown) => {
        assert.ok(err instanceof EmbeddingRequestError);
        assert.match(err.message, /redirected \(HTTP 302\)/i);
        assert.equal(err.message.includes("secret-token-xyz"), false);
        return true;
      },
    );

    mode = "bad_dim";
    await assert.rejects(() => provider.encode(["quantum"], { kind: "query" }), /dimension mismatch/);

    mode = "non_unit";
    await assert.rejects(() => provider.encode(["quantum"], { kind: "query" }), /L2-normalized/);

    mode = "nan_val";
    await assert.rejects(() => provider.encode(["quantum"], { kind: "query" }), /finite numbers/);

    // Multimodal PNG payload framing for llama and vllm
    mode = "normal";
    const tmpImgDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-mm-"));
    try {
      const pngPath = path.join(tmpImgDir, "pixel.png");
      fs.writeFileSync(pngPath, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00]));
      await provider.encodeMultimodal([{ text: "chart", imagePath: pngPath }]);
      const lastLlama = seenPayloads.at(-1)!;
      assert.ok(Array.isArray(lastLlama.input));
      const llamaContent = (lastLlama.input as Array<{ content: Array<{ type: string }> }>)[0]!.content;
      assert.equal(llamaContent[0]!.type, "text");
      assert.equal(llamaContent[1]!.type, "image_url");

      const vllmProvider = new OpenAICompatibleEmbeddingProvider({
        baseUrl: mock.url,
        profile: createEmbeddingGemma2Profile({
          model: "mock-gemma2",
          dimension: 4,
          engine: "vllm",
        }),
      });
      await vllmProvider.encodeMultimodal([{ imagePath: pngPath }]);
      const lastVllm = seenPayloads.at(-1)!;
      assert.ok(Array.isArray(lastVllm.messages));
    } finally {
      fs.rmSync(tmpImgDir, { recursive: true, force: true });
    }
  } finally {
    if (prevProxy === undefined) delete process.env.HTTP_PROXY;
    else process.env.HTTP_PROXY = prevProxy;
    await mock.close();
  }
});

test("[Phase3-Zvec-2] buildOrUpdateDenseZvecIndex C0 profile lock, HNSW query, scalar pushdown, and TsSearchEngine wiring", async () => {
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-dense-zvec-"));
  try {
    const jsonlPath = path.join(workDir, "corpus.jsonl");
    const docs = [
      {
        benchmark_id: "p3_unit",
        doc_id: "doc_crypto",
        source_uri: "/tmp/crypto.md",
        doc_type: "MARKDOWN",
        title: "Zero Knowledge Proofs",
        raw_utf8_text: "# Lattice Cryptography\n\nLattice-based zero knowledge proofs operate cleanly.",
      },
      {
        benchmark_id: "p3_unit",
        doc_id: "doc_db",
        source_uri: "/tmp/db.md",
        doc_type: "MARKDOWN",
        title: "Database Internals",
        raw_utf8_text: "# B-Tree Storage\n\nSQL query planner chooses index scans over heap scans.",
      },
    ];
    fs.writeFileSync(jsonlPath, docs.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");

    const snapRes = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "p3_unit",
      jsonlPath,
      snapshotsRootDir: path.join(workDir, "snaps"),
      corpusVersion: "snap_p3_test",
      updateCurrentSymlink: false,
    });

    const providerHnsw = createFakeEmbeddingProvider({ indexType: "hnsw" });
    const chunks = [
      { chunkOrd: 0, chunkId: "doc_crypto#c0", docId: "doc_crypto", text: docs[0]!.raw_utf8_text },
      { chunkOrd: 1, chunkId: "doc_db#c0", docId: "doc_db", text: docs[1]!.raw_utf8_text },
    ];
    const built = await buildOrUpdateDenseZvecIndex({
      snapshotDir: snapRes.snapshot_dir,
      chunks,
      provider: providerHnsw,
    });
    assert.equal(built.indexedCount, 2);
    assert.equal(hasDenseIndex(snapRes.snapshot_dir), true);
    assert.equal(readDenseProfileSidecar(snapRes.snapshot_dir)?.model, "fake-dense-4d");

    // Verify cosine distance -> similarity conversion & scalar pushdown filter directly
    const roCol = openZvecReadOnly(path.join(snapRes.snapshot_dir, DENSE_ZVEC_DIRNAME));
    try {
      const qHits = await queryDenseZvecCollection(
        roCol,
        new Float32Array(semanticEmbedText("quantum entanglement", 4)),
        { topK: 5, metric: "cosine" },
      );
      assert.equal(qHits[0]!.docId, "doc_crypto");
      assert.ok(qHits[0]!.score > 0.99, `expected similarity ~1.0, got ${qHits[0]!.score}`);

      const filteredHits = await queryDenseZvecCollection(
        roCol,
        new Float32Array(semanticEmbedText("quantum entanglement", 4)),
        { topK: 5, allowedZvecFilter: "chunk_ord IN (1)", metric: "cosine" },
      );
      assert.equal(filteredHits.length, 1);
      assert.equal(filteredHits[0]!.pk, 1);
    } finally {
      roCol.closeSync();
    }

    // ToolRun C0 invariant: mismatched model or dimension MUST throw unless rebuild: true
    const otherProvider = createFakeEmbeddingProvider({ model: "other-model-4d" });
    await assert.rejects(
      () =>
        buildOrUpdateDenseZvecIndex({
          snapshotDir: snapRes.snapshot_dir,
          chunks,
          provider: otherProvider,
        }),
      (err: unknown) => err instanceof EmbeddingProfileMismatchError,
    );

    // Explicit rebuild migrates cleanly to the new profile
    const rebuilt = await buildOrUpdateDenseZvecIndex({
      snapshotDir: snapRes.snapshot_dir,
      chunks,
      provider: otherProvider,
      rebuild: true,
    });
    assert.equal(rebuilt.indexedCount, 2);
    assert.equal(readDenseProfileSidecar(snapRes.snapshot_dir)?.model, "other-model-4d");

    // TsSearchEngine integration: dense_zvec_v1 & dense_ready reporting
    const engine = new TsSearchEngine({ embeddingProvider: otherProvider });
    try {
      const opened = engine.openSnapshot({ snapshot_dir: snapRes.snapshot_dir });
      assert.equal(opened.dense_ready, true);
      assert.equal(opened.dense_profile?.model, "other-model-4d");

      const searchRes = await engine.multiConditionSearch({
        snapshot_dir: snapRes.snapshot_dir,
        profile: "dense_zvec_v1",
        sub_queries: [
          {
            qi_id: "qi_sem",
            target_slot_id: "?q0",
            qi_text: "quantum entanglement",
            conditions: [
              {
                condition_id: "c_sem",
                strictness_tier: "MODERATE",
                lexical_chunk_query: "quantum entanglement",
              },
            ],
          },
        ],
      });
      const results = searchRes.results as Array<{ doc_id: string }>;
      assert.equal(results[0]!.doc_id, "doc_crypto");
    } finally {
      engine.close();
    }
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
});

test("[Phase3-Ingest-3] incremental ingest + ByteExact semantic hybrid recall + C0 CLI smoke", async () => {
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-phase3-e2e-"));
  const docsDir = path.join(workDir, "docs");
  const dataDir = path.join(workDir, "data");
  fs.mkdirSync(docsDir, { recursive: true });
  fs.writeFileSync(
    path.join(docsDir, "crypto_notes.md"),
    "# Lattice Proofs\n\nZero knowledge constructions allow verifiable computation.",
    "utf-8",
  );
  fs.writeFileSync(
    path.join(docsDir, "pasta_guide.md"),
    "# Cooking Pasta\n\nGarlic olive oil and basil simmer nicely.",
    "utf-8",
  );

  const mock = await startMockEmbeddingsServer((body, _req, res) => {
    const inputs = Array.isArray(body.input) ? (body.input as string[]) : [];
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        model: body.model,
        data: inputs.map((text, idx) => ({
          index: idx,
          embedding: semanticEmbedText(text, 4),
        })),
      }),
    );
  });

  try {
    const registry = new CollectionRegistry(dataDir);
    registry.addCollection({ name: "notes", roots: [docsDir] });
    const provider = createFakeEmbeddingProvider();

    const ing1 = await ingestCollection(registry, "notes", { dense: { provider } });
    assert.equal(ing1.skipped, false);
    assert.equal(ing1.docCount, 2);
    assert.equal(ing1.denseIndexedCount, 2);

    // Repeat ingest on unchanged files skips both snapshot rebuild & dense re-encoding
    const ing2 = await ingestCollection(registry, "notes", { dense: { provider } });
    assert.equal(ing2.skipped, true);
    assert.equal(ing2.denseIndexedCount, 0);

    // Changing profile without rebuild throws C0 mismatch error
    const otherProvider = createFakeEmbeddingProvider({ model: "other-model" });
    await assert.rejects(
      () => ingestCollection(registry, "notes", { dense: { provider: otherProvider } }),
      (err: unknown) => err instanceof EmbeddingProfileMismatchError,
    );

    // Query with ZERO lexical overlap against crypto_notes.md ("quantum entanglement" vs "Lattice Proofs ...")
    const opened = await openCollectionPrimitives(registry, "notes", { embeddingProvider: provider });
    try {
      const fastRes = await executeStratifiedQuery(opened.primitives, {
        query: "quantum entanglement",
        mode: "fast",
        docsMetadata: opened.docsMetadata,
        autoReadTopK: 1,
      });
      assert.equal(fastRes.effectiveMode, "fast");
      assert.equal(fastRes.searchResult?.hits[0]?.doc_id, "notes::crypto_notes.md");
      assert.equal(fastRes.readResults?.length, 1);
      assert.ok(fastRes.readResults![0]!.receipt?.receipt_id);
    } finally {
      await opened.close();
    }

    // CLI smoke test: ar add -> ar ingest --build-dense -> ar status --json -> ar search --json
    const cliDataDir = path.join(workDir, "cli_data");
    const stdoutLines: string[] = [];
    const stderrLines: string[] = [];
    const io = {
      stdout: (l: string) => stdoutLines.push(l),
      stderr: (l: string) => stderrLines.push(l),
    };

    assert.equal(await runArCli(["add", "cli_notes", docsDir, "--data-dir", cliDataDir], io), 0);
    assert.equal(
      await runArCli(
        [
          "ingest",
          "cli_notes",
          "--build-dense",
          "--embedding-url",
          mock.url,
          "--embedding-model",
          "cli-gemma-4d",
          "--embedding-dim",
          "4",
          "--data-dir",
          cliDataDir,
          "--json",
        ],
        io,
      ),
      0,
    );
    const ingestJson = JSON.parse(stdoutLines.at(-1)!) as { denseIndexedCount: number; docCount: number };
    assert.equal(ingestJson.docCount, 2);
    assert.equal(ingestJson.denseIndexedCount, 2);

    assert.equal(await runArCli(["status", "cli_notes", "--data-dir", cliDataDir, "--json"], io), 0);
    const statusJson = JSON.parse(stdoutLines.at(-1)!) as {
      denseReady: boolean;
      denseProfile: { model: string; dimension: number };
    };
    assert.equal(statusJson.denseReady, true);
    assert.equal(statusJson.denseProfile.model, "cli-gemma-4d");
    assert.equal(statusJson.denseProfile.dimension, 4);

    assert.equal(
      await runArCli(
        [
          "search",
          "quantum entanglement",
          "--col",
          "cli_notes",
          "--embedding-url",
          mock.url,
          "--embedding-model",
          "cli-gemma-4d",
          "--embedding-dim",
          "4",
          "--data-dir",
          cliDataDir,
          "--json",
        ],
        io,
      ),
      0,
    );
    const searchJson = JSON.parse(stdoutLines.at(-1)!) as {
      searchResult: { hits: Array<{ doc_id: string }> };
    };
    assert.equal(searchJson.searchResult.hits[0]!.doc_id, "cli_notes::crypto_notes.md");
    assert.deepEqual(stderrLines, []);
  } finally {
    await mock.close();
    fs.rmSync(workDir, { recursive: true, force: true });
  }
});

test("[Phase3-Concurrency-4] bounded parallel micro-batching overlaps in-flight requests and preserves exact order", async () => {
  let inFlight = 0;
  let maxInFlight = 0;
  let batchSeq = 0;
  const mock = await startMockEmbeddingsServer((body, _req, res) => {
    inFlight += 1;
    if (inFlight > maxInFlight) maxInFlight = inFlight;
    const inputs = Array.isArray(body.input) ? (body.input as string[]) : [];
    const curSeq = ++batchSeq;
    // Earlier batches sleep longer to force out-of-order HTTP responses
    const delayMs = curSeq === 1 ? 45 : 10;
    setTimeout(() => {
      inFlight -= 1;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          model: body.model,
          data: inputs.map((text, idx) => ({
            index: idx,
            embedding: semanticEmbedText(text, 4),
          })),
        }),
      );
    }, delayMs);
  });

  try {
    const provider = new OpenAICompatibleEmbeddingProvider({
      baseUrl: mock.url,
      profile: createEmbeddingGemma2Profile({
        model: "conc-4d",
        revision: "v1",
        dimension: 4,
      }),
      batchSize: 2,
      concurrency: 4,
    });
    const texts = [
      "quantum entanglement photon",
      "database btree query plan",
      "garlic pasta recipe",
      "zero knowledge lattice",
      "sql index scan",
      "basil olive oil pasta",
    ];
    const vecs = await provider.encode(texts, { kind: "document" });
    assert.equal(vecs.length, 6);
    assert.ok(maxInFlight >= 2, `expected parallel in-flight batches >= 2, got ${maxInFlight}`);
    assert.ok(vecs[0]![0]! > 0.9, "index 0 must match quantum");
    assert.ok(vecs[1]![1]! > 0.9, "index 1 must match database");
    assert.ok(vecs[2]![2]! > 0.9, "index 2 must match pasta");
    assert.ok(vecs[3]![0]! > 0.9, "index 3 must match lattice");
    assert.ok(vecs[4]![1]! > 0.9, "index 4 must match sql");
    assert.ok(vecs[5]![2]! > 0.9, "index 5 must match pasta");
  } finally {
    await mock.close();
  }
});

test("[Phase3-ArchGuard-5] resolveEffectiveDenseIndexType falls back hnsw_rabitq to hnsw on non-x64", () => {
  assert.equal(resolveEffectiveDenseIndexType("hnsw_rabitq", "arm64"), "hnsw");
  assert.equal(resolveEffectiveDenseIndexType("hnsw_rabitq", "x64"), "hnsw_rabitq");
  assert.equal(resolveEffectiveDenseIndexType("hnsw", "arm64"), "hnsw");
  assert.equal(resolveEffectiveDenseIndexType(undefined, "arm64"), "flat");
});
