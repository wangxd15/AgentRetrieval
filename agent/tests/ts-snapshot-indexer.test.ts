/**
 * Pure TypeScript Snapshot Indexer & `ARSPINV1` Binary Writer Test Suite.
 *
 * Verifies zero-Python index construction and parity with native C++17 `arspinv_napi.node`,
 * Zvec FTS (`bm25.zvec`), `term_stats.sqlite`, `rg_docs/`, `TsSearchEngine`, and `ar ingest`.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";

import { runBuildSnapshotIndexesCli } from "../scripts/build-snapshot-indexes.ts";
import { executeStratifiedQuery } from "../src/primitives/stratified-retrieval.ts";
import { CollectionRegistry } from "../src/ingest/collection-registry.ts";
import {
  ingestCollection,
  openCollectionPrimitives,
} from "../src/ingest/incremental-folder-ingestor.ts";
import { buildSnapshotIndexes } from "../src/ingest/snapshot-indexer.ts";
import { ArspinvIndex } from "../src/retrieval/arspinv-index.ts";
import { writeArspinvIndex } from "../src/retrieval/arspinv-writer.ts";
import { SparseQueryEncoder } from "../src/retrieval/sparse-query-encoder.ts";
import type {
  SparseDocumentEncoderBackend,
  SparseDocumentVector,
} from "../src/retrieval/sparse-doc-encoder.ts";
import { TsSearchEngine } from "../src/retrieval/ts-search-engine.ts";
import { buildSpatialSnapshotFromJsonl } from "../src/storage/sqlite-spatial-snapshot.ts";

const REPO_ROOT = path.resolve(import.meta.dirname, "../..");
const SHARED_SIBLING_DIR = path.resolve(REPO_ROOT, "..", `${path.basename(REPO_ROOT)}-shared`);

function resolveSparseModelDir(): string | null {
  for (const cand of [
    process.env.AR_SPARSE_MODEL_DIR,
    path.join(REPO_ROOT, "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
    path.join(REPO_ROOT, "var", "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
    path.join(SHARED_SIBLING_DIR, "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
  ]) {
    if (cand && fs.existsSync(cand)) return path.resolve(cand);
  }
  return null;
}

function createDeterministicMockSparseEncoder(
  vocabMap: Readonly<Record<string, number>>,
): SparseDocumentEncoderBackend & { calls: number } {
  const encodeOne = (txt: string): SparseDocumentVector => {
    const lower = txt.toLowerCase();
    const vec: SparseDocumentVector = {};
    for (const [token, termId] of Object.entries(vocabMap)) {
      const idx = lower.indexOf(token.toLowerCase());
      if (idx >= 0) {
        const count = lower.split(token.toLowerCase()).length - 1;
        vec[termId] = Math.fround(1.0 + 0.35 * count);
      }
    }
    return vec;
  };
  const backend: SparseDocumentEncoderBackend & { calls: number } = {
    capabilities: {
      backend: "cpu",
      device: "mock-cpu",
      modelRef: "mock-sparse",
      vocabSize: 30522,
      maxLength: 512,
      supportsBatch: true,
    },
    calls: 0,
    async encodeDocument(text: string): Promise<SparseDocumentVector> {
      backend.calls += 1;
      return encodeOne(text);
    },
    async encodeDocumentsBatch(texts: ReadonlyArray<string>): Promise<SparseDocumentVector[]> {
      backend.calls += 1;
      return texts.map((txt) => encodeOne(txt));
    },
    dispose() {
      // no-op
    },
  };
  return backend;
}

test("[TS-ARSPINV1] writeArspinvIndex matches native arspinv_napi.node across multi-block, odd/even NNZ, and filtering", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-arspinv-writer-"));
  try {
    // Construct 145 docs (>128 block_size) so term 5 spans 2 BMW blocks and term 99 spans odd NNZ.
    const docs: SparseDocumentVector[] = [];
    for (let d = 0; d < 145; d += 1) {
      const vec: SparseDocumentVector = {
        5: Math.fround(0.2 + (d % 17) * 0.1),
      };
      if (d % 3 === 0) {
        vec[99] = Math.fround(2.5 + (d === 132 ? 4.0 : 0.0));
      }
      if (d === 1 || d === 10 || d === 141) {
        vec[1200] = Math.fround(d === 1 ? 1.25 : 3.75);
      }
      docs.push(vec);
    }

    const invOddPath = path.join(tmpDir, "odd.inv");
    const writeRes = writeArspinvIndex({
      outputPath: invOddPath,
      numDocs: docs.length,
      postings: docs,
    });

    assert.equal(writeRes.numDocs, 145);
    assert.equal(writeRes.vocabSize, 1201);
    assert.equal(writeRes.totalNnz % 2, 1, "exercise odd total_nnz 8B alignment padding");
    assert.ok(writeRes.totalBlocks >= 4);
    assert.equal(writeRes.fileBytes % 8, 0);

    const idx = ArspinvIndex.openReadOnly(invOddPath);
    try {
      const stats = idx.stats;
      assert.equal(stats.numDocs, 145);
      assert.equal(stats.vocabSize, 1201);
      assert.equal(stats.blockSize, 128);
      assert.equal(Number(stats.totalNnz), writeRes.totalNnz);
      assert.equal(Number(stats.totalBlocks), writeRes.totalBlocks);

      const q = {
        termIds: new Int32Array([5, 99, 1200]),
        weights: new Float32Array([0.5, 1.0, 2.0]),
      };
      const expectedScore = (d: number) => {
        const v = docs[d]!;
        return (v[5] ?? 0) * 0.5 + (v[99] ?? 0) * 1.0 + (v[1200] ?? 0) * 2.0;
      };
      const allRanked = docs
        .map((_, d) => ({ pk: d, score: expectedScore(d) }))
        .filter((x) => x.score > 0)
        .sort((a, b) => (b.score !== a.score ? b.score - a.score : a.pk - b.pk));

      const syncHits = idx.query(q, 5);
      assert.equal(syncHits.length, 5);
      assert.deepEqual(
        syncHits.map((h) => h.pk),
        allRanked.slice(0, 5).map((h) => h.pk),
      );
      for (let i = 0; i < syncHits.length; i += 1) {
        assert.ok(Math.abs(syncHits[i]!.score - allRanked[i]!.score) < 1e-4);
      }

      // Async + allowedChunkOrds filter targeting block 2 boundary (>128)
      const allowed = new Set([2, 132, 141]);
      const filteredHits = await idx.queryAsync(q, 5, allowed);
      assert.deepEqual(
        filteredHits.map((h) => h.pk),
        [141, 132, 2],
      );
    } finally {
      idx.close();
    }

    // Also test unordered Iterable<{ docOrd, vector }> input and empty postings edge case
    const invIterPath = path.join(tmpDir, "iter.inv");
    const iterRes = writeArspinvIndex({
      outputPath: invIterPath,
      numDocs: 5,
      vocabSize: 64,
      postings: [
        { docOrd: 4, vector: { 7: 3.5 } },
        { docOrd: 1, vector: { 7: 1.5, 12: 2.0 } },
      ],
    });
    assert.equal(iterRes.vocabSize, 64);
    const iterIdx = ArspinvIndex.openReadOnly(invIterPath);
    try {
      const hits = iterIdx.query({
        termIds: new Int32Array([7]),
        weights: new Float32Array([1.0]),
      }, 5);
      assert.deepEqual(hits.map((h) => h.pk), [4, 1]);
    } finally {
      iterIdx.close();
    }

    const emptyInvPath = path.join(tmpDir, "empty.inv");
    const emptyRes = writeArspinvIndex({
      outputPath: emptyInvPath,
      numDocs: 0,
      vocabSize: 0,
      postings: [],
    });
    assert.equal(emptyRes.totalNnz, 0);
    const emptyIdx = ArspinvIndex.openReadOnly(emptyInvPath);
    emptyIdx.close();
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[TS-SnapshotIndexer] builds rg_docs, bm25.zvec, term_stats.sqlite, neural_sparse.inv & queries via TsSearchEngine", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-ts-snap-idx-"));
  try {
    const jsonlPath = path.join(tmpDir, "corpus.jsonl");
    const snapshotsRoot = path.join(tmpDir, "snapshots");

    const docs = [
      {
        benchmark_id: "ts_idx_bench",
        doc_id: "doc_kestrel",
        source_uri: "file:///docs/kestrel.txt",
        doc_type: "FLAT_TEXT",
        title: "Project Kestrel Protocol",
        raw_utf8_text:
          "Project Kestrel uses dual-ring quorum checkpointing at datacenter ZULU-7.\nLatency stayed below 12ms under failover.",
        native_metadata: {
          region: "eu-central",
          year: 2026,
          stage1_index_terms: "quorum_sentinel_stage1",
        },
      },
      {
        benchmark_id: "ts_idx_bench",
        doc_id: "doc_aurora",
        source_uri: "file:///docs/aurora.txt",
        doc_type: "FLAT_TEXT",
        title: "Aurora Storage Engine",
        raw_utf8_text:
          "Aurora Storage replicates WAL segments via NVMe-oF TCP channels without Python runtime overhead.",
        native_metadata: { region: "us-west", year: 2025 },
      },
      {
        benchmark_id: "ts_idx_bench",
        doc_id: "wiki_card_kestrel",
        source_uri: "file:///wiki/kestrel.txt",
        doc_type: "FLAT_TEXT",
        title: "Wiki Card: Kestrel Entity",
        raw_utf8_text: "Synthetic entity summary for wikionlyterm sentinel.",
        native_metadata: {
          wiki_card_type: "entity",
          entity_name: "Kestrel",
          linked_doc_ids_json: JSON.stringify(["doc_kestrel"]),
        },
      },
    ];
    fs.writeFileSync(jsonlPath, docs.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");

    const snap = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "ts_idx_bench",
      jsonlPath,
      snapshotsRootDir: snapshotsRoot,
      updateCurrentSymlink: true,
    });

    const sparseModelDir = resolveSparseModelDir();
    let sparseTermKestrel = 101;
    let sparseTermAurora = 202;
    if (sparseModelDir) {
      const qEnc = new SparseQueryEncoder(sparseModelDir);
      const qVec = qEnc.encodeQueryTyped("kestrel quorum");
      if (qVec.termIds.length > 0) sparseTermKestrel = qVec.termIds[0]!;
      const qVec2 = qEnc.encodeQueryTyped("aurora nvme");
      if (qVec2.termIds.length > 0) sparseTermAurora = qVec2.termIds[0]!;
    }
    const mockSparse = createDeterministicMockSparseEncoder({
      kestrel: sparseTermKestrel,
      aurora: sparseTermAurora,
    });

    const report = await buildSnapshotIndexes(snap.snapshot_dir, {
      buildBm25: true,
      buildRg: true,
      buildTermStats: true,
      buildSparse: true,
      sparseEncoder: mockSparse,
      force: true,
    });

    assert.equal(report.bm25Built, true);
    assert.equal(report.rgDocsBuilt, true);
    assert.equal(report.termStatsBuilt, true);
    assert.equal(report.sparseBuilt, true);
    assert.equal(report.docCount, 3);
    assert.ok(report.chunkCount >= 3);
    assert.equal(mockSparse.calls, 1);

    // Check rg_docs integrity (Python-compatible doc_ords schema + sharded files)
    const docOrds = JSON.parse(
      fs.readFileSync(path.join(snap.snapshot_dir, "rg_docs", "doc_ords.json"), "utf-8"),
    ) as {
      doc_ids: string[];
      doc_count: number;
      doc_titles?: string[];
      doc_byte_lengths?: number[];
    };
    assert.equal(docOrds.doc_count, 3);
    assert.equal(docOrds.doc_titles?.length, 3);
    assert.equal(docOrds.doc_byte_lengths?.length, 3);
    const kestrelOrd = docOrds.doc_ids.indexOf("doc_kestrel");
    assert.ok(kestrelOrd >= 0);
    const rgDocText = fs.readFileSync(
      path.join(snap.snapshot_dir, "rg_docs", "0000", `${kestrelOrd}.txt`),
      "utf-8",
    );
    assert.match(rgDocText, /ZULU-7/);

    // Check term_stats.sqlite pure-body invariant (wiki card excluded from df_body)
    const tsDb = new DatabaseSync(path.join(snap.snapshot_dir, "term_stats.sqlite"), {
      readOnly: true,
    });
    try {
      const metaRows = Object.fromEntries(
        (tsDb.prepare("SELECT key, value FROM meta").all() as Array<{ key: string; value: number }>).map(
          (r) => [r.key, r.value],
        ),
      );
      assert.equal(metaRows.n_docs, 3, "n_docs tracks total document rows in snapshot");
      assert.equal(metaRows.n_chunks, report.chunkCount);

      const dfWikiOnly = tsDb
        .prepare("SELECT df_all, df_body FROM term WHERE term = ?")
        .get("wikionlyterm") as { df_all: number; df_body: number } | undefined;
      assert.equal(dfWikiOnly, undefined, "wiki card excluded from tf/term statistics");

      const dfQuorum = tsDb
        .prepare("SELECT df_all, df_body FROM term WHERE term = ?")
        .get("quorum") as { df_all: number; df_body: number };
      assert.equal(dfQuorum.df_body, 1);

      const tfProtocolRow = tsDb
        .prepare("SELECT tf_all, tf_title, tf_heading, tf_body FROM tf WHERE term = ? LIMIT 1")
        .get("protocol") as { tf_all: number; tf_title: number; tf_heading: number; tf_body: number };
      assert.equal(tfProtocolRow.tf_title, 1);
      assert.equal(tfProtocolRow.tf_heading, 0, "matching title heading_path is stripped via extractHeadingSubpath");
      assert.equal(tfProtocolRow.tf_all, 2, "title counted 2x (not 4x)");
    } finally {
      tsDb.close();
    }

    // Check manifest.json active_lexical_profiles
    const manifest = JSON.parse(
      fs.readFileSync(path.join(snap.snapshot_dir, "manifest.json"), "utf-8"),
    ) as { active_lexical_profiles?: Record<string, unknown> };
    assert.ok(manifest.active_lexical_profiles?.statistical_bm25_v1);
    assert.ok(manifest.active_lexical_profiles?.neural_sparse_opensearch_v1);

    // Query built snapshot end-to-end with TsSearchEngine
    const engine = new TsSearchEngine({
      ...(sparseModelDir ? { sparseModelDir } : {}),
    });
    try {
      const openInfo = engine.openSnapshot({ snapshot_dir: snap.snapshot_dir });
      assert.equal(openInfo.bm25_ready, true);
      assert.equal(openInfo.neural_sparse_ready, true);
      assert.equal(openInfo.rg_docs_ready, true);
      assert.equal(openInfo.term_stats_ready, true);

      const bm25Res = await engine.multiConditionSearch({
        snapshot_dir: snap.snapshot_dir,
        profile: "statistical_bm25_v1",
        sub_queries: [
          {
            qi_id: "q_kestrel",
            target_slot_id: "?q0",
            qi_text: "ZULU-7 quorum checkpointing",
            conditions: [
              {
                condition_id: "c1",
                strictness_tier: "MODERATE",
                lexical_chunk_query: "ZULU-7 quorum checkpointing",
              },
            ],
          },
        ],
      });
      const bm25Hits = (bm25Res.results as Array<{ doc_id: string }>) ?? [];
      assert.ok(bm25Hits.some((h) => h.doc_id === "doc_kestrel"));

      const s1Res = await engine.multiConditionSearch({
        snapshot_dir: snap.snapshot_dir,
        profile: "statistical_bm25_v1",
        sub_queries: [
          {
            qi_id: "q_s1",
            target_slot_id: "?q0",
            qi_text: "quorum_sentinel_stage1",
            conditions: [
              {
                condition_id: "c_s1",
                strictness_tier: "MODERATE",
                lexical_chunk_query: "quorum_sentinel_stage1",
              },
            ],
          },
        ],
      });
      const s1Hits = (s1Res.results as Array<{ doc_id: string }>) ?? [];
      assert.ok(s1Hits.some((h) => h.doc_id === "doc_kestrel"), "stage1_index_terms indexed into BM25");

      if (sparseModelDir) {
        const hybridRes = await engine.multiConditionSearch({
          snapshot_dir: snap.snapshot_dir,
          profile: "adaptive_hybrid",
          sub_queries: [
            {
              qi_id: "q_hybrid",
              target_slot_id: "?q0",
              qi_text: "kestrel quorum",
              conditions: [
                {
                  condition_id: "c_hyb",
                  strictness_tier: "MODERATE",
                  lexical_chunk_query: "kestrel quorum",
                },
              ],
            },
          ],
        });
        const hybHits = (hybridRes.results as Array<{ doc_id: string }>) ?? [];
        assert.ok(hybHits.some((h) => h.doc_id === "doc_kestrel"));
      }
    } finally {
      engine.close();
    }

    // Verify standalone CLI script rebuilds cleanly with --force
    const exitCode = await runBuildSnapshotIndexesCli([
      "--snapshot-dir",
      snap.snapshot_dir,
      "--build-bm25",
      "--build-rg",
      "--build-term-stats",
      "--force",
      "--json",
    ]);
    assert.equal(exitCode, 0);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[TS-Ingest-AutoIndex] ingestCollection auto-builds bm25/rg/term_stats & incrementally adds neural_sparse.inv", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-ingest-auto-idx-"));
  const docsDir = path.join(tmpDir, "docs");
  const dataDir = path.join(tmpDir, "data");
  try {
    fs.mkdirSync(docsDir, { recursive: true });
    fs.writeFileSync(
      path.join(docsDir, "notes.md"),
      "# Native Indexer\nPure TypeScript snapshot indexing removes runtime Python setup completely.\n",
      "utf-8",
    );

    const registry = new CollectionRegistry(dataDir);
    registry.addCollection({ name: "zero_py", roots: [docsDir] });

    const first = await ingestCollection(registry, "zero_py");
    assert.equal(first.skipped, false);
    assert.equal(first.indexBuildReport?.bm25Built, true);
    assert.equal(first.indexBuildReport?.rgDocsBuilt, true);
    assert.equal(first.indexBuildReport?.termStatsBuilt, true);
    assert.equal(first.indexBuildReport?.sparseBuilt, false);
    assert.ok(fs.existsSync(path.join(first.snapshotDir, "bm25.zvec")));
    assert.ok(fs.existsSync(path.join(first.snapshotDir, "rg_docs", "doc_ords.json")));
    assert.ok(fs.existsSync(path.join(first.snapshotDir, "term_stats.sqlite")));

    // Second unchanged ingest with buildSparse: true incrementally builds neural_sparse.inv only
    const mockSparse = createDeterministicMockSparseEncoder({ typescript: 42, indexing: 88 });
    const second = await ingestCollection(registry, "zero_py", {
      buildSparse: true,
      sparseEncoder: mockSparse,
    });
    assert.equal(second.skipped, true);
    assert.equal(second.indexBuildReport?.sparseBuilt, true);
    assert.equal(second.indexBuildReport?.bm25Built, false);
    assert.ok(fs.existsSync(path.join(second.snapshotDir, "neural_sparse.inv")));

    // openCollectionPrimitives uses M3 TS engine + SqliteSpatialSnapshotStore automatically
    const opened = await openCollectionPrimitives(registry, "zero_py");
    try {
      const searchRes = await executeStratifiedQuery(opened.primitives, {
        query: "Native Indexer runtime Python",
        mode: "fast",
        docsMetadata: opened.docsMetadata,
        topk: 3,
      });
      assert.equal(searchRes.effectiveMode, "fast");
      assert.ok((searchRes.searchResult?.hits.length ?? 0) >= 1);
      assert.equal(searchRes.searchResult!.hits[0]!.doc_id, "zero_py::notes.md");
    } finally {
      await opened.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
