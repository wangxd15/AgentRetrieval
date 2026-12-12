import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  Bm25ZvecChannel,
  SparseEncoderRuntime,
  SparseTaatChannel,
} from "../src/retrieval/channels.ts";
import { EntityExtractor } from "../src/retrieval/entity-extractor.ts";
import {
  resolveExactSearchBackend,
  RipgrepExactSearchBackend,
} from "../src/retrieval/exact-backend.ts";
import {
  CandAgg,
  computeAdaptiveChannelWeights,
  lruGet,
  lruSet,
  sanitizeNeuralSparseQuery,
} from "../src/retrieval/query-utils.ts";
import { validateSlotGraphParams } from "../src/retrieval/slot-graph-validator.ts";
import { sanitizeNeuralSparseQuery as facadeSanitize } from "../src/retrieval/ts-search-engine.ts";
import { resolveRepoRoot } from "../src/shared/runtime-paths.ts";

test("[Retrieval-Modular-1] query-utils sanitization, LRU cache, CandAgg & adaptive weights work standalone", () => {
  assert.equal(facadeSanitize, sanitizeNeuralSparseQuery);
  assert.equal(
    sanitizeNeuralSparseQuery('metadata:date=2026 AND (CUDA || "Graph")'),
    "CUDA Graph",
  );

  const lru = new Map<string, number>();
  lruSet(lru, "a", 1, 2);
  lruSet(lru, "b", 2, 2);
  assert.equal(lruGet(lru, "a"), 1);
  lruSet(lru, "c", 3, 2);
  assert.equal(lru.has("b"), false);
  assert.equal(lru.get("a"), 1);

  const agg = new CandAgg(42);
  agg.recordScore(1.5, "c1");
  agg.recordScore(3.2, "c2");
  assert.equal(agg.bestScore, 3.2);
  assert.equal(agg.matchedConditionId, "c2");

  const [wBm25, wSparse] = computeAdaptiveChannelWeights({
    queryText: "v2.3.0 INC-42",
    bm25Hits: [{ pk: 1, score: 5.0 }],
    sparseHits: [{ pk: 1, score: 2.0 }],
    wpShatter: 0,
    preference: "auto",
    sparseAvailable: true,
  });
  assert.deepEqual([wBm25, wSparse], [0.78, 0.22]);
});

test("[Retrieval-Modular-2] ExactSearchBackend supports ripgrep search with ScopeFilter & auto resolution", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-exact-backend-"));
  try {
    const mdFile = path.join(tmpDir, "notes.md");
    const tsFile = path.join(tmpDir, "code.ts");
    fs.writeFileSync(mdFile, "# Intro\nCUDA Graph hoisted bucket\n", "utf8");
    fs.writeFileSync(tsFile, "export const CUDA_GRAPH = true;\n", "utf8");

    const rgBackend = new RipgrepExactSearchBackend({ defaultRoot: tmpDir });
    if (rgBackend.isAvailable()) {
      const mdMatches = await rgBackend.search({
        pattern: "CUDA Graph",
        scope: { dirs: [tmpDir], extensions: ["md"] },
      });
      assert.equal(mdMatches.length, 1);
      assert.equal(path.basename(mdMatches[0]!.path), "notes.md");
      assert.equal(mdMatches[0]!.line, 2);
      assert.ok(mdMatches[0]!.byteEnd > mdMatches[0]!.byteStart);
    }

    const autoBackend = resolveExactSearchBackend("auto", { defaultRoot: tmpDir });
    assert.ok(autoBackend.name === "rg" || autoBackend.name === "tgrep");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[Retrieval-Modular-3] EntityExtractor, SlotGraph validator, and RetrieverChannel wrappers work without TsSearchEngine", () => {
  const extractor = new EntityExtractor(resolveRepoRoot());
  const extracted = extractor.extract({
    text: "Alice met Bob Zhang at Acme Corp regarding ticket INC-42.",
  });
  assert.equal(extracted.mode, "patterns");
  assert.ok(extracted.mentions.some((m) => m.entity_text.includes("Acme Corp")));

  const validGraph = validateSlotGraphParams({
    question: "Where is Acme Corp headquartered?",
    slots: [
      {
        slot_id: "s1",
        surface_form: "Acme Corp",
        question_template: "Find the headquarters of Acme Corp",
        depends_on: [],
        expected_type: "location",
        status: "pending",
      },
    ],
  });
  assert.equal(validGraph.valid, true);
  assert.deepEqual(validGraph.ready_slot_ids, ["s1"]);

  const runtime = new SparseEncoderRuntime({ repoRoot: resolveRepoRoot() });
  const bm25Ch = new Bm25ZvecChannel(runtime);
  const sparseCh = new SparseTaatChannel(runtime);
  assert.equal(bm25Ch.name, "bm25");
  assert.equal(sparseCh.name, "sparse_taat");
  runtime.close();
});
