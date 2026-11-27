/**
 * Stage W1.2 End-to-End Verification (`M3` Daemon RPC + `M4` JEV read_node & AbortSignal).
 *
 * Tests:
 * 1. `[M3]` M3BridgeClient + SqliteSpatialSnapshotStore + LocalSpatialZvecBackend end-to-end
 * 2. `[M3]` JEV_SCORE_DOC_SECTIONS via M3BridgeClient + shouldAutoTriggerJevSections
 * 3. `[M4]` Retrieval harness read_node JEV_SCORE_DOC_SECTIONS records JEV budget and aborts cleanly on AbortSignal
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { resolveHarnessFeatureFlags, type NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import { shouldAutoTriggerJevSections } from "../src/storage/byte-tree-store.ts";
import {
  SqliteSpatialSnapshotStore,
  buildSpatialSnapshotFromJsonl,
} from "../src/storage/sqlite-spatial-snapshot.ts";
import { LocalSpatialZvecBackend } from "../src/search/local-spatial-backend.ts";
import { M3BridgeClient } from "../src/search/search-daemon-client.ts";
import {
  createRetrievalHarnessExtension,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(SKELETON_ROOT, "..");

function resolvePythonBin(): { cmd: string; prefixArgs: string[] } {
  const venvPy = path.join(REPO_ROOT, ".venv", "bin", "python");
  if (fs.existsSync(venvPy)) {
    return { cmd: venvPy, prefixArgs: [] };
  }
  const uv = process.env.UV_BIN?.trim() || "uv";
  return { cmd: uv, prefixArgs: ["run", "--no-sync", "python"] };
}

function buildMultiSectionTestCorpus(): NormalizedCorpusDoc[] {
  const longBodyFiller = "Operational safety logs confirm loop stability within nominal parameters. ".repeat(110);
  const alphaMarkdown = [
    "# Overview",
    "Project Helios uses FLiBe salt coolant in Primary Loop A.",
    "",
    "# Thermal Parameters",
    "Nominal outlet temperature is 650 Celsius during baseline operation.",
    "",
    "# Emergency Systems",
    "Safety Relief Valve V-9 triggers automatically at 710 Celsius pressure.",
    "",
    "# Detailed Inspection Log",
    longBodyFiller,
    "",
  ].join("\n");

  return [
    {
      benchmark_id: "w1_m3_test",
      doc_id: "doc_alpha",
      source_uri: "mem://doc_alpha.md",
      doc_type: "MARKDOWN",
      title: "Project Helios Reactor Manual",
      raw_utf8_text: alphaMarkdown,
      native_metadata: {
        department: "energy",
        year: 2024,
      },
    },
    {
      benchmark_id: "w1_m3_test",
      doc_id: "doc_beta",
      source_uri: "mem://doc_beta.txt",
      doc_type: "FLAT_TEXT",
      title: "Vendor Borealis Casting Notice",
      raw_utf8_text: "Vendor Borealis forged titanium Valve V-9 housings for Helios.",
      // Deliberately omit department metadata to verify tri-state include_missing_metadata filtering
      native_metadata: {},
    },
    {
      benchmark_id: "w1_m3_test",
      doc_id: "doc_gamma",
      source_uri: "mem://doc_gamma.txt",
      doc_type: "FLAT_TEXT",
      title: "Deprecated Archive Note",
      raw_utf8_text: "Deprecated Helios draft mentioned water coolant before redesign.",
      native_metadata: {
        department: "legacy",
        year: 2019,
      },
    },
  ];
}

async function createIndexedTempSnapshot(): Promise<{
  tmpDir: string;
  snapshotDir: string;
}> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "w1-m3-snap-"));
  const jsonlPath = path.join(tmpDir, "corpus.jsonl");
  const snapshotsRoot = path.join(tmpDir, "snapshots");
  const docs = buildMultiSectionTestCorpus();
  fs.writeFileSync(jsonlPath, `${docs.map((d) => JSON.stringify(d)).join("\n")}\n`, "utf-8");

  const built = await buildSpatialSnapshotFromJsonl({
    benchmarkId: "w1_m3_test",
    jsonlPath,
    snapshotsRootDir: snapshotsRoot,
    maxChunkBytes: 420,
    chunkOverlapBytes: 48,
    updateCurrentSymlink: true,
  });
  assert.equal(built.manifest_valid, true);
  const snapshotDir = fs.realpathSync(path.join(snapshotsRoot, "w1_m3_test", "current"));

  const { cmd, prefixArgs } = resolvePythonBin();
  const out = execFileSync(
    cmd,
    [
      ...prefixArgs,
      "-m",
      "agent_retrieval.daemon.snapshot_indexer",
      "--benchmark",
      snapshotDir,
      "--build-bm25",
      "--json",
    ],
    {
      cwd: REPO_ROOT,
      encoding: "utf-8",
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  const parsed = JSON.parse(out) as { ok: boolean; reports: Array<{ bm25_built: boolean; rg_docs_built: boolean }> };
  assert.equal(parsed.ok, true);
  assert.equal(parsed.reports[0]?.bm25_built, true);
  assert.equal(parsed.reports[0]?.rg_docs_built, true);

  return {
    tmpDir,
    snapshotDir,
  };
}

test("[M3] M3BridgeClient + SqliteSpatialSnapshotStore + LocalSpatialZvecBackend end-to-end", async () => {
  const { tmpDir, snapshotDir } = await createIndexedTempSnapshot();
  const store = new SqliteSpatialSnapshotStore(snapshotDir);
  const m3Client = new M3BridgeClient({ env: { AR_M3_MOCK_JEV: "1" } });
  const backend = new LocalSpatialZvecBackend(store, {
    m3Client,
    snapshotDir,
    maxTotalHits: 6,
    minQuotaPerQi: 1,
    ownsM3Client: false,
  });

  try {
    const res = await backend.executeMultiConditionSearch({
      reason: "Verify M3 daemon Layer 1-4 retrieval over real SQLite + bm25.zvec + rg_docs",
      hard_scope_filter: {
        must_match_metadata: { department: "energy" },
        include_missing_metadata: true,
      },
      ranking_boost_terms: ["FLiBe"],
      sub_queries: [
        {
          qi_id: "qi_1",
          target_slot_id: "slot_coolant",
          qi_text: "Helios salt coolant",
          conditions: [
            {
              condition_id: "c_coolant",
              strictness_tier: "MODERATE",
              lexical_chunk_query: "Helios salt coolant",
            },
          ],
        },
        {
          qi_id: "qi_2",
          target_slot_id: "slot_valve",
          qi_text: "Borealis titanium Valve V-9",
          conditions: [
            {
              condition_id: "c_valve",
              strictness_tier: "STRICT",
              lexical_chunk_query: "titanium Valve V-9",
              ripgrep_pattern: "V-9",
              active_hop_window_logic: {
                window_unit: "SLIDING_3_CHUNKS",
                must_cooccur_all: ["Valve V-9"],
                must_exclude: ["Deprecated"],
              },
            },
          ],
        },
      ],
      multi_qi_merge_policy: "RRF_WITH_PER_QI_QUOTA",
    });

    assert.equal(res.corpus_version, store.corpusVersion);
    assert.ok(res.retrieved_docids.includes("doc_alpha"));
    assert.ok(res.retrieved_docids.includes("doc_beta"));
    assert.ok(!res.retrieved_docids.includes("doc_gamma"));
    assert.ok(res.section_outlines_by_doc.doc_alpha.length >= 4);

    // Verify extractEntities writes byte-exact mentions into spatial.sqlite
    const betaHit = res.hits.find((h) => h.doc_id === "doc_beta");
    assert.ok(betaHit);
    const entRes = await m3Client.extractEntities({
      snapshot_dir: snapshotDir,
      doc_id: betaHit.doc_id,
      chunk_id: betaHit.chunk_id,
      persist_to_sqlite: true,
    });
    assert.ok(entRes.persisted_count >= 1);

    const db = new DatabaseSync(path.join(snapshotDir, "spatial.sqlite"), { readOnly: true });
    try {
      const countRow = db.prepare("SELECT COUNT(*) as cnt FROM entity_mentions WHERE chunk_id = ?").get(betaHit.chunk_id) as {
        cnt: number;
      };
      assert.ok(countRow.cnt >= 1);
    } finally {
      db.close();
    }
  } finally {
    await backend.close();
    await m3Client.close();
    store.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[M3] JEV_SCORE_DOC_SECTIONS via M3BridgeClient + shouldAutoTriggerJevSections", async () => {
  assert.equal(shouldAutoTriggerJevSections({ sectionCount: 4, docBytes: 1_000 }), true);
  assert.equal(shouldAutoTriggerJevSections({ sectionCount: 2, docBytes: 6_000 }), true);
  assert.equal(shouldAutoTriggerJevSections({ sectionCount: 3, docBytes: 5_999 }), false);

  const { tmpDir, snapshotDir } = await createIndexedTempSnapshot();
  const store = new SqliteSpatialSnapshotStore(snapshotDir);
  const m3Client = new M3BridgeClient({ env: { AR_M3_MOCK_JEV: "1" } });

  try {
    await m3Client.openSnapshot({ snapshot_dir: snapshotDir, open_sparse: false });
    store.setJevSectionScorer(async (params) => {
      const scored = await m3Client.jevScoreSections(
        {
          query: params.query,
          corpus_version: params.corpus_version,
          sections: params.sections,
          // Exercise deterministic threshold classification (PROMOTE >= 0.35, DEMOTE < 0.12)
          mock_scores: Object.fromEntries(
            params.sections.map((s) => [
              s.id,
              s.heading_path.includes("Emergency Systems") ? 0.91 : s.heading_path.includes("Overview") ? 0.25 : 0.05,
            ]),
          ),
        },
        params.signal,
      );
      return { mode: scored.mode, results: scored.results };
    });

    const nodeCount = store.getSectionOutline("doc_alpha").length;
    assert.equal(shouldAutoTriggerJevSections({ sectionCount: nodeCount, docBytes: 8_000 }), true);

    const jevRead = await store.readNodeAsync({
      action: "JEV_SCORE_DOC_SECTIONS",
      doc_id: "doc_alpha",
      query_context: "What temperature triggers Safety Relief Valve V-9?",
    });

    assert.equal(jevRead.found, true);
    assert.ok(jevRead.receipt);
    assert.equal(jevRead.receipt.read_scope, "JEV_SECTION_SCORES");
    assert.match(jevRead.utf8_text, /action=PROMOTE \(jev_mock\)/);
    assert.match(jevRead.utf8_text, /Emergency Systems/);
    assert.equal(store.verifyReceipt(jevRead.receipt.receipt_id, "doc_alpha").valid, true);
  } finally {
    await m3Client.close();
    store.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[M4] Retrieval harness read_node JEV_SCORE_DOC_SECTIONS records JEV budget and aborts cleanly on AbortSignal", async () => {
  const { tmpDir, snapshotDir } = await createIndexedTempSnapshot();
  const store = new SqliteSpatialSnapshotStore(snapshotDir);
  const m3Client = new M3BridgeClient({ env: { AR_M3_MOCK_JEV: "1" } });

  const handlers = new Map<string, (...args: unknown[]) => Promise<unknown>>();
  const registeredTools = new Map<
    string,
    {
      name: string;
      execute: (
        toolCallId: string,
        params: Record<string, unknown>,
        signal?: AbortSignal,
      ) => Promise<{ content: Array<{ type: string; text: string }>; details: Record<string, unknown> }>;
    }
  >();
  let capturedRuntime: RetrievalHarnessRuntimeHandle | undefined;

  const mockPi = {
    on(eventName: string, handler: (...args: unknown[]) => Promise<unknown>) {
      handlers.set(eventName, handler);
    },
    registerTool(toolDef: { name: string; execute: (...args: unknown[]) => Promise<unknown> }) {
      registeredTools.set(toolDef.name, toolDef as never);
    },
    appendEntry() {},
  };

  try {
    const ext = createRetrievalHarnessExtension({
      flags: resolveHarnessFeatureFlags("V3_PLUS_VERIFIER"),
      store,
      m3Client,
      snapshotDir,
      onRuntimeCreated: (handle) => {
        capturedRuntime = handle;
      },
    });
    ext(mockPi as never);

    assert.ok(capturedRuntime);
    const readNodeTool = registeredTools.get("read_node");
    assert.ok(readNodeTool);

    assert.equal(capturedRuntime.budget.ledger.used_jev_calls, 0);
    const toolRes = await readNodeTool.execute("tc_jev_1", {
      action: "JEV_SCORE_DOC_SECTIONS",
      doc_id: "doc_alpha",
      query_context: "Emergency Valve V-9 threshold",
    });
    assert.equal(capturedRuntime.budget.ledger.used_jev_calls, 1);
    assert.match(toolRes.content[0]?.text ?? "", /JEV_SCORE_DOC_SECTIONS/);
    assert.match(toolRes.content[0]?.text ?? "", /jev_mock/);

    // Verify AbortSignal stops execution cleanly without mutating JEV budget further
    const ac = new AbortController();
    ac.abort(new Error("cancelled"));
    await assert.rejects(
      () =>
        readNodeTool.execute(
          "tc_jev_abort",
          {
            action: "JEV_SCORE_DOC_SECTIONS",
            doc_id: "doc_alpha",
            query_context: "Should abort",
          },
          ac.signal,
        ),
      /aborted|Abort/i,
    );
    assert.equal(capturedRuntime.budget.ledger.used_jev_calls, 1);

    const shutdown = handlers.get("session_shutdown");
    if (shutdown) {
      await shutdown();
    }
  } finally {
    await m3Client.close();
    store.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
