import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { resolveHarnessFeatureFlags, type NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import {
  BuiltinSafeComputeProvider,
  PythonSandboxComputeProvider,
} from "../src/harness/compute-provider.ts";
import { HarnessSessionContext } from "../src/harness/session-context.ts";
import { handleBeforeSettle } from "../src/harness/settle-verification-pipeline.ts";
import { RetrievalPrimitives } from "../src/primitives/retrieval-primitives.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

const SAMPLE_DOCS: NormalizedCorpusDoc[] = [
  {
    benchmark_id: "unit_prim",
    doc_id: "doc_alpha",
    source_uri: "runbooks/doc_alpha.md",
    doc_type: "MARKDOWN",
    title: "Gateway Failover Runbook",
    raw_utf8_text: [
      "# Overview",
      "The eu-central failover cluster promotes standby-b in 14 seconds.",
      "",
      "# Verification",
      "Confirm token_bucket_limit=2400 before draining primary-a.",
    ].join("\n"),
  },
  {
    benchmark_id: "unit_prim",
    doc_id: "doc_beta",
    source_uri: "notes/doc_beta.md",
    doc_type: "MARKDOWN",
    title: "Release Notes 2026-03",
    raw_utf8_text: [
      "# Latency Improvements",
      "TAAT sparse posting scans reduced p99 query latency from 19.1s to 1.13s.",
    ].join("\n"),
  },
];

test("[Step1.4-Primitives] Standalone RetrievalPrimitives works without Pi or Harness wiring", async () => {
  const store = new ByteExactSpatialStore(SAMPLE_DOCS, { corpusVersion: "snap_prim_unit" });
  const primitives = new RetrievalPrimitives({ store });

  const searchRes = await primitives.search({
    reason: "locate failover cluster and latency metrics",
    sub_queries: [
      {
        qi_id: "qi_1",
        target_slot_id: "?q1",
        qi_text: "failover standby-b p99 latency",
        conditions: [
          {
            condition_id: "c_failover",
            strictness_tier: "MODERATE",
            lexical_chunk_query: "failover cluster standby-b",
          },
          {
            condition_id: "c_latency",
            strictness_tier: "MODERATE",
            lexical_chunk_query: "TAAT sparse latency",
          },
        ],
      },
    ],
  });

  assert.ok(searchRes.hits.length >= 2);
  assert.ok(searchRes.retrieved_docids.includes("doc_alpha"));

  const preview = primitives.formatBatchPreview(searchRes);
  assert.match(preview.topDocsSummary, /\[Distinct Top Documents Summary \| unique_docs=/);
  assert.match(preview.topDocsSummary, /doc_alpha/);

  const card = await primitives.inspectDoc("doc_alpha");
  assert.equal(card.doc_id, "doc_alpha");
  assert.ok(card.card_text.length > 0, "inspectDoc should populate non-empty card_text");
  assert.ok(card.section_outline.length >= 1);
  assert.ok(card.read_result.receipt);

  const single = await primitives.readNode({
    action: "READ_SECTION_SUBTREE",
    doc_id: "doc_alpha",
    section_id: searchRes.hits.find((h) => h.doc_id === "doc_alpha")!.section_id,
  });
  assert.equal(single.found, true);
  assert.ok(single.receipt);
  assert.equal(primitives.verifyReceipt(single.receipt!.receipt_id, "doc_alpha").valid, true);

  const batch = await primitives.batchRead([
    {
      action: "READ_SECTION_SUBTREE",
      doc_id: "doc_alpha",
      section_id: searchRes.hits.find((h) => h.doc_id === "doc_alpha")!.section_id,
    },
    {
      action: "READ_SECTION_SUBTREE",
      doc_id: "doc_beta",
      section_id: searchRes.hits.find((h) => h.doc_id === "doc_beta")!.section_id,
    },
  ]);
  assert.equal(batch.length, 2);
  assert.equal(batch[0]!.doc_id, "doc_alpha");
  assert.equal(batch[1]!.doc_id, "doc_beta");
  assert.ok(primitives.getIssuedReceipts().length >= 3);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "prim-grep-"));
  try {
    const sampleFile = path.join(tmpDir, "config.txt");
    fs.writeFileSync(sampleFile, "header line\ntoken_bucket_limit=2400\ntail\n", "utf-8");
    const grepHits = await primitives.exactGrep({
      pattern: "token_bucket_limit=2400",
      scope: { dirs: [tmpDir] },
    });
    assert.ok(grepHits.length >= 1, "exactGrep should locate pattern in temp workspace");
    assert.equal(grepHits[0]!.line, 2);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[Step1.4-Compute] BuiltinSafeComputeProvider and PythonSandboxComputeProvider stay aligned with graceful fallback", async () => {
  const builtin = new BuiltinSafeComputeProvider();
  const pythonSandbox = new PythonSandboxComputeProvider();
  const brokenPython = new PythonSandboxComputeProvider({
    pythonExecutable: "/nonexistent/python-binary-for-test",
  });

  const cases = [
    {
      operation: "date_diff" as const,
      start_date: "2025-01-15",
      end_date: "2026-03-20",
      unit: "days" as const,
    },
    {
      operation: "date_offset" as const,
      base_date: "2024-01-31",
      delta: 1,
      unit: "months" as const,
    },
    {
      operation: "sort_events" as const,
      events: [
        { label: "Deploy B", date: "2026-02-10" },
        { label: "Deploy A", date: "2026-01-05" },
      ],
    },
    {
      operation: "eval_math" as const,
      expression: "round(sqrt(144) * 2.5 + 10 / 4)",
    },
  ];

  for (const input of cases) {
    const b = await builtin.execute(input);
    const p = await pythonSandbox.execute(input);
    const f = await brokenPython.execute(input);
    assert.equal(b.ok, true);
    assert.deepEqual(p.details, b.details);
    assert.equal(p.text, b.text);
    assert.deepEqual(f.details, b.details);
  }
});

test("[Step1.4-Policy] HarnessSessionContext policy.abstentionMode = 'best_effort' triggers settle repair without answerableOnly", async () => {
  const store = new ByteExactSpatialStore(SAMPLE_DOCS, { corpusVersion: "snap_policy_unit" });
  const hctx = new HarnessSessionContext({
    store,
    flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS"),
    policy: {
      abstentionMode: "best_effort",
      enableSlotGraphFsm: false,
      enablePreDeliveryEvaluator: false,
      enableCleanContextFinalizer: false,
    },
  });

  hctx.telemetry.searchTraces.push({
    turn_index: 1,
    reason: "initial search",
    sub_queries: [{ qi_id: "qi_1", target_slot_id: "?q1", qi_text: "failover" }],
    hit_doc_ids: ["doc_alpha"],
    hit_chunk_ids: ["doc_alpha::c0"],
    retrieved_count: 1,
    jev_reranked: false,
    total_candidates: 1,
    layer2_hits: 1,
    timing_ms: 1,
  });
  await hctx.primitives.readNode({
    action: "READ_CHUNK",
    doc_id: "doc_alpha",
  });

  const settleRes = await handleBeforeSettle(hctx, {
    outcome: "completed",
    context: {
      contextMessages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Based on inspection, \\boxed{Insufficient evidence}." }],
        },
      ],
    },
  });

  assert.equal(settleRes?.continue, true);
  assert.equal(settleRes?.entries?.[0]?.customType, "answerable-only-no-abstain-repair");
});
