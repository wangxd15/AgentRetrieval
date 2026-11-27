import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  CorpusSnapshotManifestSchema,
  type NormalizedCorpusDoc,
  validateContract,
} from "../src/contracts/core-schemas.ts";
import {
  ByteExactSpatialStore,
  indexDocumentToSpatialRecords,
} from "../src/storage/byte-tree-store.ts";
import {
  buildSpatialSnapshotFromJsonl,
  SNAPSHOT_SQLITE_TABLES,
  SqliteSpatialSnapshotStore,
} from "../src/storage/sqlite-spatial-snapshot.ts";

// ============================================================================
// Test 1: Cross-Section `prev_chunk_id` / `next_chunk_id` Null Boundary
// ============================================================================

test("[M1] Cross-section prev_chunk_id and next_chunk_id reset to null while intra-section neighbors merge cleanly", () => {
  const doc: NormalizedCorpusDoc = {
    benchmark_id: "w1_unit",
    doc_id: "DOC_CROSS_SECTION",
    source_uri: "mem://cross-section.md",
    doc_type: "MARKDOWN",
    title: "CrossSectionSpec",
    raw_utf8_text: [
      "## Section One",
      Array.from({ length: 10 }, (_, i) => `Section-1 line ${i + 1}: high-throughput 🚀 gateway telemetry stable.`).join("\n"),
      "",
      "## Section Two",
      Array.from({ length: 10 }, (_, i) => `Section-2 line ${i + 1}: completely distinct deployment checklist ✅ ok.`).join("\n"),
    ].join("\n"),
  };

  const store = new ByteExactSpatialStore([doc], { maxChunkBytes: 180, chunkOverlapBytes: 40 });
  const stored = store.getDocument(doc.doc_id)!;

  const sec1Node = [...stored.nodes.values()].find((n) => n.title === "Section One")!;
  const sec2Node = [...stored.nodes.values()].find((n) => n.title === "Section Two")!;
  const sec1Chunks = stored.chunks.filter((c) => c.chunk.section_id === sec1Node.node_id);
  const sec2Chunks = stored.chunks.filter((c) => c.chunk.section_id === sec2Node.node_id);

  assert.ok(sec1Chunks.length >= 2, "Expected Section One to span multiple chunks");
  assert.ok(sec2Chunks.length >= 2, "Expected Section Two to span multiple chunks");

  const sec1First = sec1Chunks[0]!.chunk;
  const sec1Last = sec1Chunks[sec1Chunks.length - 1]!.chunk;
  const sec2First = sec2Chunks[0]!.chunk;

  assert.equal(sec1First.spatial_links.prev_chunk_id, null);
  assert.equal(sec1First.spatial_links.next_chunk_id, sec1Chunks[1]!.chunk.chunk_id);
  assert.equal(sec1Last.spatial_links.next_chunk_id, null, "Last chunk of Section One must NOT link into Section Two");
  assert.equal(sec2First.spatial_links.prev_chunk_id, null, "First chunk of Section Two must NOT link back to Section One");

  // READ_MERGED_NEIGHBORS on Section One's last chunk merges ONLY within Section One and never bleeds into Section Two
  const merged = store.readNode({
    action: "READ_MERGED_NEIGHBORS",
    doc_id: doc.doc_id,
    chunk_id: sec1Last.chunk_id,
  });
  assert.equal(merged.found, true);
  assert.equal(merged.utf8_text.includes("Section-2"), false, "Cross-section neighbor bleed must not occur");
  assert.equal(merged.utf8_text.includes("\ufffd"), false);
  assert.equal(merged.receipt?.actual_read_ranges.length, 1, "Intra-section overlapping ranges coalesce to 1 interval");

  // READ_NEXT_CHUNK on section boundary stays safely on anchor chunk without crossing into Section Two
  const nextAtBoundary = store.readNode({
    action: "READ_NEXT_CHUNK",
    doc_id: doc.doc_id,
    chunk_id: sec1Last.chunk_id,
  });
  assert.equal(nextAtBoundary.found, true);
  assert.equal(nextAtBoundary.utf8_text.includes("Section-2"), false);
});

// ============================================================================
// Test 2: Markdown YAML Frontmatter & Fenced Code Heading Guard
// ============================================================================

test("[M1] Markdown parser strips YAML frontmatter into metadata without shifting byte offsets and ignores headings inside fenced code blocks", () => {
  const mdText = [
    "---",
    "owner: team-gateway",
    'env: "prod"',
    "version: 2",
    "---",
    "# Architecture Overview",
    "Primary proxy uses lock-free queues.",
    "",
    "```python",
    "# Not a markdown heading inside python fence",
    "def check_health():",
    "    return True",
    "```",
    "",
    "~~~bash",
    "## Not a markdown heading inside tilde fence",
    "echo ok",
    "~~~",
    "",
    "## Active Rollout",
    "Live traffic shifts to Envoy edge proxies.",
  ].join("\n");

  const doc: NormalizedCorpusDoc = {
    benchmark_id: "w1_unit",
    doc_id: "DOC_MD_FRONTMATTER",
    source_uri: "mem://frontmatter.md",
    doc_type: "MARKDOWN",
    title: "GatewayArchDoc",
    native_metadata: { region: "us-west" },
    raw_utf8_text: mdText,
  };

  const indexed = indexDocumentToSpatialRecords(doc, { maxChunkBytes: 220, chunkOverlapBytes: 32 });
  const rootNode = indexed.nodes.get(indexed.rootNodeId)!;
  assert.equal(rootNode.metadata.owner, "team-gateway");
  assert.equal(rootNode.metadata.env, "prod");
  assert.equal(rootNode.metadata.region, "us-west");

  const nodeTitles = indexed.orderedNodeIds.map((id) => indexed.nodes.get(id)!.title);
  assert.equal(
    nodeTitles.some((t) => t.includes("Not a markdown heading")),
    false,
    "Headings inside ``` or ~~~ fenced code blocks must be ignored",
  );
  assert.ok(nodeTitles.includes("Architecture Overview"));
  assert.ok(nodeTitles.includes("Active Rollout"));

  // YAML frontmatter excluded from root self_intro_byte_range & chunk text while full_subtree_byte_range remains [0, len)
  assert.deepEqual(rootNode.full_subtree_byte_range, [0, indexed.rawBuffer.length]);
  for (const entry of indexed.chunks) {
    assert.equal(entry.chunk.raw_utf8_text.startsWith("---\nowner:"), false);
    const [s, e] = entry.chunk.byte_range;
    assert.equal(entry.chunk.raw_utf8_text, indexed.rawBuffer.subarray(s, e).toString("utf-8"));
  }
});

// ============================================================================
// Test 3: `JSON_DOC` & `FLAT_TEXT` Parsers, `source_byte_map_json` & Pure `termStats`
// ============================================================================

test("[M1] JSON_DOC and FLAT_TEXT parsers preserve byte-exact slices, emit source_byte_map_json, and keep termStats pure-body", () => {
  const jsonPayload = JSON.stringify(
    {
      service: "orin-gateway",
      note: 'supports "quoted" & 中文 🚀 telemetry',
      limits: { max_qps: 12000, timeout_ms: 2500 },
    },
    null,
    2,
  );

  const jsonDoc: NormalizedCorpusDoc = {
    benchmark_id: "w1_unit",
    doc_id: "DOC_JSON_CONFIG",
    source_uri: "mem://config.json",
    doc_type: "JSON_DOC",
    title: "GatewayConfigJson",
    raw_utf8_text: jsonPayload,
  };

  const indexedJson = indexDocumentToSpatialRecords(jsonDoc, { maxChunkBytes: 512, chunkOverlapBytes: 64 });
  const jsonRoot = indexedJson.nodes.get(indexedJson.rootNodeId)!;
  assert.equal(typeof jsonRoot.metadata.source_byte_map_json, "string");

  const byteMap = JSON.parse(String(jsonRoot.metadata.source_byte_map_json)) as Array<{
    node_id: string;
    key: string;
    entry_bytes: [number, number];
    value_bytes: [number, number];
  }>;
  assert.deepEqual(
    byteMap.map((m) => m.key),
    ["service", "note", "limits"],
  );

  for (const entry of byteMap) {
    const valSlice = indexedJson.rawBuffer.subarray(entry.value_bytes[0], entry.value_bytes[1]).toString("utf-8");
    const parsedVal = JSON.parse(valSlice);
    if (entry.key === "service") assert.equal(parsedVal, "orin-gateway");
    if (entry.key === "note") assert.equal(parsedVal, 'supports "quoted" & 中文 🚀 telemetry');
    if (entry.key === "limits") assert.deepEqual(parsedVal, { max_qps: 12000, timeout_ms: 2500 });

    const node = indexedJson.nodes.get(entry.node_id);
    assert.ok(node);
    assert.equal(node.node_type, "SECTION");
    assert.equal(typeof node.metadata.source_byte_map_json, "string");
  }
  for (const chunkEntry of indexedJson.chunks) {
    const [s, e] = chunkEntry.chunk.byte_range;
    assert.equal(chunkEntry.chunk.raw_utf8_text, indexedJson.rawBuffer.subarray(s, e).toString("utf-8"));
  }

  // Invalid JSON falls back cleanly without throwing
  const invalidJsonDoc: NormalizedCorpusDoc = {
    benchmark_id: "w1_unit",
    doc_id: "DOC_JSON_BROKEN",
    source_uri: "mem://broken.json",
    doc_type: "JSON_DOC",
    title: "BrokenJsonFallback",
    raw_utf8_text: '{"unterminated": true',
  };
  const fallbackIndexed = indexDocumentToSpatialRecords(invalidJsonDoc);
  assert.equal(fallbackIndexed.orderedNodeIds.length, 1);
  assert.equal(fallbackIndexed.chunks[0]!.chunk.raw_utf8_text, '{"unterminated": true');

  // FLAT_TEXT: paragraph/sentence splits + pure-body termStats excluding doc title
  const flatDoc: NormalizedCorpusDoc = {
    benchmark_id: "w1_unit",
    doc_id: "DOC_FLAT_PROSE",
    source_uri: "mem://prose.txt",
    doc_type: "FLAT_TEXT",
    title: "UniqueFlatDocTitleSentinel",
    raw_utf8_text: [
      "First paragraph discusses distributed cache warmup across clusters.Latency remained under ten milliseconds.",
      "Second paragraph covers failure recovery。\nThird sentence verifies 🚀 UTF-8 slicing remains completely intact.",
      "Fourth paragraph repeats normal verification telemetry across standby nodes to trigger clean chunking.",
    ].join("\n\n"),
  };
  const flatIndexed = indexDocumentToSpatialRecords(flatDoc, { maxChunkBytes: 150, chunkOverlapBytes: 24 });
  assert.ok(flatIndexed.chunks.length >= 2);
  for (const c of flatIndexed.chunks) {
    const [s, e] = c.chunk.byte_range;
    assert.equal(c.chunk.raw_utf8_text, flatIndexed.rawBuffer.subarray(s, e).toString("utf-8"));
    assert.equal(c.chunk.raw_utf8_text.includes("\ufffd"), false);
    assert.equal(c.termStats.has("uniqueflatdoctitlesentinel"), false);
  }
});

// ============================================================================
// Test 4: `AI_CONVERSATION` Derived `QA_TURN_PAIR` Nodes & `epistemic_hint` Priority
// ============================================================================

test("[M1] AI_CONVERSATION parser builds derived QA_TURN_PAIR nodes and prioritizes TOOL_ERROR_OR_ROLLBACK over PROPOSAL_ONLY", () => {
  const convDoc: NormalizedCorpusDoc = {
    benchmark_id: "w1_unit",
    doc_id: "DOC_CONV_PRIORITY",
    source_uri: "mem://chat.json",
    doc_type: "AI_CONVERSATION",
    title: "IncidentChatSession",
    conversation_lineage: [
      {
        msg_id: "m1",
        parent_msg_id: null,
        role: "user",
        epistemic_hint: "USER_QUERY",
        raw_utf8_text: "What happened to Canary Deployment #9?",
      },
      {
        msg_id: "m2",
        parent_msg_id: "m1",
        role: "assistant",
        epistemic_hint: "PROPOSAL_ONLY",
        raw_utf8_text: "Proposal: maybe keep Canary #9 running overnight?",
      },
      {
        msg_id: "m3",
        parent_msg_id: "m2",
        role: "tool_result",
        tool_call_id: "tc_deploy_9",
        tool_status: "error",
        raw_utf8_text: "Deploy probe timed out; automatic rollback restored v1.8.",
      },
      {
        msg_id: "m4",
        parent_msg_id: "m3",
        role: "user",
        epistemic_hint: "USER_QUERY",
        raw_utf8_text: "Confirm which version serves prod now.",
      },
      {
        msg_id: "m5",
        parent_msg_id: "m4",
        role: "assistant",
        epistemic_hint: "CONFIRMED_FACT",
        raw_utf8_text: "Production currently serves v1.8 with zero errors.",
      },
    ],
    raw_utf8_text: [
      "[user] What happened to Canary Deployment #9?",
      "[assistant] Proposal: maybe keep Canary #9 running overnight?",
      "[tool_result error] Deploy probe timed out; automatic rollback restored v1.8.",
      "[user] Confirm which version serves prod now.",
      "[assistant] Production currently serves v1.8 with zero errors.",
    ].join("\n"),
  };

  const indexed = indexDocumentToSpatialRecords(convDoc, { maxChunkBytes: 3_200, chunkOverlapBytes: 240 });
  const qaNodes = indexed.orderedNodeIds
    .map((id) => indexed.nodes.get(id)!)
    .filter((n) => n.node_type === "QA_TURN_PAIR");

  assert.equal(qaNodes.length, 2, "Expected 2 derived QA_TURN_PAIR nodes for 2 user turns");
  for (const qa of qaNodes) {
    assert.equal(qa.is_derived, true);
  }

  const turn1Chunks = indexed.chunks.filter((c) => c.chunk.section_id === qaNodes[0]!.node_id);
  const turn2Chunks = indexed.chunks.filter((c) => c.chunk.section_id === qaNodes[1]!.node_id);
  assert.equal(turn1Chunks.length, 1);
  assert.equal(turn2Chunks.length, 1);

  assert.equal(
    turn1Chunks[0]!.chunk.epistemic_hint,
    "TOOL_ERROR_OR_ROLLBACK",
    "tool_status=error must outrank PROPOSAL_ONLY and USER_QUERY within the same chunk",
  );
  assert.equal(
    turn2Chunks[0]!.chunk.epistemic_hint,
    "CONFIRMED_FACT",
    "CONFIRMED_FACT must outrank USER_QUERY within Turn 2",
  );
  assert.equal(turn1Chunks[0]!.chunk.spatial_links.next_chunk_id, null);
  assert.equal(turn2Chunks[0]!.chunk.spatial_links.prev_chunk_id, null);
});

// ============================================================================
// Test 5: 6-Table SQLite WAL Snapshot, `raw_utf8.bin` Pread & `corpus_version` Isolation
// ============================================================================

test("[M1] SqliteSpatialSnapshotStore 6-table WAL snapshot, raw_utf8.bin pread, ReadReceipt audit persistence, and corpus_version isolation", async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "w1-sqlite-snap-"));
  try {
    const sampleDocs: NormalizedCorpusDoc[] = [
      {
        benchmark_id: "w1_smoke",
        doc_id: "DOC_SQL_MD",
        source_uri: "mem://sql.md",
        doc_type: "MARKDOWN",
        title: "SqliteMarkdown",
        raw_utf8_text: [
          "---",
          "tier: gold",
          "---",
          "## Intro Section",
          "Alpha intro 🚀 UTF-8 text.",
          "### Sub Detail",
          "Sub detail hidden behind intro.",
        ].join("\n"),
      },
      {
        benchmark_id: "w1_smoke",
        doc_id: "DOC_SQL_JSON",
        source_uri: "mem://sql.json",
        doc_type: "JSON_DOC",
        title: "SqliteJson",
        raw_utf8_text: JSON.stringify({ engine: "sqlite-wal", latency_ms: 4 }, null, 2),
      },
      {
        benchmark_id: "w1_smoke",
        doc_id: "DOC_SQL_FLAT",
        source_uri: "mem://sql.txt",
        doc_type: "FLAT_TEXT",
        title: "SqliteFlat",
        raw_utf8_text: "Plain paragraph one.\n\nPlain paragraph two with 中文字符 and telemetry.",
      },
      {
        benchmark_id: "w1_smoke",
        doc_id: "DOC_SQL_CONV",
        source_uri: "mem://sql-chat.json",
        doc_type: "AI_CONVERSATION",
        title: "SqliteConv",
        conversation_lineage: [
          { msg_id: "u1", parent_msg_id: null, role: "user", epistemic_hint: "USER_QUERY", raw_utf8_text: "Status?" },
          { msg_id: "a1", parent_msg_id: "u1", role: "assistant", epistemic_hint: "CONFIRMED_FACT", raw_utf8_text: "All green." },
        ],
        raw_utf8_text: "[user] Status?\n[assistant] All green.",
      },
    ];

    const jsonlPath = path.join(tmpRoot, "corpus.normalized.jsonl");
    fs.writeFileSync(jsonlPath, sampleDocs.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");

    const snapshotsRoot = path.join(tmpRoot, "snapshots");
    const built = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "w1_smoke",
      jsonlPath,
      snapshotsRootDir: snapshotsRoot,
      maxChunkBytes: 240,
      chunkOverlapBytes: 32,
    });

    assert.equal(built.manifest_valid, true);
    assert.equal(built.doc_count, 4);
    assert.equal(validateContract(CorpusSnapshotManifestSchema, built.manifest), true);

    const currentSymlink = path.join(snapshotsRoot, "w1_smoke", "current");
    assert.equal(fs.realpathSync(currentSymlink), built.snapshot_dir);

    const store1 = new SqliteSpatialSnapshotStore(currentSymlink);
    let receiptId = "";
    let citedChunkId = "";
    let citedSectionId = "";
    let citedRange: [number, number] = [0, 1];

    try {
      assert.equal(store1.getJournalMode().toLowerCase(), "wal");
      assert.deepEqual(store1.listTables(), [...SNAPSHOT_SQLITE_TABLES].sort());

      const subNode = store1.getDocNodes("DOC_SQL_MD").find((n) => n.title === "Sub Detail")!;
      assert.ok(subNode);
      citedSectionId = subNode.node_id;
      citedChunkId = subNode.child_chunk_ids[0]!;

      const chunkObj = store1.getChunk(citedChunkId)!;
      assert.equal(
        chunkObj.raw_utf8_text,
        Buffer.from(sampleDocs[0]!.raw_utf8_text, "utf-8")
          .subarray(chunkObj.byte_range[0], chunkObj.byte_range[1])
          .toString("utf-8"),
      );
      citedRange = chunkObj.byte_range;

      const stats = store1.getChunkTermStats(citedChunkId)!;
      assert.ok(stats.body_token_length > 0 && stats.unique_term_count > 0);
      assert.equal("sqlitemarkdown" in stats.term_freqs, false);

      const insertedMentions = store1.insertEntityMentions([
        {
          doc_id: "DOC_SQL_MD",
          chunk_id: citedChunkId,
          entity_text: "Alpha",
          entity_label: "PRODUCT",
          start_byte: chunkObj.byte_range[0],
          end_byte: Math.min(chunkObj.byte_range[1], chunkObj.byte_range[0] + 5),
          confidence: 0.92,
          source_engine: "gliner2",
        },
      ]);
      assert.equal(insertedMentions, 1);

      const readRes = store1.readNode({
        action: "READ_CHUNK",
        doc_id: "DOC_SQL_MD",
        chunk_id: citedChunkId,
      });
      assert.equal(readRes.found, true);
      assert.equal(readRes.utf8_text, chunkObj.raw_utf8_text);
      assert.ok(readRes.receipt);
      receiptId = readRes.receipt.receipt_id;

      // SELF intro excludes child subsection, SUBTREE includes child subsection, JEV scores sections, and BOUNDED_WINDOW reads JSON bytes
      const introNode = store1.getDocNodes("DOC_SQL_MD").find((n) => n.title === "Intro Section")!;
      const selfRead = store1.readNode({
        action: "READ_SECTION_SELF",
        doc_id: "DOC_SQL_MD",
        section_id: introNode.node_id,
      });
      assert.equal(selfRead.utf8_text.includes("hidden behind intro"), false);
      assert.deepEqual(selfRead.receipt?.unread_child_section_ids, [subNode.node_id]);

      const subtreeRead = store1.readNode({
        action: "READ_SECTION_SUBTREE",
        doc_id: "DOC_SQL_MD",
        section_id: introNode.node_id,
      });
      assert.equal(subtreeRead.utf8_text.includes("hidden behind intro"), true);

      const jevRead = store1.readNode({
        action: "JEV_SCORE_DOC_SECTIONS",
        doc_id: "DOC_SQL_MD",
        query_context: "Sub detail hidden",
      });
      assert.equal(jevRead.receipt?.read_scope, "JEV_SECTION_SCORES");

      const winRead = store1.readByteWindow("DOC_SQL_JSON", 1, 32);
      assert.equal(winRead.found, true);
      assert.equal(winRead.truncated, true);
      assert.ok(winRead.text && winRead.text.includes("sqlite-wal"));
      assert.equal(
        winRead.text,
        Buffer.from(sampleDocs[1]!.raw_utf8_text, "utf-8").subarray(0, 32).toString("utf-8"),
      );
    } finally {
      store1.close();
    }

    // Reopen persisted DB and confirm audit table validates issued receipts & byte-citation pointers
    const store2 = new SqliteSpatialSnapshotStore(currentSymlink);
    try {
      assert.equal(store2.verifyReceipt(receiptId, "DOC_SQL_MD").valid, true);
      assert.equal(
        store2.verifyByteCitationPointer({
          doc_id: "DOC_SQL_MD",
          section_id: citedSectionId,
          chunk_id: citedChunkId,
          start_byte: citedRange[0],
          end_byte: citedRange[1],
        }).valid,
        true,
      );
    } finally {
      store2.close();
    }

    // Corpus version isolation: a session pinned to a different corpus_version rejects old receipts & pointers
    const storeIsolated = new SqliteSpatialSnapshotStore(currentSymlink, {
      expectedCorpusVersion: "snap_other_version_isolated",
    });
    try {
      const receiptCheck = storeIsolated.verifyReceipt(receiptId, "DOC_SQL_MD");
      assert.equal(receiptCheck.valid, false);
      assert.match(receiptCheck.reason ?? "", /mismatches active/);

      const ptrCheck = storeIsolated.verifyByteCitationPointer({
        doc_id: "DOC_SQL_MD",
        section_id: citedSectionId,
        chunk_id: citedChunkId,
        start_byte: citedRange[0],
        end_byte: citedRange[1],
      });
      assert.equal(ptrCheck.valid, false);
    } finally {
      storeIsolated.close();
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
