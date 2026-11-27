/**
 * Unit tests for v1.1 Canonical Metadata badges, SQLite `kg_events` persistence,
 * `queryKgEvents` filtering, and legacy 6-table snapshot graceful fallback.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";
import type { ExtensionAPI, ToolDefinition } from "@mariozechner/pi-coding-agent";
import {
  createRetrievalHarnessExtension,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import { resolveHarnessFeatureFlags, type NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import type { LocalSpatialZvecBackend, MultiConditionSearchResult } from "../src/search/local-spatial-backend.ts";
import {
  ByteExactSpatialStore,
  extractMetadataLinkHints,
  extractStage1DocNavigationInfo,
} from "../src/storage/byte-tree-store.ts";
import {
  buildSpatialSnapshotFromJsonl,
  SNAPSHOT_SQLITE_TABLES,
  SqliteSpatialSnapshotStore,
} from "../src/storage/sqlite-spatial-snapshot.ts";

test("[v1.1] extractStage1DocNavigationInfo parses canonical_metadata_json badge even without stage1_meta_json", () => {
  const nav = extractStage1DocNavigationInfo({
    docId: "conv-26__session_1",
    nativeMetadata: {
      canonical_metadata_json: JSON.stringify({
        partition_key: "locomo::conv-26",
        source_type: "agent_session",
        container: "conv-26",
        created_date: "2023-05-08",
        participants: ["Caroline", "Melanie"],
        ref_ids: ["PR#42"],
      }),
    },
  });
  assert.ok(nav);
  assert.ok(nav.canonical_metadata);
  assert.equal(nav.canonical_metadata.source_type, "agent_session");
  assert.equal(nav.canonical_metadata.created_date, "2023-05-08");
  assert.deepEqual(nav.canonical_metadata.participants, ["Caroline", "Melanie"]);
  assert.equal(nav.canonical_metadata.badge_line, "date=2023-05-08 | actors=Caroline,Melanie | refs=PR#42");

  const prNav = extractStage1DocNavigationInfo({
    docId: "ActionGenie/github_com_salesforce_onForceX_pull_1",
    nativeMetadata: {
      canonical_metadata_json: JSON.stringify({
        source_type: "pr_issue",
        native_status: "merged",
        created_date: "2026-08-10",
        participants: ["Julia Davis", "Bob Garcia"],
        container: "ActionGenie",
        ref_ids: ["PR#1"],
      }),
    },
  });
  assert.equal(
    prNav?.canonical_metadata?.badge_line,
    "type=pr_issue | status=merged | date=2026-08-10 | actors=Julia Davis,Bob Garcia | container=ActionGenie | refs=PR#1",
  );
});

test("[v1.1] buildSpatialSnapshotFromJsonl persists kg_events & queryKgEvents filters cleanly", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "v11-kgevents-"));
  try {
    const jsonlPath = path.join(tmpDir, "corpus.jsonl");
    const snapshotsRoot = path.join(tmpDir, "snapshots");

    const docs: NormalizedCorpusDoc[] = [
      {
        benchmark_id: "locomo",
        doc_id: "conv-10__session_1",
        source_uri: "mem://conv-10__session_1",
        doc_type: "AI_CONVERSATION",
        title: "conv-10 Session 1",
        raw_utf8_text: "Caroline tried kiln firing and failed.\n",
        native_metadata: {
          canonical_metadata_json: JSON.stringify({
            partition_key: "locomo::conv-10",
            source_type: "agent_session",
            created_date: "2023-05-08",
            participants: ["Caroline"],
          }),
        },
      },
      {
        benchmark_id: "locomo",
        doc_id: "wiki_entity::locomo_conv_10_caroline_aaaaaa",
        source_uri: "w14://wiki_entity/caroline",
        doc_type: "MARKDOWN",
        title: "[Entity Wiki] Caroline",
        raw_utf8_text: "# Caroline\n\n## 2b. Known Dead Ends & Superseded Paths\n- failed firing\n",
        native_metadata: {
          doc_kind: "wiki_card",
          wiki_card_type: "entity_evolution",
          partition_key: "locomo::conv-10",
          linked_doc_ids_json: JSON.stringify(["conv-10__session_1"]),
          kg_events_json: JSON.stringify([
            {
              event_id: "ev_fail_1",
              partition_key: "locomo::conv-10",
              wiki_doc_id: "wiki_entity::locomo_conv_10_caroline_aaaaaa",
              entity_name: "Caroline",
              entity_type: "PERSON",
              iso_date: "2023-05-08",
              display_time: "8 May 2023",
              lifecycle_state: "ATTEMPT_FAILED",
              actor: "Caroline",
              summary: "Kiln firing failed due to clay crack",
              rationale: "moisture",
              source_doc_id: "conv-10__session_1",
              start_line: 1,
              end_line: 1,
              start_byte: 0,
              end_byte: 38,
            },
            {
              event_id: "ev_ok_2",
              partition_key: "locomo::conv-10",
              wiki_doc_id: "wiki_entity::locomo_conv_10_caroline_aaaaaa",
              entity_name: "Caroline",
              entity_type: "PERSON",
              iso_date: "2023-06-01",
              display_time: "1 June 2023",
              lifecycle_state: "COMPLETED_SUCCEEDED",
              actor: "Caroline",
              summary: "Switched to watercolor painting",
              rationale: "",
              source_doc_id: "conv-10__session_1",
              start_line: 1,
              end_line: 1,
              start_byte: 0,
              end_byte: 38,
            },
          ]),
        },
      },
    ];
    fs.writeFileSync(jsonlPath, docs.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");

    const built = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "locomo",
      jsonlPath,
      snapshotsRootDir: snapshotsRoot,
      updateCurrentSymlink: false,
    });
    assert.equal(built.manifest_valid, true);

    const store = new SqliteSpatialSnapshotStore(built.snapshot_dir, { readOnly: true });
    try {
      assert.deepEqual(store.listTables(), [...SNAPSHOT_SQLITE_TABLES].sort());
      const all = store.queryKgEvents({ entityQuery: "caroline" });
      assert.equal(all.length, 2);
      assert.equal(all[0]!.corpus_version, built.corpus_version);

      const failedOnly = store.queryKgEvents({ lifecycleState: "attempt_failed" });
      assert.equal(failedOnly.length, 1);
      assert.equal(failedOnly[0]!.event_id, "ev_fail_1");

      const dateBounded = store.queryKgEvents({ dateFrom: "2023-06-01" });
      assert.equal(dateBounded.length, 1);
      assert.equal(dateBounded[0]!.event_id, "ev_ok_2");

      const blockedByScope = store.queryKgEvents({
        allowedDocIds: new Set(["unrelated_doc"]),
      });
      assert.equal(blockedByScope.length, 0);
    } finally {
      store.close();
    }

    // Legacy 6-table snapshot without `kg_events` returns [] gracefully
    const dbRw = new DatabaseSync(built.sqlite_path);
    dbRw.exec("DROP TABLE kg_events;");
    dbRw.close();
    const legacyStore = new SqliteSpatialSnapshotStore(built.snapshot_dir, { readOnly: true });
    try {
      assert.deepEqual(legacyStore.queryKgEvents({ entityQuery: "caroline" }), []);
    } finally {
      legacyStore.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[v1.1] srch_1.md surfaces compact Meta badges and Wiki TimelineDigest in Section 1", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "locomo",
      doc_id: "conv-5__session_1",
      source_uri: "mem://conv-5__session_1",
      doc_type: "AI_CONVERSATION",
      title: "conv-5 Session 1",
      raw_utf8_text: "Alice painted a landscape with Mel.",
      native_metadata: {
        canonical_metadata_json: JSON.stringify({
          source_type: "agent_session",
          created_date: "2023-07-12",
          participants: ["Alice", "Mel"],
          container: "conv-5",
        }),
      },
    },
    {
      benchmark_id: "locomo",
      doc_id: "wiki_entity::locomo_conv_5_alice_123456",
      source_uri: "w14://wiki_entity/alice",
      doc_type: "MARKDOWN",
      title: "[Entity Wiki] Alice",
      raw_utf8_text: "# Alice\n\n> Nav lead\n\n## 1. Identity\n- Aliases: Alice\n",
      native_metadata: {
        doc_kind: "wiki_card",
        wiki_card_type: "entity_evolution",
        linked_doc_ids: ["conv-5__session_1"],
        kg_events_json: JSON.stringify([
          {
            event_id: "ev1",
            iso_date: "2023-07-12",
            lifecycle_state: "COMPLETED_SUCCEEDED",
            source_doc_id: "conv-5__session_1",
            summary: "Painted a landscape",
          },
          {
            event_id: "ev2",
            iso_date: "2023-08-01",
            lifecycle_state: "ATTEMPT_FAILED",
            source_doc_id: "conv-5__session_4",
            summary: "Pottery attempt cracked",
          },
        ]),
      },
    },
  ];
  const store = new ByteExactSpatialStore(docs);
  const handlers = new Map<string, Array<(...args: any[]) => Promise<any>>>();
  const tools = new Map<string, ToolDefinition<any, any>>();
  let runtime!: RetrievalHarnessRuntimeHandle;

  const fakeBackend = {
    async executeMultiConditionSearch(): Promise<MultiConditionSearchResult> {
      return {
        corpus_version: store.corpusVersion,
        lexical_profile: "adaptive_hybrid",
        hits: [
          {
            qi_ids: ["qi_0"],
            target_slot_ids: ["?q0"],
            matched_condition_id: "c_0",
            chunk_id: "conv-5__session_1::root::c_0",
            doc_id: "conv-5__session_1",
            doc_title: "conv-5 Session 1",
            section_id: "conv-5__session_1::root",
            heading_path: "conv-5 Session 1",
            byte_range: [0, Buffer.byteLength(docs[0]!.raw_utf8_text, "utf-8")],
            strictness_tier: "MODERATE",
            lexical_score: 12.3,
            norm_lexical_score: 1.0,
            rrf_score: 0.016,
            matched_anchors: ["landscape"],
            preview_snippet: docs[0]!.raw_utf8_text,
          },
        ],
        retrieved_docids: ["conv-5__session_1"],
        previewed_docids: ["conv-5__session_1"],
        section_outlines_by_doc: {},
        timing_ms: 2,
        jev_reranked: false,
        threshold_applied: false,
        qualified_candidates: 1,
        total_candidates: 1,
        layer2_hits: 0,
        matched_wiki_cards: [
          {
            doc_id: "wiki_entity::locomo_conv_5_alice_123456",
            doc_title: "[Entity Wiki] Alice",
            wiki_card_type: "entity_evolution",
            preview: "# Alice\n> Nav lead",
            linked_doc_ids: ["conv-5__session_1"],
            lexical_score: 8.5,
          },
        ],
      };
    },
    async close() {},
  } as unknown as LocalSpatialZvecBackend;

  const fakePi = {
    on(ev: string, fn: (...args: any[]) => Promise<any>) {
      const list = handlers.get(ev) ?? [];
      list.push(fn);
      handlers.set(ev, list);
      return () => {};
    },
    registerTool(tool: ToolDefinition<any, any>) {
      tools.set(tool.name, tool);
    },
    appendEntry() {},
  } as unknown as ExtensionAPI;

  const sandboxDir = fs.mkdtempSync(path.join(os.tmpdir(), "v11-srch-badge-"));
  try {
    createRetrievalHarnessExtension({
      flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS", {
        enable_revocable_controller: true,
        enable_lightweight_verifier: true,
        enable_entity_wiki_card: true,
      }),
      enableSlotGraphFsm: true,
      store,
      backend: fakeBackend,
      blindSandboxRoot: sandboxDir,
      backendOptions: { applyScoreThreshold: false, maxTotalHits: 10 },
      onRuntimeCreated: (h) => {
        runtime = h;
      },
    })(fakePi);

    const fakeCtx = {
      cwd: sandboxDir,
      signal: undefined,
      getContextUsage: () => ({ tokens: 500 }),
      isIdle: () => true,
    };

    const startHandler = handlers.get("before_agent_start")![0]!;
    await startHandler({ type: "before_agent_start", prompt: "What did Alice paint?", systemPrompt: "sys" }, fakeCtx);

    const searchTool = tools.get("bm25_search")!;
    await searchTool.execute(
      "call_1",
      {
        reason: "find landscape",
        queries: [{ qi_id: "qi_0", target_slot_ids: ["?q0"], intent: "landscape", anchor_terms: ["landscape"] }],
      },
      undefined,
      () => {},
      fakeCtx as any,
    );

    const srchPath = path.join(sandboxDir, "search_results", "srch_1.md");
    const srchTxt = fs.readFileSync(srchPath, "utf-8");
    assert.match(srchTxt, /Meta=\[date=2023-07-12 \| actors=Alice,Mel\]/);
    assert.match(
      srchTxt,
      /TimelineDigest: 2 events \(2023-07-12\.\.2023-08-01\) \| earliest=2023-07-12 \[conv-5__session_1\] \| latest=2023-08-01 \[conv-5__session_4\] \| dead_ends=1/,
    );
    assert.ok(runtime);
  } finally {
    fs.rmSync(sandboxDir, { recursive: true, force: true });
  }
});

test("[v1.1-R2] extractMetadataLinkHints prioritizes same-title thread/channel siblings ahead of hub maps", () => {
  const hints = extractMetadataLinkHints({
    docId: "LeadForce/20260327-0-cef87",
    docTitle: "[LeadForce | slack] planning-AIX",
    nativeMetadata: {
      out_links_json: JSON.stringify([
        { target_doc_id: "herb_map/LeadForce", target_title: "LeadForce Entity & Artifact Map" },
      ]),
      stage1_related_docs_json: JSON.stringify([
        {
          target_doc_id: "wiki_entity::herb_leadforce_aix",
          target_title: "[Entity Wiki] AIX",
          relation: "entity_wiki:AIX",
        },
        {
          target_doc_id: "LeadForce/20260327-1-37308",
          target_title: "[LeadForce | slack] planning-AIX",
          relation: "entity:AIX",
        },
        {
          target_doc_id: "LeadForce/20260327-2-0c729",
          target_title: "[LeadForce | slack] planning-AIX",
          relation: "entity:AIX",
        },
      ]),
    },
    limit: 4,
  });

  assert.equal(hints[0]?.doc_id, "LeadForce/20260327-1-37308");
  assert.equal(hints[0]?.reason, "same_thread_or_channel");
  assert.equal(hints[1]?.doc_id, "LeadForce/20260327-2-0c729");
  assert.equal(hints[1]?.reason, "same_thread_or_channel");
  assert.equal(hints[2]?.doc_id, "herb_map/LeadForce");
  assert.equal(hints[3]?.doc_id, "wiki_entity::herb_leadforce_aix");
});

test("[v1.1-R2] query_entity_ledger registers only when kg_events exist and enforces implicitDocIdScope", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "v11-r2-ledger-tool-"));
  try {
    const jsonlPath = path.join(tmpDir, "corpus.jsonl");
    const snapshotsRoot = path.join(tmpDir, "snapshots");
    const docs: NormalizedCorpusDoc[] = [
      {
        benchmark_id: "longmemeval_v1",
        doc_id: "sess_allowed",
        source_uri: "mem://sess_allowed",
        doc_type: "AI_CONVERSATION",
        title: "Session Allowed",
        raw_utf8_text: "User received snake plant.\n",
        native_metadata: {},
      },
      {
        benchmark_id: "longmemeval_v1",
        doc_id: "sess_other",
        source_uri: "mem://sess_other",
        doc_type: "AI_CONVERSATION",
        title: "Session Other",
        raw_utf8_text: "Other user plant.\n",
        native_metadata: {},
      },
      {
        benchmark_id: "longmemeval_v1",
        doc_id: "wiki_entity::lme_plant",
        source_uri: "w14://wiki_entity/plant",
        doc_type: "MARKDOWN",
        title: "[Entity Wiki] Plants",
        raw_utf8_text: "# Plants\n",
        native_metadata: {
          doc_kind: "wiki_card",
          wiki_card_type: "entity_evolution",
          kg_events_json: JSON.stringify([
            {
              event_id: "ev_allowed",
              partition_key: "lme_v1::q1",
              wiki_doc_id: "wiki_entity::lme_plant",
              entity_name: "User's snake plant",
              entity_type: "OBJECT",
              iso_date: "2023-04-01",
              display_time: "April 1",
              lifecycle_state: "CONFIRMED_FACT",
              actor: "User",
              summary: "Received snake plant from sister",
              source_doc_id: "sess_allowed",
              start_line: 1,
              end_line: 1,
            },
            {
              event_id: "ev_other",
              partition_key: "lme_v1::q2",
              wiki_doc_id: "wiki_entity::lme_plant_other",
              entity_name: "Other plant",
              entity_type: "OBJECT",
              iso_date: "2023-04-02",
              display_time: "April 2",
              lifecycle_state: "CONFIRMED_FACT",
              actor: "User",
              summary: "Secret other partition plant",
              source_doc_id: "sess_other",
              start_line: 1,
              end_line: 1,
            },
          ]),
        },
      },
    ];
    fs.writeFileSync(jsonlPath, docs.map((d) => JSON.stringify(d)).join("\n") + "\n", "utf-8");
    const built = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "longmemeval_v1",
      jsonlPath,
      snapshotsRootDir: snapshotsRoot,
      updateCurrentSymlink: false,
    });

    const storeWithEvents = new SqliteSpatialSnapshotStore(built.snapshot_dir, { readOnly: true });
    const storeNoEvents = new ByteExactSpatialStore(docs);
    const noopBackend = {
      async executeMultiConditionSearch(): Promise<MultiConditionSearchResult> {
        throw new Error("not used");
      },
      async close() {},
    } as unknown as LocalSpatialZvecBackend;

    const makeFakePi = (toolsMap: Map<string, ToolDefinition<any, any>>) =>
      ({
        on() {
          return () => {};
        },
        registerTool(t: ToolDefinition<any, any>) {
          toolsMap.set(t.name, t);
        },
        appendEntry() {},
      }) as unknown as ExtensionAPI;

    try {
      const toolsWith = new Map<string, ToolDefinition<any, any>>();
      let rtWith!: RetrievalHarnessRuntimeHandle;
      createRetrievalHarnessExtension({
        flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS"),
        store: storeWithEvents,
        backend: noopBackend,
        implicitDocIdScope: ["sess_allowed"],
        onRuntimeCreated: (h) => {
          rtWith = h;
        },
      })(makeFakePi(toolsWith));

      const ledgerTool = toolsWith.get("query_entity_ledger");
      assert.ok(ledgerTool);
      const res = await ledgerTool.execute(
        "tc_ledger",
        { entity_query: "plant" },
        undefined,
        () => {},
        {} as any,
      );
      const txt = (res.content[0] as { text?: string })?.text ?? "";
      assert.match(txt, /sess_allowed/);
      assert.doesNotMatch(txt, /sess_other/);
      assert.equal(rtWith.telemetry.queryEntityLedgerCalls, 1);

      const toolsWithout = new Map<string, ToolDefinition<any, any>>();
      createRetrievalHarnessExtension({
        flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS"),
        store: storeNoEvents,
        backend: noopBackend,
      })(makeFakePi(toolsWithout));
      assert.equal(toolsWithout.has("query_entity_ledger"), false);
    } finally {
      storeWithEvents.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
