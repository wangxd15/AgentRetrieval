/**
 * W14 M2 Unit Tests:
 * 1. Default `inlineSearchPreviewHits === 0` (even for <= 2 hits) writes dual-section
 *    `search_results/srch_<N>.md` (Section 1: Entity Wiki leads; Section 2: Ranked Raw Hits)
 *    with exact line-range TOC manifest and 0 inline `PreviewWindow:` blocks.
 * 2. SandboxReadJail allows reading `search_results/srch_1.md` inside nested sandboxes while
 *    still blocking `.env` / host escapes, and increments `telemetry.searchBufferReads`.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { ExtensionAPI, ToolDefinition } from "@mariozechner/pi-coding-agent";
import {
  createRetrievalHarnessExtension,
  enforceSandboxReadJail,
  type RetrievalHarnessRuntimeHandle,
} from "../.pi/extensions/retrieval-harness.ts";
import { resolveHarnessFeatureFlags, type NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import { compactContextMessages, RevocableBeliefLedger } from "../src/harness/state-and-compaction.ts";
import type { LocalSpatialZvecBackend, MultiConditionSearchResult } from "../src/search/local-spatial-backend.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

test("[W14.M2.1] Default inlineSearchPreviewHits=0 writes dual-section srch_1.md, omits inline chunks, and tracks searchBufferReads", async () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "herb",
      doc_id: "PF/pr18",
      source_uri: "herb://pf_pr18",
      doc_type: "MARKDOWN",
      title: "ProposalForce PR 18",
      raw_utf8_text: "PR#18 adds webhook retry queue for ProposalForce notifications.",
    },
    {
      benchmark_id: "herb",
      doc_id: "PF/slack_1",
      source_uri: "herb://pf_slack_1",
      doc_type: "MARKDOWN",
      title: "Slack ops-ProposalForce",
      raw_utf8_text: "We rolled back PR#18 queue after duplicate delivery alerts.",
    },
    {
      benchmark_id: "herb",
      doc_id: "wiki_entity::pf_pr18",
      source_uri: "wiki://herb/pf_pr18",
      doc_type: "MARKDOWN",
      title: "[Entity Wiki] ProposalForce PR #18",
      raw_utf8_text: "Timeline: PR#18 merged then rolled back.",
      native_metadata: {
        doc_kind: "wiki_card",
        wiki_card_type: "entity_evolution",
        linked_doc_ids: ["PF/pr18", "PF/slack_1"],
      },
    },
  ];

  const store = new ByteExactSpatialStore(docs);
  const handlers = new Map<string, Array<(...args: any[]) => Promise<any>>>();
  const tools = new Map<string, ToolDefinition<any, any>>();
  let runtime!: RetrievalHarnessRuntimeHandle;

  const fakeBackend = {
    async executeMultiConditionSearch(): Promise<MultiConditionSearchResult> {
      const hits = docs.slice(0, 2).map((d, idx) => ({
        qi_ids: ["qi_0"],
        target_slot_ids: ["?q0"],
        matched_condition_id: "c_0",
        chunk_id: `${d.doc_id}::root::c_0`,
        doc_id: d.doc_id,
        doc_title: d.title,
        section_id: `${d.doc_id}::root`,
        heading_path: d.title,
        byte_range: [0, Buffer.byteLength(d.raw_utf8_text, "utf-8")] as [number, number],
        strictness_tier: "MODERATE" as const,
        lexical_score: 10 - idx,
        norm_lexical_score: idx === 0 ? 1 : 0.9,
        jev_score: idx === 0 ? 0.85 : 0.72,
        rrf_score: 0.016 - idx * 0.002,
        matched_anchors: ["pr#18"],
        preview_snippet: d.raw_utf8_text,
      }));
      return {
        corpus_version: store.corpusVersion,
        lexical_profile: "adaptive_hybrid",
        hits,
        retrieved_docids: hits.map((h) => h.doc_id),
        previewed_docids: hits.map((h) => h.doc_id),
        section_outlines_by_doc: {},
        timing_ms: 4,
        jev_reranked: true,
        threshold_applied: false,
        qualified_candidates: 2,
        total_candidates: 2,
        layer2_hits: 0,
        matched_wiki_cards: [
          {
            doc_id: "wiki_entity::pf_pr18",
            doc_title: "[Entity Wiki] ProposalForce PR #18",
            wiki_card_type: "entity_evolution",
            preview: "Line 1: Merged for webhook queue.\nLine 2: Alerts detected.\nLine 3: Rolled back.",
            linked_doc_ids: ["PF/pr18", "PF/slack_1"],
            lexical_score: 9.1,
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

  // Nest sandbox under a folder named "agentretrival-sim" to also verify relInsideSandbox check
  const outerTmp = fs.mkdtempSync(path.join(os.tmpdir(), "agentretrival-sim-"));
  const sandboxDir = path.join(outerTmp, "ws_task_1");
  fs.mkdirSync(sandboxDir, { recursive: true });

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
    backendOptions: { applyScoreThreshold: false, maxTotalHits: 25, jevTopK: 30 },
    onRuntimeCreated: (h) => {
      runtime = h;
    },
  })(fakePi);

  const fakeCtx = {
    cwd: sandboxDir,
    signal: undefined,
    getContextUsage: () => ({ tokens: 800 }),
    isIdle: () => true,
  };

  try {
    const startHandler = handlers.get("before_agent_start")![0]!;
    const started = await startHandler(
      { type: "before_agent_start", prompt: "What happened to PR#18?", systemPrompt: "sys" },
      fakeCtx,
    );
    assert.match(String(started?.systemPrompt ?? ""), /Pure File-Based Progressive Disclosure/);

    const bm25Tool = tools.get("bm25_search")!;
    const searchRes = await bm25Tool.execute(
      "tc_m2_s1",
      {
        reason: "Find ProposalForce PR 18",
        sub_queries: [
          {
            qi_id: "qi_0",
            target_slot_id: "?q0",
            qi_text: "ProposalForce PR 18",
            conditions: [{ condition_id: "c_0", strictness_tier: "MODERATE", lexical_chunk_query: "PR 18" }],
          },
        ],
      },
      undefined,
      undefined,
      fakeCtx as any,
    );

    const outTxt = (searchRes.content[0] as { text: string }).text;
    assert.equal(outTxt.includes("PreviewWindow:"), false, "Pure file disclosure must omit inline previews");
    assert.equal(outTxt.includes("[Distinct Top Documents Summary"), false);
    assert.match(outTxt, /file=search_results\/srch_1\.md/);
    assert.match(outTxt, /\[Search File Manifest — Read On Demand via `read` Tool\]/);
    assert.match(outTxt, /\[Next Action Hook \(grep -> read -> read_node\)\]/);
    assert.match(outTxt, /read\(path="search_results\/srch_1\.md", offset=1, limit=180\)/);
    assert.match(outTxt, /W1: wiki_entity::pf_pr18/);

    const srchPath = path.join(sandboxDir, "search_results", "srch_1.md");
    assert.equal(fs.existsSync(srchPath), true, "Must write srch_1.md even when hits <= 2");
    const srchText = fs.readFileSync(srchPath, "utf-8");
    const srchLines = srchText.split("\n");

    const sec1Match = /Section 1 \(Lines (\d+)-(\d+)\)/.exec(outTxt);
    const sec2Match = /Section 2 \(Lines (\d+)-(\d+)\)/.exec(outTxt);
    assert.ok(sec1Match && sec2Match);
    const s1Line = Number(sec1Match[1]);
    const s2Line = Number(sec2Match[1]);
    assert.match(srchLines[s1Line - 1] ?? "", /^## 1\. Entity Wiki & Disambiguation Navigation Leads/);
    assert.match(srchLines[s2Line - 1] ?? "", /^## 2\. Ranked Raw Documents \/ Conversations/);
    assert.equal(srchLines.length, Number(sec2Match[2]));
    assert.equal(srchLines.some((l) => l.includes("Distinct Candidate Documents Overview:")), true);
    assert.equal(srchLines.some((l) => l.includes("- D1 (best=#1): doc=PF/pr18")), true);
    assert.equal(srchLines.some((l) => l.includes("### W1. doc=wiki_entity::pf_pr18")), true);
    assert.equal(srchLines.some((l) => l.startsWith("#1 [")), true);
    assert.equal(srchLines.some((l) => l.startsWith("#2 [")), true);
    assert.equal(srchLines.some((l) => l.includes("PreviewWindow:")), true);

    for (const forbidden of ["jev=", "rrf=", "lex=", "lex_ratio=", "strong_hits="]) {
      assert.equal(outTxt.includes(forbidden), false, `Manifest must omit score token '${forbidden}'`);
      assert.equal(srchText.includes(forbidden), false, `srch_1.md must omit score token '${forbidden}'`);
    }

    assert.equal(enforceSandboxReadJail("search_results/srch_1.md", sandboxDir, sandboxDir).allowed, true);
    assert.equal(enforceSandboxReadJail("../../.env", sandboxDir, sandboxDir).allowed, false);

    const toolCallHandlers = handlers.get("tool_call") ?? [];
    for (const h of toolCallHandlers) {
      const gate = await h(
        { toolName: "read", input: { path: "search_results/srch_1.md", offset: 1, limit: 180 } },
        fakeCtx,
      );
      assert.equal(gate, undefined);
    }
    assert.equal(runtime.telemetry.searchBufferReads, 1);
    assert.deepEqual(runtime.telemetry.searchBufferReadPaths, ["search_results/srch_1.md"]);
    assert.equal(runtime.telemetry.matchedWikiCardsSurfaced, 1);

    // Verify stale search_results/srch_1.md `read` result in head folds cleanly
    const compLedger = new RevocableBeliefLedger();
    const compacted = compactContextMessages(
      [
        {
          role: "toolResult",
          toolCallId: "tc_old_read",
          toolName: "read",
          content: [{ type: "text", text: srchText }],
          isError: false,
          timestamp: 1,
        } as any,
        { role: "user", content: "recent", timestamp: 2 } as any,
      ],
      compLedger,
      { preserveRecentMessages: 1, enableJevPruning: true, enableSkillFolding: true },
    );
    assert.match(String((compacted[0] as any).content[0].text), /Stale Search File Read Folded/);
  } finally {
    runtime.spillDir.cleanup();
    fs.rmSync(outerTmp, { recursive: true, force: true });
  }
});

test("[Stage1-512K] Full candidate overview lists all >15 distinct docs with source_type & chunks and strictly omits numeric scores", async () => {
  const docs: NormalizedCorpusDoc[] = Array.from({ length: 20 }, (_, i) => ({
    benchmark_id: "enterpriserag_bench",
    doc_id: `doc_${i + 1}`,
    source_uri: `erb://doc_${i + 1}`,
    doc_type: "MARKDOWN",
    title: `Corporate Document #${i + 1}`,
    raw_utf8_text: `Body content for corporate document ${i + 1} regarding policy.`,
    native_metadata: {
      source_type: i === 19 ? "confluence" : "gmail",
    },
  }));
  const store = new ByteExactSpatialStore(docs);
  const handlers = new Map<string, Array<(...args: any[]) => Promise<any>>>();
  const tools = new Map<string, ToolDefinition<any, any>>();

  const fakeBackend = {
    async executeMultiConditionSearch(): Promise<MultiConditionSearchResult> {
      const hits = [
        ...docs.map((d, idx) => ({
          qi_ids: ["qi_0"],
          target_slot_ids: ["?q0"],
          matched_condition_id: "c_0",
          chunk_id: `${d.doc_id}::root::c_0`,
          doc_id: d.doc_id,
          doc_title: d.title,
          section_id: `${d.doc_id}::root`,
          heading_path: d.title,
          byte_range: [0, Buffer.byteLength(d.raw_utf8_text, "utf-8")] as [number, number],
          strictness_tier: "MODERATE" as const,
          lexical_score: 50 - idx,
          norm_lexical_score: 0.9,
          jev_score: 0.88 - idx * 0.01,
          rrf_score: 0.016,
          matched_anchors: ["policy"],
          preview_snippet: d.raw_utf8_text,
        })),
        // Second matched chunk inside doc_1 to verify chunks=2 aggregation
        {
          qi_ids: ["qi_0"],
          target_slot_ids: ["?q0"],
          matched_condition_id: "c_0",
          chunk_id: "doc_1::root::c_1",
          doc_id: "doc_1",
          doc_title: "Corporate Document #1",
          section_id: "doc_1::root",
          heading_path: "Corporate Document #1",
          byte_range: [0, 20] as [number, number],
          strictness_tier: "MODERATE" as const,
          lexical_score: 21,
          norm_lexical_score: 0.42,
          jev_score: 0.45,
          rrf_score: 0.011,
          matched_anchors: ["policy"],
          preview_snippet: "Second matching excerpt in doc_1",
        },
      ];
      return {
        corpus_version: store.corpusVersion,
        lexical_profile: "adaptive_hybrid",
        hits,
        retrieved_docids: docs.map((d) => d.doc_id),
        previewed_docids: docs.map((d) => d.doc_id),
        section_outlines_by_doc: {},
        timing_ms: 8,
        jev_reranked: true,
        threshold_applied: false,
        qualified_candidates: hits.length,
        total_candidates: 120,
        layer2_hits: 0,
        jev_band_counts: {
          strong_ge_05: 15,
          moderate_025_05: 5,
          weak_015_025: 0,
          noise_lt_015: 0,
          pre_jev_filtered: 0,
          jev_cache_hits: 0,
          jev_scored_count: 20,
        },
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

  const sandboxDir = fs.mkdtempSync(path.join(os.tmpdir(), "erb-stage1-test-"));
  let runtime!: RetrievalHarnessRuntimeHandle;
  createRetrievalHarnessExtension({
    flags: resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS"),
    enableSlotGraphFsm: false,
    store,
    backend: fakeBackend,
    blindSandboxRoot: sandboxDir,
    backendOptions: { applyScoreThreshold: false, maxTotalHits: 72, jevTopK: 72 },
    onRuntimeCreated: (h) => {
      runtime = h;
    },
  })(fakePi);

  const fakeCtx = {
    cwd: sandboxDir,
    signal: undefined,
    getContextUsage: () => ({ tokens: 800 }),
    isIdle: () => true,
  };

  try {
    const startHandler = handlers.get("before_agent_start")![0]!;
    await startHandler({ type: "before_agent_start", prompt: "Policy check?", systemPrompt: "sys" }, fakeCtx);
    const bm25Tool = tools.get("bm25_search")!;
    const searchRes = await bm25Tool.execute(
      "tc_20docs",
      {
        reason: "Find all policy docs",
        sub_queries: [
          {
            qi_id: "qi_0",
            target_slot_id: "?q0",
            qi_text: "policy document",
            conditions: [{ condition_id: "c_0", strictness_tier: "MODERATE", lexical_chunk_query: "policy" }],
          },
        ],
      },
      undefined,
      undefined,
      fakeCtx as any,
    );

    const outTxt = (searchRes.content[0] as { text: string }).text;
    const srchText = fs.readFileSync(path.join(sandboxDir, "search_results", "srch_1.md"), "utf-8");
    const srchLines = srchText.split("\n");

    // Must list ALL 20 distinct docs (no 15-doc cutoff!) with chunks count and source_type badge
    for (let i = 1; i <= 20; i += 1) {
      assert.equal(
        srchLines.some((l) => l.includes(`- D${i} `) && l.includes(`doc=doc_${i}`)),
        true,
        `Overview must include D${i} (doc_${i})`,
      );
    }
    assert.equal(srchLines.some((l) => l.includes("doc=doc_1 ") && l.includes("chunks=2") && l.includes("Meta=[source=gmail]")), true);
    assert.equal(srchLines.some((l) => l.includes("doc=doc_20 ") && l.includes("chunks=1") && l.includes("Meta=[source=confluence]")), true);

    // Strictly zero scores in both tool output and srch_1.md
    for (const forbidden of ["jev=", "rrf=", "lex=", "lex_ratio=", "strong_hits="]) {
      assert.equal(outTxt.includes(forbidden), false, `Manifest must not leak score token '${forbidden}'`);
      assert.equal(srchText.includes(forbidden), false, `srch_1.md must not leak score token '${forbidden}'`);
    }
  } finally {
    runtime.spillDir.cleanup();
    fs.rmSync(sandboxDir, { recursive: true, force: true });
  }
});
