/**
 * Pure TypeScript 4-Pass Hippocampal Entity-Wiki Compiler Test Suite (`tests/ts-wiki-compiler.test.ts`).
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";

import { runCompileWikiCli } from "../scripts/compile-wiki.ts";
import { CollectionRegistry } from "../src/ingest/collection-registry.ts";
import {
  ingestCollection,
  openCollectionPrimitives,
} from "../src/ingest/incremental-folder-ingestor.ts";
import { executeStratifiedQuery } from "../src/primitives/stratified-retrieval.ts";
import { pyCmpStr, pyLen, pySlice } from "../src/wiki/common.ts";
import {
  buildPartitionIdentityAliasMap,
  buildSlidingWindows,
  compileWikiBenchmark,
  computeLineByteIndex,
  extractCanonicalMetadata,
  extractRefIds,
  formatCanonicalBadge,
  parseCreatedDate,
  parseSortableIsoDate,
  resolvePartitionPlan,
  SRC_CITE_RE,
  WikiCachedLlmClient,
  type WikiCorpusDoc,
  WikiFatalLlmError,
} from "../src/wiki/index.ts";
import { runPass4DeterministicAndAdversarialVerifier } from "../src/wiki/passes/pass4-verify.ts";

function openAiJsonResponse(contentObj: unknown, usage = { prompt_tokens: 40, completion_tokens: 25 }): Response {
  const text = typeof contentObj === "string" ? contentObj : JSON.stringify(contentObj);
  return new Response(
    JSON.stringify({
      choices: [{ message: { content: text }, finish_reason: "stop" }],
      usage,
    }),
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

test("[TS-Wiki-Core] LineByteIndex, ISO dates & canonical metadata preserve exact UTF-8 byte bounds", () => {
  const raw = "Hello 🌍 world\r\n第二行测试\nFinal line";
  const idx = computeLineByteIndex(raw);
  assert.equal(idx.numLines, 3);
  assert.equal(idx.totalBytes, Buffer.byteLength(raw, "utf-8"));

  const [b1s, b1e] = idx.spanBytes(1, 1);
  assert.equal(Buffer.from(raw, "utf-8").subarray(b1s, b1e).toString("utf-8"), "Hello 🌍 world\r\n");

  const [b2s, b2e] = idx.spanBytes(2, 2);
  assert.equal(Buffer.from(raw, "utf-8").subarray(b2s, b2e).toString("utf-8"), "第二行测试\n");
  assert.equal(idx.lineForByte(b2s + 3), 2);
  assert.equal(idx.lineForByte(idx.totalBytes - 1), 3);

  assert.equal(parseSortableIsoDate("14 July 2024"), "2024-07-14");
  assert.equal(parseSortableIsoDate("yesterday", "2024-03-01"), "2024-02-29");
  assert.equal(parseSortableIsoDate("next month", "2024-12-15"), "2025-01-01");
  assert.equal(parseCreatedDate("20240230"), "");
  assert.equal(parseCreatedDate("20240229"), "2024-02-29");

  const docs: WikiCorpusDoc[] = [
    {
      benchmark_id: "herb",
      doc_id: "prodA/slack/20250115-1",
      source_uri: "file:///slack/1",
      doc_type: "FLAT_TEXT",
      title: "[prodA | slack] #eng-ops",
      raw_utf8_text:
        "Author: Alice Chen\nResolved Participants: eid_u12 (Alice Chen)\n@alicechen shipped PR #42 and JIRA-108.",
      native_metadata: { product: "prodA", source_type: "slack" },
    },
  ];
  const aliasMap = buildPartitionIdentityAliasMap(docs);
  assert.equal(aliasMap.eid_u12, "Alice Chen");
  assert.equal(aliasMap["@alicechen"], "Alice Chen");

  const canon = extractCanonicalMetadata(docs[0]!, {
    partitionKey: "herb::prodA",
    scopeGroup: "prodA",
    aliasMap,
  });
  assert.equal(canon.source_type, "slack");
  assert.equal(canon.created_date, "2025-01-15");
  assert.equal(canon.author, "Alice Chen");
  assert.deepEqual(extractRefIds(docs[0]!.raw_utf8_text), ["PR#42", "JIRA-108"]);
  assert.match(formatCanonicalBadge(canon, 120, docs[0]!.doc_id), /type=slack.*date=2025-01-15/);

  // Unicode code-point slicing/length parity on surrogate-pair emojis + codepoint sorting
  const emojiSample = "Success 👍 noted";
  assert.equal(pyLen(emojiSample), 15);
  assert.equal(pySlice(emojiSample, 0, 12), "Success 👍 no");
  assert.equal(pySlice(emojiSample, -8), " 👍 noted");
  assert.ok(pyCmpStr("planning-anomalyforce", "planning-anomalyforce-pm") < 0);
  assert.ok(pyCmpStr("a-b", "a_b") < 0);
});

test("[TS-Wiki-Planner] resolves partitions & sliding windows across locomo, lme, mab, herb, qasper & kb", () => {
  const locomoPlan = resolvePartitionPlan({
    benchmark: "locomo",
    docs: [
      {
        benchmark_id: "locomo",
        doc_id: "conv1__s2",
        source_uri: "m://2",
        doc_type: "AI_CONVERSATION",
        title: "Session 2",
        raw_utf8_text: "Alice: Hi\nBob: Yo",
        native_metadata: { sample_id: "conv1", session_num: 2, session_date: "2024-05-02" },
      },
      {
        benchmark_id: "locomo",
        doc_id: "conv1__s1",
        source_uri: "m://1",
        doc_type: "AI_CONVERSATION",
        title: "Session 1",
        raw_utf8_text: "Alice: Hello\nBob: Hey",
        native_metadata: { sample_id: "conv1", session_num: 1, session_date: "2024-05-01" },
      },
    ],
  });
  assert.equal(locomoPlan.isolationMode, "isolated_conversation");
  assert.deepEqual(locomoPlan.partitions["locomo::conv1"], ["conv1__s1", "conv1__s2"]);

  const mabDocs: WikiCorpusDoc[] = [
    {
      benchmark_id: "memoryagentbench",
      doc_id: "mab_cr_r1__e0",
      source_uri: "m://e0",
      doc_type: "FLAT_TEXT",
      title: "Episode 0",
      raw_utf8_text: "1. Orion HQ is in Oslo.\n2. Vega Labs owns Comet.",
      native_metadata: { source: "factconsolidation_sh", episode_index: 0 },
    },
  ];
  const mabPlan = resolvePartitionPlan({ benchmark: "memoryagentbench", docs: mabDocs });
  assert.equal(mabPlan.isolationMode, "isolated_episodic_run");
  const mabLineIdx = new Map([["mab_cr_r1__e0", computeLineByteIndex(mabDocs[0]!.raw_utf8_text)]]);
  const mabWins = buildSlidingWindows({
    plan: mabPlan,
    docsById: new Map([["mab_cr_r1__e0", mabDocs[0]!]]),
    lineIndexes: mabLineIdx,
  });
  assert.equal(mabWins.windows.length, 0);
  assert.equal(mabWins.parsedFactCache["mab_cr_r1__e0"]?.facts.length, 2);

  const lmePlan = resolvePartitionPlan({
    benchmark: "longmemeval_v1",
    docs: [
      {
        benchmark_id: "longmemeval_v1",
        doc_id: "d_late",
        source_uri: "m://late",
        doc_type: "AI_CONVERSATION",
        title: "2024-06-10 Session",
        raw_utf8_text: "Late",
      },
      {
        benchmark_id: "longmemeval_v1",
        doc_id: "d_early",
        source_uri: "m://early",
        doc_type: "AI_CONVERSATION",
        title: "2024-01-05 Session",
        raw_utf8_text: "Early",
      },
    ],
    queries: [{ query_id: "q1", scoped_doc_ids: ["d_late", "d_early"], question_time: "2024-07-01" }],
  });
  assert.equal(lmePlan.isolationMode, "isolated_query_haystack");
  assert.deepEqual(lmePlan.partitions["lme_v1::q1"], ["d_early", "d_late"]);

  const qasperPlan = resolvePartitionPlan({
    benchmark: "qasper",
    docs: [
      {
        benchmark_id: "qasper",
        doc_id: "paper_1",
        source_uri: "m://p1",
        doc_type: "MARKDOWN",
        title: "Paper 1",
        raw_utf8_text: "Text",
      },
    ],
  });
  assert.equal(qasperPlan.isolationMode, "isolated_document");

  const kbPlan = resolvePartitionPlan({
    benchmark: "my_repo",
    docs: [
      {
        benchmark_id: "my_repo",
        doc_id: "doc_1",
        source_uri: "m://d1",
        doc_type: "FLAT_TEXT",
        title: "Doc 1",
        raw_utf8_text: "Kestrel quorum telemetry",
      },
    ],
    queries: [{ query_id: "q_k", question: "quorum" }],
    scopeQueryIds: new Set(["q_k"]),
  });
  assert.equal(kbPlan.isolationMode, "shared_kb");
  assert.deepEqual(kbPlan.partitions["my_repo::kb"], ["doc_1"]);
});

test("[TS-Wiki-LlmClient] handles SSE parsing, disk caching, 429 retry, and fatal 401/1113 errors", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-wiki-llm-"));
  try {
    let calls = 0;
    const client = new WikiCachedLlmClient({
      cacheDir: path.join(tmpDir, "cache"),
      apiKey: "sk-mock",
      retryBackoffMs: [1, 1],
      fetchFn: async () => {
        calls += 1;
        if (calls === 1) {
          return new Response("rate limit", { status: 429 });
        }
        const sse = [
          'data: {"choices":[{"delta":{"content":"{\\"ok\\":"}}]}\n',
          'data: {"choices":[{"delta":{"content":"true}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5}}\n',
          "data: [DONE]\n",
        ].join("\n");
        return new Response(sse, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      },
    });

    const first = await client.complete({
      stage: "pass1_extract",
      model: "gpt-test",
      promptSha: "sha1",
      prompt: "hello",
    });
    assert.equal(first, '{"ok":true}');
    assert.equal(calls, 2);

    // Identical prompt hits disk cache with zero network calls
    const second = await client.complete({
      stage: "pass1_extract",
      model: "gpt-test",
      promptSha: "sha1",
      prompt: "hello",
    });
    assert.equal(second, '{"ok":true}');
    assert.equal(calls, 2);
    const stats = client.summaryDict()["pass1_extract:gpt-test"]!;
    assert.equal(stats.api_calls, 1);
    assert.equal(stats.cache_hits, 1);
    assert.equal(stats.retries, 1);

    // Fatal 401 / 1113 balance errors fail immediately
    const fatalClient = new WikiCachedLlmClient({
      cacheDir: path.join(tmpDir, "cache2"),
      apiKey: "sk-bad",
      retryBackoffMs: [1],
      fetchFn: async () => new Response('{"code":"1113","message":"no balance"}', { status: 400 }),
    });
    await assert.rejects(
      () =>
        fatalClient.complete({
          stage: "pass1_extract",
          model: "gpt-test",
          promptSha: "sha2",
          prompt: "fatal",
        }),
      WikiFatalLlmError,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[TS-Wiki-Compiler-Locomo] full 4-pass + Pass4 revision/Step4A + speaker backfill + CLI works cleanly", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-wiki-locomo-"));
  try {
    const inDir = path.join(tmpDir, "in");
    const outDir = path.join(tmpDir, "out");
    fs.mkdirSync(inDir, { recursive: true });

    const s1Text = [
      "Speakers: Alice, Bob | Date: 2024-05-01",
      "[Alice | 10:00] Alice started training her puppy Cooper in Kyoto.",
      "[Alice | 10:02] Alice won the spring archery tournament medal yesterday.",
      "[Shared Image: Alice photographed a red lacquer teapot on cedar wood]",
    ].join("\n");
    const s2Text = [
      "Speakers: Alice, Bob | Date: 2024-06-12",
      "[Alice | 14:00] Alice updated her training routine to riverside sprints.",
    ].join("\n");

    const docs: WikiCorpusDoc[] = [
      {
        benchmark_id: "locomo",
        doc_id: "c1__s1",
        source_uri: "locomo://c1/s1",
        doc_type: "AI_CONVERSATION",
        title: "Session 1 (2024-05-01)",
        raw_utf8_text: s1Text,
        native_metadata: { sample_id: "c1", session_num: 1, session_date: "2024-05-01" },
      },
      {
        benchmark_id: "locomo",
        doc_id: "c1__s2",
        source_uri: "locomo://c1/s2",
        doc_type: "AI_CONVERSATION",
        title: "Session 2 (2024-06-12)",
        raw_utf8_text: s2Text,
        native_metadata: { sample_id: "c1", session_num: 2, session_date: "2024-06-12" },
      },
    ];
    fs.writeFileSync(
      path.join(inDir, "corpus.normalized.jsonl"),
      docs.map((d) => JSON.stringify(d)).join("\n") + "\n",
      "utf-8",
    );

    const s1Idx = computeLineByteIndex(s1Text);
    const [l2sb, l2eb] = s1Idx.spanBytes(2, 2);
    const [l3sb, l3eb] = s1Idx.spanBytes(3, 3);

    const mockFetch: typeof fetch = async (_url, init) => {
      const req = JSON.parse(String(init?.body ?? "{}")) as {
        messages: Array<{ role: string; content: string }>;
      };
      const userPrompt = req.messages.find((m) => m.role === "user")?.content ?? "";

      if (userPrompt.includes("[TARGET_WINDOW")) {
        if (userPrompt.includes("Doc=c1__s1")) {
          return openAiJsonResponse({
            window_summary: "Alice trained Cooper and won an archery medal.",
            has_substantive_memory: true,
            entities: [
              { canonical_name: "Alice", surface_forms: ["Alice"], entity_type: "PERSON", brief_definition: "Speaker in conversation" },
              { canonical_name: "Cooper", surface_forms: ["Cooper"], entity_type: "CONCEPT", brief_definition: "Alice's puppy in Kyoto" },
            ],
            episodic_events: [
              {
                fact: "Alice started training her puppy Cooper in Kyoto.",
                speaker_or_actor: "Alice",
                origin: "human_or_doc",
                state: "CONFIRMED_FACT",
                rationale: "",
                raw_time_expr: "2024-05-01",
                iso_date: "2024-05-01",
                line_span: [2, 2],
              },
              {
                fact: "Alice won the spring archery tournament medal yesterday.",
                speaker_or_actor: "Alice",
                origin: "human_or_doc",
                state: "COMPLETED_SUCCEEDED",
                rationale: "",
                raw_time_expr: "yesterday",
                iso_date: "yesterday",
                line_span: [3, 3],
              },
            ],
            procedural_rules: [],
            semantic_attributes: [],
            unresolved_references: [],
            index_terms: ["Alice", "Cooper", "archery", "Kyoto", "teapot"],
          });
        }
        return openAiJsonResponse({
          window_summary: "Alice updated training to riverside sprints.",
          has_substantive_memory: true,
          entities: [
            { canonical_name: "Alice", surface_forms: ["Alice"], entity_type: "PERSON", brief_definition: "Speaker" },
          ],
          episodic_events: [
            {
              fact: "Alice updated her training routine to riverside sprints.",
              speaker_or_actor: "Alice",
              origin: "human_or_doc",
              state: "CONFIRMED_FACT",
              rationale: "progressing endurance",
              raw_time_expr: "2024-06-12",
              iso_date: "2024-06-12",
              line_span: [2, 2],
            },
          ],
          procedural_rules: [],
          semantic_attributes: [],
          unresolved_references: [],
          index_terms: ["Alice", "sprints"],
        });
      }

      if (userPrompt.includes("<source_catalog>")) {
        // Deliberately omit archery event from Alice card so Step 4C/Backfill exercises both!
        return openAiJsonResponse({
          resolved_links: [
            { from_doc_id: "c1__s1", to_doc_id: "c1__s2", entity: "Alice", note: "same speaker" },
          ],
          wiki_nodes: [
            {
              canonical_name: "Alice",
              entity_type: "PERSON",
              aliases: ["Alice"],
              identity_definition: "Primary conversation speaker training Cooper.",
              disambiguation_note: "",
              current_snapshot: [
                { claim: "Alice trains Cooper.", state: "CONFIRMED_FACT", source_ref_ids: ["R2"] },
              ],
              chronological_evolution: [
                {
                  iso_date: "2024-05-01",
                  display_time: "2024-05-01",
                  event_or_change: "Started training Cooper in Kyoto.",
                  state: "CONFIRMED_FACT",
                  actor: "Alice",
                  rationale: "",
                  source_ref_ids: ["R2"],
                },
              ],
              shared_media: [
                {
                  display_time: "2024-05-01",
                  actor: "Alice",
                  description: "Red lacquer teapot photo",
                  source_ref_ids: ["R4"],
                },
              ],
              procedures_and_exceptions: [],
              open_items: [],
            },
          ],
        });
      }

      if (userPrompt.includes("=== CARD ")) {
        const mId = /wiki_doc_id=(wiki_entity::[^\s]+)/.exec(userPrompt);
        return openAiJsonResponse({
          audits: [
            {
              wiki_doc_id: mId?.[1] ?? "",
              verdict: "FAIL",
              false_entity_merges: [],
              unsupported_or_hallucinated_claims: ["minor phrasing tweak"],
              epistemic_or_temporal_errors: [],
              omitted_critical_constraints: [],
            },
          ],
        });
      }

      if (userPrompt.includes("=== VERIFIER FINDINGS ===")) {
        const mId = /wiki_doc_id:\s*(wiki_entity::[^\s]+)/.exec(userPrompt);
        return openAiJsonResponse({
          wiki_doc_id: mId?.[1] ?? "",
          quarantine: false,
          revised_markdown: [
            "# Alice",
            "",
            "## 1. Identity & Aliases",
            "- Partition: `locomo::c1` | Type: `PERSON`",
            "- Aliases: Alice",
            "",
            "## 2. Current Snapshot (Latest Valid State)",
            `- [CONFIRMED_FACT] Alice started training Cooper in Kyoto. [[source: c1__s1#L2-L2 (bytes ${l2sb}..${l2eb})]]`,
            "",
            "## 3. Chronological Evolution & Instance Directory",
            `- \`2024-05-01\` (2024-05-01) [CONFIRMED_FACT | actor=Alice]: Started training Cooper in Kyoto. [[source: c1__s1#L2-L2 (bytes ${l2sb}..${l2eb})]]`,
            "",
            "## Linked Raw Sources",
            "- `c1__s1`",
          ].join("\n"),
        });
      }

      return openAiJsonResponse({});
    };

    const prevApiKey = process.env.AR_OPENAI_API_KEY;
    process.env.AR_OPENAI_API_KEY = "sk-test-wiki";
    try {
      const report = await compileWikiBenchmark({
        benchmark: "locomo",
        varDir: path.join(tmpDir, "var"),
        inputDir: inDir,
        outputDir: outDir,
        apiKey: "sk-test-wiki",
        retryBackoffMs: [1],
        fetchFn: mockFetch,
      });

      assert.equal(report.isolation_mode, "isolated_conversation");
      assert.equal(report.verified_wiki_cards, 1);
      assert.equal(report.pass4_verifier.llm_initial_fail, 1);
      assert.equal(report.pass4_verifier.revised_kept, 1);
      assert.equal(report.w17_backfill_stats.cards_updated, 1);
      assert.ok(report.w17_backfill_stats.facts_backfilled >= 1);

      const compiledLines = fs
        .readFileSync(path.join(outDir, "corpus.normalized.jsonl"), "utf-8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as WikiCorpusDoc);
      const wikiCard = compiledLines.find((d) => d.doc_id.startsWith("wiki_entity::"));
      assert.ok(wikiCard);
      assert.match(wikiCard.raw_utf8_text, /## 7\. Supplemental Turn Fact Ledger/);
      assert.match(wikiCard.raw_utf8_text, /archery tournament/);
      assert.ok(wikiCard.raw_utf8_text.includes(`[[source: c1__s1#L3-L3 (bytes ${l3sb}..${l3eb})]]`));
      assert.ok(docs.length + 1 === compiledLines.length);

      // Step 4A deterministic check rejects invalid byte pointer
      const badCard: WikiCorpusDoc = {
        ...wikiCard,
        doc_id: "wiki_entity::bad_ptr",
        raw_utf8_text: "# Bad\n[[source: c1__s1#L99-L99 (bytes 0..99999)]]\n",
      };
      const step4ARes = await runPass4DeterministicAndAdversarialVerifier({
        cards: [badCard],
        plan: resolvePartitionPlan({ benchmark: "locomo", docs }),
        lineIndexes: new Map([["c1__s1", s1Idx]]),
        client: new WikiCachedLlmClient({
          cacheDir: path.join(tmpDir, "cache4a"),
          apiKey: "sk-test",
          fetchFn: mockFetch,
        }),
      });
      assert.equal(step4ARes.verifierStats.deterministic_rejected, 1);
      assert.equal(step4ARes.verifiedCards.length, 0);

      // Smoke test standalone CLI (hits warm disk cache cleanly with API key resolved from env/cache)
      const cliOutDir = path.join(tmpDir, "cli-out");
      const cliExit = await runCompileWikiCli([
        "--benchmark",
        "locomo",
        "--var-dir",
        path.join(tmpDir, "var"),
        "--input-dir",
        inDir,
        "--output-dir",
        cliOutDir,
        "--json",
      ]);
      assert.equal(cliExit, 0);
      assert.ok(fs.existsSync(path.join(cliOutDir, "w14_m1_build_report.json")));
      const _unused = l3sb;
      void _unused;
    } finally {
      if (prevApiKey === undefined) delete process.env.AR_OPENAI_API_KEY;
      else process.env.AR_OPENAI_API_KEY = prevApiKey;
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[TS-Wiki-Pass3-Herb] resolves shared entities (LINK + ADD_DISTINCT + disambig card + hub upgrade)", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-wiki-herb-"));
  try {
    const inDir = path.join(tmpDir, "in");
    const outDir = path.join(tmpDir, "out");
    fs.mkdirSync(inDir, { recursive: true });

    const docs: WikiCorpusDoc[] = [
      {
        benchmark_id: "herb",
        doc_id: "Aurora/pr/1",
        source_uri: "herb://Aurora/pr/1",
        doc_type: "MARKDOWN",
        title: "Aurora PR #1",
        raw_utf8_text: "Aurora Sync Engine uses Raft WAL.\nCreated=2025-02-01.",
        native_metadata: { product: "Aurora", source_type: "pr_issue" },
      },
      {
        benchmark_id: "herb",
        doc_id: "Aurora/slack/20250202-1",
        source_uri: "herb://Aurora/slack/1",
        doc_type: "FLAT_TEXT",
        title: "[Aurora | slack] #eng",
        raw_utf8_text: "2025-02-02: Aurora Sync Engine added snapshot GC.\nAurora UI handles dashboards.",
        native_metadata: { product: "Aurora", source_type: "slack" },
      },
      {
        benchmark_id: "herb",
        doc_id: "herb_map/Aurora",
        source_uri: "herb://map/Aurora",
        doc_type: "MARKDOWN",
        title: "Aurora Hub",
        raw_utf8_text: "# Aurora Hub\nOverview of Aurora artifacts.\n",
        native_metadata: { product: "Aurora", source_type: "corpusmap_hub" },
      },
    ];
    fs.writeFileSync(
      path.join(inDir, "corpus.normalized.jsonl"),
      docs.map((d) => JSON.stringify(d)).join("\n") + "\n",
      "utf-8",
    );

    const mockFetch: typeof fetch = async (_url, init) => {
      const req = JSON.parse(String(init?.body ?? "{}")) as {
        messages: Array<{ role: string; content: string }>;
      };
      const userPrompt = req.messages.find((m) => m.role === "user")?.content ?? "";

      if (userPrompt.includes("[TARGET_WINDOW")) {
        const isPr = userPrompt.includes("PR #1");
        return openAiJsonResponse({
          window_summary: isPr ? "Aurora Sync Engine Raft WAL." : "Aurora Sync snapshot GC and Aurora UI.",
          has_substantive_memory: true,
          entities: [{ canonical_name: "Aurora Sync Engine", surface_forms: ["Aurora Sync"], entity_type: "PRODUCT_OR_FEATURE", brief_definition: "Storage engine" }],
          episodic_events: [
            {
              fact: isPr ? "Aurora Sync Engine uses Raft WAL." : "Aurora Sync Engine added snapshot GC.",
              speaker_or_actor: "Document",
              origin: "human_or_doc",
              state: "CONFIRMED_FACT",
              rationale: "",
              raw_time_expr: isPr ? "2025-02-01" : "2025-02-02",
              iso_date: isPr ? "2025-02-01" : "2025-02-02",
              line_span: [1, 1],
            },
          ],
          procedural_rules: [],
          semantic_attributes: [],
          unresolved_references: [],
          index_terms: ["Aurora", "Sync", "Raft"],
        });
      }

      if (userPrompt.includes("<source_catalog>")) {
        const isPr = userPrompt.includes("Aurora/pr/1");
        if (isPr) {
          return openAiJsonResponse({
            resolved_links: [],
            wiki_nodes: [
              {
                canonical_name: "Aurora Sync Core",
                entity_type: "PRODUCT_OR_FEATURE",
                aliases: ["Aurora Sync Engine"],
                identity_definition: "WAL replication core.",
                disambiguation_note: "",
                current_snapshot: [{ claim: "Uses Raft WAL.", state: "CONFIRMED_FACT", source_ref_ids: ["R2"] }],
                chronological_evolution: [],
                shared_media: [],
                procedures_and_exceptions: [],
                open_items: [],
              },
            ],
          });
        }
        return openAiJsonResponse({
          resolved_links: [],
          wiki_nodes: [
            {
              canonical_name: "Aurora Sync Service",
              entity_type: "PRODUCT_OR_FEATURE",
              aliases: ["Aurora Sync Engine"],
              identity_definition: "Storage sync engine.",
              disambiguation_note: "",
              current_snapshot: [{ claim: "Added snapshot GC.", state: "CONFIRMED_FACT", source_ref_ids: ["R2"] }],
              chronological_evolution: [],
              shared_media: [],
              procedures_and_exceptions: [],
              open_items: [],
            },
            {
              canonical_name: "Aurora UI",
              entity_type: "PRODUCT_OR_FEATURE",
              aliases: ["Sync Dashboard"],
              identity_definition: "Frontend dashboard component.",
              disambiguation_note: "",
              current_snapshot: [{ claim: "Handles dashboards.", state: "CONFIRMED_FACT", source_ref_ids: ["R2"] }],
              chronological_evolution: [],
              shared_media: [],
              procedures_and_exceptions: [{ condition: "when loading", steps: "render panel", exceptions: "", source_ref_ids: ["R2"] }],
              open_items: [],
            },
          ],
        });
      }

      if (userPrompt.includes("Candidate Group G")) {
        const ids = Array.from(userPrompt.matchAll(/node_id=([^\s|]+)/g)).map((m) => m[1]!);
        return openAiJsonResponse({
          resolutions: ids.map((nid) => {
            if (nid.includes("aurora_ui")) {
              return {
                local_node_id: nid,
                verdict: "ADD_DISTINCT",
                cluster_key: "C_UI",
                canonical_name: "Aurora UI",
                argument_or_reason: "UI frontend differs from Sync storage core.",
              };
            }
            return {
              local_node_id: nid,
              verdict: "LINK",
              cluster_key: "C_SYNC",
              canonical_name: "Aurora Sync Engine",
              argument_or_reason: "Both describe the Aurora Sync Engine.",
            };
          }),
        });
      }

      if (userPrompt.includes("=== CARD ")) {
        const ids = Array.from(userPrompt.matchAll(/wiki_doc_id=(wiki_entity::[^\s]+)/g)).map((m) => m[1]!);
        return openAiJsonResponse({
          audits: ids.map((id) => ({
            wiki_doc_id: id,
            verdict: "PASS",
            false_entity_merges: [],
            unsupported_or_hallucinated_claims: [],
            epistemic_or_temporal_errors: [],
            omitted_critical_constraints: [],
          })),
        });
      }

      return openAiJsonResponse({});
    };

    const report = await compileWikiBenchmark({
      benchmark: "herb",
      varDir: path.join(tmpDir, "var"),
      inputDir: inDir,
      outputDir: outDir,
      apiKey: "sk-test-herb",
      retryBackoffMs: [1],
      fetchFn: mockFetch,
    });

    assert.equal(report.isolation_mode, "shared_enterprise");
    assert.ok(report.entity_cards >= 2, `Expected >=2 entity cards, got report=${JSON.stringify(report)}`);
    assert.equal(report.disambig_cards, 1);

    const outDocs = fs
      .readFileSync(path.join(outDir, "corpus.normalized.jsonl"), "utf-8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l) as WikiCorpusDoc);
    const disambig = outDocs.find((d) => d.doc_id.startsWith("wiki_disambig::"));
    assert.ok(disambig);
    assert.match(disambig.raw_utf8_text, /Aurora UI/);

    const hub = outDocs.find((d) => d.doc_id === "herb_map/Aurora");
    assert.ok(hub);
    assert.match(hub.raw_utf8_text, /## Cross-Artifact Hippocampal Entity Wiki Directory/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[TS-Ingest-CompileWiki] ingestCollection --compile-wiki runs pure TS compiler, writes kg_events & searches cleanly", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-ingest-wiki-e2e-"));
  const docsDir = path.join(tmpDir, "docs");
  const dataDir = path.join(tmpDir, "data");
  try {
    fs.mkdirSync(docsDir, { recursive: true });
    fs.writeFileSync(
      path.join(docsDir, "design.md"),
      "# Zephyr Router\nZephyr Router uses deterministic ring hashing with zero Python subprocesses.\n",
      "utf-8",
    );

    const mockFetch: typeof fetch = async (_url, init) => {
      const req = JSON.parse(String(init?.body ?? "{}")) as {
        messages: Array<{ role: string; content: string }>;
      };
      const userPrompt = req.messages.find((m) => m.role === "user")?.content ?? "";

      if (userPrompt.includes("[TARGET_WINDOW")) {
        return openAiJsonResponse({
          window_summary: "Zephyr Router uses ring hashing.",
          has_substantive_memory: true,
          entities: [
            { canonical_name: "Zephyr Router", surface_forms: ["Zephyr Router"], entity_type: "PRODUCT_OR_FEATURE", brief_definition: "Routing component" },
          ],
          episodic_events: [
            {
              fact: "Zephyr Router uses deterministic ring hashing.",
              speaker_or_actor: "Document",
              origin: "human_or_doc",
              state: "CONFIRMED_FACT",
              rationale: "zero Python subprocesses",
              raw_time_expr: "",
              iso_date: "2026-01-01",
              line_span: [1, 2],
            },
          ],
          procedural_rules: [
            {
              title: "Route packet",
              trigger_condition: "on request",
              action_steps: "hash key on ring",
              exceptions_or_guardrails: "none",
              line_span: [2, 2],
            },
          ],
          semantic_attributes: [],
          unresolved_references: [],
          index_terms: ["Zephyr", "Router", "hashing"],
        });
      }

      if (userPrompt.includes("<source_catalog>")) {
        return openAiJsonResponse({
          resolved_links: [],
          wiki_nodes: [
            {
              canonical_name: "Zephyr Router",
              entity_type: "PRODUCT_OR_FEATURE",
              aliases: ["Zephyr Router"],
              identity_definition: "Deterministic router.",
              disambiguation_note: "",
              current_snapshot: [{ claim: "Uses ring hashing.", state: "CONFIRMED_FACT", source_ref_ids: ["R2"] }],
              chronological_evolution: [
                {
                  iso_date: "2026-01-01",
                  display_time: "2026-01-01",
                  event_or_change: "Adopted deterministic ring hashing.",
                  state: "DECIDED",
                  actor: "CoreTeam",
                  rationale: "zero Python subprocesses",
                  source_ref_ids: ["R2"],
                },
              ],
              shared_media: [],
              procedures_and_exceptions: [
                { condition: "on request", steps: "hash key on ring", exceptions: "", source_ref_ids: ["R2"] },
              ],
              open_items: [],
            },
          ],
        });
      }

      if (userPrompt.includes("=== CARD ")) {
        const ids = Array.from(userPrompt.matchAll(/wiki_doc_id=(wiki_entity::[^\s]+)/g)).map((m) => m[1]!);
        return openAiJsonResponse({
          audits: ids.map((id) => ({
            wiki_doc_id: id,
            verdict: "PASS",
            false_entity_merges: [],
            unsupported_or_hallucinated_claims: [],
            epistemic_or_temporal_errors: [],
            omitted_critical_constraints: [],
          })),
        });
      }

      return openAiJsonResponse({});
    };

    const registry = new CollectionRegistry(dataDir);
    registry.addCollection({ name: "zephyr_col", roots: [docsDir] });

    const res = await ingestCollection(registry, "zephyr_col", {
      compileWiki: true,
      wiki: {
        apiKey: "sk-test-e2e",
        retryBackoffMs: [1],
        fetchFn: mockFetch,
      },
    });

    assert.equal(res.skipped, false);
    assert.ok(res.wikiOutputDir);
    assert.equal(res.wikiReport?.verified_wiki_cards, 1);
    assert.equal(res.docCount, 2, "1 primary doc + 1 verified wiki_entity card indexed into snapshot");

    // Verify wiki card and kg_events persisted directly inside spatial.sqlite
    const db = new DatabaseSync(path.join(res.snapshotDir, "spatial.sqlite"), { readOnly: true });
    try {
      const docIds = (db.prepare("SELECT doc_id FROM documents").all() as Array<{ doc_id: string }>).map(
        (r) => r.doc_id,
      );
      assert.ok(docIds.some((id) => id.startsWith("wiki_entity::")));
      const kgCnt = db.prepare("SELECT COUNT(*) AS cnt FROM kg_events").get() as { cnt: number };
      assert.ok(kgCnt.cnt >= 1);
      for (const line of fs.readFileSync(path.join(res.wikiOutputDir!, "corpus.normalized.jsonl"), "utf-8").trim().split("\n")) {
        const d = JSON.parse(line) as WikiCorpusDoc;
        for (const m of d.raw_utf8_text.matchAll(new RegExp(SRC_CITE_RE.source, "g"))) {
          assert.ok(Number(m[5]) >= Number(m[4]));
        }
      }
    } finally {
      db.close();
    }

    const opened = await openCollectionPrimitives(registry, "zephyr_col");
    try {
      const searchRes = await executeStratifiedQuery(opened.primitives, {
        query: "Zephyr Router ring hashing",
        mode: "fast",
        docsMetadata: opened.docsMetadata,
        topk: 5,
      });
      assert.equal(searchRes.effectiveMode, "fast");
      assert.ok((searchRes.searchResult?.hits.length ?? 0) >= 1);
    } finally {
      await opened.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
