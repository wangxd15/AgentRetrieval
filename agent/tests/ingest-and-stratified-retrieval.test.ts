import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { CollectionRegistry } from "../src/ingest/collection-registry.ts";
import {
  ingestCollection,
  openCollectionPrimitives,
} from "../src/ingest/incremental-folder-ingestor.ts";
import { matchesDocumentScope, parseFilterDsl } from "../src/primitives/filter-dsl.ts";
import { executeStratifiedQuery } from "../src/primitives/stratified-retrieval.ts";

test("[Step2.1-Registry] CollectionRegistry CRUD persists and lists collections cleanly", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-reg-"));
  try {
    const reg = new CollectionRegistry(tmpDir);
    const added = reg.addCollection({
      name: "team_docs",
      roots: [path.join(tmpDir, "notes")],
      extensions: [".md", ".ts"],
    });
    assert.equal(added.name, "team_docs");
    assert.equal(reg.listCollections().length, 1);
    assert.equal(reg.getCollection("team_docs")?.name, "team_docs");

    reg.updateCollectionMetadata("team_docs", { lastDocCount: 4, lastChunkCount: 9 });
    assert.equal(reg.getCollection("team_docs")?.lastDocCount, 4);

    assert.equal(reg.removeCollection("team_docs", { deleteData: true }), true);
    assert.equal(reg.listCollections().length, 0);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[Step2.1-FilterDSL] parseFilterDsl extracts quoted/unquoted directives and matches document scope", () => {
  const parsed = parseFilterDsl('token_bucket ext:ts dir:"src/auth gateway" lang:typescript after:2026-01-01 col:core');
  assert.equal(parsed.cleanQuery, "token_bucket");
  assert.deepEqual(parsed.scope, {
    extensions: ["ts"],
    dirs: ["src/auth gateway"],
    languages: ["typescript"],
    updatedAfter: "2026-01-01",
    collections: ["core"],
  });

  const matchingMeta = {
    collection: "core",
    rel_path: "src/auth gateway/limiter.ts",
    dir: "src/auth gateway",
    ext: "ts",
    lang: "typescript",
    mtime_iso: "2026-03-10T12:00:00.000Z",
  };
  assert.equal(matchesDocumentScope(matchingMeta, "core::src/auth gateway/limiter.ts", parsed.scope!), true);
  assert.equal(
    matchesDocumentScope({ ...matchingMeta, ext: "md", lang: "markdown" }, "core::doc.md", parsed.scope!),
    false,
  );
  assert.equal(
    matchesDocumentScope({ ...matchingMeta, mtime_iso: "2025-12-01T00:00:00.000Z" }, "core::old.ts", parsed.scope!),
    false,
  );

  const dateExact = parseFilterDsl("date:2026-05-12 failover latency");
  assert.equal(dateExact.cleanQuery, "failover latency");
  assert.equal(dateExact.scope?.updatedAfter, "2026-05-12");
  assert.equal(dateExact.scope?.updatedBefore, "2026-05-12");
});

test("[Step2.1-Ingest+Stratified] IncrementalFolderIngestor and L0/L1/L2 stratified retrieval work end-to-end", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-ingest-"));
  const docsDir = path.join(tmpDir, "workspace");
  const dataDir = path.join(tmpDir, "data");
  try {
    fs.mkdirSync(path.join(docsDir, "runbooks"), { recursive: true });
    fs.mkdirSync(path.join(docsDir, "src", "auth"), { recursive: true });
    fs.mkdirSync(path.join(docsDir, "node_modules", "pkg"), { recursive: true });

    const runbookPath = path.join(docsDir, "runbooks", "failover.md");
    const authPath = path.join(docsDir, "src", "auth", "limiter.ts");
    const configPath = path.join(docsDir, "config.json");
    fs.writeFileSync(
      runbookPath,
      "# Failover Guide\nPromote standby-b in eu-central when primary-a fails healthcheck.\n",
      "utf-8",
    );
    fs.writeFileSync(
      authPath,
      "export const TOKEN_BUCKET_LIMIT = 2400;\nexport function checkRateLimit() { return TOKEN_BUCKET_LIMIT; }\n",
      "utf-8",
    );
    fs.writeFileSync(configPath, JSON.stringify({ region: "eu-central", retries: 3 }, null, 2), "utf-8");
    fs.writeFileSync(
      path.join(docsDir, "node_modules", "pkg", "ignored.js"),
      "// should never be ingested because node_modules is ignored\n",
      "utf-8",
    );

    const registry = new CollectionRegistry(dataDir);
    registry.addCollection({ name: "my_repo", roots: [docsDir] });

    // 1. First ingest
    const first = await ingestCollection(registry, "my_repo");
    assert.equal(first.skipped, false);
    assert.equal(first.added, 3);
    assert.equal(first.updated, 0);
    assert.equal(first.removed, 0);
    assert.equal(first.docCount, 3);
    assert.ok(fs.existsSync(path.join(first.snapshotDir, "spatial.sqlite")));
    assert.ok(fs.existsSync(path.join(first.snapshotDir, "raw_utf8.bin")));
    assert.ok(fs.existsSync(path.join(first.snapshotDir, "manifest.json")));

    // 2. Second ingest with zero changes -> instant skip
    const second = await ingestCollection(registry, "my_repo");
    assert.equal(second.skipped, true);
    assert.equal(second.unchanged, 3);
    assert.equal(second.added, 0);

    // 3. Modify 1, add 1, delete 1 -> incremental delta
    fs.writeFileSync(
      authPath,
      "export const TOKEN_BUCKET_LIMIT = 4800;\nexport function checkRateLimit() { return TOKEN_BUCKET_LIMIT; }\n",
      "utf-8",
    );
    const addedNote = path.join(docsDir, "runbooks", "latency.md");
    fs.writeFileSync(
      addedNote,
      "# Sparse Latency\nTAAT postings reduced tail query latency from 19.1s to 1.13s.\n",
      "utf-8",
    );
    fs.rmSync(configPath);

    const third = await ingestCollection(registry, "my_repo");
    assert.equal(third.skipped, false);
    assert.equal(third.added, 1);
    assert.equal(third.updated, 1);
    assert.equal(third.removed, 1);
    assert.equal(third.unchanged, 1);
    assert.equal(third.docCount, 3);

    // 4. Open collection primitives and exercise L0 exact, L1 fast, L2 assist (+ fallback)
    const opened = await openCollectionPrimitives(registry, "my_repo");
    try {
      // L0 exact grep with ext/dir pushdown
      const l0 = await executeStratifiedQuery(opened.primitives, {
        query: 'TOKEN_BUCKET_LIMIT ext:ts dir:"src/auth"',
        mode: "exact",
        docsMetadata: opened.docsMetadata,
      });
      assert.equal(l0.effectiveMode, "exact");
      assert.ok((l0.exactMatches?.length ?? 0) >= 1);
      assert.match(l0.exactMatches![0]!.preview, /4800/);

      // L1 fast with Filter DSL pushdown + autoReadTopK ReadReceipts
      const l1 = await executeStratifiedQuery(opened.primitives, {
        query: "standby-b eu-central ext:md",
        mode: "fast",
        docsMetadata: opened.docsMetadata,
        autoReadTopK: 2,
      });
      assert.equal(l1.effectiveMode, "fast");
      assert.ok((l1.searchResult?.hits.length ?? 0) >= 1);
      assert.ok(l1.searchResult!.hits.every((h) => h.doc_id.endsWith(".md")));
      assert.ok((l1.readResults?.length ?? 0) >= 1);
      const rcpt = l1.readResults![0]!.receipt!;
      assert.equal(opened.primitives.verifyReceipt(rcpt.receipt_id, l1.readResults![0]!.doc_id).valid, true);

      // L2 assist with mock fetchFn -> decompose -> L1 search -> read -> cited answer
      let llmCalls = 0;
      const mockFetch: typeof fetch = async () => {
        llmCalls += 1;
        const bodyContent =
          llmCalls === 1
            ? JSON.stringify({ sub_queries: ["TOKEN_BUCKET_LIMIT checkRateLimit", "standby-b eu-central"] })
            : "TOKEN_BUCKET_LIMIT is 4800 [my_repo::src/auth/limiter.ts].";
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: bodyContent } }],
            usage: { prompt_tokens: 100, completion_tokens: 20 },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      };
      const l2 = await executeStratifiedQuery(opened.primitives, {
        query: "What is TOKEN_BUCKET_LIMIT?",
        mode: "assist",
        docsMetadata: opened.docsMetadata,
        llm: {
          apiKey: "sk-mock-test",
          baseUrl: "https://mock.local/v1",
          modelId: "gpt-6.1-sol",
          fetchFn: mockFetch,
        },
      });
      assert.equal(l2.effectiveMode, "assist");
      assert.equal(llmCalls, 2);
      assert.deepEqual(l2.decomposedSubQueries, ["TOKEN_BUCKET_LIMIT checkRateLimit", "standby-b eu-central"]);
      assert.match(l2.answer ?? "", /4800/);

      // L2 assist without API key fails open cleanly to L1 fast
      const prevKey = process.env.AR_OPENAI_API_KEY;
      const prevStd = process.env.OPENAI_API_KEY;
      delete process.env.AR_OPENAI_API_KEY;
      delete process.env.OPENAI_API_KEY;
      try {
        const l2Fallback = await executeStratifiedQuery(opened.primitives, {
          query: "TAAT latency",
          mode: "assist",
          docsMetadata: opened.docsMetadata,
          llm: { repoRoot: tmpDir },
        });
        assert.equal(l2Fallback.effectiveMode, "fast");
        assert.ok(l2Fallback.fallbackReason);
        assert.ok((l2Fallback.searchResult?.hits.length ?? 0) >= 1);
      } finally {
        if (prevKey !== undefined) process.env.AR_OPENAI_API_KEY = prevKey;
        if (prevStd !== undefined) process.env.OPENAI_API_KEY = prevStd;
      }
    } finally {
      await opened.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
