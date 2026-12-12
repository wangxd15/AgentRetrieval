import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { runArCli } from "../bin/ar.ts";
import {
  evaluatePredictedAnswer,
  runPrivateCollectionEval,
  runPrivateRsiEvolve,
} from "../src/adapters/private-rsi-cli.ts";
import { createWebUiServer } from "../src/adapters/web-ui-server.ts";
import { CollectionRegistry } from "../src/ingest/collection-registry.ts";
import { ingestCollection } from "../src/ingest/incremental-folder-ingestor.ts";

function setupTempCorpus(): { workDir: string; docsDir: string; dataDir: string } {
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-phase4-"));
  const docsDir = path.join(workDir, "docs");
  const dataDir = path.join(workDir, "data");
  fs.mkdirSync(path.join(docsDir, "runbooks"), { recursive: true });
  fs.mkdirSync(path.join(docsDir, "src"), { recursive: true });

  fs.writeFileSync(
    path.join(docsDir, "runbooks", "failover.md"),
    "# Primary Failover Guide\n\nWait 30 seconds before promoting standby-beta during quorum loss.\n",
    "utf-8",
  );
  fs.writeFileSync(
    path.join(docsDir, "src", "limiter.ts"),
    "export const TOKEN_BUCKET_LIMIT = 420;\nexport function checkQuota() { return TOKEN_BUCKET_LIMIT; }\n",
    "utf-8",
  );
  return { workDir, docsDir, dataDir };
}

test("[Phase4-WebUI] loopback workbench serves HTML/API, verifies ReadReceipts, and blocks non-loopback bind", async () => {
  const { workDir, docsDir, dataDir } = setupTempCorpus();
  try {
    const registry = new CollectionRegistry(dataDir);
    registry.addCollection({ name: "ops", roots: [docsDir] });
    await ingestCollection(registry, "ops");

    // Loopback security invariant
    await assert.rejects(
      () => createWebUiServer({ dataDir, host: "0.0.0.0", port: 0 }),
      /non-loopback/i,
    );

    const ui = await createWebUiServer({ dataDir, host: "127.0.0.1", port: 0 });
    try {
      const htmlResp = await fetch(`${ui.url}/`);
      assert.equal(htmlResp.status, 200);
      const html = await htmlResp.text();
      assert.match(html, /AgentRetrieval V3 Workbench/);

      const colsResp = await fetch(`${ui.url}/api/collections`);
      assert.equal(colsResp.status, 200);
      const colsJson = (await colsResp.json()) as {
        collections: Array<{ name: string; snapshotExists: boolean; lastDocCount: number }>;
      };
      assert.equal(colsJson.collections.length, 1);
      assert.equal(colsJson.collections[0]!.name, "ops");
      assert.equal(colsJson.collections[0]!.snapshotExists, true);
      assert.equal(colsJson.collections[0]!.lastDocCount, 2);

      // Sync trigger via POST /api/collections/:name/ingest
      const ingestResp = await fetch(`${ui.url}/api/collections/ops/ingest`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: "{}",
      });
      assert.equal(ingestResp.status, 200);
      const ingestJson = (await ingestResp.json()) as { skipped: boolean; docCount: number };
      assert.equal(ingestJson.skipped, true);
      assert.equal(ingestJson.docCount, 2);

      // L0 exact grep via /query + vscode:// link
      const exactResp = await fetch(`${ui.url}/api/collections/ops/query`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query: "TOKEN_BUCKET_LIMIT ext:ts dir:src", mode: "exact" }),
      });
      assert.equal(exactResp.status, 200);
      const exactJson = (await exactResp.json()) as {
        effectiveMode: string;
        exactMatches: Array<{ path: string; vscodeUri?: string }>;
      };
      assert.equal(exactJson.effectiveMode, "exact");
      assert.equal(exactJson.exactMatches.length, 2);
      assert.match(exactJson.exactMatches[0]!.vscodeUri ?? "", /^vscode:\/\/file\//);

      // L1 fast query + ReadReceipt audit + inspect
      const fastResp = await fetch(`${ui.url}/api/collections/ops/query`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query: "standby-beta failover ext:md", mode: "fast", maxResults: 5 }),
      });
      assert.equal(fastResp.status, 200);
      const fastJson = (await fastResp.json()) as {
        searchResult: { hits: Array<{ doc_id: string; section_id: string; vscodeUri?: string }> };
      };
      const topHit = fastJson.searchResult.hits[0]!;
      assert.equal(topHit.doc_id, "ops::runbooks/failover.md");
      assert.match(topHit.vscodeUri ?? "", /^vscode:\/\/file\//);

      const readResp = await fetch(`${ui.url}/api/collections/ops/read`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          doc_id: topHit.doc_id,
          section_id: topHit.section_id,
          action: "READ_SECTION_SUBTREE",
        }),
      });
      assert.equal(readResp.status, 200);
      const readJson = (await readResp.json()) as {
        read: { found: boolean; utf8_text: string };
        verification?: { valid: boolean };
        vscodeUri?: string;
      };
      assert.equal(readJson.read.found, true);
      assert.match(readJson.read.utf8_text, /standby-beta/);
      assert.equal(readJson.verification?.valid, true);
      assert.match(readJson.vscodeUri ?? "", /^vscode:\/\/file\//);

      const inspectResp = await fetch(
        `${ui.url}/api/collections/ops/inspect?doc_id=${encodeURIComponent(topHit.doc_id)}`,
      );
      assert.equal(inspectResp.status, 200);
      const inspectJson = (await inspectResp.json()) as {
        doc_id: string;
        section_outline: string[];
      };
      assert.equal(inspectJson.doc_id, topHit.doc_id);
      assert.ok(inspectJson.section_outline.length >= 1);

      // Clean error responses
      const badCol = await fetch(`${ui.url}/api/collections/..bad/inspect?doc_id=x`);
      assert.equal(badCol.status, 400);
      const missingRoute = await fetch(`${ui.url}/api/unknown`);
      assert.equal(missingRoute.status, 404);
    } finally {
      await ui.close();
    }
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
});

test("[Phase4-PrivateRSI] ar eval + ar evolve run end-to-end on user_eval.jsonl via evolution attribution", async () => {
  const { workDir, docsDir, dataDir } = setupTempCorpus();
  try {
    const registry = new CollectionRegistry(dataDir);
    registry.addCollection({ name: "ops_eval", roots: [docsDir] });
    await ingestCollection(registry, "ops_eval");

    const datasetPath = path.join(workDir, "user_eval.jsonl");
    const datasetRows = [
      {
        query_id: "q_failover",
        question: "standby-beta quorum loss failover",
        expected_doc_ids: ["ops_eval::runbooks/failover.md"],
        expected_answer: "standby-beta",
      },
      {
        query_id: "q_limiter",
        question: "TOKEN_BUCKET_LIMIT checkQuota",
        expected_doc_ids: ["ops_eval::src/limiter.ts"],
        expected_answer: "420",
      },
      {
        query_id: "q_miss",
        question: "nonexistent_quantum_banana_xyz_999",
        expected_doc_ids: ["ops_eval::runbooks/failover.md"],
      },
    ];
    fs.writeFileSync(
      datasetPath,
      datasetRows.map((r) => JSON.stringify(r)).join("\n") + "\n",
      "utf-8",
    );

    const evalOutDir = path.join(workDir, "eval_out");
    const rsiOutDir = path.join(workDir, "rsi_out");

    const summary = await runPrivateCollectionEval({
      collectionName: "ops_eval",
      datasetPath,
      dataDir,
      mode: "fast",
      outDir: evalOutDir,
    });
    assert.equal(summary.totalQueries, 3);
    assert.equal(summary.passCount, 2);
    assert.equal(summary.funnelHistogram.F1_LEXICAL_MISS, 1);
    assert.ok(summary.receiptsVerifiedCount >= 2);
    assert.equal(fs.existsSync(path.join(evalOutDir, "run_check_report.json")), true);
    assert.equal(fs.existsSync(path.join(evalOutDir, "sessions", "q_miss.json")), true);

    const rsi = runPrivateRsiEvolve({
      traceDirs: [evalOutDir],
      outDir: rsiOutDir,
    });
    assert.equal(rsi.report.total_evaluated, 3);
    assert.equal(rsi.report.total_pass, 2);
    assert.equal(rsi.report.total_fail, 1);
    assert.equal(rsi.report.prioritized_clusters[0]!.funnel_bucket, "F1_LEXICAL_MISS");
    assert.ok(rsi.recommendations.length >= 1);
    assert.equal(fs.existsSync(path.join(rsiOutDir, "rsi_attribution_report.json")), true);
    assert.equal(fs.existsSync(path.join(rsiOutDir, "rsi_attribution_report.md")), true);

    // CLI smoke test for `ar eval --json` and `ar evolve --json`
    const stdoutLines: string[] = [];
    const stderrLines: string[] = [];
    const io = {
      stdout: (l: string) => stdoutLines.push(l),
      stderr: (l: string) => stderrLines.push(l),
    };
    const cliEvalOut = path.join(workDir, "cli_eval_out");
    const cliRsiOut = path.join(workDir, "cli_rsi_out");

    assert.equal(
      await runArCli(
        [
          "eval",
          "--col",
          "ops_eval",
          "--dataset",
          datasetPath,
          "--out",
          cliEvalOut,
          "--data-dir",
          dataDir,
          "--json",
        ],
        io,
      ),
      0,
    );
    const cliEvalJson = JSON.parse(stdoutLines.at(-1)!) as { passCount: number; totalQueries: number };
    assert.equal(cliEvalJson.totalQueries, 3);
    assert.equal(cliEvalJson.passCount, 2);

    assert.equal(
      await runArCli(
        ["evolve", "--traces", cliEvalOut, "--out", cliRsiOut, "--json"],
        io,
      ),
      0,
    );
    const cliEvolveJson = JSON.parse(stdoutLines.at(-1)!) as {
      report: { total_fail: number };
      recommendations: unknown[];
    };
    assert.equal(cliEvolveJson.report.total_fail, 1);
    assert.ok(cliEvolveJson.recommendations.length >= 1);
    assert.deepEqual(stderrLines, []);
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
});

test("[Phase4-EvalSpan] evaluatePredictedAnswer handles cited prose, boxed spans, token boundaries, and abstentions", () => {
  const s1 = evaluatePredictedAnswer(
    "**Atlas-SRE** operates the standby cluster **dr-zeta-09** [smoke::runbooks/dr_clusters.md].",
    "Atlas-SRE",
  );
  assert.equal(s1.spanMatch, true);
  assert.equal(s1.passed, true);

  const s2 = evaluatePredictedAnswer("`REPLICA_LAG_MS` is set to `250` (250 milliseconds).", "250");
  assert.equal(s2.spanMatch, true);
  assert.equal(s2.passed, true);

  const sBoxed = evaluatePredictedAnswer("Reasoning text here. \\boxed{45 seconds}", "45 seconds");
  assert.equal(sBoxed.exactMatch, true);
  assert.equal(sBoxed.passed, true);

  const sBoundary = evaluatePredictedAnswer("REPLICA_LAG_MS is set to 250.", "25");
  assert.equal(sBoundary.spanMatch, false);
  assert.equal(sBoundary.passed, false);

  const sAbstain = evaluatePredictedAnswer(
    "Insufficient evidence for Atlas-SRE in the retrieved files.",
    "Atlas-SRE",
  );
  assert.equal(sAbstain.passed, false);
});
