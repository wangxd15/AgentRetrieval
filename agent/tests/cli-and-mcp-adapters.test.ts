import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import test from "node:test";
import { runArCli, type CliIo } from "../bin/ar.ts";
import {
  AgentRetrievalMcpServer,
  MCP_TOOLS,
  startMcpStdioServer,
  type JsonRpcResponse,
} from "../src/adapters/mcp-server.ts";

function makeBufferedIo() {
  const out: string[] = [];
  const err: string[] = [];
  const io: CliIo = {
    stdout: (line) => out.push(line),
    stderr: (line) => err.push(line),
  };
  return { io, out, err };
}

test("[Step2.2-CLI] runArCli supports add -> ingest -> list -> status -> grep -> search -> inspect -> read -> remove", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-cli-"));
  const docsDir = path.join(tmpDir, "docs");
  const dataDir = path.join(tmpDir, "data");
  try {
    fs.mkdirSync(path.join(docsDir, "notes"), { recursive: true });
    fs.writeFileSync(
      path.join(docsDir, "notes", "failover.md"),
      "# Cluster Failover\nStandby node standby-b promotes within 14s when primary fails.\n",
      "utf-8",
    );
    fs.writeFileSync(
      path.join(docsDir, "notes", "ratelimit.ts"),
      "export const TOKEN_BUCKET_CAP = 3200;\n",
      "utf-8",
    );

    // 1. add
    const addIo = makeBufferedIo();
    assert.equal(
      await runArCli(["add", "demo_col", docsDir, "--data-dir", dataDir, "--json"], addIo.io),
      0,
    );
    assert.equal(JSON.parse(addIo.out.join("\n")).name, "demo_col");

    // 2. ingest
    const ingIo = makeBufferedIo();
    assert.equal(
      await runArCli(["ingest", "demo_col", "--data-dir", dataDir, "--json"], ingIo.io),
      0,
    );
    const ingPayload = JSON.parse(ingIo.out.join("\n"));
    assert.equal(ingPayload.docCount, 2);
    assert.equal(ingPayload.added, 2);

    // 3. list & status
    const listIo = makeBufferedIo();
    assert.equal(await runArCli(["list", "--data-dir", dataDir, "--json"], listIo.io), 0);
    assert.equal(JSON.parse(listIo.out.join("\n")).collections.length, 1);

    const statusIo = makeBufferedIo();
    assert.equal(await runArCli(["status", "demo_col", "--data-dir", dataDir, "--json"], statusIo.io), 0);
    assert.equal(JSON.parse(statusIo.out.join("\n")).snapshotExists, true);

    // 4. grep
    const grepIo = makeBufferedIo();
    assert.equal(
      await runArCli(
        ["grep", "TOKEN_BUCKET_CAP ext:ts", "--col", "demo_col", "--data-dir", dataDir, "--json"],
        grepIo.io,
      ),
      0,
    );
    const grepPayload = JSON.parse(grepIo.out.join("\n"));
    assert.ok(grepPayload.matches.length >= 1);
    assert.match(grepPayload.matches[0].preview, /3200/);

    // 5. search --mode fast --json
    const searchIo = makeBufferedIo();
    assert.equal(
      await runArCli(
        ["search", "standby-b promotes ext:md", "--col", "demo_col", "--mode", "fast", "--data-dir", dataDir, "--json"],
        searchIo.io,
      ),
      0,
    );
    const searchPayload = JSON.parse(searchIo.out.join("\n"));
    assert.ok(searchPayload.searchResult.hits.length >= 1);
    const topHit = searchPayload.searchResult.hits[0];

    // 6. inspect & read
    const inspectIo = makeBufferedIo();
    assert.equal(
      await runArCli(
        ["inspect", topHit.doc_id, "--col", "demo_col", "--data-dir", dataDir, "--json"],
        inspectIo.io,
      ),
      0,
    );
    assert.ok(JSON.parse(inspectIo.out.join("\n")).section_outline.length >= 1);

    const readIo = makeBufferedIo();
    assert.equal(
      await runArCli(
        ["read", topHit.doc_id, "--col", "demo_col", "--section", topHit.section_id, "--data-dir", dataDir, "--json"],
        readIo.io,
      ),
      0,
    );
    const readPayload = JSON.parse(readIo.out.join("\n"));
    assert.equal(readPayload.found, true);
    assert.ok(readPayload.receipt?.receipt_id);
    assert.match(readPayload.utf8_text, /standby-b/);

    // 7. remove
    const rmIo = makeBufferedIo();
    assert.equal(
      await runArCli(["remove", "demo_col", "--delete-data", "--data-dir", dataDir, "--json"], rmIo.io),
      0,
    );
    assert.equal(JSON.parse(rmIo.out.join("\n")).removed, true);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("[Step2.2-MCP] AgentRetrievalMcpServer exposes all 10 tools and executes atomic + stdio flows", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ar-mcp-"));
  const docsDir = path.join(tmpDir, "docs");
  const dataDir = path.join(tmpDir, "data");
  try {
    fs.mkdirSync(docsDir, { recursive: true });
    fs.writeFileSync(
      path.join(docsDir, "guide.md"),
      "# Sparse Index Guide\nHoisted SAG2 posting scans run in 1.13s.\n",
      "utf-8",
    );
    fs.writeFileSync(
      path.join(docsDir, "constants.ts"),
      "export const DEFAULT_SHARD_BUDGET = 4096;\n",
      "utf-8",
    );

    const server = new AgentRetrievalMcpServer({ dataDir });
    try {
      const initRes = await server.handleJsonRpcMessage({ jsonrpc: "2.0", id: 1, method: "initialize" });
      assert.equal((initRes?.result as { serverInfo: { name: string } }).serverInfo.name, "agent-retrieval-mcp");

      const listToolsRes = await server.handleJsonRpcMessage({ jsonrpc: "2.0", id: 2, method: "tools/list" });
      const listed = (listToolsRes?.result as { tools: typeof MCP_TOOLS }).tools;
      assert.equal(listed.length, 10);
      assert.ok(listed.some((t) => t.name === "ar_exact_grep"));
      assert.ok(listed.some((t) => t.name === "ar_read_node"));
      assert.ok(listed.some((t) => t.name === "ar_verify_receipt"));

      const ingestRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: { name: "ar_ingest_folder", arguments: { name: "mcp_col", paths: [docsDir] } },
      });
      assert.equal((ingestRes?.result as { structuredContent: { docCount: number } }).structuredContent.docCount, 2);

      const colsRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 4,
        method: "tools/call",
        params: { name: "ar_list_collections", arguments: {} },
      });
      assert.equal((colsRes?.result as { structuredContent: { collections: unknown[] } }).structuredContent.collections.length, 1);

      const grepRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 5,
        method: "tools/call",
        params: { name: "ar_exact_grep", arguments: { collection: "mcp_col", pattern: "DEFAULT_SHARD_BUDGET" } },
      });
      assert.ok((grepRes?.result as { structuredContent: { matchCount: number } }).structuredContent.matchCount >= 1);

      const searchRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 6,
        method: "tools/call",
        params: { name: "ar_search", arguments: { collection: "mcp_col", query: "Hoisted SAG2 ext:md" } },
      });
      const hit = (searchRes?.result as { structuredContent: { searchResult: { hits: Array<{ doc_id: string; section_id: string }> } } }).structuredContent.searchResult.hits[0]!;

      const inspectRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 7,
        method: "tools/call",
        params: { name: "ar_inspect_doc", arguments: { collection: "mcp_col", doc_id: hit.doc_id } },
      });
      assert.ok((inspectRes?.result as { structuredContent: { section_outline: string[] } }).structuredContent.section_outline.length >= 1);

      const readRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 8,
        method: "tools/call",
        params: {
          name: "ar_read_node",
          arguments: { collection: "mcp_col", doc_id: hit.doc_id, section_id: hit.section_id },
        },
      });
      const rcptId = (readRes?.result as { structuredContent: { receipt: { receipt_id: string } } }).structuredContent.receipt.receipt_id;

      const batchRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 9,
        method: "tools/call",
        params: {
          name: "ar_batch_read",
          arguments: { collection: "mcp_col", reads: [{ doc_id: hit.doc_id, section_id: hit.section_id }] },
        },
      });
      assert.equal((batchRes?.result as { structuredContent: { count: number } }).structuredContent.count, 1);

      const verifyRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 10,
        method: "tools/call",
        params: { name: "ar_verify_receipt", arguments: { collection: "mcp_col", receipt_id: rcptId, doc_id: hit.doc_id } },
      });
      assert.equal((verifyRes?.result as { structuredContent: { valid: boolean } }).structuredContent.valid, true);

      const askRes = await server.handleJsonRpcMessage({
        jsonrpc: "2.0",
        id: 11,
        method: "tools/call",
        params: { name: "ar_ask", arguments: { collection: "mcp_col", query: "Hoisted SAG2", mode: "fast" } },
      });
      assert.equal((askRes?.result as { structuredContent: { effectiveMode: string } }).structuredContent.effectiveMode, "fast");
    } finally {
      await server.close();
    }

    // Real stdio newline-delimited JSON-RPC framing test
    const input = new PassThrough();
    const output = new PassThrough();
    const outChunks: string[] = [];
    output.on("data", (buf: Buffer) => outChunks.push(buf.toString("utf-8")));

    const stdioPromise = startMcpStdioServer({ dataDir, defaultCollection: "mcp_col", input, output });
    input.write(`${JSON.stringify({ jsonrpc: "2.0", id: 101, method: "initialize" })}\n`);
    input.write(`${JSON.stringify({ jsonrpc: "2.0", id: 102, method: "tools/call", params: { name: "ar_list_collections", arguments: {} } })}\n`);
    input.end();
    await stdioPromise;

    const responses = outChunks
      .join("")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l) as JsonRpcResponse);
    assert.equal(responses.length, 2);
    assert.equal(responses[0]!.id, 101);
    assert.equal(responses[1]!.id, 102);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
