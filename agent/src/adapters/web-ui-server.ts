/**
 * Local Zero-Dependency Web UI Workbench (`adapters/web-ui-server.ts`)
 *
 * Exposes a loopback HTTP server + self-contained single-page UI combining:
 * - `qmd`-style Collection & Multi-Channel Index Health sidebar (`BM25` / `Sparse` / `Dense` / `Wiki`)
 * - `dowse`-style Filter DSL (`dir:`, `ext:`, `lang:`, `after:`, `before:`) + dense result table
 * - `DigUp`-style UTF-8 byte-exact passage viewer, SHA-256 `ReadReceipt` audit badge & `vscode://file/` link
 * - L2/L3 query decomposition & verified citation provenance inspector
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import type { EmbeddingProvider } from "../contracts/retrieval.ts";
import {
  CollectionRegistry,
  validateCollectionName,
} from "../ingest/collection-registry.ts";
import {
  hasDenseIndex,
  ingestCollection,
  openCollectionPrimitives,
  readDenseProfileSidecar,
  type OpenedCollectionHandle,
} from "../ingest/incremental-folder-ingestor.ts";
import { mergeScopeFilters, parseFilterDsl, resolveScopedDocIds } from "../primitives/filter-dsl.ts";
import {
  executeStratifiedQuery,
  type RetrievalMode,
} from "../primitives/stratified-retrieval.ts";
import type { ReadNodeAction, ReadNodeRequest } from "../storage/types.ts";
import { createL3AgentRunner, loadRepoDotEnvSafely } from "./l3-agent-runner.ts";

const MAX_BODY_BYTES = 1024 * 1024;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);

export interface WebUiServerOptions {
  dataDir?: string;
  host?: string;
  port?: number;
  allowRemote?: boolean;
  exactPreference?: "auto" | "tgrep" | "rg";
  embeddingProvider?: EmbeddingProvider;
}

export interface WebUiServerHandle {
  readonly url: string;
  readonly host: string;
  readonly port: number;
  close(): Promise<void>;
}

function isLoopbackHost(host: string): boolean {
  return LOOPBACK_HOSTS.has(host.replace(/^\[|\]$/g, "").toLowerCase());
}

class HttpStatusError extends Error {
  readonly statusCode: number;

  constructor(statusCode: number, message: string) {
    super(message);
    this.statusCode = statusCode;
  }
}

function sendJson(res: http.ServerResponse, statusCode: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.statusCode = statusCode;
  res.setHeader("content-type", "application/json; charset=utf-8");
  res.setHeader("cache-control", "no-store");
  res.end(body);
}

function sendHtml(res: http.ServerResponse, html: string): void {
  res.statusCode = 200;
  res.setHeader("content-type", "text/html; charset=utf-8");
  res.setHeader("cache-control", "no-store");
  res.end(html);
}

async function readJsonBody(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let totalBytes = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk));
    totalBytes += buf.byteLength;
    if (totalBytes > MAX_BODY_BYTES) {
      throw new HttpStatusError(413, "Request body exceeds 1 MiB limit.");
    }
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString("utf-8").trim();
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new HttpStatusError(400, "JSON body must be an object.");
    }
    return parsed as Record<string, unknown>;
  } catch (err) {
    if (err instanceof HttpStatusError) throw err;
    throw new HttpStatusError(400, "Malformed JSON request body.");
  }
}

function toVscodeUri(absPath?: string, line = 1): string | undefined {
  if (!absPath) return undefined;
  const normalized = path.resolve(absPath).split(path.sep).join("/");
  const prefix = normalized.startsWith("/") ? "vscode://file" : "vscode://file/";
  return `${prefix}${encodeURI(normalized)}:${Math.max(1, Math.trunc(line))}`;
}

function resolveDocAbsPath(opened: OpenedCollectionHandle, docId: string): string | undefined {
  const meta = opened.docsMetadata.get(docId);
  const absRaw = typeof meta?.abs_path === "string" ? meta.abs_path : undefined;
  if (absRaw) return absRaw;
  const relRaw = typeof meta?.rel_path === "string" ? meta.rel_path : undefined;
  if (relRaw && opened.collection.roots[0]) {
    return path.resolve(opened.collection.roots[0], relRaw);
  }
  return undefined;
}

function buildWorkbenchHtml(): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>AgentRetrieval V3 Workbench</title>
<style>
  :root {
    --bg: #0f141c; --panel: #161d28; --panel2: #1c2533; --border: #2a3548;
    --text: #e6edf5; --muted: #8fa1b8; --accent: #4ea1ff; --ok: #3ad29f; --warn: #f6b73c; --err: #ff6b6b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 12px 18px; border-bottom: 1px solid var(--border); background: var(--panel); }
  header h1 { font-size: 16px; margin: 0; letter-spacing: 0.2px; }
  header .sub { font-size: 12px; color: var(--muted); }
  .layout { display: grid; grid-template-columns: 290px 1fr; min-height: calc(100vh - 49px); }
  aside { border-right: 1px solid var(--border); background: var(--panel); padding: 14px; overflow-y: auto; }
  main { padding: 16px 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
  .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin: 0 0 10px 0; }
  .col-card { border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 10px; background: var(--panel2); cursor: pointer; }
  .col-card.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  .col-name { font-weight: 600; font-size: 14px; display: flex; justify-content: space-between; align-items: center; }
  .col-meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .badges { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
  .badge { font-size: 10px; padding: 2px 6px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
  .badge.on { border-color: rgba(58,210,159,0.5); color: var(--ok); background: rgba(58,210,159,0.08); }
  .btn { background: var(--accent); color: #07101d; border: 0; border-radius: 6px; padding: 6px 10px; font-weight: 600; font-size: 12px; cursor: pointer; }
  .btn.secondary { background: transparent; color: var(--text); border: 1px solid var(--border); }
  .btn:disabled { opacity: 0.55; cursor: default; }
  .search-bar { display: grid; grid-template-columns: 1fr 120px 80px auto; gap: 8px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  input, select { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; font-size: 13px; }
  .dsl-hints { font-size: 12px; color: var(--muted); }
  .dsl-hints code { color: var(--accent); background: rgba(78,161,255,0.1); padding: 1px 5px; border-radius: 4px; }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
  tr.hit-row { cursor: pointer; }
  tr.hit-row:hover { background: rgba(78,161,255,0.08); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  pre { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow-x: auto; font-size: 12px; line-height: 1.5; white-space: pre-wrap; margin: 8px 0 0 0; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .status-line { font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>AgentRetrieval V3 Workbench</h1>
  <span class="sub">Byte-Exact SpatialStore · Filter DSL · L0–L3 Stratified Search · SHA-256 ReadReceipt</span>
</header>
<div class="layout">
  <aside>
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <p class="sec-title" style="margin:0;">Collections</p>
      <button class="btn secondary" id="refreshBtn" type="button">Refresh</button>
    </div>
    <div id="collectionsList">Loading...</div>
  </aside>
  <main>
    <form class="search-bar" id="searchForm">
      <input id="queryInput" placeholder="Search query + Filter DSL (e.g. failover ext:md dir:runbooks)" />
      <select id="modeSelect">
        <option value="fast">L1 fast</option>
        <option value="exact">L0 exact</option>
        <option value="assist">L2 assist</option>
        <option value="agent">L3 agent</option>
      </select>
      <input id="topKInput" type="number" min="1" max="50" value="10" title="Top-K results" />
      <button class="btn" id="searchBtn" type="submit">Search</button>
    </form>
    <div class="dsl-hints">
      Filter DSL: <code>dir:sub</code> <code>ext:md,ts</code> <code>lang:typescript</code> <code>doc:name</code> <code>after:2026-01-01</code> <code>before:2026-12-31</code>
    </div>
    <div class="status-line" id="statusLine">Select a collection on the left and enter a query.</div>

    <div class="panel" id="provenancePanel" style="display:none;">
      <p class="sec-title">L2/L3 Answer &amp; Provenance</p>
      <div id="provenanceBody"></div>
    </div>

    <div class="panel">
      <p class="sec-title">Results</p>
      <div id="resultsContainer">No search run yet.</div>
    </div>

    <div class="panel" id="inspectorPanel" style="display:none;">
      <p class="sec-title">Byte-Exact Evidence Inspector</p>
      <div id="inspectorMeta" class="status-line"></div>
      <pre id="inspectorText"></pre>
    </div>
  </main>
</div>
<script>
let activeCol = null;
let collectionsData = [];

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
  return data;
}

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function loadCollections() {
  const data = await apiJson('/api/collections');
  collectionsData = data.collections || [];
  if (!activeCol && collectionsData.length > 0) activeCol = collectionsData[0].name;
  const el = document.getElementById('collectionsList');
  if (collectionsData.length === 0) {
    el.innerHTML = '<div class="status-line">No collections registered. Run <code>ar add</code> + <code>ar ingest</code>.</div>';
    return;
  }
  el.innerHTML = collectionsData.map((c) => {
    const active = c.name === activeCol ? 'active' : '';
    const badges = [
      ['Snapshot', c.snapshotExists],
      ['BM25', c.bm25Ready],
      ['Sparse', c.sparseReady],
      ['Dense', c.denseReady],
      ['Wiki', c.wikiReady],
    ].map(([label, on]) => '<span class="badge ' + (on ? 'on' : '') + '">' + label + '</span>').join('');
    return '<div class="col-card ' + active + '" data-col="' + escapeHtml(c.name) + '">' +
      '<div class="col-name"><span>' + escapeHtml(c.name) + '</span>' +
      '<button class="btn secondary ingest-btn" type="button" data-ingest="' + escapeHtml(c.name) + '">Sync</button></div>' +
      '<div class="col-meta">docs=' + (c.lastDocCount ?? 0) + ' · chunks=' + (c.lastChunkCount ?? 0) + '</div>' +
      '<div class="badges">' + badges + '</div>' +
      '</div>';
  }).join('');

  el.querySelectorAll('.col-card').forEach((card) => {
    card.addEventListener('click', (ev) => {
      if (ev.target.closest('.ingest-btn')) return;
      activeCol = card.getAttribute('data-col');
      loadCollections();
    });
  });
  el.querySelectorAll('.ingest-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const col = btn.getAttribute('data-ingest');
      btn.disabled = true;
      document.getElementById('statusLine').textContent = 'Syncing collection ' + col + '...';
      try {
        const res = await apiJson('/api/collections/' + encodeURIComponent(col) + '/ingest', {
          method: 'POST', headers: {'content-type':'application/json'}, body: '{}'
        });
        document.getElementById('statusLine').textContent = 'Synced ' + col + ': docs=' + res.docCount + ' added=' + res.added + ' updated=' + res.updated + ' (' + res.durationMs + 'ms)';
        await loadCollections();
      } catch (err) {
        document.getElementById('statusLine').textContent = 'Sync failed: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    });
  });
}

async function inspectHit(col, docId, sectionId, chunkId) {
  document.getElementById('statusLine').textContent = 'Reading byte-exact span for ' + docId + '...';
  try {
    const data = await apiJson('/api/collections/' + encodeURIComponent(col) + '/read', {
      method: 'POST',
      headers: {'content-type':'application/json'},
      body: JSON.stringify({ doc_id: docId, section_id: sectionId, chunk_id: chunkId, action: sectionId ? 'READ_SECTION_SUBTREE' : 'READ_CHUNK' }),
    });
    const p = document.getElementById('inspectorPanel');
    p.style.display = 'block';
    const r = data.read || {};
    const v = data.verification;
    const badge = v ? (v.valid ? '<span class="badge on">Receipt SHA-256 Verified</span>' : '<span class="badge">Receipt Mismatch</span>') : '';
    const link = data.vscodeUri ? ' · <a href="' + escapeHtml(data.vscodeUri) + '">Open in VS Code</a>' : '';
    document.getElementById('inspectorMeta').innerHTML =
      '<span class="mono">' + escapeHtml(docId) + '</span> · bytes=' + (r.bytes_read ?? 0) + ' ' + badge + link;
    document.getElementById('inspectorText').textContent = r.utf8_text || '';
    document.getElementById('statusLine').textContent = 'Loaded verified UTF-8 slice for ' + docId;
  } catch (err) {
    document.getElementById('statusLine').textContent = 'Read error: ' + err.message;
  }
}

document.getElementById('searchForm').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  if (!activeCol) {
    document.getElementById('statusLine').textContent = 'Please add/select a collection first.';
    return;
  }
  const query = document.getElementById('queryInput').value.trim();
  const mode = document.getElementById('modeSelect').value;
  const maxResults = Number.parseInt(document.getElementById('topKInput').value || '10', 10);
  if (!query) return;
  document.getElementById('statusLine').textContent = 'Running ' + mode + ' search on ' + activeCol + '...';
  try {
    const data = await apiJson('/api/collections/' + encodeURIComponent(activeCol) + '/query', {
      method: 'POST',
      headers: {'content-type':'application/json'},
      body: JSON.stringify({ query, mode, maxResults, autoReadTopK: mode === 'assist' ? 3 : 0, synthesizeAnswer: mode === 'assist' || mode === 'agent' }),
    });
    document.getElementById('statusLine').textContent =
      'mode=' + data.effectiveMode + (data.fallbackReason ? ' (fallback=' + data.fallbackReason + ')' : '') + ' · ' + data.timingMs + 'ms';

    const provPanel = document.getElementById('provenancePanel');
    if (data.answer || (data.decomposedSubQueries && data.decomposedSubQueries.length)) {
      provPanel.style.display = 'block';
      const subHtml = (data.decomposedSubQueries || []).map((q) => '<code>' + escapeHtml(q) + '</code>').join(' ');
      const citeHtml = (data.citations || []).map((c) => '<span class="badge on">' + escapeHtml(c) + '</span>').join(' ');
      document.getElementById('provenanceBody').innerHTML =
        (subHtml ? '<div style="margin-bottom:8px;">Sub-queries: ' + subHtml + '</div>' : '') +
        (data.answer ? '<div>' + escapeHtml(data.answer) + '</div>' : '') +
        (citeHtml ? '<div class="badges" style="margin-top:8px;">' + citeHtml + '</div>' : '');
    } else {
      provPanel.style.display = 'none';
    }

    const container = document.getElementById('resultsContainer');
    if (data.exactMatches) {
      if (data.exactMatches.length === 0) {
        container.innerHTML = '<div class="status-line">0 exact matches.</div>';
        return;
      }
      container.innerHTML = '<table><thead><tr><th>#</th><th>File</th><th>Line</th><th>Byte Span</th><th>Preview</th></tr></thead><tbody>' +
        data.exactMatches.map((m, idx) =>
          '<tr><td>' + (idx + 1) + '</td><td class="mono">' +
          (m.vscodeUri ? '<a href="' + escapeHtml(m.vscodeUri) + '">' + escapeHtml(m.path) + '</a>' : escapeHtml(m.path)) +
          '</td><td>' + m.line + '</td><td class="mono">[' + m.byteStart + ',' + m.byteEnd + ')</td><td>' + escapeHtml(m.preview) + '</td></tr>'
        ).join('') + '</tbody></table>';
      return;
    }

    const hits = (data.searchResult && data.searchResult.hits) || [];
    if (hits.length === 0) {
      container.innerHTML = '<div class="status-line">0 matching chunks.</div>';
      return;
    }
    container.innerHTML = '<table><thead><tr><th>#</th><th>Doc / Path</th><th>Section</th><th>Score</th><th>Anchors</th><th>Preview</th></tr></thead><tbody>' +
      hits.map((h, idx) =>
        '<tr class="hit-row" data-doc="' + escapeHtml(h.doc_id) + '" data-sec="' + escapeHtml(h.section_id) + '" data-chunk="' + escapeHtml(h.chunk_id) + '">' +
        '<td>' + (idx + 1) + '</td>' +
        '<td class="mono">' + escapeHtml(h.doc_id) + (h.vscodeUri ? '<br><a href="' + escapeHtml(h.vscodeUri) + '">VS Code</a>' : '') + '</td>' +
        '<td>' + escapeHtml(h.heading_path || h.section_id) + '</td>' +
        '<td class="mono">' + Number(h.rrf_score ?? h.lexical_score ?? 0).toFixed(4) + '</td>' +
        '<td>' + escapeHtml((h.matched_anchors || []).join(', ')) + '</td>' +
        '<td>' + escapeHtml(h.preview_snippet) + '</td></tr>'
      ).join('') + '</tbody></table>';

    container.querySelectorAll('.hit-row').forEach((row) => {
      row.addEventListener('click', (ev) => {
        if (ev.target.tagName === 'A') return;
        inspectHit(activeCol, row.getAttribute('data-doc'), row.getAttribute('data-sec'), row.getAttribute('data-chunk'));
      });
    });
  } catch (err) {
    document.getElementById('statusLine').textContent = 'Query failed: ' + err.message;
  }
});

document.getElementById('refreshBtn').addEventListener('click', loadCollections);
loadCollections();
</script>
</body>
</html>`;
}

export async function createWebUiServer(
  options: WebUiServerOptions = {},
): Promise<WebUiServerHandle> {
  const host = options.host?.trim() || "127.0.0.1";
  if (!isLoopbackHost(host) && !options.allowRemote) {
    throw new Error(
      `Refusing to bind Web UI server to non-loopback host '${host}' without allowRemote: true.`,
    );
  }
  const requestedPort = options.port ?? 4173;
  const registry = new CollectionRegistry(options.dataDir);
  const exactPreference = options.exactPreference ?? "auto";
  const handles = new Map<string, OpenedCollectionHandle>();
  const workbenchHtml = buildWorkbenchHtml();

  const getOpened = async (colName: string): Promise<OpenedCollectionHandle> => {
    const clean = validateCollectionName(colName);
    const existing = handles.get(clean);
    if (existing) return existing;
    const opened = await openCollectionPrimitives(registry, clean, {
      exactPreference,
      ...(options.embeddingProvider ? { embeddingProvider: options.embeddingProvider } : {}),
    });
    handles.set(clean, opened);
    return opened;
  };

  const invalidate = async (colName: string): Promise<void> => {
    const existing = handles.get(colName);
    if (existing) {
      handles.delete(colName);
      await existing.close();
    }
  };

  const server = http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url || "/", `http://${host}`);
      const pathname = reqUrl.pathname;
      const method = (req.method || "GET").toUpperCase();

      if (method === "GET" && (pathname === "/" || pathname === "/index.html")) {
        sendHtml(res, workbenchHtml);
        return;
      }

      if (method === "GET" && pathname === "/api/collections") {
        const collections = registry.listCollections().map((c) => {
          const state = registry.loadIngestState(c.name);
          const snapDir = c.snapshotDir;
          const resolvedSnap = snapDir && fs.existsSync(snapDir) ? fs.realpathSync(snapDir) : snapDir;
          return {
            ...c,
            trackedFiles: Object.keys(state.files).length,
            snapshotExists: Boolean(resolvedSnap && fs.existsSync(path.join(resolvedSnap, "manifest.json"))),
            bm25Ready: Boolean(resolvedSnap && fs.existsSync(path.join(resolvedSnap, "bm25.zvec"))),
            sparseReady: Boolean(
              resolvedSnap &&
                (fs.existsSync(path.join(resolvedSnap, "neural_sparse.inv")) ||
                  fs.existsSync(path.join(resolvedSnap, "neural_sparse.zvec"))),
            ),
            denseReady: Boolean(resolvedSnap && hasDenseIndex(resolvedSnap)),
            denseProfile:
              (resolvedSnap ? readDenseProfileSidecar(resolvedSnap) : null) ?? c.denseProfile ?? null,
            wikiReady: Boolean(c.wikiOutputDir && fs.existsSync(c.wikiOutputDir)),
          };
        });
        sendJson(res, 200, { collections });
        return;
      }

      const colActionMatch = /^\/api\/collections\/([^/]+)\/(ingest|query|read|inspect)$/.exec(pathname);
      if (!colActionMatch) {
        sendJson(res, 404, { error: `Route not found: ${method} ${pathname}` });
        return;
      }

      let colName: string;
      try {
        colName = validateCollectionName(decodeURIComponent(colActionMatch[1]!));
      } catch (err) {
        sendJson(res, 400, { error: err instanceof Error ? err.message : "Invalid collection name" });
        return;
      }
      const action = colActionMatch[2]!;
      if (!registry.getCollection(colName)) {
        sendJson(res, 404, { error: `Unknown collection '${colName}'.` });
        return;
      }

      if (method === "POST" && action === "ingest") {
        const body = await readJsonBody(req);
        await invalidate(colName);
        const result = await ingestCollection(registry, colName, {
          force: Boolean(body.force),
          compileWiki: Boolean(body.compileWiki),
          ...(options.embeddingProvider && (body.buildDense ?? true)
            ? { dense: { provider: options.embeddingProvider, rebuild: Boolean(body.rebuildDense) } }
            : {}),
        });
        sendJson(res, 200, result);
        return;
      }

      if (method === "POST" && action === "query") {
        loadRepoDotEnvSafely();
        const body = await readJsonBody(req);
        const query = String(body.query ?? "").trim();
        if (!query) {
          throw new HttpStatusError(400, "query must be a non-empty string.");
        }
        const mode = (String(body.mode ?? "fast") as RetrievalMode);
        if (!["exact", "fast", "assist", "agent"].includes(mode)) {
          throw new HttpStatusError(400, `Unsupported retrieval mode '${mode}'.`);
        }
        const modelId = typeof body.modelId === "string" ? body.modelId : undefined;
        const opened = await getOpened(colName);
        const parsed = parseFilterDsl(query);
        const scope = mergeScopeFilters(parsed.scope, undefined);
        const scopedDocIds = resolveScopedDocIds(opened.docsMetadata, scope);

        const result = await executeStratifiedQuery(opened.primitives, {
          query,
          mode,
          docsMetadata: opened.docsMetadata,
          maxResults: typeof body.maxResults === "number" ? body.maxResults : 10,
          autoReadTopK:
            typeof body.autoReadTopK === "number" ? body.autoReadTopK : mode === "assist" ? 3 : 0,
          synthesizeAnswer: Boolean(body.synthesizeAnswer ?? (mode === "assist" || mode === "agent")),
          isRegex: Boolean(body.isRegex),
          caseSensitive: Boolean(body.caseSensitive),
          ...(modelId ? { llm: { modelId } } : {}),
          ...(mode === "agent"
            ? {
                agentRunner: createL3AgentRunner({
                  store: opened.store,
                  backend: opened.primitives.backend,
                  modelId,
                  implicitDocIdScope: scopedDocIds,
                }),
              }
            : {}),
        });

        const enriched = {
          ...result,
          ...(result.exactMatches
            ? {
                exactMatches: result.exactMatches.map((m) => ({
                  ...m,
                  vscodeUri: toVscodeUri(m.path, m.line),
                })),
              }
            : {}),
          ...(result.searchResult
            ? {
                searchResult: {
                  ...result.searchResult,
                  hits: result.searchResult.hits.map((h) => {
                    const absPath = resolveDocAbsPath(opened, h.doc_id);
                    return {
                      ...h,
                      ...(absPath ? { absPath, vscodeUri: toVscodeUri(absPath, 1) } : {}),
                    };
                  }),
                },
              }
            : {}),
        };
        sendJson(res, 200, enriched);
        return;
      }

      if (method === "POST" && action === "read") {
        const body = await readJsonBody(req);
        const docId = String(body.doc_id ?? "").trim();
        if (!docId) {
          throw new HttpStatusError(400, "doc_id is required.");
        }
        const opened = await getOpened(colName);
        const reqPayload: ReadNodeRequest = {
          action: (String(body.action ?? "READ_SECTION_SUBTREE") as ReadNodeAction),
          doc_id: docId,
          ...(typeof body.section_id === "string" ? { section_id: body.section_id } : {}),
          ...(typeof body.chunk_id === "string" ? { chunk_id: body.chunk_id } : {}),
          ...(typeof body.max_bytes === "number" ? { max_bytes: body.max_bytes } : {}),
        };
        const read = await opened.primitives.readNode(reqPayload);
        const verification = read.receipt
          ? opened.primitives.verifyReceipt(read.receipt.receipt_id, read.doc_id)
          : undefined;
        const absPath = resolveDocAbsPath(opened, read.doc_id || docId);
        sendJson(res, 200, {
          read,
          ...(verification ? { verification } : {}),
          ...(absPath ? { absPath, vscodeUri: toVscodeUri(absPath, 1) } : {}),
        });
        return;
      }

      if (method === "GET" && action === "inspect") {
        const docId = reqUrl.searchParams.get("doc_id")?.trim() ?? "";
        if (!docId) {
          throw new HttpStatusError(400, "Missing doc_id query parameter.");
        }
        const opened = await getOpened(colName);
        const inspected = await opened.primitives.inspectDoc(docId);
        const absPath = resolveDocAbsPath(opened, docId);
        sendJson(res, 200, {
          ...inspected,
          ...(absPath ? { absPath, vscodeUri: toVscodeUri(absPath, 1) } : {}),
        });
        return;
      }

      sendJson(res, 405, { error: `Unsupported method '${method}' for '${action}'.` });
    } catch (err) {
      if (err instanceof HttpStatusError) {
        sendJson(res, err.statusCode, { error: err.message });
      } else {
        sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
      }
    }
  });

  await new Promise<void>((resolve, reject) => {
    const onError = (err: Error) => {
      server.off("listening", onListening);
      reject(err);
    };
    const onListening = () => {
      server.off("error", onError);
      resolve();
    };
    server.once("error", onError);
    server.once("listening", onListening);
    server.listen(requestedPort, host);
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Unexpected server address type after listen()");
  }
  const boundHost = host.includes(":") && !host.startsWith("[") ? `[${host}]` : host;
  const url = `http://${boundHost}:${addr.port}`;

  return {
    url,
    host,
    port: addr.port,
    close: async () => {
      await Promise.all([...handles.values()].map((h) => h.close()));
      handles.clear();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}
