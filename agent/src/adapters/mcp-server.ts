/**
 * Zero-Dependency Stdio MCP Server (`adapters/mcp-server.ts`).
 *
 * Exposes atomic retrieval primitives (`ar_exact_grep`, `ar_search`, `ar_read_node`,
 * `ar_batch_read`, `ar_inspect_doc`, `ar_query_entity_ledger`, `ar_verify_receipt`) alongside
 * collection ingest/management (`ar_list_collections`, `ar_ingest_folder`) and stratified Q&A
 * (`ar_ask`) for consumption by Claude Code, Codex, Cursor, Pi, or GPT models.
 */

import readline from "node:readline";
import type { Readable, Writable } from "node:stream";
import type { EmbeddingProvider } from "../contracts/retrieval.ts";
import { resolveScopedDocIds, parseFilterDsl, mergeScopeFilters } from "../primitives/filter-dsl.ts";
import {
  executeStratifiedQuery,
  type RetrievalMode,
} from "../primitives/stratified-retrieval.ts";
import { CollectionRegistry } from "../ingest/collection-registry.ts";
import {
  ingestCollection,
  openCollectionPrimitives,
  type OpenedCollectionHandle,
} from "../ingest/incremental-folder-ingestor.ts";
import { createL3AgentRunner, loadRepoDotEnvSafely } from "./l3-agent-runner.ts";

export interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: string | number | null;
  result?: unknown;
  error?: {
    code: number;
    message: string;
    data?: unknown;
  };
}

export interface McpToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export const MCP_TOOLS: ReadonlyArray<McpToolDefinition> = [
  {
    name: "ar_list_collections",
    description: "List registered AgentRetrieval local collections and their latest snapshot stats.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
  },
  {
    name: "ar_ingest_folder",
    description:
      "Register (if new) and incrementally ingest local folders/files into a collection using sha256+mtime+size delta detection.",
    inputSchema: {
      type: "object",
      properties: {
        name: { type: "string", description: "Collection name (e.g. 'my_docs')." },
        paths: {
          type: "array",
          items: { type: "string" },
          minItems: 1,
          description: "Folder or file paths to index.",
        },
        extensions: {
          type: "array",
          items: { type: "string" },
          description: "Optional file extension allowlist (e.g. ['.md', '.ts']).",
        },
        force: { type: "boolean", description: "Rebuild even if no files changed." },
        compile_wiki: { type: "boolean", description: "Run optional 4-pass Wiki compiler after ingest." },
      },
      required: ["name", "paths"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_exact_grep",
    description:
      "L0 zero-API literal or regex search via tgrep (when installed) or ripgrep with Filter DSL (dir:, ext:).",
    inputSchema: {
      type: "object",
      properties: {
        pattern: { type: "string", description: "Literal text or regex pattern (supports inline dir:/ext: DSL)." },
        collection: { type: "string", description: "Collection name (defaults to server default collection)." },
        dirs: { type: "array", items: { type: "string" } },
        extensions: { type: "array", items: { type: "string" } },
        is_regex: { type: "boolean" },
        case_sensitive: { type: "boolean" },
        max_results: { type: "integer", minimum: 1, maximum: 500 },
      },
      required: ["pattern"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_search",
    description:
      "L1 zero-API BM25 / Sparse / Hybrid search with Filter DSL (dir:, ext:, lang:, date:, after:, before:) and compact batch previews.",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        query: { type: "string" },
        top_k: { type: "integer", minimum: 1, maximum: 20 },
        auto_read_top_k: { type: "integer", minimum: 0, maximum: 8 },
      },
      required: ["collection", "query"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_read_node",
    description:
      "Byte-exact progressive disclosure read of a document chunk, merged neighbors, or section subtree returning a tamper-proof ReadReceipt.",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        doc_id: { type: "string" },
        action: {
          type: "string",
          enum: [
            "INSPECT_DOC_CARD",
            "READ_CHUNK",
            "READ_PREV_CHUNK",
            "READ_NEXT_CHUNK",
            "READ_MERGED_NEIGHBORS",
            "READ_SECTION_SELF",
            "READ_SECTION_SUBTREE",
          ],
        },
        section_id: { type: "string" },
        chunk_id: { type: "string" },
        max_bytes: { type: "integer", minimum: 128, maximum: 32768 },
      },
      required: ["collection", "doc_id"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_batch_read",
    description: "Concurrent batch read of up to 16 document nodes/sections in one call.",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        reads: {
          type: "array",
          minItems: 1,
          maxItems: 16,
          items: {
            type: "object",
            properties: {
              doc_id: { type: "string" },
              action: { type: "string" },
              section_id: { type: "string" },
              chunk_id: { type: "string" },
              max_bytes: { type: "integer" },
            },
            required: ["doc_id"],
          },
        },
      },
      required: ["collection", "reads"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_inspect_doc",
    description: "Inspect a document's structural H1/H2 outlines and Stage-1 navigation metadata.",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        doc_id: { type: "string" },
      },
      required: ["collection", "doc_id"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_query_entity_ledger",
    description: "Query compiled chronological KG entity events in a collection (if compiled).",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        entity_query: { type: "string" },
        actor: { type: "string" },
        lifecycle_state: { type: "string" },
        date_from: { type: "string" },
        date_to: { type: "string" },
        limit: { type: "integer", minimum: 1, maximum: 100 },
      },
      required: ["collection"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_verify_receipt",
    description: "Verify authenticity of a previously issued ReadReceipt ID against the backing store.",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        receipt_id: { type: "string" },
        doc_id: { type: "string" },
      },
      required: ["collection", "receipt_id"],
      additionalProperties: false,
    },
  },
  {
    name: "ar_ask",
    description:
      "Stratified retrieval & synthesis across L0 ('exact'), L1 ('fast'), L2 ('assist'), or L3 ('agent') modes.",
    inputSchema: {
      type: "object",
      properties: {
        collection: { type: "string" },
        query: { type: "string" },
        mode: { type: "string", enum: ["exact", "fast", "assist", "agent"] },
        model: { type: "string" },
        top_k: { type: "integer", minimum: 1, maximum: 20 },
      },
      required: ["collection", "query"],
      additionalProperties: false,
    },
  },
];

export interface AgentRetrievalMcpServerOptions {
  dataDir?: string;
  defaultCollection?: string;
  exactPreference?: "auto" | "tgrep" | "rg";
  embeddingProvider?: EmbeddingProvider;
  protocolVersion?: string;
}

export class AgentRetrievalMcpServer {
  readonly registry: CollectionRegistry;
  private readonly defaultCollection?: string;
  private readonly exactPreference: "auto" | "tgrep" | "rg";
  private readonly embeddingProvider?: EmbeddingProvider;
  private readonly protocolVersion: string;
  private readonly handles = new Map<string, OpenedCollectionHandle>();

  constructor(options: AgentRetrievalMcpServerOptions = {}) {
    this.registry = new CollectionRegistry(options.dataDir);
    this.defaultCollection = options.defaultCollection;
    this.exactPreference = options.exactPreference ?? "auto";
    this.embeddingProvider = options.embeddingProvider;
    this.protocolVersion = options.protocolVersion ?? "2024-11-05";
  }

  private async getOpenedCollection(collectionName?: string): Promise<OpenedCollectionHandle> {
    const resolved = collectionName?.trim() || this.defaultCollection?.trim();
    if (!resolved) {
      throw new Error("Missing required 'collection' parameter (and no default collection configured).");
    }
    const existing = this.handles.get(resolved);
    if (existing) return existing;
    const opened = await openCollectionPrimitives(this.registry, resolved, {
      exactPreference: this.exactPreference,
      ...(this.embeddingProvider ? { embeddingProvider: this.embeddingProvider } : {}),
    });
    this.handles.set(resolved, opened);
    return opened;
  }

  private async invalidateCollection(name: string): Promise<void> {
    const prev = this.handles.get(name);
    if (prev) {
      this.handles.delete(name);
      await prev.close();
    }
  }

  async callTool(name: string, args: Record<string, unknown> = {}): Promise<unknown> {
    switch (name) {
      case "ar_list_collections": {
        return { collections: this.registry.listCollections() };
      }

      case "ar_ingest_folder": {
        const colName = String(args.name ?? "").trim();
        const rawPaths = Array.isArray(args.paths) ? args.paths.map((p) => String(p)) : [];
        const extensions = Array.isArray(args.extensions)
          ? args.extensions.map((e) => String(e))
          : undefined;
        if (!colName || rawPaths.length === 0) {
          throw new Error("ar_ingest_folder requires 'name' and non-empty 'paths'.");
        }
        this.registry.addCollection({
          name: colName,
          roots: rawPaths,
          ...(extensions ? { extensions } : {}),
        });
        await this.invalidateCollection(colName);
        return ingestCollection(this.registry, colName, {
          force: Boolean(args.force),
          compileWiki: Boolean(args.compile_wiki),
        });
      }

      case "ar_exact_grep": {
        const pattern = String(args.pattern ?? "").trim();
        if (!pattern) throw new Error("ar_exact_grep requires non-empty 'pattern'.");
        const parsed = parseFilterDsl(pattern);
        const explicitScope = {
          ...(Array.isArray(args.dirs) ? { dirs: args.dirs.map(String) } : {}),
          ...(Array.isArray(args.extensions) ? { extensions: args.extensions.map(String) } : {}),
        };
        const mergedScope = mergeScopeFilters(parsed.scope, explicitScope);
        const opened = await this.getOpenedCollection(
          typeof args.collection === "string" ? args.collection : undefined,
        );
        const matches = await opened.primitives.exactGrep({
          pattern: parsed.cleanQuery || pattern,
          isRegex: Boolean(args.is_regex),
          caseSensitive: Boolean(args.case_sensitive),
          maxResults: typeof args.max_results === "number" ? args.max_results : 25,
          scope: mergedScope,
        });
        return {
          backend: opened.primitives.exactBackend.name,
          cleanQuery: parsed.cleanQuery || pattern,
          matchCount: matches.length,
          matches,
        };
      }

      case "ar_search": {
        const query = String(args.query ?? "").trim();
        if (!query) throw new Error("ar_search requires 'query'.");
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        return executeStratifiedQuery(opened.primitives, {
          query,
          mode: "fast",
          docsMetadata: opened.docsMetadata,
          maxResults: typeof args.top_k === "number" ? args.top_k : 10,
          autoReadTopK: typeof args.auto_read_top_k === "number" ? args.auto_read_top_k : 0,
        });
      }

      case "ar_read_node": {
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        return opened.primitives.readNode({
          action: (String(args.action ?? "READ_SECTION_SUBTREE") as Parameters<
            OpenedCollectionHandle["primitives"]["readNode"]
          >[0]["action"]),
          doc_id: String(args.doc_id ?? ""),
          ...(typeof args.section_id === "string" ? { section_id: args.section_id } : {}),
          ...(typeof args.chunk_id === "string" ? { chunk_id: args.chunk_id } : {}),
          ...(typeof args.max_bytes === "number" ? { max_bytes: args.max_bytes } : {}),
        });
      }

      case "ar_batch_read": {
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        const rawReads = Array.isArray(args.reads) ? args.reads : [];
        const requests = rawReads.map((raw) => {
          const item = raw as Record<string, unknown>;
          return {
            action: (String(item.action ?? "READ_SECTION_SUBTREE") as Parameters<
              OpenedCollectionHandle["primitives"]["readNode"]
            >[0]["action"]),
            doc_id: String(item.doc_id ?? ""),
            ...(typeof item.section_id === "string" ? { section_id: item.section_id } : {}),
            ...(typeof item.chunk_id === "string" ? { chunk_id: item.chunk_id } : {}),
            ...(typeof item.max_bytes === "number" ? { max_bytes: item.max_bytes } : {}),
          };
        });
        const results = await opened.primitives.batchRead(requests);
        return { count: results.length, results };
      }

      case "ar_inspect_doc": {
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        return opened.primitives.inspectDoc(String(args.doc_id ?? ""));
      }

      case "ar_query_entity_ledger": {
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        const rows = opened.primitives.queryEntityLedger({
          ...(typeof args.entity_query === "string" ? { entityQuery: args.entity_query } : {}),
          ...(typeof args.actor === "string" ? { actor: args.actor } : {}),
          ...(typeof args.lifecycle_state === "string" ? { lifecycleState: args.lifecycle_state } : {}),
          ...(typeof args.date_from === "string" ? { dateFrom: args.date_from } : {}),
          ...(typeof args.date_to === "string" ? { dateTo: args.date_to } : {}),
          ...(typeof args.limit === "number" ? { limit: args.limit } : {}),
        });
        return { matchCount: rows.length, rows };
      }

      case "ar_verify_receipt": {
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        return opened.primitives.verifyReceipt(
          String(args.receipt_id ?? ""),
          typeof args.doc_id === "string" ? args.doc_id : undefined,
        );
      }

      case "ar_ask": {
        loadRepoDotEnvSafely();
        const query = String(args.query ?? "").trim();
        const mode = (String(args.mode ?? "assist") as RetrievalMode);
        const modelId = typeof args.model === "string" ? args.model : undefined;
        const opened = await this.getOpenedCollection(String(args.collection ?? ""));
        const parsed = parseFilterDsl(query);
        const scopedDocIds = resolveScopedDocIds(opened.docsMetadata, parsed.scope);
        return executeStratifiedQuery(opened.primitives, {
          query,
          mode,
          docsMetadata: opened.docsMetadata,
          maxResults: typeof args.top_k === "number" ? args.top_k : 10,
          autoReadTopK: 3,
          synthesizeAnswer: true,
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
      }

      default:
        throw new Error(`Unknown MCP tool '${name}'.`);
    }
  }

  async handleJsonRpcMessage(rawMsg: JsonRpcRequest): Promise<JsonRpcResponse | null> {
    const id = rawMsg.id ?? null;
    if (rawMsg.method === "notifications/initialized" || rawMsg.id === undefined) {
      return null;
    }

    try {
      if (rawMsg.method === "initialize") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            protocolVersion: this.protocolVersion,
            serverInfo: {
              name: "agent-retrieval-mcp",
              version: "3.0.0",
            },
            capabilities: {
              tools: {},
            },
          },
        };
      }

      if (rawMsg.method === "ping") {
        return { jsonrpc: "2.0", id, result: {} };
      }

      if (rawMsg.method === "tools/list") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            tools: MCP_TOOLS,
          },
        };
      }

      if (rawMsg.method === "tools/call") {
        const params = rawMsg.params ?? {};
        const toolName = String(params.name ?? "");
        const toolArgs =
          params.arguments && typeof params.arguments === "object"
            ? (params.arguments as Record<string, unknown>)
            : {};
        try {
          const payload = await this.callTool(toolName, toolArgs);
          return {
            jsonrpc: "2.0",
            id,
            result: {
              content: [
                {
                  type: "text",
                  text: JSON.stringify(payload, null, 2),
                },
              ],
              structuredContent: payload,
            },
          };
        } catch (toolErr) {
          const errMsg = toolErr instanceof Error ? toolErr.message : String(toolErr);
          return {
            jsonrpc: "2.0",
            id,
            result: {
              isError: true,
              content: [{ type: "text", text: errMsg }],
            },
          };
        }
      }

      return {
        jsonrpc: "2.0",
        id,
        error: {
          code: -32601,
          message: `Method not found: ${rawMsg.method}`,
        },
      };
    } catch (err) {
      return {
        jsonrpc: "2.0",
        id,
        error: {
          code: -32603,
          message: err instanceof Error ? err.message : String(err),
        },
      };
    }
  }

  async close(): Promise<void> {
    const pending = [...this.handles.values()].map((h) => h.close());
    this.handles.clear();
    await Promise.all(pending);
  }
}

export async function startMcpStdioServer(
  options: AgentRetrievalMcpServerOptions & {
    input?: Readable;
    output?: Writable;
  } = {},
): Promise<void> {
  const input = options.input ?? process.stdin;
  const output = options.output ?? process.stdout;
  const server = new AgentRetrievalMcpServer(options);
  const rl = readline.createInterface({ input, crlfDelay: Infinity });

  try {
    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      let msg: JsonRpcRequest;
      try {
        msg = JSON.parse(trimmed) as JsonRpcRequest;
      } catch (parseErr) {
        const errResp: JsonRpcResponse = {
          jsonrpc: "2.0",
          id: null,
          error: {
            code: -32700,
            message: `Parse error: ${parseErr instanceof Error ? parseErr.message : String(parseErr)}`,
          },
        };
        output.write(`${JSON.stringify(errResp)}\n`);
        continue;
      }
      const resp = await server.handleJsonRpcMessage(msg);
      if (resp !== null) {
        output.write(`${JSON.stringify(resp)}\n`);
      }
    }
  } finally {
    rl.close();
    await server.close();
  }
}
