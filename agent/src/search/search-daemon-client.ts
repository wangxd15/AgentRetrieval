/**
 * Persistent stdio JSON-RPC v1.5.0 Client for Python M3 Retrieval Daemon (`W1.2b`).
 *
 * Manages a warm child process running `agent_retrieval.daemon.search_daemon` and speaks strict
 * single-line JSON-RPC `1.5.0` frames validated against `M3BridgeRpcRequestSchema` /
 * `M3BridgeRpcResponseSchema`.
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Value } from "../contracts/deps.ts";
import {
  M3BridgeRpcResponseSchema,
  M3BridgeRpcRequestSchema,
  ValidateSlotGraphResponseSchema,
  type ConcurrentSearchRequest,
  type EmbeddingProfile,
  type EmbeddingProvider,
  type LexicalProfileId,
  type M3BridgeRpcMethod,
  type ValidateSlotGraphRequest,
  type ValidateSlotGraphResponse,
} from "../contracts/core-schemas.ts";
import { TsSearchEngine } from "../retrieval/ts-search-engine.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_REPO_ROOT = path.resolve(__dirname, "../../..");

const DEFAULT_TIMEOUTS_MS: Record<M3BridgeRpcMethod, number> = {
  ping: 5_000,
  open_snapshot: 10_000,
  multi_condition_search: 15_000,
  jev_score_sections: 30_000,
  encode_neural_sparse: 15_000,
  extract_entities: 15_000,
  validate_slot_graph: 5_000,
};

export interface M3PingResult {
  status: string;
  pid: number;
  rpc_version: string;
  loaded_snapshots: string[];
  sparse_model_loaded: boolean;
  rg_executable: string;
}

export interface M3OpenSnapshotResult {
  snapshot_dir: string;
  corpus_version: string;
  doc_count: number;
  chunk_count: number;
  bm25_ready: boolean;
  neural_sparse_ready: boolean;
  dense_ready?: boolean;
  dense_profile?: EmbeddingProfile | null;
  rg_docs_ready: boolean;
  active_lexical_profiles: Record<string, unknown>;
}

export interface M3MultiConditionSearchHit {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  section_id: string;
  heading_path: string;
  byte_range: [number, number];
  matched_qi_ids: string[];
  matched_condition_id?: string;
  strictness_tier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
  lexical_score: number;
  norm_lexical_score?: number;
  jev_score?: number;
  rrf_score: number;
  matched_anchors: string[];
  preview_snippet: string;
  epistemic_hint?: string;
}

export interface M3MatchedWikiCard {
  doc_id: string;
  doc_title: string;
  wiki_card_type: string;
  preview: string;
  linked_doc_ids: string[];
  lexical_score: number;
}

export interface M3JevBandCounts {
  strong_ge_05: number;
  moderate_025_05: number;
  weak_015_025: number;
  noise_lt_015: number;
  pre_jev_filtered: number;
  jev_cache_hits: number;
  jev_scored_count: number;
}

export interface M3MultiConditionSearchResult {
  corpus_version: string;
  profile: string;
  merge_policy: string;
  top_k: number;
  total_candidates: number;
  layer2_hits: number;
  local_window_hits?: number;
  local_window_explain?: string[];
  jev_reranked: boolean;
  threshold_applied?: boolean;
  qualified_candidates?: number;
  sag2_used?: boolean;
  sag2_hops_executed?: number;
  matched_wiki_cards?: M3MatchedWikiCard[];
  jev_band_counts?: M3JevBandCounts;
  fusion_trace: {
    top1_protected: boolean;
    per_qi_counts: number[];
    quota_selected_chunk_ids: Record<string, string[]>;
  };
  results: M3MultiConditionSearchHit[];
  latency_ms: number;
}

export interface M3JevSectionInput {
  id: string;
  chunk_id?: string;
  doc_id?: string;
  title?: string;
  heading_path?: string;
  text: string;
}

export interface M3JevSectionScoreItem {
  id: string;
  jev_score: number;
  action: "PROMOTE" | "KEEP" | "DEMOTE";
  status: string;
  model_id?: string | null;
  error_reason?: string | null;
}

export interface M3JevScoreSectionsResult {
  mode: string;
  threshold_promote?: number;
  threshold_demote?: number;
  results: M3JevSectionScoreItem[];
}

export interface M3EncodeNeuralSparseResult {
  mode: "query" | "document";
  model_ref: string;
  device: string | null;
  vectors: Array<Record<string, number>>;
}

export interface M3EntityMentionItem {
  entity_text: string;
  entity_label: string;
  start_byte: number;
  end_byte: number;
  confidence: number;
  source_engine: string;
}

export interface M3ExtractEntitiesResult {
  mode: string;
  doc_id: string;
  chunk_id: string;
  mentions: M3EntityMentionItem[];
  persisted_count: number;
}

export type SearchEngineBackend = "ts" | "python";
export type SearchEnginePreference = "auto" | SearchEngineBackend;

function hasBuiltArspinvAddon(repoRoot: string): boolean {
  const candidates = [
    process.env.AR_ARSPINV_NAPI_PATH?.trim(),
    path.join(repoRoot, "native", "arspinv_napi", "build", "arspinv_napi.node"),
  ].filter((p): p is string => Boolean(p));
  return candidates.some((p) => fs.existsSync(p));
}

function resolveSearchEngineBackend(
  explicitEngine: SearchEngineBackend | undefined,
  customEnv: Record<string, string | undefined> | undefined,
  repoRoot: string,
  hasExplicitCommand: boolean,
): SearchEngineBackend {
  if (explicitEngine === "ts" || explicitEngine === "python") {
    return explicitEngine;
  }
  if (hasExplicitCommand) {
    return "python";
  }
  const raw = (customEnv?.AR_SEARCH_ENGINE ?? process.env.AR_SEARCH_ENGINE ?? "auto")
    .trim()
    .toLowerCase();
  if (raw === "python") return "python";
  if (raw === "ts") return "ts";
  if (!raw || raw === "auto") {
    return hasBuiltArspinvAddon(repoRoot) ? "ts" : "python";
  }
  throw new Error(`Unsupported AR_SEARCH_ENGINE='${raw}'; expected 'auto', 'ts', or 'python'.`);
}

export interface M3BridgeClientOptions {
  repoRoot?: string;
  engine?: SearchEngineBackend;
  command?: string;
  args?: string[];
  env?: Record<string, string | undefined>;
  embeddingProvider?: EmbeddingProvider;
  defaultTimeoutsMs?: Partial<Record<M3BridgeRpcMethod, number>>;
  maxStderrLines?: number;
}

interface PendingRpcCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
  removeAbortListener?: () => void;
}

export class M3BridgeClient {
  readonly repoRoot: string;
  readonly engineMode: SearchEngineBackend;
  private readonly command?: string;
  private readonly args?: string[];
  private readonly customEnv?: Record<string, string | undefined>;
  private readonly embeddingProvider?: EmbeddingProvider;
  private readonly timeouts: Record<M3BridgeRpcMethod, number>;
  private readonly maxStderrLines: number;

  private proc: ChildProcessWithoutNullStreams | null = null;
  private tsEngine: TsSearchEngine | null = null;
  private startPromise: Promise<void> | null = null;
  private closed = false;
  private nextSeq = 1;
  private stdoutBuf = "";
  private readonly stderrLines: string[] = [];
  private readonly pending = new Map<string, PendingRpcCall>();

  constructor(options: M3BridgeClientOptions = {}) {
    this.repoRoot = options.repoRoot ?? DEFAULT_REPO_ROOT;
    this.customEnv = options.env;
    this.embeddingProvider = options.embeddingProvider;
    this.command = options.command;
    this.args = options.args;
    this.engineMode = resolveSearchEngineBackend(
      options.engine,
      this.customEnv,
      this.repoRoot,
      Boolean(this.command),
    );
    this.timeouts = {
      ...DEFAULT_TIMEOUTS_MS,
      ...(options.defaultTimeoutsMs ?? {}),
    };
    this.maxStderrLines = options.maxStderrLines ?? 32;
  }

  get isRunning(): boolean {
    if (this.closed) return false;
    if (this.engineMode === "ts") {
      return this.tsEngine !== null;
    }
    return this.proc !== null && this.proc.exitCode === null;
  }

  getRecentStderr(): string[] {
    return [...this.stderrLines];
  }

  private resolveSpawnCommand(): { command: string; args: string[] } {
    if (this.command) {
      return {
        command: this.command,
        args: this.args ?? ["-m", "agent_retrieval.daemon.search_daemon"],
      };
    }
    const venvPython = path.join(this.repoRoot, ".venv", "bin", "python");
    if (fs.existsSync(venvPython)) {
      return {
        command: venvPython,
        args: ["-m", "agent_retrieval.daemon.search_daemon"],
      };
    }
    const uvFallback = process.env.UV_BIN?.trim() || "uv";
    return {
      command: uvFallback,
      args: ["run", "--no-sync", "python", "-m", "agent_retrieval.daemon.search_daemon"],
    };
  }

  async ensureStarted(): Promise<void> {
    if (this.closed) {
      throw new Error("M3BridgeClient has been closed.");
    }
    if (this.isRunning) {
      return;
    }
    if (this.engineMode === "ts") {
      this.tsEngine = new TsSearchEngine({
        repoRoot: this.repoRoot,
        env: this.customEnv,
        ...(this.embeddingProvider ? { embeddingProvider: this.embeddingProvider } : {}),
      });
      return;
    }
    if (this.startPromise) {
      return this.startPromise;
    }
    this.startPromise = this.spawnProcess();
    try {
      await this.startPromise;
    } finally {
      this.startPromise = null;
    }
  }

  private async spawnProcess(): Promise<void> {
    const { command, args } = this.resolveSpawnCommand();
    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONUNBUFFERED: "1",
      HF_HUB_DISABLE_PROGRESS_BARS: "1",
      TRANSFORMERS_VERBOSITY: "error",
      TOKENIZERS_PARALLELISM: "false",
      PATH: `${process.env.HOME ? `${process.env.HOME}/.local/bin:` : ""}${process.env.PATH ?? ""}`,
      ...(this.customEnv ?? {}),
    };

    const child = spawn(command, args, {
      cwd: this.repoRoot,
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.proc = child;
    this.stdoutBuf = "";

    child.stdout.setEncoding("utf-8");
    child.stdout.on("data", (chunk: string) => {
      this.handleStdoutChunk(chunk);
    });

    child.stderr.setEncoding("utf-8");
    child.stderr.on("data", (chunk: string) => {
      for (const line of chunk.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        this.stderrLines.push(trimmed);
        if (this.stderrLines.length > this.maxStderrLines) {
          this.stderrLines.shift();
        }
      }
    });

    child.on("exit", (code, signal) => {
      const tail = this.stderrLines.slice(-4).join(" | ");
      const msg = `M3 daemon exited (code=${String(code)}, signal=${String(signal)})${tail ? `: ${tail}` : ""}`;
      this.failAllPending(new Error(msg));
      if (this.proc === child) {
        this.proc = null;
      }
    });

    child.on("error", (err) => {
      this.failAllPending(err instanceof Error ? err : new Error(String(err)));
      if (this.proc === child) {
        this.proc = null;
      }
    });

    // Verify readiness immediately via lightweight ping
    await this.callRpc<M3PingResult>("ping", {}, { timeoutMs: this.timeouts.ping, skipEnsure: true });
  }

  private handleStdoutChunk(chunk: string): void {
    this.stdoutBuf += chunk;
    while (true) {
      const nl = this.stdoutBuf.indexOf("\n");
      if (nl < 0) break;
      const line = this.stdoutBuf.slice(0, nl).trim();
      this.stdoutBuf = this.stdoutBuf.slice(nl + 1);
      if (!line) continue;

      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch (err) {
        continue;
      }
      if (!Value.Check(M3BridgeRpcResponseSchema, parsed)) {
        continue;
      }

      const pendingCall = this.pending.get(parsed.request_id);
      if (!pendingCall) {
        continue;
      }
      this.pending.delete(parsed.request_id);
      clearTimeout(pendingCall.timer);
      pendingCall.removeAbortListener?.();

      if (!parsed.ok) {
        const errCode = parsed.error?.code ?? "RPC_ERROR";
        const errMsg = parsed.error?.message ?? "Unknown M3 RPC error";
        pendingCall.reject(new Error(`[M3 ${errCode}] ${errMsg}`));
      } else {
        pendingCall.resolve(parsed.result);
      }
    }
  }

  private failAllPending(err: Error): void {
    for (const [reqId, item] of this.pending.entries()) {
      this.pending.delete(reqId);
      clearTimeout(item.timer);
      item.removeAbortListener?.();
      item.reject(err);
    }
  }

  private async callRpc<TResult>(
    method: M3BridgeRpcMethod,
    params: Record<string, unknown>,
    options: { timeoutMs?: number; signal?: AbortSignal; skipEnsure?: boolean } = {},
  ): Promise<TResult> {
    if (options.signal?.aborted) {
      throw new Error(`M3 RPC '${method}' aborted via AbortSignal.`);
    }
    if (!options.skipEnsure) {
      await this.ensureStarted();
    }

    const requestId = `m3_${method}_${this.nextSeq++}`;
    const payload = {
      rpc_version: "1.5.0" as const,
      request_id: requestId,
      method,
      params,
    };
    if (!Value.Check(M3BridgeRpcRequestSchema, payload)) {
      throw new Error(`Invalid M3 RPC request frame for method '${method}'.`);
    }

    if (this.engineMode === "ts") {
      if (this.closed || !this.tsEngine) {
        throw new Error(`M3 TS engine unavailable for '${method}'.`);
      }
      const timeoutMs = options.timeoutMs ?? this.timeouts[method];
      return this.dispatchTsRpc<TResult>(method, params, timeoutMs, options.signal);
    }

    const child = this.proc;
    if (!child || child.killed || child.exitCode !== null) {
      throw new Error(`M3 daemon process unavailable for '${method}'.`);
    }

    const timeoutMs = options.timeoutMs ?? this.timeouts[method];
    return new Promise<TResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        const entry = this.pending.get(requestId);
        if (!entry) return;
        this.pending.delete(requestId);
        entry.removeAbortListener?.();
        reject(new Error(`M3 RPC '${method}' timed out after ${timeoutMs}ms.`));
      }, timeoutMs);

      let removeAbortListener: (() => void) | undefined;
      if (options.signal) {
        const onAbort = () => {
          const entry = this.pending.get(requestId);
          if (!entry) return;
          this.pending.delete(requestId);
          clearTimeout(entry.timer);
          removeAbortListener?.();
          reject(new Error(`M3 RPC '${method}' aborted via AbortSignal.`));
        };
        options.signal.addEventListener("abort", onAbort, { once: true });
        removeAbortListener = () => options.signal?.removeEventListener("abort", onAbort);
      }

      this.pending.set(requestId, {
        resolve: resolve as (v: unknown) => void,
        reject,
        timer,
        removeAbortListener,
      });

      const line = `${JSON.stringify(payload)}\n`;
      child.stdin.write(line, "utf-8", (writeErr) => {
        if (writeErr) {
          const entry = this.pending.get(requestId);
          if (!entry) return;
          this.pending.delete(requestId);
          clearTimeout(entry.timer);
          entry.removeAbortListener?.();
          reject(writeErr);
        }
      });
    });
  }

  private async dispatchTsRpc<TResult>(
    method: M3BridgeRpcMethod,
    params: Record<string, unknown>,
    timeoutMs: number,
    signal?: AbortSignal,
  ): Promise<TResult> {
    const engine = this.tsEngine;
    if (!engine || this.closed) {
      throw new Error(`M3 TS engine unavailable for '${method}'.`);
    }

    const runPromise = (async (): Promise<unknown> => {
      switch (method) {
        case "ping":
          return engine.ping();
        case "open_snapshot":
          return engine.openSnapshot(params as Parameters<TsSearchEngine["openSnapshot"]>[0]);
        case "multi_condition_search":
          return engine.multiConditionSearch(params, signal);
        case "jev_score_sections":
          return engine.jevScoreSections(
            params as Parameters<TsSearchEngine["jevScoreSections"]>[0],
            signal,
          );
        case "encode_neural_sparse":
          return engine.encodeNeuralSparse(
            params as Parameters<TsSearchEngine["encodeNeuralSparse"]>[0],
          );
        case "extract_entities":
          return engine.extractEntities(params);
        case "validate_slot_graph":
          return engine.validateSlotGraph(params);
      }
    })();

    return new Promise<TResult>((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        clearTimeout(timer);
        removeAbortListener?.();
      };
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        removeAbortListener?.();
        reject(new Error(`M3 RPC '${method}' timed out after ${timeoutMs}ms.`));
      }, timeoutMs);

      let removeAbortListener: (() => void) | undefined;
      if (signal) {
        const onAbort = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          removeAbortListener?.();
          reject(new Error(`M3 RPC '${method}' aborted via AbortSignal.`));
        };
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
        removeAbortListener = () => signal.removeEventListener("abort", onAbort);
      }

      runPromise.then(
        (val) => {
          if (settled) return;
          settled = true;
          cleanup();
          resolve(val as TResult);
        },
        (err) => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(err instanceof Error ? err : new Error(String(err)));
        },
      );
    });
  }

  async ping(signal?: AbortSignal): Promise<M3PingResult> {
    return this.callRpc<M3PingResult>("ping", {}, { signal });
  }

  async openSnapshot(
    params: {
      snapshot_dir: string;
      open_sparse?: boolean;
      preload_sparse?: boolean;
      force_reload?: boolean;
      timeoutMs?: number;
    },
    signal?: AbortSignal,
  ): Promise<M3OpenSnapshotResult> {
    const { timeoutMs, ...rpcParams } = params;
    return this.callRpc<M3OpenSnapshotResult>("open_snapshot", rpcParams, { timeoutMs, signal });
  }

  async multiConditionSearch(
    params: ConcurrentSearchRequest & {
      snapshot_dir?: string;
      profile?: LexicalProfileId | "hybrid" | "adaptive_hybrid";
      top_k?: number;
      per_qi_quota?: number;
      enable_jev_rerank?: boolean;
      jev_top_k?: number;
      apply_score_threshold?: boolean;
      min_jev_score?: number;
      min_lexical_ratio?: number;
      min_raw_lexical_score?: number;
      enable_sag2?: boolean;
      sag2_max_hops?: number;
      disable_local_window?: boolean;
      original_query?: string;
      is_followup_search?: boolean;
      mock_jev_scores?: Record<string, number>;
      timeoutMs?: number;
    },
    signal?: AbortSignal,
  ): Promise<M3MultiConditionSearchResult> {
    const { timeoutMs, ...rpcParams } = params;
    return this.callRpc<M3MultiConditionSearchResult>("multi_condition_search", rpcParams, {
      timeoutMs,
      signal,
    });
  }

  async jevScoreSections(
    params: {
      query: string;
      corpus_version?: string;
      sections: M3JevSectionInput[];
      evidence?: M3JevSectionInput[];
      threshold_promote?: number;
      threshold_demote?: number;
      mock_scores?: Record<string, number>;
      timeoutMs?: number;
    },
    signal?: AbortSignal,
  ): Promise<M3JevScoreSectionsResult> {
    const { timeoutMs, ...rpcParams } = params;
    return this.callRpc<M3JevScoreSectionsResult>("jev_score_sections", rpcParams, {
      timeoutMs,
      signal,
    });
  }

  async encodeNeuralSparse(
    params: {
      texts: string[];
      mode?: "query" | "document";
      top_k_terms?: number;
      max_length?: number;
      timeoutMs?: number;
    },
    signal?: AbortSignal,
  ): Promise<M3EncodeNeuralSparseResult> {
    const { timeoutMs, ...rpcParams } = params;
    return this.callRpc<M3EncodeNeuralSparseResult>("encode_neural_sparse", rpcParams, {
      timeoutMs,
      signal,
    });
  }

  async extractEntities(
    params: {
      snapshot_dir?: string;
      doc_id?: string;
      chunk_id?: string;
      text?: string;
      mode?: "patterns" | "auto" | "gliner";
      persist_to_sqlite?: boolean;
      timeoutMs?: number;
    },
    signal?: AbortSignal,
  ): Promise<M3ExtractEntitiesResult> {
    const { timeoutMs, ...rpcParams } = params;
    return this.callRpc<M3ExtractEntitiesResult>("extract_entities", rpcParams, {
      timeoutMs,
      signal,
    });
  }

  async validateSlotGraph(
    params: ValidateSlotGraphRequest & { timeoutMs?: number },
    signal?: AbortSignal,
  ): Promise<ValidateSlotGraphResponse> {
    const { timeoutMs, ...rpcParams } = params;
    const raw = await this.callRpc<ValidateSlotGraphResponse>("validate_slot_graph", rpcParams, {
      timeoutMs,
      signal,
    });
    if (!Value.Check(ValidateSlotGraphResponseSchema, raw)) {
      const errors = Array.from(Value.Errors(ValidateSlotGraphResponseSchema, raw)).map(
        (e) => `${e.path}: ${e.message}`,
      );
      throw new Error(`Invalid validate_slot_graph response schema: ${errors.join("; ")}`);
    }
    return raw;
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    if (this.tsEngine) {
      this.tsEngine.close();
      this.tsEngine = null;
    }
    const child = this.proc;
    this.proc = null;
    this.failAllPending(new Error("M3BridgeClient closed."));
    if (!child) return;

    await new Promise<void>((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(killTimer);
        resolve();
      };
      const killTimer = setTimeout(() => {
        if (child.exitCode === null) {
          child.kill("SIGKILL");
        }
        done();
      }, 2_000);

      child.once("exit", done);
      try {
        child.stdin.end();
        if (child.exitCode === null) {
          child.kill("SIGTERM");
        } else {
          done();
        }
      } catch {
        done();
      }
    });
  }
}

export const SearchDaemonClient = M3BridgeClient;
