/**
 * V3.0 In-Process TypeScript + Native C++17 N-API Retrieval Engine Orchestrator (`retrieval/ts-search-engine.ts`)
 *
 * Thin, backward-compatible RPC facade delegating to modular subsystems:
 * - `channels.ts` (`SparseEncoderRuntime`, `Bm25ZvecChannel`, `SparseTaatChannel`)
 * - `multi-condition-orchestrator.ts` (`executeMultiConditionSearch`)
 * - `entity-extractor.ts` (`EntityExtractor`)
 * - `slot-graph-validator.ts` (`validateSlotGraphParams`)
 */

import fs from "node:fs";
import path from "node:path";
import type { ValidateSlotGraphResponse } from "../contracts/harness.ts";
import type { EmbeddingProfile, EmbeddingProvider } from "../contracts/retrieval.ts";
import { resolveRepoRoot } from "../shared/runtime-paths.ts";
import { ArspinvIndex } from "./arspinv-index.ts";
import { SparseEncoderRuntime } from "./channels.ts";
import {
  DenseZvecChannel,
  hasDenseIndex,
  readDenseProfileSidecar,
} from "./dense-zvec-channel.ts";
import { EntityExtractor } from "./entity-extractor.ts";
import {
  resolveJevConfig,
  scoreJevSections,
  type JevEngineConfig,
  type JevRulesConfig,
  type JevScoreSectionsResult,
  type JevSectionInput,
} from "./jev-client.ts";
import { executeMultiConditionSearch } from "./multi-condition-orchestrator.ts";
import { RPC_VERSION, sanitizeNeuralSparseQuery } from "./query-utils.ts";
import { RG_EXECUTABLE } from "./rg-adapter.ts";
import { getSharedSag2Analyzer } from "./sag2-analyzer.ts";
import { resolveSag2FilterConfig, type Sag2LlmFilterConfig } from "./sag2-filter.ts";
import { validateSlotGraphParams } from "./slot-graph-validator.ts";
import { openZvecReadOnly, SnapshotHandle } from "./snapshot-handle.ts";
import type { SparseDocumentEncoderBackend } from "./sparse-doc-encoder.ts";

export { sanitizeNeuralSparseQuery };

export interface TsSearchEngineOptions {
  repoRoot?: string;
  sparseModelDir?: string;
  env?: Record<string, string | undefined>;
  sparseDocEncoder?: SparseDocumentEncoderBackend;
  embeddingProvider?: EmbeddingProvider;
  sag2FilterConfig?: Sag2LlmFilterConfig | null;
  enableSag2PostClean?: boolean;
}

export class TsSearchEngine {
  readonly repoRoot: string;
  private readonly customEnv?: Record<string, string | undefined>;
  private readonly snapshots = new Map<string, SnapshotHandle>();
  private activeSnapshotKey: string | null = null;

  private readonly sparseRuntime: SparseEncoderRuntime;
  private readonly denseChannel: DenseZvecChannel | null;
  private readonly entityExtractor: EntityExtractor;
  private readonly sag2FilterConfig: Sag2LlmFilterConfig | null;
  private readonly defaultEnableSag2PostClean: boolean;
  private readonly jevScoreCache = new Map<string, number>();
  private closed = false;

  constructor(options: TsSearchEngineOptions = {}) {
    this.repoRoot = options.repoRoot ?? resolveRepoRoot();
    this.customEnv = options.env;
    this.sparseRuntime = new SparseEncoderRuntime({
      repoRoot: this.repoRoot,
      env: this.customEnv,
      sparseModelDir: options.sparseModelDir,
      sparseDocEncoder: options.sparseDocEncoder,
    });
    this.denseChannel = options.embeddingProvider
      ? new DenseZvecChannel(options.embeddingProvider)
      : null;
    this.entityExtractor = new EntityExtractor(this.repoRoot);
    this.sag2FilterConfig =
      options.sag2FilterConfig !== undefined
        ? options.sag2FilterConfig
        : resolveSag2FilterConfig(this.repoRoot, this.customEnv);
    const postCleanEnv =
      this.customEnv?.AR_SAG2_POST_CLEAN?.trim() ?? process.env.AR_SAG2_POST_CLEAN?.trim();
    this.defaultEnableSag2PostClean =
      options.enableSag2PostClean ?? (postCleanEnv === "1" || postCleanEnv === "true");
  }

  private resolveSnapshot(params: Record<string, unknown>): SnapshotHandle {
    const snapDir = params.snapshot_dir;
    if (snapDir) {
      const resolved = path.resolve(String(snapDir));
      const existing = this.snapshots.get(resolved);
      if (existing) return existing;
      this.openSnapshot({ snapshot_dir: resolved });
      return this.snapshots.get(resolved)!;
    }
    if (this.activeSnapshotKey) {
      const active = this.snapshots.get(this.activeSnapshotKey);
      if (active) return active;
    }
    throw new Error("No snapshot is currently open; call open_snapshot first or pass snapshot_dir");
  }

  // ------------------------------------------------------------------
  // 1. ping
  // ------------------------------------------------------------------

  ping(): {
    status: string;
    pid: number;
    rpc_version: string;
    loaded_snapshots: string[];
    sparse_model_loaded: boolean;
    rg_executable: string;
  } {
    return {
      status: "ok",
      pid: process.pid,
      rpc_version: RPC_VERSION,
      loaded_snapshots: Array.from(this.snapshots.keys()),
      sparse_model_loaded: this.sparseRuntime.isQueryEncoderLoaded,
      rg_executable: RG_EXECUTABLE,
    };
  }

  // ------------------------------------------------------------------
  // 2. open_snapshot
  // ------------------------------------------------------------------

  openSnapshot(params: {
    snapshot_dir: string;
    open_sparse?: boolean;
    preload_sparse?: boolean;
    force_reload?: boolean;
  }): {
    snapshot_dir: string;
    corpus_version: string;
    doc_count: number;
    chunk_count: number;
    bm25_ready: boolean;
    neural_sparse_ready: boolean;
    dense_ready: boolean;
    dense_profile: EmbeddingProfile | null;
    rg_docs_ready: boolean;
    term_stats_ready: boolean;
    active_lexical_profiles: Record<string, unknown>;
  } {
    if (!params.snapshot_dir) {
      throw new Error("open_snapshot requires 'snapshot_dir'");
    }
    const resolvedDir = path.resolve(String(params.snapshot_dir));
    const forceReload = Boolean(params.force_reload ?? false);
    const openSparse = Boolean(params.open_sparse ?? true);
    const preloadSparse = Boolean(params.preload_sparse ?? false);

    getSharedSag2Analyzer().warmup();

    let handle = !forceReload ? this.snapshots.get(resolvedDir) : undefined;
    if (!handle) {
      const prev = this.snapshots.get(resolvedDir);
      if (prev) {
        prev.close();
        this.snapshots.delete(resolvedDir);
      }
      handle = SnapshotHandle.openFromDisk(resolvedDir, { openSparse });
      this.snapshots.set(resolvedDir, handle);
    }

    this.activeSnapshotKey = resolvedDir;
    if (openSparse && handle.sparseInv === null && handle.sparseCol === null) {
      const invPath = path.join(resolvedDir, "neural_sparse.inv");
      const sparseDir = path.join(resolvedDir, "neural_sparse.zvec");
      if (fs.existsSync(invPath)) {
        handle.sparseInv = ArspinvIndex.openReadOnly(invPath);
      } else if (fs.existsSync(sparseDir)) {
        handle.sparseCol = openZvecReadOnly(sparseDir);
      }
    }

    const denseSidecar = hasDenseIndex(resolvedDir) ? readDenseProfileSidecar(resolvedDir) : null;
    handle.denseProfile = denseSidecar;

    if (preloadSparse) {
      this.sparseRuntime.getSparseEncoder();
    }

    return {
      snapshot_dir: handle.snapshotDir,
      corpus_version: handle.corpusVersion,
      doc_count: handle.docs.size,
      chunk_count: handle.chunks.length,
      bm25_ready: handle.bm25Col !== null,
      neural_sparse_ready: handle.sparseInv !== null || handle.sparseCol !== null,
      dense_ready: denseSidecar !== null,
      dense_profile: denseSidecar,
      rg_docs_ready: handle.rgDocsDir !== null,
      term_stats_ready:
        handle.termStatsPath !== null ||
        fs.existsSync(path.join(handle.snapshotDir, "term_stats.sqlite")),
      active_lexical_profiles:
        (handle.manifest.active_lexical_profiles as Record<string, unknown>) ?? {},
    };
  }

  // ------------------------------------------------------------------
  // 3. multi_condition_search
  // ------------------------------------------------------------------

  async multiConditionSearch(
    params: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<Record<string, unknown>> {
    const handle = this.resolveSnapshot(params);
    return executeMultiConditionSearch(
      handle,
      params,
      {
        sparseRuntime: this.sparseRuntime,
        ...(this.denseChannel ? { denseChannel: this.denseChannel } : {}),
        jevScoreCache: this.jevScoreCache,
        sag2FilterConfig: this.sag2FilterConfig,
        defaultEnableSag2PostClean: this.defaultEnableSag2PostClean,
        jevScoreSections: (p, sig) => this.jevScoreSections(p, sig),
      },
      signal,
    );
  }

  // ------------------------------------------------------------------
  // 4. jev_score_sections
  // ------------------------------------------------------------------

  async jevScoreSections(
    params: {
      query: string;
      corpus_version?: string;
      sections: JevSectionInput[];
      evidence?: JevSectionInput[];
      threshold_promote?: number;
      threshold_demote?: number;
      mock_scores?: Record<string, number>;
      rules?: Partial<JevRulesConfig>;
    },
    signal?: AbortSignal,
  ): Promise<JevScoreSectionsResult> {
    const cfg: JevEngineConfig = resolveJevConfig(this.repoRoot, this.customEnv);
    return scoreJevSections(params, cfg, signal);
  }

  // ------------------------------------------------------------------
  // 5. encode_neural_sparse
  // ------------------------------------------------------------------

  async encodeNeuralSparse(params: {
    texts: string[];
    mode?: "query" | "document";
    top_k_terms?: number;
    max_length?: number;
  }): Promise<{
    mode: "query" | "document";
    model_ref: string;
    device: string | null;
    vectors: Array<Record<string, number>>;
  }> {
    return this.sparseRuntime.encodeNeuralSparse(params);
  }

  // ------------------------------------------------------------------
  // 6. extract_entities
  // ------------------------------------------------------------------

  extractEntities(params: Record<string, unknown>) {
    return this.entityExtractor.extract(params, (p) =>
      p.snapshot_dir || this.activeSnapshotKey ? this.resolveSnapshot(p) : null,
    );
  }

  // ------------------------------------------------------------------
  // 7. validate_slot_graph
  // ------------------------------------------------------------------

  validateSlotGraph(params: Record<string, unknown>): ValidateSlotGraphResponse {
    return validateSlotGraphParams(params);
  }

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  get isClosed(): boolean {
    return this.closed;
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    for (const snap of this.snapshots.values()) {
      snap.close();
    }
    this.snapshots.clear();
    this.activeSnapshotKey = null;
    this.jevScoreCache.clear();
    this.sparseRuntime.close();
  }
}
