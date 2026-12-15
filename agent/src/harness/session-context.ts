/**
 * Explicit Harness Session State & Service Container (`harness/session-context.ts`).
 *
 * Replaces the closure variables previously buried inside `.pi/extensions/retrieval-harness.ts`,
 * holding `RetrievalPolicy`, `RetrievalPrimitives`, `ComputeProvider`, mutable turn/repair
 * counters, telemetry, and shared spatial helper methods for hooks and tool executors.
 */

import { join } from "node:path";
import type { TruncationEvent } from "./bounded-slice.ts";
import type { PreDeliveryEvaluatorResult, ProgressiveDisclosureInput } from "../contracts/harness.ts";
import {
  resolveHarnessFeatureFlags,
  type HarnessFeatureFlags,
  type HarnessStagePreset,
  type RetrievalPolicy,
} from "../contracts/policy.ts";
import type { LexicalProfileId } from "../contracts/storage.ts";
import { DEFAULT_MINI_CORPUS_DOCS } from "../fixtures/default-mini-corpus.ts";
import { RetrievalPrimitives } from "../primitives/retrieval-primitives.ts";
import { LocalSpatialZvecBackend, ManagedTempSpillDir } from "../search/local-spatial-backend.ts";
import { ByteExactSpatialStore } from "../storage/byte-tree-store.ts";
import type { SpatialStore, Stage1DocNavigationInfo } from "../storage/types.ts";
import {
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
  type CleanContextFinalizerInput,
  type CleanContextFinalizerResult,
} from "./auxiliary-verifiers.ts";
import {
  createDefaultComputeProvider,
  type ComputeProvider,
} from "./compute-provider.ts";
import {
  createDefaultJevSemanticVerifier,
  type VerifierCheckParams,
} from "./jev-semantic-verifier.ts";
import { LightweightPlanMonitor } from "./plan-state-monitor.ts";
import type {
  HarnessExecutionTelemetry,
  RetrievalHarnessExtensionOptions,
  RetrievalHarnessRuntimeHandle,
} from "./sandbox-and-telemetry.ts";
import {
  BreakthroughSubagentManager,
  GlobalBudgetController,
  RevocableBeliefLedger,
  SlotGraphFsmController,
} from "./state-and-compaction.ts";

export function estimateReadNodeReservationBytes(
  action: ProgressiveDisclosureInput["action"] | undefined,
  explicitMaxBytes?: number,
): number {
  if (action === "JEV_SCORE_DOC_SECTIONS") {
    return 0;
  }
  if (action === "INSPECT_DOC_CARD") {
    return Math.min(explicitMaxBytes ?? 550, 1_024);
  }
  if (action === "READ_CHUNK" || action === "READ_PREV_CHUNK" || action === "READ_NEXT_CHUNK") {
    return Math.min(explicitMaxBytes ?? 2_048, 8_192);
  }
  if (action === "READ_SECTION_SELF" || action === "READ_MERGED_NEIGHBORS") {
    return Math.min(explicitMaxBytes ?? 3_200, 12_288);
  }
  return Math.min(explicitMaxBytes ?? 12_288, 32_768);
}

export class HarnessSessionContext {
  readonly options: RetrievalHarnessExtensionOptions;
  readonly flags: HarnessFeatureFlags;
  readonly policy: RetrievalPolicy;
  readonly store: SpatialStore;
  readonly backend: LocalSpatialZvecBackend;
  readonly primitives: RetrievalPrimitives;
  readonly computeProvider: ComputeProvider;
  readonly ledger: RevocableBeliefLedger;
  readonly slotGraph: SlotGraphFsmController;
  readonly planMonitor = new LightweightPlanMonitor();
  readonly slotGraphEnabled: boolean;
  readonly enableComputeHelper: boolean;
  readonly budget: GlobalBudgetController;
  readonly spillDir: ManagedTempSpillDir;
  readonly inlineSearchPreviewHits: number;
  readonly readBatchSize: number | undefined;
  readonly subagentManager: BreakthroughSubagentManager;
  readonly preservePrefixCache: boolean;
  readonly compactEveryNTurns: number;
  readonly implicitScopeSet: Set<string> | undefined;
  readonly enableLegacyWrapUpBlock: boolean;
  readonly disableLocalWindow: boolean;
  readonly computedValuesLog: string[] = [];
  readonly effectivePreDeliveryEvaluatorFn?: RetrievalHarnessExtensionOptions["preDeliveryEvaluatorFn"];
  readonly effectiveCleanContextFinalizerFn?: RetrievalHarnessExtensionOptions["cleanContextFinalizerFn"];
  readonly effectiveVerifierCheckFn?: RetrievalHarnessExtensionOptions["verifierCheckFn"];
  readonly telemetry: HarnessExecutionTelemetry;
  readonly runtimeHandle: RetrievalHarnessRuntimeHandle;
  setSessionThinkingLevel?: (level: "low" | "medium" | "high") => void;

  initialQuestionText: string | undefined;
  readonly executedSearchFingerprints = new Set<string>();
  readonly groundedSearchPreviewSnippets: string[] = [];
  readonly previewedChunkToBatch = new Map<string, number>();
  readonly foldedMessageOverrides = new Map<number, string>();
  lastFoldEpochTurn = -1;
  lastMainTurnInputTokens = 0;
  searchBatchSeq = 0;
  readsSinceLastSearch = 0;
  searchesWithoutSlotAdvance = 0;
  lastKnownResolvedSlots = 0;
  zeroGainReadsCount = 0;
  zeroGainReadBytes = 0;
  readonly rewardedSlotIds = new Set<string>();
  readonly seenSlotPointers = new Set<string>();
  settleRepairAttempts = 0;
  formatAndReceiptRepairAttempts = 0;
  jevVerifierRepairAttempts = 0;
  preAbstentionUnreadGuardAttempts = 0;
  broadFanoutSoftRefusalGuardAttempts = 0;
  boxContradictionGuardAttempts = 0;
  waveBoundaryExpansionAttempts = 0;
  answerableOnlyNoAbstainAttempts = 0;
  preDeliveryEvalAttempts = 0;
  pdePremiseMismatchDetected = false;
  cleanFinalizerAttempts = 0;
  pdeNonComplianceRetries = 0;
  pendingPdeCompliance: {
    readCount: number;
    searchCount: number;
    ledgerCount: number;
    targetDocIds: string[];
  } | null = null;
  prevSearchCapitalizedEntities = new Set<string>();
  zeroPrimaryReceiptWarned = false;
  inFlightSearchCalls = 0;
  inFlightReadBytes = 0;
  inFlightJevCalls = 0;
  readonly surfacedCandidatesMap = new Map<
    string,
    {
      doc_id: string;
      title: string;
      best_rank: number;
      meta_badge?: string;
      matched_anchors?: string[];
      nav_hint?: string;
      preview_snippet?: string;
    }
  >();
  readonly surfacedWikiLeadsMap = new Map<
    string,
    { doc_id: string; title: string; wiki_type: string; linked_doc_ids: string[]; preview: string }
  >();

  constructor(options: RetrievalHarnessExtensionOptions = {}) {
    this.options = options;
    const envStage = (process.env.PI_RETRIEVAL_STAGE as HarnessStagePreset | undefined) ?? "V1_MVP_SKILL";
    const envLexical =
      (process.env.PI_LEXICAL_PROFILE as LexicalProfileId | undefined) ?? "statistical_bm25_v1";

    this.flags =
      options.flags ??
      resolveHarnessFeatureFlags(envStage, {
        lexical_profile: envLexical,
      });

    this.store = options.store ?? new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);
    if (options.m3Client) {
      const m3Client = options.m3Client;
      this.store.setJevSectionScorer(async (scorerParams) => {
        const res = await m3Client.jevScoreSections(
          {
            query: scorerParams.query,
            corpus_version: scorerParams.corpus_version,
            sections: scorerParams.sections,
          },
          scorerParams.signal,
        );
        return { mode: res.mode, results: res.results };
      });
    }

    this.ledger = new RevocableBeliefLedger();
    this.slotGraph = new SlotGraphFsmController();
    this.slotGraphEnabled = Boolean(
      options.policy?.enableSlotGraphFsm ?? options.enableSlotGraphFsm ?? this.flags.enable_revocable_controller,
    );
    this.enableComputeHelper =
      Boolean(this.slotGraphEnabled && (options.enableSlotGraphFsm ?? options.policy?.enableSlotGraphFsm)) ||
      Boolean(options.enableSlotGraphFsm) ||
      this.flags.stage_preset === "V4_SELECTIVE_ENHANCEMENTS" ||
      this.flags.stage_preset === "V5_RSI_EVOLUTION";
    this.budget = new GlobalBudgetController(
      {
        ...options.budgetOverrides,
        ...(options.policy?.maxWallClockMs !== undefined
          ? { max_wall_clock_ms: options.policy.maxWallClockMs }
          : {}),
      },
      options.budgetExtensionPolicy,
    );
    this.spillDir = new ManagedTempSpillDir(
      "pi-retrieval-spill-",
      options.blindSandboxRoot ? join(options.blindSandboxRoot, ".spill") : undefined,
    );
    this.inlineSearchPreviewHits = Math.max(
      0,
      options.policy?.inlineSearchPreviewHits ?? options.inlineSearchPreviewHits ?? 0,
    );
    const rawBatchSize = options.policy?.readBatchSize ?? options.readBatchSize;
    this.readBatchSize =
      rawBatchSize !== undefined ? Math.max(1, Math.trunc(rawBatchSize)) : undefined;
    this.compactEveryNTurns = options.policy?.compactEveryNTurns ?? options.compactEveryNTurns ?? 8;
    this.preservePrefixCache = Boolean(options.preservePrefixCache);
    this.policy = {
      abstentionMode:
        options.policy?.abstentionMode ?? (options.answerableOnly ? "best_effort" : "strict"),
      inlineSearchPreviewHits: this.inlineSearchPreviewHits,
      readBatchSize: this.readBatchSize,
      compactEveryNTurns: this.compactEveryNTurns,
      enableSlotGraphFsm: this.slotGraphEnabled,
      enablePreDeliveryEvaluator:
        options.policy?.enablePreDeliveryEvaluator ??
        Boolean(options.enablePreDeliveryEvaluator || options.preDeliveryEvaluatorFn),
      enableCleanContextFinalizer:
        options.policy?.enableCleanContextFinalizer ??
        Boolean(options.enableCleanContextFinalizer || options.cleanContextFinalizerFn),
      enableProvenanceGuard:
        options.policy?.enableProvenanceGuard ?? Boolean(options.enableProvenanceGuard),
      maxWallClockMs: this.budget.ledger.max_wall_clock_ms,
    };

    this.subagentManager = new BreakthroughSubagentManager(this.store, this.budget);
    this.implicitScopeSet = options.implicitDocIdScope
      ? new Set(options.implicitDocIdScope)
      : undefined;
    this.enableLegacyWrapUpBlock = Boolean(options.enableLegacyWrapUpBlock);
    this.disableLocalWindow = Boolean(
      options.disableLocalWindow ?? options.backendOptions?.disableLocalWindow,
    );
    this.computeProvider = options.computeProvider ?? createDefaultComputeProvider("builtin");

    this.effectivePreDeliveryEvaluatorFn =
      options.preDeliveryEvaluatorFn ??
      (this.policy.enablePreDeliveryEvaluator ? createPreDeliveryEvaluator() : undefined);

    this.effectiveCleanContextFinalizerFn =
      options.cleanContextFinalizerFn ??
      (this.policy.enableCleanContextFinalizer ? createCleanContextFinalizer() : undefined);

    this.effectiveVerifierCheckFn =
      options.verifierCheckFn ??
      (options.enableLlmVerifier || options.llmClassifyFn
        ? createDefaultJevSemanticVerifier({
            enableLlmVerifier: Boolean(options.enableLlmVerifier || options.llmClassifyFn),
            jevRuntime: options.jevRuntime,
            jevModel: options.jevModel,
            llmClassifyFn: options.llmClassifyFn,
            computedValues: this.computedValuesLog,
          })
        : undefined);

    this.telemetry = {
      duplicateQueryBlocks: 0,
      budgetBlocks: 0,
      controllerBlocks: 0,
      sandboxReadJailBlocks: 0,
      scopeBlocks: 0,
      schemaOrPairingErrors: 0,
      settleRepairCount: 0,
      compactionEvents: 0,
      reopenedSlotCount: 0,
      slotGraphUpdates: 0,
      blockedSlotAttempts: 0,
      resolvedSlotCount: 0,
      stallNoticeCount: 0,
      maxNoProgressStreak: 0,
      semanticVerifierChecks: 0,
      semanticVerifierRejections: 0,
      preDeliveryEvaluatorChecks: 0,
      preDeliveryEvaluatorRevisions: 0,
      cleanFinalizerCalls: 0,
      cleanFinalizerAccepted: 0,
      cleanFinalizerRejectedGuard: 0,
      searchBufferReads: 0,
      searchBufferReadPaths: [],
      matchedWikiCardsSurfaced: 0,
      queryEntityLedgerCalls: 0,
      toolExecutionErrors: [],
      searchTraces: [],
      readTraces: [],
      m3SearchTraces: [],
      llmTokenTurns: [],
      truncationEvents: [],
    };

    this.backend =
      options.backend ??
      new LocalSpatialZvecBackend(this.store, {
        lexicalProfile: this.flags.lexical_profile,
        ...options.backendOptions,
        disableLocalWindow: this.disableLocalWindow,
        m3Client: options.m3Client,
        snapshotDir: options.snapshotDir,
        implicitDocIdScope: this.implicitScopeSet,
        originalQueryResolver:
          options.backendOptions?.originalQueryResolver ??
          (() =>
            options.backendOptions?.originalQuery ??
            this.initialQuestionText ??
            (this.ledger.evolvedQ0 || undefined)),
        shouldAllowJevRerank: () => this.budget.canRunJev(),
        onM3SearchTrace: (trace) => {
          this.telemetry.m3SearchTraces.push(trace);
        },
      });

    this.primitives = new RetrievalPrimitives({
      store: this.store,
      backend: this.backend,
      defaultRoot: options.blindSandboxRoot,
    });

    this.runtimeHandle = {
      flags: this.flags,
      store: this.store,
      backend: this.backend,
      ledger: this.ledger,
      slotGraph: this.slotGraph,
      budget: this.budget,
      spillDir: this.spillDir,
      subagentManager: this.subagentManager,
      telemetry: this.telemetry,
    };
    options.onRuntimeCreated?.(this.runtimeHandle);
  }

  resetRunState(): void {
    this.settleRepairAttempts = 0;
    this.jevVerifierRepairAttempts = 0;
    this.preAbstentionUnreadGuardAttempts = 0;
    this.boxContradictionGuardAttempts = 0;
    this.waveBoundaryExpansionAttempts = 0;
    this.answerableOnlyNoAbstainAttempts = 0;
    this.pdePremiseMismatchDetected = false;
    this.preDeliveryEvalAttempts = 0;
    this.pdeNonComplianceRetries = 0;
    this.pendingPdeCompliance = null;
    this.prevSearchCapitalizedEntities = new Set<string>();
    this.zeroPrimaryReceiptWarned = false;
    this.computedValuesLog.length = 0;
    this.surfacedCandidatesMap.clear();
    this.surfacedWikiLeadsMap.clear();
    this.inFlightSearchCalls = 0;
    this.inFlightReadBytes = 0;
    this.inFlightJevCalls = 0;
    this.readsSinceLastSearch = 0;
    this.searchesWithoutSlotAdvance = 0;
    this.lastKnownResolvedSlots = 0;
    this.groundedSearchPreviewSnippets.length = 0;
    this.previewedChunkToBatch.clear();
    this.foldedMessageOverrides.clear();
    this.lastFoldEpochTurn = -1;
    this.lastMainTurnInputTokens = 0;
  }

  buildGentleTimeHeadroomNotice(remainingMs: number, maxWallMs: number): string | undefined {
    if (this.enableLegacyWrapUpBlock || !this.flags.enable_retrieval_skill || maxWallMs < 60_000) {
      return undefined;
    }
    if (remainingMs <= 25_000) {
      return "[Time Notice: <25s remaining — synthesize your complete standalone answer immediately after this result and keep reasoning concise]";
    }
    if (maxWallMs >= 90_000 && remainingMs <= 40_000) {
      const secs = Math.max(25, Math.round(remainingMs / 1000));
      return `[Time Notice: ~${secs}s remaining — finish essential reads now and leave >=25s to write your complete final answer]`;
    }
    return undefined;
  }

  syncBudgetExtensionsToTelemetry(): void {
    const evs = this.budget.getExtensionEvents();
    this.telemetry.budgetExtensions = evs.length;
    if (evs.length > 0) {
      this.telemetry.budgetExtensionEvents = evs;
    }
  }

  readonly recordTruncation = (ev: TruncationEvent): void => {
    if (!this.telemetry.truncationEvents) this.telemetry.truncationEvents = [];
    if (this.telemetry.truncationEvents.length < 64) {
      this.telemetry.truncationEvents.push(ev);
    }
  };

  resolveScopedDocAccess(rawDocId: string): {
    allowed: boolean;
    effectiveDocId: string;
    stage1Info: Stage1DocNavigationInfo | undefined;
    countAsScopeViolation: boolean;
  } {
    let effectiveDocId = rawDocId;
    let stage1Info = this.store.getDocumentStage1Info?.(effectiveDocId);
    const wikiAliasMatch = /^wiki_(entity|disambig|issue|episodic)__(.+)$/.exec(rawDocId);
    if (wikiAliasMatch && !stage1Info) {
      const canonical = `wiki_${wikiAliasMatch[1]}::${wikiAliasMatch[2]}`;
      const canonicalInfo = this.store.getDocumentStage1Info?.(canonical);
      if (canonicalInfo) {
        effectiveDocId = canonical;
        stage1Info = canonicalInfo;
      }
    }
    const isWikiLike =
      stage1Info?.doc_kind === "wiki_card" || effectiveDocId.startsWith("wiki_");
    if (!this.implicitScopeSet || this.implicitScopeSet.has(effectiveDocId)) {
      return {
        allowed: true,
        effectiveDocId,
        stage1Info,
        countAsScopeViolation: false,
      };
    }
    const linkedIds = stage1Info?.linked_doc_ids ?? [];
    const isScopedWikiCard =
      stage1Info?.doc_kind === "wiki_card" &&
      linkedIds.length > 0 &&
      linkedIds.every((linkedId) => this.implicitScopeSet!.has(linkedId));
    if (isScopedWikiCard) {
      return {
        allowed: true,
        effectiveDocId,
        stage1Info,
        countAsScopeViolation: false,
      };
    }
    return {
      allowed: false,
      effectiveDocId,
      stage1Info,
      countAsScopeViolation: !isWikiLike,
    };
  }

  isChunkSpanLoadedInContext(docId: string, byteRange: readonly [number, number]): boolean {
    const [start, end] = byteRange;
    const spanLen = end - start;
    if (spanLen <= 0) return false;
    for (const rec of this.store.getIssuedReceipts()) {
      if (rec.doc_id !== docId || rec.read_scope === "DOC_INSPECT_CARD") continue;
      let overlap = 0;
      for (const [rs, re] of rec.actual_read_ranges) {
        const lo = Math.max(start, rs);
        const hi = Math.min(end, re);
        if (hi > lo) overlap += hi - lo;
      }
      if (overlap / spanLen >= 0.85) return true;
    }
    return false;
  }

  computeEvalStyleNoProgressStreak(): number {
    const readTurns = new Set<number>(this.telemetry.readTraces.map((r) => r.turn_index));
    const seenHitDocs = new Set<string>();
    let currentNoProgress = 0;
    for (const st of this.telemetry.searchTraces) {
      let newlyFound = 0;
      for (const did of st.hit_doc_ids) {
        if (!seenHitDocs.has(did)) {
          seenHitDocs.add(did);
          newlyFound += 1;
        }
      }
      const readNearby = readTurns.has(st.turn_index) || readTurns.has(st.turn_index + 1);
      if (newlyFound === 0 && !readNearby) {
        currentNoProgress += 1;
      } else {
        currentNoProgress = 0;
      }
    }
    return currentNoProgress;
  }

  extractBoxedValueInline(text: string): { hasBoxed: boolean; value: string; outsideText: string } {
    const m = /\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}/.exec(text);
    if (!m) {
      return { hasBoxed: false, value: "", outsideText: text };
    }
    return {
      hasBoxed: true,
      value: (m[1] ?? "").trim(),
      outsideText: `${text.slice(0, m.index)} ${text.slice(m.index + m[0].length)}`.trim(),
    };
  }

  recordAuxiliaryUsage(
    usage: PreDeliveryEvaluatorResult["usage"] | undefined,
    usageTurns?: PreDeliveryEvaluatorResult["usageTurns"],
  ): void {
    if (!usage) return;
    this.budget.recordLlmTokens(
      usage.inputTokens + usage.cacheWriteTokens + usage.cacheReadTokens,
      usage.outputTokens,
    );
    const turnsToPush =
      usageTurns && usageTurns.length > 0 ? usageTurns : [usage];
    for (const u of turnsToPush) {
      this.telemetry.llmTokenTurns.push({
        turn_index: this.ledger.turnCount,
        input: u.inputTokens,
        output: u.outputTokens,
        cache_read: u.cacheReadTokens,
        cache_write: u.cacheWriteTokens,
        total_tokens:
          u.inputTokens +
          u.cacheReadTokens +
          u.cacheWriteTokens +
          u.outputTokens,
      });
    }
  }

  renderLiveLedgerSection(): string {
    const snap = this.ledger.computeProgressSnapshot();
    const slotSummary = this.ledger
      .getAllSlots()
      .map(
        (s) =>
          `  - ${s.slot_id} [${s.status} v${s.revision_version}]: ${JSON.stringify(s.k_candidate_values)}`,
      )
      .join("\n");
    const fsmSlots = this.slotGraph.getSlots();
    const fsmSummary = fsmSlots
      .map(
        (s) =>
          `  - ${s.slot_id} [${s.status}] deps=${JSON.stringify(s.depends_on)}` +
          (s.resolved_entity ? ` resolved=${JSON.stringify(s.resolved_entity)}` : ""),
      )
      .join("\n");
    const resolvedHopChain = fsmSlots.some((s) => s.depends_on.length > 0 || Boolean(s.resolved_entity))
      ? fsmSlots
          .map(
            (s) =>
              `  - ${s.slot_id} (${s.status}) <- [${s.depends_on.join(", ")}] : "${s.question_template.slice(0, 96)}" => ${s.resolved_entity ? `"${s.resolved_entity}"` : "(unresolved)"}`,
          )
          .join("\n")
      : "";
    const resolutionSummary = this.slotGraph
      .getResolutions()
      .map(
        (r) =>
          `  - ${r.entity_name} [${r.ambiguity_status}] aliases=${JSON.stringify(r.aliases)} docs=${JSON.stringify(r.evidence_doc_ids)}`,
      )
      .join("\n");

    return [
      `<harness-live-ledger stage="${this.flags.stage_preset}" corpus="${this.store.corpusVersion}" lexical="${this.flags.lexical_profile}">`,
      `- Original Q0: ${this.ledger.originalQ0 || "(pending)"}`,
      `- Evolved Q0': ${this.ledger.evolvedQ0 || "(same as Q0)"}`,
      `- Non-Monotonic Progress: ${snap.verified_slots}/${snap.total_slots} verified (${(snap.non_monotonic_coverage_ratio * 100).toFixed(1)}%), reopened_or_contested=${snap.reopened_or_contested_slots}`,
      `- Budget: ${this.budget.formatCompactStatus()}`,
      ...(slotSummary ? [`- Active Slots:\n${slotSummary}`] : []),
      ...(fsmSummary
        ? [
            `- SlotGraph FSM (active=${this.slotGraph.getActiveSlotId() ?? "none"}, ready=${JSON.stringify(this.slotGraph.getReadySlotIds())}):\n${fsmSummary}`,
          ]
        : []),
      ...(resolvedHopChain ? [`- [Resolved Hop Chain]:\n${resolvedHopChain}`] : []),
      ...(resolutionSummary ? [`- EntityWikiCard Resolutions:\n${resolutionSummary}`] : []),
      ...(this.planMonitor.renderCompactStatusBlock()
        ? [`- Rolling-Wave Plan State:\n${this.planMonitor.renderCompactStatusBlock()}`]
        : []),
      `</harness-live-ledger>`,
    ].join("\n");
  }
}

export type { CleanContextFinalizerInput, CleanContextFinalizerResult, VerifierCheckParams };
