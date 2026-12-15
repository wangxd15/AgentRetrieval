/**
 * Sandbox Jail, Telemetry Types & Harness Runtime Contracts (`harness/sandbox-and-telemetry.ts`).
 */

import { existsSync, realpathSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import type {
  ClassifierApi,
  ClassifierModel,
  ModelRuntime,
} from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import type { TruncationEvent } from "./bounded-slice.ts";
import type {
  PreDeliveryEvaluatorInput,
  PreDeliveryEvaluatorResult,
  ProgressiveDisclosureInput,
} from "../contracts/harness.ts";
import type {
  GlobalBudgetLedger,
  HarnessFeatureFlags,
  RetrievalPolicy,
} from "../contracts/policy.ts";
import type {
  LocalSpatialZvecBackend,
  LocalSpatialZvecBackendOptions,
  ManagedTempSpillDir,
  M3SearchTraceEvent,
} from "../search/local-spatial-backend.ts";
import type { M3BridgeClient } from "../search/search-daemon-client.ts";
import type { SpatialStore } from "../storage/types.ts";
import type {
  CleanContextFinalizerInput,
  CleanContextFinalizerResult,
} from "./auxiliary-verifiers.ts";
import type { ComputeProvider } from "./compute-provider.ts";
import type {
  SemanticClassifierFn,
  VerifierCheckParams,
} from "./jev-semantic-verifier.ts";
import type {
  BreakthroughSubagentManager,
  BudgetExtensionEvent,
  GlobalBudgetController,
  MarginalGainBudgetPolicy,
  RevocableBeliefLedger,
  SlotGraphFsmController,
} from "./state-and-compaction.ts";

const SANDBOX_FORBIDDEN_PATH_TOKENS = [
  "agentretrival",
  "snapshots",
  "var/",
  ".env",
  ".jsonl",
  "apikey",
  "api_key",
  "/proc/",
  "/etc/",
  ".sqlite",
  "search_daemon",
  "doc/",
  "agent/",
  "agent_retrieval",
];

function isPathInsideRoot(candidatePath: string, rootPath: string): boolean {
  const rel = relative(rootPath, candidatePath);
  return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

function resolveWithExistingSymlinkAncestor(targetPath: string): string {
  const abs = resolve(targetPath);
  const tailSegments: string[] = [];
  let cursor = abs;
  while (!existsSync(cursor)) {
    const parent = dirname(cursor);
    if (parent === cursor) break;
    tailSegments.unshift(basename(cursor));
    cursor = parent;
  }
  const realBase = existsSync(cursor) ? realpathSync(cursor) : cursor;
  return tailSegments.length > 0 ? join(realBase, ...tailSegments) : realBase;
}

/**
 * Hard filesystem jail for blind-sandbox evaluation sessions (`read` tool).
 * Rejects path escapes (`..`, absolute host paths, symlinks out of sandbox) and forbidden substrings.
 */
export function enforceSandboxReadJail(
  requestedPath: string,
  sandboxRoot: string,
  cwd: string = sandboxRoot,
): { allowed: boolean; reason?: string; resolvedPath?: string } {
  const trimmed = requestedPath.trim();
  if (!trimmed) {
    return {
      allowed: false,
      reason: "[SandboxReadJail] Empty path is not permitted. Use `bm25_search` and `read_node`.",
    };
  }
  const normalizedRaw = trimmed.replaceAll("\\", "/").toLowerCase();
  for (const tok of SANDBOX_FORBIDDEN_PATH_TOKENS) {
    if (normalizedRaw.includes(tok)) {
      return {
        allowed: false,
        reason: "[SandboxReadJail] Access to restricted host/corpus internals is blocked. Use `bm25_search` and `read_node`.",
      };
    }
  }
  const sandboxAbs = resolve(sandboxRoot);
  const sandboxReal = existsSync(sandboxAbs) ? realpathSync(sandboxAbs) : sandboxAbs;
  const candidateAbs = isAbsolute(trimmed) ? resolve(trimmed) : resolve(cwd, trimmed);
  const candidateReal = resolveWithExistingSymlinkAncestor(candidateAbs);

  if (!isPathInsideRoot(candidateAbs, sandboxAbs) || !isPathInsideRoot(candidateReal, sandboxReal)) {
    return {
      allowed: false,
      reason: "[SandboxReadJail] Path escapes the isolated task workspace. Use `bm25_search` and `read_node`.",
    };
  }
  const relInsideSandbox = relative(sandboxReal, candidateReal).replaceAll("\\", "/").toLowerCase();
  for (const tok of SANDBOX_FORBIDDEN_PATH_TOKENS) {
    if (relInsideSandbox.includes(tok)) {
      return {
        allowed: false,
        reason: "[SandboxReadJail] Resolved path targets restricted host files. Use `bm25_search` and `read_node`.",
      };
    }
  }
  return { allowed: true, resolvedPath: candidateReal };
}

export interface SearchTraceRecord {
  turn_index: number;
  reason: string;
  sub_queries: Array<{ qi_id: string; target_slot_id: string; qi_text: string }>;
  hit_doc_ids: string[];
  hit_chunk_ids: string[];
  retrieved_count: number;
  jev_reranked: boolean;
  total_candidates: number;
  layer2_hits: number;
  timing_ms: number;
}

export interface ReadTraceRecord {
  turn_index: number;
  action: ProgressiveDisclosureInput["action"];
  doc_id: string;
  chunk_id?: string;
  section_id?: string;
  receipt_id?: string;
  bytes_read: number;
  found: boolean;
}

export interface LlmTokenTurnRecord {
  turn_index: number;
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  total_tokens: number;
}

export interface HarnessExecutionTelemetry {
  duplicateQueryBlocks: number;
  budgetBlocks: number;
  controllerBlocks: number;
  sandboxReadJailBlocks: number;
  scopeBlocks: number;
  schemaOrPairingErrors: number;
  settleRepairCount: number;
  compactionEvents: number;
  reopenedSlotCount: number;
  slotGraphUpdates?: number;
  blockedSlotAttempts?: number;
  resolvedSlotCount?: number;
  stallNoticeCount?: number;
  maxNoProgressStreak?: number;
  semanticVerifierChecks?: number;
  semanticVerifierRejections?: number;
  preDeliveryEvaluatorChecks?: number;
  preDeliveryEvaluatorRevisions?: number;
  preDeliveryAuditToolCalls?: number;
  preDeliveryAuditDocsInspected?: string[];
  preDeliveryParseFallbacks?: number;
  preDeliveryTimeouts?: number;
  budgetExtensions?: number;
  budgetExtensionEvents?: BudgetExtensionEvent[];
  planReplanRemindersIssued?: number;
  planStepsTotal?: number;
  planStepsSucceeded?: number;
  planStepsFailed?: number;
  planStepsCanceled?: number;
  preDeliverySkippedTopRankReasons?: Array<{
    doc_id: string;
    rank?: number;
    verdict: string;
    reason: string;
  }>;
  preDeliveryNonComplianceRetries?: number;
  cleanFinalizerCalls?: number;
  cleanFinalizerAccepted?: number;
  cleanFinalizerRejectedGuard?: number;
  dynamicPdeTier?: "easy_low" | "hard_medium";
  dynamicSettleTier?: "easy_low" | "hard_medium";
  dynamicTurn0MainLevel?: "low" | "medium";
  dynamicTurn0Reasons?: string[];
  dynamicMainEscalated?: boolean;
  dynamicMainEscalationReason?: string;
  searchBufferReads?: number;
  searchBufferReadPaths?: string[];
  matchedWikiCardsSurfaced?: number;
  queryEntityLedgerCalls?: number;
  toolExecutionErrors: string[];
  searchTraces: SearchTraceRecord[];
  readTraces: ReadTraceRecord[];
  m3SearchTraces: M3SearchTraceEvent[];
  llmTokenTurns: LlmTokenTurnRecord[];
  truncationEvents?: TruncationEvent[];
}

export interface RetrievalHarnessRuntimeHandle {
  readonly flags: HarnessFeatureFlags;
  readonly store: SpatialStore;
  readonly backend: LocalSpatialZvecBackend;
  readonly ledger: RevocableBeliefLedger;
  readonly slotGraph: SlotGraphFsmController;
  readonly budget: GlobalBudgetController;
  readonly spillDir: ManagedTempSpillDir;
  readonly subagentManager: BreakthroughSubagentManager;
  readonly telemetry: HarnessExecutionTelemetry;
  cleanFinalAnswerText?: string;
}

export interface RetrievalHarnessExtensionOptions {
  flags?: HarnessFeatureFlags;
  policy?: Partial<RetrievalPolicy>;
  store?: SpatialStore;
  backend?: LocalSpatialZvecBackend;
  computeProvider?: ComputeProvider;
  m3Client?: M3BridgeClient;
  snapshotDir?: string;
  budgetOverrides?: Partial<GlobalBudgetLedger>;
  budgetExtensionPolicy?: MarginalGainBudgetPolicy;
  preservePrefixCache?: boolean;
  compactEveryNTurns?: number;
  inlineSearchPreviewHits?: number;
  readBatchSize?: number;
  includeInlineOutlineMap?: boolean;
  blindSandboxRoot?: string;
  implicitDocIdScope?: Set<string> | string[];
  enableSlotGraphFsm?: boolean;
  enableLlmVerifier?: boolean;
  enablePreDeliveryEvaluator?: boolean;
  enableCleanContextFinalizer?: boolean;
  enableProvenanceGuard?: boolean;
  enableLegacyWrapUpBlock?: boolean;
  disableLocalWindow?: boolean;
  answerableOnly?: boolean;
  preDeliveryEvaluatorFn?: (
    input: PreDeliveryEvaluatorInput,
  ) => Promise<PreDeliveryEvaluatorResult> | PreDeliveryEvaluatorResult;
  cleanContextFinalizerFn?: (
    input: CleanContextFinalizerInput,
  ) => Promise<CleanContextFinalizerResult> | CleanContextFinalizerResult;
  jevRuntime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  llmClassifyFn?: SemanticClassifierFn;
  backendOptions?: Partial<
    Omit<
      LocalSpatialZvecBackendOptions,
      "m3Client" | "snapshotDir" | "implicitDocIdScope" | "shouldAllowJevRerank" | "onM3SearchTrace"
    >
  >;
  verifierCheckFn?: (params: VerifierCheckParams) =>
    | Promise<{
        ok?: boolean;
        passed?: boolean;
        repairPrompt?: string;
        feedback?: string;
        usedJev?: boolean;
      }>
    | {
        ok?: boolean;
        passed?: boolean;
        repairPrompt?: string;
        feedback?: string;
        usedJev?: boolean;
      };
  onRuntimeCreated?: (handle: RetrievalHarnessRuntimeHandle) => void;
}
