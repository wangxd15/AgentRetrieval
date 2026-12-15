/**
 * Unified Non-Secret Runtime Environment & `effective_config` Builder (`shared/effective-config.ts`)
 *
 * Centralizes scattered `process.env.AR_*` precedence rules and produces a
 * secret-free `EffectiveHarnessConfig` snapshot for run manifests, eval reports,
 * and evolution state checkpoints.
 *
 * IMPORTANT: Must NOT import any higher-layer module (`llm`, `harness`, `retrieval`, etc.).
 */

import path from "node:path";
import type { HarnessStagePreset } from "../contracts/policy.ts";
import type { LexicalProfileId } from "../contracts/storage.ts";
import type { PromptFingerprintBundle } from "./prompt-fingerprint.ts";

export const CANONICAL_DEFAULT_AGENT_MODEL_ID = "gpt-5";
export const CANONICAL_OPENAI_COMPAT_DEFAULT_BASE_URL = "https://api.openai.com/v1";
export const CANONICAL_GLM_DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/anthropic";

export type HarnessPresetName =
  | "PRODUCTION_AUTONOMOUS"
  | "LEGACY_FLAGSHIP"
  | "BASELINE_MVP"
  | "CUSTOM";

export interface ResolvedRuntimeEnv {
  varDir: string;
  sharedDatasetsDir: string;
  llmProvider: string;
  agentModel: string;
  judgeModel: string;
  evolveModel: string;
  openaiBaseUrl: string;
  anthropicBaseUrl: string;
  glmBaseUrl: string;
  thinkingLevel: string;
  verifierModel: string;
  verifierThinkingLevel: string;
  verifierBaseUrl?: string;
  searchEngine: string;
  enableCleanFinalizerEnv: boolean;
  sag2PostCleanEnv?: string;
  harnessCandidateFile?: string;
}

export interface EffectiveHarnessConfig {
  schema_version: "1.0.0";
  preset: HarnessPresetName;
  stage_preset: HarnessStagePreset;
  lexical_profile: LexicalProfileId;
  agent_model?: string;
  thinking_level?: string;
  verifier_model?: string;
  verifier_thinking_level?: string;
  search_engine: string;
  disable_local_window: boolean;
  inline_search_preview_hits: number;
  read_batch_size?: number;
  compact_every_n_turns?: number;
  enable_slot_graph_fsm: boolean;
  enable_jev_rerank?: boolean;
  enable_sag2?: boolean;
  sag2_max_hops?: number;
  enable_pre_delivery_evaluator: boolean;
  enable_clean_context_finalizer: boolean;
  enable_provenance_guard: boolean;
  enable_legacy_wrap_up_block: boolean;
  answerable_only: boolean;
  candidate_id?: string;
  candidate_file_basename?: string;
  prompts: PromptFingerprintBundle;
}

/**
 * Resolve strictly non-secret environment variables with canonical precedence.
 * API keys, bearer tokens, and `*_KEY_FILE` paths are intentionally excluded.
 */
export function resolveRuntimeEnv(
  env: Record<string, string | undefined> = process.env,
  repoRoot?: string,
): ResolvedRuntimeEnv {
  const root = repoRoot ? path.resolve(repoRoot) : path.resolve(import.meta.dirname, "../../..");
  const varDir = env.AR_VAR_DIR?.trim() || path.resolve(root, "var");
  const sharedDatasetsDir = env.AR_SHARED_DATASETS_DIR?.trim() || path.resolve(root, "datasets");
  const agentModel =
    env.AR_AGENT_MODEL?.trim() ||
    env.AR_OPENAI_MODEL?.trim() ||
    env.OPENAI_MODEL?.trim() ||
    env.AR_GLM_MODEL?.trim() ||
    CANONICAL_DEFAULT_AGENT_MODEL_ID;
  const judgeModel =
    env.AR_JUDGE_MODEL?.trim() ||
    env.AR_OPENAI_MODEL?.trim() ||
    env.AR_AGENT_MODEL?.trim() ||
    agentModel;
  const evolveModel =
    env.AR_EVOLVE_MODEL?.trim() ||
    env.AR_OPENAI_MODEL?.trim() ||
    env.AR_AGENT_MODEL?.trim() ||
    CANONICAL_DEFAULT_AGENT_MODEL_ID;
  const llmProvider = (env.AR_LLM_PROVIDER?.trim().toLowerCase() || "openai_compat");
  const openaiBaseUrl = (
    env.AR_OPENAI_BASE_URL?.trim() ||
    env.OPENAI_BASE_URL?.trim() ||
    CANONICAL_OPENAI_COMPAT_DEFAULT_BASE_URL
  ).replace(/\/+$/, "");
  const anthropicBaseUrl = (
    env.AR_ANTHROPIC_BASE_URL?.trim() ||
    env.ANTHROPIC_BASE_URL?.trim() ||
    openaiBaseUrl.replace(/\/v1\/?$/, "")
  ).replace(/\/+$/, "");
  const glmBaseUrl = (
    env.AR_GLM_BASE_URL?.trim() ||
    CANONICAL_GLM_DEFAULT_BASE_URL
  ).replace(/\/+$/, "");
  const thinkingLevel =
    env.AR_THINKING_LEVEL?.trim() || (env.AR_DYNAMIC_MAIN_ROUTING === "0" ? "medium" : "low");
  const verifierModel = env.AR_VERIFIER_MODEL?.trim() || agentModel;
  const verifierThinkingLevel = env.AR_VERIFIER_THINKING_LEVEL?.trim() || "medium";
  const verifierBaseUrl = env.AR_VERIFIER_BASE_URL?.trim()?.replace(/\/+$/, "") || undefined;
  const searchEngine = env.AR_SEARCH_ENGINE?.trim() || "auto";
  const enableCleanFinalizerEnv = env.AR_ENABLE_CLEAN_FINALIZER?.trim() !== "0";
  const sag2PostCleanEnv = env.AR_SAG2_POST_CLEAN?.trim() || undefined;
  const harnessCandidateFile = env.AR_HARNESS_CANDIDATE_FILE?.trim() || undefined;

  return {
    varDir,
    sharedDatasetsDir,
    llmProvider,
    agentModel,
    judgeModel,
    evolveModel,
    openaiBaseUrl,
    anthropicBaseUrl,
    glmBaseUrl,
    thinkingLevel,
    verifierModel,
    verifierThinkingLevel,
    ...(verifierBaseUrl !== undefined ? { verifierBaseUrl } : {}),
    searchEngine,
    enableCleanFinalizerEnv,
    ...(sag2PostCleanEnv !== undefined ? { sag2PostCleanEnv } : {}),
    ...(harnessCandidateFile !== undefined ? { harnessCandidateFile } : {}),
  };
}

/**
 * Assemble a deterministic, secret-free `EffectiveHarnessConfig` snapshot.
 */
export function buildEffectiveHarnessConfig(params: {
  preset: HarnessPresetName;
  stagePreset: HarnessStagePreset;
  lexicalProfile: LexicalProfileId;
  agentModel?: string;
  thinkingLevel?: string;
  verifierModel?: string;
  verifierThinkingLevel?: string;
  searchEngine?: string;
  disableLocalWindow: boolean;
  inlineSearchPreviewHits: number;
  readBatchSize?: number;
  compactEveryNTurns?: number;
  enableSlotGraphFsm: boolean;
  enableJevRerank?: boolean;
  enableSag2?: boolean;
  sag2MaxHops?: number;
  enablePreDeliveryEvaluator: boolean;
  enableCleanContextFinalizer: boolean;
  enableProvenanceGuard: boolean;
  enableLegacyWrapUpBlock: boolean;
  answerableOnly: boolean;
  candidateId?: string;
  candidateFilePath?: string;
  prompts: PromptFingerprintBundle;
}): EffectiveHarnessConfig {
  const candidateBase = params.candidateFilePath?.trim()
    ? path.basename(params.candidateFilePath.trim())
    : undefined;
  return {
    schema_version: "1.0.0",
    preset: params.preset,
    stage_preset: params.stagePreset,
    lexical_profile: params.lexicalProfile,
    ...(params.agentModel ? { agent_model: params.agentModel } : {}),
    ...(params.thinkingLevel ? { thinking_level: params.thinkingLevel } : {}),
    ...(params.verifierModel ? { verifier_model: params.verifierModel } : {}),
    ...(params.verifierThinkingLevel ? { verifier_thinking_level: params.verifierThinkingLevel } : {}),
    search_engine: params.searchEngine?.trim() || "auto",
    disable_local_window: params.disableLocalWindow,
    inline_search_preview_hits: params.inlineSearchPreviewHits,
    ...(params.readBatchSize !== undefined ? { read_batch_size: params.readBatchSize } : {}),
    ...(params.compactEveryNTurns !== undefined
      ? { compact_every_n_turns: params.compactEveryNTurns }
      : {}),
    enable_slot_graph_fsm: params.enableSlotGraphFsm,
    ...(params.enableJevRerank !== undefined ? { enable_jev_rerank: params.enableJevRerank } : {}),
    ...(params.enableSag2 !== undefined ? { enable_sag2: params.enableSag2 } : {}),
    ...(params.sag2MaxHops !== undefined ? { sag2_max_hops: params.sag2MaxHops } : {}),
    enable_pre_delivery_evaluator: params.enablePreDeliveryEvaluator,
    enable_clean_context_finalizer: params.enableCleanContextFinalizer,
    enable_provenance_guard: params.enableProvenanceGuard,
    enable_legacy_wrap_up_block: params.enableLegacyWrapUpBlock,
    answerable_only: params.answerableOnly,
    ...(params.candidateId ? { candidate_id: params.candidateId } : {}),
    ...(candidateBase ? { candidate_file_basename: candidateBase } : {}),
    prompts: params.prompts,
  };
}
