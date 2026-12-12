/**
 * Runtime LLM & Classifier provider setup for OpenAI-compatible models, GLM-5.3, and JEV-1.14.0.
 *
 * Enforces strict secret hygiene: API keys are loaded in-memory from environment variables or
 * restricted key files and are NEVER written to logs, errors, traces, or JSON telemetry reports.
 */

import fs from "node:fs";
import path from "node:path";
import {
  ModelRuntime,
  type ExtensionAPI,
} from "@earendil-works/pi-coding-agent";
import {
  CANONICAL_DEFAULT_AGENT_MODEL_ID,
  CANONICAL_GLM_DEFAULT_BASE_URL,
  CANONICAL_OPENAI_COMPAT_DEFAULT_BASE_URL,
  resolveRuntimeEnv,
} from "../shared/effective-config.ts";
import {
  extractOutermostJsonObject,
  isAnthropicCompatProvider,
  mapGlmThinkingToPiLevel,
  normalizeGlmAnthropicRequestPayload,
  parseOpenAiChatResponseTextAndUsage,
  type GlmThinkingLevel,
  type GlmThinkingWireMode,
  type OpenAiChatSseCollected,
} from "../shared/openai-wire.ts";
import {
  loadRuntimeSecret,
  normalizeSecretToken,
  OPENAI_COMPAT_DEFAULT_KEY_FILE,
  resolveAnthropicCompatSecret,
  resolveOpenAiCompatApiKey,
  resolveRepoRoot,
  type LoadedSecret,
  type LoadSecretSpec,
  type SecretLoadMetadata,
} from "../shared/runtime-paths.ts";
import type {
  Api,
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ClassifierResult,
  CredentialStore,
  Model,
  ModelThinkingLevel,
} from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";

export {
  extractOutermostJsonObject,
  loadRuntimeSecret,
  mapGlmThinkingToPiLevel,
  normalizeGlmAnthropicRequestPayload,
  normalizeSecretToken,
  OPENAI_COMPAT_DEFAULT_KEY_FILE,
  parseOpenAiChatResponseTextAndUsage,
  resolveOpenAiCompatApiKey,
  resolveRepoRoot,
  type GlmThinkingLevel,
  type GlmThinkingWireMode,
  type LoadedSecret,
  type LoadSecretSpec,
  type OpenAiChatSseCollected,
  type SecretLoadMetadata,
};

// Legacy GLM constants preserved for historical unit tests and explicit opt-in fallback.
export const GLM_PROVIDER_ID = "glm-anthropic";
export const GLM_MODEL_ID = "glm-5.3";
export const GLM_FLASH_MODEL_ID = "glm-5.3-flash";
export const GLM_PREPROCESS_MODEL_ID = GLM_FLASH_MODEL_ID;
export const GLM_DEFAULT_MODEL_ID = GLM_MODEL_ID;
export const GLM_DEFAULT_BASE_URL = CANONICAL_GLM_DEFAULT_BASE_URL;

// Primary OpenAI-Responses compatible provider configuration.
// Provider ID MUST remain "openai" because pi-ai's openai-responses adapter restricts multi-turn
// call_id|fc_id pairing to OPENAI_TOOL_CALL_PROVIDERS = Set(["openai", "openai-codex", "opencode"]).
export const OPENAI_COMPAT_PROVIDER_ID = "openai";
export const ANTHROPIC_COMPAT_PROVIDER_ID = "anthropic-compat";
export const OPENAI_COMPAT_DEFAULT_BASE_URL = CANONICAL_OPENAI_COMPAT_DEFAULT_BASE_URL;
export const DEFAULT_AGENT_MODEL_ID = CANONICAL_DEFAULT_AGENT_MODEL_ID;

export const TYPESAFE_PROVIDER_ID = "typesafe";
export const JEV_MODEL_ID = "jev-1.14.0";

export interface CreateModelRuntimeOptions {
  enableGlm53?: boolean;
  enableJev1140?: boolean;
  agentModelId?: string;
  glmModelId?: string;
  openAiBaseUrl?: string;
  glmBaseUrl?: string;
  credentials?: CredentialStore;
  repoRoot?: string;
  /** Default false so unit/eval callers fail loudly unless optional requested. */
  allowMissingKeys?: boolean;
}

export interface ConfiguredModelRuntime {
  runtime: ModelRuntime;
  agentModel?: Model<Api>;
  glmModel?: Model<Api>;
  jevModel?: ClassifierModel<ClassifierApi>;
  glmBaseUrl: string;
  glmMeta: SecretLoadMetadata;
  jevMeta: SecretLoadMetadata;
}

export interface GlmAdapterOptions {
  thinkingLevel?: GlmThinkingLevel;
  wireMode?: GlmThinkingWireMode;
  onBeforeProviderRequest?: (payload: unknown) => unknown;
  /** Optional observer hook receiving sanitized payload summary (never secrets). */
  onPayloadInspected?: (summary: {
    model?: string;
    wireMode: GlmThinkingWireMode;
    hasThinking: boolean;
    thinkingKeys: string[];
    outputConfigEffort?: string;
    reasoningEffort?: string;
    hasTools: boolean;
    messageCount: number;
  }) => void;
}

/**
 * Normalize headers for Zhipu Anthropic Messages (`x-api-key` + `anthropic-version: 2023-06-01`).
 * Never strips `x-api-key`; removes `anthropic-beta` and duplicate Authorization headers.
 */
export function sanitizeGlmAnthropicHeaders(headers: Record<string, string | undefined>): void {
  const isAnthropicShape =
    "x-api-key" in headers ||
    "anthropic-beta" in headers ||
    "anthropic-version" in headers;
  if (!isAnthropicShape) {
    return;
  }
  if ("x-api-key" in headers && "authorization" in headers) {
    delete headers["authorization"];
  }
  if ("x-api-key" in headers && "Authorization" in headers) {
    delete headers["Authorization"];
  }
  if ("anthropic-beta" in headers) {
    delete headers["anthropic-beta"];
  }
  if (!headers["anthropic-version"]) {
    headers["anthropic-version"] = "2023-06-01";
  }
}

/**
 * Extension factory that adapts provider requests/headers (OpenAI-Responses passthrough and Anthropic/GLM normalization).
 */
export function createProviderAdapterExtension(
  options: GlmAdapterOptions = {},
): (pi: ExtensionAPI) => void {
  const thinkingLevel = options.thinkingLevel ?? "medium";
  const wireMode = options.wireMode ?? "adaptive_effort";

  return function registerGlmProviderAdapter(pi: ExtensionAPI): void {
    pi.on("before_provider_headers", (event) => {
      sanitizeGlmAnthropicHeaders(event.headers as Record<string, string | undefined>);
    });

    pi.on("before_provider_request", (event) => {
      let current = event.payload;
      const normalized = normalizeGlmAnthropicRequestPayload(current, thinkingLevel, wireMode);
      if (normalized !== undefined) {
        current = normalized;
      }
      if (options.onBeforeProviderRequest) {
        const overridden = options.onBeforeProviderRequest(current);
        if (overridden !== undefined) {
          current = overridden;
        }
      }
      if (options.onPayloadInspected && typeof current === "object" && current !== null) {
        const obj = current as Record<string, unknown>;
        const thinkingObj =
          typeof obj.thinking === "object" && obj.thinking !== null
            ? (obj.thinking as Record<string, unknown>)
            : undefined;
        const outputConfigObj =
          typeof obj.output_config === "object" && obj.output_config !== null
            ? (obj.output_config as Record<string, unknown>)
            : undefined;
        const reasoningObj =
          typeof obj.reasoning === "object" && obj.reasoning !== null
            ? (obj.reasoning as Record<string, unknown>)
            : undefined;
        options.onPayloadInspected({
          model: typeof obj.model === "string" ? obj.model : undefined,
          wireMode,
          hasThinking: thinkingObj !== undefined || reasoningObj !== undefined,
          thinkingKeys: thinkingObj
            ? Object.keys(thinkingObj).sort()
            : reasoningObj
              ? Object.keys(reasoningObj).sort()
              : [],
          outputConfigEffort:
            typeof outputConfigObj?.effort === "string" ? outputConfigObj.effort : undefined,
          reasoningEffort:
            typeof obj.reasoning_effort === "string"
              ? obj.reasoning_effort
              : typeof reasoningObj?.effort === "string"
                ? reasoningObj.effort
                : undefined,
          hasTools: Array.isArray(obj.tools) && obj.tools.length > 0,
          messageCount: Array.isArray(obj.messages)
            ? obj.messages.length
            : Array.isArray(obj.input)
              ? obj.input.length
              : 0,
        });
      }
      return current === event.payload ? undefined : current;
    });
  };
}

export const createModelProviderAdapterExtension = createProviderAdapterExtension;

/**
 * Create a standalone ModelRuntime configured with an OpenAI-compatible (or GLM) LLM and JEV-1.14.0 (`typesafe`).
 */
export async function createConfiguredModelRuntime(
  options: CreateModelRuntimeOptions = {},
): Promise<ConfiguredModelRuntime> {
  const repoRoot = options.repoRoot ?? resolveRepoRoot();
  const enableGlm53 = options.enableGlm53 ?? true;
  const enableJev1140 = options.enableJev1140 ?? true;
  const allowMissingKeys = options.allowMissingKeys ?? false;
  const runtimeEnv = resolveRuntimeEnv(process.env, repoRoot);
  const selectedModelId =
    options.agentModelId ?? options.glmModelId ?? runtimeEnv.agentModel;
  const useLegacyGlm = selectedModelId.startsWith("glm-");
  const useAnthropicCompat = !useLegacyGlm && isAnthropicCompatProvider(runtimeEnv.llmProvider);
  const glmBaseUrl = (
    useLegacyGlm
      ? options.glmBaseUrl ?? options.openAiBaseUrl ?? runtimeEnv.glmBaseUrl
      : useAnthropicCompat
        ? (options.openAiBaseUrl ? options.openAiBaseUrl.replace(/\/v1\/?$/, "") : runtimeEnv.anthropicBaseUrl)
        : options.openAiBaseUrl ?? options.glmBaseUrl ?? runtimeEnv.openaiBaseUrl
  ).replace(/\/+$/, "");

  const runtime = await ModelRuntime.create({
    ...(options.credentials ? { credentials: options.credentials } : {}),
    modelsPath: null,
    refreshOnCreate: false,
  });

  const glmSecret = enableGlm53
    ? useLegacyGlm
      ? loadRuntimeSecret({
          label: "GLM-5.3",
          envValueVar: "AR_GLM_API_KEY",
          envFileVar: "AR_GLM_KEY_FILE",
          defaultRelPath: "",
          repoRoot,
        })
      : useAnthropicCompat
        ? resolveAnthropicCompatSecret(repoRoot)
        : loadRuntimeSecret({
            label: "OpenAI-Compatible LLM",
            envValueVar: "AR_OPENAI_API_KEY",
            fallbackEnvValueVar: "OPENAI_API_KEY",
            envFileVar: "AR_OPENAI_KEY_FILE",
            defaultRelPath: OPENAI_COMPAT_DEFAULT_KEY_FILE,
            repoRoot,
          })
    : {
        meta: {
          label: useLegacyGlm
            ? "GLM-5.3"
            : useAnthropicCompat
              ? "Anthropic-Compatible LLM"
              : "OpenAI-Compatible LLM",
          configured: false,
          source: "missing" as const,
        },
      };

  const jevSecret = enableJev1140
    ? loadRuntimeSecret({
        label: "JEV-1.14.0",
        envValueVar: "TYPESAFE_API_KEY",
        fallbackEnvValueVar: "AR_JEV_API_KEY",
        envFileVar: "AR_JEV_KEY_FILE",
        defaultRelPath: "",
        repoRoot,
      })
    : {
        meta: { label: "JEV-1.14.0", configured: false, source: "missing" as const },
      };

  let glmModel: Model<Api> | undefined;
  if (enableGlm53) {
    if (!glmSecret.value) {
      if (!allowMissingKeys) {
        throw new Error(
          useLegacyGlm
            ? `GLM-5.3 API key not found (checked AR_GLM_API_KEY and ${glmSecret.meta.resolvedPath ?? "AR_GLM_KEY_FILE"})`
            : `OpenAI-compatible API key not found (checked AR_OPENAI_API_KEY, OPENAI_API_KEY, and AR_OPENAI_KEY_FILE)`,
        );
      }
    } else {
      const thinkingMap = {
        minimal: "low",
        low: "low",
        medium: "medium",
        high: "high",
        xhigh: "high",
      } as const;
      if (useLegacyGlm) {
        runtime.registerProvider(GLM_PROVIDER_ID, {
          name: "Zhipu GLM Anthropic",
          baseUrl: glmBaseUrl,
          api: "anthropic-messages",
          apiKey: glmSecret.value,
          authHeader: false,
          headers: {
            "anthropic-version": "2023-06-01",
          },
          models: [
            {
              id: GLM_MODEL_ID,
              name: "GLM-5.3",
              api: "anthropic-messages",
              reasoning: true,
              input: ["text"],
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
              contextWindow: 128000,
              maxTokens: 8192,
              thinkingLevelMap: thinkingMap,
            },
            {
              id: GLM_FLASH_MODEL_ID,
              name: "GLM-5.3-Flash",
              api: "anthropic-messages",
              reasoning: true,
              input: ["text"],
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
              contextWindow: 128000,
              maxTokens: 8192,
              thinkingLevelMap: thinkingMap,
            },
          ],
        });
        await runtime.setRuntimeApiKey(GLM_PROVIDER_ID, glmSecret.value);
        glmModel = runtime.getModel(GLM_PROVIDER_ID, selectedModelId);
        if (!glmModel) {
          throw new Error(`Failed to resolve registered model ${GLM_PROVIDER_ID}/${selectedModelId}`);
        }
      } else if (useAnthropicCompat) {
        runtime.registerProvider(ANTHROPIC_COMPAT_PROVIDER_ID, {
          name: "Anthropic-Compatible",
          baseUrl: glmBaseUrl,
          api: "anthropic-messages",
          apiKey: glmSecret.value,
          authHeader: false,
          headers: {
            "anthropic-version": "2023-06-01",
          },
          models: [
            {
              id: selectedModelId,
              name: selectedModelId,
              api: "anthropic-messages",
              reasoning: true,
              input: ["text"],
              // Base tier (<=100K prompt context); calls >100K scale 5x to $0.50/$2.50/$0.05/$0.625 per 1M.
              cost: { input: 0.1, output: 0.5, cacheRead: 0.01, cacheWrite: 0.125 },
              contextWindow: 200_000,
              maxTokens: 16_384,
              thinkingLevelMap: thinkingMap,
              compat: {
                forceAdaptiveThinking: true,
                supportsEagerToolInputStreaming: true,
                supportsCacheControlOnTools: true,
                supportsLongCacheRetention: false,
                supportsMidConvoSystemMessages: false,
                supportsMidConvoToolChanges: false,
                supportsMidConvoEffort: false,
              },
            },
          ],
        });
        await runtime.setRuntimeApiKey(ANTHROPIC_COMPAT_PROVIDER_ID, glmSecret.value);
        glmModel = runtime.getModel(ANTHROPIC_COMPAT_PROVIDER_ID, selectedModelId);
        if (!glmModel) {
          throw new Error(
            `Failed to resolve registered model ${ANTHROPIC_COMPAT_PROVIDER_ID}/${selectedModelId}`,
          );
        }
      } else {
        runtime.registerProvider(OPENAI_COMPAT_PROVIDER_ID, {
          name: "OpenAI-Compatible",
          baseUrl: glmBaseUrl,
          api: "openai-responses",
          apiKey: glmSecret.value,
          models: [
            {
              id: selectedModelId,
              name: selectedModelId,
              api: "openai-responses",
              reasoning: true,
              input: ["text"],
              cost: { input: 1.0, output: 5.0, cacheRead: 0.05, cacheWrite: 0 },
              contextWindow: 128000,
              maxTokens: 16384,
              thinkingLevelMap: thinkingMap,
              compat: {
                supportsDeveloperRole: true,
                supportsMidConvoSystemMessages: true,
                supportsLongCacheRetention: true,
                supportsStrictMode: true,
                supportsMaxOutputTokens: true,
                supportsMidConvoEffort: true,
              },
            },
          ],
        });
        await runtime.setRuntimeApiKey(OPENAI_COMPAT_PROVIDER_ID, glmSecret.value);
        glmModel = runtime.getModel(OPENAI_COMPAT_PROVIDER_ID, selectedModelId);
        if (!glmModel) {
          throw new Error(
            `Failed to resolve registered model ${OPENAI_COMPAT_PROVIDER_ID}/${selectedModelId}`,
          );
        }
      }
    }
  }

  let jevModel: ClassifierModel<ClassifierApi> | undefined;
  if (enableJev1140) {
    if (!jevSecret.value) {
      if (!allowMissingKeys) {
        throw new Error(
          `JEV-1.14.0 API key not found (checked TYPESAFE_API_KEY, AR_JEV_API_KEY, and AR_JEV_KEY_FILE)`,
        );
      }
    } else {
      await runtime.setRuntimeApiKey(TYPESAFE_PROVIDER_ID, jevSecret.value);
      jevModel = runtime.getModelOfType("classifier", TYPESAFE_PROVIDER_ID, JEV_MODEL_ID);
      if (!jevModel) {
        // Pi static catalog ships `jev-latest`; pin `jev-1.14.0` explicitly for reproducibility.
        runtime.registerProvider(TYPESAFE_PROVIDER_ID, {
          baseUrl: "https://api.typesafe.ai/v1/",
          apiKey: jevSecret.value,
          models: [
            {
              type: "classifier",
              id: JEV_MODEL_ID,
              name: "Jev 1.14.0",
              api: "typesafe-system-one",
              input: ["text"],
              cost: { input: 0.042, output: 0, cacheRead: 0, cacheWrite: 0 },
              contextWindow: 32000,
            },
          ],
        });
        await runtime.setRuntimeApiKey(TYPESAFE_PROVIDER_ID, jevSecret.value);
        jevModel = runtime.getModelOfType("classifier", TYPESAFE_PROVIDER_ID, JEV_MODEL_ID);
      }
      if (!jevModel) {
        throw new Error(
          `Classifier model ${TYPESAFE_PROVIDER_ID}/${JEV_MODEL_ID} not found in Pi ModelRuntime catalog`,
        );
      }
    }
  }

  return {
    runtime,
    agentModel: glmModel,
    glmModel,
    jevModel,
    glmBaseUrl,
    glmMeta: glmSecret.meta,
    jevMeta: jevSecret.meta,
  };
}

export interface JevEvidenceScoreInput {
  query: string;
  activeSlotsSummary: string;
  docTitle: string;
  sectionPath: string;
  passageText: string;
}

export interface JevEvidenceScoreOutput {
  directAnswerProb: number;
  bridgeClueProb: number;
  counterEvidenceProb: number;
  anyUsefulEvidenceProb: number;
  predictedCategory: "DIRECT_ANSWER" | "BRIDGE_CLUE" | "COUNTER_EVIDENCE" | "IRRELEVANT";
  durationMs: number;
  stopReason: ClassifierResult["stopReason"];
  errorMessage?: string;
}

/**
 * Score a candidate passage with JEV-1.14.0 along 3 calibrated retrieval roles:
 * Direct Answer, Bridge Clue (intermediate entity/version without final answer), and Counter-Evidence.
 */
export async function scorePassageWithJev(
  runtime: ModelRuntime,
  jevModel: ClassifierModel<ClassifierApi>,
  input: JevEvidenceScoreInput,
  signal?: AbortSignal,
): Promise<JevEvidenceScoreOutput> {
  const started = performance.now();
  const context: ClassifierContext = {
    state: {
      original_query: input.query,
      active_information_gaps: input.activeSlotsSummary,
      candidate_document_title: input.docTitle,
      candidate_section_path: input.sectionPath,
      candidate_passage_text: input.passageText,
    },
    questions: {
      direct_answer: {
        type: "bool",
        instructions:
          "Does the candidate passage directly state an explicit fact, entity, date, or conclusion that directly answers the original_query?",
        criteria: {
          true: "The passage contains direct factual information explicitly answering at least one core requirement of original_query.",
          false: "The passage does not directly answer original_query on its own (it may be off-topic, merely a bridge reference, or only contradict another claim).",
        },
      },
      bridge_clue: {
        type: "bool",
        instructions:
          "Does the candidate passage provide a valid bridge clue — such as linking an entity alias, codename, intermediate hop target, owner, version, or cross-reference — that helps fill active_information_gaps for subsequent retrieval even without giving the final answer?",
        criteria: {
          true: "The passage identifies a relevant intermediate entity, codename mapping, hop relation, timestamp pointer, or section reference useful to resolve active_information_gaps.",
          false: "The passage provides no actionable intermediate link, entity resolution, or navigation clue for active_information_gaps.",
        },
      },
      counter_evidence: {
        type: "bool",
        instructions:
          "Does the candidate passage deprecate, retract, revoke, supersede, contradict, or narrow a condition/claim/project relevant to original_query or active_information_gaps?",
        criteria: {
          true: "The passage explicitly states a cancellation, retraction, superseding version, exception, or factual contradiction relevant to the query topic.",
          false: "The passage does not introduce a retraction, deprecation, superseding update, or contradiction.",
        },
      },
    },
  };

  const result = await runtime.classify(jevModel, context, { signal });
  const durationMs = Math.round(performance.now() - started);

  const getProb = (key: string): number => {
    const ans = result.answers[key];
    return ans && ans.type === "bool" ? ans.probability : 0;
  };

  const directAnswerProb = getProb("direct_answer");
  const bridgeClueProb = getProb("bridge_clue");
  const counterEvidenceProb = getProb("counter_evidence");
  const anyUsefulEvidenceProb = Math.max(directAnswerProb, bridgeClueProb, counterEvidenceProb);

  let predictedCategory: JevEvidenceScoreOutput["predictedCategory"] = "IRRELEVANT";
  if (anyUsefulEvidenceProb >= 0.45) {
    if (counterEvidenceProb >= directAnswerProb && counterEvidenceProb >= bridgeClueProb) {
      predictedCategory = "COUNTER_EVIDENCE";
    } else if (directAnswerProb >= bridgeClueProb) {
      predictedCategory = "DIRECT_ANSWER";
    } else {
      predictedCategory = "BRIDGE_CLUE";
    }
  }

  return {
    directAnswerProb,
    bridgeClueProb,
    counterEvidenceProb,
    anyUsefulEvidenceProb,
    predictedCategory,
    durationMs,
    stopReason: result.stopReason,
    errorMessage: result.errorMessage,
  };
}
