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

// Legacy GLM constants preserved for historical unit tests and explicit opt-in fallback.
export const GLM_PROVIDER_ID = "glm-anthropic";
export const GLM_MODEL_ID = "glm-5.3";
export const GLM_FLASH_MODEL_ID = "glm-5.3-flash";
export const GLM_PREPROCESS_MODEL_ID = GLM_FLASH_MODEL_ID;
export const GLM_DEFAULT_MODEL_ID = GLM_MODEL_ID;
export const GLM_DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/anthropic";

// Primary OpenAI-Responses compatible provider configuration.
// Provider ID MUST remain "openai" because pi-ai's openai-responses adapter restricts multi-turn
// call_id|fc_id pairing to OPENAI_TOOL_CALL_PROVIDERS = Set(["openai", "openai-codex", "opencode"]).
export const OPENAI_COMPAT_PROVIDER_ID = "openai";
export const OPENAI_COMPAT_DEFAULT_BASE_URL = "https://api.openai.com/v1";
export const OPENAI_COMPAT_DEFAULT_KEY_FILE = "";
export const DEFAULT_AGENT_MODEL_ID = "gpt-5";

export const TYPESAFE_PROVIDER_ID = "typesafe";
export const JEV_MODEL_ID = "jev-1.14.0";

export function normalizeSecretToken(raw: string): string {
  return raw.replace(/^\uFEFF/, "").trim();
}

export type GlmThinkingLevel = "low" | "medium" | "high" | "max";
export type GlmThinkingWireMode = "adaptive_effort" | "glm_effort" | "native";

export interface LoadSecretSpec {
  label: string;
  envValueVar: string;
  fallbackEnvValueVar?: string;
  envFileVar: string;
  defaultRelPath: string;
  repoRoot?: string;
}

export interface SecretLoadMetadata {
  label: string;
  configured: boolean;
  source: "env_value" | "env_file" | "default_file" | "missing";
  resolvedPath?: string;
}

export interface LoadedSecret {
  value?: string;
  meta: SecretLoadMetadata;
}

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

export function resolveRepoRoot(startDir: string = import.meta.dirname): string {
  let current = path.resolve(startDir);
  for (let depth = 0; depth < 8; depth += 1) {
    if (
      fs.existsSync(path.join(current, "pyproject.toml")) &&
      fs.existsSync(path.join(current, "agent"))
    ) {
      return current;
    }
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return path.resolve(import.meta.dirname, "../../..");
}

function resolvePathFromRoot(rawPath: string, repoRoot: string): string {
  return path.isAbsolute(rawPath) ? rawPath : path.resolve(repoRoot, rawPath);
}

/**
 * Load an API key without exposing any key bytes in errors or metadata.
 */
export function loadRuntimeSecret(spec: LoadSecretSpec): LoadedSecret {
  const repoRoot = spec.repoRoot ?? resolveRepoRoot();
  const rawDirect =
    process.env[spec.envValueVar] ??
    (spec.fallbackEnvValueVar ? process.env[spec.fallbackEnvValueVar] : undefined);
  const directVal = rawDirect ? normalizeSecretToken(rawDirect) : "";
  if (directVal) {
    return {
      value: directVal,
      meta: {
        label: spec.label,
        configured: true,
        source: "env_value",
      },
    };
  }

  const envFileRaw = process.env[spec.envFileVar]?.trim();
  const sourceKind = envFileRaw ? "env_file" : "default_file";
  const candidateRelPath = envFileRaw || spec.defaultRelPath;
  if (!candidateRelPath) {
    return {
      meta: {
        label: spec.label,
        configured: false,
        source: "missing",
      },
    };
  }
  const resolvedPath = resolvePathFromRoot(candidateRelPath, repoRoot);

  if (!fs.existsSync(resolvedPath)) {
    return {
      meta: {
        label: spec.label,
        configured: false,
        source: "missing",
        resolvedPath,
      },
    };
  }

  const fileValue = normalizeSecretToken(fs.readFileSync(resolvedPath, "utf8"));
  if (!fileValue) {
    throw new Error(`Secret file for ${spec.label} is empty at ${resolvedPath}`);
  }

  return {
    value: fileValue,
    meta: {
      label: spec.label,
      configured: true,
      source: sourceKind,
      resolvedPath,
    },
  };
}

export function mapGlmThinkingToPiLevel(level: GlmThinkingLevel = "medium"): ModelThinkingLevel {
  if (level === "max") return "high";
  return level;
}

function sanitizeJsonSchemaNodeForGlm(node: unknown): unknown {
  if (Array.isArray(node)) {
    return node.map((item) => sanitizeJsonSchemaNodeForGlm(item));
  }
  if (typeof node !== "object" || node === null) {
    return node;
  }
  const copy: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(node as Record<string, unknown>)) {
    if (key === "~optional" || key === "additionalItems") {
      continue;
    }
    if (key === "items" && Array.isArray(val)) {
      // Third-party gateways often reject Draft-07 tuple `items: [...]` arrays with 1210.
      copy.items = { type: "string" };
      continue;
    }
    copy[key] = sanitizeJsonSchemaNodeForGlm(val);
  }
  return copy;
}

/**
 * Normalize an Anthropic-protocol Messages payload for Zhipu GLM-5.3 / GLM-5.3-Flash (`/api/anthropic`).
 * Default `"adaptive_effort"` sends `thinking: { type: "adaptive" }` + `output_config: { effort }`
 * matching Zhipu's Anthropic-compatible `/api/anthropic/v1/messages` contract.
 */
export function normalizeGlmAnthropicRequestPayload(
  payload: unknown,
  thinkingLevel: GlmThinkingLevel = "medium",
  wireMode: GlmThinkingWireMode = "adaptive_effort",
): Record<string, unknown> | undefined {
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    return undefined;
  }
  const cloned: Record<string, unknown> = { ...(payload as Record<string, unknown>) };
  if (!String(cloned.model ?? "").startsWith("glm-")) {
    return undefined;
  }

  if (wireMode === "adaptive_effort") {
    const mappedEffort = thinkingLevel === "max" ? "high" : thinkingLevel;
    cloned.thinking = { type: "adaptive" };
    cloned.output_config = { effort: mappedEffort };
    if ("reasoning_effort" in cloned) {
      delete cloned.reasoning_effort;
    }
  } else if (wireMode === "glm_effort") {
    const mappedEffort = thinkingLevel === "max" ? "high" : thinkingLevel;
    cloned.thinking = { type: "enabled" };
    cloned.reasoning_effort = mappedEffort;
  }

  if (Array.isArray(cloned.tools)) {
    cloned.tools = cloned.tools.map((tool) => {
      if (typeof tool !== "object" || tool === null) return tool;
      const t = { ...(tool as Record<string, unknown>) };
      delete t.eager_input_streaming;
      if (t.input_schema !== undefined) {
        t.input_schema = sanitizeJsonSchemaNodeForGlm(t.input_schema);
      }
      return t;
    });
  }

  // Strip Anthropic-specific fields that third-party Anthropic-compatible gateways reject.
  if ("betas" in cloned) {
    delete cloned.betas;
  }
  if ("context_management" in cloned) {
    delete cloned.context_management;
  }
  if ("metadata" in cloned && cloned.metadata === undefined) {
    delete cloned.metadata;
  }

  return cloned;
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
  const selectedModelId =
    options.agentModelId ??
    options.glmModelId ??
    (process.env.AR_AGENT_MODEL?.trim() ||
      process.env.AR_OPENAI_MODEL?.trim() ||
      process.env.OPENAI_MODEL?.trim() ||
      process.env.AR_GLM_MODEL?.trim() ||
      DEFAULT_AGENT_MODEL_ID);
  const useLegacyGlm = selectedModelId.startsWith("glm-");
  const glmBaseUrl = (
    useLegacyGlm
      ? options.glmBaseUrl ??
        options.openAiBaseUrl ??
        (process.env.AR_GLM_BASE_URL?.trim() || GLM_DEFAULT_BASE_URL)
      : options.openAiBaseUrl ??
        options.glmBaseUrl ??
        (process.env.AR_OPENAI_BASE_URL?.trim() ||
          process.env.OPENAI_BASE_URL?.trim() ||
          OPENAI_COMPAT_DEFAULT_BASE_URL)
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
          label: useLegacyGlm ? "GLM-5.3" : "OpenAI-Compatible LLM",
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
              cost: { input: 1.25, output: 10.0, cacheRead: 0.125, cacheWrite: 0 },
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

export interface PreDeliveryEvaluatorCandidate {
  doc_id: string;
  title: string;
  best_rank: number;
  is_read: boolean;
  nav_hint?: string;
  preview_snippet?: string;
  skipped_higher_rank?: boolean;
  same_title_as_read?: boolean;
}

export interface PreDeliveryEvaluatorWikiLead {
  doc_id: string;
  title: string;
  wiki_type: string;
  is_read: boolean;
  linked_doc_ids: string[];
  preview: string;
}

export interface PreDeliveryEvaluatorReadExcerpt {
  doc_id: string;
  title: string;
  excerpt: string;
  full_doc_read?: boolean;
  read_bytes?: number;
  total_bytes?: number;
}

export interface PreDeliveryEvaluatorInput {
  question: string;
  draftText: string;
  surfacedWikiLeads: PreDeliveryEvaluatorWikiLead[];
  surfacedCandidates: PreDeliveryEvaluatorCandidate[];
  verifiedReadExcerpts: PreDeliveryEvaluatorReadExcerpt[];
  remainingWallMs: number;
  searchCallCount?: number;
  hasEntityLedger?: boolean;
  entityLedgerCalls?: number;
  answerableOnly?: boolean;
  signal?: AbortSignal;
}

export interface PreDeliveryEvaluatorSkippedReason {
  doc_id: string;
  rank?: number;
  verdict: "EXCLUDE" | "MUST_READ";
  reason: string;
}

export interface PreDeliveryEvaluatorResult {
  verdict: "PASS" | "REVISE";
  rationale?: string;
  actionableGuidance?: string;
  targetDocIds?: string[];
  skippedTopRankReasons?: PreDeliveryEvaluatorSkippedReason[];
  usage?: {
    inputTokens: number;
    cacheReadTokens: number;
    cacheWriteTokens: number;
    outputTokens: number;
  };
}

export const PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT = `You are an independent Pre-Delivery Rubric & Completeness Evaluator auditing a Retrieval Agent's draft answer against surfaced search candidates, derived navigation leads, and verified primary read excerpts before final delivery.

Audit the draft along FOUR concrete retrieval & synthesis criteria:
1. Unread High-Signal Candidates, Higher-Rank Skip Accountability, Entity Ledger & Multi-Hop Persistence:
   - **Higher-Rank Skip Accountability (MANDATORY)**: For EVERY candidate marked \`[SKIPPED_HIGHER_RANK]\` (any unread Rank #1 or unread top-ranked candidate strictly ahead of the highest-ranked read primary doc, or any \`[SAME_TITLE_AS_READ]\` sibling), you MUST output a concise 1-sentence entry in \`skipped_top_rank_reasons\` with \`"verdict": "EXCLUDE"\` or \`"MUST_READ"\`.
     Mark \`"MUST_READ"\` (and include \`doc_id\` in \`target_doc_ids\` with \`"verdict": "REVISE"\`) ONLY when the candidate's title + snippet show **concrete, specific evidence** that it directly answers an unresolved part of Q0, supersedes/updates a dated fact in the draft, states a restriction/exception ("not supported"), or is a distinct \`[SAME_TITLE_AS_READ]\` passage; mark \`"EXCLUDE"\` for tangential, generic overview, or different-customer/different-incident sibling docs when the draft already provides a complete, grounded answer from Rank #1 / verified primary docs.
   - **Entity Ledger & Multi-Part Search Completeness**: Check the runtime header (\`Search Calls\`, \`Entity Ledger Available\`).
     (a) If \`Entity Ledger Available: true (calls=0)\` on a broad-fanout, lifecycle ("discussed but not implemented", "reverted", "could not be added"), or "all unresolved issues" question, return \`"verdict": "REVISE"\` instructing the agent to call \`query_entity_ledger\` and verify uncovered \`source_doc_id\`s via \`read_node\`.
     (b) If \`Search Calls: 1\` on a multi-part, end-to-end process, comparison, or plural-enumeration question and Verified Read Excerpts explicitly mention an unsearched companion service/procedure/product doc title or ID, return \`"verdict": "REVISE"\` instructing 1 targeted follow-up \`bm25_search\` for that companion doc.
     (c) Also scan compact Rank #21..#55 overflow title leads in case Top-20 missed an exact-title match or dedicated runbook/guide.
   - Inspect \`[UNREAD]\` candidates (especially \`best_rank <= 8\`, chronologically later sessions/episodes/revisions, sibling threads/PRs, or unread navigation wiki timelines) and check \`[PARTIAL_READ]\` coverage on technical papers/guides. Did the draft converge while:
     - leaving an \`[UNREAD]\` candidate whose title, nav_hint, linked_doc_ids, or snippet plausibly updates/supersedes an upstream or downstream fact, adds missing qualifying items/causes/branches, or supplies a dedicated recovery/next-hop doc; OR
     - omitting an explicitly asked slot/constraint from Q0 (e.g., throughput + top-10 latency, burst pool, late-December dates, canonical template links, or resolved spec), noting a spec/version mismatch, or settling on a look-alike company/test/page while >40000ms wall time remains — if so, return \`"verdict": "REVISE"\` naming unread sibling doc_id(s) or instructing 1 follow-up bm25_search with must_not_contain excluding the falsified entity/doc_id plus alternative technical synonyms; OR
     - abstaining on a nested 3-4 hop question after resolving only Hops 1-2 when downstream hop clues remain unsearched (with >40000ms wall time left) — if so, return \`"verdict": "REVISE"\` naming the concrete unread doc_id(s) or exact next-hop search keywords; OR
     - claiming information is missing after reading only the opening/abstract (\`[PARTIAL_READ]\`) of a paper or long guide without inspecting Methods/Experiments/Results/tables?
2. Entity, Speaker/Owner & UI-Container Identity vs. Natural Functional Entailment:
   Compare Q0's exact subject, speaker/owner, product, timestamp premise, and UI screen/form/page container against Verified Read Excerpts (including deep [Cited Lines]). Did the draft confuse two distinct speakers/entities/owners/pages (e.g., answering from a sibling page, or attributing Speaker B's own movie, studio, business, project, possession, or dated recent action ("on <Date>, B watched/did X recently while Q0's Speaker A only asked or recalled watching/doing X months earlier") to Q0's Speaker A even when Speaker A only replied), or treat an "[ASSISTANT]" generic ballpark estimate/template suggestion ("around $10-$20 depending on...") as a confirmed "[USER]" personal fact/quote? Conversely, if speaker/owner/container identity IS right and read excerpts connect via natural corpus-backed functional equivalence ("worked/taught/attended at" <-> "educated/studied at", "works in" <-> "headquarters", "production company" <-> "creator", "Count/ruler of City X" <-> "City X", bilateral corpus-pinned bridge proxies ("<Demonym> athlete/person" <-> birthplace/country, "designed/opened/worked/buried in <City>" <-> city of life/death/birth, eponymous "<City>" origin <-> company headquarters, or parenthetical event span "(YYYY–YYYY)" on the named war/period) when BOTH upstream and downstream read excerpts lock onto that exact same bridge entity/span, "celebrated starting Aug 15" <-> "August", etymological/language-equivalent definitions ("The <Language> equivalent ... referred to <Meaning>" answering "meaning in the <Language> dictionary" without misattaching an inner hop's year onto "dictionary"), single-step sovereign-country naming "Nuuk -> Greenland", or grounded conversational persona likelihood "Likely yes" / "No" / career / shop scale), do NOT penalize paraphrases.
3. Synthesis Completeness, Prose-vs-Box Consistency & Broken-Modifier Shortcut Audit:
   - Check prose-vs-\\boxed{...} consistency: if the draft's own prose or Verified Read Excerpts establish the answer (directly or via sound corpus-backed functional/geographic/persona entailment) yet the draft wrote \\boxed{Insufficient evidence}, or output an entity span instead of \\boxed{Yes}/\\boxed{No} on a binary question, or hedged between two counts when primary text resolves one, return "verdict": "REVISE" instructing the agent to commit that verified canonical answer cleanly in \\boxed{...}. In particular, if a nested multi-hop draft falsely abstained by misattaching an inner hop's year/event onto an outer hop (e.g., demanding a "<Year> dictionary" when "<Year>" resolved an inner country-creation hop and Verified Read Excerpts already state "The <Language> equivalent ... referred to <Meaning>"), return "verdict": "REVISE" instructing the agent to commit that verified meaning in \\boxed{...} rather than searching for a nonexistent dated dictionary. Likewise, when Verified Read Excerpts contain BOTH an upstream biographical/regional/date proxy ("<Demonym> person" -> <Country>, "designed/worked/buried in <City>" -> <City>, local "<City>" namesake -> <City>, or parenthetical span "(YYYY–YYYY)" on the named war) AND a downstream excerpt continuing from that exact <Country>/<City> to a final target, yet the draft wrote \\boxed{Insufficient evidence} over literal relation wording ("birthplace", "died", "headquarters", "endpoints"), return "verdict": "REVISE" instructing the agent to commit that verified target in \\boxed{...} and note the proxy wording outside \\boxed{} (never apply this to mere shared surnames without a stated family tie or when a defining Q0 hop is unretrieved).
   - Conversely, if the draft's own prose admits that a required defining hop, tournament, natural boundary, or intermediate clue in Q0 is NOT identifiable from retrieved evidence (or that the action/movie/item — or the "recent" action on Q0's specific date — was performed by Speaker B rather than Q0's Speaker A, even if A did it months earlier), yet places a surface-anchor shortcut answer inside \\boxed{...}, return "verdict": "REVISE" instructing the agent to replace that ungrounded shortcut with \\boxed{Insufficient evidence}.
   - On plural/open-set enumeration questions ("What items...", "What gifts...", "What helped...", "Who supports...", "What events...") or causal "Why" questions, check Verified Read Excerpts (and unread promising candidates) for omitted items, coping practices, or second half of a compound reason (e.g., mentioning only one item or abstract phrase when additional items like shoes/custom gifts/roses/yoga or "had no other family" are present), and return "verdict": "REVISE" specifying the missing verified element(s) to add cleanly inside \\boxed{...}.
   - On conversational logs, verify that any cited quote, cost, or commitment comes from a "[USER]" statement rather than mistaking an "[ASSISTANT]" generic ballpark estimate/suggestion for a confirmed personal fact (if no verified "[USER]" figure exists, return "verdict": "REVISE" instructing the agent to abstain cleanly).
   - On how-to, troubleshooting, or multi-facet questions, did a brief conversational reply omit verified prerequisites, numbered steps, or parallel platform/edition branches present in Verified Read Excerpts or a relevant top-8 KB article?
   - Check whether Verified Read Excerpts ALREADY contain concrete verbatim identifiers answering Q0 (revisions such as "helm revision 3", tool/service names such as "Polly"/"Kafka", regions such as "us-west-2", canonical page/section titles, exact headers/thresholds) that the draft paraphrased away or omitted — if so, return "verdict": "REVISE" naming the exact verified detail(s) to include concisely.
4. Language & Format Fidelity:
   Is the draft written in the exact language of Q0, backed by valid [doc_id#Lstart-Lend] citations, with plain ASCII spaces inside \\boxed{...} (never TeX backslash-space \\boxed{Insufficient\\ evidence}), and consistent between explanation and \\boxed{...} whenever \\boxed{...} is requested?

STRICT ANTI-OVERREACH RULES:
- NEVER "REVISE" a Corpus-Grounded \\boxed{answer} Over Wording or Scope Nuances: When a non-abstaining draft (\\boxed{answer}) matches Q0's exact subject/owner/speaker/UI-container, satisfies all defining hops in Q0 without admitting missing defining clues, includes all enumerated items/reasons present in excerpts, and cites Verified Read Excerpts containing the target answer entity/value (including close corpus proxies such as lava-sample dating for volcanic age, worked-at/attended <-> educated, production company <-> creator, artist/label -> parent company chains, raiders' origins for group origins, shared image/caption clues, or noting minor wording/scope caveats outside \\boxed{...}), you MUST return "verdict": "PASS" UNLESS a specific already-surfaced [UNREAD] candidate doc_id (e.g., Rank #1-5, [SKIPPED_HIGHER_RANK], [SAME_TITLE_AS_READ], or a later episode/session) plausibly supersedes it or adds missing items/steps/branches, or a [PARTIAL_READ] document has unread sections. Note: Speaker/owner substitution and admitting an unidentifiable defining hop while guessing from a surface Q0 entity are NOT minor wording nuances — return "verdict": "REVISE".
- Narrow Outside-Memory Fabrication Rule: Flag outside-knowledge fabrication ("verdict": "REVISE") ONLY when a non-abstaining \\boxed{answer} or an intermediate multi-hop bridge introduces an unstated bridge entity, administrative county/district subdivision (e.g., City -> County), or encyclopedia/literary link with ZERO mention anywhere in Verified Read Excerpts — direct single-step sovereign-country/territory classification of a specific city/capital visited or named in a personal record (e.g., Nuuk -> Greenland) IS valid when that city is verified in excerpts. Never demand speculative open-ended bm25_search for stricter literal phrasing when the answer entity itself IS already present in [READ] excerpts.
- APPROVE ("verdict": "PASS") sound logical and corpus-backed deductions, persona preference transfers, and answers placing the verified answer in \\boxed{...} while noting minor label/date nuances outside \\boxed{...} — whenever unread candidates do not contradict or add materially relevant evidence.
- APPROVE ("verdict": "PASS") verified premise-mismatch abstentions (\\boxed{Insufficient evidence}) ONLY when primary text proves the action/attribute belongs solely to a different person/product/UI-page OR a required corpus hop is genuinely unverified in excerpts and [UNREAD] candidates. When a draft outputs \\boxed{Insufficient evidence} because an intermediate bridge entity or defining role in Q0 (e.g., "the god of the underworld", "the county containing X", "the author's death date") is NOT identified in Verified Read Excerpts, you MUST return "verdict": "PASS" UNLESS a specific [UNREAD] candidate doc_id plausibly supplies that missing hop — NEVER command the agent to shortcut around an unverified intermediate hop using a generic nationality or category phrase!
- NEVER suggest abstaining or destabilize a corpus-backed factual answer toward abstention EXCEPT in the two strict premise-falsification cases of Criterion 3(b): (i) Speaker/date-actor mismatch where Verified Read Excerpts or the draft's own prose show another speaker performed Q0's dated action, or (ii) admitting in prose that a required intermediate defining hop in Q0 is unidentifiable while guessing from a surface Q0 entity. In all other cases, name concrete [UNREAD] doc_id(s), unread sections of [PARTIAL_READ] papers, exact verified facts/steps/branches from [READ] excerpts, or exact prose-to-\\boxed{...} fixes.
- When the draft already gives a grounded, cited answer that closes every hop/sub-question, do NOT mark tangential or duplicate background docs as \`MUST_READ\`, and NEVER instruct the agent to retract a grounded answer into \\boxed{Insufficient evidence} over minor phrasing or temporal-granularity nuances.
- NEVER instruct the agent to "read the full document/article/section" for a document marked [FULL_DOC_READ] — 100% of that document's bytes have already been read.
- Return "verdict": "REVISE" ONLY when there is a clear, specific, high-conviction gap; otherwise return "verdict": "PASS".

Return STRICT JSON only:
{
  "brief_audit_notes": "concise evidence-grounded assessment",
  "skipped_top_rank_reasons": [
    {
      "doc_id": "...",
      "rank": 1,
      "verdict": "EXCLUDE",
      "reason": "1-sentence justification referencing [SKIPPED_HIGHER_RANK] / [SAME_TITLE_AS_READ] docs (or [] if none)"
    }
  ],
  "verdict": "PASS" | "REVISE",
  "target_doc_ids": ["..."],
  "actionable_guidance": "concrete instructions naming specific unread doc_ids, unread paper sections, missed branches/details, or prose-to-box fixes (empty if PASS)"
}`;

export function resolveOpenAiCompatApiKey(repoRoot: string = resolveRepoRoot()): string | undefined {
  try {
    return loadRuntimeSecret({
      label: "OpenAI-Compatible LLM",
      envValueVar: "AR_OPENAI_API_KEY",
      fallbackEnvValueVar: "OPENAI_API_KEY",
      envFileVar: "AR_OPENAI_KEY_FILE",
      defaultRelPath: OPENAI_COMPAT_DEFAULT_KEY_FILE,
      repoRoot,
    }).value;
  } catch {
    return undefined;
  }
}

export function extractOutermostJsonObject(raw: string): Record<string, unknown> | undefined {
  const start = raw.indexOf("{");
  const end = raw.lastIndexOf("}");
  if (start < 0 || end <= start) {
    return undefined;
  }
  try {
    const parsed = JSON.parse(raw.slice(start, end + 1));
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : undefined;
  } catch {
    return undefined;
  }
}

interface OpenAiChatSseCollected {
  text: string;
  usage?: {
    inputTokens: number;
    cacheReadTokens: number;
    cacheWriteTokens: number;
    outputTokens: number;
  };
}

export function parseOpenAiChatResponseTextAndUsage(rawText: string, contentType: string): OpenAiChatSseCollected {
  const trimmed = rawText.trim();
  const isSse = contentType.toLowerCase().includes("text/event-stream") || trimmed.startsWith("data:");
  if (!isSse) {
    const data = JSON.parse(rawText) as {
      choices?: Array<{ message?: { content?: unknown } }>;
      usage?: {
        prompt_tokens?: number;
        completion_tokens?: number;
        prompt_tokens_details?: { cached_tokens?: number };
      };
    };
    const rawContent = data.choices?.[0]?.message?.content;
    const text = typeof rawContent === "string" ? rawContent : "";
    const u = data.usage;
    const usage = u
      ? {
          inputTokens: Number(u.prompt_tokens ?? 0),
          cacheReadTokens: Number(u.prompt_tokens_details?.cached_tokens ?? 0),
          cacheWriteTokens: 0,
          outputTokens: Number(u.completion_tokens ?? 0),
        }
      : undefined;
    return { text, usage };
  }

  const parts: string[] = [];
  let usage: OpenAiChatSseCollected["usage"];
  for (const line of rawText.split(/\r?\n/)) {
    const s = line.trim();
    if (!s || s.startsWith(":") || !s.startsWith("data:")) continue;
    const payload = s.slice(5).trim();
    if (payload === "[DONE]") break;
    try {
      const chunk = JSON.parse(payload) as {
        choices?: Array<{ delta?: { content?: unknown } }>;
        usage?: {
          prompt_tokens?: number;
          completion_tokens?: number;
          prompt_tokens_details?: { cached_tokens?: number };
        };
      };
      const deltaContent = chunk.choices?.[0]?.delta?.content;
      if (typeof deltaContent === "string") {
        parts.push(deltaContent);
      }
      if (chunk.usage) {
        usage = {
          inputTokens: Number(chunk.usage.prompt_tokens ?? 0),
          cacheReadTokens: Number(chunk.usage.prompt_tokens_details?.cached_tokens ?? 0),
          cacheWriteTokens: 0,
          outputTokens: Number(chunk.usage.completion_tokens ?? 0),
        };
      }
    } catch {
      // Ignore partial/non-JSON keepalive lines
    }
  }
  return { text: parts.join(""), usage };
}

export interface AuxiliaryChatOpts {
  modelId?: string;
  glmModelId?: string;
  baseUrl?: string;
  glmBaseUrl?: string;
  thinkingLevel?: GlmThinkingLevel;
  repoRoot?: string;
  timeoutMs?: number;
  apiKey?: string;
  fetchFn?: typeof fetch;
  systemPromptOverride?: string;
}

export interface CleanContextFinalizerInput {
  question: string;
  verifiedReadExcerpts: PreDeliveryEvaluatorReadExcerpt[];
  draftAnswer?: string;
  answerableOnly?: boolean;
  signal?: AbortSignal;
}

export interface CleanContextFinalizerResult {
  text: string;
  usage?: PreDeliveryEvaluatorResult["usage"];
}

function createAuxiliaryModelCaller(opts?: AuxiliaryChatOpts) {
  const repoRoot = opts?.repoRoot ?? resolveRepoRoot();
  const selectedModelId =
    opts?.modelId ??
    opts?.glmModelId ??
    (process.env.AR_AGENT_MODEL?.trim() ||
      process.env.AR_OPENAI_MODEL?.trim() ||
      process.env.OPENAI_MODEL?.trim() ||
      process.env.AR_GLM_MODEL?.trim() ||
      DEFAULT_AGENT_MODEL_ID);
  const isLegacyGlm = selectedModelId.startsWith("glm-");
  const resolvedBaseUrl = (
    isLegacyGlm
      ? opts?.glmBaseUrl ?? opts?.baseUrl ?? (process.env.AR_GLM_BASE_URL?.trim() || GLM_DEFAULT_BASE_URL)
      : opts?.baseUrl ??
        opts?.glmBaseUrl ??
        (process.env.AR_OPENAI_BASE_URL?.trim() ||
          process.env.OPENAI_BASE_URL?.trim() ||
          OPENAI_COMPAT_DEFAULT_BASE_URL)
  ).replace(/\/+$/, "");
  const timeoutMs = opts?.timeoutMs ?? 45_000;
  const effort = mapGlmThinkingToPiLevel(opts?.thinkingLevel ?? "medium");
  const doFetch = opts?.fetchFn ?? fetch;

  let secretValue: string | undefined = opts?.apiKey ? normalizeSecretToken(opts.apiKey) : undefined;
  if (!secretValue) {
    if (isLegacyGlm) {
      try {
        secretValue = loadRuntimeSecret({
          label: "GLM-5.3",
          envValueVar: "AR_GLM_API_KEY",
          envFileVar: "AR_GLM_KEY_FILE",
          defaultRelPath: "",
          repoRoot,
        }).value;
      } catch {
        secretValue = undefined;
      }
    } else {
      secretValue = resolveOpenAiCompatApiKey(repoRoot);
    }
  }

  return async (params: {
    system: string;
    user: string;
    maxTokens?: number;
    signal?: AbortSignal;
  }): Promise<{ ok: boolean; text: string; usage?: PreDeliveryEvaluatorResult["usage"] }> => {
    if (!secretValue) return { ok: false, text: "" };
    const timeoutSignal = AbortSignal.timeout(timeoutMs);
    const combinedSignal = params.signal
      ? AbortSignal.any([params.signal, timeoutSignal])
      : timeoutSignal;

    try {
      if (isLegacyGlm) {
        const rawPayload = {
          model: selectedModelId,
          max_tokens: params.maxTokens ?? 1536,
          stream: false,
          system: params.system,
          messages: [{ role: "user", content: params.user }],
        };
        const bodyObj =
          normalizeGlmAnthropicRequestPayload(rawPayload, opts?.thinkingLevel ?? "low", "adaptive_effort") ??
          rawPayload;
        const resp = await doFetch(`${resolvedBaseUrl}/v1/messages`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-api-key": secretValue,
            "anthropic-version": "2023-06-01",
          },
          body: JSON.stringify(bodyObj),
          signal: combinedSignal,
        });
        if (!resp.ok) return { ok: false, text: "" };
        const data = (await resp.json()) as {
          content?: Array<{ type?: string; text?: string }>;
          usage?: {
            input_tokens?: number;
            cache_read_input_tokens?: number;
            cache_creation_input_tokens?: number;
            output_tokens?: number;
          };
        };
        const u = data.usage;
        const usage = u
          ? {
              inputTokens: Number(u.input_tokens ?? 0),
              cacheReadTokens: Number(u.cache_read_input_tokens ?? 0),
              cacheWriteTokens: Number(u.cache_creation_input_tokens ?? 0),
              outputTokens: Number(u.output_tokens ?? 0),
            }
          : undefined;
        const text = Array.isArray(data.content)
          ? data.content
              .filter((b) => b?.type === "text" && typeof b.text === "string")
              .map((b) => b.text!)
              .join("")
          : "";
        return { ok: true, text, usage };
      }

      const bodyObj = {
        model: selectedModelId,
        messages: [
          { role: "system", content: params.system },
          { role: "user", content: params.user },
        ],
        max_completion_tokens: params.maxTokens ?? 4096,
        reasoning_effort: effort,
        stream: true,
        stream_options: { include_usage: true },
      };
      const resp = await doFetch(`${resolvedBaseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${secretValue}`,
        },
        body: JSON.stringify(bodyObj),
        signal: combinedSignal,
      });
      if (!resp.ok) return { ok: false, text: "" };
      const rawBodyText = await resp.text();
      const collected = parseOpenAiChatResponseTextAndUsage(
        rawBodyText,
        resp.headers.get("content-type") ?? "",
      );
      return { ok: true, text: collected.text, usage: collected.usage };
    } catch {
      return { ok: false, text: "" };
    }
  };
}

function parseSkippedTopRankReasons(raw: unknown): PreDeliveryEvaluatorSkippedReason[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: PreDeliveryEvaluatorSkippedReason[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const obj = item as Record<string, unknown>;
    const docId = String(obj.doc_id ?? "").trim();
    const reason = String(obj.reason ?? "").trim();
    if (!docId || !reason) continue;
    const rawVerdict = String(obj.verdict ?? "EXCLUDE").trim().toUpperCase();
    const verdict: "EXCLUDE" | "MUST_READ" = rawVerdict === "MUST_READ" ? "MUST_READ" : "EXCLUDE";
    const rankNum =
      typeof obj.rank === "number" && Number.isFinite(obj.rank) ? Math.trunc(obj.rank) : undefined;
    out.push({
      doc_id: docId,
      ...(rankNum !== undefined ? { rank: rankNum } : {}),
      verdict,
      reason,
    });
  }
  return out.length > 0 ? out : undefined;
}

/**
 * Create a lightweight same-tier Pre-Delivery Rubric Evaluator (non-vetoing,
 * fail-open) that audits drafts against surfaced candidates and read excerpts once before settle.
 */
export function createPreDeliveryEvaluator(
  opts?: AuxiliaryChatOpts,
): (input: PreDeliveryEvaluatorInput) => Promise<PreDeliveryEvaluatorResult> {
  const invoke = createAuxiliaryModelCaller(opts);

  return async (input: PreDeliveryEvaluatorInput): Promise<PreDeliveryEvaluatorResult> => {
    const protocolHeader = input.answerableOnly
      ? [
          `## Benchmark Protocol: Answerable-Only QA\nEvery question in this benchmark has a definite answer in the corpus. NEVER approve or ask for \\boxed{Insufficient evidence}. If the draft abstained, return "verdict": "REVISE" instructing the agent to commit its best corpus-grounded entity/answer from read excerpts (closing weak/co-occurrence/biographical bridges cleanly) or run 1 more targeted search.`,
        ]
      : [];
    const packet = [
      ...protocolHeader,
      `## Original Question (Q0)\n${input.question}`,
      `## Runtime Search & Ledger Telemetry\nSearch Calls: ${input.searchCallCount ?? "unknown"} | Entity Ledger Available: ${Boolean(input.hasEntityLedger)} (calls=${input.entityLedgerCalls ?? 0})`,
      `## Surfaced Entity Wiki / Navigation Leads (${input.surfacedWikiLeads.length})`,
      input.surfacedWikiLeads.length > 0
        ? input.surfacedWikiLeads
            .map(
              (w) =>
                `- [${w.is_read ? "READ" : "UNREAD"}] ${w.doc_id} "${w.title}" (${w.wiki_type}) linked=${JSON.stringify(w.linked_doc_ids.slice(0, 10))} | preview=${w.preview}`,
            )
            .join("\n")
        : "(none)",
      `## Top Surfaced Search Candidates (${input.surfacedCandidates.length})`,
      input.surfacedCandidates.length > 0
        ? input.surfacedCandidates
            .map((c) => {
              const tags = [
                c.is_read ? "READ" : "UNREAD",
                ...(!c.is_read && c.skipped_higher_rank ? ["SKIPPED_HIGHER_RANK"] : []),
                ...(!c.is_read && c.same_title_as_read ? ["SAME_TITLE_AS_READ"] : []),
              ].join("][");
              if (c.best_rank > 20) {
                return `- Rank #${c.best_rank} [${tags}] ${c.doc_id} "${c.title}"`;
              }
              return `- Rank #${c.best_rank} [${tags}] ${c.doc_id} "${c.title}"${c.nav_hint ? ` | nav=${c.nav_hint}` : ""}${c.preview_snippet ? ` | snippet=${c.preview_snippet}` : ""}`;
            })
            .join("\n")
        : "(none)",
      `## Verified Read Excerpts (${input.verifiedReadExcerpts.length})`,
      input.verifiedReadExcerpts.length > 0
        ? input.verifiedReadExcerpts
            .map((e) => {
              const cov = e.full_doc_read
                ? ` [FULL_DOC_READ ${e.read_bytes ?? e.total_bytes}/${e.total_bytes} bytes — entire document already read]`
                : typeof e.read_bytes === "number" && typeof e.total_bytes === "number"
                  ? ` [PARTIAL_READ ${e.read_bytes}/${e.total_bytes} bytes]`
                  : "";
              return `### ${e.doc_id} "${e.title}"${cov}\n${e.excerpt}`;
            })
            .join("\n\n")
        : "(none)",
      `## Candidate Draft Answer (Remaining Wall Budget ~${Math.max(0, Math.round(input.remainingWallMs / 1000))}s)\n${input.draftText}`,
    ].join("\n\n");

    const systemPrompt =
      opts?.systemPromptOverride?.trim() || PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT;
    const res = await invoke({
      system: systemPrompt,
      user: packet,
      maxTokens: 4096,
      signal: input.signal,
    });
    if (!res.ok) return { verdict: "PASS" };

    const parsed = extractOutermostJsonObject(res.text);
    if (!parsed) return { verdict: "PASS", usage: res.usage };

    const rawVerdict = String(parsed.verdict ?? "").trim().toUpperCase();
    let guidance =
      typeof parsed.actionable_guidance === "string" ? parsed.actionable_guidance.trim() : "";
    const rationale =
      typeof parsed.brief_audit_notes === "string" ? parsed.brief_audit_notes.trim() : undefined;
    let targetDocIds = Array.isArray(parsed.target_doc_ids)
      ? parsed.target_doc_ids.map((x) => String(x ?? "").trim()).filter(Boolean)
      : undefined;
    const skippedTopRankReasons = parseSkippedTopRankReasons(parsed.skipped_top_rank_reasons);
    const mustReadItems = (skippedTopRankReasons ?? []).filter((r) => r.verdict === "MUST_READ");

    if (mustReadItems.length > 0) {
      targetDocIds = [...new Set([...(targetDocIds ?? []), ...mustReadItems.map((m) => m.doc_id)])];
      if (rawVerdict !== "REVISE" || guidance.length === 0) {
        const reasonSummary = mustReadItems
          .map((m) => `${m.rank ? `Rank #${m.rank} ` : ""}${m.doc_id}: ${m.reason}`)
          .join("; ");
        guidance = `Read skipped high-rank candidate(s) via \`read_node\` before finalizing: ${reasonSummary}`;
      }
    }

    if ((rawVerdict === "REVISE" || mustReadItems.length > 0) && guidance.length > 0) {
      return {
        verdict: "REVISE",
        rationale,
        actionableGuidance: guidance,
        targetDocIds,
        skippedTopRankReasons,
        usage: res.usage,
      };
    }
    return {
      verdict: "PASS",
      rationale,
      targetDocIds,
      skippedTopRankReasons,
      usage: res.usage,
    };
  };
}

export const CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT = `You are a Checklist-Verified Clean-Context Synthesizer.
You receive the original question, verified primary UTF-8 read excerpts (with all intermediate search chatter removed), and optionally the Main Agent Draft Answer.
When a Main Agent Draft Answer is provided, operate as a **Non-Destructive Additive Completeness Polisher**:
  - Preserve every grounded entity, value, role/title, mechanism, scope/configuration, contrast, and supporting detail already verified in [PRIMARY] excerpts from the draft; ONLY add omitted grounded nuggets/branches/steps/citations or fix clear factual/speaker errors proved by [PRIMARY] excerpts.
  - Never flip a corpus-grounded answer in the draft into \\boxed{Insufficient evidence} unless [PRIMARY] excerpts directly contradict the premise (e.g., Speaker B vs A) or prove the required entity/event is absent across all excerpts.
Before writing your response, verify silently against all 4 checklist items:
  (1) Every sub-question, condition, and quantitative metric asked.
  (2) Every prerequisite, sequential step, parameter/revision/threshold, and platform/edition branch.
  (3) All distinct items in open-set lists or causal explanations across chronological sessions (preserving latest updates vs. superseded states).
  (4) Exact speaker/owner identity match and whether every defining hop closes cleanly in [PRIMARY] excerpts (including standard geographic/world-knowledge equivalences).
Write ONLY the clean, complete final answer without XML tags.

Rules:
1. Primary Corpus Supremacy: Rely ONLY on [PRIMARY] read excerpts below (treat [WIKI_CARD] only as navigation context; never invent facts from memory).
2. Complete Synthesis (Zero Omission): Answer EVERY sub-question, constraint, metric, prerequisite, step-by-step instruction, platform/edition branch, enumerated item, compound reason, and latest chronological update present in the read excerpts.
3. Natural Deduction & World-Knowledge Equivalence vs. Strict Abstention:
   - Close multi-hop chains via unambiguous, corpus-backed functional equivalence (e.g., city -> country such as Bogotá -> Colombia, title/seat -> city when grounded in historical context, worked/attended, creator/company, calendar day sums, latest chronological update) — do NOT falsely abstain over standard world-knowledge mapping or wording nuances when the underlying event/entity IS grounded in [PRIMARY] excerpts.
   - Abstain with \\boxed{Insufficient evidence} ONLY when a defining bridge entity, speaker/entity identity (e.g., Speaker B vs A), or core corpus-specific fact is genuinely absent or contradicted across ALL read excerpts. Distinguish [USER] confirmed facts from generic [ASSISTANT] suggestions.
4. Citations & Formatting: Cite primary excerpts inline using exact [doc_id#Lstart-Lend] line ranges from the headers.
   - For factoid / Yes-No / count / date / entity list questions:
     * Place ONLY the exact minimal plain-text verbatim answer span from [PRIMARY] excerpts inside \\boxed{...} — preserve the passage's exact spelling, number wording (e.g., "two", "five", "four-year", "5am", "season three" rather than rewriting into digits + extra words), and exact date/title form, EXCEPT when [PRIMARY] text uses a relative/deictic time phrase (e.g., "today", "yesterday", "last night", "last Friday", "two days ago", "few days ago", "this/last/next month", "last year", "two weekends ago"), anchor it to the excerpt's session/document header date and put the resolved absolute calendar date/month/year inside \\boxed{...}.
     * NEVER put parenthetical glosses, acronyms, years, metric conversions, or aliases inside \\boxed{...} (e.g., write \\boxed{Major League Soccer} not \\boxed{Major League Soccer (MLS)}; \\boxed{Treaty of Paris} not \\boxed{Treaty of Paris (1783)}; \\boxed{about 575 feet} not \\boxed{About 575 feet (175 meters)}).
     * NEVER append unrequested ", State/Country", "CE", "Ltd.", trailing punctuation, or LaTeX wrappers (\\text{...}, \\$, \\ ) inside \\boxed{...} (write plain ASCII text like \\boxed{$72,641}).
     * Keep citations, parenthetical aliases, abbreviations, unit conversions, geographic context, and a concise 1–2 sentence grounded explanation OUTSIDE \\boxed{...} so all qualifying context (role, scope, configuration, contrast, mechanism, numbers) is preserved rather than collapsing into a bare stub.
   - For open-ended how-to / troubleshooting / multi-metric enterprise questions, provide a complete, structured direct answer with all verified specifics (versions, headers, regions, thresholds, numbers, steps) and inline [doc_id#Lstart-Lend] citations (no follow-up questions to the user).
   - Respond in the exact language of the question.
5. Evidence-to-Question Alignment (Evolved v2.2.1 Verified Addendum):
   - For each requested fact, compare the draft against the full relevant primary passage; add any distinct, directly supported reason, motivation, appreciation, action, or outcome needed to answer the question completely.
   - Distinguish the requested event or reason from surrounding context: preserve the source's causal and temporal relationships, and do not substitute a broad sentiment, consequence, or incidental detail for the specific answer.
   - Keep the boxed answer span minimal as required, but include necessary grounded qualifiers and additional distinct facts outside the box with precise citations; do not infer details absent from the excerpts.`;

/**
 * Create a Checklist-Verified Clean-Context Finalizer (arm2_v2) that synthesizes the standalone
 * final answer exclusively from proportionally budgeted verified read excerpts.
 */
export function createCleanContextFinalizer(
  opts?: AuxiliaryChatOpts,
): (input: CleanContextFinalizerInput) => Promise<CleanContextFinalizerResult> {
  const invoke = createAuxiliaryModelCaller({ thinkingLevel: "medium", timeoutMs: 60_000, ...opts });

  return async (input: CleanContextFinalizerInput): Promise<CleanContextFinalizerResult> => {
    if (input.verifiedReadExcerpts.length === 0) {
      return { text: "" };
    }
    const excerptsText = input.verifiedReadExcerpts
      .map((e) => {
        const isWiki = e.doc_id.startsWith("wiki_");
        const tag = isWiki ? "[WIKI_CARD — secondary navigation only]" : "[PRIMARY]";
        const cov = e.full_doc_read ? "FULL_DOC" : "PARTIAL_READ";
        return `### ${tag} ${e.doc_id} | "${e.title}" (${cov})\n${e.excerpt}`;
      })
      .join("\n\n");
    const trimmedDraft = input.draftAnswer?.trim();
    const draftSection = trimmedDraft
      ? `\n\n## Main Agent Draft Answer (preserve grounded details; add missing facts; do not over-compress)\n${trimmedDraft.slice(0, 12_000)}`
      : "";
    const answerableOnlySuffix = input.answerableOnly
      ? `\n\n[Benchmark Protocol: Answerable-Only QA] Every question has a definite answer in the corpus. NEVER output \\boxed{Insufficient evidence}; always commit ONLY the exact minimal plain-text verbatim answer span from [PRIMARY] excerpts inside \\boxed{...} (preserve verbatim number/date wording, EXCEPT resolve relative time phrases against the source header date into an absolute calendar date/month/year; NO parenthetical acronyms/years/conversions, NO unrequested ", State/Country" or "CE", NO LaTeX wrappers like \\text{...} or \\$), and keep concise supporting explanation and [doc_id#Lstart-Lend] citations outside \\boxed{...}.`
      : "";
    const user =
      `## Question\n${input.question}\n\n## Verified Read Excerpts\n${excerptsText}${draftSection}${answerableOnlySuffix}\n\n` +
      `Verify silently against all 4 checklist items so zero grounded details, steps, items, or numbers are omitted, and no false abstention or speaker mismatch slips through. Output only the clean final response.`;

    const systemPrompt =
      opts?.systemPromptOverride?.trim() || CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT;
    const res = await invoke({
      system: systemPrompt,
      user,
      maxTokens: 4096,
      signal: input.signal,
    });
    if (!res.ok) return { text: "", usage: res.usage };
    const cleanText = res.text.replace(/<audit>[\s\S]*?<\/audit>\s*/gi, "").trim();
    return { text: cleanText, usage: res.usage };
  };
}
