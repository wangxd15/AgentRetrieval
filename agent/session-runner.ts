/**
 * Pi Retrieval Agent Session Assembler & V0..V5 Ablation Switchboard (`session-runner.ts`)
 *
 * Assembles `@earendil-works/pi-coding-agent@1.3.0` sessions across the full ablation ladder:
 * - `V0_BARE_TOOLS`: Bare Pi Agent + `bm25_search` + `read_node` (0 Skills, 0 Controller)
 * - `V1_MVP_SKILL` (Default MVP): Pi Agent + 1 compact `retrieval-decomposition` Skill + `bm25_search` + `read_node`
 * - `V2_PLUS_CONTROLLER`: V1 + `submit_reflection` + `RevocableBeliefLedger` + Tool-Pair-Safe Compaction
 * - `V3_PLUS_VERIFIER`: V2 + Tamper-Proof `ReadReceipt` Verification + `agent_before_settle` Citation Gate
 * - `V4_SELECTIVE_ENHANCEMENTS`: V3 + `entity-wiki-card` + `dispatch_breakthrough_subagent` + Entity Expansion
 *
 * Also writes `castorini/piika@0.3.0`-compatible `benchmark_manifest_snapshot.json` when `benchmarkSnapshotDir` is provided.
 */

import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  createAgentSession,
  DefaultResourceLoader,
  getAgentDir,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type AgentSession,
  type ExtensionAPI,
  type Skill,
} from "@earendil-works/pi-coding-agent";
import type {
  Api,
  ClassifierApi,
  ClassifierModel,
  Model,
} from "./node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import {
  createConfiguredModelRuntime,
  createProviderAdapterExtension,
  mapGlmThinkingToPiLevel,
  type GlmAdapterOptions,
  type GlmThinkingLevel,
  type GlmThinkingWireMode,
} from "./src/llm/provider-setup.ts";
import {
  CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT,
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
  PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT,
} from "./src/harness/auxiliary-verifiers.ts";
import {
  buildEffectiveHarnessConfig,
  resolveRuntimeEnv,
  type EffectiveHarnessConfig,
  type HarnessPresetName,
} from "./src/harness/effective-config.ts";
import {
  buildPromptFingerprintBundle,
  type PromptFingerprintBundle,
  type PromptSourceKind,
} from "./src/harness/prompt-fingerprint.ts";
import { isAnthropicCompatProvider } from "./src/shared/openai-wire.ts";
import {
  createDefaultJevSemanticVerifier,
  createRetrievalHarnessExtension,
  type DefaultJevSemanticVerifierOptions,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
} from "./.pi/extensions/retrieval-harness.ts";
import {
  BASELINE_MVP_CONFIG,
  LEGACY_FLAGSHIP_CONFIG,
  PRODUCTION_AUTONOMOUS_CONFIG,
} from "./src/harness/runtime-config.ts";
import { writePiikaBenchmarkManifestSnapshot } from "./src/benchmarks/manifest-snapshot.ts";
import {
  resolveHarnessFeatureFlags,
  STAGE_PRESET_FLAGS,
  type GlobalBudgetLedger,
  type HarnessFeatureFlags,
  type HarnessStagePreset,
  type LexicalProfileId,
} from "./src/contracts/core-schemas.ts";
import type { LocalSpatialZvecBackend } from "./src/search/local-spatial-backend.ts";
import type { SpatialStore } from "./src/storage/byte-tree-store.ts";
import type { M3BridgeClient } from "./src/search/search-daemon-client.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));

export interface HarnessCandidateOverrides {
  candidate_id?: string;
  source_file?: string;
  system_prompt?: string;
  pre_delivery_evaluator?: string;
  clean_context_finalizer?: string;
}

/**
 * Load read-only candidate prompt overrides from `AR_HARNESS_CANDIDATE_FILE`
 * (used by automated dual-loop evolution runs without mutating repository files).
 */
export function loadHarnessCandidateOverrides(
  filePath: string | undefined = resolveRuntimeEnv().harnessCandidateFile,
): HarnessCandidateOverrides {
  const trimmed = filePath?.trim();
  if (!trimmed || !existsSync(trimmed)) {
    return {};
  }
  try {
    const raw = JSON.parse(readFileSync(trimmed, "utf-8")) as {
      candidate_id?: unknown;
      components?: Record<string, unknown>;
    };
    const comps = raw?.components ?? {};
    return {
      source_file: trimmed,
      ...(typeof raw?.candidate_id === "string" && raw.candidate_id.trim()
        ? { candidate_id: raw.candidate_id.trim() }
        : {}),
      ...(typeof comps.system_prompt === "string" && comps.system_prompt.trim()
        ? { system_prompt: comps.system_prompt.trim() }
        : {}),
      ...(typeof comps.pre_delivery_evaluator === "string" && comps.pre_delivery_evaluator.trim()
        ? { pre_delivery_evaluator: comps.pre_delivery_evaluator.trim() }
        : {}),
      ...(typeof comps.clean_context_finalizer === "string" && comps.clean_context_finalizer.trim()
        ? { clean_context_finalizer: comps.clean_context_finalizer.trim() }
        : {}),
    };
  } catch {
    return {};
  }
}

export interface CreateRetrievalSessionOptions {
  stage?: HarnessStagePreset;
  flagOverrides?: Partial<Omit<HarnessFeatureFlags, "stage_preset">>;
  useCalibratedV4?: boolean;
  useFlagshipW5?: boolean;
  useAutonomousW14?: boolean;
  enableSlotGraphFsm?: boolean;
  enableLlmVerifier?: boolean;
  enablePreDeliveryEvaluator?: boolean;
  preDeliveryEvaluatorFn?: RetrievalHarnessExtensionOptions["preDeliveryEvaluatorFn"];
  enableCleanContextFinalizer?: boolean;
  cleanContextFinalizerFn?: RetrievalHarnessExtensionOptions["cleanContextFinalizerFn"];
  enableProvenanceGuard?: boolean;
  enableLegacyWrapUpBlock?: boolean;
  disableLocalWindow?: boolean;
  answerableOnly?: boolean;
  inlineSearchPreviewHits?: number;
  readBatchSize?: number;
  jevRuntime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  llmClassifyFn?: DefaultJevSemanticVerifierOptions["llmClassifyFn"];
  store?: SpatialStore;
  backend?: LocalSpatialZvecBackend;
  m3Client?: M3BridgeClient;
  snapshotDir?: string;
  budgetOverrides?: Partial<GlobalBudgetLedger>;
  budgetExtensionPolicy?: RetrievalHarnessExtensionOptions["budgetExtensionPolicy"];
  benchmarkSnapshotDir?: string;
  benchmarkId?: string;
  quiet?: boolean;
  useLiveGlm53?: boolean;
  agentModelId?: string;
  glmModelId?: string;
  verifierModelId?: string;
  verifierThinkingLevel?: GlmThinkingLevel;
  enableJevClassifier?: boolean;
  thinkingLevel?: GlmThinkingLevel;
  glmThinkingWireMode?: GlmThinkingWireMode;
  modelRuntime?: ModelRuntime;
  model?: Model<Api>;
  cwdOverride?: string;
  blindSandboxMode?: boolean;
  implicitDocIdScope?: Set<string> | string[];
  backendOptions?: RetrievalHarnessExtensionOptions["backendOptions"];
  verifierCheckFn?: RetrievalHarnessExtensionOptions["verifierCheckFn"];
  compactEveryNTurns?: number;
  onBeforeProviderRequest?: (payload: unknown) => unknown;
  onGlmPayloadInspected?: GlmAdapterOptions["onPayloadInspected"];
  extraExtensionFactories?: Array<(pi: ExtensionAPI) => void>;
}

export interface AssembledRetrievalSession {
  session: AgentSession;
  runtime: RetrievalHarnessRuntimeHandle;
  flags: HarnessFeatureFlags;
  effectiveConfig: EffectiveHarnessConfig;
  promptFingerprints: PromptFingerprintBundle;
  loadedSkills: Skill[];
  activeTools: string[];
  manifestSnapshotPath?: string;
  sandboxDir?: string;
  modelRuntime?: ModelRuntime;
  model?: Model<Api>;
  jevModel?: ClassifierModel<ClassifierApi>;
}

function stageBlindSandboxFiles(
  sourceRoot: string,
  sandboxRoot: string,
  allowedSkillNames: Set<string>,
  enableSkillAndAgents: boolean,
): void {
  mkdirSync(sandboxRoot, { recursive: true });
  mkdirSync(join(sandboxRoot, ".pi-agent"), { recursive: true });
  if (!enableSkillAndAgents) {
    return;
  }
  const srcAgents = join(sourceRoot, "AGENTS.md");
  if (existsSync(srcAgents)) {
    cpSync(srcAgents, join(sandboxRoot, "AGENTS.md"));
  }
  for (const skillName of allowedSkillNames) {
    const srcSkillDir = join(sourceRoot, ".pi", "skills", skillName);
    if (existsSync(srcSkillDir)) {
      cpSync(srcSkillDir, join(sandboxRoot, ".pi", "skills", skillName), { recursive: true });
    }
  }
}

export async function createRetrievalAgentSession(
  options: CreateRetrievalSessionOptions = {},
): Promise<AssembledRetrievalSession> {
  const presetCount =
    Number(Boolean(options.useCalibratedV4)) +
    Number(Boolean(options.useFlagshipW5)) +
    Number(Boolean(options.useAutonomousW14));
  if (presetCount > 1) {
    throw new Error(
      "[ConfigConflict] Cannot combine useCalibratedV4, useFlagshipW5, and useAutonomousW14.",
    );
  }

  const cwd = resolve(__dirname);
  const autonomous = options.useAutonomousW14 ? PRODUCTION_AUTONOMOUS_CONFIG : undefined;
  const flagship = options.useFlagshipW5 ? LEGACY_FLAGSHIP_CONFIG : undefined;
  const calibrated = options.useCalibratedV4 ? BASELINE_MVP_CONFIG : undefined;
  const stage =
    options.stage ?? autonomous?.stage ?? flagship?.stage ?? calibrated?.stage ?? "V1_MVP_SKILL";
  const mergedFlagOverrides = autonomous
    ? { ...autonomous.flagOverrides, ...options.flagOverrides }
    : flagship
      ? { ...flagship.flagOverrides, ...options.flagOverrides }
      : calibrated
        ? { ...calibrated.flagOverrides, ...options.flagOverrides }
        : options.flagOverrides;
  const flags = resolveHarnessFeatureFlags(stage, mergedFlagOverrides);
  const strictVerifierStages = new Set<HarnessStagePreset>([
    "V3_PLUS_VERIFIER",
    "V4_SELECTIVE_ENHANCEMENTS",
    "V5_RSI_EVOLUTION",
  ]);
  if (
    options.useCalibratedV4 &&
    strictVerifierStages.has(flags.stage_preset) &&
    !flags.enable_lightweight_verifier
  ) {
    throw new Error(
      `[CalibratedConfigMismatch] stage_preset='${flags.stage_preset}' requires enable_lightweight_verifier=true in Gate (b), but BASELINE_MVP_CONFIG disables the verifier. Omit 'stage' (defaults to '${BASELINE_MVP_CONFIG.stage}') or explicitly set flagOverrides.enable_lightweight_verifier=true.`,
    );
  }
  const activePreset = autonomous ?? flagship ?? calibrated;
  const effectiveBudgetOverrides = activePreset
    ? { max_subagent_spawns: activePreset.maxSubagentSpawns, ...options.budgetOverrides }
    : options.budgetOverrides;
  const hybridBackendDefaults =
    options.useFlagshipW5 || options.useAutonomousW14
      ? {
          enableJevRerank: true,
          enableSag2: true,
          sag2MaxHops: 1,
          jevTopK: 30,
          maxTotalHits: 25,
          applyScoreThreshold: false,
        }
      : undefined;
  const effectiveDisableLocalWindow =
    options.disableLocalWindow ?? (autonomous ? autonomous.disableLocalWindow : false);
  const effectiveInlineSearchPreviewHits =
    options.inlineSearchPreviewHits ?? (autonomous?.inlineSearchPreviewHits ?? 0);
  const effectiveReadBatchSize =
    options.readBatchSize ?? autonomous?.readBatchSize;
  const effectiveBackendOptions = activePreset
    ? {
        m3ChannelMode: activePreset.m3ChannelMode,
        ...hybridBackendDefaults,
        ...(autonomous?.cleanSag2Expansion !== undefined
          ? { cleanSag2Expansion: autonomous.cleanSag2Expansion }
          : {}),
        ...options.backendOptions,
        ...(effectiveDisableLocalWindow ? { disableLocalWindow: true } : {}),
      }
    : options.backendOptions
      ? {
          ...options.backendOptions,
          ...(options.disableLocalWindow !== undefined
            ? { disableLocalWindow: options.disableLocalWindow }
            : {}),
        }
      : effectiveDisableLocalWindow
        ? { disableLocalWindow: true }
        : undefined;
  const effectiveCompactEveryNTurns =
    options.compactEveryNTurns ?? (autonomous ?? flagship)?.compactEveryNTurns;
  const effectiveSlotGraphFsm =
    options.enableSlotGraphFsm ??
    (autonomous
      ? autonomous.useSlotGraphFsm
      : Boolean(flagship?.useSlotGraphFsm || flags.stage_preset === "V5_RSI_EVOLUTION"));

  let capturedRuntime: RetrievalHarnessRuntimeHandle | undefined;

  // Enforce SkillsBench single-skill discipline in V1..V3; zero skills in V0/W14; multi-skill cues in V4+/W5
  const allowedSkillNames = new Set<string>(
    !flags.enable_retrieval_skill
      ? []
      : autonomous
        ? autonomous.allowedSkills
        : flagship
          ? flagship.allowedSkills
          : flags.enable_entity_wiki_card
            ? ["query-decomposition", "entity-wiki-card", "conflict-and-synthesis"]
            : ["retrieval-decomposition"],
  );

  const allocatedTempSandbox = !options.cwdOverride && Boolean(options.blindSandboxMode);
  const effectiveSessionCwd = options.cwdOverride
    ? resolve(options.cwdOverride)
    : options.blindSandboxMode
      ? mkdtempSync(join(tmpdir(), "ws_task_"))
      : cwd;

  try {
    const candidateOverrides = loadHarnessCandidateOverrides();
    if (options.blindSandboxMode) {
      stageBlindSandboxFiles(cwd, effectiveSessionCwd, allowedSkillNames, flags.enable_retrieval_skill);
      if (flags.enable_retrieval_skill && candidateOverrides.system_prompt) {
        writeFileSync(join(effectiveSessionCwd, "AGENTS.md"), candidateOverrides.system_prompt, "utf-8");
      }
    }
    const resourceLoaderCwd = options.blindSandboxMode ? effectiveSessionCwd : cwd;
    const resourceLoaderAgentDir = options.blindSandboxMode
      ? join(effectiveSessionCwd, ".pi-agent")
      : getAgentDir();

  const adapterFactories =
    options.useLiveGlm53 || options.onBeforeProviderRequest || options.onGlmPayloadInspected
      ? [
          createProviderAdapterExtension({
            thinkingLevel: options.thinkingLevel ?? "medium",
            wireMode: options.glmThinkingWireMode ?? "adaptive_effort",
            onBeforeProviderRequest: options.onBeforeProviderRequest,
            onPayloadInspected: options.onGlmPayloadInspected,
          }),
        ]
      : [];

  const wantsLiveJevRuntime =
    !options.jevModel &&
    !options.llmClassifyFn &&
    Boolean(
      options.enableJevClassifier ||
        (options.enableLlmVerifier && !options.jevRuntime) ||
        (flagship?.enableJevSemanticVerifier && options.useLiveGlm53 && options.enableJevClassifier !== false),
    );
  const needsLiveRuntime =
    (!options.modelRuntime && Boolean(options.useLiveGlm53 || options.enableJevClassifier)) ||
    wantsLiveJevRuntime;
  const configuredRuntime = needsLiveRuntime
    ? await createConfiguredModelRuntime({
        enableGlm53: Boolean(!options.modelRuntime && options.useLiveGlm53),
        enableJev1140: wantsLiveJevRuntime || Boolean(options.enableJevClassifier),
        allowMissingKeys: Boolean(
          flagship?.enableJevSemanticVerifier && options.useLiveGlm53 && !options.enableJevClassifier && !options.enableLlmVerifier,
        ),
        glmModelId: options.agentModelId ?? options.glmModelId,
      })
    : undefined;

  const effectiveJevRuntime = options.jevRuntime ?? configuredRuntime?.runtime ?? options.modelRuntime;
  const effectiveJevModel = options.jevModel ?? configuredRuntime?.jevModel;
  const shouldEnableLlmVerifier = Boolean(
    !options.useAutonomousW14 &&
      (options.enableLlmVerifier ??
        options.llmClassifyFn ??
        (flagship?.enableJevSemanticVerifier && effectiveJevModel && effectiveJevRuntime)),
  );
  const shouldWireDefaultVerifier =
    !options.verifierCheckFn &&
    !options.useAutonomousW14 &&
    (Boolean(flagship?.enableJevSemanticVerifier) ||
      Boolean(options.enableLlmVerifier) ||
      Boolean(options.llmClassifyFn));
  const resolvedVerifierCheckFn =
    options.verifierCheckFn ??
    (shouldWireDefaultVerifier
      ? createDefaultJevSemanticVerifier({
          enableLlmVerifier: shouldEnableLlmVerifier,
          jevRuntime: effectiveJevRuntime,
          jevModel: effectiveJevModel,
          llmClassifyFn: options.llmClassifyFn,
        })
      : undefined);

  const runtimeEnv = resolveRuntimeEnv(process.env, cwd);
  const effectiveVerifierModelId =
    options.verifierModelId ??
    process.env.AR_VERIFIER_MODEL?.trim() ??
    (options.agentModelId ?? options.glmModelId ?? runtimeEnv.verifierModel);
  const effectiveVerifierThinkingLevel = (options.verifierThinkingLevel ??
    (runtimeEnv.verifierThinkingLevel as GlmThinkingLevel)) || "medium";

  const shouldEnablePreDeliveryEvaluator =
    Boolean(options.preDeliveryEvaluatorFn) ||
    Boolean(
      (options.enablePreDeliveryEvaluator ?? autonomous?.enablePreDeliveryEvaluator) &&
        options.useLiveGlm53,
    );
  const resolvedPreDeliveryEvaluatorFn =
    options.preDeliveryEvaluatorFn ??
    (shouldEnablePreDeliveryEvaluator
      ? createPreDeliveryEvaluator({
          glmModelId: effectiveVerifierModelId,
          thinkingLevel: effectiveVerifierThinkingLevel,
          systemPromptOverride: candidateOverrides.pre_delivery_evaluator,
        })
      : undefined);

  const shouldEnableCleanContextFinalizer =
    Boolean(options.cleanContextFinalizerFn) ||
    Boolean(
      runtimeEnv.enableCleanFinalizerEnv &&
        (options.enableCleanContextFinalizer ?? autonomous?.enableCleanContextFinalizer) &&
        options.useLiveGlm53,
    );
  const resolvedCleanContextFinalizerFn =
    options.cleanContextFinalizerFn ??
    (shouldEnableCleanContextFinalizer
      ? createCleanContextFinalizer({
          glmModelId: effectiveVerifierModelId,
          thinkingLevel: effectiveVerifierThinkingLevel,
          systemPromptOverride: candidateOverrides.clean_context_finalizer,
        })
      : undefined);

  const defaultAgentsPath = join(cwd, "AGENTS.md");
  const defaultAgentsText = existsSync(defaultAgentsPath)
    ? readFileSync(defaultAgentsPath, "utf-8")
    : undefined;
  const sysPromptInfo: { text?: string; source: PromptSourceKind } = !flags.enable_retrieval_skill
    ? { text: undefined, source: "missing" }
    : candidateOverrides.system_prompt
      ? { text: candidateOverrides.system_prompt, source: "candidate_override" }
      : defaultAgentsText !== undefined
        ? { text: defaultAgentsText, source: "repo_default" }
        : { text: undefined, source: "missing" };
  const pdePromptInfo: { text?: string; source: PromptSourceKind } = !shouldEnablePreDeliveryEvaluator
    ? { text: undefined, source: "missing" }
    : options.preDeliveryEvaluatorFn
      ? { text: undefined, source: "inline_override" }
      : candidateOverrides.pre_delivery_evaluator
        ? { text: candidateOverrides.pre_delivery_evaluator, source: "candidate_override" }
        : { text: PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT, source: "repo_default" };
  const cnfPromptInfo: { text?: string; source: PromptSourceKind } = !shouldEnableCleanContextFinalizer
    ? { text: undefined, source: "missing" }
    : options.cleanContextFinalizerFn
      ? { text: undefined, source: "inline_override" }
      : candidateOverrides.clean_context_finalizer
        ? { text: candidateOverrides.clean_context_finalizer, source: "candidate_override" }
        : { text: CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT, source: "repo_default" };

  const promptFingerprints = buildPromptFingerprintBundle({
    systemPrompt: sysPromptInfo,
    preDeliveryEvaluator: pdePromptInfo,
    cleanContextFinalizer: cnfPromptInfo,
    ...(candidateOverrides.candidate_id ? { candidateId: candidateOverrides.candidate_id } : {}),
  });
  const presetName: HarnessPresetName = autonomous
    ? "PRODUCTION_AUTONOMOUS"
    : flagship
      ? "LEGACY_FLAGSHIP"
      : calibrated
        ? "BASELINE_MVP"
        : "CUSTOM";
  const effectiveConfig = buildEffectiveHarnessConfig({
    preset: presetName,
    stagePreset: flags.stage_preset,
    lexicalProfile: flags.lexical_profile,
    agentModel: options.agentModelId ?? options.glmModelId ?? options.model?.id,
    thinkingLevel: options.thinkingLevel,
    verifierModel: effectiveVerifierModelId,
    verifierThinkingLevel: effectiveVerifierThinkingLevel,
    searchEngine: runtimeEnv.searchEngine,
    disableLocalWindow: effectiveDisableLocalWindow,
    inlineSearchPreviewHits: effectiveInlineSearchPreviewHits,
    ...(effectiveReadBatchSize !== undefined ? { readBatchSize: effectiveReadBatchSize } : {}),
    ...(effectiveCompactEveryNTurns !== undefined
      ? { compactEveryNTurns: effectiveCompactEveryNTurns }
      : {}),
    enableSlotGraphFsm: effectiveSlotGraphFsm,
    ...(typeof effectiveBackendOptions?.enableJevRerank === "boolean"
      ? { enableJevRerank: effectiveBackendOptions.enableJevRerank }
      : {}),
    ...(typeof effectiveBackendOptions?.enableSag2 === "boolean"
      ? { enableSag2: effectiveBackendOptions.enableSag2 }
      : {}),
    ...(typeof effectiveBackendOptions?.sag2MaxHops === "number"
      ? { sag2MaxHops: effectiveBackendOptions.sag2MaxHops }
      : {}),
    enablePreDeliveryEvaluator: shouldEnablePreDeliveryEvaluator,
    enableCleanContextFinalizer: shouldEnableCleanContextFinalizer,
    enableProvenanceGuard: options.enableProvenanceGuard ?? Boolean(flagship && !autonomous),
    enableLegacyWrapUpBlock: options.enableLegacyWrapUpBlock ?? Boolean(flagship && !autonomous),
    answerableOnly: Boolean(options.answerableOnly),
    ...(candidateOverrides.candidate_id ? { candidateId: candidateOverrides.candidate_id } : {}),
    ...(candidateOverrides.source_file ? { candidateFilePath: candidateOverrides.source_file } : {}),
    prompts: promptFingerprints,
  });

  const resourceLoader = new DefaultResourceLoader({
    cwd: resourceLoaderCwd,
    agentDir: resourceLoaderAgentDir,
    noExtensions: true,
    extensionFactories: [
      createRetrievalHarnessExtension({
        flags,
        store: options.store,
        backend: options.backend,
        m3Client: options.m3Client,
        snapshotDir: options.snapshotDir,
        budgetOverrides: effectiveBudgetOverrides,
        ...(options.budgetExtensionPolicy ? { budgetExtensionPolicy: options.budgetExtensionPolicy } : {}),
        ...(options.model?.api === "anthropic-messages" ||
        configuredRuntime?.agentModel?.api === "anthropic-messages" ||
        isAnthropicCompatProvider(runtimeEnv.llmProvider)
          ? { preservePrefixCache: true }
          : {}),
        compactEveryNTurns: effectiveCompactEveryNTurns,
        blindSandboxRoot: options.blindSandboxMode ? effectiveSessionCwd : undefined,
        implicitDocIdScope: options.implicitDocIdScope,
        enableSlotGraphFsm: effectiveSlotGraphFsm,
        enableLlmVerifier: shouldEnableLlmVerifier,
        enablePreDeliveryEvaluator: shouldEnablePreDeliveryEvaluator,
        preDeliveryEvaluatorFn: resolvedPreDeliveryEvaluatorFn,
        enableCleanContextFinalizer: shouldEnableCleanContextFinalizer,
        cleanContextFinalizerFn: resolvedCleanContextFinalizerFn,
        enableProvenanceGuard:
          options.enableProvenanceGuard ?? Boolean(flagship && !autonomous),
        enableLegacyWrapUpBlock:
          options.enableLegacyWrapUpBlock ?? Boolean(flagship && !autonomous),
        disableLocalWindow: effectiveDisableLocalWindow,
        ...(options.answerableOnly ? { answerableOnly: true } : {}),
        inlineSearchPreviewHits: effectiveInlineSearchPreviewHits,
        ...(effectiveReadBatchSize !== undefined ? { readBatchSize: effectiveReadBatchSize } : {}),
        jevRuntime: effectiveJevRuntime,
        jevModel: effectiveJevModel,
        llmClassifyFn: options.llmClassifyFn,
        backendOptions: effectiveBackendOptions,
        verifierCheckFn: resolvedVerifierCheckFn,
        onRuntimeCreated: (handle) => {
          capturedRuntime = handle;
        },
      }),
      ...adapterFactories,
      ...(options.extraExtensionFactories ?? []),
    ],
    noSkills: !flags.enable_retrieval_skill,
    noContextFiles: !flags.enable_retrieval_skill,
    skillsOverride: (base) => ({
      skills: base.skills.filter(
        (s) => s.filePath.startsWith(resourceLoaderCwd) && allowedSkillNames.has(s.name),
      ),
      diagnostics: base.diagnostics,
    }),
  });
  await resourceLoader.reload();

  const { skills } = resourceLoader.getSkills();
  const { errors } = resourceLoader.getExtensions();
  if (errors.length > 0) {
    throw new Error(`Extension load errors: ${JSON.stringify(errors)}`);
  }

  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: true },
    retry: { enabled: true, maxRetries: 2 },
  });

  const enableComputeHelper =
    effectiveSlotGraphFsm ||
    flags.stage_preset === "V4_SELECTIVE_ENHANCEMENTS" ||
    flags.stage_preset === "V5_RSI_EVOLUTION";
  const desiredTools: string[] = [
    "read",
    "bm25_search",
    "read_node",
    "query_entity_ledger",
    ...(flags.enable_revocable_controller ? ["submit_reflection"] : []),
    ...(effectiveSlotGraphFsm ? ["update_slot_graph"] : []),
    ...(enableComputeHelper ? ["compute_helper"] : []),
    ...(flags.enable_breakthrough_subagent ? ["dispatch_breakthrough_subagent"] : []),
  ];

  const requestedPiThinking =
    options.useLiveGlm53 || options.model
      ? mapGlmThinkingToPiLevel(options.thinkingLevel ?? "medium")
      : undefined;

  const { session } = await createAgentSession({
    cwd: effectiveSessionCwd,
    modelRuntime: options.modelRuntime ?? configuredRuntime?.runtime,
    model: options.model ?? configuredRuntime?.glmModel,
    thinkingLevel: requestedPiThinking,
    resourceLoader,
    settingsManager,
    sessionManager: SessionManager.inMemory(effectiveSessionCwd),
    tools: desiredTools,
  });

  if (!capturedRuntime) {
    session.dispose();
    throw new Error("RetrievalHarnessRuntimeHandle failed to initialize.");
  }

  let manifestSnapshotPath: string | undefined;
  if (options.benchmarkSnapshotDir) {
    const written = writePiikaBenchmarkManifestSnapshot({
      runDir: options.benchmarkSnapshotDir,
      benchmarkId: options.benchmarkId ?? "entqabench",
      corpusVersion: capturedRuntime.store.corpusVersion,
      harnessFlags: flags,
    });
    manifestSnapshotPath = written.snapshotPath;
  }

  const activeTools = session.getActiveToolNames();
  if (!options.quiet) {
    console.log(
      `[${flags.stage_preset}] corpus=${capturedRuntime.store.corpusVersion} | profile=${flags.lexical_profile} | skills=[${skills.map((s) => s.name).join(", ")}] | tools=[${activeTools.join(", ")}]`,
    );
  }

    return {
      session,
      runtime: capturedRuntime,
      flags,
      effectiveConfig,
      promptFingerprints,
      loadedSkills: skills,
      activeTools,
      manifestSnapshotPath,
      sandboxDir: options.blindSandboxMode ? effectiveSessionCwd : undefined,
      modelRuntime: options.modelRuntime ?? configuredRuntime?.runtime,
      model: options.model ?? configuredRuntime?.glmModel,
      jevModel: effectiveJevModel,
    };
  } catch (err) {
    if (allocatedTempSandbox) {
      rmSync(effectiveSessionCwd, { recursive: true, force: true });
    }
    throw err;
  }
}

// ============================================================================
// CLI Preflight Smoke Runner (`node session-runner.ts [--stage ...] [--all-stages]`)
// ============================================================================

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2);
  const runAllStages = args.includes("--all-stages");
  const stageIdx = args.indexOf("--stage");
  const lexicalIdx = args.indexOf("--lexical-profile");
  const requestedStage =
    stageIdx >= 0 && args[stageIdx + 1]
      ? (args[stageIdx + 1] as HarnessStagePreset)
      : "V1_MVP_SKILL";
  const requestedLexical =
    lexicalIdx >= 0 && args[lexicalIdx + 1]
      ? (args[lexicalIdx + 1] as LexicalProfileId)
      : undefined;

  const stagesToVerify: HarnessStagePreset[] = runAllStages
    ? (Object.keys(STAGE_PRESET_FLAGS) as HarnessStagePreset[])
    : [requestedStage];

  for (const stg of stagesToVerify) {
    const assembled = await createRetrievalAgentSession({
      stage: stg,
      flagOverrides: requestedLexical ? { lexical_profile: requestedLexical } : undefined,
    });
    // Quick end-to-end backend smoke check on Hop-1 + Hop-2 query
    const searchRes = await assembled.runtime.backend.executeMultiConditionSearch({
      reason: "Smoke check Hop-1 & Hop-2 retrieval",
      ranking_boost_terms: ["Orin"],
      sub_queries: [
        {
          qi_id: "q_hop1",
          target_slot_id: "?delay_ticket",
          qi_text: "Orin 延期 事故工单",
          conditions: [
            {
              condition_id: "c1",
              strictness_tier: "STRICT",
              lexical_chunk_query: "Orin 延期 INC-42",
              active_hop_window_logic: { window_unit: "SECTION", must_cooccur_all: ["Orin", "INC-42"] },
            },
          ],
        },
        {
          qi_id: "q_hop2",
          target_slot_id: "?inc42_root_cause",
          qi_text: "INC-42 死锁 根因",
          conditions: [
            {
              condition_id: "c2",
              strictness_tier: "STRICT",
              lexical_chunk_query: "INC-42 死锁 王工",
              ripgrep_pattern: "INC-42",
            },
          ],
        },
      ],
    });

    if (!searchRes.retrieved_docids.includes("DOC_INC_42")) {
      throw new Error(`Smoke check failed: Hop-2 bridge document DOC_INC_42 missing in ${stg}`);
    }
    assembled.session.dispose();
    assembled.runtime.spillDir.cleanup();
  }

  console.log(`[OK] Verified ${stagesToVerify.length} stage preset(s) cleanly!`);
}
