/**
 * Retrieval Policy, Stage Preset & Budget Ledger Contracts (`contracts/policy.ts`)
 */

import { Type, StringEnum, type Static } from "./deps.ts";
import { LexicalProfileIdSchema } from "./storage.ts";

/**
 * Domain-neutral abstention policy replacing benchmark-specific flags.
 */
export type AbstentionMode = "strict" | "best_effort";

export interface RetrievalPolicy {
  abstentionMode: AbstentionMode;
  inlineSearchPreviewHits: number;
  readBatchSize?: number;
  compactEveryNTurns?: number;
  enableSlotGraphFsm: boolean;
  enablePreDeliveryEvaluator: boolean;
  enableCleanContextFinalizer: boolean;
  enableProvenanceGuard: boolean;
  maxWallClockMs?: number;
}

export const GlobalBudgetLedgerSchema = Type.Object({
  max_llm_input_tokens: Type.Integer(),
  used_llm_input_tokens: Type.Integer(),
  max_llm_output_tokens: Type.Integer(),
  used_llm_output_tokens: Type.Integer(),
  max_search_calls: Type.Integer(),
  used_search_calls: Type.Integer(),
  max_read_bytes: Type.Integer(),
  used_read_bytes: Type.Integer(),
  max_jev_calls: Type.Integer(),
  used_jev_calls: Type.Integer(),
  max_subagent_spawns: Type.Integer(),
  used_subagent_spawns: Type.Integer(),
  max_wall_clock_ms: Type.Integer(),
  elapsed_wall_clock_ms: Type.Integer(),
});
export type GlobalBudgetLedger = Static<typeof GlobalBudgetLedgerSchema>;

export const HarnessStagePresetSchema = StringEnum([
  "V0_BARE_TOOLS",
  "V1_MVP_SKILL",
  "V2_PLUS_CONTROLLER",
  "V3_PLUS_VERIFIER",
  "V4_SELECTIVE_ENHANCEMENTS",
  "V5_RSI_EVOLUTION",
] as const);
export type HarnessStagePreset = Static<typeof HarnessStagePresetSchema>;

export const HarnessFeatureFlagsSchema = Type.Object({
  stage_preset: HarnessStagePresetSchema,
  lexical_profile: LexicalProfileIdSchema,
  enable_retrieval_skill: Type.Boolean(),
  enable_revocable_controller: Type.Boolean(),
  enable_lightweight_verifier: Type.Boolean(),
  enable_entity_wiki_card: Type.Boolean(),
  enable_breakthrough_subagent: Type.Boolean(),
  enable_jev_compaction: Type.Boolean(),
  enable_entity_expansion: Type.Boolean(),
});
export type HarnessFeatureFlags = Static<typeof HarnessFeatureFlagsSchema>;

export const STAGE_PRESET_FLAGS: Readonly<Record<HarnessStagePreset, HarnessFeatureFlags>> = {
  V0_BARE_TOOLS: {
    stage_preset: "V0_BARE_TOOLS",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: false,
    enable_revocable_controller: false,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: false,
    enable_entity_expansion: false,
  },
  V1_MVP_SKILL: {
    stage_preset: "V1_MVP_SKILL",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: false,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: false,
    enable_entity_expansion: false,
  },
  V2_PLUS_CONTROLLER: {
    stage_preset: "V2_PLUS_CONTROLLER",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: true,
    enable_entity_expansion: false,
  },
  V3_PLUS_VERIFIER: {
    stage_preset: "V3_PLUS_VERIFIER",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: true,
    enable_entity_expansion: false,
  },
  V4_SELECTIVE_ENHANCEMENTS: {
    stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: true,
    enable_breakthrough_subagent: true,
    enable_jev_compaction: true,
    enable_entity_expansion: true,
  },
  V5_RSI_EVOLUTION: {
    stage_preset: "V5_RSI_EVOLUTION",
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: true,
    enable_breakthrough_subagent: true,
    enable_jev_compaction: true,
    enable_entity_expansion: true,
  },
};

export function resolveHarnessFeatureFlags(
  stage: HarnessStagePreset = "V1_MVP_SKILL",
  overrides?: Partial<Omit<HarnessFeatureFlags, "stage_preset">>,
): HarnessFeatureFlags {
  return {
    ...STAGE_PRESET_FLAGS[stage],
    ...overrides,
    stage_preset: stage,
  };
}

export function createDefaultBudgetLedger(
  overrides?: Partial<GlobalBudgetLedger>,
): GlobalBudgetLedger {
  return {
    max_llm_input_tokens: 200_000,
    used_llm_input_tokens: 0,
    max_llm_output_tokens: 24_000,
    used_llm_output_tokens: 0,
    max_search_calls: 12,
    used_search_calls: 0,
    max_read_bytes: 96_000,
    used_read_bytes: 0,
    max_jev_calls: 16,
    used_jev_calls: 0,
    max_subagent_spawns: 2,
    used_subagent_spawns: 0,
    max_wall_clock_ms: 180_000,
    elapsed_wall_clock_ms: 0,
    ...overrides,
  };
}
