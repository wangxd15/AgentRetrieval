import type { HarnessFeatureFlags, HarnessStagePreset } from "../contracts/core-schemas.ts";
import type { M3ChannelMode } from "../search/local-spatial-backend.ts";

/**
 * Minimal baseline MVP configuration (`V1_MVP_SKILL` + `bm25_plus_rg_plus_local_window`).
 */
export interface BaselineMvpConfig {
  stage: HarnessStagePreset;
  flagOverrides: Partial<Omit<HarnessFeatureFlags, "stage_preset">>;
  m3ChannelMode: M3ChannelMode;
  maxSubagentSpawns: number;
  calibratedAt: string;
  winningArms: string[];
}

export const BASELINE_MVP_CONFIG: BaselineMvpConfig = {
  stage: "V1_MVP_SKILL",
  flagOverrides: {
    lexical_profile: "statistical_bm25_v1",
    enable_retrieval_skill: true,
    enable_revocable_controller: false,
    enable_lightweight_verifier: false,
    enable_entity_wiki_card: false,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: false,
    enable_entity_expansion: false,
  },
  m3ChannelMode: "bm25_plus_rg_plus_local_window",
  maxSubagentSpawns: 0,
  calibratedAt: "2026-11-14",
  winningArms: ["v1_zero_bloat_retained"],
};

export interface LegacyFlagshipConfig {
  readonly stage: HarnessStagePreset;
  readonly flagOverrides: Partial<HarnessFeatureFlags>;
  readonly m3ChannelMode: M3ChannelMode;
  readonly maxSubagentSpawns: number;
  readonly compactEveryNTurns: number;
  readonly useSlotGraphFsm: boolean;
  readonly enableJevSemanticVerifier: boolean;
  readonly allowedSkills: readonly string[];
  readonly calibratedAt: string;
}

export const LEGACY_FLAGSHIP_CONFIG: LegacyFlagshipConfig = {
  stage: "V4_SELECTIVE_ENHANCEMENTS",
  flagOverrides: {
    lexical_profile: "adaptive_hybrid",
    enable_retrieval_skill: true,
    enable_revocable_controller: true,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: true,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: true,
    enable_entity_expansion: true,
  },
  m3ChannelMode: "bm25_plus_rg_plus_local_window",
  maxSubagentSpawns: 0,
  compactEveryNTurns: 6,
  useSlotGraphFsm: true,
  enableJevSemanticVerifier: true,
  allowedSkills: [],
  calibratedAt: "2026-11-15",
};

/**
 * Production autonomous configuration: removes weak JEV online exit veto, heavy
 * SlotGraph/reflection bureaucracy, ProvenanceGuard regex locks, and hard WrapUp
 * lockouts while enabling inline compact batch preview & batch read (`K=20, M=8`)
 * by default, alongside stateless same-tier `PreDeliveryEvaluator` and `compute_helper`.
 */
export interface ProductionAutonomousConfig {
  readonly stage: HarnessStagePreset;
  readonly flagOverrides: Partial<HarnessFeatureFlags>;
  readonly m3ChannelMode: M3ChannelMode;
  readonly maxSubagentSpawns: number;
  readonly compactEveryNTurns: number;
  readonly useSlotGraphFsm: boolean;
  readonly enableJevSemanticVerifier: boolean;
  readonly enablePreDeliveryEvaluator: boolean;
  readonly enableCleanContextFinalizer?: boolean;
  readonly cleanSag2Expansion?: boolean;
  readonly enableProvenanceGuard: boolean;
  readonly enableLegacyWrapUpBlock: boolean;
  readonly disableLocalWindow: boolean;
  readonly inlineSearchPreviewHits?: number;
  readonly readBatchSize?: number;
  readonly allowedSkills: readonly string[];
  readonly calibratedAt: string;
}

export const PRODUCTION_AUTONOMOUS_CONFIG: ProductionAutonomousConfig = {
  stage: "V4_SELECTIVE_ENHANCEMENTS",
  flagOverrides: {
    lexical_profile: "adaptive_hybrid",
    enable_retrieval_skill: true,
    enable_revocable_controller: false,
    enable_lightweight_verifier: true,
    enable_entity_wiki_card: true,
    enable_breakthrough_subagent: false,
    enable_jev_compaction: true,
    enable_entity_expansion: true,
  },
  m3ChannelMode: "bm25_plus_rg_plus_local_window",
  maxSubagentSpawns: 0,
  compactEveryNTurns: 4,
  useSlotGraphFsm: false,
  enableJevSemanticVerifier: false,
  enablePreDeliveryEvaluator: true,
  enableCleanContextFinalizer: true,
  cleanSag2Expansion: true,
  enableProvenanceGuard: false,
  enableLegacyWrapUpBlock: false,
  disableLocalWindow: true,
  inlineSearchPreviewHits: 20,
  readBatchSize: 8,
  allowedSkills: [],
  calibratedAt: "2026-11-29",
};
