/**
 * Prompt SHA-256 Fingerprinting (`shared/prompt-fingerprint.ts`)
 *
 * Computes deterministic SHA-256 hashes and character/line dimensions for the
 * mutable harness prompt trio (`system_prompt`, `pre_delivery_evaluator`,
 * `clean_context_finalizer`) so every session, run manifest, and evolution
 * checkpoint is cryptographically attributable to its exact active prompts.
 */

import { createHash } from "node:crypto";

export type PromptSourceKind =
  | "repo_default"
  | "candidate_override"
  | "inline_override"
  | "missing";

export interface PromptComponentFingerprint {
  sha256: string;
  sha256_prefix: string;
  chars: number;
  lines: number;
  source: PromptSourceKind;
}

export interface PromptFingerprintBundle {
  schema_version: "1.0.0";
  bundle_sha256: string;
  bundle_sha256_prefix: string;
  candidate_id?: string;
  components: {
    system_prompt: PromptComponentFingerprint;
    pre_delivery_evaluator: PromptComponentFingerprint;
    clean_context_finalizer: PromptComponentFingerprint;
  };
}

export interface PromptFingerprintDiffEntry {
  component: string;
  before_sha256_prefix: string;
  after_sha256_prefix: string;
  chars_delta: number;
  before_source: PromptSourceKind;
  after_source: PromptSourceKind;
}

/**
 * Compute deterministic UTF-8 SHA-256 fingerprint and size metadata for a single prompt text.
 */
export function computePromptFingerprint(
  text: string | undefined,
  source: PromptSourceKind,
): PromptComponentFingerprint {
  const normalized = text ?? "";
  const sha256 = createHash("sha256").update(normalized, "utf8").digest("hex");
  return {
    sha256,
    sha256_prefix: sha256.slice(0, 12),
    chars: normalized.length,
    lines: normalized.length > 0 ? normalized.split(/\r?\n/).length : 0,
    source,
  };
}

/**
 * Assemble a canonical bundle fingerprint across all three harness prompt components.
 */
export function buildPromptFingerprintBundle(params: {
  systemPrompt: { text?: string; source: PromptSourceKind };
  preDeliveryEvaluator: { text?: string; source: PromptSourceKind };
  cleanContextFinalizer: { text?: string; source: PromptSourceKind };
  candidateId?: string;
}): PromptFingerprintBundle {
  const sysFp = computePromptFingerprint(params.systemPrompt.text, params.systemPrompt.source);
  const pdeFp = computePromptFingerprint(
    params.preDeliveryEvaluator.text,
    params.preDeliveryEvaluator.source,
  );
  const cnfFp = computePromptFingerprint(
    params.cleanContextFinalizer.text,
    params.cleanContextFinalizer.source,
  );
  const canonical = `system_prompt:${sysFp.sha256}|pre_delivery_evaluator:${pdeFp.sha256}|clean_context_finalizer:${cnfFp.sha256}`;
  const bundleSha = createHash("sha256").update(canonical, "utf8").digest("hex");
  return {
    schema_version: "1.0.0",
    bundle_sha256: bundleSha,
    bundle_sha256_prefix: bundleSha.slice(0, 12),
    ...(params.candidateId ? { candidate_id: params.candidateId } : {}),
    components: {
      system_prompt: sysFp,
      pre_delivery_evaluator: pdeFp,
      clean_context_finalizer: cnfFp,
    },
  };
}

/**
 * Compare two prompt bundles and return component-level SHA-256 and size diffs.
 */
export function diffPromptFingerprints(
  before: PromptFingerprintBundle,
  after: PromptFingerprintBundle,
): PromptFingerprintDiffEntry[] {
  const keys = [
    "system_prompt",
    "pre_delivery_evaluator",
    "clean_context_finalizer",
  ] as const;
  const diffs: PromptFingerprintDiffEntry[] = [];
  for (const key of keys) {
    const a = before.components[key];
    const b = after.components[key];
    if (a.sha256 !== b.sha256 || a.source !== b.source) {
      diffs.push({
        component: key,
        before_sha256_prefix: a.sha256_prefix,
        after_sha256_prefix: b.sha256_prefix,
        chars_delta: b.chars - a.chars,
        before_source: a.source,
        after_source: b.source,
      });
    }
  }
  return diffs;
}
