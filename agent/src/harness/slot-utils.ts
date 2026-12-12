/**
 * Slot-Graph Substitution & Q0 Query Utilities (`harness/slot-utils.ts`).
 */

import type { ConcurrentSearchRequest } from "../contracts/retrieval.ts";

const PROTECT_Q0_STOPWORDS = new Set([
  "what", "who", "whom", "whose", "which", "where", "when", "why", "how",
  "the", "and", "for", "with", "from", "into", "about", "does", "did",
  "that", "this", "these", "those", "are", "was", "were", "have", "has",
  "had", "can", "could", "will", "would", "should", "current", "date",
]);

export function extractQ0ProtectBoostTerms(q0: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const tok of q0.toLowerCase().match(/[a-z0-9]+(?:[-_][a-z0-9]+)*/g) ?? []) {
    if (tok.length < 3 || PROTECT_Q0_STOPWORDS.has(tok) || seen.has(tok)) continue;
    seen.add(tok);
    out.push(tok);
    if (out.length >= 8) break;
  }
  return out;
}

export function formatSlotGraphRejectionError(err: string): string {
  if (err === "provenance") {
    return "provenance (keep proper nouns/quoted names anchored to Q0, ReadReceipts, or resolved slots)";
  }
  if (err === "forward_reference") {
    return "forward_reference (declare upstream dependency slots before downstream slots in the slots array)";
  }
  if (err === "unbound_reference") {
    return "unbound_reference (list every referenced {slot_id} or ?slot_id in depends_on)";
  }
  if (err === "unknown_dependency") {
    return "unknown_dependency (every depends_on entry must match a declared slot_id)";
  }
  return err;
}

export interface SlotSubstitutionSummary {
  request: ConcurrentSearchRequest;
  substitutedSlots: string[];
  injectedEntities: Array<{ target_slot_id: string; upstream_slot_id: string; entity: string }>;
  unresolvedPlaceholders: string[];
}

export function substituteSlotChainInSearchRequest(
  req: ConcurrentSearchRequest,
  slots: ReadonlyArray<{
    slot_id: string;
    depends_on: readonly string[];
    status: string;
    resolved_entity?: string;
  }>,
): SlotSubstitutionSummary {
  if (slots.length === 0) {
    return { request: req, substitutedSlots: [], injectedEntities: [], unresolvedPlaceholders: [] };
  }
  const byExactId = new Map<string, (typeof slots)[number]>();
  const byNormId = new Map<string, (typeof slots)[number]>();
  for (const slot of slots) {
    byExactId.set(slot.slot_id, slot);
    byNormId.set(slot.slot_id.replace(/^\?/, "").toLowerCase(), slot);
  }
  const lookupSlot = (rawRef: string): (typeof slots)[number] | undefined => {
    const cleaned = rawRef.trim();
    if (!cleaned) return undefined;
    const direct = byExactId.get(cleaned) ?? byNormId.get(cleaned.replace(/^\?/, "").toLowerCase());
    if (direct) return direct;
    if (/^\d+$/.test(cleaned)) {
      const idx = Number.parseInt(cleaned, 10) - 1;
      if (idx >= 0 && idx < slots.length) return slots[idx];
    }
    return undefined;
  };
  const substitutedSet = new Set<string>();
  const unresolvedSet = new Set<string>();
  const injectedEntities: SlotSubstitutionSummary["injectedEntities"] = [];

  const replacePlaceholders = (text: string, escapeForRegex = false): string => {
    const escapeVal = (v: string) =>
      escapeForRegex ? v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") : v;
    let out = text.replace(/\{([A-Za-z0-9_?.-]+)\}/g, (full, key: string) => {
      const slot = lookupSlot(key);
      if (!slot) return full;
      if (slot.status === "resolved" && slot.resolved_entity?.trim()) {
        substitutedSet.add(slot.slot_id);
        return escapeVal(slot.resolved_entity.trim());
      }
      unresolvedSet.add(slot.slot_id);
      return full;
    });
    out = out.replace(/(^|\s)#([A-Za-z0-9_.-]+)(?=\b|$)/g, (full, prefix: string, key: string) => {
      const slot = lookupSlot(key);
      if (!slot) return full;
      if (slot.status === "resolved" && slot.resolved_entity?.trim()) {
        substitutedSet.add(slot.slot_id);
        return `${prefix}${escapeVal(slot.resolved_entity.trim())}`;
      }
      unresolvedSet.add(slot.slot_id);
      return full;
    });
    return out;
  };

  const nextSubQueries = req.sub_queries.map((sq) => {
    const targetSlot = lookupSlot(sq.target_slot_id);
    const upstreamResolved: Array<{ slotId: string; entity: string }> = [];
    if (targetSlot) {
      for (const depId of targetSlot.depends_on) {
        const dep = lookupSlot(depId);
        if (dep?.status === "resolved" && dep.resolved_entity?.trim()) {
          upstreamResolved.push({ slotId: dep.slot_id, entity: dep.resolved_entity.trim() });
        }
      }
    }
    let nextQiText = replacePlaceholders(sq.qi_text);
    const nextConditions = sq.conditions.map((cond) => {
      let nextLex = replacePlaceholders(cond.lexical_chunk_query);
      for (const up of upstreamResolved) {
        if (!nextLex.toLowerCase().includes(up.entity.toLowerCase())) {
          const appended = `${nextLex} ${up.entity}`.trim();
          if (appended.length <= 240) {
            nextLex = appended;
          }
          injectedEntities.push({
            target_slot_id: sq.target_slot_id,
            upstream_slot_id: up.slotId,
            entity: up.entity,
          });
        }
      }
      return {
        ...cond,
        lexical_chunk_query: nextLex,
        ...(cond.ripgrep_pattern !== undefined
          ? { ripgrep_pattern: replacePlaceholders(cond.ripgrep_pattern, true) }
          : {}),
      };
    });
    for (const up of upstreamResolved) {
      if (!nextQiText.toLowerCase().includes(up.entity.toLowerCase())) {
        const appended = `${nextQiText} ${up.entity}`.trim();
        if (appended.length <= 240) {
          nextQiText = appended;
        }
      }
    }
    return {
      ...sq,
      qi_text: nextQiText,
      conditions: nextConditions,
    };
  });

  return {
    request: { ...req, sub_queries: nextSubQueries },
    substitutedSlots: [...substitutedSet],
    injectedEntities,
    unresolvedPlaceholders: [...unresolvedSet],
  };
}
