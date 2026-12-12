/**
 * Standalone SlotGraph Validator (`retrieval/slot-graph-validator.ts`)
 *
 * Completely decoupled from `TsSearchEngine`.
 */

import type { ValidateSlotGraphResponse } from "../contracts/harness.ts";
import { LEADING_STARTER_RE } from "./query-utils.ts";
import {
  DECOMPOSE_CAPITAL_RE,
  DECOMPOSE_CJK_RE,
  DECOMPOSE_QUOTED_RE,
  DECOMPOSE_REF_RE,
  isSourced,
  validateDecomposeGraph,
  type DecomposeSlot,
} from "./sag2-analyzer.ts";

export function validateSlotGraphParams(params: Record<string, unknown>): ValidateSlotGraphResponse {
  const question = typeof params.question === "string" ? params.question.trim() : "";
  const evidenceContext =
    typeof params.evidence_context === "string" ? params.evidence_context.trim() : "";
  const rawSlots = params.slots;

  const errors = new Set<string>();
  if (!question) errors.add("empty_question");
  if (!Array.isArray(rawSlots) || rawSlots.length < 1 || rawSlots.length > 6) {
    errors.add("slot_count");
    return {
      valid: false,
      errors: Array.from(errors).sort(),
      ready_slot_ids: [],
    };
  }

  const validStatuses = new Set(["pending", "active", "resolved", "blocked"]);
  const validTargetTypes = new Set(["entity", "location", "reason", "event", "number", "yes_no"]);
  const slotIdRe = /^\??[A-Za-z][A-Za-z0-9_-]*$/;
  const braceRefRe = /\{([A-Za-z0-9_?-]+)\}/g;

  interface ParsedSlot {
    slot_id: string;
    surface_form: string | null;
    question_template: string;
    depends_on: string[];
    expected_type: "entity" | "location" | "reason" | "event" | "number" | "yes_no";
    resolved_entity: string | null;
    status: string;
  }

  const parsedSlots: ParsedSlot[] = [];
  const seenIds = new Set<string>();
  for (const raw of rawSlots) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      errors.add("invalid_slot");
      continue;
    }
    const r = raw as Record<string, unknown>;
    const sid = String(r.slot_id ?? "").trim();
    if (!sid || !slotIdRe.test(sid)) errors.add("slot_id");
    if (seenIds.has(sid)) errors.add("duplicate_slot");
    seenIds.add(sid);

    const status = r.status;
    if (typeof status !== "string" || !validStatuses.has(status)) {
      errors.add("invalid_status");
    }

    const qTemplate = String(r.question_template ?? "").trim();
    if (!qTemplate) errors.add("description");

    const sfRaw = r.surface_form;
    let surfaceForm: string | null = null;
    if (sfRaw !== undefined && sfRaw !== null) {
      if (typeof sfRaw !== "string" || !sfRaw.trim()) {
        errors.add("surface_form");
      } else {
        surfaceForm = sfRaw.trim();
      }
    }

    const expRaw = r.expected_type;
    let expectedType: ParsedSlot["expected_type"] = "entity";
    if (expRaw !== undefined && expRaw !== null) {
      if (typeof expRaw !== "string" || !expRaw.trim()) {
        errors.add("expected_type");
      } else if (validTargetTypes.has(expRaw.trim())) {
        expectedType = expRaw.trim() as ParsedSlot["expected_type"];
      }
    }

    const resRaw = r.resolved_entity;
    const resolvedEntity =
      typeof resRaw === "string" && resRaw.trim() ? resRaw.trim() : null;

    const depsRaw = r.depends_on === undefined || r.depends_on === null ? [] : r.depends_on;
    let dependsOn: string[] = [];
    if (!Array.isArray(depsRaw) || depsRaw.some((d) => typeof d !== "string")) {
      errors.add("invalid_depends_on");
    } else {
      dependsOn = (depsRaw as string[]).map((d) => d.trim());
      if (new Set(dependsOn).size !== dependsOn.length) {
        errors.add("duplicate_dependency");
      }
    }

    parsedSlots.push({
      slot_id: sid,
      surface_form: surfaceForm,
      question_template: qTemplate,
      depends_on: dependsOn,
      expected_type: expectedType,
      resolved_entity: resolvedEntity,
      status: typeof status === "string" ? status : "pending",
    });
  }

  const ids = parsedSlots.map((s) => s.slot_id);
  const mapping = new Map<string, ParsedSlot>();
  for (const s of parsedSlots) mapping.set(s.slot_id, s);

  const ancestors = (sid: string, visited: Set<string> = new Set()): Set<string> => {
    if (visited.has(sid)) {
      errors.add("cycle");
      return new Set();
    }
    const entry = mapping.get(sid);
    if (!entry) return new Set();
    const nextVisited = new Set(visited);
    nextVisited.add(sid);
    const res = new Set<string>();
    for (const dep of entry.depends_on) {
      res.add(dep);
      for (const a of ancestors(dep, nextVisited)) res.add(a);
    }
    return res;
  };

  parsedSlots.forEach((slot, idx) => {
    const sid = slot.slot_id;
    const deps = slot.depends_on;
    if (deps.some((dep) => !mapping.has(dep))) errors.add("unknown_dependency");
    const priorIds = new Set(ids.slice(0, idx));
    if (deps.some((dep) => mapping.has(dep) && !priorIds.has(dep))) {
      errors.add("forward_reference");
    }

    const parents = ancestors(sid);
    parents.delete(sid);
    const sources: string[] = question ? [question] : [];
    if (evidenceContext) sources.push(evidenceContext);
    for (const ancSlot of parsedSlots.slice(0, idx)) {
      if (parents.has(ancSlot.slot_id)) {
        if (ancSlot.resolved_entity) sources.push(ancSlot.resolved_entity);
        if (ancSlot.surface_form) sources.push(ancSlot.surface_form);
        if (ancSlot.question_template) sources.push(ancSlot.question_template);
      }
    }

    const depBare = new Set(deps.map((d) => d.replace(/^\?+/, "")));
    const depQ = new Set(deps.map((d) => (d.startsWith("?") ? d : `?${d}`)));
    const depSet = new Set(deps);
    const qTmpl = slot.question_template;

    for (const ref of qTmpl.match(DECOMPOSE_REF_RE) ?? []) {
      if (!depQ.has(ref)) errors.add("unbound_reference");
    }
    for (const m of qTmpl.matchAll(braceRefRe)) {
      const bRef = m[1]!;
      if (!depSet.has(bRef) && !depBare.has(bRef.replace(/^\?+/, ""))) {
        errors.add("unbound_reference");
      }
    }

    let cleanedTmpl = qTmpl.replace(DECOMPOSE_REF_RE, " ");
    cleanedTmpl = cleanedTmpl.replace(braceRefRe, (whole, refName: string) =>
      depSet.has(refName) || depBare.has(refName.replace(/^\?+/, "")) ? " " : whole,
    );

    const sf = slot.surface_form;
    if (sf !== null && question) {
      const strippedSf = sf.replace(LEADING_STARTER_RE, "");
      if (!question.includes(sf) && !isSourced(sf, sources)) {
        const sfPhrases: string[] = [];
        for (const m of strippedSf.matchAll(DECOMPOSE_CAPITAL_RE)) sfPhrases.push(m[0]);
        for (const m of strippedSf.matchAll(DECOMPOSE_QUOTED_RE)) {
          for (let gi = 1; gi < m.length; gi++) {
            if (m[gi] !== undefined) {
              sfPhrases.push(m[gi]!);
              break;
            }
          }
        }
        if (sfPhrases.some((ph) => !isSourced(ph, sources))) {
          errors.add("provenance");
        }
      }
    }

    if (question && cleanedTmpl.trim()) {
      const hasCjkInSources = sources.some((s) => DECOMPOSE_CJK_RE.test(s));
      if (
        !DECOMPOSE_CJK_RE.test(question) &&
        DECOMPOSE_CJK_RE.test(cleanedTmpl) &&
        !hasCjkInSources
      ) {
        errors.add("language");
      }
      if (DECOMPOSE_CJK_RE.test(question) && !DECOMPOSE_CJK_RE.test(cleanedTmpl)) {
        errors.add("language");
      }
      const strippedTmpl = cleanedTmpl.replace(LEADING_STARTER_RE, "");
      const phrases: string[] = [];
      for (const m of strippedTmpl.matchAll(DECOMPOSE_CAPITAL_RE)) phrases.push(m[0]);
      for (const m of strippedTmpl.matchAll(DECOMPOSE_QUOTED_RE)) {
        for (let gi = 1; gi < m.length; gi++) {
          if (m[gi] !== undefined) {
            phrases.push(m[gi]!);
            break;
          }
        }
      }
      for (const phrase of phrases) {
        if (!isSourced(phrase, sources)) errors.add("provenance");
      }
    }
  });

  if (
    question &&
    parsedSlots.length >= 1 &&
    parsedSlots.length <= 4 &&
    !errors.has("slot_id") &&
    !errors.has("duplicate_slot")
  ) {
    const normIdMap = new Map<string, string>();
    for (const slot of parsedSlots) {
      const bare = slot.slot_id.replace(/^\?+/, "").replace(/-/g, "_");
      normIdMap.set(slot.slot_id, `?${bare}`);
    }
    if (new Set(normIdMap.values()).size === parsedSlots.length) {
      const adaptedSlots: DecomposeSlot[] = parsedSlots.map((slot) => {
        const normSid = normIdMap.get(slot.slot_id)!;
        const normDeps = slot.depends_on.map(
          (d) => normIdMap.get(d) ?? `?${d.replace(/^\?+/, "")}`,
        );
        const depSet = new Set(slot.depends_on);
        const depBare = new Set(slot.depends_on.map((d) => d.replace(/^\?+/, "")));
        let desc = slot.question_template.replace(braceRefRe, (whole, refName: string) =>
          depSet.has(refName) || depBare.has(refName.replace(/^\?+/, ""))
            ? normIdMap.get(refName) ?? `?${refName.replace(/^\?+/, "")}`
            : whole,
        );
        for (const refTok of desc.match(DECOMPOSE_REF_RE) ?? []) {
          const repl = normIdMap.get(refTok);
          if (repl) desc = desc.split(refTok).join(repl);
        }
        const sf = slot.surface_form;
        const spans = sf && question.includes(sf) && sf !== question ? [question, sf] : [question];
        return {
          slot_id: normSid,
          target_type: slot.expected_type,
          description: desc || "empty",
          depends_on: normDeps,
          question_spans: spans,
        };
      });
      const decErrors = validateDecomposeGraph(question, {
        action: adaptedSlots.length === 1 ? "single_slot" : "decompose",
        slots: adaptedSlots,
        terminal_slot: adaptedSlots[adaptedSlots.length - 1]!.slot_id,
      });
      for (const decErr of decErrors) {
        if (decErr === "terminal_slot" || decErr === "provenance" || decErr === "language") {
          continue;
        }
        errors.add(decErr);
      }
    }
  }

  const isValid = errors.size === 0;
  let readySlotIds: string[] = [];
  let activeSlotId: string | undefined;
  if (isValid) {
    readySlotIds = parsedSlots
      .filter(
        (slot) =>
          (slot.status === "pending" || slot.status === "active") &&
          slot.depends_on.every((dep) => mapping.get(dep)?.status === "resolved"),
      )
      .map((s) => s.slot_id);
    const activeSlots = parsedSlots.filter((s) => s.status === "active").map((s) => s.slot_id);
    const readyActive = activeSlots.filter((sid) => readySlotIds.includes(sid));
    if (readyActive.length > 0) activeSlotId = readyActive[0];
    else if (activeSlots.length > 0) activeSlotId = activeSlots[0];
    else if (readySlotIds.length > 0) activeSlotId = readySlotIds[0];
  }

  const resp: ValidateSlotGraphResponse = {
    valid: isValid,
    errors: Array.from(errors).sort(),
    ready_slot_ids: readySlotIds,
  };
  if (activeSlotId) {
    resp.active_slot_id = activeSlotId;
  }
  return resp;
}
