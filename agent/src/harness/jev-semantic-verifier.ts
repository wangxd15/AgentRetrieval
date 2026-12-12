/**
 * Deterministic Grounding & JEV Semantic Verifier (`harness/jev-semantic-verifier.ts`).
 */

import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ModelRuntime,
} from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import type { ReadReceipt } from "../contracts/storage.ts";
import { parseBracketBytePointerBody } from "../primitives/schemas.ts";
import type { SpatialStore } from "../storage/types.ts";
import type {
  GlobalBudgetController,
  RevocableBeliefLedger,
  SlotGraphFsmController,
} from "./state-and-compaction.ts";

export interface VerifierCheckParams {
  draftText: string;
  receipts: readonly ReadReceipt[];
  store: SpatialStore;
  ledger: RevocableBeliefLedger;
  budget: GlobalBudgetController;
  slotGraph?: SlotGraphFsmController;
  question?: string;
  capturedEvidenceText?: string;
}

export interface SemanticVerifierResult {
  ok: boolean;
  passed: boolean;
  repairPrompt?: string;
  feedback?: string;
  usedJev?: boolean;
}

export type SemanticClassifierFn = (
  context: ClassifierContext,
  signal?: AbortSignal,
) => Promise<{
  stopReason?: string;
  errorMessage?: string;
  answers: Record<string, { type: string; probability?: number } | undefined>;
}>;

export interface DefaultJevSemanticVerifierOptions {
  enableLlmVerifier?: boolean;
  jevRuntime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  llmClassifyFn?: SemanticClassifierFn;
  failClosedOnLlmError?: boolean;
  signal?: AbortSignal;
  computedValues?: readonly string[];
}

export const VERIFIER_ABSTENTION_RE =
  /\b(insufficient[_\s]evidence|unanswerable|cannot\s+be\s+(?:determined|answered)|not\s+enough\s+information|no\s+(?:relevant\s+)?(?:information|evidence)\s+found|do\s+not\s+contain)\b/i;

const NON_ENTITY_PROSE_HEADINGS = new Set([
  "final answer",
  "short answer",
  "direct answer",
  "root cause",
  "supporting evidence",
  "key findings",
  "evidence summary",
  "verified facts",
  "section tree",
  "read receipt",
  "slot graph",
  "entity wiki",
]);

function normalizeVerifierString(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function stripCitationsAndMarkdownNoise(text: string): string {
  return text
    .replace(/cite\s*=\s*\[[^\]]+\]/gi, " ")
    .replace(/\[[^[\]#|\s]+?#[^|\]]+?\|\s*bytes=\d+\.\.\d+\]/g, " ")
    .replace(/\[[^[\]\s@]+?@\d+-\d+\]/g, " ")
    .replace(/@bytes\[[^[\]]+\]/g, " ")
    .replace(/\brcpt_[a-f0-9]+\b/g, " ")
    .replace(/\b(?:dsid|[a-z0-9]{2,}_p)_[a-z0-9_]+\b/gi, " ")
    .replace(/\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,64}\b/gi, " ")
    .replace(/^\s*#{1,6}\s+/gm, "")
    .replace(/^\s*\d+[.)]\s+/gm, "")
    .trim();
}

export function readRangeFromStoreReadOnly(
  store: SpatialStore,
  docId: string,
  startByte: number,
  endByte: number,
): string {
  if (endByte <= startByte) return "";
  if (typeof store.readByteRangeReadOnly === "function") {
    return store.readByteRangeReadOnly(docId, startByte, endByte);
  }
  const getDoc = (
    store as {
      getDocument?: (id: string) => { doc_title?: string; rawBuffer: Buffer } | undefined;
    }
  ).getDocument;
  if (typeof getDoc !== "function") return "";
  const doc = getDoc.call(store, docId);
  if (!doc) return "";
  return doc.rawBuffer
    .subarray(Math.max(0, startByte), Math.min(doc.rawBuffer.length, endByte))
    .toString("utf-8");
}

export function readVerifiedSlicesReadOnly(store: SpatialStore, receipts: readonly ReadReceipt[]): string {
  const chunks: string[] = [];
  const seen = new Set<string>();
  const getDoc = (
    store as {
      getDocument?: (docId: string) => { doc_title?: string; rawBuffer: Buffer } | undefined;
    }
  ).getDocument;

  for (const r of receipts) {
    const docTitle =
      store.getDocumentTitle?.(r.doc_id) ??
      (typeof getDoc === "function" ? getDoc.call(store, r.doc_id)?.doc_title : undefined);
    if (docTitle && !seen.has(`title:${r.doc_id}`)) {
      seen.add(`title:${r.doc_id}`);
      chunks.push(docTitle);
    }
    for (const [start, end] of r.actual_read_ranges) {
      const key = `${r.doc_id}:${start}-${end}`;
      if (seen.has(key) || end <= start) {
        continue;
      }
      seen.add(key);
      const txt = readRangeFromStoreReadOnly(store, r.doc_id, start, end);
      if (txt) {
        chunks.push(txt);
      }
    }
  }
  return chunks.join("\n");
}

function countNewlines(text: string): number {
  let n = 0;
  for (let i = 0; i < text.length; i += 1) {
    if (text.charCodeAt(i) === 10) {
      n += 1;
    }
  }
  return n;
}

export function computeReadSliceLineRange(
  store: SpatialStore,
  docId: string,
  startByte: number,
  endByte: number,
  fallbackText: string,
): { startLine: number; endLine: number } {
  if (!(endByte > startByte && startByte >= 0)) {
    return { startLine: 1, endLine: 1 };
  }
  const prefixText =
    startByte > 0 && startByte <= 524_288 ? readRangeFromStoreReadOnly(store, docId, 0, startByte) : "";
  const rawSpan =
    endByte - startByte <= 524_288 ? readRangeFromStoreReadOnly(store, docId, startByte, endByte) : "";
  const effectiveSpan = rawSpan || fallbackText;
  const trimmedTail = effectiveSpan.endsWith("\n") ? effectiveSpan.slice(0, -1) : effectiveSpan;
  const startLine = 1 + countNewlines(prefixText);
  const endLine = Math.max(startLine, startLine + countNewlines(trimmedTail));
  return { startLine, endLine };
}

function parseAddressSpansForVerifier(
  text: string,
  receipts: readonly ReadReceipt[],
  slotGraph?: SlotGraphFsmController,
): Array<{ docId: string; startByte: number; endByte: number }> {
  const receiptRangesByDoc = new Map<string, Array<[number, number]>>();
  for (const rec of receipts) {
    const arr = receiptRangesByDoc.get(rec.doc_id) ?? [];
    for (const rng of rec.actual_read_ranges) {
      arr.push(rng);
    }
    receiptRangesByDoc.set(rec.doc_id, arr);
  }

  const candidates: Array<{ docId: string; startByte: number; endByte: number }> = [];
  const collectFrom = (src: string): void => {
    if (!src) return;
    for (const m of src.matchAll(/\[([^\[\]@]+)@(\d+)-(\d+)\]/g)) {
      const colonParsed = parseBracketBytePointerBody(m[1]!.trim());
      const s = Number.parseInt(m[2]!, 10);
      const e = Number.parseInt(m[3]!, 10);
      if (colonParsed && Number.isFinite(s) && Number.isFinite(e) && e > s) {
        candidates.push({
          docId: colonParsed.docId,
          startByte: s,
          endByte: e,
        });
      }
    }
    for (const m of src.matchAll(/\[([^\[\]]+)\]/g)) {
      const body = m[1]!;
      const pipeMatch = body.match(/^\s*([^|\s]+)\s*\|[^|]*\|\s*(\d+)\s*(?:\.\.|-)\s*(\d+)\s*$/);
      if (pipeMatch) {
        const s = Number.parseInt(pipeMatch[2]!, 10);
        const e = Number.parseInt(pipeMatch[3]!, 10);
        if (Number.isFinite(s) && Number.isFinite(e) && e > s) {
          candidates.push({ docId: pipeMatch[1]!.trim(), startByte: s, endByte: e });
        }
      }
    }
  };

  collectFrom(text);
  if (slotGraph) {
    for (const slot of slotGraph.getSlots()) {
      for (const ptr of slot.evidence_pointers ?? []) {
        collectFrom(ptr);
      }
    }
  }

  const verified: Array<{ docId: string; startByte: number; endByte: number }> = [];
  for (const cand of candidates) {
    const ranges = receiptRangesByDoc.get(cand.docId);
    if (!ranges || ranges.length === 0) continue;
    const isCovered = ranges.some(
      ([rs, re]) => cand.endByte > rs && cand.startByte < re,
    );
    if (isCovered) {
      verified.push(cand);
    }
  }
  return verified;
}

function readAddressGroundedEvidenceReadOnly(
  store: SpatialStore,
  receipts: readonly ReadReceipt[],
  draftText: string,
  slotGraph?: SlotGraphFsmController,
): string | undefined {
  const spans = parseAddressSpansForVerifier(draftText, receipts, slotGraph);
  if (spans.length === 0) return undefined;

  const byDoc = new Map<string, Array<[number, number]>>();
  for (const sp of spans) {
    const list = byDoc.get(sp.docId) ?? [];
    list.push([Math.max(0, sp.startByte - 320), sp.endByte + 320]);
    byDoc.set(sp.docId, list);
  }

  const out: string[] = [];
  for (const [docId, intervals] of byDoc.entries()) {
    intervals.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const merged: Array<[number, number]> = [];
    for (const [s, e] of intervals) {
      const prev = merged[merged.length - 1];
      if (prev && s <= prev[1] + 64) {
        prev[1] = Math.max(prev[1], e);
      } else {
        merged.push([s, e]);
      }
    }
    const title = store.getDocumentTitle?.(docId) ?? docId;
    for (const [s, e] of merged) {
      const sliceText = readRangeFromStoreReadOnly(store, docId, s, e).trim();
      if (sliceText) {
        out.push(`[Verified Address Window | doc=${docId} "${title}" | bytes=${s}..${e}]\n${sliceText}`);
      }
    }
  }
  if (out.length === 0) return undefined;
  return out.join("\n---\n").slice(0, 16_000);
}

function hasNormalizedTokenOverlap(phrase: string, poolNormalized: string, minRatio = 0.6): boolean {
  const normPhrase = normalizeVerifierString(phrase);
  if (!normPhrase) {
    return true;
  }
  if (poolNormalized.includes(normPhrase)) {
    return true;
  }
  const tokens = normPhrase.split(" ").filter((t) => t.length >= 2);
  if (tokens.length === 0) {
    return true;
  }
  const poolSet = new Set(poolNormalized.split(" "));
  let hits = 0;
  for (const t of tokens) {
    if (poolSet.has(t)) {
      hits += 1;
    }
  }
  return hits / tokens.length >= minRatio;
}

function checkDeterministicGrounding(
  params: VerifierCheckParams,
  computedValues?: readonly string[],
): SemanticVerifierResult | null {
  const { draftText, receipts, store, ledger, slotGraph, question, capturedEvidenceText } = params;
  const isAbstaining = VERIFIER_ABSTENTION_RE.test(draftText);

  const ledgerText = ledger
    .getAllSlots()
    .map((s) => `${s.slot_id} ${s.description} ${s.k_candidate_values.join(" ")}`)
    .join("\n");
  const slotGraphText = slotGraph
    ? [
        ...slotGraph.getSlots().map((s) => `${s.slot_id} ${s.surface_form ?? ""} ${s.resolved_entity ?? ""}`),
        ...slotGraph.getResolutions().map((r) => `${r.entity_name} ${r.canonical_id ?? ""} ${r.aliases.join(" ")}`),
      ].join("\n")
    : "";
  const docSlicesText = readVerifiedSlicesReadOnly(store, receipts);
  const rawEvidenceText = [capturedEvidenceText ?? "", docSlicesText].filter(Boolean).join("\n");
  const fullGroundingPool = [
    question ?? "",
    ledger.originalQ0 ?? "",
    ledger.evolvedQ0 ?? "",
    rawEvidenceText,
    ledgerText,
    slotGraphText,
    ...(computedValues ?? []),
    ...receipts.map((r) => r.doc_id),
  ]
    .filter(Boolean)
    .join("\n");
  const normPool = normalizeVerifierString(fullGroundingPool);
  const compactDigitsPool = fullGroundingPool.replace(/,/g, "").toLowerCase();

  // 1. Abstention vs resolved SlotGraph contradiction check.
  if (isAbstaining && slotGraph && slotGraph.getTotalSlotCount() > 0) {
    const allResolved = slotGraph.getResolvedSlotCount() === slotGraph.getTotalSlotCount();
    const hasAmbiguous = slotGraph.getResolutions().some((r) => r.ambiguity_status === "ambiguous");
    const hasReopened = ledger.getAllSlots().some((s) => s.status === "REOPENED" || s.status === "CONTESTED");
    if (allResolved && !hasAmbiguous && !hasReopened) {
      const msg =
        "Draft abstains even though all SlotGraph dependencies are resolved without ambiguity or reopened conflicts. Synthesize the verified answer from your resolved slots.";
      return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
    }
  }

  // 2. Multi-hop SlotGraph coverage completeness check (non-abstaining answers).
  if (!isAbstaining && slotGraph && slotGraph.getTotalSlotCount() > 0) {
    const unresolved = slotGraph.getUnresolvedSlots();
    if (unresolved.length > 0) {
      const msg =
        `Multi-hop SlotGraph coverage incomplete: slot(s) ${unresolved.map((s) => `'${s.slot_id}' (${s.status})`).join(", ")} are not resolved. ` +
        `Resolve remaining hops via read_node + update_slot_graph before settling, or explicitly explain what cannot be answered.`;
      return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
    }

    const slots = slotGraph.getSlots();
    const dependedOn = new Set(slots.flatMap((s) => s.depends_on));
    const leafResolved = slots.filter(
      (s) => !dependedOn.has(s.slot_id) && s.status === "resolved" && Boolean(s.resolved_entity?.trim()),
    );
    const normDraft = normalizeVerifierString(draftText);
    for (const leaf of leafResolved) {
      const entity = leaf.resolved_entity!.trim();
      if (!hasNormalizedTokenOverlap(entity, normDraft, 0.5)) {
        const msg =
          `Draft omits resolved terminal SlotGraph entity '${entity}' for '${leaf.slot_id}'. ` +
          `Incorporate all resolved multi-hop findings cleanly in the final answer.`;
        return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
      }
    }

    const resolvedNames = new Set(
      slotGraph
        .getResolutions()
        .filter((r) => r.ambiguity_status === "resolved")
        .map((r) => r.entity_name.trim().toLowerCase()),
    );
    const unaddressedAmbiguous = slotGraph
      .getResolutions()
      .filter((r) => r.ambiguity_status === "ambiguous" && !resolvedNames.has(r.entity_name.trim().toLowerCase()));
    const hedgeRe = /\b(ambig|disambiguat|uncertain|unclear|multiple|candidate|both|neither)\w*/i;
    if (unaddressedAmbiguous.length > 0 && !hedgeRe.test(draftText)) {
      const msg =
        `EntityWikiCard resolution for ${unaddressedAmbiguous.map((r) => `'${r.entity_name}'`).join(", ")} remains ambiguous. ` +
        `Disambiguate via read_node + update_slot_graph or explicitly caveat the ambiguity before settling.`;
      return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
    }
  }

  // 3. Quantitative, code identifier, and proper-entity grounding against read evidence.
  if (!isAbstaining && receipts.length > 0 && rawEvidenceText.trim().length > 0) {
    const cleanDraft = stripCitationsAndMarkdownNoise(draftText);

    // 3a. Hyphenated uppercase codes (e.g., INC-99, REV-42)
    for (const match of cleanDraft.matchAll(/\b([A-Z]{2,}-\d+(?:\.\d+)*)\b/g)) {
      const code = match[1]!;
      if (!compactDigitsPool.includes(code.toLowerCase())) {
        const msg = `Ungrounded identifier '${code}' does not appear in verified ReadReceipt evidence or Q0. Remove unsupported identifiers or read supporting documents.`;
        return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
      }
    }

    // 3b. Multi-digit numbers, currency amounts, and percentages
    for (const match of cleanDraft.matchAll(/(?:\$\d[\d,.]*|\b\d+(?:\.\d+)?%|(?<![a-zA-Z0-9_.])\d{2,}(?:[.,]\d+)*(?![\d.,]))/g)) {
      const rawNum = match[0]!;
      const normNum = rawNum.replace(/[$,%]/g, "").replace(/,/g, "").toLowerCase();
      if (!normNum || compactDigitsPool.includes(normNum)) {
        continue;
      }
      if (!fullGroundingPool.toLowerCase().includes(rawNum.toLowerCase())) {
        const msg = `Ungrounded numeric value '${rawNum}' does not appear in verified ReadReceipt evidence or Q0. Cite only numbers present in read text.`;
        return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
      }
    }

    // 3c. Explicit \boxed{...} answer span grounding
    for (const boxMatch of cleanDraft.matchAll(/\\boxed\{([^{}]+)\}/g)) {
      const inner = boxMatch[1]!.trim();
      if (inner && !VERIFIER_ABSTENTION_RE.test(inner)) {
        const innerNorm = normalizeVerifierString(inner);
        const innerCompact = inner.replace(/,/g, "").toLowerCase();
        if (
          innerNorm &&
          !compactDigitsPool.includes(innerCompact) &&
          !hasNormalizedTokenOverlap(inner, normPool, 0.6)
        ) {
          const msg = `Boxed answer '\\boxed{${inner}}' is not grounded in verified ReadReceipt evidence.`;
          return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
        }
      }
    }

    // 3d. Multi-word capitalized proper entities mid-sentence
    for (const entMatch of cleanDraft.matchAll(
      /(?:(?<=[a-z0-9,;(\u2014-])|(?<=(?:Dr|Mr|Ms|Mrs|Prof|St)\.))(?:\t| )+([A-Z][a-zA-Z0-9-]{2,}(?:[ \t]+(?:[A-Z][a-zA-Z0-9-]{2,}|(?:of|the|and|for|&)[ \t]+[A-Z][a-zA-Z0-9-]{2,}))+)/g,
    )) {
      const entityPhrase = entMatch[1]!.trim();
      const lowerPhrase = entityPhrase.toLowerCase();
      if (NON_ENTITY_PROSE_HEADINGS.has(lowerPhrase)) {
        continue;
      }
      if (!hasNormalizedTokenOverlap(entityPhrase, normPool, 0.51)) {
        const msg = `Potentially ungrounded entity '${entityPhrase}' was not found in ReadReceipt-backed evidence or Q0. Verify via read_node before asserting it.`;
        return { ok: false, passed: false, feedback: msg, repairPrompt: msg };
      }
    }
  }

  return null;
}

export function createDefaultJevSemanticVerifier(
  options: DefaultJevSemanticVerifierOptions = {},
): (params: VerifierCheckParams) => Promise<SemanticVerifierResult> {
  return async (params: VerifierCheckParams): Promise<SemanticVerifierResult> => {
    const preCheckFailure = checkDeterministicGrounding(params, options.computedValues);
    if (preCheckFailure) {
      return preCheckFailure;
    }

    const canCallLiveJev =
      Boolean(options.enableLlmVerifier) &&
      Boolean(options.llmClassifyFn || (options.jevRuntime && options.jevModel)) &&
      params.receipts.length > 0 &&
      params.budget.canRunJev();

    if (!canCallLiveJev) {
      return { ok: true, passed: true, usedJev: false };
    }

    const addressGrounded = readAddressGroundedEvidenceReadOnly(
      params.store,
      params.receipts,
      params.draftText,
      params.slotGraph,
    );
    const verifiedEvidence = addressGrounded
      ? addressGrounded
      : [params.capturedEvidenceText ?? "", readVerifiedSlicesReadOnly(params.store, params.receipts)]
          .filter(Boolean)
          .join("\n---\n")
          .slice(0, 12_000);

    if (!verifiedEvidence.trim()) {
      return { ok: true, passed: true, usedJev: false };
    }

    const slotSummary = params.slotGraph && params.slotGraph.getTotalSlotCount() > 0
      ? JSON.stringify({
          slots: params.slotGraph.getSlots(),
          resolutions: params.slotGraph.getResolutions(),
        })
      : JSON.stringify(params.ledger.getAllSlots());

    const sanitizedDraft = stripCitationsAndMarkdownNoise(params.draftText) || params.draftText;
    const origQuestion = params.question ?? params.ledger.originalQ0 ?? "";
    const isAbstainingDraft = VERIFIER_ABSTENTION_RE.test(params.draftText);
    const classifierContext: ClassifierContext = {
      state: {
        original_query: origQuestion,
        draft_answer: sanitizedDraft,
        slot_graph_summary: slotSummary,
        verified_read_evidence: verifiedEvidence,
      },
      questions: {
        faithfulness: {
          type: "bool",
          instructions:
            "Are all factual claims, entities, causal attributions, and numbers in draft_answer faithfully supported by verified_read_evidence without extrapolation or hallucination?",
          criteria: {
            true: "Every factual claim and entity in draft_answer is directly backed by verified_read_evidence (or draft_answer explicitly abstains due to insufficient evidence).",
            false: "draft_answer introduces unsupported entities, facts, numbers, or ignores retractions/contradictions shown in verified_read_evidence.",
          },
        },
        completeness: {
          type: "bool",
          instructions:
            "Does draft_answer completely resolve and answer all parts of original_query supported by verified_read_evidence and slot_graph_summary?",
          criteria: {
            true: "draft_answer answers all sub-goals and constraints of original_query using available verified evidence (or clearly identifies missing evidence).",
            false: "draft_answer misses key facts from verified_read_evidence, omits resolved hops, or leaves parts of original_query unanswered.",
          },
        },
        ...(!isAbstainingDraft
          ? {
              premise_satisfaction: {
                type: "bool",
                instructions:
                  "ONLY if original_query explicitly asks for a specific UI control/button/toggle, tab offset, initial field state, or strict factual qualifier (e.g., creating a 'private' item, a jump-to-first-day-of-next-month button, 'N tabs above' an active tab, or 'on initial load'), verify whether verified_read_evidence supports that explicit control/premise rather than substituting a wrong approximation. Do NOT mark false merely because a multi-document answer summarizes distributed enterprise/multi-hop facts.",
                criteria: {
                  true: "All explicit UI controls, qualifiers, and premises in original_query are genuinely supported in verified_read_evidence (or original_query has no missing/false premise).",
                  false: "original_query specifies an explicit UI control, toggle, initial state, tab offset, or narrow qualifier that is demonstrably absent or contradicted in verified_read_evidence, yet draft_answer still gives an affirmative non-abstaining answer or approximate workaround.",
                },
              },
            }
          : {}),
      },
    };

    try {
      const effectiveSignal = options.signal;
      const res = options.llmClassifyFn
        ? await options.llmClassifyFn(classifierContext, effectiveSignal)
        : await options.jevRuntime!.classify(options.jevModel!, classifierContext, {
            signal: effectiveSignal,
          });

      if (res.stopReason === "error" || res.errorMessage) {
        if (options.failClosedOnLlmError) {
          const msg = `Semantic verifier error: ${res.errorMessage ?? res.stopReason ?? "unknown"}`;
          return { ok: false, passed: false, feedback: msg, repairPrompt: msg, usedJev: true };
        }
        return { ok: true, passed: true, usedJev: false };
      }

      const faithAns = res.answers["faithfulness"];
      const compAns = res.answers["completeness"];
      const premAns = res.answers["premise_satisfaction"];
      const faithProb = faithAns && faithAns.type === "bool" ? (faithAns.probability ?? 0) : 1;
      const compProb = compAns && compAns.type === "bool" ? (compAns.probability ?? 0) : 1;
      const premProb = premAns && premAns.type === "bool" ? (premAns.probability ?? 1) : 1;

      if (faithProb < 0.45 || compProb < 0.30 || premProb < 0.22) {
        const failures: string[] = [];
        if (faithProb < 0.45) {
          failures.push(`unsupported claim(s) vs address-grounded evidence (faithfulness=${faithProb.toFixed(2)})`);
        }
        if (compProb < 0.3) {
          failures.push(`incomplete coverage of query sub-goals (completeness=${compProb.toFixed(2)})`);
        }
        if (premProb < 0.22) {
          failures.push(
            `explicit query premise/qualifier/UI-control appears unsupported or contradicted in read evidence (premise_satisfaction=${premProb.toFixed(2)})`,
          );
        }
        const premiseGuidance =
          premProb < 0.22
            ? " Check whether every requested qualifier/control actually exists in your ReadReceipts; if any premise/option is absent, abstain explicitly instead of guessing an approximate substitute inside \\boxed{}."
            : "";
        const msg = `JEV semantic verification rejected draft: ${failures.join("; ")}.${premiseGuidance} Re-verify with read_node/update_slot_graph and align the final answer strictly with ReadReceipt evidence.`;
        return {
          ok: false,
          passed: false,
          feedback: msg,
          repairPrompt: msg,
          usedJev: true,
        };
      }

      return { ok: true, passed: true, usedJev: true };
    } catch (err) {
      if (options.failClosedOnLlmError) {
        const msg = `Semantic verifier failed: ${err instanceof Error ? err.message : String(err)}`;
        return { ok: false, passed: false, feedback: msg, repairPrompt: msg, usedJev: true };
      }
      return { ok: true, passed: true, usedJev: false };
    }
  };
}
