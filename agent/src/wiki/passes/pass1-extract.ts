/**
 * Pass 1: CoALA 3-mode contextual sliding-window extraction (`wiki/passes/pass1-extract.ts`).
 */

import { createHash } from "node:crypto";
import { sag2Tokens } from "../../retrieval/sag2-analyzer.ts";
import {
  LineByteIndex,
  mapWithConcurrency,
  parseJsonObject,
  parseSortableIsoDate,
  PASS1_DEFAULT_EFFORT,
  VALID_STATES,
} from "../common.ts";
import { WikiCachedLlmClient, WikiFatalLlmError } from "../llm-client.ts";
import type {
  Pass1EntityRecord,
  Pass1EpisodicEvent,
  Pass1ProceduralRule,
  Pass1SemanticAttribute,
  Pass1UnitResult,
} from "../models.ts";
import type { SlidingWindowUnit } from "../planner.ts";

export const PASS1_SYSTEM_PROMPT = `You are a precision Hippocampal Memory Indexer building
evidence-grounded structured memories. Read ONLY \`[TARGET_WINDOW]\` to extract records (use
\`[PRE_CONTEXT]\` and \`[LOOKAHEAD_ANCHOR]\` ONLY as read-only context to resolve pronouns,
implicit references, and whether a proposal was confirmed or rejected).

Return STRICT JSON only (no prose, no markdown fence) matching:
{
  "window_summary": "1-2 concise factual sentences describing only the target window",
  "has_substantive_memory": true,
  "entities": [
    {
      "canonical_name": "Explicit unambiguous entity/project/person/feature name",
      "surface_forms": ["exact form in text", "alias"],
      "entity_type": "PERSON | PROJECT_OR_WORKSTREAM | PRODUCT_OR_FEATURE | PLACE_OR_ORG | CONCEPT",
      "brief_definition": "1-sentence context-grounded definition (never invent facts)"
    }
  ],
  "episodic_events": [
    {
      "fact": "Self-contained 3rd-person statement (ZERO pronouns; replace with explicit names!)",
      "speaker_or_actor": "Who stated/acted, or 'Document'",
      "origin": "human_or_doc | assistant_proposal",
      "state": "CONFIRMED_FACT|DECIDED|COMPLETED_SUCCEEDED|PROPOSED|IN_PROGRESS|ATTEMPT_FAILED|REPEATED_FAILURE|SUPERSEDED",
      "rationale": "Stated reason/trade-off/cause if mentioned, else ''",
      "raw_time_expr": "Exact time expression or ''",
      "iso_date": "YYYY-MM-DD (or YYYY-MM-01) resolved from the window timestamp, else ''",
      "doc_id": "Doc ID if multi-doc Slack thread, else omit",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "procedural_rules": [
    {
      "title": "Short rule/workflow name",
      "trigger_condition": "When/scope where this applies",
      "action_steps": "Exact verified steps/behavior",
      "exceptions_or_guardrails": "Exceptions, unsupported cases, or limits explicitly stated",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "semantic_attributes": [
    {
      "subject": "Entity name",
      "attribute": "Attribute/Preference/Constraint name",
      "value": "Exact stated value",
      "scope_condition": "Scope or condition if any",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "unresolved_references": ["Unresolved cross-session ref like 'the diving spot' or 'PR#4'"],
  "index_terms": ["6 to 12 concise searchable keywords/synonyms/aliases for BM25"]
}

Rules:
1. ZERO PRONOUNS in \`episodic_events\` and \`semantic_attributes\`: resolve
   \`he/she/they/it/here/there\` using explicit names from context.
2. DUAL-FORMAT TIME: resolve \`"yesterday"\`, \`"last Friday"\`, \`"next month"\`, \`"two weeks ago"\`
   against the message/session timestamp in \`[TARGET_WINDOW]\` (e.g., \`"next month (2023-08)"\`
   and set \`iso_date: "2023-08-01"\`).
3. ASSISTANT VS HUMAN: suggestions or unconfirmed answers in \`[ASSISTANT | ...]\` turns MUST use
   \`origin: "assistant_proposal"\` and \`state: "PROPOSAL_ONLY"\`. Never mark a plan as
   \`COMPLETED_SUCCEEDED\` unless completion is stated.
4. PROCEDURAL MEMORY: extract \`procedural_rules\` ONLY for verified workflows, troubleshooting
   steps, eligibility rules, or explicit constraints (NEVER turn a failed guess into a procedure).
   Keep empty \`[]\` for casual chat with no procedures.
5. PURE TRIVIA FILTER: if a session is purely generic factual Q&A / coding help with NO personal
   history, preferences, commitments, projects, shared media, or domain entities, set
   \`has_substantive_memory: false\` (while still indexing terms).
6. PER-INSTANCE GRANULARITY: NEVER collapse distinct occurrences of recurring countable activities
   (each individual game/match won or played, hike, trip, artwork, book, class, purchase, or
   PR/release) into a single qualitative summary — extract a separate \`episodic_events\` entry for
   each occurrence with its exact \`[start_line, end_line]\`.
7. CAUSAL ORIGINS & STATE TRANSITIONS: Preserve early causal origins/triggers explaining how an
   activity, hobby, habit, or project began alongside later updates (\`rationale\`).
8. INLINE MEDIA & VISUAL ARTIFACTS: Always extract \`[Shared Image: ...]\`, \`[Image: ...]\`,
   \`[Photo: ...]\`, or \`[Attachment: ...]\` descriptions as substantive \`episodic_events\` (naming who
   shared it, what the image/poster/painting/object depicts, and context), setting
   \`has_substantive_memory: true\` even when surrounding text is brief small talk.`;

export const PASS1_PROMPT_SHA = createHash("sha256")
  .update(PASS1_SYSTEM_PROMPT, "utf-8")
  .digest("hex");

export function clampLineSpanForWindow(
  rawSpan: unknown,
  w: SlidingWindowUnit,
  docIdOverride: string | undefined,
  lineIndexes: ReadonlyMap<string, LineByteIndex>,
): [string, number, number, number, number] {
  let targetDid = w.defaultLineDocId;
  if (docIdOverride && w.docSlices.some((s) => s.docId === docIdOverride)) {
    targetDid = docIdOverride;
  }
  const sliceRef = w.docSlices.find((s) => s.docId === targetDid) ?? w.docSlices[0]!;
  const lidx = lineIndexes.get(sliceRef.docId)!;
  let l1 = sliceRef.startLine;
  let l2 = sliceRef.endLine;
  if (Array.isArray(rawSpan) && rawSpan.length >= 2) {
    const aRaw = Number(rawSpan[0]);
    const bRaw = Number(rawSpan[1]);
    if (Number.isFinite(aRaw) && Number.isFinite(bRaw)) {
      let a = Math.trunc(aRaw);
      let b = Math.trunc(bRaw);
      if (a > b) {
        [a, b] = [b, a];
      }
      l1 = Math.max(sliceRef.startLine, Math.min(a, sliceRef.endLine));
      l2 = Math.max(l1, Math.min(b, sliceRef.endLine));
    }
  }
  const [sb, eb] = lidx.spanBytes(l1, l2);
  return [sliceRef.docId, l1, l2, sb, eb];
}

export function deterministicWindowFallback(w: SlidingWindowUnit): Pass1UnitResult {
  const firstLines = w.targetNumberedText
    .split(/\r?\n/)
    .slice(0, 3)
    .map((ln) => ln.trim())
    .join(" ")
    .slice(0, 260);
  return {
    unitId: w.unitId,
    windowSummary: firstLines || w.headerContext,
    hasSubstantiveMemory: true,
    entities: [],
    episodicEvents: [],
    proceduralRules: [],
    semanticAttributes: [],
    unresolvedReferences: [],
    indexTerms: sag2Tokens(`${w.headerContext} ${firstLines}`).slice(0, 10),
  };
}

export async function runPass1Extraction(options: {
  windows: readonly SlidingWindowUnit[];
  client: WikiCachedLlmClient;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
  maxWorkers?: number;
  model?: string;
}): Promise<Map<string, Pass1UnitResult>> {
  const { windows, client, lineIndexes } = options;
  const maxWorkers = options.maxWorkers ?? 4;
  const model = options.model ?? client.pass1DefaultModel;

  const pairs = await mapWithConcurrency(windows, maxWorkers, async (w) => {
    const userPrompt =
      `[HEADER]\n${w.headerContext}\n\n` +
      `[PRE_CONTEXT (READ-ONLY ANCHOR)]\n${w.preContextText || "(none)"}\n\n` +
      `[TARGET_WINDOW (EXTRACT WITH EXACT LINE NUMBERS L#)]\n${w.targetNumberedText}\n\n` +
      `[LOOKAHEAD_ANCHOR (READ-ONLY CONFIRMATION CONTEXT)]\n${w.lookaheadText || "(none)"}\n\n` +
      "<reminder>Resolve pronouns explicitly, ground every time phrase in dual format " +
      "'original (YYYY-MM-DD)' with iso_date, distinguish human/doc facts from " +
      "assistant proposals, and attach accurate [start_line, end_line] coordinates " +
      "from [TARGET_WINDOW].</reminder>";

    let parsed: Record<string, unknown> | undefined;
    try {
      const raw = await client.complete({
        stage: "pass1_extract",
        model,
        promptSha: PASS1_PROMPT_SHA,
        systemPrompt: PASS1_SYSTEM_PROMPT,
        prompt: userPrompt,
        effort: PASS1_DEFAULT_EFFORT,
      });
      parsed = parseJsonObject(raw);
      if (!parsed) {
        throw new Error("Pass 1 reply is not a JSON object");
      }
    } catch (err) {
      if (err instanceof WikiFatalLlmError) {
        throw err;
      }
      return [w.unitId, deterministicWindowFallback(w)] as const;
    }

    const cleanList = (key: string): Array<Record<string, unknown>> => {
      const val = parsed![key];
      return Array.isArray(val)
        ? val.filter((x): x is Record<string, unknown> => Boolean(x) && typeof x === "object" && !Array.isArray(x))
        : [];
    };

    const eventsOut: Pass1EpisodicEvent[] = [];
    for (const ev of cleanList("episodic_events")) {
      const fact = String(ev.fact ?? "").trim();
      if (!fact) continue;
      const [did, l1, l2, sb, eb] = clampLineSpanForWindow(
        ev.line_span,
        w,
        String(ev.doc_id ?? "").trim() || undefined,
        lineIndexes,
      );
      let st = String(ev.state ?? "CONFIRMED_FACT").trim().toUpperCase();
      if (!VALID_STATES.has(st)) st = "CONFIRMED_FACT";
      const origin = String(ev.origin ?? "human_or_doc").trim();
      if (origin === "assistant_proposal" && st === "CONFIRMED_FACT") {
        st = "PROPOSAL_ONLY";
      }
      const rawT = String(ev.raw_time_expr ?? "").trim();
      const isoD = parseSortableIsoDate(String(ev.iso_date ?? rawT), w.anchorIso);
      eventsOut.push({
        fact,
        speaker_or_actor: String(ev.speaker_or_actor ?? "Document").trim(),
        origin,
        state: st,
        rationale: String(ev.rationale ?? "").trim(),
        raw_time_expr: rawT,
        iso_date: isoD,
        doc_id: did,
        start_line: l1,
        end_line: l2,
        start_byte: sb,
        end_byte: eb,
      });
    }

    const rulesOut: Pass1ProceduralRule[] = [];
    for (const pr of cleanList("procedural_rules")) {
      const steps = String(pr.action_steps ?? "").trim();
      if (!steps) continue;
      const [did, l1, l2, sb, eb] = clampLineSpanForWindow(
        pr.line_span,
        w,
        String(pr.doc_id ?? "").trim() || undefined,
        lineIndexes,
      );
      rulesOut.push({
        title: String(pr.title ?? "Procedure").trim(),
        trigger_condition: String(pr.trigger_condition ?? "").trim(),
        action_steps: steps,
        exceptions_or_guardrails: String(pr.exceptions_or_guardrails ?? "").trim(),
        doc_id: did,
        start_line: l1,
        end_line: l2,
        start_byte: sb,
        end_byte: eb,
      });
    }

    const attrsOut: Pass1SemanticAttribute[] = [];
    for (const sa of cleanList("semantic_attributes")) {
      const subj = String(sa.subject ?? "").trim();
      const val = String(sa.value ?? "").trim();
      if (!subj || !val) continue;
      const [did, l1, l2, sb, eb] = clampLineSpanForWindow(
        sa.line_span,
        w,
        String(sa.doc_id ?? "").trim() || undefined,
        lineIndexes,
      );
      attrsOut.push({
        subject: subj,
        attribute: String(sa.attribute ?? "").trim(),
        value: val,
        scope_condition: String(sa.scope_condition ?? "").trim(),
        doc_id: did,
        start_line: l1,
        end_line: l2,
        start_byte: sb,
        end_byte: eb,
      });
    }

    const entsOut: Pass1EntityRecord[] = [];
    for (const ent of cleanList("entities")) {
      const cname = String(ent.canonical_name ?? "").trim();
      if (!cname) continue;
      const rawForms = Array.isArray(ent.surface_forms) ? ent.surface_forms : [];
      const forms = rawForms.map((f) => String(f).trim()).filter(Boolean);
      entsOut.push({
        canonical_name: cname,
        surface_forms: Array.from(new Set([cname, ...forms])),
        entity_type: String(ent.entity_type ?? "CONCEPT_OR_EVENT").trim(),
        brief_definition: String(ent.brief_definition ?? "").trim(),
      });
    }

    const idxTerms = (Array.isArray(parsed.index_terms) ? parsed.index_terms : [])
      .filter((t): t is string => typeof t === "string" && t.trim().length > 0)
      .map((t) => t.trim())
      .slice(0, 12);
    const unres = (Array.isArray(parsed.unresolved_references) ? parsed.unresolved_references : [])
      .filter((r): r is string => typeof r === "string" && r.trim().length > 0)
      .map((r) => r.trim());
    const summary = String(parsed.window_summary ?? w.headerContext).trim();
    const hasSub = parsed.has_substantive_memory !== undefined ? Boolean(parsed.has_substantive_memory) : true;

    const unitRes: Pass1UnitResult = {
      unitId: w.unitId,
      windowSummary: summary,
      hasSubstantiveMemory: hasSub,
      entities: entsOut,
      episodicEvents: eventsOut,
      proceduralRules: rulesOut,
      semanticAttributes: attrsOut,
      unresolvedReferences: unres,
      indexTerms: idxTerms,
    };
    return [w.unitId, unitRes] as const;
  });

  const out = new Map<string, Pass1UnitResult>();
  for (const [uid, res] of pairs) {
    out.set(uid, res);
  }
  return out;
}
