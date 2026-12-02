/**
 * Pi Retrieval Harness & Piika-Compatible Spatial Search Extension (v1.4)
 *
 * Implements the V0..V5 Feature-Flag Switchboard (`HarnessFeatureFlags`) over:
 * - `@earendil-works/pi-coding-agent@1.3.0` exact lifecycle hooks (`before_agent_start`,
 *   `context`, `context_with_system`, `tool_call`, `turn_end`, `agent_before_settle`, `session_shutdown`)
 * - `castorini/piika@0.3.0` typed tool result contract (`details.retrievedDocids`, `ManagedTempSpillDir`)
 * - UTF-8 byte-exact `ByteExactSpatialStore` + `LocalSpatialZvecBackend` + tamper-proof `ReadReceipt`
 * - `RevocableBeliefLedger` (`VERIFIED -> REOPENED/CONTESTED` cascade) & `GlobalBudgetController`
 */

import { existsSync, mkdirSync, realpathSync, writeFileSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ModelRuntime,
} from "@earendil-works/pi-ai";
import { Type, StringEnum, type Static } from "../../src/contracts/deps.ts";
import {
  ConcurrentSearchRequestSchema,
  EntityWikiCardSchema,
  EvidenceUtilityRoleSchema,
  LocalWindowLogicSchema,
  ProgressiveDisclosureSchema,
  resolveHarnessFeatureFlags,
  SubmitReflectionSchema,
  UpdateSlotGraphSchema,
  type ConcurrentSearchRequest,
  type GlobalBudgetLedger,
  type HarnessFeatureFlags,
  type HarnessStagePreset,
  type LexicalProfileId,
  type PiikaToolResultDetails,
  type ProgressiveDisclosureInput,
  type ReadReceipt,
  type SubmitReflectionInput,
  type UpdateSlotGraph,
} from "../../src/contracts/core-schemas.ts";
import { DEFAULT_MINI_CORPUS_DOCS } from "../../src/fixtures/default-mini-corpus.ts";
import {
  BreakthroughSubagentManager,
  compactContextMessages,
  GlobalBudgetController,
  RevocableBeliefLedger,
  SlotGraphFsmController,
} from "../../src/harness/state-and-compaction.ts";
import {
  LocalSpatialZvecBackend,
  ManagedTempSpillDir,
  type LocalSpatialZvecBackendOptions,
  type M3SearchTraceEvent,
} from "../../src/search/local-spatial-backend.ts";
import {
  ByteExactSpatialStore,
  type SpatialStore,
  type Stage1DocNavigationInfo,
} from "../../src/storage/byte-tree-store.ts";
import {
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
  type CleanContextFinalizerInput,
  type CleanContextFinalizerResult,
  type PreDeliveryEvaluatorCandidate,
  type PreDeliveryEvaluatorInput,
  type PreDeliveryEvaluatorReadExcerpt,
  type PreDeliveryEvaluatorResult,
  type PreDeliveryEvaluatorWikiLead,
} from "../../src/llm/provider-setup.ts";
import {
  buildProportionalVerifiedReadExcerpts,
  validateCleanFinalizerCitations,
} from "../../src/harness/clean-context-excerpts.ts";
import { boundedSlice, type TruncationEvent } from "../../src/harness/bounded-slice.ts";

// ============================================================================
// 1. Tool Schemas (`read_node`, `submit_reflection`, `update_slot_graph`, `dispatch_breakthrough_subagent`)
// ============================================================================

export {
  ProgressiveDisclosureSchema,
  SubmitReflectionSchema,
  UpdateSlotGraphSchema,
  type ProgressiveDisclosureInput,
  type SubmitReflectionInput,
  type UpdateSlotGraph,
};

export const DispatchBreakthroughSubagentSchema = Type.Object({
  lead_description: Type.String({ maxLength: 240 }),
  target_slot_id: Type.String(),
  doc_id: Type.String(),
  section_id: Type.Optional(Type.String()),
  chunk_id: Type.Optional(Type.String()),
});
export type DispatchBreakthroughSubagentInput = Static<typeof DispatchBreakthroughSubagentSchema>;

const bm25ConditionBaseFields = {
  condition_id: Type.Optional(Type.String()),
  strictness_tier: Type.Optional(StringEnum(["STRICT", "MODERATE", "LOOSE_REGEX"] as const)),
  lexical_chunk_query: Type.Optional(Type.String()),
  title_terms: Type.Optional(Type.Array(Type.String())),
  must_not_contain: Type.Optional(Type.Array(Type.String())),
  ripgrep_pattern: Type.Optional(Type.String()),
};

const Bm25ConditionInputSchema = Type.Object({
  ...bm25ConditionBaseFields,
  active_hop_window_logic: Type.Optional(LocalWindowLogicSchema),
});

const Bm25ConditionNoLwInputSchema = Type.Object(bm25ConditionBaseFields);

function makeBm25SearchToolInputSchema(conditionSchema: typeof Bm25ConditionInputSchema | typeof Bm25ConditionNoLwInputSchema) {
  const subQuerySchema = Type.Object({
    qi_id: Type.Optional(Type.String()),
    target_slot_id: Type.Optional(Type.String()),
    qi_text: Type.Optional(Type.String()),
    channel_preference: Type.Optional(StringEnum(["auto", "bm25", "sparse", "hybrid"] as const)),
    conditions: Type.Optional(Type.Array(conditionSchema, { minItems: 1, maxItems: 10 })),
    top_k_per_condition: Type.Optional(Type.Integer({ minimum: 1, maximum: 20 })),
  });
  return Type.Object({
    reason: Type.String({ maxLength: 360 }),
    hard_scope_filter: ConcurrentSearchRequestSchema.properties.hard_scope_filter,
    ranking_boost_terms: ConcurrentSearchRequestSchema.properties.ranking_boost_terms,
    sub_queries: Type.Array(subQuerySchema, { minItems: 1, maxItems: 6 }),
    multi_qi_merge_policy: ConcurrentSearchRequestSchema.properties.multi_qi_merge_policy,
    enable_entity_expansion: ConcurrentSearchRequestSchema.properties.enable_entity_expansion,
    confirmed_facts: Type.Optional(Type.Array(Type.String({ maxLength: 240 }), { maxItems: 10 })),
    missing_gaps: Type.Optional(Type.Array(Type.String({ maxLength: 240 }), { maxItems: 10 })),
    superseded_or_reopened: Type.Optional(
      Type.Array(Type.String({ maxLength: 240 }), { maxItems: 6 }),
    ),
  });
}

export const Bm25SearchToolInputSchema = makeBm25SearchToolInputSchema(Bm25ConditionInputSchema);
export const Bm25SearchToolNoLwInputSchema = makeBm25SearchToolInputSchema(Bm25ConditionNoLwInputSchema);
export type Bm25SearchToolInput = Static<typeof Bm25SearchToolInputSchema>;

const UpdateSlotGraphNodeInputSchema = Type.Object(
  {
    slot_id: Type.String({ minLength: 1 }),
    surface_form: Type.Optional(Type.String()),
    question_template: Type.String({ minLength: 1 }),
    depends_on: Type.Optional(Type.Array(Type.String())),
    expected_type: Type.Optional(Type.String()),
    resolved_entity: Type.Optional(Type.String()),
    status: Type.Optional(StringEnum(["pending", "active", "resolved", "blocked"] as const)),
    evidence_pointers: Type.Optional(Type.Array(Type.String())),
  },
  { additionalProperties: false },
);

const CompactEntityResolutionInputSchema = Type.Object(
  {
    entity_name: Type.String({ minLength: 1 }),
    canonical_id: Type.Optional(Type.String()),
    aliases: Type.Optional(Type.Array(Type.String())),
    evidence_doc_ids: Type.Optional(Type.Array(Type.String())),
    confidence: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
    ambiguity_status: Type.Optional(StringEnum(["resolved", "ambiguous", "unresolved"] as const)),
  },
  { additionalProperties: false },
);

export const UpdateSlotGraphToolInputSchema = Type.Object(
  {
    question: Type.Optional(Type.String()),
    slots: Type.Array(UpdateSlotGraphNodeInputSchema, { minItems: 1, maxItems: 6 }),
    active_slot_id: Type.Optional(Type.String()),
    resolutions: Type.Optional(Type.Array(CompactEntityResolutionInputSchema)),
  },
  { additionalProperties: false },
);
export type UpdateSlotGraphToolInput = Static<typeof UpdateSlotGraphToolInputSchema>;

function normalizeSearchToolInput(
  raw: Bm25SearchToolInput | ConcurrentSearchRequest,
  defaultSlotId?: string,
): ConcurrentSearchRequest {
  const reason = (raw.reason ?? "").trim() || "retrieval";
  const fallbackSlot = defaultSlotId?.trim() || "?q0_root";
  const subQueries = (Array.isArray(raw.sub_queries) ? raw.sub_queries : []).map((sq, sqIdx) => {
    const rawConds = Array.isArray(sq.conditions) && sq.conditions.length > 0 ? sq.conditions : [{}];
    const baseText = (sq.qi_text ?? "").trim() || reason;
    const conditions = rawConds.map((c, cIdx) => ({
      condition_id: (c.condition_id ?? "").trim() || `c_${cIdx}`,
      strictness_tier: c.strictness_tier ?? ("MODERATE" as const),
      lexical_chunk_query: (c.lexical_chunk_query ?? "").trim() || baseText,
      ...(Array.isArray(c.title_terms) && c.title_terms.length > 0 ? { title_terms: c.title_terms } : {}),
      ...(Array.isArray(c.must_not_contain) && c.must_not_contain.length > 0
        ? { must_not_contain: c.must_not_contain }
        : {}),
      ...(c.ripgrep_pattern !== undefined ? { ripgrep_pattern: c.ripgrep_pattern } : {}),
      ...(c.active_hop_window_logic !== undefined
        ? { active_hop_window_logic: c.active_hop_window_logic }
        : {}),
    }));
    const qiText = (sq.qi_text ?? "").trim() || conditions[0]!.lexical_chunk_query || reason;
    return {
      qi_id: (sq.qi_id ?? "").trim() || `qi_${sqIdx}`,
      target_slot_id: (sq.target_slot_id ?? "").trim() || fallbackSlot,
      qi_text: qiText,
      ...(sq.channel_preference !== undefined ? { channel_preference: sq.channel_preference } : {}),
      conditions,
      ...(sq.top_k_per_condition !== undefined ? { top_k_per_condition: sq.top_k_per_condition } : {}),
    };
  });
  return {
    reason,
    ...(raw.hard_scope_filter !== undefined ? { hard_scope_filter: raw.hard_scope_filter } : {}),
    ...(raw.ranking_boost_terms !== undefined ? { ranking_boost_terms: raw.ranking_boost_terms } : {}),
    sub_queries: subQueries,
    ...(raw.multi_qi_merge_policy !== undefined ? { multi_qi_merge_policy: raw.multi_qi_merge_policy } : {}),
    ...(raw.enable_entity_expansion !== undefined
      ? { enable_entity_expansion: raw.enable_entity_expansion }
      : {}),
  };
}

function normalizeUpdateSlotGraphInput(
  raw: UpdateSlotGraphToolInput | UpdateSlotGraph,
): UpdateSlotGraph {
  return {
    ...(raw.question !== undefined ? { question: raw.question } : {}),
    slots: (Array.isArray(raw.slots) ? raw.slots : []).map((slot) => ({
      slot_id: slot.slot_id,
      ...(slot.surface_form !== undefined ? { surface_form: slot.surface_form } : {}),
      question_template: slot.question_template,
      depends_on: Array.isArray(slot.depends_on) ? slot.depends_on : [],
      ...(slot.expected_type !== undefined ? { expected_type: slot.expected_type } : {}),
      ...(slot.resolved_entity !== undefined ? { resolved_entity: slot.resolved_entity } : {}),
      status: slot.status ?? (slot.resolved_entity?.trim() ? ("resolved" as const) : ("pending" as const)),
      ...(slot.evidence_pointers !== undefined ? { evidence_pointers: slot.evidence_pointers } : {}),
    })),
    ...(raw.active_slot_id !== undefined ? { active_slot_id: raw.active_slot_id } : {}),
    ...(Array.isArray(raw.resolutions)
      ? {
          resolutions: raw.resolutions.map((res) => ({
            entity_name: res.entity_name,
            ...(res.canonical_id !== undefined ? { canonical_id: res.canonical_id } : {}),
            aliases: Array.isArray(res.aliases) ? res.aliases : [],
            evidence_doc_ids: Array.isArray(res.evidence_doc_ids) ? res.evidence_doc_ids : [],
            confidence: typeof res.confidence === "number" ? res.confidence : 0.9,
            ambiguity_status: res.ambiguity_status ?? ("resolved" as const),
          })),
        }
      : {}),
  };
}

function normalizeBracketChunkId(rawChunkId: string): string {
  if (rawChunkId.endsWith("::section")) {
    return "section";
  }
  if (rawChunkId.endsWith("::root")) {
    return "root";
  }
  return rawChunkId;
}

function parseBracketBytePointerBody(
  body: string,
): { docId: string; sectionId: string; chunkId: string } | null {
  const parts = body.split(/(?<!:):(?!:)/);
  if (parts.length === 3 && parts[0] && parts[1] && parts[2]) {
    return {
      docId: parts[0],
      sectionId: parts[1],
      chunkId: normalizeBracketChunkId(parts[2]),
    };
  }
  if (parts.length === 2 && parts[0] && parts[1] && parts[1].includes("::")) {
    const idx = parts[1].lastIndexOf("::");
    if (idx > 0) {
      return {
        docId: parts[0],
        sectionId: parts[1].slice(0, idx),
        chunkId: normalizeBracketChunkId(parts[1]),
      };
    }
  }
  if (parts.length === 1 && parts[0]) {
    const firstIdx = parts[0].indexOf("::");
    const lastIdx = parts[0].lastIndexOf("::");
    if (firstIdx > 0 && lastIdx > firstIdx) {
      return {
        docId: parts[0].slice(0, firstIdx),
        sectionId: parts[0].slice(0, lastIdx),
        chunkId: normalizeBracketChunkId(parts[0]),
      };
    }
  }
  return null;
}

function formatSlotGraphRejectionError(err: string): string {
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

// ============================================================================
// 1b. Default Live JEV Semantic Verifier & Deterministic Pre-Checks (M6 / I-09)
// ============================================================================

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

const VERIFIER_ABSTENTION_RE =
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

const PROTECT_Q0_STOPWORDS = new Set([
  "what", "who", "whom", "whose", "which", "where", "when", "why", "how",
  "the", "and", "for", "with", "from", "into", "about", "does", "did",
  "that", "this", "these", "those", "are", "was", "were", "have", "has",
  "had", "can", "could", "will", "would", "should", "current", "date",
]);

function extractQ0ProtectBoostTerms(q0: string): string[] {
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

export const ComputeHelperEventSchema = Type.Object(
  {
    label: Type.String({ minLength: 1 }),
    date: Type.String({ minLength: 1 }),
  },
  { additionalProperties: false },
);

export const ComputeHelperSchema = Type.Object(
  {
    operation: StringEnum(["date_diff", "date_offset", "sort_events", "eval_math"] as const),
    start_date: Type.Optional(Type.String()),
    end_date: Type.Optional(Type.String()),
    unit: Type.Optional(StringEnum(["days", "weeks", "months", "years"] as const)),
    base_date: Type.Optional(Type.String()),
    delta: Type.Optional(Type.Number()),
    events: Type.Optional(Type.Array(ComputeHelperEventSchema, { maxItems: 64 })),
    expression: Type.Optional(Type.String({ maxLength: 256 })),
  },
  { additionalProperties: false },
);
export type ComputeHelperInput = Static<typeof ComputeHelperSchema>;

interface ParsedCalendarDate {
  ok: true;
  year: number;
  month: number;
  day: number;
  utcMs: number;
  isoDate: string;
}

const WEEKDAY_NAMES_UTC = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
] as const;

function toIsoCalendarDate(year: number, month: number, day: number): string {
  const yStr = year < 0 ? `-${String(Math.abs(year)).padStart(4, "0")}` : String(year).padStart(4, "0");
  return `${yStr}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function parseCalendarDateUtc(raw: string | undefined): ParsedCalendarDate | { ok: false; error: string } {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) {
    return { ok: false, error: "Empty date string." };
  }
  const isoMatch = trimmed.match(/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$/);
  if (isoMatch) {
    const year = Number.parseInt(isoMatch[1]!, 10);
    const month = Number.parseInt(isoMatch[2]!, 10);
    const day = Number.parseInt(isoMatch[3]!, 10);
    if (month < 1 || month > 12 || day < 1 || day > 31) {
      return { ok: false, error: `Invalid calendar month/day in '${trimmed}'.` };
    }
    const utcMs = Date.UTC(year, month - 1, day);
    const check = new Date(utcMs);
    if (
      check.getUTCFullYear() !== year ||
      check.getUTCMonth() + 1 !== month ||
      check.getUTCDate() !== day
    ) {
      return { ok: false, error: `Non-existent calendar date '${trimmed}'.` };
    }
    return {
      ok: true,
      year,
      month,
      day,
      utcMs,
      isoDate: toIsoCalendarDate(year, month, day),
    };
  }
  const parsedMs = Date.parse(trimmed);
  if (!Number.isFinite(parsedMs)) {
    return { ok: false, error: `Unparseable date string '${trimmed}'. Use YYYY-MM-DD or Month Day, Year.` };
  }
  const d = new Date(parsedMs);
  const year = d.getUTCFullYear();
  const month = d.getUTCMonth() + 1;
  const day = d.getUTCDate();
  const utcMs = Date.UTC(year, month - 1, day);
  return {
    ok: true,
    year,
    month,
    day,
    utcMs,
    isoDate: toIsoCalendarDate(year, month, day),
  };
}

function daysInUtcMonth(year: number, month1To12: number): number {
  return new Date(Date.UTC(year, month1To12, 0)).getUTCDate();
}

function computeCalendarYmdDiff(
  earlier: ParsedCalendarDate,
  later: ParsedCalendarDate,
): { years: number; months: number; days: number } {
  let years = later.year - earlier.year;
  let months = later.month - earlier.month;
  let days = later.day - earlier.day;
  if (days < 0) {
    months -= 1;
    const prevMonth = later.month === 1 ? 12 : later.month - 1;
    const prevYear = later.month === 1 ? later.year - 1 : later.year;
    days += daysInUtcMonth(prevYear, prevMonth);
  }
  if (months < 0) {
    years -= 1;
    months += 12;
  }
  return { years, months, days };
}

type MathToken =
  | { kind: "num"; value: number }
  | { kind: "id"; value: string }
  | { kind: "op"; value: string };

export function evaluateSafeMathExpression(
  expression: string,
): { ok: true; value: number } | { ok: false; error: string } {
  const src = expression.trim();
  if (!src) {
    return { ok: false, error: "Expression cannot be empty." };
  }
  const tokens: MathToken[] = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i]!;
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    const rest = src.slice(i);
    const numMatch = rest.match(/^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/);
    if (numMatch) {
      const value = Number(numMatch[0]);
      if (!Number.isFinite(value)) {
        return { ok: false, error: `Invalid numeric literal '${numMatch[0]}'.` };
      }
      tokens.push({ kind: "num", value });
      i += numMatch[0].length;
      continue;
    }
    const idMatch = rest.match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (idMatch) {
      tokens.push({ kind: "id", value: idMatch[0].toLowerCase() });
      i += idMatch[0].length;
      continue;
    }
    if ("+-*/%^(),".includes(ch)) {
      tokens.push({ kind: "op", value: ch });
      i += 1;
      continue;
    }
    return { ok: false, error: `Unsupported character '${ch}' in math expression.` };
  }

  let pos = 0;
  const peek = (): MathToken | undefined => tokens[pos];
  const consume = (): MathToken | undefined => tokens[pos++];

  const parseExpr = (): number => {
    let left = parseTerm();
    while (peek()?.kind === "op" && (peek()!.value === "+" || peek()!.value === "-")) {
      const op = consume()!.value;
      const right = parseTerm();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  };

  const parseTerm = (): number => {
    let left = parsePower();
    while (peek()?.kind === "op" && (peek()!.value === "*" || peek()!.value === "/" || peek()!.value === "%")) {
      const op = consume()!.value;
      const right = parsePower();
      if ((op === "/" || op === "%") && right === 0) {
        throw new Error("Division or modulo by zero.");
      }
      left = op === "*" ? left * right : op === "/" ? left / right : left % right;
    }
    return left;
  };

  const parsePower = (): number => {
    const base = parseUnary();
    if (peek()?.kind === "op" && peek()!.value === "^") {
      consume();
      const exp = parsePower();
      return base ** exp;
    }
    return base;
  };

  const parseUnary = (): number => {
    if (peek()?.kind === "op" && (peek()!.value === "+" || peek()!.value === "-")) {
      const op = consume()!.value;
      const val = parseUnary();
      return op === "-" ? -val : val;
    }
    return parsePrimary();
  };

  const parsePrimary = (): number => {
    const tok = peek();
    if (!tok) {
      throw new Error("Unexpected end of expression.");
    }
    if (tok.kind === "num") {
      consume();
      return tok.value;
    }
    if (tok.kind === "id") {
      const name = consume()!.value;
      if (peek()?.kind === "op" && peek()!.value === "(") {
        consume();
        const args: number[] = [];
        if (!(peek()?.kind === "op" && peek()!.value === ")")) {
          args.push(parseExpr());
          while (peek()?.kind === "op" && peek()!.value === ",") {
            consume();
            args.push(parseExpr());
          }
        }
        if (!(peek()?.kind === "op" && peek()!.value === ")")) {
          throw new Error(`Missing closing ')' for function '${name}'.`);
        }
        consume();
        if (name === "abs" && args.length === 1) return Math.abs(args[0]!);
        if (name === "round" && args.length === 1) return Math.round(args[0]!);
        if (name === "floor" && args.length === 1) return Math.floor(args[0]!);
        if (name === "ceil" && args.length === 1) return Math.ceil(args[0]!);
        if (name === "sqrt" && args.length === 1) {
          if (args[0]! < 0) throw new Error("Square root of negative number.");
          return Math.sqrt(args[0]!);
        }
        if (name === "min" && args.length >= 1) return Math.min(...args);
        if (name === "max" && args.length >= 1) return Math.max(...args);
        throw new Error(`Unsupported function '${name}' or wrong argument count (${args.length}).`);
      }
      if (name === "pi") return Math.PI;
      if (name === "e") return Math.E;
      throw new Error(`Unknown identifier '${name}'.`);
    }
    if (tok.kind === "op" && tok.value === "(") {
      consume();
      const val = parseExpr();
      if (!(peek()?.kind === "op" && peek()!.value === ")")) {
        throw new Error("Missing closing ')'.");
      }
      consume();
      return val;
    }
    throw new Error(`Unexpected token '${String(tok.value)}'.`);
  };

  try {
    const val = parseExpr();
    if (pos < tokens.length) {
      return { ok: false, error: `Unexpected trailing token '${String(tokens[pos]!.value)}'.` };
    }
    if (!Number.isFinite(val)) {
      return { ok: false, error: "Result is not a finite number." };
    }
    const cleanVal = Object.is(val, -0) ? 0 : Number(val.toFixed(10));
    return { ok: true, value: cleanVal };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export function executeComputeHelper(input: ComputeHelperInput): {
  ok: boolean;
  text: string;
  details: Record<string, unknown>;
} {
  if (input.operation === "date_diff") {
    const start = parseCalendarDateUtc(input.start_date);
    const end = parseCalendarDateUtc(input.end_date);
    if (!start.ok) return { ok: false, text: `[compute_helper error] start_date: ${start.error}`, details: { ok: false, error: start.error } };
    if (!end.ok) return { ok: false, text: `[compute_helper error] end_date: ${end.error}`, details: { ok: false, error: end.error } };
    const unit = input.unit ?? "days";
    const days = Math.round((end.utcMs - start.utcMs) / 86_400_000);
    const weeks = Number((days / 7).toFixed(4));
    const earlier = start.utcMs <= end.utcMs ? start : end;
    const later = start.utcMs <= end.utcMs ? end : start;
    const sign = start.utcMs <= end.utcMs ? 1 : -1;
    const cal = computeCalendarYmdDiff(earlier, later);
    const approxMonths = Number((days / 30.436875).toFixed(4));
    const approxYears = Number((days / 365.2425).toFixed(4));
    const value =
      unit === "days"
        ? days
        : unit === "weeks"
          ? weeks
          : unit === "months"
            ? sign * (cal.years * 12 + cal.months + Number((cal.days / 30.436875).toFixed(4)))
            : sign * (cal.years + Number(((cal.months * 30.436875 + cal.days) / 365.2425).toFixed(4)));
    const payload = {
      ok: true,
      operation: "date_diff",
      start_date: start.isoDate,
      end_date: end.isoDate,
      unit,
      value: Number(value.toFixed(4)),
      days,
      abs_days: Math.abs(days),
      weeks,
      approximate_months: approxMonths,
      approximate_years: approxYears,
      calendar_breakdown: `${sign < 0 ? "-" : ""}${cal.years}y ${cal.months}m ${cal.days}d`,
    };
    return {
      ok: true,
      text: `[compute_helper date_diff] ${start.isoDate} -> ${end.isoDate}: ${days} days (${Math.abs(days)} abs_days, ${weeks} weeks, calendar=${payload.calendar_breakdown}, unit(${unit})=${payload.value})`,
      details: payload,
    };
  }

  if (input.operation === "date_offset") {
    const base = parseCalendarDateUtc(input.base_date);
    if (!base.ok) return { ok: false, text: `[compute_helper error] base_date: ${base.error}`, details: { ok: false, error: base.error } };
    if (typeof input.delta !== "number" || !Number.isFinite(input.delta)) {
      return { ok: false, text: "[compute_helper error] Numeric delta is required for date_offset.", details: { ok: false } };
    }
    const unit = input.unit ?? "days";
    const intDelta = Math.trunc(input.delta);
    let resultDate: Date;
    if (unit === "days" || unit === "weeks") {
      const addDays = unit === "weeks" ? intDelta * 7 : intDelta;
      resultDate = new Date(base.utcMs + addDays * 86_400_000);
    } else if (unit === "months") {
      const totalMonths = base.year * 12 + (base.month - 1) + intDelta;
      const targetYear = Math.floor(totalMonths / 12);
      const targetMonth = ((totalMonths % 12) + 12) % 12 + 1;
      const clampedDay = Math.min(base.day, daysInUtcMonth(targetYear, targetMonth));
      resultDate = new Date(Date.UTC(targetYear, targetMonth - 1, clampedDay));
    } else {
      const targetYear = base.year + intDelta;
      const clampedDay = Math.min(base.day, daysInUtcMonth(targetYear, base.month));
      resultDate = new Date(Date.UTC(targetYear, base.month - 1, clampedDay));
    }
    const isoDate = toIsoCalendarDate(
      resultDate.getUTCFullYear(),
      resultDate.getUTCMonth() + 1,
      resultDate.getUTCDate(),
    );
    const weekday = WEEKDAY_NAMES_UTC[resultDate.getUTCDay()]!;
    const payload = {
      ok: true,
      operation: "date_offset",
      base_date: base.isoDate,
      delta: intDelta,
      unit,
      result_date: isoDate,
      weekday,
    };
    return {
      ok: true,
      text: `[compute_helper date_offset] ${base.isoDate} + (${intDelta} ${unit}) = ${isoDate} (${weekday})`,
      details: payload,
    };
  }

  if (input.operation === "sort_events") {
    const events = input.events ?? [];
    if (events.length === 0) {
      return { ok: false, text: "[compute_helper error] Non-empty events array is required for sort_events.", details: { ok: false } };
    }
    const parsedRows: Array<{ label: string; rawDate: string; isoDate: string; utcMs: number; idx: number }> = [];
    const errors: string[] = [];
    events.forEach((ev, idx) => {
      const p = parseCalendarDateUtc(ev.date);
      if (!p.ok) {
        errors.push(`event[${idx}] '${ev.label}' (${ev.date}): ${p.error}`);
      } else {
        parsedRows.push({ label: ev.label, rawDate: ev.date, isoDate: p.isoDate, utcMs: p.utcMs, idx });
      }
    });
    if (errors.length > 0) {
      return {
        ok: false,
        text: `[compute_helper error] Invalid dates in sort_events: ${errors.join("; ")}`,
        details: { ok: false, errors },
      };
    }
    const sorted = [...parsedRows].sort((a, b) => (a.utcMs !== b.utcMs ? a.utcMs - b.utcMs : a.idx - b.idx));
    const timelineLines = sorted.map((row, i) => {
      const prev = i > 0 ? sorted[i - 1]! : undefined;
      const gap = prev ? Math.round((row.utcMs - prev.utcMs) / 86_400_000) : 0;
      const gapNote = prev ? ` (+${gap} days from previous)` : "";
      return `${i + 1}. ${row.isoDate} — ${row.label}${gapNote}`;
    });
    return {
      ok: true,
      text: `[compute_helper sort_events | count=${sorted.length}]\n${timelineLines.join("\n")}`,
      details: {
        ok: true,
        operation: "sort_events",
        sorted_events: sorted.map((r) => ({ label: r.label, iso_date: r.isoDate, original_date: r.rawDate })),
      },
    };
  }

  if (input.operation === "eval_math") {
    const res = evaluateSafeMathExpression(input.expression ?? "");
    if (!res.ok) {
      return {
        ok: false,
        text: `[compute_helper error] eval_math: ${res.error}`,
        details: { ok: false, error: res.error },
      };
    }
    return {
      ok: true,
      text: `[compute_helper eval_math] ${input.expression?.trim()} = ${res.value}`,
      details: { ok: true, operation: "eval_math", expression: input.expression?.trim(), value: res.value },
    };
  }

  return { ok: false, text: "[compute_helper error] Unknown operation.", details: { ok: false } };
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

export function buildDistinctTopDocumentsSummary(
  hits: ReadonlyArray<{
    doc_id: string;
    doc_title: string;
    section_id: string;
    chunk_id: string;
    rrf_score: number;
    lexical_score: number;
  }>,
  maxDocs = 8,
  store?: SpatialStore,
): string {
  if (hits.length === 0) return "";
  const seen = new Map<
    string,
    {
      doc_id: string;
      doc_title: string;
      top_section_id: string;
      top_chunk_id: string;
      best_rrf: number;
      best_lex: number;
      chunk_count: number;
    }
  >();
  for (const h of hits) {
    const existing = seen.get(h.doc_id);
    if (!existing) {
      seen.set(h.doc_id, {
        doc_id: h.doc_id,
        doc_title: h.doc_title,
        top_section_id: h.section_id,
        top_chunk_id: h.chunk_id,
        best_rrf: h.rrf_score,
        best_lex: h.lexical_score,
        chunk_count: 1,
      });
    } else {
      existing.chunk_count += 1;
    }
  }
  const rows = [...seen.values()].slice(0, maxDocs);
  const lines = rows.map((r, idx) => {
    const s1 = store?.getDocumentStage1Info?.(r.doc_id);
    const metaHints: string[] = [];
    if (s1?.applicability_scope) metaHints.push(`scope="${s1.applicability_scope.slice(0, 56)}"`);
    if (s1?.summary) metaHints.push(`ai_nav_hint="${s1.summary.slice(0, 96)}"`);
    const metaSuffix = metaHints.length > 0 ? ` | ${metaHints.join(" | ")}` : "";
    return `  ${idx + 1}. doc=${r.doc_id} "${r.doc_title.slice(0, 72)}" | top_section=${r.top_section_id} | matched_chunks=${r.chunk_count}${metaSuffix}`;
  });
  return `[Distinct Top Documents Summary | unique_docs=${seen.size}] (use INSPECT_DOC_CARD for full H1/H2 map)\n${lines.join("\n")}`;
}

function estimateReadNodeReservationBytes(
  action: ProgressiveDisclosureInput["action"] | undefined,
  explicitMaxBytes?: number,
): number {
  if (action === "JEV_SCORE_DOC_SECTIONS") {
    return 0;
  }
  if (action === "INSPECT_DOC_CARD") {
    return Math.min(explicitMaxBytes ?? 550, 1_024);
  }
  if (action === "READ_CHUNK" || action === "READ_PREV_CHUNK" || action === "READ_NEXT_CHUNK") {
    return Math.min(explicitMaxBytes ?? 2_048, 8_192);
  }
  if (action === "READ_SECTION_SELF" || action === "READ_MERGED_NEIGHBORS") {
    return Math.min(explicitMaxBytes ?? 3_200, 8_192);
  }
  return Math.min(explicitMaxBytes ?? 8_192, 8_192);
}

const HIGH_SIGNAL_SECTION_ROLES = new Set([
  "PREREQUISITE",
  "PLAN_OR_BILLING_LIMIT",
  "ABLATION_OR_LIMITATION",
  "DECISION_OR_FEEDBACK",
]);

function matchSectionHighlightRole(
  line: string,
  highlights: ReadonlyArray<{ heading: string; role: string }> | undefined,
): string | undefined {
  if (!highlights || highlights.length === 0) return undefined;
  if (line.includes("(DOCUMENT_ROOT)")) return undefined;
  const lineLower = line.toLowerCase();
  for (const h of highlights) {
    const role = h.role.trim();
    if (!HIGH_SIGNAL_SECTION_ROLES.has(role)) continue;
    const heading = h.heading
      .replace(/^#+\s*/, "")
      .replace(/[:\s]+$/, "")
      .trim()
      .toLowerCase();
    if (heading.length >= 3 && lineLower.includes(heading)) {
      return role;
    }
  }
  return undefined;
}

/**
 * Render a slim navigation-only `Doc -> Section` index + horizontal links.
 * Falls back verbatim to `[SectionTreeWindow Outlines]` when no retrieved doc carries Stage-1 info.
 */
export function buildInducedDocumentSectionMap(params: {
  sectionOutlinesByDoc: Record<string, string[]>;
  hits: ReadonlyArray<{ doc_id: string; doc_title: string; section_id: string }>;
  store: Pick<SpatialStore, "getDocumentStage1Info" | "getDocumentTitle">;
  readDocIds?: ReadonlySet<string>;
  implicitScopeSet?: ReadonlySet<string>;
  maxDocs?: number;
  maxSectionsPerDoc?: number;
}): string {
  const {
    sectionOutlinesByDoc,
    hits,
    store,
    readDocIds,
    implicitScopeSet,
    maxDocs = 3,
    maxSectionsPerDoc = 8,
  } = params;
  const entries = Object.entries(sectionOutlinesByDoc).slice(0, maxDocs);
  if (entries.length === 0) return "";

  const hitSectionsByDoc = new Map<string, Set<string>>();
  const hitDocIds = new Set<string>();
  const titleByDoc = new Map<string, string>();
  for (const h of hits) {
    hitDocIds.add(h.doc_id);
    if (!titleByDoc.has(h.doc_id) && h.doc_title) {
      titleByDoc.set(h.doc_id, h.doc_title);
    }
    let set = hitSectionsByDoc.get(h.doc_id);
    if (!set) {
      set = new Set<string>();
      hitSectionsByDoc.set(h.doc_id, set);
    }
    set.add(h.section_id);
  }

  const stage1ByDoc = new Map<string, Stage1DocNavigationInfo | undefined>();
  let anyStage1 = false;
  for (const [docId] of entries) {
    const info = store.getDocumentStage1Info?.(docId);
    stage1ByDoc.set(docId, info);
    if (info) anyStage1 = true;
  }

  if (!anyStage1) {
    const outlineBlocks = entries
      .map(
        ([docId, lines]) =>
          `  ${docId}:\n${lines.map((l) => `    ${l.replace(/@bytes\[(\d+),(\d+)\)/g, "cite=[bytes=$1..$2]")}`).join("\n")}`,
      )
      .join("\n");
    return outlineBlocks ? `\n[SectionTreeWindow Outlines]\n${outlineBlocks}` : "";
  }

  const blocks: string[] = [];
  for (const [docId, rawLines] of entries) {
    const info = stage1ByDoc.get(docId);
    const docTitle = titleByDoc.get(docId) ?? store.getDocumentTitle?.(docId) ?? docId;
    const hitSecs = hitSectionsByDoc.get(docId);
    const isRead = Boolean(readDocIds?.has(docId));
    const statusSuffix = info?.temporal_or_status ? ` [${info.temporal_or_status}]` : "";
    const threadSuffix = info?.thread_range ? ` [thread:${info.thread_range}]` : "";
    const docLines: string[] = [`  ${docId} "${docTitle}"${statusSuffix}${threadSuffix}`];

    const topicParts = [
      ...(info?.core_entities ?? []),
      ...(info?.explicit_abstractions ?? []),
    ];
    const seenTopics = new Set<string>();
    const topics: string[] = [];
    for (const rawTopic of topicParts) {
      const clean = rawTopic.trim();
      if (!clean) continue;
      const lower = clean.toLowerCase();
      if (seenTopics.has(lower)) continue;
      seenTopics.add(lower);
      topics.push(clean);
      if (topics.length >= 4) break;
    }
    if (topics.length > 0) {
      let topicLine = topics.join(" | ");
      if (topicLine.length > 120) {
        topicLine = `${topicLine.slice(0, 117).trimEnd()}...`;
      }
      docLines.push(`    Topics: ${topicLine}`);
    }

    let rootEndByte = 0;
    if (rawLines.length > 0 && rawLines[0]!.includes("(DOCUMENT_ROOT)")) {
      const rootMatch = /@bytes\[0,(\d+)\)/.exec(rawLines[0]!);
      if (rootMatch?.[1]) {
        rootEndByte = Number.parseInt(rootMatch[1], 10);
      }
    }

    const decorated = rawLines.map((line, idx) => {
      const normalized = line.replace(/@bytes\[(\d+),(\d+)\)/g, "span=$1..$2B");
      const secMatch = /^\[([^\]]+)\]/.exec(normalized);
      const secId = secMatch?.[1] ?? "";
      const isHit = Boolean(secId && hitSecs?.has(secId));
      const role = matchSectionHighlightRole(normalized, info?.section_highlights);
      let suffix = "";
      if (isHit) suffix += " <<HIT>>";
      if (role) suffix += ` [ROLE:${role}]`;
      if (idx === 0 && !isRead && rawLines.length >= 2 && rootEndByte > 0 && rootEndByte <= 8_192) {
        suffix += ` — <=8KB: prefer READ_SECTION_SUBTREE on ${secId || `${docId}::root`}`;
      }
      return {
        idx,
        text: `    ${normalized}${suffix}`,
        priority: idx === 0 || isHit || Boolean(role),
      };
    });

    let selected = decorated;
    if (decorated.length > maxSectionsPerDoc) {
      const keep = new Set<number>();
      for (const item of decorated) {
        if (item.priority) keep.add(item.idx);
      }
      for (const item of decorated) {
        if (keep.size >= maxSectionsPerDoc) break;
        keep.add(item.idx);
      }
      selected = decorated.filter((item) => keep.has(item.idx)).slice(0, maxSectionsPerDoc);
    }
    for (const item of selected) {
      docLines.push(item.text);
    }

    const relatedEdges = (info?.related_docs ?? [])
      .filter(
        (r) =>
          !readDocIds?.has(r.target_doc_id) &&
          !hitDocIds.has(r.target_doc_id) &&
          (!implicitScopeSet || implicitScopeSet.has(r.target_doc_id)),
      )
      .slice(0, 2);
    for (const r of relatedEdges) {
      docLines.push(
        `    -> Global/Thread Link: [${r.target_doc_id}] "${r.target_title}"${r.relation ? ` (${r.relation})` : ""}`,
      );
    }
    blocks.push(docLines.join("\n"));
  }

  return `\n[Induced Document & Section Map | navigation index only — call read_node before citing]\n${blocks.join("\n")}`;
}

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

function readRangeFromStoreReadOnly(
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

function readVerifiedSlicesReadOnly(store: SpatialStore, receipts: readonly ReadReceipt[]): string {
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

function computeReadSliceLineRange(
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

  // Keep only spans backed by an issued ReadReceipt range on that doc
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

    // Verify terminal leaf slot resolved entities are reflected in non-abstaining answer.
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

    // Check unresolved ambiguity on EntityWikiCard / CompactEntityResolution.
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

    // 3b. Multi-digit numbers, currency amounts, and percentages (including glued units e.g. 999999ms)
    for (const match of cleanDraft.matchAll(/(?:\$\d[\d,.]*|\b\d+(?:\.\d+)?%|(?<![a-zA-Z0-9_.])\d{2,}(?:[.,]\d+)*(?![\d.,]))/g)) {
      const rawNum = match[0]!;
      const normNum = rawNum.replace(/[$,%]/g, "").replace(/,/g, "").toLowerCase();
      if (!normNum || compactDigitsPool.includes(normNum)) {
        continue;
      }
      // Allow comma-formatted variants checked against raw pool too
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

    // 3d. Multi-word capitalized proper entities mid-sentence (excluding sentence/bullet starts or newlines)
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

// ============================================================================
// 2. Parameterized Extension Factory & Runtime Handle
// ============================================================================

const SANDBOX_FORBIDDEN_PATH_TOKENS = [
  "agentretrival",
  "snapshots",
  "var/",
  ".env",
  ".jsonl",
  "apikey",
  "api_key",
  "/proc/",
  "/etc/",
  ".sqlite",
  "search_daemon",
  "doc/",
  "agent/",
  "agent_retrieval",
];

function isPathInsideRoot(candidatePath: string, rootPath: string): boolean {
  const rel = relative(rootPath, candidatePath);
  return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

function resolveWithExistingSymlinkAncestor(targetPath: string): string {
  const abs = resolve(targetPath);
  const tailSegments: string[] = [];
  let cursor = abs;
  while (!existsSync(cursor)) {
    const parent = dirname(cursor);
    if (parent === cursor) break;
    tailSegments.unshift(basename(cursor));
    cursor = parent;
  }
  const realBase = existsSync(cursor) ? realpathSync(cursor) : cursor;
  return tailSegments.length > 0 ? join(realBase, ...tailSegments) : realBase;
}

/**
 * Hard filesystem jail for blind-sandbox evaluation sessions (`read` tool).
 * Rejects path escapes (`..`, absolute host paths, symlinks out of sandbox) and forbidden substrings.
 */
export function enforceSandboxReadJail(
  requestedPath: string,
  sandboxRoot: string,
  cwd: string = sandboxRoot,
): { allowed: boolean; reason?: string; resolvedPath?: string } {
  const trimmed = requestedPath.trim();
  if (!trimmed) {
    return {
      allowed: false,
      reason: "[SandboxReadJail] Empty path is not permitted. Use `bm25_search` and `read_node`.",
    };
  }
  const normalizedRaw = trimmed.replaceAll("\\", "/").toLowerCase();
  for (const tok of SANDBOX_FORBIDDEN_PATH_TOKENS) {
    if (normalizedRaw.includes(tok)) {
      return {
        allowed: false,
        reason: "[SandboxReadJail] Access to restricted host/corpus internals is blocked. Use `bm25_search` and `read_node`.",
      };
    }
  }
  const sandboxAbs = resolve(sandboxRoot);
  const sandboxReal = existsSync(sandboxAbs) ? realpathSync(sandboxAbs) : sandboxAbs;
  const candidateAbs = isAbsolute(trimmed) ? resolve(trimmed) : resolve(cwd, trimmed);
  const candidateReal = resolveWithExistingSymlinkAncestor(candidateAbs);

  if (!isPathInsideRoot(candidateAbs, sandboxAbs) || !isPathInsideRoot(candidateReal, sandboxReal)) {
    return {
      allowed: false,
      reason: "[SandboxReadJail] Path escapes the isolated task workspace. Use `bm25_search` and `read_node`.",
    };
  }
  const relInsideSandbox = relative(sandboxReal, candidateReal).replaceAll("\\", "/").toLowerCase();
  for (const tok of SANDBOX_FORBIDDEN_PATH_TOKENS) {
    if (relInsideSandbox.includes(tok)) {
      return {
        allowed: false,
        reason: "[SandboxReadJail] Resolved path targets restricted host files. Use `bm25_search` and `read_node`.",
      };
    }
  }
  return { allowed: true, resolvedPath: candidateReal };
}

export interface SearchTraceRecord {
  turn_index: number;
  reason: string;
  sub_queries: Array<{ qi_id: string; target_slot_id: string; qi_text: string }>;
  hit_doc_ids: string[];
  hit_chunk_ids: string[];
  retrieved_count: number;
  jev_reranked: boolean;
  total_candidates: number;
  layer2_hits: number;
  timing_ms: number;
}

export interface ReadTraceRecord {
  turn_index: number;
  action: ProgressiveDisclosureInput["action"];
  doc_id: string;
  chunk_id?: string;
  section_id?: string;
  receipt_id?: string;
  bytes_read: number;
  found: boolean;
}

export interface LlmTokenTurnRecord {
  turn_index: number;
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  total_tokens: number;
}

export interface HarnessExecutionTelemetry {
  duplicateQueryBlocks: number;
  budgetBlocks: number;
  controllerBlocks: number;
  sandboxReadJailBlocks: number;
  scopeBlocks: number;
  schemaOrPairingErrors: number;
  settleRepairCount: number;
  compactionEvents: number;
  reopenedSlotCount: number;
  slotGraphUpdates?: number;
  blockedSlotAttempts?: number;
  resolvedSlotCount?: number;
  stallNoticeCount?: number;
  maxNoProgressStreak?: number;
  semanticVerifierChecks?: number;
  semanticVerifierRejections?: number;
  preDeliveryEvaluatorChecks?: number;
  preDeliveryEvaluatorRevisions?: number;
  preDeliverySkippedTopRankReasons?: Array<{
    doc_id: string;
    rank?: number;
    verdict: string;
    reason: string;
  }>;
  preDeliveryNonComplianceRetries?: number;
  cleanFinalizerCalls?: number;
  cleanFinalizerAccepted?: number;
  cleanFinalizerRejectedGuard?: number;
  searchBufferReads?: number;
  searchBufferReadPaths?: string[];
  matchedWikiCardsSurfaced?: number;
  queryEntityLedgerCalls?: number;
  toolExecutionErrors: string[];
  searchTraces: SearchTraceRecord[];
  readTraces: ReadTraceRecord[];
  m3SearchTraces: M3SearchTraceEvent[];
  llmTokenTurns: LlmTokenTurnRecord[];
  truncationEvents?: TruncationEvent[];
}

export interface RetrievalHarnessRuntimeHandle {
  readonly flags: HarnessFeatureFlags;
  readonly store: SpatialStore;
  readonly backend: LocalSpatialZvecBackend;
  readonly ledger: RevocableBeliefLedger;
  readonly slotGraph: SlotGraphFsmController;
  readonly budget: GlobalBudgetController;
  readonly spillDir: ManagedTempSpillDir;
  readonly subagentManager: BreakthroughSubagentManager;
  readonly telemetry: HarnessExecutionTelemetry;
  cleanFinalAnswerText?: string;
}

export interface RetrievalHarnessExtensionOptions {
  flags?: HarnessFeatureFlags;
  store?: SpatialStore;
  backend?: LocalSpatialZvecBackend;
  m3Client?: import("../../src/search/search-daemon-client.ts").M3BridgeClient;
  snapshotDir?: string;
  budgetOverrides?: Partial<GlobalBudgetLedger>;
  compactEveryNTurns?: number;
  inlineSearchPreviewHits?: number;
  readBatchSize?: number;
  includeInlineOutlineMap?: boolean;
  blindSandboxRoot?: string;
  implicitDocIdScope?: Set<string> | string[];
  enableSlotGraphFsm?: boolean;
  enableLlmVerifier?: boolean;
  enablePreDeliveryEvaluator?: boolean;
  enableCleanContextFinalizer?: boolean;
  enableProvenanceGuard?: boolean;
  enableLegacyWrapUpBlock?: boolean;
  disableLocalWindow?: boolean;
  answerableOnly?: boolean;
  preDeliveryEvaluatorFn?: (
    input: PreDeliveryEvaluatorInput,
  ) => Promise<PreDeliveryEvaluatorResult> | PreDeliveryEvaluatorResult;
  cleanContextFinalizerFn?: (
    input: CleanContextFinalizerInput,
  ) => Promise<CleanContextFinalizerResult> | CleanContextFinalizerResult;
  jevRuntime?: ModelRuntime;
  jevModel?: ClassifierModel<ClassifierApi>;
  llmClassifyFn?: SemanticClassifierFn;
  backendOptions?: Partial<
    Omit<
      LocalSpatialZvecBackendOptions,
      "m3Client" | "snapshotDir" | "implicitDocIdScope" | "shouldAllowJevRerank" | "onM3SearchTrace"
    >
  >;
  verifierCheckFn?: (params: VerifierCheckParams) =>
    | Promise<{
        ok?: boolean;
        passed?: boolean;
        repairPrompt?: string;
        feedback?: string;
        usedJev?: boolean;
      }>
    | {
        ok?: boolean;
        passed?: boolean;
        repairPrompt?: string;
        feedback?: string;
        usedJev?: boolean;
      };
  onRuntimeCreated?: (handle: RetrievalHarnessRuntimeHandle) => void;
}

export function createRetrievalHarnessExtension(
  options: RetrievalHarnessExtensionOptions = {},
): (pi: ExtensionAPI) => void {
  return function registerRetrievalHarnessExtension(pi: ExtensionAPI): void {
    const envStage = (process.env.PI_RETRIEVAL_STAGE as HarnessStagePreset | undefined) ?? "V1_MVP_SKILL";
    const envLexical =
      (process.env.PI_LEXICAL_PROFILE as LexicalProfileId | undefined) ?? "statistical_bm25_v1";

    const flags =
      options.flags ??
      resolveHarnessFeatureFlags(envStage, {
        lexical_profile: envLexical,
      });

    const store: import("../../src/storage/byte-tree-store.ts").SpatialStore =
      options.store ?? new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);
    if (options.m3Client) {
      const m3Client = options.m3Client;
      store.setJevSectionScorer(async (scorerParams) => {
        const res = await m3Client.jevScoreSections(
          {
            query: scorerParams.query,
            corpus_version: scorerParams.corpus_version,
            sections: scorerParams.sections,
          },
          scorerParams.signal,
        );
        return { mode: res.mode, results: res.results };
      });
    }
    const ledger = new RevocableBeliefLedger();
    const slotGraph = new SlotGraphFsmController();
    const slotGraphEnabled = Boolean(options.enableSlotGraphFsm ?? flags.enable_revocable_controller);
    const enableComputeHelper =
      Boolean(options.enableSlotGraphFsm) ||
      flags.stage_preset === "V4_SELECTIVE_ENHANCEMENTS" ||
      flags.stage_preset === "V5_RSI_EVOLUTION";
    const budget = new GlobalBudgetController(options.budgetOverrides);
    const spillDir = new ManagedTempSpillDir(
      "pi-retrieval-spill-",
      options.blindSandboxRoot ? join(options.blindSandboxRoot, ".spill") : undefined,
    );
    const inlineSearchPreviewHits = Math.max(0, options.inlineSearchPreviewHits ?? 0);
    const readBatchSize =
      options.readBatchSize !== undefined
        ? Math.max(1, Math.trunc(options.readBatchSize))
        : undefined;
    const subagentManager = new BreakthroughSubagentManager(store, budget);
    const compactEveryNTurns = options.compactEveryNTurns ?? 8;
    const implicitScopeSet = options.implicitDocIdScope
      ? new Set(options.implicitDocIdScope)
      : undefined;
    const enableLegacyWrapUpBlock = Boolean(options.enableLegacyWrapUpBlock);
    const computedValuesLog: string[] = [];

    function buildGentleTimeHeadroomNotice(
      remainingMs: number,
      maxWallMs: number,
    ): string | undefined {
      if (enableLegacyWrapUpBlock || !flags.enable_retrieval_skill || maxWallMs < 60_000) {
        return undefined;
      }
      if (remainingMs <= 25_000) {
        return "[Time Notice: <25s remaining — synthesize your complete standalone answer immediately after this result and keep reasoning concise]";
      }
      if (maxWallMs >= 90_000 && remainingMs <= 40_000) {
        const secs = Math.max(25, Math.round(remainingMs / 1000));
        return `[Time Notice: ~${secs}s remaining — finish essential reads now and leave >=25s to write your complete final answer]`;
      }
      return undefined;
    }

    const effectivePreDeliveryEvaluatorFn =
      options.preDeliveryEvaluatorFn ??
      (options.enablePreDeliveryEvaluator ? createPreDeliveryEvaluator() : undefined);

    const effectiveCleanContextFinalizerFn =
      options.cleanContextFinalizerFn ??
      (options.enableCleanContextFinalizer ? createCleanContextFinalizer() : undefined);

    const effectiveVerifierCheckFn =
      options.verifierCheckFn ??
      (options.enableLlmVerifier || options.llmClassifyFn
        ? createDefaultJevSemanticVerifier({
            enableLlmVerifier: Boolean(options.enableLlmVerifier || options.llmClassifyFn),
            jevRuntime: options.jevRuntime,
            jevModel: options.jevModel,
            llmClassifyFn: options.llmClassifyFn,
            computedValues: computedValuesLog,
          })
        : undefined);

    const telemetry: HarnessExecutionTelemetry = {
      duplicateQueryBlocks: 0,
      budgetBlocks: 0,
      controllerBlocks: 0,
      sandboxReadJailBlocks: 0,
      scopeBlocks: 0,
      schemaOrPairingErrors: 0,
      settleRepairCount: 0,
      compactionEvents: 0,
      reopenedSlotCount: 0,
      slotGraphUpdates: 0,
      blockedSlotAttempts: 0,
      resolvedSlotCount: 0,
      stallNoticeCount: 0,
      maxNoProgressStreak: 0,
      semanticVerifierChecks: 0,
      semanticVerifierRejections: 0,
      preDeliveryEvaluatorChecks: 0,
      preDeliveryEvaluatorRevisions: 0,
      cleanFinalizerCalls: 0,
      cleanFinalizerAccepted: 0,
      cleanFinalizerRejectedGuard: 0,
      searchBufferReads: 0,
      searchBufferReadPaths: [],
      matchedWikiCardsSurfaced: 0,
      queryEntityLedgerCalls: 0,
      toolExecutionErrors: [],
      searchTraces: [],
      readTraces: [],
      m3SearchTraces: [],
      llmTokenTurns: [],
      truncationEvents: [],
    };
    const recordTruncation = (ev: TruncationEvent): void => {
      if (!telemetry.truncationEvents) telemetry.truncationEvents = [];
      if (telemetry.truncationEvents.length < 64) {
        telemetry.truncationEvents.push(ev);
      }
    };

    let initialQuestionText: string | undefined;
    const disableLocalWindow = Boolean(
      options.disableLocalWindow ?? options.backendOptions?.disableLocalWindow,
    );

    const backend =
      options.backend ??
      new LocalSpatialZvecBackend(store, {
        lexicalProfile: flags.lexical_profile,
        ...options.backendOptions,
        disableLocalWindow,
        m3Client: options.m3Client,
        snapshotDir: options.snapshotDir,
        implicitDocIdScope: implicitScopeSet,
        originalQueryResolver:
          options.backendOptions?.originalQueryResolver ??
          (() => options.backendOptions?.originalQuery ?? initialQuestionText ?? (ledger.evolvedQ0 || undefined)),
        shouldAllowJevRerank: () => budget.canRunJev(),
        onM3SearchTrace: (trace) => {
          telemetry.m3SearchTraces.push(trace);
        },
      });

    const executedSearchFingerprints = new Set<string>();
    const groundedSearchPreviewSnippets: string[] = [];
    let searchBatchSeq = 0;
    let readsSinceLastSearch = 0;
    let searchesWithoutSlotAdvance = 0;
    let lastKnownResolvedSlots = 0;
    let zeroGainReadsCount = 0;
    let zeroGainReadBytes = 0;
    const rewardedSlotIds = new Set<string>();
    const seenSlotPointers = new Set<string>();
    let settleRepairAttempts = 0;
    let jevVerifierRepairAttempts = 0;
    let preAbstentionUnreadGuardAttempts = 0;
    let answerableOnlyNoAbstainAttempts = 0;
    let preDeliveryEvalAttempts = 0;
    let cleanFinalizerAttempts = 0;
    const answerableOnly = Boolean(options.answerableOnly);
    let pdeNonComplianceRetries = 0;
    let pendingPdeCompliance: {
      readCount: number;
      searchCount: number;
      ledgerCount: number;
      targetDocIds: string[];
    } | null = null;
    let prevSearchCapitalizedEntities = new Set<string>();
    let zeroPrimaryReceiptWarned = false;
    let inFlightSearchCalls = 0;
    let inFlightReadBytes = 0;
    let inFlightJevCalls = 0;
    const surfacedCandidatesMap = new Map<
      string,
      { doc_id: string; title: string; best_rank: number; nav_hint?: string; preview_snippet?: string }
    >();
    const surfacedWikiLeadsMap = new Map<
      string,
      { doc_id: string; title: string; wiki_type: string; linked_doc_ids: string[]; preview: string }
    >();

    function resolveScopedDocAccess(rawDocId: string): {
      allowed: boolean;
      effectiveDocId: string;
      stage1Info: Stage1DocNavigationInfo | undefined;
      countAsScopeViolation: boolean;
    } {
      let effectiveDocId = rawDocId;
      let stage1Info = store.getDocumentStage1Info?.(effectiveDocId);
      const wikiAliasMatch = /^wiki_(entity|disambig|issue|episodic)__(.+)$/.exec(rawDocId);
      if (wikiAliasMatch && !stage1Info) {
        const canonical = `wiki_${wikiAliasMatch[1]}::${wikiAliasMatch[2]}`;
        const canonicalInfo = store.getDocumentStage1Info?.(canonical);
        if (canonicalInfo) {
          effectiveDocId = canonical;
          stage1Info = canonicalInfo;
        }
      }
      const isWikiLike =
        stage1Info?.doc_kind === "wiki_card" || effectiveDocId.startsWith("wiki_");
      if (!implicitScopeSet || implicitScopeSet.has(effectiveDocId)) {
        return {
          allowed: true,
          effectiveDocId,
          stage1Info,
          countAsScopeViolation: false,
        };
      }
      const linkedIds = stage1Info?.linked_doc_ids ?? [];
      const isScopedWikiCard =
        stage1Info?.doc_kind === "wiki_card" &&
        linkedIds.length > 0 &&
        linkedIds.every((linkedId) => implicitScopeSet.has(linkedId));
      if (isScopedWikiCard) {
        return {
          allowed: true,
          effectiveDocId,
          stage1Info,
          countAsScopeViolation: false,
        };
      }
      return {
        allowed: false,
        effectiveDocId,
        stage1Info,
        countAsScopeViolation: !isWikiLike,
      };
    }

    function isChunkSpanLoadedInContext(
      docId: string,
      byteRange: readonly [number, number],
    ): boolean {
      const [start, end] = byteRange;
      const spanLen = end - start;
      if (spanLen <= 0) return false;
      for (const rec of store.getIssuedReceipts()) {
        if (rec.doc_id !== docId || rec.read_scope === "DOC_INSPECT_CARD") continue;
        let overlap = 0;
        for (const [rs, re] of rec.actual_read_ranges) {
          const lo = Math.max(start, rs);
          const hi = Math.min(end, re);
          if (hi > lo) overlap += hi - lo;
        }
        if (overlap / spanLen >= 0.85) return true;
      }
      return false;
    }

    function computeEvalStyleNoProgressStreak(): number {
      const readTurns = new Set<number>(telemetry.readTraces.map((r) => r.turn_index));
      const seenHitDocs = new Set<string>();
      let currentNoProgress = 0;
      for (const st of telemetry.searchTraces) {
        let newlyFound = 0;
        for (const did of st.hit_doc_ids) {
          if (!seenHitDocs.has(did)) {
            seenHitDocs.add(did);
            newlyFound += 1;
          }
        }
        const readNearby = readTurns.has(st.turn_index) || readTurns.has(st.turn_index + 1);
        if (newlyFound === 0 && !readNearby) {
          currentNoProgress += 1;
        } else {
          currentNoProgress = 0;
        }
      }
      return currentNoProgress;
    }

    function extractBoxedValueInline(text: string): { hasBoxed: boolean; value: string; outsideText: string } {
      const m = /\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}/.exec(text);
      if (!m) {
        return { hasBoxed: false, value: "", outsideText: text };
      }
      return {
        hasBoxed: true,
        value: (m[1] ?? "").trim(),
        outsideText: `${text.slice(0, m.index)} ${text.slice(m.index + m[0].length)}`.trim(),
      };
    }

    const handle: RetrievalHarnessRuntimeHandle = {
      flags,
      store,
      backend,
      ledger,
      slotGraph,
      budget,
      spillDir,
      subagentManager,
      telemetry,
    };
    options.onRuntimeCreated?.(handle);

    function renderLiveLedgerSection(): string {
      const snap = ledger.computeProgressSnapshot();
      const slotSummary = ledger
        .getAllSlots()
        .map(
          (s) =>
            `  - ${s.slot_id} [${s.status} v${s.revision_version}]: ${JSON.stringify(s.k_candidate_values)}`,
        )
        .join("\n");
      const fsmSlots = slotGraph.getSlots();
      const fsmSummary = fsmSlots
        .map(
          (s) =>
            `  - ${s.slot_id} [${s.status}] deps=${JSON.stringify(s.depends_on)}` +
            (s.resolved_entity ? ` resolved=${JSON.stringify(s.resolved_entity)}` : ""),
        )
        .join("\n");
      const resolvedHopChain = fsmSlots.some((s) => s.depends_on.length > 0 || Boolean(s.resolved_entity))
        ? fsmSlots
            .map(
              (s) =>
                `  - ${s.slot_id} (${s.status}) <- [${s.depends_on.join(", ")}] : "${s.question_template.slice(0, 96)}" => ${s.resolved_entity ? `"${s.resolved_entity}"` : "(unresolved)"}`,
            )
            .join("\n")
        : "";
      const resolutionSummary = slotGraph
        .getResolutions()
        .map(
          (r) =>
            `  - ${r.entity_name} [${r.ambiguity_status}] aliases=${JSON.stringify(r.aliases)} docs=${JSON.stringify(r.evidence_doc_ids)}`,
        )
        .join("\n");

      return [
        `<harness-live-ledger stage="${flags.stage_preset}" corpus="${store.corpusVersion}" lexical="${flags.lexical_profile}">`,
        `- Original Q0: ${ledger.originalQ0 || "(pending)"}`,
        `- Evolved Q0': ${ledger.evolvedQ0 || "(same as Q0)"}`,
        `- Non-Monotonic Progress: ${snap.verified_slots}/${snap.total_slots} verified (${(snap.non_monotonic_coverage_ratio * 100).toFixed(1)}%), reopened_or_contested=${snap.reopened_or_contested_slots}`,
        `- Budget: ${budget.formatCompactStatus()}`,
        ...(slotSummary ? [`- Active Slots:\n${slotSummary}`] : []),
        ...(fsmSummary
          ? [
              `- SlotGraph FSM (active=${slotGraph.getActiveSlotId() ?? "none"}, ready=${JSON.stringify(slotGraph.getReadySlotIds())}):\n${fsmSummary}`,
            ]
          : []),
        ...(resolvedHopChain ? [`- [Resolved Hop Chain]:\n${resolvedHopChain}`] : []),
        ...(resolutionSummary ? [`- EntityWikiCard Resolutions:\n${resolutionSummary}`] : []),
        `</harness-live-ledger>`,
      ].join("\n");
    }

    // ------------------------------------------------------------------------
    // Hook 1: before_agent_start — Fires ONCE before a run starts
    // ------------------------------------------------------------------------
    pi.on("before_agent_start", async (event) => {
      if (event.messageType === "user" && event.prompt) {
        if (!initialQuestionText) {
          initialQuestionText = event.prompt;
        }
        ledger.initializeQuestion(event.prompt);
        slotGraph.recordQuestion(event.prompt);
      }
      settleRepairAttempts = 0;
      jevVerifierRepairAttempts = 0;
      preAbstentionUnreadGuardAttempts = 0;
      answerableOnlyNoAbstainAttempts = 0;
      preDeliveryEvalAttempts = 0;
      pdeNonComplianceRetries = 0;
      pendingPdeCompliance = null;
      prevSearchCapitalizedEntities = new Set<string>();
      zeroPrimaryReceiptWarned = false;
      computedValuesLog.length = 0;
      surfacedCandidatesMap.clear();
      surfacedWikiLeadsMap.clear();
      inFlightSearchCalls = 0;
      inFlightReadBytes = 0;
      inFlightJevCalls = 0;
      readsSinceLastSearch = 0;
      searchesWithoutSlotAdvance = 0;
      lastKnownResolvedSlots = 0;
      groundedSearchPreviewSnippets.length = 0;

      // V0_BARE_TOOLS keeps system prompt strictly minimal (I/O contract only, zero retrieval heuristics or skills)
      if (flags.stage_preset === "V0_BARE_TOOLS") {
        const bareHeader = [
          `\n\n# [Minimal Corpus I/O Contract]`,
          `- Stage: V0_BARE_TOOLS | Corpus Snapshot: ${store.corpusVersion} | Active Tools: read, bm25_search, read_node`,
          `- Grounding & Output: Search and read document nodes before answering. Preserve any requested concise format (e.g. \\boxed{...}). If the corpus lacks supporting evidence, state that the information is not found.`,
        ].join("\n");
        return {
          systemPrompt: `${event.systemPrompt}${bareHeader}`,
        };
      }

      const header = [
        `\n\n# [Retrieval Harness Environment]`,
        `- Active Stage: ${flags.stage_preset} | Corpus Snapshot: ${store.corpusVersion} | Lexical Profile: ${flags.lexical_profile}`,
        ...(flags.enable_revocable_controller
          ? [
              `- Persistent State File: workspace/investigation_state.md`,
              `- Controller Discipline: Decompose multi-hop dependencies with \`update_slot_graph\` (upstream \`depends_on\` slots must be \`resolved\` before activating downstream hops), read evidence via \`read_node\` for ReadReceipts, and call \`submit_reflection\` when recording doc utility roles or triggering \`REOPEN_ON_COUNTER_EVIDENCE\`.`,
            ]
          : []),
        ...(slotGraphEnabled
          ? [
              `- Multi-Hop SlotGraph Protocol: When Q0 involves >=2 hops, bridge unknowns ("the X of the Y..."), or comparisons, call \`update_slot_graph\` IN PARALLEL with your Turn-1 \`bm25_search\` to declare \`slots\` (\`slot_id\`, \`question_template\`, \`depends_on\`, \`status: "active"|"pending"\`). Advance upstream slots to \`status: "resolved"\` (with \`resolved_entity\` and ReadReceipt \`evidence_pointers\`) after \`read_node\` before searching downstream \`depends_on\` slots. Downstream \`bm25_search\` sub-queries may use \`{slot_id}\` placeholders or \`depends_on\` inheritance to inject resolved upstream entities automatically.`,
            ]
          : []),
        ...(inlineSearchPreviewHits === 0
          ? [
              `- Pure File-Based Progressive Disclosure (grep -> read -> read_node): \`bm25_search\` writes all matched Entity Wiki / Disambiguation navigation leads (Section 1) and Distinct Candidate Documents Overview + ranked raw hits #1..N with BM25/KWIC \`PreviewWindow\` snippets (Section 2) to \`search_results/srch_<N>.md\` and returns a compact file manifest with exact line ranges. Call \`read(path="search_results/srch_<N>.md", offset=1, limit=180)\` (paginating further if \`total_lines > 180\`) to inspect Wiki leads and candidate docs. When Section 1 lists a relevant \`wiki_entity::*\` / \`wiki_disambig::*\` card, call \`read_node(doc_id="wiki_...", action="READ_SECTION_SUBTREE")\` for its full timeline and source pointers, and ALWAYS call \`read_node(...)\` on Rank #1 plus ALL relevant distinct sessions/threads/articles (following \`next=...\` on Slack/session replies) for authoritative \`ReadReceipt\` citations.`,
            ]
          : [
              `- Inline Compact Batch Preview & ${readBatchSize === 1 ? "Sequential" : "Batch"} Read (Overrides \`AGENTS.md\` srch_N manifest rule): \`bm25_search\` ALREADY returns Section 1 Entity Wiki leads AND Top-${inlineSearchPreviewHits} deduplicated distinct-doc compact \`Preview\` cards directly inline in its output — do NOT call \`read(search_results/srch_<N>.md)\` for ranks #1..#${inlineSearchPreviewHits}. Jointly inspect all inline candidates first, verify relevant \`wiki_*\` timelines via \`read_node\`, and ${
                readBatchSize === 1
                  ? "read relevant primary docs sequentially via `read_node` (1 doc per turn)"
                  : `issue parallel \`read_node\` calls in a SINGLE batch turn (up to ${readBatchSize ?? 8} distinct docs per batch)`
              } to verify Rank #1 plus ALL complementary/multi-event candidates; before skipping Rank #1..#5 or any \`[SAME_TITLE ...]\` sibling while reading lower ranks, verify its preview rules it out rather than skipping on title wording alone (or include it in the batch); inspect overflow ranks >#${inlineSearchPreviewHits} via the appended title index or \`read(path="search_results/srch_<N>.md", offset=..., limit=180)\`.`,
            ]),
        `- Search Schema Reminder: Every \`bm25_search\` sub-query requires \`qi_id\`, \`target_slot_id\`, \`qi_text\`, and \`conditions: [{ condition_id, strictness_tier: "MODERATE"|"STRICT"|"LOOSE_REGEX", lexical_chunk_query }]\` (and optional \`ripgrep_pattern\`, \`active_hop_window_logic\`, \`channel_preference: "auto"|"bm25"|"sparse"|"hybrid"\`). Optionally pass \`confirmed_facts\`, \`missing_gaps\`, and \`superseded_or_reopened\` on \`bm25_search\` to track verified findings and temporal updates cleanly without extra turns.`,
        slotGraphEnabled
          ? `- Citation, Abstention & Minor-Premise Rule: Cite ONLY \`read_node\`-verified intervals (\`[doc_id:section_id:chunk_id@start-end]\` or \`cite=[doc_id#chunk_id | bytes=start..end]\`). If a bridge document is missing, an event belongs only to another speaker/artifact, or a requested UI control does not exist, put explicit abstention inside \`\\boxed{Insufficient evidence}\` (NEVER fill broken hops from world memory!). Conversely, if the core event and entity ARE verified in primary text with only a minor date/phrasing discrepancy in Q0, put the verified factual answer in \`\\boxed{...}\` and note the exact corpus date/detail outside.`
          : `- Citation, Pre-Delivery Rubric Check & Adaptive Synthesis: Cite verified primary documents using \`[doc_id#Lstart-Lend]\` (copied from \`doc_cite=[...]\` in \`read_node\`, optionally alongside \`rcpt_...\`). Before settling, run a brief Pre-Delivery Rubric Check: (1) confirm exact speaker/owner/UI-container/date identity (never attribute Speaker B's action/item to Q0's Speaker A, and NEVER bypass an unidentifiable intermediate defining hop via a surface entity name given in Q0); (2) trace 3-4 hop chains across downstream searches without stopping after <=2 searches while budget allows, trust grounded corpus functional equivalence & persona likelihood so deduced answers commit cleanly in plain \`\\boxed{...}\` (or plain \`\\boxed{Insufficient evidence}\` with an ASCII space, never \`\\boxed{Insufficient\\ evidence}\`); (3) include ALL distinct verified items/practices and full compound reasons on plural or Why questions, and match depth to \`Q0\` (complete guides vs crisp factoid spans).`,
        ...(enableComputeHelper
          ? [
              `- Deterministic Calculations: Anchor relative time phrases ("next month", "last Friday", "a week ago") to the source document's header timestamp and use \`compute_helper\` (\`date_diff\`, \`date_offset\`, \`sort_events\`, \`eval_math\`) for ALL date arithmetic, chronological ordering, counting, and math calculations instead of mental math.`,
            ]
          : []),
      ].join("\n");

      return {
        systemPrompt: `${event.systemPrompt}${header}`,
      };
    });

    // ------------------------------------------------------------------------
    // Hook 2: context — Fires BEFORE EACH LLM CALL (messages without system)
    // Preserves 1:1 toolCall/toolResult pairs, folds materialized skills, prunes IRRELEVANT
    // ------------------------------------------------------------------------
    pi.on("context", async (event) => {
      const enableEvidencePruning = flags.enable_jev_compaction && ledger.turnCount >= compactEveryNTurns;
      const enableSearchBufferFolding =
        (inlineSearchPreviewHits === 0 && ledger.turnCount >= compactEveryNTurns) ||
        (inlineSearchPreviewHits > 0 && telemetry.searchTraces.length >= 2);
      if (!enableEvidencePruning && !enableSearchBufferFolding && ledger.getMaterializedSkills().size === 0) {
        return;
      }
      const compacted = compactContextMessages(event.messages, ledger, {
        preserveRecentMessages: 6,
        enableJevPruning: enableEvidencePruning,
        enableSearchFolding: enableSearchBufferFolding,
        enableSkillFolding: true,
      });
      let anyChanged = false;
      let nonReadChanged = false;
      for (let idx = 0; idx < compacted.length; idx += 1) {
        if (compacted[idx] !== event.messages[idx]) {
          anyChanged = true;
          const origToolName = (event.messages[idx] as { toolName?: string } | undefined)?.toolName;
          if (origToolName !== "read" && origToolName !== "bm25_search") {
            nonReadChanged = true;
          }
        }
      }
      if (!anyChanged) {
        return;
      }
      if (enableEvidencePruning && nonReadChanged) {
        telemetry.compactionEvents += 1;
      }
      return { messages: compacted };
    });

    // ------------------------------------------------------------------------
    // Hook 3: context_with_system — Fires BEFORE EACH LLM CALL (with system)
    // Refreshes named `sections.harness_live_ledger` on leading SystemMessage!
    // ------------------------------------------------------------------------
    pi.on("context_with_system", async (event) => {
      if (!flags.enable_revocable_controller || event.messages.length === 0) {
        return;
      }
      const first = event.messages[0] as {
        role?: string;
        sections?: Record<string, string | null>;
      };
      if (first?.role !== "system") {
        return;
      }
      const updatedFirst = {
        ...first,
        sections: {
          ...(first.sections ?? {}),
          harness_live_ledger: renderLiveLedgerSection(),
        },
      };
      return {
        messages: [updatedFirst as (typeof event.messages)[number], ...event.messages.slice(1)],
      };
    });

    // ------------------------------------------------------------------------
    // Hook 4: tool_call — Unified GlobalBudgetGate FIRST, then V2+ Controller Gate
    // ------------------------------------------------------------------------
    pi.on("tool_call", async (event, ctx) => {
      if (event.toolName === "read" && options.blindSandboxRoot) {
        const requestedPath = String((event.input as { path?: unknown } | undefined)?.path ?? "");
        const jail = enforceSandboxReadJail(requestedPath, options.blindSandboxRoot, ctx.cwd);
        if (!jail.allowed) {
          telemetry.sandboxReadJailBlocks += 1;
          return {
            block: true,
            reason: jail.reason ?? "[SandboxReadJail] Path outside task workspace.",
          };
        }
      }

      const readInput =
        event.toolName === "read_node"
          ? (event.input as Partial<ProgressiveDisclosureInput>)
          : undefined;
      if (event.toolName === "read_node" && readInput?.doc_id) {
        const scopedAccess = resolveScopedDocAccess(readInput.doc_id);
        if (!scopedAccess.allowed) {
          if (scopedAccess.countAsScopeViolation) {
            telemetry.scopeBlocks += 1;
            return {
              block: true,
              reason: `[ScopeGate] doc_id "${scopedAccess.effectiveDocId}" is outside the current task scope.`,
            };
          }
          return {
            block: true,
            reason: `[Navigation Notice] Auxiliary card "${scopedAccess.effectiveDocId}" does not link to any document in the current scope; search or read primary documents directly.`,
          };
        }
      }

      if (event.toolName === "bm25_search") {
        const curNoProgressStreak = computeEvalStyleNoProgressStreak();
        if (curNoProgressStreak + inFlightSearchCalls >= 5 && readsSinceLastSearch === 0) {
          telemetry.controllerBlocks += 1;
          return {
            block: true,
            reason:
              "[Search Saturation Stop-Loss] 5 consecutive searches discovered no new documents. Review search_results/srch_*.md, read an unread candidate via read_node, or conclude/abstain explicitly from verified ReadReceipts.",
          };
        }
      }

      const isJevSectionScore = readInput?.action === "JEV_SCORE_DOC_SECTIONS";
      const estimatedBytes =
        event.toolName === "read_node"
          ? estimateReadNodeReservationBytes(readInput?.action, readInput?.max_bytes)
          : undefined;

      // 1. Unified GlobalBudgetGate applies to ALL tools (`read_node` included!), with in-flight reservations
      const budgetDecision = budget.checkToolGate(event.toolName, {
        estimatedReadBytes: estimatedBytes,
        signal: ctx.signal,
      });
      if (!budgetDecision.allowed) {
        telemetry.budgetBlocks += 1;
        return {
          block: true,
          reason: `${budgetDecision.reason ?? "[GlobalBudgetGate] Budget exhausted."} CRITICAL: Do NOT call any more tools; immediately write your final grounded answer (or explicit abstention) using only ReadReceipts already collected.`,
        };
      }
      budget.refreshWallClock();
      const remainingWallMs = budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
      if (enableLegacyWrapUpBlock) {
        const wrapUpThresholdMs = budget.ledger.max_wall_clock_ms >= 150_000 ? 58_000 : 42_000;
        const isWrapUpGatedTool =
          event.toolName === "bm25_search" ||
          event.toolName === "read_node" ||
          event.toolName === "read" ||
          event.toolName === "update_slot_graph" ||
          event.toolName === "submit_reflection" ||
          event.toolName === "compute_helper" ||
          event.toolName === "dispatch_breakthrough_subagent";
        if (
          flags.enable_retrieval_skill &&
          budget.ledger.max_wall_clock_ms >= 90_000 &&
          isWrapUpGatedTool &&
          ((remainingWallMs <= wrapUpThresholdMs && store.getIssuedReceipts().length >= 1) ||
            remainingWallMs <= 36_000)
        ) {
          telemetry.budgetBlocks += 1;
          return {
            block: true,
            reason: `[WrapUpGuard] Only ${Math.max(0, Math.round(remainingWallMs / 1000))}s of wall-clock budget remain and ${store.getIssuedReceipts().length} ReadReceipt(s) are already verified. CRITICAL: Do NOT call any more tools; immediately write your complete standalone grounded answer (or explicit abstention if a required fact/premise is missing) using only ReadReceipts already collected.`,
          };
        }
      } else if (
        flags.enable_retrieval_skill &&
        budget.ledger.max_wall_clock_ms >= 60_000 &&
        remainingWallMs <= 25_000 &&
        event.toolName === "bm25_search" &&
        store.getIssuedReceipts().length >= 1
      ) {
        telemetry.budgetBlocks += 1;
        return {
          block: true,
          reason:
            "[Gentle Wrap-Up (<25s remaining)] Less than 25s remain and verified ReadReceipts are already collected. Skip starting new searches; finish any essential quick read/compute_helper or write your complete standalone grounded answer now (keep reasoning concise so your answer completes within budget).",
        };
      } else if (
        flags.enable_retrieval_skill &&
        budget.ledger.max_wall_clock_ms >= 90_000 &&
        remainingWallMs <= 14_000 &&
        (event.toolName === "read_node" || event.toolName === "read") &&
        store.getIssuedReceipts().length >= 6
      ) {
        telemetry.budgetBlocks += 1;
        return {
          block: true,
          reason:
            `[Emergency Synthesis Floor (<14s remaining)] Only ${Math.max(0, Math.round(remainingWallMs / 1000))}s remain and ${store.getIssuedReceipts().length} ReadReceipts are already verified. Stop reading additional nodes and write your complete standalone grounded answer immediately so your output is not cut off.`,
        };
      }
      if (
        event.toolName === "bm25_search" &&
        budget.ledger.used_search_calls + inFlightSearchCalls >= budget.ledger.max_search_calls
      ) {
        telemetry.budgetBlocks += 1;
        return {
          block: true,
          reason: `[GlobalBudgetGate] Search call budget exhausted (${budget.ledger.used_search_calls}/${budget.ledger.max_search_calls}, inFlight=${inFlightSearchCalls}). CRITICAL: Do NOT call any more tools; immediately write your final grounded answer (or explicit abstention) using only ReadReceipts already collected.`,
        };
      }
      if (isJevSectionScore && budget.ledger.used_jev_calls + inFlightJevCalls >= budget.ledger.max_jev_calls) {
        telemetry.budgetBlocks += 1;
        return {
          block: true,
          reason: "[GlobalBudgetGate] JEV call budget exhausted before JEV_SCORE_DOC_SECTIONS. CRITICAL: Do NOT call any more tools; immediately write your final grounded answer using only ReadReceipts already collected.",
        };
      }
      if (
        event.toolName === "read_node" &&
        !isJevSectionScore &&
        budget.ledger.used_read_bytes + inFlightReadBytes + (estimatedBytes ?? 512) > budget.ledger.max_read_bytes
      ) {
        telemetry.budgetBlocks += 1;
        return {
          block: true,
          reason: `[GlobalBudgetGate] Read-byte budget exhausted (${budget.ledger.used_read_bytes}/${budget.ledger.max_read_bytes}, inFlight=${inFlightReadBytes}). CRITICAL: Do NOT call any more tools; immediately write your final grounded answer using only ReadReceipts already collected.`,
        };
      }

      // 2. Reflection Fast-Path: `read_node` NEVER blocks on reflection gate!
      if (event.toolName === "read") {
        const requestedPath = String((event.input as { path?: unknown } | undefined)?.path ?? "");
        if (requestedPath.includes("srch_") || requestedPath.includes("search_results/")) {
          telemetry.searchBufferReads = (telemetry.searchBufferReads ?? 0) + 1;
          telemetry.searchBufferReadPaths ??= [];
          telemetry.searchBufferReadPaths.push(requestedPath);
        }
      }
      if (event.toolName !== "bm25_search") {
        return;
      }

      const rawNormalizedInput = normalizeSearchToolInput(
        event.input as Bm25SearchToolInput,
        slotGraph.getActiveSlotId() ?? "?q0_root",
      );
      const input = substituteSlotChainInSearchRequest(rawNormalizedInput, slotGraph.getSlots()).request;

      // 3. Zero-Token SlotGraph FSM gate: blocks searches targeting blocked downstream slots
      //    and blocks genuine infinite stall loops (>= 5 consecutive zero-progress searches),
      //    without forcing expensive mid-hop reflection on diverse search bursts.
      if (slotGraphEnabled) {
        const checkedSlots = new Set<string>();
        let blockedResult: { reason?: string; blocked_by_slot?: boolean } | undefined;
        for (const sq of input.sub_queries) {
          const targetSlot = sq.target_slot_id?.trim();
          if (targetSlot && !checkedSlots.has(targetSlot)) {
            checkedSlots.add(targetSlot);
            const gate = slotGraph.checkSearchAllowed(targetSlot);
            if (!gate.allowed) {
              blockedResult = gate;
              break;
            }
          }
        }
        if (!blockedResult && checkedSlots.size === 0) {
          const stallGate = slotGraph.checkSearchAllowed();
          if (!stallGate.allowed) {
            blockedResult = stallGate;
          }
        }
        if (blockedResult) {
          if (blockedResult.blocked_by_slot) {
            telemetry.blockedSlotAttempts = slotGraph.getStats().blocked_slot_attempts;
          }
          telemetry.controllerBlocks += 1;
          return {
            block: true,
            reason: blockedResult.reason,
          };
        }

        // Empirical Stop-Loss Gate: after >=4 searches with zero SlotGraph resolution advance
        // (and >=2 ReadReceipts already inspected), 5th search recovery rate is ~0%: halt search & settle/abstain.
        if (
          slotGraph.getTotalSlotCount() > 0 &&
          searchesWithoutSlotAdvance >= 4 &&
          store.getIssuedReceipts().length >= 2 &&
          slotGraph.getResolvedSlotCount() <= lastKnownResolvedSlots
        ) {
          telemetry.controllerBlocks += 1;
          return {
            block: true,
            reason:
              `[Controller Stop-Loss Gate] ${searchesWithoutSlotAdvance} consecutive searches yielded zero new SlotGraph resolutions after inspecting ${store.getIssuedReceipts().length} ReadReceipts. Stop searching and finalize immediately: answer strictly from verified ReadReceipts or abstain explicitly if a required fact/qualifier is absent.`,
          };
        }

        // Opt-in legacy neuro-symbolic provenance guard (disabled by default in W14 M3)
        if (options.enableProvenanceGuard) {
          const queryTextsForProv = input.sub_queries.flatMap((sq) => [
            sq.qi_text,
            ...sq.conditions.map((c) => c.lexical_chunk_query),
          ]);
          const provGate = slotGraph.checkSearchQueryProvenance(
            queryTextsForProv,
            groundedSearchPreviewSnippets.join("\n"),
          );
          if (!provGate.allowed) {
            telemetry.controllerBlocks += 1;
            return {
              block: true,
              reason: provGate.reason,
            };
          }
        }
      }

      // 4. Query deduplication (includes slot revision versions so REOPENED slots are NEVER blocked!)
      const slotRevisionStamp = input.sub_queries
        .map((sq) => `${sq.target_slot_id}@v${ledger.getSlot(sq.target_slot_id)?.revision_version ?? 0}`)
        .join("|");
      const fingerprint = JSON.stringify({
        rev: slotRevisionStamp,
        scope: input.hard_scope_filter ?? null,
        q: input.sub_queries.map((sq) => ({
          qi: sq.qi_text.trim().toLowerCase(),
          conds: sq.conditions.map((c) => ({
            lex: c.lexical_chunk_query.trim().toLowerCase(),
            rg: c.ripgrep_pattern ?? "",
            win: c.active_hop_window_logic ?? null,
          })),
        })),
      });

      if (executedSearchFingerprints.has(fingerprint)) {
        telemetry.duplicateQueryBlocks += 1;
        return {
          block: true,
          reason:
            "[Harness Deduplication Gate] Exact same sub-queries and conditions were already executed under the current slot revision. Inspect returned candidates via `read_node` or pivot terms/entities.",
        };
      }
      executedSearchFingerprints.add(fingerprint);
    });

    // ------------------------------------------------------------------------
    // Hook 5: turn_end — Track token usage & periodic state checkpoint
    // ------------------------------------------------------------------------
    pi.on("turn_end", async (event, ctx) => {
      ledger.turnCount += 1;
      const msg = event.message as
        | {
            role?: string;
            usage?: {
              input?: number;
              output?: number;
              cacheRead?: number;
              cacheWrite?: number;
              totalTokens?: number;
            };
          }
        | undefined;
      if (msg?.role === "assistant" && msg.usage) {
        const inputRaw = msg.usage.input ?? 0;
        const cacheRead = msg.usage.cacheRead ?? 0;
        const cacheWrite = msg.usage.cacheWrite ?? 0;
        const output = msg.usage.output ?? 0;
        const chargedInput = inputRaw + cacheRead;
        budget.recordLlmTokens(chargedInput, output);
        telemetry.llmTokenTurns.push({
          turn_index: event.turnIndex,
          input: inputRaw,
          output,
          cache_read: cacheRead,
          cache_write: cacheWrite,
          total_tokens: msg.usage.totalTokens ?? chargedInput + output,
        });
      }

      const usage = ctx.getContextUsage();
      const tokenCount = usage?.tokens ?? 0;

      if (
        flags.enable_revocable_controller &&
        (ledger.turnCount % compactEveryNTurns === 0 || tokenCount > 80_000)
      ) {
        const savedPath = ledger.persistMarkdown(ctx.cwd);
        pi.appendEntry("retrieval-state-checkpoint", {
          turnCount: ledger.turnCount,
          evolvedQ0: ledger.evolvedQ0,
          savedPath,
        });
      }
    });

    // ------------------------------------------------------------------------
    // Hook 6: agent_before_settle — V3+ Lightweight Citation / Receipt Verifier
    // ------------------------------------------------------------------------
    pi.on("agent_before_settle", async (event) => {
      const citationOnlyFinalPass = settleRepairAttempts === 2;
      if (
        (!flags.enable_lightweight_verifier && !flags.enable_revocable_controller) ||
        event.outcome !== "completed" ||
        settleRepairAttempts >= 3 ||
        (citationOnlyFinalPass && !flags.enable_lightweight_verifier)
      ) {
        return;
      }

      const msgs = event.context.contextMessages;
      const lastMsg = msgs.length > 0 ? msgs[msgs.length - 1] : undefined;
      if (!lastMsg || (lastMsg as { role?: string }).role !== "assistant") {
        return;
      }
      const contentArr = (lastMsg as { content?: Array<{ type: string; text?: string }> }).content ?? [];
      const assistantText = contentArr
        .filter((b) => b.type === "text" && b.text)
        .map((b) => b.text!)
        .join("\n");

      const standaloneRule =
        "CRITICAL: Your next response COMPLETELY REPLACES your previous draft — output the COMPLETE standalone final answer preserving every verified step/detail (NEVER output a short confirmation or justification note).";
      const buildRepair = (customType: string, content: string) => {
        settleRepairAttempts += 1;
        telemetry.settleRepairCount += 1;
        return {
          entries: [
            {
              type: "custom_message" as const,
              customType,
              display: false,
              content: `${content}\n\n${standaloneRule}`,
            },
          ],
          continue: true,
        };
      };

      // Reject empty output or unfinished mid-thought verification notes (silent mid-thought settlement)
      const trimmedDraft = assistantText.trim();
      const isUnfinishedProceduralStub =
        trimmedDraft.length < 320 &&
        !/\\boxed\{/.test(trimmedDraft) &&
        /\b(?:let me (?:check|verify|re-verify|inspect|read|search|look|confirm)|before (?:concluding|answering|finalizing)|i will now (?:check|verify|read|search))\b/i.test(
          trimmedDraft,
        );
      if ((!citationOnlyFinalPass || trimmedDraft.length === 0) && (trimmedDraft.length === 0 || isUnfinishedProceduralStub)) {
        return buildRepair(
          "verifier-empty-or-unfinished-draft",
          "[Completion Guard] Your turn ended without a standalone final answer (empty output or mid-thought verification note). Do NOT leave a procedural note — write the COMPLETE final grounded answer now (including \\boxed{...} when requested, or explicit abstention if corpus evidence is absent).",
        );
      }

      const abstentionRe =
        /\b(insufficient(?:\\?\s+|_)evidence|unanswerable|cannot(?:\\?\s+|_)be(?:\\?\s+|_)(?:determined|answered)|not\s+enough\s+information|no\s+(?:relevant\s+)?(?:information|evidence)\s+found|do\s+not\s+contain)\b/i;

      budget.refreshWallClock();
      const settleRemainingMs = budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
      if (
        !citationOnlyFinalPass &&
        settleRepairAttempts === 0 &&
        settleRemainingMs > 12_000 &&
        /\\boxed\{[^}]*?(?:Insufficient\\\s+evidence|Cannot\\\s+be\\\s+determined)/i.test(assistantText)
      ) {
        return buildRepair(
          "verifier-escaped-abstention-box",
          "[Format Guard] Do NOT use TeX backslash-space (`\\ `) inside `\\boxed{...}` (e.g. `\\boxed{Insufficient\\ evidence}`). Immediately re-output your complete standalone final answer using plain `\\boxed{Insufficient evidence}` with a normal ASCII space.",
        );
      }
      if (
        !citationOnlyFinalPass &&
        settleRepairAttempts === 0 &&
        settleRemainingMs > 12_000 &&
        /\\boxed\{[^}]*(?:\\text\{|\\\$)/.test(assistantText)
      ) {
        return buildRepair(
          "verifier-tex-wrapper-in-box",
          "[Format Guard] Do NOT use LaTeX wrappers (`\\text{...}`, `\\$`) inside `\\boxed{...}`. Re-output your complete standalone final answer with ONLY the minimal plain-text verbatim answer inside `\\boxed{...}` (no parenthetical glosses or TeX commands) and keep citations/explanation outside `\\boxed{...}`.",
        );
      }
      if (
        !citationOnlyFinalPass &&
        settleRepairAttempts === 0 &&
        settleRemainingMs > 12_000 &&
        answerableOnly &&
        !/\\boxed\{[^}]+\}/.test(assistantText) &&
        !abstentionRe.test(assistantText)
      ) {
        return buildRepair(
          "verifier-missing-boxed-answer",
          "[Format Guard] This Answerable-Only QA task requires the exact minimal verbatim answer span inside `\\boxed{answer}` with concise explanation and `[doc_id#Lstart-Lend]` citations outside `\\boxed{...}`. Re-output your complete standalone final answer with `\\boxed{...}` now.",
        );
      }
      const lateSettleBypassMs = enableLegacyWrapUpBlock ? 38_000 : 28_000;
      if (
        budget.ledger.max_wall_clock_ms >= 90_000 &&
        settleRemainingMs <= lateSettleBypassMs &&
        trimmedDraft.length > 0 &&
        (telemetry.searchTraces.length > 0 || telemetry.readTraces.length > 0)
      ) {
        return;
      }

      // Layer 1 (runs first when verifier enabled): receipt & canonical byte-pointer authenticity
      if (flags.enable_lightweight_verifier) {
        const citedReceipts = [...assistantText.matchAll(/\brcpt_[a-f0-9]{12}\b/g)].map((m) => m[0]);
        const invalidReceipts = citedReceipts.filter((rid) => !store.verifyReceipt(rid).valid);
        const issuedReceipts = store.getIssuedReceipts();
        const findCoveringReceiptForSpan = (
          hintBody: string,
          startByte: number,
          endByte: number,
        ): ReadReceipt | undefined => {
          if (!(endByte > startByte && startByte >= 0)) return undefined;
          const docPrefixMatch = /^([^:]+)(?:::|:)/.exec(hintBody);
          const hintedDoc = docPrefixMatch?.[1]?.trim();
          const hasHintedDocReceipts = Boolean(
            hintedDoc && issuedReceipts.some((r) => r.doc_id === hintedDoc),
          );
          const matching = issuedReceipts.filter((rec) => {
            if (hasHintedDocReceipts && rec.doc_id !== hintedDoc) return false;
            return rec.actual_read_ranges.some(([s, e]) => startByte >= s && endByte <= e);
          });
          if (matching.length === 0) return undefined;
          const secTail = /(?:^|::|:)([A-Za-z0-9_.-]+)$/.exec(hintBody)?.[1];
          if (secTail) {
            const exactSec = matching.find(
              (rec) => rec.section_id === secTail || rec.section_id?.endsWith(`::${secTail}`),
            );
            if (exactSec) return exactSec;
          }
          const uniqueDocs = new Set(matching.map((r) => r.doc_id));
          if (uniqueDocs.size === 1) return matching[0];
          return undefined;
        };

        const invalidPointers: string[] = [];
        let alreadyCoveredCount = 0;
        for (const m of assistantText.matchAll(/\[([^[\]\s@]+?)@(\d+)-(\d+)\]/g)) {
          const rawPtr = m[0];
          const body = m[1] ?? "";
          const startByte = Number.parseInt(m[2] ?? "", 10);
          const endByte = Number.parseInt(m[3] ?? "", 10);
          const parsedPtr = parseBracketBytePointerBody(body);
          if (!parsedPtr) {
            const cov = findCoveringReceiptForSpan(body, startByte, endByte);
            if (cov) {
              alreadyCoveredCount += 1;
              const canonSec = cov.section_id ?? `${cov.doc_id}::root`;
              invalidPointers.push(
                `${rawPtr} (non-canonical pointer format, ALREADY covered by ${cov.receipt_id}: rewrite directly as [${cov.doc_id}:${canonSec}:section@${startByte}-${endByte}] — do NOT call read_node again)`,
              );
            } else {
              invalidPointers.push(
                `${rawPtr} (malformed pointer: expected [doc_id:section_id:chunk_id@start-end])`,
              );
            }
            continue;
          }
          const check = store.verifyByteCitationPointer({
            doc_id: parsedPtr.docId,
            section_id: parsedPtr.sectionId,
            chunk_id: parsedPtr.chunkId,
            start_byte: startByte,
            end_byte: endByte,
          });
          if (!check.valid) {
            const cov = findCoveringReceiptForSpan(
              `${parsedPtr.docId}::${parsedPtr.sectionId}`,
              startByte,
              endByte,
            );
            if (cov) {
              alreadyCoveredCount += 1;
              const canonSec = cov.section_id ?? `${cov.doc_id}::root`;
              invalidPointers.push(
                `${rawPtr} (chunk/section mismatch, ALREADY covered by ${cov.receipt_id}: rewrite directly as [${cov.doc_id}:${canonSec}:section@${startByte}-${endByte}] — do NOT call read_node again)`,
              );
            } else {
              invalidPointers.push(`${rawPtr} (${check.reason ?? "unverified"})`);
            }
          }
        }
        for (const m of assistantText.matchAll(/\[([^[\]#|\s]+?)#([^|\]]+?)\|\s*bytes=(\d+)\.\.(\d+)\]/g)) {
          const rawPtr = m[0];
          const docId = (m[1] ?? "").trim();
          const chunkId = (m[2] ?? "").trim();
          const startByte = Number.parseInt(m[3] ?? "", 10);
          const endByte = Number.parseInt(m[4] ?? "", 10);
          const matchingReceipts = issuedReceipts.filter(
            (rec) =>
              rec.doc_id === docId &&
              rec.actual_read_ranges.some(([s, e]) => startByte >= s && endByte <= e && endByte > startByte),
          );
          const docRec = (
            store as {
              getDocument?: (id: string) => { chunks?: Array<{ chunk: { chunk_id: string } }> } | undefined;
            }
          ).getDocument?.(docId);
          const chunkKnown =
            !docRec || !docRec.chunks || docRec.chunks.some((c) => c.chunk.chunk_id === chunkId);
          if (matchingReceipts.length === 0 || !chunkKnown) {
            invalidPointers.push(
              `${rawPtr} (${matchingReceipts.length === 0 ? "unread byte range: no ReadReceipt covers this interval" : `unknown chunk '${chunkId}' in '${docId}'`})`,
            );
          }
        }
        for (const m of assistantText.matchAll(/@bytes\[([^[\]:\s]+):(\d+)-(\d+)\]/g)) {
          const rawPtr = m[0];
          const docId = (m[1] ?? "").trim();
          const startByte = Number.parseInt(m[2] ?? "", 10);
          const endByte = Number.parseInt(m[3] ?? "", 10);
          const coveredByReceipt = issuedReceipts.some(
            (rec) =>
              rec.doc_id === docId &&
              rec.actual_read_ranges.some(([s, e]) => startByte >= s && endByte <= e && endByte > startByte),
          );
          if (!coveredByReceipt) {
            invalidPointers.push(
              `${rawPtr} (unverified byte citation pointer: no ReadReceipt covers this @bytes interval)`,
            );
          }
        }
        for (const m of assistantText.matchAll(/\[([^[\]\s@]+?)@bytes\[(\d+),\s*(\d+)[\])]\s*\]/g)) {
          const rawPtr = m[0];
          const body = m[1] ?? "";
          const startByte = Number.parseInt(m[2] ?? "", 10);
          const endByte = Number.parseInt(m[3] ?? "", 10);
          const parsedPtr = parseBracketBytePointerBody(body);
          if (!parsedPtr) {
            invalidPointers.push(
              `${rawPtr} (malformed @bytes[...] pointer: expected [doc_id:section_id:chunk_id@start-end])`,
            );
            continue;
          }
          const check = store.verifyByteCitationPointer({
            doc_id: parsedPtr.docId,
            section_id: parsedPtr.sectionId,
            chunk_id: parsedPtr.chunkId,
            start_byte: startByte,
            end_byte: endByte,
          });
          if (check.valid) {
            alreadyCoveredCount += 1;
          }
          invalidPointers.push(
            check.valid
              ? `${rawPtr} (non-canonical @bytes[...] syntax: rewrite as [${parsedPtr.docId}:${parsedPtr.sectionId}:${parsedPtr.chunkId}@${startByte}-${endByte}])`
              : `${rawPtr} (${check.reason ?? "unverified"} and non-canonical @bytes[...] syntax)`,
          );
        }
        let hasBytePointerFailure = invalidPointers.length > 0;
        for (const m of assistantText.matchAll(/\[([A-Za-z0-9_./:-]+)#L(\d+)(?:-L?(\d+))?\]/g)) {
          const rawPtr = m[0]!;
          const docId = (m[1] ?? "").trim();
          if (!docId || docId.startsWith("srch_") || docId.includes("search_results/")) {
            continue;
          }
          const hasReceipt = issuedReceipts.some((rec) => rec.doc_id === docId);
          if (!hasReceipt) {
            invalidPointers.push(
              `${rawPtr} (unread document '${docId}': call read_node on '${docId}' before citing line ranges)`,
            );
          }
        }

        if (invalidReceipts.length > 0 || invalidPointers.length > 0) {
          const problems: string[] = [];
          if (invalidReceipts.length > 0) {
            problems.push(`unverified ReadReceipt ID(s): ${invalidReceipts.join(", ")}`);
          }
          if (invalidPointers.length > 0) {
            problems.push(
              `unverified ${hasBytePointerFailure ? "byte " : ""}citation pointer(s): ${invalidPointers.join("; ")}`,
            );
          }
          const allAlreadyCovered =
            invalidReceipts.length === 0 && alreadyCoveredCount === invalidPointers.length;
          const guidanceFormat = slotGraphEnabled
            ? "Call `read_node` to obtain genuine ReadReceipts covering the unread byte intervals (using the exact `cite=[doc_id:section_id:chunk_id@start-end]` emitted by `read_node`, or remove unverified byte pointers) before settling."
            : "Call `read_node` on the cited document(s) to obtain genuine ReadReceipts (`doc_cite=[doc_id#Lstart-Lend]`) or remove unverified citation brackets before settling.";
          const actionGuidance = allAlreadyCovered
            ? "Do NOT call `read_node` or `bm25_search` again — every byte range above is ALREADY covered by an issued ReadReceipt. Replace each pointer verbatim with the canonical `[doc_id:section_id:section@start-end]` shown above."
            : citationOnlyFinalPass
              ? "CRITICAL (final citation pass): Do NOT search further; remove any unverified citation brackets/unsupported claims or cite ONLY ranges already covered by your existing ReadReceipts."
              : guidanceFormat;
          return buildRepair(
            "verifier-receipt-repair",
            `[Verifier Gate] Your draft cited ${problems.join(" and ")}. ${actionGuidance}`,
          );
        }
      }

      if (citationOnlyFinalPass) {
        return;
      }

      // Zero-retrieval guard (controller and/or verifier stages)
      if (telemetry.searchTraces.length === 0 && telemetry.readTraces.length === 0) {
        return buildRepair(
          "zero-retrieval-guard",
          "[Retrieval Guard] Your draft answered with zero retrieval tool calls. Call `bm25_search` and `read_node` on corpus evidence before settling.",
        );
      }

      if (!flags.enable_lightweight_verifier) {
        return;
      }

      // Non-abstaining zero-receipt guard after search (navigation wiki_cards do not substitute for primary docs)
      const issuedAllReceipts = store.getIssuedReceipts();
      const primaryIssuedReceipts = issuedAllReceipts.filter(
        (rec) => store.getDocumentStage1Info?.(rec.doc_id)?.doc_kind !== "wiki_card",
      );
      if (
        !zeroPrimaryReceiptWarned &&
        telemetry.searchTraces.length > 0 &&
        primaryIssuedReceipts.length === 0 &&
        !abstentionRe.test(assistantText)
      ) {
        zeroPrimaryReceiptWarned = true;
        return buildRepair(
          "verifier-receipt-repair",
          issuedAllReceipts.length > 0
            ? "[Verifier Gate] You only hold navigation wiki_card ReadReceipt(s). Read the linked primary source document(s) via `read_node` before settling factual claims."
            : "[Verifier Gate] Your draft makes factual claims after searching without any verified ReadReceipt from `read_node`. Call `read_node` on supporting hit(s) before settling, or explicitly state if evidence is insufficient.",
        );
      }

      if (slotGraphEnabled) {
        const fsmSlots = slotGraph.getSlots();
        const slotById = new Map(fsmSlots.map((s) => [s.slot_id, s]));
        const unresolvedDependentHops = fsmSlots.filter((s) => {
          if (s.status === "blocked") return true;
          if (s.depends_on.length === 0 || s.status === "resolved") return false;
          return (
            s.status === "active" ||
            s.depends_on.some((depId) => {
              const dep = slotById.get(depId);
              return !dep || dep.status !== "resolved";
            })
          );
        });
        const unresolvedHopAbstainRe =
          /\b(cannot|unable|insufficient|unverified|missing|not enough evidence|unanswerable|inconclusive|cannot determine|unknown|abstain|blocked|unresolved)\b/i;
        const boxedCheck = extractBoxedValueInline(assistantText);
        const unresolvedNonAbstainBoxed =
          boxedCheck.hasBoxed && boxedCheck.value && !unresolvedHopAbstainRe.test(boxedCheck.value);
        if (unresolvedDependentHops.length > 0 && (!unresolvedHopAbstainRe.test(assistantText) || unresolvedNonAbstainBoxed)) {
          return buildRepair(
            "unresolved_hop_abstention_guard",
            `[Unresolved-Hop Guard] Dependent SlotGraph hop(s) remain blocked or unresolved (${unresolvedDependentHops.map((s) => `${s.slot_id}[${s.status}]`).join(", ")}). Either retrieve primary evidence and resolve the remaining hops via \`update_slot_graph\`, OR explicitly abstain (including inside \`\\boxed{Insufficient evidence}\`) rather than guessing an ungrounded answer.`,
          );
        }
      }

      // Layer 2a: Reopened or contested BeliefSlot resolution / caveat check
      const unresolvedReopened = ledger
        .getAllSlots()
        .filter((s) => s.status === "REOPENED" || s.status === "CONTESTED");
      const reopenCaveatRe =
        /\b(retract|supersed|revok|updat|contest|conflict|insufficient|unverified|replaced|formerly|previously)\w*/i;
      if (unresolvedReopened.length > 0 && !reopenCaveatRe.test(assistantText)) {
        return buildRepair(
          "verifier-reopen-repair",
          `[Verifier Gate] BeliefSlot(s) ${unresolvedReopened.map((s) => s.slot_id).join(", ")} remain REOPENED/CONTESTED due to counter-evidence. Verify replacement facts via \`read_node\` + \`submit_reflection\` or explicitly state the supersession/conflict before settling.`,
        );
      }

      // Layer 2b: Optional or default JEV semantic/NLI verifier (skip if <55s remain on long runs to avoid timeout aborts)
      budget.refreshWallClock();
      const remainingEndWallMs = budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
      if (
        effectiveVerifierCheckFn &&
        jevVerifierRepairAttempts < 1 &&
        (budget.ledger.max_wall_clock_ms < 90_000 || remainingEndWallMs > 55_000)
      ) {
        telemetry.semanticVerifierChecks = (telemetry.semanticVerifierChecks ?? 0) + 1;
        const issuedReceipts = store.getIssuedReceipts();
        const citedDocIds = new Set<string>();
        for (const rec of issuedReceipts) {
          if (assistantText.includes(rec.doc_id) || assistantText.includes(rec.receipt_id)) {
            citedDocIds.add(rec.doc_id);
          }
        }
        const vCheck = await effectiveVerifierCheckFn({
          draftText: assistantText,
          receipts: issuedReceipts,
          store,
          ledger,
          budget,
          slotGraph,
          question: initialQuestionText ?? ledger.originalQ0,
          capturedEvidenceText: slotGraph.getPrioritizedReadEvidence(citedDocIds, 32_000),
        });
        if (vCheck.usedJev) {
          budget.recordJevCall();
        }
        const isOk = vCheck.ok ?? vCheck.passed ?? true;
        if (!isOk) {
          jevVerifierRepairAttempts += 1;
          telemetry.semanticVerifierRejections = (telemetry.semanticVerifierRejections ?? 0) + 1;
          const repairMsg =
            vCheck.repairPrompt ??
            vCheck.feedback ??
            "Draft contradicted read evidence; re-verify slices before settling.";
          return buildRepair(
            "verifier-nli-repair",
            `[Verifier Gate] ${repairMsg}`,
          );
        }
      }

      budget.refreshWallClock();
      const evalRemainingMs = budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
      const draftIsAbstention = abstentionRe.test(assistantText);

      // Layer 2b.5: Pre-Abstention Unread Top-5 Guard (read high-ranked primary hits before concluding insufficient evidence)
      if (
        draftIsAbstention &&
        preAbstentionUnreadGuardAttempts < 1 &&
        settleRepairAttempts < 2 &&
        (budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 25_000) &&
        telemetry.searchTraces.length > 0
      ) {
        const readDocIdsForGuard = new Set<string>([
          ...store.getIssuedReceipts().map((r) => r.doc_id),
          ...telemetry.readTraces.filter((rt) => rt.found).map((rt) => rt.doc_id),
        ]);
        const unreadTop5 = [...surfacedCandidatesMap.values()]
          .filter((c) => c.best_rank <= 5 && !readDocIdsForGuard.has(c.doc_id))
          .sort((a, b) => a.best_rank - b.best_rank)
          .slice(0, 5);
        if (unreadTop5.length > 0) {
          preAbstentionUnreadGuardAttempts += 1;
          const unreadList = unreadTop5
            .map((c) => `  - #${c.best_rank} doc=${c.doc_id} "${c.title}"`)
            .join("\n");
          return buildRepair(
            "pre-abstention-unread-top5",
            `[Pre-Abstention Unread Guard] Before concluding Insufficient evidence, high-ranked surfaced candidate document(s) remain unread via \`read_node\`:\n${unreadList}\nCall \`read_node\` in parallel on the relevant unread Top-5 document(s) above to inspect their full primary text before deciding whether evidence is genuinely insufficient.`,
          );
        }
      }

      // Layer 2b.6: Answerable-Only No-Abstention Guard (MuSiQue-Ans protocol: every question has an answer)
      if (
        answerableOnly &&
        draftIsAbstention &&
        answerableOnlyNoAbstainAttempts < 1 &&
        settleRepairAttempts < 3 &&
        (budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 20_000)
      ) {
        answerableOnlyNoAbstainAttempts += 1;
        return buildRepair(
          "answerable-only-no-abstain-repair",
          `[Answerable-Only Protocol Guard] This evaluation benchmark contains ONLY answerable questions — every question has a definite answer in the corpus. Do NOT output \`\\boxed{Insufficient evidence}\`. Read any promising unread candidate via \`read_node\` (or run 1 targeted follow-up \`bm25_search\` if needed), close the multi-hop chain using the best corpus-grounded entity from your verified excerpts (including co-occurrence, biographical, film/work cast, title, or geographic/world-knowledge linkage), and place ONLY the minimal canonical answer span inside \`\\boxed{...}\` with concise explanation and \`[doc_id#Lstart-Lend]\` citations outside \`\\boxed{...}\`.`,
        );
      }

      const recordAuxiliaryUsage = (usage: PreDeliveryEvaluatorResult["usage"] | undefined): void => {
        if (!usage) return;
        budget.recordLlmTokens(usage.inputTokens + usage.cacheReadTokens, usage.outputTokens);
        telemetry.llmTokenTurns.push({
          turn_index: ledger.turnCount,
          input: usage.inputTokens,
          output: usage.outputTokens,
          cache_read: usage.cacheReadTokens,
          cache_write: usage.cacheWriteTokens,
          total_tokens:
            usage.inputTokens +
            usage.cacheReadTokens +
            usage.cacheWriteTokens +
            usage.outputTokens,
        });
      };

      // Enforce follow-up tool compliance if PreDeliveryEvaluator returned REVISE asking for unread reads/searches
      if (pendingPdeCompliance !== null) {
        const progressed =
          store.getIssuedReceipts().length > pendingPdeCompliance.readCount ||
          telemetry.searchTraces.length > pendingPdeCompliance.searchCount ||
          (telemetry.queryEntityLedgerCalls ?? 0) > pendingPdeCompliance.ledgerCount;
        if (progressed) {
          pendingPdeCompliance = null;
        } else if (
          pdeNonComplianceRetries < 1 &&
          settleRepairAttempts < 3 &&
          (budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 30_000)
        ) {
          pdeNonComplianceRetries += 1;
          telemetry.preDeliveryNonComplianceRetries = pdeNonComplianceRetries;
          const targetHint =
            pendingPdeCompliance.targetDocIds.length > 0
              ? ` Target unread doc_id(s): ${pendingPdeCompliance.targetDocIds.join(", ")}.`
              : "";
          pendingPdeCompliance = null;
          return buildRepair(
            "pre-delivery-noncompliance-retry",
            `[Pre-Delivery Compliance Check] You revised your draft without executing any new \`read_node\`, \`bm25_search\`, or \`query_entity_ledger\` tool call after the quality checkpoint requested primary verification.${targetHint} Call the requested tool(s) NOW to verify the unread evidence before submitting your final answer.`,
          );
        } else {
          pendingPdeCompliance = null;
        }
      }

      // Layer 2c: Independent Same-Tier GLM-5.3 Pre-Delivery Rubric Evaluator (Max 1 Round, Zero Abstention Coercion)
      if (
        effectivePreDeliveryEvaluatorFn &&
        preDeliveryEvalAttempts < 1 &&
        settleRepairAttempts < 2 &&
        (budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 48_000) &&
        (telemetry.searchTraces.length > 0 || telemetry.readTraces.length > 0)
      ) {
        const readDocIds = new Set<string>([
          ...store.getIssuedReceipts().map((r) => r.doc_id),
          ...telemetry.readTraces.filter((rt) => rt.found).map((rt) => rt.doc_id),
        ]);
        let readPrimaryCount = 0;
        const readNormalizedTitles = new Set<string>();
        let minReadPrimaryRank = Number.POSITIVE_INFINITY;
        for (const docId of readDocIds) {
          const isWiki =
            docId.startsWith("wiki_") || store.getDocumentStage1Info?.(docId)?.doc_kind === "wiki_card";
          if (!isWiki) {
            readPrimaryCount += 1;
            const cand = surfacedCandidatesMap.get(docId);
            const title = (cand?.title ?? store.getDocumentTitle?.(docId) ?? "").toLowerCase().trim();
            if (title) readNormalizedTitles.add(title);
            if (cand && cand.best_rank >= 1) {
              minReadPrimaryRank = Math.min(minReadPrimaryRank, cand.best_rank);
            }
          }
        }
        const effectiveMinReadRank = Number.isFinite(minReadPrimaryRank) ? minReadPrimaryRank : 0;
        const searchCallCountForPde = telemetry.searchTraces.length;
        const skipRankCap = searchCallCountForPde >= 2 ? 3 : 5;
        const surfacedCandidates: PreDeliveryEvaluatorCandidate[] = [...surfacedCandidatesMap.values()]
          .sort((a, b) => a.best_rank - b.best_rank)
          .slice(0, 55)
          .map((c) => {
            const isRead = readDocIds.has(c.doc_id);
            const normTitle = c.title.toLowerCase().trim();
            const skippedHigherRank =
              !isRead &&
              c.best_rank <= skipRankCap &&
              (c.best_rank === 1 ||
                (effectiveMinReadRank > 1 && c.best_rank < effectiveMinReadRank));
            const sameTitleAsRead =
              !isRead && c.best_rank <= 10 && Boolean(normTitle) && readNormalizedTitles.has(normTitle);
            return {
              ...c,
              is_read: isRead,
              ...(skippedHigherRank ? { skipped_higher_rank: true } : {}),
              ...(sameTitleAsRead ? { same_title_as_read: true } : {}),
            };
          });
        const surfacedWikiLeads: PreDeliveryEvaluatorWikiLead[] = [...surfacedWikiLeadsMap.values()].map(
          (w) => ({
            ...w,
            is_read: readDocIds.has(w.doc_id),
          }),
        );
        const unreadTop5Count = surfacedCandidates.filter((c) => c.best_rank <= 5 && !c.is_read).length;
        const unreadTop8Count = surfacedCandidates.filter((c) => c.best_rank <= 8 && !c.is_read).length;
        const unreadTop12Count = surfacedCandidates.filter((c) => c.best_rank <= 12 && !c.is_read).length;
        const unreadWikiCount = surfacedWikiLeads.filter((w) => !w.is_read).length;
        const pluralOrCountQuestionRe =
          /\b(what\s+(?:events|features|weaknesses|products|competitors|steps|items|options|fields|changes)|how\s+many|which\s+(?:ones|events|features)|all\s+|list\s+)\b/i;
        const proceduralOrTroubleQuestionRe =
          /\b(how\s+(?:do|can|to)|troubleshoot|why\s+(?:is|can't|cannot|won't|does)|unable\s+to|can't|cannot)\b/i;

        const shouldTriggerEvaluator =
          unreadTop5Count >= 1 ||
          (unreadWikiCount >= 1 && surfacedCandidates.length >= 2) ||
          readPrimaryCount >= 2 ||
          (abstentionRe.test(assistantText) && readPrimaryCount >= 1) ||
          (unreadTop8Count >= 1 && proceduralOrTroubleQuestionRe.test(initialQuestionText ?? "")) ||
          (unreadTop12Count >= 1 &&
            (pluralOrCountQuestionRe.test(initialQuestionText ?? "") ||
              abstentionRe.test(assistantText)));

        if (shouldTriggerEvaluator) {
          const verifiedReadExcerpts = buildProportionalVerifiedReadExcerpts({
            store,
            receipts: store.getIssuedReceipts(),
            assistantText,
            totalBudgetChars: 32_000,
            onTruncate: recordTruncation,
          });

          preDeliveryEvalAttempts += 1;
          telemetry.preDeliveryEvaluatorChecks = (telemetry.preDeliveryEvaluatorChecks ?? 0) + 1;
          try {
            const evalRes = await effectivePreDeliveryEvaluatorFn({
              question: initialQuestionText ?? ledger.originalQ0,
              draftText: boundedSlice(assistantText, {
                maxChars: 6_000,
                label: "pde_draft",
                mode: "head_tail",
                onTruncate: recordTruncation,
              }).text,
              surfacedWikiLeads,
              surfacedCandidates,
              verifiedReadExcerpts,
              remainingWallMs: evalRemainingMs,
              searchCallCount: telemetry.searchTraces.length,
              hasEntityLedger: store.hasKgEvents?.() === true,
              entityLedgerCalls: telemetry.queryEntityLedgerCalls ?? 0,
              ...(answerableOnly ? { answerableOnly: true } : {}),
            });
            recordAuxiliaryUsage(evalRes.usage);
            if (evalRes.skippedTopRankReasons && evalRes.skippedTopRankReasons.length > 0) {
              telemetry.preDeliverySkippedTopRankReasons = evalRes.skippedTopRankReasons;
            }
            if (evalRes.verdict === "REVISE" && evalRes.actionableGuidance?.trim()) {
              telemetry.preDeliveryEvaluatorRevisions =
                (telemetry.preDeliveryEvaluatorRevisions ?? 0) + 1;
              const requiresToolFollowup =
                (evalRes.targetDocIds?.length ?? 0) > 0 ||
                /\b(read_node|bm25_search|query_entity_ledger|read\s+the\s+unread|inspect\s+the\s+unread)\b/i.test(
                  evalRes.actionableGuidance,
                );
              if (requiresToolFollowup) {
                pendingPdeCompliance = {
                  readCount: store.getIssuedReceipts().length,
                  searchCount: telemetry.searchTraces.length,
                  ledgerCount: telemetry.queryEntityLedgerCalls ?? 0,
                  targetDocIds: evalRes.targetDocIds ?? [],
                };
              }
              const repairGuidance = draftIsAbstention
                ? `[Pre-Delivery Rubric Evaluator] Your draft abstained, while quality verification identified grounded evidence or unread primary lead(s):\n${evalRes.actionableGuidance.trim()}\nIf specific unread doc_id(s) are named above, read them via \`read_node\` first. Otherwise, if the checkpoint confirms your ALREADY-READ primary sources answer the question via direct or close functional/biographical equivalence (without needing a redundant re-search), replace \`Insufficient evidence\` with that grounded answer inside \`\\boxed{...}\`, preserve \`[doc_id#Lstart-Lend]\` citations, and note any exact wording nuance concisely outside \`\\boxed{...}\`. Only keep \`\\boxed{Insufficient evidence}\` if primary text truly lacks the entity/hop or contradicts the premise.`
                : `[Pre-Delivery Rubric Evaluator] Quality checkpoint identified concrete gap(s) before final delivery:\n${evalRes.actionableGuidance.trim()}\nInspect any named unread document(s)/lead(s) via \`read_node\` (or run 1 targeted \`bm25_search\` / \`query_entity_ledger\` if >30s remain), verify primary text, and write a COMPLETE standalone final answer preserving \`[doc_id#Lstart-Lend]\` citations and any requested \`\\boxed{...}\` format (using plain ASCII spacing). If follow-up checks uncover missing list items, compound reasons, superseding updates, or missing branches, include ALL of them cleanly in your final answer; if follow-up checks confirm the prior entity/value is already grounded via corpus functional equivalence or persona likelihood, KEEP it cleanly in \`\\boxed{...}\` (retract only when primary text proves Speaker-B substitution, an unverified defining hop, or outside-memory guessing without corpus support).`;
              return buildRepair("pre-delivery-rubric-repair", repairGuidance);
            }
          } catch {
            // Fail open on evaluator transport or runtime error
          }
        }
      }

      // Layer 3: Checklist Clean-Context Finalizer (synthesizes once over verified read excerpts right before settle)
      budget.refreshWallClock();
      const finalizerRemainingMs = Math.max(
        0,
        budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms,
      );
      const receiptsForFinalizer = store.getIssuedReceipts();
      if (
        effectiveCleanContextFinalizerFn &&
        cleanFinalizerAttempts < 1 &&
        receiptsForFinalizer.length > 0 &&
        (budget.ledger.max_wall_clock_ms < 90_000 || finalizerRemainingMs >= 15_000)
      ) {
        const finalizerExcerpts = buildProportionalVerifiedReadExcerpts({
          store,
          receipts: receiptsForFinalizer,
          assistantText,
          totalBudgetChars: 48_000,
          onTruncate: recordTruncation,
        });
        if (finalizerExcerpts.length > 0) {
          cleanFinalizerAttempts += 1;
          telemetry.cleanFinalizerCalls = (telemetry.cleanFinalizerCalls ?? 0) + 1;
          try {
            const finRes = await effectiveCleanContextFinalizerFn({
              question: initialQuestionText ?? ledger.originalQ0,
              verifiedReadExcerpts: finalizerExcerpts,
              draftAnswer: assistantText,
              ...(answerableOnly ? { answerableOnly: true } : {}),
            });
            recordAuxiliaryUsage(finRes.usage);
            const candidateText = finRes.text.trim();
            const draftIsAbstentionForCf = abstentionRe.test(assistantText);
            const candidateIsAbstentionForCf = abstentionRe.test(candidateText);
            const isDestructiveAbstentionFlip =
              (!draftIsAbstentionForCf || answerableOnly) && candidateIsAbstentionForCf;
            const trimmedDraftLen = assistantText.trim().length;
            const isTruncatedOrEmptyStream =
              candidateText.length < 10 ||
              (trimmedDraftLen >= 30 &&
                candidateText.length < 20 &&
                !/\\boxed\{[^}]+\}/.test(candidateText));
            const isDestructiveBoxedStubTruncation =
              trimmedDraftLen >= 90 &&
              candidateText.length < 140 &&
              candidateText.length < trimmedDraftLen * 0.65 &&
              /\\boxed\{/.test(candidateText);
            if (
              candidateText &&
              (isTruncatedOrEmptyStream ||
                isDestructiveAbstentionFlip ||
                isDestructiveBoxedStubTruncation)
            ) {
              telemetry.cleanFinalizerRejectedGuard =
                (telemetry.cleanFinalizerRejectedGuard ?? 0) + 1;
            } else if (
              candidateText &&
              validateCleanFinalizerCitations(candidateText, receiptsForFinalizer)
            ) {
              handle.cleanFinalAnswerText = candidateText;
              telemetry.cleanFinalizerAccepted = (telemetry.cleanFinalizerAccepted ?? 0) + 1;
            }
          } catch {
            // Fail open: keep original assistantText if clean finalizer errors
          }
        }
      }
    });

    // ------------------------------------------------------------------------
    // Hook 7: session_shutdown — Clean up spill temp directory
    // ------------------------------------------------------------------------
    pi.on("session_shutdown", async () => {
      await backend.close();
      spillDir.cleanup();
    });

    // ========================================================================
    // Tool 1: bm25_search (Active in ALL stages V0..V5)
    // ========================================================================
    pi.registerTool({
      name: "bm25_search",
      label: disableLocalWindow
        ? "Multi-Condition Spatial BM25 & Ripgrep Search"
        : "Multi-Condition Spatial BM25, Ripgrep & LogicalRAG LocalWindow Search",
      description: disableLocalWindow
        ? "Execute coarse-to-fine multi-condition retrieval across UTF-8 spatial chunks (clean lexical BM25/NeuralSparse + ripgrep byte-offset regex + tri-state metadata filter + fair RRF per-Qi quota)."
        : "Execute coarse-to-fine multi-condition retrieval across UTF-8 spatial chunks (clean lexical BM25/NeuralSparse + ripgrep byte-offset regex + LogicalRAG CNF LocalWindow co-occurrence + tri-state metadata filter + fair RRF per-Qi quota).",
      promptSnippet: disableLocalWindow
        ? "Supply reason first, optional hard_scope_filter and ranking_boost_terms, and 1..6 sub_queries with strict-to-loose conditions."
        : "Supply reason first, optional hard_scope_filter and ranking_boost_terms, and 1..6 sub_queries pairing LogicalRAG CNF active_hop_window_logic.must_cooccur_groups with a broad fallback condition.",
      promptGuidelines: [
        "Keep `qi_text`/`lexical_chunk_query` clean (keywords/entities only, NO 'Find docs mentioning...', omit filler prepositions like 'under'/'within'); put intent in `reason`.",
        "Pass global Q0' terms in `ranking_boost_terms` (soft boost only) so Hop-2 bridge documents are never excluded.",
        ...(disableLocalWindow
          ? [
              "Pair strict-to-loose conditions with `title_terms`/`must_not_contain` (which accepts both falsified distractor entity names and `doc_id`s to exclude look-alike docs on follow-up searches) when terms may be polysemous or jargon-encoded.",
            ]
          : [
              "On noisy large corpora, entity-less prompts, or multi-constraint intersections, pass `active_hop_window_logic` using CNF `must_cooccur_groups` (`[[syn1..15], [syn2..15], ...]`): split into 2-3 orthogonal facets and expand EACH group into 5-15 synonyms, jargon, abbreviations, or regexes (plus `must_exclude` for falsified distractors), paired with a broad no-window fallback condition in the same `bm25_search` call. Inspect `[LocalWindow Explain]` counts to tighten saturated groups or widen 0-hit groups.",
            ]),
        ...(inlineSearchPreviewHits === 0
          ? [
              "When `bm25_search` returns `search_results/srch_<N>.md`, inspect it on demand via `read(path=\"search_results/srch_<N>.md\", offset=1, limit=180)` to examine Section 1 (Entity Wiki/Disambiguation leads) and Section 2 (Distinct Candidate Documents Overview + ranked BM25/KWIC previews); call `read_node` on relevant `wiki_*` timelines AND all relevant distinct raw documents before concluding; use `LOOSE_REGEX` `ripgrep_pattern` for exact identifiers or regex patterns.",
            ]
          : [
              `When \`bm25_search\` returns inline Top-${inlineSearchPreviewHits} Batch Previews, read them directly from the tool output (do NOT call \`read(search_results/srch_<N>.md)\` for ranks #1..#${inlineSearchPreviewHits}); jointly pick relevant \`wiki_*\` cards and raw docs and ${
                readBatchSize === 1
                  ? "read 1 doc per turn via `read_node`"
                  : `batch-call \`read_node\` in parallel (up to ${readBatchSize ?? 8} docs per turn)`
              }. Only call \`read(search_results/srch_<N>.md)\` if exploring overflow ranks >#${inlineSearchPreviewHits}; use \`LOOSE_REGEX\` \`ripgrep_pattern\` for exact identifiers.`,
            ]),
      ],
      parameters: disableLocalWindow ? Bm25SearchToolNoLwInputSchema : Bm25SearchToolInputSchema,
      async execute(toolCallId, rawParams, signal) {
        if (signal?.aborted) {
          throw new Error("bm25_search aborted via AbortSignal.");
        }
        if (budget.ledger.used_search_calls + inFlightSearchCalls >= budget.ledger.max_search_calls) {
          telemetry.budgetBlocks += 1;
          const failDetails: PiikaToolResultDetails = {
            retrievedDocids: [],
            corpus_version: store.corpusVersion,
            piSearchFailure: {
              code: "tool_execution_failed",
              toolName: "bm25_search",
              target: "arguments",
            },
          };
          return {
            content: [
              {
                type: "text" as const,
                text: `[GlobalBudgetGate] Search call budget exhausted (${budget.ledger.used_search_calls}/${budget.ledger.max_search_calls}). CRITICAL: Do NOT call any more tools; immediately write your final grounded answer (or explicit abstention) using only ReadReceipts already collected.`,
              },
            ],
            details: failDetails,
          };
        }

        const rawNormalizedParams = normalizeSearchToolInput(
          rawParams as Bm25SearchToolInput,
          slotGraph.getActiveSlotId() ?? "?q0_root",
        );
        const slotSubResult = substituteSlotChainInSearchRequest(rawNormalizedParams, slotGraph.getSlots());
        const params = slotSubResult.request;
        const existingBoosts = params.ranking_boost_terms ?? [];
        const mergedBoosts =
          telemetry.searchTraces.length === 0 && ledger.originalQ0
            ? [...new Set([...existingBoosts, ...extractQ0ProtectBoostTerms(ledger.originalQ0)])].slice(0, 12)
            : params.ranking_boost_terms;
        const effectiveReq: ConcurrentSearchRequest = {
          ...params,
          ...(mergedBoosts && mergedBoosts.length > 0 ? { ranking_boost_terms: mergedBoosts } : {}),
          enable_entity_expansion:
            flags.enable_entity_expansion && Boolean(params.enable_entity_expansion ?? true),
        };

        const isFollowupSearch =
          telemetry.searchTraces.length > 0 ||
          slotSubResult.substitutedSlots.length > 0 ||
          slotSubResult.injectedEntities.length > 0;

        inFlightSearchCalls += 1;
        let res;
        try {
          res = await backend.executeMultiConditionSearch(effectiveReq, signal, {
            isFollowupSearch,
          });
        } finally {
          inFlightSearchCalls -= 1;
        }
        if (signal?.aborted) {
          throw new Error("bm25_search aborted via AbortSignal.");
        }

        readsSinceLastSearch = 0;
        budget.recordSearchCall();
        if (res.jev_reranked && budget.canRunJev()) {
          budget.recordJevCall();
        }
        for (const sq of params.sub_queries) {
          ledger.recordSearchAttempt(sq.target_slot_id);
        }
        const rawSearchInput = rawParams as Bm25SearchToolInput;
        if (
          Array.isArray(rawSearchInput.superseded_or_reopened) &&
          rawSearchInput.superseded_or_reopened.length > 0 &&
          (telemetry.searchTraces.length > 0 || store.getIssuedReceipts().length > 0)
        ) {
          telemetry.reopenedSlotCount =
            (telemetry.reopenedSlotCount ?? 0) + rawSearchInput.superseded_or_reopened.length;
        }
        if (res.hits.length > 0) {
          groundedSearchPreviewSnippets.push(
            res.hits
              .slice(0, 10)
              .map((h) => `${h.doc_title} ${h.heading_path} ${h.preview_snippet}`)
              .join("\n"),
          );
          if (groundedSearchPreviewSnippets.length > 24) {
            groundedSearchPreviewSnippets.shift();
          }
        }
        telemetry.searchTraces.push({
          turn_index: ledger.turnCount,
          reason: params.reason,
          sub_queries: params.sub_queries.map((sq) => ({
            qi_id: sq.qi_id,
            target_slot_id: sq.target_slot_id,
            qi_text: sq.qi_text,
          })),
          hit_doc_ids: res.hits.map((h) => h.doc_id),
          hit_chunk_ids: res.hits.map((h) => h.chunk_id),
          retrieved_count: res.hits.length,
          jev_reranked: Boolean(res.jev_reranked),
          total_candidates: res.total_candidates ?? res.hits.length,
          layer2_hits: res.layer2_hits ?? 0,
          timing_ms: res.timing_ms,
        });

        const fsmProgress = slotGraph.recordSearchProgress(res.retrieved_docids);
        telemetry.maxNoProgressStreak = fsmProgress.max_no_progress_streak;
        if (fsmProgress.stall_notice) {
          telemetry.stallNoticeCount = (telemetry.stallNoticeCount ?? 0) + 1;
        }
        const curResolvedSlots = slotGraph.getResolvedSlotCount();
        if (curResolvedSlots > lastKnownResolvedSlots) {
          lastKnownResolvedSlots = curResolvedSlots;
          searchesWithoutSlotAdvance = 0;
        } else if (telemetry.searchTraces.length >= 2) {
          searchesWithoutSlotAdvance += 1;
        }

        const pivotNotice =
          slotGraphEnabled && searchesWithoutSlotAdvance === 2 && !fsmProgress.stall_notice
            ? "[Controller Pivot & Clarification Notice] 2 searches elapsed without resolving a new SlotGraph slot. Switch tactics now: avoid repeating minor paraphrases or restrictive prepositions; run ONE coarse single-anchor/synonym scout (top_k_per_condition: 20 or source_type metadata filter) to clarify polysemous terms/jargon, inspect [Related Unread Corpus Articles], or verify whether a requested UI/factual premise is absent."
            : undefined;
        const stopLossWarning =
          slotGraphEnabled &&
          slotGraph.getTotalSlotCount() > 0 &&
          searchesWithoutSlotAdvance === 4 &&
          store.getIssuedReceipts().length >= 2
            ? "[Controller Stop-Loss Warning] 4 searches without resolving a new slot. Read top unread candidates if directly missing, or conclude/abstain from collected ReadReceipts on this turn."
            : undefined;

        const useProgressiveBuffer = Boolean(
          options.backendOptions?.applyScoreThreshold || res.threshold_applied,
        );
        searchBatchSeq += 1;

        const formatHitBlock = (
          h: (typeof res.hits)[number],
          idx: number,
          opts?: { loadedMarker?: boolean; compactPreview?: boolean },
        ): string => {
          const matchMetaParts = [
            `cond=${h.matched_condition_id}(${h.strictness_tier})`,
            `qi=${h.qi_ids.join(",")}`,
          ].join(" | ");
          const loadedHeader = opts?.loadedMarker
            ? `[已在上下文中加载过的片段 / Loaded in Context (matched again): ${h.doc_id}#${h.chunk_id}@${h.byte_range[0]}..${h.byte_range[1]}] (other unread sections/chunks of ${h.doc_id} remain available via read_node)\n`
            : "";
          const s1 = store.getDocumentStage1Info?.(h.doc_id);
          const metaParts: string[] = [];
          if (s1?.canonical_metadata?.badge_line) {
            metaParts.push(`Meta=[${s1.canonical_metadata.badge_line}]`);
          }
          if (s1?.applicability_scope) metaParts.push(`Scope="${s1.applicability_scope.slice(0, 64)}"`);
          if (s1?.summary) {
            const isThreadPart = Boolean(s1.next_in_thread_doc_id || s1.prev_in_thread_doc_id);
            const sumLabel = isThreadPart
              ? "Thread_AI_Nav_Hint(third_party_index_verify_raw, read_replies_for_details)"
              : "AI_Nav_Hint(third_party_index_verify_raw)";
            metaParts.push(`${sumLabel}="${s1.summary.slice(0, 120)}"`);
          }
          if (s1?.temporal_or_status) metaParts.push(`Status="${s1.temporal_or_status.slice(0, 56)}"`);
          const metaLine = metaParts.length > 0 ? `\n   ${metaParts.join(" | ")}` : "";
          const rawPrev = h.preview_snippet ?? "";
          const prevOut =
            opts?.compactPreview && rawPrev.length > 360 ? `${rawPrev.slice(0, 357)}...` : rawPrev;
          return (
            `${loadedHeader}#${idx + 1} [${matchMetaParts}]\n` +
            `   doc=${h.doc_id} "${h.doc_title}" | section=${h.section_id} (${h.heading_path})\n` +
            `   chunk=${h.chunk_id} cite=[${h.doc_id}#${h.chunk_id} | bytes=${h.byte_range[0]}..${h.byte_range[1]}]` +
            (h.epistemic_hint ? ` | epistemic=${h.epistemic_hint}` : "") +
            metaLine +
            `\n   anchors=${JSON.stringify(h.matched_anchors)} | next=[INSPECT_DOC_CARD | READ_SECTION_SELF | READ_ADJACENT_SIBLINGS]\n` +
            `   PreviewWindow: ${prevOut}`
          );
        };

        const matchedWikiCards = Array.isArray(res.matched_wiki_cards) ? res.matched_wiki_cards : [];
        telemetry.matchedWikiCardsSurfaced =
          (telemetry.matchedWikiCardsSurfaced ?? 0) + matchedWikiCards.length;

        for (const c of matchedWikiCards) {
          if (!surfacedWikiLeadsMap.has(c.doc_id) && surfacedWikiLeadsMap.size < 8) {
            surfacedWikiLeadsMap.set(c.doc_id, {
              doc_id: c.doc_id,
              title: String(c.doc_title ?? c.doc_id),
              wiki_type: String(c.wiki_card_type ?? "wiki_entity"),
              linked_doc_ids: Array.isArray(c.linked_doc_ids) ? c.linked_doc_ids.slice(0, 12) : [],
              preview: String(c.preview ?? "").replace(/\s+/g, " ").trim().slice(0, 220),
            });
          }
        }
        for (let i = 0; i < res.hits.length; i += 1) {
          const h = res.hits[i]!;
          const rank = i + 1;
          const prevEntry = surfacedCandidatesMap.get(h.doc_id);
          const s1 = store.getDocumentStage1Info?.(h.doc_id);
          const cleanTitle =
            String(h.doc_title ?? store.getDocumentTitle?.(h.doc_id) ?? h.doc_id)
              .replace(/\s+/g, " ")
              .trim()
              .slice(0, 80) || h.doc_id;
          const cleanNav = s1?.summary
            ? String(s1.summary).replace(/\s+/g, " ").trim().slice(0, 140)
            : undefined;
          const cleanSnippet = String(h.preview_snippet ?? "")
            .replace(/\s+/g, " ")
            .trim()
            .slice(0, 200);
          if (!prevEntry) {
            surfacedCandidatesMap.set(h.doc_id, {
              doc_id: h.doc_id,
              title: cleanTitle,
              best_rank: rank,
              ...(cleanNav ? { nav_hint: cleanNav } : {}),
              ...(cleanSnippet ? { preview_snippet: cleanSnippet } : {}),
            });
          } else {
            prevEntry.best_rank = Math.min(prevEntry.best_rank, rank);
            if (!prevEntry.nav_hint && cleanNav) prevEntry.nav_hint = cleanNav;
            if (!prevEntry.preview_snippet && cleanSnippet) prevEntry.preview_snippet = cleanSnippet;
          }
        }

        budget.refreshWallClock();
        const postSearchRemainingWallMs =
          budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
        const gentleSearchTimeNotice = buildGentleTimeHeadroomNotice(
          postSearchRemainingWallMs,
          budget.ledger.max_wall_clock_ms,
        );

        const band = res.jev_band_counts;
        const distinctDocCount = new Set(res.hits.map((h) => h.doc_id)).size;
        const localWindowExplainLine =
          Array.isArray(res.local_window_explain) && res.local_window_explain.length > 0
            ? `[LocalWindow Explain: ${res.local_window_explain.join(" || ")}]`
            : undefined;
        const searchDiagnosticLine =
          res.hits.length >= 25
            ? `[Search Diagnostic: BROAD_FANOUT | matched_hits=${res.hits.length} | distinct_docs=${distinctDocCount} | candidate_pool=${res.total_candidates ?? res.hits.length} | Advice: Hits span many candidates — narrow by specific entity/scope or inspect top ranks carefully.]`
            : res.hits.length === 0
              ? `[Search Diagnostic: ZERO_QUALIFIED_HITS | Advice: 0 hits matched current lexical/regex constraints. Pivot vocabulary, relax must_cooccur_all/ripgrep_pattern, or inspect Section 1 Wiki leads if present.]`
              : undefined;

        const slotSubNotice =
          slotSubResult.injectedEntities.length > 0 || slotSubResult.substitutedSlots.length > 0
            ? `[SlotSubstitution] Applied upstream resolved entities (${slotSubResult.substitutedSlots.join(", ") || "deps"} -> ${[...new Set(slotSubResult.injectedEntities.map((x) => `${x.upstream_slot_id}=${x.entity}`))].join(", ") || "placeholder"}).`
            : slotSubResult.unresolvedPlaceholders.length > 0
              ? `[SlotSubstitutionWarning] Unresolved placeholder(s): ${slotSubResult.unresolvedPlaceholders.join(", ")}.`
              : undefined;

        const q0Lower = (initialQuestionText ?? ledger.originalQ0 ?? "").toLowerCase();
        const entityLedgerQuestionRe =
          /\b(not implemented|could not be added|unresolved|all\s+\w+|features|discussed|reverted|superseded|list\s+|how many|every\s+)\b/i;
        const entityLedgerHint =
          store.hasKgEvents?.() === true &&
          (telemetry.queryEntityLedgerCalls ?? 0) === 0 &&
          (distinctDocCount >= 8 || entityLedgerQuestionRe.test(initialQuestionText ?? ledger.originalQ0 ?? ""))
            ? "[Entity Ledger Hint] This snapshot has compiled structured `kg_events` (PROPOSED / IN_PROGRESS / COMPLETED_SUCCEEDED / SUPERSEDED). Call `query_entity_ledger(entity_query=..., lifecycle_state=...)` (zero search/read budget cost) to enumerate full cross-document lifecycles and source_doc_ids, then verify decisive sources via `read_node`."
            : undefined;

        const curCapitalizedEntities = new Set<string>();
        const collectEntitySpans = (raw: string): void => {
          for (const run of raw.match(/\b[A-Z][a-zA-Z0-9'’-]+(?:\s+[A-Z][a-zA-Z0-9'’-]+)+\b/g) ?? []) {
            const parts = run.trim().split(/\s+/);
            if (parts.length <= 4) curCapitalizedEntities.add(run.trim());
            for (let wi = 0; wi + 1 < parts.length; wi += 1) {
              curCapitalizedEntities.add(`${parts[wi]} ${parts[wi + 1]}`);
            }
          }
        };
        for (const sq of params.sub_queries) {
          collectEntitySpans(sq.qi_text);
          for (const cond of sq.conditions) {
            collectEntitySpans(cond.lexical_chunk_query);
          }
        }
        let parametricAnchorWarning: string | undefined;
        if (telemetry.searchTraces.length >= 2 && prevSearchCapitalizedEntities.size > 0) {
          const repeatedPhrases = [...curCapitalizedEntities].filter((p) => {
            const pLower = p.toLowerCase();
            if (!prevSearchCapitalizedEntities.has(pLower) || q0Lower.includes(pLower)) return false;
            return true;
          });
          if (repeatedPhrases.length > 0) {
            const receiptsForAnchor = store.getIssuedReceipts();
            const readDocIdsForAnchor = new Set(receiptsForAnchor.map((r) => r.doc_id));
            const hasUnreadTop10FromS1 = [...surfacedCandidatesMap.values()].some(
              (c) => c.best_rank <= 10 && !readDocIdsForAnchor.has(c.doc_id),
            );
            if (hasUnreadTop10FromS1) {
              const verifiedTextLower = readVerifiedSlicesReadOnly(store, receiptsForAnchor).toLowerCase();
              const unverifiedRepeated = repeatedPhrases.find(
                (p) => !verifiedTextLower.includes(p.toLowerCase()),
              );
              if (unverifiedRepeated) {
                parametricAnchorWarning = `[Parametric-Anchor Check] Repeated search entity "${unverifiedRepeated}" does not appear in Q0 or any verified ReadReceipt. Avoid locking onto unverified parametric assumptions; inspect unread high-ranked candidates from earlier searches or reformulate using only Q0 / verified-receipt terms.`;
              }
            }
          }
        }
        prevSearchCapitalizedEntities = new Set([...curCapitalizedEntities].map((p) => p.toLowerCase()));

        const hopReminder =
          slotGraphEnabled && slotGraph.getTotalSlotCount() === 0 && telemetry.searchTraces.length >= 2
            ? "[FSM_HOP_REMINDER] Multi-step search active without a SlotGraph: call update_slot_graph alongside your next read_node/bm25_search to track resolved upstream entities and remaining hops."
            : undefined;

        const writeSearchBufferFile = (bufferMarkdown: string): string => {
          const fileName = `srch_${searchBatchSeq}.md`;
          if (options.blindSandboxRoot) {
            const relPath = `search_results/${fileName}`;
            const absPath = join(options.blindSandboxRoot, relPath);
            mkdirSync(dirname(absPath), { recursive: true });
            writeFileSync(absPath, bufferMarkdown, "utf-8");
            return relPath;
          }
          return spillDir.spillText("search_batches", fileName, bufferMarkdown);
        };

        const loadedStates = res.hits.map((h) => isChunkSpanLoadedInContext(h.doc_id, h.byte_range));
        const pureFileDisclosure = inlineSearchPreviewHits === 0;

        let bufferDisplayPath: string | undefined;
        let overflowStartLine = 1;
        let rawOutput: string;

        if (pureFileDisclosure) {
          const writeSearchFile = res.hits.length > 0 || matchedWikiCards.length > 0;
          const uniqueDocs: Array<{
            doc_id: string;
            title: string;
            bestRank: number;
            chunkCount: number;
            metaBadge?: string;
            navHint?: string;
          }> = [];
          const uniqueDocsById = new Map<string, (typeof uniqueDocs)[number]>();
          for (let i = 0; i < res.hits.length; i += 1) {
            const h = res.hits[i]!;
            const existingDoc = uniqueDocsById.get(h.doc_id);
            if (existingDoc) {
              existingDoc.chunkCount += 1;
              continue;
            }
            const cleanTitle = String(h.doc_title ?? "").replace(/\s+/g, " ").trim().slice(0, 64);
            const s1Info = store.getDocumentStage1Info?.(h.doc_id);
            const metaBadge = s1Info?.canonical_metadata?.badge_line;
            const cleanNav = s1Info?.summary
              ? String(s1Info.summary).replace(/\s+/g, " ").trim().slice(0, 110)
              : undefined;
            const entry = {
              doc_id: h.doc_id,
              title: cleanTitle || h.doc_id,
              bestRank: i + 1,
              chunkCount: 1,
              ...(metaBadge ? { metaBadge } : {}),
              navHint: cleanNav || undefined,
            };
            uniqueDocsById.set(h.doc_id, entry);
            uniqueDocs.push(entry);
          }

          let wikiSectionStartLine = 1;
          let wikiSectionEndLine = 1;
          let rawSectionStartLine = 1;
          let totalBufferLines = 0;

          if (writeSearchFile) {
            const bufferLines: string[] = [
              `# Search Batch #${searchBatchSeq} (snapshot=${res.corpus_version}, profile=${res.lexical_profile}, wiki_leads=${matchedWikiCards.length}, raw_hits=${res.hits.length}, distinct_docs=${uniqueDocs.length}, candidate_pool=${res.total_candidates ?? res.hits.length})`,
              `Reason: ${params.reason}`,
              `Ranking Mode: ${res.threshold_applied ? "THRESHOLD_ON" : "SORT_ONLY"} | jev_reranked=${Boolean(res.jev_reranked)} | total_candidates=${res.total_candidates ?? res.hits.length}`,
              ...(localWindowExplainLine ? [localWindowExplainLine] : []),
              "",
            ];
            wikiSectionStartLine = bufferLines.length + 1;
            bufferLines.push(
              "## 1. Entity Wiki & Disambiguation Navigation Leads (Derived 3rd-Party Index — Verify All Claims in Raw Docs)",
            );
            if (matchedWikiCards.length === 0) {
              bufferLines.push(
                "(0 derived Entity Wiki / Disambiguation cards matched this query — proceed to Section 2 raw hits.)",
                "",
              );
            } else {
              for (let idx = 0; idx < matchedWikiCards.length; idx += 1) {
                const c = matchedWikiCards[idx]!;
                const rawPreview = String(c.preview ?? "");
                const cappedPreview =
                  rawPreview.length <= 360 ? rawPreview : `${rawPreview.slice(0, 357)}...`;
                const previewLines = cappedPreview.split(/\r?\n/).slice(0, 3);
                const ws1 = store.getDocumentStage1Info?.(c.doc_id);
                const digestLine = ws1?.kg_timeline_summary?.summary_line
                  ? [`   TimelineDigest: ${ws1.kg_timeline_summary.summary_line}`]
                  : [];
                bufferLines.push(
                  `### W${idx + 1}. doc=${c.doc_id} "${c.doc_title ?? c.doc_id}" | type=${c.wiki_card_type}`,
                  `   linked_raw_docs=${JSON.stringify(c.linked_doc_ids)}`,
                  ...digestLine,
                  `   Action: read_node(doc_id="${c.doc_id}", action="READ_SECTION_SUBTREE") for full timeline/disambiguation, then ALWAYS verify cited raw docs via read_node.`,
                  `   SummaryPreview: ${previewLines[0] ?? ""}`,
                  ...previewLines.slice(1).map((pl) => `   ${pl}`),
                  "",
                );
              }
            }
            rawSectionStartLine = bufferLines.length + 1;
            wikiSectionEndLine = Math.max(wikiSectionStartLine, rawSectionStartLine - 1);
            overflowStartLine = rawSectionStartLine;
            bufferLines.push(
              `## 2. Ranked Raw Documents / Conversations (#1..#${res.hits.length})`,
              "Format Note: PreviewWindow is a short BM25/KWIC keyword match window (~360 chars), NOT the full section. Call read_node(...) on candidate doc_ids/sections to read full text and earn ReadReceipts.",
            );
            if (uniqueDocs.length > 0) {
              bufferLines.push("", "Distinct Candidate Documents Overview:");
              for (let di = 0; di < uniqueDocs.length; di += 1) {
                const d = uniqueDocs[di]!;
                const badgePart = d.metaBadge ? ` | Meta=[${d.metaBadge}]` : "";
                const navPart = d.navHint ? ` | NavHint="${d.navHint}"` : "";
                bufferLines.push(
                  `- D${di + 1} (best=#${d.bestRank}): doc=${d.doc_id} "${d.title}" | chunks=${d.chunkCount}${badgePart}${navPart}`,
                );
              }
            }
            bufferLines.push("");
            if (res.hits.length === 0) {
              bufferLines.push(
                "(0 raw chunks matched — inspect Section 1 Wiki leads above or relax query constraints.)",
                "",
              );
            } else {
              for (let i = 0; i < res.hits.length; i += 1) {
                const fileHitBlock = formatHitBlock(res.hits[i]!, i, {
                  loadedMarker: Boolean(loadedStates[i]),
                  compactPreview: true,
                });
                bufferLines.push(...fileHitBlock.split(/\r?\n/), "");
              }
            }
            totalBufferLines = bufferLines.length;
            bufferDisplayPath = writeSearchBufferFile(bufferLines.join("\n"));
          }

          const searchStatusLine = writeSearchFile
            ? `[bm25_search | file=${bufferDisplayPath} | lines=1..${totalBufferLines} | wiki_leads=${matchedWikiCards.length} | raw_hits=${res.hits.length} across ${uniqueDocs.length} docs (pool=${res.total_candidates ?? res.hits.length}) | mode=${res.threshold_applied ? "THRESHOLD" : "SORT_ONLY"} | jev_reranked=${Boolean(res.jev_reranked)} | ${res.timing_ms}ms]`
            : `[bm25_search | snapshot=${res.corpus_version} | profile=${res.lexical_profile} | wiki_leads=0 | raw_hits=0 | ${res.timing_ms}ms]`;

          const manifestBlock = writeSearchFile
            ? [
                "[Search File Manifest — Read On Demand via `read` Tool]",
                `- File: ${bufferDisplayPath} (${totalBufferLines} lines total)`,
                `- Section 1 (Lines ${wikiSectionStartLine}-${wikiSectionEndLine}): ${matchedWikiCards.length} Entity Wiki / Disambiguation Lead(s)${
                  matchedWikiCards.length > 0
                    ? ` -> ${matchedWikiCards
                        .map(
                          (c, idx) =>
                            `W${idx + 1}: ${c.doc_id} "${c.doc_title ?? c.doc_id}" (links ${c.linked_doc_ids.length} raw docs)`,
                        )
                        .join("; ")}`
                    : ""
                }`,
                `- Section 2 (Lines ${rawSectionStartLine}-${totalBufferLines}): ${res.hits.length} Ranked Raw Hit(s) across ${uniqueDocs.length} doc(s) (candidate_pool=${res.total_candidates ?? res.hits.length})${
                  uniqueDocs.length > 0
                    ? ` (Top docs: ${uniqueDocs
                        .slice(0, 8)
                        .map((d) => `${d.doc_id} "${d.title}"`)
                        .join("; ")})`
                    : ""
                }`,
                "",
                "[Next Action Hook (grep -> read -> read_node)]",
                `1) Inspect search file on demand: call \`read(path="${bufferDisplayPath}", offset=1, limit=180)\` to view Section 1 Wiki leads, Distinct Candidate Documents Overview, and Section 2 ranked \`PreviewWindow\` snippets${totalBufferLines > 180 ? ` (call \`read(path="${bufferDisplayPath}", offset=181, limit=180)\` if checking lower ranks)` : ""}.`,
                `2) Use Wiki Timelines & Verify All Relevant Raw Docs: If Section 1 lists a matching \`wiki_entity::*\` / \`wiki_disambig::*\` card for the queried person/project/PR, call \`read_node(doc_id="wiki_...", action="READ_SECTION_SUBTREE")\` to inspect its full timeline and \`[[source: ...]]\` pointers, then ALWAYS call \`read_node(...)\` on Rank #1 AND every distinct raw doc/thread whose NavHint or PreviewWindow is relevant (for multi-event, count, or competitor questions, verify ALL matching sessions/threads — do not stop after 2 docs!).`,
                `3) Exact string/identifier pinpointing: use \`strictness_tier: "LOOSE_REGEX"\` with \`ripgrep_pattern\` in \`bm25_search\`.`,
              ].join("\n")
            : "(0 hits matched — relax active_hop_window_logic / must_cooccur_all, add synonyms in MODERATE tier, or try LOOSE_REGEX ripgrep_pattern)";

          rawOutput = [
            searchStatusLine,
            ...(localWindowExplainLine ? [localWindowExplainLine] : []),
            ...(searchDiagnosticLine ? [searchDiagnosticLine] : []),
            ...(entityLedgerHint ? [entityLedgerHint] : []),
            ...(parametricAnchorWarning ? [parametricAnchorWarning] : []),
            ...(slotSubNotice ? [slotSubNotice] : []),
            manifestBlock,
            ...(fsmProgress.stall_notice ? [fsmProgress.stall_notice] : []),
            ...(pivotNotice ? [pivotNotice] : []),
            ...(stopLossWarning ? [stopLossWarning] : []),
            ...(hopReminder ? [hopReminder] : []),
            ...(gentleSearchTimeNotice ? [gentleSearchTimeNotice] : []),
          ].join("\n\n");
        } else {
          // Inline Compact Batch Preview mode (`inlineSearchPreviewHits > 0`):
          // Deduplicate by distinct doc_id preserving first-appearance rank, show Top-N inline,
          // and spill the full list to srch_<N>.md only for overflow inspection (>N).
          const uniqueInlineDocs: Array<{
            doc_id: string;
            title: string;
            bestRank: number;
            chunkCount: number;
            hitIdx: number;
            hit: (typeof res.hits)[number];
            hitSectionIds: string[];
            loadedMarker: boolean;
            metaBadge?: string;
            navHint?: string;
          }> = [];
          const uniqueInlineById = new Map<string, (typeof uniqueInlineDocs)[number]>();
          for (let i = 0; i < res.hits.length; i += 1) {
            const h = res.hits[i]!;
            const existingDoc = uniqueInlineById.get(h.doc_id);
            if (existingDoc) {
              existingDoc.chunkCount += 1;
              if (h.section_id && !existingDoc.hitSectionIds.includes(h.section_id)) {
                existingDoc.hitSectionIds.push(h.section_id);
              }
              if (loadedStates[i]) existingDoc.loadedMarker = true;
              continue;
            }
            const cleanTitle = String(h.doc_title ?? "").replace(/\s+/g, " ").trim().slice(0, 72);
            const s1Info = store.getDocumentStage1Info?.(h.doc_id);
            const metaBadge = s1Info?.canonical_metadata?.badge_line?.replace(/\s+/g, " ").trim().slice(0, 100);
            const cleanNav = s1Info?.summary
              ? String(s1Info.summary).replace(/\s+/g, " ").trim().slice(0, 110)
              : undefined;
            const entry = {
              doc_id: h.doc_id,
              title: cleanTitle || h.doc_id,
              bestRank: uniqueInlineDocs.length + 1,
              chunkCount: 1,
              hitIdx: i,
              hit: h,
              hitSectionIds: h.section_id ? [h.section_id] : [],
              loadedMarker: Boolean(loadedStates[i]),
              ...(metaBadge ? { metaBadge } : {}),
              ...(cleanNav ? { navHint: cleanNav } : {}),
            };
            uniqueInlineById.set(h.doc_id, entry);
            uniqueInlineDocs.push(entry);
          }

          const shownDocs = uniqueInlineDocs.slice(0, inlineSearchPreviewHits);
          const overflowDocs = uniqueInlineDocs.slice(inlineSearchPreviewHits);
          const overflowStartDocId = overflowDocs[0]?.doc_id;
          const writeSearchFile = res.hits.length > 0 && overflowDocs.length > 0;
          if (writeSearchFile) {
            const bufferLines: string[] = [
              `# Search Batch #${searchBatchSeq} (snapshot=${res.corpus_version}, profile=${res.lexical_profile}, wiki_leads=${matchedWikiCards.length}, raw_hits=${res.hits.length}, distinct_docs=${uniqueInlineDocs.length})`,
              `Reason: ${params.reason}`,
              `Ranking Mode: ${res.threshold_applied ? "THRESHOLD_ON" : "SORT_ONLY"} | jev_reranked=${Boolean(res.jev_reranked)} | total_candidates=${res.total_candidates ?? res.hits.length}`,
              "",
            ];
            let markedOverflow = false;
            for (let i = 0; i < res.hits.length; i += 1) {
              const h = res.hits[i]!;
              if (!markedOverflow && overflowStartDocId && h.doc_id === overflowStartDocId) {
                overflowStartLine = bufferLines.length + 1;
                markedOverflow = true;
              }
              const fileHitBlock = formatHitBlock(h, i, {
                loadedMarker: Boolean(loadedStates[i]),
                compactPreview: true,
              });
              bufferLines.push(...fileHitBlock.split("\n"), "");
            }
            bufferDisplayPath = writeSearchBufferFile(bufferLines.join("\n"));
          }

          const inlineTitleTotals = new Map<string, number>();
          for (const d of shownDocs) {
            const nt = d.title.toLowerCase().trim();
            if (nt) inlineTitleTotals.set(nt, (inlineTitleTotals.get(nt) ?? 0) + 1);
          }
          const inlineTitleOcc = new Map<string, number>();
          const inlineCards: string[] = shownDocs.map((d) => {
            const h = d.hit;
            const nt = d.title.toLowerCase().trim();
            const titleTotal = nt ? (inlineTitleTotals.get(nt) ?? 1) : 1;
            let sameTitleTag = "";
            if (titleTotal >= 2) {
              const occ = (inlineTitleOcc.get(nt) ?? 0) + 1;
              inlineTitleOcc.set(nt, occ);
              sameTitleTag = ` [SAME_TITLE ${occ}/${titleTotal} — distinct doc]`;
            }
            if (d.loadedMarker) {
              return `#${d.bestRank} [Loaded in Context: ${h.doc_id}#${h.chunk_id}@${h.byte_range[0]}..${h.byte_range[1]}] "${d.title}"${sameTitleTag}`;
            }
            const cleanHeading = String(h.heading_path ?? "").replace(/\s+/g, " ").trim().slice(0, 72);
            const extraSecs = d.hitSectionIds.slice(1, 3);
            const secPart = h.section_id
              ? ` | section=${h.section_id}${cleanHeading && cleanHeading !== d.title ? ` (${cleanHeading})` : ""}${extraSecs.length > 0 ? ` [+sec:${extraSecs.join(",")}]` : ""}`
              : "";
            const metaPart = d.metaBadge ? ` | Meta=[${d.metaBadge}]` : "";
            const navPart = d.navHint ? `Nav="${d.navHint}" | ` : "";
            const rawPrev = String(h.preview_snippet ?? "").replace(/\s+/g, " ").trim();
            const prevOut = rawPrev.length > 512 ? `${rawPrev.slice(0, 509)}...` : rawPrev;
            return (
              `#${d.bestRank} doc=${d.doc_id} "${d.title}"${sameTitleTag} | chunks=${d.chunkCount}${secPart} | cite=[${h.doc_id}#${h.chunk_id} | bytes=${h.byte_range[0]}..${h.byte_range[1]}]${metaPart}\n` +
              `   ${navPart}Preview: ${prevOut || "(empty)"}`
            );
          });

          const formattedHits =
            inlineCards.length === 0
              ? "(0 hits matched — relax active_hop_window_logic, add synonyms in MODERATE tier, or try LOOSE_REGEX ripgrep_pattern)"
              : `[Inline Compact Batch Previews: Top ${shownDocs.length} of ${uniqueInlineDocs.length} distinct docs]\n${inlineCards.join("\n")}`;

          const overflowNotice =
            overflowDocs.length > 0 && bufferDisplayPath
              ? [
                  `[Overflow Pool: #${shownDocs.length + 1}..#${uniqueInlineDocs.length} (${overflowDocs.length} more docs) saved to ${bufferDisplayPath} @ line ${overflowStartLine}]`,
                  `- Overflow titles (#${shownDocs.length + 1}..#${Math.min(uniqueInlineDocs.length, shownDocs.length + 40)}): ${overflowDocs
                    .slice(0, 40)
                    .map((d) => `#${d.bestRank} ${d.doc_id} "${d.title.slice(0, 64)}"`)
                    .join("; ")}`,
                  `- Inspect overflow ONLY if Top-${shownDocs.length} lack the answer: call \`read(path="${bufferDisplayPath}", offset=${overflowStartLine}, limit=180)\`.`,
                ].join("\n")
              : undefined;

          const matchedWikiCardsBlock =
            matchedWikiCards.length > 0
              ? [
                  "[Section 1: Entity Wiki / Disambiguation Leads (Navigation Only — Verify Raw Docs)]",
                  ...matchedWikiCards.map((c, idx) => {
                    const ws1 = store.getDocumentStage1Info?.(c.doc_id);
                    const digest = ws1?.kg_timeline_summary?.summary_line
                      ? ` | Timeline=${ws1.kg_timeline_summary.summary_line.slice(0, 140)}`
                      : "";
                    const cleanPrev = String(c.preview ?? "").replace(/\s+/g, " ").trim().slice(0, 220);
                    return (
                      `W${idx + 1}. doc=${c.doc_id} "${c.doc_title ?? c.doc_id}" | type=${c.wiki_card_type} | linked=${JSON.stringify(c.linked_doc_ids.slice(0, 8))}${digest}\n` +
                      `   Preview: ${cleanPrev}`
                    );
                  }),
                ].join("\n")
              : undefined;

          const effBatchCap = readBatchSize ?? 8;
          const nextActionHook =
            uniqueInlineDocs.length > 0 || matchedWikiCards.length > 0
              ? [
                  "[Next Action Hook (Inline Batch Preview -> Batch Read)]",
                  `- Top-${shownDocs.length} previews are ALREADY inline above — do NOT call \`read(${bufferDisplayPath ?? "search_results/srch_N.md"})\` for #1..#${shownDocs.length}.`,
                  effBatchCap === 1
                    ? `- Sequential mode (batch=1): read the single highest-priority relevant doc (or \`wiki_*\` timeline) via \`read_node\` on this turn.`
                    : `- Jointly select ALL relevant complementary doc_ids (plus matching \`wiki_*\` leads) and issue parallel \`read_node\` calls in a SINGLE turn (up to ${effBatchCap} docs at once) to collect primary-source \`ReadReceipt\`s.`,
                  `- High-rank accountability: \`#1..#5\` (and any \`[SAME_TITLE ...]\` siblings) carry strong retrieval confidence — if reading a lower-ranked doc while skipping \`#1\` or an earlier Top-5 doc, verify from its preview why it is ruled out rather than skipping on title wording alone (when uncertain, include it in the same batch).`,
                  `- Prefer \`read_node(action="READ_SECTION_SUBTREE", doc_id=..., section_id=...)\` directly using the inline \`section=\` ID (avoid spending a turn on \`INSPECT_DOC_CARD\` when \`section=\` is already provided).`,
                  ...(effBatchCap > 1
                    ? [
                        `- Read all distinct relevant candidate docs together in one parallel batch turn so cross-doc details, conditions, and quantitative metrics are synthesized completely without extra serial hops.`,
                      ]
                    : []),
                ].join("\n")
              : undefined;

          const searchStatusLine =
            `[bm25_search | inline_batch_preview=Top-${shownDocs.length}/${uniqueInlineDocs.length} | snapshot=${res.corpus_version} | profile=${res.lexical_profile} | raw_hits=${res.hits.length} (pool=${res.total_candidates ?? res.hits.length}) | mode=${res.threshold_applied ? "THRESHOLD" : "SORT_ONLY"} | jev_reranked=${Boolean(res.jev_reranked)} | ${res.timing_ms}ms]`;

          rawOutput = [
            searchStatusLine,
            ...(localWindowExplainLine ? [localWindowExplainLine] : []),
            ...(searchDiagnosticLine ? [searchDiagnosticLine] : []),
            ...(entityLedgerHint ? [entityLedgerHint] : []),
            ...(parametricAnchorWarning ? [parametricAnchorWarning] : []),
            ...(slotSubNotice ? [slotSubNotice] : []),
            ...(matchedWikiCardsBlock ? [matchedWikiCardsBlock] : []),
            formattedHits,
            ...(overflowNotice ? [overflowNotice] : []),
            ...(nextActionHook ? [nextActionHook] : []),
            ...(fsmProgress.stall_notice ? [fsmProgress.stall_notice] : []),
            ...(pivotNotice ? [pivotNotice] : []),
            ...(stopLossWarning ? [stopLossWarning] : []),
            ...(hopReminder ? [hopReminder] : []),
            ...(gentleSearchTimeNotice ? [gentleSearchTimeNotice] : []),
          ].join("\n\n");
        }

        const bounded = spillDir.boundToolText(
          rawOutput,
          `${toolCallId}.json`,
          res,
          pureFileDisclosure
            ? undefined
            : {
                maxBytes: Math.max(65_536, inlineSearchPreviewHits * 1_600),
                maxLines: Math.max(400, inlineSearchPreviewHits * 12),
              },
        );

        const details: PiikaToolResultDetails & {
          hits: typeof res.hits;
          timing_ms: number;
          full_output_path?: string;
          search_buffer_path?: string;
          overflow_start_line?: number;
          matched_wiki_cards?: typeof res.matched_wiki_cards;
          jev_band_counts?: typeof res.jev_band_counts;
        } = {
          retrievedDocids: res.retrieved_docids,
          previewedDocids: res.previewed_docids,
          corpus_version: res.corpus_version,
          hits: res.hits,
          timing_ms: res.timing_ms,
          ...(matchedWikiCards.length > 0 ? { matched_wiki_cards: matchedWikiCards } : {}),
          ...(band ? { jev_band_counts: band } : {}),
          full_output_path: bounded.fullOutputPath,
          ...(bufferDisplayPath ? { search_buffer_path: bufferDisplayPath, overflow_start_line: overflowStartLine } : {}),
        };

        return {
          content: [{ type: "text" as const, text: bounded.text }],
          details,
        };
      },
    });

    // ========================================================================
    // Tool 2: read_node (Active in ALL stages V0..V5; issues ReadReceipt!)
    // ========================================================================
    pi.registerTool({
      name: "read_node",
      label: "UTF-8 Spatial Progressive Disclosure Reader",
      description:
        "Read exact UTF-8 byte slices from a spatial chunk, overlap-deduplicated neighbor chunks (READ_MERGED_NEIGHBORS), section intro (READ_SECTION_SELF), or full section subtree (READ_SECTION_SUBTREE). Emits a tamper-proof ReadReceipt.",
      promptSnippet:
        "Expand a chunk, prev/next/merged neighbors, or section self/subtree and receive an unforgeable ReadReceipt.",
      promptGuidelines: [
        "Use READ_MERGED_NEIGHBORS to read across chunk boundaries without duplicate overlap text.",
        "Use READ_SECTION_SELF first on large parent sections to inspect intro text and see unread_child_section_ids.",
      ],
      parameters: ProgressiveDisclosureSchema,
      async execute(_toolCallId, params, signal) {
        if (signal?.aborted) {
          throw new Error("read_node aborted via AbortSignal.");
        }
        const isJevRead = params.action === "JEV_SCORE_DOC_SECTIONS";
        const isInspectCard = params.action === "INSPECT_DOC_CARD";
        if (
          isJevRead &&
          (!budget.canRunJev() ||
            budget.ledger.used_jev_calls + inFlightJevCalls >= budget.ledger.max_jev_calls)
        ) {
          const failDetails: PiikaToolResultDetails = {
            retrievedDocids: [],
            corpus_version: store.corpusVersion,
            piSearchFailure: {
              code: "tool_execution_failed",
              toolName: "read_node",
              target: "arguments",
            },
          };
          return {
            content: [
              {
                type: "text" as const,
                text: "[read_node JEV_BUDGET_EXHAUSTED] Global JEV call budget exhausted.",
              },
            ],
            details: failDetails,
          };
        }

        const scopedAccess = resolveScopedDocAccess(params.doc_id);
        const effectiveDocId = scopedAccess.effectiveDocId;
        const readStage1Info = scopedAccess.stage1Info;
        if (!scopedAccess.allowed) {
          if (scopedAccess.countAsScopeViolation) {
            telemetry.scopeBlocks += 1;
          }
          telemetry.readTraces.push({
            turn_index: ledger.turnCount,
            action: params.action,
            doc_id: effectiveDocId,
            chunk_id: params.chunk_id,
            section_id: params.section_id,
            bytes_read: 0,
            found: false,
          });
          const failDetails: PiikaToolResultDetails = {
            retrievedDocids: [],
            corpus_version: store.corpusVersion,
            piSearchFailure: {
              code: "tool_execution_failed",
              toolName: "read_node",
              target: "doc_id",
            },
          };
          return {
            content: [
              {
                type: "text" as const,
                text: scopedAccess.countAsScopeViolation
                  ? `[read_node OUT_OF_SCOPE] doc_id "${effectiveDocId}" is outside the assigned document scope.`
                  : `[Navigation Notice] Auxiliary card "${effectiveDocId}" has no linked primary documents in the current scope; search/read primary documents directly.`,
              },
            ],
            details: failDetails,
          };
        }

        const remainingReadBytes = Math.max(
          0,
          budget.ledger.max_read_bytes - (budget.ledger.used_read_bytes + inFlightReadBytes),
        );
        if (!isJevRead && remainingReadBytes <= 0) {
          const failDetails: PiikaToolResultDetails = {
            retrievedDocids: [],
            corpus_version: store.corpusVersion,
            piSearchFailure: {
              code: "tool_execution_failed",
              toolName: "read_node",
              target: "arguments",
            },
          };
          return {
            content: [
              {
                type: "text" as const,
                text: `[GlobalBudgetGate] Read-byte budget exhausted (${budget.ledger.used_read_bytes}/${budget.ledger.max_read_bytes} used, ${inFlightReadBytes} in-flight). Conclude with current receipts.`,
              },
            ],
            details: failDetails,
          };
        }

        const isWikiCardSubtree =
          params.action === "READ_SECTION_SUBTREE" &&
          (readStage1Info?.doc_kind === "wiki_card" || effectiveDocId.startsWith("wiki_"));
        const defaultSubtreeMaxBytes = isWikiCardSubtree ? 32_768 : 8_192;
        const reservedReadBytes = isJevRead
          ? 0
          : Math.min(
              isWikiCardSubtree && params.max_bytes === undefined
                ? 32_768
                : estimateReadNodeReservationBytes(params.action, params.max_bytes),
              remainingReadBytes,
            );
        const effectiveMaxBytes = isJevRead
          ? 0
          : isInspectCard
            ? Math.min(params.max_bytes ?? 550, 1_024, remainingReadBytes)
            : Math.min(params.max_bytes ?? defaultSubtreeMaxBytes, remainingReadBytes);
        if (isJevRead) {
          inFlightJevCalls += 1;
        } else {
          inFlightReadBytes += reservedReadBytes;
        }

        let res: Awaited<ReturnType<typeof store.readNodeAsync>>;
        try {
          res = await store.readNodeAsync(
            {
              action: params.action,
              doc_id: effectiveDocId,
              chunk_id: params.chunk_id,
              section_id: params.section_id,
              ...(isJevRead ? {} : { max_bytes: effectiveMaxBytes }),
              query_context: params.query_context,
              reason: params.reason,
            },
            signal,
          );
        } finally {
          if (isJevRead) {
            inFlightJevCalls = Math.max(0, inFlightJevCalls - 1);
          } else {
            inFlightReadBytes = Math.max(0, inFlightReadBytes - reservedReadBytes);
          }
        }
        if (signal?.aborted) {
          throw new Error("read_node aborted via AbortSignal.");
        }

        if (!res.found || !res.receipt) {
          telemetry.readTraces.push({
            turn_index: ledger.turnCount,
            action: params.action,
            doc_id: params.doc_id,
            chunk_id: params.chunk_id,
            section_id: params.section_id,
            bytes_read: 0,
            found: false,
          });
          const failDetails: PiikaToolResultDetails = {
            retrievedDocids: [],
            corpus_version: store.corpusVersion,
            piSearchFailure: {
              code: "tool_execution_failed",
              toolName: "read_node",
              target: "arguments",
            },
          };
          return {
            content: [
              {
                type: "text" as const,
                text: `[read_node NOT_FOUND] ${res.error_message ?? "Target node not found."}`,
              },
            ],
            details: failDetails,
          };
        }

        if (params.action === "JEV_SCORE_DOC_SECTIONS") {
          budget.recordJevCall();
        }
        budget.recordReadBytes(res.bytes_read);
        readsSinceLastSearch += 1;
        const r = res.receipt;
        const postReadStage1 = readStage1Info ?? store.getDocumentStage1Info?.(res.doc_id);
        const isPrimaryBodyRead =
          !isJevRead &&
          !isInspectCard &&
          postReadStage1?.doc_kind !== "wiki_card" &&
          res.bytes_read > 0;
        if (isPrimaryBodyRead) {
          zeroGainReadsCount += 1;
          zeroGainReadBytes += res.bytes_read;
        }
        const recordedEvidenceText = res.doc_title
          ? `[Document: ${res.doc_title}]\n${res.utf8_text}`
          : res.utf8_text;
        if (postReadStage1?.doc_kind !== "wiki_card") {
          slotGraph.recordReadEvidence(r, recordedEvidenceText);
        }
        telemetry.readTraces.push({
          turn_index: ledger.turnCount,
          action: params.action,
          doc_id: res.doc_id,
          chunk_id: params.chunk_id,
          section_id: params.section_id ?? r.section_id,
          receipt_id: r.receipt_id,
          bytes_read: res.bytes_read,
          found: true,
        });

        const hasValidReadRange =
          r.actual_read_ranges.length > 0 && r.actual_read_ranges[0]![1] > r.actual_read_ranges[0]![0];
        const lineRange = hasValidReadRange
          ? computeReadSliceLineRange(
              store,
              res.doc_id,
              r.actual_read_ranges[0]![0],
              r.actual_read_ranges[0]![1],
              res.utf8_text,
            )
          : undefined;
        const docCiteTag = lineRange
          ? ` | doc_cite=[${res.doc_id}#L${lineRange.startLine}-L${lineRange.endLine}]`
          : "";
        const citeSuffix =
          hasValidReadRange
            ? ` | cite=[${res.doc_id}:${r.section_id ?? params.section_id ?? "root"}:${params.action === "READ_CHUNK" && params.chunk_id ? params.chunk_id : "section"}@${r.actual_read_ranges[0]![0]}-${r.actual_read_ranges[0]![1]}]`
            : "";
        const readDocIdsSet = new Set(store.getIssuedReceipts().map((rec) => rec.doc_id));
        const relatedHints =
          params.action !== "JEV_SCORE_DOC_SECTIONS" && typeof store.getRelatedDocumentHints === "function"
            ? store.getRelatedDocumentHints(res.doc_id, implicitScopeSet, 6, readDocIdsSet)
            : [];
        const relatedHintsLine =
          relatedHints.length > 0
            ? `[Related Unread Corpus Articles: ${relatedHints
                .map((h) => `doc=${h.doc_id} "${h.title}" (${h.reason})`)
                .join("; ")}]`
            : undefined;
        const nextChain: string[] = [];
        if (postReadStage1?.next_in_thread_doc_id && typeof store.getDocumentStage1Info === "function") {
          const chainSeen = new Set<string>([res.doc_id]);
          let curId: string | undefined = postReadStage1.next_in_thread_doc_id;
          while (curId && !chainSeen.has(curId) && nextChain.length < 4) {
            chainSeen.add(curId);
            if (!implicitScopeSet || implicitScopeSet.has(curId)) {
              nextChain.push(curId);
            }
            curId = store.getDocumentStage1Info(curId)?.next_in_thread_doc_id;
          }
        }
        const threadParts = [
          postReadStage1?.prev_in_thread_doc_id ? `prev=${postReadStage1.prev_in_thread_doc_id}` : "",
          postReadStage1?.next_in_thread_doc_id ? `next=${postReadStage1.next_in_thread_doc_id}` : "",
          nextChain.length > 1 ? `next_chain=${JSON.stringify(nextChain)}` : "",
          postReadStage1?.thread_opener_doc_id ? `opener=${postReadStage1.thread_opener_doc_id}` : "",
        ].filter(Boolean);
        const threadContinuationLine =
          threadParts.length > 0
            ? `[Thread Continuation: ${threadParts.join(" | ")}] (call read_node on next=... when thread replies elaborate or update this message)`
            : undefined;

        const outlineBySectionId = new Map<string, string>();
        for (const ol of res.section_outline) {
          const clean = ol.trim();
          const sp = clean.indexOf(" ");
          if (sp > 0) {
            outlineBySectionId.set(clean.slice(0, sp), clean);
          }
        }
        const unreadChildDisplay = r.unread_child_section_ids.map(
          (sid) => outlineBySectionId.get(sid) ?? sid,
        );

        let inspectNavMapBlock: string | undefined;
        if (isInspectCard) {
          const navLines: string[] = [];
          if (postReadStage1?.applicability_scope) {
            navLines.push(`Applicability Scope: ${postReadStage1.applicability_scope}`);
          }
          if (postReadStage1?.summary) {
            navLines.push(`AI_Nav_Hint (non-authoritative 3rd-party index — verify raw sections): ${postReadStage1.summary}`);
          }
          if (postReadStage1?.temporal_or_status) {
            navLines.push(`Temporal/Status: ${postReadStage1.temporal_or_status}`);
          }
          if (res.section_outline.length > 0) {
            const sumByHeading = new Map(
              (postReadStage1?.section_summaries ?? []).map((ss) => [
                ss.heading.toLowerCase(),
                ss.summary,
              ]),
            );
            const secLines = res.section_outline.map((ol) => {
              const lowerOl = ol.toLowerCase();
              for (const [hd, sm] of sumByHeading.entries()) {
                if (lowerOl.includes(hd)) {
                  return `  ${ol} — ${sm}`;
                }
              }
              return `  ${ol}`;
            });
            navLines.push(`Sections (${res.section_outline.length}):\n${secLines.join("\n")}`);
          }
          if (navLines.length > 0) {
            inspectNavMapBlock = `[Document Navigation Map]\n${navLines.join("\n")}`;
          }
        }

        const zeroGainGateWarning =
          slotGraphEnabled && zeroGainReadsCount >= 5 && zeroGainReadBytes >= 14_336
            ? `[Controller Zero-Gain Read Gate] ${zeroGainReadsCount} primary reads (${zeroGainReadBytes}B) since your last SlotGraph progress. Call \`update_slot_graph\` to record resolved entities/evidence_pointers (unlocking +16KB read bonus per resolved slot), or pivot \`bm25_search\` instead of scanning another unverified doc.`
            : undefined;
        const stopLossHint =
          slotGraphEnabled && readsSinceLastSearch >= 3 && slotGraph.getResolvedSlotCount() === 0
            ? `[Stop-Loss Hint] You have read ${readsSinceLastSearch} nodes from the current search batch without resolving a slot. Avoid reading more off-target sections from the same batch — either run 1 broadened/synonym bm25_search rewrite (if search budget remains) or conclude/abstain from verified ReadReceipts.`
            : undefined;
        budget.refreshWallClock();
        const postReadRemainingWallMs =
          budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
        const gentleReadTimeNotice = buildGentleTimeHeadroomNotice(
          postReadRemainingWallMs,
          budget.ledger.max_wall_clock_ms,
        );
        const textOut = [
          `[read_node ${params.action} | doc=${res.doc_id} "${res.doc_title}" | path="${res.heading_path}"]`,
          `[ReadReceipt: ${r.receipt_id}${docCiteTag} | ranges=${JSON.stringify(r.actual_read_ranges)} | bytes=${res.bytes_read} | sha256=${r.sha256_prefix} | truncated=${r.is_truncated}${citeSuffix}]`,
          ...(inspectNavMapBlock ? [inspectNavMapBlock] : []),
          ...(unreadChildDisplay.length > 0
            ? [`[Unread Child Sections: ${unreadChildDisplay.join(" | ")}]`]
            : []),
          ...(threadContinuationLine ? [threadContinuationLine] : []),
          ...(relatedHintsLine ? [relatedHintsLine] : []),
          ...(res.reconstructed_table_header
            ? [`[Reconstructed Table Header]\n${res.reconstructed_table_header}`]
            : []),
          ...(zeroGainGateWarning ? [zeroGainGateWarning] : []),
          ...(stopLossHint ? [stopLossHint] : []),
          ...(gentleReadTimeNotice ? [gentleReadTimeNotice] : []),
          `---`,
          res.utf8_text,
        ].join("\n");

        const details: PiikaToolResultDetails & {
          doc_id: string;
          bytes_read: number;
        } = {
          retrievedDocids: [res.doc_id],
          previewedDocids: [res.doc_id],
          corpus_version: store.corpusVersion,
          receipts: [r],
          doc_id: res.doc_id,
          bytes_read: res.bytes_read,
        };

        return {
          content: [{ type: "text" as const, text: textOut }],
          details,
        };
      },
    });

    // ========================================================================
    // Tool 3: submit_reflection (Registered ONLY in V2+ Controller Stages)
    // ========================================================================
    if (flags.enable_revocable_controller) {
      pi.registerTool({
        name: "submit_reflection",
        label: "Update Revocable Belief Ledger & Evidence Roles",
        description:
          "Update revocable BeliefSlots (OPEN/PARTIAL, VERIFY_WITH_RECEIPTS, or REOPEN_ON_COUNTER_EVIDENCE with dependency cascade), classify document utility roles (protecting BRIDGE_CLUE & COUNTER_EVIDENCE from compaction), and select next route.",
        promptSnippet:
          "Record verified slots with ReadReceipts, reopen contradicted slots, tag BRIDGE_CLUE/COUNTER_EVIDENCE, and persist state.",
        parameters: SubmitReflectionSchema,
        async execute(_toolCallId, params, signal, _onUpdate, ctx) {
          if (signal?.aborted || ctx.signal?.aborted) {
            throw new Error("submit_reflection aborted via AbortSignal.");
          }
          ledger.evolvedQ0 = params.updated_q0_statement || ledger.evolvedQ0;
          ledger.lastRouteDecision = params.next_route_decision;

          const verificationWarnings: string[] = [];
          const cascadedReopens: string[] = [];

          for (const upd of params.slot_updates ?? []) {
            if (upd.action === "OPEN_OR_PARTIAL") {
              ledger.upsertSlot({
                slot_id: upd.slot_id,
                description: upd.description,
                depends_on_slots: upd.depends_on_slots,
                status: upd.values.length > 0 ? "PARTIAL" : "NULL",
                k_candidate_values: upd.values,
              });
            } else if (upd.action === "VERIFY_WITH_RECEIPTS") {
              const v = ledger.verifySlotWithReceipts({
                slot_id: upd.slot_id,
                description: upd.description,
                depends_on_slots: upd.depends_on_slots,
                values: upd.values,
                receipt_ids: upd.receipt_ids,
                store,
                requireValidReceipts: flags.enable_lightweight_verifier,
              });
              if (!v.accepted && v.error) {
                verificationWarnings.push(v.error);
              }
            } else if (upd.action === "REOPEN_ON_COUNTER_EVIDENCE") {
              const reason = upd.reopen_reason ?? "Counter-evidence or supersession detected";
              const r = ledger.applyCounterEvidence({
                slot_id: upd.slot_id,
                counter_receipt_ids: upd.receipt_ids,
                reason,
              });
              const fsmReopened = slotGraph.applyReopen(upd.slot_id, reason);
              cascadedReopens.push(...r.reopened_slot_ids, ...fsmReopened);
            }
          }

          telemetry.reopenedSlotCount += new Set(cascadedReopens).size;
          telemetry.resolvedSlotCount = slotGraph.getResolvedSlotCount();

          if (flags.enable_entity_wiki_card && params.wiki_cards) {
            for (const card of params.wiki_cards) {
              ledger.upsertWikiCard(card);
            }
          }

          for (const note of params.reading_notes) {
            ledger.recordDocumentEvidence({
              doc_id: note.doc_id,
              doc_title: note.doc_title,
              visited_nodes: note.visited_nodes,
              utility_role: note.utility_role,
              agent_summary_note: note.agent_summary_note,
              receipt_ids: note.receipt_ids,
              updated_at_turn: ledger.turnCount,
            });
          }

          const progress = ledger.computeProgressSnapshot();
          const savedPath = ledger.persistMarkdown(ctx.cwd, slotGraph);

          const summaryLines = [
            `[BeliefLedger Updated | Route=${params.next_route_decision}]`,
            `- Non-Monotonic Progress: ${progress.verified_slots}/${progress.total_slots} verified (${(progress.non_monotonic_coverage_ratio * 100).toFixed(1)}%, delta=${progress.delta_from_prev_turn >= 0 ? "+" : ""}${progress.delta_from_prev_turn})`,
            ...(cascadedReopens.length > 0
              ? [`- Reopened Slots (with dependency cascade): ${[...new Set(cascadedReopens)].join(", ")}`]
              : []),
            ...(verificationWarnings.length > 0
              ? [`- Verifier Warnings: ${verificationWarnings.join(" | ")}`]
              : []),
            `- State persisted to: ${savedPath}`,
          ];

          return {
            content: [{ type: "text" as const, text: summaryLines.join("\n") }],
            details: {
              progress,
              reopened_slots: [...new Set(cascadedReopens)],
              verification_warnings: verificationWarnings,
              saved_state_path: savedPath,
            },
          };
        },
      });
    }

    // ========================================================================
    // Tool 3a: compute_helper (Zero-I/O Deterministic Date, Timeline, & Math Tool)
    // ========================================================================
    if (enableComputeHelper) {
      pi.registerTool({
        name: "compute_helper",
        label: "Deterministic Date, Timeline & Math Helper",
        description:
          "Perform exact deterministic UTC calendar date differences (date_diff), date offsets (date_offset), chronological event sorting (sort_events), and arithmetic expression evaluation (eval_math) with zero corpus I/O.",
        promptSnippet:
          "Use compute_helper for date_diff, date_offset, sort_events, or eval_math instead of manual date/number arithmetic.",
        parameters: ComputeHelperSchema,
        async execute(_toolCallId, params, signal) {
          if (signal?.aborted) {
            throw new Error("compute_helper aborted via AbortSignal.");
          }
          const out = executeComputeHelper(params);
          computedValuesLog.push(out.text);
          budget.refreshWallClock();
          const postComputeRemainingWallMs =
            budget.ledger.max_wall_clock_ms - budget.ledger.elapsed_wall_clock_ms;
          const headroomNotice = buildGentleTimeHeadroomNotice(
            postComputeRemainingWallMs,
            budget.ledger.max_wall_clock_ms,
          );
          const timeNotice = headroomNotice ? `\n${headroomNotice}` : "";
          return {
            content: [{ type: "text" as const, text: `${out.text}${timeNotice}` }],
            details: out.details,
          };
        },
      });
    }

    // ========================================================================
    // Tool 3b: update_slot_graph (Zero-Token DAG & Provenance FSM)
    // ========================================================================
    if (slotGraphEnabled) {
      pi.registerTool({
        name: "update_slot_graph",
        label: "Update Multi-Hop SlotGraph FSM & Entity Resolutions",
        description:
          "Maintain the multi-hop dependency DAG (`depends_on`), enforce downstream gating until upstream hops are `resolved`, verify ReadReceipt provenance, and track compact EntityWikiCard ambiguity/aliases.",
        promptSnippet:
          "Register or advance SlotGraph nodes (`depends_on`), ReadReceipt-backed `resolved_entity` bindings, and CompactEntityResolution entries.",
        parameters: UpdateSlotGraphToolInputSchema,
        async execute(_toolCallId, rawParams, signal, _onUpdate, ctx) {
          if (signal?.aborted || ctx.signal?.aborted) {
            throw new Error("update_slot_graph aborted via AbortSignal.");
          }

          const params = normalizeUpdateSlotGraphInput(rawParams as UpdateSlotGraphToolInput);
          const result = await slotGraph.applyUpdate(params, {
            m3Client: options.m3Client,
            signal,
          });
          const stats = slotGraph.getStats();
          telemetry.blockedSlotAttempts = stats.blocked_slot_attempts;
          telemetry.resolvedSlotCount = stats.resolved_slot_count;
          let bonusGrantedBytes = 0;
          if (result.accepted) {
            telemetry.slotGraphUpdates = (telemetry.slotGraphUpdates ?? 0) + 1;
            ledger.persistMarkdown(ctx.cwd, slotGraph);
            let newPointerCount = 0;
            const newlyResolved: string[] = [];
            for (const s of slotGraph.getSlots()) {
              for (const ptr of s.evidence_pointers ?? []) {
                if (!seenSlotPointers.has(ptr)) {
                  seenSlotPointers.add(ptr);
                  newPointerCount += 1;
                }
              }
              if (s.status === "resolved" && !rewardedSlotIds.has(s.slot_id)) {
                rewardedSlotIds.add(s.slot_id);
                newlyResolved.push(s.slot_id);
                bonusGrantedBytes += budget.grantIncentiveReadBonus(16_384, 131_072);
              }
            }
            if (newPointerCount > 0 || newlyResolved.length > 0) {
              zeroGainReadsCount = 0;
              zeroGainReadBytes = 0;
            }
          }

          const formattedErrors = result.errors.map(formatSlotGraphRejectionError);
          const bonusTag =
            bonusGrantedBytes > 0
              ? ` | budget_bonus=+${bonusGrantedBytes}B (max_read=${budget.ledger.max_read_bytes})`
              : "";
          const statusBanner = result.accepted
            ? `[SlotGraph Updated | active=${result.active_slot_id ?? "none"} | ready=${JSON.stringify(result.ready_slot_ids)} | resolved=${result.resolved_slot_count}/${stats.total_slot_count}${result.validated_remotely ? " | m3_validated=true" : ""}${bonusTag}]`
            : `[SlotGraph Rejected] ${formattedErrors.join(" | ")}`;

          return {
            content: [{ type: "text" as const, text: statusBanner }],
            details: {
              ...result,
              stats,
            },
          };
        },
      });
    }

    // ========================================================================
    // Tool 4: dispatch_breakthrough_subagent (Registered ONLY in V4+)
    // ========================================================================
    if (flags.enable_breakthrough_subagent) {
      pi.registerTool({
        name: "dispatch_breakthrough_subagent",
        label: "Dispatch Bounded Breakthrough Lead Subagent",
        description:
          "Dispatch an isolated read-only subagent sharing the parent GlobalBudgetLedger to verify an unexpected high-value lead and return ReadReceipt-grounded findings.",
        promptSnippet:
          "Verify a side-branch document/section lead within shared budget and collect verified ReadReceipts.",
        parameters: DispatchBreakthroughSubagentSchema,
        async execute(_toolCallId, params, signal) {
          const report = await subagentManager.dispatch(params, signal);
          if (!report.accepted) {
            return {
              content: [
                {
                  type: "text" as const,
                  text: `[Subagent Rejected/Blocked] ${report.error ?? "Unknown error"}`,
                },
              ],
              details: { accepted: false, error: report.error },
            };
          }
          for (const rec of report.receipts) {
            slotGraph.recordReadEvidence(rec, report.summary);
            const recBytes = rec.actual_read_ranges.reduce(
              (acc, [s, e]) => acc + Math.max(0, e - s),
              0,
            );
            telemetry.readTraces.push({
              turn_index: ledger.turnCount,
              action: "SUBAGENT_READ",
              doc_id: rec.doc_id,
              section_id: rec.section_id,
              receipt_id: rec.receipt_id,
              bytes_read: recBytes,
              found: true,
            });
          }
          return {
            content: [
              {
                type: "text" as const,
                text: `${report.summary}\n[Subagent Receipts: ${report.receipts.map((r) => r.receipt_id).join(", ")}]`,
              },
            ],
            details: {
              accepted: true,
              retrievedDocids: [params.doc_id],
              corpus_version: store.corpusVersion,
              receipts: report.receipts,
            },
          };
        },
      });
    }

    // ========================================================================
    // Tool 5: query_entity_ledger (Registered ONLY when snapshot has `kg_events`)
    // ========================================================================
    if (typeof store.queryKgEvents === "function" && store.hasKgEvents?.() === true) {
      const QueryEntityLedgerSchema = Type.Object({
        entity_query: Type.Optional(
          Type.String({ description: "Case-insensitive substring match against entity_name or event summary." }),
        ),
        partition_key: Type.Optional(
          Type.String({ description: "Exact partition key filter when known." }),
        ),
        actor: Type.Optional(
          Type.String({ description: "Case-insensitive substring match against actor." }),
        ),
        lifecycle_state: Type.Optional(
          Type.String({
            description:
              "Optional lifecycle filter: CONFIRMED_FACT, PROPOSED, DECIDED, IN_PROGRESS, COMPLETED_SUCCEEDED, ATTEMPT_FAILED, REPEATED_FAILURE, or SUPERSEDED.",
          }),
        ),
        date_from: Type.Optional(Type.String({ description: "Inclusive lower ISO date bound (YYYY-MM-DD)." })),
        date_to: Type.Optional(Type.String({ description: "Inclusive upper ISO date bound (YYYY-MM-DD)." })),
        limit: Type.Optional(Type.Number({ minimum: 1, maximum: 100 })),
      });

      pi.registerTool({
        name: "query_entity_ledger",
        label: "Query Structured Entity Timeline Ledger",
        description:
          "Read-only chronological query over compiled `kg_events` to enumerate cross-document entities, acquisitions, counts, lifecycle transitions (SUPERSEDED / ATTEMPT_FAILED), and source document pointers without consuming search or read budgets.",
        promptSnippet:
          "Filter compiled entity timeline events by entity_query, partition_key, actor, lifecycle_state, or date range.",
        parameters: QueryEntityLedgerSchema,
        async execute(_toolCallId, params) {
          telemetry.queryEntityLedgerCalls = (telemetry.queryEntityLedgerCalls ?? 0) + 1;
          const rows = store.queryKgEvents!({
            entityQuery: params.entity_query,
            partitionKey: params.partition_key,
            actor: params.actor,
            lifecycleState: params.lifecycle_state,
            dateFrom: params.date_from,
            dateTo: params.date_to,
            allowedDocIds: implicitScopeSet,
            limit: Math.max(1, Math.min(Math.trunc(params.limit ?? 40), 100)),
          });
          const lines = rows.map(
            (r) =>
              `[${r.iso_date || "undated"}] (${r.lifecycle_state}) Entity="${r.entity_name}" | actor=${r.actor || "-"} | source=[${r.source_doc_id}#L${r.start_line}-L${r.end_line}] | ${r.summary}`,
          );
          const header = `[Entity Ledger Query | matches=${rows.length}]`;
          const footer =
            rows.length > 0
              ? "Verify decisive facts via `read_node` on the listed `source_doc_id` records before citing."
              : "No matching `kg_events` entries found; try broader terms or `bm25_search`.";
          return {
            content: [
              {
                type: "text" as const,
                text: `${header}\n${lines.join("\n")}${lines.length > 0 ? "\n" : ""}${footer}`,
              },
            ],
            details: {
              corpus_version: store.corpusVersion,
              match_count: rows.length,
              source_doc_ids: [...new Set(rows.map((r) => r.source_doc_id))],
            },
          };
        },
      });
    }
  };
}

export default createRetrievalHarnessExtension();
