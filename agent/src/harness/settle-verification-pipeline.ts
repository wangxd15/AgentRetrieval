/**
 * Multi-Layer Settle Verification Pipeline (`harness/settle-verification-pipeline.ts`).
 *
 * Implements `agent_before_settle` across Layers 1 -> 2a -> 2b -> 2b.5 -> 2b.6 -> 2c -> 3,
 * driven generically by `ctx.policy` (`abstentionMode: "strict" | "best_effort"`, etc.).
 */

import { boundedSlice } from "./bounded-slice.ts";
import type {
  PreDeliveryEvaluatorCandidate,
  PreDeliveryEvaluatorWikiLead,
  PreDeliveryVerifierTools,
} from "../contracts/harness.ts";
import type { ReadReceipt } from "../contracts/storage.ts";
import { parseBracketBytePointerBody } from "../primitives/schemas.ts";
import {
  extractAnchorDateUtc,
  resolveRelativeDateExpressions,
} from "../shared/relative-date-resolver.ts";
import {
  buildProportionalVerifiedReadExcerpts,
  validateCleanFinalizerCitations,
} from "./clean-context-excerpts.ts";
import { sanitizeBoxedLatex } from "./auxiliary-verifiers.ts";
import type { ComputeHelperInput } from "./compute-provider.ts";
import { readVerifiedSlicesReadOnly } from "./jev-semantic-verifier.ts";
import type { HarnessSessionContext } from "./session-context.ts";

const SETTLE_ABSTENTION_RE =
  /\b(insufficient(?:\\?\s+|_)evidence|unanswerable|unable(?:\\?\s+|_)to(?:\\?\s+|_)(?:determine|answer|verify|confirm)|cannot(?:\\?\s+|_)be(?:\\?\s+|_)(?:determined|answered)|not\s+enough\s+information|no\s+(?:relevant\s+)?(?:information|evidence)\s+found|do\s+not\s+contain)\b/i;

const SOFT_ABSTENTION_OR_AMBIGUITY_RE =
  /\b(?:(?:the\s+)?(?:corpus|documents?|excerpts?|notes?|sources?|records?|playbook|pages?)\s+(?:(?:do|does|did|don't|doesn't)\s+not|never|fails?\s+to)\s+(?:confirms?|specif(?:y|ies)|identif(?:y|ies)|defines?|gives?|states?|provides?|names?|establish(?:es)?|includes?)\b|\bno\s+(?:verified\s+|matching\s+|single\s+)?(?:document|excerpt|meeting|page|source|record|note|[\w\s]{1,20}?format)\b[^.\n]{0,55}\b(?:confirm|define|give|specif|is\s+final|identif|mention)|(?:sources?|documents?)\s+disagree|(?:none\s+is\s+(?:marked|confirmed|identified)\s+as\s+(?:the\s+)?(?:final|current|authoritative)|does\s+not\s+identify\s+one\s+as\s+the\s+current|no\s+[\w\s]{1,25}\s+is\s+final)|i\s+need\s+you\s+to\s+confirm\s+which|please\s+confirm\s+which|either\s+\*{0,2}[A-Z][^\n]{2,40}\s+or\s+\*{0,2}[A-Z][^\n]{2,40}\s*[.,]\s*(?:both\s+fit|which\s+one))\b/i;

const BOXED_SPAN_RE = /\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}/g;

const CF_TRUNCATION_VISIBILITY_DENIAL_RE =
  /\b(?:(?:the\s+)?(?:read\s+|visible\s+|provided\s+)?excerpts?\s+(?:I\s+can\s+read\s+)?(?:do|does)\s+not\s+(?:confirm|contain|state|mention|show|specify|include|give|verify|support)|no\s+(?:read\s+|visible\s+)?excerpt\s+(?:supports?|contains?|shows?|confirms?|mentions?|gives?|provides?)|not\s+in\s+the\s+visible\s+text|(?:the\s+)?visible\s+part\s+of\b[^.\n]{0,80}\b(?:but\s+not|does\s+not|do\s+not|lacks?|without)\b|truncated\s+excerpts?|so\s+I\s+withdraw\s+it|does\s+not\s+answer\s+this\s+question)\b/i;

function isRawJsonObjectResponse(text: string): boolean {
  let trimmed = text.trim();
  const fenced = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenced) {
    trimmed = fenced[1]!.trim();
  }
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
    return false;
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return Boolean(parsed) && typeof parsed === "object" && !Array.isArray(parsed);
  } catch {
    return false;
  }
}

function countDocLineCitations(text: string): number {
  const lineMatches = text.match(/\[[A-Za-z0-9_./:-]+#L\d+(?:-L?\d+)?\]/g) ?? [];
  const byteMatches = text.match(/\[[^[\]\s@]+?@\d+-\d+\]/g) ?? [];
  return lineMatches.length + byteMatches.length;
}

function findUnreadReferencedCandidates(
  ctx: HarnessSessionContext,
  readDocIds: ReadonlySet<string>,
  readNormalizedTitles: ReadonlySet<string>,
): Array<{ doc_id: string; title: string; best_rank: number }> {
  const receipts = ctx.store.getIssuedReceipts();
  if (receipts.length === 0) return [];
  const readTextLower = readVerifiedSlicesReadOnly(ctx.store, receipts).toLowerCase();
  if (!readTextLower) return [];

  const matches: Array<{ doc_id: string; title: string; best_rank: number }> = [];
  const candidates = [...ctx.surfacedCandidatesMap.values()].sort((a, b) => a.best_rank - b.best_rank);
  for (const c of candidates) {
    if (c.best_rank > 60 || readDocIds.has(c.doc_id)) continue;
    const normTitle = c.title
      .toLowerCase()
      .replace(/\s+/g, " ")
      .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "")
      .trim();
    const idHit = readTextLower.includes(c.doc_id.toLowerCase());
    const titleHit =
      normTitle.length >= 14 &&
      !readNormalizedTitles.has(normTitle) &&
      readTextLower.includes(normTitle);
    if (idHit || titleHit) {
      matches.push({ doc_id: c.doc_id, title: c.title, best_rank: c.best_rank });
      if (matches.length >= 6) break;
    }
  }
  return matches;
}

function hasNonAbstentionBoxedAnswer(text: string): boolean {
  const matches = [...text.matchAll(BOXED_SPAN_RE)];
  if (matches.length === 0) return false;
  const inner = (matches[matches.length - 1]![1] ?? "").trim();
  return inner.length > 0 && !isBoxedAbstention(text);
}

function isBoxedAbstention(text: string): boolean {
  const matches = [...text.matchAll(BOXED_SPAN_RE)];
  if (matches.length === 0) return false;
  let inner = (matches[matches.length - 1]![1] ?? "").trim();
  const textWrap = inner.match(/^\\text\{([\s\S]*)\}$/);
  if (textWrap) {
    inner = textWrap[1]!.trim();
  }
  inner = inner.replace(/\\\s+/g, " ").trim();
  return /^(?:insufficient\s+evidence|unable\s+to\s+(?:determine|answer|verify|confirm)|cannot\s+be\s+(?:determined|answered)|not\s+(?:specified|stated|mentioned|provided|disclosed)|no\s+(?:verified|grounded|supported|definitive|confirmed)\s+answer|no\s+answer(?:\s+found)?|unverified|cannot\s+verify|unknown|none|n\/a)$/i.test(
    inner,
  );
}

function isPremiseRefutedAbstention(text: string): boolean {
  const abstains = SETTLE_ABSTENTION_RE.test(text) || isBoxedAbstention(text);
  if (!abstains) return false;
  return /\b(?:premise\s+does\s+not\s+match|premise\s+mismatch|subject\s+mismatch|belongs?\s+to\b[^.\n]{0,40}\bnot\b|rather\s+than\b|,\s*not\s+(?:a\s+|an\s+|the\s+)?[A-Za-z]+)/i.test(
    text,
  );
}

function detectBoxAbsenceConfession(text: string): string | undefined {
  const matches = [...text.matchAll(BOXED_SPAN_RE)];
  if (matches.length === 0 || isBoxedAbstention(text)) return undefined;
  const outsideProse = text.replace(BOXED_SPAN_RE, " ").trim();
  if (!outsideProse) return undefined;
  const confessionRe =
    /\b(?:the\s+)?(?:verified\s+)?(?:excerpts?|passages?|text|transcript|conversation|sources?|documents?|evidence|search(?:es)?|records?|snippets?|results?)(?:\s+[^.\n]{0,80}\b(?:and|but|yet)\s+|\s+)(?:do|does|did)\s+not\s+(?:state|specify|mention|identify|indicate|establish|say|give|surface|confirm|contain|provide|show)\b/i;
  const m = outsideProse.match(confessionRe);
  return m ? m[0] : undefined;
}

function detectBoxProseContradiction(text: string): string | undefined {
  const matches = [...text.matchAll(BOXED_SPAN_RE)];
  if (matches.length === 0 || isBoxedAbstention(text)) return undefined;
  const outsideProse = text.replace(BOXED_SPAN_RE, " ").trim();
  if (!outsideProse) return undefined;
  const plainProse = outsideProse.replace(/[*_`]+/g, "");
  const patterns: ReadonlyArray<RegExp> = [
    /\b(?:are|is|was|were|belongs?\s+to|as|from)\s+[A-Z][A-Za-z]+(?:'s|’s)?[^.\n]{0,45},\s*not\s+[A-Z][A-Za-z]+(?:'s|’s)?\b/,
    /\b[A-Z][A-Za-z]+,\s*not\s+[A-Z][A-Za-z]+,\s*(?:is|was|organized|owned|hosted|attended|did|performed)\b/,
    /\b(?:for|to|of)\s+(?:his|her|their)\s+[a-z\s]{2,25}(?:,\s*not\s+[A-Z][A-Za-z]+|rather\s+than\s+[A-Z][A-Za-z]+)/i,
    /\b(?:subject|speaker|entity|premise)\s+(?:attribution|identity)\s+is\s+(?:wrong|incorrect|mismatched)\b/i,
  ];
  for (const re of patterns) {
    const m = plainProse.match(re);
    if (m) return m[0];
  }
  const boxedInner = (matches[matches.length - 1]![1] ?? "").replace(/\\text\{([\s\S]*)\}/, "$1").trim();
  const boxedWordCount = boxedInner.split(/\s+/).filter(Boolean).length;
  const denialMatch = plainProse.match(
    /\b(?:the\s+)?(?:excerpts?|passages?|text|transcript|conversation|source|documents?|corpus|records?|notes?|materials?)\s+(?:(?:do|does|did)\s+not|never|fails?\s+to)\s+(?:states?|specif(?:y|ies)|mentions?|identif(?:y|ies)|indicates?|establish(?:es)?|says?|confirms?|contains?)\b/i,
  );
  if (denialMatch) {
    const tailAfterMatch = plainProse.slice((denialMatch.index ?? 0) + denialMatch[0].length);
    const isNarrowSubGranularityCaveat =
      boxedWordCount >= 3 &&
      /^\s+(?:a|an|the)?\s*(?:city|country|street|address|exact\s+(?:city|address|street|time|hour)|specific\s+(?:city|address|country|street)|further\s+details?)\b/i.test(
        tailAfterMatch,
      );
    if (!isNarrowSubGranularityCaveat) {
      return denialMatch[0];
    }
  }
  return undefined;
}

export async function handleBeforeSettle(
  ctx: HarnessSessionContext,
  event: {
    outcome?: string;
    context: { contextMessages: unknown[] };
  },
) {
  const semanticRepairAttempts = Math.max(
    0,
    ctx.settleRepairAttempts - ctx.waveBoundaryExpansionAttempts - ctx.formatAndReceiptRepairAttempts,
  );
  const citationOnlyFinalPass = semanticRepairAttempts === 2;
  if (
    (!ctx.flags.enable_lightweight_verifier && !ctx.flags.enable_revocable_controller) ||
    event.outcome !== "completed" ||
    semanticRepairAttempts >= 3 ||
    ctx.settleRepairAttempts >= 6 ||
    (citationOnlyFinalPass && !ctx.flags.enable_lightweight_verifier)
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
  const buildRepair = (
    customType: string,
    content: string,
    opts?: { isFormatOrReceipt?: boolean },
  ) => {
    ctx.settleRepairAttempts += 1;
    ctx.telemetry.settleRepairCount += 1;
    if (opts?.isFormatOrReceipt && ctx.formatAndReceiptRepairAttempts < 2) {
      ctx.formatAndReceiptRepairAttempts += 1;
    }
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
      { isFormatOrReceipt: true },
    );
  }

  const bestEffortMode = ctx.policy.abstentionMode === "best_effort";
  ctx.budget.refreshWallClock();
  const settleRemainingMs = ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  if (
    !citationOnlyFinalPass &&
    ctx.formatAndReceiptRepairAttempts === 0 &&
    settleRemainingMs > 12_000 &&
    /\\boxed\{[^}]*?(?:Insufficient\\\s+evidence|Cannot\\\s+be\\\s+determined)/i.test(assistantText)
  ) {
    return buildRepair(
      "verifier-escaped-abstention-box",
      "[Format Guard] Do NOT use TeX backslash-space (`\\ `) inside `\\boxed{...}` (e.g. `\\boxed{Insufficient\\ evidence}`). Immediately re-output your complete standalone final answer using plain `\\boxed{Insufficient evidence}` with a normal ASCII space.",
      { isFormatOrReceipt: true },
    );
  }
  if (
    !citationOnlyFinalPass &&
    ctx.formatAndReceiptRepairAttempts === 0 &&
    settleRemainingMs > 12_000 &&
    /\\boxed\{[^}]*(?:\\text\{|\\\$)/.test(assistantText)
  ) {
    return buildRepair(
      "verifier-tex-wrapper-in-box",
      "[Format Guard] Do NOT use LaTeX wrappers (`\\text{...}`, `\\$`) inside `\\boxed{...}`. Re-output your complete standalone final answer with ONLY the minimal plain-text verbatim answer inside `\\boxed{...}` (no parenthetical glosses or TeX commands) and keep citations/explanation outside `\\boxed{...}`.",
      { isFormatOrReceipt: true },
    );
  }
  if (
    !citationOnlyFinalPass &&
    ctx.formatAndReceiptRepairAttempts === 0 &&
    settleRemainingMs > 12_000 &&
    bestEffortMode &&
    !/\\boxed\{[^}]+\}/.test(assistantText) &&
    !SETTLE_ABSTENTION_RE.test(assistantText)
  ) {
    return buildRepair(
      "verifier-missing-boxed-answer",
      "[Format Guard] This Answerable-Only QA task requires the exact minimal verbatim answer span inside `\\boxed{answer}` with concise explanation and `[doc_id#Lstart-Lend]` citations outside `\\boxed{...}`. Re-output your complete standalone final answer with `\\boxed{...}` now.",
      { isFormatOrReceipt: true },
    );
  }

  const lateSettleBypassMs = ctx.enableLegacyWrapUpBlock ? 38_000 : 28_000;
  let activeSettleRemainingMs = settleRemainingMs;
  if (
    ctx.budget.ledger.max_wall_clock_ms >= 90_000 &&
    activeSettleRemainingMs <= lateSettleBypassMs &&
    ctx.budget.tryExtendDimension(
      "wall_clock_ms",
      ctx.budget.ledger.elapsed_wall_clock_ms + Math.max(90_000, lateSettleBypassMs + 30_000),
      "settle_wall_headroom",
    )
  ) {
    ctx.syncBudgetExtensionsToTelemetry();
    ctx.budget.refreshWallClock();
    activeSettleRemainingMs =
      ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  }
  if (
    ctx.budget.ledger.max_wall_clock_ms >= 90_000 &&
    activeSettleRemainingMs <= lateSettleBypassMs &&
    trimmedDraft.length > 0 &&
    (ctx.telemetry.searchTraces.length > 0 || ctx.telemetry.readTraces.length > 0)
  ) {
    return;
  }

  // Layer 1: receipt & canonical byte-pointer authenticity
  if (ctx.flags.enable_lightweight_verifier) {
    const citedReceipts = [...assistantText.matchAll(/\brcpt_[a-f0-9]{12}\b/g)].map((m) => m[0]);
    const invalidReceipts = citedReceipts.filter((rid) => !ctx.store.verifyReceipt(rid).valid);
    const issuedReceipts = ctx.store.getIssuedReceipts();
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
      const check = ctx.store.verifyByteCitationPointer({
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
        ctx.store as {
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
      const check = ctx.store.verifyByteCitationPointer({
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
    const hasBytePointerFailure = invalidPointers.length > 0;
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
      const guidanceFormat = ctx.slotGraphEnabled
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
        { isFormatOrReceipt: true },
      );
    }
  }

  if (citationOnlyFinalPass) {
    return;
  }

  // Zero-retrieval guard (controller and/or verifier stages)
  if (ctx.telemetry.searchTraces.length === 0 && ctx.telemetry.readTraces.length === 0) {
    return buildRepair(
      "zero-retrieval-guard",
      "[Retrieval Guard] Your draft answered with zero retrieval tool calls. Call `bm25_search` and `read_node` on corpus evidence before settling.",
    );
  }

  if (!ctx.flags.enable_lightweight_verifier) {
    return;
  }

  // Non-abstaining zero-receipt guard after search (navigation wiki_cards do not substitute for primary docs)
  const issuedAllReceipts = ctx.store.getIssuedReceipts();
  const primaryIssuedReceipts = issuedAllReceipts.filter(
    (rec) => ctx.store.getDocumentStage1Info?.(rec.doc_id)?.doc_kind !== "wiki_card",
  );
  if (
    !ctx.zeroPrimaryReceiptWarned &&
    ctx.telemetry.searchTraces.length > 0 &&
    primaryIssuedReceipts.length === 0 &&
    !SETTLE_ABSTENTION_RE.test(assistantText)
  ) {
    ctx.zeroPrimaryReceiptWarned = true;
    return buildRepair(
      "verifier-receipt-repair",
      issuedAllReceipts.length > 0
        ? "[Verifier Gate] You only hold navigation wiki_card ReadReceipt(s). Read the linked primary source document(s) via `read_node` before settling factual claims."
        : "[Verifier Gate] Your draft makes factual claims after searching without any verified ReadReceipt from `read_node`. Call `read_node` on supporting hit(s) before settling, or explicitly state if evidence is insufficient.",
    );
  }

  if (ctx.slotGraphEnabled) {
    const fsmSlots = ctx.slotGraph.getSlots();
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
    const boxedCheck = ctx.extractBoxedValueInline(assistantText);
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
  const unresolvedReopened = ctx.ledger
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

  // Layer 2b: Optional or default JEV semantic/NLI verifier
  ctx.budget.refreshWallClock();
  const remainingEndWallMs = ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  if (
    ctx.effectiveVerifierCheckFn &&
    ctx.jevVerifierRepairAttempts < 1 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || remainingEndWallMs > 55_000)
  ) {
    ctx.telemetry.semanticVerifierChecks = (ctx.telemetry.semanticVerifierChecks ?? 0) + 1;
    const issuedReceipts = ctx.store.getIssuedReceipts();
    const citedDocIds = new Set<string>();
    for (const rec of issuedReceipts) {
      if (assistantText.includes(rec.doc_id) || assistantText.includes(rec.receipt_id)) {
        citedDocIds.add(rec.doc_id);
      }
    }
    const vCheck = await ctx.effectiveVerifierCheckFn({
      draftText: assistantText,
      receipts: issuedReceipts,
      store: ctx.store,
      ledger: ctx.ledger,
      budget: ctx.budget,
      slotGraph: ctx.slotGraph,
      question: ctx.initialQuestionText ?? ctx.ledger.originalQ0,
      capturedEvidenceText: ctx.slotGraph.getPrioritizedReadEvidence(citedDocIds, 32_000),
    });
    if (vCheck.usedJev) {
      ctx.budget.recordJevCall();
    }
    const isOk = vCheck.ok ?? vCheck.passed ?? true;
    if (!isOk) {
      ctx.jevVerifierRepairAttempts += 1;
      ctx.telemetry.semanticVerifierRejections = (ctx.telemetry.semanticVerifierRejections ?? 0) + 1;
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

  ctx.budget.refreshWallClock();
  let evalRemainingMs = ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  if (
    ctx.budget.ledger.max_wall_clock_ms >= 90_000 &&
    evalRemainingMs < 55_000 &&
    ctx.budget.tryExtendDimension(
      "wall_clock_ms",
      ctx.budget.ledger.elapsed_wall_clock_ms + 90_000,
      "pde_wall_headroom",
    )
  ) {
    ctx.syncBudgetExtensionsToTelemetry();
    ctx.budget.refreshWallClock();
    evalRemainingMs = ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  }
  const draftIsAbstention =
    SETTLE_ABSTENTION_RE.test(assistantText) || isBoxedAbstention(assistantText);
  const draftIsSoftRefusalOrAmbiguous =
    !draftIsAbstention && SOFT_ABSTENTION_OR_AMBIGUITY_RE.test(assistantText);

  // Layer 2b.3: Box-vs-Prose Self-Contradiction & Answerable-Only Confession-Guess Guard
  if (
    !draftIsAbstention &&
    ctx.boxContradictionGuardAttempts < 1 &&
    semanticRepairAttempts < 2
  ) {
    if (bestEffortMode) {
      const confessionCue = detectBoxAbsenceConfession(assistantText);
      if (confessionCue) {
        ctx.boxContradictionGuardAttempts += 1;
        return buildRepair(
          "verifier-box-absence-guess-repair",
          `[Answerable-Only Confession-Guess Guard] Your explanation states "${confessionCue}", yet commits an unverified span inside \`\\boxed{...}\`. Because this task assumes an answerable primary-source chain, do NOT guess or invent a missing bridge. Identify the broken hop in \`Step 1 -> Step 2...\`, run a targeted follow-up \`bm25_search\` (with alternative keywords, entity anchors, or \`ripgrep_pattern\`) and \`read_node\` NOW to locate the verified primary document, then settle with an evidence-backed \`\\boxed{...}\`.`,
        );
      }
    } else {
      const contradictionCue = detectBoxProseContradiction(assistantText);
      if (contradictionCue) {
        ctx.boxContradictionGuardAttempts += 1;
        return buildRepair(
          "verifier-box-prose-contradiction",
          `[Box-vs-Prose Consistency Check] Your explanation explicitly notes "${contradictionCue}", which contradicts committing a non-abstention entity inside \`\\boxed{...}\`. Audit \`Step 1 -> Step 2...\`: if primary evidence attributes the event/attribute to another subject or lacks the defining link, put \`\\boxed{Insufficient evidence}\` FIRST followed by a 1-sentence broken-step explanation and its \`[doc_id#Lstart-Lend]\` citation; otherwise, if every step truly closes for Q0's exact subject, remove the contradictory disclaimer and place the exact grounded span FIRST inside \`\\boxed{...}\`.`,
        );
      }
    }
  }

  // Layer 2b.4: Rolling-Wave Boundary Expansion Check (decoupled from PDE repair quota)
  if (
    semanticRepairAttempts < 2 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 45_000)
  ) {
    const waveReminder = ctx.planMonitor.checkWaveBoundaryBeforeSettle({
      remainingWallMs: evalRemainingMs,
      draftIsAbstention,
      draftIsPremiseRefutedAbstention: isPremiseRefutedAbstention(assistantText),
    });
    if (waveReminder) {
      ctx.waveBoundaryExpansionAttempts += 1;
      return buildRepair("rolling-wave-boundary-expansion", waveReminder);
    }
  }

  // Shared read state & cross-document reference scan for Layer 2b.5 & Layer 2c
  const readDocIdsForSettle = new Set<string>([
    ...ctx.store.getIssuedReceipts().map((r) => r.doc_id),
    ...ctx.telemetry.readTraces.filter((rt) => rt.found).map((rt) => rt.doc_id),
  ]);
  const readNormalizedTitlesForSettle = new Set<string>();
  for (const docId of readDocIdsForSettle) {
    const isWiki =
      docId.startsWith("wiki_") || ctx.store.getDocumentStage1Info?.(docId)?.doc_kind === "wiki_card";
    if (!isWiki) {
      const cand = ctx.surfacedCandidatesMap.get(docId);
      const title = (cand?.title ?? ctx.store.getDocumentTitle?.(docId) ?? "")
        .toLowerCase()
        .replace(/\s+/g, " ")
        .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "")
        .trim();
      if (title) readNormalizedTitlesForSettle.add(title);
    }
  }
  const unreadReferencedCandidates = findUnreadReferencedCandidates(
    ctx,
    readDocIdsForSettle,
    readNormalizedTitlesForSettle,
  );

  // Layer 2b.5: Pre-Abstention, Referenced-Doc & Broad-Fanout Soft-Refusal Second-Wave Guard
  if (
    draftIsAbstention &&
    ctx.preAbstentionUnreadGuardAttempts < 1 &&
    semanticRepairAttempts < 2 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 25_000) &&
    ctx.telemetry.searchTraces.length > 0
  ) {
    const unreadTop5 = [...ctx.surfacedCandidatesMap.values()]
      .filter((c) => c.best_rank <= 5 && !readDocIdsForSettle.has(c.doc_id))
      .sort((a, b) => a.best_rank - b.best_rank)
      .slice(0, 5);
    if (unreadTop5.length > 0) {
      ctx.preAbstentionUnreadGuardAttempts += 1;
      const unreadList = unreadTop5
        .map((c) => `  - #${c.best_rank} doc=${c.doc_id} "${c.title}"`)
        .join("\n");
      return buildRepair(
        "pre-abstention-unread-top5",
        `[Pre-Abstention Unread Guard] Before concluding Insufficient evidence, high-ranked surfaced candidate document(s) remain unread via \`read_node\`:\n${unreadList}\nCall \`read_node\` in parallel on the relevant unread Top-5 document(s) above to inspect their full primary text before deciding whether evidence is genuinely insufficient.`,
      );
    }
  }

  if (
    (draftIsAbstention || draftIsSoftRefusalOrAmbiguous) &&
    ctx.broadFanoutSoftRefusalGuardAttempts < 1 &&
    semanticRepairAttempts < 2 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 45_000) &&
    ctx.telemetry.searchTraces.length > 0
  ) {
    const unreadTop5ForSoft = [...ctx.surfacedCandidatesMap.values()]
      .filter((c) => c.best_rank <= 5 && !readDocIdsForSettle.has(c.doc_id))
      .sort((a, b) => a.best_rank - b.best_rank)
      .slice(0, 5);
    const firstSearchDistinctDocs = ctx.telemetry.searchTraces[0]?.hit_doc_ids
      ? new Set(ctx.telemetry.searchTraces[0].hit_doc_ids).size
      : 0;
    const isSingleBroadFanoutSearch =
      ctx.telemetry.searchTraces.length === 1 && firstSearchDistinctDocs >= 30;
    if (
      unreadTop5ForSoft.length > 0 ||
      unreadReferencedCandidates.length > 0 ||
      isSingleBroadFanoutSearch
    ) {
      ctx.broadFanoutSoftRefusalGuardAttempts += 1;
      const parts: string[] = [
        `[Second-Wave Verification & Narrowing Guard] Your draft concludes insufficient/inconclusive/ambiguous evidence after ${ctx.telemetry.searchTraces.length} search(es), while unverified leads remain:`,
      ];
      if (unreadTop5ForSoft.length > 0) {
        parts.push(
          `Unread Top-5 candidates:\n${unreadTop5ForSoft.map((c) => `  - #${c.best_rank} doc=${c.doc_id} "${c.title}"`).join("\n")}`,
        );
      }
      if (unreadReferencedCandidates.length > 0) {
        parts.push(
          `Unread corpus candidate(s) referenced inside your read excerpts [REFERENCED_BY_READ_DOC]:\n${unreadReferencedCandidates.map((c) => `  - #${c.best_rank} doc=${c.doc_id} "${c.title}"`).join("\n")}\nCall \`read_node\` on these referenced document(s) now.`,
        );
      }
      if (isSingleBroadFanoutSearch) {
        const excludeDocs = [...readDocIdsForSettle]
          .filter((id) => !id.startsWith("wiki_"))
          .slice(0, 8);
        parts.push(
          `Broad-fanout single search (${firstSearchDistinctDocs} distinct docs): Do NOT stop after 1 search or refuse over look-alike distractors. Inspect overflow candidates (#21..#60) via \`read_node\` if matching metadata/anchors appear, AND/OR run ONE narrowed \`bm25_search\` using distinctive constraint terms, synonyms, or \`ripgrep_pattern\` paired with \`must_not_contain\` excluding falsified/off-target doc_ids (${JSON.stringify(excludeDocs)}).`,
        );
      }
      return buildRepair("broad-fanout-soft-refusal-guard", parts.join("\n\n"));
    }
  }

  // Layer 2b.6: Best-Effort Answerable Policy Guard (`policy.abstentionMode === "best_effort"`)
  if (
    bestEffortMode &&
    !hasNonAbstentionBoxedAnswer(assistantText) &&
    ctx.answerableOnlyNoAbstainAttempts < 2 &&
    ctx.settleRepairAttempts < 3 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 12_000)
  ) {
    ctx.answerableOnlyNoAbstainAttempts += 1;
    return buildRepair(
      "answerable-only-no-abstain-repair",
      `[Answerable-Only Protocol Guard] This task operates under best-effort answerable policy — every question is expected to have a grounded answer in the corpus. Do NOT abstain or omit \`\\boxed{...}\`. Read any promising unread candidate via \`read_node\` (or run 1 targeted follow-up \`bm25_search\` if needed), close the multi-hop chain using the best corpus-grounded entity from your verified excerpts (including co-occurrence, biographical, film/work cast, title, or geographic/world-knowledge linkage), and place ONLY the minimal canonical answer span inside \`\\boxed{...}\` with concise explanation and \`[doc_id#Lstart-Lend]\` citations outside \`\\boxed{...}\`.`,
    );
  }

  // Enforce follow-up tool compliance if PreDeliveryEvaluator returned REVISE asking for unread reads/searches
  if (ctx.pendingPdeCompliance !== null) {
    const progressed =
      ctx.store.getIssuedReceipts().length > ctx.pendingPdeCompliance.readCount ||
      ctx.telemetry.searchTraces.length > ctx.pendingPdeCompliance.searchCount ||
      (ctx.telemetry.queryEntityLedgerCalls ?? 0) > ctx.pendingPdeCompliance.ledgerCount;
    if (progressed) {
      ctx.pendingPdeCompliance = null;
    } else if (
      ctx.pdeNonComplianceRetries < 1 &&
      ctx.settleRepairAttempts < 3 &&
      (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 30_000)
    ) {
      ctx.pdeNonComplianceRetries += 1;
      ctx.telemetry.preDeliveryNonComplianceRetries = ctx.pdeNonComplianceRetries;
      const targetHint =
        ctx.pendingPdeCompliance.targetDocIds.length > 0
          ? ` Target unread doc_id(s): ${ctx.pendingPdeCompliance.targetDocIds.join(", ")}.`
          : "";
      ctx.pendingPdeCompliance = null;
      return buildRepair(
        "pre-delivery-noncompliance-retry",
        `[Pre-Delivery Compliance Check] You revised your draft without executing any new \`read_node\`, \`bm25_search\`, or \`query_entity_ledger\` tool call after the quality checkpoint requested primary verification.${targetHint} Call the requested tool(s) NOW to verify the unread evidence before submitting your final answer.`,
      );
    } else {
      ctx.pendingPdeCompliance = null;
    }
  }

  // Layer 2c: Independent Pre-Delivery Rubric Evaluator
  const dynamicSettleRoutingEnabled = process.env.AR_DYNAMIC_SETTLE_ROUTING !== "0";
  const countPrimaryReadDocs = (docIds: ReadonlySet<string>): number => {
    let count = 0;
    for (const docId of docIds) {
      const isWiki =
        docId.startsWith("wiki_") ||
        ctx.store.getDocumentStage1Info?.(docId)?.doc_kind === "wiki_card";
      if (!isWiki) count += 1;
    }
    return count;
  };
  const computeDynamicSettleRoute = (params: {
    primaryReadCount: number;
    draftIsAbstention: boolean;
    draftIsSoftRefusal: boolean;
  }): { thinkingLevel: "low" | "medium"; tier: "easy_low" | "hard_medium" } => {
    const isHard =
      ctx.telemetry.dynamicTurn0MainLevel === "medium" ||
      ctx.telemetry.dynamicMainEscalated === true ||
      ctx.telemetry.searchTraces.length >= 4 ||
      params.primaryReadCount >= 8 ||
      params.draftIsAbstention ||
      params.draftIsSoftRefusal ||
      (ctx.telemetry.preDeliveryEvaluatorRevisions ?? 0) > 0;
    return isHard
      ? { thinkingLevel: "medium", tier: "hard_medium" }
      : { thinkingLevel: "low", tier: "easy_low" };
  };
  if (
    ctx.effectivePreDeliveryEvaluatorFn &&
    ctx.preDeliveryEvalAttempts < 1 &&
    semanticRepairAttempts < 2 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 48_000) &&
    (ctx.telemetry.searchTraces.length > 0 || ctx.telemetry.readTraces.length > 0)
  ) {
    const readDocIds = readDocIdsForSettle;
    const referencedDocIdSet = new Set(unreadReferencedCandidates.map((c) => c.doc_id));
    let readPrimaryCount = 0;
    const readNormalizedTitles = new Set<string>();
    for (const docId of readDocIds) {
      const isWiki =
        docId.startsWith("wiki_") || ctx.store.getDocumentStage1Info?.(docId)?.doc_kind === "wiki_card";
      if (!isWiki) {
        readPrimaryCount += 1;
        const cand = ctx.surfacedCandidatesMap.get(docId);
        const title = (cand?.title ?? ctx.store.getDocumentTitle?.(docId) ?? "").toLowerCase().trim();
        if (title) readNormalizedTitles.add(title);
      }
    }
    const searchCallCountForPde = ctx.telemetry.searchTraces.length;
    const skipRankCap = searchCallCountForPde >= 2 ? 3 : 5;
    const surfacedCandidates: PreDeliveryEvaluatorCandidate[] = [...ctx.surfacedCandidatesMap.values()]
      .sort((a, b) => a.best_rank - b.best_rank)
      .slice(0, 55)
      .map((c) => {
        const isRead = readDocIds.has(c.doc_id);
        const normTitle = c.title.toLowerCase().trim();
        const skippedHigherRank = !isRead && c.best_rank <= skipRankCap;
        const sameTitleAsRead =
          !isRead && c.best_rank <= 10 && Boolean(normTitle) && readNormalizedTitles.has(normTitle);
        const referencedByReadDoc = !isRead && referencedDocIdSet.has(c.doc_id);
        return {
          ...c,
          is_read: isRead,
          ...(skippedHigherRank ? { skipped_higher_rank: true } : {}),
          ...(sameTitleAsRead ? { same_title_as_read: true } : {}),
          ...(referencedByReadDoc ? { referenced_by_read_doc: true } : {}),
        };
      });
    const surfacedWikiLeads: PreDeliveryEvaluatorWikiLead[] = [...ctx.surfacedWikiLeadsMap.values()].map(
      (w) => ({
        ...w,
        is_read: readDocIds.has(w.doc_id),
      }),
    );
    const unreadTop2Count = surfacedCandidates.filter((c) => c.best_rank <= 2 && !c.is_read).length;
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
      referencedDocIdSet.size > 0 ||
      (unreadWikiCount >= 1 && surfacedCandidates.length >= 2) ||
      readPrimaryCount >= 2 ||
      ((draftIsAbstention || draftIsSoftRefusalOrAmbiguous) && readPrimaryCount >= 1) ||
      (unreadTop8Count >= 1 && proceduralOrTroubleQuestionRe.test(ctx.initialQuestionText ?? "")) ||
      (unreadTop12Count >= 1 &&
        (pluralOrCountQuestionRe.test(ctx.initialQuestionText ?? "") ||
          draftIsAbstention ||
          draftIsSoftRefusalOrAmbiguous));

    if (shouldTriggerEvaluator) {
      const pdeTruncatedDocIds = new Set<string>();
      const verifiedReadExcerpts = buildProportionalVerifiedReadExcerpts({
        store: ctx.store,
        receipts: ctx.store.getIssuedReceipts(),
        assistantText,
        totalBudgetChars: 64_000,
        maxPerPrimaryDocChars: 14_000,
        onTruncate: (ev) => {
          if (ev.label.startsWith("primary_excerpt:")) {
            const did = ev.label.slice("primary_excerpt:".length).trim();
            if (did) pdeTruncatedDocIds.add(did);
          }
          ctx.recordTruncation(ev);
        },
      });
      const readButUncitedDocs: Array<{ doc_id: string; title: string }> = [];
      for (const docId of readDocIds) {
        const isWiki =
          docId.startsWith("wiki_") || ctx.store.getDocumentStage1Info?.(docId)?.doc_kind === "wiki_card";
        if (isWiki) continue;
        if (!assistantText.includes(docId)) {
          readButUncitedDocs.push({
            doc_id: docId,
            title: ctx.surfacedCandidatesMap.get(docId)?.title ?? ctx.store.getDocumentTitle?.(docId) ?? docId,
          });
          if (readButUncitedDocs.length >= 12) break;
        }
      }
      const hasPartialReadDoc = verifiedReadExcerpts.some(
        (e) => !e.doc_id.startsWith("wiki_") && e.full_doc_read === false,
      );
      const hasSameTitleUnread = surfacedCandidates.some((c) => !c.is_read && c.same_title_as_read);
      const hasQuantOrTemporalQuestion =
        /\b(?:how\s+many|most|least|total|count|difference|between|before|after|ago|percent|%|average|sum|ratio|years?|months?|weeks?|days?)\b/i.test(
          ctx.initialQuestionText ?? ctx.ledger.originalQ0,
        );
      const pdeRoute = dynamicSettleRoutingEnabled
        ? computeDynamicSettleRoute({
            primaryReadCount: readPrimaryCount,
            draftIsAbstention,
            draftIsSoftRefusal: draftIsSoftRefusalOrAmbiguous,
          })
        : undefined;
      if (pdeRoute) {
        ctx.telemetry.dynamicPdeTier = pdeRoute.tier;
      }
      const pdeToolsMode = (process.env.AR_PDE_TOOLS_MODE ?? "risk_only").trim().toLowerCase();
      const useRiskOnlyTools =
        pdeToolsMode === "risk_only" &&
        !(dynamicSettleRoutingEnabled && pdeRoute?.tier === "hard_medium");
      const enableVerifierTools =
        pdeToolsMode === "off"
          ? false
          : useRiskOnlyTools
            ? (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 55_000) &&
              (draftIsAbstention ||
                draftIsSoftRefusalOrAmbiguous ||
                unreadTop2Count > 0 ||
                referencedDocIdSet.size > 0)
            : (ctx.budget.ledger.max_wall_clock_ms < 90_000 || evalRemainingMs >= 55_000) &&
              (pdeTruncatedDocIds.size > 0 ||
                hasPartialReadDoc ||
                unreadTop5Count > 0 ||
                referencedDocIdSet.size > 0 ||
                hasSameTitleUnread ||
                readButUncitedDocs.length > 0 ||
                draftIsAbstention ||
                draftIsSoftRefusalOrAmbiguous ||
                hasQuantOrTemporalQuestion);

      const verifierTools: PreDeliveryVerifierTools | undefined = enableVerifierTools
        ? {
            readDocLines: ({ doc_id, start_line, end_line }) => {
              const requestedId = doc_id.trim();
              if (!requestedId) return "[InvalidArgs] doc_id is required.";
              const scopedAccess = ctx.resolveScopedDocAccess(requestedId);
              if (!scopedAccess.allowed) {
                return `[ScopeDenied] doc_id "${scopedAccess.effectiveDocId}" is outside the current task scope.`;
              }
              const effectiveId = scopedAccess.effectiveDocId;
              const docTitle = ctx.store.getDocumentTitle?.(effectiveId) ?? effectiveId;
              const totalBytes = ctx.store.getDocumentByteLength?.(effectiveId) ?? 524_288;
              let rawText = "";
              if (typeof ctx.store.readByteRangeReadOnly === "function") {
                rawText = ctx.store.readByteRangeReadOnly(effectiveId, 0, Math.min(totalBytes, 524_288));
              }
              if (!rawText) {
                const docFallback = (
                  ctx.store as { getDocument?: (id: string) => { rawBuffer?: Buffer } | undefined }
                ).getDocument?.(effectiveId);
                if (docFallback?.rawBuffer) {
                  rawText = docFallback.rawBuffer
                    .subarray(0, Math.min(docFallback.rawBuffer.length, 524_288))
                    .toString("utf-8");
                }
              }
              if (!rawText) {
                return `[NotFound] Document '${effectiveId}' not found or empty in store.`;
              }
              const allLines = rawText.split(/\r?\n/);
              const sLine = Math.max(1, Math.min(allLines.length, Math.trunc(start_line ?? 1)));
              const eLine = Math.max(sLine, Math.min(allLines.length, Math.trunc(end_line ?? sLine + 119)));
              const numberedSlice = allLines
                .slice(sLine - 1, eLine)
                .map((ln, idx) => `L${sLine + idx}: ${ln}`)
                .join("\n");
              const bounded = boundedSlice(numberedSlice, {
                maxChars: 8_000,
                label: `verifier_read:${effectiveId}`,
                mode: "head_tail",
              }).text;
              const s1 = ctx.store.getDocumentStage1Info?.(effectiveId);
              const anchorMeta = [
                s1?.canonical_metadata?.badge_line,
                s1?.temporal_or_status,
                docTitle,
                allLines.slice(0, 3).join("\n"),
              ]
                .filter(Boolean)
                .join("\n");
              const anchor = extractAnchorDateUtc(anchorMeta);
              let anchorHint = "";
              if (anchor) {
                const resolved = resolveRelativeDateExpressions(
                  allLines.slice(sLine - 1, eLine).join("\n"),
                  anchor,
                  sLine,
                  10,
                );
                if (resolved.length > 0) {
                  anchorHint =
                    `\n[Derived Calendar Anchors (doc_anchor=${anchor.iso} ${anchor.weekday.slice(0, 3)}): ` +
                    resolved.map((r) => `L${r.line} "${r.phrase}" -> ${r.resolved}`).join("; ") +
                    "]";
                }
              }
              return `[ReadOnlyDoc ${effectiveId} "${docTitle}" lines=${sLine}..${eLine}/${allLines.length}]${anchorHint}\n${bounded}`;
            },
            ...(ctx.enableComputeHelper
              ? {
                  compute: async (rawInput: Record<string, unknown>) => {
                    const compRes = await ctx.computeProvider.execute(rawInput as ComputeHelperInput);
                    return compRes.text;
                  },
                }
              : {}),
          }
        : undefined;

      ctx.preDeliveryEvalAttempts += 1;
      ctx.telemetry.preDeliveryEvaluatorChecks = (ctx.telemetry.preDeliveryEvaluatorChecks ?? 0) + 1;
      try {
        const evalRes = await ctx.effectivePreDeliveryEvaluatorFn({
          question: ctx.initialQuestionText ?? ctx.ledger.originalQ0,
          draftText: boundedSlice(assistantText, {
            maxChars: 6_000,
            label: "pde_draft",
            mode: "head_tail",
            onTruncate: ctx.recordTruncation,
          }).text,
          surfacedWikiLeads,
          surfacedCandidates,
          verifiedReadExcerpts,
          remainingWallMs: evalRemainingMs,
          searchCallCount: ctx.telemetry.searchTraces.length,
          hasEntityLedger: ctx.store.hasKgEvents?.() === true,
          entityLedgerCalls: ctx.telemetry.queryEntityLedgerCalls ?? 0,
          ...(ctx.planMonitor.renderCompactStatusBlock()
            ? { planStateSummary: ctx.planMonitor.renderCompactStatusBlock() }
            : {}),
          ...(readButUncitedDocs.length > 0 ? { readButUncitedDocs } : {}),
          ...(pdeTruncatedDocIds.size > 0 ? { truncatedExcerptDocIds: [...pdeTruncatedDocIds] } : {}),
          ...(verifierTools ? { verifierTools } : {}),
          ...(bestEffortMode ? { answerableOnly: true } : {}),
          ...(pdeRoute ? { thinkingLevel: pdeRoute.thinkingLevel } : {}),
        });
        ctx.recordAuxiliaryUsage(evalRes.usage, evalRes.usageTurns);
        if (evalRes.parseFallback) {
          ctx.telemetry.preDeliveryParseFallbacks =
            (ctx.telemetry.preDeliveryParseFallbacks ?? 0) + 1;
        }
        if (evalRes.timedOut) {
          ctx.telemetry.preDeliveryTimeouts = (ctx.telemetry.preDeliveryTimeouts ?? 0) + 1;
        }
        if (evalRes.auditToolCalls && evalRes.auditToolCalls > 0) {
          ctx.telemetry.preDeliveryAuditToolCalls =
            (ctx.telemetry.preDeliveryAuditToolCalls ?? 0) + evalRes.auditToolCalls;
        }
        if (evalRes.auditDocsInspected && evalRes.auditDocsInspected.length > 0) {
          const prev = new Set(ctx.telemetry.preDeliveryAuditDocsInspected ?? []);
          for (const d of evalRes.auditDocsInspected) prev.add(d);
          ctx.telemetry.preDeliveryAuditDocsInspected = [...prev];
        }
        const usesBoxedFormat =
          /\\boxed\{/i.test(assistantText) ||
          /\\boxed\{/i.test(ctx.initialQuestionText ?? ctx.ledger.originalQ0);
        if (evalRes.premiseMismatchDetected && !bestEffortMode && usesBoxedFormat) {
          ctx.pdePremiseMismatchDetected = true;
        }
        if (evalRes.skippedTopRankReasons && evalRes.skippedTopRankReasons.length > 0) {
          ctx.telemetry.preDeliverySkippedTopRankReasons = evalRes.skippedTopRankReasons;
        }
        if (evalRes.verdict === "REVISE" && evalRes.actionableGuidance?.trim()) {
          ctx.telemetry.preDeliveryEvaluatorRevisions =
            (ctx.telemetry.preDeliveryEvaluatorRevisions ?? 0) + 1;
          if (
            process.env.AR_DYNAMIC_MAIN_ROUTING !== "0" &&
            ctx.telemetry.dynamicTurn0MainLevel !== "medium" &&
            !ctx.telemetry.dynamicMainEscalated
          ) {
            ctx.setSessionThinkingLevel?.("medium");
            ctx.telemetry.dynamicMainEscalated = true;
            ctx.telemetry.dynamicMainEscalationReason = "pde_revise";
          }
          const requiresToolFollowup =
            (evalRes.targetDocIds?.length ?? 0) > 0 ||
            /\b(read_node|bm25_search|query_entity_ledger|read\s+the\s+unread|inspect\s+the\s+unread)\b/i.test(
              evalRes.actionableGuidance,
            );
          if (requiresToolFollowup) {
            ctx.budget.grantPdeFollowupHeadroom();
            ctx.syncBudgetExtensionsToTelemetry();
            ctx.pendingPdeCompliance = {
              readCount: ctx.store.getIssuedReceipts().length,
              searchCount: ctx.telemetry.searchTraces.length,
              ledgerCount: ctx.telemetry.queryEntityLedgerCalls ?? 0,
              targetDocIds: evalRes.targetDocIds ?? [],
            };
          }
          const repairGuidance = draftIsAbstention
            ? `[Pre-Delivery Rubric Evaluator] Your draft abstained, while quality verification identified grounded evidence or unread primary lead(s):\n${evalRes.actionableGuidance.trim()}\nDo NOT anchor on your earlier draft's \`Insufficient evidence\` conclusion: independently re-examine all verified primary excerpts and unread candidates from scratch. If specific unread doc_id(s) are named above, read them via \`read_node\` first. Otherwise, carefully re-check whether your ALREADY-READ primary sources close the reasoning chain via unambiguous functional, biographical, role, or geographic equivalence (e.g., ruler/office of a city -> that city, operator of a satellite family, etc.) before deciding whether any defining hop is genuinely missing. If the chain closes, replace \`Insufficient evidence\` with that grounded answer inside \`\\boxed{...}\`, preserve \`[doc_id#Lstart-Lend]\` citations, and note any exact wording nuance concisely outside \`\\boxed{...}\`. Only keep \`\\boxed{Insufficient evidence}\` if primary text truly lacks the entity/hop or contradicts the premise.`
            : evalRes.premiseMismatchDetected && !bestEffortMode
              ? usesBoxedFormat
                ? `[Pre-Delivery Rubric Evaluator — Premise/Subject Mismatch Detected]\n${evalRes.actionableGuidance.trim()}\nVerified primary text shows a speaker/owner/entity/premise mismatch with Q0. Replace the mismatched guess with plain \`\\boxed{Insufficient evidence}\` (ASCII space) followed by a concise 1-sentence explanation citing the exact \`[doc_id#Lstart-Lend]\` that establishes the mismatch.`
                : `[Pre-Delivery Rubric Evaluator — Scope/Terminology Caveat Check]\n${evalRes.actionableGuidance.trim()}\nProvide a complete, structured response covering all verified findings, procedures, and actions from read primary documents with \`[doc_id#Lstart-Lend]\` citations, and explicitly note any unverified scope or terminology gap inline rather than collapsing the response into a bare abstention.`
              : `[Pre-Delivery Rubric Evaluator] Quality checkpoint identified concrete gap(s) before final delivery:\n${evalRes.actionableGuidance.trim()}\nInspect any named unread document(s)/lead(s) via \`read_node\` (or run 1 targeted \`bm25_search\` / \`query_entity_ledger\` if >30s remain), verify primary text, and write a COMPLETE standalone final answer preserving \`[doc_id#Lstart-Lend]\` citations and any requested \`\\boxed{...}\` format (using plain ASCII spacing). If the cited primary lines or computed result confirm a gap or error, fix your answer; if your verified primary lines genuinely refute the checkpoint's doubt, keep your grounded answer citing exact \`[doc_id#Lstart-Lend]\`. If follow-up checks uncover missing list items, compound reasons, superseding updates, or missing branches, include ALL of them cleanly in your final answer; if follow-up checks confirm the prior entity/value is already grounded via corpus functional equivalence or persona likelihood, KEEP it cleanly in \`\\boxed{...}\` (retract only when primary text proves Speaker-B substitution, an unverified defining hop, or outside-memory guessing without corpus support).`;
          return buildRepair("pre-delivery-rubric-repair", repairGuidance);
        }
      } catch {
        // Fail open on evaluator transport or runtime error
      }
    }
  }

  // Layer 3: Checklist Clean-Context Finalizer
  ctx.budget.refreshWallClock();
  let finalizerRemainingMs = Math.max(
    0,
    ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms,
  );
  if (
    ctx.budget.ledger.max_wall_clock_ms >= 90_000 &&
    finalizerRemainingMs < 30_000 &&
    ctx.budget.tryExtendDimension(
      "wall_clock_ms",
      ctx.budget.ledger.elapsed_wall_clock_ms + 60_000,
      "finalizer_wall_headroom",
    )
  ) {
    ctx.syncBudgetExtensionsToTelemetry();
    ctx.budget.refreshWallClock();
    finalizerRemainingMs = Math.max(
      0,
      ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms,
    );
  }
  const receiptsForFinalizer = ctx.store.getIssuedReceipts();
  if (
    ctx.effectiveCleanContextFinalizerFn &&
    ctx.cleanFinalizerAttempts < 1 &&
    receiptsForFinalizer.length > 0 &&
    (ctx.budget.ledger.max_wall_clock_ms < 90_000 || finalizerRemainingMs >= 15_000)
  ) {
    let finalizerTruncatedCount = 0;
    const finalizerExcerpts = buildProportionalVerifiedReadExcerpts({
      store: ctx.store,
      receipts: receiptsForFinalizer,
      assistantText,
      totalBudgetChars: 96_000,
      maxPerPrimaryDocChars: 16_000,
      onTruncate: (ev) => {
        finalizerTruncatedCount += 1;
        ctx.recordTruncation(ev);
      },
    });
    if (finalizerExcerpts.length > 0) {
      ctx.cleanFinalizerAttempts += 1;
      ctx.telemetry.cleanFinalizerCalls = (ctx.telemetry.cleanFinalizerCalls ?? 0) + 1;
      const cfRoute = dynamicSettleRoutingEnabled
        ? computeDynamicSettleRoute({
            primaryReadCount: countPrimaryReadDocs(new Set(receiptsForFinalizer.map((r) => r.doc_id))),
            draftIsAbstention: SETTLE_ABSTENTION_RE.test(assistantText) || isBoxedAbstention(assistantText),
            draftIsSoftRefusal: SOFT_ABSTENTION_OR_AMBIGUITY_RE.test(assistantText),
          })
        : undefined;
      if (cfRoute) {
        ctx.telemetry.dynamicSettleTier = cfRoute.tier;
      }
      try {
        const finRes = await ctx.effectiveCleanContextFinalizerFn({
          question: ctx.initialQuestionText ?? ctx.ledger.originalQ0,
          verifiedReadExcerpts: finalizerExcerpts,
          draftAnswer: assistantText,
          ...(bestEffortMode ? { answerableOnly: true } : {}),
          ...(cfRoute ? { thinkingLevel: cfRoute.thinkingLevel } : {}),
        });
        ctx.recordAuxiliaryUsage(finRes.usage);
        const candidateText = sanitizeBoxedLatex(finRes.text.trim());
        const draftIsAbstentionForCf =
          SETTLE_ABSTENTION_RE.test(assistantText) || isBoxedAbstention(assistantText);
        const candidateIsAbstentionForCf =
          SETTLE_ABSTENTION_RE.test(candidateText) || isBoxedAbstention(candidateText);
        const corroboratedPremiseMismatch = !bestEffortMode && ctx.pdePremiseMismatchDetected;
        const isDestructiveAbstentionFlip =
          (!draftIsAbstentionForCf || bestEffortMode) &&
          candidateIsAbstentionForCf &&
          !corroboratedPremiseMismatch;
        const isTruncationVisibilityFlip =
          !draftIsAbstentionForCf &&
          finalizerTruncatedCount > 0 &&
          CF_TRUNCATION_VISIBILITY_DENIAL_RE.test(candidateText);
        const trimmedDraftLen = assistantText.trim().length;
        const isTruncatedOrEmptyStream =
          candidateText.length < 10 ||
          (trimmedDraftLen >= 30 &&
            candidateText.length < 20 &&
            !/\\boxed\{[^}]+\}/.test(candidateText));
        const rescuedMissingBox =
          bestEffortMode &&
          !hasNonAbstentionBoxedAnswer(assistantText) &&
          hasNonAbstentionBoxedAnswer(candidateText);
        const isDestructiveBoxedStubTruncation =
          !rescuedMissingBox &&
          trimmedDraftLen >= 90 &&
          candidateText.length < 140 &&
          candidateText.length < trimmedDraftLen * 0.65 &&
          /\\boxed\{/.test(candidateText);
        const isJsonOverwrite =
          !isRawJsonObjectResponse(assistantText) && isRawJsonObjectResponse(candidateText);
        const isZeroCitationOverwrite =
          countDocLineCitations(assistantText) >= 1 && countDocLineCitations(candidateText) === 0;
        const isDestructiveSynthesisCompression =
          !/\\boxed\{/.test(assistantText) &&
          trimmedDraftLen >= 400 &&
          candidateText.length < trimmedDraftLen * 0.4 &&
          !corroboratedPremiseMismatch;
        const isPostFinalizerBoxContradiction =
          !bestEffortMode && Boolean(detectBoxProseContradiction(candidateText));
        if (
          candidateText &&
          (isTruncatedOrEmptyStream ||
            isDestructiveAbstentionFlip ||
            isTruncationVisibilityFlip ||
            isDestructiveBoxedStubTruncation ||
            isJsonOverwrite ||
            isZeroCitationOverwrite ||
            isDestructiveSynthesisCompression ||
            isPostFinalizerBoxContradiction)
        ) {
          ctx.telemetry.cleanFinalizerRejectedGuard =
            (ctx.telemetry.cleanFinalizerRejectedGuard ?? 0) + 1;
        } else if (
          candidateText &&
          validateCleanFinalizerCitations(candidateText, receiptsForFinalizer)
        ) {
          ctx.runtimeHandle.cleanFinalAnswerText = candidateText;
          ctx.telemetry.cleanFinalizerAccepted = (ctx.telemetry.cleanFinalizerAccepted ?? 0) + 1;
        }
      } catch {
        // Fail open: keep original assistantText if clean finalizer errors
      }
    }
  }
}
