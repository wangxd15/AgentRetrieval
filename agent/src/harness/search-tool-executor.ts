/**
 * `bm25_search` Harness Tool Executor & Batch/File Presenter (`harness/search-tool-executor.ts`).
 *
 * Delegates raw search execution to `ctx.primitives.search(...)` (`L2.5`), updates Harness
 * FSM/budget/candidate tracking, and renders either `search_results/srch_<N>.md` file disclosure
 * or Inline Compact Batch Previews.
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { ConcurrentSearchRequest, PiikaToolResultDetails } from "../contracts/retrieval.ts";
import {
  Bm25SearchToolInputSchema,
  Bm25SearchToolNoLwInputSchema,
  normalizeSearchToolInput,
  type Bm25SearchToolInput,
} from "../primitives/schemas.ts";
import { readVerifiedSlicesReadOnly } from "./jev-semantic-verifier.ts";
import type { HarnessSessionContext } from "./session-context.ts";
import { extractQ0ProtectBoostTerms, substituteSlotChainInSearchRequest } from "./slot-utils.ts";

export function buildBm25SearchToolMetadata(ctx: HarnessSessionContext) {
  const effBatchCap = ctx.readBatchSize ?? 8;
  return {
    name: "bm25_search" as const,
    label: ctx.disableLocalWindow
      ? "Multi-Condition Spatial BM25 & Ripgrep Search"
      : "Multi-Condition Spatial BM25, Ripgrep & LogicalRAG LocalWindow Search",
    description: ctx.disableLocalWindow
      ? "Execute coarse-to-fine multi-condition retrieval across UTF-8 spatial chunks (clean lexical BM25/NeuralSparse + ripgrep byte-offset regex + tri-state metadata filter + fair RRF per-Qi quota)."
      : "Execute coarse-to-fine multi-condition retrieval across UTF-8 spatial chunks (clean lexical BM25/NeuralSparse + ripgrep byte-offset regex + LogicalRAG CNF LocalWindow co-occurrence + tri-state metadata filter + fair RRF per-Qi quota).",
    promptSnippet: ctx.disableLocalWindow
      ? "Supply reason first, optional hard_scope_filter and ranking_boost_terms, and 1..6 sub_queries with strict-to-loose conditions."
      : "Supply reason first, optional hard_scope_filter and ranking_boost_terms, and 1..6 sub_queries pairing LogicalRAG CNF active_hop_window_logic.must_cooccur_groups with a broad fallback condition.",
    promptGuidelines: [
      "Keep `qi_text`/`lexical_chunk_query` clean (keywords/entities only, NO 'Find docs mentioning...', omit filler prepositions like 'under'/'within'); put intent in `reason`.",
      "Pass global Q0' terms in `ranking_boost_terms` (soft boost only) so Hop-2 bridge documents are never excluded.",
      ...(ctx.disableLocalWindow
        ? [
            "Pair strict-to-loose conditions with `title_terms`/`must_not_contain` (which accepts both falsified distractor entity names and `doc_id`s to exclude look-alike docs on follow-up searches) when terms may be polysemous or jargon-encoded.",
          ]
        : [
            "On noisy large corpora, entity-less prompts, or multi-constraint intersections, pass `active_hop_window_logic` using CNF `must_cooccur_groups` (`[[syn1..15], [syn2..15], ...]`): split into 2-3 orthogonal facets and expand EACH group into 5-15 synonyms, jargon, abbreviations, or regexes (plus `must_exclude` for falsified distractors), paired with a broad no-window fallback condition in the same `bm25_search` call. Inspect `[LocalWindow Explain]` counts to tighten saturated groups or widen 0-hit groups.",
          ]),
      ...(ctx.inlineSearchPreviewHits === 0
        ? [
            "When `bm25_search` returns `search_results/srch_<N>.md`, inspect it on demand via `read(path=\"search_results/srch_<N>.md\", offset=1, limit=180)` to examine Section 1 (Entity Wiki/Disambiguation leads) and Section 2 (Distinct Candidate Documents Overview + ranked BM25/KWIC previews); call `read_node` on relevant `wiki_*` timelines AND all relevant distinct raw documents before concluding; use `LOOSE_REGEX` `ripgrep_pattern` for exact identifiers or regex patterns.",
          ]
        : [
            `When \`bm25_search\` returns inline Top-${ctx.inlineSearchPreviewHits} Batch Previews, read them directly from the tool output (do NOT call \`read(search_results/srch_<N>.md)\` for ranks #1..#${ctx.inlineSearchPreviewHits}); jointly pick relevant \`wiki_*\` cards and raw docs and ${
              ctx.readBatchSize === 1
                ? "read 1 doc per turn via `read_node`"
                : `batch-call \`read_node\` in parallel (up to ${effBatchCap} docs per turn)`
            }. Only call \`read(search_results/srch_<N>.md)\` if exploring overflow ranks >#${ctx.inlineSearchPreviewHits}; use \`LOOSE_REGEX\` \`ripgrep_pattern\` for exact identifiers.`,
          ]),
    ],
    parameters: ctx.disableLocalWindow ? Bm25SearchToolNoLwInputSchema : Bm25SearchToolInputSchema,
  };
}

export async function executeBm25SearchTool(
  ctx: HarnessSessionContext,
  toolCallId: string,
  rawParams: unknown,
  signal?: AbortSignal,
) {
  if (signal?.aborted) {
    throw new Error("bm25_search aborted via AbortSignal.");
  }
  if (ctx.budget.ledger.used_search_calls + ctx.inFlightSearchCalls >= ctx.budget.ledger.max_search_calls) {
    ctx.telemetry.budgetBlocks += 1;
    const failDetails: PiikaToolResultDetails = {
      retrievedDocids: [],
      corpus_version: ctx.store.corpusVersion,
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
          text: `[GlobalBudgetGate] Search call budget exhausted (${ctx.budget.ledger.used_search_calls}/${ctx.budget.ledger.max_search_calls}). CRITICAL: Do NOT call any more tools; immediately write your final grounded answer (or explicit abstention) using only ReadReceipts already collected.`,
        },
      ],
      details: failDetails,
    };
  }

  const rawNormalizedParams = normalizeSearchToolInput(
    rawParams as Bm25SearchToolInput,
    ctx.slotGraph.getActiveSlotId() ?? "?q0_root",
  );
  const slotSubResult = substituteSlotChainInSearchRequest(rawNormalizedParams, ctx.slotGraph.getSlots());
  const params = slotSubResult.request;
  const existingBoosts = params.ranking_boost_terms ?? [];
  const mergedBoosts =
    ctx.telemetry.searchTraces.length === 0 && ctx.ledger.originalQ0
      ? [...new Set([...existingBoosts, ...extractQ0ProtectBoostTerms(ctx.ledger.originalQ0)])].slice(0, 12)
      : params.ranking_boost_terms;
  const effectiveReq: ConcurrentSearchRequest = {
    ...params,
    ...(mergedBoosts && mergedBoosts.length > 0 ? { ranking_boost_terms: mergedBoosts } : {}),
    enable_entity_expansion:
      ctx.flags.enable_entity_expansion && Boolean(params.enable_entity_expansion ?? true),
  };

  const isFollowupSearch =
    ctx.telemetry.searchTraces.length > 0 ||
    slotSubResult.substitutedSlots.length > 0 ||
    slotSubResult.injectedEntities.length > 0;

  ctx.inFlightSearchCalls += 1;
  let res;
  try {
    res = await ctx.primitives.search(effectiveReq, {
      signal,
      isFollowupSearch,
    });
  } finally {
    ctx.inFlightSearchCalls -= 1;
  }
  if (signal?.aborted) {
    throw new Error("bm25_search aborted via AbortSignal.");
  }

  ctx.readsSinceLastSearch = 0;
  ctx.budget.recordSearchCall();
  if (res.jev_reranked && ctx.budget.canRunJev()) {
    ctx.budget.recordJevCall();
  }
  for (const sq of params.sub_queries) {
    ctx.ledger.recordSearchAttempt(sq.target_slot_id);
  }
  const rawSearchInput = rawParams as Bm25SearchToolInput;
  if (
    Array.isArray(rawSearchInput.superseded_or_reopened) &&
    rawSearchInput.superseded_or_reopened.length > 0 &&
    (ctx.telemetry.searchTraces.length > 0 || ctx.store.getIssuedReceipts().length > 0)
  ) {
    ctx.telemetry.reopenedSlotCount =
      (ctx.telemetry.reopenedSlotCount ?? 0) + rawSearchInput.superseded_or_reopened.length;
  }
  if (res.hits.length > 0) {
    ctx.groundedSearchPreviewSnippets.push(
      res.hits
        .slice(0, 10)
        .map((h) => `${h.doc_title} ${h.heading_path} ${h.preview_snippet}`)
        .join("\n"),
    );
    if (ctx.groundedSearchPreviewSnippets.length > 24) {
      ctx.groundedSearchPreviewSnippets.shift();
    }
  }
  ctx.telemetry.searchTraces.push({
    turn_index: ctx.ledger.turnCount,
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

  const fsmProgress = ctx.slotGraph.recordSearchProgress(res.retrieved_docids);
  ctx.telemetry.maxNoProgressStreak = fsmProgress.max_no_progress_streak;
  if (fsmProgress.stall_notice) {
    ctx.telemetry.stallNoticeCount = (ctx.telemetry.stallNoticeCount ?? 0) + 1;
  }
  const curResolvedSlots = ctx.slotGraph.getResolvedSlotCount();
  if (curResolvedSlots > ctx.lastKnownResolvedSlots) {
    ctx.lastKnownResolvedSlots = curResolvedSlots;
    ctx.searchesWithoutSlotAdvance = 0;
  } else if (ctx.telemetry.searchTraces.length >= 2) {
    ctx.searchesWithoutSlotAdvance += 1;
  }

  const pivotNotice =
    ctx.slotGraphEnabled && ctx.searchesWithoutSlotAdvance === 2 && !fsmProgress.stall_notice
      ? "[Controller Pivot & Clarification Notice] 2 searches elapsed without resolving a new SlotGraph slot. Switch tactics now: avoid repeating minor paraphrases or restrictive prepositions; run ONE coarse single-anchor/synonym scout (top_k_per_condition: 20 or source_type metadata filter) to clarify polysemous terms/jargon, inspect [Related Unread Corpus Articles], or verify whether a requested UI/factual premise is absent."
      : undefined;
  const stopLossWarning =
    ctx.slotGraphEnabled &&
    ctx.slotGraph.getTotalSlotCount() > 0 &&
    ctx.searchesWithoutSlotAdvance === 4 &&
    ctx.store.getIssuedReceipts().length >= 2
      ? "[Controller Stop-Loss Warning] 4 searches without resolving a new slot. Read top unread candidates if directly missing, or conclude/abstain from collected ReadReceipts on this turn."
      : undefined;

  ctx.searchBatchSeq += 1;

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
    const s1 = ctx.store.getDocumentStage1Info?.(h.doc_id);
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
  ctx.telemetry.matchedWikiCardsSurfaced =
    (ctx.telemetry.matchedWikiCardsSurfaced ?? 0) + matchedWikiCards.length;

  for (const c of matchedWikiCards) {
    if (!ctx.surfacedWikiLeadsMap.has(c.doc_id) && ctx.surfacedWikiLeadsMap.size < 8) {
      ctx.surfacedWikiLeadsMap.set(c.doc_id, {
        doc_id: c.doc_id,
        title: String(c.doc_title ?? c.doc_id),
        wiki_type: String(c.wiki_card_type ?? "wiki_entity"),
        linked_doc_ids: Array.isArray(c.linked_doc_ids) ? c.linked_doc_ids.slice(0, 12) : [],
        preview: String(c.preview ?? "").replace(/\s+/g, " ").trim().slice(0, 220),
      });
    }
  }
  const rawNewDocIds = new Set<string>();
  for (const h of res.hits) {
    if (!ctx.surfacedCandidatesMap.has(h.doc_id)) {
      rawNewDocIds.add(h.doc_id);
    }
  }
  const newSearchDocCount = rawNewDocIds.size;
  if (newSearchDocCount > 0) {
    ctx.budget.recordMarginalGain("search_new_docs", newSearchDocCount);
  } else if (ctx.readsSinceLastSearch === 0) {
    ctx.budget.recordZeroGainStep();
  }

  const seenDocsThisSearch = new Set<string>();
  for (let i = 0; i < res.hits.length; i += 1) {
    const h = res.hits[i]!;
    if (seenDocsThisSearch.has(h.doc_id)) continue;
    seenDocsThisSearch.add(h.doc_id);
    const distinctRank = seenDocsThisSearch.size;
    const prevEntry = ctx.surfacedCandidatesMap.get(h.doc_id);
    const s1 = ctx.store.getDocumentStage1Info?.(h.doc_id);
    const cleanTitle =
      String(h.doc_title ?? ctx.store.getDocumentTitle?.(h.doc_id) ?? h.doc_id)
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 80) || h.doc_id;
    const cleanMeta = s1?.canonical_metadata?.badge_line
      ? String(s1.canonical_metadata.badge_line).replace(/\s+/g, " ").trim().slice(0, 80)
      : undefined;
    const cleanAnchors = Array.isArray(h.matched_anchors)
      ? h.matched_anchors.map((a) => String(a).trim()).filter(Boolean).slice(0, 4)
      : [];
    const cleanNav = s1?.summary
      ? String(s1.summary).replace(/\s+/g, " ").trim().slice(0, 140)
      : undefined;
    const cleanSnippet = String(h.preview_snippet ?? "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 200);
    if (!prevEntry) {
      ctx.surfacedCandidatesMap.set(h.doc_id, {
        doc_id: h.doc_id,
        title: cleanTitle,
        best_rank: distinctRank,
        ...(cleanMeta ? { meta_badge: cleanMeta } : {}),
        ...(cleanAnchors.length > 0 ? { matched_anchors: cleanAnchors } : {}),
        ...(cleanNav ? { nav_hint: cleanNav } : {}),
        ...(cleanSnippet ? { preview_snippet: cleanSnippet } : {}),
      });
    } else {
      prevEntry.best_rank = Math.min(prevEntry.best_rank, distinctRank);
      if (!prevEntry.meta_badge && cleanMeta) prevEntry.meta_badge = cleanMeta;
      if ((!prevEntry.matched_anchors || prevEntry.matched_anchors.length === 0) && cleanAnchors.length > 0) {
        prevEntry.matched_anchors = cleanAnchors;
      }
      if (!prevEntry.nav_hint && cleanNav) prevEntry.nav_hint = cleanNav;
      if (!prevEntry.preview_snippet && cleanSnippet) prevEntry.preview_snippet = cleanSnippet;
    }
  }

  ctx.budget.refreshWallClock();
  const postSearchRemainingWallMs =
    ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;

  const turnIdxForPlan = ctx.ledger.turnCount;
  if (Array.isArray(rawSearchInput.plan_steps) && rawSearchInput.plan_steps.length > 0) {
    ctx.planMonitor.applyModelPlanUpdate(rawSearchInput.plan_steps, turnIdxForPlan);
  } else {
    ctx.planMonitor.bootstrapFromSubQueriesIfEmpty(params.sub_queries, turnIdxForPlan);
  }
  ctx.planMonitor.recordSearchOutcome({
    turnIndex: turnIdxForPlan,
    hitCount: res.hits.length,
    newDocCount: newSearchDocCount,
    totalSearchCalls: ctx.telemetry.searchTraces.length,
    confirmedFacts: rawSearchInput.confirmed_facts,
    missingGaps: rawSearchInput.missing_gaps,
    supersededOrReopened: rawSearchInput.superseded_or_reopened,
  });
  const planReplanReminder = ctx.planMonitor.buildFailureReplanReminderIfNeeded({
    remainingWallMs: postSearchRemainingWallMs,
    searchCalls: ctx.telemetry.searchTraces.length,
    readsSinceLastSearch: ctx.readsSinceLastSearch,
  });
  const planStaticCheck = ctx.planMonitor.validateTurn1Plan({
    searchCalls: ctx.telemetry.searchTraces.length,
    remainingWallMs: postSearchRemainingWallMs,
  });
  const planSnap = ctx.planMonitor.getTelemetrySnapshot();
  ctx.telemetry.planStepsTotal = planSnap.planStepsTotal;
  ctx.telemetry.planStepsSucceeded = planSnap.planStepsSucceeded;
  ctx.telemetry.planStepsFailed = planSnap.planStepsFailed;
  ctx.telemetry.planStepsCanceled = planSnap.planStepsCanceled;
  ctx.telemetry.planReplanRemindersIssued = planSnap.planReplanRemindersIssued;

  const gentleSearchTimeNotice = ctx.buildGentleTimeHeadroomNotice(
    postSearchRemainingWallMs,
    ctx.budget.ledger.max_wall_clock_ms,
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

  const q0Lower = (ctx.initialQuestionText ?? ctx.ledger.originalQ0 ?? "").toLowerCase();
  const entityLedgerQuestionRe =
    /\b(not implemented|could not be added|unresolved|all\s+\w+|features|discussed|reverted|superseded|list\s+|how many|every\s+)\b/i;
  const entityLedgerHint =
    ctx.store.hasKgEvents?.() === true &&
    (ctx.telemetry.queryEntityLedgerCalls ?? 0) === 0 &&
    (distinctDocCount >= 8 || entityLedgerQuestionRe.test(ctx.initialQuestionText ?? ctx.ledger.originalQ0 ?? ""))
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
  if (ctx.telemetry.searchTraces.length >= 2 && ctx.prevSearchCapitalizedEntities.size > 0) {
    const repeatedPhrases = [...curCapitalizedEntities].filter((p) => {
      const pLower = p.toLowerCase();
      if (!ctx.prevSearchCapitalizedEntities.has(pLower) || q0Lower.includes(pLower)) return false;
      return true;
    });
    if (repeatedPhrases.length > 0) {
      const receiptsForAnchor = ctx.store.getIssuedReceipts();
      const readDocIdsForAnchor = new Set(receiptsForAnchor.map((r) => r.doc_id));
      const hasUnreadTop10FromS1 = [...ctx.surfacedCandidatesMap.values()].some(
        (c) => c.best_rank <= 10 && !readDocIdsForAnchor.has(c.doc_id),
      );
      if (hasUnreadTop10FromS1) {
        const verifiedTextLower = readVerifiedSlicesReadOnly(ctx.store, receiptsForAnchor).toLowerCase();
        const unverifiedRepeated = repeatedPhrases.find(
          (p) => !verifiedTextLower.includes(p.toLowerCase()),
        );
        if (unverifiedRepeated) {
          parametricAnchorWarning = `[Parametric-Anchor Check] Repeated search entity "${unverifiedRepeated}" does not appear in Q0 or any verified ReadReceipt. Avoid locking onto unverified parametric assumptions; inspect unread high-ranked candidates from earlier searches or reformulate using only Q0 / verified-receipt terms.`;
        }
      }
    }
  }
  ctx.prevSearchCapitalizedEntities = new Set([...curCapitalizedEntities].map((p) => p.toLowerCase()));

  const hopReminder =
    ctx.slotGraphEnabled && ctx.slotGraph.getTotalSlotCount() === 0 && ctx.telemetry.searchTraces.length >= 2
      ? "[FSM_HOP_REMINDER] Multi-step search active without a SlotGraph: call update_slot_graph alongside your next read_node/bm25_search to track resolved upstream entities and remaining hops."
      : undefined;

  const writeSearchBufferFile = (bufferMarkdown: string): string => {
    const fileName = `srch_${ctx.searchBatchSeq}.md`;
    if (ctx.options.blindSandboxRoot) {
      const relPath = `search_results/${fileName}`;
      const absPath = join(ctx.options.blindSandboxRoot, relPath);
      mkdirSync(dirname(absPath), { recursive: true });
      writeFileSync(absPath, bufferMarkdown, "utf-8");
      return relPath;
    }
    return ctx.spillDir.spillText("search_batches", fileName, bufferMarkdown);
  };

  const loadedStates = res.hits.map((h) => ctx.isChunkSpanLoadedInContext(h.doc_id, h.byte_range));
  const pureFileDisclosure = ctx.inlineSearchPreviewHits === 0;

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
      const s1Info = ctx.store.getDocumentStage1Info?.(h.doc_id);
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
        `# Search Batch #${ctx.searchBatchSeq} (snapshot=${res.corpus_version}, profile=${res.lexical_profile}, wiki_leads=${matchedWikiCards.length}, raw_hits=${res.hits.length}, distinct_docs=${uniqueDocs.length}, candidate_pool=${res.total_candidates ?? res.hits.length})`,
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
          const ws1 = ctx.store.getDocumentStage1Info?.(c.doc_id);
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
      ...(planStaticCheck ? [planStaticCheck] : []),
      ...(planReplanReminder ? [planReplanReminder] : []),
      ...(gentleSearchTimeNotice ? [gentleSearchTimeNotice] : []),
    ].join("\n\n");
  } else {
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
      const s1Info = ctx.store.getDocumentStage1Info?.(h.doc_id);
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

    const shownDocs = uniqueInlineDocs.slice(0, ctx.inlineSearchPreviewHits);
    const overflowDocs = uniqueInlineDocs.slice(ctx.inlineSearchPreviewHits);
    const overflowStartDocId = overflowDocs[0]?.doc_id;
    const writeSearchFile = res.hits.length > 0 && overflowDocs.length > 0;
    if (writeSearchFile) {
      const bufferLines: string[] = [
        `# Search Batch #${ctx.searchBatchSeq} (snapshot=${res.corpus_version}, profile=${res.lexical_profile}, wiki_leads=${matchedWikiCards.length}, raw_hits=${res.hits.length}, distinct_docs=${uniqueInlineDocs.length})`,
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
            ...overflowDocs.slice(0, 40).map((d) => {
              const metaPart = d.metaBadge ? ` [${d.metaBadge.slice(0, 48)}]` : "";
              const anchors = Array.isArray(d.hit.matched_anchors)
                ? d.hit.matched_anchors.map((a) => String(a).trim()).filter(Boolean).slice(0, 3)
                : [];
              const anchorPart = anchors.length > 0 ? ` anchors=${anchors.join(",")}` : "";
              const rawMini = String(d.hit.preview_snippet ?? "").replace(/\s+/g, " ").trim();
              const miniSnippet = rawMini ? (rawMini.length > 85 ? `${rawMini.slice(0, 82)}...` : rawMini) : "";
              const secPart = d.hit.section_id ? ` sec=${d.hit.section_id}` : "";
              return `- #${d.bestRank} ${d.doc_id} "${d.title.slice(0, 64)}"${secPart}${metaPart}${anchorPart}${miniSnippet ? ` | ${miniSnippet}` : ""}`;
            }),
            `- If Top-${shownDocs.length} contain look-alike distractors, partial multi-doc steps, or miss a specific constraint, call \`read_node\` directly on matching overflow \`doc_id\`s above (or inspect full snippets via \`read(path="${bufferDisplayPath}", offset=${overflowStartLine}, limit=180)\`).`,
          ].join("\n")
        : undefined;

    const matchedWikiCardsBlock =
      matchedWikiCards.length > 0
        ? [
            "[Section 1: Entity Wiki / Disambiguation Leads (Navigation Only — Verify Raw Docs)]",
            ...matchedWikiCards.map((c, idx) => {
              const ws1 = ctx.store.getDocumentStage1Info?.(c.doc_id);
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

    const effBatchCap = ctx.readBatchSize ?? 8;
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
      ...(planStaticCheck ? [planStaticCheck] : []),
      ...(planReplanReminder ? [planReplanReminder] : []),
      ...(gentleSearchTimeNotice ? [gentleSearchTimeNotice] : []),
    ].join("\n\n");
  }

  const bounded = ctx.spillDir.boundToolText(
    rawOutput,
    `${toolCallId}.json`,
    res,
    pureFileDisclosure
      ? undefined
      : {
          maxBytes: Math.max(80_000, ctx.inlineSearchPreviewHits * 2_200),
          maxLines: Math.max(480, ctx.inlineSearchPreviewHits * 15),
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
}
