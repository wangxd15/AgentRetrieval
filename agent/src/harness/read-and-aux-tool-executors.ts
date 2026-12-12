/**
 * Harness Read & Auxiliary Tool Executors (`harness/read-and-aux-tool-executors.ts`).
 *
 * Houses the execution logic for `read_node`, `submit_reflection`, `compute_helper`,
 * `update_slot_graph`, `dispatch_breakthrough_subagent`, and `query_entity_ledger`.
 */

import { Type } from "../contracts/deps.ts";
import {
  ProgressiveDisclosureSchema,
  SubmitReflectionSchema,
  type ProgressiveDisclosureInput,
  type SubmitReflectionInput,
} from "../contracts/harness.ts";
import type { PiikaToolResultDetails } from "../contracts/retrieval.ts";
import {
  DispatchBreakthroughSubagentSchema,
  normalizeUpdateSlotGraphInput,
  UpdateSlotGraphToolInputSchema,
  type DispatchBreakthroughSubagentInput,
  type UpdateSlotGraphToolInput,
} from "../primitives/schemas.ts";
import { ComputeHelperSchema, type ComputeHelperInput } from "./compute-provider.ts";
import { computeReadSliceLineRange } from "./jev-semantic-verifier.ts";
import {
  estimateReadNodeReservationBytes,
  type HarnessSessionContext,
} from "./session-context.ts";
import { buildDerivedCalendarAnnotation } from "../shared/relative-date-resolver.ts";
import { formatSlotGraphRejectionError } from "./slot-utils.ts";

export const QueryEntityLedgerToolSchema = Type.Object({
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

export const HARNESS_AUX_TOOL_META = {
  readNode: {
    name: "read_node" as const,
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
  },
  submitReflection: {
    name: "submit_reflection" as const,
    label: "Update Revocable Belief Ledger & Evidence Roles",
    description:
      "Update revocable BeliefSlots (OPEN/PARTIAL, VERIFY_WITH_RECEIPTS, or REOPEN_ON_COUNTER_EVIDENCE with dependency cascade), classify document utility roles (protecting BRIDGE_CLUE & COUNTER_EVIDENCE from compaction), and select next route.",
    promptSnippet:
      "Record verified slots with ReadReceipts, reopen contradicted slots, tag BRIDGE_CLUE/COUNTER_EVIDENCE, and persist state.",
    parameters: SubmitReflectionSchema,
  },
  computeHelper: {
    name: "compute_helper" as const,
    label: "Deterministic Date, Timeline & Math Helper",
    description:
      "Perform exact deterministic UTC calendar date differences (date_diff), date offsets (date_offset), chronological event sorting (sort_events), and arithmetic expression evaluation (eval_math) with zero corpus I/O.",
    promptSnippet:
      "Use compute_helper for date_diff, date_offset, sort_events, or eval_math instead of manual date/number arithmetic.",
    parameters: ComputeHelperSchema,
  },
  updateSlotGraph: {
    name: "update_slot_graph" as const,
    label: "Update Multi-Hop SlotGraph FSM & Entity Resolutions",
    description:
      "Maintain the multi-hop dependency DAG (`depends_on`), enforce downstream gating until upstream hops are `resolved`, verify ReadReceipt provenance, and track compact EntityWikiCard ambiguity/aliases.",
    promptSnippet:
      "Register or advance SlotGraph nodes (`depends_on`), ReadReceipt-backed `resolved_entity` bindings, and CompactEntityResolution entries.",
    parameters: UpdateSlotGraphToolInputSchema,
  },
  dispatchSubagent: {
    name: "dispatch_breakthrough_subagent" as const,
    label: "Dispatch Bounded Breakthrough Lead Subagent",
    description:
      "Dispatch an isolated read-only subagent sharing the parent GlobalBudgetLedger to verify an unexpected high-value lead and return ReadReceipt-grounded findings.",
    promptSnippet:
      "Verify a side-branch document/section lead within shared budget and collect verified ReadReceipts.",
    parameters: DispatchBreakthroughSubagentSchema,
  },
  queryEntityLedger: {
    name: "query_entity_ledger" as const,
    label: "Query Structured Entity Timeline Ledger",
    description:
      "Read-only chronological query over compiled `kg_events` to enumerate cross-document entities, acquisitions, counts, lifecycle transitions (SUPERSEDED / ATTEMPT_FAILED), and source document pointers without consuming search or read budgets.",
    promptSnippet:
      "Filter compiled entity timeline events by entity_query, partition_key, actor, lifecycle_state, or date range.",
    parameters: QueryEntityLedgerToolSchema,
  },
} as const;

export async function executeReadNodeTool(
  ctx: HarnessSessionContext,
  _toolCallId: string,
  params: ProgressiveDisclosureInput,
  signal?: AbortSignal,
) {
  if (signal?.aborted) {
    throw new Error("read_node aborted via AbortSignal.");
  }
  const isJevRead = params.action === "JEV_SCORE_DOC_SECTIONS";
  const isInspectCard = params.action === "INSPECT_DOC_CARD";
  if (
    isJevRead &&
    (!ctx.budget.canRunJev() ||
      ctx.budget.ledger.used_jev_calls + ctx.inFlightJevCalls >= ctx.budget.ledger.max_jev_calls)
  ) {
    const failDetails: PiikaToolResultDetails = {
      retrievedDocids: [],
      corpus_version: ctx.store.corpusVersion,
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

  const scopedAccess = ctx.resolveScopedDocAccess(params.doc_id);
  const effectiveDocId = scopedAccess.effectiveDocId;
  const readStage1Info = scopedAccess.stage1Info;
  if (!scopedAccess.allowed) {
    if (scopedAccess.countAsScopeViolation) {
      ctx.telemetry.scopeBlocks += 1;
    }
    ctx.telemetry.readTraces.push({
      turn_index: ctx.ledger.turnCount,
      action: params.action,
      doc_id: effectiveDocId,
      chunk_id: params.chunk_id,
      section_id: params.section_id,
      bytes_read: 0,
      found: false,
    });
    const failDetails: PiikaToolResultDetails = {
      retrievedDocids: [],
      corpus_version: ctx.store.corpusVersion,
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

  let remainingReadBytes = Math.max(
    0,
    ctx.budget.ledger.max_read_bytes - (ctx.budget.ledger.used_read_bytes + ctx.inFlightReadBytes),
  );
  if (!isJevRead && remainingReadBytes <= 0) {
    const projectedBytes =
      ctx.budget.ledger.used_read_bytes +
      ctx.inFlightReadBytes +
      estimateReadNodeReservationBytes(params.action, params.max_bytes);
    if (ctx.budget.tryExtendReadBytesForInFlight(projectedBytes)) {
      ctx.syncBudgetExtensionsToTelemetry();
      remainingReadBytes = Math.max(
        0,
        ctx.budget.ledger.max_read_bytes - (ctx.budget.ledger.used_read_bytes + ctx.inFlightReadBytes),
      );
    }
  }
  if (!isJevRead && remainingReadBytes <= 0) {
    const failDetails: PiikaToolResultDetails = {
      retrievedDocids: [],
      corpus_version: ctx.store.corpusVersion,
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
          text: `[GlobalBudgetGate] Read-byte budget exhausted (${ctx.budget.ledger.used_read_bytes}/${ctx.budget.ledger.max_read_bytes} used, ${ctx.inFlightReadBytes} in-flight). Conclude with current receipts.`,
        },
      ],
      details: failDetails,
    };
  }

  const isWikiCardSubtree =
    params.action === "READ_SECTION_SUBTREE" &&
    (readStage1Info?.doc_kind === "wiki_card" || effectiveDocId.startsWith("wiki_"));
  const defaultSubtreeMaxBytes = isWikiCardSubtree ? 32_768 : 12_288;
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
  const prevIssuedForDoc = isJevRead
    ? []
    : ctx.store.getIssuedReceipts().filter((rec) => rec.doc_id === effectiveDocId);
  if (isJevRead) {
    ctx.inFlightJevCalls += 1;
  } else {
    ctx.inFlightReadBytes += reservedReadBytes;
  }

  let res: Awaited<ReturnType<typeof ctx.primitives.readNode>>;
  try {
    res = await ctx.primitives.readNode(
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
      ctx.inFlightJevCalls = Math.max(0, ctx.inFlightJevCalls - 1);
    } else {
      ctx.inFlightReadBytes = Math.max(0, ctx.inFlightReadBytes - reservedReadBytes);
    }
  }
  if (signal?.aborted) {
    throw new Error("read_node aborted via AbortSignal.");
  }

  if (!res.found || !res.receipt) {
    ctx.telemetry.readTraces.push({
      turn_index: ctx.ledger.turnCount,
      action: params.action,
      doc_id: params.doc_id,
      chunk_id: params.chunk_id,
      section_id: params.section_id,
      bytes_read: 0,
      found: false,
    });
    ctx.planMonitor.recordReadOutcome({
      turnIndex: ctx.ledger.turnCount,
      docId: params.doc_id,
      found: false,
      isWiki: false,
      readCountSinceLastSearch: ctx.readsSinceLastSearch,
    });
    ctx.budget.refreshWallClock();
    const failReadRemainingMs =
      ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
    const failPlanReminder = ctx.planMonitor.buildFailureReplanReminderIfNeeded({
      remainingWallMs: failReadRemainingMs,
      searchCalls: ctx.telemetry.searchTraces.length,
      readsSinceLastSearch: ctx.readsSinceLastSearch,
    });
    const failPlanSnap = ctx.planMonitor.getTelemetrySnapshot();
    ctx.telemetry.planReplanRemindersIssued = failPlanSnap.planReplanRemindersIssued;
    const failDetails: PiikaToolResultDetails = {
      retrievedDocids: [],
      corpus_version: ctx.store.corpusVersion,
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
          text: [
            `[read_node NOT_FOUND] ${res.error_message ?? "Target node not found."}`,
            ...(failPlanReminder ? [failPlanReminder] : []),
          ].join("\n"),
        },
      ],
      details: failDetails,
    };
  }

  if (params.action === "JEV_SCORE_DOC_SECTIONS") {
    ctx.budget.recordJevCall();
  }
  ctx.budget.recordReadBytes(res.bytes_read);
  ctx.readsSinceLastSearch += 1;
  const r = res.receipt;
  const postReadStage1 = readStage1Info ?? ctx.store.getDocumentStage1Info?.(res.doc_id);
  const isPrimaryBodyRead =
    !isJevRead &&
    !isInspectCard &&
    postReadStage1?.doc_kind !== "wiki_card" &&
    res.bytes_read > 0;
  if (isPrimaryBodyRead) {
    ctx.zeroGainReadsCount += 1;
    ctx.zeroGainReadBytes += res.bytes_read;
    if (res.bytes_read >= 256) {
      const hasUncoveredSpan = r.actual_read_ranges.some(([sb, eb]) => {
        if (eb <= sb) return false;
        return !prevIssuedForDoc.some((prev) =>
          prev.actual_read_ranges.some(([ps, pe]) => sb >= ps && eb <= pe),
        );
      });
      if (hasUncoveredSpan) {
        ctx.budget.recordMarginalGain("read_new_primary", res.bytes_read);
      }
    }
  }
  const recordedEvidenceText = res.doc_title
    ? `[Document: ${res.doc_title}]\n${res.utf8_text}`
    : res.utf8_text;
  if (postReadStage1?.doc_kind !== "wiki_card") {
    ctx.slotGraph.recordReadEvidence(r, recordedEvidenceText);
  }
  ctx.telemetry.readTraces.push({
    turn_index: ctx.ledger.turnCount,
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
        ctx.store,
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
  const readDocIdsSet = new Set(ctx.store.getIssuedReceipts().map((rec) => rec.doc_id));
  const relatedHints =
    params.action !== "JEV_SCORE_DOC_SECTIONS" && typeof ctx.store.getRelatedDocumentHints === "function"
      ? ctx.store.getRelatedDocumentHints(res.doc_id, ctx.implicitScopeSet, 6, readDocIdsSet)
      : [];
  const relatedHintsLine =
    relatedHints.length > 0
      ? `[Related Unread Corpus Articles: ${relatedHints
          .map((h) => `doc=${h.doc_id} "${h.title}" (${h.reason})`)
          .join("; ")}]`
      : undefined;
  const nextChain: string[] = [];
  if (postReadStage1?.next_in_thread_doc_id && typeof ctx.store.getDocumentStage1Info === "function") {
    const chainSeen = new Set<string>([res.doc_id]);
    let curId: string | undefined = postReadStage1.next_in_thread_doc_id;
    while (curId && !chainSeen.has(curId) && nextChain.length < 4) {
      chainSeen.add(curId);
      if (!ctx.implicitScopeSet || ctx.implicitScopeSet.has(curId)) {
        nextChain.push(curId);
      }
      curId = ctx.store.getDocumentStage1Info(curId)?.next_in_thread_doc_id;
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
    ctx.slotGraphEnabled && ctx.zeroGainReadsCount >= 5 && ctx.zeroGainReadBytes >= 14_336
      ? `[Controller Zero-Gain Read Gate] ${ctx.zeroGainReadsCount} primary reads (${ctx.zeroGainReadBytes}B) since your last SlotGraph progress. Call \`update_slot_graph\` to record resolved entities/evidence_pointers (unlocking +16KB read bonus per resolved slot), or pivot \`bm25_search\` instead of scanning another unverified doc.`
      : undefined;
  const stopLossHint =
    ctx.slotGraphEnabled && ctx.readsSinceLastSearch >= 3 && ctx.slotGraph.getResolvedSlotCount() === 0
      ? `[Stop-Loss Hint] You have read ${ctx.readsSinceLastSearch} nodes from the current search batch without resolving a slot. Avoid reading more off-target sections from the same batch — either run 1 broadened/synonym bm25_search rewrite (if search budget remains) or conclude/abstain from verified ReadReceipts.`
      : undefined;
  ctx.budget.refreshWallClock();
  const postReadRemainingWallMs =
    ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  ctx.planMonitor.recordReadOutcome({
    turnIndex: ctx.ledger.turnCount,
    docId: res.doc_id,
    found: true,
    isWiki: postReadStage1?.doc_kind === "wiki_card" || res.doc_id.startsWith("wiki_"),
    readCountSinceLastSearch: ctx.readsSinceLastSearch,
  });
  const readPlanReminder = ctx.planMonitor.buildFailureReplanReminderIfNeeded({
    remainingWallMs: postReadRemainingWallMs,
    searchCalls: ctx.telemetry.searchTraces.length,
    readsSinceLastSearch: ctx.readsSinceLastSearch,
  });
  if (readPlanReminder) {
    const readPlanSnap = ctx.planMonitor.getTelemetrySnapshot();
    ctx.telemetry.planReplanRemindersIssued = readPlanSnap.planReplanRemindersIssued;
  }
  const gentleReadTimeNotice = ctx.buildGentleTimeHeadroomNotice(
    postReadRemainingWallMs,
    ctx.budget.ledger.max_wall_clock_ms,
  );
  const derivedCalendarLine =
    !isJevRead && !isInspectCard && postReadStage1?.doc_kind !== "wiki_card"
      ? buildDerivedCalendarAnnotation({
          title: res.doc_title,
          metadataText: [
            postReadStage1?.canonical_metadata?.badge_line,
            postReadStage1?.temporal_or_status,
          ]
            .filter(Boolean)
            .join(" | "),
          text: res.utf8_text,
          startLine: lineRange?.startLine ?? 1,
        })
      : undefined;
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
    ...(derivedCalendarLine ? [derivedCalendarLine] : []),
    ...(zeroGainGateWarning ? [zeroGainGateWarning] : []),
    ...(stopLossHint ? [stopLossHint] : []),
    ...(readPlanReminder ? [readPlanReminder] : []),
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
    corpus_version: ctx.store.corpusVersion,
    receipts: [r],
    doc_id: res.doc_id,
    bytes_read: res.bytes_read,
  };

  return {
    content: [{ type: "text" as const, text: textOut }],
    details,
  };
}

export async function executeSubmitReflectionTool(
  ctx: HarnessSessionContext,
  _toolCallId: string,
  params: SubmitReflectionInput,
  signal: AbortSignal | undefined,
  cwd: string,
  ctxSignal?: AbortSignal,
) {
  if (signal?.aborted || ctxSignal?.aborted) {
    throw new Error("submit_reflection aborted via AbortSignal.");
  }
  ctx.ledger.evolvedQ0 = params.updated_q0_statement || ctx.ledger.evolvedQ0;
  ctx.ledger.lastRouteDecision = params.next_route_decision;

  const verificationWarnings: string[] = [];
  const cascadedReopens: string[] = [];

  for (const upd of params.slot_updates ?? []) {
    if (upd.action === "OPEN_OR_PARTIAL") {
      ctx.ledger.upsertSlot({
        slot_id: upd.slot_id,
        description: upd.description,
        depends_on_slots: upd.depends_on_slots,
        status: upd.values.length > 0 ? "PARTIAL" : "NULL",
        k_candidate_values: upd.values,
      });
    } else if (upd.action === "VERIFY_WITH_RECEIPTS") {
      const v = ctx.ledger.verifySlotWithReceipts({
        slot_id: upd.slot_id,
        description: upd.description,
        depends_on_slots: upd.depends_on_slots,
        values: upd.values,
        receipt_ids: upd.receipt_ids,
        store: ctx.store,
        requireValidReceipts: ctx.flags.enable_lightweight_verifier,
      });
      if (!v.accepted && v.error) {
        verificationWarnings.push(v.error);
      }
    } else if (upd.action === "REOPEN_ON_COUNTER_EVIDENCE") {
      const reason = upd.reopen_reason ?? "Counter-evidence or supersession detected";
      const r = ctx.ledger.applyCounterEvidence({
        slot_id: upd.slot_id,
        counter_receipt_ids: upd.receipt_ids,
        reason,
      });
      const fsmReopened = ctx.slotGraph.applyReopen(upd.slot_id, reason);
      cascadedReopens.push(...r.reopened_slot_ids, ...fsmReopened);
    }
  }

  ctx.telemetry.reopenedSlotCount += new Set(cascadedReopens).size;
  ctx.telemetry.resolvedSlotCount = ctx.slotGraph.getResolvedSlotCount();

  if (ctx.flags.enable_entity_wiki_card && params.wiki_cards) {
    for (const card of params.wiki_cards) {
      ctx.ledger.upsertWikiCard(card);
    }
  }

  for (const note of params.reading_notes) {
    ctx.ledger.recordDocumentEvidence({
      doc_id: note.doc_id,
      doc_title: note.doc_title,
      visited_nodes: note.visited_nodes,
      utility_role: note.utility_role,
      agent_summary_note: note.agent_summary_note,
      receipt_ids: note.receipt_ids,
      updated_at_turn: ctx.ledger.turnCount,
    });
  }

  const progress = ctx.ledger.computeProgressSnapshot();
  const savedPath = ctx.ledger.persistMarkdown(cwd, ctx.slotGraph);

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
}

export async function executeComputeHelperTool(
  ctx: HarnessSessionContext,
  _toolCallId: string,
  params: ComputeHelperInput,
  signal?: AbortSignal,
) {
  if (signal?.aborted) {
    throw new Error("compute_helper aborted via AbortSignal.");
  }
  const out = await ctx.computeProvider.execute(params, signal);
  ctx.computedValuesLog.push(out.text);
  ctx.budget.refreshWallClock();
  const postComputeRemainingWallMs =
    ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  const headroomNotice = ctx.buildGentleTimeHeadroomNotice(
    postComputeRemainingWallMs,
    ctx.budget.ledger.max_wall_clock_ms,
  );
  const timeNotice = headroomNotice ? `\n${headroomNotice}` : "";
  return {
    content: [{ type: "text" as const, text: `${out.text}${timeNotice}` }],
    details: out.details,
  };
}

export async function executeUpdateSlotGraphTool(
  ctx: HarnessSessionContext,
  _toolCallId: string,
  rawParams: unknown,
  signal: AbortSignal | undefined,
  cwd: string,
  ctxSignal?: AbortSignal,
) {
  if (signal?.aborted || ctxSignal?.aborted) {
    throw new Error("update_slot_graph aborted via AbortSignal.");
  }

  const params = normalizeUpdateSlotGraphInput(rawParams as UpdateSlotGraphToolInput);
  const result = await ctx.slotGraph.applyUpdate(params, {
    m3Client: ctx.options.m3Client,
    signal,
  });
  const stats = ctx.slotGraph.getStats();
  ctx.telemetry.blockedSlotAttempts = stats.blocked_slot_attempts;
  ctx.telemetry.resolvedSlotCount = stats.resolved_slot_count;
  let bonusGrantedBytes = 0;
  if (result.accepted) {
    ctx.telemetry.slotGraphUpdates = (ctx.telemetry.slotGraphUpdates ?? 0) + 1;
    ctx.ledger.persistMarkdown(cwd, ctx.slotGraph);
    let newPointerCount = 0;
    const newlyResolved: string[] = [];
    for (const s of ctx.slotGraph.getSlots()) {
      for (const ptr of s.evidence_pointers ?? []) {
        if (!ctx.seenSlotPointers.has(ptr)) {
          ctx.seenSlotPointers.add(ptr);
          newPointerCount += 1;
        }
      }
      if (s.status === "resolved" && !ctx.rewardedSlotIds.has(s.slot_id)) {
        ctx.rewardedSlotIds.add(s.slot_id);
        newlyResolved.push(s.slot_id);
        bonusGrantedBytes += ctx.budget.grantIncentiveReadBonus(16_384, 131_072);
      }
    }
    if (newPointerCount > 0 || newlyResolved.length > 0) {
      ctx.zeroGainReadsCount = 0;
      ctx.zeroGainReadBytes = 0;
    }
  }

  const formattedErrors = result.errors.map(formatSlotGraphRejectionError);
  const bonusTag =
    bonusGrantedBytes > 0
      ? ` | budget_bonus=+${bonusGrantedBytes}B (max_read=${ctx.budget.ledger.max_read_bytes})`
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
}

export async function executeDispatchSubagentTool(
  ctx: HarnessSessionContext,
  _toolCallId: string,
  params: DispatchBreakthroughSubagentInput,
  signal?: AbortSignal,
) {
  const report = await ctx.subagentManager.dispatch(params, signal);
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
    ctx.slotGraph.recordReadEvidence(rec, report.summary);
    const recBytes = rec.actual_read_ranges.reduce(
      (acc, [s, e]) => acc + Math.max(0, e - s),
      0,
    );
    ctx.telemetry.readTraces.push({
      turn_index: ctx.ledger.turnCount,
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
      corpus_version: ctx.store.corpusVersion,
      receipts: report.receipts,
    },
  };
}

export async function executeQueryEntityLedgerTool(
  ctx: HarnessSessionContext,
  _toolCallId: string,
  params: {
    entity_query?: string;
    partition_key?: string;
    actor?: string;
    lifecycle_state?: string;
    date_from?: string;
    date_to?: string;
    limit?: number;
  },
) {
  ctx.telemetry.queryEntityLedgerCalls = (ctx.telemetry.queryEntityLedgerCalls ?? 0) + 1;
  const rows = ctx.primitives.queryEntityLedger({
    entityQuery: params.entity_query,
    partitionKey: params.partition_key,
    actor: params.actor,
    lifecycleState: params.lifecycle_state,
    dateFrom: params.date_from,
    dateTo: params.date_to,
    allowedDocIds: ctx.implicitScopeSet,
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
      corpus_version: ctx.store.corpusVersion,
      match_count: rows.length,
      source_doc_ids: [...new Set(rows.map((r) => r.source_doc_id))],
    },
  };
}
