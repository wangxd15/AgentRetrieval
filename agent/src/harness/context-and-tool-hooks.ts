/**
 * Harness Lifecycle Hooks (`harness/context-and-tool-hooks.ts`).
 *
 * Implements `before_agent_start`, `context`, `context_with_system`, `tool_call`,
 * `turn_end`, and `session_shutdown` against `HarnessSessionContext` without
 * requiring Pi runtime imports.
 */

import type { ProgressiveDisclosureInput } from "../contracts/harness.ts";
import { normalizeSearchToolInput, type Bm25SearchToolInput } from "../primitives/schemas.ts";
import { enforceSandboxReadJail } from "./sandbox-and-telemetry.ts";
import {
  estimateReadNodeReservationBytes,
  type HarnessSessionContext,
} from "./session-context.ts";
import { substituteSlotChainInSearchRequest } from "./slot-utils.ts";
import { compactContextMessages } from "./state-and-compaction.ts";

export async function handleBeforeAgentStart(
  ctx: HarnessSessionContext,
  event: { messageType?: string; prompt?: string; systemPrompt: string },
) {
  if (event.messageType === "user" && event.prompt) {
    if (!ctx.initialQuestionText) {
      ctx.initialQuestionText = event.prompt;
    }
    ctx.ledger.initializeQuestion(event.prompt);
    ctx.slotGraph.recordQuestion(event.prompt);
  }
  ctx.resetRunState();

  // V0_BARE_TOOLS keeps system prompt strictly minimal (I/O contract only, zero retrieval heuristics or skills)
  if (ctx.flags.stage_preset === "V0_BARE_TOOLS") {
    const bareHeader = [
      `\n\n# [Minimal Corpus I/O Contract]`,
      `- Stage: V0_BARE_TOOLS | Corpus Snapshot: ${ctx.store.corpusVersion} | Active Tools: read, bm25_search, read_node`,
      `- Grounding & Output: Search and read document nodes before answering. Preserve any requested concise format (e.g. \\boxed{...}). If the corpus lacks supporting evidence, state that the information is not found.`,
    ].join("\n");
    return {
      systemPrompt: `${event.systemPrompt}${bareHeader}`,
    };
  }

  const header = [
    `\n\n# [Retrieval Harness Environment]`,
    `- Active Stage: ${ctx.flags.stage_preset} | Corpus Snapshot: ${ctx.store.corpusVersion} | Lexical Profile: ${ctx.flags.lexical_profile}`,
    ...(ctx.flags.enable_revocable_controller
      ? [
          `- Persistent State File: workspace/investigation_state.md`,
          `- Controller Discipline: Decompose multi-hop dependencies with \`update_slot_graph\` (upstream \`depends_on\` slots must be \`resolved\` before activating downstream hops), read evidence via \`read_node\` for ReadReceipts, and call \`submit_reflection\` when recording doc utility roles or triggering \`REOPEN_ON_COUNTER_EVIDENCE\`.`,
        ]
      : []),
    ...(ctx.slotGraphEnabled
      ? [
          `- Multi-Hop SlotGraph Protocol: When Q0 involves >=2 hops, bridge unknowns ("the X of the Y..."), or comparisons, call \`update_slot_graph\` IN PARALLEL with your Turn-1 \`bm25_search\` to declare \`slots\` (\`slot_id\`, \`question_template\`, \`depends_on\`, \`status: "active"|"pending"\`). Advance upstream slots to \`status: "resolved"\` (with \`resolved_entity\` and ReadReceipt \`evidence_pointers\`) after \`read_node\` before searching downstream \`depends_on\` slots. Downstream \`bm25_search\` sub-queries may use \`{slot_id}\` placeholders or \`depends_on\` inheritance to inject resolved upstream entities automatically.`,
        ]
      : []),
    ...(ctx.inlineSearchPreviewHits === 0
      ? [
          `- Pure File-Based Progressive Disclosure (grep -> read -> read_node): \`bm25_search\` writes all matched Entity Wiki / Disambiguation navigation leads (Section 1) and Distinct Candidate Documents Overview + ranked raw hits #1..N with BM25/KWIC \`PreviewWindow\` snippets (Section 2) to \`search_results/srch_<N>.md\` and returns a compact file manifest with exact line ranges. Call \`read(path="search_results/srch_<N>.md", offset=1, limit=180)\` (paginating further if \`total_lines > 180\`) to inspect Wiki leads and candidate docs. When Section 1 lists a relevant \`wiki_entity::*\` / \`wiki_disambig::*\` card, call \`read_node(doc_id="wiki_...", action="READ_SECTION_SUBTREE")\` for its full timeline and source pointers, and ALWAYS call \`read_node(...)\` on Rank #1 plus ALL relevant distinct sessions/threads/articles (following \`next=...\` on Slack/session replies) for authoritative \`ReadReceipt\` citations.`,
        ]
      : [
          `- Inline Compact Batch Preview & ${ctx.readBatchSize === 1 ? "Sequential" : "Batch"} Read (Overrides \`AGENTS.md\` srch_N manifest rule): \`bm25_search\` ALREADY returns Section 1 Entity Wiki leads AND Top-${ctx.inlineSearchPreviewHits} deduplicated distinct-doc compact \`Preview\` cards directly inline in its output — do NOT call \`read(search_results/srch_<N>.md)\` for ranks #1..#${ctx.inlineSearchPreviewHits}. Jointly inspect all inline candidates first, verify relevant \`wiki_*\` timelines via \`read_node\`, and ${
            ctx.readBatchSize === 1
              ? "read relevant primary docs sequentially via `read_node` (1 doc per turn)"
              : `issue parallel \`read_node\` calls in a SINGLE batch turn (up to ${ctx.readBatchSize ?? 8} distinct docs per batch)`
          } to verify Rank #1 plus ALL complementary/multi-event candidates; before skipping Rank #1..#5 or any \`[SAME_TITLE ...]\` sibling while reading lower ranks, verify its preview rules it out rather than skipping on title wording alone (or include it in the batch); inspect overflow ranks >#${ctx.inlineSearchPreviewHits} via the appended title index or \`read(path="search_results/srch_<N>.md", offset=..., limit=180)\`.`,
        ]),
    `- Search Schema Reminder: Every \`bm25_search\` sub-query requires \`qi_id\`, \`target_slot_id\`, \`qi_text\`, and \`conditions: [{ condition_id, strictness_tier: "MODERATE"|"STRICT"|"LOOSE_REGEX", lexical_chunk_query }]\` (and optional \`ripgrep_pattern\`, \`active_hop_window_logic\`, \`channel_preference: "auto"|"bm25"|"sparse"|"hybrid"\`). Optionally pass \`confirmed_facts\`, \`missing_gaps\`, and \`superseded_or_reopened\` on \`bm25_search\` to track verified findings and temporal updates cleanly without extra turns.`,
    ctx.slotGraphEnabled
      ? `- Citation, Abstention & Minor-Premise Rule: Cite ONLY \`read_node\`-verified intervals (\`[doc_id:section_id:chunk_id@start-end]\` or \`cite=[doc_id#chunk_id | bytes=start..end]\`). If a bridge document is missing, an event belongs only to another speaker/artifact, or a requested UI control does not exist, put explicit abstention inside \`\\boxed{Insufficient evidence}\` (NEVER fill broken hops from world memory!). Conversely, if the core event and entity ARE verified in primary text with only a minor date/phrasing discrepancy in Q0, put the verified factual answer in \`\\boxed{...}\` and note the exact corpus date/detail outside.`
      : `- Citation, Pre-Delivery Rubric Check & Adaptive Synthesis: Cite verified primary documents via \`[doc_id#Lstart-Lend]\` (copied from \`doc_cite=[...]\` in \`read_node\`). Before settling, verify: (1) exact speaker/owner/container/date identity (never attribute Speaker B's action to Speaker A or substitute a surface Q0 entity for an unverified defining hop); (2) complete multi-hop search closure while budget allows, trusting corpus-backed functional equivalence; (3) all distinct verified items, branches, and compound reasons included cleanly, following any output wrapper requested in \`Q0\` with plain ASCII spacing.`,
    ...(ctx.enableComputeHelper
      ? [
          `- Deterministic Calculations: Anchor relative time phrases ("next month", "last Friday", "a week ago") to the source document's header timestamp and use \`compute_helper\` (\`date_diff\`, \`date_offset\`, \`sort_events\`, \`eval_math\`) for ALL date arithmetic, chronological ordering, counting, and math calculations instead of mental math.`,
        ]
      : []),
  ].join("\n");

  return {
    systemPrompt: `${event.systemPrompt}${header}`,
  };
}

export async function handleContext<TMsg>(
  ctx: HarnessSessionContext,
  event: { messages: TMsg[] },
) {
  const READ_FOLDING_CONTEXT_CHAR_THRESHOLD = 320_000;
  let totalMessageChars = 0;
  for (const m of event.messages) {
    if (!m || typeof m !== "object") continue;
    const content = (m as { content?: unknown }).content;
    if (typeof content === "string") {
      totalMessageChars += content.length;
    } else if (Array.isArray(content)) {
      for (const part of content) {
        if (part && typeof part === "object" && typeof (part as { text?: unknown }).text === "string") {
          totalMessageChars += ((part as { text: string }).text).length;
        }
      }
    }
  }
  const enableEvidencePruning =
    ctx.flags.enable_jev_compaction && ctx.ledger.turnCount >= ctx.compactEveryNTurns;
  const enableSearchBufferFolding = ctx.preservePrefixCache
    ? totalMessageChars > 240_000
    : (ctx.inlineSearchPreviewHits === 0 && ctx.ledger.turnCount >= ctx.compactEveryNTurns) ||
      (ctx.inlineSearchPreviewHits > 0 && ctx.telemetry.searchTraces.length >= 2);
  const enableReadPressureFolding = totalMessageChars > READ_FOLDING_CONTEXT_CHAR_THRESHOLD;
  if (
    !enableEvidencePruning &&
    !enableSearchBufferFolding &&
    !enableReadPressureFolding &&
    ctx.ledger.getMaterializedSkills().size === 0
  ) {
    return;
  }
  const compacted = compactContextMessages(event.messages, ctx.ledger, {
    preserveRecentMessages: 6,
    enableJevPruning: enableEvidencePruning,
    enableSearchFolding: enableSearchBufferFolding,
    enableSkillFolding: true,
    maxContextCharsForReadFolding: READ_FOLDING_CONTEXT_CHAR_THRESHOLD,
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
    ctx.telemetry.compactionEvents += 1;
  }
  return { messages: compacted as TMsg[] };
}

export async function handleContextWithSystem<TMsg>(
  ctx: HarnessSessionContext,
  event: { messages: TMsg[] },
) {
  if (!ctx.flags.enable_revocable_controller || event.messages.length === 0) {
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
      harness_live_ledger: ctx.renderLiveLedgerSection(),
    },
  };
  return {
    messages: [updatedFirst as TMsg, ...event.messages.slice(1)],
  };
}

export async function handleToolCall(
  ctx: HarnessSessionContext,
  event: { toolName: string; input: unknown },
  toolCtx: { cwd: string; signal?: AbortSignal },
) {
  if (event.toolName === "read" && ctx.options.blindSandboxRoot) {
    const requestedPath = String((event.input as { path?: unknown } | undefined)?.path ?? "");
    const jail = enforceSandboxReadJail(requestedPath, ctx.options.blindSandboxRoot, toolCtx.cwd);
    if (!jail.allowed) {
      ctx.telemetry.sandboxReadJailBlocks += 1;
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
    const scopedAccess = ctx.resolveScopedDocAccess(readInput.doc_id);
    if (!scopedAccess.allowed) {
      if (scopedAccess.countAsScopeViolation) {
        ctx.telemetry.scopeBlocks += 1;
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
    const curNoProgressStreak = ctx.computeEvalStyleNoProgressStreak();
    if (curNoProgressStreak + ctx.inFlightSearchCalls >= 5 && ctx.readsSinceLastSearch === 0) {
      ctx.telemetry.controllerBlocks += 1;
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

  const budgetDecision = ctx.budget.checkToolGate(event.toolName, {
    estimatedReadBytes: estimatedBytes,
    signal: toolCtx.signal,
  });
  if (!budgetDecision.allowed) {
    ctx.syncBudgetExtensionsToTelemetry();
    ctx.telemetry.budgetBlocks += 1;
    return {
      block: true,
      reason: `${budgetDecision.reason ?? "[GlobalBudgetGate] Budget exhausted."} CRITICAL: Do NOT call any more tools; immediately write your final grounded answer (or explicit abstention) using only ReadReceipts already collected.`,
    };
  }
  ctx.budget.refreshWallClock();
  let remainingWallMs = ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
  if (
    !ctx.enableLegacyWrapUpBlock &&
    ctx.flags.enable_retrieval_skill &&
    ctx.budget.ledger.max_wall_clock_ms >= 60_000 &&
    remainingWallMs <= 25_000
  ) {
    if (
      ctx.budget.tryExtendDimension(
        "wall_clock_ms",
        ctx.budget.ledger.elapsed_wall_clock_ms + 60_000,
        "active_tool_wall_headroom",
      )
    ) {
      ctx.budget.refreshWallClock();
      remainingWallMs = ctx.budget.ledger.max_wall_clock_ms - ctx.budget.ledger.elapsed_wall_clock_ms;
    }
  }
  ctx.syncBudgetExtensionsToTelemetry();
  if (ctx.enableLegacyWrapUpBlock) {
    const wrapUpThresholdMs = ctx.budget.ledger.max_wall_clock_ms >= 150_000 ? 58_000 : 42_000;
    const isWrapUpGatedTool =
      event.toolName === "bm25_search" ||
      event.toolName === "read_node" ||
      event.toolName === "read" ||
      event.toolName === "update_slot_graph" ||
      event.toolName === "submit_reflection" ||
      event.toolName === "compute_helper" ||
      event.toolName === "dispatch_breakthrough_subagent";
    if (
      ctx.flags.enable_retrieval_skill &&
      ctx.budget.ledger.max_wall_clock_ms >= 90_000 &&
      isWrapUpGatedTool &&
      ((remainingWallMs <= wrapUpThresholdMs && ctx.store.getIssuedReceipts().length >= 1) ||
        remainingWallMs <= 36_000)
    ) {
      ctx.telemetry.budgetBlocks += 1;
      return {
        block: true,
        reason: `[WrapUpGuard] Only ${Math.max(0, Math.round(remainingWallMs / 1000))}s of wall-clock budget remain and ${ctx.store.getIssuedReceipts().length} ReadReceipt(s) are already verified. CRITICAL: Do NOT call any more tools; immediately write your complete standalone grounded answer (or explicit abstention if a required fact/premise is missing) using only ReadReceipts already collected.`,
      };
    }
  } else if (
    ctx.flags.enable_retrieval_skill &&
    ctx.budget.ledger.max_wall_clock_ms >= 60_000 &&
    remainingWallMs <= 25_000 &&
    event.toolName === "bm25_search" &&
    ctx.store.getIssuedReceipts().length >= 1
  ) {
    ctx.telemetry.budgetBlocks += 1;
    return {
      block: true,
      reason:
        "[Gentle Wrap-Up (<25s remaining)] Less than 25s remain and verified ReadReceipts are already collected. Skip starting new searches; finish any essential quick read/compute_helper or write your complete standalone grounded answer now (keep reasoning concise so your answer completes within budget).",
    };
  } else if (
    ctx.flags.enable_retrieval_skill &&
    ctx.budget.ledger.max_wall_clock_ms >= 90_000 &&
    remainingWallMs <= 14_000 &&
    (event.toolName === "read_node" || event.toolName === "read") &&
    ctx.store.getIssuedReceipts().length >= 6
  ) {
    ctx.telemetry.budgetBlocks += 1;
    return {
      block: true,
      reason: `[Emergency Synthesis Floor (<14s remaining)] Only ${Math.max(0, Math.round(remainingWallMs / 1000))}s remain and ${ctx.store.getIssuedReceipts().length} ReadReceipts are already verified. Stop reading additional nodes and write your complete standalone grounded answer immediately so your output is not cut off.`,
    };
  }
  if (
    event.toolName === "bm25_search" &&
    ctx.budget.ledger.used_search_calls + ctx.inFlightSearchCalls >= ctx.budget.ledger.max_search_calls
  ) {
    const projectedCalls = ctx.budget.ledger.used_search_calls + ctx.inFlightSearchCalls + 1;
    if (ctx.budget.tryExtendSearchCallsForInFlight(projectedCalls)) {
      ctx.syncBudgetExtensionsToTelemetry();
    } else {
      ctx.telemetry.budgetBlocks += 1;
      return {
        block: true,
        reason: `[GlobalBudgetGate] Search call budget exhausted (${ctx.budget.ledger.used_search_calls}/${ctx.budget.ledger.max_search_calls}, inFlight=${ctx.inFlightSearchCalls}). CRITICAL: Do NOT call any more tools; immediately write your final grounded answer (or explicit abstention) using only ReadReceipts already collected.`,
      };
    }
  }
  if (isJevSectionScore && ctx.budget.ledger.used_jev_calls + ctx.inFlightJevCalls >= ctx.budget.ledger.max_jev_calls) {
    ctx.telemetry.budgetBlocks += 1;
    return {
      block: true,
      reason: "[GlobalBudgetGate] JEV call budget exhausted before JEV_SCORE_DOC_SECTIONS. CRITICAL: Do NOT call any more tools; immediately write your final grounded answer using only ReadReceipts already collected.",
    };
  }
  if (
    event.toolName === "read_node" &&
    !isJevSectionScore &&
    ctx.budget.ledger.used_read_bytes + ctx.inFlightReadBytes + (estimatedBytes ?? 512) > ctx.budget.ledger.max_read_bytes
  ) {
    const projectedBytes =
      ctx.budget.ledger.used_read_bytes + ctx.inFlightReadBytes + (estimatedBytes ?? 512);
    if (ctx.budget.tryExtendReadBytesForInFlight(projectedBytes)) {
      ctx.syncBudgetExtensionsToTelemetry();
    } else {
      ctx.telemetry.budgetBlocks += 1;
      return {
        block: true,
        reason: `[GlobalBudgetGate] Read-byte budget exhausted (${ctx.budget.ledger.used_read_bytes}/${ctx.budget.ledger.max_read_bytes}, inFlight=${ctx.inFlightReadBytes}). CRITICAL: Do NOT call any more tools; immediately write your final grounded answer using only ReadReceipts already collected.`,
      };
    }
  }

  if (event.toolName === "read") {
    const requestedPath = String((event.input as { path?: unknown } | undefined)?.path ?? "");
    if (requestedPath.includes("srch_") || requestedPath.includes("search_results/")) {
      ctx.telemetry.searchBufferReads = (ctx.telemetry.searchBufferReads ?? 0) + 1;
      ctx.telemetry.searchBufferReadPaths ??= [];
      ctx.telemetry.searchBufferReadPaths.push(requestedPath);
    }
  }
  if (event.toolName !== "bm25_search") {
    return;
  }

  const rawNormalizedInput = normalizeSearchToolInput(
    event.input as Bm25SearchToolInput,
    ctx.slotGraph.getActiveSlotId() ?? "?q0_root",
  );
  const input = substituteSlotChainInSearchRequest(rawNormalizedInput, ctx.slotGraph.getSlots()).request;

  if (ctx.slotGraphEnabled) {
    const checkedSlots = new Set<string>();
    let blockedResult: { reason?: string; blocked_by_slot?: boolean } | undefined;
    for (const sq of input.sub_queries) {
      const targetSlot = sq.target_slot_id?.trim();
      if (targetSlot && !checkedSlots.has(targetSlot)) {
        checkedSlots.add(targetSlot);
        const gate = ctx.slotGraph.checkSearchAllowed(targetSlot);
        if (!gate.allowed) {
          blockedResult = gate;
          break;
        }
      }
    }
    if (!blockedResult && checkedSlots.size === 0) {
      const stallGate = ctx.slotGraph.checkSearchAllowed();
      if (!stallGate.allowed) {
        blockedResult = stallGate;
      }
    }
    if (blockedResult) {
      if (blockedResult.blocked_by_slot) {
        ctx.telemetry.blockedSlotAttempts = ctx.slotGraph.getStats().blocked_slot_attempts;
      }
      ctx.telemetry.controllerBlocks += 1;
      return {
        block: true,
        reason: blockedResult.reason,
      };
    }

    if (
      ctx.slotGraph.getTotalSlotCount() > 0 &&
      ctx.searchesWithoutSlotAdvance >= 4 &&
      ctx.store.getIssuedReceipts().length >= 2 &&
      ctx.slotGraph.getResolvedSlotCount() <= ctx.lastKnownResolvedSlots
    ) {
      ctx.telemetry.controllerBlocks += 1;
      return {
        block: true,
        reason:
          `[Controller Stop-Loss Gate] ${ctx.searchesWithoutSlotAdvance} consecutive searches yielded zero new SlotGraph resolutions after inspecting ${ctx.store.getIssuedReceipts().length} ReadReceipts. Stop searching and finalize immediately: answer strictly from verified ReadReceipts or abstain explicitly if a required fact/qualifier is absent.`,
      };
    }

    if (ctx.policy.enableProvenanceGuard) {
      const queryTextsForProv = input.sub_queries.flatMap((sq) => [
        sq.qi_text,
        ...sq.conditions.map((c) => c.lexical_chunk_query),
      ]);
      const provGate = ctx.slotGraph.checkSearchQueryProvenance(
        queryTextsForProv,
        ctx.groundedSearchPreviewSnippets.join("\n"),
      );
      if (!provGate.allowed) {
        ctx.telemetry.controllerBlocks += 1;
        return {
          block: true,
          reason: provGate.reason,
        };
      }
    }
  }

  const slotRevisionStamp = input.sub_queries
    .map((sq) => `${sq.target_slot_id}@v${ctx.ledger.getSlot(sq.target_slot_id)?.revision_version ?? 0}`)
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

  if (ctx.executedSearchFingerprints.has(fingerprint)) {
    ctx.telemetry.duplicateQueryBlocks += 1;
    return {
      block: true,
      reason:
        "[Harness Deduplication Gate] Exact same sub-queries and conditions were already executed under the current slot revision. Inspect returned candidates via `read_node` or pivot terms/entities.",
    };
  }
  ctx.executedSearchFingerprints.add(fingerprint);
}

export async function handleTurnEnd(
  ctx: HarnessSessionContext,
  event: { turnIndex: number; message?: unknown },
  toolCtx: { cwd: string; getContextUsage: () => { tokens?: number | null } | undefined },
  appendCheckpoint: (customType: string, data: unknown) => void,
) {
  ctx.ledger.turnCount += 1;
  ctx.budget.setTurnIndex(ctx.ledger.turnCount);
  ctx.syncBudgetExtensionsToTelemetry();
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
    const chargedInput = inputRaw + cacheWrite + cacheRead;
    ctx.budget.recordLlmTokens(chargedInput, output);
    ctx.telemetry.llmTokenTurns.push({
      turn_index: event.turnIndex,
      input: inputRaw,
      output,
      cache_read: cacheRead,
      cache_write: cacheWrite,
      total_tokens: msg.usage.totalTokens ?? chargedInput + output,
    });
  }

  const usage = toolCtx.getContextUsage();
  const tokenCount = usage?.tokens ?? 0;

  if (
    ctx.flags.enable_revocable_controller &&
    (ctx.ledger.turnCount % ctx.compactEveryNTurns === 0 || tokenCount > 80_000)
  ) {
    const savedPath = ctx.ledger.persistMarkdown(toolCtx.cwd);
    const planStateSummary = ctx.planMonitor.renderCompactStatusBlock();
    appendCheckpoint("retrieval-state-checkpoint", {
      turnCount: ctx.ledger.turnCount,
      evolvedQ0: ctx.ledger.evolvedQ0,
      ...(planStateSummary ? { planStateSummary } : {}),
      savedPath,
    });
  }
}

export async function handleSessionShutdown(ctx: HarnessSessionContext): Promise<void> {
  await ctx.backend.close();
  ctx.spillDir.cleanup();
}
