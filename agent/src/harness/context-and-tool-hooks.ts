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
import { classifyTurn0QueryComplexity } from "./dynamic-routing.ts";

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
    if (process.env.AR_DYNAMIC_MAIN_ROUTING !== "0" && !ctx.telemetry.dynamicTurn0MainLevel) {
      const route = classifyTurn0QueryComplexity(event.prompt);
      ctx.telemetry.dynamicTurn0MainLevel = route.thinkingLevel;
      if (route.reasons.length > 0) {
        ctx.telemetry.dynamicTurn0Reasons = route.reasons;
      }
      if (route.thinkingLevel === "medium") {
        ctx.setSessionThinkingLevel?.("medium");
      }
    }
  }
  ctx.resetRunState();

  const cleanedSystemPrompt = event.systemPrompt
    .replace(
      "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.",
      "You are an evidence-driven local corpus retrieval agent.",
    )
    .replace(/<docs>[\s\S]*?<\/docs>\s*/g, "");

  // V0_BARE_TOOLS keeps system prompt strictly minimal (I/O contract only, zero retrieval heuristics or skills)
  if (ctx.flags.stage_preset === "V0_BARE_TOOLS") {
    const bareHeader = [
      `\n\n# [Minimal Corpus I/O Contract]`,
      `- Stage: V0_BARE_TOOLS | Corpus Snapshot: ${ctx.store.corpusVersion} | Active Tools: read, bm25_search, read_node`,
      `- Grounding & Output: Search and read document nodes before answering. Preserve any requested concise format (e.g. \\boxed{...}). If the corpus lacks supporting evidence, state that the information is not found.`,
    ].join("\n");
    return {
      systemPrompt: `${cleanedSystemPrompt}${bareHeader}`,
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
          `- Pure File-Based Progressive Disclosure (grep -> read -> read_node): Read \`search_results/srch_<N>.md\` via \`read(..., offset=1, limit=180)\` for Wiki leads and candidate hits, then call \`read_node\` on relevant \`wiki_*\` timelines, Rank #1, and complementary docs (following \`next=\` replies) for verified \`ReadReceipt\`s.`,
        ]
      : [
          `- Inline Compact Batch Preview & ${ctx.readBatchSize === 1 ? "Sequential" : "Batch"} Read: Top-${ctx.inlineSearchPreviewHits} distinct-doc Previews and \`wiki_*\` leads appear inline in \`bm25_search\` output—do NOT \`read(srch_<N>.md)\` for #1..#${ctx.inlineSearchPreviewHits} (inspect \`srch_<N>.md\` only for >#${ctx.inlineSearchPreviewHits}). Verify relevant \`wiki_*\` leads and Rank #1 plus complementary/multi-event docs via ${
            ctx.readBatchSize === 1
              ? "sequential `read_node` calls (1 doc per turn)"
              : `parallel \`read_node\` calls in a single batch turn (up to ${ctx.readBatchSize ?? 8} distinct docs per batch)`
          }, checking Rank #1..#5 and \`[SAME_TITLE ...]\` previews before skipping.`,
        ]),
    ctx.slotGraphEnabled
      ? `- Citation, Abstention & Minor-Premise Rule: Cite ONLY \`read_node\`-verified intervals (\`[doc_id:section_id:chunk_id@start-end]\` or \`cite=[doc_id#chunk_id | bytes=start..end]\`). If a bridge document is missing, an event belongs only to another speaker/artifact, or a requested UI control does not exist, put explicit abstention inside \`\\boxed{Insufficient evidence}\` (NEVER fill broken hops from world memory!). Conversely, if the core event and entity ARE verified in primary text with only a minor date/phrasing discrepancy in Q0, put the verified factual answer in \`\\boxed{...}\` and note the exact corpus date/detail outside.`
      : `- Citation & Pre-Delivery Rubric Check: Cite ONLY \`read_node\` \`[doc_id#Lstart-Lend]\` receipts; verify speaker/entity identity, complete multi-hop closure, all distinct branches/items, and exact Q0 formatting before settling.`,
  ].join("\n");

  return {
    systemPrompt: `${cleanedSystemPrompt}${header}`,
  };
}

function estimateMessagesCharLength<TMsg>(messages: readonly TMsg[]): number {
  let total = 0;
  for (const m of messages) {
    if (!m || typeof m !== "object") continue;
    const content = (m as { content?: unknown }).content;
    if (typeof content === "string") {
      total += content.length;
    } else if (Array.isArray(content)) {
      for (const part of content) {
        if (!part || typeof part !== "object") continue;
        const p = part as { text?: unknown; thinking?: unknown; arguments?: unknown };
        if (typeof p.text === "string") total += p.text.length;
        if (typeof p.thinking === "string") total += p.thinking.length;
        if (p.arguments !== undefined && typeof p.arguments !== "string") {
          total += JSON.stringify(p.arguments).length;
        }
      }
    }
  }
  return total;
}

export async function handleContext<TMsg>(
  ctx: HarnessSessionContext,
  event: { messages: TMsg[] },
) {
  const enableEvidencePruning =
    ctx.flags.enable_jev_compaction && ctx.ledger.turnCount >= ctx.compactEveryNTurns;

  if (ctx.preservePrefixCache) {
    const SEARCH_EPOCH_TOKEN_THRESHOLD = 72_000;
    const SEARCH_EPOCH_CHAR_THRESHOLD = 200_000;
    const EMERGENCY_READ_FOLD_CHAR_THRESHOLD = 480_000;

    // Step A: Deterministic prefix replay of previously frozen folds (100% cache-stable across turns)
    let anyReplayed = false;
    const workingMessages: TMsg[] = event.messages.map((m, idx) => {
      const frozenText = ctx.foldedMessageOverrides?.get(idx);
      if (frozenText === undefined || !m || typeof m !== "object") {
        return m;
      }
      const msgObj = m as { role?: unknown };
      if (msgObj.role !== "toolResult") {
        return m;
      }
      anyReplayed = true;
      return {
        ...msgObj,
        content: [{ type: "text", text: frozenText }],
      } as TMsg;
    });

    // Step B: Check whether post-replay context warrants a new discrete search-only (or emergency OOM) epoch
    const postReplayChars = estimateMessagesCharLength(workingMessages);
    const lastMainTokens = ctx.lastMainTurnInputTokens ?? 0;
    const isNewEpochTurn = ctx.ledger.turnCount > (ctx.lastFoldEpochTurn ?? -1);
    const triggerSearchEpoch =
      (lastMainTokens >= SEARCH_EPOCH_TOKEN_THRESHOLD && isNewEpochTurn) ||
      postReplayChars > SEARCH_EPOCH_CHAR_THRESHOLD;
    const triggerEmergencyReadEpoch = postReplayChars > EMERGENCY_READ_FOLD_CHAR_THRESHOLD;
    const hasSkills = ctx.ledger.getMaterializedSkills().size > 0;

    if (!enableEvidencePruning && !triggerSearchEpoch && !triggerEmergencyReadEpoch && !hasSkills) {
      return anyReplayed ? { messages: workingMessages } : undefined;
    }

    const effectiveReadFoldingThreshold = triggerEmergencyReadEpoch
      ? Math.min(EMERGENCY_READ_FOLD_CHAR_THRESHOLD, Math.max(1, Math.floor(postReplayChars * 0.85)))
      : undefined;

    const compacted = compactContextMessages(workingMessages, ctx.ledger, {
      preserveRecentMessages: 6,
      enableJevPruning: enableEvidencePruning,
      enableSearchFolding: triggerSearchEpoch || triggerEmergencyReadEpoch,
      enableSkillFolding: true,
      ...(effectiveReadFoldingThreshold !== undefined
        ? { maxContextCharsForReadFolding: effectiveReadFoldingThreshold }
        : {}),
    });

    let anyNewlyFolded = false;
    let searchFolded = false;
    let readNodeFolded = false;
    let nonReadChanged = false;
    for (let idx = 0; idx < compacted.length; idx += 1) {
      if (compacted[idx] !== workingMessages[idx]) {
        anyNewlyFolded = true;
        const origToolName = (workingMessages[idx] as { toolName?: string } | undefined)?.toolName;
        if (origToolName === "bm25_search") searchFolded = true;
        else if (origToolName === "read_node") readNodeFolded = true;
        if (origToolName !== "read" && origToolName !== "bm25_search") {
          nonReadChanged = true;
        }
        const compactedObj = compacted[idx] as
          | { role?: unknown; content?: Array<{ type?: string; text?: unknown }> }
          | undefined;
        if (
          compactedObj?.role === "toolResult" &&
          typeof compactedObj.content?.[0]?.text === "string"
        ) {
          ctx.foldedMessageOverrides?.set(idx, compactedObj.content[0].text);
        }
      }
    }

    if (!anyNewlyFolded) {
      return anyReplayed ? { messages: workingMessages } : undefined;
    }
    ctx.lastFoldEpochTurn = ctx.ledger.turnCount;
    if (searchFolded) {
      ctx.previewedChunkToBatch?.clear();
    }
    if ((enableEvidencePruning && nonReadChanged) || searchFolded || readNodeFolded) {
      ctx.telemetry.compactionEvents += 1;
    }
    return { messages: compacted as TMsg[] };
  }

  // Non-preservePrefixCache (e.g. OpenAI / legacy paths): preserve original turn-based folding behavior
  const READ_FOLDING_CONTEXT_CHAR_THRESHOLD = 320_000;
  const totalMessageChars = estimateMessagesCharLength(event.messages);
  const enableSearchBufferFolding =
    (ctx.inlineSearchPreviewHits === 0 && ctx.ledger.turnCount >= ctx.compactEveryNTurns) ||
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
  let searchFolded = false;
  let readNodeFolded = false;
  for (let idx = 0; idx < compacted.length; idx += 1) {
    if (compacted[idx] !== event.messages[idx]) {
      anyChanged = true;
      const origToolName = (event.messages[idx] as { toolName?: string } | undefined)?.toolName;
      if (origToolName === "bm25_search") searchFolded = true;
      else if (origToolName === "read_node") readNodeFolded = true;
      if (origToolName !== "read" && origToolName !== "bm25_search") {
        nonReadChanged = true;
      }
    }
  }
  if (!anyChanged) {
    return;
  }
  if (searchFolded) {
    ctx.previewedChunkToBatch?.clear();
  }
  if ((enableEvidencePruning && nonReadChanged) || searchFolded || readNodeFolded) {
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
    ctx.lastMainTurnInputTokens = chargedInput;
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
