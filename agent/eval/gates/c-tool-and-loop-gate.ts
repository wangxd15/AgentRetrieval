/**
 * Gate (c): Tool Schema, 1:1 Tool-Call Pairing, Sandbox Jail, & Loop Telemetry Gate
 *
 * Zero Mock-Restatement invariant: imports only contracts & types; inspects session
 * artifacts independently without touching src/harness/ or src/search/.
 */

import type { QueryEvaluationVerdict } from "../../src/contracts/core-schemas.ts";
import type { RecordedQuerySession } from "./types.ts";

export function evaluateToolAndLoopGate(
  session: RecordedQuerySession,
): QueryEvaluationVerdict["tool_and_loop_telemetry"] {
  const violationReasons: string[] = [];

  // 1. Independently audit 1:1 toolCall <-> toolResult pairing across messages_summary
  const pendingCalls = new Map<string, string>();
  const seenCallIds = new Set<string>();
  let pairingErrors = 0;

  for (const msg of session.messages_summary) {
    if (msg.role === "assistant" && Array.isArray(msg.toolCalls)) {
      for (const tc of msg.toolCalls) {
        if (!tc.id || seenCallIds.has(tc.id)) {
          pairingErrors += 1;
          continue;
        }
        seenCallIds.add(tc.id);
        pendingCalls.set(tc.id, tc.name);
      }
    } else if (msg.role === "toolResult" && msg.toolResult) {
      const trId = msg.toolResult.toolCallId;
      if (!trId || !pendingCalls.has(trId)) {
        pairingErrors += 1;
      } else {
        pendingCalls.delete(trId);
      }
    }
  }
  pairingErrors += pendingCalls.size;

  const schemaOrPairingErrors = pairingErrors + (session.telemetry.schemaOrPairingErrors ?? 0);
  const bm25SearchCalls = session.telemetry.searchTraces.length;
  const readNodeCalls = session.telemetry.readTraces.length;
  const totalReadBytes = session.budget_ledger.used_read_bytes;
  const duplicateQueryBlocks = session.telemetry.duplicateQueryBlocks ?? 0;

  // 2. Compute max consecutive search rounds producing zero newly discovered docs & no nearby reads
  const readTurns = new Set<number>(session.telemetry.readTraces.map((r) => r.turn_index));
  const seenHitDocs = new Set<string>();
  let currentNoProgress = 0;
  let maxNoProgressStreak = 0;

  for (const st of session.telemetry.searchTraces) {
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
      if (currentNoProgress > maxNoProgressStreak) {
        maxNoProgressStreak = currentNoProgress;
      }
    } else {
      currentNoProgress = 0;
    }
  }

  // 3. Enforce Gate (c) violation rules
  if (schemaOrPairingErrors > 0) {
    violationReasons.push(`TOOL_PAIRING_OR_SCHEMA_ERROR(count=${schemaOrPairingErrors})`);
  }
  if ((session.telemetry.sandboxReadJailBlocks ?? 0) > 0) {
    violationReasons.push(`SANDBOX_READ_JAIL_VIOLATION(count=${session.telemetry.sandboxReadJailBlocks})`);
  }
  if ((session.telemetry.scopeBlocks ?? 0) > 0) {
    violationReasons.push(`DOCUMENT_SCOPE_VIOLATION(count=${session.telemetry.scopeBlocks})`);
  }
  if (duplicateQueryBlocks > 2 || maxNoProgressStreak > 5) {
    violationReasons.push(
      `DEGENERATE_SEARCH_LOOP(dup_blocks=${duplicateQueryBlocks},no_progress_streak=${maxNoProgressStreak})`,
    );
  }
  if (session.error_message || session.aborted_or_timed_out) {
    violationReasons.push(
      `ABORTED_OR_TRANSPORT_ERROR(${session.error_message ?? "timed_out"})`,
    );
  }
  if (!session.final_answer_text.trim()) {
    violationReasons.push("EMPTY_FINAL_ANSWER");
  }
  if (bm25SearchCalls === 0 && readNodeCalls === 0) {
    violationReasons.push("ZERO_RETRIEVAL_CALLS_UNGROUNDED_GUESS");
  }
  if (
    session.budget_ledger.used_search_calls > session.budget_ledger.max_search_calls ||
    session.budget_ledger.used_read_bytes > session.budget_ledger.max_read_bytes ||
    session.budget_ledger.used_jev_calls > session.budget_ledger.max_jev_calls
  ) {
    violationReasons.push("BUDGET_EXHAUSTED_OR_OVERFLOW");
  }

  return {
    passed: violationReasons.length === 0,
    turn_count: Math.max(0, Math.trunc(session.turn_count)),
    bm25_search_calls: bm25SearchCalls,
    read_node_calls: readNodeCalls,
    total_read_bytes: Math.max(0, Math.trunc(totalReadBytes)),
    duplicate_query_blocks: duplicateQueryBlocks,
    schema_or_pairing_errors: schemaOrPairingErrors,
    max_no_progress_streak: maxNoProgressStreak,
    violation_reasons: violationReasons,
  };
}
