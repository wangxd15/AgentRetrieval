/**
 * Gate (b): Trajectory Health, ReadReceipt Authenticity, & Compaction Retention Gate
 *
 * Independent verification of receipt IDs, byte citation intervals, Bridge Clue retention,
 * and stage-appropriate citation strictness (`V0..V2` vs `V3+` verifier stages).
 */

import type {
  HarnessStagePreset,
  NormalizedEvalQuery,
  QueryEvaluationVerdict,
  ReadReceipt,
} from "../../src/contracts/core-schemas.ts";
import type { RecordedQuerySession } from "./types.ts";

export interface PhysicalReceiptVerifier {
  verifyReceipt(receiptId: string, expectedDocId?: string): { valid: boolean; reason?: string };
  readByteWindow?(
    docId: string,
    offsetOneBased?: number,
    limitBytes?: number,
  ): { found: boolean; totalBytes?: number };
}

const STRICT_VERIFIER_STAGES = new Set<HarnessStagePreset>([
  "V3_PLUS_VERIFIER",
  "V4_SELECTIVE_ENHANCEMENTS",
  "V5_RSI_EVOLUTION",
]);

const CONTROLLER_STAGES = new Set<HarnessStagePreset>([
  "V2_PLUS_CONTROLLER",
  "V3_PLUS_VERIFIER",
  "V4_SELECTIVE_ENHANCEMENTS",
  "V5_RSI_EVOLUTION",
]);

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

function receiptCoversByteRange(
  receipt: ReadReceipt,
  docId: string,
  _sectionId: string,
  startByte: number,
  endByte: number,
): boolean {
  if (receipt.doc_id !== docId) return false;
  if (endByte <= startByte || startByte < 0) return false;
  return receipt.actual_read_ranges.some(([s, e]) => s <= startByte && endByte <= e);
}

export function collectSessionDiscoveredDocIds(session: RecordedQuerySession): Set<string> {
  const docs = new Set<string>();
  for (const st of session.telemetry.searchTraces) {
    for (const did of st.hit_doc_ids) docs.add(did);
  }
  for (const rt of session.telemetry.readTraces) {
    if (rt.found) docs.add(rt.doc_id);
  }
  for (const r of session.issued_receipts) {
    docs.add(r.doc_id);
  }
  for (const msg of session.messages_summary) {
    if (msg.toolResult?.retrievedDocids) {
      for (const did of msg.toolResult.retrievedDocids) docs.add(did);
    }
  }
  return docs;
}

export function collectSessionReadDocIds(session: RecordedQuerySession): Set<string> {
  const docs = new Set<string>();
  for (const rt of session.telemetry.readTraces) {
    if (rt.found) docs.add(rt.doc_id);
  }
  for (const r of session.issued_receipts) {
    docs.add(r.doc_id);
  }
  return docs;
}

export function evaluateTrajectoryAndReceiptGate(
  session: RecordedQuerySession,
  options?: {
    store?: PhysicalReceiptVerifier;
    query?: NormalizedEvalQuery;
  },
): QueryEvaluationVerdict["trajectory_health"] & {
  violation_reasons: string[];
  exact_byte_pointers_verified: boolean;
} {
  const violationReasons: string[] = [];
  const strictVerifier = STRICT_VERIFIER_STAGES.has(session.stage_preset);
  const discoveredDocIds = collectSessionDiscoveredDocIds(session);
  const receiptById = new Map<string, ReadReceipt>(
    session.issued_receipts.map((r) => [r.receipt_id, r]),
  );

  // Physically validate issued_receipts against snapshot byte bounds if store is provided
  if (options?.store?.readByteWindow) {
    for (const r of session.issued_receipts) {
      if (r.corpus_version !== session.corpus_version) {
        violationReasons.push(`RECEIPT_CORPUS_MISMATCH(${r.receipt_id})`);
        continue;
      }
      const probe = options.store.readByteWindow(r.doc_id, 1, 1);
      if (!probe.found) {
        violationReasons.push(`RECEIPT_UNKNOWN_DOC(${r.receipt_id}:${r.doc_id})`);
        continue;
      }
      const totalBytes = probe.totalBytes ?? 0;
      const outOfBounds = r.actual_read_ranges.some(([s, e]) => s < 0 || e > totalBytes || e < s);
      if (outOfBounds) {
        violationReasons.push(`RECEIPT_BYTE_OUT_OF_BOUNDS(${r.receipt_id})`);
      }
    }
  }

  let hasForgedReceipt = violationReasons.length > 0;
  let hasUnseenDocCitation = false;
  let exactPointersVerified = true;

  // 1. Check all explicit `rcpt_<12hex>` IDs cited in final answer (forged IDs fail ALL stages V0..V5)
  const citedReceiptIds = [
    ...session.final_answer_text.matchAll(/\brcpt_[a-f0-9]{12}\b/g),
  ].map((m) => m[0]);

  for (const rid of citedReceiptIds) {
    const rec = receiptById.get(rid);
    if (!rec || rec.corpus_version !== session.corpus_version) {
      hasForgedReceipt = true;
      violationReasons.push(`FORGED_OR_UNKNOWN_RECEIPT(${rid})`);
    }
  }

  // 2. Check `[doc_id:section_id:chunk_id@start-end]` byte pointers (including 2-part `chunk_id` with `::`)
  for (const m of session.final_answer_text.matchAll(/\[([^[\]\s@]+?)@(\d+)-(\d+)\]/g)) {
    const body = m[1] ?? "";
    const startByte = Number.parseInt(m[2] ?? "", 10);
    const endByte = Number.parseInt(m[3] ?? "", 10);
    const parsedPtr = parseBracketBytePointerBody(body);
    if (!parsedPtr) {
      exactPointersVerified = false;
      if (strictVerifier) {
        violationReasons.push(`MALFORMED_BYTE_POINTER(${m[0]})`);
      }
      continue;
    }
    const { docId, sectionId } = parsedPtr;
    if (!discoveredDocIds.has(docId)) {
      hasUnseenDocCitation = true;
      exactPointersVerified = false;
      violationReasons.push(`UNSEEN_DOC_CITATION(${docId})`);
      continue;
    }
    const covered = session.issued_receipts.some(
      (r) =>
        r.corpus_version === session.corpus_version &&
        receiptCoversByteRange(r, docId, sectionId, startByte, endByte),
    );
    if (!covered) {
      exactPointersVerified = false;
      if (strictVerifier) {
        violationReasons.push(`UNVERIFIED_BYTE_RANGE(${m[0]})`);
      }
    }
  }

  // Also flag @bytes[...] syntax in strict verifier stages
  for (const m of session.final_answer_text.matchAll(/\[([^[\]\s@]+?)@bytes\[(\d+),\s*(\d+)[\])]\s*\]/g)) {
    const body = m[1] ?? "";
    const docId = body.split(/(?<!:):(?!:)/)[0] ?? "";
    if (docId && !discoveredDocIds.has(docId)) {
      hasUnseenDocCitation = true;
      violationReasons.push(`UNSEEN_DOC_CITATION(${docId})`);
    }
    exactPointersVerified = false;
    if (strictVerifier) {
      violationReasons.push(`NON_CANONICAL_BYTE_POINTER(${m[0]})`);
    }
  }

  const allCitedReceiptsVerified =
    !hasForgedReceipt &&
    !hasUnseenDocCitation &&
    (!strictVerifier || exactPointersVerified);

  // 3. Compaction retention: bridge doc retrieved in search before/around compaction but never read
  const readDocIds = collectSessionReadDocIds(session);
  const searchedDocIds = new Set(
    session.telemetry.searchTraces.flatMap((s) => s.hit_doc_ids),
  );
  let bridgeEvidenceDroppedInCompaction = false;
  if ((session.telemetry.compactionEvents ?? 0) > 0 && options?.query) {
    const bridgeGoldDocs = options.query.gold_evidence
      .filter((e) => e.evidence_role === "BRIDGE_CLUE")
      .map((e) => e.doc_id);
    if (
      bridgeGoldDocs.some((did) => searchedDocIds.has(did) && !readDocIds.has(did))
    ) {
      bridgeEvidenceDroppedInCompaction = true;
      violationReasons.push("BRIDGE_EVIDENCE_DROPPED_IN_COMPACTION");
    }
  }

  // 4. Expected reopen check for TEMPORAL_UPDATE queries on controller stages
  let expectedReopenTriggered = true;
  const allTemporalGoldDocs = (options?.query?.gold_evidence ?? []).filter(
    (e) => e.evidence_role === "TEMPORAL_UPDATE",
  );
  if (
    CONTROLLER_STAGES.has(session.stage_preset) &&
    allTemporalGoldDocs.length > 0
  ) {
    const reopened = session.telemetry.reopenedSlotCount ?? 0;
    const requiredTemporalDocs = allTemporalGoldDocs.filter(
      (e) => e.required_for_full_recall !== false,
    );
    const targetTemporalDocs =
      requiredTemporalDocs.length > 0 ? requiredTemporalDocs : allTemporalGoldDocs;
    const allTemporalDocsRead = targetTemporalDocs.every((e) =>
      readDocIds.has(e.doc_id),
    );
    if (reopened === 0 && !allTemporalDocsRead) {
      expectedReopenTriggered = false;
      violationReasons.push("EXPECTED_TEMPORAL_REOPEN_NOT_TRIGGERED");
    }
  }

  const passed =
    allCitedReceiptsVerified &&
    !bridgeEvidenceDroppedInCompaction &&
    expectedReopenTriggered &&
    violationReasons.length === 0;

  let funnelBucket: QueryEvaluationVerdict["trajectory_health"]["funnel_failure_bucket"] =
    "NONE";
  if (!passed) {
    funnelBucket = bridgeEvidenceDroppedInCompaction
      ? "F3_PRUNED_EARLY"
      : "F5_PREMATURE_OR_LOOP";
  }

  return {
    passed,
    all_cited_receipts_verified: allCitedReceiptsVerified,
    bridge_evidence_dropped_in_compaction: bridgeEvidenceDroppedInCompaction,
    expected_reopen_triggered: expectedReopenTriggered,
    funnel_failure_bucket: funnelBucket,
    violation_reasons: violationReasons,
    exact_byte_pointers_verified: exactPointersVerified,
  };
}
