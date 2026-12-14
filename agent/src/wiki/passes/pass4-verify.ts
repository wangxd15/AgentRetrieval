/**
 * Pass 4: Deterministic boundary/pointer audit and Adversarial LLM Verifier (`wiki/passes/pass4-verify.ts`).
 */

import { createHash } from "node:crypto";
import {
  LineByteIndex,
  mapWithConcurrency,
  parseJsonObject,
  PASS234_DEFAULT_EFFORT,
  SRC_CITE_RE,
} from "../common.ts";
import { WikiCachedLlmClient, WikiFatalLlmError } from "../llm-client.ts";
import type { WikiCorpusDoc } from "../models.ts";
import type { PartitionPlan } from "../planner.ts";

export const PASS4_VERIFY_SYSTEM_PROMPT = `You are an independent Adversarial Knowledge Verifier
auditing synthesized Entity Wiki cards against raw source excerpts (CorpusMap Figure 9 & Linger
Consistency Verifier). Do NOT rubber-stamp cards! Actively search for concrete flaws:
1. \`false_entity_merges\`: Does a card merge two DIFFERENT people/products/topics/dates under one?
2. \`unsupported_or_hallucinated_claims\`: Does a claim state a name, number, metric, date, or
   step NOT supported by the supplied raw excerpts?
3. \`epistemic_or_temporal_errors\`: Is an assistant proposal or failed idea written as confirmed
   fact, or does \`Current Snapshot\` show an outdated value superseded by a newer date/episode?
4. \`omitted_critical_constraints\`: Is a critical exception/condition in the raw excerpt dropped?

IMPORTANT PRESERVATION RULE: Grounded per-instance chronicle bullets (e.g., individual matches,
hikes, visits, artworks) and \`Shared Media & Visual Artifacts Index\` entries matching raw
\`[Shared Image: ...]\` / \`[Photo: ...]\` excerpts are valid and MUST be preserved verbatim.

Output STRICT JSON only:
{
  "audits": [
    {
      "wiki_doc_id": "exact doc_id",
      "verdict": "PASS | FAIL",
      "false_entity_merges": ["counterexample if any"],
      "unsupported_or_hallucinated_claims": ["counterexample if any"],
      "epistemic_or_temporal_errors": ["counterexample if any"],
      "omitted_critical_constraints": ["counterexample if any"]
    }
  ]
}`;

export const PASS4_REVISE_SYSTEM_PROMPT = `You are revising a single failed Entity Wiki card strictly
against verified raw excerpts and an Adversarial Verifier report (CorpusMap Figure 10).
Fix ONLY the reported violations while preserving exact
\`[[source: doc_id#Lstart-Lend (bytes sb..eb)]]\` citations verbatim from the existing card/excerpts.
If the Verifier flagged \`false_entity_merges\` that cannot be safely resolved within this single
entity, set \`"quarantine": true\`.
Return STRICT JSON only:
{
  "wiki_doc_id": "exact doc_id",
  "quarantine": false,
  "revised_markdown": "Complete corrected Markdown starting with '# ...'"
}`;

export const PASS4_VERIFY_SHA = createHash("sha256")
  .update(PASS4_VERIFY_SYSTEM_PROMPT, "utf-8")
  .digest("hex");

export const PASS4_REVISE_SHA = createHash("sha256")
  .update(PASS4_REVISE_SYSTEM_PROMPT, "utf-8")
  .digest("hex");

export interface Pass4AuditFinding {
  wiki_doc_id: string;
  action: "revised_kept" | "quarantined";
  findings: unknown[];
}

export interface Pass4VerifierStats {
  deterministic_checked: number;
  deterministic_passed: number;
  deterministic_rejected: number;
  llm_audited: number;
  llm_initial_pass: number;
  llm_initial_fail: number;
  revised_kept: number;
  quarantined_dropped: number;
  audit_findings: Pass4AuditFinding[];
}

function parseLinkedDocIdsJson(raw: unknown): string[] {
  if (typeof raw !== "string" || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.map((x) => String(x)) : [];
  } catch {
    return [];
  }
}

function hasInvalidSourceCitations(
  text: string,
  allowedDocs: ReadonlySet<string>,
  lineIndexes: ReadonlyMap<string, LineByteIndex>,
): boolean {
  const citeRe = new RegExp(SRC_CITE_RE.source, "g");
  for (const m of text.matchAll(citeRe)) {
    const did = m[1]!.trim();
    const l1 = Number(m[2]);
    const l2 = Number(m[3]);
    const sb = Number(m[4]);
    const eb = Number(m[5]);
    if (!allowedDocs.has(did)) return true;
    const lidx = lineIndexes.get(did);
    if (!lidx) return true;
    if (!(l1 >= 1 && l1 <= l2 && l2 <= lidx.numLines && sb >= 0 && sb <= eb && eb <= lidx.totalBytes)) {
      return true;
    }
  }
  return false;
}

export async function runPass4DeterministicAndAdversarialVerifier(options: {
  cards: readonly WikiCorpusDoc[];
  plan: PartitionPlan;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
  client: WikiCachedLlmClient;
  model?: string;
  maxWorkers?: number;
}): Promise<{ verifiedCards: WikiCorpusDoc[]; verifierStats: Pass4VerifierStats }> {
  const { cards, plan, lineIndexes, client } = options;
  const model = options.model ?? client.defaultModel;
  const maxWorkers = options.maxWorkers ?? 2;

  // Step 4A: 100% deterministic checks
  const detPassed: WikiCorpusDoc[] = [];
  let detRejected = 0;

  for (const c of cards) {
    const nm = c.native_metadata ?? {};
    const pk = String(nm.partition_key ?? "");
    const wtype = String(nm.wiki_card_type ?? "");
    if (wtype === "episodic_section") {
      detRejected += 1;
      continue;
    }
    const allowedDocs = new Set(plan.partitions[pk] ?? []);
    const linked = parseLinkedDocIdsJson(nm.linked_doc_ids_json);
    if (linked.length === 0 || linked.some((d) => !allowedDocs.has(d))) {
      detRejected += 1;
      continue;
    }
    if (hasInvalidSourceCitations(c.raw_utf8_text, allowedDocs, lineIndexes)) {
      detRejected += 1;
      continue;
    }
    detPassed.push(c);
  }

  const entityCards = detPassed.filter(
    (c) => c.native_metadata?.wiki_card_type === "entity_evolution",
  );
  const otherCards = detPassed.filter(
    (c) => c.native_metadata?.wiki_card_type !== "entity_evolution",
  );

  const auditStats: Pass4VerifierStats = {
    deterministic_checked: cards.length,
    deterministic_passed: detPassed.length,
    deterministic_rejected: detRejected,
    llm_audited: entityCards.length,
    llm_initial_pass: 0,
    llm_initial_fail: 0,
    revised_kept: 0,
    quarantined_dropped: 0,
    audit_findings: [],
  };

  const rawSlicesForCard = (card: WikiCorpusDoc): string => {
    const seenSpans = new Set<string>();
    const excerpts: string[] = [];
    const citeRe = new RegExp(SRC_CITE_RE.source, "g");
    for (const m of card.raw_utf8_text.matchAll(citeRe)) {
      const did = m[1]!.trim();
      const l1 = Number(m[2]);
      const l2 = Number(m[3]);
      const spanKey = `${did}\0${l1}\0${l2}`;
      const lidx = lineIndexes.get(did);
      if (seenSpans.has(spanKey) || !lidx) continue;
      seenSpans.add(spanKey);
      const ctxL1 = Math.max(1, l1 - 1);
      const ctxL2 = Math.min(lidx.numLines, l2 + 1);
      const lines: string[] = [];
      for (let ln = ctxL1; ln <= ctxL2; ln += 1) {
        lines.push(`L${ln}: ${lidx.lines[ln - 1]!}`);
      }
      excerpts.push(`[${did}#L${ctxL1}-L${ctxL2}]\n${lines.join("\n").slice(0, 650)}`);
      if (excerpts.length >= 96) break;
    }
    return excerpts.join("\n\n");
  };

  const batches: WikiCorpusDoc[][] = [];
  let curBatch: WikiCorpusDoc[] = [];
  let curChars = 0;
  for (const card of entityCards) {
    const txtLen = card.raw_utf8_text.length;
    const citeCount = Array.from(card.raw_utf8_text.matchAll(new RegExp(SRC_CITE_RE.source, "g"))).length;
    const est = txtLen + Math.min(2600, 650 * Math.max(1, citeCount));
    const hasLarge = txtLen >= 1000 || curBatch.some((x) => x.raw_utf8_text.length >= 1000);
    const maxCards = txtLen >= 2200 ? 1 : hasLarge ? 2 : 8;
    if (curBatch.length > 0 && (curBatch.length >= maxCards || curChars + est > 13_500)) {
      batches.push(curBatch);
      curBatch = [];
      curChars = 0;
    }
    curBatch.push(card);
    curChars += est;
  }
  if (curBatch.length > 0) batches.push(curBatch);

  const batchOutcomes = await mapWithConcurrency(batches, maxWorkers, async (batch) => {
    const keptBatch: WikiCorpusDoc[] = [];
    let nPass = 0;
    let nFail = 0;
    let nRev = 0;
    let nQuar = 0;
    const findingsBatch: Pass4AuditFinding[] = [];

    const promptParts = batch.map(
      (card, idx) =>
        `=== CARD ${idx + 1}: wiki_doc_id=${card.doc_id} ===\n${card.raw_utf8_text}\n` +
        `--- REFERENCED RAW EXCERPTS ---\n${rawSlicesForCard(card)}`,
    );

    const auditsById = new Map<string, Record<string, unknown>>();
    try {
      const raw = await client.complete({
        stage: "pass4_verifier",
        model,
        promptSha: PASS4_VERIFY_SHA,
        systemPrompt: PASS4_VERIFY_SYSTEM_PROMPT,
        prompt: promptParts.join("\n\n"),
        effort: PASS234_DEFAULT_EFFORT,
      });
      const parsed = parseJsonObject(raw);
      const auditsList = parsed && Array.isArray(parsed.audits) ? parsed.audits : [];
      for (const a of auditsList) {
        if (a && typeof a === "object" && !Array.isArray(a)) {
          const obj = a as Record<string, unknown>;
          auditsById.set(String(obj.wiki_doc_id ?? ""), obj);
        }
      }
    } catch (err) {
      if (err instanceof WikiFatalLlmError) throw err;
    }

    for (const card of batch) {
      const aud = auditsById.get(card.doc_id);
      if (!aud) {
        keptBatch.push(card);
        continue;
      }
      const verdict = String(aud.verdict ?? "PASS").trim().toUpperCase();
      const toArr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
      const vErrs = [
        ...toArr(aud.false_entity_merges),
        ...toArr(aud.unsupported_or_hallucinated_claims),
        ...toArr(aud.epistemic_or_temporal_errors),
        ...toArr(aud.omitted_critical_constraints),
      ];
      if (verdict === "PASS" && vErrs.length === 0) {
        nPass += 1;
        keptBatch.push(card);
        continue;
      }

      nFail += 1;
      const revPrompt =
        `wiki_doc_id: ${card.doc_id}\n\n` +
        `=== ORIGINAL CARD ===\n${card.raw_utf8_text}\n\n` +
        `=== VERIFIER FINDINGS ===\n${JSON.stringify(aud, null, 2)}\n\n` +
        `=== RAW EXCERPTS ===\n${rawSlicesForCard(card)}`;

      let revObj: Record<string, unknown> = {};
      try {
        const revRaw = await client.complete({
          stage: "pass4_revise",
          model,
          promptSha: PASS4_REVISE_SHA,
          systemPrompt: PASS4_REVISE_SYSTEM_PROMPT,
          prompt: revPrompt,
          effort: PASS234_DEFAULT_EFFORT,
        });
        revObj = parseJsonObject(revRaw) ?? {};
      } catch (err) {
        if (err instanceof WikiFatalLlmError) throw err;
      }

      const quarantine = Boolean(revObj.quarantine);
      const revMd = String(revObj.revised_markdown ?? "").trim();
      const allowed = new Set(plan.partitions[String(card.native_metadata?.partition_key ?? "")] ?? []);
      const revBad =
        !revMd.startsWith("# ") || hasInvalidSourceCitations(revMd, allowed, lineIndexes);

      if (quarantine || revBad) {
        nQuar += 1;
        findingsBatch.push({
          wiki_doc_id: card.doc_id,
          action: "quarantined",
          findings: vErrs.slice(0, 4),
        });
      } else {
        keptBatch.push({
          ...card,
          native_metadata: card.native_metadata ? { ...card.native_metadata } : undefined,
          raw_utf8_text: `${revMd}\n`,
        });
        nRev += 1;
        findingsBatch.push({
          wiki_doc_id: card.doc_id,
          action: "revised_kept",
          findings: vErrs.slice(0, 4),
        });
      }
    }

    return { keptBatch, nPass, nFail, nRev, nQuar, findingsBatch };
  });

  const verifiedEntityCards: WikiCorpusDoc[] = [];
  for (const out of batchOutcomes) {
    verifiedEntityCards.push(...out.keptBatch);
    auditStats.llm_initial_pass += out.nPass;
    auditStats.llm_initial_fail += out.nFail;
    auditStats.revised_kept += out.nRev;
    auditStats.quarantined_dropped += out.nQuar;
    auditStats.audit_findings.push(...out.findingsBatch);
  }

  return {
    verifiedCards: [...verifiedEntityCards, ...otherCards],
    verifierStats: auditStats,
  };
}
