/**
 * Module 5 & Module 6: Revocable Belief Ledger, Global Budget Gate,
 * Tool-Pair-Safe Context Compaction, and Breakthrough Subagent Thin Adapter.
 *
 * Enforces:
 * 1. Revocable `BeliefSlot` transitions (`VERIFIED -> REOPENED / CONTESTED`) with transitive
 *    dependency cascade across `depends_on_slots` and non-monotonic `ProgressSnapshot`.
 * 2. Unified `GlobalBudgetController` covering ALL tools (`bm25_search`, `read_node`, `jev`, `subagent`)
 *    plus `AbortSignal` cancellation (`read_node` skips reflection gate only, NEVER budget gate!).
 * 3. `toolCall/toolResult`-preserving `context` compaction (inspired by `tamaratran/fast-jev-compaction`):
 *    replaces `IRRELEVANT` tool bodies with tombstones without orphaning toolCall IDs, strictly exempts
 *    `BRIDGE_CLUE` / `COUNTER_EVIDENCE` / `DIRECT_ANSWER`, and folds materialized `SKILL.md` reads.
 * 4. Thin `BreakthroughSubagentManager` (`tintinweb/pi-subagents` contract) sharing parent budget & receipts.
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { boundedSlice } from "./bounded-slice.ts";
import {
  createDefaultBudgetLedger,
  type BeliefSlot,
  type BeliefSlotStatus,
  type CompactEntityResolution,
  type EntityWikiCard,
  type EvidenceUtilityRole,
  type GlobalBudgetLedger,
  type ProgressSnapshot,
  type ReadReceipt,
  type SlotGraphNode,
  type UpdateSlotGraph,
  type ValidateSlotGraphRequest,
  type ValidateSlotGraphResponse,
} from "../contracts/core-schemas.ts";
import type { SpatialStore } from "../storage/byte-tree-store.ts";

// ============================================================================
// 1. Evidence Note & Revocable Belief Ledger
// ============================================================================

export interface DocumentEvidenceRecord {
  doc_id: string;
  doc_title: string;
  visited_nodes: string[];
  utility_role: EvidenceUtilityRole;
  agent_summary_note: string;
  receipt_ids: string[];
  jev_relevance_score?: number;
  updated_at_turn: number;
}

export class RevocableBeliefLedger {
  originalQ0 = "";
  evolvedQ0 = "";
  lastRouteDecision = "INITIAL";
  turnCount = 0;

  private readonly slots = new Map<string, BeliefSlot>();
  private readonly evidenceByDoc = new Map<string, DocumentEvidenceRecord>();
  private readonly wikiCards = new Map<string, EntityWikiCard>();
  private readonly materializedSkills = new Set<string>();
  private lastCoverageRatio = 0;

  initializeQuestion(q0: string): void {
    if (!this.originalQ0 && q0.trim()) {
      this.originalQ0 = q0.trim();
      this.evolvedQ0 = this.originalQ0;
    }
  }

  markSkillMaterialized(skillName: string): void {
    this.materializedSkills.add(skillName);
  }

  isSkillMaterialized(skillName: string): boolean {
    return this.materializedSkills.has(skillName);
  }

  getMaterializedSkills(): ReadonlySet<string> {
    return this.materializedSkills;
  }

  upsertWikiCard(card: EntityWikiCard): void {
    this.wikiCards.set(card.canonical_entity_id, card);
    this.materializedSkills.add("entity-wiki-card");
  }

  getWikiCards(): EntityWikiCard[] {
    return [...this.wikiCards.values()];
  }

  upsertSlot(params: {
    slot_id: string;
    description: string;
    depends_on_slots?: string[];
    status?: BeliefSlotStatus;
    k_candidate_values?: string[];
  }): BeliefSlot {
    const existing = this.slots.get(params.slot_id);
    const boundedCandidates = (params.k_candidate_values ?? existing?.k_candidate_values ?? []).slice(0, 6);
    if (!existing) {
      const created: BeliefSlot = {
        slot_id: params.slot_id,
        description: params.description,
        depends_on_slots: params.depends_on_slots ?? [],
        status: params.status ?? "NULL",
        k_candidate_values: boundedCandidates,
        supporting_receipt_ids: [],
        counter_receipt_ids: [],
        verifier_verdict: "UNCHECKED",
        search_attempts: 0,
        no_progress_rounds: 0,
        revision_version: 1,
      };
      this.slots.set(params.slot_id, created);
      this.materializedSkills.add("query-decomposition");
      return created;
    }

    existing.description = params.description || existing.description;
    if (params.depends_on_slots) {
      existing.depends_on_slots = params.depends_on_slots;
    }
    if (params.k_candidate_values) {
      existing.k_candidate_values = boundedCandidates;
    }
    if (params.status) {
      existing.status = params.status;
    }
    return existing;
  }

  getSlot(slotId: string): BeliefSlot | undefined {
    return this.slots.get(slotId);
  }

  getAllSlots(): BeliefSlot[] {
    return [...this.slots.values()];
  }

  recordSearchAttempt(slotId: string): void {
    const slot = this.slots.get(slotId);
    if (slot) {
      slot.search_attempts += 1;
    }
  }

  /**
   * Promotes a slot to `VERIFIED` (or keeps `PARTIAL` if receipt verification is enabled and fails).
   */
  verifySlotWithReceipts(params: {
    slot_id: string;
    description?: string;
    depends_on_slots?: string[];
    values: string[];
    receipt_ids: string[];
    store: ByteExactSpatialStore;
    requireValidReceipts: boolean;
  }): { accepted: boolean; slot: BeliefSlot; error?: string } {
    const slot = this.upsertSlot({
      slot_id: params.slot_id,
      description: params.description ?? params.slot_id,
      depends_on_slots: params.depends_on_slots,
      k_candidate_values: params.values,
    });

    if (params.requireValidReceipts) {
      if (params.receipt_ids.length === 0) {
        slot.status = "PARTIAL";
        slot.verifier_verdict = "INSUFFICIENT";
        return {
          accepted: false,
          slot,
          error: `Slot '${params.slot_id}' lacks ReadReceipt IDs; kept as PARTIAL until read_node verifies source bytes.`,
        };
      }
      for (const rid of params.receipt_ids) {
        const check = params.store.verifyReceipt(rid);
        if (!check.valid) {
          slot.status = "PARTIAL";
          slot.verifier_verdict = "INSUFFICIENT";
          return {
            accepted: false,
            slot,
            error: `Slot '${params.slot_id}' cited invalid ReadReceipt '${rid}': ${check.reason}`,
          };
        }
      }
    }

    slot.status = "VERIFIED";
    slot.verifier_verdict = "SUPPORTED";
    slot.supporting_receipt_ids = [...new Set([...slot.supporting_receipt_ids, ...params.receipt_ids])];
    slot.no_progress_rounds = 0;
    return { accepted: true, slot };
  }

  /**
   * Revocable Belief Update:
   * Downgrades a `VERIFIED` / `PARTIAL` slot to `REOPENED` or `CONTESTED` upon counter-evidence
   * or temporal supersession, and cascades `REOPENED` to all transitive dependent slots!
   */
  applyCounterEvidence(params: {
    slot_id: string;
    counter_receipt_ids: string[];
    reason: string;
    target_status?: "REOPENED" | "CONTESTED";
  }): { reopened_slot_ids: string[]; progress: ProgressSnapshot } {
    const rootSlot = this.slots.get(params.slot_id);
    if (!rootSlot) {
      return { reopened_slot_ids: [], progress: this.computeProgressSnapshot() };
    }

    const nextStatus = params.target_status ?? "REOPENED";
    rootSlot.status = nextStatus;
    rootSlot.verifier_verdict = "CONTRADICTED";
    rootSlot.counter_receipt_ids = [
      ...new Set([...rootSlot.counter_receipt_ids, ...params.counter_receipt_ids]),
    ];
    rootSlot.revision_version += 1;
    rootSlot.last_reopened_reason = params.reason;

    const reopenedIds: string[] = [rootSlot.slot_id];
    const queue: string[] = [rootSlot.slot_id];
    const visited = new Set<string>([rootSlot.slot_id]);

    // BFS transitive dependency invalidation across `depends_on_slots`
    while (queue.length > 0) {
      const upstreamId = queue.shift()!;
      for (const candidate of this.slots.values()) {
        if (visited.has(candidate.slot_id)) continue;
        if (candidate.depends_on_slots.includes(upstreamId)) {
          visited.add(candidate.slot_id);
          if (candidate.status === "VERIFIED" || candidate.status === "PARTIAL") {
            candidate.status = "REOPENED";
            candidate.verifier_verdict = "UNCHECKED";
            candidate.revision_version += 1;
            candidate.last_reopened_reason = `Cascade reopen from upstream slot '${upstreamId}': ${params.reason}`;
            reopenedIds.push(candidate.slot_id);
          }
          queue.push(candidate.slot_id);
        }
      }
    }

    const progress = this.computeProgressSnapshot();
    return { reopened_slot_ids: reopenedIds, progress };
  }

  /**
   * Computes non-monotonic progress over the active slot plan.
   * Coverage ratio CAN DECREASE when new counter-evidence reopens a previously verified slot!
   */
  computeProgressSnapshot(): ProgressSnapshot {
    const all = [...this.slots.values()];
    const total = all.length;
    const verified = all.filter((s) => s.status === "VERIFIED").length;
    const reopenedOrContested = all.filter(
      (s) => s.status === "REOPENED" || s.status === "CONTESTED",
    ).length;
    const ratio = total === 0 ? 0 : Number((verified / total).toFixed(4));
    const delta = Number((ratio - this.lastCoverageRatio).toFixed(4));
    this.lastCoverageRatio = ratio;

    return {
      total_slots: total,
      verified_slots: verified,
      reopened_or_contested_slots: reopenedOrContested,
      non_monotonic_coverage_ratio: ratio,
      delta_from_prev_turn: delta,
    };
  }

  recordDocumentEvidence(record: DocumentEvidenceRecord): void {
    const prev = this.evidenceByDoc.get(record.doc_id);
    // Never downgrade a previously protected role (`BRIDGE_CLUE` / `COUNTER_EVIDENCE` / `DIRECT_ANSWER`) to `IRRELEVANT`!
    const protectedRoles = new Set<EvidenceUtilityRole>([
      "DIRECT_ANSWER",
      "BRIDGE_CLUE",
      "COUNTER_EVIDENCE",
    ]);
    const effectiveRole =
      prev && protectedRoles.has(prev.utility_role) && record.utility_role === "IRRELEVANT"
        ? prev.utility_role
        : record.utility_role;

    this.evidenceByDoc.set(record.doc_id, {
      ...record,
      utility_role: effectiveRole,
      visited_nodes: prev
        ? [...new Set([...prev.visited_nodes, ...record.visited_nodes])]
        : record.visited_nodes,
      receipt_ids: prev
        ? [...new Set([...prev.receipt_ids, ...record.receipt_ids])]
        : record.receipt_ids,
    });
  }

  getDocumentEvidence(docId: string): DocumentEvidenceRecord | undefined {
    return this.evidenceByDoc.get(docId);
  }

  getAllDocumentEvidence(): DocumentEvidenceRecord[] {
    return [...this.evidenceByDoc.values()];
  }

  persistMarkdown(cwd: string, slotGraph?: SlotGraphFsmController): string {
    const workspaceDir = join(cwd, "workspace");
    mkdirSync(workspaceDir, { recursive: true });
    const statePath = join(workspaceDir, "investigation_state.md");
    const snap = this.computeProgressSnapshot();

    const slotLines = this.getAllSlots().map(
      (s) =>
        `- **${s.slot_id}** [\`${s.status}\` | v${s.revision_version} | verdict=\`${s.verifier_verdict}\`]: ${s.description}\n` +
        `  - candidates: ${JSON.stringify(s.k_candidate_values)} | receipts: ${JSON.stringify(s.supporting_receipt_ids)}` +
        (s.last_reopened_reason ? `\n  - reopened_reason: ${s.last_reopened_reason}` : ""),
    );

    const docLines = this.getAllDocumentEvidence().map(
      (d) =>
        `- **[${d.doc_id}] ${d.doc_title}** (role=\`${d.utility_role}\` | nodes=\`${d.visited_nodes.join(", ")}\` | receipts=\`${d.receipt_ids.join(", ")}\`)\n` +
        `  - summary: ${d.agent_summary_note}`,
    );

    const sections = [
      `# Investigation State & Revocable Belief Ledger (Turn ${this.turnCount})`,
      ``,
      `- **Original Q0**: ${this.originalQ0 || "(uninitialized)"}`,
      `- **Evolved Q0'**: ${this.evolvedQ0 || "(same as Q0)"}`,
      `- **Progress Snapshot (Non-Monotonic)**: ${snap.verified_slots}/${snap.total_slots} verified (${(snap.non_monotonic_coverage_ratio * 100).toFixed(1)}%, reopened/contested=${snap.reopened_or_contested_slots})`,
      `- **Last Route**: \`${this.lastRouteDecision}\``,
      ``,
      `## 1. Revocable Belief Slots`,
      slotLines.length > 0 ? slotLines.join("\n") : "- (none yet)",
      ``,
      `## 2. Document Evidence & Receipt Ledger`,
      docLines.length > 0 ? docLines.join("\n") : "- (no documents recorded yet)",
      ``,
    ];

    if (slotGraph && (slotGraph.getTotalSlotCount() > 0 || slotGraph.getResolutions().length > 0)) {
      const fsmLines = slotGraph.getSlots().map(
        (s) =>
          `- **${s.slot_id}** [\`${s.status}\` | deps=${JSON.stringify(s.depends_on)}]: ${s.question_template}` +
          (s.resolved_entity ? ` | resolved=\`${s.resolved_entity}\`` : "") +
          (s.evidence_pointers?.length ? ` | evidence=${JSON.stringify(s.evidence_pointers)}` : ""),
      );
      const resolutionLines = slotGraph.getResolutions().map(
        (r) =>
          `- **${r.entity_name}** [\`${r.ambiguity_status}\` | conf=${r.confidence.toFixed(2)}]` +
          (r.canonical_id ? ` | id=\`${r.canonical_id}\`` : "") +
          ` | aliases=${JSON.stringify(r.aliases)} | docs=${JSON.stringify(r.evidence_doc_ids)}`,
      );
      sections.push(
        `## 3. SlotGraph FSM & Compact Entity Resolutions`,
        `- **Active Slot**: \`${slotGraph.getActiveSlotId() ?? "(none)"}\` | Ready: ${JSON.stringify(slotGraph.getReadySlotIds())}`,
        fsmLines.length > 0 ? fsmLines.join("\n") : "- (no SlotGraph nodes yet)",
        ...(resolutionLines.length > 0 ? ["### Entity Resolutions", ...resolutionLines] : []),
        ``,
      );
    }

    const md = sections.join("\n");
    writeFileSync(statePath, md, "utf-8");
    return statePath;
  }
}

// ============================================================================
// 1b. Zero-Token SlotGraph FSM Controller & Progress Monitor (M2/M6)
// ============================================================================

export interface SlotGraphValidationClient {
  readonly isRunning?: boolean;
  validateSlotGraph(
    params: ValidateSlotGraphRequest & { timeoutMs?: number },
    signal?: AbortSignal,
  ): Promise<ValidateSlotGraphResponse>;
}

export interface SlotGraphFsmApplyResult {
  accepted: boolean;
  errors: string[];
  active_slot_id?: string;
  ready_slot_ids: string[];
  blocked_slot_ids: string[];
  resolved_slot_count: number;
  validated_remotely: boolean;
}

export interface SlotGraphFsmProgressResult {
  is_no_progress: boolean;
  consecutive_no_progress_searches: number;
  max_no_progress_streak: number;
  stall_notice?: string;
}

export interface SlotGraphFsmStats {
  updates: number;
  blocked_slot_attempts: number;
  resolved_slot_count: number;
  total_slot_count: number;
  reopened_slot_count: number;
  stall_notice_count: number;
  max_no_progress_streak: number;
  consecutive_no_progress_searches: number;
}

const FSM_STOPWORDS = new Set([
  "the",
  "and",
  "for",
  "with",
  "that",
  "this",
  "from",
  "what",
  "which",
  "where",
  "when",
  "whom",
  "whose",
  "who",
  "how",
  "into",
  "was",
  "were",
  "are",
  "has",
  "have",
  "had",
  "did",
  "does",
  "its",
  "their",
  "about",
]);

function normalizeFsmText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenizeContentWords(text: string): string[] {
  return normalizeFsmText(text)
    .split(" ")
    .filter((tok) => tok.length >= 2 && !FSM_STOPWORDS.has(tok));
}

function isPhraseGroundedInPool(phrase: string, poolText: string, minOverlapRatio = 0.6): boolean {
  const normPhrase = normalizeFsmText(phrase);
  if (!normPhrase || normPhrase.length < 2) {
    return true;
  }
  const normPool = normalizeFsmText(poolText);
  if (!normPool) {
    return false;
  }
  if (normPool.includes(normPhrase)) {
    return true;
  }
  const phraseTokens = tokenizeContentWords(normPhrase);
  if (phraseTokens.length === 0) {
    return true;
  }
  const poolTokens = new Set(normPool.split(" "));
  let matched = 0;
  for (const tok of phraseTokens) {
    if (poolTokens.has(tok)) {
      matched += 1;
      continue;
    }
    if (
      tok.length >= 4 &&
      Array.from(poolTokens).some(
        (p) => p.length >= 4 && (p.startsWith(tok.slice(0, 4)) || tok.startsWith(p.slice(0, 4))),
      )
    ) {
      matched += 1;
    }
  }
  return matched / phraseTokens.length >= minOverlapRatio;
}

function extractBytePointerMatches(
  pointer: string,
): Array<{ doc_id: string; start: number; end: number }> {
  const out: Array<{ doc_id: string; start: number; end: number }> = [];
  const patterns = [
    /\[?([^[\]#|\s]+?)#[^|\]]+?\|\s*bytes=(\d+)\.\.(\d+)\]?/g,
    /\[?([^[\]\s@:]+?):(?:[^[\]\s@]*?:)?[^[\]\s@]*?@(\d+)-(\d+)\]?/g,
    /@bytes\[([^[\]:\s]+?):(\d+)-(\d+)\]/g,
    /\[([^[\]\s@]+?)@bytes\[(\d+),\s*(\d+)[\])]\s*\]/g,
  ];
  for (const re of patterns) {
    let match: RegExpExecArray | null;
    while ((match = re.exec(pointer)) !== null) {
      out.push({
        doc_id: match[1]!,
        start: Number(match[2]),
        end: Number(match[3]),
      });
    }
  }
  return out;
}

const PROVENANCE_CLAUSE_STARTERS = new Set([
  "what", "who", "whom", "whose", "which", "where", "when", "why", "how",
  "the", "a", "an", "in", "on", "at", "for", "from", "by", "with", "if",
  "after", "before", "during", "and", "or", "not",
]);

const PROVENANCE_GENERIC_ALLOWLIST = new Set([
  "jira", "slack", "confluence", "github", "gitlab", "servicenow", "owncloud",
  "google", "microsoft", "wix",
  "markdown", "json", "sql", "api", "http", "https", "utf", "strict",
  "moderate", "loose", "section", "document", "current", "date",
  "settings", "editor", "dashboard", "profile", "account", "workspace",
  "project", "channel", "playbook", "template", "sandbox", "workflow",
  "policy", "portal", "admin", "console", "menu", "table", "form",
  "preferences", "billing", "store", "stores", "events", "bookings",
  "payments", "pricing", "analytics", "domain", "domains", "support",
  "help", "center", "guide", "overview", "summary", "configuration",
  "security", "permissions", "access", "audit", "incident", "ticket", "issue",
  "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
  "january", "february", "march", "april", "may", "june", "july", "august",
  "september", "october", "november", "december",
]);

function extractProperNounBridgeCandidates(text: string): string[] {
  const candidates: string[] = [];
  const pushUnique = (raw: string) => {
    const cleaned = raw.trim();
    if (!cleaned) return;
    if (!candidates.some((c) => c.toLowerCase() === cleaned.toLowerCase())) {
      candidates.push(cleaned);
    }
  };

  for (const m of text.matchAll(/\b[A-Z][a-zA-Z]*-[A-Z][a-zA-Z]*\b/g)) {
    if (/[a-z]/.test(m[0]) && !PROVENANCE_GENERIC_ALLOWLIST.has(m[0].toLowerCase())) {
      pushUnique(m[0]);
    }
  }

  for (const m of text.matchAll(
    /\b[A-Z][a-z]{1,}(?:\s+(?:of|the|in|on|and|&|de|van|von)\s+|\s+)[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,}){0,2}\b/g,
  )) {
    const words = m[0].trim().split(/\s+/);
    while (words.length > 0 && PROVENANCE_CLAUSE_STARTERS.has(words[0]!.toLowerCase())) {
      words.shift();
    }
    const capWords = words.filter((w) => /^[A-Z][a-zA-Z0-9'-]*$/.test(w) && /[a-z]/.test(w));
    const nonGeneric = capWords.filter((w) => !PROVENANCE_GENERIC_ALLOWLIST.has(w.toLowerCase()));
    if (capWords.length >= 2 && nonGeneric.length >= 2) {
      pushUnique(words.join(" "));
    }
  }

  for (const m of text.matchAll(/"([A-Z][^"\n]{2,48})"/g)) {
    const inner = (m[1] ?? "").trim();
    if (/[a-z]/.test(inner) && !PROVENANCE_GENERIC_ALLOWLIST.has(inner.toLowerCase())) {
      pushUnique(inner);
    }
  }

  return candidates;
}

export class SlotGraphFsmController {
  static readonly STALL_NOTICE_THRESHOLD = 2;
  static readonly STALL_HARD_BLOCK_THRESHOLD = 5;

  private questionText = "";
  private readonly slots = new Map<string, SlotGraphNode>();
  private activeSlotId: string | undefined;
  private readonly resolutions = new Map<string, CompactEntityResolution>();
  private readonly readReceipts = new Map<string, ReadReceipt>();
  private readonly readDocIds = new Set<string>();
  private readonly readEvidenceTextByDoc = new Map<string, string[]>();
  private readonly searchSeenDocIds = new Set<string>();
  private totalReadBytes = 0;
  private advanceVersion = 0;
  private lastSearchAdvanceVersion = 0;
  private consecutiveNoProgressSearches = 0;
  private maxNoProgressStreak = 0;
  private stallNoticeCount = 0;
  private blockedSlotAttemptCount = 0;
  private reopenedSlotCount = 0;
  private updateCount = 0;

  recordQuestion(question: string): void {
    const trimmed = question.trim();
    if (trimmed) {
      this.questionText = trimmed;
    }
  }

  recordReadEvidence(
    receipt: ReadReceipt,
    utf8Text?: string,
  ): { added_new_bytes: boolean; added_new_doc: boolean } {
    const existedReceipt = this.readReceipts.has(receipt.receipt_id);
    const addedNewDoc = !this.readDocIds.has(receipt.doc_id);
    this.readReceipts.set(receipt.receipt_id, receipt);
    this.readDocIds.add(receipt.doc_id);

    let spanBytes = 0;
    for (const [start, end] of receipt.actual_read_ranges) {
      spanBytes += Math.max(0, end - start);
    }
    const addedNewBytes = !existedReceipt && spanBytes > 0;
    if (addedNewBytes) {
      this.totalReadBytes += spanBytes;
    }

    if (utf8Text && utf8Text.trim()) {
      const existingSnippets = this.readEvidenceTextByDoc.get(receipt.doc_id) ?? [];
      if (!existingSnippets.includes(utf8Text)) {
        existingSnippets.push(utf8Text);
        this.readEvidenceTextByDoc.set(receipt.doc_id, existingSnippets);
      }
    }

    if (addedNewDoc || addedNewBytes) {
      this.advanceVersion += 1;
      this.consecutiveNoProgressSearches = 0;
    }

    return { added_new_bytes: addedNewBytes, added_new_doc: addedNewDoc };
  }

  verifyByteSpan(docId: string, start: number, end: number): boolean {
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start || start < 0) {
      return false;
    }
    for (const receipt of this.readReceipts.values()) {
      if (receipt.doc_id !== docId) {
        continue;
      }
      for (const [rStart, rEnd] of receipt.actual_read_ranges) {
        if (start >= rStart && end <= rEnd) {
          return true;
        }
      }
    }
    return false;
  }

  private verifyEvidencePointer(pointer: string): boolean {
    const trimmed = pointer.trim();
    if (!trimmed) {
      return false;
    }
    const receiptMatch = trimmed.match(/\b(rcpt_[a-f0-9]+)\b/);
    if (receiptMatch) {
      return this.readReceipts.has(receiptMatch[1]!);
    }
    const spans = extractBytePointerMatches(trimmed);
    if (spans.length > 0) {
      return spans.every((s) => this.verifyByteSpan(s.doc_id, s.start, s.end));
    }
    return this.readDocIds.has(trimmed);
  }

  private validateDagAndReferences(slots: SlotGraphNode[]): {
    errors: string[];
    staged: Map<string, SlotGraphNode>;
  } {
    const errors: string[] = [];
    const staged = new Map<string, SlotGraphNode>();

    for (const raw of slots) {
      if (!raw.slot_id.trim()) {
        errors.push("SlotGraph node must have a non-empty slot_id.");
        continue;
      }
      if (staged.has(raw.slot_id)) {
        errors.push(`Duplicate slot_id '${raw.slot_id}' in SlotGraph update.`);
        continue;
      }
      staged.set(raw.slot_id, {
        ...raw,
        depends_on: [...raw.depends_on],
        evidence_pointers: raw.evidence_pointers ? [...raw.evidence_pointers] : undefined,
      });
    }

    if (errors.length > 0) {
      return { errors, staged };
    }

    for (const slot of staged.values()) {
      const seenDeps = new Set<string>();
      for (const dep of slot.depends_on) {
        if (dep === slot.slot_id) {
          errors.push(`Cycle detected: slot '${slot.slot_id}' cannot depend on itself.`);
        } else if (!staged.has(dep)) {
          errors.push(`Slot '${slot.slot_id}' references unknown dependency '${dep}'.`);
        }
        if (seenDeps.has(dep)) {
          errors.push(`Duplicate dependency '${dep}' on slot '${slot.slot_id}'.`);
        }
        seenDeps.add(dep);
      }

      // Check `{slot_id}` placeholders and standalone `#slot_id` references against depends_on.
      const braceRe = /\{([a-zA-Z_][a-zA-Z0-9_-]*)\}/g;
      let braceMatch: RegExpExecArray | null;
      while ((braceMatch = braceRe.exec(slot.question_template)) !== null) {
        const refId = braceMatch[1]!;
        if (!staged.has(refId)) {
          errors.push(`Slot '${slot.slot_id}' references unknown placeholder '{${refId}}'.`);
        } else if (!seenDeps.has(refId)) {
          errors.push(
            `Unbound reference: slot '${slot.slot_id}' uses '{${refId}}' without listing '${refId}' in depends_on.`,
          );
        }
      }

      const hashRe = /(?:^|[\s(])#([a-zA-Z_][a-zA-Z0-9_-]*)\b/g;
      let hashMatch: RegExpExecArray | null;
      while ((hashMatch = hashRe.exec(slot.question_template)) !== null) {
        const refId = hashMatch[1]!;
        if (staged.has(refId) && refId !== slot.slot_id && !seenDeps.has(refId)) {
          errors.push(
            `Unbound reference: slot '${slot.slot_id}' mentions '#${refId}' without listing '${refId}' in depends_on.`,
          );
        }
      }
    }

    if (errors.length > 0) {
      return { errors, staged };
    }

    // DFS 3-color cycle check over depends_on DAG.
    const color = new Map<string, 0 | 1 | 2>();
    const dfs = (id: string, trail: string[]): boolean => {
      color.set(id, 1);
      const node = staged.get(id);
      if (node) {
        for (const dep of node.depends_on) {
          const depColor = color.get(dep) ?? 0;
          if (depColor === 1) {
            errors.push(`Cycle detected in SlotGraph depends_on: ${[...trail, dep].join(" -> ")}.`);
            return true;
          }
          if (depColor === 0 && dfs(dep, [...trail, dep])) {
            return true;
          }
        }
      }
      color.set(id, 2);
      return false;
    };

    for (const id of staged.keys()) {
      if ((color.get(id) ?? 0) === 0 && dfs(id, [id])) {
        break;
      }
    }

    return { errors, staged };
  }

  private validateDependenciesAndProvenance(
    staged: Map<string, SlotGraphNode>,
    effectiveQuestion: string,
    requestedActiveId: string | undefined,
    resolutions: CompactEntityResolution[] | undefined,
  ): { errors: string[]; blockedHit: boolean } {
    const errors: string[] = [];
    let blockedHit = false;

    const allEvidenceText = this.getAllReadEvidenceCombined();
    const hasReadText = this.readEvidenceTextByDoc.size > 0;
    const committedEntities = Array.from(this.slots.values())
      .filter((s) => s.status === "resolved" && s.resolved_entity)
      .map((s) => s.resolved_entity!)
      .join(" ");
    const committedResolutionText = Array.from(this.resolutions.values())
      .filter((r) => r.ambiguity_status === "resolved")
      .map((r) => [r.entity_name, r.canonical_id ?? "", ...r.aliases].join(" "))
      .join(" ");
    const corpusOnlyPool = [
      allEvidenceText,
      committedEntities,
      committedResolutionText,
      ...Array.from(this.readDocIds),
    ]
      .filter(Boolean)
      .join("\n");

    for (const slot of staged.values()) {
      if (slot.status === "active" || slot.status === "resolved") {
        for (const depId of slot.depends_on) {
          const depNode = staged.get(depId);
          if (!depNode || depNode.status !== "resolved") {
            blockedHit = true;
            errors.push(
              `Downstream dependency gate blocked '${slot.slot_id}' (${slot.status}): upstream dependency '${depId}' is '${depNode?.status ?? "missing"}' (must be 'resolved').`,
            );
          }
        }
      }

      if (slot.evidence_pointers && slot.evidence_pointers.length > 0) {
        for (const ptr of slot.evidence_pointers) {
          if (!this.verifyEvidencePointer(ptr)) {
            errors.push(
              `Unverified evidence_pointer '${ptr}' on slot '${slot.slot_id}': must reference an issued ReadReceipt or read byte span.`,
            );
          }
        }
      }

      if (slot.status === "resolved" && slot.surface_form?.trim() && (effectiveQuestion || allEvidenceText)) {
        if (
          !isPhraseGroundedInPool(
            slot.surface_form,
            `${effectiveQuestion}\n${allEvidenceText}\n${committedEntities}`,
            0.3,
          )
        ) {
          errors.push(
            `Ungrounded surface_form '${slot.surface_form}' on slot '${slot.slot_id}': span is not anchored to Q0 or read evidence.`,
          );
        }
      }

      const hasResolvedEntity = Boolean(slot.resolved_entity && slot.resolved_entity.trim());
      const hasEvidencePointers = Boolean(slot.evidence_pointers && slot.evidence_pointers.length > 0);
      if (slot.status === "resolved" || hasResolvedEntity) {
        if (this.readReceipts.size === 0) {
          errors.push(
            `Ungrounded slot resolution on '${slot.slot_id}': cannot mark resolved or bind '${slot.resolved_entity ?? ""}' without any ReadReceipt.`,
          );
        } else if (slot.status === "resolved" && !hasResolvedEntity && !hasEvidencePointers) {
          errors.push(
            `Ungrounded slot resolution on '${slot.slot_id}': marking status 'resolved' requires a corpus-grounded resolved_entity or verified evidence_pointers.`,
          );
        } else if (hasResolvedEntity && hasReadText) {
          const entityVal = slot.resolved_entity!.trim();
          if (!isPhraseGroundedInPool(entityVal, corpusOnlyPool, 0.6)) {
            errors.push(
              `Ungrounded resolved_entity '${entityVal}' on slot '${slot.slot_id}': not found in ReadReceipt-backed corpus evidence.`,
            );
          }
        }
      }
    }

    if (requestedActiveId !== undefined) {
      const target = staged.get(requestedActiveId);
      if (!target) {
        errors.push(`active_slot_id '${requestedActiveId}' does not match any slot.`);
      } else {
        for (const depId of target.depends_on) {
          const depNode = staged.get(depId);
          if (!depNode || depNode.status !== "resolved") {
            blockedHit = true;
            errors.push(
              `Downstream dependency gate blocked active_slot_id '${requestedActiveId}': upstream dependency '${depId}' is '${depNode?.status ?? "missing"}'.`,
            );
          }
        }
        if (target.status === "blocked") {
          blockedHit = true;
          errors.push(`Cannot set blocked slot '${requestedActiveId}' as active_slot_id.`);
        }
      }
    }

    for (const res of resolutions ?? []) {
      if (res.confidence < 0 || res.confidence > 1) {
        errors.push(`CompactEntityResolution confidence for '${res.entity_name}' must be within [0, 1].`);
      }
      if (res.ambiguity_status === "resolved") {
        if (res.evidence_doc_ids.length === 0) {
          errors.push(
            `Resolved entity '${res.entity_name}' must specify at least one ReadReceipt-backed doc_id in evidence_doc_ids.`,
          );
          continue;
        }
        const unreadDoc = res.evidence_doc_ids.find((d) => !this.readDocIds.has(d));
        if (unreadDoc) {
          errors.push(
            `Resolved entity '${res.entity_name}' cites unread evidence_doc_id '${unreadDoc}'.`,
          );
          continue;
        }
        if (hasReadText) {
          const candidateNames = [res.entity_name, res.canonical_id ?? "", ...res.aliases].filter(Boolean);
          const citedEvidence = res.evidence_doc_ids
            .flatMap((d) => this.readEvidenceTextByDoc.get(d) ?? [])
            .join("\n");
          const pool = `${citedEvidence}\n${effectiveQuestion}`;
          if (citedEvidence && !candidateNames.some((c) => isPhraseGroundedInPool(c, pool, 0.6))) {
            errors.push(
              `Resolved entity '${res.entity_name}' (aliases=${JSON.stringify(res.aliases)}) is not grounded in evidence for ${JSON.stringify(res.evidence_doc_ids)}.`,
            );
          }
        }
      }
    }

    return { errors, blockedHit };
  }

  private async validateWithM3IfAvailable(
    effectiveQuestion: string,
    slots: SlotGraphNode[],
    options?: { m3Client?: SlotGraphValidationClient; signal?: AbortSignal },
  ): Promise<{ errors: string[]; validatedRemotely: boolean }> {
    const client = options?.m3Client;
    if (!client) {
      return { errors: [], validatedRemotely: false };
    }
    if (client.isRunning === false) {
      return { errors: [], validatedRemotely: false };
    }
    try {
      const evidenceContext = boundedSlice(this.getAllReadEvidenceCombined(), {
        maxChars: 16_000,
        label: "slot_graph_validate_evidence",
        mode: "tail_marker",
      }).text.trim();
      const resp = await client.validateSlotGraph(
        {
          question: effectiveQuestion || "query",
          slots,
          ...(evidenceContext ? { evidence_context: evidenceContext } : {}),
          timeoutMs: 5_000,
        },
        options?.signal,
      );
      return {
        errors: resp.valid ? [] : resp.errors,
        validatedRemotely: true,
      };
    } catch {
      // M3 daemon offline or validate_slot_graph RPC unavailable: deterministic TS FSM remains authoritative.
      return { errors: [], validatedRemotely: false };
    }
  }

  private computeReadySlotIdsFromMap(map: Map<string, SlotGraphNode>): string[] {
    const ready: string[] = [];
    for (const slot of map.values()) {
      if (slot.status === "resolved") {
        continue;
      }
      const allDepsResolved = slot.depends_on.every((dep) => map.get(dep)?.status === "resolved");
      if (allDepsResolved && slot.status !== "blocked") {
        ready.push(slot.slot_id);
      }
    }
    return ready;
  }

  async applyUpdate(
    input: UpdateSlotGraph,
    options?: { m3Client?: SlotGraphValidationClient; signal?: AbortSignal },
  ): Promise<SlotGraphFsmApplyResult> {
    if (input.question?.trim()) {
      this.questionText = input.question.trim();
    }
    const effectiveQuestion = input.question?.trim() || this.questionText;

    if (input.slots.length === 0) {
      return {
        accepted: false,
        errors: ["SlotGraph update requires at least one slot node."],
        active_slot_id: this.activeSlotId,
        ready_slot_ids: this.getReadySlotIds(),
        blocked_slot_ids: this.getBlockedSlotIds(),
        resolved_slot_count: this.getResolvedSlotCount(),
        validated_remotely: false,
      };
    }

    const { errors: dagErrors, staged } = this.validateDagAndReferences(input.slots);
    if (dagErrors.length > 0) {
      return {
        accepted: false,
        errors: dagErrors,
        active_slot_id: this.activeSlotId,
        ready_slot_ids: this.getReadySlotIds(),
        blocked_slot_ids: this.getBlockedSlotIds(),
        resolved_slot_count: this.getResolvedSlotCount(),
        validated_remotely: false,
      };
    }

    const { errors: localErrors, blockedHit } = this.validateDependenciesAndProvenance(
      staged,
      effectiveQuestion,
      input.active_slot_id,
      input.resolutions,
    );
    if (blockedHit) {
      this.blockedSlotAttemptCount += 1;
    }

    const m3Validation = await this.validateWithM3IfAvailable(
      effectiveQuestion,
      Array.from(staged.values()),
      options,
    );
    const allErrors = [...localErrors, ...m3Validation.errors];
    if (allErrors.length > 0) {
      return {
        accepted: false,
        errors: allErrors,
        active_slot_id: this.activeSlotId,
        ready_slot_ids: this.getReadySlotIds(),
        blocked_slot_ids: this.getBlockedSlotIds(),
        resolved_slot_count: this.getResolvedSlotCount(),
        validated_remotely: m3Validation.validatedRemotely,
      };
    }

    const prevResolvedCount = this.getResolvedSlotCount();
    const prevActiveSlotId = this.activeSlotId;

    // Normalize waiting downstream pending/blocked slots whose dependencies remain unresolved.
    for (const slot of staged.values()) {
      if (slot.status === "resolved") {
        continue;
      }
      const depsReady = slot.depends_on.every((d) => staged.get(d)?.status === "resolved");
      if (!depsReady && slot.status === "pending") {
        // Pending downstream slot remains waiting cleanly.
      } else if (depsReady && slot.status === "blocked") {
        slot.status = "pending";
      }
    }

    const readyIds = this.computeReadySlotIdsFromMap(staged);
    let nextActiveId = input.active_slot_id;
    if (!nextActiveId) {
      const explicitActive = Array.from(staged.values()).find((s) => s.status === "active");
      nextActiveId = explicitActive?.slot_id ?? readyIds[0];
    }
    if (nextActiveId) {
      const target = staged.get(nextActiveId);
      if (target && target.status === "pending") {
        target.status = "active";
      }
    }

    this.slots.clear();
    for (const [k, v] of staged.entries()) {
      this.slots.set(k, v);
    }
    this.activeSlotId = nextActiveId;

    let addedResolvedResolution = false;
    for (const res of input.resolutions ?? []) {
      const key = res.entity_name.trim().toLowerCase();
      const prev = this.resolutions.get(key);
      if (res.ambiguity_status === "resolved" && prev?.ambiguity_status !== "resolved") {
        addedResolvedResolution = true;
      }
      this.resolutions.set(key, {
        ...res,
        aliases: [...res.aliases],
        evidence_doc_ids: [...res.evidence_doc_ids],
      });
    }

    this.updateCount += 1;
    const newResolvedCount = this.getResolvedSlotCount();
    if (
      newResolvedCount > prevResolvedCount ||
      this.activeSlotId !== prevActiveSlotId ||
      addedResolvedResolution
    ) {
      this.advanceVersion += 1;
      this.consecutiveNoProgressSearches = 0;
    }

    return {
      accepted: true,
      errors: [],
      active_slot_id: this.activeSlotId,
      ready_slot_ids: this.getReadySlotIds(),
      blocked_slot_ids: this.getBlockedSlotIds(),
      resolved_slot_count: newResolvedCount,
      validated_remotely: m3Validation.validatedRemotely,
    };
  }

  recordSearchProgress(resultDocIds: string[]): SlotGraphFsmProgressResult {
    let addedNewSearchDoc = false;
    for (const docId of resultDocIds) {
      if (docId && !this.searchSeenDocIds.has(docId)) {
        this.searchSeenDocIds.add(docId);
        addedNewSearchDoc = true;
      }
    }

    const hadReadOrSlotAdvance = this.advanceVersion > this.lastSearchAdvanceVersion;
    this.lastSearchAdvanceVersion = this.advanceVersion;

    if (addedNewSearchDoc || hadReadOrSlotAdvance) {
      this.consecutiveNoProgressSearches = 0;
      return {
        is_no_progress: false,
        consecutive_no_progress_searches: 0,
        max_no_progress_streak: this.maxNoProgressStreak,
      };
    }

    this.consecutiveNoProgressSearches += 1;
    this.maxNoProgressStreak = Math.max(this.maxNoProgressStreak, this.consecutiveNoProgressSearches);

    let stallNotice: string | undefined;
    if (this.consecutiveNoProgressSearches >= SlotGraphFsmController.STALL_NOTICE_THRESHOLD) {
      this.stallNoticeCount += 1;
      const activeOrReady = this.activeSlotId ?? this.getReadySlotIds()[0] ?? "active sub-goal";
      stallNotice =
        `[FSM_STALL_NOTICE] ${this.consecutiveNoProgressSearches} consecutive searches yielded no new documents, ReadReceipts, or slot advancement ` +
        `(focus=${activeOrReady}). Inspect unread candidates with read_node, broaden sub_queries/metadata filters, or settle/abstain if evidence is absent.`;
    }

    return {
      is_no_progress: true,
      consecutive_no_progress_searches: this.consecutiveNoProgressSearches,
      max_no_progress_streak: this.maxNoProgressStreak,
      stall_notice: stallNotice,
    };
  }

  checkSearchAllowed(targetSlotId?: string): { allowed: boolean; reason?: string; blocked_by_slot?: boolean } {
    if (targetSlotId) {
      const target = this.slots.get(targetSlotId);
      if (target) {
        for (const depId of target.depends_on) {
          const dep = this.slots.get(depId);
          if (!dep || dep.status !== "resolved") {
            this.blockedSlotAttemptCount += 1;
            return {
              allowed: false,
              blocked_by_slot: true,
              reason:
                `[SlotGraph FSM Gate] Cannot search downstream slot '${targetSlotId}' while upstream dependency '${depId}' ` +
                `is '${dep?.status ?? "missing"}'. Resolve '${depId}' first via read_node and update_slot_graph.`,
            };
          }
        }
      }
    }

    if (this.consecutiveNoProgressSearches >= SlotGraphFsmController.STALL_HARD_BLOCK_THRESHOLD) {
      return {
        allowed: false,
        blocked_by_slot: false,
        reason:
          `[SlotGraph FSM Stall Gate] ${this.consecutiveNoProgressSearches} consecutive searches yielded zero new documents, ` +
          `ReadReceipts, or SlotGraph advancement. Read retrieved candidates via read_node, update_slot_graph, or settle now.`,
      };
    }

    return { allowed: true };
  }

  /**
   * Neuro-symbolic provenance check (`decompose.py` alignment): forbids speculative proper-noun
   * entity bridges (e.g. guessing "Jay-Z" on Turn 0 from parametric memory) absent from Q0,
   * ReadReceipt-backed evidence, or prior search previews, while permitting lowercase synonyms.
   */
  checkSearchQueryProvenance(
    queryTexts: readonly string[],
    extraGroundedCorpusText?: string,
  ): { allowed: boolean; ungroundedEntities: string[]; reason?: string } {
    if (!this.questionText.trim()) {
      return { allowed: true, ungroundedEntities: [] };
    }

    const committedEntities = Array.from(this.slots.values())
      .filter((s) => s.resolved_entity || s.surface_form)
      .map((s) => `${s.surface_form ?? ""} ${s.resolved_entity ?? ""}`)
      .join(" ");
    const resolvedAliasText = Array.from(this.resolutions.values())
      .filter((r) => r.ambiguity_status === "resolved")
      .map((r) => [r.entity_name, r.canonical_id ?? "", ...r.aliases].join(" "))
      .join(" ");

    const groundingPoolLower = [
      this.questionText,
      this.getAllReadEvidenceCombined(),
      committedEntities,
      resolvedAliasText,
      ...Array.from(this.readDocIds),
      extraGroundedCorpusText ?? "",
    ]
      .filter(Boolean)
      .join("\n")
      .toLowerCase();

    const poolWordSet = new Set(groundingPoolLower.match(/[a-z0-9]+(?:['-][a-z0-9]+)*/g) ?? []);
    const ungrounded: string[] = [];

    for (const qText of queryTexts) {
      if (!qText || !qText.trim()) continue;
      for (const cand of extractProperNounBridgeCandidates(qText)) {
        const candLower = cand.toLowerCase();
        if (groundingPoolLower.includes(candLower)) {
          continue;
        }
        const longCapTokens = cand
          .split(/[\s]+/)
          .filter((w) => /^[A-Z]/.test(w) && /[a-z]/.test(w))
          .map((w) => w.replace(/[^a-zA-Z0-9'-]/g, "").toLowerCase())
          .filter((w) => w.length >= 4 && !PROVENANCE_GENERIC_ALLOWLIST.has(w));
        const hasPoolMatch = longCapTokens.some((tok) => {
          if (poolWordSet.has(tok)) return true;
          if (tok.length >= 5) {
            const stem = tok.slice(0, 5);
            for (const pw of poolWordSet) {
              if (pw.length >= 5 && pw.startsWith(stem)) {
                return true;
              }
            }
          }
          return false;
        });
        if (hasPoolMatch) {
          continue;
        }
        if (!ungrounded.some((u) => u.toLowerCase() === candLower)) {
          ungrounded.push(cand);
        }
      }
    }

    if (ungrounded.length === 0) {
      return { allowed: true, ungroundedEntities: [] };
    }

    const listed = ungrounded
      .slice(0, 3)
      .map((e) => JSON.stringify(e))
      .join(", ");
    return {
      allowed: false,
      ungroundedEntities: ungrounded,
      reason:
        `[Provenance Guard] Unverified proper-noun entity bridge (${listed}) in bm25_search is not present ` +
        `in Q0 or retrieved corpus evidence. Do NOT guess intermediate bridge entities from parametric memory — ` +
        `decompose Q0 logically using Q0 spans first (or use lowercase descriptive synonyms), read Hop-1 evidence ` +
        `via read_node, and then search Hop-2 with corpus-verified entities.`,
    };
  }

  applyReopen(targetSlotId: string | undefined, _reason: string): string[] {
    if (this.slots.size === 0) {
      this.consecutiveNoProgressSearches = 0;
      return [];
    }

    const reopenedIds: string[] = [];
    const seeds: string[] = [];
    if (targetSlotId && this.slots.has(targetSlotId)) {
      seeds.push(targetSlotId);
    } else {
      for (const s of this.slots.values()) {
        if (s.status === "resolved") {
          seeds.push(s.slot_id);
        }
      }
    }

    const queue = [...seeds];
    const visited = new Set<string>();
    while (queue.length > 0) {
      const id = queue.shift()!;
      if (visited.has(id)) {
        continue;
      }
      visited.add(id);
      const slot = this.slots.get(id);
      if (!slot) {
        continue;
      }
      const isRoot = seeds.includes(id);
      slot.status = isRoot ? "active" : "blocked";
      slot.resolved_entity = undefined;
      reopenedIds.push(id);
      this.reopenedSlotCount += 1;

      for (const candidate of this.slots.values()) {
        if (candidate.depends_on.includes(id) && !visited.has(candidate.slot_id)) {
          queue.push(candidate.slot_id);
        }
      }
    }

    if (seeds[0]) {
      this.activeSlotId = seeds[0];
    }
    this.consecutiveNoProgressSearches = 0;
    this.advanceVersion += 1;
    return reopenedIds;
  }

  getSlots(): SlotGraphNode[] {
    return Array.from(this.slots.values()).map((s) => ({
      ...s,
      depends_on: [...s.depends_on],
      evidence_pointers: s.evidence_pointers ? [...s.evidence_pointers] : undefined,
    }));
  }

  getSlot(slotId: string): SlotGraphNode | undefined {
    return this.slots.get(slotId);
  }

  getActiveSlotId(): string | undefined {
    return this.activeSlotId;
  }

  getReadySlotIds(): string[] {
    return this.computeReadySlotIdsFromMap(this.slots);
  }

  getBlockedSlotIds(): string[] {
    const blocked: string[] = [];
    for (const s of this.slots.values()) {
      if (s.status === "blocked" || s.depends_on.some((dep) => this.slots.get(dep)?.status !== "resolved")) {
        blocked.push(s.slot_id);
      }
    }
    return blocked;
  }

  getResolvedSlotCount(): number {
    let count = 0;
    for (const s of this.slots.values()) {
      if (s.status === "resolved") {
        count += 1;
      }
    }
    return count;
  }

  getTotalSlotCount(): number {
    return this.slots.size;
  }

  getUnresolvedSlots(): SlotGraphNode[] {
    return this.getSlots().filter((s) => s.status !== "resolved");
  }

  getResolutions(): CompactEntityResolution[] {
    return Array.from(this.resolutions.values());
  }

  getReadDocIds(): string[] {
    return Array.from(this.readDocIds);
  }

  getAllReadEvidenceCombined(): string {
    const parts: string[] = [];
    for (const snippets of this.readEvidenceTextByDoc.values()) {
      parts.push(...snippets);
    }
    return parts.join("\n");
  }

  getPrioritizedReadEvidence(
    preferredDocIds?: Iterable<string>,
    maxChars = 32_000,
  ): string {
    const orderedDocIds: string[] = [];
    const seen = new Set<string>();
    if (preferredDocIds) {
      for (const docId of preferredDocIds) {
        if (docId && this.readEvidenceTextByDoc.has(docId) && !seen.has(docId)) {
          seen.add(docId);
          orderedDocIds.push(docId);
        }
      }
    }
    const remainingDocIds = Array.from(this.readEvidenceTextByDoc.keys()).reverse();
    for (const docId of remainingDocIds) {
      if (!seen.has(docId)) {
        seen.add(docId);
        orderedDocIds.push(docId);
      }
    }
    const parts: string[] = [];
    for (const docId of orderedDocIds) {
      const snippets = this.readEvidenceTextByDoc.get(docId);
      if (snippets && snippets.length > 0) {
        parts.push(...snippets);
      }
    }
    return boundedSlice(parts.join("\n---\n"), {
      maxChars,
      label: "slot_graph_read_evidence_combined",
      mode: "tail_marker",
    }).text;
  }

  getStats(): SlotGraphFsmStats {
    return {
      updates: this.updateCount,
      blocked_slot_attempts: this.blockedSlotAttemptCount,
      resolved_slot_count: this.getResolvedSlotCount(),
      total_slot_count: this.slots.size,
      reopened_slot_count: this.reopenedSlotCount,
      stall_notice_count: this.stallNoticeCount,
      max_no_progress_streak: this.maxNoProgressStreak,
      consecutive_no_progress_searches: this.consecutiveNoProgressSearches,
    };
  }
}

// ============================================================================
// 2. Unified Global Budget Gate (Covers ALL Tools & Subagents)
// ============================================================================

export type BudgetDimension =
  | "llm_input_tokens"
  | "llm_output_tokens"
  | "read_bytes"
  | "search_calls"
  | "wall_clock_ms";

export interface MarginalGainBudgetPolicy {
  enabled: boolean;
  hardMaxLlmInputTokens?: number;
  hardMaxLlmOutputTokens?: number;
  hardMaxReadBytes?: number;
  hardMaxSearchCalls?: number;
  hardMaxWallClockMs?: number;
  llmInputStepTokens?: number;
  llmOutputStepTokens?: number;
  readBytesStep?: number;
  searchCallsStep?: number;
  wallClockStepMs?: number;
  maxConsecutiveZeroGainSteps?: number;
}

export interface BudgetExtensionEvent {
  dimension: BudgetDimension;
  prev_max: number;
  next_max: number;
  reason: string;
  turn_index: number;
}

export class GlobalBudgetController {
  readonly ledger: GlobalBudgetLedger;
  private readonly startedPerfMs: number;
  private readonly extensionPolicy?: MarginalGainBudgetPolicy;
  private marginalGainCount = 0;
  private lastGainTurn = -1;
  private consecutiveZeroGainSteps = 0;
  private currentTurnIndex = 0;
  private readonly extensionEvents: BudgetExtensionEvent[] = [];

  constructor(
    initial?: Partial<GlobalBudgetLedger>,
    extensionPolicy?: MarginalGainBudgetPolicy,
  ) {
    this.ledger = createDefaultBudgetLedger(initial);
    this.startedPerfMs = performance.now();
    this.extensionPolicy = extensionPolicy?.enabled ? { ...extensionPolicy } : undefined;
  }

  refreshWallClock(): void {
    this.ledger.elapsed_wall_clock_ms = Math.max(
      this.ledger.elapsed_wall_clock_ms,
      Math.floor(performance.now() - this.startedPerfMs),
    );
  }

  setTurnIndex(turnIndex: number): void {
    this.currentTurnIndex = Math.max(0, Math.trunc(turnIndex));
  }

  recordMarginalGain(_reason: string, delta = 1): void {
    if (delta <= 0) return;
    this.marginalGainCount += 1;
    this.lastGainTurn = this.currentTurnIndex;
    this.consecutiveZeroGainSteps = 0;
  }

  recordZeroGainStep(): void {
    this.consecutiveZeroGainSteps += 1;
  }

  hasActiveMarginalGain(): boolean {
    if (!this.extensionPolicy?.enabled) return false;
    if (this.marginalGainCount <= 0) return false;
    const stopLossCap = this.extensionPolicy.maxConsecutiveZeroGainSteps ?? 2;
    if (this.consecutiveZeroGainSteps >= stopLossCap) return false;
    return this.currentTurnIndex - this.lastGainTurn <= 3;
  }

  getExtensionEvents(): BudgetExtensionEvent[] {
    return this.extensionEvents.map((ev) => ({ ...ev }));
  }

  getHardMaxWallClockMs(): number {
    return Math.max(
      this.ledger.max_wall_clock_ms,
      this.extensionPolicy?.hardMaxWallClockMs ?? this.ledger.max_wall_clock_ms,
    );
  }

  private getDimensionConfig(dim: BudgetDimension): {
    currentMax: number;
    hardCap: number;
    step: number;
    apply: (next: number) => void;
  } {
    const p = this.extensionPolicy;
    switch (dim) {
      case "llm_input_tokens":
        return {
          currentMax: this.ledger.max_llm_input_tokens,
          hardCap: Math.max(this.ledger.max_llm_input_tokens, p?.hardMaxLlmInputTokens ?? 2_000_000),
          step: Math.max(1, p?.llmInputStepTokens ?? 350_000),
          apply: (next) => {
            this.ledger.max_llm_input_tokens = next;
          },
        };
      case "llm_output_tokens":
        return {
          currentMax: this.ledger.max_llm_output_tokens,
          hardCap: Math.max(this.ledger.max_llm_output_tokens, p?.hardMaxLlmOutputTokens ?? 128_000),
          step: Math.max(1, p?.llmOutputStepTokens ?? 24_000),
          apply: (next) => {
            this.ledger.max_llm_output_tokens = next;
          },
        };
      case "read_bytes":
        return {
          currentMax: this.ledger.max_read_bytes,
          hardCap: Math.max(this.ledger.max_read_bytes, p?.hardMaxReadBytes ?? 655_360),
          step: Math.max(1, p?.readBytesStep ?? 131_072),
          apply: (next) => {
            this.ledger.max_read_bytes = next;
          },
        };
      case "search_calls":
        return {
          currentMax: this.ledger.max_search_calls,
          hardCap: Math.max(this.ledger.max_search_calls, p?.hardMaxSearchCalls ?? 14),
          step: Math.max(1, p?.searchCallsStep ?? 2),
          apply: (next) => {
            this.ledger.max_search_calls = next;
          },
        };
      case "wall_clock_ms":
        return {
          currentMax: this.ledger.max_wall_clock_ms,
          hardCap: Math.max(this.ledger.max_wall_clock_ms, p?.hardMaxWallClockMs ?? 720_000),
          step: Math.max(1, p?.wallClockStepMs ?? 90_000),
          apply: (next) => {
            this.ledger.max_wall_clock_ms = next;
          },
        };
    }
  }

  tryExtendDimension(dim: BudgetDimension, neededValue: number, reason: string): boolean {
    if (!this.hasActiveMarginalGain()) {
      return false;
    }
    const cfg = this.getDimensionConfig(dim);
    if (cfg.currentMax >= cfg.hardCap) {
      return false;
    }
    const candidate = Math.min(cfg.hardCap, Math.max(cfg.currentMax + cfg.step, Math.ceil(neededValue)));
    if (candidate <= cfg.currentMax || candidate < neededValue) {
      return false;
    }
    cfg.apply(candidate);
    this.extensionEvents.push({
      dimension: dim,
      prev_max: cfg.currentMax,
      next_max: candidate,
      reason,
      turn_index: this.currentTurnIndex,
    });
    return true;
  }

  tryExtendReadBytesForInFlight(projectedBytes: number): boolean {
    return this.tryExtendDimension("read_bytes", projectedBytes, "marginal_gain_read_headroom");
  }

  tryExtendSearchCallsForInFlight(projectedCalls: number): boolean {
    return this.tryExtendDimension("search_calls", projectedCalls, "marginal_gain_search_headroom");
  }

  /**
   * Ensure an approved PDE REVISE follow-up wave always receives execution headroom up to hard caps.
   */
  grantPdeFollowupHeadroom(): BudgetExtensionEvent[] {
    this.refreshWallClock();
    const granted: BudgetExtensionEvent[] = [];
    if (!this.extensionPolicy?.enabled) {
      if (this.ledger.used_search_calls >= this.ledger.max_search_calls) {
        const prev = this.ledger.max_search_calls;
        const next = Math.min(12, prev + 2);
        if (next > prev) {
          this.ledger.max_search_calls = next;
          const ev: BudgetExtensionEvent = {
            dimension: "search_calls",
            prev_max: prev,
            next_max: next,
            reason: "pde_revise_followup",
            turn_index: this.currentTurnIndex,
          };
          this.extensionEvents.push(ev);
          granted.push(ev);
        }
      }
      return granted;
    }

    // A verifier-backed gap resets the zero-gain stop-loss for the requested follow-up turn.
    this.consecutiveZeroGainSteps = 0;
    this.lastGainTurn = this.currentTurnIndex;
    const ensureMinRemaining: Array<{ dim: BudgetDimension; used: number; minFree: number }> = [
      { dim: "llm_input_tokens", used: this.ledger.used_llm_input_tokens, minFree: 200_000 },
      { dim: "llm_output_tokens", used: this.ledger.used_llm_output_tokens, minFree: 16_000 },
      { dim: "read_bytes", used: this.ledger.used_read_bytes, minFree: 65_536 },
      { dim: "search_calls", used: this.ledger.used_search_calls, minFree: 2 },
      { dim: "wall_clock_ms", used: this.ledger.elapsed_wall_clock_ms, minFree: 60_000 },
    ];
    for (const item of ensureMinRemaining) {
      const cfg = this.getDimensionConfig(item.dim);
      const needed = item.used + item.minFree;
      if (cfg.currentMax >= needed || cfg.currentMax >= cfg.hardCap) continue;
      const next = Math.min(cfg.hardCap, Math.max(cfg.currentMax + cfg.step, needed));
      if (next > cfg.currentMax) {
        cfg.apply(next);
        const ev: BudgetExtensionEvent = {
          dimension: item.dim,
          prev_max: cfg.currentMax,
          next_max: next,
          reason: "pde_revise_followup",
          turn_index: this.currentTurnIndex,
        };
        this.extensionEvents.push(ev);
        granted.push(ev);
      }
    }
    return granted;
  }

  /**
   * Top-level hard gate executed BEFORE any tool (`bm25_search`, `read_node`, `submit_reflection`,
   * `dispatch_breakthrough_subagent`) runs. `read_node` never bypasses this gate!
   */
  checkToolGate(
    toolName: string,
    options?: { estimatedReadBytes?: number; signal?: AbortSignal },
  ): { allowed: boolean; reason?: string } {
    if (options?.signal?.aborted) {
      return { allowed: false, reason: `[GlobalBudgetGate] Aborted via AbortSignal before ${toolName}.` };
    }
    this.refreshWallClock();

    if (this.ledger.elapsed_wall_clock_ms >= this.ledger.max_wall_clock_ms) {
      const extended = this.tryExtendDimension(
        "wall_clock_ms",
        this.ledger.elapsed_wall_clock_ms + 30_000,
        `marginal_gain_gate:${toolName}`,
      );
      if (!extended) {
        return {
          allowed: false,
          reason: `[GlobalBudgetGate] Wall-clock budget exhausted (${this.ledger.elapsed_wall_clock_ms}/${this.ledger.max_wall_clock_ms} ms). Synthesize verified facts and residual gaps immediately.`,
        };
      }
    }
    if (this.ledger.used_llm_input_tokens >= this.ledger.max_llm_input_tokens) {
      const extended = this.tryExtendDimension(
        "llm_input_tokens",
        this.ledger.used_llm_input_tokens + 1,
        `marginal_gain_gate:${toolName}`,
      );
      if (!extended) {
        return {
          allowed: false,
          reason: `[GlobalBudgetGate] LLM input token budget exhausted (${this.ledger.used_llm_input_tokens}/${this.ledger.max_llm_input_tokens}).`,
        };
      }
    }
    if (this.ledger.used_llm_output_tokens >= this.ledger.max_llm_output_tokens) {
      const extended = this.tryExtendDimension(
        "llm_output_tokens",
        this.ledger.used_llm_output_tokens + 1,
        `marginal_gain_gate:${toolName}`,
      );
      if (!extended) {
        return {
          allowed: false,
          reason: `[GlobalBudgetGate] LLM output token budget exhausted (${this.ledger.used_llm_output_tokens}/${this.ledger.max_llm_output_tokens}).`,
        };
      }
    }

    if (toolName === "bm25_search" && this.ledger.used_search_calls >= this.ledger.max_search_calls) {
      const extended = this.tryExtendDimension(
        "search_calls",
        this.ledger.used_search_calls + 1,
        "marginal_gain_gate:bm25_search",
      );
      if (!extended) {
        return {
          allowed: false,
          reason: `[GlobalBudgetGate] Search call budget exhausted (${this.ledger.used_search_calls}/${this.ledger.max_search_calls}). Finalize with verified evidence and honest residual_gaps.`,
        };
      }
    }

    if (toolName === "read_node") {
      const est = options?.estimatedReadBytes ?? 256;
      if (
        this.ledger.used_read_bytes >= this.ledger.max_read_bytes ||
        this.ledger.used_read_bytes + est > this.ledger.max_read_bytes
      ) {
        const extended = this.tryExtendDimension(
          "read_bytes",
          this.ledger.used_read_bytes + est,
          "marginal_gain_gate:read_node",
        );
        if (!extended) {
          return {
            allowed: false,
            reason: `[GlobalBudgetGate] Read-byte budget exhausted (${this.ledger.used_read_bytes}/${this.ledger.max_read_bytes} bytes; requested ~${est} bytes).`,
          };
        }
      }
    }

    if (
      toolName === "dispatch_breakthrough_subagent" &&
      this.ledger.used_subagent_spawns >= this.ledger.max_subagent_spawns
    ) {
      return {
        allowed: false,
        reason: `[GlobalBudgetGate] Subagent spawn budget exhausted (${this.ledger.used_subagent_spawns}/${this.ledger.max_subagent_spawns}). Inspect on main thread instead.`,
      };
    }

    return { allowed: true };
  }

  canRunJev(): boolean {
    return this.ledger.used_jev_calls < this.ledger.max_jev_calls;
  }

  recordSearchCall(): void {
    this.ledger.used_search_calls += 1;
  }

  recordReadBytes(bytes: number): void {
    this.ledger.used_read_bytes += Math.max(0, bytes);
  }

  grantIncentiveReadBonus(bonusBytes: number, hardCapBytes = 131_072): number {
    const prev = this.ledger.max_read_bytes;
    const next = Math.min(
      Math.max(prev, hardCapBytes),
      prev + Math.max(0, Math.floor(bonusBytes)),
    );
    this.ledger.max_read_bytes = next;
    return Math.max(0, next - prev);
  }

  recordJevCall(): void {
    this.ledger.used_jev_calls += 1;
  }

  recordSubagentSpawn(): void {
    this.ledger.used_subagent_spawns += 1;
  }

  recordLlmTokens(inputTokens: number, outputTokens: number): void {
    this.ledger.used_llm_input_tokens += Math.max(0, inputTokens);
    this.ledger.used_llm_output_tokens += Math.max(0, outputTokens);
  }

  formatCompactStatus(): string {
    this.refreshWallClock();
    const l = this.ledger;
    return `search=${l.used_search_calls}/${l.max_search_calls} | read_bytes=${l.used_read_bytes}/${l.max_read_bytes} | subagents=${l.used_subagent_spawns}/${l.max_subagent_spawns} | wall_ms=${l.elapsed_wall_clock_ms}/${l.max_wall_clock_ms}`;
  }
}

// ============================================================================
// 3. Tool-Pair-Safe Context Compaction & Post-Phase Skill Folding Adapter
//    (Aligned with `tamaratran/fast-jev-compaction` & Pi `context` hook)
// ============================================================================

export interface ContextCompactionOptions {
  preserveRecentMessages?: number;
  enableJevPruning?: boolean;
  enableSearchFolding?: boolean;
  enableSkillFolding?: boolean;
  maxContextCharsForReadFolding?: number;
}

function estimateMessageCharLength(msg: unknown): number {
  if (!msg || typeof msg !== "object") return 0;
  const content = (msg as { content?: unknown }).content;
  if (typeof content === "string") return content.length;
  if (!Array.isArray(content)) return 0;
  let total = 0;
  for (const part of content) {
    if (part && typeof part === "object" && typeof (part as { text?: unknown }).text === "string") {
      total += ((part as { text: string }).text).length;
    }
  }
  return total;
}

function foldStaleReadNodeText(rawText: string): string {
  const lines = rawText.split(/\r?\n/);
  const splitAt = lines.length > 6 ? 4 : 1;
  const headerPrefix = lines.slice(0, splitAt).join("\n");
  const body = lines.slice(splitAt).join("\n");
  if (body.length > 1_200) {
    const headSlice = body.slice(0, 700).trimEnd();
    const tailSlice = body.slice(-400).trimStart();
    return `${headerPrefix}\n${headSlice}\n... [Stale read_node body folded for context budget; ReadReceipt preserved — re-read specific lines via read_node if needed] ...\n${tailSlice}`;
  }
  if (rawText.length <= 2_000) return rawText;
  const headRaw = rawText.slice(0, 900).trimEnd();
  const tailRaw = rawText.slice(-400).trimStart();
  return `${headRaw}\n... [Stale read_node body folded for context budget; ReadReceipt preserved — re-read specific lines via read_node if needed] ...\n${tailRaw}`;
}

/**
 * Safely compacts older `toolResult` bodies in Pi's `context` hook WITHOUT ever removing
 * a `toolResult` message object (preserving exact `toolCall` <-> `toolResult` pairing!).
 *
 * Strictly protects:
 * - Recent `preserveRecentMessages` messages verbatim
 * - Any document tagged `DIRECT_ANSWER`, `BRIDGE_CLUE`, or `COUNTER_EVIDENCE`
 */
export function compactContextMessages(
  messages: readonly AgentMessage[],
  ledger: RevocableBeliefLedger,
  options: ContextCompactionOptions = {},
): AgentMessage[] {
  const preserveRecent = options.preserveRecentMessages ?? 6;
  const enablePruning = options.enableJevPruning ?? true;
  const enableSearchFolding = options.enableSearchFolding ?? enablePruning;
  const enableSkillFolding = options.enableSkillFolding ?? true;
  const maxCharsForReadFolding = options.maxContextCharsForReadFolding;

  if (messages.length <= preserveRecent) {
    return [...messages];
  }

  try {
    let remainingEstimatedChars = 0;
    let shouldFoldReadNodes = false;
    if (typeof maxCharsForReadFolding === "number" && maxCharsForReadFolding > 0) {
      for (const m of messages) {
        remainingEstimatedChars += estimateMessageCharLength(m);
      }
      shouldFoldReadNodes = remainingEstimatedChars > maxCharsForReadFolding;
    }
    const readFoldTargetChars =
      typeof maxCharsForReadFolding === "number" && maxCharsForReadFolding > 0
        ? Math.floor(maxCharsForReadFolding * 0.75)
        : 0;

    const cutoff = messages.length - preserveRecent;
    const head = messages.slice(0, cutoff);
    const tail = messages.slice(cutoff);

    const compactedHead = head.map((msg): AgentMessage => {
      if (!msg || typeof msg !== "object" || (msg as { role?: string }).role !== "toolResult") {
        return msg;
      }

      const toolMsg = msg as AgentMessage & {
        role: "toolResult";
        toolName?: string;
        content?: Array<{ type: string; text?: string }>;
        details?: Record<string, unknown>;
      };

      const firstText =
        Array.isArray(toolMsg.content) && toolMsg.content[0]?.type === "text"
          ? (toolMsg.content[0].text ?? "")
          : "";

      // 1. Post-phase Skill folding & stale search-buffer read folding
      if (toolMsg.toolName === "read") {
        if (enableSkillFolding) {
          for (const skillName of ledger.getMaterializedSkills()) {
            if (firstText.includes(`name: ${skillName}`)) {
              return {
                ...toolMsg,
                content: [
                  {
                    type: "text",
                    text: `[Skill Folded: '${skillName}' output materialized in workspace/investigation_state.md]`,
                  },
                ],
              } as AgentMessage;
            }
          }
        }
        if (
          enableSearchFolding &&
          (firstText.includes("# Search Batch #") ||
            firstText.includes("## 2. Ranked Raw Documents / Conversations") ||
            firstText.includes("PreviewWindow:"))
        ) {
          return {
            ...toolMsg,
            content: [
              {
                type: "text",
                text: `[Stale Search File Read Folded: search_results/srch_*.md already inspected in earlier turns; call read(path="search_results/srch_<N>.md", offset=..., limit=180) again only if checking uninspected lower ranks]`,
              },
            ],
          } as AgentMessage;
        }
      }

        if (
          enableSearchFolding &&
          toolMsg.toolName === "bm25_search" &&
          firstText.includes("inline_batch_preview=") &&
          !firstText.startsWith("[Stale Inline Batch Preview Folded:")
        ) {
        const firstLine = firstText.split(/\r?\n/, 1)[0] ?? "[bm25_search | inline_batch_preview]";
        const bufPath =
          typeof toolMsg.details?.search_buffer_path === "string"
            ? toolMsg.details.search_buffer_path
            : undefined;
        const fileHint = bufPath
          ? `full list saved in ${bufPath}`
          : "earlier batch already inspected";
        return {
          ...toolMsg,
          content: [
            {
              type: "text",
              text: `[Stale Inline Batch Preview Folded: ${firstLine} | ${fileHint}]`,
            },
          ],
        } as AgentMessage;
      }

      if (
        shouldFoldReadNodes &&
        remainingEstimatedChars > readFoldTargetChars &&
        toolMsg.toolName === "read_node" &&
        firstText.length > 2_000 &&
        !firstText.includes("[Stale read_node body folded")
      ) {
        const folded = foldStaleReadNodeText(firstText);
        if (folded !== firstText) {
          remainingEstimatedChars -= firstText.length - folded.length;
          return {
            ...toolMsg,
            content: [{ type: "text", text: folded }],
          } as AgentMessage;
        }
      }

      // 2. 4-Class Evidence Role Compaction: ONLY tombstone `IRRELEVANT`; protect `BRIDGE_CLUE` & `COUNTER_EVIDENCE`!
      if (enablePruning && toolMsg.details) {
        const docId =
          typeof toolMsg.details.doc_id === "string" ? toolMsg.details.doc_id : undefined;
        if (docId) {
          const ev = ledger.getDocumentEvidence(docId);
          if (ev && ev.utility_role === "IRRELEVANT") {
            return {
              ...toolMsg,
              content: [
                {
                  type: "text",
                  text: `[Compacted IRRELEVANT doc=${docId}; pointer preserved in workspace/investigation_state.md]`,
                },
              ],
            } as AgentMessage;
          }
        }

        if (toolMsg.toolName === "bm25_search" && Array.isArray(toolMsg.details.hits)) {
          const hits = toolMsg.details.hits as Array<{ doc_id?: unknown }>;
          const hitDocIds = [
            ...new Set(
              hits
                .map((h) => (typeof h?.doc_id === "string" ? h.doc_id : ""))
                .filter(Boolean),
            ),
          ];
          const protectedRoles = new Set<EvidenceUtilityRole>([
            "DIRECT_ANSWER",
            "BRIDGE_CLUE",
            "COUNTER_EVIDENCE",
          ]);
          const irrelevantDocs = new Set<string>();
          for (const did of hitDocIds) {
            const ev = ledger.getDocumentEvidence(did);
            if (ev && !protectedRoles.has(ev.utility_role) && ev.utility_role === "IRRELEVANT") {
              irrelevantDocs.add(did);
            }
          }

          if (irrelevantDocs.size > 0) {
            if (hitDocIds.length > 0 && hitDocIds.every((did) => irrelevantDocs.has(did))) {
              return {
                ...toolMsg,
                content: [
                  {
                    type: "text",
                    text: `[Compacted bm25_search: ${hitDocIds.length} hit doc(s) classified IRRELEVANT; metadata preserved]`,
                  },
                ],
              } as AgentMessage;
            }

            const sections = firstText.split("\n\n[SectionTreeWindow Outlines]\n");
            const mainSection = sections[0] ?? firstText;
            const outlineSection = sections[1];

            const prunedBlocks = mainSection
              .split(/\n\n(?=#\d+\s)/)
              .map((block) => {
                const match = /\bdoc=([^\s"]+)/.exec(block);
                const blockDocId = match?.[1];
                if (!blockDocId || !irrelevantDocs.has(blockDocId)) {
                  return block;
                }
                const headerLine = block.split("\n")[0] ?? `#? doc=${blockDocId}`;
                return `${headerLine}\n   [Compacted IRRELEVANT hit doc=${blockDocId}]`;
              })
              .join("\n\n");

            let rebuiltText = prunedBlocks;
            if (outlineSection !== undefined) {
              const keptOutlineChunks = outlineSection
                .split(/\n(?= {2}[^\s])/)
                .filter((chunk) => {
                  const m = /^ {2}([^\s:]+):/.exec(chunk);
                  const did = m?.[1];
                  return !did || !irrelevantDocs.has(did);
                });
              if (keptOutlineChunks.length > 0) {
                rebuiltText += `\n\n[SectionTreeWindow Outlines]\n${keptOutlineChunks.join("\n")}`;
              }
            }

            if (rebuiltText !== firstText) {
              return {
                ...toolMsg,
                content: [
                  {
                    type: "text",
                    text: rebuiltText,
                  },
                ],
              } as AgentMessage;
            }
          }
        }
      }

      return msg;
    });

    return [...compactedHead, ...tail];
  } catch {
    // Zero-crash fallback (`fast-jev-compaction` design rule)
    return [...messages];
  }
}

// ============================================================================
// 4. Thin Breakthrough Subagent Adapter (Aligned with `tintinweb/pi-subagents`)
// ============================================================================

export interface BreakthroughSubagentTask {
  lead_description: string;
  target_slot_id: string;
  doc_id: string;
  section_id?: string;
  chunk_id?: string;
}

export interface BreakthroughSubagentReport {
  accepted: boolean;
  target_slot_id: string;
  summary: string;
  receipts: ReadReceipt[];
  error?: string;
}

export type BreakthroughSubagentExecutor = (
  task: BreakthroughSubagentTask,
  deps: { store: SpatialStore; budget: GlobalBudgetController; signal?: AbortSignal },
) => Promise<{ summary: string; receipt_ids: string[] }>;

export class BreakthroughSubagentManager {
  private readonly store: SpatialStore;
  private readonly budget: GlobalBudgetController;
  private readonly executor: BreakthroughSubagentExecutor;

  constructor(
    store: SpatialStore,
    budget: GlobalBudgetController,
    executor?: BreakthroughSubagentExecutor,
  ) {
    this.store = store;
    this.budget = budget;
    this.executor =
      executor ??
      (async (task, deps) => {
        const readGate = deps.budget.checkToolGate("read_node", {
          estimatedReadBytes: 1024,
          signal: deps.signal,
        });
        if (!readGate.allowed) {
          throw new Error(readGate.reason);
        }

        const outline = deps.store.getSectionOutline(task.doc_id);
        const shouldUseJevDrilldown =
          !task.section_id && !task.chunk_id && outline.length >= 5 && deps.budget.canRunJev();

        const collectedReceiptIds: string[] = [];
        let targetSectionId = task.section_id;

        if (shouldUseJevDrilldown) {
          const jevRes = await deps.store.readNodeAsync(
            {
              action: "JEV_SCORE_DOC_SECTIONS",
              doc_id: task.doc_id,
              query_context: task.lead_description,
              reason: task.lead_description,
            },
            deps.signal,
          );
          deps.budget.recordJevCall();
          if (jevRes.found && jevRes.receipt) {
            collectedReceiptIds.push(jevRes.receipt.receipt_id);
            targetSectionId =
              jevRes.receipt.section_id ?? jevRes.receipt.unread_child_section_ids[0];
          }
          const subReadGate = deps.budget.checkToolGate("read_node", {
            estimatedReadBytes: 1024,
            signal: deps.signal,
          });
          if (!subReadGate.allowed) {
            throw new Error(subReadGate.reason);
          }
        }

        const readRes = await deps.store.readNodeAsync(
          {
            action: targetSectionId ? "READ_SECTION_SUBTREE" : "READ_MERGED_NEIGHBORS",
            doc_id: task.doc_id,
            section_id: targetSectionId,
            chunk_id: targetSectionId ? undefined : task.chunk_id,
            max_bytes: 4_096,
          },
          deps.signal,
        );
        if (!readRes.found || !readRes.receipt) {
          throw new Error(readRes.error_message ?? `Target not found in ${task.doc_id}`);
        }
        deps.budget.recordReadBytes(readRes.bytes_read);
        collectedReceiptIds.push(readRes.receipt.receipt_id);

        const rr = readRes.receipt;
        const citePart =
          rr.actual_read_ranges.length > 0 && rr.actual_read_ranges[0]![1] > rr.actual_read_ranges[0]![0]
            ? ` cite=[${readRes.doc_id}:${rr.section_id ?? targetSectionId ?? "root"}:${!targetSectionId && task.chunk_id ? task.chunk_id : "section"}@${rr.actual_read_ranges[0]![0]}-${rr.actual_read_ranges[0]![1]}]`
            : "";

        return {
          summary: `[Verified Lead on ${task.doc_id} (${readRes.heading_path})${citePart}]: ${readRes.utf8_text.slice(0, 320)}`,
          receipt_ids: collectedReceiptIds,
        };
      });
  }

  async dispatch(
    task: BreakthroughSubagentTask,
    signal?: AbortSignal,
  ): Promise<BreakthroughSubagentReport> {
    const gate = this.budget.checkToolGate("dispatch_breakthrough_subagent", { signal });
    if (!gate.allowed) {
      return {
        accepted: false,
        target_slot_id: task.target_slot_id,
        summary: "",
        receipts: [],
        error: gate.reason,
      };
    }

    this.budget.recordSubagentSpawn();
    try {
      const out = await this.executor(task, { store: this.store, budget: this.budget, signal });
      const verifiedReceipts: ReadReceipt[] = [];
      for (const rid of out.receipt_ids) {
        const check = this.store.verifyReceipt(rid, task.doc_id);
        if (!check.valid || !check.receipt) {
          return {
            accepted: false,
            target_slot_id: task.target_slot_id,
            summary: out.summary,
            receipts: [],
            error: `Subagent returned unverified ReadReceipt '${rid}': ${check.reason}`,
          };
        }
        verifiedReceipts.push(check.receipt);
      }
      return {
        accepted: true,
        target_slot_id: task.target_slot_id,
        summary: out.summary,
        receipts: verifiedReceipts,
      };
    } catch (err) {
      return {
        accepted: false,
        target_slot_id: task.target_slot_id,
        summary: "",
        receipts: [],
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }
}
