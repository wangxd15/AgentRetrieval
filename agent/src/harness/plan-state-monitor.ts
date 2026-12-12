/**
 * Event-Driven Lightweight Plan State Monitor (`harness/plan-state-monitor.ts`).
 *
 * Tracks per-step task decomposition status (`pending | in_progress | success | fail | canceled`)
 * plus Search / Read progress with ZERO runtime friction on normal `success` paths, waking up
 * targeted replanning reminders ONLY on explicit `fail`, zero-gain search, read failure, or
 * multi-read distractor stalls.
 */

import type {
  PlanStepEntry,
  PlanStepGranularity,
  PlanStepInput,
  PlanStepStatus,
} from "../contracts/harness.ts";

export type { PlanStepEntry, PlanStepGranularity, PlanStepInput, PlanStepStatus };

const MAX_PLAN_STEPS = 12;
const MAX_LEDGER_NOTES = 16;

const STATUS_BADGE: Record<PlanStepStatus, string> = {
  success: "[x]",
  fail: "[!]",
  in_progress: "[->]",
  pending: "[ ]",
  canceled: "[~]",
};

export interface PlanTelemetrySnapshot {
  planStepsTotal: number;
  planStepsSucceeded: number;
  planStepsFailed: number;
  planStepsCanceled: number;
  planReplanRemindersIssued: number;
}

export class LightweightPlanMonitor {
  private steps: PlanStepEntry[] = [];
  private readonly stepIndexById = new Map<string, number>();
  private modelSuppliedExplicitPlan = false;
  private readonly confirmedFacts: string[] = [];
  private readonly missingGaps: string[] = [];
  private readonly reopenedNotes: string[] = [];
  private lastSearchStatus: "none" | "success" | "fail" = "none";
  private lastSearchHitCount = 0;
  private lastSearchNewDocCount = 0;
  private totalSearchCalls = 0;
  private lastReadStatus: "none" | "success" | "fail" = "none";
  private lastReadDocId: string | undefined;
  private primaryReadCount = 0;
  private wikiReadCount = 0;
  private readonly readTurnsSinceLastSearch = new Set<number>();
  private searchFailReminded = false;
  private readFailReminded = false;
  private readonly remindedFailedSteps = new Set<string>();
  private stallReminderIssuedThisBatch = false;
  private waveBoundaryReminderIssued = false;
  private turn1PlanLintIssued = false;
  private replanRemindersIssued = 0;

  /**
   * Merge or register explicit `plan_steps` emitted by the agent on `bm25_search`.
   * Preserves previously locked `success` steps unless the same `id` is explicitly updated.
   */
  applyModelPlanUpdate(rawSteps: readonly PlanStepInput[] | undefined, turnIndex: number): void {
    if (!Array.isArray(rawSteps) || rawSteps.length === 0) return;

    // Replace any auto-bootstrapped placeholder list when the agent supplies an explicit plan
    if (!this.modelSuppliedExplicitPlan) {
      this.steps = [];
      this.stepIndexById.clear();
      this.modelSuppliedExplicitPlan = true;
    }

    for (const raw of rawSteps) {
      const id = String(raw.id ?? "").trim();
      const goal = String(raw.goal ?? "").trim();
      if (!id || !goal) continue;

      const existingIdx = this.stepIndexById.get(id);
      const cite = raw.evidence_cite?.trim() || undefined;
      const failReason = raw.failure_reason?.trim() || undefined;
      const deps = Array.isArray(raw.depends_on)
        ? raw.depends_on.map((d) => String(d ?? "").trim()).filter(Boolean)
        : undefined;

      if (existingIdx !== undefined) {
        const prev = this.steps[existingIdx]!;
        if (raw.status !== "fail" || (failReason && failReason !== prev.failure_reason)) {
          this.remindedFailedSteps.delete(id);
        }
        const granularity = raw.granularity ?? prev.granularity;
        const dependsOn = deps && deps.length > 0 ? deps : prev.depends_on;
        this.steps[existingIdx] = {
          id,
          goal,
          status: raw.status,
          ...(granularity ? { granularity } : {}),
          ...(dependsOn && dependsOn.length > 0 ? { depends_on: dependsOn } : {}),
          ...(cite !== undefined ? { evidence_cite: cite } : prev.evidence_cite ? { evidence_cite: prev.evidence_cite } : {}),
          ...(raw.status === "fail" || raw.status === "canceled"
            ? failReason !== undefined
              ? { failure_reason: failReason }
              : prev.failure_reason
                ? { failure_reason: prev.failure_reason }
                : {}
            : {}),
          updated_at_turn: turnIndex,
        };
      } else if (this.steps.length < MAX_PLAN_STEPS) {
        this.stepIndexById.set(id, this.steps.length);
        this.steps.push({
          id,
          goal,
          status: raw.status,
          ...(raw.granularity ? { granularity: raw.granularity } : {}),
          ...(deps && deps.length > 0 ? { depends_on: deps } : {}),
          ...(cite !== undefined ? { evidence_cite: cite } : {}),
          ...(failReason !== undefined ? { failure_reason: failReason } : {}),
          updated_at_turn: turnIndex,
        });
      }
    }
  }

  /**
   * Lazily seed lightweight `in_progress` steps from Turn-1 `sub_queries` when the model did not
   * emit explicit `plan_steps`.
   */
  bootstrapFromSubQueriesIfEmpty(
    subQueries: ReadonlyArray<{ qi_id?: string; target_slot_id?: string; qi_text?: string }>,
    turnIndex: number,
  ): void {
    if (this.steps.length > 0 || !Array.isArray(subQueries) || subQueries.length === 0) {
      return;
    }
    subQueries.slice(0, MAX_PLAN_STEPS).forEach((sq, idx) => {
      const rawGoal = String(sq.qi_text ?? sq.target_slot_id ?? `sub_query_${idx + 1}`).trim();
      const id = String(sq.qi_id || sq.target_slot_id || `step_${idx + 1}`).trim();
      if (!id || !rawGoal || this.stepIndexById.has(id)) return;
      this.stepIndexById.set(id, this.steps.length);
      this.steps.push({
        id,
        goal: rawGoal.slice(0, 160),
        status: "in_progress",
        updated_at_turn: turnIndex,
      });
    });
  }

  recordSearchOutcome(params: {
    turnIndex: number;
    hitCount: number;
    newDocCount: number;
    totalSearchCalls: number;
    confirmedFacts?: readonly string[];
    missingGaps?: readonly string[];
    supersededOrReopened?: readonly string[];
  }): void {
    this.totalSearchCalls = Math.max(this.totalSearchCalls, params.totalSearchCalls);
    this.lastSearchHitCount = params.hitCount;
    this.lastSearchNewDocCount = params.newDocCount;
    this.readTurnsSinceLastSearch.clear();
    this.stallReminderIssuedThisBatch = false;
    this.searchFailReminded = false;

    const failedFollowupZeroGain = params.totalSearchCalls >= 2 && params.newDocCount === 0;
    this.lastSearchStatus = params.hitCount === 0 || failedFollowupZeroGain ? "fail" : "success";

    const pushUnique = (target: string[], incoming?: readonly string[]) => {
      if (!Array.isArray(incoming)) return;
      for (const item of incoming) {
        const clean = String(item ?? "").trim();
        if (!clean || target.includes(clean)) continue;
        target.push(clean);
        if (target.length > MAX_LEDGER_NOTES) target.shift();
      }
    };
    pushUnique(this.confirmedFacts, params.confirmedFacts);
    pushUnique(this.missingGaps, params.missingGaps);
    pushUnique(this.reopenedNotes, params.supersededOrReopened);
  }

  recordReadOutcome(params: {
    turnIndex: number;
    docId: string;
    found: boolean;
    isWiki: boolean;
    readCountSinceLastSearch: number;
  }): void {
    this.lastReadDocId = params.docId;
    this.readTurnsSinceLastSearch.add(params.turnIndex);
    if (!params.found) {
      this.lastReadStatus = "fail";
      this.readFailReminded = false;
      return;
    }
    this.lastReadStatus = "success";
    if (params.isWiki) {
      this.wikiReadCount += 1;
    } else {
      this.primaryReadCount += 1;
    }
  }

  /**
   * Returns `undefined` on smooth `success` progression (zero friction), and emits a concise
   * 2-3 line replan trigger ONLY on explicit step failure, empty/zero-gain search, failed read,
   * or prolonged off-target reading after a single search.
   */
  buildFailureReplanReminderIfNeeded(params: {
    remainingWallMs: number;
    searchCalls: number;
    readsSinceLastSearch: number;
  }): string | undefined {
    if (params.remainingWallMs <= 30_000) {
      return undefined;
    }

    const unremindedFailedSteps = this.steps.filter(
      (s) => s.status === "fail" && !this.remindedFailedSteps.has(s.id),
    );
    const hasNewSearchFail = this.lastSearchStatus === "fail" && !this.searchFailReminded;
    const hasNewReadFail = this.lastReadStatus === "fail" && !this.readFailReminded;
    const succeededCount = this.steps.filter((s) => s.status === "success").length;
    const isReadStall =
      params.searchCalls === 1 &&
      this.readTurnsSinceLastSearch.size >= 2 &&
      params.readsSinceLastSearch >= 4 &&
      succeededCount === 0 &&
      this.confirmedFacts.length === 0 &&
      !this.stallReminderIssuedThisBatch;

    if (
      unremindedFailedSteps.length === 0 &&
      !hasNewSearchFail &&
      !hasNewReadFail &&
      !isReadStall
    ) {
      return undefined;
    }

    const reasons: string[] = [];
    if (unremindedFailedSteps.length > 0) {
      const f = unremindedFailedSteps[0]!;
      this.remindedFailedSteps.add(f.id);
      reasons.push(
        `step '${f.id}' ("${f.goal.slice(0, 72)}") status=fail${f.failure_reason ? ` (${f.failure_reason})` : ""}`,
      );
    }
    if (hasNewSearchFail) {
      this.searchFailReminded = true;
      reasons.push(
        this.lastSearchHitCount === 0
          ? `last bm25_search returned 0 hits`
          : `follow-up bm25_search yielded 0 new documents (all ${this.lastSearchHitCount} hits already seen)`,
      );
    }
    if (hasNewReadFail) {
      this.readFailReminded = true;
      reasons.push(`read_node failed for '${this.lastReadDocId ?? "unknown"}'`);
    }
    if (isReadStall) {
      this.stallReminderIssuedThisBatch = true;
      reasons.push(
        `${params.readsSinceLastSearch} reads across ${this.readTurnsSinceLastSearch.size} turns after 1 search with 0 confirmed facts`,
      );
    }

    this.replanRemindersIssued += 1;
    return [
      `[Plan Monitor — Replan Triggered: ${reasons.join("; ")}]`,
      `Check whether the read evidence matched your Step expectations or hit a look-alike distractor/missing hop. If off-target, mark falsified leads with \`status: "canceled"\` (or \`"fail"\`) in \`plan_steps\` and run a targeted \`bm25_search\` with \`must_not_contain\` + alternative keywords or \`ripgrep_pattern\`.`,
    ].join("\n");
  }

  /**
   * Fires at most once before settle when a 1-search explicit plan still has genuine unexpanded
   * retrieval milestones (`coarse` or `depends_on` `pending`) and ample wall budget remains.
   */
  /**
   * Static Turn-1 plan decomposition & DAG integrity check (runs once on Turn-1 `bm25_search`).
   * Emits zero friction on well-formed explicit plans; warns cleanly if omitted or structurally broken.
   */
  validateTurn1Plan(params: {
    searchCalls: number;
    remainingWallMs: number;
  }): string | undefined {
    if (
      params.searchCalls !== 1 ||
      this.turn1PlanLintIssued ||
      params.remainingWallMs <= 30_000
    ) {
      return undefined;
    }
    this.turn1PlanLintIssued = true;

    if (!this.modelSuppliedExplicitPlan) {
      return [
        "[Plan Monitor — Turn-1 Decomposition Required]",
        "Turn-1 `bm25_search` omitted explicit `plan_steps`. Include `plan_steps` (`[{id, goal, status, granularity: \"fine\"|\"coarse\", depends_on?}]`) tailored to question complexity: all `fine` if every step is concrete, or near-term `fine` (`in_progress`) + far-term `coarse` (`pending`, `depends_on`) if multi-hop/uncertain.",
      ].join("\n");
    }

    const lintIssues: string[] = [];
    const stepIds = new Set(this.steps.map((s) => s.id));
    if (this.steps.some((s) => !s.granularity)) {
      lintIssues.push("every step should specify `granularity` (\"fine\" or \"coarse\")");
    }
    if (!this.steps.some((s) => s.status === "in_progress" || s.status === "pending")) {
      lintIssues.push("at least one step must be `in_progress` or `pending` during active search");
    }
    for (const s of this.steps) {
      for (const dep of s.depends_on ?? []) {
        if (dep === s.id) {
          lintIssues.push(`step '${s.id}' cannot depend on itself`);
        } else if (!stepIds.has(dep)) {
          lintIssues.push(`step '${s.id}' depends_on unknown id '${dep}'`);
        }
      }
    }

    const visitState = new Map<string, 0 | 1 | 2>();
    const hasCycleFrom = (id: string): boolean => {
      const st = visitState.get(id) ?? 0;
      if (st === 1) return true;
      if (st === 2) return false;
      visitState.set(id, 1);
      const idx = this.stepIndexById.get(id);
      if (idx !== undefined) {
        for (const dep of this.steps[idx]!.depends_on ?? []) {
          if (stepIds.has(dep) && hasCycleFrom(dep)) return true;
        }
      }
      visitState.set(id, 2);
      return false;
    };
    for (const s of this.steps) {
      if ((visitState.get(s.id) ?? 0) === 0 && hasCycleFrom(s.id)) {
        lintIssues.push("`depends_on` graph contains a cycle");
        break;
      }
    }

    if (lintIssues.length === 0) {
      return undefined;
    }
    this.replanRemindersIssued += 1;
    return `[Plan Monitor — Turn-1 Plan Static Lint] Fix plan structure on next update: ${lintIssues.join("; ")}.`;
  }

  checkWaveBoundaryBeforeSettle(params: {
    remainingWallMs: number;
    draftIsAbstention: boolean;
    draftIsPremiseRefutedAbstention?: boolean;
  }): string | undefined {
    if (
      this.waveBoundaryReminderIssued ||
      !this.modelSuppliedExplicitPlan ||
      params.remainingWallMs < 45_000 ||
      this.totalSearchCalls !== 1 ||
      params.draftIsPremiseRefutedAbstention === true
    ) {
      return undefined;
    }
    const NON_RETRIEVAL_PSEUDO_STEP_RE =
      /^(?:read|inspect|open|review|extract|format|write|draft|deliver|summarize|synthesize|compose|finalize|verify|check|confirm|audit|answer|conclude|reconcile|output|present|state)\b/i;
    const unexecutedPendingSteps = this.steps.filter(
      (s) =>
        s.status === "pending" &&
        !NON_RETRIEVAL_PSEUDO_STEP_RE.test(s.goal.trim()),
    );
    if (unexecutedPendingSteps.length === 0) {
      return undefined;
    }
    this.waveBoundaryReminderIssued = true;
    this.replanRemindersIssued += 1;
    const milestoneSummary = unexecutedPendingSteps
      .slice(0, 3)
      .map((s) => `${s.id} ("${s.goal.slice(0, 80)}")`)
      .join("; ");
    const confirmedNote =
      this.confirmedFacts.length > 0
        ? ` Confirmed so far: ${this.confirmedFacts.slice(-2).join(" | ")}.`
        : "";
    return [
      `[Rolling-Wave Boundary — Next Wave Expansion Required]${confirmedNote}`,
      `Unexpanded pending milestone(s): ${milestoneSummary}.`,
      params.draftIsAbstention
        ? `Refine these milestone(s) into targeted \`bm25_search\` queries (updating \`plan_steps\` with \`granularity: "fine"\`, and passing falsified distractors in \`must_not_contain\` if pivoting) + \`read_node\` BEFORE concluding abstention.`
        : `Either refine & execute the next wave via \`bm25_search\` (\`plan_steps\` with \`granularity: "fine"\`) + \`read_node\` to cover these unresolved milestone(s), or explicitly mark non-applicable step(s) \`status: "canceled"\` with a primary-source reason before settling.`,
    ].join("\n");
  }

  getUnclosedSteps(): PlanStepEntry[] {
    return this.steps.filter(
      (s) => s.status === "pending" || s.status === "in_progress" || s.status === "fail",
    );
  }

  renderCompactStatusBlock(): string {
    if (
      this.steps.length === 0 &&
      this.confirmedFacts.length === 0 &&
      this.missingGaps.length === 0
    ) {
      return "";
    }
    const lines: string[] = [];
    if (this.steps.length > 0) {
      const maxShown = 6;
      for (const s of this.steps.slice(0, maxShown)) {
        const badge = STATUS_BADGE[s.status];
        const gran = s.granularity === "coarse" ? " [coarse]" : "";
        const deps = s.depends_on && s.depends_on.length > 0 ? ` [deps=${s.depends_on.join(",")}]` : "";
        const tail = s.evidence_cite
          ? ` (${s.evidence_cite})`
          : s.failure_reason
            ? ` (${s.failure_reason})`
            : "";
        lines.push(`${badge} ${s.id}${gran}${deps}: ${s.goal.slice(0, 100)}${tail}`);
      }
      if (this.steps.length > maxShown) {
        lines.push(`... (+${this.steps.length - maxShown} more step(s))`);
      }
    }
    if (this.confirmedFacts.length > 0 && lines.length < 9) {
      lines.push(`Confirmed: ${this.confirmedFacts.slice(-3).join(" | ").slice(0, 220)}`);
    }
    if (this.missingGaps.length > 0 && lines.length < 10) {
      lines.push(`Gaps: ${this.missingGaps.slice(-2).join(" | ").slice(0, 200)}`);
    }
    return lines.slice(0, 10).join("\n");
  }

  getTelemetrySnapshot(): PlanTelemetrySnapshot {
    let succeeded = 0;
    let failed = 0;
    let canceled = 0;
    for (const s of this.steps) {
      if (s.status === "success") succeeded += 1;
      else if (s.status === "fail") failed += 1;
      else if (s.status === "canceled") canceled += 1;
    }
    return {
      planStepsTotal: this.steps.length,
      planStepsSucceeded: succeeded,
      planStepsFailed: failed,
      planStepsCanceled: canceled,
      planReplanRemindersIssued: this.replanRemindersIssued,
    };
  }
}
