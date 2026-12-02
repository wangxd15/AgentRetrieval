import path from "node:path";
import type {
  BenchmarkEvaluatorAdapter,
  CandidateScoreVector,
  HarnessCandidate,
  ParetoEntry,
  StageEvalMetrics,
  StageGateResult,
} from "./contracts.ts";

function mean(vals: readonly number[]): number {
  if (vals.length === 0) return 0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

/**
 * Convert Stage-3 generalization metrics into a multi-objective score vector.
 */
export function buildCandidateScoreVector(stage3: StageEvalMetrics): CandidateScoreVector {
  const perBenchRates = Object.values(stage3.per_benchmark_pass_rate);
  const macroPass =
    perBenchRates.length > 0 ? Number(mean(perBenchRates).toFixed(4)) : stage3.pass_rate;
  return {
    macro_pass_rate: macroPass,
    macro_recall: stage3.mean_recall,
    compliance_rate: stage3.compliance_rate,
    neg_avg_tokens: -stage3.avg_tokens,
    neg_avg_wall_ms: -stage3.avg_wall_ms,
    per_benchmark_pass_rate: { ...stage3.per_benchmark_pass_rate },
    per_query_pass: { ...stage3.per_query_pass },
  };
}

/**
 * Returns true iff `a` dominates `b` across primary objectives (macro pass rate,
 * macro recall, compliance, token efficiency, latency) with at least one strict win.
 */
export function dominatesScoreVector(a: CandidateScoreVector, b: CandidateScoreVector): boolean {
  const keys: Array<
    keyof Pick<
      CandidateScoreVector,
      "macro_pass_rate" | "macro_recall" | "compliance_rate" | "neg_avg_tokens" | "neg_avg_wall_ms"
    >
  > = ["macro_pass_rate", "macro_recall", "compliance_rate", "neg_avg_tokens", "neg_avg_wall_ms"];

  let strictlyBetter = false;
  for (const k of keys) {
    if (a[k] < b[k] - 1e-6) {
      return false;
    }
    if (a[k] > b[k] + 1e-6) {
      strictlyBetter = true;
    }
  }
  return strictlyBetter;
}

/**
 * Multi-objective & per-query Pareto frontier archive.
 * Preserves candidates that are non-dominated globally or achieve the best
 * observed pass outcome on any validation query/benchmark slice.
 */
export class ParetoFrontierPool {
  private entries: ParetoEntry[];

  constructor(initialEntries: readonly ParetoEntry[] = []) {
    this.entries = initialEntries.map((e) => ({
      candidate: e.candidate,
      scores: e.scores,
      admitted_at_round: e.admitted_at_round,
    }));
  }

  getFrontier(): ParetoEntry[] {
    return this.entries.map((e) => ({ ...e }));
  }

  addEntry(entry: ParetoEntry): boolean {
    // Reject if an existing entry globally dominates the new candidate AND wins every per-query leader slot
    const dominatedByExisting = this.entries.some((e) => {
      if (!dominatesScoreVector(e.scores, entry.scores)) return false;
      for (const [qid, passed] of Object.entries(entry.scores.per_query_pass)) {
        if (passed && !e.scores.per_query_pass[qid]) {
          return false;
        }
      }
      return true;
    });
    if (dominatedByExisting) {
      return false;
    }

    const nextEntries = this.entries.filter((existing) => {
      if (!dominatesScoreVector(entry.scores, existing.scores)) return true;
      for (const [qid, passed] of Object.entries(existing.scores.per_query_pass)) {
        if (passed && !entry.scores.per_query_pass[qid]) {
          return true;
        }
      }
      return false;
    });
    nextEntries.push(entry);
    this.entries = nextEntries;
    return true;
  }

  /**
   * Sample a parent candidate weighted by how many frontier dimensions/instances
   * it leads, preventing premature convergence to a single prompt lineage.
   */
  selectParent(rng: () => number = Math.random): ParetoEntry {
    if (this.entries.length === 0) {
      throw new Error("Cannot select parent from empty ParetoFrontierPool.");
    }
    if (this.entries.length === 1) {
      return this.entries[0]!;
    }

    const queryIds = new Set<string>();
    for (const e of this.entries) {
      for (const qid of Object.keys(e.scores.per_query_pass)) {
        queryIds.add(qid);
      }
    }

    const weights = this.entries.map((entry) => {
      let leadCount = 1;
      for (const qid of queryIds) {
        if (entry.scores.per_query_pass[qid]) {
          leadCount += 1;
        }
      }
      return leadCount + entry.scores.macro_pass_rate * 10;
    });

    const totalWeight = weights.reduce((a, b) => a + b, 0);
    let draw = rng() * totalWeight;
    for (let i = 0; i < this.entries.length; i += 1) {
      draw -= weights[i]!;
      if (draw <= 0) {
        return this.entries[i]!;
      }
    }
    return this.entries[this.entries.length - 1]!;
  }

  toJSON(): ParetoEntry[] {
    return this.getFrontier();
  }
}

export interface ThreeTierGateThresholds {
  minErrorFixes?: number;
  minErrorPassDelta?: number;
  maxAllowedRegressions?: number;
  enablePairedGuardRecheck?: boolean;
  maxRecheckGuardFailures?: number;
  minGeneralizationCompliance?: number;
  minGeneralizationMacroPassDelta?: number;
}

/**
 * Execute the 3-tier verification funnel against a candidate mutation:
 * 1) `error_focus`: confirm measurable fixes on the targeted failure subset.
 * 2) `guard_pass`: confirm zero/bounded regressions on historically passing queries.
 * 3) `generalization_val`: evaluate cross-benchmark unseen validation and Pareto criteria.
 */
export async function evaluateThreeTierGates(params: {
  candidate: HarnessCandidate;
  parentEntry: ParetoEntry;
  adapter: BenchmarkEvaluatorAdapter;
  errorFocusQueryIds: Record<string, string[]>;
  guardPassQueryIds: Record<string, string[]>;
  generalizationValQueryIds: Record<string, string[]>;
  outDir: string;
  precomputedStage1?: StageEvalMetrics;
  thresholds?: ThreeTierGateThresholds;
}): Promise<StageGateResult> {
  const th = params.thresholds ?? {};
  const minErrorFixes = th.minErrorFixes ?? 1;
  const minErrorPassDelta = th.minErrorPassDelta ?? 0.01;
  const maxAllowedRegressions = th.maxAllowedRegressions ?? 0;
  const minGenCompliance = th.minGeneralizationCompliance ?? 0.95;
  const minGenPassDelta = th.minGeneralizationMacroPassDelta ?? -0.005;

  // Stage 1: Error Focus Minibatch (reuse Stage-1 screening result when precomputed)
  const stage1 =
    params.precomputedStage1 ??
    (await params.adapter.evaluateSubset({
      candidate: params.candidate,
      stage: "error_focus",
      queryIdsByBenchmark: params.errorFocusQueryIds,
      outDir: path.join(params.outDir, "stage1_error_focus"),
    }));
  const errorFixes = stage1.pass_count;
  if (errorFixes < minErrorFixes || stage1.pass_rate < minErrorPassDelta) {
    return {
      passed: false,
      failed_stage: "error_focus",
      reason: `Stage 1 fast-fail: fixes=${errorFixes} (<${minErrorFixes}) or pass_rate=${stage1.pass_rate}`,
      error_fixes: errorFixes,
      regressions_on_guard: 0,
      stage1,
    };
  }

  // Stage 2: Guard-Pass Anti-Regression Set
  const stage2 = await params.adapter.evaluateSubset({
    candidate: params.candidate,
    stage: "guard_pass",
    queryIdsByBenchmark: params.guardPassQueryIds,
    outDir: path.join(params.outDir, "stage2_guard_pass"),
  });
  const rawRegressions = Math.max(0, stage2.total_evaluated - stage2.pass_count);
  const maxRecheckFailures =
    th.maxRecheckGuardFailures ?? Math.max(2, Math.ceil(stage2.total_evaluated * 0.25));
  let effectiveRegressions = rawRegressions;
  const exemptedFlakyQids: string[] = [];

  if (
    rawRegressions > maxAllowedRegressions &&
    th.enablePairedGuardRecheck &&
    rawRegressions <= maxRecheckFailures
  ) {
    const flaggedByBench: Record<string, string[]> = {};
    for (const [bench, qids] of Object.entries(params.guardPassQueryIds)) {
      const failedQids = qids.filter((qid) => stage2.per_query_pass[qid] === false);
      if (failedQids.length > 0) {
        flaggedByBench[bench] = failedQids;
      }
    }
    const flaggedCount = Object.values(flaggedByBench).reduce((sum, list) => sum + list.length, 0);
    if (flaggedCount > 0) {
      const parentRecheck = await params.adapter.evaluateSubset({
        candidate: params.parentEntry.candidate,
        stage: "guard_pass",
        queryIdsByBenchmark: flaggedByBench,
        outDir: path.join(params.outDir, "stage2_paired_parent_recheck"),
      });
      const confirmedQids: string[] = [];
      for (const qids of Object.values(flaggedByBench)) {
        for (const qid of qids) {
          if (parentRecheck.per_query_pass[qid] === true) {
            confirmedQids.push(qid);
          } else {
            exemptedFlakyQids.push(qid);
          }
        }
      }
      effectiveRegressions = confirmedQids.length;
    }
  }

  if (effectiveRegressions > maxAllowedRegressions) {
    const extraNote =
      exemptedFlakyQids.length > 0
        ? `, raw=${rawRegressions}, exempted=[${exemptedFlakyQids.join(",")}]`
        : "";
    return {
      passed: false,
      failed_stage: "guard_pass",
      reason: `Stage 2 regression rollback: regressions=${effectiveRegressions} (>${maxAllowedRegressions}${extraNote})`,
      error_fixes: errorFixes,
      regressions_on_guard: effectiveRegressions,
      ...(exemptedFlakyQids.length > 0 ? { paired_recheck_exempted_qids: exemptedFlakyQids } : {}),
      stage1,
      stage2,
    };
  }

  // Stage 3: Unseen Cross-Benchmark Generalization Validation
  const stage3 = await params.adapter.evaluateSubset({
    candidate: params.candidate,
    stage: "generalization_val",
    queryIdsByBenchmark: params.generalizationValQueryIds,
    outDir: path.join(params.outDir, "stage3_generalization_val"),
  });
  const scoreVec = buildCandidateScoreVector(stage3);
  const deltaPass = scoreVec.macro_pass_rate - params.parentEntry.scores.macro_pass_rate;
  const effectiveMinCompliance = Math.min(minGenCompliance, params.parentEntry.scores.compliance_rate);
  const recheckTag =
    exemptedFlakyQids.length > 0
      ? `, pairedRecheckExempted=[${exemptedFlakyQids.join(",")}]`
      : "";
  if (stage3.compliance_rate < effectiveMinCompliance - 1e-6 || deltaPass < minGenPassDelta) {
    return {
      passed: false,
      failed_stage: "generalization_val",
      reason: `Stage 3 rejected: compliance=${stage3.compliance_rate}, macro_pass_delta=${deltaPass.toFixed(4)}${recheckTag}`,
      error_fixes: errorFixes,
      regressions_on_guard: effectiveRegressions,
      ...(exemptedFlakyQids.length > 0 ? { paired_recheck_exempted_qids: exemptedFlakyQids } : {}),
      stage1,
      stage2,
      stage3,
    };
  }

  return {
    passed: true,
    reason: `Passed all 3 tiers: errorFixes=${errorFixes}, guardRegressions=${effectiveRegressions}, macroPass=${scoreVec.macro_pass_rate}${recheckTag}`,
    error_fixes: errorFixes,
    regressions_on_guard: effectiveRegressions,
    ...(exemptedFlakyQids.length > 0 ? { paired_recheck_exempted_qids: exemptedFlakyQids } : {}),
    stage1,
    stage2,
    stage3,
  };
}

/**
 * GEPA-inspired System-Aware Pareto Merge: combines complementary component
 * improvements mutated independently across two Pareto-frontier parents.
 * Returns `undefined` when parents do not contribute at least two distinct
 * modified components relative to `seedCandidate`.
 */
export function mergeParetoCandidates(params: {
  parentA: ParetoEntry;
  parentB: ParetoEntry;
  seedCandidate: HarnessCandidate;
  candidateId: string;
}): HarnessCandidate | undefined {
  const { parentA, parentB, seedCandidate, candidateId } = params;
  const mergedComponents: HarnessCandidate["components"] = { ...seedCandidate.components };
  const takenFromA: string[] = [];
  const takenFromB: string[] = [];

  const allKeys = new Set([
    ...Object.keys(parentA.candidate.components),
    ...Object.keys(parentB.candidate.components),
  ]) as Set<keyof HarnessCandidate["components"]>;

  for (const key of allKeys) {
    const baseText = (seedCandidate.components[key] ?? "").trim();
    const textA = (parentA.candidate.components[key] ?? "").trim();
    const textB = (parentB.candidate.components[key] ?? "").trim();
    const modA = textA.length > 0 && textA !== baseText;
    const modB = textB.length > 0 && textB !== baseText;

    if (modA && !modB) {
      mergedComponents[key] = parentA.candidate.components[key];
      takenFromA.push(key);
    } else if (modB && !modA) {
      mergedComponents[key] = parentB.candidate.components[key];
      takenFromB.push(key);
    } else if (modA && modB) {
      const winner =
        parentA.scores.macro_pass_rate >= parentB.scores.macro_pass_rate ? parentA : parentB;
      mergedComponents[key] = winner.candidate.components[key];
      if (winner === parentA) takenFromA.push(key);
      else takenFromB.push(key);
    }
  }

  if (takenFromA.length === 0 || takenFromB.length === 0) {
    return undefined;
  }

  return {
    candidate_id: candidateId,
    parent_id: `${parentA.candidate.candidate_id}+${parentB.candidate.candidate_id}`,
    generation: Math.max(parentA.candidate.generation, parentB.candidate.generation) + 1,
    created_at: new Date().toISOString(),
    rationale: `System-Aware Pareto Merge combining [${takenFromA.join(",")}] from ${parentA.candidate.candidate_id} and [${takenFromB.join(",")}] from ${parentB.candidate.candidate_id}`,
    components: mergedComponents,
  };
}
