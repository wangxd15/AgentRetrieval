import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import {
  buildPromptFingerprintBundle,
  type PromptFingerprintBundle,
} from "../harness/prompt-fingerprint.ts";
import {
  buildAttributionReport,
  renderAttributionMarkdown,
} from "./attribution.ts";
import {
  ParetoFrontierPool,
  buildCandidateScoreVector,
  evaluateThreeTierGates,
  mergeParetoCandidates,
  type ThreeTierGateThresholds,
} from "./pareto-gate.ts";
import {
  buildReflectionPacket,
  lintMutationProposal,
} from "./reflector.ts";
import type {
  AttributionReport,
  BenchmarkEvaluatorAdapter,
  EvolutionCampaignState,
  EvolutionRoundRecord,
  FailureClusterSummary,
  HarnessCandidate,
  MutableHarnessComponent,
  ParetoEntry,
  ReflectiveProposer,
  StageEvalMetrics,
} from "./contracts.ts";

export interface DualLoopEvolverConfig {
  mode: "analyze-only" | "dry-run" | "evolve";
  runRoots: string[];
  outDir: string;
  maxRounds: number;
  errorBatchSize: number;
  guardBatchSize: number;
  valBatchSize?: number;
  proposalsPerRound?: number;
  seedCandidate: HarnessCandidate;
  generalizationValQueryIds?: Record<string, string[]>;
  proposer?: ReflectiveProposer;
  adapter?: BenchmarkEvaluatorAdapter;
  thresholds?: ThreeTierGateThresholds;
  enableParetoMerge?: boolean;
  rng?: () => number;
}

export interface DualLoopCampaignResult {
  state: EvolutionCampaignState;
  latest_attribution: AttributionReport;
  attribution_markdown_path: string;
}

function computeCandidatePromptFingerprints(
  candidate: HarnessCandidate,
): PromptFingerprintBundle {
  const sys = candidate.components.system_prompt;
  const pde = candidate.components.pre_delivery_evaluator;
  const cnf = candidate.components.clean_context_finalizer;
  const sourceFor = (val: string | undefined): "repo_default" | "candidate_override" | "missing" =>
    val && val.trim().length > 0
      ? candidate.parent_id === null
        ? "repo_default"
        : "candidate_override"
      : "missing";
  return buildPromptFingerprintBundle({
    systemPrompt: { text: sys, source: sourceFor(sys) },
    preDeliveryEvaluator: { text: pde, source: sourceFor(pde) },
    cleanContextFinalizer: { text: cnf, source: sourceFor(cnf) },
    candidateId: candidate.candidate_id,
  });
}

function summarizeStageFromAttribution(
  stage: StageEvalMetrics["stage"],
  attr: AttributionReport,
): StageEvalMetrics {
  const perBenchPassRate: Record<string, number> = {};
  const perQueryPass: Record<string, boolean> = {};
  let tokSum = 0;
  let wallSum = 0;
  let weightSum = 0;

  for (const [bench, stats] of Object.entries(attr.per_benchmark)) {
    perBenchPassRate[bench] = stats.pass_rate;
    tokSum += stats.avg_tokens_per_query * stats.total_evaluated;
    wallSum += stats.avg_wall_clock_ms * stats.total_evaluated;
    weightSum += stats.total_evaluated;
  }

  for (const run of attr.discovered_runs) {
    try {
      const raw = JSON.parse(fs.readFileSync(run.report_path, "utf-8")) as {
        records?: Array<{ verdict: { query_id: string; overall_verdict: string } }>;
      };
      for (const rec of raw.records ?? []) {
        perQueryPass[rec.verdict.query_id] = rec.verdict.overall_verdict === "PASS";
      }
    } catch {
      // Ignore individual unreadable report during summary aggregation
    }
  }

  const denom = Math.max(1, weightSum);
  return {
    stage,
    total_evaluated: attr.total_evaluated,
    pass_count: attr.total_pass,
    pass_rate: attr.overall_pass_rate,
    compliance_rate: attr.overall_compliance_rate,
    mean_recall: attr.mean_evidence_recall,
    avg_tokens: Number((tokSum / denom).toFixed(1)),
    avg_wall_ms: Number((wallSum / denom).toFixed(1)),
    per_benchmark_pass_rate: perBenchPassRate,
    per_query_pass: perQueryPass,
    attribution: attr,
  };
}

export function discoverSnapshotDirMapFromRuns(
  runs: readonly AttributionReport["discovered_runs"][number][],
): Record<string, string> {
  const out: Record<string, string> = {};
  for (const r of runs) {
    const manifestPath = path.join(r.run_dir, "run_manifest.json");
    if (!fs.existsSync(manifestPath)) continue;
    try {
      const m = JSON.parse(fs.readFileSync(manifestPath, "utf-8")) as { snapshot_dir?: string };
      const snap = m.snapshot_dir?.trim();
      if (snap && !snap.startsWith("<") && fs.existsSync(snap)) {
        out[r.benchmark_id] = snap;
      }
    } catch {
      // Ignore malformed manifest
    }
  }
  return out;
}

/**
 * Create a concrete subprocess evaluator adapter wrapping `scripts/run-benchmark-eval.ts`.
 * Passes candidate overrides via `AR_HARNESS_CANDIDATE_FILE` and restricts
 * execution strictly to `queryIdsByBenchmark`.
 */
export function createSubprocessEvalAdapter(opts: {
  agentRootDir: string;
  lexicalProfile?: string;
  split?: string;
  concurrency?: number;
  wallClockMs?: number;
  thinkingLevel?: string;
  enableJevRerank?: boolean;
  snapshotDirMap?: Record<string, string>;
  baselineRunRoots?: readonly string[];
  answerableOnly?: boolean;
}): BenchmarkEvaluatorAdapter {
  const agentRoot = path.resolve(opts.agentRootDir);
  const resolvedSnapMap: Record<string, string> = {
    ...(opts.baselineRunRoots && opts.baselineRunRoots.length > 0
      ? discoverSnapshotDirMapFromRuns(buildAttributionReport(opts.baselineRunRoots).discovered_runs)
      : {}),
    ...(opts.snapshotDirMap ?? {}),
  };
  return {
    async evaluateSubset(params): Promise<StageEvalMetrics> {
      const benchmarks = Object.keys(params.queryIdsByBenchmark).filter(
        (b) => (params.queryIdsByBenchmark[b]?.length ?? 0) > 0,
      );
      if (benchmarks.length === 0) {
        return {
          stage: params.stage,
          total_evaluated: 0,
          pass_count: 0,
          pass_rate: 0,
          compliance_rate: 1,
          mean_recall: 1,
          avg_tokens: 0,
          avg_wall_ms: 0,
          per_benchmark_pass_rate: {},
          per_query_pass: {},
        };
      }

      fs.mkdirSync(params.outDir, { recursive: true });
      const qidFile = path.join(params.outDir, "query_ids.json");
      const candFile = path.join(params.outDir, "candidate.json");
      fs.writeFileSync(qidFile, JSON.stringify(params.queryIdsByBenchmark, null, 2));
      fs.writeFileSync(candFile, JSON.stringify(params.candidate, null, 2));

      const args = [
        "--experimental-strip-types",
        "scripts/run-benchmark-eval.ts",
        "--mode",
        "agent",
        "--benchmarks",
        benchmarks.join(","),
        "--lexical-profile",
        opts.lexicalProfile ?? "adaptive_hybrid",
        "--split",
        opts.split ?? "all",
        "--resume",
        "--concurrency",
        String(opts.concurrency ?? 4),
        "--wall-clock-ms",
        String(opts.wallClockMs ?? 300_000),
        "--thinking-level",
        opts.thinkingLevel ?? "medium",
        ...(opts.enableJevRerank !== false ? ["--enable-jev-rerank"] : ["--disable-jev-rerank"]),
        "--query-ids-file",
        qidFile,
        "--out-root",
        params.outDir,
      ];
      if (opts.answerableOnly) {
        args.push("--answerable-only");
      }
      if (Object.keys(resolvedSnapMap).length > 0) {
        const snapArg = Object.entries(resolvedSnapMap)
          .filter(([b]) => benchmarks.includes(b))
          .map(([b, dir]) => `${b}=${dir}`)
          .join(",");
        if (snapArg) {
          args.push("--snapshot-dir-map", snapArg);
        }
      }

      await new Promise<void>((resolve, reject) => {
        const child = spawn("./scripts/with-node.sh", ["node", ...args], {
          cwd: agentRoot,
          env: {
            ...process.env,
            AR_HARNESS_CANDIDATE_FILE: candFile,
          },
          stdio: "inherit",
        });
        child.on("error", reject);
        child.on("close", (code) => {
          if (code === 0) resolve();
          else reject(new Error(`run-benchmark-eval exited with code ${code}`));
        });
      });

      const attr = buildAttributionReport([params.outDir]);
      return summarizeStageFromAttribution(params.stage, attr);
    },
  };
}

/**
 * Resumable Dual-Loop Reflective Harness Evolution controller.
 */
export class DualLoopHarnessEvolver {
  private readonly cfg: DualLoopEvolverConfig;

  constructor(config: DualLoopEvolverConfig) {
    this.cfg = config;
  }

  private statePath(): string {
    return path.join(this.cfg.outDir, "evolution_state.json");
  }

  private ledgerPath(): string {
    return path.join(this.cfg.outDir, "evolution_ledger.jsonl");
  }

  private saveState(state: EvolutionCampaignState): void {
    state.updated_at = new Date().toISOString();
    fs.writeFileSync(this.statePath(), JSON.stringify(state, null, 2));
  }

  private saveCandidate(candidate: HarnessCandidate): void {
    const candDir = path.join(this.cfg.outDir, "candidates");
    fs.mkdirSync(candDir, { recursive: true });
    fs.writeFileSync(path.join(candDir, `${candidate.candidate_id}.json`), JSON.stringify(candidate, null, 2));
  }

  private pickTargetClusterAndComponent(
    attr: AttributionReport,
    roundIdx: number,
  ): { cluster: FailureClusterSummary; component: MutableHarnessComponent } | undefined {
    const actionable = attr.prioritized_clusters.filter((c) => c.actionable_for_harness && c.count > 0);
    const pool = actionable.length > 0 ? actionable : attr.prioritized_clusters.filter((c) => c.count > 0);
    if (pool.length === 0) return undefined;
    const cluster = pool[roundIdx % pool.length]!;
    const component = cluster.recommended_components[0] ?? "system_prompt";
    return { cluster, component };
  }

  async run(): Promise<DualLoopCampaignResult> {
    fs.mkdirSync(this.cfg.outDir, { recursive: true });

    let latestAttr = buildAttributionReport(this.cfg.runRoots, {
      errorBatchSize: this.cfg.errorBatchSize,
      guardBatchSize: this.cfg.guardBatchSize,
      valBatchSize: this.cfg.valBatchSize ?? this.cfg.guardBatchSize,
    });
    const attrMdPath = path.join(this.cfg.outDir, "attribution_latest.md");
    fs.writeFileSync(attrMdPath, renderAttributionMarkdown(latestAttr));
    fs.writeFileSync(
      path.join(this.cfg.outDir, "attribution_latest.json"),
      JSON.stringify(latestAttr, null, 2),
    );

    let state: EvolutionCampaignState;
    if (fs.existsSync(this.statePath())) {
      state = JSON.parse(fs.readFileSync(this.statePath(), "utf-8")) as EvolutionCampaignState;
    } else {
      const useCalibratedGenValSeed =
        !this.cfg.generalizationValQueryIds &&
        latestAttr.generalization_val_baseline_metrics &&
        latestAttr.generalization_val_baseline_metrics.total_evaluated > 0;
      const seedMetrics = useCalibratedGenValSeed
        ? latestAttr.generalization_val_baseline_metrics!
        : summarizeStageFromAttribution("generalization_val", latestAttr);
      const seedEntry: ParetoEntry = {
        candidate: this.cfg.seedCandidate,
        scores: buildCandidateScoreVector(seedMetrics),
        admitted_at_round: 0,
      };
      this.saveCandidate(this.cfg.seedCandidate);
      const seedPrompts = computeCandidatePromptFingerprints(this.cfg.seedCandidate);
      state = {
        schema_version: "1.0.0",
        mode: this.cfg.mode,
        started_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
        current_round: 0,
        seed_prompt_fingerprints: seedPrompts,
        effective_config: {
          mode: this.cfg.mode,
          max_rounds: this.cfg.maxRounds,
          error_batch_size: this.cfg.errorBatchSize,
          guard_batch_size: this.cfg.guardBatchSize,
          val_batch_size: this.cfg.valBatchSize ?? this.cfg.guardBatchSize,
          proposals_per_round: this.cfg.proposalsPerRound ?? 1,
          enable_pareto_merge: Boolean(this.cfg.enableParetoMerge),
          thresholds: this.cfg.thresholds ?? {},
          run_roots_count: this.cfg.runRoots.length,
        },
        frontier: [seedEntry],
        rounds: [],
      };
      this.saveState(state);
    }

    if (this.cfg.mode === "analyze-only") {
      return {
        state,
        latest_attribution: latestAttr,
        attribution_markdown_path: attrMdPath,
      };
    }

    const frontierPool = new ParetoFrontierPool(state.frontier);
    const rejectedHistory: Array<{ reason: string; change_summary: string }> = [];

    for (let round = state.current_round + 1; round <= this.cfg.maxRounds; round += 1) {
      const parentEntry = frontierPool.selectParent(this.cfg.rng);
      const target = this.pickTargetClusterAndComponent(latestAttr, round - 1);
      if (!target) {
        break;
      }

      if (!this.cfg.proposer) {
        throw new Error(`ReflectiveProposer is required for mode=${this.cfg.mode}`);
      }

      const proposalsPerRound = Math.max(1, this.cfg.proposalsPerRound ?? 1);
      const diagnosticIds = target.cluster.representative_traces.map((t) => t.query_id);

      let chosenProposal:
        | {
            candidate: HarnessCandidate;
            lintResult: ReturnType<typeof lintMutationProposal>;
            changeSummary: string;
            precomputedStage1?: StageEvalMetrics;
          }
        | undefined;

      if (this.cfg.mode === "evolve" && proposalsPerRound > 1) {
        if (!this.cfg.adapter) {
          throw new Error("BenchmarkEvaluatorAdapter is required for mode=evolve");
        }
        const roundExploreNotes: Array<{ reason: string; change_summary: string }> = [];
        const screened: Array<{
          k: number;
          candidate: HarnessCandidate;
          lintResult: ReturnType<typeof lintMutationProposal>;
          changeSummary: string;
          stage1: StageEvalMetrics;
        }> = [];
        let lastFailed:
          | {
              candidate: HarnessCandidate;
              lintResult: ReturnType<typeof lintMutationProposal>;
              changeSummary: string;
            }
          | undefined;

        for (let k = 1; k <= proposalsPerRound; k += 1) {
          const packet = buildReflectionPacket({
            candidate: parentEntry.candidate,
            cluster: target.cluster,
            targetComponent: target.component,
            previousFailedAttempts: [...rejectedHistory.slice(-4), ...roundExploreNotes],
          });
          const proposal = await this.cfg.proposer.proposeMutation(packet);
          const lintResult = lintMutationProposal(proposal, {
            currentText: packet.current_component_text,
            diagnosticQueryIds: diagnosticIds,
          });
          const candK: HarnessCandidate = {
            candidate_id: `cand_r${round}_${parentEntry.candidate.generation + 1}_k${k}`,
            parent_id: parentEntry.candidate.candidate_id,
            generation: parentEntry.candidate.generation + 1,
            created_at: new Date().toISOString(),
            rationale: proposal.change_summary,
            components: {
              ...parentEntry.candidate.components,
              [target.component]: proposal.proposed_text,
            },
          };
          this.saveCandidate(candK);

          if (!lintResult.ok) {
            rejectedHistory.push({
              reason: `LINT:${lintResult.reasons.join(",")}`,
              change_summary: proposal.change_summary,
            });
            lastFailed = { candidate: candK, lintResult, changeSummary: proposal.change_summary };
            continue;
          }

          const stage1 = await this.cfg.adapter.evaluateSubset({
            candidate: candK,
            stage: "error_focus",
            queryIdsByBenchmark: latestAttr.error_focus_query_ids_by_benchmark,
            outDir: path.join(this.cfg.outDir, `round_${round}_screen_k${k}`, "stage1_error_focus"),
          });
          screened.push({
            k,
            candidate: candK,
            lintResult,
            changeSummary: proposal.change_summary,
            stage1,
          });
          roundExploreNotes.push({
            reason: `DIVERSITY_EXPLORE(k=${k},stage1=${stage1.pass_count}/${stage1.total_evaluated}): propose a distinct complementary angle`,
            change_summary: proposal.change_summary,
          });
        }

        if (screened.length > 0) {
          screened.sort(
            (a, b) =>
              b.stage1.pass_count - a.stage1.pass_count ||
              b.stage1.pass_rate - a.stage1.pass_rate ||
              a.stage1.avg_tokens - b.stage1.avg_tokens,
          );
          const winner = screened[0]!;
          const screenSummary = screened
            .map((s) => `k${s.k}:${s.stage1.pass_count}/${s.stage1.total_evaluated}`)
            .join(",");
          winner.candidate.rationale = `${winner.changeSummary} [Best-of-${proposalsPerRound} screen: ${screenSummary}]`.trim();
          this.saveCandidate(winner.candidate);
          chosenProposal = {
            candidate: winner.candidate,
            lintResult: winner.lintResult,
            changeSummary: winner.changeSummary,
            precomputedStage1: winner.stage1,
          };
        } else if (lastFailed) {
          chosenProposal = lastFailed;
        } else {
          break;
        }
      } else {
        const packet = buildReflectionPacket({
          candidate: parentEntry.candidate,
          cluster: target.cluster,
          targetComponent: target.component,
          previousFailedAttempts: rejectedHistory.slice(-5),
        });
        const proposal = await this.cfg.proposer.proposeMutation(packet);
        const lintResult = lintMutationProposal(proposal, {
          currentText: packet.current_component_text,
          diagnosticQueryIds: diagnosticIds,
        });
        const singleCand: HarnessCandidate = {
          candidate_id: `cand_r${round}_${parentEntry.candidate.generation + 1}`,
          parent_id: parentEntry.candidate.candidate_id,
          generation: parentEntry.candidate.generation + 1,
          created_at: new Date().toISOString(),
          rationale: proposal.change_summary,
          components: {
            ...parentEntry.candidate.components,
            [target.component]: proposal.proposed_text,
          },
        };
        this.saveCandidate(singleCand);
        chosenProposal = {
          candidate: singleCand,
          lintResult,
          changeSummary: proposal.change_summary,
        };
      }

      const { candidate: nextCandidate, lintResult, changeSummary, precomputedStage1 } = chosenProposal;

      let gateResult;
      let admitted = false;

      if (!lintResult.ok) {
        if (proposalsPerRound === 1) {
          rejectedHistory.push({
            reason: `LINT:${lintResult.reasons.join(",")}`,
            change_summary: changeSummary,
          });
        }
      } else if (this.cfg.mode === "evolve") {
        if (!this.cfg.adapter) {
          throw new Error("BenchmarkEvaluatorAdapter is required for mode=evolve");
        }
        const roundDir = path.join(this.cfg.outDir, `round_${round}_${nextCandidate.candidate_id}`);
        const defaultGenVal =
          latestAttr.generalization_val_query_ids_by_benchmark &&
          Object.keys(latestAttr.generalization_val_query_ids_by_benchmark).length > 0
            ? latestAttr.generalization_val_query_ids_by_benchmark
            : latestAttr.guard_pass_query_ids_by_benchmark;
        gateResult = await evaluateThreeTierGates({
          candidate: nextCandidate,
          parentEntry,
          adapter: this.cfg.adapter,
          errorFocusQueryIds: latestAttr.error_focus_query_ids_by_benchmark,
          guardPassQueryIds: latestAttr.guard_pass_query_ids_by_benchmark,
          generalizationValQueryIds: this.cfg.generalizationValQueryIds ?? defaultGenVal,
          outDir: roundDir,
          ...(precomputedStage1 ? { precomputedStage1 } : {}),
          thresholds: this.cfg.thresholds,
        });
        if (gateResult.passed && gateResult.stage3) {
          admitted = frontierPool.addEntry({
            candidate: nextCandidate,
            scores: buildCandidateScoreVector(gateResult.stage3),
            admitted_at_round: round,
          });
          // Optional GEPA-inspired System-Aware Pareto Merge across 2 complementary frontier specialists
          if (admitted && this.cfg.enableParetoMerge) {
            const peers = frontierPool.getFrontier().filter(
              (p) => p.candidate.candidate_id !== nextCandidate.candidate_id && p.admitted_at_round > 0,
            );
            for (const peer of peers) {
              const merged = mergeParetoCandidates({
                parentA: {
                  candidate: nextCandidate,
                  scores: buildCandidateScoreVector(gateResult.stage3),
                  admitted_at_round: round,
                },
                parentB: peer,
                seedCandidate: this.cfg.seedCandidate,
                candidateId: `cand_r${round}_merge_${peer.candidate.candidate_id}`,
              });
              if (!merged) continue;
              this.saveCandidate(merged);
              const mergeGate = await evaluateThreeTierGates({
                candidate: merged,
                parentEntry: {
                  candidate: nextCandidate,
                  scores: buildCandidateScoreVector(gateResult.stage3),
                  admitted_at_round: round,
                },
                adapter: this.cfg.adapter,
                errorFocusQueryIds: latestAttr.error_focus_query_ids_by_benchmark,
                guardPassQueryIds: latestAttr.guard_pass_query_ids_by_benchmark,
                generalizationValQueryIds: this.cfg.generalizationValQueryIds ?? defaultGenVal,
                outDir: path.join(this.cfg.outDir, `round_${round}_merge`),
                thresholds: this.cfg.thresholds,
              });
              if (mergeGate.passed && mergeGate.stage3) {
                frontierPool.addEntry({
                  candidate: merged,
                  scores: buildCandidateScoreVector(mergeGate.stage3),
                  admitted_at_round: round,
                });
              }
              break;
            }
          }
        } else {
          rejectedHistory.push({
            reason: gateResult.reason,
            change_summary: changeSummary,
          });
        }
      }

      const roundRecord: EvolutionRoundRecord = {
        round,
        parent_candidate_id: parentEntry.candidate.candidate_id,
        candidate_id: nextCandidate.candidate_id,
        cluster_key: target.cluster.cluster_key,
        target_component: target.component,
        lint_result: lintResult,
        ...(gateResult ? { gate_result: gateResult } : {}),
        prompt_fingerprints: computeCandidatePromptFingerprints(nextCandidate),
        admitted_to_pareto: admitted,
        timestamp: new Date().toISOString(),
      };
      state.rounds.push(roundRecord);
      state.current_round = round;
      state.frontier = frontierPool.toJSON();
      this.saveState(state);
      fs.appendFileSync(this.ledgerPath(), JSON.stringify(roundRecord) + "\n");
    }

    return {
      state,
      latest_attribution: latestAttr,
      attribution_markdown_path: attrMdPath,
    };
  }
}
