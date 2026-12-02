import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { EvaluatedQueryRecord, RecordedQuerySession, RunCheckReport } from "../eval/gates/types.ts";
import { createRetrievalAgentSession } from "../session-runner.ts";
import type { NormalizedCorpusDoc } from "../src/contracts/core-schemas.ts";
import {
  DualLoopHarnessEvolver,
  extractSessionTelemetryHints,
  type HarnessCandidate,
  type ReflectiveProposer,
} from "../src/evolution/index.ts";
import {
  assertUnboundedPrompt,
  boundedSlice,
  type TruncationEvent,
} from "../src/harness/bounded-slice.ts";
import { buildProportionalVerifiedReadExcerpts } from "../src/harness/clean-context-excerpts.ts";
import {
  buildEffectiveHarnessConfig,
  resolveRuntimeEnv,
} from "../src/harness/effective-config.ts";
import {
  buildPromptFingerprintBundle,
  computePromptFingerprint,
  diffPromptFingerprints,
} from "../src/harness/prompt-fingerprint.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test("[Arch-1] boundedSlice enforces maxChars across modes, preserves head+tail, and assertUnboundedPrompt rejects empty prompts", () => {
  const longText = `HEAD_MARKER ${"A".repeat(400)} TAIL_MARKER`;
  const events: TruncationEvent[] = [];

  const tailRes = boundedSlice(longText, {
    maxChars: 140,
    label: "tail_sample",
    mode: "tail_marker",
    onTruncate: (ev) => events.push(ev),
  });
  assert.equal(tailRes.truncated, true);
  assert.ok(tailRes.text.length <= 140);
  assert.match(tailRes.text, /\[TRUNCATED tail_sample: kept \d+\/\d+ chars\]$/);
  assert.ok(tailRes.text.startsWith("HEAD_MARKER "));

  const headTailRes = boundedSlice(longText, {
    maxChars: 180,
    label: "head_tail_sample",
    mode: "head_tail",
    headRatio: 0.7,
    onTruncate: (ev) => events.push(ev),
  });
  assert.equal(headTailRes.truncated, true);
  assert.ok(headTailRes.text.length <= 180);
  assert.ok(headTailRes.text.includes("HEAD_MARKER"));
  assert.ok(headTailRes.text.includes("TAIL_MARKER"));
  assert.match(headTailRes.text, /\[TRUNCATED head_tail_sample: omitted \d+ of \d+ chars\]/);

  const silentRes = boundedSlice(longText, {
    maxChars: 60,
    label: "silent_sample",
    mode: "silent",
    onTruncate: (ev) => events.push(ev),
  });
  assert.equal(silentRes.truncated, true);
  assert.equal(silentRes.text.length, 60);
  assert.ok(!silentRes.text.includes("TRUNCATED"));

  for (const tinyLimit of [0, 3, 12, 47]) {
    const tiny = boundedSlice(longText, { maxChars: tinyLimit, label: "tiny" });
    assert.equal(tiny.truncated, true);
    assert.ok(tiny.text.length <= tinyLimit);
  }

  const exact = boundedSlice("exact", { maxChars: 10, label: "exact" });
  assert.equal(exact.truncated, false);
  assert.equal(exact.droppedChars, 0);
  assert.equal(exact.text, "exact");

  assert.equal(events.length, 3);
  assert.equal(events[0]!.label, "tail_sample");
  assert.equal(events[0]!.original_chars, longText.length);
  assert.equal(events[0]!.original_chars - events[0]!.kept_chars, events[0]!.dropped_chars);

  assert.equal(assertUnboundedPrompt("valid prompt body", "test_prompt", 5), "valid prompt body");
  assert.throws(
    () => assertUnboundedPrompt("   ", "AGENTS.md", 10),
    /\[PromptIntegrityError\] AGENTS\.md/,
  );
});

test("[Arch-2] Prompt SHA-256 fingerprinting is deterministic and pinpoints single-component edits", () => {
  const fpA = computePromptFingerprint("Line 1\nLine 2", "repo_default");
  const fpB = computePromptFingerprint("Line 1\nLine 2", "repo_default");
  assert.equal(fpA.sha256, fpB.sha256);
  assert.equal(fpA.sha256_prefix, fpA.sha256.slice(0, 12));
  assert.equal(fpA.chars, 13);
  assert.equal(fpA.lines, 2);

  const bundle1 = buildPromptFingerprintBundle({
    systemPrompt: { text: "SYS_BASE", source: "repo_default" },
    preDeliveryEvaluator: { text: "PDE_BASE", source: "repo_default" },
    cleanContextFinalizer: { text: "CNF_BASE", source: "repo_default" },
    candidateId: "seed_0",
  });
  const bundle2 = buildPromptFingerprintBundle({
    systemPrompt: { text: "SYS_BASE", source: "repo_default" },
    preDeliveryEvaluator: { text: "PDE_BASE", source: "repo_default" },
    cleanContextFinalizer: { text: "CNF_BASE!", source: "candidate_override" },
    candidateId: "cand_1",
  });

  assert.notEqual(bundle1.bundle_sha256, bundle2.bundle_sha256);
  assert.equal(bundle1.components.system_prompt.sha256, bundle2.components.system_prompt.sha256);
  assert.equal(
    bundle1.components.pre_delivery_evaluator.sha256,
    bundle2.components.pre_delivery_evaluator.sha256,
  );

  const diffs = diffPromptFingerprints(bundle1, bundle2);
  assert.equal(diffs.length, 1);
  assert.equal(diffs[0]!.component, "clean_context_finalizer");
  assert.equal(diffs[0]!.chars_delta, 1);
  assert.equal(diffs[0]!.before_source, "repo_default");
  assert.equal(diffs[0]!.after_source, "candidate_override");
});

test("[Arch-3] resolveRuntimeEnv enforces canonical precedence and never leaks secrets into env or effective_config", () => {
  const resolved = resolveRuntimeEnv(
    {
      AR_AGENT_MODEL: "model-a",
      AR_OPENAI_MODEL: "model-b",
      OPENAI_MODEL: "model-c",
      AR_GLM_MODEL: "model-d",
      AR_ENABLE_CLEAN_FINALIZER: "0",
      AR_SEARCH_ENGINE: "ts",
      AR_HARNESS_CANDIDATE_FILE: "/tmp/secret_path/cand_123.json",
      OPENAI_API_KEY: "sk-super-secret-value-123456",
      TYPESAFE_API_KEY: "jev-secret-value-999999",
      ZHIPU_API_KEY: "zhipu-secret-value-888888",
      AR_GLM_API_KEY: "glm-secret-value-777777",
      DEEPSEEK_API_KEY: "ds-secret-value-666666",
    },
    "/repo/test-root",
  );

  assert.equal(resolved.agentModel, "model-a");
  assert.equal(resolved.judgeModel, "model-b");
  assert.equal(resolved.enableCleanFinalizerEnv, false);
  assert.equal(resolved.searchEngine, "ts");
  assert.equal(resolved.varDir, "/repo/test-root/var");

  const resolvedFallback = resolveRuntimeEnv(
    {
      OPENAI_MODEL: "fallback-openai",
      AR_GLM_MODEL: "fallback-glm",
    },
    "/repo/test-root",
  );
  assert.equal(resolvedFallback.agentModel, "fallback-openai");
  assert.equal(resolvedFallback.enableCleanFinalizerEnv, true);

  const effCfg = buildEffectiveHarnessConfig({
    preset: "PRODUCTION_AUTONOMOUS",
    stagePreset: "V4_SELECTIVE_ENHANCEMENTS",
    lexicalProfile: "adaptive_hybrid",
    agentModel: resolved.agentModel,
    thinkingLevel: resolved.thinkingLevel,
    searchEngine: resolved.searchEngine,
    disableLocalWindow: true,
    inlineSearchPreviewHits: 20,
    readBatchSize: 8,
    compactEveryNTurns: 4,
    enableSlotGraphFsm: false,
    enableJevRerank: true,
    enableSag2: true,
    sag2MaxHops: 1,
    enablePreDeliveryEvaluator: true,
    enableCleanContextFinalizer: resolved.enableCleanFinalizerEnv,
    enableProvenanceGuard: false,
    enableLegacyWrapUpBlock: false,
    answerableOnly: false,
    candidateId: "cand_r1_1",
    candidateFilePath: resolved.harnessCandidateFile,
    prompts: buildPromptFingerprintBundle({
      systemPrompt: { text: "SYS", source: "repo_default" },
      preDeliveryEvaluator: { text: "PDE", source: "repo_default" },
      cleanContextFinalizer: { text: "CNF", source: "candidate_override" },
      candidateId: "cand_r1_1",
    }),
  });

  assert.equal(effCfg.candidate_file_basename, "cand_123.json");
  const serialized = JSON.stringify({ resolved, effCfg });
  assert.ok(!serialized.includes("sk-super-secret"));
  assert.ok(!serialized.includes("jev-secret"));
  assert.ok(!serialized.includes("zhipu-secret"));
  assert.ok(!serialized.includes("glm-secret"));
  assert.ok(!serialized.includes("ds-secret"));
  assert.ok(!JSON.stringify(effCfg).includes("/tmp/secret_path"));
});

test("[Arch-4] End-to-end propagation across session-runner, excerpt truncation telemetry, ASI hints & evolver checkpoints", async () => {
  const prevCandEnv = process.env.AR_HARNESS_CANDIDATE_FILE;
  const tmpDir = makeTempDir("arch4-prop-");
  try {
    // 1) session-runner effectiveConfig & promptFingerprints with AR_HARNESS_CANDIDATE_FILE
    delete process.env.AR_HARNESS_CANDIDATE_FILE;
    const baseSession = await createRetrievalAgentSession({ useAutonomousW14: true, quiet: true });
    try {
      assert.equal(baseSession.effectiveConfig.preset, "PRODUCTION_AUTONOMOUS");
      assert.equal(baseSession.promptFingerprints.components.system_prompt.source, "repo_default");
      assert.ok(baseSession.promptFingerprints.components.system_prompt.chars > 1000);
    } finally {
      baseSession.session.dispose();
      baseSession.runtime.spillDir.cleanup();
    }

    const candFile = path.join(tmpDir, "cand_override.json");
    fs.writeFileSync(
      candFile,
      JSON.stringify({
        candidate_id: "cand_arch_test",
        components: {
          system_prompt: "CUSTOM OVERRIDE SYSTEM PROMPT FOR TEST",
        },
      }),
    );
    process.env.AR_HARNESS_CANDIDATE_FILE = candFile;
    const overrideSession = await createRetrievalAgentSession({ useAutonomousW14: true, quiet: true });
    try {
      assert.equal(overrideSession.effectiveConfig.candidate_id, "cand_arch_test");
      assert.equal(overrideSession.effectiveConfig.candidate_file_basename, "cand_override.json");
      assert.equal(
        overrideSession.promptFingerprints.components.system_prompt.source,
        "candidate_override",
      );
      assert.notEqual(
        overrideSession.promptFingerprints.bundle_sha256,
        baseSession.promptFingerprints.bundle_sha256,
      );
    } finally {
      overrideSession.session.dispose();
      overrideSession.runtime.spillDir.cleanup();
      if (prevCandEnv === undefined) delete process.env.AR_HARNESS_CANDIDATE_FILE;
      else process.env.AR_HARNESS_CANDIDATE_FILE = prevCandEnv;
    }

    // 2) buildProportionalVerifiedReadExcerpts head_tail marker keeps tail clue & logs onTruncate
    const docs: NormalizedCorpusDoc[] = [
      {
        doc_id: "doc_long",
        title: "Long Doc",
        raw_utf8_text: `START_ANCHOR\n${"Middle sentence. ".repeat(200)}\nTAIL_WORKAROUND: sk_poc_helio_dual`,
      },
    ];
    const store = new ByteExactSpatialStore(docs);
    store.readNode({ action: "READ_SECTION_SUBTREE", doc_id: "doc_long" });
    const truncEvents: TruncationEvent[] = [];
    const excerpts = buildProportionalVerifiedReadExcerpts({
      store,
      receipts: store.getIssuedReceipts(),
      assistantText: "",
      totalBudgetChars: 2_000,
      maxPerPrimaryDocChars: 1_200,
      minPerPrimaryDocChars: 600,
      onTruncate: (ev) => truncEvents.push(ev),
    });
    assert.equal(excerpts.length, 1);
    assert.ok(excerpts[0]!.excerpt.includes("sk_poc_helio_dual"));
    assert.match(excerpts[0]!.excerpt, /\[TRUNCATED primary_excerpt:doc_long:/);
    assert.equal(truncEvents.length, 1);
    assert.equal(truncEvents[0]!.label, "primary_excerpt:doc_long");

    // 3) extractSessionTelemetryHints fixes key drift & surfaces truncationEvents
    const mockSession: RecordedQuerySession = {
      schema_version: "1.5.0",
      benchmark_id: "musique",
      corpus_version: "v1",
      stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
      lexical_profile: "adaptive_hybrid",
      snapshot_dir: "/tmp/snap",
      query_id: "q_fail",
      eval_track: "ACCURACY_EXACT",
      question: "test?",
      final_answer_text: "\\boxed{Insufficient evidence}",
      wall_clock_ms: 1000,
      aborted_or_timed_out: false,
      turn_count: 3,
      budget_ledger: {
        max_llm_input_tokens: 100_000,
        used_llm_input_tokens: 1000,
        max_llm_output_tokens: 10_000,
        used_llm_output_tokens: 100,
        max_search_calls: 8,
        used_search_calls: 1,
        max_read_bytes: 100_000,
        used_read_bytes: 500,
        max_jev_calls: 10,
        used_jev_calls: 0,
        max_subagent_spawns: 0,
        used_subagent_spawns: 0,
        max_wall_clock_ms: 60_000,
        elapsed_wall_clock_ms: 1000,
      },
      telemetry: {
        duplicateQueryBlocks: 0,
        budgetBlocks: 0,
        controllerBlocks: 0,
        sandboxReadJailBlocks: 0,
        scopeBlocks: 0,
        schemaOrPairingErrors: 0,
        settleRepairCount: 0,
        compactionEvents: 0,
        reopenedSlotCount: 0,
        cleanFinalizerRejectedGuard: 2,
        queryEntityLedgerCalls: 3,
        truncationEvents: [
          { label: "primary_excerpt:doc_1", original_chars: 9000, kept_chars: 8000, dropped_chars: 1000 },
          { label: "pde_draft", original_chars: 7000, kept_chars: 5900, dropped_chars: 1100 },
        ],
        toolExecutionErrors: [],
        searchTraces: [],
        readTraces: [],
        m3SearchTraces: [],
        llmTokenTurns: [],
      } as RecordedQuerySession["telemetry"] & {
        cleanFinalizerRejectedGuard: number;
        queryEntityLedgerCalls: number;
      },
      issued_receipts: [],
      messages_summary: [],
    };
    const hints = extractSessionTelemetryHints(mockSession);
    assert.ok(hints.includes("clean_finalizer_rejected_guard=2"));
    assert.ok(hints.includes("ledger_calls=3"));
    assert.ok(hints.includes("truncations=2(primary_excerpt:doc_1,pde_draft)"));

    // 4) DualLoopHarnessEvolver writes seed_prompt_fingerprints, effective_config, and round prompt_fingerprints
    const runsDir = path.join(tmpDir, "runs", "agent_w5_adaptive_hybrid_musique");
    const sessDir = path.join(runsDir, "sessions");
    fs.mkdirSync(sessDir, { recursive: true });
    fs.writeFileSync(path.join(sessDir, "q_fail.json"), JSON.stringify(mockSession, null, 2));
    const report: RunCheckReport = {
      ok: true,
      command: "run-check",
      schema_version: "1.5.0",
      run_dir: runsDir,
      benchmark_id: "musique",
      stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
      corpus_version: "v1",
      judge_mode: "offline",
      total_evaluated: 1,
      pass_count: 0,
      pass_rate: 0,
      process_compliance_rate: 1,
      doc_recall_denominator_count: 1,
      mean_evidence_recall_at_k: 0.8,
      mean_nugget_coverage_ratio: 0,
      avg_tokens_per_query: 1000,
      avg_search_calls_per_query: 1,
      avg_read_node_calls_per_query: 1,
      avg_wall_clock_ms: 1000,
      verdict_counts: { PASS: 0, FAIL_TOOL_LOOP: 0, FAIL_TRAJECTORY: 0, FAIL_OUTCOME_GT: 1 },
      funnel_counts: { F4_SYNTHESIS_OMISSION: 1 },
      records: [
        {
          verdict: {
            query_id: "q_fail",
            benchmark_id: "musique",
            stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
            corpus_version: "v1",
            eval_track: "ACCURACY_EXACT",
            overall_verdict: "FAIL_OUTCOME_GT",
            process_compliance_passed: true,
            outcome_quality: {
              passed: false,
              judge_mode: "offline",
              evidence_recall_at_k: 0.8,
              nugget_coverage_ratio: 0,
              exact_match: false,
              token_f1: 0,
            },
            tool_and_loop_telemetry: {
              turn_count: 3,
              bm25_search_calls: 1,
              read_node_calls: 1,
              jev_calls: 0,
              schema_or_pairing_errors: 0,
              violation_reasons: [],
            },
            trajectory_health: {
              funnel_failure_bucket: "F4_SYNTHESIS_OMISSION",
              notes: [],
            },
          },
          benchmark_id: "musique",
          stage_preset: "V4_SELECTIVE_ENHANCEMENTS",
          corpus_version: "v1",
          excluded_from_doc_recall_denominator: false,
          total_llm_tokens: 1000,
          wall_clock_ms: 1000,
        } as unknown as EvaluatedQueryRecord,
      ],
    };
    fs.writeFileSync(path.join(runsDir, "run_check_report.json"), JSON.stringify(report, null, 2));

    const evoOut = path.join(tmpDir, "evo_out");
    const seed: HarnessCandidate = {
      candidate_id: "seed_arch",
      parent_id: null,
      generation: 0,
      created_at: new Date().toISOString(),
      components: {
        system_prompt: "Base system prompt.",
        pre_delivery_evaluator: "Base PDE.",
        clean_context_finalizer: "Base CNF.",
      },
    };
    const proposer: ReflectiveProposer = {
      async proposeMutation(packet) {
        return {
          target_component: packet.target_component,
          diagnosis: "conservative abstention",
          change_summary: "prefer verified partial synthesis over false abstention",
          proposed_text: `${packet.current_component_text}\nCheck verified excerpts before abstaining.`,
        };
      },
    };
    const evolver = new DualLoopHarnessEvolver({
      mode: "dry-run",
      runRoots: [runsDir],
      outDir: evoOut,
      maxRounds: 1,
      errorBatchSize: 1,
      guardBatchSize: 1,
      seedCandidate: seed,
      proposer,
    });
    const evoRes = await evolver.run();
    assert.ok(evoRes.state.seed_prompt_fingerprints);
    assert.equal(evoRes.state.seed_prompt_fingerprints.candidate_id, "seed_arch");
    assert.ok(evoRes.state.effective_config);
    assert.equal(evoRes.state.effective_config.mode, "dry-run");
    assert.equal(evoRes.state.rounds.length, 1);
    assert.ok(evoRes.state.rounds[0]!.prompt_fingerprints);
    assert.notEqual(
      evoRes.state.rounds[0]!.prompt_fingerprints.bundle_sha256,
      evoRes.state.seed_prompt_fingerprints.bundle_sha256,
    );
  } finally {
    if (prevCandEnv === undefined) delete process.env.AR_HARNESS_CANDIDATE_FILE;
    else process.env.AR_HARNESS_CANDIDATE_FILE = prevCandEnv;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
