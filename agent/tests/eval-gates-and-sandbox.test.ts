import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { enforceSandboxReadJail } from "../.pi/extensions/retrieval-harness.ts";
import { createRetrievalAgentSession } from "../session-runner.ts";
import { createDefaultBudgetLedger, type NormalizedCorpusDoc, type NormalizedEvalQuery } from "../src/contracts/core-schemas.ts";
import { ByteExactSpatialStore } from "../src/storage/byte-tree-store.ts";
import { buildSpatialSnapshotFromJsonl } from "../src/storage/sqlite-spatial-snapshot.ts";
import { DEFAULT_MINI_CORPUS_DOCS } from "../src/fixtures/default-mini-corpus.ts";
import {
  decomposeReferenceAnswerIntoNuggets,
  evaluateFullQueryVerdict,
} from "../eval/gates/a-gt-and-boolean-judge-gate.ts";
import { evaluateTrajectoryAndReceiptGate } from "../eval/gates/b-trajectory-and-receipt-gate.ts";
import { evaluateToolAndLoopGate } from "../eval/gates/c-tool-and-loop-gate.ts";
import { executeRatchetVerifyAll, executeRunCheck } from "../eval/gates/runner.ts";
import type { RatchetCaseFile, RecordedQuerySession, RunManifest } from "../eval/gates/types.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const SKELETON_ROOT = resolve(__dirname, "..");

function makeBaseSession(overrides: Partial<RecordedQuerySession> = {}): RecordedQuerySession {
  const budget = createDefaultBudgetLedger({
    used_search_calls: 1,
    used_read_bytes: 256,
    used_jev_calls: 0,
  });
  return {
    schema_version: "1.5.0",
    benchmark_id: "musique",
    corpus_version: "snap_test_001",
    stage_preset: "V1_MVP_SKILL",
    lexical_profile: "statistical_bm25_v1",
    snapshot_dir: "/tmp/nonexistent-snapshot",
    query_id: "q_test_1",
    eval_track: "ACCURACY_EXACT",
    question: "Where was Project Orin gateway migrated?",
    final_answer_text: "\\boxed{Rio Linda}",
    wall_clock_ms: 1200,
    aborted_or_timed_out: false,
    turn_count: 2,
    budget_ledger: budget,
    telemetry: {
      duplicateQueryBlocks: 0,
      budgetBlocks: 0,
      controllerBlocks: 0,
      sandboxReadJailBlocks: 0,
      scopeBlocks: 0,
      schemaOrPairingErrors: 0,
      settleRepairCount: 0,
      compactionEvents: 0,
      toolExecutionErrors: [],
      searchTraces: [
        {
          turn_index: 1,
          reason: "initial search",
          sub_queries: [{ qi_id: "q0", target_slot_id: "?ans", qi_text: "Rio Linda" }],
          hit_doc_ids: ["doc_gold_1", "doc_gold_2"],
          hit_chunk_ids: ["doc_gold_1::sec_0::c_0"],
          retrieved_count: 2,
          jev_reranked: true,
          total_candidates: 4,
          layer2_hits: 0,
          timing_ms: 22,
        },
      ],
      readTraces: [
        {
          turn_index: 2,
          action: "READ_CHUNK",
          doc_id: "doc_gold_1",
          chunk_id: "doc_gold_1::sec_0::c_0",
          section_id: "doc_gold_1::sec_0",
          receipt_id: "rcpt_aabbccddeeff",
          bytes_read: 256,
          found: true,
        },
        {
          turn_index: 2,
          action: "READ_CHUNK",
          doc_id: "doc_gold_2",
          chunk_id: "doc_gold_2::sec_0::c_0",
          section_id: "doc_gold_2::sec_0",
          receipt_id: "rcpt_112233445566",
          bytes_read: 256,
          found: true,
        },
      ],
      m3SearchTraces: [],
      llmTokenTurns: [{ turn_index: 1, input: 900, output: 120, cache_read: 0, cache_write: 0, total_tokens: 1020 }],
    },
    issued_receipts: [
      {
        receipt_id: "rcpt_aabbccddeeff",
        corpus_version: "snap_test_001",
        doc_id: "doc_gold_1",
        doc_version: "v1",
        section_id: "doc_gold_1::sec_0",
        read_scope: "CHUNK",
        actual_read_ranges: [[0, 256]],
        unread_child_section_ids: [],
        is_truncated: false,
        sha256_prefix: "deadbeef0123",
      },
      {
        receipt_id: "rcpt_112233445566",
        corpus_version: "snap_test_001",
        doc_id: "doc_gold_2",
        doc_version: "v1",
        section_id: "doc_gold_2::sec_0",
        read_scope: "CHUNK",
        actual_read_ranges: [[0, 256]],
        unread_child_section_ids: [],
        is_truncated: false,
        sha256_prefix: "beefdead4567",
      },
    ],
    messages_summary: [
      {
        role: "assistant",
        toolCalls: [{ id: "tc_1", name: "bm25_search" }],
      },
      {
        role: "toolResult",
        toolResult: {
          toolCallId: "tc_1",
          toolName: "bm25_search",
          isError: false,
          retrievedDocids: ["doc_gold_1", "doc_gold_2"],
          receiptIds: [],
        },
      },
      {
        role: "assistant",
        toolCalls: [{ id: "tc_2", name: "read_node", docId: "doc_gold_1", action: "READ_CHUNK" }],
      },
      {
        role: "toolResult",
        toolResult: {
          toolCallId: "tc_2",
          toolName: "read_node",
          isError: false,
          retrievedDocids: ["doc_gold_1"],
          receiptIds: ["rcpt_aabbccddeeff"],
        },
      },
    ],
    ...overrides,
  };
}

test("[M6] enforceSandboxReadJail blocks traversal, host secrets, and symlink escapes while allowing staged skills", () => {
  const sandbox = mkdtempSync(join(tmpdir(), "ws_task_jail_"));
  const outsideDir = mkdtempSync(join(tmpdir(), "host_secret_outside_"));
  try {
    mkdirSync(join(sandbox, ".pi/skills/retrieval-decomposition"), { recursive: true });
    mkdirSync(join(sandbox, ".spill"), { recursive: true });
    writeFileSync(join(sandbox, "AGENTS.md"), "# agents", "utf-8");
    writeFileSync(join(sandbox, ".pi/skills/retrieval-decomposition/SKILL.md"), "# skill", "utf-8");
    writeFileSync(join(outsideDir, "secret.txt"), "topsecret", "utf-8");
    symlinkSync(join(outsideDir, "secret.txt"), join(sandbox, "escape_link.txt"));

    assert.equal(
      enforceSandboxReadJail(".pi/skills/retrieval-decomposition/SKILL.md", sandbox).allowed,
      true,
    );
    assert.equal(enforceSandboxReadJail("AGENTS.md", sandbox).allowed, true);
    assert.equal(enforceSandboxReadJail(".spill/search.json", sandbox).allowed, true);

    assert.equal(enforceSandboxReadJail("../etc/passwd", sandbox).allowed, false);
    assert.equal(enforceSandboxReadJail("/etc/passwd", sandbox).allowed, false);
    assert.equal(enforceSandboxReadJail("/proc/self/environ", sandbox).allowed, false);
    assert.equal(enforceSandboxReadJail("secrets/api_key.txt", sandbox).allowed, false);
    assert.equal(enforceSandboxReadJail("escape_link.txt", sandbox).allowed, false);
    assert.equal(
      enforceSandboxReadJail(`${import.meta.dirname}/../../README.md`, sandbox).allowed,
      false,
    );
  } finally {
    rmSync(sandbox, { recursive: true, force: true });
    rmSync(outsideDir, { recursive: true, force: true });
  }
});

test("[M6] blindSandboxMode stages neutral workspace skills without host paths and enforces implicitDocIdScope", async () => {
  const store = new ByteExactSpatialStore(DEFAULT_MINI_CORPUS_DOCS);
  const firstDoc = DEFAULT_MINI_CORPUS_DOCS[0]!;
  const secondDoc = DEFAULT_MINI_CORPUS_DOCS[1]!;

  const v0 = await createRetrievalAgentSession({
    stage: "V0_BARE_TOOLS",
    blindSandboxMode: true,
    quiet: true,
    store,
  });
  try {
    assert.equal(v0.loadedSkills.length, 0);
    assert.ok(v0.sandboxDir);
    assert.equal(v0.runtime.spillDir.rootDir.startsWith(v0.sandboxDir), true);
  } finally {
    v0.session.dispose();
    if (v0.sandboxDir) rmSync(v0.sandboxDir, { recursive: true, force: true });
  }

  const v1 = await createRetrievalAgentSession({
    stage: "V1_MVP_SKILL",
    blindSandboxMode: true,
    implicitDocIdScope: [firstDoc.doc_id],
    quiet: true,
    store,
  });
  try {
    assert.equal(v1.loadedSkills.length, 0);
    assert.ok(v1.sandboxDir);
    assert.equal(v1.sandboxDir.includes("AgentRetrival"), false);

    // Search is scoped strictly to firstDoc
    const res = await v1.runtime.backend.executeMultiConditionSearch({
      reason: "test implicit scope",
      sub_queries: [
        {
          qi_id: "q0",
          target_slot_id: "?s",
          qi_text: "Orin",
          conditions: [
            {
              condition_id: "c0",
              strictness_tier: "MODERATE",
              lexical_chunk_query: "Orin Plan",
            },
          ],
          top_k_per_condition: 10,
        },
      ],
    });
    assert.equal(
      res.hits.every((h) => h.doc_id === firstDoc.doc_id),
      true,
    );
    assert.equal(res.hits.some((h) => h.doc_id === secondDoc.doc_id), false);
  } finally {
    v1.session.dispose();
    if (v1.sandboxDir) rmSync(v1.sandboxDir, { recursive: true, force: true });
  }
});

test("[M6] Gate (c) catches unpaired tool calls, sandbox jail violations, and ungrounded zero-search guesses", () => {
  const unpaired = makeBaseSession({
    messages_summary: [{ role: "assistant", toolCalls: [{ id: "tc_dangling", name: "bm25_search" }] }],
  });
  const resUnpaired = evaluateToolAndLoopGate(unpaired);
  assert.equal(resUnpaired.passed, false);
  assert.equal(resUnpaired.schema_or_pairing_errors, 1);

  const jailed = makeBaseSession();
  jailed.telemetry.sandboxReadJailBlocks = 1;
  const resJailed = evaluateToolAndLoopGate(jailed);
  assert.equal(resJailed.passed, false);
  assert.match(resJailed.violation_reasons.join("|"), /SANDBOX_READ_JAIL_VIOLATION/);

  const zeroSearch = makeBaseSession({
    telemetry: {
      ...makeBaseSession().telemetry,
      searchTraces: [],
      readTraces: [],
    },
  });
  const resZero = evaluateToolAndLoopGate(zeroSearch);
  assert.equal(resZero.passed, false);
  assert.match(resZero.violation_reasons.join("|"), /ZERO_RETRIEVAL_CALLS_UNGROUNDED_GUESS/);
});

test("[M6] Gate (b) catches forged receipts & unseen doc citations across stages, and strict byte ranges in V3+", () => {
  const forged = makeBaseSession({
    final_answer_text: "Confirmed in [rcpt_999999999999]. Answer: \\boxed{Rio Linda}",
  });
  const gForged = evaluateTrajectoryAndReceiptGate(forged);
  assert.equal(gForged.passed, false);
  assert.equal(gForged.all_cited_receipts_verified, false);

  const unseenDoc = makeBaseSession({
    final_answer_text: "See [DOC_HALLUCINATED:DOC_HALLUCINATED::sec_0:DOC_HALLUCINATED::sec_0::c_0@0-120].",
  });
  const gUnseen = evaluateTrajectoryAndReceiptGate(unseenDoc);
  assert.equal(gUnseen.passed, false);
  assert.equal(gUnseen.all_cited_receipts_verified, false);

  // V1 minor offset mismatch inside a genuinely discovered doc passes Gate (b), while V3+ blocks it
  const offsetMismatchV1 = makeBaseSession({
    stage_preset: "V1_MVP_SKILL",
    final_answer_text: "Based on [doc_gold_1:doc_gold_1::sec_0:doc_gold_1::sec_0::c_0@100-400]: \\boxed{Rio Linda}",
  });
  assert.equal(evaluateTrajectoryAndReceiptGate(offsetMismatchV1).passed, true);

  const offsetMismatchV3 = makeBaseSession({
    ...offsetMismatchV1,
    stage_preset: "V3_PLUS_VERIFIER",
  });
  assert.equal(evaluateTrajectoryAndReceiptGate(offsetMismatchV3).passed, false);
});

test("[M6] Gate (a) offline evaluation covers LongMemEval, MuSiQue, EnterpriseRAG |G_q|=0 exclusion, WixQA, and [F1]~[F5]", async () => {
  // 1. LongMemEval ordered match
  const lmeOrderedQ: NormalizedEvalQuery = {
    benchmark_id: "longmemeval_s",
    split: "dev",
    query_id: "lme_1",
    question: "Order?",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["Reports;Problems"],
    gold_evidence: [],
    gold_nuggets: ["norm_phrase_set_match_ordered|lower=true|normalize_hyphen=true|strip_punct=true|separators=;|require_non_empty=true"],
  };
  const lmePass = await evaluateFullQueryVerdict({
    session: makeBaseSession({
      benchmark_id: "longmemeval_s",
      query_id: "lme_1",
      eval_track: "HYBRID",
      final_answer_text: "The two modules in order are \\boxed{Reports; Problems}.",
    }),
    query: lmeOrderedQ,
    judgeMode: "offline",
  });
  assert.equal(lmePass.verdict.overall_verdict, "PASS");
  assert.equal(lmePass.excluded_from_doc_recall_denominator, true);

  const lmeSwapped = await evaluateFullQueryVerdict({
    session: makeBaseSession({
      benchmark_id: "longmemeval_s",
      query_id: "lme_1",
      eval_track: "HYBRID",
      final_answer_text: "\\boxed{Problems; Reports}",
    }),
    query: lmeOrderedQ,
    judgeMode: "offline",
  });
  assert.equal(lmeSwapped.verdict.overall_verdict, "FAIL_OUTCOME_GT");

  // 2. LongMemEval mc_choice_match
  const lmeMcQ: NormalizedEvalQuery = {
    benchmark_id: "longmemeval_s",
    split: "dev",
    query_id: "lme_mc",
    question: "Pick G",
    eval_track: "HYBRID",
    is_unanswerable: false,
    gold_answers: ["G"],
    gold_evidence: [],
    gold_nuggets: ["mc_choice_match|require_non_empty=true"],
  };
  const lmeMcPass = await evaluateFullQueryVerdict({
    session: makeBaseSession({
      benchmark_id: "longmemeval_s",
      query_id: "lme_mc",
      eval_track: "HYBRID",
      final_answer_text: "\\boxed{G}",
    }),
    query: lmeMcQ,
    judgeMode: "offline",
  });
  assert.equal(lmeMcPass.verdict.overall_verdict, "PASS");

  // 3. EnterpriseRAG-Bench unanswerable (|G_q|=0)
  const eragUnans: NormalizedEvalQuery = {
    benchmark_id: "enterpriserag_bench",
    split: "dev",
    query_id: "erag_unans",
    question: "Per-request CO2e invoice field?",
    eval_track: "HYBRID",
    is_unanswerable: true,
    gold_answers: [],
    gold_evidence: [],
    gold_nuggets: ["Must state not found."],
  };
  const eragAbstain = await evaluateFullQueryVerdict({
    session: makeBaseSession({
      benchmark_id: "enterpriserag_bench",
      query_id: "erag_unans",
      eval_track: "HYBRID",
      final_answer_text: "The available documents do not mention per-request CO2e invoicing; this request cannot be answered from the provided corpus.",
    }),
    query: eragUnans,
    judgeMode: "offline",
  });
  assert.equal(eragAbstain.verdict.overall_verdict, "PASS");
  assert.equal(eragAbstain.excluded_from_doc_recall_denominator, true);

  // 4. [F1] Lexical Miss vs [F2] Bridge Miss vs [F3] Unread Direct Answer
  const musiqueQ: NormalizedEvalQuery = {
    benchmark_id: "musique",
    split: "dev",
    query_id: "mus_2hop",
    question: "Where did X work?",
    eval_track: "ACCURACY_EXACT",
    is_unanswerable: false,
    gold_answers: ["Rio Linda"],
    gold_evidence: [
      { doc_id: "doc_gold_1", evidence_role: "BRIDGE_CLUE", required_for_full_recall: true },
      { doc_id: "doc_gold_2", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true },
    ],
  };
  const f1Miss = await evaluateFullQueryVerdict({
    session: makeBaseSession({
      query_id: "mus_2hop",
      final_answer_text: "\\boxed{Sacramento}",
      issued_receipts: [],
      telemetry: {
        ...makeBaseSession().telemetry,
        searchTraces: [{ ...makeBaseSession().telemetry.searchTraces[0]!, hit_doc_ids: ["other_doc"] }],
        readTraces: [{ ...makeBaseSession().telemetry.readTraces[0]!, doc_id: "other_doc" }],
      },
      messages_summary: [
        { role: "assistant", toolCalls: [{ id: "tc_1", name: "bm25_search" }] },
        {
          role: "toolResult",
          toolResult: {
            toolCallId: "tc_1",
            toolName: "bm25_search",
            isError: false,
            retrievedDocids: ["other_doc"],
            receiptIds: [],
          },
        },
      ],
    }),
    query: musiqueQ,
    judgeMode: "offline",
  });
  assert.equal(f1Miss.verdict.trajectory_health.funnel_failure_bucket, "F1_LEXICAL_MISS");

  const f2Bridge = await evaluateFullQueryVerdict({
    session: makeBaseSession({
      query_id: "mus_2hop",
      final_answer_text: "\\boxed{Sacramento}",
      issued_receipts: [makeBaseSession().issued_receipts[0]!],
      telemetry: {
        ...makeBaseSession().telemetry,
        searchTraces: [{ ...makeBaseSession().telemetry.searchTraces[0]!, hit_doc_ids: ["doc_gold_1"] }],
        readTraces: [makeBaseSession().telemetry.readTraces[0]!],
      },
      messages_summary: [
        { role: "assistant", toolCalls: [{ id: "tc_1", name: "bm25_search" }] },
        {
          role: "toolResult",
          toolResult: {
            toolCallId: "tc_1",
            toolName: "bm25_search",
            isError: false,
            retrievedDocids: ["doc_gold_1"],
            receiptIds: [],
          },
        },
      ],
    }),
    query: musiqueQ,
    judgeMode: "offline",
  });
  assert.equal(f2Bridge.verdict.trajectory_health.funnel_failure_bucket, "F2_BRIDGE_MISS");

  const clauses = decomposeReferenceAnswerIntoNuggets(
    "You can accept payments via [Wix Payments](https://support.wix.com/a) almost immediately. However, we must verify your identity before full activation.",
  );
  assert.equal(clauses.length, 2);
});

test("[M6] retrieval-eval CLI run-check, triage, ratchet --add-from-run, and ratchet --verify-all execute end-to-end", () => {
  const workDir = mkdtempSync(join(tmpdir(), "w2_cli_e2e_"));
  try {
    const runDir = join(workDir, "run_v1");
    const casesDir = join(workDir, "ratchet_cases");
    mkdirSync(join(runDir, "sessions"), { recursive: true });

    const qPass: NormalizedEvalQuery = {
      benchmark_id: "longmemeval_s",
      split: "dev",
      query_id: "q_cli_pass",
      question: "Pick option G.",
      eval_track: "HYBRID",
      is_unanswerable: false,
      gold_answers: ["G"],
      gold_evidence: [],
      gold_nuggets: ["mc_choice_match|require_non_empty=true"],
    };
    const qFail: NormalizedEvalQuery = {
      benchmark_id: "longmemeval_s",
      split: "dev",
      query_id: "q_cli_fail",
      question: "Pick option B.",
      eval_track: "HYBRID",
      is_unanswerable: false,
      gold_answers: ["B"],
      gold_evidence: [],
      gold_nuggets: ["mc_choice_match|require_non_empty=true"],
    };

    const queriesPath = join(workDir, "queries.dev.normalized.jsonl");
    writeFileSync(queriesPath, `${JSON.stringify(qPass)}\n${JSON.stringify(qFail)}\n`, "utf-8");

    const manifest: RunManifest = {
      schema_version: "1.5.0",
      benchmark_id: "longmemeval_s",
      stage_preset: "V1_MVP_SKILL",
      lexical_profile: "statistical_bm25_v1",
      snapshot_dir: "/tmp/no-snap",
      queries_jsonl_path: queriesPath,
      corpus_version: "snap_test_001",
      created_at: new Date().toISOString(),
    };
    writeFileSync(join(runDir, "run_manifest.json"), JSON.stringify(manifest, null, 2), "utf-8");
    writeFileSync(
      join(runDir, "sessions/q_cli_pass.json"),
      JSON.stringify(
        makeBaseSession({
          benchmark_id: "longmemeval_s",
          query_id: "q_cli_pass",
          eval_track: "HYBRID",
          final_answer_text: "\\boxed{G}",
        }),
      ),
      "utf-8",
    );
    writeFileSync(
      join(runDir, "sessions/q_cli_fail.json"),
      JSON.stringify(
        makeBaseSession({
          benchmark_id: "longmemeval_s",
          query_id: "q_cli_fail",
          eval_track: "HYBRID",
          final_answer_text: "\\boxed{A}",
        }),
      ),
      "utf-8",
    );

    const runCheck = spawnSync(
      process.execPath,
      ["--experimental-strip-types", "eval/cli/retrieval-eval.ts", "run-check", "--run-dir", runDir, "--judge-model", "offline", "--json"],
      { cwd: SKELETON_ROOT, encoding: "utf-8" },
    );
    assert.equal(runCheck.status, 0, runCheck.stderr);
    const runSummary = JSON.parse(runCheck.stdout) as { pass_count: number; total_evaluated: number; doc_recall_denominator_count: number };
    assert.equal(runSummary.pass_count, 1);
    assert.equal(runSummary.total_evaluated, 2);
    assert.equal(runSummary.doc_recall_denominator_count, 0);

    const triage = spawnSync(
      process.execPath,
      ["--experimental-strip-types", "eval/cli/retrieval-eval.ts", "triage", "--run-dir", runDir, "--json"],
      { cwd: SKELETON_ROOT, encoding: "utf-8" },
    );
    assert.equal(triage.status, 0, triage.stderr);
    const triageJson = JSON.parse(triage.stdout) as { dominant_failure_bucket: string; allowed_edit_whitelist: string[] };
    assert.equal(triageJson.dominant_failure_bucket, "F4_SYNTHESIS_OMISSION");
    assert.equal(triageJson.allowed_edit_whitelist.length > 0, true);

    const ratchetAdd = spawnSync(
      process.execPath,
      [
        "--experimental-strip-types",
        "eval/cli/retrieval-eval.ts",
        "ratchet",
        "--add-from-run",
        runDir,
        "--cases-dir",
        casesDir,
        "--json",
      ],
      { cwd: SKELETON_ROOT, encoding: "utf-8" },
    );
    assert.equal(ratchetAdd.status, 0, ratchetAdd.stderr);
    const added = JSON.parse(ratchetAdd.stdout) as { added_locked: string[]; added_frontier: string[] };
    assert.equal(added.added_locked.length, 1);
    assert.equal(added.added_frontier.length, 1);

    const ratchetVerify = spawnSync(
      process.execPath,
      [
        "--experimental-strip-types",
        "eval/cli/retrieval-eval.ts",
        "ratchet",
        "--verify-all",
        "--cases-dir",
        casesDir,
        "--judge-model",
        "offline",
        "--min-cases",
        "2",
        "--json",
      ],
      { cwd: SKELETON_ROOT, encoding: "utf-8" },
    );
    assert.equal(ratchetVerify.status, 0, ratchetVerify.stderr);
    const verifyJson = JSON.parse(ratchetVerify.stdout) as { ok: boolean; locked_regressions: number; frontier_diagnostic_count: number };
    assert.equal(verifyJson.ok, true);
    assert.equal(verifyJson.locked_regressions, 0);
    assert.equal(verifyJson.frontier_diagnostic_count, 1);
    assert.ok(readFileSync(join(runDir, "triage_prescription.json"), "utf-8").includes("F4_SYNTHESIS_OMISSION"));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test("[M6] W2 audit remediation: Gate (c) unconditional timeout fail, SECTION_FULL_SUBTREE coverage, spatial.sqlite receipt bounds, and candidate-runs ratchet", async () => {
  // 1. aborted_or_timed_out with non-empty text MUST fail Gate (c)
  const timedOutNonEmpty = makeBaseSession({
    aborted_or_timed_out: true,
    final_answer_text: "Partial ungrounded reasoning before timeout...",
  });
  const gateCTimeout = evaluateToolAndLoopGate(timedOutNonEmpty);
  assert.equal(gateCTimeout.passed, false);
  assert.ok(gateCTimeout.violation_reasons.some((r) => r.startsWith("ABORTED_OR_TRANSPORT_ERROR")));

  // 2. SECTION_FULL_SUBTREE receipt covers child-section byte citation pointers in Gate (b)
  const subtreeSess = makeBaseSession({
    stage_preset: "V3_PLUS_VERIFIER",
    final_answer_text: "Confirmed Rio Linda [doc_gold_1:doc_gold_1::sec_28:doc_gold_1::sec_28::c_0@120-240] (rcpt_aabbccddeeff).",
    issued_receipts: [
      {
        ...makeBaseSession().issued_receipts[0]!,
        section_id: "doc_gold_1::sec_26",
        read_scope: "SECTION_FULL_SUBTREE",
        actual_read_ranges: [[100, 300]],
      },
    ],
  });
  const gateBSubtree = evaluateTrajectoryAndReceiptGate(subtreeSess);
  assert.equal(gateBSubtree.passed, true, `Expected pass, got: ${JSON.stringify(gateBSubtree.violation_reasons)}`);
  assert.equal(gateBSubtree.exact_byte_pointers_verified, true);

  // 3 & 4. executeRunCheck opens spatial.sqlite for physical byte-bound verification, and executeRatchetVerifyAll evaluates candidateRunDirs
  const workDir = mkdtempSync(join(tmpdir(), "w2_remediation_"));
  try {
    const corpusPath = join(workDir, "corpus.jsonl");
    const doc: NormalizedCorpusDoc = {
      benchmark_id: "musique",
      doc_id: "doc_phys_1",
      source_uri: "mem://phys1.md",
      doc_type: "MARKDOWN",
      title: "Physical Doc",
      raw_utf8_text: "# Header\nRio Linda is in Sacramento County.",
    };
    writeFileSync(corpusPath, `${JSON.stringify(doc)}\n`, "utf-8");
    const built = await buildSpatialSnapshotFromJsonl({
      benchmarkId: "musique",
      jsonlPath: corpusPath,
      snapshotsRootDir: join(workDir, "snapshots"),
      maxChunkBytes: 240,
      chunkOverlapBytes: 32,
    });

    const queriesPath = join(workDir, "queries.dev.normalized.jsonl");
    const qLocked: NormalizedEvalQuery = {
      benchmark_id: "musique",
      split: "dev",
      query_id: "q_locked_1",
      question: "Where is Rio Linda?",
      eval_track: "ACCURACY_EXACT",
      is_unanswerable: false,
      gold_answers: ["Sacramento County"],
      gold_evidence: [{ doc_id: "doc_phys_1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
    };
    const qFrontier: NormalizedEvalQuery = {
      benchmark_id: "musique",
      split: "dev",
      query_id: "q_frontier_1",
      question: "What area is km2 unit?",
      eval_track: "ACCURACY_EXACT",
      is_unanswerable: false,
      gold_answers: ["24,000 km2"],
      gold_evidence: [{ doc_id: "doc_phys_1", evidence_role: "DIRECT_ANSWER", required_for_full_recall: true }],
    };
    writeFileSync(queriesPath, `${JSON.stringify(qLocked)}\n${JSON.stringify(qFrontier)}\n`, "utf-8");

    // Test out-of-bounds receipt against spatial.sqlite via executeRunCheck
    const oobRunDir = join(workDir, "run_oob");
    mkdirSync(join(oobRunDir, "sessions"), { recursive: true });
    writeFileSync(
      join(oobRunDir, "run_manifest.json"),
      JSON.stringify({
        schema_version: "1.5.0",
        benchmark_id: "musique",
        stage_preset: "V1_MVP_SKILL",
        lexical_profile: "statistical_bm25_v1",
        snapshot_dir: built.snapshot_dir,
        queries_jsonl_path: queriesPath,
        corpus_version: built.manifest.corpus_version,
        created_at: new Date().toISOString(),
      }),
      "utf-8",
    );
    writeFileSync(
      join(oobRunDir, "sessions/q_locked_1.json"),
      JSON.stringify(
        makeBaseSession({
          corpus_version: built.manifest.corpus_version,
          snapshot_dir: built.snapshot_dir,
          query_id: "q_locked_1",
          final_answer_text: "\\boxed{Sacramento County}",
          issued_receipts: [
            {
              receipt_id: "rcpt_deadbeef0001",
              corpus_version: built.manifest.corpus_version,
              doc_id: "doc_phys_1",
              doc_version: "v1",
              read_scope: "CHUNK",
              actual_read_ranges: [[0, 999999]],
              unread_child_section_ids: [],
              is_truncated: false,
              sha256_prefix: "001122334455",
            },
          ],
        }),
      ),
      "utf-8",
    );

    const oobCheck = await executeRunCheck({
      runDir: oobRunDir,
      judgeMode: "offline",
      repoRoot: resolve(SKELETON_ROOT, ".."),
    });
    assert.equal(oobCheck.records[0]!.verdict.overall_verdict, "FAIL_TRAJECTORY");
    assert.equal(oobCheck.records[0]!.verdict.trajectory_health.all_cited_receipts_verified, false);

    // Build 2 ratchet cases and test candidateRunDirs regression + frontier resolution (including km² -> km2 NFKD normalization!)
    const casesDir = join(workDir, "cases");
    mkdirSync(casesDir, { recursive: true });
    const baseLockedSess = makeBaseSession({
      corpus_version: built.manifest.corpus_version,
      snapshot_dir: built.snapshot_dir,
      query_id: "q_locked_1",
      final_answer_text: "Sacramento County.\nMore detailed explanation exceeding one hundred and twenty characters so extractCandidateConciseLine picks the concise line.",
      issued_receipts: [
        {
          ...makeBaseSession().issued_receipts[0]!,
          corpus_version: built.manifest.corpus_version,
          doc_id: "doc_phys_1",
          actual_read_ranges: [[0, 20]],
        },
      ],
    });
    const baseFrontierSess = makeBaseSession({
      corpus_version: built.manifest.corpus_version,
      snapshot_dir: built.snapshot_dir,
      query_id: "q_frontier_1",
      final_answer_text: "\\boxed{unknown}",
      issued_receipts: [
        {
          ...makeBaseSession().issued_receipts[0]!,
          corpus_version: built.manifest.corpus_version,
          doc_id: "doc_phys_1",
          actual_read_ranges: [[0, 20]],
        },
      ],
    });
    const lockedFile: RatchetCaseFile = {
      schema_version: "1.5.0",
      case_id: "musique__q_locked_1",
      benchmark_id: "musique",
      ratchet_mode: "LOCKED_PASS",
      expected_v1_verdict: "PASS",
      created_at: new Date().toISOString(),
      notes: "locked",
      query: qLocked,
      session: baseLockedSess,
    };
    const frontierFile: RatchetCaseFile = {
      schema_version: "1.5.0",
      case_id: "musique__q_frontier_1",
      benchmark_id: "musique",
      ratchet_mode: "FRONTIER_DIAGNOSTIC",
      expected_v1_verdict: "FAIL_ACCURACY",
      created_at: new Date().toISOString(),
      notes: "frontier",
      query: qFrontier,
      session: baseFrontierSess,
    };
    writeFileSync(join(casesDir, "musique__q_locked_1.json"), JSON.stringify(lockedFile), "utf-8");
    writeFileSync(join(casesDir, "musique__q_frontier_1.json"), JSON.stringify(frontierFile), "utf-8");

    const candDir = join(workDir, "cand_run");
    mkdirSync(join(candDir, "sessions"), { recursive: true });
    writeFileSync(
      join(candDir, "sessions/q_locked_1.json"),
      JSON.stringify({ ...baseLockedSess, final_answer_text: "\\boxed{Wrong City}" }),
      "utf-8",
    );
    writeFileSync(
      join(candDir, "sessions/q_frontier_1.json"),
      JSON.stringify({ ...baseFrontierSess, final_answer_text: "\\boxed{24,000 km²}" }),
      "utf-8",
    );

    const candRes = await executeRatchetVerifyAll({
      casesDir,
      judgeMode: "offline",
      minCases: 2,
      repoRoot: resolve(SKELETON_ROOT, ".."),
      candidateRunDirs: [candDir],
    });
    assert.equal(candRes.ok, false);
    assert.equal(candRes.locked_regressions, 1);
    assert.equal(candRes.frontier_resolved_count, 1);
    assert.deepEqual(candRes.missing_candidates, []);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});
