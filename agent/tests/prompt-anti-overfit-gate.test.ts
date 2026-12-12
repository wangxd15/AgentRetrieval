import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import {
  buildBenchmarkFormatContract,
  formatBenchmarkQueryPrompt,
} from "../src/eval-metrics/benchmark-format-adapter.ts";
import {
  CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT,
  PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT,
} from "../src/harness/auxiliary-verifiers.ts";

const AGENT_ROOT = path.resolve(import.meta.dirname, "..");

const BANNED_OVERFIT_PATTERNS: ReadonlyArray<{ label: string; regex: RegExp }> = [
  { label: "locomo", regex: /\blocomo\b/i },
  { label: "musique", regex: /\bmusique\b/i },
  { label: "enterpriserag", regex: /\benterpriserag(?:_bench)?\b/i },
  { label: "wixqa", regex: /\bwixqa\b/i },
  { label: "longmemeval", regex: /\blongmemeval\b/i },
  { label: "herb", regex: /\bherb\b/i },
  { label: "melanie", regex: /\bmelanie\b/i },
  { label: "caroline", regex: /\bcaroline\b/i },
  { label: "gina", regex: /\bgina\b/i },
  { label: "jon", regex: /\bjon\b/i },
  { label: "bogota", regex: /bogot/i },
  { label: "nuuk", regex: /\bnuuk\b/i },
  { label: "greenland", regex: /\bgreenland\b/i },
  { label: "major league soccer", regex: /major league soccer/i },
  { label: "treaty of paris", regex: /treaty of paris/i },
  { label: "575 feet", regex: /575 feet/i },
  { label: "72,641", regex: /72,641/i },
  { label: "helm revision 3", regex: /helm revision 3/i },
  { label: "us-west-2", regex: /us-west-2/i },
  { label: "polly", regex: /\bpolly\b/i },
  { label: "kafka", regex: /\bkafka\b/i },
  { label: "fashion department", regex: /fashion department/i },
  { label: "stay organized", regex: /stay organized/i },
  { label: "custom-made friend gifts", regex: /custom-made friend gifts/i },
  { label: "find peace", regex: /find peace/i },
  { label: "extremely religious", regex: /extremely religious/i },
  { label: "shop employ", regex: /shop employ/i },
  { label: "three relationships", regex: /three relationships/i },
  { label: "august 15", regex: /august 15/i },
  { label: "healthcare client", regex: /healthcare client/i },
  { label: "mid-sized saas", regex: /mid-sized saas/i },
  { label: "vendor-isv", regex: /vendor.{0,3}isv/i },
  { label: "<year> dictionary", regex: /<year>\s*dictionary/i },
];

function assertNoBannedPatterns(surfaceName: string, text: string): void {
  for (const { label, regex } of BANNED_OVERFIT_PATTERNS) {
    assert.equal(
      regex.test(text),
      false,
      `${surfaceName} must not contain leaked benchmark entity/overfit rule "${label}"`,
    );
  }
}

test("[Anti-Overfit Gate] Core prompts stay slim, domain-agnostic, and free of benchmark leaks", () => {
  const agentsText = fs.readFileSync(path.join(AGENT_ROOT, "AGENTS.md"), "utf-8");

  // 1. Character ceilings
  assert.ok(agentsText.length >= 1_000 && agentsText.length <= 6_500, `AGENTS.md len=${agentsText.length}`);
  assert.ok(
    PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT.length >= 1_000 &&
      PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT.length <= 5_200,
    `PDE len=${PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT.length}`,
  );
  assert.ok(
    CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT.length >= 1_000 &&
      CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT.length <= 4_400,
    `CF len=${CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT.length}`,
  );

  // 2. AGENTS.md is 100% English and free of eval-only \boxed wrapper rules
  assert.equal(/[\u4e00-\u9fff\u3400-\u4dbf]/.test(agentsText), false, "AGENTS.md must be 100% English");
  assert.equal(/\\boxed/.test(agentsText), false, "AGENTS.md must not hardcode \\boxed{} eval syntax");

  // 3. Zero leaked benchmark entities/examples across all core prompts and eval format contracts
  const exactContract = buildBenchmarkFormatContract({ evalTrack: "ACCURACY_EXACT", answerableOnly: false }) ?? "";
  const answerableContract =
    buildBenchmarkFormatContract({ evalTrack: "ACCURACY_EXACT", answerableOnly: true }) ?? "";
  assert.ok(exactContract.length > 100 && exactContract.length <= 1_200);
  assert.ok(answerableContract.length > 100 && answerableContract.length <= 1_200);

  assertNoBannedPatterns("AGENTS.md", agentsText);
  assertNoBannedPatterns("PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT", PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT);
  assertNoBannedPatterns("CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT", CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT);
  assertNoBannedPatterns("exactContract", exactContract);
  assertNoBannedPatterns("answerableContract", answerableContract);
});

test("[Eval Format Adapter] formatBenchmarkQueryPrompt keeps open-ended tracks clean and formats exact tracks", () => {
  const q = "What is the approved retention configuration?";
  assert.equal(formatBenchmarkQueryPrompt(q, { evalTrack: "DEEP_SYNTHESIS", answerableOnly: false }), q);
  assert.equal(formatBenchmarkQueryPrompt(q, { evalTrack: "ENTERPRISE_SYNTHESIS", answerableOnly: false }), q);

  const exactPrompt = formatBenchmarkQueryPrompt(q, { evalTrack: "ACCURACY_EXACT", answerableOnly: false });
  assert.ok(exactPrompt.startsWith(q));
  assert.match(exactPrompt, /resolve relative time phrases/i);
  assert.match(exactPrompt, /\\boxed\{Insufficient evidence\}/);

  const answerablePrompt = formatBenchmarkQueryPrompt(q, { evalTrack: "ACCURACY_EXACT", answerableOnly: true });
  assert.ok(answerablePrompt.startsWith(q));
  assert.match(answerablePrompt, /Answerable-Only Exact QA/);
  assert.match(answerablePrompt, /Do NOT output \\boxed\{Insufficient evidence\}/);
});
