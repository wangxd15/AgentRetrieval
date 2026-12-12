/**
 * Benchmark Evaluation Format Adapter (`src/eval-metrics/benchmark-format-adapter.ts`).
 *
 * Isolates benchmark grader output-formatting contracts (e.g., `\boxed{...}`
 * canonical exact spans and Answerable-Only vs. abstention grading policies)
 * strictly inside the evaluation layer so core agent prompts stay clean,
 * general-purpose, and free of dataset-specific phrasing.
 */

export interface BenchmarkFormatOptions {
  evalTrack: string;
  answerableOnly?: boolean;
}

const ANSWERABLE_ONLY_EXACT_CONTRACT =
  `[Benchmark Format Contract: Answerable-Only Exact QA] Every question has a corpus-grounded answer. After reading verified primary sources via read_node, place ONLY the exact minimal plain-text verbatim answer span FIRST on line 1 inside \\boxed{answer} (preserve verbatim wording/numbers/dates; EXCEPT resolve relative time phrases against the source header timestamp via compute_helper into an absolute calendar date/month/year; NO parenthetical aliases/years/unit conversions, NO unrequested qualifiers, NO LaTeX wrappers like \\text{...} or \\$), followed by concise grounded explanation and [doc_id#Lstart-Lend] citations outside \\boxed{}. Do NOT output \\boxed{Insufficient evidence} or \\boxed{Unable to determine}; close corpus-grounded hops cleanly and commit the answer entity.`;

const ABSTENTION_ALLOWED_EXACT_CONTRACT =
  `[Benchmark Format Contract: Exact QA] After reading verified primary sources via read_node, place ONLY the exact minimal plain-text verbatim answer span FIRST on line 1 inside \\boxed{answer} (preserve verbatim wording/numbers/dates; EXCEPT resolve relative time phrases against the source header timestamp via compute_helper into an absolute calendar date/month/year; NO parenthetical aliases/years/unit conversions, NO unrequested qualifiers, NO LaTeX wrappers like \\text{...} or \\$), followed by concise explanation and [doc_id#Lstart-Lend] citations outside \\boxed{}. When abstaining, place \\boxed{Insufficient evidence} (ASCII space) FIRST, then identify the exact broken step (missing link vs. premise/subject mismatch) with its [doc_id#Lstart-Lend] citation.`;

/**
 * Return the evaluation-only formatting suffix for exact-match benchmark tracks,
 * or `undefined` for open-ended synthesis tracks.
 */
export function buildBenchmarkFormatContract(opts: BenchmarkFormatOptions): string | undefined {
  if (opts.evalTrack !== "ACCURACY_EXACT") {
    return undefined;
  }
  return opts.answerableOnly ? ANSWERABLE_ONLY_EXACT_CONTRACT : ABSTENTION_ALLOWED_EXACT_CONTRACT;
}

/**
 * Attach any benchmark-specific grader format contract to `question` without
 * modifying core runtime system prompts.
 */
export function formatBenchmarkQueryPrompt(
  question: string,
  opts: BenchmarkFormatOptions,
): string {
  const contract = buildBenchmarkFormatContract(opts);
  return contract ? `${question}\n\n${contract}` : question;
}
