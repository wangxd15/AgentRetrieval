/**
 * Benchmark-Agnostic Turn-0 Query Complexity Classifier (`harness/dynamic-routing.ts`).
 *
 * Pure structural/linguistic routing that classifies whether the Main Agent session
 * should start at `"medium"` reasoning effort (`~17%` exhaustive-enumeration or
 * dense multi-constraint synthesis queries) or `"low"` (`~83%` targeted lookups).
 * Keeps session-start effort constant across Turn 0 -> N to preserve Prompt Caching.
 */

export interface Turn0ComplexityClassification {
  thinkingLevel: "low" | "medium";
  reasons: string[];
}

const EXHAUSTIVE_OR_NEGATED_ENUM_RE =
  /(?:\b(?:(?:not|never)\s+(?:implemented|built|shipped|added|merged|resolved|completed|supported|included)\b|could\s+not\s+be\s+(?:added|implemented|completed|done)\b|(?:list|enumerate|summarize|compare|identify|find)\s+(?:all|every)\b|(?:what|which)\s+(?:all\s+)?(?:features|strengths|weaknesses|risks|issues|bugs|changes|actions|steps|lessons|concerns|requirements|recommendations|options|differences)\b|find\s+(?:features|issues|bugs|risks|weaknesses|strengths|items)\b)|(?:列举所有|列出所有|总结所有|哪些.*未实现|讨论过但未))/i;

const MULTI_PART_QUESTION_RE =
  /\b(?:and\s+(?:when|how|what|why|which|where)\s+(?:do|should|can|did|does|would|is|are|will)\b|versus\b|vs\.?\b|trade-?offs?\b|first,?\s+and\s+)/i;

const NESTED_REL_CLAUSE_RE =
  /\b(?:where|who|which|that|whose)\b[\s\S]{3,80}\b(?:where|who|which|that|whose)\b/i;

const CHAINED_POSSESSIVE_OF_RE =
  /\bof\s+(?:the\s+)?[A-Za-z0-9'"\- ]{2,45}\bof\s+(?:the\s+)?|\bof\s+[A-Za-z0-9\- ]{2,35}'s\b|'s\s+[A-Za-z0-9\- ]{2,35}\bof\b/i;

const REL_AND_OF_CHAIN_RE =
  /\b(?:of\s+the\s+[A-Za-z0-9\- ]{2,35}\b(?:who|which|that|where|whose)\b|\b(?:who|which|that|where|whose)\b[\s\S]{3,55}\bof\s+the\s+)/i;

/**
 * Classify a raw user query into `"low"` or `"medium"` Main Agent thinking effort
 * using purely structural and linguistic complexity signals (zero benchmark names).
 */
export function classifyTurn0QueryComplexity(question: string): Turn0ComplexityClassification {
  const clean = question
    .trim()
    .replace(/^\[Current Date:[^\]]+\]\s*/i, "")
    .replace(/\s*\[Benchmark Format Contract:[\s\S]*$/i, "")
    .trim();
  const words = clean.split(/\s+/).filter(Boolean).length;
  const reasons: string[] = [];

  if (EXHAUSTIVE_OR_NEGATED_ENUM_RE.test(clean)) {
    reasons.push("exhaustive_enum");
  }
  if (MULTI_PART_QUESTION_RE.test(clean) && words >= 18) {
    reasons.push("multi_part_question");
  }
  if (
    NESTED_REL_CLAUSE_RE.test(clean) ||
    CHAINED_POSSESSIVE_OF_RE.test(clean) ||
    REL_AND_OF_CHAIN_RE.test(clean)
  ) {
    reasons.push("nested_multihop");
  }
  const questionMarks = clean.match(/\?/g)?.length ?? 0;
  const commas = clean.match(/,/g)?.length ?? 0;
  if (words >= 36 || (words >= 28 && (questionMarks >= 2 || clean.includes(";") || commas >= 2))) {
    reasons.push("dense_multi_constraint");
  }

  return reasons.length > 0
    ? { thinkingLevel: "medium", reasons }
    : { thinkingLevel: "low", reasons: [] };
}
