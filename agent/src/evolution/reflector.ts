import {
  DEFAULT_AGENT_MODEL_ID,
  OPENAI_COMPAT_DEFAULT_BASE_URL,
  extractOutermostJsonObject,
  parseOpenAiChatResponseTextAndUsage,
  resolveOpenAiCompatApiKey,
} from "../llm/provider-setup.ts";
import type {
  AntiOverfitLintResult,
  FailureClusterSummary,
  HarnessCandidate,
  MutableHarnessComponent,
  MutationProposal,
  ReflectionPacket,
  ReflectiveProposer,
} from "./contracts.ts";

const BENCHMARK_SPECIFIC_TOKENS = [
  "musique",
  "locomo",
  "enterpriserag_bench",
  "enterpriserag",
  "wixqa",
  "longmemeval",
  "herb",
] as const;

const REFLECTOR_SYSTEM_PROMPT = `You are a Principal Retrieval Harness Evolution Engineer.
Your role is to convert aggregated execution-failure traces and error-funnel statistics into a concise, generalizable revision of ONE mutable harness component (system prompt, retrieval skill, pre-delivery evaluator, clean-context finalizer, format guard, or hippocampal wiki hint).

Strict anti-overfitting invariants:
1. NEVER mention any specific query ID, entity name, proper noun, date, or answer string from the sample traces.
2. NEVER hardcode dataset/benchmark names (such as MuSiQue, LoCoMo, EnterpriseRAG, WixQA, LongMemEval, or HERB). Rules must express universal retrieval, evidence verification, or formatting principles.
3. Preserve existing verified invariants while fixing the diagnosed failure cluster concisely (avoid prompt bloat).
4. Return ONLY one JSON object matching:
{
  "diagnosis": "short root-cause diagnosis across the cluster",
  "change_summary": "1-sentence summary of the edit",
  "proposed_text": "complete revised component text"
}`;

const REFLECTOR_SURGICAL_SYSTEM_PROMPT = `You are a Principal Retrieval Harness Evolution Engineer.
Your role is to synthesize a SURGICAL ADDITIVE PATCH (1 to 4 concise universal rules, <= 900 chars total) for ONE mutable harness component to fix the diagnosed failure cluster WITHOUT deleting or rewriting any existing component guardrails.

Strict anti-overfitting & safety invariants:
1. NEVER rewrite, compress, or delete existing component text — your patch_rules will be spliced additively into the existing component automatically.
2. NEVER mention any specific query ID, entity name, proper noun, date, or answer string from the sample traces.
3. NEVER hardcode dataset/benchmark names (such as MuSiQue, LoCoMo, EnterpriseRAG, WixQA, LongMemEval, or HERB). Express universal retrieval, verification, or synthesis rules only.
4. Preserve all existing formatting contracts (such as JSON schemas, citations, and abstention boundaries).
5. Return ONLY one JSON object matching:
{
  "diagnosis": "short root-cause diagnosis across the cluster",
  "change_summary": "1-sentence summary of the additive patch",
  "patch_rules": "- concise universal rule 1\n- concise universal rule 2"
}`;

/**
 * Splices surgical bullet rules additively into an existing component prompt without
 * disturbing trailing JSON output contracts on `pre_delivery_evaluator`.
 */
export function applySurgicalPromptPatch(
  currentText: string,
  patchRules: string,
  targetComponent: MutableHarnessComponent,
  clusterKey: string,
): string {
  const cleanedRules = patchRules
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => (/^([-*]|\d+\.)\s+/.test(line) ? line : `- ${line}`))
    .join("\n");
  if (!cleanedRules) {
    return currentText.trim();
  }
  const addendum = `### Evolved Addendum (${clusterKey})\n${cleanedRules}`;
  const base = currentText.trim();
  if (!base) {
    return addendum;
  }

  if (targetComponent === "pre_delivery_evaluator") {
    const marker = "Return STRICT JSON only:";
    const markerIdx = base.indexOf(marker);
    if (markerIdx >= 0) {
      const before = base.slice(0, markerIdx).trimEnd();
      const after = base.slice(markerIdx);
      return `${before}\n\n${addendum}\n\n${after}`;
    }
  }
  return `${base}\n\n${addendum}`;
}

/**
 * Static anti-overfit linter enforcing universality and bounded prompt growth
 * before spending evaluation tokens on a candidate mutation.
 */
export function lintMutationProposal(
  proposal: MutationProposal,
  opts: {
    currentText: string;
    diagnosticQueryIds?: readonly string[];
    maxGrowthRatio?: number;
    maxAddedChars?: number;
  },
): AntiOverfitLintResult {
  const reasons: string[] = [];
  const nextText = proposal.proposed_text.trim();
  const prevText = opts.currentText.trim();

  if (!nextText) {
    reasons.push("EMPTY_PROPOSED_TEXT");
  }
  if (nextText === prevText) {
    reasons.push("NO_OP_MUTATION");
  }

  const lowerNext = nextText.toLowerCase();
  for (const benchToken of BENCHMARK_SPECIFIC_TOKENS) {
    if (lowerNext.includes(benchToken)) {
      reasons.push(`HARDCODED_BENCHMARK_NAME:${benchToken}`);
    }
  }

  for (const qid of opts.diagnosticQueryIds ?? []) {
    const cleaned = qid.trim();
    if (cleaned.length >= 4 && nextText.includes(cleaned)) {
      reasons.push(`LEAKED_QUERY_ID:${cleaned}`);
    }
  }

  // Also reject obvious MuSiQue / LME ID patterns pasted verbatim into rules
  if (/\b(?:[234]hop\d*__\d+|locomo_conv-\d+|qst_\d+|herb_[A-Za-z]+_\d+)\b/.test(nextText)) {
    reasons.push("LEAKED_STRUCTURED_QUERY_ID_PATTERN");
  }

  const maxGrowthRatio = opts.maxGrowthRatio ?? 1.5;
  const maxAddedChars = opts.maxAddedChars ?? 2_500;
  if (prevText.length > 0) {
    const addedChars = nextText.length - prevText.length;
    const maxAllowed = Math.max(prevText.length * maxGrowthRatio, prevText.length + 250);
    if (nextText.length > maxAllowed || addedChars > maxAddedChars) {
      reasons.push(`PROMPT_BLOAT(prev=${prevText.length},next=${nextText.length})`);
    }
  }

  return {
    ok: reasons.length === 0,
    reasons,
  };
}

/**
 * Assemble a bounded reflection prompt packet summarizing one failure cluster
 * and representative trajectories without leaking ground-truth gold answers.
 */
export function buildReflectionPacket(params: {
  candidate: HarnessCandidate;
  cluster: FailureClusterSummary;
  targetComponent: MutableHarnessComponent;
  previousFailedAttempts?: Array<{ reason: string; change_summary: string }>;
}): ReflectionPacket {
  return {
    candidate_id: params.candidate.candidate_id,
    target_component: params.targetComponent,
    current_component_text: params.candidate.components[params.targetComponent] ?? "",
    cluster: params.cluster,
    previous_failed_attempts: params.previousFailedAttempts ?? [],
  };
}

function formatReflectionUserPrompt(packet: ReflectionPacket): string {
  const c = packet.cluster;
  const traceLines = c.representative_traces.map((t, idx) =>
    [
      `### Trace ${idx + 1} (${t.benchmark_id} | ${t.query_id})`,
      `- Verdict: ${t.overall_verdict} | Funnel: ${t.funnel_bucket} | SubCluster: ${t.sub_cluster}`,
      `- Recall=${t.evidence_recall_at_k}, Coverage=${t.nugget_coverage_ratio}, Turns=${t.turn_count}, Searches=${t.search_calls}, Reads=${t.read_calls}`,
      t.question ? `- Question: ${t.question}` : "",
      t.search_queries.length > 0 ? `- Queries: ${t.search_queries.join(" | ")}` : "",
      t.final_answer_excerpt ? `- DraftExcerpt: ${t.final_answer_excerpt}` : "",
      t.telemetry_hints && t.telemetry_hints.length > 0
        ? `- RuntimeTelemetryASI: ${t.telemetry_hints.join(", ")}`
        : "",
      t.violation_reasons.length > 0 ? `- Violations: ${t.violation_reasons.join("; ")}` : "",
    ]
      .filter(Boolean)
      .join("\n"),
  );

  const prevLines =
    packet.previous_failed_attempts.length > 0
      ? [
          "## Previously Rejected Attempts (avoid repeating these mistakes)",
          ...packet.previous_failed_attempts.map(
            (a, i) => `${i + 1}. [${a.reason}] ${a.change_summary}`,
          ),
        ].join("\n")
      : "";

  return [
    `## Target Mutable Component: ${packet.target_component}`,
    `## Target Failure Cluster: ${c.cluster_key} (count=${c.count}, share=${(c.share_of_failures * 100).toFixed(1)}%)`,
    "",
    "## Current Component Text",
    "```",
    packet.current_component_text || "(empty)",
    "```",
    "",
    "## Representative Failure Traces",
    ...traceLines,
    prevLines ? `\n${prevLines}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

/**
 * Create a reflective mutation proposer backed by an OpenAI-compatible Frontier LLM.
 */
export function createOpenAiReflectiveProposer(opts?: {
  modelId?: string;
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
  mutationMode?: "surgical_patch" | "full_rewrite";
  fetchFn?: typeof fetch;
}): ReflectiveProposer {
  const modelId =
    opts?.modelId?.trim() ||
    process.env.AR_EVOLVE_MODEL?.trim() ||
    process.env.AR_OPENAI_MODEL?.trim() ||
    DEFAULT_AGENT_MODEL_ID;
  const baseUrl = (
    opts?.baseUrl?.trim() ||
    process.env.AR_OPENAI_BASE_URL?.trim() ||
    OPENAI_COMPAT_DEFAULT_BASE_URL
  ).replace(/\/+$/, "");
  const apiKey = opts?.apiKey?.trim() || resolveOpenAiCompatApiKey();
  const timeoutMs = opts?.timeoutMs ?? 120_000;
  const mutationMode = opts?.mutationMode ?? "full_rewrite";
  const doFetch = opts?.fetchFn ?? fetch;

  async function requestMutation(
    packet: ReflectionPacket,
    includeTemperature: boolean,
  ): Promise<{ rawText: string; contentType: string }> {
    const sysPrompt =
      mutationMode === "surgical_patch"
        ? REFLECTOR_SURGICAL_SYSTEM_PROMPT
        : REFLECTOR_SYSTEM_PROMPT;
    const payload: Record<string, unknown> = {
      model: modelId,
      messages: [
        { role: "system", content: sysPrompt },
        { role: "user", content: formatReflectionUserPrompt(packet) },
      ],
      max_tokens: 4096,
    };
    if (includeTemperature) {
      payload.temperature = 0.3;
    }
    const res = await doFetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(timeoutMs),
    });
    const rawText = await res.text();
    if (!res.ok) {
      if (
        includeTemperature &&
        res.status === 400 &&
        /temperature|unsupported/i.test(rawText)
      ) {
        return requestMutation(packet, false);
      }
      throw new Error(`Reflector LLM HTTP ${res.status}: ${rawText.slice(0, 300)}`);
    }
    return {
      rawText,
      contentType: res.headers.get("content-type") ?? "application/json",
    };
  }

  return {
    async proposeMutation(packet: ReflectionPacket): Promise<MutationProposal> {
      if (!apiKey) {
        throw new Error("OpenAI-compatible API key is required for createOpenAiReflectiveProposer.");
      }
      const { rawText, contentType } = await requestMutation(packet, true);
      const collected = parseOpenAiChatResponseTextAndUsage(rawText, contentType);
      const content = collected.text.trim();
      const parsed = extractOutermostJsonObject(content);
      let finalText = "";
      if (parsed && mutationMode === "surgical_patch") {
        const patchRules = typeof parsed.patch_rules === "string" ? parsed.patch_rules.trim() : "";
        const rawProposed =
          typeof parsed.proposed_text === "string" ? parsed.proposed_text.trim() : "";
        if (patchRules) {
          finalText = applySurgicalPromptPatch(
            packet.current_component_text,
            patchRules,
            packet.target_component,
            packet.cluster.cluster_key,
          );
        } else if (rawProposed) {
          const baseHead = packet.current_component_text.trim().slice(0, 60);
          finalText =
            rawProposed.length <= 1200 && (!baseHead || !rawProposed.includes(baseHead))
              ? applySurgicalPromptPatch(
                  packet.current_component_text,
                  rawProposed,
                  packet.target_component,
                  packet.cluster.cluster_key,
                )
              : rawProposed;
        }
      } else if (parsed && typeof parsed.proposed_text === "string") {
        finalText = parsed.proposed_text.trim();
      }
      if (!parsed || !finalText) {
        throw new Error(`Reflector returned unparseable mutation payload: ${content.slice(0, 240)}`);
      }
      return {
        target_component: packet.target_component,
        diagnosis: typeof parsed.diagnosis === "string" ? parsed.diagnosis.trim() : "",
        proposed_text: finalText,
        change_summary: typeof parsed.change_summary === "string" ? parsed.change_summary.trim() : "",
        expected_cluster_key: packet.cluster.cluster_key,
      };
    },
  };
}
