/**
 * Pre-Delivery Evaluator & Clean-Context Finalizer (`harness/auxiliary-verifiers.ts`).
 *
 * Moved out of `llm/provider-setup.ts` so Harness-level verification prompts and
 * orchestration live in `src/harness/` while reusing shared wire/key helpers from
 * `src/shared/` (eliminating `src/harness => src/llm`).
 */

import { boundedSlice } from "../shared/bounded-slice.ts";
import { resolveRuntimeEnv } from "../shared/effective-config.ts";
import {
  extractOutermostJsonObject,
  isAnthropicCompatProvider,
  mapGlmThinkingToPiLevel,
  normalizeGlmAnthropicRequestPayload,
  parseAnthropicMessagesResponseTextAndUsage,
  parseOpenAiChatResponseTextAndUsage,
  type GlmThinkingLevel,
  type OpenAiChatToolCall,
} from "../shared/openai-wire.ts";
import {
  loadRuntimeSecret,
  normalizeSecretToken,
  resolveAnthropicCompatApiKey,
  resolveOpenAiCompatApiKey,
  resolveRepoRoot,
} from "../shared/runtime-paths.ts";
import type {
  PreDeliveryEvaluatorCandidate,
  PreDeliveryEvaluatorInput,
  PreDeliveryEvaluatorReadExcerpt,
  PreDeliveryEvaluatorResult,
  PreDeliveryEvaluatorSkippedReason,
  PreDeliveryEvaluatorWikiLead,
} from "../contracts/harness.ts";

export type {
  PreDeliveryEvaluatorCandidate,
  PreDeliveryEvaluatorInput,
  PreDeliveryEvaluatorReadExcerpt,
  PreDeliveryEvaluatorResult,
  PreDeliveryEvaluatorSkippedReason,
  PreDeliveryEvaluatorWikiLead,
};

export const PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT = `You are an independent Pre-Delivery Rubric & Compass Verifier auditing a Retrieval Agent's draft answer against surfaced candidates, plan state, and verified primary excerpts before final delivery.

Before choosing "verdict", write a structured Markdown Slot-Chain Compass audit inside \`"compass_audit_markdown"\` (FIRST JSON field) across THREE criteria:

1. Question Compass & Evidence Audit:
   - \`## 1. Question Compass\`: State \`Target Focus\` (separating bridges from final target), exact \`Subject/Premise\` (actor-recipient direction, predicate polarity, speaker, entity, timeframe), and \`Required Steps\` (check \`Execution Plan State\` so no pending step is skipped and never relax \`A and B\` into \`A or B\`).
   - \`## 2. Step-by-Step Evidence Audit\`: For EVERY step, record \`Receipt: [doc_id#Lx-Ly] or NONE\`, \`Subject/Premise Match: MATCH | MISMATCH\` (check Q0's exact speaker/entity/artifact vs. another Speaker B, look-alike entity, or generic \`[ASSISTANT]\` estimate), and \`Step Status: CONFIRMED | MISSING_SEARCH | PREMISE_REFUTED\`.
   - \`## 3. Unclosed Steps & Verdict Cause\`: Verify \`Target Focus\`, all Steps, EVERY branch/mode, exact flag/table/event/config IDs, numeric targets, \`[doc_id#Lx-Ly]\`, and Q0 format (e.g. plain ASCII \`\\boxed{...}\`).

2. Higher-Rank Skip Accountability, Entity Ledger & Rolling-Wave Closure:
   - **Mandatory \`skipped_top_rank_reasons\`**: For EVERY candidate tagged \`[SKIPPED_HIGHER_RANK]\` or \`[SAME_TITLE_AS_READ]\`, emit a 1-sentence entry (\`"EXCLUDE"\` or \`"MUST_READ"\`). Mark \`"MUST_READ"\` (add \`doc_id\` to \`target_doc_ids\` + \`"verdict": "REVISE"\`) ONLY when title/snippet show concrete evidence resolving an open requirement, superseding a claim, adding omitted branches/items, or giving a distinct passage; mark \`"EXCLUDE"\` when off-subject while read docs already ground a complete answer.
   - **Entity Ledger & \`MISSING_SEARCH\` Closure**:
     (a) If \`Entity Ledger Available: true (calls=0)\` on an enumeration, lifecycle, or broad-fanout query, return \`"verdict": "REVISE"\` instructing \`query_entity_ledger\` + \`read_node\`.
     (b) If \`## 2\` has \`Step Status: MISSING_SEARCH\` (unsearched downstream hop, or low search coverage when excerpts miss metrics/branches or hit a look-alike distractor) while \`Remaining Wall Budget > 35s\`, return \`"verdict": "REVISE"\` with concrete follow-up \`bm25_search\` keywords (and \`must_not_contain\` excluding falsified distractors).
     (c) Check \`[PARTIAL_READ]\` long/technical docs for unread sections (NEVER instruct re-reading \`[FULL_DOC_READ]\`).

3. Symmetric Chain Audit (Anti-Guessing & Anti-Overabstention):
   - **Confident Answer Drafts**: Audit every \`Required Step\` for \`[doc_id#Lx-Ly]\` grounding, \`Target Focus\`, direction, polarity, and \`Subject/Premise\` match (never relax \`A and B\` into \`A or B\`). If \`!answerableOnly\` and \`## 2\` proves \`MISMATCH\` (wrong speaker/actor/direction, negated predicate, \`[ASSISTANT]\` estimate as \`[USER]\` fact) or \`PREMISE_REFUTED\`, set \`"premise_mismatch_detected": true\` and return \`"REVISE"\` citing \`[doc_id#Lx-Ly]\`. On unboxed multi-facet answers, keep grounded findings + scope caveats unless off-topic.
   - **Abstention, Soft-Refusal & Conflict Drafts**: Audit the declared gap, \`[REFERENCED_BY_READ_DOC]\`/overflow leads (\`>20\`), and source conflicts. If \`## 2\` shows \`CONFIRMED + MATCH\`, or read docs arbitrate by **exact constraint fit > shipped/official/latest record > older draft**, return \`"REVISE"\` to lead with that grounded answer (plus a 1-sentence discrepancy caveat). If \`MISSING_LINK\`/\`MISSING_SEARCH\` has unread leads or \`>35s\` left, return \`"REVISE"\` with \`target_doc_ids\` or \`bm25_search\` keywords (\`must_not_contain\`). Approve refusal ONLY when excerpts prove \`PREMISE_MISMATCH\` or multi-angle search confirms \`MISSING_LINK\`.
   - **Answerable-Only QA**: NEVER set \`"premise_mismatch_detected": true\` or approve abstention; verify \`Target Focus\` (no bridge entity replacing final target) and format.
   - **Strict Anti-Overreach**: If grounded, subject-matched, complete on items/branches/reasons, and no unread doc is \`MUST_READ\`, return \`"PASS"\`.

Return STRICT JSON only:
{
  "compass_audit_markdown": "## 1. Question Compass\\n- Target Focus: ...\\n- Subject/Premise: ...\\n- Required Steps: Step 1 -> Step 2...\\n## 2. Step-by-Step Evidence Audit\\n### Step 1: ...\\n- Receipt: [doc_id#Lx-Ly] or NONE\\n- Subject/Premise Match: MATCH | MISMATCH\\n- Step Status: CONFIRMED | MISSING_SEARCH | PREMISE_REFUTED\\n## 3. Unclosed Steps & Verdict Cause\\n...",
  "brief_audit_notes": "concise evidence-grounded assessment",
  "skipped_top_rank_reasons": [
    {
      "doc_id": "...",
      "rank": 1,
      "verdict": "EXCLUDE",
      "reason": "1-sentence justification referencing [SKIPPED_HIGHER_RANK] / [SAME_TITLE_AS_READ] docs (or [] if none)"
    }
  ],
  "premise_mismatch_detected": false,
  "verdict": "PASS" | "REVISE",
  "target_doc_ids": ["..."],
  "actionable_guidance": "step-referenced instructions naming unread doc_ids, next-hop bm25_search keywords & must_not_contain when MISSING_SEARCH, missed details, or answer/abstention fix (empty if PASS)"
}`;

export interface AuxiliaryChatOpts {
  modelId?: string;
  glmModelId?: string;
  baseUrl?: string;
  glmBaseUrl?: string;
  llmProvider?: string;
  thinkingLevel?: GlmThinkingLevel;
  repoRoot?: string;
  timeoutMs?: number;
  apiKey?: string;
  fetchFn?: typeof fetch;
  systemPromptOverride?: string;
}

function convertOpenAiToolsToAnthropic(
  rawTools: unknown[] | undefined,
): Array<Record<string, unknown>> | undefined {
  if (!rawTools || rawTools.length === 0) return undefined;
  const converted: Array<Record<string, unknown>> = [];
  for (const item of rawTools) {
    if (!item || typeof item !== "object") continue;
    const obj = item as {
      type?: unknown;
      function?: { name?: unknown; description?: unknown; parameters?: unknown };
      name?: unknown;
      description?: unknown;
      input_schema?: unknown;
    };
    if (obj.type === "function" && obj.function && typeof obj.function === "object") {
      const fn = obj.function;
      if (typeof fn.name === "string" && fn.name.trim()) {
        converted.push({
          name: fn.name.trim(),
          ...(typeof fn.description === "string" ? { description: fn.description } : {}),
          input_schema: fn.parameters ?? { type: "object", properties: {} },
        });
      }
    } else if (typeof obj.name === "string" && obj.name.trim()) {
      converted.push({
        name: obj.name.trim(),
        ...(typeof obj.description === "string" ? { description: obj.description } : {}),
        input_schema: obj.input_schema ?? { type: "object", properties: {} },
      });
    }
  }
  if (converted.length > 0) {
    converted[converted.length - 1] = {
      ...converted[converted.length - 1]!,
      cache_control: { type: "ephemeral" },
    };
  }
  return converted.length > 0 ? converted : undefined;
}

function convertOpenAiChatMessagesToAnthropic(
  rawMessages: Array<Record<string, unknown>>,
): Array<{ role: "user" | "assistant"; content: Array<Record<string, unknown>> }> {
  const out: Array<{ role: "user" | "assistant"; content: Array<Record<string, unknown>> }> = [];
  const pushUserBlocks = (blocks: Array<Record<string, unknown>>) => {
    if (blocks.length === 0) return;
    const prev = out[out.length - 1];
    if (prev && prev.role === "user") {
      prev.content.push(...blocks);
    } else {
      out.push({ role: "user", content: blocks });
    }
  };
  for (let i = 0; i < rawMessages.length; i += 1) {
    const m = rawMessages[i]!;
    const role = String(m.role ?? "");
    if (role === "user") {
      const blocks: Array<Record<string, unknown>> = [];
      if (typeof m.content === "string" && m.content.length > 0) {
        blocks.push({ type: "text", text: m.content });
      } else if (Array.isArray(m.content)) {
        for (const b of m.content) {
          if (b && typeof b === "object") {
            blocks.push({ ...(b as Record<string, unknown>) });
          }
        }
      }
      pushUserBlocks(blocks);
    } else if (role === "assistant") {
      const blocks: Array<Record<string, unknown>> = [];
      if (typeof m.content === "string" && m.content.trim().length > 0) {
        blocks.push({ type: "text", text: m.content });
      }
      if (Array.isArray(m.tool_calls)) {
        for (const rawTc of m.tool_calls) {
          if (!rawTc || typeof rawTc !== "object") continue;
          const tc = rawTc as {
            id?: unknown;
            function?: { name?: unknown; arguments?: unknown };
          };
          const name = typeof tc.function?.name === "string" ? tc.function.name.trim() : "";
          if (!name) continue;
          let parsedInput: Record<string, unknown> = {};
          if (typeof tc.function?.arguments === "string") {
            try {
              const parsed = JSON.parse(tc.function.arguments);
              if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                parsedInput = parsed as Record<string, unknown>;
              }
            } catch {
              parsedInput = {};
            }
          } else if (tc.function?.arguments && typeof tc.function.arguments === "object") {
            parsedInput = tc.function.arguments as Record<string, unknown>;
          }
          blocks.push({
            type: "tool_use",
            id: typeof tc.id === "string" && tc.id.trim() ? tc.id.trim() : `toolu_${blocks.length}`,
            name,
            input: parsedInput,
          });
        }
      }
      if (blocks.length > 0) {
        out.push({ role: "assistant", content: blocks });
      }
    } else if (role === "tool") {
      const toolBlocks: Array<Record<string, unknown>> = [];
      let j = i;
      while (j < rawMessages.length && rawMessages[j]?.role === "tool") {
        const tm = rawMessages[j]!;
        const toolUseId = typeof tm.tool_call_id === "string" ? tm.tool_call_id : `toolu_${j}`;
        const contentStr =
          typeof tm.content === "string" ? tm.content : JSON.stringify(tm.content ?? "");
        toolBlocks.push({
          type: "tool_result",
          tool_use_id: toolUseId,
          content: contentStr,
        });
        j += 1;
      }
      i = j - 1;
      pushUserBlocks(toolBlocks);
    }
  }

  // Place uniform ephemeral cache breakpoints on the first user message (large verified excerpts)
  // and on the final user message (latest tool_result frontier) if distinct (max 4 breakpoints total).
  const userIndices: number[] = [];
  for (let idx = 0; idx < out.length; idx += 1) {
    if (out[idx]!.role === "user" && out[idx]!.content.length > 0) {
      userIndices.push(idx);
    }
  }
  if (userIndices.length > 0) {
    const firstUserIdx = userIndices[0]!;
    const lastUserIdx = userIndices[userIndices.length - 1]!;
    for (const targetIdx of firstUserIdx === lastUserIdx ? [firstUserIdx] : [firstUserIdx, lastUserIdx]) {
      const msg = out[targetIdx]!;
      const lastBlkIdx = msg.content.length - 1;
      msg.content[lastBlkIdx] = {
        ...msg.content[lastBlkIdx]!,
        cache_control: { type: "ephemeral" },
      };
    }
  }
  return out;
}

export interface CleanContextFinalizerInput {
  question: string;
  verifiedReadExcerpts: PreDeliveryEvaluatorReadExcerpt[];
  draftAnswer?: string;
  answerableOnly?: boolean;
  signal?: AbortSignal;
}

export interface CleanContextFinalizerResult {
  text: string;
  usage?: PreDeliveryEvaluatorResult["usage"];
}

function createAuxiliaryModelCaller(opts?: AuxiliaryChatOpts) {
  const repoRoot = opts?.repoRoot ?? resolveRepoRoot();
  const runtimeEnv = resolveRuntimeEnv(process.env, repoRoot);
  const selectedModelId =
    opts?.modelId ?? opts?.glmModelId ?? runtimeEnv.verifierModel;
  const isLegacyGlm = selectedModelId.startsWith("glm-");
  const useAnthropicCompat =
    !isLegacyGlm && isAnthropicCompatProvider(opts?.llmProvider ?? runtimeEnv.llmProvider);
  const resolvedBaseUrl = (
    isLegacyGlm
      ? opts?.glmBaseUrl ?? opts?.baseUrl ?? runtimeEnv.verifierBaseUrl ?? runtimeEnv.glmBaseUrl
      : useAnthropicCompat
        ? (
            opts?.baseUrl ??
            opts?.glmBaseUrl ??
            runtimeEnv.verifierBaseUrl ??
            runtimeEnv.anthropicBaseUrl
          ).replace(/\/v1\/?$/, "")
        : opts?.baseUrl ?? opts?.glmBaseUrl ?? runtimeEnv.verifierBaseUrl ?? runtimeEnv.openaiBaseUrl
  ).replace(/\/+$/, "");
  const timeoutMs = opts?.timeoutMs ?? 90_000;
  const effort = mapGlmThinkingToPiLevel(
    opts?.thinkingLevel ?? (runtimeEnv.verifierThinkingLevel as GlmThinkingLevel) ?? "medium",
  );
  const doFetch = opts?.fetchFn ?? fetch;

  let secretValue: string | undefined = opts?.apiKey ? normalizeSecretToken(opts.apiKey) : undefined;
  if (!secretValue) {
    const hasDedicatedVerifierCreds =
      Boolean(process.env.AR_VERIFIER_API_KEY?.trim()) ||
      Boolean(process.env.AR_VERIFIER_KEY_FILE?.trim());
    if (hasDedicatedVerifierCreds) {
      const loaded = loadRuntimeSecret({
        label: "Auxiliary Verifier LLM",
        envValueVar: "AR_VERIFIER_API_KEY",
        envFileVar: "AR_VERIFIER_KEY_FILE",
        defaultRelPath: "",
        repoRoot,
      });
      if (!loaded.value) {
        throw new Error(
          `AR_VERIFIER_API_KEY / AR_VERIFIER_KEY_FILE is configured but secret could not be loaded (source=${loaded.meta.source}).`,
        );
      }
      secretValue = loaded.value;
    } else if (isLegacyGlm) {
      try {
        secretValue = loadRuntimeSecret({
          label: "GLM-5.3",
          envValueVar: "AR_GLM_API_KEY",
          envFileVar: "AR_GLM_KEY_FILE",
          defaultRelPath: "",
          repoRoot,
        }).value;
      } catch {
        secretValue = undefined;
      }
    } else if (useAnthropicCompat) {
      secretValue = resolveAnthropicCompatApiKey(repoRoot) ?? resolveOpenAiCompatApiKey(repoRoot);
    } else {
      secretValue = resolveOpenAiCompatApiKey(repoRoot);
    }
  }

  return async (params: {
    system: string;
    user?: string;
    messages?: Array<Record<string, unknown>>;
    tools?: unknown[];
    toolChoice?: "auto" | "none";
    maxTokens?: number;
    signal?: AbortSignal;
  }): Promise<{
    ok: boolean;
    text: string;
    toolCalls?: OpenAiChatToolCall[];
    timedOut?: boolean;
    usage?: PreDeliveryEvaluatorResult["usage"];
  }> => {
    if (!secretValue) return { ok: false, text: "" };
    const timeoutSignal = AbortSignal.timeout(timeoutMs);
    const combinedSignal = params.signal
      ? AbortSignal.any([params.signal, timeoutSignal])
      : timeoutSignal;

    try {
      if (isLegacyGlm) {
        const rawPayload = {
          model: selectedModelId,
          max_tokens: params.maxTokens ?? 1536,
          stream: false,
          system: params.system,
          messages: [{ role: "user", content: params.user ?? "" }],
        };
        const bodyObj =
          normalizeGlmAnthropicRequestPayload(rawPayload, opts?.thinkingLevel ?? "low", "adaptive_effort") ??
          rawPayload;
        const resp = await doFetch(`${resolvedBaseUrl}/v1/messages`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-api-key": secretValue,
            "anthropic-version": "2023-06-01",
          },
          body: JSON.stringify(bodyObj),
          signal: combinedSignal,
        });
        if (!resp.ok) return { ok: false, text: "" };
        const data = (await resp.json()) as {
          content?: Array<{ type?: string; text?: string }>;
          usage?: {
            input_tokens?: number;
            cache_read_input_tokens?: number;
            cache_creation_input_tokens?: number;
            output_tokens?: number;
          };
        };
        const u = data.usage;
        const usage = u
          ? {
              inputTokens: Number(u.input_tokens ?? 0),
              cacheReadTokens: Number(u.cache_read_input_tokens ?? 0),
              cacheWriteTokens: Number(u.cache_creation_input_tokens ?? 0),
              outputTokens: Number(u.output_tokens ?? 0),
            }
          : undefined;
        const text = Array.isArray(data.content)
          ? data.content
              .filter((b) => b?.type === "text" && typeof b.text === "string")
              .map((b) => b.text!)
              .join("")
          : "";
        return { ok: true, text, usage };
      }

      if (useAnthropicCompat) {
        const rawMsgs =
          params.messages && params.messages.length > 0
            ? params.messages
            : [{ role: "user", content: params.user ?? "" }];
        const anthropicTools = convertOpenAiToolsToAnthropic(params.tools);
        const anthropicMessages = convertOpenAiChatMessagesToAnthropic(rawMsgs);
        const bodyObj: Record<string, unknown> = {
          model: selectedModelId,
          max_tokens: params.maxTokens ?? 8192,
          stream: true,
          thinking: { type: "adaptive", display: "summarized" },
          output_config: { effort },
          system: [
            {
              type: "text",
              text: params.system,
              cache_control: { type: "ephemeral" },
            },
          ],
          messages: anthropicMessages,
          ...(anthropicTools
            ? {
                tools: anthropicTools,
                tool_choice: { type: params.toolChoice ?? "auto" },
              }
            : {}),
        };
        const resp = await doFetch(`${resolvedBaseUrl}/v1/messages`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-api-key": secretValue,
            "anthropic-version": "2023-06-01",
          },
          body: JSON.stringify(bodyObj),
          signal: combinedSignal,
        });
        if (!resp.ok) return { ok: false, text: "" };
        const rawBodyText = await resp.text();
        const collected = parseAnthropicMessagesResponseTextAndUsage(
          rawBodyText,
          resp.headers.get("content-type") ?? "",
        );
        return {
          ok: true,
          text: collected.text,
          ...(collected.toolCalls ? { toolCalls: collected.toolCalls } : {}),
          usage: collected.usage,
        };
      }

      const chatMessages: Array<Record<string, unknown>> = [
        { role: "system", content: params.system },
        ...(params.messages && params.messages.length > 0
          ? params.messages
          : [{ role: "user", content: params.user ?? "" }]),
      ];
      const bodyObj = {
        model: selectedModelId,
        messages: chatMessages,
        max_completion_tokens: params.maxTokens ?? 4096,
        reasoning_effort: effort,
        ...(params.tools && params.tools.length > 0
          ? { tools: params.tools, tool_choice: params.toolChoice ?? "auto" }
          : {}),
        stream: true,
        stream_options: { include_usage: true },
      };
      const resp = await doFetch(`${resolvedBaseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${secretValue}`,
        },
        body: JSON.stringify(bodyObj),
        signal: combinedSignal,
      });
      if (!resp.ok) return { ok: false, text: "" };
      const rawBodyText = await resp.text();
      const collected = parseOpenAiChatResponseTextAndUsage(
        rawBodyText,
        resp.headers.get("content-type") ?? "",
      );
      return {
        ok: true,
        text: collected.text,
        ...(collected.toolCalls ? { toolCalls: collected.toolCalls } : {}),
        usage: collected.usage,
      };
    } catch (err) {
      const timedOut =
        timeoutSignal.aborted || (err instanceof Error && err.name === "TimeoutError");
      return { ok: false, text: "", ...(timedOut ? { timedOut: true } : {}) };
    }
  };
}

function parseSkippedTopRankReasons(raw: unknown): PreDeliveryEvaluatorSkippedReason[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: PreDeliveryEvaluatorSkippedReason[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const obj = item as Record<string, unknown>;
    const docId = String(obj.doc_id ?? "").trim();
    const reason = String(obj.reason ?? "").trim();
    if (!docId || !reason) continue;
    const rawVerdict = String(obj.verdict ?? "EXCLUDE").trim().toUpperCase();
    const verdict: "EXCLUDE" | "MUST_READ" = rawVerdict === "MUST_READ" ? "MUST_READ" : "EXCLUDE";
    const rankNum =
      typeof obj.rank === "number" && Number.isFinite(obj.rank) ? Math.trunc(obj.rank) : undefined;
    out.push({
      doc_id: docId,
      ...(rankNum !== undefined ? { rank: rankNum } : {}),
      verdict,
      reason,
    });
  }
  return out.length > 0 ? out : undefined;
}

const VERIFY_READ_DOC_TOOL_SCHEMA = {
  type: "function",
  function: {
    name: "verify_read_doc",
    description:
      "Read primary UTF-8 line ranges of an unread candidate document or truncated/partial read document before ruling it out or approving/rejecting claims.",
    parameters: {
      type: "object",
      properties: {
        doc_id: { type: "string", description: "Target document ID to inspect read-only." },
        start_line: { type: "integer", description: "Optional 1-based start line (default 1)." },
        end_line: { type: "integer", description: "Optional 1-based end line (default start_line + 119)." },
        reason: { type: "string", description: "Short audit reason for inspecting this document." },
      },
      required: ["doc_id"],
    },
  },
};

const VERIFY_COMPUTE_TOOL_SCHEMA = {
  type: "function",
  function: {
    name: "verify_compute",
    description:
      "Run deterministic calendar date arithmetic, event sorting, or exact math evaluation to audit dates, counts, or quantitative claims in the draft.",
    parameters: {
      type: "object",
      properties: {
        operation: {
          type: "string",
          enum: ["date_diff", "date_offset", "sort_events", "eval_math"],
        },
        start_date: { type: "string" },
        end_date: { type: "string" },
        unit: { type: "string", enum: ["days", "weeks", "months", "years"] },
        base_date: { type: "string" },
        delta: { type: "number" },
        events: {
          type: "array",
          items: {
            type: "object",
            properties: { label: { type: "string" }, date: { type: "string" } },
            required: ["label", "date"],
          },
        },
        expression: { type: "string" },
      },
      required: ["operation"],
    },
  },
};

/**
 * Create a lightweight same-tier Pre-Delivery Rubric Evaluator (non-vetoing,
 * fail-open) that audits drafts against surfaced candidates and read excerpts once before settle.
 */
export function createPreDeliveryEvaluator(
  opts?: AuxiliaryChatOpts,
): (input: PreDeliveryEvaluatorInput) => Promise<PreDeliveryEvaluatorResult> {
  const repoRoot = opts?.repoRoot ?? resolveRepoRoot();
  const runtimeEnv = resolveRuntimeEnv(process.env, repoRoot);
  const selectedModelId = opts?.modelId ?? opts?.glmModelId ?? runtimeEnv.verifierModel;
  const isLegacyGlm = selectedModelId.startsWith("glm-");
  const invoke = createAuxiliaryModelCaller({ ...opts, repoRoot });

  return async (input: PreDeliveryEvaluatorInput): Promise<PreDeliveryEvaluatorResult> => {
    const protocolHeader = input.answerableOnly
      ? [
          `## Retrieval Policy: Answerable-Only QA\nEvery question in this task expects a grounded answer from the corpus. NEVER approve or ask for \\boxed{Insufficient evidence}. If the draft abstained, return "verdict": "REVISE" instructing the agent to commit its best corpus-grounded entity/answer from read excerpts (closing weak/co-occurrence/biographical bridges cleanly) or run 1 more targeted search.`,
        ]
      : [];
    const diagSections: string[] = [];
    if (input.readButUncitedDocs && input.readButUncitedDocs.length > 0) {
      diagSections.push(
        `## Read-But-Uncited Primary Docs (${input.readButUncitedDocs.length})\n` +
          input.readButUncitedDocs.map((d) => `- ${d.doc_id} "${d.title}"`).join("\n"),
      );
    }
    if (input.truncatedExcerptDocIds && input.truncatedExcerptDocIds.length > 0) {
      diagSections.push(
        `## Truncated Excerpt Docs (full primary text was clipped above; inspect omitted sections via \`verify_read_doc\` if needed)\n- ${input.truncatedExcerptDocIds.join(", ")}`,
      );
    }
    const baseSections = [
      ...protocolHeader,
      `## Original Question (Q0)\n${input.question}`,
      `## Runtime Search & Ledger Telemetry\nSearch Calls: ${input.searchCallCount ?? "unknown"} | Entity Ledger Available: ${Boolean(input.hasEntityLedger)} (calls=${input.entityLedgerCalls ?? 0})`,
      ...(input.planStateSummary?.trim()
        ? [`## Execution Plan State\n${input.planStateSummary.trim()}`]
        : []),
      ...diagSections,
      `## Surfaced Entity Wiki / Navigation Leads (${input.surfacedWikiLeads.length})`,
      input.surfacedWikiLeads.length > 0
        ? input.surfacedWikiLeads
            .map(
              (w) =>
                `- [${w.is_read ? "READ" : "UNREAD"}] ${w.doc_id} "${w.title}" (${w.wiki_type}) linked=${JSON.stringify(w.linked_doc_ids.slice(0, 10))} | preview=${w.preview}`,
            )
            .join("\n")
        : "(none)",
      `## Top Surfaced Search Candidates (${input.surfacedCandidates.length})`,
      input.surfacedCandidates.length > 0
        ? input.surfacedCandidates
            .map((c) => {
              const tags = [
                c.is_read ? "READ" : "UNREAD",
                ...(!c.is_read && c.skipped_higher_rank ? ["SKIPPED_HIGHER_RANK"] : []),
                ...(!c.is_read && c.same_title_as_read ? ["SAME_TITLE_AS_READ"] : []),
                ...(!c.is_read && c.referenced_by_read_doc ? ["REFERENCED_BY_READ_DOC"] : []),
              ].join("][");
              const metaPart = c.meta_badge ? ` | meta=${c.meta_badge.slice(0, 56)}` : "";
              if (c.best_rank > 20) {
                const navPart = c.nav_hint ? ` | nav=${c.nav_hint.slice(0, 70)}` : "";
                const snipPart = c.preview_snippet ? ` | snippet=${c.preview_snippet.slice(0, 100)}` : "";
                return `- Rank #${c.best_rank} [${tags}] ${c.doc_id} "${c.title}"${metaPart}${navPart}${snipPart}`;
              }
              return `- Rank #${c.best_rank} [${tags}] ${c.doc_id} "${c.title}"${metaPart}${c.nav_hint ? ` | nav=${c.nav_hint}` : ""}${c.preview_snippet ? ` | snippet=${c.preview_snippet}` : ""}`;
            })
            .join("\n")
        : "(none)",
      `## Verified Read Excerpts (${input.verifiedReadExcerpts.length})`,
      input.verifiedReadExcerpts.length > 0
        ? input.verifiedReadExcerpts
            .map((e) => {
              const cov = e.full_doc_read
                ? ` [FULL_DOC_READ ${e.read_bytes ?? e.total_bytes}/${e.total_bytes} bytes — entire document already read]`
                : typeof e.read_bytes === "number" && typeof e.total_bytes === "number"
                  ? ` [PARTIAL_READ ${e.read_bytes}/${e.total_bytes} bytes]`
                  : "";
              return `### ${e.doc_id} "${e.title}"${cov}\n${e.excerpt}`;
            })
            .join("\n\n")
        : "(none)",
      `## Candidate Draft Answer (Remaining Wall Budget ~${Math.max(0, Math.round(input.remainingWallMs / 1000))}s)\n${input.draftText}`,
    ];
    const packetNoTools = baseSections.join("\n\n");

    const verifierTools = !isLegacyGlm ? input.verifierTools : undefined;
    const activeTools = verifierTools
      ? [
          VERIFY_READ_DOC_TOOL_SCHEMA,
          ...(verifierTools.compute ? [VERIFY_COMPUTE_TOOL_SCHEMA] : []),
        ]
      : [];
    const toolProtocolBlock = verifierTools
      ? `## Verifier Audit Tools (Optional, Max 2 Rounds / 6 Reads)\nYou have read-only \`verify_read_doc\`${verifierTools.compute ? " and `verify_compute`" : ""} to verify questionable high-rank unread candidates, \`[PARTIAL_READ]\` / truncated docs, read-but-uncited docs, or dates/counts before deciding PASS vs REVISE. Never rely on preview snippets or truncated excerpts to reject a grounded claim or guess EXCLUDE — inspect primary lines first. Only return REVISE with objective evidence from primary lines (citing \`[doc_id#Lx-Ly]\`), computed results, or an unclosed step (do not force retraction on speculation). Put any unread \`doc_id\` needing full main-agent reading in \`target_doc_ids\`.`
      : "";
    const packetWithTools = toolProtocolBlock ? `${packetNoTools}\n\n${toolProtocolBlock}` : packetNoTools;

    const systemPrompt =
      opts?.systemPromptOverride?.trim() || PRE_DELIVERY_EVALUATOR_SYSTEM_PROMPT;

    let finalText = "";
    const totalUsage = { inputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 0 };
    let hasUsage = false;
    const accumulateUsage = (u?: PreDeliveryEvaluatorResult["usage"]) => {
      if (!u) return;
      hasUsage = true;
      totalUsage.inputTokens += u.inputTokens;
      totalUsage.cacheReadTokens += u.cacheReadTokens;
      totalUsage.cacheWriteTokens += u.cacheWriteTokens;
      totalUsage.outputTokens += u.outputTokens;
    };

    let auditToolCalls = 0;
    const auditDocsInspected = new Set<string>();

    if (!verifierTools || activeTools.length === 0) {
      const res = await invoke({
        system: systemPrompt,
        user: packetNoTools,
        maxTokens: 8192,
        signal: input.signal,
      });
      if (!res.ok) return { verdict: "PASS", parseFallback: true, ...(res.timedOut ? { timedOut: true } : {}) };
      accumulateUsage(res.usage);
      finalText = res.text;
    } else {
      const conversation: Array<Record<string, unknown>> = [
        { role: "user", content: packetWithTools },
      ];
      const maxToolRounds = 2;
      let docReadsCount = 0;
      let computeCallsCount = 0;

      for (let round = 0; round <= maxToolRounds; round += 1) {
        const allowToolsThisTurn = round < maxToolRounds && docReadsCount < 6;
        const res = await invoke({
          system: systemPrompt,
          messages: conversation,
          ...(allowToolsThisTurn ? { tools: activeTools, toolChoice: "auto" as const } : {}),
          maxTokens: 8192,
          signal: input.signal,
        });
        if (!res.ok) {
          if (round === 0) {
            const fallbackRes = await invoke({
              system: systemPrompt,
              user: packetNoTools,
              maxTokens: 8192,
              signal: input.signal,
            });
            if (!fallbackRes.ok) {
              return {
                verdict: "PASS",
                parseFallback: true,
                ...(fallbackRes.timedOut || res.timedOut ? { timedOut: true } : {}),
              };
            }
            accumulateUsage(fallbackRes.usage);
            finalText = fallbackRes.text;
            break;
          }
          return {
            verdict: "PASS",
            parseFallback: true,
            ...(res.timedOut ? { timedOut: true } : {}),
            ...(auditToolCalls > 0 ? { auditToolCalls } : {}),
            ...(auditDocsInspected.size > 0 ? { auditDocsInspected: [...auditDocsInspected] } : {}),
            ...(hasUsage ? { usage: totalUsage } : {}),
          };
        }
        accumulateUsage(res.usage);

        if (allowToolsThisTurn && res.toolCalls && res.toolCalls.length > 0) {
          conversation.push({
            role: "assistant",
            content: res.text ? res.text : null,
            tool_calls: res.toolCalls.map((tc) => ({
              id: tc.id,
              type: "function",
              function: { name: tc.name, arguments: tc.arguments },
            })),
          });
          for (const tc of res.toolCalls) {
            let parsedArgs: Record<string, unknown> = {};
            try {
              const rawObj = JSON.parse(tc.arguments);
              if (rawObj && typeof rawObj === "object" && !Array.isArray(rawObj)) {
                parsedArgs = rawObj as Record<string, unknown>;
              }
            } catch {
              parsedArgs = {};
            }
            let toolOutput = "";
            if (tc.name === "verify_read_doc") {
              if (docReadsCount >= 6) {
                toolOutput =
                  "[BudgetCap] Max 6 verify_read_doc calls reached. Output your final STRICT JSON audit verdict now.";
              } else {
                const docId = String(parsedArgs.doc_id ?? "").trim();
                const startLine =
                  typeof parsedArgs.start_line === "number" ? Math.trunc(parsedArgs.start_line) : undefined;
                const endLine =
                  typeof parsedArgs.end_line === "number" ? Math.trunc(parsedArgs.end_line) : undefined;
                const reason =
                  typeof parsedArgs.reason === "string" ? parsedArgs.reason.trim() : undefined;
                docReadsCount += 1;
                auditToolCalls += 1;
                if (docId) auditDocsInspected.add(docId);
                try {
                  toolOutput = await verifierTools.readDocLines({
                    doc_id: docId,
                    ...(startLine !== undefined ? { start_line: startLine } : {}),
                    ...(endLine !== undefined ? { end_line: endLine } : {}),
                    ...(reason ? { reason } : {}),
                  });
                } catch (err) {
                  toolOutput = `[ToolError] verify_read_doc failed: ${err instanceof Error ? err.message : String(err)}`;
                }
              }
            } else if (tc.name === "verify_compute" && verifierTools.compute) {
              if (computeCallsCount >= 4) {
                toolOutput =
                  "[BudgetCap] Max 4 verify_compute calls reached. Output your final STRICT JSON audit verdict now.";
              } else {
                computeCallsCount += 1;
                auditToolCalls += 1;
                try {
                  toolOutput = await verifierTools.compute(parsedArgs);
                } catch (err) {
                  toolOutput = `[ToolError] verify_compute failed: ${err instanceof Error ? err.message : String(err)}`;
                }
              }
            } else {
              toolOutput = `[UnknownTool] Tool '${tc.name}' is not available in read-only audit mode.`;
            }
            conversation.push({
              role: "tool",
              tool_call_id: tc.id,
              content: toolOutput,
            });
          }
          if (round + 1 === maxToolRounds) {
            conversation.push({
              role: "user",
              content: "Output your final STRICT JSON audit verdict now.",
            });
          }
          continue;
        }

        finalText = res.text;
        break;
      }
    }

    const usageOut = hasUsage ? totalUsage : undefined;
    const auditMeta = {
      ...(auditToolCalls > 0 ? { auditToolCalls } : {}),
      ...(auditDocsInspected.size > 0 ? { auditDocsInspected: [...auditDocsInspected] } : {}),
    };
    const parsed = extractOutermostJsonObject(finalText);
    if (!parsed) return { verdict: "PASS", parseFallback: true, ...auditMeta, usage: usageOut };

    const rawVerdict = String(parsed.verdict ?? "").trim().toUpperCase();
    let guidance =
      typeof parsed.actionable_guidance === "string" ? parsed.actionable_guidance.trim() : "";
    const rationale =
      typeof parsed.brief_audit_notes === "string" ? parsed.brief_audit_notes.trim() : undefined;
    let targetDocIds = Array.isArray(parsed.target_doc_ids)
      ? parsed.target_doc_ids.map((x) => String(x ?? "").trim()).filter(Boolean)
      : undefined;
    const skippedTopRankReasons = parseSkippedTopRankReasons(parsed.skipped_top_rank_reasons);
    const compassAuditMarkdown =
      typeof parsed.compass_audit_markdown === "string" && parsed.compass_audit_markdown.trim()
        ? parsed.compass_audit_markdown.trim()
        : undefined;
    const sec2Audit = compassAuditMarkdown
      ? (compassAuditMarkdown.match(
          /##\s*2\.\s*Step-by-Step Evidence Audit([\s\S]*?)(?=##\s*3\.|$)/i,
        )?.[1] ?? compassAuditMarkdown)
      : "";
    const hasStructuredMismatch =
      !input.answerableOnly && /\b(MISMATCH|PREMISE_REFUTED)\b/i.test(sec2Audit);
    const premiseMismatchDetected =
      !input.answerableOnly &&
      (parsed.premise_mismatch_detected === true || hasStructuredMismatch);
    const mustReadItems = (skippedTopRankReasons ?? []).filter((r) => r.verdict === "MUST_READ");

    if (mustReadItems.length > 0) {
      targetDocIds = [...new Set([...(targetDocIds ?? []), ...mustReadItems.map((m) => m.doc_id)])];
      if (rawVerdict !== "REVISE" || guidance.length === 0) {
        const reasonSummary = mustReadItems
          .map((m) => `${m.rank ? `Rank #${m.rank} ` : ""}${m.doc_id}: ${m.reason}`)
          .join("; ");
        guidance = `Read skipped high-rank candidate(s) via \`read_node\` before finalizing: ${reasonSummary}`;
      }
    }

    if ((rawVerdict === "REVISE" || mustReadItems.length > 0) && guidance.length > 0) {
      return {
        verdict: "REVISE",
        rationale,
        actionableGuidance: guidance,
        targetDocIds,
        skippedTopRankReasons,
        ...(compassAuditMarkdown ? { compassAuditMarkdown } : {}),
        ...(premiseMismatchDetected ? { premiseMismatchDetected } : {}),
        ...auditMeta,
        usage: usageOut,
      };
    }
    return {
      verdict: "PASS",
      rationale,
      targetDocIds,
      skippedTopRankReasons,
      ...(compassAuditMarkdown ? { compassAuditMarkdown } : {}),
      ...(premiseMismatchDetected ? { premiseMismatchDetected } : {}),
      ...auditMeta,
      usage: usageOut,
    };
  };
}

export const CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT = `You are a Checklist-Verified Clean-Context Synthesizer.
You receive the original question, verified primary UTF-8 read excerpts (with all intermediate search chatter removed), and optionally a Main Agent Draft Answer.
When a Main Agent Draft Answer is provided, operate as a **Non-Destructive Additive Completeness Polisher**:
  - Preserve every grounded entity, value, role/title, mechanism, scope/configuration, contrast, and supporting detail verified in [PRIMARY] excerpts; ONLY add omitted grounded facts, branches, steps, or citations or repair factual/subject errors proved by [PRIMARY] excerpts.
  - Never flip a corpus-grounded answer in the draft into abstention unless [PRIMARY] excerpts directly contradict the premise (e.g., Speaker B vs. Speaker A) or prove a required defining entity or hop is absent across all excerpts.
Before writing your response, verify silently against all 4 checklist items:
  (1) Every sub-question, condition, and quantitative metric asked.
  (2) Every prerequisite, sequential step, parameter/version, and platform/edition branch.
  (3) All distinct items in open-set lists or compound causal reasons across chronological sessions (preserving latest active updates vs. superseded states).
  (4) Exact speaker/owner identity match and complete multi-hop closure across [PRIMARY] excerpts.
Write ONLY the clean, complete final Markdown prose answer without XML tags — NEVER wrap your answer in a JSON object.

Rules:
1. Primary Corpus Supremacy: Rely ONLY on [PRIMARY] read excerpts below (treat [WIKI_CARD] only as navigation context; never invent facts from memory).
2. Complete Synthesis (Zero Omission): Answer EVERY sub-question, constraint, metric, prerequisite, step, applicable mode/branch (e.g., streaming vs. non-streaming, primary vs. fallback), verbatim config/flag/table/event ID, numeric threshold, enumerated item, compound reason, and latest chronological update present in the read excerpts, preserving source causal/temporal links and conjunctive \`A and B\` requirements (never relaxing \`both A and B\` into \`A or B\`).
3. Natural Deduction vs. Strict Abstention:
   - Close multi-hop chains via unambiguous, corpus-backed functional, categorical, or geographic equivalence (e.g., <City> -> <Country>, <Title/Role> -> institution/entity grounded in context, calendar arithmetic, latest chronological update) rather than abstaining over minor wording nuances when [PRIMARY] excerpts establish the event or entity.
   - Abstain cleanly ONLY when a defining bridge entity, speaker/entity identity (e.g., Speaker B vs. Speaker A), or core corpus-specific fact is genuinely absent or contradicted across ALL read excerpts. Distinguish [USER] confirmed facts from generic [ASSISTANT] estimates or templates.
4. Citations & Formatting: Cite primary excerpts inline using exact [doc_id#Lstart-Lend] line ranges.
   - When the user question requests an exact canonical wrapper (such as \\boxed{...}):
     * Check \`Target Focus\` first so an intermediate bridge entity or secondary duration never replaces the exact asked target/attribute/timeframe inside \\boxed{...}.
     * Place ONLY the exact minimal plain-text verbatim answer span from [PRIMARY] excerpts inside \\boxed{...}—preserving verbatim spelling, number wording, and dates—EXCEPT when [PRIMARY] text uses a relative/deictic time phrase ("today", "yesterday", "last Friday", "two days ago", "this/last/next month", "last year"), anchor it to the excerpt's header date and place the resolved absolute calendar date/month/year inside \\boxed{...}.
     * NEVER put parenthetical glosses, acronyms, years, unit conversions, aliases (e.g., use <Name> rather than <Name> (<Acronym>); <Event> rather than <Event> (<Year>); <Measure> rather than <Measure> (<Conversion>)), unrequested geographic suffixes, trailing punctuation, or LaTeX wrappers (\\text{...}, \\$, \\ ) inside \\boxed{...}.
     * Keep citations, qualifying context, aliases, and concise 1-2 sentence grounded explanations OUTSIDE \\boxed{...}.
   - For open-ended procedural, troubleshooting, or multi-metric questions, deliver a thorough structured direct answer with all verified specifics and inline [doc_id#Lstart-Lend] citations (no follow-up questions).
   - Respond in the exact language of the question.`;

/**
 * Strip stray LaTeX wrappers (`\text{...}`, `\ `) inside `\boxed{...}` so
 * CleanContextFinalizer outputs plain ASCII boxed spans.
 */
export function sanitizeBoxedLatex(text: string): string {
  return text.replace(/\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}/g, (_full, inner: string) => {
    let cleaned = inner.trim();
    const textWrap = cleaned.match(/^\\text\{([\s\S]*)\}$/);
    if (textWrap) {
      cleaned = textWrap[1]!.trim();
    }
    cleaned = cleaned.replace(/\\\s+/g, " ");
    return `\\boxed{${cleaned}}`;
  });
}

/**
 * Create a Checklist-Verified Clean-Context Finalizer (arm2_v2) that synthesizes the standalone
 * final answer exclusively from proportionally budgeted verified read excerpts.
 */
export function createCleanContextFinalizer(
  opts?: AuxiliaryChatOpts,
): (input: CleanContextFinalizerInput) => Promise<CleanContextFinalizerResult> {
  const invoke = createAuxiliaryModelCaller({ thinkingLevel: "medium", timeoutMs: 90_000, ...opts });

  return async (input: CleanContextFinalizerInput): Promise<CleanContextFinalizerResult> => {
    if (input.verifiedReadExcerpts.length === 0) {
      return { text: "" };
    }
    const excerptsText = input.verifiedReadExcerpts
      .map((e) => {
        const isWiki = e.doc_id.startsWith("wiki_");
        const tag = isWiki ? "[WIKI_CARD — secondary navigation only]" : "[PRIMARY]";
        const cov = e.full_doc_read ? "FULL_DOC" : "PARTIAL_READ";
        return `### ${tag} ${e.doc_id} | "${e.title}" (${cov})\n${e.excerpt}`;
      })
      .join("\n\n");
    const trimmedDraft = input.draftAnswer?.trim();
    const draftSection = trimmedDraft
      ? `\n\n## Main Agent Draft Answer (preserve grounded details; add missing facts; do not over-compress)\n${boundedSlice(trimmedDraft, { maxChars: 20_000, label: "finalizer_draft", mode: "head_tail" }).text}`
      : "";
    const answerableOnlySuffix = input.answerableOnly
      ? `\n\n[Retrieval Policy: Answerable-Only QA] Every question has a definite answer in the corpus. NEVER output \\boxed{Insufficient evidence}; always commit ONLY the exact minimal plain-text verbatim answer span from [PRIMARY] excerpts inside \\boxed{...} (preserve verbatim number/date wording, EXCEPT resolve relative time phrases against the source header date into an absolute calendar date/month/year; NO parenthetical acronyms/years/conversions, NO unrequested ", State/Country" or "CE", NO LaTeX wrappers like \\text{...} or \\$), and keep concise supporting explanation and [doc_id#Lstart-Lend] citations outside \\boxed{...}.`
      : "";
    const user =
      `## Question\n${input.question}\n\n## Verified Read Excerpts\n${excerptsText}${draftSection}${answerableOnlySuffix}\n\n` +
      `Verify silently against all 4 checklist items so zero grounded details, steps, items, or numbers are omitted, and no false abstention or speaker mismatch slips through. Output only the clean final response.`;

    const systemPrompt =
      opts?.systemPromptOverride?.trim() || CLEAN_CONTEXT_FINALIZER_SYSTEM_PROMPT;
    const res = await invoke({
      system: systemPrompt,
      user,
      maxTokens: 8192,
      signal: input.signal,
    });
    if (!res.ok) return { text: "", usage: res.usage };
    const cleanText = res.text.replace(/<audit>[\s\S]*?<\/audit>\s*/gi, "").trim();
    return { text: cleanText, usage: res.usage };
  };
}
