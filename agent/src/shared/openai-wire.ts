/**
 * Pure OpenAI-Compatible Wire & Thinking-Level Parsing Utilities (`shared/openai-wire.ts`)
 *
 * Layer-0 shared utilities with ZERO dependencies on `llm`, `pi-ai`, `harness`, or `retrieval`.
 */

import { CANONICAL_OPENAI_COMPAT_DEFAULT_BASE_URL } from "./effective-config.ts";

export const OPENAI_COMPAT_DEFAULT_BASE_URL = CANONICAL_OPENAI_COMPAT_DEFAULT_BASE_URL;

export type GlmThinkingLevel = "low" | "medium" | "high" | "max";
export type GlmThinkingWireMode = "adaptive_effort" | "glm_effort" | "native";

export function mapGlmThinkingToPiLevel(
  level: GlmThinkingLevel = "medium",
): "low" | "medium" | "high" {
  if (level === "max") return "high";
  return level;
}

export function extractOutermostJsonObject(raw: string): Record<string, unknown> | undefined {
  const start = raw.indexOf("{");
  const end = raw.lastIndexOf("}");
  if (start < 0 || end <= start) {
    return undefined;
  }
  try {
    const parsed = JSON.parse(raw.slice(start, end + 1));
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : undefined;
  } catch {
    return undefined;
  }
}

export interface OpenAiChatToolCall {
  id: string;
  name: string;
  arguments: string;
}

export interface OpenAiChatSseCollected {
  text: string;
  toolCalls?: OpenAiChatToolCall[];
  usage?: {
    inputTokens: number;
    cacheReadTokens: number;
    cacheWriteTokens: number;
    outputTokens: number;
  };
}

const ANTHROPIC_COMPAT_PROVIDERS = new Set([
  "anthropic",
  "anthropic_compat",
  "anthropic-compat",
  "anthropic_messages",
  "anthropic-messages",
]);

export function isAnthropicCompatProvider(provider: string | undefined): boolean {
  if (!provider) return false;
  return ANTHROPIC_COMPAT_PROVIDERS.has(provider.trim().toLowerCase());
}

export function parseAnthropicMessagesResponseTextAndUsage(
  rawText: string,
  contentType: string,
): OpenAiChatSseCollected {
  const trimmed = rawText.trim();
  const isSse =
    contentType.toLowerCase().includes("text/event-stream") ||
    trimmed.startsWith("event:") ||
    trimmed.startsWith("data:");

  if (!isSse) {
    const data = JSON.parse(rawText) as {
      content?: Array<{
        type?: unknown;
        text?: unknown;
        id?: unknown;
        name?: unknown;
        input?: unknown;
      }>;
      usage?: {
        input_tokens?: number;
        cache_creation_input_tokens?: number;
        cache_read_input_tokens?: number;
        output_tokens?: number;
      };
    };
    const parts: string[] = [];
    const toolCalls: OpenAiChatToolCall[] = [];
    for (const block of data.content ?? []) {
      if (!block || typeof block !== "object") continue;
      if (block.type === "text" && typeof block.text === "string") {
        parts.push(block.text);
      } else if (block.type === "tool_use" && typeof block.name === "string" && block.name.trim()) {
        toolCalls.push({
          id: typeof block.id === "string" && block.id.trim() ? block.id.trim() : `toolu_${toolCalls.length}`,
          name: block.name.trim(),
          arguments:
            block.input && typeof block.input === "object"
              ? JSON.stringify(block.input)
              : typeof block.input === "string"
                ? block.input
                : "{}",
        });
      }
    }
    const u = data.usage;
    const usage = u
      ? {
          inputTokens: Number(u.input_tokens ?? 0),
          cacheReadTokens: Number(u.cache_read_input_tokens ?? 0),
          cacheWriteTokens: Number(u.cache_creation_input_tokens ?? 0),
          outputTokens: Number(u.output_tokens ?? 0),
        }
      : undefined;
    return {
      text: parts.join(""),
      ...(toolCalls.length > 0 ? { toolCalls } : {}),
      usage,
    };
  }

  const parts: string[] = [];
  const activeToolCalls = new Map<number, OpenAiChatToolCall>();
  const usageAccum = {
    inputTokens: 0,
    cacheReadTokens: 0,
    cacheWriteTokens: 0,
    outputTokens: 0,
  };
  let hasUsage = false;

  for (const line of rawText.split(/\r?\n/)) {
    const s = line.trim();
    if (!s || s.startsWith(":") || s.startsWith("event:")) continue;
    if (!s.startsWith("data:")) continue;
    const payload = s.slice(5).trim();
    if (!payload || payload === "[DONE]") continue;
    try {
      const ev = JSON.parse(payload) as {
        type?: string;
        index?: number;
        message?: {
          usage?: {
            input_tokens?: number;
            cache_creation_input_tokens?: number;
            cache_read_input_tokens?: number;
            output_tokens?: number;
          };
        };
        content_block?: {
          type?: string;
          id?: string;
          name?: string;
          input?: unknown;
        };
        delta?: {
          type?: string;
          text?: string;
          partial_json?: string;
        };
        usage?: {
          input_tokens?: number;
          cache_creation_input_tokens?: number;
          cache_read_input_tokens?: number;
          output_tokens?: number;
        };
      };

      const mergeUsage = (u?: {
        input_tokens?: number;
        cache_creation_input_tokens?: number;
        cache_read_input_tokens?: number;
        output_tokens?: number;
      }) => {
        if (!u) return;
        hasUsage = true;
        if (typeof u.input_tokens === "number") usageAccum.inputTokens = u.input_tokens;
        if (typeof u.cache_read_input_tokens === "number") {
          usageAccum.cacheReadTokens = u.cache_read_input_tokens;
        }
        if (typeof u.cache_creation_input_tokens === "number") {
          usageAccum.cacheWriteTokens = u.cache_creation_input_tokens;
        }
        if (typeof u.output_tokens === "number") usageAccum.outputTokens = u.output_tokens;
      };

      if (ev.type === "message_start" && ev.message?.usage) {
        mergeUsage(ev.message.usage);
      } else if (ev.type === "content_block_start" && ev.content_block) {
        if (
          ev.content_block.type === "tool_use" &&
          typeof ev.content_block.name === "string" &&
          ev.content_block.name.trim()
        ) {
          const idx = typeof ev.index === "number" ? Math.trunc(ev.index) : activeToolCalls.size;
          const initialArgs =
            ev.content_block.input &&
            typeof ev.content_block.input === "object" &&
            Object.keys(ev.content_block.input as Record<string, unknown>).length > 0
              ? JSON.stringify(ev.content_block.input)
              : "";
          activeToolCalls.set(idx, {
            id:
              typeof ev.content_block.id === "string" && ev.content_block.id.trim()
                ? ev.content_block.id.trim()
                : `toolu_${idx}`,
            name: ev.content_block.name.trim(),
            arguments: initialArgs,
          });
        }
      } else if (ev.type === "content_block_delta" && ev.delta) {
        if (ev.delta.type === "text_delta" && typeof ev.delta.text === "string") {
          parts.push(ev.delta.text);
        } else if (
          ev.delta.type === "input_json_delta" &&
          typeof ev.delta.partial_json === "string" &&
          typeof ev.index === "number"
        ) {
          const existing = activeToolCalls.get(Math.trunc(ev.index));
          if (existing) {
            existing.arguments += ev.delta.partial_json;
          }
        }
      } else if (ev.type === "message_delta" && ev.usage) {
        mergeUsage(ev.usage);
      } else if (ev.usage) {
        mergeUsage(ev.usage);
      }
    } catch {
      // Ignore partial/keepalive JSON lines
    }
  }

  const toolCalls = [...activeToolCalls.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, tc]) => ({
      id: tc.id,
      name: tc.name,
      arguments: tc.arguments.trim() || "{}",
    }));

  return {
    text: parts.join(""),
    ...(toolCalls.length > 0 ? { toolCalls } : {}),
    usage: hasUsage ? usageAccum : undefined,
  };
}

export function parseOpenAiChatResponseTextAndUsage(
  rawText: string,
  contentType: string,
): OpenAiChatSseCollected {
  const trimmed = rawText.trim();
  const isSse = contentType.toLowerCase().includes("text/event-stream") || trimmed.startsWith("data:");
  if (!isSse) {
    const data = JSON.parse(rawText) as {
      choices?: Array<{
        message?: {
          content?: unknown;
          tool_calls?: Array<{
            id?: unknown;
            function?: { name?: unknown; arguments?: unknown };
          }>;
        };
      }>;
      usage?: {
        prompt_tokens?: number;
        completion_tokens?: number;
        prompt_tokens_details?: { cached_tokens?: number };
      };
    };
    const msg = data.choices?.[0]?.message;
    const rawContent = msg?.content;
    const text =
      typeof rawContent === "string"
        ? rawContent
        : Array.isArray(rawContent)
          ? rawContent
              .filter(
                (b): b is { type?: string; text?: string } =>
                  Boolean(b) && typeof b === "object" && typeof (b as { text?: unknown }).text === "string",
              )
              .map((b) => b.text!)
              .join("")
          : "";
    const toolCalls: OpenAiChatToolCall[] = [];
    if (Array.isArray(msg?.tool_calls)) {
      for (const tc of msg.tool_calls) {
        const name = typeof tc?.function?.name === "string" ? tc.function.name.trim() : "";
        if (!name) continue;
        toolCalls.push({
          id: typeof tc?.id === "string" && tc.id.trim() ? tc.id.trim() : `call_${toolCalls.length}`,
          name,
          arguments: typeof tc?.function?.arguments === "string" ? tc.function.arguments : "{}",
        });
      }
    }
    const u = data.usage;
    const usage = u
      ? {
          inputTokens: Number(u.prompt_tokens ?? 0),
          cacheReadTokens: Number(u.prompt_tokens_details?.cached_tokens ?? 0),
          cacheWriteTokens: 0,
          outputTokens: Number(u.completion_tokens ?? 0),
        }
      : undefined;
    return {
      text,
      ...(toolCalls.length > 0 ? { toolCalls } : {}),
      usage,
    };
  }

  const parts: string[] = [];
  const toolCallsByIndex = new Map<number, OpenAiChatToolCall>();
  let usage: OpenAiChatSseCollected["usage"];
  for (const line of rawText.split(/\r?\n/)) {
    const s = line.trim();
    if (!s || s.startsWith(":") || !s.startsWith("data:")) continue;
    const payload = s.slice(5).trim();
    if (payload === "[DONE]") break;
    try {
      const chunk = JSON.parse(payload) as {
        choices?: Array<{
          delta?: {
            content?: unknown;
            tool_calls?: Array<{
              index?: unknown;
              id?: unknown;
              function?: { name?: unknown; arguments?: unknown };
            }>;
          };
        }>;
        usage?: {
          prompt_tokens?: number;
          completion_tokens?: number;
          prompt_tokens_details?: { cached_tokens?: number };
        };
      };
      const delta = chunk.choices?.[0]?.delta;
      if (typeof delta?.content === "string") {
        parts.push(delta.content);
      }
      if (Array.isArray(delta?.tool_calls)) {
        for (let i = 0; i < delta.tool_calls.length; i += 1) {
          const tc = delta.tool_calls[i]!;
          const idx =
            typeof tc.index === "number" && Number.isFinite(tc.index) ? Math.trunc(tc.index) : i;
          const existing = toolCallsByIndex.get(idx) ?? {
            id: `call_${idx}`,
            name: "",
            arguments: "",
          };
          if (typeof tc.id === "string" && tc.id.trim()) {
            existing.id = tc.id.trim();
          }
          if (typeof tc.function?.name === "string" && tc.function.name.trim()) {
            existing.name += tc.function.name;
          }
          if (typeof tc.function?.arguments === "string") {
            existing.arguments += tc.function.arguments;
          }
          toolCallsByIndex.set(idx, existing);
        }
      }
      if (chunk.usage) {
        usage = {
          inputTokens: Number(chunk.usage.prompt_tokens ?? 0),
          cacheReadTokens: Number(chunk.usage.prompt_tokens_details?.cached_tokens ?? 0),
          cacheWriteTokens: 0,
          outputTokens: Number(chunk.usage.completion_tokens ?? 0),
        };
      }
    } catch {
      // Ignore partial/non-JSON keepalive lines
    }
  }
  const toolCalls = [...toolCallsByIndex.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, v]) => ({
      id: v.id,
      name: v.name.trim(),
      arguments: v.arguments || "{}",
    }))
    .filter((v) => v.name.length > 0);
  return {
    text: parts.join(""),
    ...(toolCalls.length > 0 ? { toolCalls } : {}),
    usage,
  };
}

function sanitizeJsonSchemaNodeForGlm(node: unknown): unknown {
  if (Array.isArray(node)) {
    return node.map((item) => sanitizeJsonSchemaNodeForGlm(item));
  }
  if (typeof node !== "object" || node === null) {
    return node;
  }
  const copy: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(node as Record<string, unknown>)) {
    if (key === "~optional" || key === "additionalItems") {
      continue;
    }
    if (key === "items" && Array.isArray(val)) {
      // Third-party gateways often reject Draft-07 tuple `items: [...]` arrays with 1210.
      copy.items = { type: "string" };
      continue;
    }
    copy[key] = sanitizeJsonSchemaNodeForGlm(val);
  }
  return copy;
}

/**
 * Normalize an Anthropic-protocol Messages payload for Zhipu GLM-5.3 / GLM-5.3-Flash (`/api/anthropic`).
 * Default `"adaptive_effort"` sends `thinking: { type: "adaptive" }` + `output_config: { effort }`
 * matching Zhipu's Anthropic-compatible `/api/anthropic/v1/messages` contract.
 */
export function normalizeGlmAnthropicRequestPayload(
  payload: unknown,
  thinkingLevel: GlmThinkingLevel = "medium",
  wireMode: GlmThinkingWireMode = "adaptive_effort",
): Record<string, unknown> | undefined {
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    return undefined;
  }
  const cloned: Record<string, unknown> = { ...(payload as Record<string, unknown>) };
  if (!String(cloned.model ?? "").startsWith("glm-")) {
    return undefined;
  }

  if (wireMode === "adaptive_effort") {
    const mappedEffort = thinkingLevel === "max" ? "high" : thinkingLevel;
    cloned.thinking = { type: "adaptive" };
    cloned.output_config = { effort: mappedEffort };
    if ("reasoning_effort" in cloned) {
      delete cloned.reasoning_effort;
    }
  } else if (wireMode === "glm_effort") {
    const mappedEffort = thinkingLevel === "max" ? "high" : thinkingLevel;
    cloned.thinking = { type: "enabled" };
    cloned.reasoning_effort = mappedEffort;
  }

  if (Array.isArray(cloned.tools)) {
    cloned.tools = cloned.tools.map((tool) => {
      if (typeof tool !== "object" || tool === null) return tool;
      const t = { ...(tool as Record<string, unknown>) };
      delete t.eager_input_streaming;
      if (t.input_schema !== undefined) {
        t.input_schema = sanitizeJsonSchemaNodeForGlm(t.input_schema);
      }
      return t;
    });
  }

  // Strip Anthropic-specific fields that third-party Anthropic-compatible gateways reject.
  if ("betas" in cloned) {
    delete cloned.betas;
  }
  if ("context_management" in cloned) {
    delete cloned.context_management;
  }
  if ("metadata" in cloned && cloned.metadata === undefined) {
    delete cloned.metadata;
  }

  return cloned;
}
