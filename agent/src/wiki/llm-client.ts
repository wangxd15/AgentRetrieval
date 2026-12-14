/**
 * Disk-cached async OpenAI/Anthropic-compatible LLM client for Entity Wiki compilation (`wiki/llm-client.ts`).
 *
 * Uses built-in `fetch` + Layer-0 wire parsers from `../shared/openai-wire.ts` with zero
 * Python dependencies and zero imports from `src/llm/`, `src/harness/`, or `src/ingest/`.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { resolveRuntimeEnv } from "../shared/effective-config.ts";
import {
  isAnthropicCompatProvider,
  parseAnthropicMessagesResponseTextAndUsage,
  parseOpenAiChatResponseTextAndUsage,
} from "../shared/openai-wire.ts";
import {
  resolveAnthropicCompatApiKey,
  resolveOpenAiCompatApiKey,
  resolveRepoRoot,
} from "../shared/runtime-paths.ts";
import {
  atomicWriteFile,
  canonicalJson,
  DEFAULT_RETRY_BACKOFF_MS,
  RETRYABLE_STATUS_CODES,
} from "./common.ts";

export class WikiFatalLlmError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WikiFatalLlmError";
  }
}

export interface ModelUsageStats {
  model: string;
  api_calls: number;
  cache_hits: number;
  input_tokens: number;
  cache_read_tokens: number;
  output_tokens: number;
  retries: number;
  wall_ms: number;
}

export interface WikiLlmCompleteParams {
  stage: string;
  model: string;
  promptSha: string;
  prompt: string;
  systemPrompt?: string;
  effort?: string;
  maxTokens?: number;
}

export interface WikiCachedLlmClientOptions {
  cacheDir: string;
  apiKey?: string;
  baseUrl?: string;
  provider?: string;
  timeoutMs?: number;
  retryBackoffMs?: readonly number[];
  repoRoot?: string;
  fetchFn?: typeof fetch;
  stream?: boolean;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function resolveChatEndpoint(baseUrl: string, anthropicMode: boolean): string {
  const clean = baseUrl.replace(/\/+$/, "");
  if (anthropicMode) {
    if (clean.endsWith("/v1/messages")) return clean;
    if (clean.endsWith("/v1")) return `${clean}/messages`;
    return `${clean}/v1/messages`;
  }
  if (clean.endsWith("/chat/completions")) return clean;
  return `${clean}/chat/completions`;
}

function detectTruncatedFinishReason(rawText: string, anthropicMode: boolean): string | null {
  const trimmed = rawText.trim();
  if (!trimmed) return null;
  if (!trimmed.startsWith("data:") && !trimmed.startsWith("event:")) {
    try {
      const obj = JSON.parse(trimmed) as Record<string, unknown>;
      if (anthropicMode) {
        const sr = typeof obj.stop_reason === "string" ? obj.stop_reason : null;
        if (sr && sr !== "end_turn" && sr !== "stop_sequence" && sr !== "stop") return sr;
      } else {
        const choices = Array.isArray(obj.choices) ? obj.choices : [];
        const c0 = (choices[0] ?? {}) as Record<string, unknown>;
        const fr = typeof c0.finish_reason === "string" ? c0.finish_reason : null;
        if (fr && fr !== "stop" && fr !== "end_turn" && fr !== "stop_sequence") return fr;
      }
    } catch {
      return null;
    }
    return null;
  }

  let lastReason: string | null = null;
  for (const line of trimmed.split(/\r?\n/)) {
    const s = line.trim();
    if (!s.startsWith("data:")) continue;
    const payload = s.slice(5).trim();
    if (!payload || payload === "[DONE]") continue;
    try {
      const chunk = JSON.parse(payload) as Record<string, unknown>;
      if (anthropicMode) {
        const delta = (chunk.delta ?? {}) as Record<string, unknown>;
        if (typeof delta.stop_reason === "string" && delta.stop_reason) {
          lastReason = delta.stop_reason;
        }
      } else {
        const choices = Array.isArray(chunk.choices) ? chunk.choices : [];
        const c0 = (choices[0] ?? {}) as Record<string, unknown>;
        if (typeof c0.finish_reason === "string" && c0.finish_reason) {
          lastReason = c0.finish_reason;
        }
      }
    } catch {
      // ignore partial SSE control frame
    }
  }
  if (lastReason && lastReason !== "stop" && lastReason !== "end_turn" && lastReason !== "stop_sequence") {
    return lastReason;
  }
  return null;
}

export class WikiCachedLlmClient {
  readonly cacheDir: string;
  readonly provider: string;
  readonly url: string;
  readonly timeoutMs: number;
  readonly defaultModel: string;
  readonly pass1DefaultModel: string;

  private readonly explicitApiKey?: string;
  private readonly repoRoot: string;
  private readonly retryBackoffMs: readonly number[];
  private readonly fetchFn: typeof fetch;
  private readonly useStream: boolean;
  private readonly statsByStage = new Map<string, ModelUsageStats>();

  constructor(options: WikiCachedLlmClientOptions) {
    this.cacheDir = path.resolve(options.cacheDir);
    fs.mkdirSync(this.cacheDir, { recursive: true });
    this.repoRoot = options.repoRoot ?? resolveRepoRoot();
    const envCfg = resolveRuntimeEnv(process.env, this.repoRoot);
    this.provider = options.provider ?? envCfg.llmProvider;
    const anthropicMode = isAnthropicCompatProvider(this.provider);
    const baseUrl = options.baseUrl ?? (anthropicMode ? envCfg.anthropicBaseUrl : envCfg.openaiBaseUrl);
    this.url = resolveChatEndpoint(baseUrl, anthropicMode);
    this.timeoutMs = options.timeoutMs ?? 300_000;
    this.explicitApiKey = options.apiKey;
    this.retryBackoffMs = options.retryBackoffMs ?? DEFAULT_RETRY_BACKOFF_MS;
    this.fetchFn = options.fetchFn ?? globalThis.fetch;
    this.useStream = options.stream ?? !options.fetchFn;
    this.defaultModel = envCfg.agentModel;
    this.pass1DefaultModel =
      process.env.AR_OPENAI_PREPROCESS_MODEL?.trim() ||
      process.env.AR_WIKI_PASS1_MODEL?.trim() ||
      envCfg.agentModel;
  }

  private resolveApiKey(): string {
    if (this.explicitApiKey !== undefined && this.explicitApiKey.trim().length > 0) {
      return this.explicitApiKey.trim();
    }
    const anthropicMode = isAnthropicCompatProvider(this.provider);
    const resolved = anthropicMode
      ? resolveAnthropicCompatApiKey(this.repoRoot)
      : resolveOpenAiCompatApiKey(this.repoRoot);
    if (!resolved) {
      throw new WikiFatalLlmError(
        "LLM API key unavailable for Wiki compilation (set AR_OPENAI_API_KEY / OPENAI_API_KEY / AR_ANTHROPIC_API_KEY or pass apiKey).",
      );
    }
    return resolved;
  }

  private getStat(stage: string, model: string): ModelUsageStats {
    const key = `${stage}:${model}`;
    let st = this.statsByStage.get(key);
    if (!st) {
      st = {
        model,
        api_calls: 0,
        cache_hits: 0,
        input_tokens: 0,
        cache_read_tokens: 0,
        output_tokens: 0,
        retries: 0,
        wall_ms: 0,
      };
      this.statsByStage.set(key, st);
    }
    return st;
  }

  summaryDict(): Record<string, ModelUsageStats> {
    const out: Record<string, ModelUsageStats> = {};
    for (const key of Array.from(this.statsByStage.keys()).sort()) {
      out[key] = { ...this.statsByStage.get(key)! };
    }
    return out;
  }

  close(): void {
    // No persistent socket handle needed for fetch-based client.
  }

  async complete(params: WikiLlmCompleteParams): Promise<string> {
    const { stage, model, promptSha, prompt, systemPrompt } = params;
    const effort = params.effort ?? "low";
    const effMax = params.maxTokens ?? (stage === "pass1_extract" ? 8192 : 16384);
    const anthropicMode = isAnthropicCompatProvider(this.provider);

    const cacheBody: Record<string, unknown> = anthropicMode
      ? {
          model,
          max_tokens: effMax,
          ...(systemPrompt ? { system: systemPrompt } : {}),
          messages: [{ role: "user", content: prompt }],
        }
      : {
          model,
          max_completion_tokens: effMax,
          messages: [
            ...(systemPrompt ? [{ role: "system", content: systemPrompt }] : []),
            { role: "user", content: prompt },
          ],
          reasoning_effort: effort,
        };

    const cacheKey = createHash("sha256")
      .update(`${promptSha}\0${model}\0${effort}\0${canonicalJson(cacheBody)}`)
      .digest("hex");
    const cachePath = path.join(this.cacheDir, `${cacheKey}.json`);
    const stat = this.getStat(stage, model);

    if (fs.existsSync(cachePath)) {
      try {
        const cached = JSON.parse(fs.readFileSync(cachePath, "utf-8")) as { text?: unknown };
        if (cached && typeof cached.text === "string" && cached.text.length > 0) {
          stat.cache_hits += 1;
          return cached.text;
        }
      } catch {
        // Ignore corrupt cache file and recompute cleanly
      }
    }

    const secret = this.resolveApiKey();
    const headers: Record<string, string> = anthropicMode
      ? {
          "x-api-key": secret,
          "anthropic-version": "2023-06-01",
          "Content-Type": "application/json",
        }
      : {
          Authorization: `Bearer ${secret}`,
          "Content-Type": "application/json",
        };

    const wireBody = anthropicMode
      ? { ...cacheBody, stream: this.useStream }
      : this.useStream
        ? { ...cacheBody, stream: true, stream_options: { include_usage: true } }
        : { ...cacheBody, stream: false };

    const maxAttempts = this.retryBackoffMs.length + 2;
    let lastErr: Error | null = null;

    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      const t0 = performance.now();
      let statusCode = 0;
      let rawText = "";
      let contentType = "";
      try {
        const resp = await this.fetchFn(this.url, {
          method: "POST",
          headers,
          body: JSON.stringify(wireBody),
          signal: AbortSignal.timeout(this.timeoutMs),
        });
        statusCode = resp.status;
        contentType = resp.headers.get("content-type") ?? "";
        rawText = await resp.text();
      } catch (err) {
        const errorObj = err instanceof Error ? err : new Error(String(err));
        lastErr = errorObj;
        if (attempt + 1 >= maxAttempts) {
          throw new Error(`${model} request failed after ${maxAttempts} attempts: ${errorObj.message}`);
        }
        stat.retries += 1;
        const baseDelay = this.retryBackoffMs[Math.min(attempt, this.retryBackoffMs.length - 1)] ?? 500;
        await sleep(baseDelay * (0.85 + 0.3 * Math.random()));
        continue;
      }

      const wallMs = Math.round(performance.now() - t0);
      if (statusCode !== 200) {
        const preview = rawText.slice(0, 320);
        const isFatalBalance =
          preview.includes('"code":"1113"') ||
          preview.includes('"code": "1113"') ||
          preview.includes("[1113]") ||
          preview.includes("insufficient_quota");
        if (isFatalBalance || statusCode === 401 || statusCode === 403) {
          throw new WikiFatalLlmError(`Non-retryable LLM API HTTP ${statusCode}: ${preview}`);
        }
        if (RETRYABLE_STATUS_CODES.has(statusCode) && attempt + 1 < maxAttempts) {
          lastErr = new Error(`HTTP ${statusCode}: ${preview}`);
          stat.retries += 1;
          const baseDelay = this.retryBackoffMs[Math.min(attempt, this.retryBackoffMs.length - 1)] ?? 500;
          await sleep(baseDelay * (0.85 + 0.3 * Math.random()));
          continue;
        }
        throw new Error(`LLM API HTTP ${statusCode}: ${preview}`);
      }

      const parsed = anthropicMode
        ? parseAnthropicMessagesResponseTextAndUsage(rawText, contentType)
        : parseOpenAiChatResponseTextAndUsage(rawText, contentType);
      const truncatedReason = detectTruncatedFinishReason(rawText, anthropicMode);

      stat.api_calls += 1;
      stat.input_tokens += parsed.usage?.inputTokens ?? 0;
      stat.cache_read_tokens += parsed.usage?.cacheReadTokens ?? 0;
      stat.output_tokens += parsed.usage?.outputTokens ?? 0;
      stat.wall_ms += wallMs;

      if (truncatedReason) {
        lastErr = new Error(`Truncated ${model} reply finish_reason=${truncatedReason}`);
        if (attempt + 1 < maxAttempts) {
          stat.retries += 1;
          continue;
        }
        throw lastErr;
      }

      if (!parsed.text) {
        throw new Error(`Empty content block from ${model} API`);
      }

      atomicWriteFile(cachePath, JSON.stringify({ text: parsed.text }));
      return parsed.text;
    }

    throw new Error(`Exhausted retries for ${model}: ${lastErr?.message ?? "unknown error"}`);
  }
}
