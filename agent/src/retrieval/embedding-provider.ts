/**
 * OpenAI-Compatible & Local Embedding Provider (`retrieval/embedding-provider.ts`)
 *
 * Zero-wheel adapter targeting `/v1/embeddings` (`llama-server`, `vLLM`, `embeddinggemma.c`,
 * or hosted OpenAI-compatible endpoints) with length-bucketed micro-batching, Matryoshka (MRL)
 * dimension truncation + L2 re-normalization, loopback ambient-proxy bypass, redirect refusal,
 * response schema & finite/unit-norm validation, and multimodal image/text payload support.
 */

import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import type {
  EmbeddingMultimodalInput,
  EmbeddingProfile,
  EmbeddingProvider,
} from "../contracts/retrieval.ts";

const NORM_TOLERANCE = 1e-3;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
const MAX_RESPONSE_BYTES = 4 * 1024 * 1024;
const MAX_BATCH_BYTES = 16 * 1024 * 1024;
const MAX_TEXT_BYTES = 32_768;
const MAX_MULTIMODAL_BATCH = 32;

export class EmbeddingRequestError extends Error {
  readonly statusCode?: number;

  constructor(message: string, statusCode?: number) {
    super(message);
    this.name = "EmbeddingRequestError";
    if (statusCode !== undefined) {
      this.statusCode = statusCode;
    }
  }
}

export interface OpenAICompatibleEmbeddingOptions {
  baseUrl: string;
  profile: EmbeddingProfile;
  apiKey?: string;
  timeoutMs?: number;
  batchSize?: number;
  concurrency?: number;
  queryPrefix?: string;
  documentPrefix?: string;
  fetchFn?: typeof fetch;
}

interface ParsedServiceLocation {
  endpointUrl: string;
  url: URL;
  isLoopback: boolean;
}

function normalizeHostname(hostname: string): string {
  return hostname.replace(/^\[|\]$/g, "").toLowerCase();
}

export function isLoopbackHostname(hostname: string): boolean {
  return LOOPBACK_HOSTS.has(normalizeHostname(hostname)) || LOOPBACK_HOSTS.has(hostname.toLowerCase());
}

export function normalizeEmbeddingsEndpoint(baseUrl: string): ParsedServiceLocation {
  if (typeof baseUrl !== "string" || baseUrl.trim() !== baseUrl || !baseUrl) {
    throw new Error("baseUrl must be a nonempty http(s) URL");
  }
  let parsed: URL;
  try {
    parsed = new URL(baseUrl);
  } catch {
    throw new Error("baseUrl must be a valid http(s) URL");
  }
  if (
    (parsed.protocol !== "http:" && parsed.protocol !== "https:") ||
    !parsed.hostname ||
    parsed.username !== "" ||
    parsed.password !== "" ||
    parsed.search !== "" ||
    parsed.hash !== ""
  ) {
    throw new Error("baseUrl must be an http(s) URL without credentials, query, or fragment");
  }

  const trimmedPath = parsed.pathname.replace(/\/+$/, "");
  if (trimmedPath.endsWith("/embeddings")) {
    parsed.pathname = trimmedPath;
  } else if (trimmedPath.endsWith("/v1")) {
    parsed.pathname = `${trimmedPath}/embeddings`;
  } else {
    parsed.pathname = `${trimmedPath}/v1/embeddings`;
  }

  return {
    endpointUrl: parsed.toString(),
    url: parsed,
    isLoopback: isLoopbackHostname(parsed.hostname),
  };
}

function validateEmbeddingProfile(profile: EmbeddingProfile): EmbeddingProfile {
  if (!profile || typeof profile !== "object") {
    throw new Error("profile must be an EmbeddingProfile object");
  }
  if (typeof profile.model !== "string" || profile.model.trim().length === 0 || profile.model.trim().length > 256) {
    throw new Error("profile.model must be a nonempty string <= 256 characters");
  }
  if (typeof profile.revision !== "string") {
    throw new Error("profile.revision must be a string");
  }
  if (!Number.isInteger(profile.dimension) || profile.dimension <= 0 || profile.dimension > 4096) {
    throw new Error("profile.dimension must be a positive integer <= 4096");
  }
  if (typeof profile.normalized !== "boolean") {
    throw new Error("profile.normalized must be a boolean");
  }
  if (profile.matryoshkaDim !== undefined) {
    if (!Number.isInteger(profile.matryoshkaDim) || profile.matryoshkaDim <= 0 || profile.matryoshkaDim > 4096) {
      throw new Error("profile.matryoshkaDim must be a positive integer <= 4096");
    }
    if (profile.matryoshkaDim !== profile.dimension) {
      throw new Error(
        `profile.dimension (${profile.dimension}) must equal profile.matryoshkaDim (${profile.matryoshkaDim})`,
      );
    }
  }
  return {
    ...profile,
    model: profile.model.trim(),
    metric: profile.metric ?? "cosine",
    indexType: profile.indexType ?? "flat",
    engine: profile.engine ?? "llama",
  };
}

function computeL2Norm(vec: ArrayLike<number>): number {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const v = vec[i]!;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq);
}

function l2NormalizeInPlace(vec: Float32Array): void {
  const norm = computeL2Norm(vec);
  if (!Number.isFinite(norm) || norm <= 0) {
    throw new Error("Cannot L2-normalize a zero or non-finite embedding vector");
  }
  const inv = 1.0 / norm;
  for (let i = 0; i < vec.length; i += 1) {
    vec[i] = vec[i]! * inv;
  }
}

function detectImageMime(buf: Buffer): "image/png" | "image/jpeg" {
  if (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47 &&
    buf[4] === 0x0d &&
    buf[5] === 0x0a &&
    buf[6] === 0x1a &&
    buf[7] === 0x0a
  ) {
    return "image/png";
  }
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return "image/jpeg";
  }
  throw new Error("Unsupported image format: only PNG and JPEG files are supported");
}

function readLocalImageDataPart(
  imagePath: string,
  remainingBytes: number,
): { part: { type: "image_url"; image_url: { url: string } }; rawBytes: number } {
  if (typeof imagePath !== "string" || !imagePath || imagePath.includes("://") || imagePath.startsWith("data:")) {
    throw new Error("imagePath must be a local filesystem path");
  }
  const st = fs.statSync(imagePath);
  if (!st.isFile()) {
    throw new Error(`imagePath is not a regular file: ${imagePath}`);
  }
  if (st.size > remainingBytes) {
    throw new Error("Multimodal batch exceeds maximum byte budget");
  }
  const content = fs.readFileSync(imagePath);
  if (content.length > remainingBytes) {
    throw new Error("Multimodal batch exceeds maximum byte budget");
  }
  const mime = detectImageMime(content);
  return {
    part: {
      type: "image_url",
      image_url: { url: `data:${mime};base64,${content.toString("base64")}` },
    },
    rawBytes: content.length,
  };
}

async function postLoopbackJsonDirect(params: {
  url: URL;
  body: Buffer;
  headers: Record<string, string>;
  timeoutMs: number;
  signal?: AbortSignal;
}): Promise<{ statusCode: number; text: string }> {
  const transport = params.url.protocol === "https:" ? https : http;
  return new Promise((resolve, reject) => {
    if (params.signal?.aborted) {
      reject(new EmbeddingRequestError("Embedding request aborted"));
      return;
    }

    let settled = false;
    const finishErr = (err: Error) => {
      if (settled) return;
      settled = true;
      cleanupSignal();
      reject(err);
    };
    const finishOk = (statusCode: number, text: string) => {
      if (settled) return;
      settled = true;
      cleanupSignal();
      resolve({ statusCode, text });
    };

    const req = transport.request(
      {
        protocol: params.url.protocol,
        hostname: normalizeHostname(params.url.hostname),
        port: params.url.port ? Number.parseInt(params.url.port, 10) : undefined,
        path: `${params.url.pathname}${params.url.search}`,
        method: "POST",
        headers: {
          ...params.headers,
          "Content-Length": String(params.body.byteLength),
        },
        timeout: params.timeoutMs,
      },
      (res) => {
        const statusCode = res.statusCode ?? 0;
        if (statusCode >= 300 && statusCode < 400) {
          res.resume();
          finishErr(new EmbeddingRequestError(`Embedding endpoint redirected (HTTP ${statusCode})`, statusCode));
          return;
        }
        const chunks: Buffer[] = [];
        let total = 0;
        res.on("data", (chunk: Buffer) => {
          total += chunk.byteLength;
          if (total > MAX_RESPONSE_BYTES) {
            res.destroy();
            finishErr(new EmbeddingRequestError("Embedding response exceeded the 4 MiB size limit"));
            return;
          }
          chunks.push(chunk);
        });
        res.on("end", () => {
          finishOk(statusCode, Buffer.concat(chunks).toString("utf-8"));
        });
        res.on("error", (err) => {
          finishErr(new EmbeddingRequestError(`Embedding response stream error: ${err.name}`));
        });
      },
    );

    const onAbort = () => {
      req.destroy();
      finishErr(new EmbeddingRequestError("Embedding request aborted"));
    };
    const cleanupSignal = () => {
      params.signal?.removeEventListener("abort", onAbort);
    };
    params.signal?.addEventListener("abort", onAbort, { once: true });

    req.on("timeout", () => {
      req.destroy();
      finishErr(new EmbeddingRequestError(`Embedding request timed out after ${params.timeoutMs}ms`));
    });
    req.on("error", (err) => {
      finishErr(new EmbeddingRequestError(`Embedding request failed: ${err.name}`));
    });
    req.end(params.body);
  });
}

export class OpenAICompatibleEmbeddingProvider implements EmbeddingProvider {
  readonly profile: EmbeddingProfile;
  readonly endpointUrl: string;
  readonly isLoopback: boolean;
  private readonly parsedUrl: URL;
  private readonly timeoutMs: number;
  private readonly batchSize: number;
  private readonly concurrency: number;
  private readonly queryPrefix: string;
  private readonly documentPrefix: string;
  private readonly apiKey?: string;
  private readonly fetchFn?: typeof fetch;

  constructor(options: OpenAICompatibleEmbeddingOptions) {
    this.profile = validateEmbeddingProfile(options.profile);
    const loc = normalizeEmbeddingsEndpoint(options.baseUrl);
    this.endpointUrl = loc.endpointUrl;
    this.parsedUrl = loc.url;
    this.isLoopback = loc.isLoopback;

    if (options.apiKey !== undefined) {
      if (typeof options.apiKey !== "string" || options.apiKey.trim().length === 0) {
        throw new Error("apiKey must be undefined or a nonempty string");
      }
      this.apiKey = options.apiKey.trim();
    }

    const timeoutMs = options.timeoutMs ?? 30_000;
    if (typeof timeoutMs !== "number" || !Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > 600_000) {
      throw new Error("timeoutMs must be a positive number <= 600000");
    }
    this.timeoutMs = timeoutMs;

    const batchSize = options.batchSize ?? 16;
    if (!Number.isInteger(batchSize) || batchSize <= 0 || batchSize > 1024) {
      throw new Error("batchSize must be a positive integer <= 1024");
    }
    this.batchSize = batchSize;

    const concurrency = options.concurrency ?? 1;
    if (!Number.isInteger(concurrency) || concurrency <= 0 || concurrency > 32) {
      throw new Error("concurrency must be a positive integer <= 32");
    }
    this.concurrency = concurrency;

    this.queryPrefix = options.queryPrefix ?? this.profile.queryPrefix ?? "";
    this.documentPrefix = options.documentPrefix ?? this.profile.documentPrefix ?? "";
    this.fetchFn = options.fetchFn;
  }

  toString(): string {
    return `OpenAICompatibleEmbeddingProvider(endpoint=${this.endpointUrl}, model=${this.profile.model}, dim=${this.profile.dimension})`;
  }

  private buildHeaders(): Record<string, string> {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    return headers;
  }

  private async postJson(payload: Record<string, unknown>, signal?: AbortSignal): Promise<unknown> {
    const bodyStr = JSON.stringify(payload);
    const bodyBuf = Buffer.from(bodyStr, "utf-8");
    const headers = this.buildHeaders();

    let statusCode: number;
    let responseText: string;

    if (!this.fetchFn && this.isLoopback) {
      const direct = await postLoopbackJsonDirect({
        url: this.parsedUrl,
        body: bodyBuf,
        headers,
        timeoutMs: this.timeoutMs,
        signal,
      });
      statusCode = direct.statusCode;
      responseText = direct.text;
    } else {
      const doFetch = this.fetchFn ?? fetch;
      const timeoutSig = AbortSignal.timeout(this.timeoutMs);
      const effectiveSignal = signal ? AbortSignal.any([signal, timeoutSig]) : timeoutSig;
      let resp: Response;
      try {
        resp = await doFetch(this.endpointUrl, {
          method: "POST",
          headers,
          body: bodyStr,
          redirect: "error",
          signal: effectiveSignal,
        });
      } catch (err) {
        const errName = err instanceof Error ? err.name : "RequestError";
        throw new EmbeddingRequestError(`Embedding request failed: ${errName}`);
      }
      statusCode = resp.status;
      if (statusCode >= 300 && statusCode < 400) {
        throw new EmbeddingRequestError(`Embedding endpoint redirected (HTTP ${statusCode})`, statusCode);
      }
      if (statusCode < 200 || statusCode >= 300) {
        throw new EmbeddingRequestError(`Embedding service returned HTTP ${statusCode}`, statusCode);
      }
      responseText = await resp.text();
      if (Buffer.byteLength(responseText, "utf-8") > MAX_RESPONSE_BYTES) {
        throw new EmbeddingRequestError("Embedding response exceeded the 4 MiB size limit");
      }
    }

    if (statusCode < 200 || statusCode >= 300) {
      throw new EmbeddingRequestError(`Embedding service returned HTTP ${statusCode}`, statusCode);
    }

    try {
      return JSON.parse(responseText);
    } catch {
      throw new EmbeddingRequestError("Embedding service returned invalid JSON");
    }
  }

  private validateAndOrderBatch(payload: unknown, expectedCount: number): Float32Array[] {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      throw new Error("Embedding response must be a JSON object");
    }
    const obj = payload as Record<string, unknown>;
    if (obj.error) {
      throw new Error("Embedding response reported an error payload");
    }
    const echoedModel = obj.model;
    if (echoedModel !== undefined && echoedModel !== null && echoedModel !== this.profile.model) {
      throw new Error(
        `Embedding response model '${String(echoedModel)}' does not match profile model '${this.profile.model}'`,
      );
    }
    const rows = obj.data;
    if (!Array.isArray(rows) || rows.length !== expectedCount) {
      throw new Error(`Embedding response must contain exactly ${expectedCount} rows`);
    }

    const indexed = new Map<number, Float32Array>();
    for (const row of rows) {
      if (!row || typeof row !== "object" || Array.isArray(row)) {
        throw new Error("Embedding response row must be a JSON object");
      }
      const r = row as Record<string, unknown>;
      const index = r.index;
      if (typeof index !== "number" || !Number.isInteger(index) || index < 0 || index >= expectedCount) {
        throw new Error(`Embedding response row has invalid index: ${String(index)}`);
      }
      if (indexed.has(index)) {
        throw new Error(`Embedding response contains duplicate index: ${index}`);
      }
      indexed.set(index, this.validateSingleVector(r.embedding));
    }

    if (indexed.size !== expectedCount) {
      throw new Error("Embedding response is missing one or more requested indices");
    }
    const ordered: Float32Array[] = [];
    for (let i = 0; i < expectedCount; i += 1) {
      ordered.push(indexed.get(i)!);
    }
    return ordered;
  }

  private validateSingleVector(raw: unknown): Float32Array {
    if (!Array.isArray(raw)) {
      throw new Error("Embedding vector must be a JSON array");
    }
    let sliceLen = raw.length;
    const mrl = this.profile.matryoshkaDim;
    let applyMrlRenorm = false;
    if (mrl !== undefined && raw.length > mrl) {
      sliceLen = mrl;
      applyMrlRenorm = this.profile.normalized;
    }
    if (sliceLen !== this.profile.dimension) {
      throw new Error(
        `Embedding vector dimension mismatch: expected ${this.profile.dimension}, got ${sliceLen}`,
      );
    }

    const out = new Float32Array(sliceLen);
    for (let i = 0; i < sliceLen; i += 1) {
      const v = raw[i];
      if (typeof v !== "number" || !Number.isFinite(v)) {
        throw new Error("Embedding vector values must be finite numbers");
      }
      out[i] = v;
    }

    if (applyMrlRenorm) {
      l2NormalizeInPlace(out);
    }

    if (this.profile.normalized) {
      const norm = computeL2Norm(out);
      if (Math.abs(norm - 1.0) > NORM_TOLERANCE) {
        throw new Error(`Embedding vector must be L2-normalized (got norm=${norm.toFixed(6)})`);
      }
    }
    return out;
  }

  async encode(
    texts: readonly string[],
    options: { kind: "query" | "document"; signal?: AbortSignal },
  ): Promise<Float32Array[]> {
    if (options.kind !== "query" && options.kind !== "document") {
      throw new Error("encode options.kind must be 'query' or 'document'");
    }
    if (!Array.isArray(texts)) {
      throw new Error("texts must be an array of strings");
    }
    if (texts.length === 0) {
      return [];
    }

    const prefix = options.kind === "query" ? this.queryPrefix : this.documentPrefix;
    const prepared: Array<{ originalIndex: number; text: string; byteLength: number }> = [];
    for (let i = 0; i < texts.length; i += 1) {
      const raw = texts[i];
      if (typeof raw !== "string" || raw.length === 0) {
        throw new Error(`texts[${i}] must be a nonempty string`);
      }
      const fullText = prefix + raw;
      const byteLength = Buffer.byteLength(fullText, "utf-8");
      if (byteLength > MAX_BATCH_BYTES) {
        throw new Error(`texts[${i}] exceeds maximum batch request byte limit`);
      }
      prepared.push({ originalIndex: i, text: fullText, byteLength });
    }

    // Length-bucketed micro-batching: minimizes padding waste on llama-server / vLLM
    prepared.sort((a, b) => a.byteLength - b.byteLength || a.originalIndex - b.originalIndex);

    const batches: Array<typeof prepared> = [];
    let cursor = 0;
    while (cursor < prepared.length) {
      const batch: typeof prepared = [];
      let batchBytes = 0;
      while (cursor < prepared.length && batch.length < this.batchSize) {
        const nextItem = prepared[cursor]!;
        if (batch.length > 0 && batchBytes + nextItem.byteLength > MAX_BATCH_BYTES) {
          break;
        }
        batch.push(nextItem);
        batchBytes += nextItem.byteLength;
        cursor += 1;
      }
      batches.push(batch);
    }

    const results = new Array<Float32Array>(texts.length);
    const workerCount = Math.min(this.concurrency, batches.length);
    let nextBatchIdx = 0;
    let failed = false;

    const runWorker = async (): Promise<void> => {
      while (!failed) {
        if (options.signal?.aborted) {
          failed = true;
          throw new EmbeddingRequestError("Embedding request aborted");
        }
        const idx = nextBatchIdx;
        nextBatchIdx += 1;
        if (idx >= batches.length) {
          return;
        }
        const batch = batches[idx]!;
        const payload = {
          model: this.profile.model,
          encoding_format: "float",
          input: batch.map((b) => b.text),
        };
        try {
          const rawResp = await this.postJson(payload, options.signal);
          const vecs = this.validateAndOrderBatch(rawResp, batch.length);
          for (let j = 0; j < batch.length; j += 1) {
            results[batch[j]!.originalIndex] = vecs[j]!;
          }
        } catch (err) {
          failed = true;
          throw err;
        }
      }
    };

    await Promise.all(Array.from({ length: workerCount }, () => runWorker()));
    return results;
  }

  async encodeMultimodal(
    items: readonly EmbeddingMultimodalInput[],
    options: { signal?: AbortSignal } = {},
  ): Promise<Float32Array[]> {
    if (!Array.isArray(items) || items.length === 0) {
      return [];
    }
    const maxBatch = Math.min(this.batchSize, MAX_MULTIMODAL_BATCH);
    const out: Float32Array[] = [];

    for (let start = 0; start < items.length; start += maxBatch) {
      const slice = items.slice(start, start + maxBatch);
      let remaining = MAX_BATCH_BYTES;
      let containsImage = false;
      const itemParts: Array<Array<Record<string, unknown>>> = [];

      for (const item of slice) {
        if (!item || typeof item !== "object") {
          throw new Error("Multimodal item must be an object");
        }
        const parts: Array<Record<string, unknown>> = [];
        if (item.text !== undefined) {
          if (typeof item.text !== "string" || item.text.trim().length === 0) {
            throw new Error("Multimodal item text must be a nonempty string");
          }
          const size = Buffer.byteLength(item.text, "utf-8");
          if (size > MAX_TEXT_BYTES || size > remaining) {
            throw new Error("Multimodal item text exceeds byte limit");
          }
          remaining -= size;
          parts.push({ type: "text", text: item.text });
        }
        if (item.imagePath !== undefined) {
          const img = readLocalImageDataPart(item.imagePath, remaining);
          remaining -= img.rawBytes;
          containsImage = true;
          parts.push(img.part);
        }
        if (parts.length === 0) {
          throw new Error("Multimodal item must provide text, imagePath, or both");
        }
        itemParts.push(parts);
      }

      const engine = this.profile.engine ?? "llama";
      let body: Record<string, unknown>;
      if (!containsImage && itemParts.every((p) => p.length === 1 && p[0]?.type === "text")) {
        body = {
          model: this.profile.model,
          encoding_format: "float",
          input: itemParts.map((p) => String(p[0]!.text)),
        };
      } else if (engine === "vllm") {
        const conversations = itemParts.map((parts) => [{ role: "user", content: parts }]);
        body = {
          model: this.profile.model,
          encoding_format: "float",
          messages: conversations.length === 1 ? conversations[0] : conversations,
        };
      } else {
        body = {
          model: this.profile.model,
          encoding_format: "float",
          input: itemParts.map((parts) => ({ content: parts })),
        };
      }

      const rawResp = await this.postJson(body, options.signal);
      const vecs = this.validateAndOrderBatch(rawResp, slice.length);
      out.push(...vecs);
    }

    return out;
  }
}

export function createEmbeddingGemma2Profile(
  overrides: Partial<EmbeddingProfile> = {},
): EmbeddingProfile {
  const matryoshkaDim = overrides.matryoshkaDim;
  const dimension = overrides.dimension ?? matryoshkaDim ?? 768;
  return {
    model: overrides.model ?? "embeddinggemma-2",
    revision: overrides.revision ?? "q8_0",
    dimension,
    normalized: overrides.normalized ?? true,
    metric: overrides.metric ?? "cosine",
    indexType: overrides.indexType ?? "flat",
    engine: overrides.engine ?? "llama",
    ...(matryoshkaDim !== undefined ? { matryoshkaDim } : {}),
    ...(overrides.queryPrefix !== undefined ? { queryPrefix: overrides.queryPrefix } : {}),
    ...(overrides.documentPrefix !== undefined ? { documentPrefix: overrides.documentPrefix } : {}),
  };
}

export function resolveEmbeddingProviderFromEnv(
  overrides: {
    baseUrl?: string;
    model?: string;
    revision?: string;
    dimension?: number;
    matryoshkaDim?: number;
    engine?: "llama" | "vllm" | "openai_compat";
    apiKey?: string;
    batchSize?: number;
    concurrency?: number;
    queryPrefix?: string;
    documentPrefix?: string;
    env?: Record<string, string | undefined>;
  } = {},
): OpenAICompatibleEmbeddingProvider | undefined {
  const env = overrides.env ?? process.env;
  const baseUrl = overrides.baseUrl?.trim() || env.AR_EMBEDDING_URL?.trim();
  if (!baseUrl) {
    return undefined;
  }

  const rawDim = overrides.dimension ?? (env.AR_EMBEDDING_DIM ? Number.parseInt(env.AR_EMBEDDING_DIM, 10) : undefined);
  const rawMrl =
    overrides.matryoshkaDim ??
    (env.AR_EMBEDDING_MRL_DIM ? Number.parseInt(env.AR_EMBEDDING_MRL_DIM, 10) : undefined);
  const rawBatch =
    overrides.batchSize ?? (env.AR_EMBEDDING_BATCH_SIZE ? Number.parseInt(env.AR_EMBEDDING_BATCH_SIZE, 10) : undefined);
  const rawConcurrency =
    overrides.concurrency ??
    (env.AR_EMBEDDING_CONCURRENCY ? Number.parseInt(env.AR_EMBEDDING_CONCURRENCY, 10) : undefined);
  const engine =
    overrides.engine ??
    (env.AR_EMBEDDING_ENGINE as "llama" | "vllm" | "openai_compat" | undefined) ??
    "llama";

  const profile = createEmbeddingGemma2Profile({
    model: overrides.model?.trim() || env.AR_EMBEDDING_MODEL?.trim() || "embeddinggemma-2",
    revision: overrides.revision?.trim() || env.AR_EMBEDDING_REVISION?.trim() || "q8_0",
    ...(rawDim !== undefined && Number.isFinite(rawDim) ? { dimension: rawDim } : {}),
    ...(rawMrl !== undefined && Number.isFinite(rawMrl) ? { matryoshkaDim: rawMrl } : {}),
    engine,
    ...(overrides.queryPrefix !== undefined
      ? { queryPrefix: overrides.queryPrefix }
      : env.AR_EMBEDDING_QUERY_PREFIX !== undefined
        ? { queryPrefix: env.AR_EMBEDDING_QUERY_PREFIX }
        : {}),
    ...(overrides.documentPrefix !== undefined
      ? { documentPrefix: overrides.documentPrefix }
      : env.AR_EMBEDDING_DOC_PREFIX !== undefined
        ? { documentPrefix: env.AR_EMBEDDING_DOC_PREFIX }
        : {}),
  });

  const apiKey = overrides.apiKey?.trim() || env.AR_EMBEDDING_API_KEY?.trim() || undefined;
  return new OpenAICompatibleEmbeddingProvider({
    baseUrl,
    profile,
    ...(apiKey ? { apiKey } : {}),
    ...(rawBatch !== undefined && Number.isFinite(rawBatch) ? { batchSize: rawBatch } : {}),
    ...(rawConcurrency !== undefined && Number.isFinite(rawConcurrency)
      ? { concurrency: rawConcurrency }
      : {}),
  });
}
