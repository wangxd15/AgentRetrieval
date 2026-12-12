/**
 * Stratified 4-Tier Retrieval Router (`primitives/stratified-retrieval.ts`).
 *
 * Implements explicit speed/cost/reasoning tiers directly over `RetrievalPrimitives`:
 * - `L0 exact`: `tgrep` / `rg` literal or regex search (< 30ms, zero API)
 * - `L1 fast`: BM25 / Sparse / LocalWindow hybrid search + optional batch read (zero API)
 * - `L2 assist`: 1 lightweight LLM query decomposition -> `L1` search -> batch read -> cited synthesis
 * - `L3 agent`: delegates to an injected stateful multi-turn runner (never pulls Harness/Pi imports here)
 */

import type { ConcurrentSearchRequest, ExactSearchMatch, ScopeFilter } from "../contracts/retrieval.ts";
import type { MultiConditionSearchResult } from "../search/local-spatial-backend.ts";
import { resolveRuntimeEnv } from "../shared/effective-config.ts";
import {
  extractOutermostJsonObject,
  mapGlmThinkingToPiLevel,
  parseOpenAiChatResponseTextAndUsage,
  type GlmThinkingLevel,
} from "../shared/openai-wire.ts";
import { resolveOpenAiCompatApiKey, resolveRepoRoot } from "../shared/runtime-paths.ts";
import type { ReadNodeResult } from "../storage/types.ts";
import {
  mergeScopeFilters,
  parseFilterDsl,
  resolveScopedDocIds,
} from "./filter-dsl.ts";
import type { RetrievalPrimitives } from "./retrieval-primitives.ts";

export type RetrievalMode = "exact" | "fast" | "assist" | "agent";

export interface StratifiedLlmOptions {
  modelId?: string;
  baseUrl?: string;
  apiKey?: string;
  thinkingLevel?: GlmThinkingLevel;
  repoRoot?: string;
  timeoutMs?: number;
  fetchFn?: typeof fetch;
}

export interface StratifiedQueryRequest {
  query: string;
  mode?: RetrievalMode;
  scope?: ScopeFilter;
  docsMetadata?: ReadonlyMap<string, Record<string, unknown> | undefined>;
  autoReadTopK?: number;
  synthesizeAnswer?: boolean;
  maxResults?: number;
  isRegex?: boolean;
  caseSensitive?: boolean;
  signal?: AbortSignal;
  llm?: StratifiedLlmOptions;
  agentRunner?: (
    req: StratifiedQueryRequest & { cleanQuery: string; effectiveScope?: ScopeFilter },
  ) => Promise<StratifiedQueryResult>;
}

export interface StratifiedQueryResult {
  mode: RetrievalMode;
  effectiveMode: RetrievalMode;
  cleanQuery: string;
  scope?: ScopeFilter;
  timingMs: number;
  exactBackend?: "tgrep" | "rg";
  exactMatches?: ExactSearchMatch[];
  searchResult?: MultiConditionSearchResult;
  batchPreview?: { topDocsSummary: string; sectionMap: string };
  readResults?: ReadNodeResult[];
  decomposedSubQueries?: string[];
  answer?: string;
  citations?: string[];
  fallbackReason?: string;
}

function buildFastSearchRequest(
  cleanQuery: string,
  scopedDocIds?: string[],
  maxResults = 10,
): ConcurrentSearchRequest {
  const effectiveQuery = cleanQuery.trim() || "*";
  const words = effectiveQuery
    .split(/\s+/)
    .map((w) => w.trim())
    .filter((w) => w.length >= 2);
  const topK = Math.max(1, Math.min(20, maxResults));
  return {
    reason: effectiveQuery.slice(0, 240),
    ...(scopedDocIds ? { hard_scope_filter: { doc_ids: scopedDocIds } } : {}),
    ...(words.length > 0 ? { ranking_boost_terms: words.slice(0, 8) } : {}),
    sub_queries: [
      {
        qi_id: "qi_main",
        target_slot_id: "?q0_main",
        qi_text: effectiveQuery,
        top_k_per_condition: topK,
        conditions: [
          {
            condition_id: "c_mod",
            strictness_tier: "MODERATE",
            lexical_chunk_query: effectiveQuery,
          },
        ],
      },
    ],
  };
}

async function callLightweightAssistLlm(params: {
  system: string;
  user: string;
  maxTokens?: number;
  signal?: AbortSignal;
  llm?: StratifiedLlmOptions;
}): Promise<{ ok: boolean; text: string; reason?: string }> {
  const repoRoot = params.llm?.repoRoot ?? resolveRepoRoot();
  const runtimeEnv = resolveRuntimeEnv(process.env, repoRoot);
  const modelId = params.llm?.modelId?.trim() || runtimeEnv.agentModel;
  const baseUrl = (params.llm?.baseUrl?.trim() || runtimeEnv.openaiBaseUrl).replace(/\/+$/, "");
  const apiKey = params.llm?.apiKey?.trim() || resolveOpenAiCompatApiKey(repoRoot);
  if (!apiKey) {
    return { ok: false, text: "", reason: "missing_api_key" };
  }
  const timeoutSignal = AbortSignal.timeout(params.llm?.timeoutMs ?? 25_000);
  const signal = params.signal ? AbortSignal.any([params.signal, timeoutSignal]) : timeoutSignal;
  const doFetch = params.llm?.fetchFn ?? fetch;
  try {
    const resp = await doFetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: modelId,
        messages: [
          { role: "system", content: params.system },
          { role: "user", content: params.user },
        ],
        max_completion_tokens: params.maxTokens ?? 1024,
        reasoning_effort: mapGlmThinkingToPiLevel(params.llm?.thinkingLevel ?? "low"),
        stream: false,
      }),
      signal,
    });
    if (!resp.ok) {
      return { ok: false, text: "", reason: `http_${resp.status}` };
    }
    const rawText = await resp.text();
    const collected = parseOpenAiChatResponseTextAndUsage(
      rawText,
      resp.headers.get("content-type") ?? "",
    );
    return { ok: true, text: collected.text };
  } catch (err) {
    return { ok: false, text: "", reason: err instanceof Error ? err.message : String(err) };
  }
}

async function executeL1Fast(
  primitives: RetrievalPrimitives,
  cleanQuery: string,
  effectiveScope: ScopeFilter | undefined,
  request: StratifiedQueryRequest,
  subQueriesOverride?: string[],
): Promise<{
  searchResult: MultiConditionSearchResult;
  batchPreview: { topDocsSummary: string; sectionMap: string };
  readResults: ReadNodeResult[];
}> {
  const scopedDocIds = resolveScopedDocIds(request.docsMetadata, effectiveScope);
  if (scopedDocIds && scopedDocIds.length === 0) {
    const emptySearch: MultiConditionSearchResult = {
      corpus_version: primitives.store.corpusVersion,
      lexical_profile: primitives.backend.lexicalProfile,
      hits: [],
      retrieved_docids: [],
      previewed_docids: [],
      section_outlines_by_doc: {},
      timing_ms: 0,
    };
    return {
      searchResult: emptySearch,
      batchPreview: { topDocsSummary: "", sectionMap: "" },
      readResults: [],
    };
  }

  const baseReq = buildFastSearchRequest(cleanQuery, scopedDocIds, request.maxResults ?? 10);
  if (subQueriesOverride && subQueriesOverride.length > 0) {
    baseReq.sub_queries = subQueriesOverride.slice(0, 4).map((q, idx) => ({
      qi_id: `qi_assist_${idx}`,
      target_slot_id: `?q_assist_${idx}`,
      qi_text: q,
      top_k_per_condition: Math.max(2, Math.min(12, request.maxResults ?? 8)),
      conditions: [
        {
          condition_id: `c_assist_${idx}`,
          strictness_tier: "MODERATE",
          lexical_chunk_query: q,
        },
      ],
    }));
  }

  const searchResult = await primitives.search(baseReq, { signal: request.signal });
  const batchPreview = primitives.formatBatchPreview(searchResult);

  const autoReadTopK = Math.max(0, request.autoReadTopK ?? 0);
  const readResults: ReadNodeResult[] = [];
  if (autoReadTopK > 0 && searchResult.hits.length > 0) {
    const picked = new Map<string, { doc_id: string; section_id: string; chunk_id: string }>();
    for (const h of searchResult.hits) {
      if (!picked.has(h.doc_id)) {
        picked.set(h.doc_id, { doc_id: h.doc_id, section_id: h.section_id, chunk_id: h.chunk_id });
        if (picked.size >= autoReadTopK) break;
      }
    }
    const batch = await primitives.batchRead(
      [...picked.values()].map((target) => ({
        action: "READ_SECTION_SUBTREE" as const,
        doc_id: target.doc_id,
        section_id: target.section_id,
        max_bytes: 8_192,
      })),
      request.signal,
    );
    readResults.push(...batch.filter((r) => r.found));
  }

  return { searchResult, batchPreview, readResults };
}

/**
 * Execute a stratified retrieval request across L0 (`exact`), L1 (`fast`), L2 (`assist`), or L3 (`agent`).
 */
export async function executeStratifiedQuery(
  primitives: RetrievalPrimitives,
  request: StratifiedQueryRequest,
): Promise<StratifiedQueryResult> {
  const startedAt = Date.now();
  const mode: RetrievalMode = request.mode ?? "fast";
  const parsed = parseFilterDsl(request.query);
  const effectiveScope = mergeScopeFilters(parsed.scope, request.scope);
  const cleanQuery = parsed.cleanQuery || request.query.trim();

  if (mode === "exact") {
    const exactMatches = await primitives.exactGrep(
      {
        pattern: cleanQuery,
        isRegex: request.isRegex,
        caseSensitive: request.caseSensitive,
        maxResults: request.maxResults ?? 25,
        scope: effectiveScope,
      },
      request.signal,
    );
    return {
      mode,
      effectiveMode: "exact",
      cleanQuery,
      ...(effectiveScope ? { scope: effectiveScope } : {}),
      timingMs: Date.now() - startedAt,
      exactBackend: primitives.exactBackend.name,
      exactMatches,
    };
  }

  if (mode === "fast") {
    const l1 = await executeL1Fast(primitives, cleanQuery, effectiveScope, request);
    return {
      mode,
      effectiveMode: "fast",
      cleanQuery,
      ...(effectiveScope ? { scope: effectiveScope } : {}),
      timingMs: Date.now() - startedAt,
      searchResult: l1.searchResult,
      batchPreview: l1.batchPreview,
      ...(l1.readResults.length > 0 ? { readResults: l1.readResults } : {}),
    };
  }

  if (mode === "assist") {
    const decomp = await callLightweightAssistLlm({
      system:
        'Decompose the user retrieval query into 1 to 3 concise keyword/entity search queries for BM25 retrieval. Return JSON only: {"sub_queries": ["..."]}.',
      user: cleanQuery,
      maxTokens: 300,
      signal: request.signal,
      llm: request.llm,
    });

    if (!decomp.ok) {
      const l1 = await executeL1Fast(primitives, cleanQuery, effectiveScope, {
        ...request,
        autoReadTopK: request.autoReadTopK ?? 3,
      });
      return {
        mode,
        effectiveMode: "fast",
        cleanQuery,
        ...(effectiveScope ? { scope: effectiveScope } : {}),
        timingMs: Date.now() - startedAt,
        searchResult: l1.searchResult,
        batchPreview: l1.batchPreview,
        ...(l1.readResults.length > 0 ? { readResults: l1.readResults } : {}),
        fallbackReason: decomp.reason ?? "assist_unavailable",
      };
    }

    const parsedDecomp = extractOutermostJsonObject(decomp.text);
    const decomposedSubQueries = Array.isArray(parsedDecomp?.sub_queries)
      ? parsedDecomp.sub_queries.map((x) => String(x ?? "").trim()).filter(Boolean)
      : [cleanQuery];

    const l1 = await executeL1Fast(
      primitives,
      cleanQuery,
      effectiveScope,
      { ...request, autoReadTopK: request.autoReadTopK ?? 3 },
      decomposedSubQueries.length > 0 ? decomposedSubQueries : [cleanQuery],
    );

    let answer: string | undefined;
    const citations = l1.readResults
      .map((r) => (r.receipt ? `${r.doc_id}:${r.receipt.receipt_id}` : r.doc_id));

    if ((request.synthesizeAnswer ?? true) && l1.readResults.length > 0) {
      const evidenceBlock = l1.readResults
        .map(
          (r) =>
            `### ${r.doc_id} "${r.doc_title}" (receipt=${r.receipt?.receipt_id ?? "none"})\n${r.utf8_text.slice(0, 3_500)}`,
        )
        .join("\n\n");
      const synth = await callLightweightAssistLlm({
        system:
          "Answer the user query concisely using ONLY the verified primary excerpts below. Cite doc_ids inline like [doc_id]. If evidence is insufficient, say so explicitly.",
        user: `Question: ${cleanQuery}\n\nVerified Excerpts:\n${evidenceBlock}`,
        maxTokens: 1024,
        signal: request.signal,
        llm: request.llm,
      });
      if (synth.ok && synth.text.trim()) {
        answer = synth.text.trim();
      }
    }

    return {
      mode,
      effectiveMode: "assist",
      cleanQuery,
      ...(effectiveScope ? { scope: effectiveScope } : {}),
      timingMs: Date.now() - startedAt,
      decomposedSubQueries,
      searchResult: l1.searchResult,
      batchPreview: l1.batchPreview,
      readResults: l1.readResults,
      ...(answer ? { answer } : {}),
      citations,
    };
  }

  // L3 agent mode delegates cleanly through an injected runner so L2.5 primitives never depend on Harness/Pi
  if (!request.agentRunner) {
    throw new Error(
      "L3 'agent' mode requires an injected agentRunner (provided by CLI/MCP/Pi adapters).",
    );
  }
  return request.agentRunner({
    ...request,
    cleanQuery,
    ...(effectiveScope ? { effectiveScope } : {}),
  });
}
