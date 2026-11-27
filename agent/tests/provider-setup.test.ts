/**
 * Unit tests for OpenAI-compatible & GLM provider wiring, secret normalization,
 * request adapter passthrough, and SSE Pre-Delivery Evaluator parsing.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { InMemoryCredentialStore } from "../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import {
  createConfiguredModelRuntime,
  createPreDeliveryEvaluator,
  createProviderAdapterExtension,
  DEFAULT_AGENT_MODEL_ID,
  GLM_DEFAULT_MODEL_ID,
  GLM_FLASH_MODEL_ID,
  GLM_MODEL_ID,
  normalizeSecretToken,
  OPENAI_COMPAT_DEFAULT_BASE_URL,
  OPENAI_COMPAT_DEFAULT_KEY_FILE,
  OPENAI_COMPAT_PROVIDER_ID,
} from "../src/llm/provider-setup.ts";

const FAKE_SYNTHETIC_KEY = "sk-fake-openai-compat-ts-test-0001";

test("normalizeSecretToken strips UTF-8 BOM and surrounding whitespace", () => {
  assert.equal(normalizeSecretToken(`\uFEFF  ${FAKE_SYNTHETIC_KEY}\r\n\t `), FAKE_SYNTHETIC_KEY);
  assert.equal(OPENAI_COMPAT_DEFAULT_BASE_URL, "https://api.openai.com/v1");
  assert.equal(OPENAI_COMPAT_DEFAULT_KEY_FILE, "");
  assert.equal(DEFAULT_AGENT_MODEL_ID, "gpt-5");
  assert.equal(GLM_MODEL_ID, "glm-5.3");
  assert.equal(GLM_FLASH_MODEL_ID, "glm-5.3-flash");
  assert.equal(GLM_DEFAULT_MODEL_ID, "glm-5.3");
});

test("createConfiguredModelRuntime registers openai/gpt-5 over openai-responses", async () => {
  const prevKey = process.env.AR_OPENAI_API_KEY;
  process.env.AR_OPENAI_API_KEY = `\uFEFF ${FAKE_SYNTHETIC_KEY}\n`;
  try {
    const credentials = new InMemoryCredentialStore();
    const configured = await createConfiguredModelRuntime({
      enableGlm53: true,
      enableJev1140: false,
      credentials,
    });
    assert.ok(configured.agentModel);
    assert.equal(configured.agentModel?.id, "gpt-5");
    assert.equal(configured.agentModel?.provider, OPENAI_COMPAT_PROVIDER_ID);
    assert.equal(configured.agentModel?.provider, "openai");
    assert.equal(configured.agentModel?.api, "openai-responses");
    assert.equal(configured.agentModel?.baseUrl, "https://api.openai.com/v1");
    assert.equal(configured.glmModel?.id, "gpt-5");
    assert.equal(configured.glmBaseUrl, "https://api.openai.com/v1");
    assert.equal(configured.glmMeta.configured, true);
  } finally {
    if (prevKey === undefined) delete process.env.AR_OPENAI_API_KEY;
    else process.env.AR_OPENAI_API_KEY = prevKey;
  }
});

test("createProviderAdapterExtension preserves OpenAI payloads while normalizing legacy GLM requests", async () => {
  const handlers: Record<string, Array<(event: any) => any>> = {};
  const mockPi = {
    on(eventName: string, fn: (event: any) => any) {
      handlers[eventName] ??= [];
      handlers[eventName].push(fn);
    },
  };

  const inspected: Array<Record<string, unknown>> = [];
  const ext = createProviderAdapterExtension({
    thinkingLevel: "high",
    wireMode: "adaptive_effort",
    onPayloadInspected: (s) => inspected.push(s as unknown as Record<string, unknown>),
  });
  ext(mockPi as any);

  const openaiHeaders: Record<string, string | undefined> = {
    authorization: `Bearer ${FAKE_SYNTHETIC_KEY}`,
    "content-type": "application/json",
  };
  for (const fn of handlers.before_provider_headers ?? []) {
    fn({ headers: openaiHeaders });
  }
  assert.equal(openaiHeaders["anthropic-version"], undefined);
  assert.equal(openaiHeaders.authorization, `Bearer ${FAKE_SYNTHETIC_KEY}`);

  const responsesPayload = {
    model: "gpt-5",
    input: [{ role: "user", content: "hello" }],
    reasoning: { effort: "high" },
    tools: [{ type: "function", name: "bm25_search" }],
  };
  let returned: unknown;
  for (const fn of handlers.before_provider_request ?? []) {
    returned = fn({ payload: responsesPayload });
  }
  assert.equal(returned, undefined);
  assert.equal("thinking" in responsesPayload, false);
  assert.equal("output_config" in responsesPayload, false);
  assert.equal(inspected.length, 1);
  assert.equal(inspected[0]?.model, "gpt-5");
  assert.equal(inspected[0]?.reasoningEffort, "high");
  assert.equal(inspected[0]?.messageCount, 1);

  const legacyGlmPayload = {
    model: "glm-5.3",
    messages: [{ role: "user", content: "hi" }],
    betas: ["interleaved-thinking"],
  };
  let legacyReturned: any;
  for (const fn of handlers.before_provider_request ?? []) {
    legacyReturned = fn({ payload: legacyGlmPayload });
  }
  assert.equal(legacyReturned?.output_config?.effort, "high");
  assert.equal("betas" in legacyReturned, false);
});

test("createPreDeliveryEvaluator streams OpenAI chat/completions and parses REVISE/PASS verdicts", async () => {
  const seenCalls: Array<{ url: string; headers: Record<string, string>; body: Record<string, any> }> =
    [];

  const fakeFetch: typeof fetch = async (input, init) => {
    const url = String(input);
    const headers = Object.fromEntries(new Headers(init?.headers).entries());
    const body = JSON.parse(String(init?.body ?? "{}"));
    seenCalls.push({ url, headers, body });

    const sseBody = [
      'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"{\\"verdict\\":\\"REVISE\\","},"finish_reason":null}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"\\"brief_audit_notes\\":\\"Need read on doc_2\\","},"finish_reason":null}]}',
      'data: {"choices":[{"index":0,"delta":{"content":"\\"target_doc_ids\\":[\\"doc_2\\"],\\"actionable_guidance\\":\\"Read doc_2 before answering.\\"}"},"finish_reason":"stop"}]}',
      'data: {"choices":[],"usage":{"prompt_tokens":320,"completion_tokens":45,"prompt_tokens_details":{"cached_tokens":120}}}',
      "data: [DONE]",
    ].join("\n");

    return new Response(sseBody, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  };

  const evaluator = createPreDeliveryEvaluator({
    modelId: "gpt-5",
    baseUrl: "https://api.openai.com/v1",
    thinkingLevel: "high",
    apiKey: `\uFEFF${FAKE_SYNTHETIC_KEY}\n`,
    fetchFn: fakeFetch,
  });

  const result = await evaluator({
    question: "Who succeeded Alice?",
    draftText: "Insufficient evidence.",
    surfacedCandidates: [],
    surfacedWikiLeads: [],
    verifiedReadExcerpts: [],
    remainingWallMs: 90_000,
  });

  assert.equal(seenCalls.length, 1);
  assert.equal(seenCalls[0]?.url, "https://api.openai.com/v1/chat/completions");
  assert.equal(seenCalls[0]?.headers.authorization, `Bearer ${FAKE_SYNTHETIC_KEY}`);
  assert.equal(seenCalls[0]?.headers["anthropic-version"], undefined);
  assert.equal(seenCalls[0]?.body.model, "gpt-5");
  assert.equal(seenCalls[0]?.body.stream, true);
  assert.equal(seenCalls[0]?.body.reasoning_effort, "high");
  assert.equal(result.verdict, "REVISE");
  assert.deepEqual(result.targetDocIds, ["doc_2"]);
  assert.equal(result.actionableGuidance, "Read doc_2 before answering.");
  assert.equal(result.usage?.inputTokens, 320);
  assert.equal(result.usage?.cacheReadTokens, 120);
  assert.equal(result.usage?.outputTokens, 45);
});
