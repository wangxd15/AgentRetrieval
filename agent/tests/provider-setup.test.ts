/**
 * Unit tests for OpenAI-compatible & GLM provider wiring, secret normalization,
 * request adapter passthrough, and SSE Pre-Delivery Evaluator parsing.
 */

import http from "node:http";
import test from "node:test";
import assert from "node:assert/strict";
import { InMemoryCredentialStore } from "../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
import {
  createCleanContextFinalizer,
  createPreDeliveryEvaluator,
} from "../src/harness/auxiliary-verifiers.ts";
import { parseAnthropicMessagesResponseTextAndUsage } from "../src/shared/openai-wire.ts";
import {
  ANTHROPIC_COMPAT_PROVIDER_ID,
  createConfiguredModelRuntime,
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

test("parseAnthropicMessagesResponseTextAndUsage parses JSON & streaming SSE with cache usage and tool_use", () => {
  const jsonParsed = parseAnthropicMessagesResponseTextAndUsage(
    JSON.stringify({
      content: [
        { type: "thinking", thinking: "Internal reasoning hidden from text." },
        { type: "text", text: "Grounded answer" },
        { type: "tool_use", id: "toolu_1", name: "verify_read_doc", input: { doc_id: "d1" } },
      ],
      usage: {
        input_tokens: 12,
        cache_creation_input_tokens: 2800,
        cache_read_input_tokens: 1500,
        output_tokens: 65,
      },
    }),
    "application/json",
  );
  assert.equal(jsonParsed.text, "Grounded answer");
  assert.equal(jsonParsed.toolCalls?.length, 1);
  assert.equal(jsonParsed.toolCalls?.[0]?.name, "verify_read_doc");
  assert.equal(jsonParsed.toolCalls?.[0]?.arguments, '{"doc_id":"d1"}');
  assert.deepEqual(jsonParsed.usage, {
    inputTokens: 12,
    cacheReadTokens: 1500,
    cacheWriteTokens: 2800,
    outputTokens: 65,
  });

  const sseRaw = [
    "event: message_start",
    'data: {"type":"message_start","message":{"usage":{"input_tokens":5,"cache_creation_input_tokens":100,"cache_read_input_tokens":4200,"output_tokens":1}}}',
    "",
    "event: content_block_start",
    'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
    "event: content_block_delta",
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"secret thoughts"}}',
    "event: content_block_start",
    'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_9","name":"verify_read_doc","input":{}}}',
    "event: content_block_delta",
    'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"doc_id\\":"}}',
    "event: content_block_delta",
    'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\\"doc_7\\"}"}}',
    "event: content_block_start",
    'data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}',
    "event: content_block_delta",
    'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"OK"}}',
    "event: message_delta",
    'data: {"type":"message_delta","usage":{"output_tokens":88}}',
    "",
  ].join("\n");
  const sseParsed = parseAnthropicMessagesResponseTextAndUsage(sseRaw, "text/event-stream");
  assert.equal(sseParsed.text, "OK");
  assert.equal(sseParsed.toolCalls?.length, 1);
  assert.equal(sseParsed.toolCalls?.[0]?.id, "toolu_9");
  assert.equal(sseParsed.toolCalls?.[0]?.arguments, '{"doc_id":"doc_7"}');
  assert.deepEqual(sseParsed.usage, {
    inputTokens: 5,
    cacheReadTokens: 4200,
    cacheWriteTokens: 100,
    outputTokens: 88,
  });
});

test("createConfiguredModelRuntime registers anthropic_compat stripping /v1 with adaptive thinking & 5m cache", async () => {
  const prevProvider = process.env.AR_LLM_PROVIDER;
  const prevBase = process.env.AR_OPENAI_BASE_URL;
  const prevAnthropicBase = process.env.AR_ANTHROPIC_BASE_URL;
  const prevKey = process.env.AR_OPENAI_API_KEY;

  process.env.AR_LLM_PROVIDER = "anthropic_compat";
  process.env.AR_OPENAI_BASE_URL = "https://api.anthropic-compat.example/v1";
  delete process.env.AR_ANTHROPIC_BASE_URL;
  process.env.AR_OPENAI_API_KEY = FAKE_SYNTHETIC_KEY;

  try {
    const credentials = new InMemoryCredentialStore();
    const configured = await createConfiguredModelRuntime({
      enableGlm53: true,
      enableJev1140: false,
      agentModelId: "claude-haiku-5-5",
      credentials,
    });
    assert.equal(configured.agentModel?.provider, ANTHROPIC_COMPAT_PROVIDER_ID);
    assert.equal(configured.agentModel?.api, "anthropic-messages");
    assert.equal(configured.agentModel?.baseUrl, "https://api.anthropic-compat.example");
    assert.equal(configured.glmBaseUrl, "https://api.anthropic-compat.example");
    assert.equal(configured.agentModel?.compat?.forceAdaptiveThinking, true);
    assert.equal(configured.agentModel?.compat?.supportsCacheControlOnTools, true);
    assert.equal(configured.agentModel?.compat?.supportsLongCacheRetention, false);
  } finally {
    if (prevProvider === undefined) delete process.env.AR_LLM_PROVIDER;
    else process.env.AR_LLM_PROVIDER = prevProvider;
    if (prevBase === undefined) delete process.env.AR_OPENAI_BASE_URL;
    else process.env.AR_OPENAI_BASE_URL = prevBase;
    if (prevAnthropicBase === undefined) delete process.env.AR_ANTHROPIC_BASE_URL;
    else process.env.AR_ANTHROPIC_BASE_URL = prevAnthropicBase;
    if (prevKey === undefined) delete process.env.AR_OPENAI_API_KEY;
    else process.env.AR_OPENAI_API_KEY = prevKey;
  }
});

test("createPreDeliveryEvaluator & createCleanContextFinalizer use Anthropic /v1/messages with cache_control and tool loop", async () => {
  const seenRequests: Array<{ url: string; headers: Record<string, string | string[] | undefined>; body: any }> = [];
  let callIdx = 0;

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      callIdx += 1;
      const body = JSON.parse(Buffer.concat(chunks).toString("utf-8"));
      seenRequests.push({ url: req.url ?? "", headers: req.headers, body });
      res.writeHead(200, { "content-type": "text/event-stream" });

      if (callIdx === 1) {
        res.write("event: message_start\n");
        res.write(
          'data: {"type":"message_start","message":{"usage":{"input_tokens":10,"cache_creation_input_tokens":3200,"cache_read_input_tokens":0,"output_tokens":1}}}\n\n',
        );
        res.write("event: content_block_start\n");
        res.write(
          'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_r1","name":"verify_read_doc","input":{}}}\n\n',
        );
        res.write("event: content_block_delta\n");
        res.write(
          'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"doc_id\\":\\"doc_9\\"}"}}\n\n',
        );
        res.write("event: message_delta\n");
        res.write('data: {"type":"message_delta","usage":{"output_tokens":35}}\n\n');
        res.end();
        return;
      }

      if (callIdx === 2) {
        const outJson = JSON.stringify({
          compass_audit_markdown: "## 1. Question Compass\n- Match\n## 2. Step-by-Step Evidence Audit\n- CONFIRMED\n## 3. Unclosed Steps & Verdict Cause\n- Complete",
          brief_audit_notes: "Verified doc_9 line 1.",
          skipped_top_rank_reasons: [],
          premise_mismatch_detected: false,
          verdict: "PASS",
          target_doc_ids: [],
          actionable_guidance: "",
        });
        res.write("event: message_start\n");
        res.write(
          'data: {"type":"message_start","message":{"usage":{"input_tokens":4,"cache_creation_input_tokens":90,"cache_read_input_tokens":3200,"output_tokens":1}}}\n\n',
        );
        res.write("event: content_block_start\n");
        res.write(
          'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        );
        res.write("event: content_block_delta\n");
        res.write(
          `data: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: outJson } })}\n\n`,
        );
        res.write("event: message_delta\n");
        res.write('data: {"type":"message_delta","usage":{"output_tokens":50}}\n\n');
        res.end();
        return;
      }

      res.write("event: message_start\n");
      res.write(
        'data: {"type":"message_start","message":{"usage":{"input_tokens":6,"cache_creation_input_tokens":0,"cache_read_input_tokens":2900,"output_tokens":1}}}\n\n',
      );
      res.write("event: content_block_start\n");
      res.write(
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
      );
      res.write("event: content_block_delta\n");
      res.write(
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Clean verified response [doc_9#L1-L2]."}}\n\n',
      );
      res.write("event: message_delta\n");
      res.write('data: {"type":"message_delta","usage":{"output_tokens":22}}\n\n');
      res.end();
    });
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };
  const baseUrl = `http://127.0.0.1:${addr.port}/v1`;

  try {
    const pde = createPreDeliveryEvaluator({
      modelId: "claude-haiku-5-5",
      baseUrl,
      llmProvider: "anthropic_compat",
      thinkingLevel: "medium",
      apiKey: FAKE_SYNTHETIC_KEY,
    });
    const pdeRes = await pde({
      question: "What limit applies?",
      draftText: "Limit is 100ms [doc_9#L1-L1].",
      surfacedWikiLeads: [],
      surfacedCandidates: [],
      verifiedReadExcerpts: [{ doc_id: "doc_9", title: "Spec", excerpt: "L1: Limit is 100ms." }],
      remainingWallMs: 90_000,
      verifierTools: {
        readDocLines: ({ doc_id }) => `L1: Limit is 100ms in ${doc_id}.`,
      },
    });
    assert.equal(pdeRes.verdict, "PASS");
    assert.equal(pdeRes.auditToolCalls, 1);
    assert.equal(pdeRes.usage?.cacheReadTokens, 3200);
    assert.equal(pdeRes.usage?.cacheWriteTokens, 3290);
    assert.equal(pdeRes.usageTurns?.length, 2, "PDE must emit per-round usageTurns instead of 1 summed entry");
    assert.equal(pdeRes.usageTurns?.[0]?.cacheWriteTokens, 3200);
    assert.equal(pdeRes.usageTurns?.[1]?.cacheWriteTokens, 90);
    assert.equal(pdeRes.usageTurns?.[1]?.cacheReadTokens, 3200);

    const cf = createCleanContextFinalizer({
      modelId: "claude-haiku-5-5",
      baseUrl,
      llmProvider: "anthropic_compat",
      thinkingLevel: "medium",
      apiKey: FAKE_SYNTHETIC_KEY,
    });
    const cfRes = await cf({
      question: "What limit applies?",
      verifiedReadExcerpts: [{ doc_id: "doc_9", title: "Spec", excerpt: "L1: Limit is 100ms." }],
      draftAnswer: "Limit is 100ms [doc_9#L1-L1].",
    });
    assert.equal(cfRes.text, "Clean verified response [doc_9#L1-L2].");
    assert.equal(cfRes.usage?.cacheReadTokens, 2900);

    assert.equal(seenRequests.length, 3);
    for (const r of seenRequests) {
      assert.equal(r.url, "/v1/messages");
      assert.equal(r.headers["x-api-key"], FAKE_SYNTHETIC_KEY);
      assert.equal(r.body.thinking?.type, "adaptive");
      assert.equal(r.body.output_config?.effort, "medium");
      assert.deepEqual(r.body.system?.[0]?.cache_control, { type: "ephemeral" });
    }
    // 1-shot CleanContextFinalizer must omit user cache_control while retaining system[0].cache_control
    const cfReq = seenRequests[2]!;
    const cfFirstUser = cfReq.body.messages[0];
    assert.equal(cfFirstUser.content[cfFirstUser.content.length - 1].cache_control, undefined);
    // PDE round 2 must carry cache_control on tools[-1], first user[-1], and final tool_result[-1]
    const pdeRound2 = seenRequests[1]!;
    assert.deepEqual(pdeRound2.body.tools[pdeRound2.body.tools.length - 1].cache_control, {
      type: "ephemeral",
    });
    const firstUser = pdeRound2.body.messages[0];
    const lastUser = pdeRound2.body.messages[pdeRound2.body.messages.length - 1];
    assert.deepEqual(firstUser.content[firstUser.content.length - 1].cache_control, {
      type: "ephemeral",
    });
    assert.deepEqual(lastUser.content[lastUser.content.length - 1].cache_control, {
      type: "ephemeral",
    });
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
