"""Unit tests for OpenAI-compatible provider adapter, secrets, pricing, and compiler SSE parsing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
from pydantic import SecretStr

from agent_retrieval.compiler import hippocampal_compiler as hc
from agent_retrieval.compiler import runtime
from agent_retrieval.compiler.llm_client import MAX_OUTPUT_TOKENS, CostGuard, LlmClient
from agent_retrieval.config import OPENAI_COMPAT_PRICES_PATH, Settings, load_secret
from agent_retrieval.config.secrets import normalize_secret_token

FAKE_OPENAI_TOKEN = "sk-fake-openai-compat-unit-token-0001"


def test_normalize_secret_token_strips_bom_and_whitespace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AR_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert normalize_secret_token(f"\ufeff  {FAKE_OPENAI_TOKEN}\r\n\t ") == FAKE_OPENAI_TOKEN
    key_file = tmp_path / "openai_fake.txt"
    key_file.write_text(f"\ufeff {FAKE_OPENAI_TOKEN}\n", encoding="utf-8")
    key_file.chmod(0o600)
    cfg = Settings(_env_file=None, var_dir=tmp_path / "var", openai_api_key_file=key_file)
    loaded = load_secret("openai_compat", cfg)
    assert isinstance(loaded, SecretStr)
    assert loaded.get_secret_value() == FAKE_OPENAI_TOKEN


def test_settings_defaults_point_to_openai_compat_while_preserving_glm_fields(
    tmp_path: Path, monkeypatch
) -> None:
    for var in (
        "AR_LLM_PROVIDER",
        "AR_OPENAI_MODEL",
        "AR_OPENAI_EFFORT",
        "AR_OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = Settings(_env_file=None, var_dir=tmp_path / "var")
    assert cfg.llm_provider == "openai_compat"
    assert cfg.openai_model == "gpt-5"
    assert cfg.effective_openai_preprocess_model == "gpt-5"
    assert cfg.openai_effort == "medium"
    assert cfg.openai_preprocess_effort == "low"
    assert cfg.openai_base_url == "https://api.openai.com/v1"
    assert cfg.glm_model == "glm-5.3"
    assert cfg.preprocess_model == "glm-5.3-flash"
    assert OPENAI_COMPAT_PRICES_PATH.is_file()


def _sse_chunk(obj: dict[str, object]) -> str:
    return f"data: {json.dumps(obj)}"


def test_llm_client_openai_compat_wire_json_and_sse(tmp_path: Path) -> None:
    seen_requests: list[tuple[str, dict[str, object], dict[str, str]]] = []
    call_idx = 0

    def _handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        headers = {k.lower(): v for k, v in request.headers.items()}
        seen_requests.append((str(request.url), body, headers))
        if call_idx == 1:
            return httpx2.Response(
                200,
                json={
                    "choices": [{"message": {"content": "json-ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 300,
                        "prompt_tokens_details": {"cached_tokens": 400},
                    },
                },
            )
        sse_body = "\n".join(
            [
                _sse_chunk({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}),
                _sse_chunk({"choices": [{"index": 0, "delta": {"content": "sse-"}}]}),
                _sse_chunk(
                    {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
                ),
                _sse_chunk(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 100,
                            "prompt_tokens_details": {"cached_tokens": 100},
                        },
                    }
                ),
                "data: [DONE]",
            ]
        )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    runtime.configure(
        runtime.Runtime(
            settings=Settings(
                _env_file=None,  # type: ignore[call-arg]
                var_dir=tmp_path / "var",
                cache_dir=tmp_path / "cache",
                llm_provider="openai_compat",
            ),
            llm_transport=httpx2.MockTransport(_handler),
            api_key=SecretStr(FAKE_OPENAI_TOKEN),
        )
    )
    guard = CostGuard(cap=1.0)
    res1 = LlmClient(guard).complete("probe_json", "sha1", "hello 1")
    res2 = LlmClient(guard).complete("probe_sse", "sha2", "hello 2")

    assert res1.text == "json-ok"
    assert res2.text == "sse-ok"
    assert guard.model_calls == 2
    assert guard.input_tokens == 1700
    assert guard.output_tokens == 400
    assert 0.0 < guard.spent < 1.0

    for url, body, headers in seen_requests:
        assert url == "https://api.openai.com/v1/chat/completions"
        assert headers.get("authorization") == f"Bearer {FAKE_OPENAI_TOKEN}"
        assert "anthropic-version" not in headers
        assert body["model"] == "gpt-5"
        assert body["reasoning_effort"] == "medium"
        assert body["max_completion_tokens"] == MAX_OUTPUT_TOKENS
        assert "thinking" not in body
        assert "output_config" not in body


def test_compiler_cached_client_efforts_and_sse_parsing(tmp_path: Path) -> None:
    seen: list[dict[str, object]] = []

    def _handler(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        sse_body = "\n".join(
            [
                _sse_chunk(
                    {"choices": [{"index": 0, "delta": {"content": body["reasoning_effort"]}}]}
                ),
                _sse_chunk(
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": "-done"}, "finish_reason": "stop"}
                        ]
                    }
                ),
                _sse_chunk(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 200,
                            "completion_tokens": 50,
                            "prompt_tokens_details": {"cached_tokens": 50},
                        },
                    }
                ),
                "data: [DONE]",
            ]
        )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    cli = hc.W14CachedLlmClient(
        cache_dir=tmp_path / "hc_cache",
        api_key=FAKE_OPENAI_TOKEN,
        transport=httpx2.MockTransport(_handler),
    )
    try:
        out1 = cli.complete(
            stage="pass1_extract",
            model=hc.PASS1_MODEL,
            prompt_sha="sha_p1",
            system_prompt="sys1",
            prompt="u1",
            effort=hc.PASS1_EFFORT,
        )
        out2 = cli.complete(
            stage="pass2_local_wiki",
            model=hc.PASS234_MODEL,
            prompt_sha="sha_p2",
            system_prompt="sys2",
            prompt="u2",
            effort=hc.PASS234_EFFORT,
        )
    finally:
        cli.close()

    assert out1 == "low-done"
    assert out2 == "medium-done"
    assert len(seen) == 2
    assert seen[0]["model"] == "gpt-5"
    assert seen[0]["reasoning_effort"] == "low"
    assert seen[0]["max_completion_tokens"] == 8192
    assert seen[1]["model"] == "gpt-5"
    assert seen[1]["reasoning_effort"] == "medium"
    assert seen[1]["max_completion_tokens"] == 16384
    stats = cli.summary_dict()
    assert stats["pass1_extract:gpt-5"]["cache_read_tokens"] == 50
    assert stats["pass2_local_wiki:gpt-5"]["output_tokens"] == 50
