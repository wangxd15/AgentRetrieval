"""Chat client with a request-level cache and a cost guard (SPEC section 2.4, D8).

Two providers, two wire protocols, one code path. DeepSeek speaks OpenAI-compatible
``/chat/completions``; GLM (Z.ai / bigmodel.cn) is reached through its **Anthropic-compatible**
``/v1/messages`` endpoint, which is the one that answers for this account -- the OpenAI-compatible
``/api/paas/v4`` path returns 1113 "insufficient balance" and rejects ``reasoning_effort=medium``
with 400 code 1210. Protocol, base URL, key file, model ID, thinking level and price table all
come from ``Settings``, so a provider switch stays a config change.

The cache key is sha256(prompt_sha, model, canonical request body). It never contains the API
key, which only travels in the Authorization header.
"""

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import httpx2

from agent_retrieval.config import (
    OPENAI_COMPAT_PRICES_PATH,
    DEEPSEEK_PRICES_PATH,
    GLM_PRICES_PATH,
    ConfigError,
    LiveLockHeld,
    load_secret,
)
from agent_retrieval.config import live_lock as _live_lock
from agent_retrieval.contracts import ErrorCode, Usage
from agent_retrieval.compiler import runtime
from agent_retrieval.compiler.resolve import atomic_write, canon_json, sha

# Base URLs are explicit so an SDK default can never redirect a key elsewhere. The path suffix
# is part of the provider: GLM's OpenAI-compatible surface is a different product with a
# different balance, so only the Anthropic-compatible one is wired here.
BASE_URLS: Final[dict[str, str]] = {
    "deepseek": "https://api.deepseek.com",
    "glm": "https://open.bigmodel.cn/api/anthropic",
    "openai_compat": "https://api.openai.com/v1",
}
PATHS: Final[dict[str, str]] = {
    "deepseek": "/chat/completions",
    "glm": "/v1/messages",
    "openai_compat": "/chat/completions",
}
PROTOCOLS: Final[dict[str, str]] = {
    "deepseek": "openai",
    "glm": "anthropic",
    "openai_compat": "openai",
}
PRICE_PATHS: Final[dict[str, Path]] = {
    "deepseek": DEEPSEEK_PRICES_PATH,
    "glm": GLM_PRICES_PATH,
    "openai_compat": OPENAI_COMPAT_PRICES_PATH,
}
# Anthropic clients must announce a protocol version; bigmodel.cn honours the standard one.
ANTHROPIC_VERSION: Final = "2023-06-01"
TIMEOUT_S: Final = 120.0
# Live reasoning calls can exceed 90s; SSE streaming uses 300s read timeout to avoid Cloudflare 524.
STREAM_READ_TIMEOUT_S: Final = 300.0
# Sent on every request: the API's unset default (8K non-thinking) truncated catalog_synthesize
# mid-JSON on the first S4a build. 64K is the documented thinking-mode default; a full reply
# costs about $0.08 at the peak output rate, and the cost guard still caps the run.
MAX_OUTPUT_TOKENS: Final = 65_536


class LlmError(RuntimeError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LlmResult:
    text: str
    cached: bool
    model: str
    request_hash: str
    prompt_sha: str


@dataclass
class CostGuard:
    """Accumulates usage and refuses new paid calls once ``cap`` is reached."""

    cap: float | None = None
    spent: float = 0.0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    wall_ms: int = 0
    _unpriced: bool = field(default=False, repr=False)

    def exhausted(self) -> bool:
        return self.cap is not None and self.spent >= self.cap

    def usage(self) -> Usage:
        return Usage(
            model_calls=self.model_calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            wall_ms=self.wall_ms,
            cost_usd=round(self.spent, 8),
            cache_hits=self.cache_hits,
        )


def _price(provider: str, model: str) -> dict[str, Any]:
    table = json.loads(PRICE_PATHS[provider].read_text(encoding="utf-8"))["models"]
    if model not in table:
        raise LlmError(ErrorCode.invalid_request, f"no recorded price for model {model!r}")
    p: dict[str, Any] = table[model]
    return p


def _cost(provider: str, model: str, hit: int, miss: int, out: int, write: int = 0) -> float | None:
    """None when the table lacks a rate the request actually used (never a guess)."""
    p = _price(provider, model)
    if (hit and p["input_cache_hit_usd_per_1m"] is None) or (
        write and p.get("input_cache_write_usd_per_1m") is None
    ):
        return None
    write_rate = p.get("input_cache_write_usd_per_1m") or 0.0
    return (
        float(
            hit * p["input_cache_hit_usd_per_1m"]
            + write * write_rate
            + miss * p["input_miss_usd_per_1m"]
            + out * p["output_usd_per_1m"]
        )
        / 1_000_000
    )


def parse_json(text: str) -> Any:
    """Parse a model reply that should be JSON; tolerate a code fence or surrounding prose."""
    s = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
    if fence:
        s = fence.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a >= 0 and b > a:
            return json.loads(s[a : b + 1])
        raise


class LlmClient:
    def __init__(self, guard: CostGuard | None = None) -> None:
        self.rt = runtime.get()
        self.guard = guard if guard is not None else CostGuard()
        settings = self.rt.settings
        self.provider = settings.llm_provider
        if self.provider == "openai_compat":
            self.model = settings.openai_model
            self.effort = settings.openai_effort
            base_url = settings.openai_base_url.rstrip("/")
        elif self.provider == "glm":
            self.model = settings.glm_model
            self.effort = settings.glm_effort
            base_url = BASE_URLS[self.provider]
        else:
            model = settings.deepseek_model
            if model is None:
                raise LlmError(ErrorCode.invalid_request, "AR_DEEPSEEK_MODEL is not set")
            self.model = model
            self.effort = settings.deepseek_effort
            base_url = BASE_URLS[self.provider]
        self.protocol = PROTOCOLS[self.provider]
        self.url = base_url + PATHS[self.provider]
        timeout = (
            httpx2.Timeout(STREAM_READ_TIMEOUT_S, connect=20.0)
            if self.provider == "openai_compat"
            else TIMEOUT_S
        )
        self._http = httpx2.Client(transport=self.rt.llm_transport, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def _body(self, prompt: str) -> dict[str, Any]:
        if self.provider == "openai_compat":
            # Native OpenAI Chat Completions payload (no DeepSeek/Anthropic thinking blocks).
            body: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_completion_tokens": MAX_OUTPUT_TOKENS,
            }
            if self.effort != "off":
                body["reasoning_effort"] = self.effort
            return body
        if self.protocol == "anthropic":
            # Anthropic shape: the system prompt is a field, not a message role, and thinking is
            # a block type. "off" disables it; the other levels ride reasoning_effort.
            body: dict[str, Any] = {
                "model": self.model,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [{"role": "user", "content": prompt}],
            }
            if self.effort == "off":
                body["thinking"] = {"type": "disabled"}
            else:
                body["thinking"] = {"type": "enabled"}
                body["reasoning_effort"] = self.effort
            return body
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "thinking": {"type": "disabled"} if self.effort == "off" else {"type": "enabled"},
        }
        if self.effort != "off":
            body["reasoning_effort"] = self.effort
        return body

    def _headers(self, secret: str) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {secret}"}
        if self.protocol == "anthropic":
            headers["anthropic-version"] = ANTHROPIC_VERSION
        return headers

    @staticmethod
    def _collect_openai_sse(lines: Any) -> dict[str, Any]:
        parts: list[str] = []
        finish: str | None = None
        usage: dict[str, Any] = {}
        seen_chunk = False
        for raw_line in lines:
            line = str(raw_line).strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            seen_chunk = True
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                choice = choices[0]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str):
                    parts.append(content)
                if choice.get("finish_reason"):
                    finish = str(choice["finish_reason"])
        if not seen_chunk:
            raise ValueError("empty OpenAI SSE stream")
        return {
            "choices": [
                {
                    "message": {"content": "".join(parts)},
                    "finish_reason": finish or "stop",
                }
            ],
            "usage": usage,
        }

    def _parse(self, data: Any) -> tuple[str, str, int, int, int, int]:
        """(text, finish, cache-hit, cache-miss, cache-write, output) for either protocol."""
        if self.protocol == "anthropic":
            content = data["content"]
            if not isinstance(content, list):
                raise TypeError("content is not a list")
            # Thinking blocks are billed but are not the answer; joining the text blocks keeps a
            # reply split across blocks whole.
            texts = [b["text"] for b in content if b.get("type") == "text" and b.get("text")]
            if not texts:
                raise KeyError("no text block")
            text = "".join(texts)
            u = data["usage"]
            # Anthropic splits input three ways: input_tokens is the uncached remainder,
            # cache_creation is a write, cache_read is a hit. Do not fold hit into input_tokens.
            hit = int(u.get("cache_read_input_tokens") or 0)
            miss = int(u.get("input_tokens") or 0)
            write = int(u.get("cache_creation_input_tokens") or 0)
            stop = str(data.get("stop_reason") or "end_turn")
            finish = "stop" if stop in ("end_turn", "stop_sequence") else stop
            return text, finish, hit, miss, write, int(u.get("output_tokens") or 0)
        text = data["choices"][0]["message"]["content"]
        finish = data["choices"][0].get("finish_reason", "stop")
        u = data.get("usage") or {}
        p_tokens = int(u.get("prompt_tokens", 0))
        details = u.get("prompt_tokens_details") or {}
        hit = int(u.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0)
        return (
            text,
            finish,
            hit,
            int(u.get("prompt_cache_miss_tokens", max(0, p_tokens - hit))),
            0,
            int(u.get("completion_tokens", 0)),
        )

    def _cache_file(self, key: str) -> Path:
        return self.rt.llm_cache_dir / f"{key}.json"

    def complete(self, prompt_name: str, prompt_sha: str, prompt: str) -> LlmResult:
        body = self._body(prompt)
        key = sha(prompt_sha, self.model, canon_json(body))
        f = self._cache_file(key)
        if f.is_file():
            try:
                text = json.loads(f.read_text(encoding="utf-8"))["text"]
            except (json.JSONDecodeError, KeyError, TypeError, UnicodeDecodeError):
                text = None  # a torn write counts as a miss, never as an error
            if isinstance(text, str):
                self.guard.cache_hits += 1
                return LlmResult(text, True, self.model, key, prompt_sha)
        if self.guard.exhausted():
            raise LlmError(ErrorCode.budget_exhausted, "cost cap reached")
        _price(self.provider, self.model)  # an unpriced model cannot be capped: refuse to pay
        try:
            secret = self.rt.api_key or load_secret(self.provider, self.rt.settings)
        except ConfigError:
            raise LlmError(
                ErrorCode.invalid_request, f"{self.provider} key is not configured"
            ) from None
        auth = secret.get_secret_value()
        headers = self._headers(auth)
        t0 = time.monotonic()
        url = self.url
        wire_body = dict(body)
        use_sse_stream = False
        if self.provider == "openai_compat":
            if self.rt.llm_transport is None:
                use_sse_stream = True
                wire_body["stream"] = True
                wire_body["stream_options"] = {"include_usage": True}
            else:
                wire_body["stream"] = False
        raw_payload: Any = None
        status_code = 0
        try:
            lock_ctx = (
                _live_lock(self.rt.settings.effective_cache_dir, holder=f"entities:{prompt_name}")
                if self.rt.llm_transport is None
                else None
            )
            if lock_ctx is not None:
                lock_ctx.__enter__()
            try:
                if use_sse_stream:
                    with self._http.stream("POST", url, json=wire_body, headers=headers) as resp:
                        status_code = resp.status_code
                        if status_code == 200:
                            raw_payload = self._collect_openai_sse(resp.iter_lines())
                else:
                    r = self._http.post(url, json=wire_body, headers=headers)
                    status_code = r.status_code
                    if status_code == 200:
                        ctype = (r.headers.get("content-type") or "").lower()
                        if "text/event-stream" in ctype or r.text.lstrip().startswith("data:"):
                            raw_payload = self._collect_openai_sse(r.text.splitlines())
                        else:
                            raw_payload = r.json()
            finally:
                if lock_ctx is not None:
                    lock_ctx.__exit__(None, None, None)
        except LiveLockHeld as e:
            raise LlmError(ErrorCode.upstream_error, str(e)) from None
        except httpx2.TimeoutException:
            raise LlmError(ErrorCode.timeout, f"{self.provider} timed out") from None
        except httpx2.TransportError as e:
            raise LlmError(
                ErrorCode.upstream_error, f"{self.provider} unreachable: {type(e).__name__}"
            ) from None
        self.guard.wall_ms += int((time.monotonic() - t0) * 1000)
        if status_code != 200:
            raise LlmError(ErrorCode.upstream_error, f"{self.provider} returned {status_code}")
        try:
            text, finish, hit, miss, write, out_tokens = self._parse(raw_payload)
        except (KeyError, IndexError, TypeError, ValueError):
            raise LlmError(
                ErrorCode.upstream_error, f"{self.provider} reply is malformed"
            ) from None
        if not isinstance(text, str):
            raise LlmError(ErrorCode.upstream_error, f"{self.provider} reply has no text")
        self.guard.model_calls += 1
        self.guard.input_tokens += hit + miss + write
        self.guard.output_tokens += out_tokens
        cost = _cost(self.provider, self.model, hit, miss, out_tokens, write)
        if cost is None:
            # Keep the cap honest: an unpriced component means we stop trusting the running total.
            self.guard._unpriced = True
            self.guard.spent = float("inf")
        else:
            self.guard.spent += cost
        if finish != "stop":
            # Paid for and counted, but never cached: a cut-off reply would fail every rerun.
            raise LlmError(ErrorCode.upstream_error, f"{prompt_name}: reply stopped by {finish}")
        atomic_write(f, json.dumps({"text": text}, ensure_ascii=False))
        return LlmResult(text, False, self.model, key, prompt_sha)
