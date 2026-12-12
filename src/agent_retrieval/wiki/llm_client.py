"""Disk-cached synchronous Anthropic/OpenAI-compatible LLM client for Wiki compilation."""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2

from agent_retrieval.compiler.resolve import atomic_write, canon_json
from agent_retrieval.config import Settings, load_secret
from agent_retrieval.wiki.common import DEFAULT_OPENAI_CHAT_URL, RETRYABLE_STATUS_CODES, RETRY_BACKOFF_S

class W14FatalLlmError(RuntimeError):
    """Non-retryable API/auth/quota/balance error."""


@dataclass
class ModelUsageStats:
    model: str
    api_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    wall_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "output_tokens": self.output_tokens,
            "retries": self.retries,
            "wall_ms": self.wall_ms,
        }


def _collect_openai_sse(lines: Any) -> dict[str, Any]:
    """Assemble an OpenAI Chat Completions payload from SSE ``data:`` lines."""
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
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
            if choice.get("finish_reason"):
                finish = str(choice["finish_reason"])
    if not seen_chunk:
        raise RuntimeError("Empty SSE stream from OpenAI-compatible API")
    return {
        "choices": [
            {
                "message": {"content": "".join(parts)},
                "finish_reason": finish or "stop",
            }
        ],
        "usage": usage,
    }


class W14CachedLlmClient:
    """Thread-safe disk-cached client for OpenAI-compatible Chat Completions."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        api_key: str | None = None,
        transport: httpx2.BaseTransport | None = None,
        url: str = DEFAULT_OPENAI_CHAT_URL,
        timeout_s: float = 300.0,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._explicit_api_key = api_key
        self._transport = transport
        self.url = url
        self.timeout_s = timeout_s
        self._local = threading.local()
        self._clients: list[httpx2.Client] = []
        self._lock = threading.Lock()
        self.stats_by_stage: dict[str, ModelUsageStats] = {}

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        settings = Settings()
        return load_secret("openai_compat", settings).get_secret_value()

    def _get_client(self) -> httpx2.Client:
        cli = getattr(self._local, "client", None)
        if cli is None:
            cli = httpx2.Client(
                transport=self._transport,
                timeout=httpx2.Timeout(self.timeout_s, connect=20.0),
            )
            self._local.client = cli
            with self._lock:
                self._clients.append(cli)
        return cli  # type: ignore[no-any-return]

    def close(self) -> None:
        with self._lock:
            for c in self._clients:
                c.close()
            self._clients.clear()

    def _stat(self, stage: str, model: str) -> ModelUsageStats:
        key = f"{stage}:{model}"
        with self._lock:
            if key not in self.stats_by_stage:
                self.stats_by_stage[key] = ModelUsageStats(model=model)
            return self.stats_by_stage[key]

    def summary_dict(self) -> dict[str, Any]:
        with self._lock:
            return {k: v.to_dict() for k, v in sorted(self.stats_by_stage.items())}

    def complete(
        self,
        *,
        stage: str,
        model: str,
        prompt_sha: str,
        prompt: str,
        system_prompt: str | None = None,
        effort: str = "low",
        max_tokens: int | None = None,
    ) -> str:
        eff_max = max_tokens or (8_192 if stage == "pass1_extract" else 16_384)
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": eff_max,
            "messages": messages,
            "reasoning_effort": effort,
        }

        cache_key = hashlib.sha256(
            f"{prompt_sha}\0{model}\0{effort}\0{canon_json(body)}".encode()
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json"
        stat = self._stat(stage, model)

        if cache_path.is_file():
            try:
                cached_obj = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached_obj, dict) and isinstance(cached_obj.get("text"), str):
                    with self._lock:
                        stat.cache_hits += 1
                    return str(cached_obj["text"])
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass

        secret = self._resolve_api_key()
        headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        client = self._get_client()
        max_attempts = len(RETRY_BACKOFF_S) + 2
        last_err: Exception | None = None
        use_sse = self._transport is None
        wire_body = (
            {**body, "stream": True, "stream_options": {"include_usage": True}}
            if use_sse
            else {**body, "stream": False}
        )

        for attempt in range(max_attempts):
            t0 = time.monotonic()
            status_code = 0
            preview = ""
            data: dict[str, Any] = {}
            try:
                if use_sse:
                    with client.stream("POST", self.url, json=wire_body, headers=headers) as resp:
                        status_code = resp.status_code
                        if status_code != 200:
                            preview = resp.read().decode("utf-8", errors="replace")[:320]
                        else:
                            data = _collect_openai_sse(resp.iter_lines())
                else:
                    resp = client.post(self.url, json=wire_body, headers=headers)
                    status_code = resp.status_code
                    if status_code != 200:
                        preview = resp.text[:320]
                    else:
                        ctype = (resp.headers.get("content-type") or "").lower()
                        if "text/event-stream" in ctype or resp.text.lstrip().startswith("data:"):
                            data = _collect_openai_sse(resp.text.splitlines())
                        else:
                            data = resp.json()
            except (httpx2.TimeoutException, httpx2.TransportError) as exc:
                last_err = exc
                if attempt + 1 >= max_attempts:
                    raise RuntimeError(
                        f"{model} request failed after {max_attempts} attempts: {exc}"
                    ) from exc
                with self._lock:
                    stat.retries += 1
                delay = RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)]
                time.sleep(delay * (0.85 + 0.3 * random.random()))
                continue

            wall_ms = int((time.monotonic() - t0) * 1000)
            if status_code != 200:
                is_fatal_balance = (
                    '"code":"1113"' in preview
                    or '"code": "1113"' in preview
                    or "[1113]" in preview
                    or "insufficient_quota" in preview
                )
                if is_fatal_balance or status_code in (401, 403):
                    raise W14FatalLlmError(
                        f"Non-retryable LLM API HTTP {status_code}: {preview}"
                    )
                if status_code in RETRYABLE_STATUS_CODES and attempt + 1 < max_attempts:
                    last_err = RuntimeError(f"HTTP {status_code}: {preview}")
                    with self._lock:
                        stat.retries += 1
                    delay = RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)]
                    time.sleep(delay * (0.85 + 0.3 * random.random()))
                    continue
                raise RuntimeError(f"LLM API HTTP {status_code}: {preview}")

            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            with self._lock:
                stat.api_calls += 1
                stat.input_tokens += int(
                    usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                )
                stat.cache_read_tokens += int(
                    details.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0
                )
                stat.output_tokens += int(
                    usage.get("completion_tokens") or usage.get("output_tokens") or 0
                )
                stat.wall_ms += wall_ms

            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise RuntimeError(f"Malformed OpenAI choices: {type(choices).__name__}")
            choice0 = choices[0] or {}
            message = choice0.get("message") or {}
            text = message.get("content")
            if not isinstance(text, str) or not text:
                raise RuntimeError(f"Empty content block from {model} API")
            stop_reason = str(choice0.get("finish_reason") or "stop")

            if stop_reason not in ("stop", "end_turn", "stop_sequence"):
                last_err = RuntimeError(f"Truncated {model} reply finish_reason={stop_reason}")
                if attempt + 1 < max_attempts:
                    with self._lock:
                        stat.retries += 1
                    continue
                raise last_err

            atomic_write(cache_path, json.dumps({"text": text}, ensure_ascii=False))
            return text

        raise RuntimeError(f"Exhausted retries for {model}: {last_err}")


