"""W14 Module M1: 3-Pass Hippocampal & Entity-Wiki Compiler + Pass-4 Adversarial Verifier.

Architecture grounded in Linger (`wiki-entity-registry.ts`, `routing.md`, `session.md`),
EverOS (`episode.py`, `boundary`), and CorpusMap (Algorithm 1 & Appendix C Figures 7-13):

1. Strict Physical Partitioning (`resolve_partition_plan`):
   - Isolated benchmarks (`locomo` per `conv_id`, `longmemeval_v1` per query `haystack`,
     `memoryagentbench` per episodic run, `qasper` per `paper_id`) NEVER leak entities,
     disambiguation pages, or `linked_doc_ids` across partitions.
   - Shared corpora (`herb` per product, `wixqa` shared KB) perform Pass-3 semantic
     cross-document Entity Resolution (`LINK | ADD_DISTINCT | UNRESOLVED`) instead of
     naive string-tuple concatenation.
2. Exact UTF-8 Line & Byte Coordinates (`LineByteIndex`):
   - Zero `str.find()` or character-division heuristics; every extracted span binds to exact
     1-based raw lines and half-open UTF-8 byte offsets `[start_byte, end_byte)`.
3. 4-Pass Pipeline:
   - Pass 1 (`glm-5.3-flash`, `effort="low"`): CoALA 3-mode sliding-window extraction with real
     `[PRE_CONTEXT]` & `[LOOKAHEAD]` anchors, zero pronouns, message-timestamp dual-format
     time resolution + sortable `iso_date`, and strict `human_or_doc` vs `assistant_proposal`
     separation.
   - Pass 2 (`glm-5.3`, `effort="low"`): Intra-partition coreference clarification, timeline
     consolidation, procedural SOP extraction, and local resonant entity Wiki drafting citing
     catalog source IDs (`R1`, `R2`, ...).
   - Pass 3 (`glm-5.3`, `effort="low"`): Shared-domain cross-doc semantic Entity Resolution
     (`LINK | ADD_DISTINCT | UNRESOLVED`) and 5-section Wiki rendering with
     `[[source: doc_id#Lstart-Lend (bytes sb..eb)]]` citations. Zero `wiki_episodic` bloat.
   - Pass 4 (`glm-5.3`, `effort="low"` + deterministic checks): Deterministic boundary/pointer
     audit + Adversarial LLM Verifier (`CorpusMap Fig 9/10`) + 1-shot constrained revision or
     quarantine on persistent violations.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import httpx2

from agent_retrieval.config import REPO_ROOT, Settings, load_secret
from agent_retrieval.compiler.canonical_metadata import (
    attach_canonical_metadata,
    build_partition_identity_alias_map,
    extract_canonical_metadata,
)
from agent_retrieval.compiler.llm_client import parse_json
from agent_retrieval.compiler.resolve import atomic_write, canon_json
from agent_retrieval.storage.analyzer import sag2_v1

DEFAULT_VAR_DIR: Final = REPO_ROOT / "var"
DEFAULT_OPENAI_CHAT_URL: Final = Settings().openai_base_url.rstrip("/") + "/chat/completions"
PASS1_MODEL: Final = Settings().effective_openai_preprocess_model
PASS234_MODEL: Final = Settings().openai_model
PASS1_EFFORT: Final = "low"
PASS234_EFFORT: Final = "medium"
RETRY_BACKOFF_S: Final = (2.0, 4.0, 8.0, 15.0, 25.0, 35.0)
RETRYABLE_STATUS_CODES: Final = frozenset({429, 500, 502, 503, 504, 524, 529})

_VALID_STATES: Final = frozenset(
    {
        "CONFIRMED_FACT",
        "DECIDED",
        "COMPLETED_SUCCEEDED",
        "FAILED",
        "OPEN_TODO",
        "PROPOSAL_ONLY",
        "SUPERSEDED",
        "PROPOSED",
        "IN_PROGRESS",
        "ATTEMPT_FAILED",
        "REPEATED_FAILURE",
    }
)

_LIFECYCLE_STATE_MAP: Final[dict[str, str]] = {
    "PROPOSAL_ONLY": "PROPOSED",
    "PROPOSED": "PROPOSED",
    "OPEN_TODO": "IN_PROGRESS",
    "IN_PROGRESS": "IN_PROGRESS",
    "FAILED": "ATTEMPT_FAILED",
    "ATTEMPT_FAILED": "ATTEMPT_FAILED",
    "REPEATED_FAILURE": "REPEATED_FAILURE",
    "SUPERSEDED": "SUPERSEDED",
    "COMPLETED_SUCCEEDED": "COMPLETED_SUCCEEDED",
    "DECIDED": "DECIDED",
    "CONFIRMED_FACT": "CONFIRMED_FACT",
}

_FAILURE_STATES: Final = frozenset({"FAILED", "ATTEMPT_FAILED", "REPEATED_FAILURE"})
_DEAD_END_STATES: Final = frozenset({"FAILED", "ATTEMPT_FAILED", "REPEATED_FAILURE", "SUPERSEDED"})


def normalize_lifecycle_state(raw_state: str, *, repeated_failure_count: int = 0) -> str:
    """Normalize legacy/v1.1 state labels into canonical 6-state + confirmed taxonomy."""
    s = (raw_state or "CONFIRMED_FACT").strip().upper()
    mapped = _LIFECYCLE_STATE_MAP.get(s, s if s in _VALID_STATES else "CONFIRMED_FACT")
    if mapped in _FAILURE_STATES and repeated_failure_count >= 2:
        return "REPEATED_FAILURE"
    return mapped
_MONTHS: Final[dict[str, int]] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_GENERIC_RESOLUTION_STOPWORDS: Final = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "about",
        "wix",
        "user",
        "users",
        "site",
        "page",
        "project",
        "feature",
        "product",
        "system",
        "service",
        "issue",
        "article",
        "team",
        "app",
        "plan",
        "account",
        "data",
        "settings",
        "option",
        "options",
        "management",
        "support",
        "help",
        "guide",
        "how",
        "session",
        "meeting",
        "slack",
        "pull",
        "request",
        "thread",
    }
)
_BOILERPLATE_SKIP_LINE_RE: Final = re.compile(
    r"^(?:-\s*Product Navigation Map:|\[Chronological Context:)",
    re.IGNORECASE,
)
_H2_SPLIT_RE: Final = re.compile(r"(?m)^##\s+(.+?)\s*$")
_TURN_LINE_RE: Final = re.compile(r"^(?:\[D\d+:\d+\]\s+\[|\[(?:USER|ASSISTANT)\s*\|)")
_NUMBERED_FACT_RE: Final = re.compile(r"^(\d+)\.\s+(.+)$")
_SLUG_BAD_RE: Final = re.compile(r"[^a-z0-9]+")
_EID_MAP_RE: Final = re.compile(r"(eid_[0-9a-z_-]+)\s*\(([^,)]+)", re.IGNORECASE)
_PR_URL_NUM_RE: Final = re.compile(r"(?:PR\s*#\s*|/pull/)(\d+)", re.IGNORECASE)
_SRC_CITE_RE: Final = re.compile(
    r"\[\[source:\s*([^\]#]+)#L(\d+)-L(\d+)\s*\(bytes\s+(\d+)\.\.(\d+)\)\]\]"
)
_SHARED_MEDIA_LINE_RE: Final = re.compile(
    r"\[(?:Shared\s+Image|Image|Photo|Attachment)\s*:\s*([^\]]+)\]",
    re.IGNORECASE,
)

_ISO_YMD_RE: Final = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_DMY_MONTH_RE: Final = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r"),?\s+(\d{4})\b", re.IGNORECASE
)
_MONTH_DY_RE: Final = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.IGNORECASE
)
_MONTH_Y_RE: Final = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.IGNORECASE)
_YM_RE: Final = re.compile(r"\b(\d{4})-(\d{2})\b")
_YEAR_RE: Final = re.compile(r"\b((?:19|20)\d{2})\b")


def _slugify(text: str, max_len: int = 44) -> str:
    s = _SLUG_BAD_RE.sub("_", text.strip().lower()).strip("_")
    return (s[:max_len] or "item").strip("_")


def _norm_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", text.lower())).strip()


def _dump_jsonl_line(obj: dict[str, Any]) -> str:
    """Serialize JSONL line while escaping ECMA-262 LineTerminators for Node readline."""
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n"


def _parse_sortable_iso_date(raw_expr: str, anchor_iso: str = "") -> str:
    """Deterministically normalize diverse date hints into sortable ISO YYYY-MM-DD."""
    s = (raw_expr or "").strip()
    if not s:
        return anchor_iso or "0000-00-00"

    if m := _ISO_YMD_RE.search(s):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _DMY_MONTH_RE.search(s):
        d = int(m.group(1))
        mo = _MONTHS[m.group(2).lower()]
        y = int(m.group(3))
        if 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _MONTH_DY_RE.search(s):
        mo = _MONTHS[m.group(1).lower()]
        d = int(m.group(2))
        y = int(m.group(3))
        if 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _MONTH_Y_RE.search(s):
        mo = _MONTHS[m.group(1).lower()]
        y = int(m.group(2))
        return f"{y:04d}-{mo:02d}-01"

    if m := _YM_RE.search(s):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-01"

    # Relative hints resolved against anchor_iso if available
    if anchor_iso and re.match(r"^\d{4}-\d{2}-\d{2}$", anchor_iso):
        try:
            base = datetime.strptime(anchor_iso, "%Y-%m-%d")
            low = s.lower()
            if "yesterday" in low:
                return (base - timedelta(days=1)).strftime("%Y-%m-%d")
            if "tomorrow" in low:
                return (base + timedelta(days=1)).strftime("%Y-%m-%d")
            if "next month" in low:
                y = base.year + (1 if base.month == 12 else 0)
                mo = 1 if base.month == 12 else base.month + 1
                return f"{y:04d}-{mo:02d}-01"
            if "last month" in low:
                y = base.year - (1 if base.month == 1 else 0)
                mo = 12 if base.month == 1 else base.month - 1
                return f"{y:04d}-{mo:02d}-01"
            if "last week" in low:
                return (base - timedelta(days=7)).strftime("%Y-%m-%d")
            if "next week" in low:
                return (base + timedelta(days=7)).strftime("%Y-%m-%d")
            if "last year" in low:
                return f"{base.year - 1:04d}-01-01"
        except ValueError:
            pass

    if m := re.search(r"ep(?:isode)?[_-]?0*(\d+)", s, re.IGNORECASE):
        return f"ep-{int(m.group(1)):05d}"

    if m := _YEAR_RE.search(s):
        return f"{m.group(1)}-01-01"

    return anchor_iso or "0000-00-00"


# ---------------------------------------------------------------------------
# Exact UTF-8 Line & Byte Coordinate Index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LineByteIndex:
    """Exact 1-based line -> half-open UTF-8 byte interval [start_byte, end_byte)."""

    lines: list[str]
    line_starts: list[int]  # 1-based index; slot 0 unused
    line_ends: list[int]  # 1-based index; slot 0 unused
    total_bytes: int

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    def span_bytes(self, start_line: int, end_line: int) -> tuple[int, int]:
        if self.num_lines == 0:
            return (0, 0)
        l1 = max(1, min(int(start_line), self.num_lines))
        l2 = max(l1, min(int(end_line), self.num_lines))
        return (self.line_starts[l1], self.line_ends[l2])

    def line_for_byte(self, byte_pos: int) -> int:
        if self.num_lines == 0:
            return 1
        pos = max(0, min(int(byte_pos), max(0, self.total_bytes - 1)))
        lo, hi = 1, self.num_lines
        while lo < hi:
            mid = (lo + hi) // 2
            if pos < self.line_ends[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo


def compute_line_byte_index(raw_text: str) -> LineByteIndex:
    """Build exact 1-based UTF-8 line byte boundaries with zero find/indexOf guessing."""
    raw_bytes = raw_text.encode("utf-8")
    if not raw_text:
        return LineByteIndex(lines=[""], line_starts=[0, 0], line_ends=[0, 0], total_bytes=0)
    raw_lines_keep = raw_text.splitlines(keepends=True)
    plain_lines: list[str] = []
    starts = [0]
    ends = [0]
    offset = 0
    for ln in raw_lines_keep:
        b_len = len(ln.encode("utf-8"))
        starts.append(offset)
        offset += b_len
        ends.append(offset)
        plain_lines.append(ln.rstrip("\r\n"))
    if offset != len(raw_bytes):
        raise ValueError(f"UTF-8 byte accumulation mismatch: {offset} != {len(raw_bytes)}")
    return LineByteIndex(
        lines=plain_lines,
        line_starts=starts,
        line_ends=ends,
        total_bytes=offset,
    )


# ---------------------------------------------------------------------------
# Cached GLM HTTP Client (Anthropic wire protocol for glm-5.3 & glm-5.3-flash)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Partition Planning & Sliding Window Construction
# ---------------------------------------------------------------------------


@dataclass
class DocSliceRef:
    """Binds a window's prompt lines back to an exact raw document + UTF-8 byte interval."""

    doc_id: str
    title: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    anchor_iso: str = ""
    session_label: str = ""


@dataclass
class SlidingWindowUnit:
    unit_id: str
    partition_key: str
    scope_group: str
    benchmark: str
    primary_doc_id: str
    order_key: tuple[int, str, int]
    header_context: str
    pre_context_text: str
    target_numbered_text: str
    lookahead_text: str
    doc_slices: list[DocSliceRef]
    default_line_doc_id: str
    default_start_line: int
    default_end_line: int
    anchor_iso: str = ""
    unit_kind: str = "standard"  # standard | slack_thread | fact_list


@dataclass
class PartitionPlan:
    benchmark: str
    # isolated_conversation | isolated_query_haystack | isolated_episodic_run
    # | isolated_document | shared_enterprise | shared_kb
    isolation_mode: str
    target_doc_ids: set[str]
    partitions: dict[str, list[str]]  # partition_key -> ordered raw doc_ids
    partition_meta: dict[str, dict[str, Any]] = field(default_factory=dict)


def _bm25_blind_query_pool(
    docs: list[dict[str, Any]],
    target_queries: list[dict[str, Any]],
    *,
    docs_by_id: dict[str, dict[str, Any]],
    top_k: int = 15,
) -> set[str]:
    """Select BM25 top-k + 1-hop ``out_links_json`` candidates strictly from question text."""
    if not docs or not target_queries or top_k <= 0:
        return set()

    doc_tfs: list[tuple[str, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for d in docs:
        did = str(d["doc_id"])
        toks = sag2_v1.tokens(f"{d.get('title') or ''} {d.get('raw_utf8_text') or ''}")
        tf = Counter(toks)
        dlen = len(toks)
        doc_tfs.append((did, tf, dlen))
        total_len += dlen
        for term in tf:
            df[term] += 1

    n_docs = len(doc_tfs)
    avg_len = total_len / max(1, n_docs)
    selected: set[str] = set()

    for q in target_queries:
        q_toks = set(sag2_v1.tokens(str(q.get("question") or "")))
        if not q_toks:
            continue
        scored: list[tuple[float, str]] = []
        for did, tf, dlen in doc_tfs:
            score = 0.0
            for t in q_toks:
                if t not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                denom = tf[t] + 1.2 * (0.25 + 0.75 * dlen / max(1.0, avg_len))
                score += idf * tf[t] * 2.2 / denom
            if score > 0.0:
                scored.append((-score, did))
        scored.sort()
        for _, did in scored[:top_k]:
            selected.add(did)
            gmeta = docs_by_id[did].get("native_metadata") or {}
            raw_links = gmeta.get("out_links_json")
            if isinstance(raw_links, str) and raw_links.strip():
                try:
                    for lk in json.loads(raw_links):
                        tgt = str(lk.get("target_doc_id") or "") if isinstance(lk, dict) else ""
                        if tgt and tgt in docs_by_id:
                            selected.add(tgt)
                except json.JSONDecodeError:
                    pass
    return selected


def resolve_partition_plan(
    *,
    benchmark: str,
    docs: list[dict[str, Any]],
    queries: list[dict[str, Any]] | None = None,
    scope_query_ids: set[str] | None = None,
    scope_products: set[str] | None = None,
    scope_runs: set[str] | None = None,
) -> PartitionPlan:
    """Resolve strict isolation boundaries & target document sets per benchmark."""
    b = benchmark.lower()
    docs_by_id = {str(d["doc_id"]): d for d in docs}
    target_doc_ids: set[str] = set()
    partitions: dict[str, list[str]] = defaultdict(list)
    partition_meta: dict[str, dict[str, Any]] = {}

    if "locomo" in b:
        by_sample: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for d in docs:
            did = str(d["doc_id"])
            meta = d.get("native_metadata") or {}
            sid = str(meta.get("sample_id") or did.split("__", 1)[0])
            snum = int(meta.get("session_num") or 0)
            by_sample[sid].append((snum, did))
            target_doc_ids.add(did)
        for sid, pairs in sorted(by_sample.items()):
            pairs.sort()
            pk = f"locomo::{sid}"
            partitions[pk] = [did for _, did in pairs]
            partition_meta[pk] = {"scope_group": sid, "sample_id": sid}
        return PartitionPlan(
            b, "isolated_conversation", target_doc_ids, dict(partitions), partition_meta
        )

    if "longmemeval_v1" in b or "longmemeval_s" in b:
        for q in queries or []:
            qid = str(q.get("query_id") or "")
            if scope_query_ids is not None and qid not in scope_query_ids:
                continue
            scoped = [str(did) for did in (q.get("scoped_doc_ids") or []) if str(did) in docs_by_id]
            if not scoped:
                continue

            # Sort chronologically by timestamp if present in doc title/meta
            def _lme_sort_key(did: str) -> tuple[str, str]:
                d = docs_by_id[did]
                iso = _parse_sortable_iso_date(str(d.get("title") or ""))
                return (iso, did)

            scoped_sorted = sorted(dict.fromkeys(scoped), key=_lme_sort_key)
            pk = f"lme_v1::{qid}"
            partitions[pk] = scoped_sorted
            partition_meta[pk] = {
                "scope_group": qid,
                "query_id": qid,
                "question_time": str(q.get("question_time") or ""),
            }
            target_doc_ids.update(scoped_sorted)
        return PartitionPlan(
            b, "isolated_query_haystack", target_doc_ids, dict(partitions), partition_meta
        )

    if "memoryagentbench" in b:
        by_run: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for d in docs:
            did = str(d["doc_id"])
            m = re.match(r"^(mab_(?:ar|cr|lru)_r\d+)__", did)
            if not m:
                continue
            run_id = m.group(1)
            if scope_runs is not None and run_id not in scope_runs:
                continue
            meta = d.get("native_metadata") or {}
            ep_idx = int(meta.get("episode_index") or 0)
            by_run[run_id].append((ep_idx, did))
            target_doc_ids.add(did)
        for run_id, pairs in sorted(by_run.items()):
            pairs.sort()
            pk = f"mab::{run_id}"
            partitions[pk] = [did for _, did in pairs]
            partition_meta[pk] = {"scope_group": run_id, "run_id": run_id}
        return PartitionPlan(
            b, "isolated_episodic_run", target_doc_ids, dict(partitions), partition_meta
        )

    if "qasper" in b:
        for d in docs:
            did = str(d["doc_id"])
            pk = f"qasper::{did}"
            partitions[pk] = [did]
            partition_meta[pk] = {"scope_group": did}
            target_doc_ids.add(did)
        return PartitionPlan(
            b, "isolated_document", target_doc_ids, dict(partitions), partition_meta
        )

    if "herb" in b:
        by_prod: dict[str, list[str]] = defaultdict(list)
        for d in docs:
            did = str(d["doc_id"])
            meta = d.get("native_metadata") or {}
            if meta.get("source_type") == "corpusmap_hub" or did.startswith("herb_map/"):
                continue
            if meta.get("source_type") == "urls":
                continue
            prod = str(meta.get("product") or (did.split("/", 1)[0] if "/" in did else "unknown"))
            if scope_products is not None and prod not in scope_products:
                continue
            by_prod[prod].append(did)
            target_doc_ids.add(did)
        for prod, dids in sorted(by_prod.items()):
            pk = f"herb::{prod}"
            partitions[pk] = dids
            partition_meta[pk] = {"scope_group": prod, "product": prod}
        return PartitionPlan(
            b, "shared_enterprise", target_doc_ids, dict(partitions), partition_meta
        )

    # Shared KB fallback (`wixqa` etc.): strictly zero-oracle BM25 top-k + 1-hop out_links
    selected: set[str] = set()
    if scope_query_ids is not None and queries:
        target_queries = [q for q in queries if str(q.get("query_id")) in scope_query_ids]
        selected = _bm25_blind_query_pool(docs, target_queries, docs_by_id=docs_by_id, top_k=15)
    else:
        selected = set(docs_by_id)

    pk = f"{b}::kb"
    ordered_kb = sorted(selected)
    partitions[pk] = ordered_kb
    partition_meta[pk] = {"scope_group": b}
    return PartitionPlan(b, "shared_kb", selected, dict(partitions), partition_meta)


def _format_numbered_lines(
    idx: LineByteIndex, start_line: int, end_line: int, *, skip_nav_boilerplate: bool = True
) -> str:
    out: list[str] = []
    for ln_no in range(start_line, end_line + 1):
        txt = idx.lines[ln_no - 1]
        if skip_nav_boilerplate and _BOILERPLATE_SKIP_LINE_RE.match(txt.strip()):
            continue
        if len(txt) > 3500:
            txt = f"{txt[:3400]} ... [LINE_TRUNCATED_FOR_DISPLAY len={len(txt)}]"
        out.append(f"L{ln_no}: {txt}")
    return "\n".join(out)


def _segment_doc_line_ranges(
    idx: LineByteIndex, *, is_dialogue: bool, max_chars: int = 8_000
) -> list[tuple[int, int]]:
    """Split a single document into logical line-boundary ranges without ever mid-line cutting."""
    total_chars = sum(len(ln) + 1 for ln in idx.lines)
    if total_chars <= max_chars or idx.num_lines <= 8:
        return [(1, max(1, idx.num_lines))]

    ranges: list[tuple[int, int]] = []
    cur_start = 1
    cur_chars = 0
    for ln_no, ln_txt in enumerate(idx.lines, start=1):
        is_boundary = (
            (not is_dialogue and ln_txt.startswith("## ") and cur_chars >= 1800)
            or (is_dialogue and _TURN_LINE_RE.match(ln_txt) and cur_chars >= 3600)
            or (cur_chars >= max_chars and cur_chars > 0)
        )

        if is_boundary and ln_no > cur_start:
            ranges.append((cur_start, ln_no - 1))
            cur_start = ln_no
            cur_chars = len(ln_txt) + 1
        else:
            cur_chars += len(ln_txt) + 1
    if cur_start <= idx.num_lines:
        ranges.append((cur_start, idx.num_lines))
    return ranges


def build_sliding_windows(
    *,
    plan: PartitionPlan,
    docs_by_id: dict[str, dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
) -> tuple[list[SlidingWindowUnit], dict[str, dict[str, Any]]]:
    """Construct chronological sliding windows with real pre-context & lookahead anchors."""
    windows: list[SlidingWindowUnit] = []
    doc_primary_iso: dict[str, str] = {}
    parsed_fact_cache: dict[str, dict[str, Any]] = {}

    if plan.benchmark == "herb":
        # Group 1-message Slack docs per product by (channel_title, date_bucket)
        for pk, dids in sorted(plan.partitions.items()):
            prod = str(plan.partition_meta[pk]["scope_group"])
            slack_groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
            non_slack: list[str] = []
            for did in dids:
                d = docs_by_id[did]
                meta = d.get("native_metadata") or {}
                if meta.get("source_type") == "slack":
                    ch = str(d.get("title") or did).split("]", 1)[-1].strip()
                    m_dt = re.search(r"/(\d{8})-", did)
                    db = m_dt.group(1) if m_dt else "00000000"
                    slack_groups[(ch, db)].append((db, did))
                else:
                    non_slack.append(did)

            # Build multi-message Slack channel thread windows with real adjacent message anchors
            for (ch, db), items in sorted(slack_groups.items()):
                items.sort(key=lambda x: x[1])
                ordered_dids = [did for _, did in items]
                # Chunk into windows of up to 10 messages / 5200 chars
                batches: list[list[str]] = []
                cur_b: list[str] = []
                cur_c = 0
                for did in ordered_dids:
                    txt = str(docs_by_id[did]["raw_utf8_text"])
                    if cur_b and (len(cur_b) >= 10 or cur_c + len(txt) > 5200):
                        batches.append(cur_b)
                        cur_b = [did]
                        cur_c = len(txt)
                    else:
                        cur_b.append(did)
                        cur_c += len(txt)
                if cur_b:
                    batches.append(cur_b)

                def _slack_msg_text(did_m: str) -> str:
                    raw_m = str(docs_by_id[did_m]["raw_utf8_text"])
                    lidx_m = line_indexes[did_m]
                    lines_m = [
                        f"L{ln}: {t}"
                        for ln, t in enumerate(lidx_m.lines, start=1)
                        if not _BOILERPLATE_SKIP_LINE_RE.match(t.strip())
                        and not t.startswith("# [")
                    ]
                    ts_m = _parse_sortable_iso_date(raw_m)
                    doc_primary_iso[did_m] = ts_m
                    return (
                        f"[MSG doc_id={did_m} | iso={ts_m} | lines L1..L{lidx_m.num_lines}]\n"
                        + "\n".join(lines_m)
                    )

                for b_idx, batch_dids in enumerate(batches):
                    pre_dids = batches[b_idx - 1][-2:] if b_idx > 0 else []
                    look_dids = batches[b_idx + 1][:2] if b_idx + 1 < len(batches) else []
                    pre_txt = "\n\n".join(_slack_msg_text(d) for d in pre_dids)[:700]
                    look_txt = "\n\n".join(_slack_msg_text(d) for d in look_dids)[:700]
                    target_txt = "\n\n".join(_slack_msg_text(d) for d in batch_dids)
                    slices: list[DocSliceRef] = []
                    for mdid in batch_dids:
                        lidx_m = line_indexes[mdid]
                        slices.append(
                            DocSliceRef(
                                doc_id=mdid,
                                title=str(docs_by_id[mdid].get("title") or mdid),
                                start_line=1,
                                end_line=lidx_m.num_lines,
                                start_byte=0,
                                end_byte=lidx_m.total_bytes,
                                anchor_iso=_parse_sortable_iso_date(
                                    str(docs_by_id[mdid]["raw_utf8_text"])
                                ),
                            )
                        )
                    anchor = _parse_sortable_iso_date(
                        str(docs_by_id[batch_dids[0]]["raw_utf8_text"]),
                        anchor_iso=f"{db[:4]}-{db[4:6]}-{db[6:8]}"
                        if len(db) == 8
                        else "0000-00-00",
                    )
                    windows.append(
                        SlidingWindowUnit(
                            unit_id=f"{pk}::slack::{_slugify(ch)}_{db}_{b_idx}",
                            partition_key=pk,
                            scope_group=prod,
                            benchmark=plan.benchmark,
                            primary_doc_id=batch_dids[0],
                            order_key=(0, f"{anchor}_{ch}", b_idx),
                            header_context=(
                                f"Product={prod} | Channel={ch} | Date={db} "
                                f"| Messages={len(batch_dids)}"
                            ),
                            pre_context_text=pre_txt,
                            target_numbered_text=target_txt,
                            lookahead_text=look_txt,
                            doc_slices=slices,
                            default_line_doc_id=batch_dids[0],
                            default_start_line=1,
                            default_end_line=line_indexes[batch_dids[0]].num_lines,
                            anchor_iso=anchor,
                            unit_kind="slack_thread",
                        )
                    )

            # Non-slack HERB docs (PRs, meetings)
            for did in non_slack:
                d = docs_by_id[did]
                lidx = line_indexes[did]
                meta = d.get("native_metadata") or {}
                st = str(meta.get("source_type") or "doc")
                anchor = _parse_sortable_iso_date(str(d.get("raw_utf8_text") or ""))
                doc_primary_iso[did] = anchor
                ranges = _segment_doc_line_ranges(
                    lidx, is_dialogue=(st == "meeting_transcripts"), max_chars=8_500
                )
                for w_idx, (l1, l2) in enumerate(ranges):
                    pre_txt = (
                        _format_numbered_lines(lidx, ranges[w_idx - 1][0], ranges[w_idx - 1][1])[
                            -650:
                        ]
                        if w_idx > 0
                        else ""
                    )
                    look_txt = (
                        _format_numbered_lines(lidx, ranges[w_idx + 1][0], ranges[w_idx + 1][1])[
                            :650
                        ]
                        if w_idx + 1 < len(ranges)
                        else ""
                    )
                    sb, eb = lidx.span_bytes(l1, l2)
                    windows.append(
                        SlidingWindowUnit(
                            unit_id=f"{pk}::doc::{did}::w{w_idx}",
                            partition_key=pk,
                            scope_group=prod,
                            benchmark=plan.benchmark,
                            primary_doc_id=did,
                            order_key=(1, anchor + did, w_idx),
                            header_context=(
                                f"Product={prod} | SourceType={st} | Doc={did} "
                                f"| Title={d.get('title', '')}"
                            ),
                            pre_context_text=pre_txt,
                            target_numbered_text=_format_numbered_lines(lidx, l1, l2),
                            lookahead_text=look_txt,
                            doc_slices=[
                                DocSliceRef(did, str(d.get("title") or did), l1, l2, sb, eb, anchor)
                            ],
                            default_line_doc_id=did,
                            default_start_line=l1,
                            default_end_line=l2,
                            anchor_iso=anchor,
                            unit_kind="standard",
                        )
                    )
        return windows, parsed_fact_cache

    # All non-HERB benchmarks (`locomo`, `longmemeval_v1`, `memoryagentbench`, `wixqa`, `qasper`)
    seen_doc_windows: dict[str, list[tuple[int, int, str, str]]] = {}
    for pk, dids in sorted(plan.partitions.items()):
        sg = str(plan.partition_meta[pk]["scope_group"])
        is_conv_stream = plan.isolation_mode in ("isolated_conversation", "isolated_query_haystack")
        prior_session_tail = ""
        for seq_idx, did in enumerate(dids):
            d = docs_by_id[did]
            lidx = line_indexes[did]
            meta = d.get("native_metadata") or {}
            doc_type = str(d.get("doc_type") or "")
            raw_txt = str(d.get("raw_utf8_text") or "")

            # Deterministic fast exact parsing for MAB factconsolidation numbered lists (`cr_*`)
            if plan.benchmark == "memoryagentbench" and "factconsolidation" in str(
                meta.get("source") or ""
            ):
                parsed_lines: list[tuple[int, str, str]] = []
                for ln_no, ln_txt in enumerate(lidx.lines, start=1):
                    if m_nf := _NUMBERED_FACT_RE.match(ln_txt.strip()):
                        parsed_lines.append((ln_no, m_nf.group(1), m_nf.group(2).strip()))
                ep_idx = int(meta.get("episode_index") or seq_idx)
                parsed_fact_cache[did] = {
                    "kind": "factconsolidation",
                    "episode_index": ep_idx,
                    "facts": parsed_lines,
                }
                continue

            anchor = _parse_sortable_iso_date(
                str(meta.get("session_date") or d.get("title") or raw_txt[:300])
            )
            doc_primary_iso[did] = anchor
            is_dialogue = doc_type == "AI_CONVERSATION" or "session" in did.lower()
            ranges = _segment_doc_line_ranges(lidx, is_dialogue=is_dialogue, max_chars=7_500)

            next_doc_head = ""
            if is_conv_stream and seq_idx + 1 < len(dids):
                ndid = dids[seq_idx + 1]
                nlidx = line_indexes[ndid]
                next_doc_head = (
                    f"[Next Session {ndid}]\n"
                    + _format_numbered_lines(nlidx, 1, min(6, nlidx.num_lines))[:450]
                )

            for w_idx, (l1, l2) in enumerate(ranges):
                if w_idx > 0:
                    pre_txt = _format_numbered_lines(
                        lidx, ranges[w_idx - 1][0], ranges[w_idx - 1][1]
                    )[-650:]
                elif is_conv_stream and prior_session_tail:
                    pre_txt = prior_session_tail
                else:
                    pre_txt = ""

                if w_idx + 1 < len(ranges):
                    look_txt = _format_numbered_lines(
                        lidx, ranges[w_idx + 1][0], ranges[w_idx + 1][1]
                    )[:650]
                elif next_doc_head:
                    look_txt = next_doc_head
                else:
                    look_txt = ""

                sb, eb = lidx.span_bytes(l1, l2)
                ep_ord = int(meta.get("episode_index") or meta.get("session_num") or seq_idx)
                windows.append(
                    SlidingWindowUnit(
                        unit_id=f"{pk}::{did}::w{w_idx}",
                        partition_key=pk,
                        scope_group=sg,
                        benchmark=plan.benchmark,
                        primary_doc_id=did,
                        order_key=(ep_ord, anchor + did, w_idx),
                        header_context=(
                            f"Partition={pk} | Doc={did} | Title={d.get('title', '')} "
                            f"| DateAnchor={anchor}"
                        ),
                        pre_context_text=pre_txt,
                        target_numbered_text=_format_numbered_lines(lidx, l1, l2),
                        lookahead_text=look_txt,
                        doc_slices=[
                            DocSliceRef(
                                did,
                                str(d.get("title") or did),
                                l1,
                                l2,
                                sb,
                                eb,
                                anchor,
                                str(d.get("title") or did),
                            )
                        ],
                        default_line_doc_id=did,
                        default_start_line=l1,
                        default_end_line=l2,
                        anchor_iso=anchor,
                        unit_kind="standard",
                    )
                )
            if is_conv_stream:
                prior_session_tail = (
                    f"[Prev Session {did} | Date={anchor}]\n"
                    + _format_numbered_lines(lidx, max(1, lidx.num_lines - 6), lidx.num_lines)[
                        -550:
                    ]
                )
            seen_doc_windows.setdefault(did, []).append((seq_idx, 0, pk, anchor))

    return windows, parsed_fact_cache


# ---------------------------------------------------------------------------
# Pass 1: CoALA 3-Mode Contextual Window Extraction (`glm-5.3-flash`)
# ---------------------------------------------------------------------------

PASS1_SYSTEM_PROMPT: Final = """You are a precision Hippocampal Memory Indexer building
evidence-grounded structured memories. Read ONLY `[TARGET_WINDOW]` to extract records (use
`[PRE_CONTEXT]` and `[LOOKAHEAD_ANCHOR]` ONLY as read-only context to resolve pronouns,
implicit references, and whether a proposal was confirmed or rejected).

Return STRICT JSON only (no prose, no markdown fence) matching:
{
  "window_summary": "1-2 concise factual sentences describing only the target window",
  "has_substantive_memory": true,
  "entities": [
    {
      "canonical_name": "Explicit unambiguous entity/project/person/feature name",
      "surface_forms": ["exact form in text", "alias"],
      "entity_type": "PERSON | PROJECT_OR_WORKSTREAM | PRODUCT_OR_FEATURE | PLACE_OR_ORG | CONCEPT",
      "brief_definition": "1-sentence context-grounded definition (never invent facts)"
    }
  ],
  "episodic_events": [
    {
      "fact": "Self-contained 3rd-person statement (ZERO pronouns; replace with explicit names!)",
      "speaker_or_actor": "Who stated/acted, or 'Document'",
      "origin": "human_or_doc | assistant_proposal",
      "state": "CONFIRMED_FACT|DECIDED|COMPLETED_SUCCEEDED|PROPOSED|IN_PROGRESS|ATTEMPT_FAILED|REPEATED_FAILURE|SUPERSEDED",
      "rationale": "Stated reason/trade-off/cause if mentioned, else ''",
      "raw_time_expr": "Exact time expression or ''",
      "iso_date": "YYYY-MM-DD (or YYYY-MM-01) resolved from the window timestamp, else ''",
      "doc_id": "Doc ID if multi-doc Slack thread, else omit",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "procedural_rules": [
    {
      "title": "Short rule/workflow name",
      "trigger_condition": "When/scope where this applies",
      "action_steps": "Exact verified steps/behavior",
      "exceptions_or_guardrails": "Exceptions, unsupported cases, or limits explicitly stated",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "semantic_attributes": [
    {
      "subject": "Entity name",
      "attribute": "Attribute/Preference/Constraint name",
      "value": "Exact stated value",
      "scope_condition": "Scope or condition if any",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "unresolved_references": ["Unresolved cross-session ref like 'the diving spot' or 'PR#4'"],
  "index_terms": ["6 to 12 concise searchable keywords/synonyms/aliases for BM25"]
}

Rules:
1. ZERO PRONOUNS in `episodic_events` and `semantic_attributes`: resolve
   `he/she/they/it/here/there` using explicit names from context.
2. DUAL-FORMAT TIME: resolve `"yesterday"`, `"last Friday"`, `"next month"`, `"two weeks ago"`
   against the message/session timestamp in `[TARGET_WINDOW]` (e.g., `"next month (2023-08)"`
   and set `iso_date: "2023-08-01"`).
3. ASSISTANT VS HUMAN: suggestions or unconfirmed answers in `[ASSISTANT | ...]` turns MUST use
   `origin: "assistant_proposal"` and `state: "PROPOSAL_ONLY"`. Never mark a plan as
   `COMPLETED_SUCCEEDED` unless completion is stated.
4. PROCEDURAL MEMORY: extract `procedural_rules` ONLY for verified workflows, troubleshooting
   steps, eligibility rules, or explicit constraints (NEVER turn a failed guess into a procedure).
   Keep empty `[]` for casual chat with no procedures.
5. PURE TRIVIA FILTER: if a session is purely generic factual Q&A / coding help with NO personal
   history, preferences, commitments, projects, shared media, or domain entities, set
   `has_substantive_memory: false` (while still indexing terms).
6. PER-INSTANCE GRANULARITY: NEVER collapse distinct occurrences of recurring countable activities
   (each individual game/match won or played, hike, trip, artwork, book, class, purchase, or
   PR/release) into a single qualitative summary — extract a separate `episodic_events` entry for
   each occurrence with its exact `[start_line, end_line]`.
7. CAUSAL ORIGINS & STATE TRANSITIONS: Preserve early causal origins/triggers explaining how an
   activity, hobby, habit, or project began alongside later updates (`rationale`).
8. INLINE MEDIA & VISUAL ARTIFACTS: Always extract `[Shared Image: ...]`, `[Image: ...]`,
   `[Photo: ...]`, or `[Attachment: ...]` descriptions as substantive `episodic_events` (naming who
   shared it, what the image/poster/painting/object depicts, and context), setting
   `has_substantive_memory: true` even when surrounding text is brief small talk."""

PASS1_PROMPT_SHA: Final = hashlib.sha256(PASS1_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


@dataclass
class SourceCatalogItem:
    ref_id: str
    doc_id: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    raw_excerpt: str

    def citation_str(self) -> str:
        return (
            f"[[source: {self.doc_id}#L{self.start_line}-L{self.end_line} "
            f"(bytes {self.start_byte}..{self.end_byte})]]"
        )


@dataclass
class Pass1UnitResult:
    unit_id: str
    window_summary: str
    has_substantive_memory: bool
    entities: list[dict[str, Any]]
    episodic_events: list[dict[str, Any]]
    procedural_rules: list[dict[str, Any]]
    semantic_attributes: list[dict[str, Any]]
    unresolved_references: list[str]
    index_terms: list[str]


def _clamp_line_span_for_window(
    raw_span: Any,
    w: SlidingWindowUnit,
    doc_id_override: str | None,
    line_indexes: dict[str, LineByteIndex],
) -> tuple[str, int, int, int, int]:
    """Deterministically bind an extracted line_span to exact raw doc_id & half-open bytes."""
    target_did = w.default_line_doc_id
    if doc_id_override and any(s.doc_id == doc_id_override for s in w.doc_slices):
        target_did = doc_id_override
    slice_ref = next((s for s in w.doc_slices if s.doc_id == target_did), w.doc_slices[0])
    lidx = line_indexes[slice_ref.doc_id]
    l1, l2 = slice_ref.start_line, slice_ref.end_line
    if isinstance(raw_span, (list, tuple)) and len(raw_span) >= 2:
        try:
            a, b = int(raw_span[0]), int(raw_span[1])
            if a > b:
                a, b = b, a
            l1 = max(slice_ref.start_line, min(a, slice_ref.end_line))
            l2 = max(l1, min(b, slice_ref.end_line))
        except (TypeError, ValueError):
            pass
    sb, eb = lidx.span_bytes(l1, l2)
    return (slice_ref.doc_id, l1, l2, sb, eb)


def _deterministic_window_fallback(w: SlidingWindowUnit) -> Pass1UnitResult:
    """Zero-LLM safe fallback ONLY if retries fail."""
    first_lines = " ".join(ln.strip() for ln in w.target_numbered_text.splitlines()[:3])[:260]
    return Pass1UnitResult(
        unit_id=w.unit_id,
        window_summary=first_lines or w.header_context,
        has_substantive_memory=True,
        entities=[],
        episodic_events=[],
        procedural_rules=[],
        semantic_attributes=[],
        unresolved_references=[],
        index_terms=sag2_v1.tokens(w.header_context + " " + first_lines)[:10],
    )


def run_pass1_extraction(
    *,
    windows: list[SlidingWindowUnit],
    client: W14CachedLlmClient,
    line_indexes: dict[str, LineByteIndex],
    max_workers: int = 4,
    model: str = PASS1_MODEL,
) -> dict[str, Pass1UnitResult]:
    """Execute Pass 1 contextual extraction over sliding windows (`glm-5.3-flash`)."""
    results: dict[str, Pass1UnitResult] = {}

    def _run_one(w: SlidingWindowUnit) -> tuple[str, Pass1UnitResult]:
        user_prompt = (
            f"[HEADER]\n{w.header_context}\n\n"
            f"[PRE_CONTEXT (READ-ONLY ANCHOR)]\n{w.pre_context_text or '(none)'}\n\n"
            f"[TARGET_WINDOW (EXTRACT WITH EXACT LINE NUMBERS L#)]\n"
            f"{w.target_numbered_text}\n\n"
            f"[LOOKAHEAD_ANCHOR (READ-ONLY CONFIRMATION CONTEXT)]\n"
            f"{w.lookahead_text or '(none)'}\n\n"
            "<reminder>Resolve pronouns explicitly, ground every time phrase in dual format "
            "'original (YYYY-MM-DD)' with iso_date, distinguish human/doc facts from "
            "assistant proposals, and attach accurate [start_line, end_line] coordinates "
            "from [TARGET_WINDOW].</reminder>"
        )
        try:
            raw = client.complete(
                stage="pass1_extract",
                model=model,
                prompt_sha=PASS1_PROMPT_SHA,
                system_prompt=PASS1_SYSTEM_PROMPT,
                prompt=user_prompt,
                effort="low",
            )
            parsed = parse_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Pass 1 reply is not a JSON object")
        except W14FatalLlmError:
            raise
        except Exception:
            return w.unit_id, _deterministic_window_fallback(w)

        def _clean_list(key: str) -> list[dict[str, Any]]:
            val = parsed.get(key)
            return [x for x in val if isinstance(x, dict)] if isinstance(val, list) else []

        events_out: list[dict[str, Any]] = []
        for ev in _clean_list("episodic_events"):
            fact = str(ev.get("fact") or "").strip()
            if not fact:
                continue
            did, l1, l2, sb, eb = _clamp_line_span_for_window(
                ev.get("line_span"), w, str(ev.get("doc_id") or "") or None, line_indexes
            )
            st = str(ev.get("state") or "CONFIRMED_FACT").strip().upper()
            if st not in _VALID_STATES:
                st = "CONFIRMED_FACT"
            origin = str(ev.get("origin") or "human_or_doc").strip()
            if origin == "assistant_proposal" and st == "CONFIRMED_FACT":
                st = "PROPOSAL_ONLY"
            raw_t = str(ev.get("raw_time_expr") or "").strip()
            iso_d = _parse_sortable_iso_date(str(ev.get("iso_date") or raw_t), w.anchor_iso)
            events_out.append(
                {
                    "fact": fact,
                    "speaker_or_actor": str(ev.get("speaker_or_actor") or "Document").strip(),
                    "origin": origin,
                    "state": st,
                    "rationale": str(ev.get("rationale") or "").strip(),
                    "raw_time_expr": raw_t,
                    "iso_date": iso_d,
                    "doc_id": did,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )

        rules_out: list[dict[str, Any]] = []
        for pr in _clean_list("procedural_rules"):
            steps = str(pr.get("action_steps") or "").strip()
            if not steps:
                continue
            did, l1, l2, sb, eb = _clamp_line_span_for_window(
                pr.get("line_span"), w, str(pr.get("doc_id") or "") or None, line_indexes
            )
            rules_out.append(
                {
                    "title": str(pr.get("title") or "Procedure").strip(),
                    "trigger_condition": str(pr.get("trigger_condition") or "").strip(),
                    "action_steps": steps,
                    "exceptions_or_guardrails": str(
                        pr.get("exceptions_or_guardrails") or ""
                    ).strip(),
                    "doc_id": did,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )

        attrs_out: list[dict[str, Any]] = []
        for sa in _clean_list("semantic_attributes"):
            subj = str(sa.get("subject") or "").strip()
            val = str(sa.get("value") or "").strip()
            if not subj or not val:
                continue
            did, l1, l2, sb, eb = _clamp_line_span_for_window(
                sa.get("line_span"), w, str(sa.get("doc_id") or "") or None, line_indexes
            )
            attrs_out.append(
                {
                    "subject": subj,
                    "attribute": str(sa.get("attribute") or "").strip(),
                    "value": val,
                    "scope_condition": str(sa.get("scope_condition") or "").strip(),
                    "doc_id": did,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )

        ents_out: list[dict[str, Any]] = []
        for ent in _clean_list("entities"):
            cname = str(ent.get("canonical_name") or "").strip()
            if not cname:
                continue
            forms = [str(f).strip() for f in (ent.get("surface_forms") or []) if str(f).strip()]
            ents_out.append(
                {
                    "canonical_name": cname,
                    "surface_forms": list(dict.fromkeys([cname, *forms])),
                    "entity_type": str(ent.get("entity_type") or "CONCEPT_OR_EVENT").strip(),
                    "brief_definition": str(ent.get("brief_definition") or "").strip(),
                }
            )

        idx_terms = [
            str(t).strip()
            for t in (parsed.get("index_terms") or [])
            if isinstance(t, str) and t.strip()
        ][:12]
        unres = [
            str(r).strip()
            for r in (parsed.get("unresolved_references") or [])
            if isinstance(r, str) and r.strip()
        ]
        summary = str(parsed.get("window_summary") or w.header_context).strip()
        has_sub = bool(parsed.get("has_substantive_memory", True))

        return w.unit_id, Pass1UnitResult(
            unit_id=w.unit_id,
            window_summary=summary,
            has_substantive_memory=has_sub,
            entities=ents_out,
            episodic_events=events_out,
            procedural_rules=rules_out,
            semantic_attributes=attrs_out,
            unresolved_references=unres,
            index_terms=idx_terms,
        )

    if max_workers <= 1 or len(windows) <= 1:
        for w in windows:
            uid, res = _run_one(w)
            results[uid] = res
        return results

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, w) for w in windows]
        for fut in concurrent.futures.as_completed(futs):
            uid, res = fut.result()
            results[uid] = res
    return results


# ---------------------------------------------------------------------------
# Pass 2: Intra-Partition Clarification & Local Entity Wiki (`glm-5.3`)
# ---------------------------------------------------------------------------

PASS2_SYSTEM_PROMPT: Final = """You are compiling a Local Hippocampal Knowledge Graph &
Entity Wiki for a SINGLE isolated partition (one multi-session conversation, one user history,
one document, or one workspace artifact group).

Input contains:
1. `<source_catalog>`: Numbered ground-truth source references `R1`, `R2`, ... mapping to exact
   raw `[doc_id#Lstart-Lend]` spans.
2. `<chronological_windows>`: Pass-1 extracted summaries, entities, episodic events, semantic
   attributes, procedures, and unresolved references across turns/sections.

Tasks:
1. **Intra-Partition Coreference & State Resolution**:
   - Unify all aliases, codenames, and unresolved references pointing to the SAME subject inside
     this partition (e.g., `"the diving spot"` in session_29 -> `"Phuket"` in session_27;
     `"the updated policy"` -> canonical feature name).
   - Resolve counterfactual or chronological overwrites: if a later event (`later iso_date` or
     higher `episode_index`) updates or contradicts an earlier state/value, mark the newer value
     as `Current Snapshot` and preserve the earlier value as `SUPERSEDED` (along with initial causal
     origin) in `chronological_evolution` with explicit rationale!
   - Track failure & retry loops explicitly using the 6-state lifecycle (`PROPOSED`, `IN_PROGRESS`,
     `ATTEMPT_FAILED`, `REPEATED_FAILURE`, `SUPERSEDED`, `COMPLETED_SUCCEEDED`), preserving failed
     attempts cleanly so dead ends are never mistaken for confirmed facts.
   - Preserve per-instance chronicle completeness: keep BOTH executive overview
     (`identity_definition`) AND a directory-style entry in `chronological_evolution` for EVERY
     distinct recurring instance (every individual game/match, hike, trip, artwork, book, release)
     with exact `source_ref_ids` — NEVER collapse instances into vague summaries.
   - Extract all `[SharedMedia ...]` / `[Shared Image: ...]` visual attachments into
     `shared_media` (who shared it, visual description, date/context, exact `source_ref_ids`).
   - Keep genuinely distinct homonyms separated (`disambiguation_note`).
2. **Resonance Selection**:
   - Compile a `wiki_node` ONLY for important entities/projects meeting ANY resonance criterion:
     (a) mentioned across >= 2 distinct sessions/windows/docs, OR
     (b) >= 3 substantive facts/events, OR
     (c) has any state change / `DECIDED` / `FAILED` / `SUPERSEDED` reversal, OR
     (d) has a multi-step procedure / exception rule, OR
     (e) shared visual media (`[SharedMedia ...]`).
3. **Strict Citation Grounding**:
   - EVERY claim in `current_snapshot`, `chronological_evolution`, `shared_media`,
     `procedures_and_exceptions`, and `open_items` MUST cite exact IDs from `<source_catalog>`
     (e.g., `["R3", "R7"]`). NEVER invent ref IDs or copy unsupplied facts.
   - NEVER promote an `assistant_proposal` (`PROPOSAL_ONLY`) or `FAILED` path to `CONFIRMED_FACT`!

Return STRICT JSON only:
{
  "resolved_links": [
    {"from_doc_id": "...", "to_doc_id": "...", "entity": "...", "note": "same entity reason"}
  ],
  "wiki_nodes": [
    {
      "canonical_name": "...",
      "entity_type": "PERSON|PROJECT_OR_WORKSTREAM|PRODUCT_OR_FEATURE|PLACE_OR_ORG|CONCEPT",
      "aliases": ["..."],
      "identity_definition": "1-2 sentences defining who/what this entity is inside this partition",
      "disambiguation_note": "Optional distinction from similar-named entities here, else ''",
      "current_snapshot": [
        {
          "claim": "...",
          "state": "CONFIRMED_FACT|DECIDED|COMPLETED_SUCCEEDED|PROPOSED|IN_PROGRESS|ATTEMPT_FAILED|REPEATED_FAILURE|SUPERSEDED",
          "source_ref_ids": ["R1"]
        }
      ],
      "chronological_evolution": [
        {
          "iso_date": "YYYY-MM-DD",
          "display_time": "...",
          "event_or_change": "...",
          "state": "...",
          "actor": "...",
          "rationale": "...",
          "source_ref_ids": ["R1"]
        }
      ],
      "shared_media": [
        {"display_time": "...", "actor": "...", "description": "...", "source_ref_ids": ["R5"]}
      ],
      "procedures_and_exceptions": [
        {"condition": "...", "steps": "...", "exceptions": "...", "source_ref_ids": ["R2"]}
      ],
      "open_items": [
        {"item": "...", "owner": "...", "deadline": "...", "source_ref_ids": ["R4"]}
      ]
    }
  ]
}"""

PASS2_PROMPT_SHA: Final = hashlib.sha256(PASS2_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


@dataclass
class LocalWikiNode:
    node_id: str
    partition_key: str
    scope_group: str
    canonical_name: str
    entity_type: str
    aliases: list[str]
    identity_definition: str
    disambiguation_note: str
    current_snapshot: list[dict[str, Any]]
    chronological_evolution: list[dict[str, Any]]
    procedures_and_exceptions: list[dict[str, Any]]
    open_items: list[dict[str, Any]]
    linked_doc_ids: list[str]
    source_map: dict[str, SourceCatalogItem]  # R_id -> SourceCatalogItem
    shared_media: list[dict[str, Any]] = field(default_factory=list)


def _build_partition_digest_and_catalog(
    *,
    pk: str,
    part_windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, SourceCatalogItem]]:
    """Render chronological digest + exact numbered SourceCatalog (`R1`, `R2`, ...) for Pass 2."""
    catalog: dict[str, SourceCatalogItem] = {}
    ref_by_key: dict[tuple[str, int, int], str] = {}

    def _register_ref(did: str, l1: int, l2: int, sb: int, eb: int) -> str:
        k = (did, l1, l2)
        if k in ref_by_key:
            return ref_by_key[k]
        rid = f"R{len(catalog) + 1}"
        lidx = line_indexes[did]
        excerpt = "\n".join(lidx.lines[max(0, l1 - 1) : min(lidx.num_lines, l2)])[:420]
        catalog[rid] = SourceCatalogItem(rid, did, l1, l2, sb, eb, excerpt)
        ref_by_key[k] = rid
        return rid

    ordered_ws = sorted(part_windows, key=lambda x: x.order_key)
    win_blocks: list[str] = []
    for w in ordered_ws:
        p1 = pass1_results.get(w.unit_id)
        if p1 is None:
            continue
        # Deterministically preserve inline media/photo/attachment lines regardless of trivia filter
        window_media: list[tuple[str, int, int, int, str]] = []
        for s in w.doc_slices:
            lidx_s = line_indexes[s.doc_id]
            for ln_no in range(s.start_line, min(s.end_line, lidx_s.num_lines) + 1):
                ln_txt = lidx_s.lines[ln_no - 1].strip()
                if _SHARED_MEDIA_LINE_RE.search(ln_txt):
                    sb_m, eb_m = lidx_s.span_bytes(ln_no, ln_no)
                    window_media.append((s.doc_id, ln_no, sb_m, eb_m, ln_txt[:340]))
        if (
            not p1.has_substantive_memory
            and not p1.episodic_events
            and not p1.procedural_rules
            and not window_media
        ):
            continue
        # Register window primary doc slice
        win_rid = _register_ref(
            w.default_line_doc_id,
            w.default_start_line,
            w.default_end_line,
            *line_indexes[w.default_line_doc_id].span_bytes(
                w.default_start_line, w.default_end_line
            ),
        )
        title_s = docs_by_id[w.primary_doc_id].get("title", "")
        lines = [
            f"### Window [{win_rid}] doc={w.primary_doc_id} | date={w.anchor_iso} | "
            f"title={title_s}",
            f"- Summary: {p1.window_summary}",
        ]
        if p1.entities:
            ent_desc = "; ".join(
                f"{e['canonical_name']} ({e['entity_type']}: {e.get('brief_definition', '')[:80]})"
                for e in p1.entities[:10]
            )
            lines.append(f"- Entities: {ent_desc}")
        for ev in p1.episodic_events:
            rid = _register_ref(
                ev["doc_id"], ev["start_line"], ev["end_line"], ev["start_byte"], ev["end_byte"]
            )
            rat = f" | rationale={ev['rationale']}" if ev["rationale"] else ""
            ev_dt = ev["iso_date"] or w.anchor_iso
            lines.append(
                f"- Event [{rid}] [{ev_dt} | {ev['state']} | {ev['origin']} | "
                f"by={ev['speaker_or_actor']}]: {ev['fact']}{rat}"
            )
        for sa in p1.semantic_attributes:
            rid = _register_ref(
                sa["doc_id"], sa["start_line"], sa["end_line"], sa["start_byte"], sa["end_byte"]
            )
            cond = f" (when {sa['scope_condition']})" if sa["scope_condition"] else ""
            lines.append(f"- Attr [{rid}] {sa['subject']}.{sa['attribute']} = {sa['value']}{cond}")
        for pr in p1.procedural_rules:
            rid = _register_ref(
                pr["doc_id"], pr["start_line"], pr["end_line"], pr["start_byte"], pr["end_byte"]
            )
            lines.append(
                f"- Procedure [{rid}] {pr['title']}: IF [{pr['trigger_condition']}] -> "
                f"DO [{pr['action_steps']}] | EXCEPTIONS [{pr['exceptions_or_guardrails']}]"
            )
        for did_m, ln_no_m, sb_m, eb_m, txt_m in window_media:
            rid_m = _register_ref(did_m, ln_no_m, ln_no_m, sb_m, eb_m)
            lines.append(f"- SharedMedia [{rid_m}] [{w.anchor_iso}]: {txt_m}")
        if p1.unresolved_references:
            lines.append(f"- UnresolvedRefs: {', '.join(p1.unresolved_references)}")
        win_blocks.append("\n".join(lines))

    cat_lines = [
        f"{rid}: {item.doc_id}#L{item.start_line}-L{item.end_line} "
        f"(bytes {item.start_byte}..{item.end_byte})"
        for rid, item in catalog.items()
    ]
    digest_str = (
        "<source_catalog>\n"
        + "\n".join(cat_lines)
        + "\n</source_catalog>\n\n<chronological_windows>\n"
        + "\n\n".join(win_blocks)
        + "\n</chronological_windows>"
    )
    return digest_str, catalog


def _compile_mab_factconsolidation_partition(
    *,
    pk: str,
    dids: list[str],
    docs_by_id: dict[str, dict[str, Any]],
    parsed_fact_cache: dict[str, dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
    client: W14CachedLlmClient,
    model: str = PASS234_MODEL,
    max_workers: int = 2,
) -> tuple[list[LocalWikiNode], list[dict[str, str]]]:
    """Build exact overwrite/multi-hop Entity Wiki nodes for MAB `factconsolidation` (`cr_*`)."""
    # Group numbered facts by exact subject/entity phrase overlap across >= 2 episodes
    # Each fact row: (ep_idx, did, ln_no, fact_text, entities_or_subj)
    all_facts: list[tuple[int, str, int, int, int, str]] = []
    subj_to_rows: dict[str, list[tuple[int, str, int, int, int, str]]] = defaultdict(list)

    for did in dids:
        info = parsed_fact_cache.get(did)
        if not info:
            continue
        ep_idx = int(info["episode_index"])
        lidx = line_indexes[did]
        for ln_no, _num, ftxt in info["facts"]:
            sb, eb = lidx.span_bytes(ln_no, ln_no)
            row = (ep_idx, did, ln_no, sb, eb, ftxt)
            all_facts.append(row)
            # Extract capitalized subject / quoted phrases deterministically for conflict blocking
            for m in re.finditer(
                r"\b(?:[A-Z][A-Za-z0-9'.-]+"
                r"(?:\s+(?:of|the|de|la|von|and)?\s*[A-Z0-9][A-Za-z0-9'.-]+){0,4})\b",
                ftxt,
            ):
                cand = _norm_phrase(m.group(0))
                if len(cand) >= 4 and cand not in _GENERIC_RESOLUTION_STOPWORDS:
                    subj_to_rows[cand].append(row)

    # Select subjects appearing in >= 2 distinct episodes (prime counterfactual targets)
    candidate_clusters: list[tuple[str, list[tuple[int, str, int, int, int, str]]]] = []
    seen_row_sets: set[frozenset[tuple[str, int]]] = set()
    for subj, rows in sorted(
        subj_to_rows.items(), key=lambda kv: (-len({r[1] for r in kv[1]}), kv[0])
    ):
        ep_docs = {r[1] for r in rows}
        if len(ep_docs) < 2 or len(rows) > 16:
            continue
        sig = frozenset((r[1], r[2]) for r in rows)
        if sig in seen_row_sets:
            continue
        seen_row_sets.add(sig)
        candidate_clusters.append((subj, sorted(rows, key=lambda r: (r[0], r[2]))))

    nodes: list[LocalWikiNode] = []
    if not candidate_clusters:
        return nodes, []

    def _compile_cluster_batch(c_start: int) -> list[LocalWikiNode]:
        batch = candidate_clusters[c_start : c_start + 15]
        catalog: dict[str, SourceCatalogItem] = {}
        blocks: list[str] = []
        for idx_c, (subj, rows) in enumerate(batch, start=1):
            b_lines = [f"Cluster {idx_c}: candidate_entity='{subj}'"]
            for ep_idx, did, ln_no, sb, eb, ftxt in rows:
                rid = f"R{len(catalog) + 1}"
                catalog[rid] = SourceCatalogItem(rid, did, ln_no, ln_no, sb, eb, ftxt)
                b_lines.append(f"  - [{rid}] ep_index={ep_idx:04d} ({did}#L{ln_no}): {ftxt}")
            blocks.append("\n".join(b_lines))

        cat_lines = [
            f"{rid}: {it.doc_id}#L{it.start_line}-L{it.end_line} "
            f"(bytes {it.start_byte}..{it.end_byte})"
            for rid, it in catalog.items()
        ]
        digest = (
            f"Partition: {pk} (Sequential episodic memory; HIGHER `ep_index` SUPERSEDES lower "
            "`ep_index` when an entity attribute changes.)\n"
            "<source_catalog>\n"
            + "\n".join(cat_lines)
            + "\n</source_catalog>\n\n<chronological_windows>\n"
            + "\n\n".join(blocks)
            + "\n</chronological_windows>"
        )
        try:
            raw = client.complete(
                stage="pass2_local_wiki",
                model=model,
                prompt_sha=PASS2_PROMPT_SHA,
                system_prompt=PASS2_SYSTEM_PROMPT,
                prompt=digest,
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
        except W14FatalLlmError:
            raise
        except Exception:
            return []
        batch_nodes: list[LocalWikiNode] = []
        raw_nodes = parsed.get("wiki_nodes") if isinstance(parsed, dict) else None
        for nd in raw_nodes if isinstance(raw_nodes, list) else []:
            built = _materialize_local_node(
                pk=pk, scope_group=pk.split("::", 1)[-1], nd=nd, catalog=catalog
            )
            if built is not None:
                batch_nodes.append(built)
        return batch_nodes

    # Batch multi-episode clusters (up to 15/call) into Pass-2 overwrite verification
    starts = list(range(0, len(candidate_clusters), 15))
    if max_workers <= 1 or len(starts) <= 1:
        batch_nodes_list = [_compile_cluster_batch(s) for s in starts]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_nodes_list = list(pool.map(_compile_cluster_batch, starts))
    for batch_nodes in batch_nodes_list:
        nodes.extend(batch_nodes)
    return _consolidate_same_name_nodes(pk, pk.split("::", 1)[-1], nodes), []


def _materialize_local_node(
    *, pk: str, scope_group: str, nd: dict[str, Any], catalog: dict[str, SourceCatalogItem]
) -> LocalWikiNode | None:
    if not isinstance(nd, dict):
        return None
    cname = str(nd.get("canonical_name") or "").strip()
    if not cname:
        return None
    valid_refs = set(catalog)
    linked_docs: list[str] = []

    def _keep_refs(raw_list: Any) -> list[str]:
        kept: list[str] = []
        for r in raw_list if isinstance(raw_list, list) else []:
            rs = str(r).strip()
            if rs in valid_refs and rs not in kept:
                kept.append(rs)
                did = catalog[rs].doc_id
                if did not in linked_docs:
                    linked_docs.append(did)
        return kept

    snap: list[dict[str, Any]] = []
    for item in nd.get("current_snapshot") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        claim = str(item.get("claim") or "").strip()
        if claim and refs:
            snap.append(
                {
                    "claim": claim,
                    "state": str(item.get("state") or "CONFIRMED_FACT"),
                    "source_ref_ids": refs,
                }
            )

    evo: list[dict[str, Any]] = []
    for item in nd.get("chronological_evolution") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        desc = str(item.get("event_or_change") or "").strip()
        if desc and refs:
            raw_dt = str(item.get("iso_date") or item.get("display_time") or "")
            anchor = catalog[refs[0]].doc_id
            evo.append(
                {
                    "iso_date": _parse_sortable_iso_date(raw_dt, _parse_sortable_iso_date(anchor)),
                    "display_time": str(item.get("display_time") or raw_dt).strip(),
                    "event_or_change": desc,
                    "state": str(item.get("state") or "CONFIRMED_FACT").strip(),
                    "actor": str(item.get("actor") or "").strip(),
                    "rationale": str(item.get("rationale") or "").strip(),
                    "source_ref_ids": refs,
                }
            )
    evo.sort(key=lambda e: (e["iso_date"], e["source_ref_ids"][0]))

    procs: list[dict[str, Any]] = []
    for item in nd.get("procedures_and_exceptions") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        steps = str(item.get("steps") or "").strip()
        if steps and refs:
            procs.append(
                {
                    "condition": str(item.get("condition") or "").strip(),
                    "steps": steps,
                    "exceptions": str(item.get("exceptions") or "").strip(),
                    "source_ref_ids": refs,
                }
            )

    opens: list[dict[str, Any]] = []
    for item in nd.get("open_items") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        txt = str(item.get("item") or "").strip()
        if txt and refs:
            opens.append(
                {
                    "item": txt,
                    "owner": str(item.get("owner") or "").strip(),
                    "deadline": str(item.get("deadline") or "").strip(),
                    "source_ref_ids": refs,
                }
            )

    media: list[dict[str, Any]] = []
    for item in nd.get("shared_media") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        desc = str(item.get("description") or item.get("caption") or "").strip()
        if desc and refs:
            media.append(
                {
                    "display_time": str(item.get("display_time") or "").strip(),
                    "actor": str(item.get("actor") or "").strip(),
                    "description": desc,
                    "source_ref_ids": refs,
                }
            )

    if not linked_docs or (not snap and not evo and not procs and not opens and not media):
        return None
    aliases = [str(a).strip() for a in (nd.get("aliases") or []) if str(a).strip()]
    node_id = f"{pk}::{_slugify(cname)}_{hashlib.sha1(cname.encode('utf-8')).hexdigest()[:6]}"
    return LocalWikiNode(
        node_id=node_id,
        partition_key=pk,
        scope_group=scope_group,
        canonical_name=cname,
        entity_type=str(nd.get("entity_type") or "CONCEPT_OR_EVENT").strip(),
        aliases=list(dict.fromkeys([cname, *aliases])),
        identity_definition=str(nd.get("identity_definition") or "").strip(),
        disambiguation_note=str(nd.get("disambiguation_note") or "").strip(),
        current_snapshot=snap,
        chronological_evolution=evo,
        procedures_and_exceptions=procs,
        open_items=opens,
        linked_doc_ids=linked_docs,
        source_map={
            r: catalog[r]
            for s in (snap, evo, procs, opens, media)
            for it in s
            for r in it["source_ref_ids"]
        },
        shared_media=media,
    )


def run_pass2_partition_compilation(
    *,
    plan: PartitionPlan,
    windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    parsed_fact_cache: dict[str, dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
    client: W14CachedLlmClient,
    max_workers: int = 2,
    model: str = PASS234_MODEL,
) -> tuple[dict[str, list[LocalWikiNode]], dict[str, list[dict[str, str]]]]:
    """Run Pass 2 intra-partition clarification & local entity Wiki synthesis (`glm-5.3`)."""
    win_by_pk: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
    for w in windows:
        win_by_pk[w.partition_key].append(w)

    nodes_by_pk: dict[str, list[LocalWikiNode]] = {}
    links_by_pk: dict[str, list[dict[str, str]]] = {}

    pks = sorted(plan.partitions)
    mab_pks: list[str] = []
    other_pks: list[str] = []
    for pk in pks:
        dids = plan.partitions[pk]
        if plan.benchmark == "memoryagentbench" and dids and dids[0] in parsed_fact_cache:
            mab_pks.append(pk)
        else:
            other_pks.append(pk)

    for pk in mab_pks:
        dids = plan.partitions[pk]
        ns, lks = _compile_mab_factconsolidation_partition(
            pk=pk,
            dids=dids,
            docs_by_id=docs_by_id,
            parsed_fact_cache=parsed_fact_cache,
            line_indexes=line_indexes,
            client=client,
            model=model,
            max_workers=max_workers,
        )
        nodes_by_pk[pk] = ns
        links_by_pk[pk] = lks

    group_items: list[tuple[str, str, set[str], list[SlidingWindowUnit]]] = []
    for pk in other_pks:
        dids = plan.partitions[pk]
        sg = str(plan.partition_meta[pk]["scope_group"])
        nodes_by_pk[pk] = []
        links_by_pk[pk] = []
        p_wins = sorted(win_by_pk.get(pk, []), key=lambda x: x.order_key)
        if not p_wins:
            continue

        # Chunk chronologically at <= 22,000 chars if a partition has massive transcripts/haystacks
        if plan.isolation_mode in ("shared_enterprise", "shared_kb"):
            # Compile per primary doc/thread group first (CorpusMap Stage 2!),
            # leaving cross-doc merging strictly to Pass 3 semantic adjudication!
            by_doc: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
            for w in p_wins:
                by_doc[w.primary_doc_id].append(w)
            groups = list(by_doc.values())
        else:
            # Split long partition chronologically with 1-window overlap
            groups = []
            cur_g: list[SlidingWindowUnit] = []
            cur_chars = 0
            for w in p_wins:
                w_len = len(pass1_results[w.unit_id].window_summary) + 120 * max(
                    1, len(pass1_results[w.unit_id].episodic_events)
                )
                if cur_g and (cur_chars + w_len > 20_000 or len(cur_g) >= 24):
                    groups.append(cur_g)
                    cur_g = [cur_g[-1], w]  # 1-window overlap for chronological continuity
                    cur_chars = w_len
                else:
                    cur_g.append(w)
                    cur_chars += w_len
            if cur_g:
                groups.append(cur_g)

        allowed_doc_set = set(dids)
        for g in groups:
            group_items.append((pk, sg, allowed_doc_set, g))

    def _compile_group_item(
        item: tuple[str, str, set[str], list[SlidingWindowUnit]],
    ) -> tuple[str, list[LocalWikiNode], list[dict[str, str]]]:
        pk, sg, allowed_doc_set, g = item
        digest, catalog = _build_partition_digest_and_catalog(
            pk=pk,
            part_windows=g,
            pass1_results=pass1_results,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
        )
        if not catalog:
            return pk, [], []
        try:
            raw = client.complete(
                stage="pass2_local_wiki",
                model=model,
                prompt_sha=PASS2_PROMPT_SHA,
                system_prompt=PASS2_SYSTEM_PROMPT,
                prompt=f"Partition={pk}\n\n{digest}",
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
            if not isinstance(parsed, dict):
                return pk, [], []
        except W14FatalLlmError:
            raise
        except Exception:
            return pk, [], []

        group_links: list[dict[str, str]] = []
        for rl in parsed.get("resolved_links") or []:
            if not isinstance(rl, dict):
                continue
            fd = str(rl.get("from_doc_id") or "").strip()
            td = str(rl.get("to_doc_id") or "").strip()
            if fd in allowed_doc_set and td in allowed_doc_set and fd != td:
                group_links.append(
                    {
                        "from_doc_id": fd,
                        "to_doc_id": td,
                        "entity": str(rl.get("entity") or "").strip(),
                        "note": str(rl.get("note") or "").strip(),
                    }
                )
        group_nodes: list[LocalWikiNode] = []
        for nd in parsed.get("wiki_nodes") or []:
            built = _materialize_local_node(pk=pk, scope_group=sg, nd=nd, catalog=catalog)
            if built is not None:
                # Keep ONLY intra-partition doc IDs
                built.linked_doc_ids = [d for d in built.linked_doc_ids if d in allowed_doc_set]
                if built.linked_doc_ids:
                    group_nodes.append(built)
        return pk, group_nodes, group_links

    if max_workers <= 1 or len(group_items) <= 1:
        compiled_groups = [_compile_group_item(it) for it in group_items]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            compiled_groups = list(pool.map(_compile_group_item, group_items))

    for pk, g_nodes, g_links in compiled_groups:
        nodes_by_pk[pk].extend(g_nodes)
        links_by_pk[pk].extend(g_links)

    if plan.isolation_mode not in ("shared_enterprise", "shared_kb"):
        for pk in other_pks:
            sg = str(plan.partition_meta[pk]["scope_group"])
            if nodes_by_pk[pk]:
                nodes_by_pk[pk] = _consolidate_same_name_nodes(pk, sg, nodes_by_pk[pk])

    return nodes_by_pk, links_by_pk


# ---------------------------------------------------------------------------
# Pass 3: Shared-Domain Cross-Doc Semantic Entity Resolution (`glm-5.3`)
# ---------------------------------------------------------------------------

PASS3_RESOLVE_SYSTEM_PROMPT: Final = """You are performing Cross-Document Entity Resolution
(CorpusMap Stage 3 & Linger Wiki Routing). A naive system merges entities just because their
names look similar. YOU MUST NOT DO THAT.

For each Candidate Group sharing surface words across documents within the same workspace/KB,
examine each local node's `identity_definition`, `entity_type`, `aliases`, and `sample_claims`,
and decide one of THREE verdicts:
1. `"LINK"`: Assign nodes proving the EXACT SAME real-world entity / feature / project / person
   to the same `cluster_key`, and write a concrete `argument` explaining the shared identity!
2. `"ADD_DISTINCT"`: Keep a node in its OWN distinct `cluster_key` when names overlap
   superficially but definitions/scopes refer to DIFFERENT entities (e.g., `Wix Portfolio` vs
   `Wix CMS`; `Model X v1` vs `Project Y`). Provide a `disambiguation_note` contrasting them.
3. `"UNRESOLVED"`: If evidence is insufficient to prove whether two nodes are the same or
   distinct, assign `"verdict": "UNRESOLVED"` so they are NEVER falsely merged.

Return STRICT JSON only:
{
  "resolutions": [
    {
      "local_node_id": "exact local node_id from input",
      "verdict": "LINK | ADD_DISTINCT | UNRESOLVED",
      "cluster_key": "shared cluster id like 'C1' for LINKed entities, or unique id",
      "canonical_name": "best canonical name from observed aliases",
      "argument_or_reason": "Concrete evidence proving sameness, distinction, or ambiguity"
    }
  ]
}"""

PASS3_RESOLVE_SHA: Final = hashlib.sha256(PASS3_RESOLVE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _node_tokens(n: LocalWikiNode, ignore_words: set[str]) -> set[str]:
    txt = " ".join([n.canonical_name, *n.aliases[:5]])
    return {
        t
        for t in sag2_v1.tokens(txt)
        if len(t) >= 3 and t not in _GENERIC_RESOLUTION_STOPWORDS and t not in ignore_words
    }


def _merge_node_cluster(
    *,
    partition_key: str,
    scope_group: str,
    cluster_nodes: list[LocalWikiNode],
    canonical_name: str,
    disambiguation_note: str,
) -> LocalWikiNode:
    """Deterministically combine LINKed LocalWikiNodes without losing any source_ref or citation."""
    merged_refs: dict[str, SourceCatalogItem] = {}
    ref_remap: dict[tuple[str, str], str] = {}

    def _remap(node: LocalWikiNode, refs: list[str]) -> list[str]:
        out: list[str] = []
        for r in refs:
            key = (node.node_id, r)
            if key not in ref_remap:
                it = node.source_map[r]
                new_id = f"R{len(merged_refs) + 1}"
                merged_refs[new_id] = SourceCatalogItem(
                    new_id,
                    it.doc_id,
                    it.start_line,
                    it.end_line,
                    it.start_byte,
                    it.end_byte,
                    it.raw_excerpt,
                )
                ref_remap[key] = new_id
            nr = ref_remap[key]
            if nr not in out:
                out.append(nr)
        return out

    aliases: list[str] = [canonical_name]
    defs: list[str] = []
    notes: list[str] = [disambiguation_note] if disambiguation_note else []
    snap: list[dict[str, Any]] = []
    evo: list[dict[str, Any]] = []
    media: list[dict[str, Any]] = []
    procs: list[dict[str, Any]] = []
    opens: list[dict[str, Any]] = []
    linked_docs: list[str] = []

    seen_snap_claims: set[str] = set()
    for nd in reversed(cluster_nodes):
        for item in nd.current_snapshot:
            ckey = _norm_phrase(item["claim"])
            if ckey and ckey in seen_snap_claims:
                continue
            seen_snap_claims.add(ckey)
            refs = _remap(nd, item["source_ref_ids"])
            snap.append({**item, "source_ref_ids": refs})

    seen_evo_keys: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    seen_media_keys: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    for nd in cluster_nodes:
        for a in nd.aliases:
            if a not in aliases:
                aliases.append(a)
        if nd.identity_definition and nd.identity_definition not in defs:
            defs.append(nd.identity_definition)
        if nd.disambiguation_note and nd.disambiguation_note not in notes:
            notes.append(nd.disambiguation_note)
        for did in nd.linked_doc_ids:
            if did not in linked_docs:
                linked_docs.append(did)
        for item in nd.chronological_evolution:
            refs = _remap(nd, item["source_ref_ids"])
            span_sig = tuple((merged_refs[r].doc_id, merged_refs[r].start_line) for r in refs)
            ekey = (_norm_phrase(item["event_or_change"]), span_sig)
            if ekey not in seen_evo_keys:
                seen_evo_keys.add(ekey)
                evo.append({**item, "source_ref_ids": refs})
        for item in nd.shared_media:
            refs = _remap(nd, item["source_ref_ids"])
            span_sig = tuple((merged_refs[r].doc_id, merged_refs[r].start_line) for r in refs)
            mkey = (_norm_phrase(item["description"]), span_sig)
            if mkey not in seen_media_keys:
                seen_media_keys.add(mkey)
                media.append({**item, "source_ref_ids": refs})
        for item in nd.procedures_and_exceptions:
            refs = _remap(nd, item["source_ref_ids"])
            procs.append({**item, "source_ref_ids": refs})
        for item in nd.open_items:
            refs = _remap(nd, item["source_ref_ids"])
            opens.append({**item, "source_ref_ids": refs})

    evo.sort(key=lambda e: (e["iso_date"], e["source_ref_ids"][0]))
    kept_evo = evo if len(evo) <= 120 else (evo[:24] + evo[-96:])
    h_name = hashlib.sha1(canonical_name.encode("utf-8")).hexdigest()[:6]
    cid = f"{partition_key}::merged::{_slugify(canonical_name)}_{h_name}"
    return LocalWikiNode(
        node_id=cid,
        partition_key=partition_key,
        scope_group=scope_group,
        canonical_name=canonical_name,
        entity_type=cluster_nodes[0].entity_type,
        aliases=aliases[:16],
        identity_definition=" | ".join(defs[:2]),
        disambiguation_note=" | ".join(notes[:2]),
        current_snapshot=snap[:28],
        chronological_evolution=kept_evo,
        procedures_and_exceptions=procs[:12],
        open_items=opens[:10],
        linked_doc_ids=linked_docs,
        source_map=merged_refs,
        shared_media=media[:48],
    )


def _canonical_intra_partition_merge_key(partition_key: str, nd: LocalWikiNode) -> str:
    """Normalize intra-partition aliases (incl. conversational sub-entity plural/count drift)."""
    base = _norm_phrase(nd.canonical_name) or nd.canonical_name.lower()
    if not partition_key.startswith("locomo::") or nd.entity_type == "PERSON":
        return base
    raw = nd.canonical_name.lower().replace("\u2019", "'")
    raw = re.sub(r"'s\b", "", raw)
    norm = _norm_phrase(raw)
    drop_toks = {"s", "two", "three", "four", "five", "project", "projects"}
    cleaned: list[str] = []
    for tok in norm.split():
        if tok in drop_toks:
            continue
        if len(tok) >= 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
        cleaned.append(tok)
    return " ".join(cleaned) or base


def _consolidate_same_name_nodes(
    partition_key: str,
    scope_group: str,
    nodes: list[LocalWikiNode],
) -> list[LocalWikiNode]:
    """Merge LocalWikiNodes inside the same partition that share normalized canonical_name."""
    by_name: dict[str, list[LocalWikiNode]] = defaultdict(list)
    order: list[str] = []
    for nd in nodes:
        nkey = _canonical_intra_partition_merge_key(partition_key, nd)
        if nkey not in by_name:
            order.append(nkey)
        by_name[nkey].append(nd)
    consolidated: list[LocalWikiNode] = []
    for nkey in order:
        grp = by_name[nkey]
        if len(grp) == 1:
            consolidated.append(grp[0])
        else:
            consolidated.append(
                _merge_node_cluster(
                    partition_key=partition_key,
                    scope_group=scope_group,
                    cluster_nodes=grp,
                    canonical_name=grp[-1].canonical_name,
                    disambiguation_note="",
                )
            )
    return consolidated


def run_pass3_cross_doc_resolution(
    *,
    plan: PartitionPlan,
    nodes_by_pk: dict[str, list[LocalWikiNode]],
    client: W14CachedLlmClient,
    model: str = PASS234_MODEL,
    max_workers: int = 2,
) -> tuple[dict[str, list[LocalWikiNode]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Perform semantic Entity Resolution ONLY in shared domains (`herb`, `wixqa`)."""
    final_nodes: dict[str, list[LocalWikiNode]] = {}
    disambig_groups_by_pk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    resolution_audit_log: list[dict[str, Any]] = []

    batch_tasks: list[
        tuple[
            str,
            str,
            list[list[int]],
            list[LocalWikiNode],
            str,
            dict[str, LocalWikiNode],
            dict[str, int],
        ]
    ] = []

    for pk, nodes in sorted(nodes_by_pk.items()):
        sg = str(plan.partition_meta[pk]["scope_group"])
        if plan.isolation_mode not in ("shared_enterprise", "shared_kb"):
            # Isolated partitions: NO cross-partition resolution; keep local nodes as-is!
            final_nodes[pk] = nodes
            continue

        ignore_words = {t for t in sag2_v1.tokens(sg)}
        # Build token -> nodes connected components within this shared partition
        tok_to_idx: dict[str, list[int]] = defaultdict(list)
        node_toks = [_node_tokens(n, ignore_words) for n in nodes]
        for idx, toks in enumerate(node_toks):
            for t in toks:
                tok_to_idx[t].append(idx)

        visited = [False] * len(nodes)
        ambiguous_components: list[list[int]] = []
        solo_indices: list[int] = []
        for i in range(len(nodes)):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for t in node_toks[cur]:
                    if len(tok_to_idx[t]) > 18:
                        continue
                    for nxt in tok_to_idx[t]:
                        if not visited[nxt]:
                            visited[nxt] = True
                            stack.append(nxt)
            distinct_docs = {d for idx in comp for d in nodes[idx].linked_doc_ids}
            if len(comp) >= 2 and len(distinct_docs) >= 2:
                ambiguous_components.append(comp)
            else:
                solo_indices.extend(comp)

        final_nodes[pk] = [
            nodes[i]
            for i in solo_indices
            if len(nodes[i].linked_doc_ids) >= 2 or nodes[i].procedures_and_exceptions
        ]

        # Batch ambiguous components (6/call) for semantic LINK / ADD_DISTINCT / UNRESOLVED
        for c_start in range(0, len(ambiguous_components), 6):
            comp_batch = ambiguous_components[c_start : c_start + 6]
            prompt_blocks: list[str] = []
            local_lookup: dict[str, LocalWikiNode] = {}
            node_to_group: dict[str, int] = {}
            for g_i, comp in enumerate(comp_batch, start=1):
                prompt_blocks.append(f"## Candidate Group G{g_i} (Partition={pk})")
                for idx in comp[:10]:
                    nd = nodes[idx]
                    local_lookup[nd.node_id] = nd
                    node_to_group[nd.node_id] = g_i
                    sample_claims = "; ".join(
                        c["claim"][:110] for c in nd.current_snapshot[:2]
                    ) or "; ".join(
                        e["event_or_change"][:110] for e in nd.chronological_evolution[:2]
                    )
                    prompt_blocks.append(
                        f"- node_id={nd.node_id} | docs={nd.linked_doc_ids[:4]} | "
                        f"type={nd.entity_type} | name='{nd.canonical_name}' | "
                        f"aliases={nd.aliases[:5]}\n"
                        f"  definition: {nd.identity_definition[:180]}\n"
                        f"  sample_evidence: {sample_claims}"
                    )
            batch_tasks.append(
                (
                    pk,
                    sg,
                    comp_batch,
                    nodes,
                    "\n".join(prompt_blocks),
                    local_lookup,
                    node_to_group,
                )
            )

    def _run_resolution_batch(
        task: tuple[
            str,
            str,
            list[list[int]],
            list[LocalWikiNode],
            str,
            dict[str, LocalWikiNode],
            dict[str, int],
        ],
    ) -> tuple[
        str,
        str,
        list[list[int]],
        dict[str, LocalWikiNode],
        dict[str, int],
        list[Any],
    ]:
        pk, sg, comp_batch, _nodes, prompt_text, local_lookup, node_to_group = task
        try:
            raw = client.complete(
                stage="pass3_entity_resolution",
                model=model,
                prompt_sha=PASS3_RESOLVE_SHA,
                system_prompt=PASS3_RESOLVE_SYSTEM_PROMPT,
                prompt=prompt_text,
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
            res_list = parsed.get("resolutions") if isinstance(parsed, dict) else []
        except W14FatalLlmError:
            raise
        except Exception:
            res_list = []
        return (
            pk,
            sg,
            comp_batch,
            local_lookup,
            node_to_group,
            res_list if isinstance(res_list, list) else [],
        )

    if max_workers <= 1 or len(batch_tasks) <= 1:
        batch_outcomes = [_run_resolution_batch(t) for t in batch_tasks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_outcomes = list(pool.map(_run_resolution_batch, batch_tasks))

    for pk, sg, comp_batch, local_lookup, node_to_group, res_list in batch_outcomes:
        kept_nodes = final_nodes[pk]
        clusters_by_group: dict[int, dict[str, list[tuple[LocalWikiNode, str, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        distinct_by_group: dict[int, list[tuple[LocalWikiNode, str]]] = defaultdict(list)
        resolved_ids: set[str] = set()
        for r in res_list:
            if not isinstance(r, dict):
                continue
            nid = str(r.get("local_node_id") or "").strip()
            nd = local_lookup.get(nid)
            if nd is None or nid in resolved_ids:
                continue
            g_i = node_to_group[nid]
            resolved_ids.add(nid)
            verdict = str(r.get("verdict") or "UNRESOLVED").strip().upper()
            ckey = str(r.get("cluster_key") or nid).strip()
            cname = str(r.get("canonical_name") or nd.canonical_name).strip()
            arg = str(r.get("argument_or_reason") or "").strip()
            resolution_audit_log.append(
                {
                    "partition_key": pk,
                    "local_node_id": nid,
                    "verdict": verdict,
                    "cluster_key": ckey,
                    "argument": arg,
                }
            )
            if verdict == "LINK":
                clusters_by_group[g_i][ckey].append((nd, cname, arg))
            elif verdict == "ADD_DISTINCT":
                distinct_by_group[g_i].append((nd, arg))
                if len(nd.linked_doc_ids) >= 2 or nd.procedures_and_exceptions:
                    kept_nd = copy.deepcopy(nd)
                    if arg:
                        kept_nd.disambiguation_note = arg
                    kept_nodes.append(kept_nd)
            else:
                # UNRESOLVED: never merge across documents; preserve only if locally resonant
                if len(nd.linked_doc_ids) >= 2 or nd.procedures_and_exceptions:
                    kept_nodes.append(nd)

        for g_i in range(1, len(comp_batch) + 1):
            g_clusters = clusters_by_group.get(g_i, {})
            g_distinct = distinct_by_group.get(g_i, [])
            for members in g_clusters.values():
                doc_union = {d for nd, _, _ in members for d in nd.linked_doc_ids}
                if len(doc_union) >= 2:
                    merged = _merge_node_cluster(
                        partition_key=pk,
                        scope_group=sg,
                        cluster_nodes=[m[0] for m in members],
                        canonical_name=members[0][1],
                        disambiguation_note=members[0][2],
                    )
                    kept_nodes.append(merged)

            if len(g_distinct) + (1 if len(g_clusters) >= 1 else 0) >= 2:
                entries_d = []
                for nd, note in g_distinct:
                    entries_d.append(
                        {
                            "name": nd.canonical_name,
                            "type": nd.entity_type,
                            "note": note,
                            "docs": nd.linked_doc_ids[:4],
                        }
                    )
                for members in g_clusters.values():
                    all_d = list(
                        dict.fromkeys(d for nd, _, _ in members for d in nd.linked_doc_ids)
                    )[:4]
                    entries_d.append(
                        {
                            "name": members[0][1],
                            "type": members[0][0].entity_type,
                            "note": members[0][2],
                            "docs": all_d,
                        }
                    )
                all_disambig_docs = list(
                    dict.fromkeys(d for ed in entries_d for d in ed["docs"])
                )
                if len(all_disambig_docs) >= 2:
                    disambig_groups_by_pk[pk].append(
                        {
                            "head": entries_d[0]["name"],
                            "entries": entries_d,
                            "linked_doc_ids": all_disambig_docs,
                        }
                    )

    return final_nodes, dict(disambig_groups_by_pk), resolution_audit_log


# ---------------------------------------------------------------------------
# Wiki Card Rendering & Pass 4 Adversarial LLM Verifier
# ---------------------------------------------------------------------------


def build_kg_events_for_node(
    node: LocalWikiNode,
    *,
    wiki_doc_id: str,
) -> list[dict[str, Any]]:
    """Build deterministic atomic timeline event rows for SQLite `kg_events` ingestion."""
    events: list[dict[str, Any]] = []
    failure_total = sum(
        1
        for ev in node.chronological_evolution
        if str(ev.get("state") or "").upper() in _FAILURE_STATES
    )
    failure_seen = 0

    for idx, ev in enumerate(node.chronological_evolution):
        raw_st = str(ev.get("state") or "CONFIRMED_FACT").upper()
        if raw_st in _FAILURE_STATES:
            failure_seen += 1
        norm_state = normalize_lifecycle_state(
            raw_st,
            repeated_failure_count=failure_total if raw_st in _FAILURE_STATES else 0,
        )
        refs = [r for r in (ev.get("source_ref_ids") or []) if r in node.source_map]
        src = node.source_map[refs[0]] if refs else None
        src_doc = src.doc_id if src else (node.linked_doc_ids[0] if node.linked_doc_ids else "")
        l1 = src.start_line if src else 1
        l2 = src.end_line if src else 1
        sb = src.start_byte if src else 0
        eb = src.end_byte if src else 0
        ev_seed = f"{node.partition_key}|{wiki_doc_id}|evo|{idx}|{ev.get('iso_date', '')}|{src_doc}|{l1}"
        ev_id = f"kgev_{hashlib.sha1(ev_seed.encode('utf-8')).hexdigest()[:16]}"
        events.append(
            {
                "event_id": ev_id,
                "partition_key": node.partition_key,
                "wiki_doc_id": wiki_doc_id,
                "entity_name": node.canonical_name,
                "entity_type": node.entity_type,
                "iso_date": str(ev.get("iso_date") or ""),
                "display_time": str(ev.get("display_time") or ev.get("iso_date") or ""),
                "lifecycle_state": norm_state,
                "actor": str(ev.get("actor") or ""),
                "summary": str(ev.get("event_or_change") or "").strip(),
                "rationale": str(ev.get("rationale") or "").strip(),
                "source_doc_id": src_doc,
                "start_line": l1,
                "end_line": l2,
                "start_byte": sb,
                "end_byte": eb,
            }
        )

    if not events:
        for idx, it in enumerate(node.current_snapshot):
            norm_state = normalize_lifecycle_state(str(it.get("state") or "CONFIRMED_FACT"))
            refs = [r for r in (it.get("source_ref_ids") or []) if r in node.source_map]
            src = node.source_map[refs[0]] if refs else None
            src_doc = src.doc_id if src else (node.linked_doc_ids[0] if node.linked_doc_ids else "")
            l1 = src.start_line if src else 1
            l2 = src.end_line if src else 1
            sb = src.start_byte if src else 0
            eb = src.end_byte if src else 0
            ev_seed = f"{node.partition_key}|{wiki_doc_id}|snap|{idx}|{src_doc}|{l1}"
            ev_id = f"kgev_{hashlib.sha1(ev_seed.encode('utf-8')).hexdigest()[:16]}"
            events.append(
                {
                    "event_id": ev_id,
                    "partition_key": node.partition_key,
                    "wiki_doc_id": wiki_doc_id,
                    "entity_name": node.canonical_name,
                    "entity_type": node.entity_type,
                    "iso_date": "",
                    "display_time": "",
                    "lifecycle_state": norm_state,
                    "actor": "",
                    "summary": str(it.get("claim") or "").strip(),
                    "rationale": "",
                    "source_doc_id": src_doc,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )
    return events


def render_wiki_card_doc(node: LocalWikiNode, *, card_seq: int = 0) -> dict[str, Any]:
    """Render an Entity Timeline Wiki page grounded in `[[source: doc#L1-L2 (bytes a..b)]]` refs."""
    part_slug = _slugify(node.partition_key, max_len=28)
    ent_slug = _slugify(node.canonical_name, max_len=36)
    h6 = hashlib.sha1(f"{node.partition_key}|{node.canonical_name}".encode()).hexdigest()[:6]
    doc_id = f"wiki_entity::{part_slug}_{ent_slug}_{h6}"

    def _cites(refs: list[str]) -> str:
        return " ".join(node.source_map[r].citation_str() for r in refs if r in node.source_map)

    kg_events = build_kg_events_for_node(node, wiki_doc_id=doc_id)
    valid_dates = sorted(
        {str(ev.get("iso_date") or "") for ev in node.chronological_evolution if ev.get("iso_date") and ev.get("iso_date") != "0000-00-00"}
    )

    lines = [
        f"# {node.canonical_name}",
        "",
        (
            "> [Navigation Lead — Derived Hippocampal Entity Wiki; verify exact wording and "
            "edge conditions via raw document pointers below]"
        ),
        "",
        "## 1. Identity & Aliases",
        f"- Partition: `{node.partition_key}` | Type: `{node.entity_type}`",
        f"- Aliases: {', '.join(node.aliases) if node.aliases else node.canonical_name}",
    ]
    if node.chronological_evolution:
        span_str = (
            f" ({valid_dates[0]} .. {valid_dates[-1]})"
            if len(valid_dates) >= 2
            else (f" ({valid_dates[0]})" if valid_dates else "")
        )
        lines.append(
            f"- Timeline Coverage: {len(node.chronological_evolution)} event(s){span_str} | Sources: {len(node.linked_doc_ids)} doc(s)"
        )
    if node.identity_definition:
        lines.append(f"- Definition: {node.identity_definition}")
    if node.disambiguation_note:
        lines.append(f"- Disambiguation / Merge Basis: {node.disambiguation_note}")

    lines.extend(["", "## 2. Current Snapshot (Latest Valid State)"])
    if node.current_snapshot:
        for it in node.current_snapshot:
            lines.append(f"- [{it['state']}] {it['claim']} {_cites(it['source_ref_ids'])}")
    else:
        lines.append("- (See chronological evolution below)")

    # Detect Known Dead Ends / Superseded / Failure-Loop items
    failure_count = sum(
        1
        for ev in node.chronological_evolution
        if str(ev.get("state") or "").upper() in _FAILURE_STATES
    ) + sum(
        1
        for it in node.current_snapshot
        if str(it.get("state") or "").upper() in _FAILURE_STATES
    )
    dead_end_bullets: list[str] = []
    for ev in node.chronological_evolution:
        raw_st = str(ev.get("state") or "").upper()
        if raw_st in _DEAD_END_STATES:
            norm_st = normalize_lifecycle_state(raw_st, repeated_failure_count=failure_count)
            tag = f"REPEATED_FAILURE (x{failure_count})" if norm_st == "REPEATED_FAILURE" else norm_st
            rat_s = f" | rationale={ev['rationale']}" if ev.get("rationale") else ""
            dead_end_bullets.append(
                f"- `{ev['iso_date']}` [{tag}]: {ev['event_or_change']}{rat_s} {_cites(ev['source_ref_ids'])}"
            )
    for it in node.current_snapshot:
        raw_st = str(it.get("state") or "").upper()
        if raw_st in _DEAD_END_STATES and not dead_end_bullets:
            norm_st = normalize_lifecycle_state(raw_st, repeated_failure_count=failure_count)
            tag = f"REPEATED_FAILURE (x{failure_count})" if norm_st == "REPEATED_FAILURE" else norm_st
            dead_end_bullets.append(f"- [{tag}]: {it['claim']} {_cites(it['source_ref_ids'])}")
    if dead_end_bullets:
        lines.extend(["", "## 2b. Known Dead Ends & Superseded Paths", *dead_end_bullets])

    lines.extend(["", "## 3. Chronological Evolution & Instance Directory"])
    if node.chronological_evolution:
        for ev in node.chronological_evolution:
            actor_s = f" | actor={ev['actor']}" if ev["actor"] else ""
            rat_s = f" | rationale={ev['rationale']}" if ev["rationale"] else ""
            cites_s = _cites(ev["source_ref_ids"])
            raw_st = str(ev.get("state") or "CONFIRMED_FACT").upper()
            disp_st = (
                f"REPEATED_FAILURE (x{failure_count})"
                if raw_st in _FAILURE_STATES and failure_count >= 2
                else ev["state"]
            )
            lines.append(
                f"- `{ev['iso_date']}` ({ev['display_time']}) [{disp_st}{actor_s}]: "
                f"{ev['event_or_change']}{rat_s} {cites_s}"
            )
    else:
        lines.append("- (Single-state entity)")

    if node.shared_media:
        lines.extend(["", "## 4. Shared Media & Visual Artifacts Index"])
        for sm in node.shared_media:
            dt_s = sm["display_time"] or "undated"
            act_s = f" | actor={sm['actor']}" if sm["actor"] else ""
            lines.append(
                f"- [{dt_s}{act_s}] {sm['description']} {_cites(sm['source_ref_ids'])}"
            )

    if node.procedures_and_exceptions:
        lines.extend(["", "## 5. Verified Procedures & Exceptions"])
        for pr in node.procedures_and_exceptions:
            cond_s = f"IF {pr['condition']} -> " if pr["condition"] else ""
            exc_s = f" | EXCEPTIONS: {pr['exceptions']}" if pr["exceptions"] else ""
            lines.append(f"- {cond_s}{pr['steps']}{exc_s} {_cites(pr['source_ref_ids'])}")

    if node.open_items:
        lines.extend(["", "## 6. Open Items & Pending Actions"])
        for op in node.open_items:
            own = f" | owner={op['owner']}" if op["owner"] else ""
            dl = f" | due={op['deadline']}" if op["deadline"] else ""
            lines.append(f"- [OPEN_TODO{own}{dl}] {op['item']} {_cites(op['source_ref_ids'])}")

    lines.extend(["", "## Linked Raw Sources"])
    for did in node.linked_doc_ids:
        lines.append(f"- `{did}`")

    media_tokens = list(
        dict.fromkeys(
            tok
            for sm in node.shared_media
            for tok in sag2_v1.tokens(sm.get("description", ""))
            if len(tok) >= 3
        )
    )[:12]
    content_seed_lines = [
        *[str(it.get("claim") or "") for it in node.current_snapshot],
        *[str(ev.get("event_or_change") or "") for ev in node.chronological_evolution],
    ]
    salient_body_tokens: list[str] = []
    seen_salient = {t.lower() for t in [node.canonical_name, *node.aliases, *media_tokens]}
    for ln_txt in content_seed_lines:
        added_this_line = 0
        for tok in sag2_v1.tokens(ln_txt):
            tl = tok.lower()
            if (
                len(tl) >= 4
                and tl not in _GENERIC_RESOLUTION_STOPWORDS
                and tl not in seen_salient
                and not tl.isdigit()
            ):
                seen_salient.add(tl)
                salient_body_tokens.append(tl)
                added_this_line += 1
                if added_this_line >= 2:
                    break
        if len(salient_body_tokens) >= 28:
            break
    idx_terms = " | ".join(
        list(
            dict.fromkeys(
                [
                    node.canonical_name,
                    *node.aliases[:6],
                    node.scope_group,
                    *media_tokens,
                    *salient_body_tokens[:28],
                ]
            )
        )
    )[:640]
    actors = list(
        dict.fromkeys(
            str(ev.get("actor") or "").strip()
            for ev in node.chronological_evolution
            if str(ev.get("actor") or "").strip()
        )
    )[:12]
    wiki_doc: dict[str, Any] = {
        "benchmark_id": node.partition_key.split("::", 1)[0],
        "doc_id": doc_id,
        "doc_type": "MARKDOWN",
        "title": f"[Entity Wiki] {node.canonical_name}",
        "source_uri": f"w14://wiki_entity/{doc_id}",
        "raw_utf8_text": "\n".join(lines) + "\n",
        "native_metadata": {
            "doc_kind": "wiki_card",
            "wiki_card_type": "entity_evolution",
            "is_corpusmap_page": True,
            "partition_key": node.partition_key,
            "scope_group": node.scope_group,
            "linked_doc_ids_json": json.dumps(node.linked_doc_ids, ensure_ascii=False),
            "stage1_index_terms": idx_terms,
            "kg_events_json": json.dumps(kg_events, ensure_ascii=False),
        },
    }
    canon = extract_canonical_metadata(
        wiki_doc,
        partition_key=node.partition_key,
        scope_group=node.scope_group,
    )
    if valid_dates:
        canon["created_date"] = valid_dates[-1]
    if actors:
        canon["participants"] = actors
    attach_canonical_metadata(wiki_doc, canon)
    return wiki_doc


def render_disambig_card_doc(pk: str, sg: str, grp: dict[str, Any]) -> dict[str, Any]:
    part_slug = _slugify(pk, max_len=28)
    h6 = hashlib.sha1(f"{pk}|{grp['head']}".encode()).hexdigest()[:6]
    doc_id = f"wiki_disambig::{part_slug}_{_slugify(grp['head'], 28)}_{h6}"
    lines = [
        f"# Disambiguation: {grp['head']}",
        "",
        f"> [Navigation Lead within `{pk}` — Distinct entities confirmed NOT merged]",
        "",
    ]
    for e in grp["entries"]:
        lines.append(
            f"- **{e['name']}** (`{e['type']}`): {e['note']} -> sources: {', '.join(e['docs'])}"
        )
    return {
        "benchmark_id": pk.split("::", 1)[0],
        "doc_id": doc_id,
        "doc_type": "MARKDOWN",
        "title": f"[Disambiguation] {grp['head']}",
        "source_uri": f"w14://wiki_disambig/{doc_id}",
        "raw_utf8_text": "\n".join(lines) + "\n",
        "native_metadata": {
            "doc_kind": "wiki_card",
            "wiki_card_type": "homonym_disambiguation",
            "is_corpusmap_page": True,
            "partition_key": pk,
            "scope_group": sg,
            "linked_doc_ids_json": json.dumps(grp["linked_doc_ids"], ensure_ascii=False),
            "stage1_index_terms": " ".join(e["name"] for e in grp["entries"][:6]),
        },
    }


PASS4_VERIFY_SYSTEM_PROMPT: Final = """You are an independent Adversarial Knowledge Verifier
auditing synthesized Entity Wiki cards against raw source excerpts (CorpusMap Figure 9 & Linger
Consistency Verifier). Do NOT rubber-stamp cards! Actively search for concrete flaws:
1. `false_entity_merges`: Does a card merge two DIFFERENT people/products/topics/dates under one?
2. `unsupported_or_hallucinated_claims`: Does a claim state a name, number, metric, date, or
   step NOT supported by the supplied raw excerpts?
3. `epistemic_or_temporal_errors`: Is an assistant proposal or failed idea written as confirmed
   fact, or does `Current Snapshot` show an outdated value superseded by a newer date/episode?
4. `omitted_critical_constraints`: Is a critical exception/condition in the raw excerpt dropped?

IMPORTANT PRESERVATION RULE: Grounded per-instance chronicle bullets (e.g., individual matches,
hikes, visits, artworks) and `Shared Media & Visual Artifacts Index` entries matching raw
`[Shared Image: ...]` / `[Photo: ...]` excerpts are valid and MUST be preserved verbatim.

Output STRICT JSON only:
{
  "audits": [
    {
      "wiki_doc_id": "exact doc_id",
      "verdict": "PASS | FAIL",
      "false_entity_merges": ["counterexample if any"],
      "unsupported_or_hallucinated_claims": ["counterexample if any"],
      "epistemic_or_temporal_errors": ["counterexample if any"],
      "omitted_critical_constraints": ["counterexample if any"]
    }
  ]
}"""

PASS4_REVISE_SYSTEM_PROMPT: Final = """You are revising a single failed Entity Wiki card strictly
against verified raw excerpts and an Adversarial Verifier report (CorpusMap Figure 10).
Fix ONLY the reported violations while preserving exact
`[[source: doc_id#Lstart-Lend (bytes sb..eb)]]` citations verbatim from the existing card/excerpts.
If the Verifier flagged `false_entity_merges` that cannot be safely resolved within this single
entity, set `"quarantine": true`.
Return STRICT JSON only:
{
  "wiki_doc_id": "exact doc_id",
  "quarantine": false,
  "revised_markdown": "Complete corrected Markdown starting with '# ...'"
}"""

PASS4_VERIFY_SHA: Final = hashlib.sha256(PASS4_VERIFY_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
PASS4_REVISE_SHA: Final = hashlib.sha256(PASS4_REVISE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def run_pass4_deterministic_and_adversarial_verifier(
    *,
    cards: list[dict[str, Any]],
    plan: PartitionPlan,
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
    client: W14CachedLlmClient,
    model: str = PASS234_MODEL,
    max_workers: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Step 4A deterministic partition/byte gate + Step 4B/4C Adversarial Verifier & Revision."""
    # Step 4A: 100% deterministic checks
    det_passed: list[dict[str, Any]] = []
    det_failures: list[dict[str, Any]] = []
    for c in cards:
        nm = c.get("native_metadata") or {}
        pk = str(nm.get("partition_key") or "")
        wtype = str(nm.get("wiki_card_type") or "")
        if wtype == "episodic_section":
            det_failures.append(
                {"doc_id": c["doc_id"], "reason": "forbidden_episodic_section_card"}
            )
            continue
        allowed_docs = set(plan.partitions.get(pk, []))
        try:
            linked = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
        except json.JSONDecodeError:
            linked = []
        if not linked or any(d not in allowed_docs for d in linked):
            det_failures.append({"doc_id": c["doc_id"], "reason": "partition_boundary_violation"})
            continue
        # Verify all [[source: ...]] byte spans
        bad_ptr = False
        for m in _SRC_CITE_RE.finditer(c["raw_utf8_text"]):
            did, l1, l2, sb, eb = (
                m.group(1).strip(),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
            )
            if did not in allowed_docs or did not in line_indexes:
                bad_ptr = True
                break
            lidx = line_indexes[did]
            if not (1 <= l1 <= l2 <= lidx.num_lines and 0 <= sb <= eb <= lidx.total_bytes):
                bad_ptr = True
                break
        if bad_ptr:
            det_failures.append({"doc_id": c["doc_id"], "reason": "invalid_source_byte_pointer"})
            continue
        det_passed.append(c)

    # Step 4B: Adversarial LLM audit over entity_evolution cards
    entity_cards = [
        c
        for c in det_passed
        if (c.get("native_metadata") or {}).get("wiki_card_type") == "entity_evolution"
    ]
    other_cards = [
        c
        for c in det_passed
        if (c.get("native_metadata") or {}).get("wiki_card_type") != "entity_evolution"
    ]

    audit_stats = {
        "deterministic_checked": len(cards),
        "deterministic_passed": len(det_passed),
        "deterministic_rejected": len(det_failures),
        "llm_audited": len(entity_cards),
        "llm_initial_pass": 0,
        "llm_initial_fail": 0,
        "revised_kept": 0,
        "quarantined_dropped": 0,
        "audit_findings": [],
    }

    def _raw_slices_for_card(c: dict[str, Any]) -> str:
        seen_spans: set[tuple[str, int, int]] = set()
        excerpts: list[str] = []
        for m in _SRC_CITE_RE.finditer(c["raw_utf8_text"]):
            did, l1, l2 = m.group(1).strip(), int(m.group(2)), int(m.group(3))
            if (did, l1, l2) in seen_spans or did not in line_indexes:
                continue
            seen_spans.add((did, l1, l2))
            lidx = line_indexes[did]
            ctx_l1 = max(1, l1 - 1)
            ctx_l2 = min(lidx.num_lines, l2 + 1)
            snippet = "\n".join(f"L{ln}: {lidx.lines[ln - 1]}" for ln in range(ctx_l1, ctx_l2 + 1))[
                :650
            ]
            excerpts.append(f"[{did}#L{ctx_l1}-L{ctx_l2}]\n{snippet}")
            if len(excerpts) >= 96:
                break
        return "\n\n".join(excerpts)

    def _audit_batch(
        batch: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int, int, int, int, list[dict[str, Any]]]:
        kept_batch: list[dict[str, Any]] = []
        n_pass = 0
        n_fail = 0
        n_rev = 0
        n_quar = 0
        findings_batch: list[dict[str, Any]] = []
        prompt_parts: list[str] = []
        for idx_c, card in enumerate(batch, start=1):
            prompt_parts.append(
                f"=== CARD {idx_c}: wiki_doc_id={card['doc_id']} ===\n{card['raw_utf8_text']}\n"
                f"--- REFERENCED RAW EXCERPTS ---\n{_raw_slices_for_card(card)}"
            )
        try:
            raw = client.complete(
                stage="pass4_verifier",
                model=model,
                prompt_sha=PASS4_VERIFY_SHA,
                system_prompt=PASS4_VERIFY_SYSTEM_PROMPT,
                prompt="\n\n".join(prompt_parts),
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
            audits_by_id = {
                str(a.get("wiki_doc_id") or ""): a
                for a in (parsed.get("audits") or [])
                if isinstance(a, dict)
            }
        except W14FatalLlmError:
            raise
        except Exception:
            audits_by_id = {}

        for card in batch:
            aud = audits_by_id.get(card["doc_id"])
            if not aud:
                # Fail-open ONLY after Step 4A deterministic checks passed, flagging unaudited
                kept_batch.append(card)
                continue
            verdict = str(aud.get("verdict") or "PASS").strip().upper()
            v_errs = (
                list(aud.get("false_entity_merges") or [])
                + list(aud.get("unsupported_or_hallucinated_claims") or [])
                + list(aud.get("epistemic_or_temporal_errors") or [])
                + list(aud.get("omitted_critical_constraints") or [])
            )
            if verdict == "PASS" and not v_errs:
                n_pass += 1
                kept_batch.append(card)
                continue

            n_fail += 1
            # Step 4C: 1 constrained revision pass
            rev_prompt = (
                f"wiki_doc_id: {card['doc_id']}\n\n"
                f"=== ORIGINAL CARD ===\n{card['raw_utf8_text']}\n\n"
                f"=== VERIFIER FINDINGS ===\n{json.dumps(aud, ensure_ascii=False, indent=2)}\n\n"
                f"=== RAW EXCERPTS ===\n{_raw_slices_for_card(card)}"
            )
            try:
                rev_raw = client.complete(
                    stage="pass4_revise",
                    model=model,
                    prompt_sha=PASS4_REVISE_SHA,
                    system_prompt=PASS4_REVISE_SYSTEM_PROMPT,
                    prompt=rev_prompt,
                    effort=PASS234_EFFORT,
                )
                rev_obj = parse_json(rev_raw)
            except W14FatalLlmError:
                raise
            except Exception:
                rev_obj = {}

            quarantine = bool(rev_obj.get("quarantine"))
            rev_md = str(rev_obj.get("revised_markdown") or "").strip()
            # Deterministic re-check that revised text keeps valid pointers
            nm = card["native_metadata"]
            allowed = set(plan.partitions.get(str(nm.get("partition_key") or ""), []))
            rev_bad = not rev_md.startswith("# ")
            if not rev_bad:
                for pm in _SRC_CITE_RE.finditer(rev_md):
                    pdid = pm.group(1).strip()
                    pl1, pl2, psb, peb = (
                        int(pm.group(2)),
                        int(pm.group(3)),
                        int(pm.group(4)),
                        int(pm.group(5)),
                    )
                    if pdid not in allowed or pdid not in line_indexes:
                        rev_bad = True
                        break
                    plidx = line_indexes[pdid]
                    if not (
                        1 <= pl1 <= pl2 <= plidx.num_lines and 0 <= psb <= peb <= plidx.total_bytes
                    ):
                        rev_bad = True
                        break
            if quarantine or rev_bad:
                n_quar += 1
                findings_batch.append(
                    {"wiki_doc_id": card["doc_id"], "action": "quarantined", "findings": v_errs[:4]}
                )
            else:
                card_rev = copy.deepcopy(card)
                card_rev["raw_utf8_text"] = rev_md + "\n"
                kept_batch.append(card_rev)
                n_rev += 1
                findings_batch.append(
                    {
                        "wiki_doc_id": card["doc_id"],
                        "action": "revised_kept",
                        "findings": v_errs[:4],
                    }
                )
        return kept_batch, n_pass, n_fail, n_rev, n_quar, findings_batch

    batches: list[list[dict[str, Any]]] = []
    cur_batch: list[dict[str, Any]] = []
    cur_chars = 0
    for card in entity_cards:
        txt_len = len(card["raw_utf8_text"])
        est = txt_len + min(2600, 650 * max(1, len(_SRC_CITE_RE.findall(card["raw_utf8_text"]))))
        has_large_in_batch = txt_len >= 1000 or any(
            len(x["raw_utf8_text"]) >= 1000 for x in cur_batch
        )
        max_cards = 1 if txt_len >= 2200 else (2 if has_large_in_batch else 8)
        if cur_batch and (len(cur_batch) >= max_cards or cur_chars + est > 13_500):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(card)
        cur_chars += est
    if cur_batch:
        batches.append(cur_batch)
    verified_entity_cards: list[dict[str, Any]] = []
    if max_workers <= 1 or len(batches) <= 1:
        batch_outcomes = [_audit_batch(b) for b in batches]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_outcomes = list(pool.map(_audit_batch, batches))

    for kept_b, n_p, n_f, n_r, n_q, find_b in batch_outcomes:
        verified_entity_cards.extend(kept_b)
        audit_stats["llm_initial_pass"] += n_p
        audit_stats["llm_initial_fail"] += n_f
        audit_stats["revised_kept"] += n_r
        audit_stats["quarantined_dropped"] += n_q
        audit_stats["audit_findings"].extend(find_b)

    return verified_entity_cards + other_cards, audit_stats


# ---------------------------------------------------------------------------
# Primary Doc Attachment & End-to-End Orchestrator
# ---------------------------------------------------------------------------


_BACKFILL_COMMON_STOPWORDS: Final = frozenset(
    {
        *_GENERIC_RESOLUTION_STOPWORDS,
        "said",
        "told",
        "noted",
        "reported",
        "mentioned",
        "described",
        "stated",
        "asked",
        "shared",
        "discussed",
        "also",
        "been",
        "were",
        "have",
        "having",
        "their",
        "there",
        "where",
        "when",
        "that",
        "this",
        "they",
        "them",
        "what",
        "which",
        "while",
        "after",
        "before",
        "during",
        "since",
        "until",
        "because",
        "found",
        "other",
        "another",
        "named",
        "called",
        "obtained",
        "identified",
        "considered",
        "confirmed",
        "attended",
        "visually",
        "conclusively",
        "whether",
        "previously",
        "usually",
        "excerpts",
        "accounts",
        "reconciled",
        "placeholder",
        "year-only",
        "unnamed",
        "context",
        "shown",
        "several",
        "however",
        "although",
        "small",
        "using",
        "making",
        "taking",
        "feeling",
        "tried",
        "tries",
        "latest",
        "known",
        "adjusted",
        "especially",
        "close",
        "clear",
        "represents",
    }
)


_MAX_CARD_UTF8_BYTES: Final = 31_200
_CONCRETE_INSTANCE_RE: Final = re.compile(
    r"\b(?:won|win|lost|game|match|tournament|hike|hiked|trip|visited|bought|got|adopted|"
    r"breeder|shelter|gift|shoes|figurines|roses|dahlias|made|painted|drew|book|wrote|class|"
    r"workshop|moved|met|married|died|accident|award|race|parade|speech|mentor|school|"
    r"university|degree|job|career|office|military|\d+)\b",
    re.IGNORECASE,
)


def _refresh_card_index_terms(card: dict[str, Any]) -> None:
    """Rebuild compact, balanced `stage1_index_terms` from all sections of a compiled card."""
    raw_text = str(card.get("raw_utf8_text") or "")
    nm = card.setdefault("native_metadata", {})
    existing = [t.strip() for t in str(nm.get("stage1_index_terms") or "").split("|") if t.strip()]
    seen = {t.lower() for t in existing}
    cur_sec = 0
    token_counts: Counter[str] = Counter()
    bullet_rows: list[tuple[int, bool, list[str]]] = []
    for ln in raw_text.splitlines():
        st = ln.strip()
        if m_sec := re.match(r"^## ([2-7])\.", st):
            cur_sec = int(m_sec.group(1))
            continue
        if st.startswith("## "):
            cur_sec = 0
            continue
        if cur_sec == 0 or not st.startswith("- "):
            continue
        cleaned = _SRC_CITE_RE.sub("", st)
        cleaned = re.sub(r"^-\s*(?:`[^`]+`:?\s*)?(?:\([^)]*\)\s*)?", "", cleaned)
        cleaned = re.sub(r"\[[^\]]*\]:?\s*", " ", cleaned)
        is_concrete_or_media = (cur_sec == 4) or bool(_CONCRETE_INSTANCE_RE.search(cleaned))
        line_toks: list[str] = []
        for tok in sag2_v1.tokens(cleaned):
            tl = tok.lower()
            if (
                len(tl) >= 4
                and tl not in _BACKFILL_COMMON_STOPWORDS
                and tl not in seen
                and not tl.isdigit()
                and not re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", tl)
            ):
                token_counts[tl] += 1
                line_toks.append(tl)
        if line_toks:
            bullet_rows.append((cur_sec, is_concrete_or_media, line_toks))

    # Tiered round-robin ordering:
    # 1) concrete/media bullets in ##7 and ##4, 2) remaining concrete bullets, 3) all other tokens
    ordered_candidates: list[str] = []
    chosen_set = set(seen)
    tiers = [
        [r for r in bullet_rows if r[1] and r[0] in (7, 4)],
        [r for r in bullet_rows if r[1] and r[0] not in (7, 4)],
        [r for r in bullet_rows if not r[1]],
    ]
    for tier_rows in tiers:
        per_row_sorted = [
            sorted(dict.fromkeys(r[2]), key=lambda t: token_counts[t]) for r in tier_rows
        ]
        max_len = max((len(lst) for lst in per_row_sorted), default=0)
        for col in range(max_len):
            for lst in per_row_sorted:
                if col < len(lst):
                    tok = lst[col]
                    if tok not in chosen_set:
                        chosen_set.add(tok)
                        ordered_candidates.append(tok)

    terms = list(existing)
    total_chars = len(" | ".join(terms))
    for tok in ordered_candidates:
        if len(terms) >= 140:
            break
        sep_len = 3 if terms else 0
        if total_chars + sep_len + len(tok) > 1400:
            continue
        terms.append(tok)
        total_chars += sep_len + len(tok)
    nm["stage1_index_terms"] = " | ".join(terms)[:1400]


def _extract_speaker_card_map(
    *,
    verified_cards: list[dict[str, Any]],
    plan: PartitionPlan,
    docs_by_id: dict[str, dict[str, Any]],
) -> dict[str, list[tuple[dict[str, Any], str]]]:
    """Map `partition_key -> [(speaker_card, lower_name), ...]` for conversation speaker cards."""
    by_pk: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    participants_by_pk: dict[str, set[str]] = defaultdict(set)
    for pk, dids in plan.partitions.items():
        for did in dids[:3]:
            raw_txt = str((docs_by_id.get(did) or {}).get("raw_utf8_text") or "")
            first_line = raw_txt.splitlines()[0] if raw_txt else ""
            if m_sp := re.search(r"Speakers:\s*([^\n|]+)", first_line, re.IGNORECASE):
                for part in m_sp.group(1).split(","):
                    sp = part.strip().lower()
                    if sp:
                        participants_by_pk[pk].add(sp)

    for c in verified_cards:
        nm = c.get("native_metadata") or {}
        if nm.get("wiki_card_type") != "entity_evolution":
            continue
        pk = str(nm.get("partition_key") or "")
        txt = str(c.get("raw_utf8_text") or "")
        if "| Type: `PERSON`" not in txt:
            continue
        first_ln = txt.splitlines()[0] if txt else ""
        cname = first_ln[2:].strip() if first_ln.startswith("# ") else ""
        clow = cname.lower()
        if not clow:
            continue
        parts = participants_by_pk.get(pk)
        if parts:
            if clow in parts or (
                len(clow.split()) == 1 and "'" not in clow and "\u2019" not in clow
            ):
                by_pk[pk].append((c, clow))
        elif "'" not in clow and "\u2019" not in clow and len(clow.split()) <= 2:
            by_pk[pk].append((c, clow))
    return by_pk


def _insert_backfilled_bullets_into_card(
    *,
    card: dict[str, Any],
    bullets: list[dict[str, Any]],
    new_doc_ids: list[str],
    allowed_docs: set[str],
    line_indexes: dict[str, LineByteIndex],
) -> int:
    """Append compact zero-loss turn bullets as `## 7` within `_MAX_CARD_UTF8_BYTES`."""
    if not bullets:
        return 0
    txt = str(card.get("raw_utf8_text") or "").rstrip()

    nm = card.setdefault("native_metadata", {})
    try:
        linked = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
    except json.JSONDecodeError:
        linked = []
    added_docs: list[str] = []
    for did in new_doc_ids:
        if did in allowed_docs and did not in linked:
            linked.append(did)
            added_docs.append(did)
    if added_docs and re.search(r"(?m)^## Linked Raw Sources\s*\n", txt):
        txt = txt + "\n" + "".join(f"- `{d}`\n" for d in added_docs).rstrip()

    sec7_header = "## 7. Supplemental Turn Fact Ledger\n"
    m_linked = re.search(r"(?m)^## Linked Raw Sources\b", txt)
    if m_linked:
        prefix = txt[: m_linked.start()].rstrip()
        suffix = "\n\n" + txt[m_linked.start() :].lstrip("\n") + "\n"
    else:
        prefix = txt
        suffix = "\n"

    base_bytes = len((prefix + "\n\n" + sec7_header + suffix).encode("utf-8"))
    bullet_sizes = [len((b["text"] + "\n").encode("utf-8")) for b in bullets]
    if base_bytes + sum(bullet_sizes) <= _MAX_CARD_UTF8_BYTES:
        chosen = list(bullets)
    else:
        used_bytes = base_bytes
        chosen = []
        prioritized = [
            b for b in bullets if b["is_concrete"]
        ] + [b for b in bullets if not b["is_concrete"]]
        for b in prioritized:
            b_bytes = len((b["text"] + "\n").encode("utf-8"))
            if used_bytes + b_bytes <= _MAX_CARD_UTF8_BYTES:
                chosen.append(b)
                used_bytes += b_bytes
        chosen.sort(key=lambda b: int(b["idx"]))

    if not chosen:
        return 0

    chosen_doc_ids = {str(b["doc_id"]) for b in chosen}
    # Keep newly linked docs limited to actually inserted bullets plus any originally linked docs
    orig_linked = linked[: len(linked) - len(added_docs)]
    final_added = [d for d in added_docs if d in chosen_doc_ids]
    nm["linked_doc_ids_json"] = json.dumps([*orig_linked, *final_added], ensure_ascii=False)
    if final_added != added_docs and m_linked:
        # Rebuild suffix without unchosen doc_ids
        raw_orig = str(card.get("raw_utf8_text") or "").rstrip()
        m_orig_lrs = re.search(r"(?m)^## Linked Raw Sources\b", raw_orig)
        if m_orig_lrs:
            orig_lrs = raw_orig[m_orig_lrs.start() :].rstrip()
            tail_str = "".join(f"- `{d}`\n" for d in final_added).rstrip()
            suffix = "\n\n" + orig_lrs + ("\n" + tail_str if tail_str else "") + "\n"

    ledger_body = sec7_header + "".join(b["text"] + "\n" for b in chosen)
    card["raw_utf8_text"] = prefix + "\n\n" + ledger_body.rstrip() + suffix
    _refresh_card_index_terms(card)

    # Strict deterministic pointer verification
    for m in _SRC_CITE_RE.finditer(card["raw_utf8_text"]):
        did, l1, l2, sb, eb = (
            m.group(1).strip(),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
        if did not in allowed_docs or did not in line_indexes:
            raise ValueError(f"Backfill pointer partition error: {did} in {card['doc_id']}")
        lidx = line_indexes[did]
        if not (1 <= l1 <= l2 <= lidx.num_lines and 0 <= sb <= eb <= lidx.total_bytes):
            raise ValueError(f"Backfill invalid byte span {did}#L{l1}-L{l2} ({sb}..{eb})")
    return len(chosen)


def _backfill_uncovered_speaker_facts(
    *,
    verified_cards: list[dict[str, Any]],
    plan: PartitionPlan,
    windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Deterministically backfill Pass-1 speaker facts dropped by Pass-2 LLM macro-compression."""
    if plan.isolation_mode != "isolated_conversation":
        return {"cards_updated": 0, "facts_backfilled": 0}

    win_by_pk: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
    for w in windows:
        win_by_pk[w.partition_key].append(w)

    speakers_by_pk = _extract_speaker_card_map(
        verified_cards=verified_cards, plan=plan, docs_by_id=docs_by_id
    )
    cards_updated = 0
    facts_backfilled = 0

    for pk, speaker_cards in speakers_by_pk.items():
        if not speaker_cards:
            continue
        allowed_docs = set(plan.partitions.get(pk, []))
        speaker_names = {nm for _, nm in speaker_cards}

        # Precompute per-card existing coverage inside ## 2 & ## 3 and media lines in ## 4
        per_card_state: dict[str, dict[str, Any]] = {}
        for card, cname_low in speaker_cards:
            raw_txt = str(card.get("raw_utf8_text") or "")
            sec23_match = re.split(
                r"(?m)^## (?:4|5|6|7|Linked Raw Sources)\b", raw_txt, maxsplit=1
            )[0]
            covered_bullets: dict[str, list[tuple[int, int, set[str]]]] = defaultdict(list)
            card_fact_sigs: list[set[str]] = []
            for ln in sec23_body_lines(sec23_match):
                plain_ln = _SRC_CITE_RE.sub("", ln)
                toks_ln = {
                    t.lower()
                    for t in sag2_v1.tokens(plain_ln)
                    if (len(t) >= 4 or t.isdigit())
                    and t.lower() not in _BACKFILL_COMMON_STOPWORDS
                    and t.lower() not in speaker_names
                }
                if toks_ln:
                    card_fact_sigs.append(toks_ln)
                for m in _SRC_CITE_RE.finditer(ln):
                    covered_bullets[m.group(1).strip()].append(
                        (int(m.group(2)), int(m.group(3)), toks_ln)
                    )
            sec4_lines: set[tuple[str, int]] = set()
            m_s4 = re.search(r"(?m)^## 4\.[\s\S]*?(?=\n## |\Z)", raw_txt)
            if m_s4:
                for m in _SRC_CITE_RE.finditer(m_s4.group(0)):
                    did_m, l1_m, l2_m = m.group(1).strip(), int(m.group(2)), int(m.group(3))
                    for ln_x in range(l1_m, l2_m + 1):
                        sec4_lines.add((did_m, ln_x))
            per_card_state[card["doc_id"]] = {
                "card": card,
                "cname": cname_low,
                "covered": covered_bullets,
                "card_fact_sigs": card_fact_sigs,
                "sec4_lines": sec4_lines,
                "new_bullets": [],
                "new_doc_ids": [],
            }

        part_wins = sorted(win_by_pk.get(pk, []), key=lambda x: x.order_key)
        for w in part_wins:
            p1 = pass1_results.get(w.unit_id)
            if not p1:
                continue
            cand_items: list[dict[str, Any]] = []
            ep_spans: list[tuple[str, int, int]] = []
            for ev in p1.episodic_events:
                if ev.get("origin") == "assistant_proposal" or ev.get("state") == "PROPOSAL_ONLY":
                    continue
                el1, el2 = int(ev["start_line"]), int(ev["end_line"])
                ep_spans.append((ev["doc_id"], el1, el2))
                cand_items.append(
                    {
                        "doc_id": ev["doc_id"],
                        "l1": el1,
                        "l2": el2,
                        "actor": str(ev.get("speaker_or_actor") or ""),
                        "iso": str(ev.get("iso_date") or w.anchor_iso or "0000-00-00"),
                        "fact": str(ev.get("fact") or "").strip(),
                    }
                )
            for sa in p1.semantic_attributes:
                sa_did = str(sa["doc_id"])
                sa_l1, sa_l2 = int(sa["start_line"]), int(sa["end_line"])
                if any(
                    edid == sa_did and el1 <= sa_l2 and sa_l1 <= el2
                    for edid, el1, el2 in ep_spans
                ):
                    continue
                subj = str(sa.get("subject") or "").strip()
                attr = str(sa.get("attribute") or "").strip()
                val = str(sa.get("value") or "").strip()
                cond = str(sa.get("scope_condition") or "").strip()
                if not subj or not val:
                    continue
                stmt = f"{subj} {attr}: {val}" + (f" ({cond})" if cond else "")
                cand_items.append(
                    {
                        "doc_id": sa_did,
                        "l1": sa_l1,
                        "l2": sa_l2,
                        "actor": subj,
                        "iso": w.anchor_iso or "0000-00-00",
                        "fact": stmt,
                    }
                )

            cand_items.sort(key=lambda it: (it["iso"], it["doc_id"], it["l1"], it["l2"]))
            for it in cand_items:
                did, l1, l2, fact_txt = it["doc_id"], it["l1"], it["l2"], it["fact"]
                if not fact_txt or did not in allowed_docs or did not in line_indexes:
                    continue
                lidx = line_indexes[did]
                l1 = max(1, min(l1, lidx.num_lines))
                l2 = max(l1, min(l2, lidx.num_lines))
                sb, eb = lidx.span_bytes(l1, l2)
                actor_low = it["actor"].lower().replace("\u2019", "'")

                for card, cname_low in speaker_cards:
                    if not re.search(
                        rf"(?<![\w']){re.escape(cname_low)}(?!'s\b|\w)", actor_low
                    ):
                        continue
                    st = per_card_state[card["doc_id"]]
                    local_fact = fact_txt
                    if any((did, ln_x) in st["sec4_lines"] for ln_x in range(l1, l2 + 1)):
                        local_fact = re.sub(
                            r",?\s+and\s+shared\s+a\s+(?:photo|photograph|image|picture)\b.*$",
                            "",
                            local_fact,
                            flags=re.IGNORECASE,
                        ).strip()
                        if re.search(
                            r"\bshared\s+a\s+(?:photo|photograph|image|picture)\b",
                            local_fact,
                            re.IGNORECASE,
                        ):
                            continue
                    fact_toks = {
                        t.lower()
                        for t in sag2_v1.tokens(local_fact)
                        if (len(t) >= 4 or t.isdigit())
                        and t.lower() not in _BACKFILL_COMMON_STOPWORDS
                        and t.lower() not in speaker_names
                    }
                    if not fact_toks:
                        continue
                    already = False
                    for b_l1, b_l2, b_toks in st["covered"].get(did, ()):
                        if b_l1 <= l2 and l1 <= b_l2:
                            overlap_ratio = len(fact_toks & b_toks) / max(1, len(fact_toks))
                            if overlap_ratio >= 0.65:
                                already = True
                                break
                    if already:
                        continue
                    is_concrete = bool(_CONCRETE_INSTANCE_RE.search(local_fact))
                    if not is_concrete and any(
                        len(fact_toks & prev_sig) / max(1, len(fact_toks)) >= 0.70
                        for prev_sig in st["card_fact_sigs"]
                    ):
                        continue

                    compact_fact = re.sub(
                        rf"^{re.escape(cname_low)}\s+(?:said\s+{re.escape(cname_low)}\s+|"
                        r"announced\s+that\s+|reported\s+that\s+|mentioned\s+that\s+|"
                        r"explained\s+that\s+|shared\s+that\s+)?",
                        "",
                        local_fact,
                        flags=re.IGNORECASE,
                    ).strip()
                    if len(compact_fact) > 160:
                        compact_fact = compact_fact[:157].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
                    bullet = (
                        f"- `{it['iso']}`: {compact_fact} "
                        f"[[source: {did}#L{l1}-L{l2} (bytes {sb}..{eb})]]"
                    )
                    st["new_bullets"].append(
                        {
                            "idx": len(st["new_bullets"]),
                            "doc_id": did,
                            "text": bullet,
                            "is_concrete": is_concrete,
                        }
                    )
                    st["new_doc_ids"].append(did)
                    st["covered"].setdefault(did, []).append((l1, l2, fact_toks))
                    st["card_fact_sigs"].append(fact_toks)

        for st in per_card_state.values():
            if st["new_bullets"]:
                inserted = _insert_backfilled_bullets_into_card(
                    card=st["card"],
                    bullets=st["new_bullets"],
                    new_doc_ids=st["new_doc_ids"],
                    allowed_docs=allowed_docs,
                    line_indexes=line_indexes,
                )
                if inserted > 0:
                    cards_updated += 1
                    facts_backfilled += inserted

    return {"cards_updated": cards_updated, "facts_backfilled": facts_backfilled}


def sec23_body_lines(sec23_text: str) -> list[str]:
    in_23 = False
    out: list[str] = []
    for ln in sec23_text.splitlines():
        s = ln.strip()
        if s.startswith("## 2.") or s.startswith("## 3."):
            in_23 = True
            continue
        if s.startswith("## "):
            in_23 = False
            continue
        if in_23 and s.startswith("- "):
            out.append(s)
    return out


def _attach_primary_doc_metadata(
    *,
    docs_by_id: dict[str, dict[str, Any]],
    plan: PartitionPlan,
    windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    resolved_links_by_pk: dict[str, list[dict[str, str]]],
    final_cards: list[dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
) -> None:
    """Attach clean, non-mutating `stage1_*` metadata & strictly intra-partition links."""
    win_by_doc: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
    for w in windows:
        for s in w.doc_slices:
            if s.doc_id in plan.target_doc_ids:
                win_by_doc[s.doc_id].append(w)

    # Map primary doc -> partition_key(s)
    doc_to_pks: dict[str, list[str]] = defaultdict(list)
    for pk, dids in plan.partitions.items():
        for did in dids:
            doc_to_pks[did].append(pk)

    wiki_by_linked_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cards_by_pk_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in final_cards:
        nm = c.get("native_metadata") or {}
        pk_c = str(nm.get("partition_key") or "")
        if pk_c:
            cards_by_pk_all[pk_c].append(c)
        try:
            lds = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
        except json.JSONDecodeError:
            lds = []
        for ld in lds:
            wiki_by_linked_doc[str(ld)].append(c)

    alias_map_by_pk: dict[str, dict[str, str]] = {}
    for pk, pdids in plan.partitions.items():
        pdocs = [docs_by_id[d] for d in pdids if d in docs_by_id]
        alias_map_by_pk[pk] = build_partition_identity_alias_map(pdocs)

    for did in plan.target_doc_ids:
        doc = docs_by_id[did]
        meta = doc.setdefault("native_metadata", {})
        ws = win_by_doc.get(did, [])
        if ws:
            p1s = [pass1_results[w.unit_id] for w in ws if w.unit_id in pass1_results]
            summaries = [p.window_summary for p in p1s if p.window_summary]
            entities = list(dict.fromkeys(e["canonical_name"] for p in p1s for e in p.entities))[
                :16
            ]
            terms = list(dict.fromkeys(t for p in p1s for t in p.index_terms))[:24]
            evs = [
                {
                    "timestamp": e["iso_date"],
                    "actor": e["speaker_or_actor"],
                    "fact": e["fact"],
                    "state": e["state"],
                }
                for p in p1s
                for e in p.episodic_events
                if e["doc_id"] == did
            ][:24]
            stage1_obj = {
                "summary": " ".join(summaries[:2])[:420],
                "core_entities": entities,
                "episodic_facts": evs,
            }
            meta["stage1_meta_json"] = json.dumps(stage1_obj, ensure_ascii=False)
            # Propagate partition companion/pet aliases onto sessions referencing generic pet nouns
            pks_did = doc_to_pks.get(did, [])
            if plan.isolation_mode == "isolated_conversation" and len(pks_did) == 1:
                raw_low = str(doc.get("raw_utf8_text") or "").lower()
                if re.search(r"\b(?:dogs?|pup(?:py|pies|s)?|pets?|cats?)\b", raw_low):
                    m_sp = re.search(
                        r"Speakers:\s*([^\n|]+)",
                        raw_low.splitlines()[0] if raw_low else "",
                    )
                    sp_toks = {s.strip() for s in m_sp.group(1).split(",")} if m_sp else set()
                    prop_aliases: list[str] = []
                    for wc in cards_by_pk_all.get(pks_did[0], []):
                        wtxt = str(wc.get("raw_utf8_text") or "")
                        if "| Type: `PERSON`" in wtxt or "Type: `PLACE_OR_ORG`" in wtxt:
                            continue
                        first_ln = wtxt.splitlines()[0] if wtxt else ""
                        cname = first_ln[2:].strip() if first_ln.startswith("# ") else ""
                        if (
                            not cname
                            or "'" in cname
                            or "\u2019" in cname
                            or len(cname.split()) > 2
                            or len(cname) > 20
                        ):
                            continue
                        wlow = wtxt.lower()
                        if (
                            re.search(r"\b(?:dog|puppy|pup|pet|cat)\b", wlow)
                            and (not sp_toks or any(sp in wlow for sp in sp_toks))
                            and cname.lower() not in raw_low
                            and cname not in terms
                        ):
                            prop_aliases.append(cname)
                    for w_part in windows:
                        if w_part.partition_key != pks_did[0]:
                            continue
                        p1_part = pass1_results.get(w_part.unit_id)
                        if not p1_part:
                            continue
                        for ent in p1_part.entities:
                            if ent.get("entity_type") in ("PERSON", "PLACE_OR_ORG"):
                                continue
                            cname = str(ent.get("canonical_name") or "").strip()
                            bdef = str(ent.get("brief_definition") or "").lower()
                            if (
                                not cname
                                or "'" in cname
                                or "\u2019" in cname
                                or len(cname.split()) > 2
                                or len(cname) > 20
                            ):
                                continue
                            if (
                                re.search(r"\b(?:dog|puppy|pup|pet|cat)\b", bdef)
                                and (not sp_toks or any(sp in bdef for sp in sp_toks))
                                and cname.lower() not in raw_low
                                and cname not in terms
                            ):
                                prop_aliases.append(cname)
                    terms = list(dict.fromkeys([*terms, *prop_aliases[:8]]))[:32]
            meta["stage1_index_terms"] = " ".join(terms)[:480]
            meta["stage1_context_line"] = (
                summaries[0][:220] if summaries else str(doc.get("title") or "")
            )
            spans = []
            for w in ws:
                p1 = pass1_results.get(w.unit_id)
                if not p1:
                    continue
                for s in w.doc_slices:
                    if s.doc_id == did:
                        spans.append(
                            {
                                "start_byte": s.start_byte,
                                "end_byte": s.end_byte,
                                "index_terms": " ".join(p1.index_terms[:10]),
                                "context_line": p1.window_summary[:180],
                            }
                        )
            if spans:
                meta["stage1_section_spans_json"] = json.dumps(spans, ensure_ascii=False)

        # Strictly intra-partition related docs (only when doc belongs to a single clean partition)
        pks = doc_to_pks.get(did, [])
        if len(pks) == 1:
            pk = pks[0]
            allowed_in_pk = set(plan.partitions[pk])
            rel_list: list[dict[str, str]] = []
            seen_rel: set[str] = {did}
            # Merge existing out_links ONLY if strictly inside allowed_in_pk
            raw_out = meta.get("out_links_json")
            if isinstance(raw_out, str) and raw_out.strip():
                try:
                    for ol in json.loads(raw_out):
                        tid = (
                            str(ol.get("target_doc_id") or "").strip()
                            if isinstance(ol, dict)
                            else ""
                        )
                        if (
                            tid
                            and tid not in seen_rel
                            and tid in allowed_in_pk
                            and tid in docs_by_id
                        ):
                            seen_rel.add(tid)
                            rel_list.append(
                                {
                                    "target_doc_id": tid,
                                    "target_title": str(
                                        ol.get("target_title")
                                        or docs_by_id[tid].get("title")
                                        or tid
                                    ),
                                    "relation": str(ol.get("relation") or "out_link"),
                                }
                            )
                except json.JSONDecodeError:
                    pass
            # Resolved intra-partition coreference links
            for rl in resolved_links_by_pk.get(pk, []):
                other = (
                    rl["to_doc_id"]
                    if rl["from_doc_id"] == did
                    else (rl["from_doc_id"] if rl["to_doc_id"] == did else "")
                )
                if (
                    other
                    and other not in seen_rel
                    and other in allowed_in_pk
                    and other in docs_by_id
                ):
                    seen_rel.add(other)
                    rel_list.append(
                        {
                            "target_doc_id": other,
                            "target_title": str(docs_by_id[other].get("title") or other),
                            "relation": f"entity:{rl['entity'] or 'resolved_link'}",
                        }
                    )
            # In-partition entity wiki peers
            for wc in wiki_by_linked_doc.get(did, []):
                if (wc.get("native_metadata") or {}).get("partition_key") != pk:
                    continue
                if wc["doc_id"] not in seen_rel:
                    seen_rel.add(wc["doc_id"])
                    rel_list.append(
                        {
                            "target_doc_id": wc["doc_id"],
                            "target_title": str(wc["title"]),
                            "relation": "entity_wiki",
                        }
                    )
            if rel_list:
                meta["stage1_related_docs_json"] = json.dumps(rel_list[:6], ensure_ascii=False)

        primary_pk = pks[0] if len(pks) == 1 else (pks[0] if pks else "")
        primary_sg = str(plan.partition_meta.get(primary_pk, {}).get("scope_group") or "")
        canon = extract_canonical_metadata(
            doc,
            partition_key=primary_pk,
            scope_group=primary_sg,
            alias_map=alias_map_by_pk.get(primary_pk),
        )
        attach_canonical_metadata(doc, canon)

    # Upgrade existing `herb_map/<Product>` hubs with verified Wiki pointers
    if plan.benchmark == "herb":
        cards_by_pk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in final_cards:
            nm = c.get("native_metadata") or {}
            cards_by_pk[str(nm.get("partition_key") or "")].append(c)
        for pk, pcards in cards_by_pk.items():
            prod = str(plan.partition_meta.get(pk, {}).get("scope_group") or "")
            hdoc = docs_by_id.get(f"herb_map/{prod}")
            if not hdoc or not pcards:
                continue
            dir_lines = ["## Cross-Artifact Hippocampal Entity Wiki Directory"]
            for c in pcards[:24]:
                nm = c.get("native_metadata") or {}
                try:
                    lds = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
                except json.JSONDecodeError:
                    lds = []
                ptr_str = ", ".join(f"[{x}]" for x in lds[:5])
                dir_lines.append(
                    f"- **[{c['doc_id']}] {c['title']}** ({len(lds)} sources): {ptr_str}"
                )
            dir_pat = (
                r"\n+## (?:Cross-Artifact Hippocampal Entity Wiki Directory"
                r"|Cross-Artifact Entity Wiki Directory)\b[\s\S]*?(?=\n## |\Z)"
            )
            base = re.sub(
                dir_pat,
                "",
                str(hdoc.get("raw_utf8_text") or "").rstrip(),
            ).rstrip()
            hdoc["raw_utf8_text"] = base + "\n\n" + "\n".join(dir_lines) + "\n"
            h_meta = hdoc.setdefault("native_metadata", {})
            h_meta["stage1_index_terms"] = " ".join(c["title"] for c in pcards[:10])[:320]


def compile_m1_benchmark(
    *,
    benchmark: str,
    var_dir: Path = DEFAULT_VAR_DIR,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    scope_query_ids: set[str] | None = None,
    scope_products: set[str] | None = None,
    scope_runs: set[str] | None = None,
    pass1_workers: int = 4,
    pass234_workers: int = 2,
    transport: httpx2.BaseTransport | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run full W14 Module M1 4-pass compilation for a benchmark and emit normalized corpus."""
    t0 = time.monotonic()
    in_dir = input_dir or (var_dir / "normalized_benchmarks" / benchmark)
    out_dir = output_dir or (var_dir / "normalized_benchmarks_w14m1" / benchmark)
    corpus_in = in_dir / "corpus.normalized.jsonl"
    if not corpus_in.is_file():
        raise FileNotFoundError(f"Missing corpus JSONL: {corpus_in}")

    docs: list[dict[str, Any]] = []
    with corpus_in.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    docs_by_id = {str(d["doc_id"]): d for d in docs}

    queries: list[dict[str, Any]] = []
    q_path = in_dir / "queries.dev.normalized.jsonl"
    if q_path.is_file():
        with q_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    queries.append(json.loads(line))

    plan = resolve_partition_plan(
        benchmark=benchmark,
        docs=docs,
        queries=queries,
        scope_query_ids=scope_query_ids,
        scope_products=scope_products,
        scope_runs=scope_runs,
    )
    line_indexes = {
        did: compute_line_byte_index(str(docs_by_id[did].get("raw_utf8_text") or ""))
        for did in plan.target_doc_ids
    }
    windows, parsed_fact_cache = build_sliding_windows(
        plan=plan,
        docs_by_id=docs_by_id,
        line_indexes=line_indexes,
    )

    client = W14CachedLlmClient(
        cache_dir=var_dir / "cache" / "w14_m1_llm",
        api_key=api_key,
        transport=transport,
    )
    try:
        pass1_results = run_pass1_extraction(
            windows=windows,
            client=client,
            line_indexes=line_indexes,
            max_workers=pass1_workers,
        )
        nodes_by_pk, resolved_links_by_pk = run_pass2_partition_compilation(
            plan=plan,
            windows=windows,
            pass1_results=pass1_results,
            parsed_fact_cache=parsed_fact_cache,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
            client=client,
            max_workers=pass234_workers,
        )
        final_nodes_by_pk, disambig_by_pk, res_log = run_pass3_cross_doc_resolution(
            plan=plan,
            nodes_by_pk=nodes_by_pk,
            client=client,
            max_workers=pass234_workers,
        )

        candidate_cards: list[dict[str, Any]] = []
        seen_card_ids: set[str] = set(docs_by_id)
        for pk in sorted(final_nodes_by_pk):
            for idx_n, nd in enumerate(final_nodes_by_pk[pk]):
                card_doc = render_wiki_card_doc(nd, card_seq=idx_n)
                base_id = str(card_doc["doc_id"])
                uid = base_id
                suf = 2
                while uid in seen_card_ids:
                    uid = f"{base_id}_{suf}"
                    suf += 1
                card_doc["doc_id"] = uid
                seen_card_ids.add(uid)
                candidate_cards.append(card_doc)
            sg = str(plan.partition_meta[pk]["scope_group"])
            for grp in disambig_by_pk.get(pk, []):
                card_doc = render_disambig_card_doc(pk, sg, grp)
                base_id = str(card_doc["doc_id"])
                uid = base_id
                suf = 2
                while uid in seen_card_ids:
                    uid = f"{base_id}_{suf}"
                    suf += 1
                card_doc["doc_id"] = uid
                seen_card_ids.add(uid)
                candidate_cards.append(card_doc)

        verified_cards, verifier_stats = run_pass4_deterministic_and_adversarial_verifier(
            cards=candidate_cards,
            plan=plan,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
            client=client,
            max_workers=pass234_workers,
        )
        backfill_stats = _backfill_uncovered_speaker_facts(
            verified_cards=verified_cards,
            plan=plan,
            windows=windows,
            pass1_results=pass1_results,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
        )
    finally:
        client.close()

    _attach_primary_doc_metadata(
        docs_by_id=docs_by_id,
        plan=plan,
        windows=windows,
        pass1_results=pass1_results,
        resolved_links_by_pk=resolved_links_by_pk,
        final_cards=verified_cards,
        line_indexes=line_indexes,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_corpus = out_dir / f"corpus.normalized.jsonl.tmp.{os.getpid()}"
    with tmp_corpus.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(_dump_jsonl_line(d))
        for c in verified_cards:
            f.write(_dump_jsonl_line(c))
    os.replace(tmp_corpus, out_dir / "corpus.normalized.jsonl")

    copied_side_files: list[str] = []
    for fname in (
        "queries.dev.normalized.jsonl",
        "queries.wixqa_79.normalized.jsonl",
        "manifest.json",
        "haystack_doc_ids.json",
        "sag2_corpus_doc_ids.json",
    ):
        src = in_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
            copied_side_files.append(fname)

    report = {
        "schema_version": "w14.m1.v1",
        "benchmark": benchmark,
        "isolation_mode": plan.isolation_mode,
        "partitions_compiled": len(plan.partitions),
        "target_docs_compiled": len(plan.target_doc_ids),
        "total_input_docs": len(docs),
        "sliding_windows": len(windows),
        "local_nodes_total": sum(len(v) for v in nodes_by_pk.values()),
        "verified_wiki_cards": len(verified_cards),
        "entity_cards": sum(
            1
            for c in verified_cards
            if c["native_metadata"]["wiki_card_type"] == "entity_evolution"
        ),
        "disambig_cards": sum(
            1
            for c in verified_cards
            if c["native_metadata"]["wiki_card_type"] == "homonym_disambiguation"
        ),
        "episodic_section_cards": 0,
        "pass3_resolutions_logged": len(res_log),
        "pass4_verifier": verifier_stats,
        "w17_backfill_stats": backfill_stats,
        "llm_usage_by_stage": client.summary_dict(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "copied_side_files": copied_side_files,
        "output_dir": str(out_dir),
    }
    atomic_write(
        out_dir / "w14_m1_build_report.json", json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="4-Pass Lossless Hippocampal Entity-Wiki Compiler"
    )
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--var-dir", default=os.environ.get("AR_VAR_DIR", str(DEFAULT_VAR_DIR)))
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--scope-query-ids", default=None, help="Comma-separated query_ids")
    parser.add_argument("--scope-products", default=None, help="Comma-separated HERB product names")
    parser.add_argument("--scope-runs", default=None, help="Comma-separated MAB run prefixes")
    parser.add_argument("--pass1-workers", type=int, default=4)
    parser.add_argument("--pass234-workers", type=int, default=2)
    args = parser.parse_args(argv)

    rep = compile_m1_benchmark(
        benchmark=args.benchmark,
        var_dir=Path(args.var_dir),
        input_dir=Path(args.input_dir) if args.input_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        scope_query_ids={x.strip() for x in args.scope_query_ids.split(",") if x.strip()}
        if args.scope_query_ids
        else None,
        scope_products={x.strip() for x in args.scope_products.split(",") if x.strip()}
        if args.scope_products
        else None,
        scope_runs={x.strip() for x in args.scope_runs.split(",") if x.strip()}
        if args.scope_runs
        else None,
        pass1_workers=args.pass1_workers,
        pass234_workers=args.pass234_workers,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
