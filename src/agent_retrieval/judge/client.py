"""One Jev batch over the SDK: attempts, judge-level retries, validation, error mapping.

Judge SPEC section 2.4-2.6. The SDK's own retries are always off (``RetryPolicy(max_retries=0)``
on the client and on every call) so one attempt is one HTTP request and ``Usage.model_calls``
counts them exactly. The judge retries 408, 429, 5xx, timeouts and connection errors at most twice
with fixed 1 s / 2 s backoff, no jitter, and ignores ``Retry-After``; every other 4xx, including
the 499 SAG2 retries forever, is not retried (decisions JD5, JD6).

A response is accepted only when the answer names equal the batch's question names, every answer
is ``type == "noul"``, every ``noul`` is a finite number in ``0..1``, and ``model`` is a non-empty
string. Any mismatch fails the whole batch as ``invalid_response:...`` without a retry. Reason
strings carry only the status, the error class name and the request id: a 4xx/5xx body may echo the
request - candidate passages included - so the server's ``message`` is never copied into a result
(decision JD12).

The SDK logs request and response bodies at DEBUG (headers are redacted, bodies are not). A
process-wide ``logging.Filter`` on the ``typesafe_sdk`` logger drops every record below INFO, so a
server body that echoes a passage never reaches a handler. The filter is attached once at import and
the logger's level is never touched: a level save/restore around one call is not safe when calls run
concurrently (decision JD15).

The client always targets the official endpoint (``OFFICIAL_BASE_URL``), passed explicitly to the
constructor: ``TYPESAFE_BASE_URL`` is ignored, so the key can only ever be sent to
``api.typesafe.ai`` (decision JD16, least privilege).
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from typesafe_sdk import (
    AsyncTypeSafeClient,
    RetryPolicy,
    TypeSafeAPIConnectionError,
    TypeSafeAPIError,
    TypeSafeAPIResponseValidationError,
    TypeSafeError,
)

from agent_retrieval.contracts import ErrorCode
from agent_retrieval.judge.request import Question

if TYPE_CHECKING:
    from agent_retrieval.config import Settings

REQUEST_TIMEOUT_S: Final = 30.0
MAX_RETRIES: Final = 2
BACKOFF_S: Final = (1.0, 2.0)
NO_RETRY: Final = RetryPolicy(max_retries=0)

SDK_LOGGER_NAME: Final = "typesafe_sdk"
OFFICIAL_BASE_URL: Final = "https://api.typesafe.ai"

Sleep = Callable[[float], Awaitable[None]]


class JevConfigError(Exception):
    """The client cannot be built: no key, or an unusable one. Never carries the key's value."""


class InvalidResponse(Exception):
    """A 200 whose body failed a judge-side check; the whole batch fails, no retry."""

    def __init__(self, reason: str, *, usage: TokenUsage | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.usage = usage


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Why one batch stopped. ``error_code is None`` means every score was accepted.

    ``usage`` is whatever the server reported, on a success and on a failure alike: a batch that
    failed validation still cost its input tokens (SPEC section 2.5).
    """

    scores: dict[str, float]
    model_id: str
    usage: TokenUsage
    attempts: int
    error_code: ErrorCode | None = None
    retryable: bool = False
    reason: str = ""


def _usage_from_body(body: object) -> TokenUsage | None:
    """``usage`` out of a raw response body, when the server sent a usable one."""
    if not isinstance(body, Mapping):
        return None
    usage = body.get("usage")
    if not isinstance(usage, Mapping):
        return None
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
        return None
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int):
        return None
    return TokenUsage(input_tokens, output_tokens)


# An identifier safe to copy into an error reason: bounded length, no whitespace, no quotes. The
# same rule bounds ``error_type``, ``request_id`` and ``field_path``: each may come from the server,
# and the rest of a body may echo the request (decision JD12, SPEC section 2.6).
_IDENTIFIER_RE: Final = re.compile(r"[A-Za-z0-9_.:\-]{1,64}")


def _identifier(value: object, fallback: str) -> str:
    """``value`` when it is a bounded identifier, else ``fallback``."""
    if isinstance(value, str) and _IDENTIFIER_RE.fullmatch(value):
        return value
    return fallback


def _error_type(exc: TypeSafeAPIError) -> str:
    """The server's ``error_type`` token when it is a plain identifier, else the exception class."""
    detail = exc.body.get("detail") if isinstance(exc.body, Mapping) else None
    candidates: list[object] = []
    if isinstance(detail, Mapping):
        candidates.append(detail.get("error_type"))
    error = exc.body.get("error") if isinstance(exc.body, Mapping) else None
    if isinstance(error, Mapping):
        candidates.append(error.get("type"))
    for value in candidates:
        if isinstance(value, str) and _IDENTIFIER_RE.fullmatch(value):
            return value
    return type(exc).__name__


def _error_reason(exc: TypeSafeAPIError) -> str:
    """``HTTP <status> <error_type> request_id=<id>``: fixed parts only, never the message."""
    request_id = _identifier(exc.request_id, "-")
    return f"HTTP {exc.status} {_error_type(exc)} request_id={request_id}"


def _response_reason(field_path: object) -> str:
    """``invalid_response:<bounded field path>``; the SDK's path is copied in verbatim."""
    return f"invalid_response:{_identifier(field_path, 'response')}"


class _DropBelowInfo(logging.Filter):
    """Drop DEBUG and lower records on the SDK logger; INFO and above pass."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.INFO


_SDK_FILTER: Final = _DropBelowInfo()


def _attach_sdk_filter() -> None:
    """Attach the drop filter once. Idempotent, and it never changes the logger's level."""
    logger = logging.getLogger(SDK_LOGGER_NAME)
    if not any(isinstance(existing, _DropBelowInfo) for existing in logger.filters):
        logger.addFilter(_SDK_FILTER)


_attach_sdk_filter()


@contextlib.contextmanager
def _filter_lifted() -> Iterator[None]:
    """Remove the drop filter for one test that must see the SDK's raw DEBUG records."""
    logger = logging.getLogger(SDK_LOGGER_NAME)
    saved = [item for item in logger.filters if isinstance(item, _DropBelowInfo)]
    for item in saved:
        logger.removeFilter(item)
    try:
        yield
    finally:
        for item in saved:
            logger.addFilter(item)


def _attempts_reason(failures: list[tuple[str, str]]) -> str:
    """``N attempts: class=count, ...; last: <short description>`` - counts ordered by first use."""
    order: list[str] = []
    counts: dict[str, int] = {}
    for kind, _ in failures:
        if kind not in counts:
            order.append(kind)
        counts[kind] = counts.get(kind, 0) + 1
    summary = ", ".join(f"{kind}={counts[kind]}" for kind in order)
    return f"{len(failures)} attempts: {summary}; last: {failures[-1][1]}"


def _score(value: object) -> float | None:
    """A ``noul`` value as a float in ``0..1``, or ``None``. Booleans and NaN are not scores."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _token_usage(usage: object) -> TokenUsage:
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    return TokenUsage(
        int(input_tokens) if isinstance(input_tokens, int) else 0,
        int(output_tokens) if isinstance(output_tokens, int) else 0,
    )


def validate(response: object, names: tuple[str, ...]) -> tuple[dict[str, float], str, TokenUsage]:
    """Apply SPEC section 2.5 to a parsed response; raise ``InvalidResponse`` on any mismatch."""
    usage = _token_usage(getattr(response, "usage", None))
    answers = getattr(response, "answers", None)
    if not isinstance(answers, Mapping):
        raise InvalidResponse("answers_missing", usage=usage)
    if set(answers) != set(names):
        raise InvalidResponse("answer_keys_mismatch", usage=usage)
    scores: dict[str, float] = {}
    for name in names:
        answer = answers[name]
        if getattr(answer, "type", None) != "noul":
            raise InvalidResponse("answer_type_not_noul", usage=usage)
        value = _score(getattr(answer, "noul", None))
        if value is None:
            raise InvalidResponse("noul_out_of_range", usage=usage)
        scores[name] = value
    model = getattr(response, "model", None)
    if not isinstance(model, str) or not model.strip():
        raise InvalidResponse("model_missing", usage=usage)
    return scores, model, usage


async def build_client(settings: Settings | None = None) -> AsyncTypeSafeClient:
    """Construct the production client. The key is read here and only here, and never kept."""
    from agent_retrieval.config import ConfigError, load_secret

    try:
        secret = load_secret("jev", settings).get_secret_value()
    except ConfigError as exc:
        raise JevConfigError(str(exc)) from None
    _attach_sdk_filter()
    return AsyncTypeSafeClient(
        api_key=secret,
        # Explicit, so the SDK's TYPESAFE_BASE_URL cannot redirect the key elsewhere.
        base_url=OFFICIAL_BASE_URL,
        retry=NO_RETRY,
        timeout=REQUEST_TIMEOUT_S,
    )


async def run_batch(
    client: AsyncTypeSafeClient,
    *,
    state: str,
    questions: dict[str, Question],
    model: str,
    sleep: Sleep,
) -> BatchResult:
    """Send one batch, retrying only transient faults, and validate what comes back."""
    names = tuple(questions)
    attempts = 0
    failures: list[tuple[str, str]] = []  # (class, last description), one per failed attempt
    while True:
        attempts += 1
        try:
            response = await client.system_one(
                state,
                questions,
                model=model,
                retry=NO_RETRY,
                timeout=REQUEST_TIMEOUT_S,
            )
        except TypeSafeAPIResponseValidationError as exc:
            return BatchResult(
                scores={},
                model_id="",
                usage=_usage_from_body(exc.body) or TokenUsage(0, 0),
                attempts=attempts,
                error_code=ErrorCode.upstream_error,
                retryable=False,
                reason=_response_reason(exc.field_path),
            )
        except TypeSafeAPIConnectionError as exc:
            timed_out = isinstance(exc, TimeoutError)
            what = "timeout" if timed_out else "connection error"
            failures.append((what, f"{what} attempt {attempts}"))
            if attempts <= MAX_RETRIES:
                await sleep(BACKOFF_S[attempts - 1])
                continue
            # ``timeout`` only when every attempt timed out; any mix is an upstream error.
            code = (
                ErrorCode.timeout
                if all(kind == "timeout" for kind, _ in failures)
                else ErrorCode.upstream_error
            )
            return BatchResult(
                scores={},
                model_id="",
                usage=TokenUsage(0, 0),
                attempts=attempts,
                error_code=code,
                retryable=True,
                reason=_attempts_reason(failures),
            )
        except TypeSafeAPIError as exc:
            transient = exc.status in (408, 429) or exc.status >= 500
            failures.append((f"http_{exc.status}", _error_reason(exc)))
            if transient and attempts <= MAX_RETRIES:
                await sleep(BACKOFF_S[attempts - 1])
                continue
            code = (
                ErrorCode.invalid_request
                if exc.status in (400, 404, 422)
                else ErrorCode.upstream_error
            )
            return BatchResult(
                scores={},
                model_id="",
                usage=TokenUsage(0, 0),
                attempts=attempts,
                error_code=code,
                retryable=transient,
                reason=(_attempts_reason(failures) if len(failures) > 1 else _error_reason(exc)),
            )
        except TypeSafeError as exc:
            # Built-in argument checks (no questions, bad timeout) fail before a request is sent.
            return BatchResult(
                scores={},
                model_id="",
                usage=TokenUsage(0, 0),
                attempts=attempts,
                error_code=ErrorCode.internal_error,
                retryable=False,
                reason=f"client_error:{type(exc).__name__}",
            )
        try:
            scores, model_id, usage = validate(response, names)
        except InvalidResponse as exc:
            return BatchResult(
                scores={},
                model_id="",
                usage=exc.usage or TokenUsage(0, 0),
                attempts=attempts,
                error_code=ErrorCode.upstream_error,
                retryable=False,
                reason=f"invalid_response:{_identifier(exc.reason, 'response')}",
            )
        return BatchResult(scores, model_id, usage, attempts)


__all__ = [
    "BACKOFF_S",
    "MAX_RETRIES",
    "OFFICIAL_BASE_URL",
    "REQUEST_TIMEOUT_S",
    "BatchResult",
    "InvalidResponse",
    "JevConfigError",
    "Sleep",
    "TokenUsage",
    "build_client",
    "run_batch",
    "validate",
]
