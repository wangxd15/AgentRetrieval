"""Request-level Jev cache (judge SPEC section 2.7, decisions JD7-JD8).

One entry per successful batch, at ``$AR_CACHE_DIR/jev/<sha256>.json``. The key covers every input
that shapes a batch's answers and nothing else: the requested model, the state string, the
questions, the rules version and the adapter version, canonicalised as sorted-key JSON. A change to
the question, the evidence context, the rules text (the criterion and both criteria live in the
questions), a candidate's title, body or heading, its position, the model, or the adapter version
all change the key; ``request_id``, ``corpus_id``, ``index_ref``, ``chunk_id``, the timeout and the
concurrency do not. No secret ever enters the key or the entry.

Only a batch that passed every response check is stored (decision JD8): a failure is transient, and
a cached failure would harden one bad moment into a permanent answer. A corrupt, foreign-version or
unreadable entry is a miss, never an error: the cache may only ever save money.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from agent_retrieval.judge.request import Question, canonical_json

CacheMode = Literal["off", "read_write", "read_only"]
CACHE_SUBDIR: Final = "jev"
ENTRY_VERSION: Final = 1

# The adapter's own version: a manual invalidation switch, bumped when this module's request shape
# or answer interpretation changes in a way the text in the key cannot express.
ADAPTER_VERSION: Final = "judge-v1"


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """What a hit returns: the scores by question name, the model that produced them, and usage."""

    answers: dict[str, float]
    model_returned: str
    input_tokens: int
    output_tokens: int


def cache_key(
    *,
    model: str,
    state: str,
    questions: dict[str, Question],
    rules_version: str,
    adapter_version: str = ADAPTER_VERSION,
) -> str:
    """sha256 of the canonical batch inputs. No secret, no request identity, no timing."""
    payload = {
        "adapter_version": adapter_version,
        "model": model,
        "rules_version": rules_version,
        "state": state,
        "questions": questions,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _real(value: object) -> float | None:
    """A finite float, or None. Booleans are not numbers; NaN and infinities are refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


class JevCache:
    """Look up and store batch answers under ``<cache_dir>/jev/``."""

    def __init__(self, cache_dir: Path, mode: CacheMode) -> None:
        self._dir = cache_dir / CACHE_SUBDIR
        self._mode = mode

    @property
    def mode(self) -> CacheMode:
        return self._mode

    @property
    def directory(self) -> Path:
        return self._dir

    def lookup(self, key: str, names: tuple[str, ...]) -> CacheEntry | None:
        """Read one entry. ``off`` never reads; a miss, corruption, or mismatch returns None.

        The stored answers must pass the same checks a live response does (key set, a number in
        ``0..1``) and name the model that produced them; anything else counts as a miss.
        """
        if self._mode == "off":
            return None
        try:
            raw = (self._dir / f"{key}.json").read_text(encoding="utf-8")
        except (FileNotFoundError, OSError):
            return None
        try:
            document = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(document, dict) or document.get("entry_version") != ENTRY_VERSION:
            return None
        stored = document.get("answers")
        model = document.get("model_returned")
        usage = document.get("usage")
        if not isinstance(stored, dict) or not isinstance(model, str) or not model:
            return None
        if not isinstance(usage, dict):
            return None
        if set(stored) != set(names):
            return None
        answers: dict[str, float] = {}
        for name in names:
            value = _real(stored[name])
            if value is None or not 0.0 <= value <= 1.0:
                return None
            answers[name] = value
        input_tokens, output_tokens = (
            _real(usage.get("input_tokens")),
            _real(usage.get("output_tokens")),
        )
        if input_tokens is None or output_tokens is None:
            return None
        return CacheEntry(
            answers=answers,
            model_returned=model,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
        )

    def store(
        self,
        key: str,
        *,
        model_requested: str,
        model_returned: str,
        answers: dict[str, float],
        input_tokens: int,
        output_tokens: int,
    ) -> bool:
        """Write one entry atomically. Returns whether anything was written; never raises."""
        if self._mode != "read_write":
            return False
        document = {
            "entry_version": ENTRY_VERSION,
            "model_requested": model_requested,
            "model_returned": model_returned,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
        destination = self._dir / f"{key}.json"
        temporary = destination.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            temporary.write_text(canonical_json(document), encoding="utf-8")
            temporary.replace(destination)
        except OSError:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
            return False
        return True


__all__ = [
    "ADAPTER_VERSION",
    "CACHE_SUBDIR",
    "ENTRY_VERSION",
    "CacheEntry",
    "CacheMode",
    "JevCache",
    "cache_key",
]
