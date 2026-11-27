"""Request construction, byte-based token estimation and batching (judge SPEC section 2.2-2.3).

Pure functions only: no network, no settings. The request shape is copied from SAG2
(``sag2/scripts/sag2.py`` L822-866, MIT License, Copyright (c) 2026 Zleap Team): a compact JSON
string of ``{original_question, previously_retrieved_evidence}`` as the state, and one ``noul``
question per candidate whose instructions hold the criterion, the title, the passage and, when the
chunk has one, the heading. The questions are plain dicts, not ``Noul(...)`` objects, so their key
order and fields are exactly ours.

Token estimation is UTF-8 bytes / 3 rounded up, with the same fixed overheads SAG2 uses
(state + 1024, each question + 64). Measured on English it is conservative (SPEC section 8.3b:
1.82-1.94 times the reported tokens), so the batch limit costs requests, never a rejected batch.

Batching is deterministic: a candidate keeps the question name ``candidate_<i>`` of its position in
``JudgeRequest.candidates``, wherever it is batched, so the same candidate has the same prompt in
every batch and in every call (decisions JC1, JC2, JC4).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Final

from typesafe_sdk import NoulModel

from agent_retrieval.contracts import JudgeCandidate, JudgeRequest

UTF8: Final = "utf-8"
BATCH_TOKEN_LIMIT: Final = 64_000
CANDIDATE_TOKEN_LIMIT: Final = 32_000
STATE_OVERHEAD: Final = 1_024
QUESTION_OVERHEAD: Final = 64

# JSON as the wire carries it: compact separators, no ASCII escaping (SAG2 ``compact_json``).
# The SDK's own TypedDict for a ``noul`` question: the same plain dict at runtime, checked by mypy.
Question = NoulModel


def compact_json(value: object) -> str:
    """SAG2 ``compact_json`` (sag2.py L65-66)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def canonical_json(value: object) -> str:
    """Sorted-key compact JSON, the cache key's canonical form (judge SPEC section 2.7)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def estimate_tokens(text: str) -> int:
    """``ceil(utf8_bytes / 3)`` (SPEC section 2.3); no tiktoken, no BPE table."""
    return math.ceil(len(text.encode(UTF8)) / 3)


def _heading(candidate: JudgeCandidate) -> str:
    return " > ".join(candidate.heading_path)


def evidence_item(candidate: JudgeCandidate) -> dict[str, str]:
    """One ``previously_retrieved_evidence`` entry (SAG2 sag2.py L824-831, without old scores)."""
    item = {"title": candidate.title, "passage": candidate.body}
    heading = _heading(candidate)
    if heading:
        item["heading"] = heading
    return item


def build_state(req: JudgeRequest) -> str:
    """The state string, shared by every batch of one call."""
    return compact_json(
        {
            "original_question": req.question,
            "previously_retrieved_evidence": [evidence_item(c) for c in req.evidence],
        }
    )


def build_question(candidate: JudgeCandidate, rules: Any) -> Question:
    """One ``noul`` question in SAG2's shape; ``criteria`` comes from ``req.rules`` verbatim."""
    instructions: dict[str, Any] = {
        "question": rules.criterion,
        "candidate_title": candidate.title,
        "candidate_passage": candidate.body,
    }
    heading = _heading(candidate)
    if heading:
        # The key order is the SPEC's: heading last, only when the chunk has one (JO5).
        instructions["candidate_heading"] = heading
    return {
        "type": "noul",
        "instructions": instructions,
        "criteria": {"true": rules.criteria_true, "false": rules.criteria_false},
    }


def question_name(index: int) -> str:
    """The question name of the candidate at ``index`` (decision JD4)."""
    return f"candidate_{index}"


def question_tokens(question: Question) -> int:
    """``estimate_tokens(compact_json(question)) + 64`` (SPEC section 2.3)."""
    return estimate_tokens(compact_json(question)) + QUESTION_OVERHEAD


@dataclass(frozen=True, slots=True)
class Batch:
    """One request: the question names and questions in input order, and their candidate indices."""

    indices: tuple[int, ...]
    names: tuple[str, ...]
    questions: dict[str, Question]

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True, slots=True)
class BatchPlan:
    """Everything one ``judge`` call sends, and the candidates it cannot send.

    ``too_long`` holds candidate indices whose ``state_tokens + q_tokens`` exceeds 32,000; they are
    ``failed`` without a request and without truncation (decision JD10). When ``state_tokens``
    alone exceeds the same limit every candidate lands there and ``batches`` is empty.
    """

    state: str
    state_tokens: int
    batches: tuple[Batch, ...]
    too_long: tuple[int, ...]

    @property
    def empty(self) -> bool:
        return not self.batches and not self.too_long


def plan_batches(req: JudgeRequest) -> BatchPlan:
    """Build the state, estimate every question, then pack greedily in input order."""
    state = build_state(req)
    state_tokens = estimate_tokens(state) + STATE_OVERHEAD
    candidates = req.candidates
    questions = [build_question(c, req.rules) for c in candidates]
    tokens = [question_tokens(q) for q in questions]

    if state_tokens > CANDIDATE_TOKEN_LIMIT:
        too_long = tuple(range(len(candidates)))
        return BatchPlan(state, state_tokens, (), too_long)

    too_long = tuple(i for i, t in enumerate(tokens) if state_tokens + t > CANDIDATE_TOKEN_LIMIT)
    batches: list[Batch] = []
    indices: list[int] = []
    total = state_tokens
    for i, t in enumerate(tokens):
        if i in too_long:
            continue
        if indices and total + t > BATCH_TOKEN_LIMIT:
            batches.append(_finish(indices, questions))
            indices, total = [], state_tokens
        indices.append(i)
        total += t
    if indices:
        batches.append(_finish(indices, questions))
    return BatchPlan(state, state_tokens, tuple(batches), too_long)


def _finish(indices: list[int], questions: list[Question]) -> Batch:
    names = tuple(question_name(i) for i in indices)
    return Batch(
        indices=tuple(indices),
        names=names,
        questions={name: questions[i] for name, i in zip(names, indices, strict=True)},
    )


__all__ = [
    "BATCH_TOKEN_LIMIT",
    "CANDIDATE_TOKEN_LIMIT",
    "QUESTION_OVERHEAD",
    "STATE_OVERHEAD",
    "Batch",
    "BatchPlan",
    "build_question",
    "build_state",
    "canonical_json",
    "compact_json",
    "estimate_tokens",
    "evidence_item",
    "plan_batches",
    "question_name",
    "question_tokens",
]
