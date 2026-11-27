"""Jev judgment types (contracts SPEC section 2.12, S3)."""

import math
from typing import Literal, Self

from pydantic import model_validator

from agent_retrieval.contracts.common import ContractModel, RequestMeta
from agent_retrieval.contracts.errors import ErrorCode


class JudgeCandidate(ContractModel):
    """One passage to judge. The caller has already read the text; ``judge`` never reads."""

    chunk_id: str
    title: str
    heading_path: list[str]
    body: str


class JudgeRules(ContractModel):
    """The judging rules, owned by strategy (docs/06 section 1); ``version`` keys the cache."""

    version: str
    criterion: str
    criteria_true: str
    criteria_false: str


class JudgeRequest(ContractModel):
    meta: RequestMeta
    question: str  # the original question Q
    candidates: list[JudgeCandidate]  # chunk_id unique within the request
    evidence: list[JudgeCandidate] = []  # previously retrieved context; empty in round 0
    rules: JudgeRules

    @model_validator(mode="after")
    def _unique_candidates(self) -> Self:
        ids = [c.chunk_id for c in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("candidates must have unique chunk_id")
        return self


class Judgment(ContractModel):
    chunk_id: str
    status: Literal["judged", "failed"]
    score: float | None = None  # judged: finite, 0..1; failed: None
    model_id: str | None = None  # the model ID the provider returned for this candidate's batch
    evidence_scope: Literal["chunk"] = "chunk"
    support_refs: list[str]  # judged text refs; S3 judges one chunk, so [chunk_id]
    error: ErrorCode | None = None  # failed: why; judged: None
    error_reason: str | None = None  # failed: detail such as "context_too_long"

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        if not self.support_refs:
            raise ValueError("support_refs must not be empty")
        if self.status == "judged":
            if self.score is None or not math.isfinite(self.score) or not 0 <= self.score <= 1:
                raise ValueError("a judged score must be finite and within 0..1")
            if self.error is not None or self.error_reason is not None:
                raise ValueError("error and error_reason are only allowed when status is 'failed'")
        else:
            if self.score is not None:
                raise ValueError("score must be None when status is 'failed'")
            if self.error is None:
                raise ValueError("status 'failed' requires error")
        return self


class JudgmentSet(ContractModel):
    """One Judgment per candidate, same length and order as ``JudgeRequest.candidates``."""

    judgments: list[Judgment]
    rules_version: str

    @model_validator(mode="after")
    def _unique_chunks(self) -> Self:
        ids = [j.chunk_id for j in self.judgments]
        if len(set(ids)) != len(ids):
            raise ValueError("judgments must have unique chunk_id")
        return self


__all__ = [
    "JudgeCandidate",
    "JudgeRequest",
    "JudgeRules",
    "Judgment",
    "JudgmentSet",
]
