"""Statuses, error codes, coverage, usage, and the Envelope (contracts SPEC section 2.2)."""

from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from agent_retrieval.contracts.common import ContractModel, JsonScalar


class ResultStatus(StrEnum):
    """Quality status of one result."""

    success = "success"
    partial = "partial"
    error = "error"


class IndexStatus(StrEnum):
    """Readiness of an index generation."""

    building = "building"
    ready = "ready"
    not_ready = "not_ready"


class TaskState(StrEnum):
    """Long-task lifecycle. Type only in S1; used from S5."""

    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class ErrorCode(StrEnum):
    invalid_request = "invalid_request"
    unsupported = "unsupported"
    not_ready = "not_ready"
    not_found = "not_found"
    version_conflict = "version_conflict"
    timeout = "timeout"
    budget_exhausted = "budget_exhausted"
    upstream_error = "upstream_error"
    internal_error = "internal_error"
    invalid_plan = "invalid_plan"  # S2: the plan contradicts itself or the caller's filters


class Error(ContractModel):
    code: ErrorCode
    message: str  # for humans; must not contain keys or gold
    step: str  # where it failed, e.g. "storage.query_index"
    retryable: bool = False  # True only for known transient faults
    details: dict[str, JsonScalar] = {}


class Coverage(ContractModel):
    complete: bool
    unit: str | None = None  # "document" | "chunk" | "utf8_byte" | ...
    covered: int | None = None
    total: int | None = None
    reason: str | None = None  # required when complete is False

    @model_validator(mode="after")
    def _check_invariants(self) -> Self:
        if not self.complete and not self.reason:
            raise ValueError("reason is required when complete is False")
        if self.covered is not None and self.total is not None and self.covered > self.total:
            raise ValueError("covered must not exceed total")
        return self


class Usage(ContractModel):
    model_calls: int = 0
    input_tokens: int = 0  # billed input, including provider-side cache reads and writes
    output_tokens: int = 0
    tool_calls: int = 0
    wall_ms: int = 0
    cost_usd: float | None = None  # None when no recorded price source exists
    cache_hits: int = 0  # this project's replay cache only; provider-side caching is not counted


class Envelope[T](ContractModel):
    status: ResultStatus
    data: T | None = None
    coverage: Coverage | None = None
    trace_ref: str | None = None  # relative to $AR_VAR_DIR, e.g. "agent/<request_id>/trace.json"
    usage: Usage = Field(default_factory=Usage)
    error: Error | None = None

    @model_validator(mode="after")
    def _check_status_combination(self) -> Self:
        if self.status is ResultStatus.error:
            if self.error is None:
                raise ValueError("status 'error' requires error")
            if self.data is not None:
                raise ValueError("data must be None when status is 'error'")
        elif self.error is not None:
            raise ValueError("error is only allowed when status is 'error'")
        if self.status is ResultStatus.partial:
            if self.coverage is None:
                raise ValueError("status 'partial' requires coverage")
            if self.coverage.complete:
                raise ValueError("status 'partial' requires coverage.complete to be False")
        return self

    @classmethod
    def ok(
        cls,
        data: T,
        *,
        coverage: Coverage | None = None,
        trace_ref: str | None = None,
        usage: Usage | None = None,
    ) -> Self:
        return cls(
            status=ResultStatus.success,
            data=data,
            coverage=coverage,
            trace_ref=trace_ref,
            usage=usage if usage is not None else Usage(),
        )

    @classmethod
    def partial(
        cls,
        data: T,
        coverage: Coverage,
        *,
        trace_ref: str | None = None,
        usage: Usage | None = None,
    ) -> Self:
        return cls(
            status=ResultStatus.partial,
            data=data,
            coverage=coverage,
            trace_ref=trace_ref,
            usage=usage if usage is not None else Usage(),
        )

    @classmethod
    def fail(
        cls,
        code: ErrorCode,
        message: str,
        step: str,
        *,
        retryable: bool = False,
        details: dict[str, JsonScalar] | None = None,
        trace_ref: str | None = None,
        usage: Usage | None = None,
    ) -> Self:
        return cls(
            status=ResultStatus.error,
            error=Error(
                code=code,
                message=message,
                step=step,
                retryable=retryable,
                details=details if details is not None else {},
            ),
            trace_ref=trace_ref,
            usage=usage if usage is not None else Usage(),
        )
