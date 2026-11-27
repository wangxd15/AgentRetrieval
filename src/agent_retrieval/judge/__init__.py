"""Jev relevance judgments: the public entry points and the batch orchestration.

SPEC: ``docs/specs/judge/SPEC.md``. ``judge`` turns a ``JudgeRequest`` - question, candidates with
their text already read, earlier evidence, rules - into one ``Judgment`` per candidate plus the
truthful usage, cost, model IDs and failures. It reads no text itself, searches nothing, and never
decides what a failure means for retrieval: strategy sees ``success`` / ``partial`` / ``error`` and
falls back as it chooses (stage-s3 section 4.4).

Layout: ``request`` builds the state, the questions, the token estimates and the batches;
``client`` sends one batch and validates the answer; ``cache`` keys and stores successful batches;
``cost`` prices them. This module only sequences those pieces and maps them onto ``Envelope``.

The API key reaches the SDK through ``config.load_secret("jev")`` and the ``AsyncTypeSafeClient``
constructor in ``client.build_client`` alone. It is loaded only when a live batch has to be sent; a
call served entirely from cache needs no key.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from agent_retrieval.config import Settings
from agent_retrieval.contracts import (
    Coverage,
    Envelope,
    ErrorCode,
    JsonScalar,
    JudgeRequest,
    Judgment,
    JudgmentSet,
    Usage,
)
from agent_retrieval.judge.cache import CacheEntry, JevCache, cache_key
from agent_retrieval.judge.client import (
    BACKOFF_S,
    MAX_RETRIES,
    REQUEST_TIMEOUT_S,
    BatchResult,
    JevConfigError,
    Sleep,
    build_client,
    run_batch,
)
from agent_retrieval.judge.cost import (
    PriceTable,
    batch_cost,
    load_prices,
    price_source,
    unit_price,
)
from agent_retrieval.judge.request import BatchPlan, plan_batches

CONCURRENCY = 20
VALIDATE_STEP = "judge.validate"
CONFIG_STEP = "judge.config"
REQUEST_STEP = "judge.request"

type JudgeClient = Any  # an ``AsyncTypeSafeClient``; typed Any to keep the seam injectable


def describe(*, settings: Settings | None = None) -> dict[str, Any]:
    """The judge's run constants for ``RunManifest.config``: requested model and its price.

    ``price_source`` is ``None`` when the requested model has no entry in ``prices.json``; that is
    the signal ``evaluation.runner`` uses to drop a cost cap it cannot enforce, as for solve_v0.
    """
    settings = settings if settings is not None else Settings()
    return {
        "judge_model": settings.jev_model,
        "price_source": price_source(load_prices(), settings.jev_model),
    }


def judge(req: JudgeRequest, *, settings: Settings | None = None) -> Envelope[JudgmentSet]:
    """Jev judgments for one question's candidates. Synchronous, like ``search`` and ``solve``.

    Must not be called from inside a running event loop; strategy and the runner are synchronous.
    """
    return asyncio.run(judge_async(req, settings=settings))


async def judge_async(
    req: JudgeRequest,
    *,
    client: JudgeClient | None = None,
    settings: Settings | None = None,
    sleep: Sleep | None = None,
) -> Envelope[JudgmentSet]:
    """The asynchronous implementation. ``client``, ``settings`` and ``sleep`` are test seams."""
    started = time.monotonic()
    settings = settings if settings is not None else Settings()
    sleep_fn: Sleep = sleep if sleep is not None else asyncio.sleep

    invalid = _invalid_reason(req)
    if invalid is not None:
        return _fail(
            ErrorCode.invalid_request,
            invalid,
            VALIDATE_STEP,
            started,
            details={"kind": "validation"},
        )
    if not req.candidates:
        return Envelope.ok(
            JudgmentSet(judgments=[], rules_version=req.rules.version),
            coverage=Coverage(complete=True, unit="candidate", covered=0, total=0),
            usage=_usage(started, cost_usd=0.0),
        )

    plan = plan_batches(req)
    model = settings.jev_model
    cache = JevCache(settings.effective_cache_dir, settings.jev_cache)
    prices = load_prices()
    keys = [
        cache_key(
            model=model,
            state=plan.state,
            questions=batch.questions,
            rules_version=req.rules.version,
        )
        for batch in plan.batches
    ]

    hits: dict[int, CacheEntry] = {}
    for position, key in enumerate(keys):
        entry = cache.lookup(key, plan.batches[position].names)
        if entry is not None:
            hits[position] = entry
    live = [position for position in range(len(plan.batches)) if position not in hits]

    results: dict[int, BatchResult] = {}
    constructed: JudgeClient | None = None
    try:
        if live and client is None:
            try:
                constructed = await build_client(settings)
            except JevConfigError as exc:
                return _fail(
                    ErrorCode.internal_error,
                    str(exc),
                    CONFIG_STEP,
                    started,
                    details={"kind": "config"},
                    usage=_usage(started, cost_usd=0.0),
                )
        if live:
            active = client if client is not None else constructed
            results = await _run_live(plan, live, keys, req, model, cache, active, sleep_fn)
    finally:
        if constructed is not None:
            await constructed.aclose()

    return _assemble(req, plan, hits, results, prices, model, started)


# ---------------------------------------------------------------------------------------------
# Running the live batches
# ---------------------------------------------------------------------------------------------


async def _run_live(
    plan: BatchPlan,
    live: list[int],
    keys: list[str],
    req: JudgeRequest,
    model: str,
    cache: JevCache,
    client: JudgeClient,
    sleep: Sleep,
) -> dict[int, BatchResult]:
    """Run the live batches under one semaphore of ``CONCURRENCY``; store the successful ones."""
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def one(position: int) -> tuple[int, BatchResult]:
        batch = plan.batches[position]
        async with semaphore:
            result = await run_batch(
                client,
                state=plan.state,
                questions=batch.questions,
                model=model,
                sleep=sleep,
            )
        if result.error_code is None:
            cache.store(
                keys[position],
                model_requested=model,
                model_returned=result.model_id,
                answers=result.scores,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
            )
        return position, result

    tasks = [asyncio.create_task(one(position)) for position in live]
    try:
        # ``return_exceptions=False`` re-raises the first failure; the siblings must not keep
        # sending (and spending) after this call has stopped waiting for them.
        return dict(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


# ---------------------------------------------------------------------------------------------
# Result construction
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Outcome:
    """One candidate's fate: a score and model id, or a failure code and reason."""

    score: float | None
    model_id: str | None
    error: ErrorCode | None
    reason: str | None
    retryable: bool


def _assemble(
    req: JudgeRequest,
    plan: BatchPlan,
    hits: dict[int, CacheEntry],
    results: dict[int, BatchResult],
    prices: PriceTable | None,
    model: str,
    started: float,
) -> Envelope[JudgmentSet]:
    too_long = set(plan.too_long)
    position_of = {
        index: position for position, batch in enumerate(plan.batches) for index in batch.indices
    }
    outcomes: list[_Outcome] = []
    for index in range(len(req.candidates)):
        if index in too_long:
            outcomes.append(
                _Outcome(None, None, ErrorCode.invalid_request, "context_too_long", False)
            )
            continue
        name = f"candidate_{index}"
        position = position_of[index]
        if position in hits:
            entry = hits[position]
            outcomes.append(_Outcome(entry.answers[name], entry.model_returned, None, None, False))
            continue
        result = results[position]
        if result.error_code is None:
            outcomes.append(_Outcome(result.scores[name], result.model_id, None, None, False))
        else:
            outcomes.append(
                _Outcome(None, None, result.error_code, result.reason, result.retryable)
            )

    judgments = [
        Judgment(
            chunk_id=candidate.chunk_id,
            status="judged" if outcome.error is None else "failed",
            score=outcome.score,
            model_id=outcome.model_id,
            support_refs=[candidate.chunk_id],
            error=outcome.error,
            error_reason=outcome.reason,
        )
        for candidate, outcome in zip(req.candidates, outcomes, strict=True)
    ]

    usage = _usage(
        started,
        cost_usd=_cost(results, prices, model),
        model_calls=sum(result.attempts for result in results.values()),
        # Every batch that reported usage, failures included: an invalid 200 still cost tokens,
        # so ``input_tokens`` and ``cost_usd`` must describe the same set (SPEC section 2.5).
        input_tokens=sum(result.usage.input_tokens for result in results.values()),
        output_tokens=sum(result.usage.output_tokens for result in results.values()),
        cache_hits=len(hits),
    )

    total = len(judgments)
    judged = sum(1 for judgment in judgments if judgment.status == "judged")
    data = JudgmentSet(judgments=judgments, rules_version=req.rules.version)
    if judged == total:
        return Envelope.ok(
            data,
            coverage=Coverage(complete=True, unit="candidate", covered=total, total=total),
            usage=usage,
        )
    if judged:
        return Envelope.partial(data, _partial_coverage(outcomes, total), usage=usage)
    return _all_failed(outcomes, total, usage)


def _partial_coverage(outcomes: list[_Outcome], total: int) -> Coverage:
    counts = _counts(outcomes)
    failed = sum(counts.values())
    detail = ", ".join(f"{code.value}={count}" for code, count in _ordered(counts))
    return Coverage(
        complete=False,
        unit="candidate",
        covered=total - failed,
        total=total,
        reason=f"{failed} of {total} failed: {detail}",
    )


def _all_failed(outcomes: list[_Outcome], total: int, usage: Usage) -> Envelope[JudgmentSet]:
    counts = _counts(outcomes)
    codes = set(counts)
    code = next(iter(codes)) if len(codes) == 1 else ErrorCode.upstream_error
    retryable = all(outcome.retryable for outcome in outcomes)
    details: dict[str, JsonScalar] = {"failed": total, "total": total}
    for failed_code, count in _ordered(counts):
        details[failed_code.value] = count
    return _fail(
        code,
        f"all {total} candidates failed",
        REQUEST_STEP,
        None,
        retryable=retryable,
        details=details,
        usage=usage,
    )


def _counts(outcomes: list[_Outcome]) -> dict[ErrorCode, int]:
    counts: dict[ErrorCode, int] = {}
    for outcome in outcomes:
        if outcome.error is not None:
            counts[outcome.error] = counts.get(outcome.error, 0) + 1
    return counts


def _ordered(counts: dict[ErrorCode, int]) -> list[tuple[ErrorCode, int]]:
    """Most frequent first, then by code, so the reason string is deterministic."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0].value))


def _cost(
    results: dict[int, BatchResult], prices: PriceTable | None, requested_model: str
) -> float | None:
    """Sum the input-token cost of the batches that reported usage; ``None`` if one has no price.

    A batch with no input tokens billed nothing, whatever it returned, so it is skipped and cannot
    make the whole call's cost unknown. A priced batch is priced by the model the server returned,
    falling back to the requested model for a batch that failed before naming one. Nothing billed
    (no live batch, every batch cached) means ``0.0``.
    """
    total = 0.0
    for result in results.values():
        if result.usage.input_tokens <= 0:
            continue
        rate = unit_price(prices, result.model_id or None, requested_model)
        cost = batch_cost(rate, result.usage.input_tokens)
        if cost is None:
            return None
        total += cost
    return total


def _usage(
    started: float | None,
    *,
    cost_usd: float | None = None,
    model_calls: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_hits: int = 0,
) -> Usage:
    """One immutable ``Usage``; the contract model is frozen, so it is built complete."""
    wall_ms = 0 if started is None else int((time.monotonic() - started) * 1000)
    return Usage(
        model_calls=model_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        wall_ms=wall_ms,
        cost_usd=cost_usd,
        cache_hits=cache_hits,
    )


def _fail(
    code: ErrorCode,
    message: str,
    step: str,
    started: float | None,
    *,
    retryable: bool = False,
    details: dict[str, JsonScalar] | None = None,
    usage: Usage | None = None,
) -> Envelope[JudgmentSet]:
    return Envelope.fail(
        code,
        message,
        step,
        retryable=retryable,
        details=details,
        usage=usage if usage is not None else _usage(started, cost_usd=0.0),
    )


def _invalid_reason(req: JudgeRequest) -> str | None:
    if not req.question.strip():
        return "question is blank"
    for name in ("criterion", "criteria_true", "criteria_false"):
        if not getattr(req.rules, name).strip():
            return f"rules.{name} is blank"
    return None


__all__ = [
    "BACKOFF_S",
    "CONCURRENCY",
    "MAX_RETRIES",
    "REQUEST_TIMEOUT_S",
    "describe",
    "judge",
    "judge_async",
]
