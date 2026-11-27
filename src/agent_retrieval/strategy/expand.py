"""``expand_terms``: SAG2-style statistical term selection from seed passages (S3).

Specified by the query-strategy SPEC section 4.3.

Ported from ``expansion_terms`` (``S:sag2.py:585-663``; SAG-Benchmark, MIT). The core is pure:
seeds and a question go in, scored terms with provenance come out. It never searches, never calls
the judge, and receives its statistics calls through ``ExpandDeps``. Legacy injected callers
have no per-phrase admission cap; the real Jev profile explicitly enables candidate planning.

The formula, faithfully:

* each seed body is split into sentences; a sentence's capitalised runs of two or more words are
  its *names*; the names are removed before the remainder is tokenised, and the sentence's words
  are the remaining tokens plus the name phrases;
* ``tf`` counts every occurrence across a seed's sentences; ``context`` is the largest sum of
  question-word idf over any one sentence containing the term, question words de-duplicated within
  that sentence and accumulated left to right (SAG2's loop, not compensated ``sum``, so near-ties
  stay bit-identical);
* ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``; ``weight = 0.5 + 0.5 * seed_score / max_score``
  (0.5 when every seed score is 0); ``score = (1 + ln tf) * idf * (1 + context) * weight``;
* a term keeps the highest score over the seeds it occurs in; terms whose every token occurs in the
  question and terms with ``df == 0`` are dropped; the order is ``(-score, term)`` with ``term``
  compared by Unicode code point (SAG2 collates with ``pyuca``; SPEC decision Q18).

Deviations from SAG2 are in the query-strategy SPEC decision table: word ``df`` comes from
``term_stats`` and name ``df`` from ``phrase_stats`` (Q17); ``N`` is the index's chunk count; and a
name the analyzer reduces to a single token is scored as a plain word (Q20).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import regex  # type: ignore[import-untyped]

from agent_retrieval.contracts import (
    Coverage,
    Envelope,
    ExpandTermsRequest,
    ExpansionResult,
    ExpansionSeed,
    ExpansionTerm,
    PhraseStats,
    PhraseStatsRequest,
    RequestMeta,
    TermStats,
    TermStatsRequest,
)

STEP: Final = "strategy.expand_terms"

# SAG2 ``NAMES`` / ``SENTENCES`` (``S:sag2.py:57-61``). A name is two or more capitalised words
# (initials, hyphens/apostrophes and combining marks allowed); a sentence ends at ``.``/``!``/``?``
# plus whitespace unless the stop closes an initial, or at CJK stops or a newline.
_NAME_WORD: Final = r"(?:\p{Lu}\.|\p{Lu}[\p{L}\p{M}]*(?:[-’']\p{Lu}[\p{L}\p{M}]*)*)"  # noqa: RUF001
NAMES: Final = regex.compile(
    rf"(?<![\p{{L}}\p{{N}}]){_NAME_WORD}(?:[ \t]+{_NAME_WORD})+(?![\p{{L}}\p{{N}}])"
)
SENTENCES: Final = regex.compile(r"(?<!\b[A-Z])[.!?]\s+|[。！？]+\s*|\n+")  # noqa: RUF001


class AnalyzeFn(Protocol):
    """``storage.analyze``: index tokens of ``text``, duplicates kept (storage SPEC 2.1)."""

    def __call__(self, analyzer_version: str, text: str) -> Envelope[list[str]]: ...


class TermStatsFn(Protocol):
    """``storage.term_stats`` (storage SPEC 2.4)."""

    def __call__(self, req: TermStatsRequest) -> Envelope[TermStats]: ...


class PhraseStatsFn(Protocol):
    """``storage.phrase_stats`` (storage SPEC 4.5; S3 slice P)."""

    def __call__(self, req: PhraseStatsRequest) -> Envelope[PhraseStats]: ...


class PhraseCandidateCountsFn(Protocol):
    """Exact body-postings intersection counts; never consecutive phrase DF."""

    def __call__(self, meta: RequestMeta, phrases: set[str]) -> Envelope[dict[str, int]]: ...


def count_phrase_candidates(meta: RequestMeta, phrases: set[str]) -> Envelope[dict[str, int]]:
    """Bind only the public storage planner, with no sidecar access from strategy."""
    from agent_retrieval.storage import phrase_candidate_counts

    return phrase_candidate_counts(meta, phrases)


@dataclass(frozen=True)
class ExpandDeps:
    """Expansion calls and optional per-phrase admission; tests pass stand-ins."""

    analyze: AnalyzeFn
    term_stats: TermStatsFn
    phrase_stats: PhraseStatsFn
    max_candidates_per_phrase: int | None = None
    phrase_candidate_counts: PhraseCandidateCountsFn = count_phrase_candidates


def expand_terms(req: ExpandTermsRequest) -> Envelope[ExpansionResult]:
    """``expand_terms`` against real storage (contracts SPEC 2.9); tests call the core instead."""
    # Imported here, not at module level, so unit tests of the pure core never load Zvec.
    from agent_retrieval.storage import analyze, phrase_stats, term_stats

    return run_expand_terms(
        req, ExpandDeps(analyze=analyze, term_stats=term_stats, phrase_stats=phrase_stats)
    )


def run_expand_terms(req: ExpandTermsRequest, deps: ExpandDeps) -> Envelope[ExpansionResult]:
    """The pure core: seeds in, scored terms with provenance out (SPEC 4.3)."""
    try:
        return _expand(req, deps)
    except _StorageFailure as failure:
        return _passthrough(failure.result)


def _expand(req: ExpandTermsRequest, deps: ExpandDeps) -> Envelope[ExpansionResult]:
    """Score words first, safely prune, then apply any explicit per-phrase width cap.

    Names have no prefix quota: the old selection ranks all words and names by score, then
    Unicode term. Unknown phrase DF can be as low as one, so that score is a conservative upper
    bound. Ties remain eligible. Width admission is a separate, visible approximation;
    all surviving phrases still share one storage candidate-union scan budget.
    """
    # An empty-terms call pins analyzer_version and N without a separate resolve step.
    probe = _data(deps.term_stats(TermStatsRequest(meta=req.meta, terms=[])))
    version, n_chunks = probe.analyzer_version, probe.n_chunks

    original = set(_tokens(_analyze(deps.analyze, version, req.question)))
    if not req.seeds:
        return Envelope.ok(ExpansionResult(terms=[], analyzer_version=version, n_chunks=n_chunks))

    # Per seed: sentence words (names included) and the context tokens of that sentence.
    seeds: list[_SeedScan] = [_scan_seed(seed, deps.analyze, version) for seed in req.seeds]

    word_terms = {word for scan in seeds for word in scan.words}
    phrase_terms = {term for scan in seeds for term in scan.phrases}
    df = _word_df(deps.term_stats, req.meta, sorted(word_terms | original))
    # context: SAG2 sums the idf of the question words present in a sentence, per sentence.
    question_idf = {word: _idf(n_chunks, df.get(word, 0)) for word in original}
    maximum = seeds_max(req.seeds)
    scoring = [
        _SeedScoring(
            seed,
            scan,
            Counter(scan.words),
            _contexts(scan, question_idf),
            _seed_weight(seed, maximum),
        )
        for seed, scan in zip(req.seeds, seeds, strict=True)
    ]
    word_df = {term: value for term, value in df.items() if term not in phrase_terms}
    best = _score_terms(scoring, word_df, original, n_chunks)
    word_scores = sorted((term.score for term in best.values()), reverse=True)
    cutoff = word_scores[req.limit - 1] if len(word_scores) >= req.limit else -math.inf
    if any(not math.isfinite(item.weight) for item in scoring) or any(
        not math.isfinite(score) for score in word_scores
    ):
        cutoff = -math.inf  # NaN sorting is insertion-sensitive, so no phrase may be pruned.
    eligible = _eligible_phrases(scoring, original, n_chunks, cutoff)
    eligible, coverage = _admit_phrases(req.meta, eligible, deps)
    try:
        phrase_df = _phrase_df(
            deps.phrase_stats, req.meta, eligible, max_candidate_chunks=req.max_candidate_chunks
        )
    except _StorageFailure as failure:
        if coverage is not None:
            # Retain the storage error and its details verbatim, alongside admission diagnostics.
            failure.result = failure.result.model_copy(update={"coverage": coverage})
        raise
    # Preserve the original combined seed/Counter order, including nonfinite sort keys.
    best = _score_terms(scoring, {**word_df, **phrase_df}, original, n_chunks)

    ranked = sorted(best.values(), key=lambda item: (-item.score, item.term))
    result = ExpansionResult(terms=ranked[: req.limit], analyzer_version=version, n_chunks=n_chunks)
    return Envelope.ok(result) if coverage is None else Envelope.partial(result, coverage)


def _admit_phrases(
    meta: RequestMeta, phrases: set[str], deps: ExpandDeps
) -> tuple[set[str], Coverage | None]:
    limit = deps.max_candidates_per_phrase
    if limit is None or not phrases:
        return phrases, None
    counts: dict[str, int] = _data(deps.phrase_candidate_counts(meta, phrases))
    kept = {phrase for phrase in phrases if counts[phrase] <= limit}
    skipped = len(phrases) - len(kept)
    if not skipped:
        return kept, None
    reason = f"phrase_candidate_limit: skipped_phrases={skipped}, "
    reason += f"max_candidates_per_phrase={limit}"
    return kept, Coverage(
        complete=False,
        unit="phrase",
        covered=len(kept),
        total=len(phrases),
        reason=reason,
    )


@dataclass(frozen=True)
class _SeedScoring:
    seed: ExpansionSeed
    scan: _SeedScan
    counts: Counter[str]
    contexts: dict[str, float]
    weight: float


def _eligible_phrases(
    scoring: list[_SeedScoring], original: set[str], n_chunks: int, cutoff: float
) -> set[str]:
    eligible: set[str] = set()
    for item in scoring:
        for term in item.scan.phrases:
            if all(token in original for token in term.split(" ")):
                continue
            # Negative/nonfinite inputs have no monotone positive-score bound; retain them.
            if (
                n_chunks < 1
                or not math.isfinite(cutoff)
                or not math.isfinite(item.weight)
                or item.weight < 0
                or not math.isfinite(item.contexts[term])
                or item.contexts[term] < 0
            ):
                eligible.add(term)
                continue
            unweighted = (
                (1 + math.log(item.counts[term])) * _idf(n_chunks, 1) * (1 + item.contexts[term])
            )
            upper = math.nextafter(unweighted * item.weight, math.inf)
            if upper >= cutoff:
                eligible.add(term)
    return eligible


def _score_terms(
    scoring: list[_SeedScoring], df: dict[str, int], original: set[str], n_chunks: int
) -> dict[str, ExpansionTerm]:
    """Original arithmetic and first-seed tie handling, for the supplied exact DF values."""

    best: dict[str, ExpansionTerm] = {}
    for item in scoring:
        seed, scan, weight = item.seed, item.scan, item.weight
        for term, tf in item.counts.items():
            term_df = df.get(term, 0)
            tokens = term.split(" ")
            if term_df == 0 or all(token in original for token in tokens):
                continue
            context = item.contexts[term]
            idf = _idf(n_chunks, term_df)
            unweighted = (1 + math.log(tf)) * idf * (1 + context)
            candidate = ExpansionTerm(
                term=term,
                kind="name_phrase" if term in scan.phrases else "word",
                tokens=tokens,
                surface=scan.surfaces.get(term),
                score=unweighted * weight,
                unweighted_score=unweighted,
                seed_weight=weight,
                seed_chunk_id=seed.chunk_id,
                seed_score=seed.score,
                tf=tf,
                df=term_df,
                query_context_score=context,
            )
            current = best.get(term)
            if current is None or candidate.score > current.score:
                best[term] = candidate

    return best


def seeds_max(seeds: list[ExpansionSeed]) -> float:
    """SAG2's ``max([0, *(seed scores)])``: the normaliser of the seed weight."""
    return max([0.0, *(seed.score for seed in seeds)])


def _seed_weight(seed: ExpansionSeed, max_score: float) -> float:
    return 0.5 + 0.5 * (seed.score / max_score if max_score > 0 else 0)


@dataclass
class _SeedScan:
    """One seed, flattened: every sentence's words, and the name terms with their surfaces."""

    words: list[str] = field(default_factory=list)  # duplicates kept: they are the tf counts
    sentences: list[tuple[list[str], list[str]]] = field(default_factory=list)
    phrases: set[str] = field(default_factory=set)  # name terms (two or more tokens)
    surfaces: dict[str, str] = field(default_factory=dict)  # name term -> as written


def _scan_seed(seed: ExpansionSeed, analyze: AnalyzeFn, version: str) -> _SeedScan:
    scan = _SeedScan()
    for text in SENTENCES.split(seed.body):
        if not text:
            continue
        matches = list(NAMES.finditer(text))
        ungrouped, end, sentence_names = "", 0, []
        for match in matches:
            tokens = _tokens(_analyze(analyze, version, match.group(0)))
            if not tokens:
                continue
            term = " ".join(tokens)
            # A name the analyzer reduces to one token cannot be a phrase; score it as a word,
            # which carries no surface (contracts: ``surface`` is None for ``kind="word"``).
            if len(tokens) >= 2:
                scan.surfaces.setdefault(term, match.group(0))
                scan.phrases.add(term)
            sentence_names.append(term)
            ungrouped += text[end : match.start()] + " "
            end = match.end()
        remainder = _tokens(_analyze(analyze, version, ungrouped + text[end:]))
        sentence_words = [*remainder, *sentence_names]
        # SAG2 computes the context over the sentence as written, names included.
        context_tokens = _tokens(_analyze(analyze, version, text))
        scan.words.extend(sentence_words)
        scan.sentences.append((sentence_words, context_tokens))
    return scan


def _contexts(scan: _SeedScan, question_idf: dict[str, float]) -> dict[str, float]:
    """Each word's largest sentence context within one seed (SAG2 ``context_scores``)."""
    out: dict[str, float] = {}
    for words, tokens in scan.sentences:
        total = 0.0
        for token in dict.fromkeys(tokens):  # first occurrence order, de-duplicated
            if token in question_idf:
                total += question_idf[token]  # left to right, like SAG2
        for word in words:
            out[word] = max(out.get(word, 0.0), total)
    return out


def _word_df(stats: TermStatsFn, meta: RequestMeta, words: list[str]) -> dict[str, int]:
    if not words:
        return {}
    return dict(_data(stats(TermStatsRequest(meta=meta, terms=words))).df)


def _phrase_df(
    stats: PhraseStatsFn, meta: RequestMeta, phrases: set[str], *, max_candidate_chunks: int | None
) -> dict[str, int]:
    ordered = sorted((term.split(" ") for term in phrases), key=lambda tokens: " ".join(tokens))
    if not ordered:
        return {}
    report = _data(
        stats(
            PhraseStatsRequest(
                meta=meta, phrases=ordered, max_candidate_chunks=max_candidate_chunks
            )
        )
    )
    return {" ".join(tokens): df for tokens, df in zip(ordered, report.df, strict=True)}


def _idf(n_chunks: int, df: int) -> float:
    return math.log(1 + (n_chunks - df + 0.5) / (df + 0.5))


class _StorageFailure(Exception):
    """A storage call returned an error; unwound to the caller's envelope."""

    def __init__(self, result: Envelope[Any]) -> None:
        super().__init__("storage call failed")
        self.result = result


def _data(result: Envelope[Any]) -> Any:
    if result.data is None:
        raise _StorageFailure(result)
    return result.data


def _analyze(analyze: AnalyzeFn, version: str, text: str) -> Envelope[list[str]]:
    return analyze(version, text)


def _tokens(result: Envelope[list[str]]) -> list[str]:
    if result.data is None:
        raise _StorageFailure(result)
    return list(result.data)


def _passthrough(result: Envelope[Any]) -> Envelope[ExpansionResult]:
    error = result.error
    assert error is not None  # a failed call always carries one (Envelope invariant)
    failed: Envelope[ExpansionResult] = Envelope.fail(
        error.code,
        error.message,
        error.step,
        retryable=error.retryable,
        details=error.details,
        trace_ref=result.trace_ref,
        usage=result.usage,
    )
    return failed.model_copy(update={"coverage": result.coverage})


__all__ = [
    "NAMES",
    "SENTENCES",
    "AnalyzeFn",
    "ExpandDeps",
    "PhraseCandidateCountsFn",
    "PhraseStatsFn",
    "TermStatsFn",
    "count_phrase_candidates",
    "expand_terms",
    "run_expand_terms",
]
