"""Phrase matching on the analyzer token stream, and ``phrase_stats`` (storage SPEC 2.8, 8.8).

A phrase is a run of analyzer tokens that must occur *consecutively* in a token stream. Matching
runs on the analyzer's output, never on raw text: the analyzer splits and expands tokens in ways
a regex cannot reproduce (``Jean-Luc`` indexes as ``jean, luc, jean-luc``; ``Zoë`` as
``zo, ë``). This is deliberately a subset of SAG2's FTS5 semantics (stage-s3 4.5): ``Luc
Picard`` does not match ``Jean-Luc Picard`` because ``jean-luc`` sits between the two tokens.

The condition engine (``PhraseCond``, chunk scope, optional title stream) and ``phrase_stats``
(body only) share this module. Candidates come from the ``tf`` index -- a chunk can hold the
phrase only if it holds every token -- and are then re-read from the ``docs/`` files and
re-analyzed. ``phrase_stats`` reads and analyzes the candidate union once per request, sharing
each stream across its nominated phrases. Its optional candidate-chunk cap rejects the whole
request before body reads or analysis. There is no stored positional index or persistent token
cache (SPEC I33-I35).
"""

from __future__ import annotations

import bisect
import sqlite3
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final

from pydantic import ValidationError

from agent_retrieval.contracts import (
    Envelope,
    ErrorCode,
    PhraseStats,
    PhraseStatsRequest,
    RequestMeta,
)
from agent_retrieval.storage.analyzer import (
    AnalyzerOutputError,
    UnknownAnalyzerVersion,
    get_analyzer,
)
from agent_retrieval.storage.generation import IndexStore, default_root, document_path
from agent_retrieval.storage.sidecar import SIDECAR_NAME, open_read_only, read_meta

STEP: Final = "storage.phrase_stats"
_CANDIDATES_STEP: Final = "storage.phrase_candidates"
_SQL_BATCH: Final = 500

# ``tf_term(term, chunk_ord, tf_title, tf_body)`` is covering, so this never looks up the table.
_BODY_PRESENCE_SQL: Final = (
    "SELECT chunk_ord FROM tf WHERE term = ? AND tf_body > 0 ORDER BY chunk_ord"
)


class PhraseError(Exception):
    """A generation that cannot be read as built while matching a phrase."""


@dataclass(frozen=True)
class ChunkSlice:
    """One chunk's body range plus what is needed to read it (SPEC 4.4)."""

    ordinal: int
    doc_ord: int
    title: str
    title_bytes: int
    start: int  # relative to ``Document.text``
    end: int


def contains_phrase(stream: Sequence[str], phrase: Sequence[str]) -> bool:
    """Whether ``phrase`` occurs as consecutive tokens of ``stream`` (order matters)."""
    width = len(phrase)
    if width == 0 or width > len(stream):
        return False
    target = list(phrase)
    for index in range(len(stream) - width + 1):
        if stream[index] == target[0] and list(stream[index : index + width]) == target:
            return True
    return False


def intersect_sorted(lists: Sequence[Sequence[int]]) -> list[int]:
    """Ascending values present in every list; inputs are ascending and duplicate-free."""
    if not lists:
        return []
    ordered = sorted(lists, key=len)
    base, others = ordered[0], ordered[1:]
    if not others:
        return [int(value) for value in base]
    return [int(value) for value in base if all(_holds(other, value) for other in others)]


def _holds(values: Sequence[int], target: int) -> bool:
    index = bisect.bisect_left(values, target)
    return index < len(values) and values[index] == target


def body_ords(connection: sqlite3.Connection, term: str) -> array[int]:
    """Chunk ``ord`` values whose body holds ``term``, ascending (``phrase_stats`` is body-only)."""
    return array("q", (int(row[0]) for row in connection.execute(_BODY_PRESENCE_SQL, (term,))))


def chunk_slices(connection: sqlite3.Connection, ords: Sequence[int]) -> list[ChunkSlice]:
    """The body range, document and title of every requested chunk, in ``ord`` order."""
    wanted = sorted(set(int(ordinal) for ordinal in ords))
    found: dict[int, ChunkSlice] = {}
    for start in range(0, len(wanted), _SQL_BATCH):
        part = wanted[start : start + _SQL_BATCH]
        marks = ",".join("?" * len(part))
        for ordinal, doc_ord, title, title_bytes, lo, hi in connection.execute(
            "SELECT c.ord, c.doc_ord, d.title, d.title_bytes, c.start_byte, c.end_byte "
            f"FROM chunk c JOIN doc d ON d.ord = c.doc_ord WHERE c.ord IN ({marks})",
            part,
        ):
            found[int(ordinal)] = ChunkSlice(
                ordinal=int(ordinal),
                doc_ord=int(doc_ord),
                title=str(title),
                title_bytes=int(title_bytes),
                start=int(lo),
                end=int(hi),
            )
    missing = [ordinal for ordinal in wanted if ordinal not in found]
    if missing:
        raise PhraseError(f"chunk {missing[0]} has tf rows but no chunk row")
    return [found[ordinal] for ordinal in wanted]


def read_bodies(
    generation_dir: Path, slices: Sequence[ChunkSlice]
) -> Iterator[tuple[ChunkSlice, str]]:
    """``(slice, body text)`` for every slice; each document file is opened once (SPEC 4.5).

    Only one document file is open at a time: the previous handle is closed as soon as the next
    document starts. Slices arrive grouped by ``doc_ord`` (the caller sorts by ``(doc_ord,
    ordinal)`` and the ``ord`` numbering is document-contiguous), so this is still one open per
    document -- the wall the review found was ``ExitStack`` keeping every handle alive until the
    generator ended, which fails on a corpus with more documents than the process's
    ``RLIMIT_NOFILE``.
    """
    ordered = sorted(slices, key=lambda item: (item.doc_ord, item.ordinal))
    current: int | None = None
    handle: BinaryIO | None = None
    try:
        for item in ordered:
            if item.doc_ord != current:
                if handle is not None:
                    handle.close()
                # Closed when the next document starts (or in ``finally``); a with-block
                # per document would say the same but not that only one is alive.
                handle = open(document_path(generation_dir, item.doc_ord), "rb")  # noqa: SIM115
                current = item.doc_ord
            assert handle is not None
            handle.seek(item.title_bytes + 1 + item.start)
            length = item.end - item.start
            data = handle.read(length)
            if len(data) != length:
                raise PhraseError(
                    f"document {item.doc_ord} is shorter than the sidecar records "
                    f"at chunk {item.ordinal}"
                )
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise PhraseError(f"chunk {item.ordinal} is not valid UTF-8: {exc}") from exc
            yield item, text
    finally:
        if handle is not None:
            handle.close()


def phrase_stats(req: PhraseStatsRequest) -> Envelope[PhraseStats]:
    """SPEC 2.8: body-only document frequency per phrase, in request order.

    ``terms``-style: the analyzer version recorded in ``meta.json`` must be one this build
    implements (``version_conflict`` otherwise); the phrases are analyzer tokens already and are
    never re-tokenized. A finite ``max_candidate_chunks`` limits the unique union of body
    candidates across all phrases; exceeding it returns ``budget_exhausted`` without body reads
    or partial DF results. Error ``details.phrase_count`` is the number of input phrases,
    including duplicates; the candidate union itself is always deduplicated.
    """
    try:
        store = IndexStore(default_root())
    except Exception:  # every settings failure must stay in an Envelope
        return Envelope.fail(
            ErrorCode.internal_error,
            "storage root is not usable; check AR_VAR_DIR (config error)",
            STEP,
            details={"corpus_id": req.meta.corpus_id, "kind": "config"},
        )
    return phrase_stats_into(store, req)


def phrase_stats_into(store: IndexStore, req: PhraseStatsRequest) -> Envelope[PhraseStats]:
    """``phrase_stats`` against an explicit store; tests pass ``IndexStore(tmp_path)`` (SPEC 3)."""
    resolved = store.resolve(req.meta.corpus_id, req.meta.index_ref)
    if resolved.status.value == "error":
        assert resolved.error is not None
        return Envelope.fail(
            resolved.error.code,
            resolved.error.message,
            STEP,
            details=resolved.error.details,
        )
    assert resolved.data is not None
    ref = resolved.data
    generation_dir = store.generation_dir(req.meta.corpus_id, ref.generation)
    try:
        analyzer = get_analyzer(ref.analyzer_version)
    except UnknownAnalyzerVersion:
        return Envelope.fail(
            ErrorCode.version_conflict,
            f"generation {ref.generation!r} was built with analyzer {ref.analyzer_version!r}, "
            "which this build does not implement",
            STEP,
            details={"analyzer_version": ref.analyzer_version},
        )

    try:
        with open_read_only(generation_dir / SIDECAR_NAME) as connection:
            meta = read_meta(connection)
            phrases = list(dict.fromkeys(tuple(phrase) for phrase in req.phrases))
            limit = req.max_candidate_chunks
            if limit is not None:
                # Count the exact union before allocating phrase/chunk memberships. Even a
                # zero cap must not first materialize O(phrase_count * chunk_count) references.
                candidate_chunks = _candidate_chunk_count(connection, phrases)
                if candidate_chunks > limit:
                    return Envelope.fail(
                        ErrorCode.budget_exhausted,
                        f"phrase statistics require {candidate_chunks} candidate chunks for "
                        f"{len(req.phrases)} phrases, exceeding max_candidate_chunks={limit}",
                        STEP,
                        details={
                            "kind": "phrase_candidate_limit",
                            "candidate_chunks": candidate_chunks,
                            "phrase_count": len(req.phrases),
                            "max_candidate_chunks": limit,
                        },
                    )
            candidates = _phrase_candidates(connection, phrases)
            counts = dict.fromkeys(phrases, 0)
            if candidates:
                slices = chunk_slices(connection, list(candidates))
                for item, body in read_bodies(generation_dir, slices):
                    stream = analyzer.tokens(body)
                    for phrase in candidates[item.ordinal]:
                        if contains_phrase(stream, phrase):
                            counts[phrase] += 1
            df = [counts[tuple(phrase)] for phrase in req.phrases]
    except sqlite3.Error as exc:
        return Envelope.fail(
            ErrorCode.upstream_error,
            f"sidecar read failed: {type(exc).__name__}: {exc}",
            STEP,
            details={"generation": ref.generation},
        )
    except (AnalyzerOutputError, PhraseError, OSError, ValidationError) as exc:
        return Envelope.fail(
            ErrorCode.internal_error,
            f"generation is not readable as built: {type(exc).__name__}: {exc}",
            STEP,
            details={"generation": ref.generation},
        )

    return Envelope.ok(
        PhraseStats(
            index_ref=ref.generation,
            analyzer_version=ref.analyzer_version,
            n_chunks=meta.get("n_chunks", 0),
            df=df,
        )
    )


def phrase_candidate_counts(meta: RequestMeta, phrases: set[str]) -> Envelope[dict[str, int]]:
    """Exact per-phrase body candidate counts, without reading or analyzing any bodies.

    This is an admission-planning seam for strategy, not phrase DF: token order and
    multiplicity are checked only by ``phrase_stats`` after admission.
    """
    try:
        store = IndexStore(default_root())
    except Exception:
        return Envelope.fail(
            ErrorCode.internal_error,
            "storage root is not usable; check AR_VAR_DIR (config error)",
            _CANDIDATES_STEP,
            details={"corpus_id": meta.corpus_id, "kind": "config"},
        )
    return phrase_candidate_counts_into(store, meta, phrases)


def phrase_candidate_counts_into(
    store: IndexStore, meta: RequestMeta, phrases: set[str]
) -> Envelope[dict[str, int]]:
    """The explicit-store variant; reuse the same candidate predicate as ``phrase_stats``."""
    resolved = store.resolve(meta.corpus_id, meta.index_ref)
    if resolved.data is None:
        assert resolved.error is not None
        return Envelope.fail(
            resolved.error.code,
            resolved.error.message,
            _CANDIDATES_STEP,
            details=resolved.error.details,
        )
    generation = resolved.data.generation
    directory = store.generation_dir(meta.corpus_id, generation)
    try:
        with open_read_only(directory / SIDECAR_NAME) as connection:
            counts = {
                phrase: len(_body_candidates(connection, tuple(phrase.split(" "))))
                for phrase in sorted(phrases)
            }
    except sqlite3.Error as exc:
        return Envelope.fail(
            ErrorCode.upstream_error,
            f"sidecar read failed: {type(exc).__name__}: {exc}",
            _CANDIDATES_STEP,
            details={"generation": generation},
        )
    except OSError as exc:
        return Envelope.fail(
            ErrorCode.internal_error,
            f"generation is not readable as built: {type(exc).__name__}: {exc}",
            _CANDIDATES_STEP,
            details={"generation": generation},
        )
    return Envelope.ok(counts)


def _body_candidates(connection: sqlite3.Connection, phrase: tuple[str, ...]) -> list[int]:
    """Intersect one token posting at a time; retain no request-wide posting cache."""
    candidates: list[int] | None = None
    for term in dict.fromkeys(phrase):
        found = body_ords(connection, term)
        if not found:
            return []
        # Token multiplicity is checked by contains_phrase, not by the presence intersection.
        candidates = list(found) if candidates is None else intersect_sorted([candidates, found])
        if not candidates:
            return []
    return candidates or []


def _candidate_chunk_count(
    connection: sqlite3.Connection, phrases: Sequence[tuple[str, ...]]
) -> int:
    """Exact union size using O(chunk_count + request size) temporary memory."""
    candidates: set[int] = set()
    for phrase in phrases:
        candidates.update(_body_candidates(connection, phrase))
    return len(candidates)


def _phrase_candidates(
    connection: sqlite3.Connection, phrases: Sequence[tuple[str, ...]]
) -> dict[int, list[tuple[str, ...]]]:
    """Map body candidates to their phrases after any finite budget precheck passes."""
    candidates: dict[int, list[tuple[str, ...]]] = {}
    for phrase in phrases:
        for ordinal in _body_candidates(connection, phrase):
            candidates.setdefault(ordinal, []).append(phrase)
    return candidates


__all__ = [
    "ChunkSlice",
    "PhraseError",
    "body_ords",
    "chunk_slices",
    "contains_phrase",
    "intersect_sorted",
    "phrase_candidate_counts",
    "phrase_candidate_counts_into",
    "phrase_stats",
    "phrase_stats_into",
    "read_bodies",
]
