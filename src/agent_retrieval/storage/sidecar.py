"""``sidecar.sqlite``: the authoritative term statistics and chunk rows (storage SPEC section 4.4).

Two measurements share one source (I3): ``tf_title``/``tf_heading``/``tf_body`` support both
``term_stats`` (body only, SPEC section 2.4) and the BM25 reference check (index weights 2/2/1,
section 4.3). Document text is not stored: chunks and reads slice the rg files under ``docs/``.

Every call opens its own read-only connection (``mode=ro``); nothing here caches connections or
rows across requests, so a published generation is always read from disk and never from a stale
in-process copy.

The bulk load is deliberately non-durable (:func:`create`); :func:`seal` makes the finished file
durable in one pass, and :func:`check` plus :func:`count_chunks` are what build step 5 reads back
before the generation is allowed to become ``ready``.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from agent_retrieval.contracts import (
    Envelope,
    ErrorCode,
    IndexStatus,
    TermStats,
    TermStatsRequest,
)
from agent_retrieval.storage.analyzer import UnknownAnalyzerVersion, get_analyzer
from agent_retrieval.storage.generation import IndexStore, default_root

SIDECAR_NAME: Final = "sidecar.sqlite"
STEP: Final = "storage.term_stats"

# Column order of the ``chunk`` table, shared by the writer and the row assembler.
CHUNK_COLUMNS: Final = (
    "ord",
    "chunk_id",
    "doc_ord",
    "unit_id",
    "chunk_order",
    "heading_path_json",
    "start_byte",
    "end_byte",
    "title_len",
    "heading_len",
    "body_len",
)

SCHEMA: Final = """
CREATE TABLE meta  (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE doc   (ord INTEGER PRIMARY KEY, doc_id TEXT NOT NULL UNIQUE,
                    text_version TEXT NOT NULL, title TEXT NOT NULL,
                    title_bytes INTEGER NOT NULL, text_bytes INTEGER NOT NULL,
                    source_ref_json TEXT NOT NULL, metadata_json TEXT NOT NULL);
CREATE TABLE unit  (unit_id TEXT PRIMARY KEY, doc_ord INTEGER NOT NULL, parent_id TEXT,
                    unit_order INTEGER NOT NULL, heading_path_json TEXT NOT NULL,
                    ranges_json TEXT NOT NULL, derived INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE chunk (ord INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE,
                    doc_ord INTEGER NOT NULL, unit_id TEXT NOT NULL,
                    chunk_order INTEGER NOT NULL, heading_path_json TEXT NOT NULL,
                    start_byte INTEGER NOT NULL, end_byte INTEGER NOT NULL,
                    title_len INTEGER NOT NULL, heading_len INTEGER NOT NULL,
                    body_len INTEGER NOT NULL);
CREATE INDEX chunk_doc ON chunk(doc_ord, start_byte);
CREATE TABLE tf    (chunk_ord INTEGER NOT NULL, term TEXT NOT NULL,
                    tf_title INTEGER NOT NULL, tf_heading INTEGER NOT NULL,
                    tf_body INTEGER NOT NULL, PRIMARY KEY (chunk_ord, term)) WITHOUT ROWID;
CREATE TABLE term  (term TEXT PRIMARY KEY, df_all INTEGER NOT NULL,
                    df_body INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE doc_meta (doc_ord INTEGER NOT NULL, key TEXT NOT NULL, value_json TEXT NOT NULL,
                       PRIMARY KEY (doc_ord, key)) WITHOUT ROWID;
CREATE TABLE window (ord INTEGER PRIMARY KEY, window_id TEXT NOT NULL UNIQUE,
                     doc_ord INTEGER NOT NULL, first_chunk_ord INTEGER NOT NULL,
                     last_chunk_ord INTEGER NOT NULL, start_byte INTEGER NOT NULL,
                     end_byte INTEGER NOT NULL, policy TEXT NOT NULL,
                     member_unit_ids_json TEXT NOT NULL,
                     UNIQUE (doc_ord, first_chunk_ord, last_chunk_ord));
CREATE TABLE chunk_window (chunk_ord INTEGER PRIMARY KEY, window_ord INTEGER NOT NULL);
CREATE INDEX chunk_window_by_window ON chunk_window(window_ord);
"""

# Built once after the bulk load (SPEC I24), by :func:`finalize`.
LATE_INDEXES: Final = """
CREATE INDEX tf_term ON tf(term, chunk_ord, tf_title, tf_body);
CREATE INDEX doc_meta_kv ON doc_meta(key, value_json);
"""


def create(path: Path) -> sqlite3.Connection:
    """Create an empty sidecar at ``path`` and return its (writable) connection.

    The bulk load runs with the journal and the sync disabled: every commit is an in-place page
    write, and a build that dies half way leaves a file that is never read, because ``ready``
    (and therefore ``current``) comes only after :func:`seal`. The durability of a published
    sidecar is established once, at the end of the build, by :func:`seal`.
    """
    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.executescript(SCHEMA)
    return connection


def seal(connection: sqlite3.Connection) -> None:
    """Make every page of the sidecar durable before the build may flip to ``ready``.

    ``close()`` under ``synchronous=OFF`` does not wait for the pages to reach the disk, so a
    power loss right after ``ready`` could leave a torn file behind a ``ready`` meta. ``VACUUM``
    under ``synchronous=FULL`` rewrites the database and fsyncs it; ``strace`` on a 200-row probe
    showed one ``fsync`` on the database descriptor after the rewrite, which covers the dirty
    pages of the earlier commits too. One full pass is cheaper than making every
    per-document commit durable with ``synchronous=FULL``.
    """
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("VACUUM")


def check(connection: sqlite3.Connection) -> str | None:
    """``None`` when the sidecar passes ``PRAGMA quick_check``, else a description of the flaw.

    Runs inside build step 5 on a read-only reopen, before the build is allowed to become
    ``ready``. It costs one full read of the file and catches a torn or truncated sidecar that
    every later query would otherwise serve without noticing. SQLite reports damage either as
    problem rows or by raising; both are returned as text so the caller has one branch.
    """
    try:
        rows = connection.execute("PRAGMA quick_check").fetchall()
    except sqlite3.Error as exc:
        return f"{type(exc).__name__}: {exc}"
    if rows == [("ok",)]:
        return None
    return "; ".join(str(row[0]) for row in rows[:3])


def count_chunks(connection: sqlite3.Connection) -> int:
    """``n_chunks`` as counted from the ``chunk`` table, not from the meta counter."""
    row = connection.execute("SELECT COUNT(*) FROM chunk").fetchone()
    return int(row[0])


def finalize(connection: sqlite3.Connection) -> None:
    """Build the ``term`` table and the late indexes (SPEC section 4.2 step 4).

    The ``term`` table is one ``GROUP BY`` over ``tf``; ``tf_term`` and ``doc_meta_kv`` are created
    here, after the bulk load, because building a B-tree from sorted data is cheaper than
    maintaining it row by row (I24).

    ``tf`` holds one row per (chunk, term) pair that occurs at least once, so ``COUNT(*)`` is the
    document frequency over all fields and ``SUM(tf_body > 0)`` the body-only one. Aggregating
    here keeps DF out of Python memory.
    """
    connection.execute(
        "INSERT INTO term (term, df_all, df_body) "
        "SELECT term, COUNT(*), COALESCE(SUM(tf_body > 0), 0) FROM tf GROUP BY term"
    )
    connection.executescript(LATE_INDEXES)


def write_meta(connection: sqlite3.Connection, values: dict[str, int]) -> None:
    """Upsert the four summary counters (``n_docs``, ``n_chunks``, ``index_total_len``,
    ``body_total_len``)."""
    connection.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        sorted(values.items()),
    )


@contextmanager
def open_read_only(path: Path) -> Iterator[sqlite3.Connection]:
    """A read-only connection; ``as_uri`` percent-encodes ``?``/``#``/spaces in the path."""
    connection = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)
    try:
        yield connection
    finally:
        connection.close()


def read_meta(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        str(key): int(value) for key, value in connection.execute("SELECT key, value FROM meta")
    }


def df_body(connection: sqlite3.Connection, terms: Sequence[str]) -> dict[str, int]:
    """Body document frequency for each term; a term absent from ``term`` has df 0."""
    wanted = list(dict.fromkeys(terms))
    found: dict[str, int] = {}
    # SQLite's parameter limit is 32766 in current builds; chunk the query to stay well below it.
    for start in range(0, len(wanted), 500):
        part = wanted[start : start + 500]
        placeholders = ",".join("?" * len(part))
        found.update(
            (str(term), int(df))
            for term, df in connection.execute(
                f"SELECT term, df_body FROM term WHERE term IN ({placeholders})", part
            )
        )
    return {term: found.get(term, 0) for term in wanted}


def chunk_ord(
    connection: sqlite3.Connection, chunk_ids: Sequence[str]
) -> tuple[dict[str, int], list[str]]:
    """``(chunk_id -> ord, missing ids)`` for every requested id, first occurrence order."""
    wanted = list(dict.fromkeys(chunk_ids))
    found: dict[str, int] = {}
    for start in range(0, len(wanted), 500):
        part = wanted[start : start + 500]
        placeholders = ",".join("?" * len(part))
        found.update(
            (str(chunk_id), int(ord_))
            for chunk_id, ord_ in connection.execute(
                f"SELECT chunk_id, ord FROM chunk WHERE chunk_id IN ({placeholders})", part
            )
        )
    missing = [chunk_id for chunk_id in wanted if chunk_id not in found]
    return {chunk_id: found[chunk_id] for chunk_id in wanted if chunk_id in found}, missing


def tf_body(
    connection: sqlite3.Connection, ords: Sequence[int], terms: Sequence[str]
) -> dict[int, dict[str, int]]:
    """Body TF per (ord, term); every requested pair appears, with 0 when absent."""
    wanted_terms = list(dict.fromkeys(terms))
    result: dict[int, dict[str, int]] = {
        ord_: {term: 0 for term in wanted_terms} for ord_ in dict.fromkeys(ords)
    }
    if not wanted_terms or not result:
        return result
    ord_list = list(result)
    ord_placeholders = ",".join("?" * len(ord_list))
    term_placeholders = ",".join("?" * len(wanted_terms))
    for ord_, term, count in connection.execute(
        f"SELECT chunk_ord, term, tf_body FROM tf "
        f"WHERE chunk_ord IN ({ord_placeholders}) AND term IN ({term_placeholders})",
        [*ord_list, *wanted_terms],
    ):
        result[int(ord_)][str(term)] = int(count)
    return result


def chunk_body_len(connection: sqlite3.Connection, ords: Sequence[int]) -> dict[int, int]:
    found = dict(
        connection.execute(
            f"SELECT ord, body_len FROM chunk WHERE ord IN ({','.join('?' * len(ords))})",
            list(ords),
        )
    )
    return {ord_: int(found[ord_]) for ord_ in ords}


def term_stats(req: TermStatsRequest) -> Envelope[TermStats]:
    """SPEC section 2.4: body-only N, avgdl, DF, TF and chunk lengths for one generation.

    The analyzer version recorded in ``meta.json`` must be one this build implements
    (``version_conflict`` otherwise, SPEC section 6); ``terms`` are taken verbatim, never
    re-tokenized.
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
    return term_stats_into(store, req)


def term_stats_into(store: IndexStore, req: TermStatsRequest) -> Envelope[TermStats]:
    """``term_stats`` against an explicit store; tests pass ``IndexStore(tmp_path)`` (SPEC §3)."""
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
    if ref.status is not IndexStatus.ready:  # resolve already guarantees this; keep the invariant
        return Envelope.fail(
            ErrorCode.not_ready,
            f"generation {ref.generation!r} is not ready",
            STEP,
            details={"corpus_id": req.meta.corpus_id, "generation": ref.generation},
        )
    try:
        get_analyzer(ref.analyzer_version)
    except UnknownAnalyzerVersion:
        return Envelope.fail(
            ErrorCode.version_conflict,
            f"generation {ref.generation!r} was built with analyzer {ref.analyzer_version!r}, "
            "which this build does not implement",
            STEP,
            details={"analyzer_version": ref.analyzer_version},
        )

    sidecar = store.generation_dir(req.meta.corpus_id, ref.generation) / SIDECAR_NAME
    try:
        with open_read_only(sidecar) as connection:
            meta = read_meta(connection)
            ords, missing = chunk_ord(connection, req.chunk_ids)
            if missing:
                return Envelope.fail(
                    ErrorCode.not_found,
                    f"chunk {missing[0]!r} does not exist in generation {ref.generation!r}",
                    STEP,
                    details={"generation": ref.generation, "chunk_id": missing[0]},
                )
            df = df_body(connection, req.terms)
            tf = tf_body(connection, list(ords.values()), req.terms)
            lengths = chunk_body_len(connection, list(ords.values())) if ords else {}
    except sqlite3.Error as exc:
        return Envelope.fail(
            ErrorCode.upstream_error,
            f"sidecar read failed: {type(exc).__name__}: {exc}",
            STEP,
            details={"generation": ref.generation},
        )
    except (OSError, ValidationError) as exc:
        return Envelope.fail(
            ErrorCode.internal_error,
            f"sidecar is not readable as built: {type(exc).__name__}: {exc}",
            STEP,
            details={"generation": ref.generation},
        )

    n_chunks = meta.get("n_chunks", 0)
    body_total = meta.get("body_total_len", 0)
    stats = TermStats(
        index_ref=ref.generation,
        analyzer_version=ref.analyzer_version,
        n_chunks=n_chunks,
        avg_chunk_len=(body_total / n_chunks) if n_chunks else 0.0,
        df=df,
        tf={chunk_id: tf[ord_] for chunk_id, ord_ in ords.items()},
        chunk_len={chunk_id: lengths[ord_] for chunk_id, ord_ in ords.items()},
    )
    return Envelope.ok(stats)


__all__ = [
    "CHUNK_COLUMNS",
    "LATE_INDEXES",
    "SCHEMA",
    "check",
    "chunk_body_len",
    "chunk_ord",
    "count_chunks",
    "create",
    "df_body",
    "finalize",
    "open_read_only",
    "read_meta",
    "seal",
    "term_stats",
    "term_stats_into",
    "tf_body",
    "write_meta",
]
