"""The Zvec FTS collection: create, insert, verify, query (storage SPEC section 4.3).

Only this module imports ``zvec`` (SPEC section 1). The collection has a single ``text`` field
(I1): title tokens x2, heading tokens x2, body tokens x1, so Zvec's BM25 sees SAG2's 2/2/1
weighting without a second field. The primary key is ``str(ord)`` (I2) and the ``chunk_id``
lives only in the sidecar.

Zvec's Python SDK has no tokenizer or term-statistics interface (X2, D8); everything textual is
already tokenized by the analyzer before it reaches here, and the whitespace tokenizer just
splits on ASCII whitespace again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import zvec

INDEX_FIELD: Final = "text"
ORD_FIELD: Final = "chunk_ord"  # S2.A1 (I19): INT64, inverted index, value == pk
COLLECTION_NAME: Final = "chunks_fts"
SPARSE_FIELD: Final = "sparse_vec"
SPARSE_COLLECTION_NAME: Final = "chunks_sparse"
MAX_TOPK: Final = 100_000
INSERT_BATCH: Final = 1024  # Zvec rejects more than 1024 documents in one write (PZ2)


class ZvecError(RuntimeError):
    """A Zvec operation failed; the message is Zvec's own, for ``upstream_error``."""


@dataclass(frozen=True)
class ZvecHit:
    pk: int  # the chunk ``ord``
    score: float


def _check_statuses(statuses: object, count: int) -> None:
    """Every element of a batch insert must be OK (SPEC section 4.2 step 3)."""
    if not isinstance(statuses, list) or len(statuses) != count:
        raise ZvecError(f"insert returned {type(statuses).__name__}, expected {count} Statuses")
    for index, status in enumerate(statuses):
        if not status.ok():
            raise ZvecError(f"insert failed for document #{index}: {status.message()}")


def create(path: Path) -> zvec.Collection:
    """Create the collection at ``path`` and open it for writing."""
    schema = zvec.CollectionSchema(
        name=COLLECTION_NAME,
        fields=[
            zvec.FieldSchema(
                INDEX_FIELD,
                zvec.DataType.STRING,
                nullable=False,
                index_param=zvec.FtsIndexParam(tokenizer_name="whitespace", filters=["lowercase"]),
            ),
            # The pk is a string and cannot be filtered on; S2's push-down filter
            # (``chunk_ord in (...)``) needs this same-valued scalar field (SPEC I19).
            zvec.FieldSchema(
                ORD_FIELD,
                zvec.DataType.INT64,
                nullable=False,
                index_param=zvec.InvertIndexParam(),
            ),
        ],
    )
    try:
        return zvec.create_and_open(
            path=str(path),
            schema=schema,
            option=zvec.CollectionOption(read_only=False, enable_mmap=True),
        )
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"create_and_open failed: {exc}") from exc


def index_text(
    title_tokens: Sequence[str], heading_tokens: Sequence[str], body_tokens: Sequence[str]
) -> str:
    """The ``text`` field of one chunk (SPEC section 4.3, I1).

    Whole token sequences are repeated (``t1 t2 t1 t2``), not individual words, so a phrase
    query keeps its word order. The caller keeps the token lists for the sidecar ``tf`` rows, so
    tokenization happens once per field.
    """
    return " ".join((*title_tokens, *title_tokens, *heading_tokens, *heading_tokens, *body_tokens))


def insert_batch(collection: zvec.Collection, batch: Sequence[tuple[int, str]]) -> None:
    """Insert ``(ord, text)`` pairs; callers keep ``len(batch) <= INSERT_BATCH``."""
    if not batch:
        return
    documents = [
        zvec.Doc(id=str(ord_), fields={INDEX_FIELD: text, ORD_FIELD: ord_}) for ord_, text in batch
    ]
    try:
        statuses = collection.insert(documents)
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"insert raised: {exc}") from exc
    _check_statuses(statuses, len(documents))


def flush_optimize_close(collection: zvec.Collection) -> None:
    """Seal the written segments into one persistent segment, then release the write handle.

    The write handle must be closed before publishing: another process's read-only open fails
    with ``Can't lock read-only collection`` while it is held (PZ7, SPEC section 4.2 step 4).
    ``optimize()`` makes a single segment, which is what makes N, DF and avgdl comparable
    across every document in the generation.
    """
    try:
        collection.flush()
        collection.optimize()
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"flush/optimize failed: {exc}") from exc
    finally:
        collection.close()


def open_read_only(path: Path) -> zvec.Collection:
    """Reopen a closed collection read-only (verification and queries)."""
    try:
        return zvec.open(str(path), zvec.CollectionOption(read_only=True))
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"open failed: {exc}") from exc


def doc_count(collection: zvec.Collection) -> int:
    try:
        return int(collection.stats.doc_count)
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"stats failed: {exc}") from exc


def query(
    collection: zvec.Collection,
    terms: Sequence[str],
    *,
    operator: str,
    topk: int,
    filter: str | None = None,
) -> list[ZvecHit]:
    """One ``match_string`` query over distinct ``terms``; hits are Zvec's order and scores.

    ``filter`` is a Zvec boolean expression over the scalar fields (S2: ``chunk_ord in (...)``,
    SPEC I19). It narrows the candidates before ranking and leaves BM25 scores untouched: N, DF
    and avgdl are still the whole generation's (stage-s2 section 1).
    """
    if not terms:
        return []
    if topk < 1 or topk > MAX_TOPK:
        raise ZvecError(f"topk {topk} is outside 1..{MAX_TOPK}")
    try:
        results = collection.query(
            queries=zvec.Query(
                INDEX_FIELD,
                fts=zvec.Fts(match_string=" ".join(terms)),
                param=zvec.FtsQueryParam(default_operator=operator),
            ),
            topk=topk,
            filter=filter,
            output_fields=[],
        )
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"query failed: {exc}") from exc
    hits: list[ZvecHit] = []
    for doc in results:
        if doc.score is None:
            raise ZvecError(f"query returned document {doc.id!r} without a score")
        hits.append(ZvecHit(pk=int(doc.id), score=float(doc.score)))
    return hits


def create_sparse(path: Path) -> zvec.Collection:
    """Create the neural sparse vector collection at ``path`` and open it for writing."""
    schema = zvec.CollectionSchema(
        name=SPARSE_COLLECTION_NAME,
        fields=[
            zvec.FieldSchema(
                ORD_FIELD,
                zvec.DataType.INT64,
                nullable=False,
                index_param=zvec.InvertIndexParam(),
            ),
        ],
        vectors=[
            zvec.VectorSchema(
                SPARSE_FIELD,
                zvec.DataType.SPARSE_VECTOR_FP32,
                index_param=zvec.FlatIndexParam(metric_type=zvec.MetricType.IP),
            ),
        ],
    )
    try:
        return zvec.create_and_open(
            path=str(path),
            schema=schema,
            option=zvec.CollectionOption(read_only=False, enable_mmap=True),
        )
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"create_and_open sparse failed: {exc}") from exc


def insert_sparse_batch(
    collection: zvec.Collection,
    batch: Sequence[tuple[int, dict[int, float]]],
) -> None:
    """Insert ``(ord, sparse_vec_dict)`` pairs; callers keep ``len(batch) <= INSERT_BATCH``."""
    if not batch:
        return
    documents = [
        zvec.Doc(id=str(ord_), fields={ORD_FIELD: ord_}, vectors={SPARSE_FIELD: vec})
        for ord_, vec in batch
    ]
    try:
        statuses = collection.insert(documents)
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"insert_sparse raised: {exc}") from exc
    _check_statuses(statuses, len(documents))


def query_sparse(
    collection: zvec.Collection,
    query_vec: dict[int, float],
    *,
    topk: int,
    filter: str | None = None,
) -> list[ZvecHit]:
    """Query a sparse IP collection with ``{term_id: weight}`` and optional chunk_ord filter."""
    if not query_vec:
        return []
    if topk < 1 or topk > MAX_TOPK:
        raise ZvecError(f"topk {topk} is outside 1..{MAX_TOPK}")
    try:
        results = collection.query(
            queries=zvec.Query(SPARSE_FIELD, vector=query_vec),
            topk=topk,
            filter=filter,
            output_fields=[],
        )
    except (ValueError, RuntimeError) as exc:
        raise ZvecError(f"sparse query failed: {exc}") from exc
    hits: list[ZvecHit] = []
    for doc in results:
        if doc.score is None:
            raise ZvecError(f"sparse query returned document {doc.id!r} without a score")
        hits.append(ZvecHit(pk=int(doc.id), score=float(doc.score)))
    return hits


__all__ = [
    "COLLECTION_NAME",
    "INDEX_FIELD",
    "INSERT_BATCH",
    "MAX_TOPK",
    "ORD_FIELD",
    "SPARSE_COLLECTION_NAME",
    "SPARSE_FIELD",
    "ZvecError",
    "ZvecHit",
    "create",
    "create_sparse",
    "doc_count",
    "flush_optimize_close",
    "index_text",
    "insert_batch",
    "insert_sparse_batch",
    "open_read_only",
    "query",
    "query_sparse",
]
