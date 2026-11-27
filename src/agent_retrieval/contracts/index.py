"""Index, atomic query, term statistics, and read types (contracts SPEC section 2.5)."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from agent_retrieval.contracts.common import ContractModel, JsonScalar, RequestMeta
from agent_retrieval.contracts.condition import (
    Condition,
    ConditionReport,
    check_phrase_tokens,
)
from agent_retrieval.contracts.corpus import Chunk, SourceRange
from agent_retrieval.contracts.entities import MapExpr
from agent_retrieval.contracts.errors import Coverage, IndexStatus

Route = Literal["bm25", "literal", "regex"]
# S4: routes an Evidence may carry. "map" and "map_fill" come from strategy's MapExpr (a BM25
# rerank inside the map pool, and the raw BM25 fill), never from storage, so Hit keeps ``Route``.
EvidenceRoute = Literal["bm25", "literal", "regex", "map", "map_fill"]
_SCORED_ROUTES: frozenset[str] = frozenset({"bm25", "map", "map_fill"})


def check_route_score(route: EvidenceRoute, raw_score: float | None) -> None:
    """Invariant 8: bm25-ranked routes carry a raw score; pattern routes never do."""
    if route in _SCORED_ROUTES and raw_score is None:
        raise ValueError(f"raw_score is required for route {route!r}")
    if route not in _SCORED_ROUTES and raw_score is not None:
        raise ValueError(f"raw_score must be None for route {route!r}")


class IndexRef(ContractModel):
    corpus_id: str
    generation: str
    status: IndexStatus
    analyzer_version: str
    chunk_recipe: str
    doc_count: int
    chunk_count: int
    coverage: Coverage  # reduced corpus: complete=False, reason="reduced"
    created_at: datetime


class Bm25Expr(ContractModel):
    kind: Literal["bm25"] = "bm25"
    text: str  # free text, tokenized by the index's own analyzer
    operator: Literal["or", "and"] = "or"


class PatternExpr(ContractModel):
    kind: Literal["pattern"] = "pattern"
    pattern: str
    mode: Literal["literal", "regex"]  # regex dialect: Rust regex (rg default engine)
    case_sensitive: bool = False


# S4: MapExpr is executed by strategy only; storage answers it with ``unsupported``.
QueryExpr = Annotated[Bm25Expr | PatternExpr | MapExpr, Field(discriminator="kind")]


class IndexQuery(ContractModel):
    meta: RequestMeta
    expr: QueryExpr
    top_k: int  # bm25: 1..100000; pattern: hit cap (range checked by storage)
    scope_doc_ids: list[str] | None = (
        None  # S4 slice M: <= 5,000 doc_ids, bm25 over their chunks; until then unsupported
    )
    conditions: list[Condition] = []  # S2: ANDed; filter first, then rank within the survivors


class MatchSpan(ContractModel):
    field: Literal["title", "body"]
    range: SourceRange  # relative to the UTF-8 encoding of title or text
    text: str


class Hit(ContractModel):
    chunk: Chunk
    route: Route
    rank: int  # rank within this route, from 1
    raw_score: float | None  # bm25 raw score; None for pattern routes (enumeration order only)
    matched_terms: list[str] = []  # bm25: query terms present in the chunk (analyzer output)
    matches: list[MatchSpan] = []  # pattern: actual match positions
    window_id: str | None = None  # S2: set only when a window-scope condition was evaluated

    @model_validator(mode="after")
    def _route_score_consistent(self) -> Self:
        check_route_score(self.route, self.raw_score)
        return self


class IndexQueryResult(ContractModel):
    index_ref: str  # generation actually used
    hits: list[Hit]
    analyzed_terms: list[str]  # bm25: terms sent to the index; pattern: empty
    total_matched: int | None  # total match count when known
    truncated: bool  # True when cut by top_k or a cap
    conditions: ConditionReport | None = None  # S2: set when IndexQuery.conditions was non-empty


class TermStatsRequest(ContractModel):
    meta: RequestMeta
    terms: list[str]  # already analyzed
    chunk_ids: list[str] = []  # chunks whose TF is needed


class TermStats(ContractModel):
    index_ref: str
    analyzer_version: str
    n_chunks: int  # N
    avg_chunk_len: float  # mean length in terms
    df: dict[str, int]
    tf: dict[str, dict[str, int]]  # chunk_id -> term -> tf
    chunk_len: dict[str, int]  # chunk_id -> length in terms


class PhraseStatsRequest(ContractModel):
    meta: RequestMeta
    phrases: list[list[str]]  # analyzer tokens per phrase, in stream order; each at least 2
    max_candidate_chunks: int | None = Field(default=None, ge=0)  # unique body-candidate cap

    @field_validator("phrases")
    @classmethod
    def _each_phrase_is_valid(cls, value: list[list[str]]) -> list[list[str]]:
        for phrase in value:
            check_phrase_tokens(phrase)
        return value


class PhraseStats(ContractModel):
    """Body-only document frequency per phrase; ``df`` has the request's length and order."""

    index_ref: str
    analyzer_version: str
    n_chunks: int = Field(ge=0)  # N
    df: list[int]  # chunks whose body holds the phrase; 0 <= df[i] <= n_chunks

    @model_validator(mode="after")
    def _df_within_n(self) -> Self:
        for value in self.df:
            if not 0 <= value <= self.n_chunks:
                raise ValueError(f"df value {value} is outside 0..n_chunks ({self.n_chunks})")
        return self


class ReadRef(ContractModel):
    kind: Literal["doc", "unit", "chunk", "window"]  # window: id is a window_id (S2)
    id: str
    doc_id: str
    text_version: str


class ReadRequest(ContractModel):
    meta: RequestMeta
    ref: ReadRef
    range: SourceRange | None = None  # sub-range inside the referenced object
    max_bytes: int | None = None  # truncate beyond this; result is partial with coverage


class ReadResult(ContractModel):
    ref: ReadRef
    title: str
    heading_path: list[str]
    text: str
    # range actually returned (after truncation), relative to Document.text
    source_range: SourceRange
    metadata: dict[str, JsonScalar] = {}
    window_id: str | None = None  # S2: chunk reads (storage_format 2): its primary window


__all__ = [
    "Bm25Expr",
    "EvidenceRoute",
    "Hit",
    "IndexQuery",
    "IndexQueryResult",
    "IndexRef",
    "MatchSpan",
    "PatternExpr",
    "PhraseStats",
    "PhraseStatsRequest",
    "QueryExpr",
    "ReadRef",
    "ReadRequest",
    "ReadResult",
    "Route",
    "TermStats",
    "TermStatsRequest",
    "check_route_score",
]
