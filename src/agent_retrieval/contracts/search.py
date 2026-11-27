"""Search types (contracts SPEC section 2.6)."""

from typing import Literal, Self

from pydantic import Field, model_validator

from agent_retrieval.contracts.chain import SearchCutoff
from agent_retrieval.contracts.common import (
    Budget,
    ContractModel,
    RequestMeta,
)
from agent_retrieval.contracts.condition import Condition, ConditionReport
from agent_retrieval.contracts.corpus import Document, SourceRange, SourceRef
from agent_retrieval.contracts.entities import MapBuildTrace
from agent_retrieval.contracts.errors import ResultStatus
from agent_retrieval.contracts.index import (
    EvidenceRoute,
    MatchSpan,
    QueryExpr,
    ReadRef,
    check_route_score,
)
from agent_retrieval.contracts.judge import Judgment


class QueryPlan(ContractModel):
    expressions: list[QueryExpr]  # exactly 1, else unsupported (checked by strategy; S3 merges)
    conditions: list[Condition] = []  # ANDed; may only narrow the caller's filters


class SearchRequest(ContractModel):
    meta: RequestMeta
    mode: Literal["bm25", "keyword", "sparse", "dense", "hybrid"] = "bm25"
    q: str  # the original question Q, always kept
    qi: str | None = None  # sub-question; must be None until S5
    plan: QueryPlan | None = None  # None means expressions=[Bm25Expr(text=q)]
    filters: list[Condition] | None = None  # the caller's hard scope: ANDed, never widened
    top_k: int = Field(default=10, ge=1, le=100)
    budget: Budget = Field(default_factory=Budget)
    cutoff: SearchCutoff = Field(default_factory=SearchCutoff)
    # S3. Which retrieval strategy runs. Which fields a non-default strategy accepts (q, filters,
    # top_k, budget.max_candidates) is checked by strategy, not here (contracts SPEC C24).
    strategy: Literal["search-v0", "sag2-h0", "sag2-h1", "rerank-matched"] = "search-v0"


class RouteScore(ContractModel):
    route: EvidenceRoute
    rank: int
    raw_score: float | None

    @model_validator(mode="after")
    def _route_score_consistent(self) -> Self:
        check_route_score(self.route, self.raw_score)
        return self


class Evidence(ContractModel):
    chunk_id: str
    doc_id: str
    text_version: str
    unit_id: str
    title: str
    heading_path: list[str]
    preview: str  # length-capped excerpt; the cap is set by the query-strategy SPEC
    source_ref: SourceRef
    source_ranges: list[SourceRange]
    routes: list[RouteScore]  # docs/01 "retrieval_routes"
    matched_terms: list[str] = []
    matches: list[MatchSpan] = []
    window_ref: str | None = None  # S2: the hit's window_id when a window-scope condition ran
    read_ref: ReadRef
    judgment: Judgment | None = None  # S3: the Jev judgment, set by the Jev strategies


class ExecutedExpr(ContractModel):
    expr: QueryExpr
    analyzed_terms: list[str] = []
    candidate_count: int  # candidates the backend returned, before the cut to top_k
    truncated: bool


class ExpansionSeed(ContractModel):
    chunk_id: str
    body: str  # the chunk body (not the title), as read
    score: float  # the seed's relevance score (Jev score in S3)


class ExpandTermsRequest(ContractModel):
    meta: RequestMeta
    question: str  # the original question Q
    seeds: list[ExpansionSeed]
    limit: int = Field(default=20, ge=1)  # terms returned
    max_candidate_chunks: int | None = Field(default=None, ge=0)  # explicit phrase-analysis budget


class ExpansionTerm(ContractModel):
    term: str  # word: the analyzer token; name_phrase: " ".join(tokens)
    kind: Literal["word", "name_phrase"]
    tokens: list[str]  # analyzer tokens: one for a word, at least two for a name_phrase
    surface: str | None  # name_phrase: the name as written in the seed; word: None
    score: float
    unweighted_score: float  # score before the seed weight
    seed_weight: float
    seed_chunk_id: str  # the seed that gave the winning score
    seed_score: float
    tf: int = Field(ge=1)  # occurrences in the seed's sentences
    df: int = Field(ge=1)  # chunks containing it (body); zero-df terms are dropped
    query_context_score: float  # idf sum of question words sharing a sentence with the term

    @model_validator(mode="after")
    def _tokens_match_kind(self) -> Self:
        if self.kind == "word" and len(self.tokens) != 1:
            raise ValueError("a word term has exactly 1 token")
        if self.kind == "name_phrase" and len(self.tokens) < 2:
            raise ValueError("a name_phrase term has at least 2 tokens")
        return self


class ExpansionResult(ContractModel):
    terms: list[ExpansionTerm]  # best first, at most ExpandTermsRequest.limit
    analyzer_version: str
    n_chunks: int = Field(ge=0)


class RoundCandidate(ContractModel):
    chunk_id: str
    official_id: str  # the source document's official ID, for the evaluator's recall bookkeeping
    origin_rank: int = Field(ge=1)  # rank in the stage that first produced the candidate
    score: float | None  # Jev score once judged; None if never judged or the judgment failed


class TermQuery(ContractModel):
    term: str
    candidate_count: int = Field(ge=0)  # chunks the per-term query returned
    new_count: int = Field(ge=0)  # of those, chunks not seen before
    truncated: bool

    @model_validator(mode="after")
    def _new_within_candidates(self) -> Self:
        if self.new_count > self.candidate_count:
            raise ValueError("new_count must not exceed candidate_count")
        return self


class RoundRecord(ContractModel):
    round: int = Field(ge=0)
    kind: Literal["initial", "expansion"]
    depth: int = Field(ge=0)  # candidates this round sent to the judge
    pool: list[RoundCandidate]  # in the order sent to the judge, before ranking
    ranked: list[str]  # chunk_ids in the round's final order
    seeds: list[str] = []  # chunk_ids that seeded expansion
    terms: list[ExpansionTerm] = []
    term_queries: list[TermQuery] = []
    ranking_tokens_dropped: int = Field(default=0, ge=0)  # ranking-expression tokens cut by storage
    new_candidate_count: int = Field(default=0, ge=0)
    judge_status: ResultStatus
    model_ids: list[str] = []


class SearchResult(ContractModel):
    index_ref: str
    evidence: list[Evidence]  # ordered, length <= top_k
    executed: list[ExecutedExpr]
    # Why the search stopped. Judge failures are not a stop reason: they show in the Envelope
    # status and coverage.reason (contracts SPEC C27).
    stop_reason: Literal[
        "completed", "budget_exhausted", "timeout", "no_terms", "no_new_candidates"
    ]
    conditions: ConditionReport | None = None  # S2: set when any condition or filter applied
    rounds: list[RoundRecord] = []  # S3: one per round of a Jev strategy; empty for search-v0
    # S4: what a MapExpr build did; None for every other strategy. The build's own tokens are in
    # ``map_trace.usage``, never in ``Envelope.usage`` (Rel. Tok. counts them separately).
    map_trace: MapBuildTrace | None = None
    # S4 dynamic map arm: the focus pages this build rendered, so the agent's ``entity`` tool can
    # search them. Navigation only -- the server keeps them apart from submittable ids.
    focus_pages: list[Document] = []


__all__ = [
    "Evidence",
    "ExecutedExpr",
    "ExpandTermsRequest",
    "ExpansionResult",
    "ExpansionSeed",
    "ExpansionTerm",
    "QueryPlan",
    "RoundCandidate",
    "RoundRecord",
    "RouteScore",
    "SearchRequest",
    "SearchResult",
    "TermQuery",
]
