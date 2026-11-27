"""Topology edges, navigation traces, and sparse encodings (P2 chain contracts).

These types are the hand-off between the four stages the P2 batch stands up:

    recall  ->  filter  ->  associate  ->  navigate

``TopoGraph`` / ``NavTrace`` describe the last two. ``SparseEncoding`` is the value a
sparse channel returns before it is scored. Nothing here imports outside ``contracts``.
"""

from typing import Literal

from pydantic import Field

from agent_retrieval.contracts.common import ContractModel

EdgeKind = Literal["structure", "doc", "entity"]
TopoRecipe = Literal["structure", "doc", "entity", "both"]
NavStop = Literal["exhausted", "depth", "nodes", "budget", "converged"]
CutoffMode = Literal["fixed", "ratio"]

__all__ = [
    "CutoffMode",
    "EdgeKind",
    "NavStep",
    "NavStop",
    "NavTrace",
    "SearchCutoff",
    "SparseEncoding",
    "SparseTerm",
    "TopoCoverage",
    "TopoEdge",
    "TopoGraph",
    "TopoRecipe",
]


class SearchCutoff(ContractModel):
    """How deep BM25 is taken before judging: a relevance-relative floor, not a fixed N.

    ``ratio`` keeps every candidate scoring at least ``ratio * top_score``, so a query
    with 1000 relevant chunks and a query with 20 reach different depths. ``min_n`` and
    ``max_n`` bound the result either way. ``mode="fixed"`` keeps exactly ``fixed_n``.
    """

    mode: CutoffMode = "fixed"
    ratio: float = Field(default=0.0, ge=0.0, le=1.0)  # keep score >= ratio * top_score
    fixed_n: int | None = Field(default=None, ge=1)  # mode="fixed"
    min_n: int = Field(default=20, ge=1)
    max_n: int = Field(default=1000, ge=1)


class TopoEdge(ContractModel):
    """One link between two documents. ``why`` names the evidence that produced it.

    For ``kind="entity"`` it is the normalised entity id; for ``kind="structure"`` it is
    the structural relation (``same_section``, ``parent_child``, ``sibling``); for
    ``kind="doc"`` it is the shared source or citation key. Undirected: ``src_doc`` and
    ``dst_doc`` are stated once, in a stable order, so the same edge never appears twice.
    """

    src_doc: str
    dst_doc: str
    kind: EdgeKind
    why: str = ""
    weight: float = 1.0


class TopoCoverage(ContractModel):
    """What share of the corpus the graph actually connects; an isolated doc cannot be reached."""

    docs: int = Field(default=0, ge=0)
    docs_with_edges: int = Field(default=0, ge=0)
    edges: int = Field(default=0, ge=0)
    isolated_docs: int = Field(default=0, ge=0)


class TopoGraph(ContractModel):
    """A document graph built from exactly one index generation."""

    graph_version: str  # hash of (index_ref, recipe, edge set); two builds must match
    index_ref: str
    recipe: TopoRecipe
    edges: tuple[TopoEdge, ...] = ()
    coverage: TopoCoverage = Field(default_factory=TopoCoverage)


class NavStep(ContractModel):
    """One document reached during navigation. ``hop=0`` steps are the seeds."""

    hop: int = Field(ge=0)
    doc_id: str
    from_doc: str | None = None
    via: TopoEdge | None = None
    score: float | None = None


class NavTrace(ContractModel):
    """The full traversal, kept per question so a miss can be explained after the fact.

    ``pruned`` counts neighbours that were reachable but not visited because a bound was
    hit; a large ``pruned`` with ``stop_reason != "exhausted"`` means the bound, not the
    graph, decided the answer.
    """

    seeds: tuple[str, ...] = ()
    steps: tuple[NavStep, ...] = ()
    visited: tuple[str, ...] = ()
    pruned: int = Field(default=0, ge=0)
    stop_reason: NavStop = "exhausted"


class SparseTerm(ContractModel):
    """One non-zero term of a sparse vector, in the model's own token space."""

    term_id: int = Field(ge=0)
    token: str = ""
    weight: float


class SparseEncoding(ContractModel):
    """Term weights for one text. Zero-weight terms are not stored.

    The query side of an inference-free split encoder is a lookup table, not a forward
    pass; ``model_ref`` names the weights so an index built by one model is never
    queried by another.
    """

    terms: tuple[SparseTerm, ...] = ()
    model_ref: str = ""
