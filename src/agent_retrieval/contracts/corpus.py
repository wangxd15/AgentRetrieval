"""Corpus objects (contracts SPEC section 2.4) and the ingest request types (section 2.9)."""

from typing import Literal, Self

from pydantic import Field, ValidationInfo, field_validator, model_validator

from agent_retrieval.contracts.common import ContractModel, JsonScalar
from agent_retrieval.contracts.errors import Coverage


class SourceRange(ContractModel):
    """Half-open [start, end) range in UTF-8 bytes, relative to Document.title or Document.text."""

    start: int = Field(ge=0)
    end: int
    unit: Literal["utf8_byte"] = "utf8_byte"

    @field_validator("end")
    @classmethod
    def _end_not_before_start(cls, value: int, info: ValidationInfo) -> int:
        start = info.data.get("start")
        if start is not None and value < start:
            raise ValueError(f"end ({value}) must be >= start ({start})")
        return value


class SourceRef(ContractModel):
    dataset: str  # e.g. "sag2-musique", "enterprise-rag-bench"
    official_id: str  # the identity the dataset's gold uses
    locator: str | None = None  # human-readable file/line locator


class Document(ContractModel):
    doc_id: str
    text_version: str  # content version of title + text
    title: str
    text: str  # canonical body; every SourceRange is an offset into text.encode("utf-8")
    source_ref: SourceRef
    metadata: dict[str, JsonScalar] = {}  # whitelisted fields only; never gold or answers


class Unit(ContractModel):
    """Structural unit (section) within a document."""

    unit_id: str
    doc_id: str
    parent_id: str | None = None
    order: int
    heading_path: list[str] = []
    source_ranges: list[SourceRange]
    derived: bool  # True when not an author-given section (e.g. a whole passage)


class Chunk(ContractModel):
    chunk_id: str
    doc_id: str
    unit_id: str
    text_version: str
    order: int  # order within the document
    title: str  # redundant with Document, to assemble Evidence without a lookup
    heading_path: list[str]
    source_ref: SourceRef  # redundant with Document
    body: str
    # S1: exactly one range. That body equals the source text is a chunking test, not checked here.
    source_ranges: list[SourceRange] = Field(min_length=1, max_length=1)
    recipe: str  # chunk recipe ID, e.g. "passage-v1"


class Window(ContractModel):
    window_id: str
    doc_id: str
    text_version: str
    member_unit_ids: list[str]
    member_chunk_ids: list[str] = Field(min_length=1)  # in source order; members are authoritative
    # S2: chunks whose window-scope conditions are evaluated on this window. Across a document's
    # windows every chunk is primary in exactly one (checked by chunking and storage).
    primary_chunk_ids: list[str] = Field(min_length=1)
    source_ranges: list[SourceRange]
    policy: Literal["section", "adjacent"]

    @field_validator("member_chunk_ids", "primary_chunk_ids")
    @classmethod
    def _ids_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("ids must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _primaries_are_members(self) -> Self:
        outside = [c for c in self.primary_chunk_ids if c not in self.member_chunk_ids]
        if outside:
            raise ValueError(f"primary_chunk_ids not in member_chunk_ids: {outside}")
        return self


class Question(ContractModel):
    """The only question content the retrieval system and the model may receive."""

    question_id: str
    question: str


class GoldCase(ContractModel):
    """Written by adapters, read only by evaluation."""

    question_id: str
    gold_sources: list[str]  # SourceRef.official_id values
    strata: dict[str, JsonScalar] = {}  # e.g. {"hops": 3}, {"type": "basic"}
    # S4 corpusmap-v1. The gold writer must omit these at their defaults, so gold files written
    # before S4 keep their bytes (stage-s4 P5; adapters slice A).
    reference_answer: str | None = None
    answer_facts: list[str] = []


class CorpusMeta(ContractModel):
    """Written by adapters (meta.json); read by ingest and the evaluation runner."""

    format: str  # adapter artifact format version, e.g. "adapters-v1"
    dataset: str  # e.g. "sag2-musique"
    corpus_id: str
    dataset_files: dict[str, str]  # file actually read -> sha256
    n_records: int  # source corpus records
    n_documents: int  # documents after exact deduplication
    duplicate_groups: list[list[int]]  # source-record indexes with identical content
    n_questions: int
    coverage: (
        Coverage  # corpus-level coverage; a reduced corpus is complete=False, reason="reduced"
    )


class CorpusSource(ContractModel):
    """Which dataset to read and where its artifacts land. Identity only: no sampling knobs."""

    dataset: Literal["sag2-musique", "sag2-hotpotqa", "enterprise-rag-bench", "wixqa", "herb"]
    corpus_id: str  # a path component; must match the adapters' corpus_id pattern


class IngestOptions(ContractModel):
    chunk_recipe: str  # e.g. "passage-v1"
    analyzer_version: str  # e.g. "sag2-analyzer-v1"
    # S1c: build a reduced corpus from these source ids only. A path, not the list itself: 50k ids
    # would ride in every RunManifest.config and cache key, and the file's sha256 is what an
    # artifact actually needs to be reproducible. Relative paths resolve against the cwd.
    doc_allowlist: str | None = None
    # S4: file of question_ids, one per line; requires doc_allowlist. Adapters keep only these
    # questions and fail if any listed question's gold is outside the corpus.
    question_allowlist: str | None = None


__all__ = [
    "Chunk",
    "CorpusMeta",
    "CorpusSource",
    "Document",
    "GoldCase",
    "IngestOptions",
    "Question",
    "SourceRange",
    "SourceRef",
    "Unit",
    "Window",
]
