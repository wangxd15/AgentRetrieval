"""Entity-document map types (contracts SPEC section 2.13; S4, entities SPEC section 2).

``entities`` provides the registry and its operations; ``strategy`` runs ``MapExpr`` and the
dynamic build; ``api.build_map`` publishes a prebuilt map. Behaviour lives in the entities SPEC;
this module only fixes the shapes and the invariants that a shape alone can check.
"""

from typing import Final, Literal, Self

from pydantic import Field, model_validator

from agent_retrieval.contracts.common import ContractModel, JsonScalar, RequestMeta
from agent_retrieval.contracts.corpus import SourceRange
from agent_retrieval.contracts.errors import Usage

Recipe = Literal["cm-llm-v1", "gliner-ots-v1", "dyn-cm-v1", "dyn-ots-v1"]
GlobalRecipe = Literal["cm-llm-v1", "gliner-ots-v1"]
DynamicRecipe = Literal["dyn-cm-v1", "dyn-ots-v1"]
LLM_RECIPES: frozenset[str] = frozenset({"cm-llm-v1", "dyn-cm-v1"})

Identity = Literal["id_exact", "llm_link", "name_group", "single"]
EntityStatus = Literal["active", "stale", "split", "merged"]
EdgeVia = Literal["extract", "literal_link"]
RegistryMode = Literal["frozen", "warm", "cold"]
LinkScope = Literal["top100", "corpus"]
CoverageState = Literal["done", "failed", "skipped_version_mismatch"]


def _require_cost_cap(recipe: str, cap: float | None) -> None:
    """LLM-backed recipes must carry a cost cap (entities SPEC section 2.4)."""
    if recipe in LLM_RECIPES and cap is None:
        raise ValueError(f"max_cost_usd is required for LLM recipe {recipe!r}")


class ExtractionUnit(ContractModel):
    """One span of source text to extract from: a whole document or a seed chunk."""

    doc_id: str
    text_version: str
    source_range: SourceRange  # where ``text`` sits in Document.text.encode("utf-8")
    text: str

    @model_validator(mode="after")
    def _range_matches_text(self) -> Self:
        if self.source_range.end - self.source_range.start != len(self.text.encode("utf-8")):
            raise ValueError("source_range length must equal len(text.encode('utf-8'))")
        return self


class Mention(ContractModel):
    mention_id: str
    doc_id: str
    text_version: str
    source_range: SourceRange  # relative to Document.text; decodes to ``surface``
    surface: str
    label: str  # schema type name
    extractor: str  # "gliner" | "pattern:<name>" | "llm" | "literal"
    score: float | None = None  # GLiNER confidence; None for patterns, LLM and literal links


class EntityRecord(ContractModel):
    entity_id: str  # "ent_" + sha256(type, namespace, key)[:16]; never depends on identity
    type: str
    namespace: str  # "*" when global
    canonical_name: str
    aliases: list[str] = []  # surfaces seen in mentions only; never LLM-invented
    identity: Identity
    status: EntityStatus = "active"
    merged_into: str | None = None
    split_into: list[str] = []

    @model_validator(mode="after")
    def _status_links_consistent(self) -> Self:
        if (self.status == "merged") != (self.merged_into is not None):
            raise ValueError("merged_into is set exactly when status is 'merged'")
        if self.status == "split" and not self.split_into:
            raise ValueError("a split entity names the entities it was split into")
        return self


class EntityEdge(ContractModel):
    entity_id: str
    doc_id: str
    text_version: str
    mention_ids: list[str] = Field(min_length=1)  # every edge has provenance (invariant I1)
    via: EdgeVia
    status: Literal["active", "stale"] = "active"


class EntityCoverage(ContractModel):
    """Extraction coverage of one unit. Named apart from ``contracts.Coverage``."""

    doc_id: str
    text_version: str
    source_range: SourceRange
    schema_id: str
    extractor_version: str
    state: CoverageState


class LinkCoverage(ContractModel):
    """These surfaces of this entity were searched over this scope on this generation."""

    entity_id: str
    surfaces_sha: str
    link_scope: str  # "corpus" or "top100:<query sha256>"
    index_ref: str
    state: Literal["done", "failed"]
    n_docs: int = Field(ge=0)


# The head of a registry that has never been written. It hashes only the empty base tables, so it
# is the same for every corpus and registry id; a dynamic run starts from it when no registry
# exists yet (entities SPEC D31). ``tests/entities`` checks it against a freshly created registry.
EMPTY_REGISTRY_HEAD: Final = "0:8fcb3be044db04a4f55db907b59bd7adf522c9b98e80b24bb8b456ae82fe675f"


class RegistryRef(ContractModel):
    corpus_id: str
    registry_id: str
    head: str  # "<last op seq>:<snapshot sha256>"; EMPTY_REGISTRY_HEAD when new


class RegistryOp(ContractModel):
    """One appended line of ops.jsonl."""

    kind: Literal["link", "split", "unresolved"]
    entity_ids: list[str] = Field(min_length=1)  # link: [into, from...]; split/unresolved: [one]
    partition: list[list[str]] = []  # split only: doc_id blocks; the first keeps the original id
    provenance: dict[str, JsonScalar]  # {"by": "llm"|"human"|"error", model_id, prompt_sha, ...}

    @model_validator(mode="after")
    def _shape_matches_kind(self) -> Self:
        if self.kind == "link" and len(self.entity_ids) < 2:
            raise ValueError("a link op names the surviving entity and at least one other")
        if self.kind == "split" and (len(self.entity_ids) != 1 or len(self.partition) < 2):
            raise ValueError("a split op names one entity and at least two doc_id blocks")
        if self.kind != "split" and self.partition:
            raise ValueError("partition is only for split ops")
        return self


# ---- compile -----------------------------------------------------------------------------------
class CompileEntitiesRequest(ContractModel):
    """Units ride as a separate positional argument, as in ``storage.build_generation``."""

    meta: RequestMeta
    registry_ref: RegistryRef | None  # None: start a new registry
    recipe: Recipe
    schema_id: str  # gliner: "<corpus>-labels-v<n>"; cm: "<corpus>-cm-catalog-v<n>"
    text_versions: dict[str, str]  # doc_id -> current text_version, for every unit's doc
    full_scope: bool = False  # True: doc_ids absent from text_versions become stale
    max_cost_usd: float | None = None  # required for LLM recipes

    @model_validator(mode="after")
    def _llm_needs_cap(self) -> Self:
        _require_cost_cap(self.recipe, self.max_cost_usd)
        return self


class CompileReport(ContractModel):
    registry_ref: RegistryRef
    extractor_version: str
    n_units: int = Field(ge=0)
    n_skipped_done: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    n_skipped_version_mismatch: int = Field(ge=0)
    n_mentions: int = Field(ge=0)
    n_span_mismatch: int = Field(ge=0)
    n_shadowed: int = Field(ge=0)
    n_ungrounded: int = Field(default=0, ge=0)  # cm recipes: local entities with no surface found
    n_unresolved: int = Field(default=0, ge=0)
    entities_by_identity: dict[str, int] = {}
    n_stale_marked: int = Field(default=0, ge=0)
    usage: Usage | None = None  # LLM recipes only


# ---- dynamic build -----------------------------------------------------------------------------
class FocusRequest(ContractModel):
    meta: RequestMeta
    registry_ref: RegistryRef
    seed_doc_ids: list[str] = Field(min_length=1)
    question_terms: list[str]  # analyzer tokens of the question
    entity_df: dict[str, int]  # entity_id -> corpus chunk df, looked up by strategy
    n_chunks: int = Field(ge=1)  # N for the idf
    n_focus: int = Field(default=10, ge=1)
    question_bonus: float = 2.0


class FocusEntity(ContractModel):
    entity_id: str
    surfaces: list[str] = Field(min_length=1)
    seed_df: int = Field(ge=1)
    in_question: bool
    score: float


class FocusResult(ContractModel):
    focus: list[FocusEntity]  # best first


class LinkMatch(ContractModel):
    """One mention found by strategy's search, with the context entities may not read itself."""

    doc_id: str
    text_version: str
    chunk_id: str
    surface: str
    source_range: SourceRange  # relative to Document.text
    snippet: str  # about 300 characters either side of the mention
    route: Literal["literal", "bm25"]


class RecordLinksRequest(ContractModel):
    meta: RequestMeta
    registry_ref: RegistryRef
    recipe: DynamicRecipe
    schema_id: str  # the schema whose namespace rules decide whether a match may join
    entity_id: str
    surfaces: list[str] = Field(min_length=1)
    link_scope: str  # "corpus" or "top100:<query sha256>"
    matches: list[LinkMatch]
    truncated: bool  # strategy cut the matches at max_links_per_entity
    max_cost_usd: float | None = None  # required for dyn-cm-v1 (resolution call)

    @model_validator(mode="after")
    def _llm_needs_cap(self) -> Self:
        _require_cost_cap(self.recipe, self.max_cost_usd)
        return self


class RecordLinksReport(ContractModel):
    registry_ref: RegistryRef
    entity_ids: list[str]  # the focus entity, plus any same-name entities split off from it
    n_edges: int = Field(ge=0)
    n_unresolved: int = Field(ge=0)
    usage: Usage | None = None


# ---- adjudicate --------------------------------------------------------------------------------
class AdjudicateRequest(ContractModel):
    meta: RequestMeta
    registry_ref: RegistryRef
    groups: list[list[str]] | None = None  # entity_id groups; None: name_groups by df, descending
    max_groups: int = Field(ge=1)
    max_cost_usd: float = Field(gt=0)


class AdjudicateReport(ContractModel):
    registry_ref: RegistryRef
    n_groups: int = Field(ge=0)
    n_linked: int = Field(ge=0)
    n_unresolved: int = Field(ge=0)
    n_skipped_budget: int = Field(ge=0)
    usage: Usage


# ---- lookup ------------------------------------------------------------------------------------
class RegistryLookup(ContractModel):
    meta: RequestMeta
    registry_ref: RegistryRef
    by: Literal["entity", "doc", "name"]
    key: str  # entity_id, doc_id, or a name (canonical-key match)
    types: list[str] = []  # types the coverage summary is about; [] = the schema's types
    doc_ids: list[str] | None = None  # scope filter: edges outside it are dropped


class CoverageSummary(ContractModel):
    docs_done: int = Field(ge=0)
    docs_partial: int = Field(ge=0)
    docs_failed: int = Field(ge=0)
    docs_unknown: int = Field(ge=0)


class RegistryLookupResult(ContractModel):
    entities: list[EntityRecord]  # empty means "not found under this coverage", never "absent"
    edges: list[EntityEdge]
    coverage: CoverageSummary


# ---- render ------------------------------------------------------------------------------------
class RenderRequest(ContractModel):
    meta: RequestMeta
    registry_ref: RegistryRef
    recipe: Recipe
    entity_ids: list[str] | None = None  # None: every active entity with >= 2 docs
    doc_ids: list[str] | None = None  # scope: pages list only these linked documents
    max_facts: int = Field(default=30, ge=1)
    max_links: int = Field(default=50, ge=1)
    max_cost_usd: float | None = None  # required for LLM recipes

    @model_validator(mode="after")
    def _llm_needs_cap(self) -> Self:
        _require_cost_cap(self.recipe, self.max_cost_usd)
        return self


# ---- maps and the map expression ---------------------------------------------------------------
class MapRef(ContractModel):
    """A published prebuilt map. ``page_index_ref`` must be rendered from ``registry_ref.head``."""

    registry_ref: RegistryRef
    recipe: GlobalRecipe
    page_corpus_id: str
    page_index_ref: str
    main_index_ref: str


class BuildMapOptions(ContractModel):
    recipe: GlobalRecipe
    schema_id: str
    chunk_recipe: str  # for the page corpus, e.g. "passage-v1"
    analyzer_version: str  # must equal the main corpus's analyzer
    adjudicate_max_groups: int = Field(default=0, ge=0)
    max_cost_usd: float | None = None  # required for cm-llm-v1

    @model_validator(mode="after")
    def _llm_needs_cap(self) -> Self:
        _require_cost_cap(self.recipe, self.max_cost_usd)
        return self


class MapBuildTrace(ContractModel):
    """What one ``MapExpr`` build did (stage-s4 4.2/4.3). Carried on ``SearchResult``.

    strategy fills this and the agent copies it into ``SolveTrace`` (``map_build_usage``,
    ``registry_head_start``/``registry_head_end``); evaluation reads it for Rel. Tok., which has
    to count the build's input tokens separately from the run's own ``Envelope.usage``.
    ``usage`` is the build only: extraction, resolution, adjudication and page rendering.
    ``focus_pages`` rides on ``SearchResult`` beside this, not here, because it is page text.
    """

    mode: Literal["prebuilt", "dynamic"]
    registry_head_start: str | None = None
    registry_head_end: str | None = None
    registry_ref_end: RegistryRef | None = None
    seed_doc_ids: list[str] = []
    focus_entity_ids: list[str] = []
    page_entity_ids: list[str] = []
    n_link_matches: int = Field(default=0, ge=0)
    n_reused_entities: int = Field(default=0, ge=0)
    n_adjudicated_groups: int = Field(default=0, ge=0)
    # Seed extraction units actually run, excluding covered and version-mismatched ones. Zero on a
    # full cache hit, so ``extraction_calls == 0`` is the runtime proof that a rebuild reused the
    # persisted ``entity_doc_map`` instead of paying for extraction again (P1-W1-C / S4c cost).
    extraction_calls: int = Field(default=0, ge=0)
    pool_size: int = Field(default=0, ge=0)
    gaps: list[str] = []  # steps that failed or were skipped; each one is also in coverage.reason
    stopped_by_guard: bool = False  # the per-question build cap fired
    usage: Usage | None = None  # build cost and tokens; never folded into the search's own usage

    @model_validator(mode="after")
    def _heads_match_mode(self) -> Self:
        if self.mode == "prebuilt":
            # A prebuilt map is read-only over a published registry: it starts and ends at one head.
            if self.registry_head_start != self.registry_head_end:
                raise ValueError("a prebuilt build starts and ends at the same registry head")
        elif self.registry_head_start is None:
            raise ValueError("a dynamic build records the registry head it started from")
        return self


class MapExpr(ContractModel):
    """Map candidates (stage-s4 sections 4.2, 4.3). Run by strategy only; storage: unsupported."""

    kind: Literal["map"] = "map"
    text: str
    mode: Literal["prebuilt", "dynamic"]
    map_ref: MapRef | None = None  # prebuilt
    recipe: DynamicRecipe | None = None  # dynamic
    schema_id: str | None = None  # dynamic, required: the extraction schema (entities SPEC 2.3)
    link_schema_id: str | None = None  # dynamic, required: the labels schema for record_links
    registry_ref: RegistryRef | None = None  # dynamic: the starting registry
    registry_mode: RegistryMode | None = None  # dynamic: "warm" or "cold"
    n_pages: int = Field(default=20, ge=1)
    pool_cap: int = Field(default=200, ge=1, le=5000)
    n_seeds: int = Field(default=20, ge=1)
    n_focus: int = Field(default=10, ge=1)
    link_scope: LinkScope = "corpus"
    max_links_per_entity: int = Field(default=50, ge=1)
    max_adjudicate_groups: int = Field(default=2, ge=0)
    max_build_cost_usd: float | None = None  # dynamic, required for dyn-cm-v1

    @model_validator(mode="after")
    def _mode_fields_consistent(self) -> Self:
        if self.mode == "prebuilt":
            if self.map_ref is None:
                raise ValueError("a prebuilt MapExpr needs map_ref")
            if self.recipe is not None or self.registry_ref is not None:
                raise ValueError("a prebuilt MapExpr takes no recipe or registry_ref")
            if self.schema_id is not None:
                raise ValueError("a prebuilt MapExpr takes no schema_id")
            if self.link_schema_id is not None:
                raise ValueError("a prebuilt MapExpr takes no link_schema_id")
            return self
        if self.map_ref is not None:
            raise ValueError("a dynamic MapExpr takes no map_ref")
        if self.recipe is None or self.registry_ref is None or self.registry_mode is None:
            raise ValueError("a dynamic MapExpr needs recipe, registry_ref and registry_mode")
        if self.schema_id is None or not self.schema_id.strip():
            raise ValueError("a dynamic MapExpr needs schema_id")
        if self.link_schema_id is None or not self.link_schema_id.strip():
            raise ValueError("a dynamic MapExpr needs link_schema_id")
        if self.registry_mode == "frozen":
            raise ValueError("a dynamic build writes the registry: registry_mode is warm or cold")
        _require_cost_cap(self.recipe, self.max_build_cost_usd)
        return self


__all__ = [
    "EMPTY_REGISTRY_HEAD",
    "LLM_RECIPES",
    "AdjudicateReport",
    "AdjudicateRequest",
    "BuildMapOptions",
    "CompileEntitiesRequest",
    "CompileReport",
    "CoverageState",
    "CoverageSummary",
    "DynamicRecipe",
    "EdgeVia",
    "EntityCoverage",
    "EntityEdge",
    "EntityRecord",
    "EntityStatus",
    "ExtractionUnit",
    "FocusEntity",
    "FocusRequest",
    "FocusResult",
    "GlobalRecipe",
    "Identity",
    "LinkCoverage",
    "LinkMatch",
    "LinkScope",
    "MapBuildTrace",
    "MapExpr",
    "MapRef",
    "Mention",
    "Recipe",
    "RecordLinksReport",
    "RecordLinksRequest",
    "RegistryLookup",
    "RegistryLookupResult",
    "RegistryMode",
    "RegistryOp",
    "RegistryRef",
    "RenderRequest",
]
