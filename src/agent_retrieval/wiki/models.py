"""Core intermediate dataclasses for the 4-pass Hippocampal Wiki compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class SourceCatalogItem:
    ref_id: str
    doc_id: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    raw_excerpt: str

    def citation_str(self) -> str:
        return (
            f"[[source: {self.doc_id}#L{self.start_line}-L{self.end_line} "
            f"(bytes {self.start_byte}..{self.end_byte})]]"
        )


@dataclass
class Pass1UnitResult:
    unit_id: str
    window_summary: str
    has_substantive_memory: bool
    entities: list[dict[str, Any]]
    episodic_events: list[dict[str, Any]]
    procedural_rules: list[dict[str, Any]]
    semantic_attributes: list[dict[str, Any]]
    unresolved_references: list[str]
    index_terms: list[str]

@dataclass
class LocalWikiNode:
    node_id: str
    partition_key: str
    scope_group: str
    canonical_name: str
    entity_type: str
    aliases: list[str]
    identity_definition: str
    disambiguation_note: str
    current_snapshot: list[dict[str, Any]]
    chronological_evolution: list[dict[str, Any]]
    procedures_and_exceptions: list[dict[str, Any]]
    open_items: list[dict[str, Any]]
    linked_doc_ids: list[str]
    source_map: dict[str, SourceCatalogItem]  # R_id -> SourceCatalogItem
    shared_media: list[dict[str, Any]] = field(default_factory=list)

