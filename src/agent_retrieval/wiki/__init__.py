"""Independent Entity-Wiki Compiler & Renderer Package (`agent_retrieval.wiki`)."""

from agent_retrieval.wiki.common import (
    LineByteIndex,
    compute_line_byte_index,
    normalize_lifecycle_state,
)
from agent_retrieval.wiki.compiler import WikiCompiler, compile_m1_benchmark
from agent_retrieval.wiki.llm_client import (
    ModelUsageStats,
    W14CachedLlmClient,
    W14FatalLlmError,
)
from agent_retrieval.wiki.models import LocalWikiNode, Pass1UnitResult, SourceCatalogItem
from agent_retrieval.wiki.passes import (
    run_pass1_extraction,
    run_pass2_partition_compilation,
    run_pass3_cross_doc_resolution,
    run_pass4_deterministic_and_adversarial_verifier,
)
from agent_retrieval.wiki.planner import (
    PartitionPlan,
    build_sliding_windows,
    resolve_partition_plan,
)
from agent_retrieval.wiki.render import (
    build_kg_events_for_node,
    render_disambig_card_doc,
    render_wiki_card_doc,
)

__all__ = [
    "LineByteIndex",
    "LocalWikiNode",
    "ModelUsageStats",
    "PartitionPlan",
    "Pass1UnitResult",
    "SourceCatalogItem",
    "W14CachedLlmClient",
    "W14FatalLlmError",
    "WikiCompiler",
    "build_kg_events_for_node",
    "build_sliding_windows",
    "compile_m1_benchmark",
    "compute_line_byte_index",
    "normalize_lifecycle_state",
    "render_disambig_card_doc",
    "render_wiki_card_doc",
    "resolve_partition_plan",
    "run_pass1_extraction",
    "run_pass2_partition_compilation",
    "run_pass3_cross_doc_resolution",
    "run_pass4_deterministic_and_adversarial_verifier",
]
