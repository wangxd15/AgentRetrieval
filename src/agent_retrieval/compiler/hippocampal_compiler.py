"""Backward-compatibility facade re-exporting `agent_retrieval.wiki.*` symbols."""

from __future__ import annotations

from agent_retrieval.wiki.common import (
    DEFAULT_OPENAI_CHAT_URL,
    DEFAULT_VAR_DIR,
    PASS1_EFFORT,
    PASS1_MODEL,
    PASS234_EFFORT,
    PASS234_MODEL,
    RETRYABLE_STATUS_CODES,
    RETRY_BACKOFF_S,
    LineByteIndex,
    _DEAD_END_STATES,
    _FAILURE_STATES,
    _GENERIC_RESOLUTION_STOPWORDS,
    _LIFECYCLE_STATE_MAP,
    _MONTHS,
    _SRC_CITE_RE,
    _VALID_STATES,
    _dump_jsonl_line,
    _norm_phrase,
    _parse_sortable_iso_date,
    _slugify,
    compute_line_byte_index,
    normalize_lifecycle_state,
)
from agent_retrieval.wiki.compiler import WikiCompiler, compile_m1_benchmark, main
from agent_retrieval.wiki.llm_client import (
    ModelUsageStats,
    W14CachedLlmClient,
    W14FatalLlmError,
    _collect_openai_sse,
)
from agent_retrieval.wiki.models import LocalWikiNode, Pass1UnitResult, SourceCatalogItem
from agent_retrieval.wiki.passes.backfill import (
    _backfill_uncovered_speaker_facts,
    _extract_speaker_card_map,
    _insert_backfilled_bullets_into_card,
    _refresh_card_index_terms,
    sec23_body_lines,
)
from agent_retrieval.wiki.passes.pass1_extract import (
    PASS1_PROMPT_SHA,
    PASS1_SYSTEM_PROMPT,
    _clamp_line_span_for_window,
    _deterministic_window_fallback,
    run_pass1_extraction,
)
from agent_retrieval.wiki.passes.pass2_compile import (
    PASS2_PROMPT_SHA,
    PASS2_SYSTEM_PROMPT,
    _build_partition_digest_and_catalog,
    _compile_mab_factconsolidation_partition,
    _materialize_local_node,
    run_pass2_partition_compilation,
)
from agent_retrieval.wiki.passes.pass3_resolve import (
    PASS3_RESOLVE_SHA,
    PASS3_RESOLVE_SYSTEM_PROMPT,
    _canonical_intra_partition_merge_key,
    _consolidate_same_name_nodes,
    _merge_node_cluster,
    _node_tokens,
    run_pass3_cross_doc_resolution,
)
from agent_retrieval.wiki.passes.pass4_verify import (
    PASS4_REVISE_SHA,
    PASS4_REVISE_SYSTEM_PROMPT,
    PASS4_VERIFY_SHA,
    PASS4_VERIFY_SYSTEM_PROMPT,
    run_pass4_deterministic_and_adversarial_verifier,
)
from agent_retrieval.wiki.planner import (
    DocSliceRef,
    PartitionPlan,
    SlidingWindowUnit,
    _bm25_blind_query_pool,
    _format_numbered_lines,
    _segment_doc_line_ranges,
    build_sliding_windows,
    resolve_partition_plan,
)
from agent_retrieval.wiki.render import (
    _attach_primary_doc_metadata,
    build_kg_events_for_node,
    render_disambig_card_doc,
    render_wiki_card_doc,
)

if __name__ == "__main__":
    raise SystemExit(main())
