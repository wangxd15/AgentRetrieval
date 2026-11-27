"""W14 M2 unit tests: SORT_ONLY bypasses pre-gate, multi-Qi decouples Q0, & 2-hop Wiki routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.test_sag2_h2_kwic_and_date_regex import _build_w8_snapshot

from agent_retrieval.daemon import search_daemon as m3_daemon, snapshot_indexer


def _make_dual_gate_docs() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = [
        {
            "doc_id": "conv-26__session_1",
            "title": "Conv 26 Session 1",
            "chunks": [
                (
                    "conv-26__session_1::s0::c_0",
                    "conv-26__session_1::s0",
                    "Pottery Workshop",
                    (
                        "Melanie signed up for a pottery workshop in Cedarbrook last spring "
                        "and invited Caroline to visit her kiln studio."
                    ),
                )
            ],
        },
        {
            "doc_id": "conv-26__session_2",
            "title": "Conv 26 Session 2",
            "chunks": [
                (
                    "conv-26__session_2::s0::c_0",
                    "conv-26__session_2::s0",
                    "Sunrise Painting",
                    (
                        "Melanie finished her oil painting of the lake sunrise after "
                        "the Cedarbrook pottery retreat."
                    ),
                )
            ],
        },
        {
            "doc_id": "conv-30__session_1",
            "title": "Conv 30 Session 1",
            "chunks": [
                (
                    "conv-30__session_1::s0::c_0",
                    "conv-30__session_1::s0",
                    "Pottery Class",
                    "Jordan also took a beginner pottery class in another city.",
                )
            ],
        },
        {
            "doc_id": "wiki_entity::locomo_conv_26_melanie",
            "title": "[Entity Wiki] Melanie",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids": ["conv-26__session_1", "conv-26__session_2"],
                "stage1_index_terms": "Melanie pottery Cedarbrook kiln oil painting",
            },
            "chunks": [
                (
                    "wiki_entity::locomo_conv_26_melanie::s0::c_0",
                    "wiki_entity::locomo_conv_26_melanie::s0",
                    "Melanie Timeline",
                    (
                        "Melanie attends Cedarbrook pottery workshop and paints lake sunrise. "
                        "Linked: [conv-26__session_1], [conv-26__session_2]."
                    ),
                )
            ],
        },
        {
            "doc_id": "wiki_entity::locomo_conv_30_jordan",
            "title": "[Entity Wiki] Jordan",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids": ["conv-30__session_1"],
                "stage1_index_terms": "Jordan pottery beginner class",
            },
            "chunks": [
                (
                    "wiki_entity::locomo_conv_30_jordan::s0::c_0",
                    "wiki_entity::locomo_conv_30_jordan::s0",
                    "Jordan Timeline",
                    "Jordan took beginner pottery class [conv-30__session_1].",
                )
            ],
        },
    ]
    for i in range(16):
        docs.append(
            {
                "doc_id": f"conv-26__noise_{i}",
                "title": f"Casual Greeting {i}",
                "chunks": [
                    (
                        f"conv-26__noise_{i}::s0::c_0",
                        f"conv-26__noise_{i}::s0",
                        "Greeting",
                        f"Melanie says hello about pottery hobby day {i} in casual chat.",
                    )
                ],
            }
        )
    return docs

def test_w14_m2_sort_only_bypasses_pre_gate_and_multi_subquery_decouples_q0(
    tmp_path: Path,
) -> None:
    """SORT_ONLY keeps >12 candidates unpruned; >=2 sub_queries skip _q0_anchor; 1 retains it."""
    snap_dir = _build_w8_snapshot(tmp_path, _make_dual_gate_docs(), name="snap_w14_m2_sort")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()
    captured_scored_cids: list[list[str]] = []

    def _spy_jev(params: dict[str, Any]) -> dict[str, Any]:
        cids = [sec["id"] for sec in params["sections"]]
        captured_scored_cids.append(cids)
        return {
            "mode": "spy",
            "results": [
                {
                    "id": sec["id"],
                    "jev_score": 0.90 if sec["id"].startswith("conv-26__session_") else 0.12,
                    "action": "PROMOTE",
                    "status": "judged",
                }
                for sec in params["sections"]
            ],
        }

    daemon.jev_score_sections = _spy_jev  # type: ignore[method-assign]
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})

        # 1) SORT_ONLY + len(sub_queries) == 2 must score all >12 candidates & skip _q0_anchor
        scope_docs = [
            "conv-26__session_1",
            "conv-26__session_2",
            *[f"conv-26__noise_{i}" for i in range(16)],
        ]
        resp_multi = daemon.multi_condition_search(
            {
                "snapshot_dir": str(snap_dir),
                "profile": "statistical_bm25_v1",
                "top_k": 25,
                "jev_top_k": 30,
                "enable_sag2": False,
                "enable_jev_rerank": True,
                "apply_score_threshold": False,
                "hard_scope_filter": {"doc_ids": scope_docs},
                "original_query": "Melanie Cedarbrook sunrise kiln",
                "sub_queries": [
                    {
                        "qi_id": "qi_0",
                        "qi_text": "hello greeting",
                        "conditions": [
                            {
                                "condition_id": "c_0",
                                "strictness_tier": "MODERATE",
                                "lexical_chunk_query": "hello greeting",
                            }
                        ],
                    },
                    {
                        "qi_id": "qi_1",
                        "qi_text": "casual chat day",
                        "conditions": [
                            {
                                "condition_id": "c_1",
                                "strictness_tier": "MODERATE",
                                "lexical_chunk_query": "casual chat day",
                            }
                        ],
                    },
                ],
            }
        )
        assert resp_multi["threshold_applied"] is False
        assert resp_multi["jev_band_counts"]["pre_jev_filtered"] == 0
        assert resp_multi["jev_band_counts"]["jev_scored_count"] >= 14
        # Without _q0_anchor, query terms never include "Cedarbrook" or "sunrise"
        multi_result_cids = {h["matched_condition_id"] for h in resp_multi["results"]}
        assert "_q0_lexical_anchor" not in multi_result_cids
        assert all("_q0_anchor" not in (h.get("qi_ids") or []) for h in resp_multi["results"])
        assert "conv-26__session_2" not in [h["doc_id"] for h in resp_multi["results"]]

        # 2) Single sub_query Turn-1 STILL invokes _q0_anchor to rescue Cedarbrook session_1
        resp_single = daemon.multi_condition_search(
            {
                "snapshot_dir": str(snap_dir),
                "profile": "statistical_bm25_v1",
                "top_k": 25,
                "jev_top_k": 30,
                "enable_sag2": False,
                "enable_jev_rerank": True,
                "apply_score_threshold": False,
                "hard_scope_filter": {"doc_ids": ["conv-26__session_1", "conv-26__session_2"]},
                "original_query": "Which Cedarbrook workshop did Melanie attend before sunrise?",
                "sub_queries": [
                    {
                        "qi_id": "qi_single",
                        "qi_text": "lake sunrise painting",
                        "conditions": [
                            {
                                "condition_id": "c_s",
                                "strictness_tier": "MODERATE",
                                "lexical_chunk_query": "lake sunrise painting",
                            }
                        ],
                    }
                ],
            }
        )
        single_docs = [h["doc_id"] for h in resp_single["results"]]
        assert "conv-26__session_1" in single_docs
        assert "conv-26__session_2" in single_docs
    finally:
        daemon.close()


def test_w14_m2_forward_wiki_citation_pooling_surfacing_and_scope(
    tmp_path: Path,
) -> None:
    """Wiki cards surface forward without inverted doc gate & pool exact cited byte spans."""
    chunk0 = "Weekly standup notes discussing general backend infrastructure."
    chunk1 = "Orion webhook queue enabled for rollout after security audit."
    chunk2 = "Closing remarks on sprint backlog prioritization."
    c1_start = len(chunk0.encode("utf-8")) + 1
    c1_end = c1_start + len(chunk1.encode("utf-8"))

    docs: list[dict[str, Any]] = [
        {
            "doc_id": "PF/pr18",
            "title": "Internal Infra Standup",
            "chunks": [
                ("PF/pr18::s0::c_0", "PF/pr18::s0", "Opening", chunk0),
                ("PF/pr18::s1::c_1", "PF/pr18::s1", "Rollout", chunk1),
                ("PF/pr18::s2::c_2", "PF/pr18::s2", "Closing", chunk2),
            ],
        },
        {
            "doc_id": "PF/slack_unrelated",
            "title": "ProposalForce PR 18 Scheduling Chat",
            "chunks": [
                (
                    "PF/slack_unrelated::s0::c_0",
                    "PF/slack_unrelated::s0",
                    "Chat",
                    "ProposalForce PR 18 timeline review meeting moved to Thursday afternoon.",
                )
            ],
        },
        {
            "doc_id": "Other/pr18",
            "title": "OtherProd PR 18",
            "chunks": [
                (
                    "Other/pr18::s0::c_0",
                    "Other/pr18::s0",
                    "Rollout",
                    "ProposalForce PR 18 timeline Orion webhook queue in restricted tenant.",
                )
            ],
        },
        {
            "doc_id": "wiki_entity::pf_pr18",
            "title": "[Entity Wiki] ProposalForce PR #18 (Orion Webhook Queue)",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids_json": '["PF/pr18"]',
            },
            "chunks": [
                (
                    "wiki_entity::pf_pr18::s0::c_0",
                    "wiki_entity::pf_pr18::s0",
                    "Timeline",
                    (
                        "ProposalForce PR #18 introduced the Orion webhook queue.\n"
                        f"Evidence: [[source: PF/pr18#L2-L3 (bytes {c1_start}..{c1_end})]]"
                    ),
                )
            ],
        },
        {
            "doc_id": "wiki_disambig::orion",
            "title": "# Disambiguation: Orion (Webhook vs Billing)",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "homonym_disambiguation",
                "linked_doc_ids_json": '["PF/pr18"]',
            },
            "chunks": [
                (
                    "wiki_disambig::orion::s0::c_0",
                    "wiki_disambig::orion::s0",
                    "Disambiguation",
                    (
                        "Orion in ProposalForce refers to Orion Webhook Queue, distinct from "
                        "Orion Billing. Linked: [[source: PF/pr18#L2-L3 "
                        f"(bytes {c1_start}..{c1_end})]]."
                    ),
                )
            ],
        },
        {
            "doc_id": "wiki_entity::other_pr18",
            "title": "[Entity Wiki] ProposalForce PR #18 Restricted",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids_json": '["Other/pr18"]',
            },
            "chunks": [
                (
                    "wiki_entity::other_pr18::s0::c_0",
                    "wiki_entity::other_pr18::s0",
                    "Timeline",
                    "ProposalForce PR #18 timeline in Other/pr18 restricted tenant.",
                )
            ],
        },
        *[
            {
                "doc_id": f"Unrelated/bg_{i}",
                "title": f"General Ops Log {i}",
                "chunks": [
                    (
                        f"Unrelated/bg_{i}::s0::c_0",
                        f"Unrelated/bg_{i}::s0",
                        "Ops",
                        f"Routine deployment health check entry {i} for datacenter monitoring.",
                    )
                ],
            }
            for i in range(12)
        ],
    ]

    snap_dir = _build_w8_snapshot(tmp_path, docs, name="snap_w14_m2_forward_wiki")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()

    def _spy_jev(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "mode": "spy",
            "results": [
                {
                    "id": sec["id"],
                    "jev_score": 0.92 if sec["id"] == "PF/pr18::s1::c_1" else 0.35,
                    "action": "PROMOTE",
                    "status": "judged",
                }
                for sec in params["sections"]
            ],
        }

    daemon.jev_score_sections = _spy_jev  # type: ignore[method-assign]
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
        resp = daemon.multi_condition_search(
            {
                "snapshot_dir": str(snap_dir),
                "profile": "statistical_bm25_v1",
                "top_k": 10,
                "jev_top_k": 20,
                "enable_sag2": False,
                "enable_jev_rerank": True,
                "apply_score_threshold": False,
                "hard_scope_filter": {"doc_ids": ["PF/pr18", "PF/slack_unrelated"]},
                "original_query": "What is the ProposalForce PR #18 Orion timeline?",
                "sub_queries": [
                    {
                        "qi_id": "qi_0",
                        "qi_text": "ProposalForce PR 18",
                        "conditions": [
                            {
                                "condition_id": "c_0",
                                "strictness_tier": "MODERATE",
                                "lexical_chunk_query": "ProposalForce PR 18",
                            }
                        ],
                    },
                    {
                        "qi_id": "qi_1",
                        "qi_text": "Orion timeline",
                        "conditions": [
                            {
                                "condition_id": "c_1",
                                "strictness_tier": "MODERATE",
                                "lexical_chunk_query": "Orion timeline",
                            }
                        ],
                    },
                ],
            }
        )
        chunk_ids = [h["chunk_id"] for h in resp["results"]]
        doc_ids = [h["doc_id"] for h in resp["results"]]
        assert "PF/pr18::s1::c_1" in chunk_ids, f"Exact cited span missing: {chunk_ids}"
        assert "Other/pr18" not in doc_ids

        wiki_ids = [w["doc_id"] for w in resp.get("matched_wiki_cards", [])]
        assert "wiki_entity::pf_pr18" in wiki_ids
        assert "wiki_disambig::orion" in wiki_ids
        assert "wiki_entity::other_pr18" not in wiki_ids
    finally:
        daemon.close()
