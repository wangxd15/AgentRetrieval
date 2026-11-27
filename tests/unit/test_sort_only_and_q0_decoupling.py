"""Unit tests for follow-up Q0 decoupling and SORT_ONLY lexical bridge preservation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.test_sag2_h2_kwic_and_date_regex import _build_w8_snapshot

from agent_retrieval.daemon import search_daemon, snapshot_indexer


def test_followup_q0_decouple_and_sort_only_lexical_bridge_rescue(tmp_path: Path) -> None:
    """Follow-up hop decouples Q0 so high-norm_lex bridge with low JEV ranks in Top-4."""
    docs: list[dict[str, Any]] = [
        {
            "doc_id": "hop1_independence",
            "title": "Independence Day (United States)",
            "chunks": [
                (
                    "hop1_independence::s0::c_0",
                    "hop1_independence::s0",
                    "Presidents",
                    "Calvin Coolidge was the only US president born on the fourth of July.",
                )
            ],
        },
        {
            "doc_id": "hop2_cemetery",
            "title": "Plymouth Notch Cemetery",
            "chunks": [
                (
                    "hop2_cemetery::s0::c_0",
                    "hop2_cemetery::s0",
                    "Burials",
                    (
                        "Plymouth Notch Cemetery in Vermont is the burial place of "
                        "Calvin Coolidge and his birthplace homestead is nearby."
                    ),
                )
            ],
        },
    ]
    for idx in range(10):
        docs.append(
            {
                "doc_id": f"distractor_{idx}",
                "title": f"US Presidents Note {idx}",
                "chunks": [
                    (
                        f"distractor_{idx}::s0::c_0",
                        f"distractor_{idx}::s0",
                        "Misc",
                        f"Calvin Coolidge presidency trivia item {idx} without cemetery details.",
                    )
                ],
            }
        )

    snap_dir = _build_w8_snapshot(tmp_path, docs, name="snap_q0_decouple_bridge")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = search_daemon.SearchDaemonState()
    captured_queries: list[str] = []

    def _spy_jev(params: dict[str, Any]) -> dict[str, Any]:
        q_str = str(params["query"])
        captured_queries.append(q_str)
        res = []
        for sec in params["sections"]:
            did = sec["doc_id"]
            if did == "hop1_independence":
                sc = 0.78 if "fourth of july" in q_str.lower() else 0.06
            elif did == "hop2_cemetery":
                sc = 0.04
            else:
                sc = 0.11
            res.append({"id": sec["id"], "jev_score": sc, "action": "KEEP", "status": "ok"})
        return {"mode": "spy", "results": res}

    daemon.jev_score_sections = _spy_jev  # type: ignore[method-assign]
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
        resp = daemon.multi_condition_search(
            {
                "snapshot_dir": str(snap_dir),
                "profile": "statistical_bm25_v1",
                "top_k": 10,
                "jev_top_k": 20,
                "enable_sag2": True,
                "sag2_max_hops": 1,
                "enable_jev_rerank": True,
                "apply_score_threshold": False,
                "is_followup_search": True,
                "original_query": "Where was the president born on the fourth of July born?",
                "sub_queries": [
                    {
                        "qi_id": "qi_hop2",
                        "qi_text": "Calvin Coolidge birthplace where born",
                        "conditions": [
                            {
                                "condition_id": "c_0",
                                "strictness_tier": "MODERATE",
                                "lexical_chunk_query": "Calvin Coolidge birthplace where born",
                            }
                        ],
                    }
                ],
            }
        )
        assert resp["threshold_applied"] is False
        assert captured_queries[0] == "Calvin Coolidge birthplace where born"
        assert "fourth of July" not in captured_queries[0]
        assert "_q0_lexical_anchor" not in str(resp["results"])
        top_docs = [h["doc_id"] for h in resp["results"][:4]]
        assert "hop2_cemetery" in top_docs
    finally:
        daemon.close()
