"""Unit tests for W8: faithful SAG2-h2, dynamic KWIC preview, and scoped date/filter controls."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from agent_retrieval.daemon import search_daemon as m3_daemon, snapshot_indexer


def _build_w8_snapshot(root: Path, docs: list[dict[str, Any]], *, name: str) -> Path:
    snap_dir = root / name
    snap_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = snap_dir / "spatial.sqlite"
    raw_bin_path = snap_dir / "raw_utf8.bin"
    conn = sqlite3.connect(str(sqlite_path))
    conn.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            corpus_version TEXT NOT NULL,
            benchmark_id TEXT NOT NULL,
            doc_version TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            title TEXT NOT NULL,
            raw_bin_offset INTEGER NOT NULL,
            raw_byte_length INTEGER NOT NULL,
            root_node_id TEXT NOT NULL,
            native_metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE doc_tree_nodes (
            node_id TEXT PRIMARY KEY,
            corpus_version TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            doc_version TEXT NOT NULL,
            ord_in_doc INTEGER NOT NULL,
            node_type TEXT NOT NULL,
            title TEXT NOT NULL,
            heading_path TEXT NOT NULL,
            parent_node_id TEXT,
            prev_sibling_id TEXT,
            next_sibling_id TEXT,
            child_node_ids_json TEXT NOT NULL,
            child_chunk_ids_json TEXT NOT NULL,
            is_derived INTEGER NOT NULL,
            summary TEXT,
            self_intro_start_byte INTEGER NOT NULL,
            self_intro_end_byte INTEGER NOT NULL,
            subtree_start_byte INTEGER NOT NULL,
            subtree_end_byte INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE TABLE spatial_chunks (
            chunk_id TEXT PRIMARY KEY,
            chunk_ord INTEGER NOT NULL UNIQUE,
            corpus_version TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            doc_version TEXT NOT NULL,
            section_id TEXT NOT NULL,
            ord_in_section INTEGER NOT NULL,
            heading_path TEXT NOT NULL,
            start_byte INTEGER NOT NULL,
            end_byte INTEGER NOT NULL,
            indexed_text TEXT NOT NULL,
            reconstructed_table_header TEXT,
            epistemic_hint TEXT,
            prev_chunk_id TEXT,
            next_chunk_id TEXT
        );
        """
    )

    chunk_ord = 0
    raw_offset = 0
    with raw_bin_path.open("wb") as raw_f:
        for d in docs:
            chunk_parts: list[bytes] = []
            spans: list[tuple[str, str, str, int, int, str | None, str | None, str]] = []
            local_off = 0
            c_list = d["chunks"]
            for idx, (cid, sid, hpath, txt) in enumerate(c_list):
                if idx > 0:
                    chunk_parts.append(b"\n")
                    local_off += 1
                raw_chunk = txt.encode("utf-8")
                sb, eb = local_off, local_off + len(raw_chunk)
                local_off = eb
                chunk_parts.append(raw_chunk)
                prev_id = c_list[idx - 1][0] if idx > 0 else None
                next_id = c_list[idx + 1][0] if idx + 1 < len(c_list) else None
                spans.append((cid, sid, hpath, sb, eb, prev_id, next_id, txt))

            doc_bytes = b"".join(chunk_parts)
            raw_f.write(doc_bytes)
            doc_id = str(d["doc_id"])
            meta = d.get("native_metadata") or {}
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    name,
                    "synthetic",
                    "dv_001",
                    f"test://{doc_id}",
                    "FLAT_TEXT",
                    str(d["title"]),
                    raw_offset,
                    len(doc_bytes),
                    f"{doc_id}::root",
                    json.dumps(meta),
                    "2026-11-15",
                ),
            )
            seen_secs: set[str] = set()
            for idx, (cid, sid, hpath, sb, eb, prev_id, next_id, txt) in enumerate(spans):
                if sid not in seen_secs:
                    seen_secs.add(sid)
                    conn.execute(
                        "INSERT INTO doc_tree_nodes VALUES "
                        "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            sid,
                            name,
                            doc_id,
                            "dv_001",
                            idx + 1,
                            "SECTION",
                            hpath,
                            hpath,
                            f"{doc_id}::root",
                            None,
                            None,
                            "[]",
                            json.dumps([s[0] for s in spans if s[1] == sid]),
                            0,
                            None,
                            sb,
                            eb,
                            sb,
                            eb,
                            "{}",
                        ),
                    )
                conn.execute(
                    "INSERT INTO spatial_chunks VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cid,
                        chunk_ord,
                        name,
                        doc_id,
                        "dv_001",
                        sid,
                        idx,
                        hpath,
                        sb,
                        eb,
                        txt,
                        None,
                        None,
                        prev_id,
                        next_id,
                    ),
                )
                chunk_ord += 1
            raw_offset += len(doc_bytes)
    conn.commit()
    conn.close()
    (snap_dir / "manifest.json").write_text(
        json.dumps({"corpus_version": name, "doc_count": len(docs), "chunk_count": chunk_ord}),
        encoding="utf-8",
    )
    return snap_dir


def test_w8_sag2_h2_two_hop_expansion_and_unclamped_pool(tmp_path: Path) -> None:
    docs: list[dict[str, Any]] = []

    # R0 matches ONLY these 3 docs (`len(r0_pool) == 3`), all co-mentioning rare bridge "HelionX".
    for i in range(3):
        docs.append(
            {
                "doc_id": f"q0_doc_{i}",
                "title": f"Regulator Core {i}",
                "chunks": [
                    (
                        f"q0_doc_{i}::s0::c_0",
                        f"q0_doc_{i}::s0",
                        f"Regulator Core {i}",
                        f"The quantum flux regulator uses HelionX alloy plate run {i}.",
                    )
                ],
            }
        )

    # 12 high-TF HelionX distractors ensure BM25 puts `bridge_h1` past rank 3 (old clamped len).
    for j in range(12):
        docs.append(
            {
                "doc_id": f"r1_noise_{j}",
                "title": f"HelionX Stock Log {j}",
                "chunks": [
                    (
                        f"r1_noise_{j}::s0::c_0",
                        f"r1_noise_{j}::s0",
                        f"HelionX Stock Log {j}",
                        "HelionX HelionX HelionX alloy stock pallet ledger entry.",
                    )
                ],
            }
        )

    # Hop-1 bridge doc: 0 Q0 tokens, TF=1 for HelionX, connects to Hop-2 via ZirconiaNine/CryoGate.
    docs.append(
        {
            "doc_id": "bridge_h1",
            "title": "HelionX Junction Note",
            "chunks": [
                (
                    "bridge_h1::s0::c_0",
                    "bridge_h1::s0",
                    "HelionX Junction Note",
                    "Routine inspection links HelionX coupling to ZirconiaNine CryoGate valve.",
                )
            ],
        }
    )

    # Hop-2 target doc: ZERO Q0 words AND ZERO HelionX tokens; reachable ONLY via Hop-2 expansion!
    docs.append(
        {
            "doc_id": "target_h2",
            "title": "Quench Report",
            "chunks": [
                (
                    "target_h2::s0::c_0",
                    "target_h2::s0",
                    "Quench Report",
                    "ZirconiaNine CryoGate critical quench threshold verified at 18 Kelvin.",
                )
            ],
        }
    )
    docs.append(
        {
            "doc_id": "bridge_companion",
            "title": "CryoGate Spec",
            "chunks": [
                (
                    "bridge_companion::s0::c_0",
                    "bridge_companion::s0",
                    "CryoGate Spec",
                    "ZirconiaNine CryoGate thermal tolerance manual.",
                )
            ],
        }
    )

    for k in range(30):
        docs.append(
            {
                "doc_id": f"filler_{k}",
                "title": f"General Notice {k}",
                "chunks": [
                    (
                        f"filler_{k}::s0::c_0",
                        f"filler_{k}::s0",
                        f"General Notice {k}",
                        f"Routine facility notice covering power cooling standard operations {k}.",
                    )
                ],
            }
        )

    snap_dir = _build_w8_snapshot(tmp_path, docs, name="snap_w8_h2")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    mock_scores = {f"q0_doc_{i}::s0::c_0": 0.65 for i in range(3)}
    for j in range(12):
        mock_scores[f"r1_noise_{j}::s0::c_0"] = 0.15
    mock_scores["bridge_h1::s0::c_0"] = 0.92
    mock_scores["bridge_companion::s0::c_0"] = 0.85
    mock_scores["target_h2::s0::c_0"] = 0.99

    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w8_h2",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "enable_entity_expansion": True,
                    "enable_jev_rerank": True,
                    "sag2_max_hops": 2,
                    "mock_jev_scores": mock_scores,
                    "original_query": "quantum flux regulator",
                    "sub_queries": [
                        {
                            "qi_id": "qi_0",
                            "qi_text": "quantum flux regulator",
                            "conditions": [
                                {
                                    "condition_id": "c_q0",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "quantum flux regulator",
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        res = resp["result"]
        assert res["sag2_used"] is True
        assert res["sag2_hops_executed"] == 2
        hit_docs = [h["doc_id"] for h in res["results"]]
        assert hit_docs[0] == "target_h2"
        assert "bridge_h1" in hit_docs[:3]
    finally:
        daemon.close()


def test_w8_dynamic_multi_anchor_kwic_and_meta_prefix_strip(tmp_path: Path) -> None:
    cleaned = m3_daemon._strip_query_instruction_prefix(
        "Find explicit documents literally mentioning Emma lunch and chocolate cake"
    )
    assert cleaned == "Emma lunch and chocolate cake"

    # Build a long (>13KB) chunk where target anchors appear at byte ~420, ~460, and ~12,750.
    head = "Session transcript preamble greeting and small talk about weekend weather. " * 5
    mid = "Ordinary grocery receipt notes and mundane errand planning items listed here. " * 155
    long_body = (
        f"{head} My sister Emma recommended the new bistro for lunch last Tuesday. "
        f"{mid} For dessert we shared rich dark chocolate cake together."
    )
    assert len(long_body.encode("utf-8")) > 12_500

    snap_dir = _build_w8_snapshot(
        tmp_path,
        [
            {
                "doc_id": "doc_long",
                "title": "Session Notes",
                "chunks": [("doc_long::s0::c_0", "doc_long::s0", "Session Notes", long_body)],
            }
        ],
        name="snap_w8_kwic",
    )
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w8_kwic",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "original_query": "What dessert did Emma eat for lunch?",
                    "sub_queries": [
                        {
                            "qi_id": "qi_0",
                            "qi_text": "Emma lunch chocolate cake",
                            "conditions": [
                                {
                                    "condition_id": "c_0",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "Emma lunch chocolate cake",
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        snippet = resp["result"]["results"][0]["preview_snippet"]
        assert "Emma" in snippet
        assert "lunch" in snippet
        assert "chocolate" in snippet
        assert "<<MATCH>>" in snippet
        assert len(snippet) <= 460
    finally:
        daemon.close()


def test_w8_scoped_date_regex_must_not_contain_and_title_terms(tmp_path: Path) -> None:
    pat_iso = m3_daemon._build_scoped_date_regex("meeting on 2023-04-11")
    assert pat_iso is not None
    rx = re.compile(pat_iso, re.IGNORECASE)
    assert rx.search("2023/04/11")
    assert rx.search("2023-04-11")
    assert rx.search("April 11, 2023")

    pat_txt = m3_daemon._build_scoped_date_regex("Sept. 9, 2024 review")
    assert pat_txt is not None
    rx_sep = re.compile(pat_txt, re.IGNORECASE)
    assert rx_sep.search("2024/09/09")
    assert rx_sep.search("September 9th, 2024")

    assert (
        m3_daemon._build_scoped_date_regex(
            "[Current Date: 2023/05/20 (Sat) 14:30] How many days ago did I buy my camera?"
        )
        is None
    )
    pat_after_hdr = m3_daemon._build_scoped_date_regex(
        "[Current Date: 2023/05/20] Notes from 2023-04-11"
    )
    assert pat_after_hdr is not None
    assert re.search(pat_after_hdr, "April 11, 2023", re.IGNORECASE)
    assert not re.search(pat_after_hdr, "2023/05/20", re.IGNORECASE)

    docs = [
        {
            "doc_id": "doc_date",
            "title": "Spring Campaign Log",
            "chunks": [
                (
                    "doc_date::s0::c_0",
                    "doc_date::s0",
                    "Spring Campaign Log",
                    "Scheduled launch status update on April 11, 2023.",
                )
            ],
        },
        {
            "doc_id": "doc_excl",
            "title": "Campaign Review Notes",
            "chunks": [
                (
                    "doc_excl::s0::c_0",
                    "doc_excl::s0",
                    "Campaign Review Notes",
                    "Deprecated legacy workflow for campaign review status.",
                )
            ],
        },
        {
            "doc_id": "doc_title",
            "title": "Google Ads: Creating Multiple Campaigns",
            "chunks": [
                (
                    "doc_title::s0::c_0",
                    "doc_title::s0",
                    "Creating Multiple Campaigns",
                    "Your campaign review status may show pending verification.",
                )
            ],
        },
        {
            "doc_id": "doc_body_only",
            "title": "Billing Overview",
            "chunks": [
                (
                    "doc_body_only::s0::c_0",
                    "doc_body_only::s0",
                    "Billing Overview",
                    "Your campaign review status depends on payment method.",
                )
            ],
        },
    ]
    snap_dir = _build_w8_snapshot(tmp_path, docs, name="snap_w8_filt")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})

        # 1) Scoped query auto-expands "2023-04-11" to match "April 11, 2023"
        date_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w8_date",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "hard_scope_filter": {"doc_ids": ["doc_date", "doc_body_only"]},
                    "sub_queries": [
                        {
                            "qi_id": "qi_d",
                            "qi_text": "2023-04-11",
                            "conditions": [
                                {
                                    "condition_id": "c_d",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "2023-04-11",
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert date_resp["ok"] is True
        date_docs = [h["doc_id"] for h in date_resp["result"]["results"]]
        assert "doc_date" in date_docs

        # 2) must_not_contain excludes doc_excl; title_terms ranks doc_title above doc_body_only
        filt_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w8_filt",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "qi_f",
                            "qi_text": "campaign review status",
                            "conditions": [
                                {
                                    "condition_id": "c_f",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "campaign review status",
                                    "title_terms": ["campaigns"],
                                    "must_not_contain": ["deprecated"],
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert filt_resp["ok"] is True
        filt_docs = [h["doc_id"] for h in filt_resp["result"]["results"]]
        assert "doc_excl" not in filt_docs
        assert filt_docs[0] == "doc_title"
    finally:
        daemon.close()
