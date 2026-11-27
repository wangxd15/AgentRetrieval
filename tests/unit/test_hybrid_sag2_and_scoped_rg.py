"""Unit tests for W7 adaptive hybrid retrieval, Stage-1 term_stats narrowing, and True JEV SAG2."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from agent_retrieval.daemon import search_daemon as m3_daemon, snapshot_indexer
from agent_retrieval.storage import zvec_index
from agent_retrieval.storage.analyzer import sag2_v1


def _build_w7_snapshot(root: Path, docs: list[dict[str, Any]], *, name: str) -> Path:
    snap_dir = root / name
    snap_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = snap_dir / "spatial.sqlite"
    raw_bin_path = snap_dir / "raw_utf8.bin"
    conn = sqlite3.connect(str(sqlite_path))
    conn.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY, corpus_version TEXT NOT NULL, benchmark_id TEXT NOT NULL,
            doc_version TEXT NOT NULL, source_uri TEXT NOT NULL, doc_type TEXT NOT NULL,
            title TEXT NOT NULL, raw_bin_offset INTEGER NOT NULL, raw_byte_length INTEGER NOT NULL,
            root_node_id TEXT NOT NULL, native_metadata_json TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE doc_tree_nodes (
            node_id TEXT PRIMARY KEY, corpus_version TEXT NOT NULL, doc_id TEXT NOT NULL,
            doc_version TEXT NOT NULL, ord_in_doc INTEGER NOT NULL, node_type TEXT NOT NULL,
            title TEXT NOT NULL, heading_path TEXT NOT NULL, parent_node_id TEXT,
            prev_sibling_id TEXT, next_sibling_id TEXT, child_node_ids_json TEXT NOT NULL,
            child_chunk_ids_json TEXT NOT NULL, is_derived INTEGER NOT NULL, summary TEXT,
            self_intro_start_byte INTEGER NOT NULL, self_intro_end_byte INTEGER NOT NULL,
            subtree_start_byte INTEGER NOT NULL, subtree_end_byte INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE TABLE spatial_chunks (
            chunk_id TEXT PRIMARY KEY, chunk_ord INTEGER NOT NULL UNIQUE,
            corpus_version TEXT NOT NULL, doc_id TEXT NOT NULL, doc_version TEXT NOT NULL,
            section_id TEXT NOT NULL, ord_in_section INTEGER NOT NULL,
            heading_path TEXT NOT NULL, start_byte INTEGER NOT NULL,
            end_byte INTEGER NOT NULL, indexed_text TEXT NOT NULL, reconstructed_table_header TEXT,
            epistemic_hint TEXT, prev_chunk_id TEXT, next_chunk_id TEXT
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
            for ord_in_sec, (cid, sid, hpath, sb, eb, prev_id, next_id, txt) in enumerate(spans):
                if sid not in seen_secs:
                    seen_secs.add(sid)
                    sec_chunks = [c[0] for c in c_list if c[1] == sid]
                    conn.execute(
                        "INSERT INTO doc_tree_nodes VALUES "
                        "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            sid,
                            name,
                            doc_id,
                            "dv_001",
                            len(seen_secs) - 1,
                            "SECTION",
                            hpath,
                            hpath,
                            None,
                            None,
                            None,
                            "[]",
                            json.dumps(sec_chunks),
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
                        ord_in_sec,
                        hpath,
                        sb,
                        eb,
                        f"{d['title']} | {hpath}\n{txt}",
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
        json.dumps(
            {
                "corpus_version": name,
                "benchmark_id": "synthetic",
                "doc_count": len(docs),
                "chunk_count": chunk_ord,
                "active_lexical_profiles": {
                    "statistical_bm25_v1": {"ready": False},
                    "neural_sparse_opensearch_v1": {"ready": False},
                },
            }
        ),
        encoding="utf-8",
    )
    return snap_dir


def test_adaptive_channel_weights_and_rpc_dispatch(tmp_path: Path) -> None:
    flat_scores = [1.08, 1.05, 1.02, 1.0, 0.99]
    sharp_scores = [4.8, 1.6, 1.1, 0.9, 0.8]
    flat_hits = [zvec_index.ZvecHit(pk=i, score=s) for i, s in enumerate(flat_scores)]
    sharp_hits = [zvec_index.ZvecHit(pk=i, score=s) for i, s in enumerate(sharp_scores)]

    assert m3_daemon._compute_bm25_sharpness(flat_hits) < 1.28
    assert m3_daemon._compute_bm25_sharpness(sharp_hits) > 1.35

    # OOV/code/date and shatter favor BM25; flat paraphrase favors sparse; overrides apply cleanly
    assert m3_daemon._compute_adaptive_channel_weights(
        "status of TRX-4200 on 2025-11-15", flat_hits, wp_shatter=0, sparse_available=True
    ) == (0.78, 0.22)
    assert m3_daemon._compute_adaptive_channel_weights(
        "normal question", flat_hits, wp_shatter=2, sparse_available=True
    ) == (0.78, 0.22)
    assert m3_daemon._compute_adaptive_channel_weights(
        "how to reset password cleanly", flat_hits, wp_shatter=0, sparse_available=True
    ) == (0.20, 0.80)
    assert m3_daemon._compute_adaptive_channel_weights(
        "any query", flat_hits, wp_shatter=0, preference="bm25", sparse_available=True
    ) == (1.0, 0.0)
    assert m3_daemon._compute_adaptive_channel_weights(
        "any query", flat_hits, wp_shatter=0, preference="sparse", sparse_available=True
    ) == (0.0, 1.0)
    assert m3_daemon._compute_adaptive_channel_weights(
        "any query", flat_hits, wp_shatter=0, preference="hybrid", sparse_available=True
    ) == (0.55, 0.45)
    assert m3_daemon._compute_adaptive_channel_weights(
        "any query", flat_hits, wp_shatter=0, preference="sparse", sparse_available=False
    ) == (1.0, 0.0)

    docs = [
        {
            "doc_id": "doc_oov",
            "title": "TRX-4200 Hardware Spec",
            "chunks": [
                ("doc_oov::r::c_0", "doc_oov::r", "Spec", "Part TRX-4200 uses voltage rail V9.")
            ],
        },
        {
            "doc_id": "doc_para",
            "title": "Billing Troubleshooting Guide",
            "chunks": [
                (
                    "doc_para::r::c_0",
                    "doc_para::r",
                    "Guide",
                    "Steps to cancel recurring subscription invoice and refund card.",
                )
            ],
        },
    ]
    snap_dir = _build_w7_snapshot(tmp_path, docs, name="snap_adapt")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    vocab: dict[str, int] = {}

    def _mock_encode(text: str) -> dict[int, float]:
        vec: dict[int, float] = {}
        for tok in sag2_v1.tokens(text):
            tid = vocab.setdefault(tok, len(vocab) + 1)
            vec[tid] = vec.get(tid, 0.0) + 1.0
        return vec

    col = zvec_index.create_sparse(snap_dir / "neural_sparse.zvec")
    try:
        zvec_index.insert_sparse_batch(
            col,
            [(i, _mock_encode(f"{d['title']} {d['chunks'][0][3]}")) for i, d in enumerate(docs)],
        )
        zvec_index.flush_optimize_close(col)
    except Exception:
        col.close()
        raise

    class _StubSparseEncoder:
        def encode_query_dict(self, text: str) -> dict[int, float]:
            return _mock_encode(text)

    daemon = m3_daemon.M3DaemonState()
    daemon._sparse_encoder = _StubSparseEncoder()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir), "open_sparse": True})
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w7_adapt_1",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "adaptive_hybrid",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "q_oov",
                            "qi_text": "TRX-4200",
                            "channel_preference": "auto",
                            "conditions": [
                                {
                                    "condition_id": "c_oov",
                                    "strictness_tier": "STRICT",
                                    "lexical_chunk_query": "TRX-4200",
                                }
                            ],
                        },
                        {
                            "qi_id": "q_para",
                            "qi_text": "cancel recurring subscription",
                            "channel_preference": "sparse",
                            "conditions": [
                                {
                                    "condition_id": "c_para",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "cancel recurring subscription",
                                }
                            ],
                        },
                    ],
                },
            }
        )
        assert resp["ok"] is True
        res = resp["result"]
        assert res["lexical_profile_id"] == "adaptive_hybrid"
        trace_list = res["fusion_trace"].get("adaptive_channel_weights", [])
        trace_w = {item["condition_id"]: item for item in trace_list}
        assert trace_w["c_oov"]["w_bm25"] == 0.78
        assert trace_w["c_para"]["w_bm25"] == 0.0
        assert trace_w["c_para"]["w_sparse"] == 1.0
        assert trace_w["c_para"]["preference"] == "sparse"
        hit_docs = {h["doc_id"] for h in res["results"]}
        assert "doc_oov" in hit_docs
        assert "doc_para" in hit_docs
    finally:
        daemon.close()


def test_stage1_term_stats_narrowing_substring_fallback_and_doc_must_exclude(
    tmp_path: Path,
) -> None:
    docs = [
        {
            "doc_id": "doc_keep",
            "title": "Active Helios Engine",
            "chunks": [
                (
                    "doc_keep::r::c_0",
                    "doc_keep::r",
                    "Active",
                    "Helios core uses TitaniumX99 coolant manifold for cooling.",
                )
            ],
        },
        {
            "doc_id": "doc_dep",
            "title": "Deprecated Helios Engine",
            "chunks": [
                (
                    "doc_dep::r::c_0",
                    "doc_dep::r",
                    "Archived",
                    "Helios TitaniumX99 manifold note marked deprecated in v2.",
                )
            ],
        },
        {
            "doc_id": "doc_noise",
            "title": "Unrelated Finance Note",
            "chunks": [
                ("doc_noise::r::c_0", "doc_noise::r", "Finance", "Quarterly tax schedule update.")
            ],
        },
    ]
    snap_dir = _build_w7_snapshot(tmp_path, docs, name="snap_narrow")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()
    try:
        handle = daemon._resolve_snapshot({"snapshot_dir": str(snap_dir)})
        # Stage-1 exact token narrowing excludes unrelated doc_noise
        narrowed = daemon._narrow_docs_via_term_stats(
            handle, "TitaniumX99", is_regex=False, candidate_doc_ids=None
        )
        assert narrowed == {"doc_keep", "doc_dep"}

        # Single-token substring ("tanium") has df==0 in term_stats, so <=500 fallback keeps docs
        sub_fallback = daemon._narrow_docs_via_term_stats(
            handle, "tanium", is_regex=False, candidate_doc_ids=None
        )
        assert sub_fallback is None

        # Multi-word missing token returns empty narrowed set cleanly
        miss = daemon._narrow_docs_via_term_stats(
            handle, "nonexistentalpha nonexistentbeta", is_regex=False, candidate_doc_ids=None
        )
        assert miss == set()

        # Case B DOC window with must_exclude="deprecated" prunes doc_dep!
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w7_excl",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "qi_ex",
                            "qi_text": "TitaniumX99",
                            "conditions": [
                                {
                                    "condition_id": "c_ex",
                                    "strictness_tier": "STRICT",
                                    "lexical_chunk_query": "TitaniumX99",
                                    "active_hop_window_logic": {
                                        "window_unit": "DOC",
                                        "must_cooccur_all": ["Helios", "TitaniumX99"],
                                        "must_exclude": ["deprecated"],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        hits_docs = [h["doc_id"] for h in resp["result"]["results"]]
        assert "doc_keep" in hits_docs
        assert "doc_dep" not in hits_docs
    finally:
        daemon.close()


def test_true_jev_sag2_two_hops_evidence_and_dpp(tmp_path: Path, monkeypatch: Any) -> None:
    docs: list[dict[str, Any]] = [
        {
            "doc_id": "doc_seed_0",
            "title": "Relay Alpha",
            "chunks": [
                (
                    "doc_seed_0::r::c_0",
                    "doc_seed_0::r",
                    "Relay Alpha",
                    "Starlight probe links Starlight route through HeliosBridge relay station.",
                )
            ],
        },
    ]
    # Add filler docs so PROTECTED=5 is exercised and R0 top-5 doesn't already include doc_hop2
    for i in range(1, 7):
        docs.append(
            {
                "doc_id": f"doc_fill_{i}",
                "title": f"Starlight Fill {i}",
                "chunks": [
                    (
                        f"doc_fill_{i}::r::c_0",
                        f"doc_fill_{i}::r",
                        "Fill",
                        f"Starlight probe telemetry note {i} mentioning Starlight route.",
                    )
                ],
            }
        )
    docs.extend(
        [
            {
                "doc_id": "doc_hop1",
                "title": "HeliosBridge Memo",
                "chunks": [
                    (
                        "doc_hop1::r::c_0",
                        "doc_hop1::r",
                        "Memo",
                        "HeliosBridge transfers command directly to AuroraCore nexus.",
                    )
                ],
            },
            {
                "doc_id": "doc_hop2",
                "title": "AuroraCore Final",
                "chunks": [
                    (
                        "doc_hop2::r::c_0",
                        "doc_hop2::r",
                        "Final",
                        "AuroraCore nexus confirms target orbital key Orbit991.",
                    )
                ],
            },
        ]
    )
    snap_dir = _build_w7_snapshot(tmp_path, docs, name="snap_jev_sag2")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    recorded_jev_calls: list[dict[str, Any]] = []
    daemon = m3_daemon.M3DaemonState()

    def _spy_jev_score_sections(params: dict[str, Any]) -> dict[str, Any]:
        ev = list(params.get("evidence") or [])
        secs = list(params.get("sections") or [])
        recorded_jev_calls.append(
            {
                "evidence_ids": [e.get("id") for e in ev],
                "section_ids": [s.get("id") for s in secs],
            }
        )
        results = []
        for s in secs:
            sid = str(s["id"])
            if "doc_hop2" in sid:
                score = 0.99
            elif "doc_hop1" in sid:
                score = 0.95
            elif "doc_seed_0" in sid:
                score = 0.91
            else:
                score = 0.15
            results.append({"id": sid, "jev_score": score, "action": "KEEP", "status": "judged"})
        return {"mode": "mock", "results": results}

    monkeypatch.setattr(daemon, "jev_score_sections", _spy_jev_score_sections)
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "w7_jev_sag2",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 8,
                    "enable_entity_expansion": True,
                    "enable_jev_rerank": True,
                    "sag2_max_hops": 2,
                    "original_query": "Starlight probe route",
                    "sub_queries": [
                        {
                            "qi_id": "qi_sag2",
                            "qi_text": "Starlight probe route",
                            "conditions": [
                                {
                                    "condition_id": "c_sag2",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "Starlight probe route",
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
        assert res["jev_reranked"] is True
        assert res["sag2_hops_executed"] >= 1
        assert len(recorded_jev_calls) >= 2
        assert recorded_jev_calls[0]["evidence_ids"] == []
        assert len(recorded_jev_calls[1]["evidence_ids"]) > 0
        protected_set = set(res["fusion_trace"]["protected_seed_chunk_ids"])
        result_chunk_ids = [h["chunk_id"] for h in res["results"]]
        assert len(protected_set) == 5
        assert protected_set.issubset(set(result_chunk_ids))
        hit_docs = [h["doc_id"] for h in res["results"]]
        assert "doc_hop1" in hit_docs
    finally:
        daemon.close()


def test_rank_dpp_preserves_protected_head_and_multi_chunk_doc_diversity(
    tmp_path: Path,
) -> None:
    docs: list[dict[str, Any]] = [
        {
            "doc_id": "doc_long",
            "title": "Alpha Protocol Spec",
            "chunks": [
                (
                    f"doc_long::r::c_{idx}",
                    f"doc_long::s_{idx}",
                    f"Section {idx}",
                    (
                        "alpha protocol overview alpha protocol overview "
                        "xylophonebridge xylophonebridge"
                        if idx == 0
                        else "alpha protocol overview alpha protocol overview detail note"
                    ),
                )
                for idx in range(5)
            ],
        },
        *[
            {
                "doc_id": name,
                "title": f"{name} Overview",
                "chunks": [
                    (
                        f"{name}::r::c_0",
                        f"{name}::r",
                        "Body",
                        "alpha protocol xylophonebridge xylophonebridge summary",
                    )
                ],
            }
            for name in ("doc_b", "doc_c", "doc_d", "doc_e")
        ],
        *[
            {
                "doc_id": f"doc_pad_{idx:02d}",
                "title": f"Pad {idx:02d}",
                "chunks": [
                    (
                        f"doc_pad_{idx:02d}::r::c_0",
                        f"doc_pad_{idx:02d}::r",
                        "Pad",
                        "alpha minor reference note",
                    )
                ],
            }
            for idx in range(1, 13)
        ],
        {
            "doc_id": "doc_r1_bridge",
            "title": "Xylophonebridge Registry",
            "chunks": [
                (
                    "doc_r1_bridge::r::c_0",
                    "doc_r1_bridge::r",
                    "Registry",
                    (
                        "xylophonebridge xylophonebridge xylophonebridge "
                        "xylophonebridge secondary registry"
                    ),
                )
            ],
        },
    ]
    snap_dir = _build_w7_snapshot(tmp_path, docs, name="snap_dpp_div")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)
    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir), "open_sparse": False})
        # (a) Multi-chunk doc_long must not crowd out doc_b, doc_c, doc_d at top_k=4
        resp_a = daemon.multi_condition_search(
            {
                "snapshot_id": "snap_dpp_div",
                "snapshot_dir": str(snap_dir),
                "lexical_profile": "statistical_bm25_v1",
                "enable_sag2": False,
                "enable_jev_rerank": False,
                "top_k": 4,
                "sub_queries": [
                    {
                        "qi_id": "q0",
                        "qi_text": "alpha protocol overview",
                        "conditions": [
                            {
                                "condition_id": "c0",
                                "strictness_tier": "BROAD",
                                "lexical_chunk_query": "alpha protocol overview",
                            }
                        ],
                    }
                ],
            }
        )
        docs_a = [h["doc_id"] for h in resp_a["results"]]
        assert len(docs_a) == 4
        assert len(set(docs_a)) == 4
        assert "doc_long" in docs_a
        assert len(set(docs_a) & {"doc_b", "doc_c", "doc_d", "doc_e"}) == 3

        # (b) 0-JEV SAG2 Round-1 bridge doc enters top_k=12 while protected seeds stay first 5
        resp_b = daemon.multi_condition_search(
            {
                "snapshot_id": "snap_dpp_div",
                "snapshot_dir": str(snap_dir),
                "lexical_profile": "statistical_bm25_v1",
                "enable_sag2": True,
                "enable_jev_rerank": False,
                "sag2_max_hops": 1,
                "top_k": 12,
                "sub_queries": [
                    {
                        "qi_id": "q0",
                        "qi_text": "alpha protocol overview",
                        "conditions": [
                            {
                                "condition_id": "c0",
                                "strictness_tier": "BROAD",
                                "lexical_chunk_query": "alpha protocol overview",
                            }
                        ],
                    }
                ],
            }
        )
        assert resp_b["sag2_used"] is True
        protected_ids = resp_b["fusion_trace"]["protected_seed_chunk_ids"]
        result_ids = [h["chunk_id"] for h in resp_b["results"]]
        assert len(protected_ids) == 5
        assert result_ids[:5] == protected_ids
        assert "doc_r1_bridge" in [h["doc_id"] for h in resp_b["results"]]
    finally:
        daemon.close()
