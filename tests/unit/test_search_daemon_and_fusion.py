"""Unit and integration tests for Stage W1.2 M3 daemon, indexer, and fair RRF quota."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

from agent_retrieval.config.settings import Settings
from agent_retrieval.daemon import search_daemon, snapshot_indexer

def _create_synthetic_snapshot(root: Path) -> Path:
    snap_dir = root / "snap_test_001"
    snap_dir.mkdir(parents=True, exist_ok=True)
    corpus_version = "snap_test_001"

    docs = [
        {
            "doc_id": "doc_alpha",
            "title": "Project Helios Reactor",
            "doc_type": "FLAT_TEXT",
            "native_metadata": {
                "department": "energy",
                "year": "2024",
                "timestamp": "2024-05-01",
            },
            "chunks": [
                (
                    "doc_alpha::root::c_0",
                    "doc_alpha::root",
                    "Project Helios Reactor",
                    "Helios uses salt coolant in loop A.",
                ),
                (
                    "doc_alpha::root::c_1",
                    "doc_alpha::root",
                    "Project Helios Reactor > Thermal Limits",
                    "Nominal outlet temperature is 650 Celsius under steady load.",
                ),
                (
                    "doc_alpha::root::c_2",
                    "doc_alpha::root",
                    "Project Helios Reactor > Thermal Limits",
                    "Safety valve V-9 opens at 710 Celsius emergency pressure.",
                ),
            ],
        },
        {
            "doc_id": "doc_beta",
            "title": "Vendor Borealis Invoice",
            "doc_type": "FLAT_TEXT",
            # Deliberately lacks department & timestamp to test tri-state filter
            "native_metadata": {},
            "chunks": [
                (
                    "doc_beta::root::c_0",
                    "doc_beta::root",
                    "Vendor Borealis Invoice",
                    "Borealis supplied titanium valve V-9 castings for Helios.",
                ),
            ],
        },
        {
            "doc_id": "doc_gamma",
            "title": "Deprecated Archive Draft",
            "doc_type": "FLAT_TEXT",
            "native_metadata": {
                "department": "legacy",
                "year": "2019",
                "timestamp": "2019-01-01",
            },
            "chunks": [
                (
                    "doc_gamma::root::c_0",
                    "doc_gamma::root",
                    "Deprecated Archive Draft",
                    "Helios early draft mentioned deprecated coolant water.",
                ),
            ],
        },
    ]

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
        CREATE TABLE entity_mentions (
            mention_id INTEGER PRIMARY KEY AUTOINCREMENT,
            corpus_version TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            entity_text TEXT NOT NULL,
            entity_label TEXT NOT NULL,
            start_byte INTEGER NOT NULL,
            end_byte INTEGER NOT NULL,
            confidence REAL NOT NULL,
            source_engine TEXT NOT NULL
        );
        """
    )

    chunk_ord = 0
    raw_offset = 0
    with raw_bin_path.open("wb") as raw_f:
        for d in docs:
            chunk_parts: list[bytes] = []
            chunk_spans: list[
                tuple[str, str, str, int, int, str | None, str | None]
            ] = []
            local_off = 0
            c_list = d["chunks"]
            for idx, (cid, sid, hpath, txt) in enumerate(c_list):
                if idx > 0:
                    sep = b"\n"
                    chunk_parts.append(sep)
                    local_off += len(sep)
                raw_chunk = txt.encode("utf-8")
                start_b = local_off
                end_b = local_off + len(raw_chunk)
                local_off = end_b
                chunk_parts.append(raw_chunk)
                prev_id = c_list[idx - 1][0] if idx > 0 else None
                next_id = c_list[idx + 1][0] if idx + 1 < len(c_list) else None
                chunk_spans.append((cid, sid, hpath, start_b, end_b, prev_id, next_id))

            doc_bytes = b"".join(chunk_parts)
            raw_f.write(doc_bytes)
            doc_id = str(d["doc_id"])
            root_id = f"{doc_id}::root"
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    corpus_version,
                    "synthetic",
                    "dv_001",
                    f"test://{doc_id}",
                    str(d["doc_type"]),
                    str(d["title"]),
                    raw_offset,
                    len(doc_bytes),
                    root_id,
                    json.dumps(d["native_metadata"]),
                    "2026-01-01T00:00:00Z",
                ),
            )
            conn.execute(
                "INSERT INTO doc_tree_nodes VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    root_id,
                    corpus_version,
                    doc_id,
                    "dv_001",
                    0,
                    "DOCUMENT_ROOT",
                    str(d["title"]),
                    str(d["title"]),
                    None,
                    None,
                    None,
                    "[]",
                    json.dumps([s[0] for s in chunk_spans]),
                    0,
                    None,
                    0,
                    len(doc_bytes),
                    0,
                    len(doc_bytes),
                    "{}",
                ),
            )
            for ord_sec, (cid, sid, hpath, sb, eb, prev_id, next_id) in enumerate(
                chunk_spans
            ):
                conn.execute(
                    "INSERT INTO spatial_chunks VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cid,
                        chunk_ord,
                        corpus_version,
                        doc_id,
                        "dv_001",
                        sid,
                        ord_sec,
                        hpath,
                        sb,
                        eb,
                        f"[{hpath}]\n",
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

    manifest = {
        "corpus_version": corpus_version,
        "created_at": "2026-01-01T00:00:00Z",
        "sqlite_db_relpath": "spatial.sqlite",
        "active_lexical_profiles": {
            "statistical_bm25_v1": {
                "zvec_index_relpath": "bm25.zvec",
                "model_or_tokenizer_id": "sag2_v1",
                "vocab_checksum": "pending",
                "ready": False,
            },
            "neural_sparse_opensearch_v1": {
                "zvec_index_relpath": "neural_sparse.zvec",
                "model_or_tokenizer_id": (
                    "opensearch-project/"
                    "opensearch-neural-sparse-encoding-multilingual-v1"
                ),
                "vocab_checksum": "pluggable_provider",
                "ready": False,
            },
        },
        "doc_count": len(docs),
        "chunk_count": chunk_ord,
    }
    (snap_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return snap_dir


def test_snapshot_indexer_and_m3_daemon_rpc_end_to_end(tmp_path: Path) -> None:
    snap_dir = _create_synthetic_snapshot(tmp_path)
    report = snapshot_indexer.build_snapshot_indexes(
        snap_dir, build_bm25=True, build_rg=True, build_sparse=False
    )
    assert report.bm25_built is True
    assert report.rg_docs_built is True
    assert report.chunk_count == 5
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["active_lexical_profiles"]["statistical_bm25_v1"]["ready"] is True

    daemon = search_daemon.M3DaemonState()
    try:
        ping_resp = daemon.dispatch(
            {"rpc_version": "1.5.0", "request_id": "p1", "method": "ping", "params": {}}
        )
        assert ping_resp["ok"] is True

        open_resp = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "o1",
                "method": "open_snapshot",
                "params": {"snapshot_dir": str(snap_dir), "open_sparse": False},
            }
        )
        assert open_resp["ok"] is True
        assert open_resp["result"]["bm25_ready"] is True
        assert open_resp["result"]["rg_docs_ready"] is True

        # Layer 1 tri-state filter: retain missing metadata when enabled
        search_tri_true = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "s_tri_t",
                "method": "multi_condition_search",
                "params": {
                    "reason": "test tri-state metadata filter",
                    "hard_scope_filter": {
                        "must_match_metadata": {"department": "energy"},
                        "include_missing_metadata": True,
                    },
                    "ranking_boost_terms": ["sodium"],
                    "sub_queries": [
                        {
                            "qi_id": "qi_1",
                            "target_slot_id": "slot_coolant",
                            "qi_text": "Helios coolant",
                            "conditions": [
                                {
                                    "condition_id": "c1",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "Helios coolant",
                                }
                            ],
                        },
                        {
                            "qi_id": "qi_2",
                            "target_slot_id": "slot_valve",
                            "qi_text": "Borealis titanium valve",
                            "conditions": [
                                {
                                    "condition_id": "c2",
                                    "strictness_tier": "STRICT",
                                    "lexical_chunk_query": "titanium valve V-9",
                                    "ripgrep_pattern": "V-9",
                                    "active_hop_window_logic": {
                                        "window_unit": "SLIDING_3_CHUNKS",
                                        "must_cooccur_all": ["650 Celsius"],
                                        "must_exclude": ["deprecated"],
                                    },
                                }
                            ],
                        },
                    ],
                    "multi_qi_merge_policy": "RRF_WITH_PER_QI_QUOTA",
                    "top_k": 5,
                    "per_qi_quota": 1,
                },
            }
        )
        assert search_tri_true["ok"] is True
        res = search_tri_true["result"]
        hit_doc_ids = {h["doc_id"] for h in res["results"]}
        assert "doc_gamma" not in hit_doc_ids
        assert "doc_alpha" in hit_doc_ids
        assert "doc_beta" in hit_doc_ids
        assert res["layer2_hits"] >= 1

        # include_missing_metadata=False must exclude doc_beta
        search_tri_false = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "s_tri_f",
                "method": "multi_condition_search",
                "params": {
                    "reason": "exclude missing metadata",
                    "hard_scope_filter": {
                        "must_match_metadata": {"department": "energy"},
                        "include_missing_metadata": False,
                    },
                    "sub_queries": [
                        {
                            "qi_id": "qi_2",
                            "target_slot_id": "slot_valve",
                            "qi_text": "Borealis titanium",
                            "conditions": [
                                {
                                    "condition_id": "c2",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "Borealis titanium",
                                }
                            ],
                        }
                    ],
                    "top_k": 5,
                },
            }
        )
        assert search_tri_false["ok"] is True
        false_docs = {h["doc_id"] for h in search_tri_false["result"]["results"]}
        assert "doc_beta" not in false_docs

        # JEV mock scoring + threshold classification
        jev_resp = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "j1",
                "method": "jev_score_sections",
                "params": {
                    "query": "What is the safety valve pressure temperature?",
                    "sections": [
                        {"id": "sec_hi", "text": "Safety valve V-9 opens at 710 Celsius."},
                        {"id": "sec_mid", "text": "Loop A overview."},
                        {"id": "sec_lo", "text": "Unrelated lunch menu."},
                    ],
                    "mock_scores": {"sec_hi": 0.82, "sec_mid": 0.25, "sec_lo": 0.04},
                },
            }
        )
        assert jev_resp["ok"] is True
        actions = {r["id"]: r["action"] for r in jev_resp["result"]["results"]}
        assert actions == {"sec_hi": "PROMOTE", "sec_mid": "KEEP", "sec_lo": "DEMOTE"}

        # Entity extraction + SQLite entity_mentions persistence
        ent_resp = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "e1",
                "method": "extract_entities",
                "params": {
                    "doc_id": "doc_beta",
                    "chunk_id": "doc_beta::root::c_0",
                    "persist_to_sqlite": True,
                },
            }
        )
        assert ent_resp["ok"] is True
        assert ent_resp["result"]["persisted_count"] >= 1
        conn = sqlite3.connect(str(snap_dir / "spatial.sqlite"))
        mention_rows = conn.execute(
            "SELECT entity_text, start_byte, end_byte FROM entity_mentions"
        ).fetchall()
        conn.close()
        assert len(mention_rows) >= 1
    finally:
        daemon.close()


def test_m3_daemon_quota_protects_unique_qi_bridge_inside_top10(tmp_path: Path) -> None:
    snap_dir = tmp_path / "snap_quota_top10"
    snap_dir.mkdir(parents=True, exist_ok=True)
    corpus_version = "snap_quota_top10"

    docs: list[dict[str, Any]] = [
        {
            "doc_id": "doc_consensus_1",
            "title": "Atlas Turbine Consensus Bridge",
            "text": "Atlas turbine consensus bridge coolant telemetry operating profile.",
        }
    ]
    for idx in range(1, 14):
        docs.append(
            {
                "doc_id": f"doc_hop1_{idx:02d}",
                "title": f"Atlas Turbine Report {idx:02d}",
                "text": f"Atlas turbine coolant telemetry report number {idx:02d}.",
            }
        )
    docs.append(
        {
            "doc_id": "doc_hop2_unique",
            "title": "Kestrel Chromium Alloy Spec",
            "text": "Kestrel chromium alloy metallurgical specification XQ997.",
        }
    )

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
    raw_offset = 0
    with raw_bin_path.open("wb") as raw_f:
        for chunk_ord, d in enumerate(docs):
            raw_bytes = str(d["text"]).encode("utf-8")
            raw_f.write(raw_bytes)
            doc_id = str(d["doc_id"])
            root_id = f"{doc_id}::root"
            cid = f"{doc_id}::root::c_0"
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    corpus_version,
                    "synthetic",
                    "dv_001",
                    f"test://{doc_id}",
                    "FLAT_TEXT",
                    str(d["title"]),
                    raw_offset,
                    len(raw_bytes),
                    root_id,
                    "{}",
                    "2026-01-01T00:00:00Z",
                ),
            )
            conn.execute(
                "INSERT INTO doc_tree_nodes VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    root_id,
                    corpus_version,
                    doc_id,
                    "dv_001",
                    0,
                    "DOCUMENT_ROOT",
                    str(d["title"]),
                    str(d["title"]),
                    None,
                    None,
                    None,
                    "[]",
                    json.dumps([cid]),
                    0,
                    None,
                    0,
                    len(raw_bytes),
                    0,
                    len(raw_bytes),
                    "{}",
                ),
            )
            conn.execute(
                "INSERT INTO spatial_chunks VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    chunk_ord,
                    corpus_version,
                    doc_id,
                    "dv_001",
                    root_id,
                    0,
                    str(d["title"]),
                    0,
                    len(raw_bytes),
                    f"[{d['title']}]\n",
                    None,
                    None,
                    None,
                    None,
                ),
            )
            raw_offset += len(raw_bytes)
    conn.commit()
    conn.close()

    manifest = {
        "corpus_version": corpus_version,
        "created_at": "2026-01-01T00:00:00Z",
        "sqlite_db_relpath": "spatial.sqlite",
        "active_lexical_profiles": {
            "statistical_bm25_v1": {
                "zvec_index_relpath": "bm25.zvec",
                "model_or_tokenizer_id": "sag2_v1",
                "vocab_checksum": "pending",
                "ready": False,
            },
            "neural_sparse_opensearch_v1": {
                "zvec_index_relpath": "neural_sparse.zvec",
                "model_or_tokenizer_id": (
                    "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
                ),
                "vocab_checksum": "pluggable_provider",
                "ready": False,
            },
        },
        "doc_count": len(docs),
        "chunk_count": len(docs),
    }
    (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    snapshot_indexer.build_snapshot_indexes(
        snap_dir, build_bm25=True, build_rg=True, build_sparse=False
    )

    daemon = search_daemon.M3DaemonState()
    try:
        daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "o_q",
                "method": "open_snapshot",
                "params": {"snapshot_dir": str(snap_dir), "open_sparse": False},
            }
        )
        resp = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "s_q",
                "method": "multi_condition_search",
                "params": {
                    "reason": "verify unique qi_2 stays inside top10 with consensus rank 1",
                    "profile": "statistical_bm25_v1",
                    "multi_qi_merge_policy": "RRF_WITH_PER_QI_QUOTA",
                    "top_k": 20,
                    "per_qi_quota": 2,
                    "sub_queries": [
                        {
                            "qi_id": "qi_0",
                            "target_slot_id": "slot_0",
                            "qi_text": "Atlas turbine consensus bridge coolant telemetry",
                            "conditions": [
                                {
                                    "condition_id": "c0",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": (
                                        "Atlas turbine consensus bridge coolant telemetry"
                                    ),
                                }
                            ],
                            "top_k_per_condition": 20,
                        },
                        {
                            "qi_id": "qi_1",
                            "target_slot_id": "slot_1",
                            "qi_text": "Atlas turbine consensus bridge coolant",
                            "conditions": [
                                {
                                    "condition_id": "c1",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "Atlas turbine consensus bridge coolant",
                                }
                            ],
                            "top_k_per_condition": 20,
                        },
                        {
                            "qi_id": "qi_2",
                            "target_slot_id": "slot_2",
                            "qi_text": "Kestrel chromium alloy XQ997",
                            "conditions": [
                                {
                                    "condition_id": "c2",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "Kestrel chromium alloy XQ997",
                                    "ripgrep_pattern": "XQ997",
                                }
                            ],
                            "top_k_per_condition": 20,
                        },
                    ],
                },
            }
        )
        assert resp["ok"] is True
        ranked_docs = [h["doc_id"] for h in resp["result"]["results"]]
        assert ranked_docs[0] == "doc_consensus_1"
        assert "doc_hop2_unique" in ranked_docs[:10]
    finally:
        daemon.close()


def test_m3_daemon_subprocess_stdio_purity() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "agent_retrieval.daemon.search_daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        req = {"rpc_version": "1.5.0", "request_id": "sub_1", "method": "ping", "params": {}}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
        line = proc.stdout.readline()
        parsed: dict[str, Any] = json.loads(line)
        assert parsed["rpc_version"] == "1.5.0"
        assert parsed["request_id"] == "sub_1"
        assert parsed["ok"] is True
        assert parsed["result"]["status"] == "ok"
        rc = proc.wait(timeout=5)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_serve_stdio_concurrent_multiplexing_and_pread(tmp_path: Path) -> None:
    import concurrent.futures
    import io
    import time

    snap_dir = _create_synthetic_snapshot(tmp_path)
    daemon = search_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir), "open_sparse": False})
        handle = daemon._resolve_snapshot({"snapshot_dir": str(snap_dir)})

        # Multi-threaded atomic pread verification
        def _read_doc(meta_key: str) -> str:
            doc = handle.docs[meta_key]
            return handle.read_bytes(doc.raw_bin_offset, doc.raw_byte_length).decode("utf-8")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(_read_doc, k)
                for _ in range(10)
                for k in ("doc_alpha", "doc_beta", "doc_gamma")
            ]
            texts = [f.result() for f in futs]
        assert any("Helios uses salt coolant" in t for t in texts)
        assert any("titanium valve V-9" in t for t in texts)
        assert any("deprecated coolant water" in t for t in texts)
    finally:
        daemon.close()

    # Concurrent serve_stdio out-of-order RPC multiplexing
    orig_dispatch = search_daemon.M3DaemonState.dispatch

    def _slow_dispatch(self: search_daemon.M3DaemonState, request: dict[str, Any]) -> dict[str, Any]:
        req_id = str(request.get("request_id") or "")
        if req_id == "c_slow":
            time.sleep(0.15)
        elif req_id.startswith("c_fast"):
            time.sleep(0.01)
        return orig_dispatch(self, request)

    in_lines = "\n".join(
        json.dumps({"rpc_version": "1.5.0", "request_id": rid, "method": "ping", "params": {}})
        for rid in ("c_slow", "c_fast_1", "c_fast_2", "c_fast_3")
    ) + "\n"
    out_buf = io.StringIO()
    orig_attr = search_daemon.M3DaemonState.dispatch
    search_daemon.M3DaemonState.dispatch = _slow_dispatch  # type: ignore[method-assign]
    try:
        t0 = time.perf_counter()
        rc = search_daemon.serve_stdio(io.StringIO(in_lines), out_buf, max_workers=4)
        elapsed = time.perf_counter() - t0
        assert rc == 0
        assert elapsed < 0.6
    finally:
        search_daemon.M3DaemonState.dispatch = orig_attr  # type: ignore[method-assign]

    resps = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(resps) == 4
    assert {r["request_id"] for r in resps} == {"c_slow", "c_fast_1", "c_fast_2", "c_fast_3"}
    assert all(r["ok"] is True for r in resps)
    # Because c_slow slept 0.15s and ran concurrently, at least one fast call completed before it.
    resp_order = [r["request_id"] for r in resps]
    assert resp_order[0] != "c_slow"


def test_select_large_scale_jev_pool_protects_sparse_and_dedups_docs(tmp_path: Path) -> None:
    snap_dir = _create_synthetic_snapshot(tmp_path)
    daemon = search_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir), "open_sparse": False})
        handle = daemon._resolve_snapshot({"snapshot_dir": str(snap_dir)})
        c_alpha_0 = handle.chunk_id_to_ord["doc_alpha::root::c_0"]
        c_alpha_1 = handle.chunk_id_to_ord["doc_alpha::root::c_1"]
        c_alpha_2 = handle.chunk_id_to_ord["doc_alpha::root::c_2"]
        c_beta_0 = handle.chunk_id_to_ord["doc_beta::root::c_0"]
        c_gamma_0 = handle.chunk_id_to_ord["doc_gamma::root::c_0"]

        # BM25-dominated RRF order puts all 3 chunks of doc_alpha ahead of doc_gamma_0,
        # while Sparse puts doc_gamma_0 #1. With limit=3, doc-diverse + channel protection
        # must include doc_alpha (1 chunk), doc_beta, and sparse's doc_gamma without duplicate alpha chunks.
        primary_pool = [c_alpha_0, c_alpha_1, c_alpha_2, c_beta_0, c_gamma_0]
        selected, filtered = daemon._select_large_scale_jev_pool(
            handle,
            primary_pool,
            [c_alpha_0],
            bm25_ords=[c_alpha_0, c_alpha_1, c_alpha_2],
            sparse_ords=[c_gamma_0, c_beta_0],
            l2_ords=[c_beta_0],
            limit=3,
        )
        assert set(selected) == {c_alpha_0, c_gamma_0, c_beta_0}
        assert len(selected) == 3
        assert filtered == 2
    finally:
        daemon.close()


def test_must_not_contain_excludes_doc_id_and_term_in_r0_and_sag2_r1(tmp_path: Path) -> None:
    snap_dir = _create_synthetic_snapshot(tmp_path)
    snapshot_indexer.build_snapshot_indexes(
        snap_dir, build_bm25=True, build_rg=True, build_sparse=False
    )
    daemon = search_daemon.M3DaemonState()
    try:
        open_resp = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "o_mn",
                "method": "open_snapshot",
                "params": {"snapshot_dir": str(snap_dir), "open_sparse": False},
            }
        )
        assert open_resp["ok"] is True

        # Exclude doc_alpha by exact doc_id and doc_gamma by keyword ("deprecated")
        # while enabling SAG2 R1 with mock_jev_scores so hop_new_ords is also checked.
        resp = daemon.dispatch(
            {
                "rpc_version": "1.5.0",
                "request_id": "s_mn",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "reason": "test must_not_contain doc_id and keyword exclusion",
                    "lexical_profile": "statistical_bm25_v1",
                    "enable_sag2": True,
                    "enable_jev_rerank": True,
                    "mock_jev_scores": {
                        "doc_alpha::root::c_0": 0.99,
                        "doc_beta::root::c_0": 0.85,
                        "doc_gamma::root::c_0": 0.90,
                    },
                    "top_k": 10,
                    "sub_queries": [
                        {
                            "qi_id": "q1",
                            "target_slot_id": "slot_1",
                            "qi_text": "coolant titanium",
                            "conditions": [
                                {
                                    "condition_id": "c1",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "coolant titanium",
                                    "must_not_contain": ["doc_alpha", "deprecated"],
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        returned_doc_ids = {h["doc_id"] for h in resp["result"]["results"]}
        assert "doc_alpha" not in returned_doc_ids
        assert "doc_gamma" not in returned_doc_ids
        assert "doc_beta" in returned_doc_ids
    finally:
        daemon.close()
