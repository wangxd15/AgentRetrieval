"""Unit tests for W-B: term_stats, LocalWindow, SAG2, NeuralSparse & validate_slot_graph RPC."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from agent_retrieval.daemon import search_daemon as m3_daemon, snapshot_indexer
from agent_retrieval.storage import phrase as phrase_storage
from agent_retrieval.storage import sidecar, zvec_index
from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.strategy import jev_config as jev


def _create_synthetic_snapshot(
    root: Path,
    docs: list[dict[str, Any]],
    *,
    name: str = "snap_w5_test",
) -> Path:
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
            chunk_spans: list[tuple[str, str, str, int, int, str | None, str | None, str]] = []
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
                chunk_spans.append((cid, sid, hpath, start_b, end_b, prev_id, next_id, txt))

            doc_bytes = b"".join(chunk_parts)
            raw_f.write(doc_bytes)
            doc_id = str(d["doc_id"])
            root_id = f"{doc_id}::root"
            meta = d.get("native_metadata") or {}
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    name,
                    "synthetic",
                    "dv_001",
                    f"test://{doc_id}",
                    str(d.get("doc_type", "FLAT_TEXT")),
                    str(d["title"]),
                    raw_offset,
                    len(doc_bytes),
                    root_id,
                    json.dumps(meta),
                    str(meta.get("timestamp", "2024-06-01")),
                ),
            )
            seen_secs: set[str] = set()
            for ord_in_sec, (cid, sid, hpath, sb, eb, prev_id, next_id, txt) in enumerate(
                chunk_spans
            ):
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

    manifest = {
        "corpus_version": name,
        "benchmark_id": "synthetic",
        "doc_count": len(docs),
        "chunk_count": chunk_ord,
        "active_lexical_profiles": {
            "statistical_bm25_v1": {"ready": False},
            "neural_sparse_opensearch_v1": {"ready": False},
        },
    }
    (snap_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return snap_dir


def test_build_term_stats_db_honors_pure_body_and_sidecar_contracts(tmp_path: Path) -> None:
    docs = [
        {
            "doc_id": "doc_1",
            "title": "TitleOnlyTokenAlpha Reactor Guide",
            "native_metadata": {"source": "confluence", "env": "prod"},
            "chunks": [
                (
                    "doc_1::root::c_0",
                    "doc_1::root",
                    "TitleOnlyTokenAlpha Reactor Guide > HeadingOnlyTokenBeta",
                    "Helios uses lithium beryllium fluoride coolant loop.",
                ),
                (
                    "doc_1::root::c_1",
                    "doc_1::root",
                    "TitleOnlyTokenAlpha Reactor Guide > Safety",
                    "Cryogenic backup loop holds helium reserve.",
                ),
            ],
        },
        {
            "doc_id": "doc_2",
            "title": "Operations Log",
            "native_metadata": {"source": "slack"},
            "chunks": [
                (
                    "doc_2::root::c_0",
                    "doc_2::root",
                    "Operations Log > Night Shift",
                    "Helios loop temperature remained nominal.",
                )
            ],
        },
    ]
    snap_dir = _create_synthetic_snapshot(tmp_path, docs, name="snap_ts")
    report = snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)
    assert report.bm25_built is True
    assert report.term_stats_built is True
    assert report.term_stats_telemetry is not None
    assert (snap_dir / "term_stats.sqlite").is_file()
    assert not list(snap_dir.glob("term_stats.sqlite.tmp.*"))

    with sidecar.open_read_only(snap_dir / "term_stats.sqlite") as conn:
        assert sidecar.check(conn) is None
        meta = sidecar.read_meta(conn)
        assert meta["n_docs"] == 2
        assert meta["n_chunks"] == 3
        assert sidecar.count_chunks(conn) == 3

        dfs = sidecar.df_body(
            conn,
            ["helios", "loop", "titleonlytokenalpha", "headingonlytokenbeta", "lithium"],
        )
        # Pure-body invariant: title-only and heading-only tokens have df_body == 0!
        assert dfs["titleonlytokenalpha"] == 0
        assert dfs["headingonlytokenbeta"] == 0
        assert dfs["helios"] == 2
        assert dfs["loop"] == 3
        assert dfs["lithium"] == 1

        # Phrase candidate postings intersection from term_stats.sqlite works directly
        cands = phrase_storage._body_candidates(conn, ("lithium", "beryllium"))
        assert cands == [0]

        # tf_title / tf_heading were still recorded while tf_body remained pure
        row = conn.execute(
            "SELECT tf_title, tf_heading, tf_body FROM tf WHERE chunk_ord = 0 AND term = ?",
            ("titleonlytokenalpha",),
        ).fetchone()
        assert row == (1, 0, 0)


def test_local_window_full_corpus_scan_and_multi_window_preservation(tmp_path: Path) -> None:
    docs: list[dict[str, Any]] = []
    # 550 early docs match primary anchor "ValveX"; old limit*3 cutoff missed doc_0590!
    for i in range(550):
        docs.append(
            {
                "doc_id": f"doc_{i:04d}",
                "title": f"Confluence Spec {i}",
                "native_metadata": {"source": "confluence"},
                "chunks": [
                    (
                        f"doc_{i:04d}::s0::c_0",
                        f"doc_{i:04d}::s0",
                        f"Confluence Spec {i}",
                        f"Standard ValveX assembly specification sheet entry {i}.",
                    )
                ],
            }
        )

    # Doc after 550 docs with Slack metadata and TWO co-occurring windows in one section
    # separated by unrelated middle boilerplate chunks (must NOT drop second window).
    docs.append(
        {
            "doc_id": "doc_0590",
            "title": "Slack Ops Thread 590",
            "native_metadata": {"source": "slack"},
            "chunks": [
                (
                    "doc_0590::s0::c_0",
                    "doc_0590::s0",
                    "Slack Ops Thread 590",
                    "Incident window alpha: ValveX ruptured at 650 Celsius peak pressure.",
                ),
                (
                    "doc_0590::s0::c_1",
                    "doc_0590::s0",
                    "Slack Ops Thread 590",
                    "Unrelated shift handoff chatter without target markers.",
                ),
                (
                    "doc_0590::s0::c_2",
                    "doc_0590::s0",
                    "Slack Ops Thread 590",
                    "Routine maintenance checklist verified.",
                ),
                (
                    "doc_0590::s0::c_3",
                    "doc_0590::s0",
                    "Slack Ops Thread 590",
                    "Incident window omega: secondary ValveX bypass reached 650 Celsius too.",
                ),
            ],
        }
    )

    # Doc with >5 lines matching primary anchor; co-occurrence on line 8 (old -m 4 missed this)
    many_lines = "\n".join(
        [f"Line {k}: ValveX sensor tick." for k in range(7)]
        + ["Line 7: ValveX alarm triggered 650 Celsius overrun."]
    )
    docs.append(
        {
            "doc_id": "doc_0591",
            "title": "Telemetry Tail Log",
            "native_metadata": {"source": "slack"},
            "chunks": [
                (
                    "doc_0591::s0::c_0",
                    "doc_0591::s0",
                    "Telemetry Tail Log",
                    many_lines,
                )
            ],
        }
    )

    snap_dir = _create_synthetic_snapshot(tmp_path, docs, name="snap_lw")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})

        # 1) Small top_k=5 where old limit*3=15/30 stopped in doc_0000..0030;
        # also window_logic WITHOUT ripgrep_pattern + SECTION unit + same-doc multi-window!
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "lw_full",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "qi_lw",
                            "qi_text": "ValveX temperature anomaly",
                            "conditions": [
                                {
                                    "condition_id": "c_lw",
                                    "strictness_tier": "STRICT",
                                    "lexical_chunk_query": "ValveX 650 Celsius",
                                    "active_hop_window_logic": {
                                        "window_unit": "SECTION",
                                        "must_cooccur_all": ["ValveX", "650 Celsius"],
                                    },
                                }
                            ],
                            "top_k_per_condition": 5,
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        res = resp["result"]
        hit_chunks = [h["chunk_id"] for h in res["results"]]
        hit_docs = {h["doc_id"] for h in res["results"]}
        assert "doc_0590" in hit_docs
        assert "doc_0591" in hit_docs
        assert "doc_0590::s0::c_0" in hit_chunks
        assert "doc_0590::s0::c_3" in hit_chunks
        assert res["local_window_hits"] >= 3

        # 2) Bounded window_tokens + Metadata pushdown excludes doc_0591 on doc_0590
        resp_tok = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "lw_tok",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "hard_scope_filter": {
                        "doc_ids": ["doc_0590"],
                        "must_match_metadata": {"source": "slack"},
                    },
                    "sub_queries": [
                        {
                            "qi_id": "qi_tok",
                            "qi_text": "ValveX Celsius",
                            "conditions": [
                                {
                                    "condition_id": "c_tok",
                                    "strictness_tier": "STRICT",
                                    "lexical_chunk_query": "ValveX 650 Celsius",
                                    "ripgrep_pattern": "ValveX",
                                    "active_hop_window_logic": {
                                        "window_unit": "TOKEN_WINDOW",
                                        "window_tokens": 12,
                                        "must_cooccur_all": ["650 Celsius"],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp_tok["ok"] is True
        tok_chunks = [h["chunk_id"] for h in resp_tok["result"]["results"]]
        assert "doc_0590::s0::c_0" in tok_chunks
        assert "doc_0590::s0::c_3" in tok_chunks
    finally:
        daemon.close()


def test_real_sag2_expansion_two_round_and_top5_seed_protection(tmp_path: Path) -> None:
    docs: list[dict[str, Any]] = []

    # 6 strong R0 seeds for "quantum cryogenic magnet"; 0..4 share rare "Nb3Sn" & "Tokamak"
    for i in range(6):
        bridge_clause = (
            "The quantum cryogenic magnet uses Nb3Sn Superconductor windings inside Tokamak Coil."
            if i < 5
            else "The quantum cryogenic magnet uses standard copper busbars."
        )
        docs.append(
            {
                "doc_id": f"seed_doc_{i}",
                "title": f"Cryo Magnet Seed {i}",
                "chunks": [
                    (
                        f"seed_doc_{i}::s0::c_0",
                        f"seed_doc_{i}::s0",
                        f"Cryo Magnet Seed {i}",
                        f"{bridge_clause} Operating field calibration run {i}.",
                    )
                ],
            }
        )

    # Multi-hop Hop-2 target doc: ZERO occurrences of Q0 words ("quantum", "cryogenic", "magnet"),
    # ONLY contains the expansion terms ("Nb3Sn", "Superconductor", "Tokamak Coil")!
    docs.append(
        {
            "doc_id": "hop2_bridge_doc",
            "title": "Material Discovery Note",
            "chunks": [
                (
                    "hop2_bridge_doc::s0::c_0",
                    "hop2_bridge_doc::s0",
                    "Material Discovery Note",
                    (
                        "Nb3Sn Superconductor fabrication inside Tokamak Coil "
                        "reached critical quench threshold at 18 Kelvin."
                    ),
                )
            ],
        }
    )

    # Extra R1 noise docs boosting "nb3sn" / "superconductor" so naive fusion evicts R0 seeds
    for j in range(8):
        docs.append(
            {
                "doc_id": f"r1_noise_{j}",
                "title": f"Superconductor Catalog {j}",
                "chunks": [
                    (
                        f"r1_noise_{j}::s0::c_0",
                        f"r1_noise_{j}::s0",
                        f"Superconductor Catalog {j}",
                        (
                            "Nb3Sn Nb3Sn Nb3Sn Superconductor Superconductor "
                            "Tokamak Tokamak batch inventory."
                        ),
                    )
                ],
            }
        )

    # Background filler docs so IDF for Nb3Sn / Tokamak / Superconductor exceeds common words
    for k in range(25):
        docs.append(
            {
                "doc_id": f"filler_{k}",
                "title": f"General Note {k}",
                "chunks": [
                    (
                        f"filler_{k}::s0::c_0",
                        f"filler_{k}::s0",
                        f"General Note {k}",
                        (
                            "Routine facility notice covering power cooling "
                            f"standard operations number {k}."
                        ),
                    )
                ],
            }
        )

    snap_dir = _create_synthetic_snapshot(tmp_path, docs, name="snap_sag2")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})

        # Run real SAG2 (enable_entity_expansion=True) with top_k=7.
        # R0 has 6 seeds (top PROTECTED=5), and R1 boosts hop2_bridge_doc + 8 noise docs.
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "sag2_real",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 7,
                    "enable_entity_expansion": True,
                    "original_query": "quantum cryogenic magnet",
                    "sub_queries": [
                        {
                            "qi_id": "qi_0",
                            "qi_text": "quantum cryogenic magnet",
                            "conditions": [
                                {
                                    "condition_id": "c_q0",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "quantum cryogenic magnet",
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
        assert res["lexical_profile_id"] == "statistical_bm25_v1"
        assert len(res["expanded_terms"]) >= 1
        lowered_exp = [t.lower() for t in res["expanded_terms"]]
        assert any("nb3sn" in t or "superconductor" in t or "tokamak" in t for t in lowered_exp)

        # Verify top PROTECTED=5 R0 seeds were recorded and NOT evicted by the 8 boosted R1 docs
        protected_docs = res["protected_seed_doc_ids"]
        assert len(protected_docs) == jev.PROTECTED
        final_docs = [h["doc_id"] for h in res["results"]]
        for p_doc in protected_docs:
            assert p_doc in final_docs, f"Protected R0 seed {p_doc} was evicted by R1: {final_docs}"

        # With enable_jev_rerank=True + mock_jev_scores boosting R1 bridge doc and tanking R0
        # seeds, faithful SAG2-style JEV reranking MUST elevate hop2_bridge_doc (0.99) and
        # 0.95 R1 candidates above 0.05 R0 seeds instead of hard-pinning low R0 heads.
        mock_scores = {f"seed_doc_{i}::s0::c_0": 0.05 for i in range(6)}
        mock_scores["hop2_bridge_doc::s0::c_0"] = 0.99
        for j in range(8):
            mock_scores[f"r1_noise_{j}::s0::c_0"] = 0.95

        resp_jev = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "sag2_jev",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 7,
                    "enable_entity_expansion": True,
                    "enable_jev_rerank": True,
                    "mock_jev_scores": mock_scores,
                    "original_query": "quantum cryogenic magnet",
                    "sub_queries": [
                        {
                            "qi_id": "qi_0",
                            "qi_text": "quantum cryogenic magnet",
                            "conditions": [
                                {
                                    "condition_id": "c_q0",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "quantum cryogenic magnet",
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp_jev["ok"] is True
        jev_docs = [h["doc_id"] for h in resp_jev["result"]["results"]]
        assert len(jev_docs) == 7
        assert len(resp_jev["result"]["protected_seed_doc_ids"]) == jev.PROTECTED
        assert jev_docs[0] == "hop2_bridge_doc"
        assert all(d == "hop2_bridge_doc" or d.startswith("r1_noise_") for d in jev_docs)
    finally:
        daemon.close()


def test_neural_sparse_sanitization_and_orthogonal_dispatch(tmp_path: Path) -> None:
    raw = (
        '"Helios" AND ("coolant leak" OR V-9) NOT deprecated '
        "&& || metadata:source=slack metadata.channel:'eng-ops' O'Brien"
    )
    cleaned = m3_daemon.sanitize_neural_sparse_query(raw)
    assert cleaned == "Helios coolant leak V-9 deprecated O'Brien"
    # Natural-language lowercase "and"/"or"/"not" stay untouched
    assert (
        m3_daemon.sanitize_neural_sparse_query("why did valve and pump not fail")
        == "why did valve and pump not fail"
    )

    # Test orthogonal dispatch of neural_sparse_opensearch_v1 with Metadata + LocalWindow + SAG2
    docs = [
        {
            "doc_id": "doc_prod",
            "title": "Helios Valve Log",
            "native_metadata": {"source": "slack"},
            "chunks": [
                (
                    "doc_prod::s0::c_0",
                    "doc_prod::s0",
                    "Helios Valve Log",
                    "Helios safety valve V-9 coolant leak detected beside Zirconium pump.",
                )
            ],
        },
        {
            "doc_id": "doc_bridge",
            "title": "Pump Spec",
            "native_metadata": {"source": "slack"},
            "chunks": [
                (
                    "doc_bridge::s0::c_0",
                    "doc_bridge::s0",
                    "Pump Spec",
                    "Zirconium impeller tolerance calibration manual.",
                )
            ],
        },
        {
            "doc_id": "doc_dev",
            "title": "Staging Noise",
            "native_metadata": {"source": "dev"},
            "chunks": [
                (
                    "doc_dev::s0::c_0",
                    "doc_dev::s0",
                    "Staging Noise",
                    "Helios valve V-9 coolant leak in staging.",
                )
            ],
        },
    ]
    snap_dir = _create_synthetic_snapshot(tmp_path, docs, name="snap_sparse")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)

    # Materialize a deterministic lightweight neural_sparse.zvec using mock sparse vectors
    vocab: dict[str, int] = {}

    def _mock_encode(text: str) -> dict[int, float]:
        vec: dict[int, float] = {}
        for tok in sag2_v1.tokens(text):
            tid = vocab.setdefault(tok, len(vocab) + 1)
            vec[tid] = vec.get(tid, 0.0) + 1.0
        return vec

    sparse_dir = snap_dir / "neural_sparse.zvec"
    col = zvec_index.create_sparse(sparse_dir)
    try:
        batch = []
        for idx, d in enumerate(docs):
            txt = f"{d['title']} {d['chunks'][0][3]}"
            batch.append((idx, _mock_encode(txt)))
        zvec_index.insert_sparse_batch(col, batch)
        zvec_index.flush_optimize_close(col)
    except Exception:
        col.close()
        raise

    recorded_queries: list[str] = []

    class _StubEncoder:
        def encode_query_dict(self, text: str) -> dict[int, float]:
            recorded_queries.append(text)
            return _mock_encode(text)

    daemon = m3_daemon.M3DaemonState()
    daemon._sparse_encoder = _StubEncoder()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir), "open_sparse": True})
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "sparse_ortho",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "neural_sparse_opensearch_v1",
                    "top_k": 5,
                    "enable_entity_expansion": True,
                    "original_query": (
                        '"Helios" AND (V-9 OR coolant) NOT deprecated metadata:source=slack'
                    ),
                    "hard_scope_filter": {
                        "must_match_metadata": {"source": "slack"},
                        "include_missing_metadata": False,
                    },
                    "sub_queries": [
                        {
                            "qi_id": "qi_sp",
                            "qi_text": '"Helios" AND (V-9 OR "coolant leak") metadata:source=slack',
                            "conditions": [
                                {
                                    "condition_id": "c_sp",
                                    "strictness_tier": "STRICT",
                                    "lexical_chunk_query": (
                                        '"Helios" AND ("coolant leak" OR V-9) NOT old'
                                    ),
                                    "active_hop_window_logic": {
                                        "window_unit": "SECTION",
                                        "must_cooccur_all": ["Helios", "V-9"],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        res = resp["result"]
        assert res["lexical_profile_id"] == "neural_sparse_opensearch_v1"
        assert res["sag2_used"] is True
        assert res["local_window_hits"] >= 1
        assert len(recorded_queries) >= 1
        for q_sent in recorded_queries:
            assert "AND" not in q_sent.split()
            assert "OR" not in q_sent.split()
            assert "NOT" not in q_sent.split()
            assert '"' not in q_sent
            assert "metadata:" not in q_sent

        hit_docs = [h["doc_id"] for h in res["results"]]
        assert "doc_prod" in hit_docs
        assert "doc_dev" not in hit_docs
        assert "doc_bridge" in hit_docs  # Rescued by SAG2 R1 over orthogonal neural_sparse!
    finally:
        daemon.close()


def test_validate_slot_graph_rpc_contract_and_dag_checks() -> None:
    daemon = m3_daemon.M3DaemonState()
    try:
        question = "What is the boiling point of the coolant used in Helios?"

        # 1) Valid 2-hop graph with resolved upstream slot providing resolved_entity provenance
        ok_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "vsg_ok",
                "method": "validate_slot_graph",
                "params": {
                    "question": question,
                    "slots": [
                        {
                            "slot_id": "s1",
                            "surface_form": "coolant used in Helios",
                            "question_template": "What is the coolant used in Helios?",
                            "depends_on": [],
                            "expected_type": "entity",
                            "resolved_entity": "FLiBe",
                            "status": "resolved",
                        },
                        {
                            "slot_id": "s2",
                            "surface_form": "boiling point of FLiBe",
                            "question_template": "What is the boiling point of {s1}?",
                            "depends_on": ["s1"],
                            "expected_type": "number",
                            "status": "pending",
                        },
                    ],
                },
            }
        )
        assert ok_resp["ok"] is True
        v_ok = ok_resp["result"]
        assert v_ok == {
            "valid": True,
            "errors": [],
            "ready_slot_ids": ["s2"],
            "active_slot_id": "s2",
        }

        # 2) All slots resolved -> ready_slot_ids=[], active_slot_id MUST be omitted (never None)
        done_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "vsg_done",
                "method": "validate_slot_graph",
                "params": {
                    "question": question,
                    "slots": [
                        {
                            "slot_id": "s1",
                            "surface_form": "coolant used in Helios",
                            "question_template": "What is the coolant used in Helios?",
                            "depends_on": [],
                            "resolved_entity": "FLiBe",
                            "status": "resolved",
                        }
                    ],
                },
            }
        )
        assert done_resp["ok"] is True
        assert done_resp["result"]["valid"] is True
        assert done_resp["result"]["ready_slot_ids"] == []
        assert "active_slot_id" not in done_resp["result"]

        # 3) Cyclic dependency rejected
        cyc_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "vsg_cyc",
                "method": "validate_slot_graph",
                "params": {
                    "question": question,
                    "slots": [
                        {
                            "slot_id": "s1",
                            "question_template": "What is the coolant used in Helios?",
                            "depends_on": ["s2"],
                            "status": "pending",
                        },
                        {
                            "slot_id": "s2",
                            "question_template": "What is the boiling point?",
                            "depends_on": ["s1"],
                            "status": "pending",
                        },
                    ],
                },
            }
        )
        assert cyc_resp["ok"] is True
        assert cyc_resp["result"]["valid"] is False
        assert "cycle" in cyc_resp["result"]["errors"]
        assert "forward_reference" in cyc_resp["result"]["errors"]
        assert cyc_resp["result"]["ready_slot_ids"] == []
        assert "active_slot_id" not in cyc_resp["result"]

        # 4) Ungrounded entity rejected ("Atlantis" not in question or ancestors)
        ungrounded_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "vsg_prov",
                "method": "validate_slot_graph",
                "params": {
                    "question": question,
                    "slots": [
                        {
                            "slot_id": "s1",
                            "surface_form": "Atlantis reactor",
                            "question_template": "What is the coolant of Atlantis?",
                            "depends_on": [],
                            "status": "pending",
                        }
                    ],
                },
            }
        )
        assert ungrounded_resp["ok"] is True
        assert ungrounded_resp["result"]["valid"] is False
        assert "provenance" in ungrounded_resp["result"]["errors"]

        # 5) Unknown dependency & unbound reference rejected
        missing_dep_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "vsg_dep",
                "method": "validate_slot_graph",
                "params": {
                    "question": question,
                    "slots": [
                        {
                            "slot_id": "s1",
                            "question_template": "What is the boiling point of ?s99?",
                            "depends_on": ["s99"],
                            "status": "pending",
                        }
                    ],
                },
            }
        )
        assert missing_dep_resp["ok"] is True
        assert missing_dep_resp["result"]["valid"] is False
        assert "unknown_dependency" in missing_dep_resp["result"]["errors"]

        # 6) Natural paraphrase question_template, omitted depends_on, and ReadReceipt accepted
        natural_resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "vsg_natural",
                "method": "validate_slot_graph",
                "params": {
                    "question": question,
                    "evidence_context": (
                        "Verified ReadReceipt states FLiBe boils at 1430 C in the Secondary Core."
                    ),
                    "slots": [
                        {
                            "slot_id": "s1",
                            "surface_form": "reactor coolant fluid",
                            "question_template": "Identify the primary coolant used in Helios",
                            "status": "resolved",
                            "resolved_entity": "FLiBe",
                        },
                        {
                            "slot_id": "s2",
                            "surface_form": "Secondary Core boiling threshold",
                            "question_template": (
                                "Find the boiling point temperature of {s1} in Secondary Core"
                            ),
                            "depends_on": ["s1"],
                            "status": "pending",
                        },
                    ],
                },
            }
        )
        assert natural_resp["ok"] is True
        assert natural_resp["result"]["valid"] is True, natural_resp["result"]
        assert natural_resp["result"]["active_slot_id"] == "s2"
    finally:
        daemon.close()


def test_logicalrag_cnf_groups_quorum_fallback_wiki_aliases_and_disable_switch(
    tmp_path: Path,
) -> None:
    """Verify LogicalRAG CNF must_cooccur_groups, quorum(2/3) Pigeonhole rescue, Wiki aliases, and disable switch."""
    docs: list[dict[str, Any]] = []
    for i in range(510):
        docs.append(
            {
                "doc_id": f"bg_{i:04d}",
                "title": f"Routine Service Note {i}",
                "chunks": [
                    (
                        f"bg_{i:04d}::s0::c_0",
                        f"bg_{i:04d}::s0",
                        f"Routine Service Note {i}",
                        f"Quarterly maintenance checklist completed for host node {i}.",
                    )
                ],
            }
        )

    docs.extend(
        [
            {
                "doc_id": "doc_cnf_target",
                "title": "Mid-market Tenant Load Report",
                "chunks": [
                    (
                        "doc_cnf_target::s0::c_0",
                        "doc_cnf_target::s0",
                        "Mid-market Tenant Load Report",
                        "Our B2B SaaS tenant hit a p99 SLA breach on Dec 28 during skewed prompt bursts.",
                    )
                ],
            },
            {
                "doc_id": "doc_partial_only",
                "title": "Other SaaS Report",
                "chunks": [
                    (
                        "doc_partial_only::s0::c_0",
                        "doc_partial_only::s0",
                        "Other SaaS Report",
                        "A B2B SaaS account updated billing cycles in November.",
                    )
                ],
            },
            {
                "doc_id": "wiki_entity::caroline",
                "title": "Caroline (LGBTQ Support Activist)",
                "native_metadata": {
                    "doc_kind": "wiki_card",
                    "wiki_card_type": "wiki_entity",
                    "linked_doc_ids": ["doc_conv_01"],
                },
                "chunks": [
                    (
                        "wiki_entity::caroline::s0::c_0",
                        "wiki_entity::caroline::s0",
                        "Caroline",
                        "Caroline attended the LGBTQ community support group.",
                    )
                ],
            },
            {
                "doc_id": "doc_conv_01",
                "title": "Session 4 Conversation",
                "chunks": [
                    (
                        "doc_conv_01::s0::c_0",
                        "doc_conv_01::s0",
                        "Session 4 Conversation",
                        "I attended the community support group meetup Tuesday and felt really welcomed.",
                    )
                ],
            },
        ]
    )

    snap_dir = _create_synthetic_snapshot(tmp_path, docs, name="snap_cnf_514")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)
    daemon = m3_daemon.M3DaemonState()
    try:
        daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
        # 1) Strict 3-group CNF with jargon/synonyms + regex rescues doc_cnf_target
        resp = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "cnf_1",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "qi_cnf",
                            "qi_text": "subscription software tail latency December",
                            "conditions": [
                                {
                                    "condition_id": "c_cnf",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "SaaS p99 SLA Dec 28",
                                    "active_hop_window_logic": {
                                        "window_unit": "DOC",
                                        "must_cooccur_groups": [
                                            ["SaaS", "subscription", "B2B"],
                                            ["p99", "tail latency", "SLA"],
                                            [r"Dec(?:ember)?\s*2[0-9]"],
                                        ],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp["ok"] is True
        res = resp["result"]
        hit_docs = [h["doc_id"] for h in res["results"]]
        assert "doc_cnf_target" in hit_docs
        assert "doc_partial_only" not in hit_docs
        assert res["local_window_hits"] >= 1
        assert any("pass=1 docs" in ex for ex in res.get("local_window_explain", []))

        # 2) Quorum fallback (2/3) when g0 is missing everywhere: Pigeonhole MUST rescue doc_cnf_target via g1 ∩ g2
        resp_q = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "cnf_quorum",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "qi_q",
                            "qi_text": "p99 SLA Dec 28",
                            "conditions": [
                                {
                                    "condition_id": "c_q",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "p99 SLA Dec 28",
                                    "active_hop_window_logic": {
                                        "window_unit": "DOC",
                                        "must_cooccur_groups": [
                                            ["NonExistentZebraToken"],
                                            ["p99", "SLA"],
                                            [r"Dec(?:ember)?\s*2[0-9]"],
                                        ],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp_q["ok"] is True
        res_q = resp_q["result"]
        assert "doc_cnf_target" in [h["doc_id"] for h in res_q["results"]]
        assert any("fallback=quorum(2/3)" in ex for ex in res_q.get("local_window_explain", []))

        # 3) Wiki-linked canonical alias bridging for colloquial doc_conv_01
        resp_w = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "cnf_wiki",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "sub_queries": [
                        {
                            "qi_id": "qi_w",
                            "qi_text": "Caroline LGBTQ support group meetup",
                            "conditions": [
                                {
                                    "condition_id": "c_w",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "support group meetup",
                                    "active_hop_window_logic": {
                                        "window_unit": "DOC",
                                        "include_linked_wiki_aliases": True,
                                        "must_cooccur_groups": [
                                            ["Caroline", "LGBTQ"],
                                            ["support group", "meetup"],
                                        ],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp_w["ok"] is True
        res_w = resp_w["result"]
        hit_docs_w = [h["doc_id"] for h in res_w["results"]]
        assert "doc_conv_01" in hit_docs_w
        assert "wiki_entity::caroline" not in hit_docs_w

        # 4) disable_local_window=True bypasses LocalWindow completely
        resp_off = daemon.dispatch(
            {
                "rpc_version": m3_daemon.RPC_VERSION,
                "request_id": "cnf_off",
                "method": "multi_condition_search",
                "params": {
                    "snapshot_dir": str(snap_dir),
                    "profile": "statistical_bm25_v1",
                    "top_k": 5,
                    "disable_local_window": True,
                    "sub_queries": [
                        {
                            "qi_id": "qi_off",
                            "qi_text": "SaaS billing November",
                            "conditions": [
                                {
                                    "condition_id": "c_off",
                                    "strictness_tier": "MODERATE",
                                    "lexical_chunk_query": "SaaS billing November",
                                    "active_hop_window_logic": {
                                        "window_unit": "DOC",
                                        "must_cooccur_groups": [["ImpossibleTokenXYZ"]],
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        assert resp_off["ok"] is True
        res_off = resp_off["result"]
        assert res_off["local_window_hits"] == 0
        assert "local_window_explain" not in res_off
        assert "doc_partial_only" in [h["doc_id"] for h in res_off["results"]]
    finally:
        daemon.close()
