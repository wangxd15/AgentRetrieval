"""Unit tests for mmap Block-Max WAND sparse inverted index (`neural_sparse.inv`)."""

from __future__ import annotations

import concurrent.futures
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from agent_retrieval.config.settings import Settings
from agent_retrieval.daemon.search_daemon import M3DaemonState
from agent_retrieval.storage import sparse_inverted_index, zvec_index


def _make_synthetic_corpus(
    num_docs: int = 2000, vocab_size: int = 500, seed: int = 20261129
) -> tuple[list[dict[int, float]], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    docs: list[dict[int, float]] = []
    b_docs: list[np.ndarray] = []
    b_tids: list[np.ndarray] = []
    b_vals: list[np.ndarray] = []

    # Zipf-skewed probabilities so head terms span many 128-entry blocks while tail terms are sparse.
    probs = 1.0 / np.power(np.arange(1, vocab_size + 1, dtype=np.float64), 0.9)
    probs /= probs.sum()

    for ord_val in range(num_docs):
        if ord_val in (50, 51, 52):
            # Force exact score ties on terms 0 and 1 across adjacent/non-adjacent docs.
            vec = {0: 1.5, 1: 0.5, 10 + ord_val: 0.1}
        else:
            nnz = int(rng.integers(12, 48))
            tids = rng.choice(vocab_size, size=nnz, replace=False, p=probs)
            tids.sort()
            vals = rng.uniform(0.05, 2.5, size=nnz).astype(np.float32)
            vec = {int(t): float(w) for t, w in zip(tids, vals, strict=True)}
        docs.append(vec)
        items = sorted(vec.items())
        cnt = len(items)
        b_docs.append(np.full(cnt, ord_val, dtype=np.int32))
        b_tids.append(np.fromiter((k for k, _ in items), dtype=np.int32, count=cnt))
        b_vals.append(np.fromiter((v for _, v in items), dtype=np.float32, count=cnt))

    batches = [
        (
            np.concatenate(b_docs[i : i + 250]),
            np.concatenate(b_tids[i : i + 250]),
            np.concatenate(b_vals[i : i + 250]),
        )
        for i in range(0, num_docs, 250)
    ]
    return docs, batches


def _brute_force_ip(
    docs: list[dict[int, float]],
    query_vec: dict[int, float],
    *,
    topk: int,
    allowed: set[int] | None = None,
) -> list[zvec_index.ZvecHit]:
    scored: list[tuple[float, int]] = []
    q_items = [(int(t), float(w)) for t, w in query_vec.items() if float(w) > 0.0]
    for ord_val, dvec in enumerate(docs):
        if allowed is not None and ord_val not in allowed:
            continue
        score = 0.0
        for tid, qw in q_items:
            dw = dvec.get(tid)
            if dw is not None:
                score += qw * float(np.float32(dw))
        if score > 0.0:
            scored.append((score, ord_val))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [zvec_index.ZvecHit(pk=d, score=float(np.float32(s))) for s, d in scored[:topk]]


def _assert_hits_exact(actual: list[zvec_index.ZvecHit], expected: list[zvec_index.ZvecHit]) -> None:
    assert [h.pk for h in actual] == [h.pk for h in expected]
    for h_act, h_exp in zip(actual, expected, strict=True):
        assert h_act.score == pytest.approx(h_exp.score, rel=1e-5, abs=1e-5)


def test_bmw_exact_equivalence_and_numpy_fallback(tmp_path: Path) -> None:
    docs, batches = _make_synthetic_corpus(num_docs=2000, vocab_size=500)
    inv_path = tmp_path / "neural_sparse.inv"
    stats = sparse_inverted_index.build_from_batches(
        inv_path, num_docs=len(docs), vocab_size=500, batches=batches
    )
    assert stats["num_docs"] == 2000
    assert stats["total_blocks"] > 0

    rng = np.random.default_rng(99)
    queries: list[dict[int, float]] = [
        {0: 1.0, 1: 1.0},  # Exact tie across docs 50, 51, 52 + multi-block Zipf terms
        {0: 2.3},  # Single dense term across ~16 blocks
        {499: 1.5, 498: 0.8},  # Tail rare terms
        {99999: 1.0},  # Out-of-vocab term
    ]
    for _ in range(15):
        tids = rng.choice(500, size=int(rng.integers(3, 25)), replace=False)
        queries.append({int(t): float(rng.uniform(0.1, 2.0)) for t in tids})

    idx_cpp = sparse_inverted_index.SparseInvertedIndex.open_read_only(inv_path, use_cpp=True)
    idx_np = sparse_inverted_index.SparseInvertedIndex.open_read_only(inv_path, use_cpp=False)
    try:
        for q in queries:
            for topk in (1, 10, 40):
                expected = _brute_force_ip(docs, q, topk=topk)
                got_cpp = idx_cpp.query(q, topk=topk)
                got_np = idx_np.query(q, topk=topk)
                _assert_hits_exact(got_cpp, expected)
                _assert_hits_exact(got_np, expected)
    finally:
        idx_cpp.close()
        idx_np.close()


def test_bmw_allowed_chunk_ords_filters_and_multithreaded_reads(tmp_path: Path) -> None:
    docs, batches = _make_synthetic_corpus(num_docs=2000, vocab_size=500)
    inv_path = tmp_path / "neural_sparse.inv"
    sparse_inverted_index.build_from_batches(
        inv_path, num_docs=len(docs), vocab_size=500, batches=batches
    )

    idx_cpp = sparse_inverted_index.SparseInvertedIndex.open_read_only(inv_path, use_cpp=True)
    idx_np = sparse_inverted_index.SparseInvertedIndex.open_read_only(inv_path, use_cpp=False)
    try:
        q = {0: 1.2, 1: 0.9, 3: 1.4, 7: 0.7, 25: 1.1}
        filter_sets = [
            set(),
            {50, 51, 52, 999},  # Small subset (<= 256 fast path)
            set(range(10, 1800, 3)),  # > 256 binary-search/bitset path
            set(range(0, 1250)),  # > 1024 bitset path
            {1999999},  # Out of range / disjoint
        ]
        for fset in filter_sets:
            expected = _brute_force_ip(docs, q, topk=25, allowed=fset)
            _assert_hits_exact(idx_cpp.query(q, topk=25, allowed_chunk_ords=fset), expected)
            _assert_hits_exact(idx_np.query(q, topk=25, allowed_chunk_ords=fset), expected)

        # Verify lock-free multi-threaded C++ queries return identical Top-K across 8 threads
        expected_unfiltered = _brute_force_ip(docs, q, topk=30)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(idx_cpp.query, q, topk=30) for _ in range(32)]
            for fut in futs:
                _assert_hits_exact(fut.result(), expected_unfiltered)
    finally:
        idx_cpp.close()
        idx_np.close()


def test_build_from_zvec_and_daemon_prefers_sparse_inv(tmp_path: Path) -> None:
    snap_dir = tmp_path / "snap_test"
    snap_dir.mkdir(parents=True)

    # Create minimal spatial.sqlite + raw_utf8.bin + manifest.json
    raw_text = b"alpha beta gamma\ndelta epsilon zeta\n"
    (snap_dir / "raw_utf8.bin").write_bytes(raw_text)
    (snap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "corpus_version": "snap_test_v1",
                "active_lexical_profiles": {"neural_sparse_opensearch_v1": {"ready": True}},
            }
        ),
        encoding="utf-8",
    )
    conn = sqlite3.connect(str(snap_dir / "spatial.sqlite"))
    try:
        conn.executescript(
            """
            CREATE TABLE documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT,
                raw_bin_offset INTEGER,
                raw_byte_length INTEGER,
                native_metadata_json TEXT,
                created_at TEXT
            );
            CREATE TABLE spatial_chunks (
                chunk_ord INTEGER PRIMARY KEY,
                chunk_id TEXT,
                doc_id TEXT,
                section_id TEXT,
                ord_in_section INTEGER,
                heading_path TEXT,
                start_byte INTEGER,
                end_byte INTEGER,
                prev_chunk_id TEXT,
                next_chunk_id TEXT,
                epistemic_hint TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO documents VALUES ('d0', 'Doc 0', 0, ?, '{}', '2026-01-01')",
            (len(raw_text),),
        )
        conn.execute(
            "INSERT INTO spatial_chunks VALUES (0, 'd0::root::c_0', 'd0', 'd0::root', 0, 'Doc 0', 0, 16, NULL, 'd0::root::c_1', NULL)"
        )
        conn.execute(
            "INSERT INTO spatial_chunks VALUES (1, 'd0::root::c_1', 'd0', 'd0::root', 1, 'Doc 0', 17, ?, 'd0::root::c_0', NULL, NULL)",
            (len(raw_text),),
        )
        conn.commit()
    finally:
        conn.close()

    # Create Zvec sparse collection and convert via build_from_zvec
    zvec_dir = snap_dir / "neural_sparse.zvec"
    col = zvec_index.create_sparse(zvec_dir)
    zvec_index.insert_sparse_batch(col, [(0, {5: 1.2, 9: 0.4}), (1, {5: 0.3, 12: 2.1})])
    zvec_index.flush_optimize_close(col)

    inv_path = snap_dir / "neural_sparse.inv"
    tel = sparse_inverted_index.build_from_zvec(zvec_dir, inv_path, vocab_size=64)
    assert tel["num_docs"] == 2
    assert inv_path.is_file()

    # Daemon open_snapshot must prefer neural_sparse.inv over neural_sparse.zvec
    daemon = M3DaemonState(Settings(var_dir=tmp_path))
    try:
        res = daemon.open_snapshot({"snapshot_dir": str(snap_dir), "open_sparse": True})
        assert res["neural_sparse_ready"] is True
        handle = daemon._resolve_snapshot({"snapshot_dir": str(snap_dir)})
        assert handle.sparse_inv is not None
        assert handle.sparse_col is None
        hits = handle.sparse_inv.query({5: 1.0}, topk=5)
        assert [(h.pk, round(h.score, 3)) for h in hits] == [(0, 1.2), (1, 0.3)]
    finally:
        daemon.close()
