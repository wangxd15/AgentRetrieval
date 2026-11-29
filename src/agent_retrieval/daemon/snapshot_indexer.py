"""Materialize Stage W1.2/W1.3 derived snapshot artifacts (`bm25.zvec`, `rg_docs`, sparse).

Reads the canonical Stage W1.1 outputs (`spatial.sqlite`, `raw_utf8.bin`, `manifest.json`) inside a
snapshot directory and atomically builds:
- `bm25.zvec`: SAG2-tokenized 2x title / 2x heading / 1x body FTS collection keyed by `chunk_ord`.
- `rg_docs/`: sharded raw document UTF-8 files (`<doc_ord // 1000>/<doc_ord>.txt`) + `doc_ords.json`
  for fast byte-exact `ripgrep 15.1` LocalWindow scanning.
- `neural_sparse.zvec`: batched CUDA OpenSearch sparse IP collection keyed by `chunk_ord`.
- `term_stats.sqlite`: sidecar-compatible corpus IDF/DF/TF statistics keyed by `chunk_ord`
  computed strictly from pure body slices (preserving the pure-body invariant).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from agent_retrieval.config.settings import REPO_ROOT, Settings
from agent_retrieval.contracts import canonical_scalar_json
from agent_retrieval.storage import sidecar, sparse_inverted_index, zvec_index
from agent_retrieval.storage.analyzer import sag2_v1

DEFAULT_VAR_DIR = REPO_ROOT / "var"
ALL_DEV_BENCHMARKS = (
    "musique",
    "wixqa",
    "longmemeval_v1",
    "longmemeval_s",
    "enterpriserag_bench",
    "herb",
    "qasper",
    "locomo",
    "memoryagentbench",
)
MAX_READ_RETRY_MB = 32
_AXTREE_NOISE_RE = re.compile(r"\b(?:live|atomic|relevant)=(?:'[^']*'|\"[^\"]*\")\s*")


@dataclass(frozen=True)
class IndexBuildReport:
    snapshot_dir: str
    corpus_version: str
    doc_count: int
    chunk_count: int
    bm25_built: bool
    rg_docs_built: bool
    sparse_built: bool
    bm25_telemetry: dict[str, Any] | None
    rg_telemetry: dict[str, Any] | None
    sparse_telemetry: dict[str, Any] | None
    term_stats_built: bool = False
    term_stats_telemetry: dict[str, Any] | None = None


def resolve_snapshot_dir(var_dir: Path, benchmark_or_dir: str) -> Path:
    """Resolve either an explicit snapshot path or `<var_dir>/snapshots/<benchmark>/current`."""
    candidate = Path(benchmark_or_dir)
    if candidate.exists() and (candidate / "spatial.sqlite").is_file():
        return candidate.resolve()
    snap_current = var_dir / "snapshots" / benchmark_or_dir / "current"
    if not snap_current.exists():
        raise FileNotFoundError(f"Snapshot directory not found: {snap_current}")
    resolved = snap_current.resolve()
    if not (resolved / "spatial.sqlite").is_file() or not (resolved / "raw_utf8.bin").is_file():
        raise FileNotFoundError(
            f"Incomplete snapshot at {resolved}: spatial.sqlite and raw_utf8.bin are required"
        )
    return resolved


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _replace_dir_atomic(tmp_dir: Path, target_dir: Path) -> None:
    backup_dir = target_dir.with_name(f"{target_dir.name}.bak.{os.getpid()}")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    moved_old = False
    try:
        if target_dir.exists():
            target_dir.rename(backup_dir)
            moved_old = True
        tmp_dir.rename(target_dir)
    except Exception:
        if moved_old and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    else:
        if moved_old and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _extract_heading_subpath(title: str, heading_path: str) -> str:
    if not heading_path or heading_path == title:
        return ""
    prefix = f"{title} > "
    if heading_path.startswith(prefix):
        return heading_path[len(prefix) :]
    return heading_path


def _parse_stage1_index_terms(meta_json_raw: str | None) -> str:
    """Extract optional Stage-1 `stage1_index_terms` from `documents.native_metadata_json`."""
    if not meta_json_raw:
        return ""
    try:
        parsed = json.loads(meta_json_raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    raw = parsed.get("stage1_index_terms")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else ""


def _parse_doc_stage1_spans(
    meta_json_raw: str | None,
) -> tuple[str, list[tuple[int, int, str]]]:
    """Parse `(fallback_index_terms, [(start_byte, end_byte, index_terms), ...])`."""
    if not meta_json_raw:
        return "", []
    try:
        parsed = json.loads(meta_json_raw)
    except json.JSONDecodeError:
        return "", []
    if not isinstance(parsed, dict):
        return "", []
    raw_fb = parsed.get("stage1_index_terms")
    fb_terms = str(raw_fb).strip() if isinstance(raw_fb, str) and raw_fb.strip() else ""

    raw_spans = parsed.get("stage1_section_spans_json")
    spans_list: Any = None
    if isinstance(raw_spans, str) and raw_spans.strip():
        try:
            spans_list = json.loads(raw_spans)
        except json.JSONDecodeError:
            spans_list = None
    elif isinstance(raw_spans, list):
        spans_list = raw_spans

    out_spans: list[tuple[int, int, str]] = []
    if isinstance(spans_list, list):
        for item in spans_list:
            if not isinstance(item, dict):
                continue
            try:
                sb = int(item.get("start_byte", 0))
                eb = int(item.get("end_byte", 0))
            except (TypeError, ValueError):
                continue
            terms = str(item.get("index_terms") or "").strip()
            if eb >= sb and terms:
                out_spans.append((sb, eb, terms))
    return fb_terms, out_spans


def _resolve_chunk_stage1_terms(
    fallback_terms: str,
    spans: list[tuple[int, int, str]],
    start_byte: int,
    end_byte: int,
) -> str:
    """Resolve section-aligned Stage-1 index terms for chunk `[start_byte, end_byte)`."""
    if not spans:
        return fallback_terms if int(start_byte) == 0 else ""
    sb = int(start_byte)
    eb = int(end_byte)
    best_terms = ""
    best_overlap = 0
    for s_start, s_end, terms in spans:
        if not terms:
            continue
        overlap = min(eb, s_end) - max(sb, s_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_terms = terms
    if best_overlap > 0 and best_terms:
        return best_terms
    mid = sb + max(0, (eb - sb) // 2)
    for s_start, s_end, terms in spans:
        if terms and s_start <= mid < s_end:
            return terms
    return next((terms for _, _, terms in spans if terms), fallback_terms)


def _open_readonly_sqlite(sqlite_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(sqlite_path), timeout=30.0)
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _read_raw_slice(raw_file: Any, raw_offset: int, start_byte: int, end_byte: int) -> bytes:
    length = max(0, end_byte - start_byte)
    if length <= 0:
        return b""
    raw_file.seek(raw_offset + start_byte)
    return raw_file.read(length)


def _build_rg_docs(snapshot_dir: Path, conn: sqlite3.Connection) -> dict[str, Any]:
    started = time.perf_counter()
    rg_dir = snapshot_dir / "rg_docs"
    tmp_dir = snapshot_dir / f"rg_docs.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    doc_ids: list[str] = []
    doc_titles: list[str] = []
    doc_byte_lengths: list[int] = []
    total_bytes = 0

    try:
        rows = conn.execute(
            "SELECT doc_id, title, raw_bin_offset, raw_byte_length "
            "FROM documents ORDER BY rowid ASC"
        )
        with (snapshot_dir / "raw_utf8.bin").open("rb") as raw_f:
            for doc_ord, (doc_id, title, raw_offset, raw_len) in enumerate(rows):
                shard_dir = tmp_dir / f"{doc_ord // 1000:04d}"
                shard_dir.mkdir(exist_ok=True)
                data = _read_raw_slice(raw_f, int(raw_offset), 0, int(raw_len))
                (shard_dir / f"{doc_ord}.txt").write_bytes(data)
                doc_ids.append(str(doc_id))
                doc_titles.append(str(title))
                doc_byte_lengths.append(int(raw_len))
                total_bytes += len(data)

        _write_json_atomic(
            tmp_dir / "doc_ords.json",
            {
                "doc_count": len(doc_ids),
                "doc_ids": doc_ids,
                "doc_titles": doc_titles,
                "doc_byte_lengths": doc_byte_lengths,
            },
        )
        _replace_dir_atomic(tmp_dir, rg_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    elapsed = max(1e-6, time.perf_counter() - started)
    telemetry = {
        "doc_count": len(doc_ids),
        "raw_bytes_materialized": total_bytes,
        "elapsed_s": round(elapsed, 3),
        "rg_docs_bytes": _dir_size_bytes(rg_dir),
    }
    return telemetry


def _build_bm25_index(snapshot_dir: Path, conn: sqlite3.Connection) -> dict[str, Any]:
    started = time.perf_counter()
    bm25_dir = snapshot_dir / "bm25.zvec"
    tmp_dir = snapshot_dir / f"bm25.zvec.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    chunk_count = 0
    total_index_tokens = 0
    col = None
    try:
        col = zvec_index.create(tmp_dir)
        rows = conn.execute(
            """
            SELECT
                c.chunk_ord,
                c.doc_id,
                d.title,
                c.heading_path,
                d.raw_bin_offset,
                c.start_byte,
                c.end_byte,
                d.native_metadata_json
            FROM spatial_chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            ORDER BY c.chunk_ord ASC
            """
        )
        batch: list[tuple[int, str]] = []
        stage1_toks_cache: dict[str, tuple[str, list[tuple[int, int, str]]]] = {}
        with (snapshot_dir / "raw_utf8.bin").open("rb") as raw_f:
            for (
                chunk_ord,
                doc_id,
                title,
                heading_path,
                raw_offset,
                start_byte,
                end_byte,
                meta_json_raw,
            ) in rows:
                doc_id_str = str(doc_id)
                if doc_id_str not in stage1_toks_cache:
                    stage1_toks_cache[doc_id_str] = _parse_doc_stage1_spans(meta_json_raw)
                fb_terms, doc_spans = stage1_toks_cache[doc_id_str]
                s1_raw = _resolve_chunk_stage1_terms(
                    fb_terms, doc_spans, int(start_byte), int(end_byte)
                )
                stage1_toks = sag2_v1.tokens(s1_raw) if s1_raw else ()
                body_bytes = _read_raw_slice(raw_f, int(raw_offset), int(start_byte), int(end_byte))
                body_text = _AXTREE_NOISE_RE.sub("", body_bytes.decode("utf-8", errors="replace"))
                heading_sub = _extract_heading_subpath(str(title), str(heading_path))
                title_toks = sag2_v1.tokens(str(title))
                heading_toks = sag2_v1.tokens(heading_sub) if heading_sub else ()
                body_toks = sag2_v1.tokens(body_text)
                effective_body_toks = (*body_toks, *stage1_toks) if stage1_toks else body_toks
                text = zvec_index.index_text(title_toks, heading_toks, effective_body_toks)
                total_index_tokens += (
                    2 * len(title_toks) + 2 * len(heading_toks) + len(effective_body_toks)
                )
                batch.append((int(chunk_ord), text))
                chunk_count += 1
                if len(batch) >= zvec_index.INSERT_BATCH:
                    zvec_index.insert_batch(col, batch)
                    batch.clear()
        if batch:
            zvec_index.insert_batch(col, batch)
            batch.clear()
        zvec_index.flush_optimize_close(col)
        col = None
        _replace_dir_atomic(tmp_dir, bm25_dir)
    except Exception:
        if col is not None:
            with contextlib.suppress(Exception):
                col.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    ro = zvec_index.open_read_only(bm25_dir)
    try:
        verified_docs = zvec_index.doc_count(ro)
    finally:
        ro.close()

    elapsed = max(1e-6, time.perf_counter() - started)
    telemetry = {
        "analyzer": "sag2_v1",
        "stopwords_sha256_prefix": sag2_v1.STOPWORDS_SHA256[:12],
        "chunk_count": chunk_count,
        "verified_zvec_docs": verified_docs,
        "total_weighted_tokens": total_index_tokens,
        "chunks_per_sec": round(chunk_count / elapsed, 1),
        "elapsed_s": round(elapsed, 3),
        "index_bytes": _dir_size_bytes(bm25_dir),
    }
    _write_json_atomic(snapshot_dir / "bm25_build_telemetry.json", telemetry)
    return telemetry


def _build_sparse_index(
    snapshot_dir: Path,
    conn: sqlite3.Connection,
    *,
    sparse_model_dir: Path,
    device: str | None,
    batch_size: int,
    max_length: int,
    top_k_terms: int,
) -> dict[str, Any]:
    import torch

    from agent_retrieval.storage.sprs_transformers import TransformerSparseEncoder

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if resolved_device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    encoder = TransformerSparseEncoder(sparse_model_dir, device=resolved_device)
    model_load_s = time.perf_counter() - t_load0

    started = time.perf_counter()
    sparse_dir = snapshot_dir / "neural_sparse.zvec"
    tmp_dir = snapshot_dir / f"neural_sparse.zvec.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    chunk_count = 0
    total_nnz = 0
    col = None
    try:
        col = zvec_index.create_sparse(tmp_dir)
        rows = conn.execute(
            """
            SELECT
                c.chunk_ord,
                c.doc_id,
                d.title,
                c.heading_path,
                d.raw_bin_offset,
                c.start_byte,
                c.end_byte,
                d.native_metadata_json
            FROM spatial_chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            ORDER BY c.chunk_ord ASC
            """
        )

        macro_buf: list[tuple[int, str]] = []
        insert_buf: list[tuple[int, dict[int, float]]] = []
        next_progress_log = 4096
        stage1_info_by_doc: dict[str, tuple[str, list[tuple[int, int, str]]]] = {}

        def flush_macro_buffer(enc: Any) -> None:
            nonlocal chunk_count, total_nnz, next_progress_log
            if not macro_buf:
                return
            # Length-sort chunks inside each 2048-doc window to minimize padding waste.
            macro_buf.sort(key=lambda item: len(item[1]))
            for start in range(0, len(macro_buf), batch_size):
                batch_items = macro_buf[start : start + batch_size]
                batch_ords = [item[0] for item in batch_items]
                batch_texts = [item[1] for item in batch_items]
                vecs = enc.encode_documents_batch(
                    batch_texts,
                    top_k_terms=top_k_terms,
                    max_length=max_length,
                )
                for ord_val, vec in zip(batch_ords, vecs, strict=True):
                    total_nnz += len(vec)
                    insert_buf.append((ord_val, vec))
                    chunk_count += 1
                while len(insert_buf) >= zvec_index.INSERT_BATCH:
                    write_batch = sorted(
                        insert_buf[: zvec_index.INSERT_BATCH], key=lambda p: p[0]
                    )
                    zvec_index.insert_sparse_batch(col, write_batch)
                    del insert_buf[: zvec_index.INSERT_BATCH]
                if chunk_count >= next_progress_log:
                    elapsed_so_far = max(1e-6, time.perf_counter() - started)
                    sys.stderr.write(
                        f"[snapshot_indexer] {snapshot_dir.name} sparse: "
                        f"{chunk_count} chunks ({chunk_count / elapsed_so_far:.1f}/s)\n"
                    )
                    sys.stderr.flush()
                    while next_progress_log <= chunk_count:
                        next_progress_log += 4096
            macro_buf.clear()

        with (snapshot_dir / "raw_utf8.bin").open("rb") as raw_f:
            for (
                chunk_ord,
                doc_id,
                title,
                heading_path,
                raw_offset,
                start_byte,
                end_byte,
                meta_json_raw,
            ) in rows:
                doc_id_str = str(doc_id)
                if doc_id_str not in stage1_info_by_doc:
                    stage1_info_by_doc[doc_id_str] = _parse_doc_stage1_spans(meta_json_raw)
                fb_terms, doc_spans = stage1_info_by_doc[doc_id_str]
                s1_terms = _resolve_chunk_stage1_terms(
                    fb_terms, doc_spans, int(start_byte), int(end_byte)
                )
                body_bytes = _read_raw_slice(raw_f, int(raw_offset), int(start_byte), int(end_byte))
                body_text = _AXTREE_NOISE_RE.sub("", body_bytes.decode("utf-8", errors="replace"))
                heading_sub = _extract_heading_subpath(str(title), str(heading_path))
                header = f"{title} | {heading_sub}" if heading_sub else str(title)
                if s1_terms:
                    header = (
                        f"{header}\n[Concepts: {s1_terms}]"
                        if header
                        else f"[Concepts: {s1_terms}]"
                    )
                doc_input = f"{header}\n{body_text}" if header else body_text
                macro_buf.append((int(chunk_ord), doc_input))
                if len(macro_buf) >= 2048:
                    flush_macro_buffer(encoder)

        flush_macro_buffer(encoder)
        if insert_buf:
            insert_buf.sort(key=lambda p: p[0])
            zvec_index.insert_sparse_batch(col, insert_buf)
            insert_buf.clear()

        zvec_index.flush_optimize_close(col)
        col = None
        _replace_dir_atomic(tmp_dir, sparse_dir)
    except Exception:
        if col is not None:
            with contextlib.suppress(Exception):
                col.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    ro = zvec_index.open_read_only(sparse_dir)
    try:
        verified_docs = zvec_index.doc_count(ro)
    finally:
        ro.close()

    inv_path = snapshot_dir / "neural_sparse.inv"
    inv_telemetry = sparse_inverted_index.build_from_zvec(
        sparse_dir, inv_path, vocab_size=len(encoder.vocabulary)
    )

    elapsed = max(1e-6, time.perf_counter() - started)
    max_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if resolved_device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    vocab_checksum = hashlib.sha256("\n".join(encoder.vocabulary).encode("utf-8")).hexdigest()[:12]
    telemetry = {
        "model_ref": encoder.model_ref,
        "model_dir": str(sparse_model_dir),
        "vocab_size": len(encoder.vocabulary),
        "vocab_checksum": vocab_checksum,
        "device": resolved_device,
        "batch_size": batch_size,
        "max_length": max_length,
        "top_k_terms": top_k_terms,
        "model_load_s": round(model_load_s, 3),
        "chunk_count": chunk_count,
        "verified_zvec_docs": verified_docs,
        "avg_nnz": round(total_nnz / max(1, chunk_count), 2),
        "chunks_per_sec": round(chunk_count / elapsed, 1),
        "elapsed_s": round(elapsed, 3),
        "index_bytes": _dir_size_bytes(sparse_dir),
        "inv_bytes": int(inv_telemetry["inv_bytes"]),
        "inv_build_s": float(inv_telemetry["elapsed_s"]),
        "max_vram_mb": max_vram_mb,
    }
    _write_json_atomic(snapshot_dir / "sparse_build_telemetry.json", telemetry)
    del encoder
    import gc

    gc.collect()
    if resolved_device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return telemetry


def _replace_file_atomic(tmp_file: Path, target_file: Path) -> None:
    fd = os.open(tmp_file, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_file, target_file)


def _encode_meta_value(value: Any) -> str:
    if value is None or isinstance(value, (bool, int, float, str)):
        return canonical_scalar_json(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _flush_term_stats_batches(
    out_conn: sqlite3.Connection,
    chunk_batch: list[tuple[Any, ...]],
    tf_batch: list[tuple[int, str, int, int, int]],
) -> None:
    if not chunk_batch and not tf_batch:
        return
    out_conn.execute("BEGIN")
    if chunk_batch:
        out_conn.executemany(
            "INSERT INTO chunk ("
            "ord, chunk_id, doc_ord, unit_id, chunk_order, heading_path_json, "
            "start_byte, end_byte, title_len, heading_len, body_len"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            chunk_batch,
        )
        chunk_batch.clear()
    if tf_batch:
        out_conn.executemany(
            "INSERT INTO tf (chunk_ord, term, tf_title, tf_heading, tf_body) "
            "VALUES (?, ?, ?, ?, ?)",
            tf_batch,
        )
        tf_batch.clear()
    out_conn.execute("COMMIT")


def _build_term_stats_db(
    snapshot_dir: Path,
    conn: sqlite3.Connection | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Materialize sidecar-compatible ``term_stats.sqlite`` using pure-body chunk slices.

    Reads ``documents`` + ``spatial_chunks`` from ``spatial.sqlite`` and pure body bytes
    ``[raw_bin_offset + start_byte : raw_bin_offset + end_byte]`` from ``raw_utf8.bin``.
    Honors the pure-body invariant: ``tf_body`` and ``df_body`` reflect ONLY body bytes,
    never repeated title or heading tokens.
    """
    snapshot_dir = Path(snapshot_dir)
    db_path = snapshot_dir / "term_stats.sqlite"
    telemetry_path = snapshot_dir / "term_stats_build_telemetry.json"
    if db_path.is_file() and not force:
        if telemetry_path.is_file():
            with contextlib.suppress(Exception):
                existing = json.loads(telemetry_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    return existing
        with sidecar.open_read_only(db_path) as ro:
            meta = sidecar.read_meta(ro)
            distinct_terms = int(ro.execute("SELECT COUNT(*) FROM term").fetchone()[0])
        return {
            "analyzer": "sag2_v1",
            "doc_count": int(meta.get("n_docs", 0)),
            "chunk_count": int(meta.get("n_chunks", 0)),
            "distinct_terms": distinct_terms,
            "body_total_len": int(meta.get("body_total_len", 0)),
            "index_total_len": int(meta.get("index_total_len", 0)),
            "db_bytes": db_path.stat().st_size,
            "reused_existing": True,
        }

    started = time.perf_counter()
    owns_conn = conn is None
    if owns_conn:
        conn = _open_readonly_sqlite(snapshot_dir / "spatial.sqlite")

    tmp_db = snapshot_dir / f"term_stats.sqlite.tmp.{os.getpid()}.{time.time_ns()}"
    tmp_db.unlink(missing_ok=True)
    out_conn: sqlite3.Connection | None = None

    doc_count = 0
    chunk_count = 0
    index_total_len = 0
    body_total_len = 0
    distinct_terms = 0
    batch_chunks = 2000

    try:
        out_conn = sidecar.create(tmp_db)
        doc_info: dict[str, tuple[int, int, str, Counter[str], int]] = {}
        wiki_card_doc_ids: set[str] = set()
        doc_batch: list[tuple[Any, ...]] = []
        doc_meta_batch: list[tuple[int, str, str]] = []

        doc_rows = conn.execute(
            """
            SELECT
                doc_id,
                doc_version,
                source_uri,
                doc_type,
                title,
                raw_bin_offset,
                raw_byte_length,
                native_metadata_json
            FROM documents
            ORDER BY rowid ASC
            """
        )
        for doc_ord, (
            doc_id,
            doc_version,
            source_uri,
            doc_type,
            title,
            raw_offset,
            raw_len,
            meta_json_raw,
        ) in enumerate(doc_rows):
            doc_id_str = str(doc_id)
            title_str = str(title)
            title_toks = sag2_v1.tokens(title_str)
            title_tf = Counter(title_toks)
            title_len = len(title_toks)
            doc_info[doc_id_str] = (
                doc_ord,
                int(raw_offset),
                title_str,
                title_tf,
                title_len,
            )
            source_ref_json = json.dumps(
                {"source_uri": str(source_uri), "doc_type": str(doc_type)},
                ensure_ascii=False,
            )
            meta_raw_str = str(meta_json_raw or "{}")
            doc_batch.append(
                (
                    doc_ord,
                    doc_id_str,
                    str(doc_version),
                    title_str,
                    len(title_str.encode("utf-8")),
                    int(raw_len),
                    source_ref_json,
                    meta_raw_str,
                )
            )
            try:
                parsed_meta = json.loads(meta_raw_str)
            except json.JSONDecodeError:
                parsed_meta = {}
            if not isinstance(parsed_meta, dict):
                parsed_meta = {}
            if doc_type and "doc_type" not in parsed_meta:
                parsed_meta["doc_type"] = str(doc_type)
            if parsed_meta.get("wiki_card_type"):
                wiki_card_doc_ids.add(doc_id_str)
            for key in sorted(parsed_meta):
                doc_meta_batch.append((doc_ord, str(key), _encode_meta_value(parsed_meta[key])))

            doc_count += 1
            if len(doc_batch) >= batch_chunks:
                out_conn.execute("BEGIN")
                out_conn.executemany(
                    "INSERT INTO doc ("
                    "ord, doc_id, text_version, title, title_bytes, text_bytes, "
                    "source_ref_json, metadata_json"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    doc_batch,
                )
                if doc_meta_batch:
                    out_conn.executemany(
                        "INSERT INTO doc_meta (doc_ord, key, value_json) VALUES (?, ?, ?)",
                        doc_meta_batch,
                    )
                out_conn.execute("COMMIT")
                doc_batch.clear()
                doc_meta_batch.clear()

        if doc_batch or doc_meta_batch:
            out_conn.execute("BEGIN")
            if doc_batch:
                out_conn.executemany(
                    "INSERT INTO doc ("
                    "ord, doc_id, text_version, title, title_bytes, text_bytes, "
                    "source_ref_json, metadata_json"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    doc_batch,
                )
                doc_batch.clear()
            if doc_meta_batch:
                out_conn.executemany(
                    "INSERT INTO doc_meta (doc_ord, key, value_json) VALUES (?, ?, ?)",
                    doc_meta_batch,
                )
                doc_meta_batch.clear()
            out_conn.execute("COMMIT")

        chunk_batch: list[tuple[Any, ...]] = []
        tf_batch: list[tuple[int, str, int, int, int]] = []
        heading_cache: dict[tuple[str, str], tuple[Counter[str], int, str]] = {}

        chunk_rows = conn.execute(
            """
            SELECT
                chunk_ord,
                chunk_id,
                doc_id,
                section_id,
                ord_in_section,
                heading_path,
                start_byte,
                end_byte
            FROM spatial_chunks
            ORDER BY chunk_ord ASC
            """
        )
        with (snapshot_dir / "raw_utf8.bin").open("rb") as raw_f:
            for (
                chunk_ord_raw,
                chunk_id_raw,
                doc_id_raw,
                section_id_raw,
                ord_in_sec_raw,
                heading_path_raw,
                start_byte_raw,
                end_byte_raw,
            ) in chunk_rows:
                chunk_ord_val = int(chunk_ord_raw)
                doc_entry = doc_info.get(str(doc_id_raw))
                if doc_entry is None:
                    raise ValueError(
                        f"Chunk {chunk_id_raw!r} references missing document {doc_id_raw!r}"
                    )
                doc_ord, raw_offset, title_str, title_tf, title_len = doc_entry
                heading_path_str = str(heading_path_raw or "")
                h_key = (title_str, heading_path_str)
                h_entry = heading_cache.get(h_key)
                if h_entry is None:
                    heading_sub = _extract_heading_subpath(title_str, heading_path_str)
                    heading_toks = sag2_v1.tokens(heading_sub) if heading_sub else ()
                    heading_tf = Counter(heading_toks)
                    heading_parts = (
                        [p.strip() for p in heading_path_str.split(" > ") if p.strip()]
                        if heading_path_str
                        else []
                    )
                    h_entry = (
                        heading_tf,
                        len(heading_toks),
                        json.dumps(heading_parts, ensure_ascii=False),
                    )
                    if len(heading_cache) >= 50_000:
                        heading_cache.clear()
                    heading_cache[h_key] = h_entry
                else:
                    heading_tf = h_entry[0]
                heading_len = h_entry[1]
                heading_path_json = h_entry[2]

                is_wiki_card = str(doc_id_raw) in wiki_card_doc_ids
                start_byte = int(start_byte_raw)
                end_byte = int(end_byte_raw)
                if is_wiki_card:
                    body_tf = Counter()
                    body_len = 0
                else:
                    body_bytes = _read_raw_slice(raw_f, raw_offset, start_byte, end_byte)
                    body_text = body_bytes.decode("utf-8", errors="replace")
                    body_toks = sag2_v1.tokens(body_text)
                    body_tf = Counter(body_toks)
                    body_len = len(body_toks)
                    index_total_len += 2 * title_len + 2 * heading_len + body_len
                    body_total_len += body_len
                chunk_batch.append(
                    (
                        chunk_ord_val,
                        str(chunk_id_raw),
                        doc_ord,
                        str(section_id_raw),
                        int(ord_in_sec_raw),
                        heading_path_json,
                        start_byte,
                        end_byte,
                        0 if is_wiki_card else title_len,
                        0 if is_wiki_card else heading_len,
                        body_len,
                    )
                )

                if is_wiki_card:
                    pass
                elif not title_tf and not heading_tf:
                    for term, bf in body_tf.items():
                        tf_batch.append((chunk_ord_val, term, 0, 0, bf))
                else:
                    terms = set(body_tf)
                    terms.update(title_tf)
                    terms.update(heading_tf)
                    for term in terms:
                        tf_batch.append(
                            (
                                chunk_ord_val,
                                term,
                                title_tf.get(term, 0),
                                heading_tf.get(term, 0),
                                body_tf.get(term, 0),
                            )
                        )

                chunk_count += 1
                if len(chunk_batch) >= batch_chunks:
                    _flush_term_stats_batches(out_conn, chunk_batch, tf_batch)

        _flush_term_stats_batches(out_conn, chunk_batch, tf_batch)

        sidecar.finalize(out_conn)
        out_conn.execute("BEGIN")
        sidecar.write_meta(
            out_conn,
            {
                "n_docs": doc_count,
                "n_chunks": chunk_count,
                "index_total_len": index_total_len,
                "body_total_len": body_total_len,
            },
        )
        out_conn.execute("COMMIT")
        distinct_terms = int(out_conn.execute("SELECT COUNT(*) FROM term").fetchone()[0])
        out_conn.close()
        out_conn = None

        with sidecar.open_read_only(tmp_db) as ro:
            check_err = sidecar.check(ro)
            if check_err is not None:
                raise RuntimeError(f"Corrupt term_stats.sqlite generated: {check_err}")

        _replace_file_atomic(tmp_db, db_path)
    except Exception:
        if out_conn is not None:
            with contextlib.suppress(Exception):
                out_conn.close()
        tmp_db.unlink(missing_ok=True)
        raise
    finally:
        if owns_conn and conn is not None:
            conn.close()

    elapsed = max(1e-6, time.perf_counter() - started)
    telemetry = {
        "analyzer": "sag2_v1",
        "stopwords_sha256_prefix": sag2_v1.STOPWORDS_SHA256[:12],
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        "distinct_terms": distinct_terms,
        "body_total_len": body_total_len,
        "index_total_len": index_total_len,
        "chunks_per_sec": round(chunk_count / elapsed, 1),
        "elapsed_s": round(elapsed, 3),
        "db_bytes": db_path.stat().st_size,
    }
    _write_json_atomic(telemetry_path, telemetry)
    return telemetry


def build_snapshot_indexes(
    snapshot_dir: Path,
    *,
    build_bm25: bool = True,
    build_rg: bool = True,
    build_sparse: bool = False,
    build_term_stats: bool | None = None,
    force: bool = False,
    sparse_model_dir: Path | None = None,
    device: str | None = None,
    batch_size: int = 64,
    max_length: int = 512,
    top_k_terms: int = 256,
) -> IndexBuildReport:
    """Materialize requested derived indexes inside ``snapshot_dir`` and update manifest."""
    manifest_path = snapshot_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    conn = _open_readonly_sqlite(snapshot_dir / "spatial.sqlite")

    should_build_term_stats = (
        bool(build_term_stats)
        if build_term_stats is not None
        else bool(build_bm25 or build_sparse)
    )

    bm25_telemetry: dict[str, Any] | None = None
    rg_telemetry: dict[str, Any] | None = None
    sparse_telemetry: dict[str, Any] | None = None
    term_stats_telemetry: dict[str, Any] | None = None
    bm25_built = False
    rg_docs_built = False
    sparse_built = False
    term_stats_built = False

    try:
        if build_rg and (force or not (snapshot_dir / "rg_docs" / "doc_ords.json").is_file()):
            rg_telemetry = _build_rg_docs(snapshot_dir, conn)
            rg_docs_built = True

        if build_bm25 and (force or not (snapshot_dir / "bm25.zvec").exists()):
            bm25_telemetry = _build_bm25_index(snapshot_dir, conn)
            bm25_built = True

        if should_build_term_stats and (
            force or not (snapshot_dir / "term_stats.sqlite").is_file()
        ):
            term_stats_telemetry = _build_term_stats_db(snapshot_dir, conn, force=force)
            term_stats_built = True

        if build_sparse and (force or not (snapshot_dir / "neural_sparse.zvec").exists()):
            resolved_model_dir = sparse_model_dir or Settings().effective_sparse_model_dir
            if resolved_model_dir is None or not resolved_model_dir.is_dir():
                raise FileNotFoundError(
                    "Sparse model directory unavailable; set AR_SPARSE_MODEL_DIR or mount models"
                )
            sparse_telemetry = _build_sparse_index(
                snapshot_dir,
                conn,
                sparse_model_dir=resolved_model_dir,
                device=device,
                batch_size=batch_size,
                max_length=max_length,
                top_k_terms=top_k_terms,
            )
            sparse_built = True
    finally:
        conn.close()

    profiles = manifest.setdefault("active_lexical_profiles", {})
    bm25_profile = profiles.setdefault("statistical_bm25_v1", {})
    bm25_profile["ready"] = (snapshot_dir / "bm25.zvec").exists()
    if bm25_profile["ready"]:
        bm25_profile["model_or_tokenizer_id"] = "sag2_v1"
        bm25_profile["vocab_checksum"] = sag2_v1.STOPWORDS_SHA256[:12]

    sparse_profile = profiles.setdefault("neural_sparse_opensearch_v1", {})
    sparse_profile["ready"] = (
        (snapshot_dir / "neural_sparse.inv").is_file()
        or (snapshot_dir / "neural_sparse.zvec").exists()
    )
    if sparse_telemetry is not None:
        sparse_profile["vocab_checksum"] = sparse_telemetry["vocab_checksum"]

    _write_json_atomic(manifest_path, manifest)

    return IndexBuildReport(
        snapshot_dir=str(snapshot_dir),
        corpus_version=str(manifest.get("corpus_version", "")),
        doc_count=int(manifest.get("doc_count", 0)),
        chunk_count=int(manifest.get("chunk_count", 0)),
        bm25_built=bm25_built,
        rg_docs_built=rg_docs_built,
        sparse_built=sparse_built,
        bm25_telemetry=bm25_telemetry,
        rg_telemetry=rg_telemetry,
        sparse_telemetry=sparse_telemetry,
        term_stats_built=term_stats_built,
        term_stats_telemetry=term_stats_telemetry,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build derived snapshot indexes (bm25/rg/sparse)")
    parser.add_argument(
        "--benchmark",
        default="all-dev",
        help="Benchmark id(s), comma-separated, 'all-dev', or path to snapshot dir",
    )
    parser.add_argument(
        "--snapshot-dir",
        default=None,
        help="Explicit snapshot directory path(s) (comma-separated override for --benchmark)",
    )
    parser.add_argument("--var-dir", default=os.environ.get("AR_VAR_DIR", str(DEFAULT_VAR_DIR)))
    parser.add_argument("--build-bm25", action="store_true", help="Build bm25.zvec (+ rg_docs)")
    parser.add_argument("--no-build-rg", action="store_true", help="Skip rg_docs materialization")
    parser.add_argument("--build-sparse", action="store_true", help="Build neural_sparse.zvec")
    parser.add_argument(
        "--build-term-stats",
        action="store_true",
        help="Build term_stats.sqlite corpus statistics",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild existing index directories")
    parser.add_argument(
        "--device",
        default=None,
        help="Device override for sparse encoder (cuda/cpu)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--top-k-terms", type=int, default=256)
    parser.add_argument("--json", action="store_true", help="Print JSON summary report")
    args = parser.parse_args(argv)

    build_bm25 = args.build_bm25 or (not args.build_sparse and not args.build_term_stats)
    build_term_stats: bool | None = True if args.build_term_stats else None
    build_rg = not args.no_build_rg
    var_dir = Path(args.var_dir)

    if args.snapshot_dir:
        targets = [item.strip() for item in args.snapshot_dir.split(",") if item.strip()]
    else:
        targets = (
            list(ALL_DEV_BENCHMARKS)
            if args.benchmark == "all-dev"
            else [item.strip() for item in args.benchmark.split(",") if item.strip()]
        )

    reports: list[dict[str, Any]] = []
    for target in targets:
        snap_dir = resolve_snapshot_dir(var_dir, target)
        report = build_snapshot_indexes(
            snap_dir,
            build_bm25=build_bm25,
            build_rg=build_rg,
            build_sparse=args.build_sparse,
            build_term_stats=build_term_stats,
            force=args.force,
            device=args.device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            top_k_terms=args.top_k_terms,
        )
        reports.append(report.__dict__)

    if args.json:
        payload = json.dumps({"ok": True, "reports": reports}, indent=2, ensure_ascii=False)
        sys.stdout.write(payload + "\n")
    else:
        for r in reports:
            sys.stdout.write(
                f"[snapshot_indexer] {r['corpus_version']} docs={r['doc_count']} "
                f"chunks={r['chunk_count']} bm25={r['bm25_built']} "
                f"rg={r['rg_docs_built']} sparse={r['sparse_built']} "
                f"term_stats={r['term_stats_built']}\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
