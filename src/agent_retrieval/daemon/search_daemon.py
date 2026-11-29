"""Persistent stdio JSON-RPC v1.5.0 M3 retrieval, sparse encoding, entity, and JEV daemon.

Runs as a warm long-lived worker process spawned by TypeScript (`SearchDaemonClient`) or CLI tests.
All protocol traffic travels strictly as single-line UTF-8 JSON objects over original ``stdout``;
all diagnostic logs and library outputs are redirected to ``stderr`` so the RPC stream stays pure.
"""

from __future__ import annotations

import bisect
import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Keep third-party HuggingFace / Transformers progress noise off stdout.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

from agent_retrieval.config.settings import Settings
from agent_retrieval.contracts import (
    Envelope,
    ErrorCode,
    ExpandTermsRequest,
    ExpansionSeed,
    JudgeCandidate,
    JudgeRequest,
    JudgeRules,
    PhraseStats,
    PhraseStatsRequest,
    RequestMeta,
    TermStats,
    TermStatsRequest,
)
from agent_retrieval.compiler import patterns as entity_patterns
from agent_retrieval.compiler import schema as entity_schema
from agent_retrieval.judge import judge as run_jev_judge
from agent_retrieval.storage import phrase as phrase_storage
from agent_retrieval.storage import sidecar, sparse_inverted_index, zvec_index
from agent_retrieval.storage.analyzer import get_analyzer, sag2_v1
from agent_retrieval.storage.rg_adapter import RG_BASE_FLAGS, RG_EXECUTABLE
from agent_retrieval.strategy import decompose, expand, jev_config as jev

RPC_VERSION = "1.5.0"
VALID_METHODS = frozenset(
    {
        "ping",
        "open_snapshot",
        "multi_condition_search",
        "jev_score_sections",
        "encode_neural_sparse",
        "extract_entities",
        "validate_slot_graph",
    }
)
DEFAULT_JEV_RULES = JudgeRules(
    version="1.0",
    criterion=(
        "Does the candidate passage provide direct answer facts, verified numeric/date "
        "evidence, or essential multi-hop bridge entities needed to answer the query?"
    ),
    criteria_true=(
        "Contains direct answer facts, verified supporting statements, or key bridge clues "
        "connecting query entities."
    ),
    criteria_false=(
        "Unrelated topic, empty boilerplate, or lacks useful factual evidence or bridge clues."
    ),
)
SAG2_JEV_RULES = JudgeRules(
    version=jev.RULES_VERSION,
    criterion=jev.CRITERION,
    criteria_true=jev.CRITERIA_TRUE,
    criteria_false=jev.CRITERIA_FALSE,
)
_CAPITALIZED_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,}){0,3})\b"
)
_QUOTED_ENTITY_RE = re.compile(r'"([^"\n]{2,64})"|\'([^\'\n]{2,64})\'')
_REGEX_META_RE = re.compile(r"(?:\.\*|\.\+|\[[^\]]+\]|\\[dwsb]|\\b|\([^)]*\|[^)]*\))")
_METADATA_EXPR_RE = re.compile(
    r"\bmetadata\s*[:.]\s*(?:[A-Za-z0-9_.-]+\s*[:=]\s*)?(?:\"[^\"]*\"|'[^']*'|[^\s()]+)",
    re.IGNORECASE,
)
_METADATA_BARE_RE = re.compile(r"\bmetadata\s*:", re.IGNORECASE)
_SPARSE_OP_SYMBOLS_RE = re.compile(r'&&|\|\||[(){}\[\]"]')
_BOUNDARY_SINGLE_QUOTE_RE = re.compile(r"(?<!\w)'|'(?!\w)")
_CODE_OR_DATE_RE = re.compile(
    r"(?:\b[A-Z]{2,}[_-]?\d+\b|\b[a-z]+\d+[a-z0-9_-]*\b|"
    r"\b\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|"
    r"\b(?:0x)?[0-9a-f]{6,}\b|\bv?\d+\.\d+(?:\.\d+)?\b|`[^`]+`|\b[a-z]+_[a-z0-9_]+\b)"
)
_DIGIT_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_SPARSE_QUERY_CACHE_MAX = 512
_HEX_ID_RE = re.compile(r"\b[0-9a-fA-F]{24,64}\b")
_WIKI_SOURCE_PTR_RE = re.compile(
    r"\[\[source:\s*([^#\]]+?)(?:#L\d+(?:-L\d+)?)?\s*\(bytes\s+(\d+)\.\.(\d+)\)\]\]"
)
_RM3_OPAQUE_ID_RE = re.compile(
    r"(?:\beid_[0-9a-z_-]{2,24}\b|"
    r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8,23}\b|\b[0-9a-f]{24,64}\b)",
    re.IGNORECASE,
)
_JEV_SESSION_CACHE_MAX = 32_768
_RG_TARGET_BATCH_SIZE = 400
_RG_MAX_EXPLICIT_TARGETS = 2000
_BOOLEAN_KEYWORD_RE = re.compile(r"\b(?:AND|OR|NOT)\b")
_RG_TIMEOUT_S = 12.0
_INSTRUCTION_PREFIX_RE = re.compile(
    r"^(?:please\s+)?"
    r"(?:find|locate|search(?:\s+for)?|look\s+up|retrieve)\s+"
    r"(?:(?:all|any|explicit|relevant|exact|specific)\s+)*"
    r"(?:documents?|passages?|sections?|docs?|articles?|chunks?|explicit\s+statements?|"
    r"explicit\s+mentions?|mentions?|a\s+dedicated\s+doc(?:ument)?|an?\s+explicit\s+mention)"
    r"(?:\s+(?:that|which|literally|explicitly|co-locating|mentioning|containing|"
    r"with|of|about|on|for))*\s+",
    re.IGNORECASE,
)
_ISO_OR_SLASH_DATE_RE = re.compile(r"\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_TEXTUAL_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_MONTH_INFO: dict[int, tuple[str, str]] = {
    1: ("January", "Jan"),
    2: ("February", "Feb"),
    3: ("March", "Mar"),
    4: ("April", "Apr"),
    5: ("May", "May"),
    6: ("June", "Jun"),
    7: ("July", "Jul"),
    8: ("August", "Aug"),
    9: ("September", "Sep"),
    10: ("October", "Oct"),
    11: ("November", "Nov"),
    12: ("December", "Dec"),
}
_MONTH_NAME_TO_NUM: dict[str, int] = {
    k.lower(): num
    for num, (full, abbr) in _MONTH_INFO.items()
    for k in (full, abbr, "Sept")
    if (k != "Sept" or num == 9)
}
_KWIC_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "about",
        "that",
        "this",
        "these",
        "those",
        "what",
        "when",
        "where",
        "which",
        "while",
        "have",
        "has",
        "had",
        "was",
        "were",
        "are",
        "under",
        "over",
        "between",
        "find",
        "locate",
        "documents",
        "document",
        "mentioning",
        "containing",
        "literally",
        "explicit",
        "statement",
    }
)


def _compute_bm25_sharpness(bm25_hits: list[zvec_index.ZvecHit]) -> float:
    if not bm25_hits:
        return 1.0
    if len(bm25_hits) < 5:
        return 1.5
    top1 = float(bm25_hits[0].score)
    k = min(10, len(bm25_hits))
    mean_topk = sum(float(h.score) for h in bm25_hits[:k]) / float(k)
    return top1 / max(mean_topk, 1e-6)


def _compute_adaptive_channel_weights(
    query_text: str,
    bm25_hits: list[zvec_index.ZvecHit],
    *,
    sparse_hits: list[zvec_index.ZvecHit] | None = None,
    wp_shatter: int,
    preference: str = "auto",
    sparse_available: bool = True,
) -> tuple[float, float]:
    pref = (preference or "auto").strip().lower()
    if pref == "bm25" or not sparse_available:
        return (1.0, 0.0)
    if pref == "sparse":
        return (0.0, 1.0)
    if pref == "hybrid":
        return (0.55, 0.45)

    b_sharp = _compute_bm25_sharpness(bm25_hits)
    has_code_or_date = bool(_CODE_OR_DATE_RE.search(query_text or ""))
    if has_code_or_date or wp_shatter >= 2:
        return (0.78, 0.22)
    if sparse_hits is None:
        if b_sharp < 1.28:
            return (0.20, 0.80)
        if (
            wp_shatter >= 1
            or bool(_DIGIT_TOKEN_RE.search(query_text or ""))
            or bool(_QUOTED_ENTITY_RE.search(query_text or ""))
        ):
            return (0.58, 0.42)
        return (0.45, 0.55)

    s_sharp = _compute_bm25_sharpness(sparse_hits)
    eb = max(0.04, b_sharp - 1.0)
    es = max(0.04, s_sharp - 1.0)
    w_b = eb / (eb + es)
    if wp_shatter >= 1 or bool(_QUOTED_ENTITY_RE.search(query_text or "")):
        w_b += 0.12
    w_b = round(min(0.84, max(0.16, w_b)), 4)
    return (w_b, round(1.0 - w_b, 4))


def _extract_safe_regex_literals(pattern: str) -> list[str]:
    """Extract unambiguous literal runs (>=3 alnum chars) from simple non-alternation regexes."""
    if not pattern or "|" in pattern:
        return []
    # Strip bracketed character classes and parenthesized quantified groups before scanning literals
    stripped = re.sub(r"\[[^\]]*\]", " ", pattern)
    stripped = re.sub(r"\([^)]*\)[?*+]*", " ", stripped)
    stripped = re.sub(r"\\.", " ", stripped)
    stripped = re.sub(r"[A-Za-z0-9_]+[?*+]", " ", stripped)
    return [tok for tok in re.findall(r"[A-Za-z0-9]{3,}", stripped)]


def sanitize_neural_sparse_query(query_text: str) -> str:
    """Strip Boolean query syntax and metadata predicates for neural sparse encoding."""
    if not query_text:
        return ""
    cleaned = _METADATA_EXPR_RE.sub(" ", str(query_text))
    cleaned = _METADATA_BARE_RE.sub(" ", cleaned)
    cleaned = _SPARSE_OP_SYMBOLS_RE.sub(" ", cleaned)
    cleaned = _BOUNDARY_SINGLE_QUOTE_RE.sub(" ", cleaned)
    cleaned = _BOOLEAN_KEYWORD_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _strip_query_instruction_prefix(query_text: str) -> str:
    """Strip meta-instructions like 'Find documents mentioning ...' when content remains."""
    raw = str(query_text or "").strip()
    if not raw:
        return ""
    stripped = _INSTRUCTION_PREFIX_RE.sub("", raw).strip()
    if stripped and len(stripped.split()) >= 2:
        return stripped
    return raw


def _build_scoped_date_regex(text: str) -> str | None:
    """Build case-insensitive regex matching equivalent slash, ISO, and English month formats."""
    if not text:
        return None
    cleaned = re.sub(
        r"\[?\bcurrent\s+date\s*:[^\]\n]*\]?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    dates: list[tuple[int, int, int]] = []
    for m in _ISO_OR_SLASH_DATE_RE.finditer(cleaned):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            dates.append((y, mo, d))
    for m in _TEXTUAL_DATE_RE.finditer(cleaned):
        mo = _MONTH_NAME_TO_NUM.get(m.group(1).lower().rstrip("."), 0)
        d = int(m.group(2))
        y = int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            dates.append((y, mo, d))
    if not dates:
        return None
    y, mo, d = dates[0]
    m_pad = f"0?{mo}" if mo < 10 else str(mo)
    d_pad = f"0?{d}" if d < 10 else str(d)
    full_m, abbr_m = _MONTH_INFO[mo]
    month_pat = f"(?:{full_m}|{abbr_m}\\.?)" if full_m != abbr_m else full_m
    if mo == 9:
        month_pat = r"(?:September|Sept?\.?)"
    return rf"(?:\b{y}[-/]{m_pad}[-/]{d_pad}\b|\b{month_pat}\s+{d_pad}(?:st|nd|rd|th)?,?\s+{y}\b)"


@dataclass(frozen=True)
class ChunkMeta:
    chunk_ord: int
    chunk_id: str
    doc_id: str
    section_id: str
    ord_in_section: int
    title: str
    heading_path: str
    start_byte: int
    end_byte: int
    raw_bin_offset: int
    raw_byte_length: int
    prev_chunk_id: str | None
    next_chunk_id: str | None
    epistemic_hint: str | None


@dataclass(frozen=True)
class DocMeta:
    doc_id: str
    title: str
    raw_bin_offset: int
    raw_byte_length: int
    created_at: str
    native_metadata: dict[str, Any]
    chunk_ords: list[int]
    chunk_starts: list[int]
    section_chunk_ords: dict[str, list[int]]


@dataclass
class SnapshotHandle:
    snapshot_dir: Path
    sqlite_path: Path
    raw_bin_path: Path
    manifest: dict[str, Any]
    corpus_version: str
    chunks: list[ChunkMeta]
    chunk_id_to_ord: dict[str, int]
    docs: dict[str, DocMeta]
    rg_doc_ids: list[str]
    rg_docs_dir: Path | None
    rg_doc_id_to_ord: dict[str, int] = field(default_factory=dict, repr=False)
    term_stats_path: Path | None = None
    bm25_col: Any | None = None
    sparse_col: Any | None = None
    sparse_inv: sparse_inverted_index.SparseInvertedIndex | None = None
    _raw_fd: int | None = field(default=None, repr=False)
    _fd_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _raw_fallback_file: Any | None = field(default=None, repr=False)
    _term_stats_local: threading.local = field(default_factory=threading.local, repr=False)
    _term_stats_conns: list[sqlite3.Connection] = field(default_factory=list, repr=False)
    _conn_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _cache_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _chunk_tokens_cache: dict[int, tuple[str, ...]] = field(default_factory=dict, repr=False)
    _doc_spans_cache: dict[str, list[tuple[int, int, str]]] = field(
        default_factory=dict, repr=False
    )
    _wiki_aliases_by_doc: dict[str, str] | None = field(default=None, repr=False)

    def get_chunk_tokens(self, cord: int) -> tuple[str, ...]:
        cached = self._chunk_tokens_cache.get(cord)
        if cached is not None:
            return cached
        toks = tuple(sag2_v1.tokens(self.read_chunk_text(self.chunks[cord])))
        with self._cache_lock:
            if len(self._chunk_tokens_cache) < 16_384:
                self._chunk_tokens_cache[cord] = toks
        return toks

    def open_term_stats(self) -> sqlite3.Connection | None:
        conn = getattr(self._term_stats_local, "conn", None)
        if conn is not None:
            return conn
        with self._conn_lock:
            if self.term_stats_path is None:
                candidate = self.snapshot_dir / "term_stats.sqlite"
                if candidate.is_file():
                    self.term_stats_path = candidate
            if self.term_stats_path is None or not self.term_stats_path.is_file():
                return None
            conn = sqlite3.connect(
                f"{self.term_stats_path.absolute().as_uri()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
            self._term_stats_local.conn = conn
            self._term_stats_conns.append(conn)
            return conn

    def read_bytes(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if hasattr(os, "pread"):
            fd = self._raw_fd
            if fd is None:
                with self._fd_lock:
                    if self._raw_fd is None:
                        self._raw_fd = os.open(self.raw_bin_path, os.O_RDONLY)
                    fd = self._raw_fd
            parts: list[bytes] = []
            remaining = length
            pos = offset
            while remaining > 0:
                chunk = os.pread(fd, remaining, pos)
                if not chunk:
                    break
                parts.append(chunk)
                pos += len(chunk)
                remaining -= len(chunk)
            return parts[0] if len(parts) == 1 else b"".join(parts)
        with self._fd_lock:
            if self._raw_fallback_file is None or self._raw_fallback_file.closed:
                self._raw_fallback_file = self.raw_bin_path.open("rb")
            self._raw_fallback_file.seek(offset)
            return self._raw_fallback_file.read(length)

    def read_chunk_text(self, meta: ChunkMeta) -> str:
        length = max(0, meta.end_byte - meta.start_byte)
        if length == 0:
            return ""
        raw = self.read_bytes(meta.raw_bin_offset + meta.start_byte, length)
        return raw.decode("utf-8", errors="replace")

    def read_window_text(self, meta: ChunkMeta, window_unit: str) -> str:
        doc = self.docs[meta.doc_id]
        if window_unit == "DOC":
            raw = self.read_bytes(doc.raw_bin_offset, doc.raw_byte_length)
            return f"{doc.title}\n{raw.decode('utf-8', errors='replace')}"
        if window_unit == "SECTION":
            sec_ords = doc.section_chunk_ords.get(meta.section_id, [meta.chunk_ord])
            first_c = self.chunks[sec_ords[0]]
            last_c = self.chunks[sec_ords[-1]]
            raw = self.read_bytes(
                doc.raw_bin_offset + first_c.start_byte,
                max(0, last_c.end_byte - first_c.start_byte),
            )
            return f"{doc.title} | {meta.heading_path}\n{raw.decode('utf-8', errors='replace')}"
        # SLIDING_3_CHUNKS
        parts: list[str] = [doc.title, meta.heading_path]
        if meta.prev_chunk_id and meta.prev_chunk_id in self.chunk_id_to_ord:
            parts.append(self.read_chunk_text(self.chunks[self.chunk_id_to_ord[meta.prev_chunk_id]]))
        parts.append(self.read_chunk_text(meta))
        if meta.next_chunk_id and meta.next_chunk_id in self.chunk_id_to_ord:
            parts.append(self.read_chunk_text(self.chunks[self.chunk_id_to_ord[meta.next_chunk_id]]))
        return "\n".join(parts)

    def find_chunk_for_offset(self, doc_id: str, byte_offset: int) -> int | None:
        doc = self.docs.get(doc_id)
        if not doc or not doc.chunk_ords:
            return None
        pos = bisect.bisect_right(doc.chunk_starts, byte_offset) - 1
        idx = max(0, min(pos, len(doc.chunk_ords) - 1))
        cand_ord = doc.chunk_ords[idx]
        cand = self.chunks[cand_ord]
        if cand.start_byte <= byte_offset < cand.end_byte:
            return cand_ord
        for ord_val in doc.chunk_ords:
            c = self.chunks[ord_val]
            if c.start_byte <= byte_offset < c.end_byte:
                return ord_val
        return doc.chunk_ords[0]

    def close(self) -> None:
        for attr in ("bm25_col", "sparse_col", "sparse_inv"):
            col = getattr(self, attr, None)
            if col is not None:
                with contextlib.suppress(Exception):
                    col.close()
                setattr(self, attr, None)
        with self._fd_lock:
            if self._raw_fd is not None:
                with contextlib.suppress(Exception):
                    os.close(self._raw_fd)
                self._raw_fd = None
            if self._raw_fallback_file is not None:
                with contextlib.suppress(Exception):
                    self._raw_fallback_file.close()
                self._raw_fallback_file = None
        with self._conn_lock:
            for conn in self._term_stats_conns:
                with contextlib.suppress(Exception):
                    conn.close()
            self._term_stats_conns.clear()
            self._term_stats_local = threading.local()
        with self._cache_lock:
            self._chunk_tokens_cache.clear()
            self._doc_spans_cache.clear()


def _align_utf8_preview(raw_bytes: bytes, max_bytes: int = 280) -> tuple[str, bool]:
    truncated = len(raw_bytes) > max_bytes
    if not truncated:
        return raw_bytes.decode("utf-8", errors="replace"), False
    end = max_bytes
    while end > 0 and (raw_bytes[end] & 0b1100_0000) == 0b1000_0000:
        end -= 1
    return raw_bytes[:end].decode("utf-8", errors="replace"), True


def _highlight_preview_terms(snippet: str, terms: list[str]) -> str:
    if not snippet or not terms:
        return snippet
    # Highlight longest terms first while avoiding nested <<MATCH>> tags.
    sorted_terms = sorted({t for t in terms if len(t) >= 2}, key=len, reverse=True)
    if not sorted_terms:
        return snippet
    pat = re.compile(
        "|".join(re.escape(t) for t in sorted_terms[:6]),
        re.IGNORECASE,
    )
    out_parts: list[str] = []
    last = 0
    matched_count = 0
    for m in pat.finditer(snippet):
        if m.start() < last:
            continue
        out_parts.append(snippet[last : m.start()])
        out_parts.append(f"<<MATCH>>{m.group(0)}<</MATCH>>")
        last = m.end()
        matched_count += 1
        if matched_count >= 6:
            break
    out_parts.append(snippet[last:])
    return "".join(out_parts)


def _snap_kwic_bounds(norm_text: str, raw_start: int, raw_end: int) -> tuple[int, int]:
    """Expand KWIC span slightly outward to word boundaries so surrounding 3-5 words stay intact."""
    s = max(0, raw_start)
    e = min(len(norm_text), raw_end)
    if s > 0:
        prev_sp = norm_text.rfind(" ", 0, s + 1)
        if prev_sp >= 0 and s - prev_sp <= 18:
            s = prev_sp + 1
        elif s < 16:
            s = 0
    if e < len(norm_text):
        next_sp = norm_text.find(" ", e)
        if next_sp >= 0 and next_sp - e <= 18:
            e = next_sp
        elif len(norm_text) - e <= 16:
            e = len(norm_text)
    return s, e


def _build_preview_snippet(
    handle: SnapshotHandle,
    meta: ChunkMeta,
    anchors: list[str],
    query_terms: list[str] | None = None,
) -> str:
    """Build multi-anchor dynamic KWIC window (``..A0 A A1 ... B0 B B1..``) across full chunk."""
    full_text = handle.read_chunk_text(meta)
    norm_text = " ".join(full_text.split())
    if not norm_text:
        return ""

    cand_terms: list[str] = []
    seen_lower: set[str] = set()
    for raw_t in [*(anchors or []), *(query_terms or [])]:
        cleaned = str(raw_t or "").strip().strip("\"'.,:;!?()[]{}")
        low = cleaned.lower()
        if len(low) < 2 or low in _KWIC_STOPWORDS or low in seen_lower:
            continue
        seen_lower.add(low)
        cand_terms.append(cleaned)

    # Order salient terms: digits / uppercase / multi-word / longer rarer terms first.
    cand_terms.sort(
        key=lambda t: (
            not any(ch.isdigit() for ch in t),
            not any(ch.isupper() for ch in t),
            " " not in t,
            -len(t),
        )
    )

    if len(norm_text) <= 300:
        return _highlight_preview_terms(norm_text, cand_terms[:6])

    windows: list[tuple[int, int, str]] = []
    covered_terms: set[str] = set()
    for term in cand_terms[:10]:
        pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        m = pat.search(norm_text)
        if m is None and len(term) >= 3:
            m = re.compile(re.escape(term), re.IGNORECASE).search(norm_text)
        if m is None:
            continue
        s, e = _snap_kwic_bounds(norm_text, m.start() - 42, m.end() + 48)
        # Skip window if it falls mostly inside an already captured span
        if any(s >= ws - 12 and e <= we + 12 for ws, we, _ in windows):
            covered_terms.add(term)
            continue
        windows.append((s, e, term))
        covered_terms.add(term)
        if len(windows) >= 4:
            break

    if not windows:
        raw = handle.read_bytes(
            meta.raw_bin_offset + meta.start_byte, min(max(0, meta.end_byte - meta.start_byte), 400)
        )
        prefix, truncated = _align_utf8_preview(raw, 280)
        snippet = " ".join(prefix.split())
        if truncated or (meta.end_byte - meta.start_byte) > len(raw):
            snippet = f"{snippet} ..."
        return _highlight_preview_terms(snippet, cand_terms[:3])

    windows.sort(key=lambda w: (w[0], w[1]))
    merged: list[tuple[int, int]] = []
    for s, e, _term in windows:
        if merged and s <= merged[-1][1] + 24:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # Preserve compact leading context only if all KWIC hits occur well into the chunk.
    if merged[0][0] > 75 and len(merged) <= 3:
        lead_s, lead_e = _snap_kwic_bounds(norm_text, 0, 52)
        if lead_e < merged[0][0] - 12:
            merged.insert(0, (lead_s, lead_e))

    parts: list[str] = []
    for idx, (s, e) in enumerate(merged):
        frag = norm_text[s:e].strip()
        if not frag:
            continue
        if idx == 0 and s > 0:
            frag = f"... {frag}"
        parts.append(frag)
    snippet = " ... ".join(parts)
    if merged[-1][1] < len(norm_text):
        snippet = f"{snippet} ..."
    if len(snippet) > 420:
        snippet = f"{snippet[:415].rsplit(' ', 1)[0]} ..."
    return _highlight_preview_terms(snippet, list(dict.fromkeys([*covered_terms, *cand_terms[:6]])))


def _parse_canonical_meta(meta: dict[str, Any]) -> dict[str, Any]:
    raw = meta.get("canonical_metadata_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _meta_scalar_eq(actual: Any, expected: Any) -> bool:
    if isinstance(actual, str) and isinstance(expected, str):
        return actual.strip().lower() == expected.strip().lower()
    return bool(actual == expected)


def _meta_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, list):
        exp_items = expected if isinstance(expected, list) else [expected]
        return any(
            _meta_scalar_eq(item, exp)
            for item in actual
            for exp in exp_items
        )
    if isinstance(expected, list):
        return any(_meta_scalar_eq(actual, exp) for exp in expected)
    return _meta_scalar_eq(actual, expected)


def _matches_tri_state_filter(
    doc: DocMeta,
    *,
    time_range: list[str] | None,
    must_match_metadata: dict[str, Any] | None,
    include_missing_metadata: bool,
) -> bool:
    meta = doc.native_metadata
    canon = _parse_canonical_meta(meta) if (time_range or must_match_metadata) else {}
    if time_range and len(time_range) >= 2:
        start_s, end_s = str(time_range[0]), str(time_range[1])
        ts = (
            meta.get("timestamp")
            or meta.get("created_at")
            or meta.get("date")
            or meta.get("created_date")
            or canon.get("created_date")
        )
        ts_str = str(ts).strip() if ts is not None else ""
        if not ts_str or ts_str == "0000-00-00":
            if not include_missing_metadata:
                return False
        else:
            if ts_str < start_s or ts_str > end_s:
                return False

    if must_match_metadata:
        for key, expected in must_match_metadata.items():
            has_raw = key in meta and meta[key] is not None and meta[key] != "" and meta[key] != []
            actual = meta[key] if has_raw else canon.get(key)
            if actual is None or actual == "" or actual == []:
                if not include_missing_metadata:
                    return False
                continue
            if not _meta_value_matches(actual, expected):
                return False
    return True


_WINDOW_PIPE_RE = re.compile(r"[^\s|]\s*\|\s*[^\s|]")


def _is_window_regex_term(term: str) -> tuple[bool, str]:
    raw = str(term).strip()
    if not raw:
        return False, ""
    if raw.startswith("re:"):
        pat = raw[3:].strip()
        return (True, pat) if pat else (False, "")
    if _REGEX_META_RE.search(raw) or _WINDOW_PIPE_RE.search(raw):
        return True, raw
    return False, raw


def _window_term_matches(
    text: str,
    text_lower: str,
    term: str,
    *,
    compiled_cache: dict[str, re.Pattern[str] | None] | None = None,
) -> bool:
    is_re, pat = _is_window_regex_term(term)
    if not pat:
        return False
    if is_re:
        if compiled_cache is not None and pat in compiled_cache:
            cre = compiled_cache[pat]
        else:
            try:
                cre = re.compile(pat, re.IGNORECASE)
            except re.error:
                cre = None
            if compiled_cache is not None:
                compiled_cache[pat] = cre
        if cre is not None:
            return bool(cre.search(text))
    return pat.lower() in text_lower


def _window_passes_logic_scored(
    text: str,
    logic: dict[str, Any],
    *,
    min_groups_override: int | None = None,
    extra_doc_context: str = "",
    compiled_cache: dict[str, re.Pattern[str] | None] | None = None,
) -> tuple[list[str], int] | None:
    lower = text.lower()
    matched: list[str] = []
    must_all = logic.get("must_cooccur_all") or []
    for term in must_all:
        term_str = str(term).strip()
        if not term_str or not _window_term_matches(
            text, lower, term_str, compiled_cache=compiled_cache
        ):
            return None
        matched.append(term_str)

    must_any = logic.get("must_cooccur_any") or []
    if must_any:
        any_hits = [
            str(t).strip()
            for t in must_any
            if str(t).strip()
            and _window_term_matches(text, lower, str(t).strip(), compiled_cache=compiled_cache)
        ]
        if not any_hits:
            return None
        matched.extend(any_hits)

    groups_matched = 0
    raw_groups = [
        [str(t).strip() for t in g if str(t).strip()]
        for g in (logic.get("must_cooccur_groups") or [])
        if isinstance(g, list)
    ]
    raw_groups = [g for g in raw_groups if g]
    if raw_groups:
        if extra_doc_context:
            group_text = f"{text}\n{extra_doc_context}"
            group_lower = group_text.lower()
        else:
            group_text = text
            group_lower = lower
        for group in raw_groups:
            for term_str in group:
                if _window_term_matches(
                    group_text, group_lower, term_str, compiled_cache=compiled_cache
                ):
                    groups_matched += 1
                    matched.append(term_str)
                    break
        raw_req = (
            min_groups_override
            if min_groups_override is not None
            else (logic.get("min_groups_matched") or len(raw_groups))
        )
        required = max(1, min(len(raw_groups), int(raw_req)))
        if groups_matched < required:
            return None

    must_exclude = logic.get("must_exclude") or []
    for term in must_exclude:
        term_str = str(term).strip()
        if term_str and _window_term_matches(text, lower, term_str, compiled_cache=compiled_cache):
            return None

    return matched, groups_matched


def _window_passes_logic(text: str, logic: dict[str, Any]) -> list[str] | None:
    res = _window_passes_logic_scored(text, logic)
    return res[0] if res is not None else None


class M3DaemonState:
    """In-memory cache of loaded snapshots, sparse encoder, and packaged entity schemas."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.snapshots: dict[str, SnapshotHandle] = {}
        self.active_snapshot_key: str | None = None
        self._sparse_encoder: Any | None = None
        self._sparse_device: str | None = None
        self._sparse_query_cache: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._wp_shatter_cache: OrderedDict[str, int] = OrderedDict()
        self._jev_score_cache: OrderedDict[tuple[str, str, str, str, int], float] = (
            OrderedDict()
        )
        self._last_jev_cache_hits = 0
        self._last_jev_scored_count = 0
        self._entity_schema: Any | None = None
        self._snapshot_lock = threading.Lock()
        self._sparse_lock = threading.Lock()
        self._jev_cache_lock = threading.Lock()
        self._concurrent_mode = False
        self._query_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="m3-q"
        )

    def _maybe_redirect_stdout(self) -> contextlib.AbstractContextManager[Any]:
        if self._concurrent_mode or sys.stdout is sys.stderr:
            return contextlib.nullcontext()
        return contextlib.redirect_stdout(sys.stderr)

    def close(self) -> None:
        pool = getattr(self, "_query_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
        with self._snapshot_lock:
            for snap in list(self.snapshots.values()):
                snap.close()
            self.snapshots.clear()
            self.active_snapshot_key = None

    @staticmethod
    def _has_sparse_index(snapshot_dir: Path) -> bool:
        return (snapshot_dir / "neural_sparse.inv").is_file() or (
            snapshot_dir / "neural_sparse.zvec"
        ).exists()

    def _get_sparse_encoder(self) -> Any:
        with self._sparse_lock:
            if self._sparse_encoder is not None:
                return self._sparse_encoder
            model_dir = self.settings.effective_sparse_model_dir
            if model_dir is None or not model_dir.is_dir():
                raise FileNotFoundError(
                    "Sparse model directory unavailable; set AR_SPARSE_MODEL_DIR or mount shared models"
                )
            import torch

            from agent_retrieval.storage.sprs_transformers import TransformerSparseEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            with self._maybe_redirect_stdout():
                self._sparse_encoder = TransformerSparseEncoder(model_dir, device=device)
            self._sparse_device = device
            return self._sparse_encoder

    def _count_wp_shatter(self, query_text: str) -> int:
        cleaned = sanitize_neural_sparse_query(query_text)
        if not cleaned:
            return 0
        with self._sparse_lock:
            cached = self._wp_shatter_cache.get(cleaned)
            if cached is not None:
                self._wp_shatter_cache.move_to_end(cleaned)
                return cached
        try:
            encoder = self._get_sparse_encoder()
        except Exception:
            return 0
        tokenizer = getattr(encoder, "tokenizer", None)
        if tokenizer is None:
            return 0
        shatter = 0
        with self._sparse_lock:
            for word in re.findall(r"[A-Za-z0-9_-]{3,}", cleaned):
                pieces = tokenizer.tokenize(word)
                if len(pieces) >= 3:
                    shatter += len(pieces) - 2
            self._wp_shatter_cache[cleaned] = shatter
            if len(self._wp_shatter_cache) > _SPARSE_QUERY_CACHE_MAX:
                self._wp_shatter_cache.popitem(last=False)
        return shatter

    def _get_entity_schema(self) -> Any:
        if self._entity_schema is not None:
            return self._entity_schema
        schema_files = sorted(entity_schema.PACKAGED_DIR.glob("*.json"))
        if not schema_files:
            return None
        schema_id = schema_files[0].stem
        self._entity_schema = entity_schema.load_schema(schema_id)
        return self._entity_schema

    def open_snapshot(self, params: dict[str, Any]) -> dict[str, Any]:
        raw_dir = params.get("snapshot_dir")
        if not raw_dir:
            raise ValueError("open_snapshot requires 'snapshot_dir'")
        snapshot_dir = Path(str(raw_dir)).resolve()
        key = str(snapshot_dir)
        force_reload = bool(params.get("force_reload", False))
        open_sparse = bool(params.get("open_sparse", True))
        preload_sparse = bool(params.get("preload_sparse", False))

        # Pre-warm jieba + analyzer tables once during open_snapshot rather than first search.
        sag2_v1.tokens("warmup")

        with self._snapshot_lock:
            if key in self.snapshots and not force_reload:
                handle = self.snapshots[key]
            else:
                if key in self.snapshots:
                    self.snapshots.pop(key).close()
                handle = self._load_snapshot_from_disk(snapshot_dir, open_sparse=open_sparse)
                self.snapshots[key] = handle

            self.active_snapshot_key = key
            inv_path = snapshot_dir / "neural_sparse.inv"
            sparse_dir = snapshot_dir / "neural_sparse.zvec"
            if open_sparse:
                if handle.sparse_inv is None and inv_path.is_file():
                    handle.sparse_inv = sparse_inverted_index.SparseInvertedIndex.open_read_only(
                        inv_path
                    )
                elif (
                    handle.sparse_inv is None
                    and handle.sparse_col is None
                    and sparse_dir.exists()
                ):
                    with self._maybe_redirect_stdout():
                        handle.sparse_col = zvec_index.open_read_only(sparse_dir)
        if preload_sparse:
            self._get_sparse_encoder()

        return {
            "snapshot_dir": str(handle.snapshot_dir),
            "corpus_version": handle.corpus_version,
            "doc_count": len(handle.docs),
            "chunk_count": len(handle.chunks),
            "bm25_ready": handle.bm25_col is not None,
            "neural_sparse_ready": (
                handle.sparse_inv is not None or handle.sparse_col is not None
            ),
            "rg_docs_ready": handle.rg_docs_dir is not None,
            "term_stats_ready": (
                handle.term_stats_path is not None
                or (handle.snapshot_dir / "term_stats.sqlite").is_file()
            ),
            "active_lexical_profiles": handle.manifest.get("active_lexical_profiles", {}),
        }

    def _load_snapshot_from_disk(self, snapshot_dir: Path, *, open_sparse: bool) -> SnapshotHandle:
        sqlite_path = snapshot_dir / "spatial.sqlite"
        raw_bin_path = snapshot_dir / "raw_utf8.bin"
        manifest_path = snapshot_dir / "manifest.json"
        if not sqlite_path.is_file() or not raw_bin_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Snapshot at {snapshot_dir} must contain spatial.sqlite, "
                "raw_utf8.bin, and manifest.json"
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        corpus_version = str(manifest.get("corpus_version", snapshot_dir.name))

        conn = sqlite3.connect(str(sqlite_path), timeout=30.0)
        conn.execute("PRAGMA query_only = ON;")
        docs: dict[str, DocMeta] = {}
        chunks: list[ChunkMeta] = []
        chunk_id_to_ord: dict[str, int] = {}
        try:
            for doc_id, title, raw_off, raw_len, meta_json, created_at in conn.execute(
                "SELECT doc_id, title, raw_bin_offset, raw_byte_length, "
                "native_metadata_json, created_at FROM documents ORDER BY rowid ASC"
            ):
                native_meta: dict[str, Any] = {}
                try:
                    parsed = json.loads(meta_json) if meta_json else {}
                    if isinstance(parsed, dict):
                        native_meta = parsed
                except json.JSONDecodeError:
                    native_meta = {}
                docs[str(doc_id)] = DocMeta(
                    doc_id=str(doc_id),
                    title=str(title),
                    raw_bin_offset=int(raw_off),
                    raw_byte_length=int(raw_len),
                    created_at=str(created_at),
                    native_metadata=native_meta,
                    chunk_ords=[],
                    chunk_starts=[],
                    section_chunk_ords={},
                )

            rows = conn.execute(
                """
                SELECT
                    chunk_ord, chunk_id, doc_id, section_id, ord_in_section,
                    heading_path, start_byte, end_byte, prev_chunk_id, next_chunk_id, epistemic_hint
                FROM spatial_chunks
                ORDER BY chunk_ord ASC
                """
            )
            for (
                chunk_ord,
                chunk_id,
                doc_id,
                section_id,
                ord_in_section,
                heading_path,
                start_byte,
                end_byte,
                prev_chunk_id,
                next_chunk_id,
                epistemic_hint,
            ) in rows:
                d = docs[str(doc_id)]
                meta = ChunkMeta(
                    chunk_ord=int(chunk_ord),
                    chunk_id=str(chunk_id),
                    doc_id=str(doc_id),
                    section_id=str(section_id),
                    ord_in_section=int(ord_in_section),
                    title=d.title,
                    heading_path=str(heading_path),
                    start_byte=int(start_byte),
                    end_byte=int(end_byte),
                    raw_bin_offset=d.raw_bin_offset,
                    raw_byte_length=d.raw_byte_length,
                    prev_chunk_id=str(prev_chunk_id) if prev_chunk_id else None,
                    next_chunk_id=str(next_chunk_id) if next_chunk_id else None,
                    epistemic_hint=str(epistemic_hint) if epistemic_hint else None,
                )
                if len(chunks) != meta.chunk_ord:
                    # Fallback if sparse/non-contiguous chunk_ord ever appears
                    while len(chunks) <= meta.chunk_ord:
                        chunks.append(meta)
                else:
                    chunks.append(meta)
                chunk_id_to_ord[meta.chunk_id] = meta.chunk_ord
                d.chunk_ords.append(meta.chunk_ord)
                d.chunk_starts.append(meta.start_byte)
                d.section_chunk_ords.setdefault(meta.section_id, []).append(meta.chunk_ord)
        finally:
            conn.close()

        rg_docs_dir: Path | None = None
        rg_doc_ids: list[str] = list(docs.keys())
        doc_ords_file = snapshot_dir / "rg_docs" / "doc_ords.json"
        if doc_ords_file.is_file():
            rg_docs_dir = snapshot_dir / "rg_docs"
            doc_ords_payload = json.loads(doc_ords_file.read_text(encoding="utf-8"))
            if isinstance(doc_ords_payload.get("doc_ids"), list):
                rg_doc_ids = [str(x) for x in doc_ords_payload["doc_ids"]]

        bm25_col = None
        if (snapshot_dir / "bm25.zvec").exists():
            with self._maybe_redirect_stdout():
                bm25_col = zvec_index.open_read_only(snapshot_dir / "bm25.zvec")

        sparse_inv = None
        sparse_col = None
        if open_sparse:
            inv_path = snapshot_dir / "neural_sparse.inv"
            if inv_path.is_file():
                sparse_inv = sparse_inverted_index.SparseInvertedIndex.open_read_only(inv_path)
            elif (snapshot_dir / "neural_sparse.zvec").exists():
                with self._maybe_redirect_stdout():
                    sparse_col = zvec_index.open_read_only(snapshot_dir / "neural_sparse.zvec")

        term_stats_file = snapshot_dir / "term_stats.sqlite"
        term_stats_path = term_stats_file if term_stats_file.is_file() else None
        rg_doc_id_to_ord = {did: idx for idx, did in enumerate(rg_doc_ids)}

        return SnapshotHandle(
            snapshot_dir=snapshot_dir,
            sqlite_path=sqlite_path,
            raw_bin_path=raw_bin_path,
            manifest=manifest,
            corpus_version=corpus_version,
            chunks=chunks,
            chunk_id_to_ord=chunk_id_to_ord,
            docs=docs,
            rg_doc_ids=rg_doc_ids,
            rg_docs_dir=rg_docs_dir,
            rg_doc_id_to_ord=rg_doc_id_to_ord,
            term_stats_path=term_stats_path,
            bm25_col=bm25_col,
            sparse_col=sparse_col,
            sparse_inv=sparse_inv,
        )

    def _resolve_snapshot(self, params: dict[str, Any]) -> SnapshotHandle:
        snap_dir = params.get("snapshot_dir")
        if snap_dir:
            resolved = str(Path(str(snap_dir)).resolve())
            with self._snapshot_lock:
                handle = self.snapshots.get(resolved)
            if handle is not None:
                return handle
            self.open_snapshot({"snapshot_dir": resolved})
            with self._snapshot_lock:
                return self.snapshots[resolved]
        with self._snapshot_lock:
            if self.active_snapshot_key and self.active_snapshot_key in self.snapshots:
                return self.snapshots[self.active_snapshot_key]
        raise ValueError(
            "No snapshot is currently open; call open_snapshot first or pass snapshot_dir"
        )

    # ------------------------------------------------------------------
    # Layer 1-4 Multi-Condition Search
    # ------------------------------------------------------------------

    def _term_df_map(self, handle: SnapshotHandle, terms: list[str]) -> dict[str, int]:
        conn = handle.open_term_stats()
        if conn is None or not terms:
            return {}
        tok_by_term: dict[str, tuple[str, ...]] = {}
        all_toks: list[str] = []
        for t in terms:
            toks = sag2_v1.tokens(t)
            tok_by_term[t] = toks
            all_toks.extend(toks)
        if not all_toks:
            return {}
        df_map = sidecar.df_body(conn, list(dict.fromkeys(all_toks)))
        out: dict[str, int] = {}
        for t, toks in tok_by_term.items():
            if toks:
                out[t] = min(df_map.get(tok, 0) for tok in toks)
        return out

    def _narrow_docs_via_term_stats(
        self,
        handle: SnapshotHandle,
        pattern: str,
        *,
        is_regex: bool,
        candidate_doc_ids: set[str] | None,
        title_matched_docs: set[str] | None = None,
    ) -> set[str] | None:
        """Stage-1 inverted-index doc narrowing via ``term_stats.sqlite`` before ``rg``."""
        conn = handle.open_term_stats()
        if conn is None or not pattern:
            return candidate_doc_ids

        if is_regex:
            lit_runs = _extract_safe_regex_literals(pattern)
            raw_toks: list[str] = []
            for run in lit_runs:
                raw_toks.extend(sag2_v1.tokens(run))
            toks = [t for t in dict.fromkeys(raw_toks) if len(t) >= 3]
        else:
            toks = [t for t in dict.fromkeys(sag2_v1.tokens(pattern)) if len(t) >= 2]

        if not toks:
            return candidate_doc_ids

        df_map = sidecar.df_body(conn, toks)
        ordered_toks = sorted(toks, key=lambda t: (df_map.get(t, 0), -len(t), t))
        title_hits = (
            (title_matched_docs & candidate_doc_ids)
            if (title_matched_docs is not None and candidate_doc_ids is not None)
            else (set(title_matched_docs) if title_matched_docs is not None else set())
        )

        # Zero-DF short-circuit (guarded against tiny synthetic mid-word substring fixtures)
        if df_map.get(ordered_toks[0], 0) == 0:
            if not is_regex and len(ordered_toks) == 1 and len(handle.docs) <= 500:
                return candidate_doc_ids
            return title_hits

        narrowed: set[str] | None = (
            set(candidate_doc_ids) if candidate_doc_ids is not None else None
        )
        for tok in ordered_toks:
            rows = conn.execute(
                "SELECT DISTINCT chunk_ord FROM tf "
                "WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
                (tok,),
            ).fetchall()
            tok_docs: set[str] = set()
            n_chunks = len(handle.chunks)
            for row in rows:
                cord = int(row[0])
                if 0 <= cord < n_chunks:
                    tok_docs.add(handle.chunks[cord].doc_id)
            tok_docs |= title_hits
            narrowed = tok_docs if narrowed is None else (narrowed & tok_docs)
            if not narrowed:
                break

        if (
            narrowed is not None
            and not narrowed
            and not is_regex
            and len(ordered_toks) == 1
            and len(handle.docs) <= 500
        ):
            return candidate_doc_ids
        return narrowed

    def _title_candidate_doc_ids(
        self,
        handle: SnapshotHandle,
        pattern_or_tokens: str | Sequence[str],
        *,
        is_regex: bool,
        allowed_doc_ids: set[str] | None,
    ) -> set[str] | None:
        """Use ``term_stats.sqlite`` (``tf_title > 0``) to avoid O(N_docs) Python title scans."""
        if allowed_doc_ids is not None and len(allowed_doc_ids) <= 5_000:
            return None
        if len(handle.docs) <= 5_000:
            return None
        conn = handle.open_term_stats()
        if conn is None:
            return None

        if isinstance(pattern_or_tokens, str):
            raw_pattern = pattern_or_tokens.strip()
            if not raw_pattern:
                return None
            if is_regex:
                if "|" in raw_pattern:
                    return None
                lit_runs = _extract_safe_regex_literals(raw_pattern)
                raw_toks: list[str] = []
                for run in lit_runs:
                    raw_toks.extend(sag2_v1.tokens(run))
                toks = [t for t in dict.fromkeys(raw_toks) if len(t) >= 3]
            else:
                toks = [t for t in dict.fromkeys(sag2_v1.tokens(raw_pattern)) if len(t) >= 2]
        else:
            toks = [t for t in dict.fromkeys(str(x) for x in pattern_or_tokens) if len(t) >= 2]

        if not toks:
            return None

        df_map = sidecar.df_body(conn, toks)
        ordered_toks = sorted(toks, key=lambda t: (df_map.get(t, 0), -len(t), t))
        # Narrow on the single rarest title token (intersected across at most 2 rarest tokens)
        narrowed: set[str] | None = (
            set(allowed_doc_ids) if allowed_doc_ids is not None else None
        )
        n_chunks = len(handle.chunks)
        for tok in ordered_toks[:2]:
            rows = conn.execute(
                "SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND tf_title > 0",
                (tok,),
            ).fetchall()
            tok_docs: set[str] = set()
            for row in rows:
                cord = int(row[0])
                if 0 <= cord < n_chunks:
                    tok_docs.add(handle.chunks[cord].doc_id)
            narrowed = tok_docs if narrowed is None else (narrowed & tok_docs)
            if not narrowed:
                return set()
        return narrowed

    def _find_docs_with_term(
        self,
        handle: SnapshotHandle,
        term: str,
        *,
        is_regex: bool,
        candidate_doc_ids: set[str] | None,
    ) -> set[str]:
        """Full-corpus doc-ID match for ``term`` via Stage-1 narrowing + batched ``rg -l``."""
        matched_docs: set[str] = set()
        compiled_re: re.Pattern[str] | None = None
        eff_regex = is_regex
        if eff_regex:
            try:
                compiled_re = re.compile(term, re.IGNORECASE)
            except re.error:
                eff_regex = False
        term_lower = term.lower()

        docs_to_scan = (
            [handle.docs[d] for d in candidate_doc_ids if d in handle.docs]
            if candidate_doc_ids is not None
            else list(handle.docs.values())
        )
        title_candidates = self._title_candidate_doc_ids(
            handle,
            term,
            is_regex=eff_regex,
            allowed_doc_ids=candidate_doc_ids,
        )
        title_matched: set[str] = set()
        title_scan_docs = (
            [handle.docs[d] for d in title_candidates if d in handle.docs]
            if title_candidates is not None
            else docs_to_scan
        )
        for doc in title_scan_docs:
            hit_title = (
                bool(compiled_re.search(doc.title))
                if (eff_regex and compiled_re is not None)
                else term_lower in doc.title.lower()
            )
            if hit_title:
                matched_docs.add(doc.doc_id)
                title_matched.add(doc.doc_id)
        remaining: set[str] = {
            doc.doc_id for doc in docs_to_scan if doc.doc_id not in title_matched
        }

        if not remaining:
            return matched_docs

        if not eff_regex:
            narrowed_remaining = self._narrow_docs_via_term_stats(
                handle,
                term,
                is_regex=False,
                candidate_doc_ids=remaining,
                title_matched_docs=title_matched,
            )
            if narrowed_remaining is not None:
                remaining = {did for did in remaining if did in narrowed_remaining}
                if not remaining:
                    return matched_docs

        if handle.rg_docs_dir is None:
            for did in remaining:
                doc = handle.docs.get(did)
                if doc is None:
                    continue
                raw_txt = handle.read_bytes(doc.raw_bin_offset, doc.raw_byte_length).decode(
                    "utf-8", errors="replace"
                )
                hit_body = (
                    bool(compiled_re.search(raw_txt))
                    if (eff_regex and compiled_re is not None)
                    else term_lower in raw_txt.lower()
                )
                if hit_body:
                    matched_docs.add(did)
            return matched_docs

        rg_exe = shutil.which(RG_EXECUTABLE) or RG_EXECUTABLE
        cmd = [rg_exe, *RG_BASE_FLAGS, "-l", "-i"]
        if not eff_regex:
            cmd.append("--fixed-strings")
        cmd.extend(["--", term])

        if len(remaining) <= _RG_MAX_EXPLICIT_TARGETS:
            targets: list[str] = []
            for did in remaining:
                ord_val = handle.rg_doc_id_to_ord.get(did)
                if ord_val is None:
                    continue
                candidate = handle.rg_docs_dir / f"{ord_val // 1000:04d}" / f"{ord_val}.txt"
                if candidate.is_file():
                    targets.append(str(candidate))
            target_batches = [
                targets[i : i + _RG_TARGET_BATCH_SIZE]
                for i in range(0, len(targets), _RG_TARGET_BATCH_SIZE)
            ]
        else:
            target_batches = [[str(handle.rg_docs_dir)]]

        if not target_batches:
            return matched_docs

        for batch in target_batches:
            proc = subprocess.run(
                [*cmd, *batch],
                capture_output=True,
                text=True,
                timeout=_RG_TIMEOUT_S,
                check=False,
            )
            if proc.returncode == 2 and eff_regex:
                proc = subprocess.run(
                    [rg_exe, *RG_BASE_FLAGS, "-l", "-i", "--fixed-strings", "--", term, *batch],
                    capture_output=True,
                    text=True,
                    timeout=_RG_TIMEOUT_S,
                    check=False,
                )

            for line in proc.stdout.splitlines():
                if not line:
                    continue
                try:
                    doc_ord = int(Path(line.strip()).stem)
                except ValueError:
                    continue
                if 0 <= doc_ord < len(handle.rg_doc_ids):
                    did = handle.rg_doc_ids[doc_ord]
                    if did in remaining:
                        matched_docs.add(did)
        return matched_docs

    def _run_rg_json_matches(
        self,
        handle: SnapshotHandle,
        pattern: str,
        *,
        is_regex: bool,
        candidate_doc_ids: set[str] | None,
    ) -> dict[int, list[tuple[int, str]]]:
        """Collect ALL chunk-level (byte_offset, match_text) hits without -m 4 or limit*3 cutoff."""
        hits_by_chunk: dict[int, list[tuple[int, str]]] = {}
        compiled_re: re.Pattern[str] | None = None
        eff_regex = is_regex
        if eff_regex:
            try:
                compiled_re = re.compile(pattern, re.IGNORECASE)
            except re.error:
                eff_regex = False
        pat_lower = pattern.lower()

        if handle.rg_docs_dir is None:
            docs_iter = (
                [handle.docs[d] for d in candidate_doc_ids if d in handle.docs]
                if candidate_doc_ids is not None
                else list(handle.docs.values())
            )
            for doc in docs_iter:
                for cord in doc.chunk_ords:
                    meta = handle.chunks[cord]
                    c_txt = handle.read_chunk_text(meta)
                    matched_txt: str | None = None
                    if eff_regex and compiled_re is not None:
                        m = compiled_re.search(c_txt)
                        if m is not None:
                            matched_txt = m.group(0)
                    elif pat_lower in c_txt.lower():
                        matched_txt = pattern
                    if matched_txt is not None:
                        hits_by_chunk.setdefault(cord, []).append((meta.start_byte, matched_txt))
            return hits_by_chunk

        rg_exe = shutil.which(RG_EXECUTABLE) or RG_EXECUTABLE
        cmd = [rg_exe, *RG_BASE_FLAGS, "--json", "-i"]
        if not eff_regex:
            cmd.append("--fixed-strings")
        cmd.extend(["--", pattern])

        if candidate_doc_ids is not None and len(candidate_doc_ids) <= _RG_MAX_EXPLICIT_TARGETS:
            targets: list[str] = []
            for did in candidate_doc_ids:
                ord_val = handle.rg_doc_id_to_ord.get(did)
                if ord_val is None:
                    continue
                candidate = handle.rg_docs_dir / f"{ord_val // 1000:04d}" / f"{ord_val}.txt"
                if candidate.is_file():
                    targets.append(str(candidate))
            target_batches = [
                targets[i : i + _RG_TARGET_BATCH_SIZE]
                for i in range(0, len(targets), _RG_TARGET_BATCH_SIZE)
            ]
        else:
            target_batches = [[str(handle.rg_docs_dir)]]

        if not target_batches:
            return hits_by_chunk

        for batch in target_batches:
            proc = subprocess.run(
                [*cmd, *batch],
                capture_output=True,
                text=True,
                timeout=_RG_TIMEOUT_S,
                check=False,
            )
            if proc.returncode == 2 and eff_regex:
                fixed_cmd = [rg_exe, *RG_BASE_FLAGS, "--json", "-i", "--fixed-strings"]
                proc = subprocess.run(
                    [*fixed_cmd, "--", pattern, *batch],
                    capture_output=True,
                    text=True,
                    timeout=_RG_TIMEOUT_S,
                    check=False,
                )

            for line in proc.stdout.splitlines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") != "match":
                    continue
                data = event.get("data") or {}
                path_text = (data.get("path") or {}).get("text") or ""
                try:
                    doc_ord = int(Path(path_text).stem)
                except ValueError:
                    continue
                if doc_ord < 0 or doc_ord >= len(handle.rg_doc_ids):
                    continue
                doc_id = handle.rg_doc_ids[doc_ord]
                if candidate_doc_ids is not None and doc_id not in candidate_doc_ids:
                    continue
                abs_base = int(data.get("absolute_offset", 0))
                submatches = data.get("submatches") or []
                if not submatches:
                    cord = handle.find_chunk_for_offset(doc_id, abs_base)
                    if cord is not None:
                        hits_by_chunk.setdefault(cord, []).append((abs_base, pattern))
                    continue
                for sub in submatches:
                    abs_off = abs_base + int(sub.get("start", 0))
                    cord = handle.find_chunk_for_offset(doc_id, abs_off)
                    if cord is None:
                        continue
                    matched_txt = str((sub.get("match") or {}).get("text") or pattern)
                    hits_by_chunk.setdefault(cord, []).append((abs_off, matched_txt))
        return hits_by_chunk

    @staticmethod
    def _matches_pattern(text: str, pattern: str, *, compiled_re: re.Pattern[str] | None) -> bool:
        if not pattern:
            return True
        if compiled_re is not None:
            return bool(compiled_re.search(text))
        return pattern.lower() in text.lower()

    def _get_wiki_aliases_by_doc(self, handle: SnapshotHandle) -> dict[str, str]:
        """Cache canonical entity/alias text from linked wiki_entity cards per raw doc_id."""
        if handle._wiki_aliases_by_doc is not None:
            return handle._wiki_aliases_by_doc
        with handle._cache_lock:
            if handle._wiki_aliases_by_doc is not None:
                return handle._wiki_aliases_by_doc
            aliases_by_doc: dict[str, list[str]] = {}
            for doc in handle.docs.values():
                nm = doc.native_metadata
                if not (nm.get("wiki_card_type") or nm.get("doc_kind") == "wiki_card"):
                    continue
                linked_ids = self._parse_linked_doc_ids(nm)
                if not linked_ids:
                    continue
                parts: list[str] = []
                if doc.title:
                    parts.append(doc.title)
                for key in ("canonical_name", "entity_name", "aliases", "aliases_json"):
                    val = nm.get(key)
                    if isinstance(val, list):
                        parts.extend(str(v).strip() for v in val if str(v).strip())
                    elif isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                if doc.chunk_ords:
                    parts.append(handle.read_chunk_text(handle.chunks[doc.chunk_ords[0]])[:360])
                card_text = " | ".join(dict.fromkeys(parts))[:600]
                if not card_text:
                    continue
                for lid in linked_ids:
                    bucket = aliases_by_doc.setdefault(lid, [])
                    if len(bucket) < 4:
                        bucket.append(card_text)
            handle._wiki_aliases_by_doc = {
                lid: "\n".join(vals)[:1200] for lid, vals in aliases_by_doc.items()
            }
            return handle._wiki_aliases_by_doc

    @staticmethod
    def _split_top_level_regex_alts(pattern: str) -> list[str]:
        branches: list[str] = []
        buf: list[str] = []
        paren_depth = 0
        in_bracket = False
        escaped = False
        for ch in pattern:
            if escaped:
                buf.append(ch)
                escaped = False
                continue
            if ch == "\\":
                buf.append(ch)
                escaped = True
                continue
            if ch == "[" and not in_bracket:
                in_bracket = True
                buf.append(ch)
                continue
            if ch == "]" and in_bracket:
                in_bracket = False
                buf.append(ch)
                continue
            if not in_bracket:
                if ch == "(":
                    paren_depth += 1
                elif ch == ")" and paren_depth > 0:
                    paren_depth -= 1
                elif ch == "|" and paren_depth == 0:
                    branches.append("".join(buf).strip())
                    buf = []
                    continue
            buf.append(ch)
        branches.append("".join(buf).strip())
        return [b for b in branches if b]

    @classmethod
    def _extract_group_subterms(cls, term: str) -> tuple[bool, list[tuple[str, ...]]]:
        """Extract indexable token tuples per literal/regex branch for fast SQLite pruning."""
        is_re, pat = _is_window_regex_term(term)
        if not pat:
            return True, []
        if not is_re:
            toks = tuple(dict.fromkeys(t for t in sag2_v1.tokens(pat) if len(t) >= 2))
            return (True, [toks]) if toks else (False, [])
        branches = cls._split_top_level_regex_alts(pat)
        branch_tuples: list[tuple[str, ...]] = []
        all_indexable = True
        for branch in branches:
            lit_runs = _extract_safe_regex_literals(branch)
            raw_toks: list[str] = []
            for run in lit_runs:
                raw_toks.extend(sag2_v1.tokens(run))
            toks = tuple(dict.fromkeys(t for t in raw_toks if len(t) >= 2))
            if toks:
                branch_tuples.append(toks)
            else:
                all_indexable = False
        return all_indexable, branch_tuples

    def _query_group_docs_sqlite(
        self,
        handle: SnapshotHandle,
        conn: sqlite3.Connection,
        token_tuples: list[tuple[str, ...]],
        df_map: dict[str, int],
        *,
        restrict_doc_ids: set[str] | None,
        include_wiki_aliases: bool,
    ) -> set[str]:
        """Fetch doc_ids matching ANY token_tuple in the group via term_stats.sqlite."""
        out_docs: set[str] = set()
        n_chunks = len(handle.chunks)
        for toks in token_tuples:
            if not toks or any(df_map.get(t, 0) == 0 for t in toks):
                continue
            ordered = sorted(toks, key=lambda t: (df_map.get(t, 0), -len(t), t))
            if (
                restrict_doc_ids is not None
                and len(restrict_doc_ids) <= 1_500
                and df_map.get(ordered[0], 0) > 40_000
            ):
                # Defer exact matching of high-DF terms to fast in-memory pread verification
                out_docs |= restrict_doc_ids
                continue
            cand_for_phrase: set[str] | None = None
            for tok in ordered[:2]:
                rows = conn.execute(
                    "SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
                    (tok,),
                ).fetchall()
                tok_docs: set[str] = set()
                for row in rows:
                    cord = int(row[0])
                    if 0 <= cord < n_chunks:
                        did = handle.chunks[cord].doc_id
                        if restrict_doc_ids is not None and did not in restrict_doc_ids:
                            # Still check if it's a wiki card linking into restrict_doc_ids
                            if include_wiki_aliases and did in handle.docs:
                                dnm = handle.docs[did].native_metadata
                                if dnm.get("wiki_card_type") or dnm.get("doc_kind") == "wiki_card":
                                    tok_docs.add(did)
                            continue
                        tok_docs.add(did)
                if include_wiki_aliases and tok_docs:
                    expanded_wiki_links: set[str] = set()
                    for did in tok_docs:
                        dmeta = handle.docs.get(did)
                        if dmeta is None:
                            continue
                        nm = dmeta.native_metadata
                        if nm.get("wiki_card_type") or nm.get("doc_kind") == "wiki_card":
                            for lid in self._parse_linked_doc_ids(nm):
                                if restrict_doc_ids is None or lid in restrict_doc_ids:
                                    expanded_wiki_links.add(lid)
                    tok_docs |= expanded_wiki_links
                if restrict_doc_ids is not None:
                    tok_docs = {d for d in tok_docs if d in restrict_doc_ids}
                cand_for_phrase = tok_docs if cand_for_phrase is None else (cand_for_phrase & tok_docs)
                if not cand_for_phrase:
                    break
            if cand_for_phrase:
                out_docs |= cand_for_phrase
        return out_docs

    def _run_layer2_local_window(
        self,
        handle: SnapshotHandle,
        pattern: str,
        *,
        strictness_tier: str,
        allowed_doc_ids: set[str] | None,
        window_logic: dict[str, Any] | None,
        limit: int = 120,
        explain_out: list[str] | None = None,
        rank_query: str = "",
    ) -> tuple[list[tuple[int, float, list[str]]], set[int] | None]:
        """Full-corpus Layer 2 pattern & LocalWindow search without alphabetical truncation.

        Returns ``(ranked_hits, passing_chunk_ords)``, where ``passing_chunk_ords`` is
        ``None`` when no ``window_logic`` constraint was supplied (additive grep only) or
        a ``set[int]`` of every chunk ordinal participating in verified local windows across
        the entire corpus for orthogonal Layer 3 Zvec pushdown.
        """
        pattern = str(pattern or "").strip()
        is_regex = bool(
            pattern and (strictness_tier == "LOOSE_REGEX" or _REGEX_META_RE.search(pattern))
        )
        compiled_re: re.Pattern[str] | None = None
        if pattern and is_regex:
            try:
                compiled_re = re.compile(pattern, re.IGNORECASE)
            except re.error:
                is_regex = False
                compiled_re = None

        # Case A: pattern grep only (no LocalWindow rules) — Stage-1 index narrowing first
        if not window_logic:
            if not pattern:
                return [], None
            title_cands = self._title_candidate_doc_ids(
                handle,
                pattern,
                is_regex=is_regex,
                allowed_doc_ids=allowed_doc_ids,
            )
            if title_cands is not None:
                title_docs_iter = (handle.docs[d] for d in title_cands if d in handle.docs)
            elif allowed_doc_ids is not None:
                title_docs_iter = (handle.docs[d] for d in allowed_doc_ids if d in handle.docs)
            else:
                title_docs_iter = iter(handle.docs.values())
            title_matched_docs = {
                doc.doc_id
                for doc in title_docs_iter
                if doc.chunk_ords
                and self._matches_pattern(doc.title, pattern, compiled_re=compiled_re)
            }
            narrowed_docs = self._narrow_docs_via_term_stats(
                handle,
                pattern,
                is_regex=is_regex,
                candidate_doc_ids=allowed_doc_ids,
                title_matched_docs=title_matched_docs,
            )
            if narrowed_docs is not None and len(narrowed_docs) == 0:
                rg_matches: dict[int, list[tuple[int, str]]] = {}
            else:
                eff_cands = narrowed_docs if narrowed_docs is not None else allowed_doc_ids
                rg_matches = self._run_rg_json_matches(
                    handle,
                    pattern,
                    is_regex=is_regex,
                    candidate_doc_ids=eff_cands,
                )
            hits_map: dict[tuple[str, str, str], tuple[int, float, list[str]]] = {}
            for doc_id in title_matched_docs:
                doc = handle.docs[doc_id]
                cord = doc.chunk_ords[0]
                meta = handle.chunks[cord]
                key = (doc_id, meta.chunk_id, f"title:{cord}")
                hits_map[key] = (cord, 1.5, [pattern])
            for cord, match_entries in rg_matches.items():
                meta = handle.chunks[cord]
                anchors = list(dict.fromkeys(m_txt for _off, m_txt in match_entries))
                title_bonus = 0.5 if meta.doc_id in title_matched_docs else 0.0
                key = (meta.doc_id, meta.chunk_id, f"rg:{meta.start_byte}-{meta.end_byte}")
                hits_map[key] = (
                    cord,
                    1.0 + title_bonus + 0.1 * len(anchors) + 0.05 * len(match_entries),
                    anchors,
                )
            ordered = sorted(
                hits_map.values(),
                key=lambda item: (-item[1], -len(item[2]), item[0]),
            )[:limit]
            return ordered, None

        # Case B: LocalWindow co-occurrence / exclusion across FULL corpus
        lw_started = time.perf_counter()
        must_all = [
            str(t).strip() for t in (window_logic.get("must_cooccur_all") or []) if str(t).strip()
        ]
        must_any = [
            str(t).strip() for t in (window_logic.get("must_cooccur_any") or []) if str(t).strip()
        ]
        must_groups = [
            [str(t).strip() for t in g if str(t).strip()]
            for g in (window_logic.get("must_cooccur_groups") or [])
            if isinstance(g, list)
        ]
        must_groups = [g for g in must_groups if g]
        include_wiki_aliases = bool(window_logic.get("include_linked_wiki_aliases", True))
        explicit_min_groups = window_logic.get("min_groups_matched")

        candidate_docs: set[str] | None = (
            set(allowed_doc_ids) if allowed_doc_ids is not None else None
        )

        if pattern:
            candidate_docs = self._find_docs_with_term(
                handle, pattern, is_regex=is_regex, candidate_doc_ids=candidate_docs
            )
            if not candidate_docs:
                if explain_out is not None:
                    explain_out.append(f"total={len(handle.docs)} | pattern_miss='{pattern}' -> pass=0 docs")
                return [], set()

        if must_all:
            df_map = self._term_df_map(handle, must_all)
            ordered_must_all = sorted(
                must_all,
                key=lambda t: (df_map.get(t, 10**9), -len(t), t),
            )
            for term in ordered_must_all:
                is_t_re, t_pat = _is_window_regex_term(term)
                candidate_docs = self._find_docs_with_term(
                    handle, t_pat, is_regex=is_t_re, candidate_doc_ids=candidate_docs
                )
                if not candidate_docs:
                    if explain_out is not None:
                        explain_out.append(
                            f"total={len(handle.docs)} | must_cooccur_all='{term}' -> pass=0 docs"
                        )
                    return [], set()

        if must_any:
            any_union: set[str] = set()
            for term in must_any:
                is_t_re, t_pat = _is_window_regex_term(term)
                any_union |= self._find_docs_with_term(
                    handle, t_pat, is_regex=is_t_re, candidate_doc_ids=candidate_docs
                )
            candidate_docs = any_union
            if not candidate_docs:
                if explain_out is not None:
                    explain_out.append(f"total={len(handle.docs)} | must_cooccur_any -> pass=0 docs")
                return [], set()

        # LogicalRAG CNF multi-group pruning & lazy quorum fallback tracking
        group_explain_parts: list[str] = []
        fallback_note = "none"
        group_doc_sets: dict[int, set[str]] = {}
        unrestricted_group_sets: dict[int, set[str]] = {}
        sqlite_ctx: tuple[
            sqlite3.Connection,
            set[str] | None,
            list[tuple[int, bool, list[tuple[str, ...]]]],
            dict[str, int],
        ] | None = None
        fallback_mem_pool: set[str] | None = None

        if must_groups:
            conn = handle.open_term_stats() if len(handle.docs) > 500 else None
            base_docs = candidate_docs
            if conn is not None:
                parsed_groups: list[tuple[int, bool, list[tuple[str, ...]]]] = []
                all_tokens: list[str] = []
                for gi, grp in enumerate(must_groups):
                    grp_indexable = True
                    grp_tuples: list[tuple[str, ...]] = []
                    for t in grp:
                        t_idx, t_tups = self._extract_group_subterms(t)
                        if not t_idx:
                            grp_indexable = False
                        for tup in t_tups:
                            grp_tuples.append(tup)
                            all_tokens.extend(tup)
                    parsed_groups.append((gi, grp_indexable, grp_tuples))

                df_map_all: dict[str, int] = {}
                uniq_toks = list(dict.fromkeys(all_tokens))
                if uniq_toks:
                    for off in range(0, len(uniq_toks), 400):
                        batch = uniq_toks[off : off + 400]
                        ph = ",".join("?" for _ in batch)
                        for t_name, t_df in conn.execute(
                            f"SELECT term, df_all FROM term WHERE term IN ({ph})", batch
                        ).fetchall():
                            df_map_all[str(t_name)] = int(t_df)

                def _est_group_df(item: tuple[int, bool, list[tuple[str, ...]]]) -> int:
                    _gi, is_idx, tups = item
                    if not is_idx:
                        return 10**12
                    return sum(
                        min((df_map_all.get(tok, 0) for tok in tup), default=0)
                        for tup in tups
                        if all(df_map_all.get(tok, 0) > 0 for tok in tup)
                    )

                sorted_groups = sorted(parsed_groups, key=_est_group_df)
                est_by_gi = {gi: _est_group_df((gi, idx, tups)) for gi, idx, tups in parsed_groups}
                req_k = (
                    max(1, min(len(must_groups), int(explicit_min_groups)))
                    if explicit_min_groups is not None
                    else len(must_groups)
                )
                sqlite_ctx = (conn, base_docs, sorted_groups, df_map_all)

                n_fetch = (
                    len(sorted_groups)
                    if req_k == len(must_groups)
                    else min(len(sorted_groups), max(1, len(must_groups) - req_k + 1))
                )
                for rank_pos, (gi, is_idx, tups) in enumerate(sorted_groups):
                    if not is_idx:
                        group_explain_parts.append(f"g{gi}~regex")
                        continue
                    should_query = (
                        rank_pos < n_fetch
                        and (
                            req_k < len(must_groups)
                            or candidate_docs is None
                            or len(candidate_docs) > 0
                        )
                        and (rank_pos == 0 or est_by_gi[gi] <= 35_000)
                    )
                    if should_query:
                        restrict = (
                            candidate_docs
                            if (req_k == len(must_groups) and rank_pos > 0)
                            else base_docs
                        )
                        g_docs = self._query_group_docs_sqlite(
                            handle,
                            conn,
                            tups,
                            df_map_all,
                            restrict_doc_ids=restrict,
                            include_wiki_aliases=include_wiki_aliases,
                        )
                        group_doc_sets[gi] = g_docs
                        if restrict is base_docs:
                            unrestricted_group_sets[gi] = g_docs
                        group_explain_parts.append(f"g{gi}={len(g_docs)}")
                        if req_k == len(must_groups):
                            candidate_docs = (
                                g_docs if candidate_docs is None else (candidate_docs & g_docs)
                            )
                    else:
                        group_explain_parts.append(f"g{gi}~df({est_by_gi[gi]})")

                explain_map = {
                    p.split("=")[0].split("~")[0]: p for p in group_explain_parts
                }
                group_explain_parts = [
                    explain_map[f"g{i}"]
                    for i in range(len(must_groups))
                    if f"g{i}" in explain_map
                ]

                if req_k < len(must_groups):
                    doc_counts: dict[str, int] = {}
                    for gset in group_doc_sets.values():
                        for d in gset:
                            doc_counts[d] = doc_counts.get(d, 0) + 1
                    candidate_docs = set(
                        sorted(doc_counts.keys(), key=lambda d: (-doc_counts[d], d))[:800]
                    )
            else:
                all_pool = set(handle.docs.keys()) if base_docs is None else set(base_docs)
                group_explain_parts = [f"g{i}(mem)" for i in range(len(must_groups))]
                candidate_docs = all_pool
                if explicit_min_groups is None and len(must_groups) >= 2:
                    fallback_mem_pool = all_pool

        if candidate_docs is None:
            candidate_docs = set(handle.docs.keys())

        window_unit = str(window_logic.get("window_unit") or "SECTION")
        must_exclude = [
            str(t).strip() for t in (window_logic.get("must_exclude") or []) if str(t).strip()
        ]
        wiki_aliases = (
            self._get_wiki_aliases_by_doc(handle)
            if (must_groups and include_wiki_aliases)
            else {}
        )
        compiled_cache: dict[str, re.Pattern[str] | None] = {}

        def _apply_doc_exclude(cands: set[str]) -> set[str]:
            if not (must_exclude and window_unit == "DOC" and cands):
                return cands
            out = set(cands)
            for ex_term in must_exclude:
                if not out:
                    break
                is_ex_re, ex_pat = _is_window_regex_term(ex_term)
                excl_docs = self._find_docs_with_term(
                    handle, ex_pat, is_regex=is_ex_re, candidate_doc_ids=out
                )
                out -= excl_docs
            return out

        def _chunk_direct_anchors(meta: ChunkMeta, doc: DocMeta, *, is_first: bool) -> list[str]:
            c_txt = handle.read_chunk_text(meta)
            check_txt = f"{doc.title}\n{c_txt}" if is_first else c_txt
            check_lower = check_txt.lower()
            found: list[str] = []
            if pattern and self._matches_pattern(check_txt, pattern, compiled_re=compiled_re):
                found.append(pattern)
            for term in (*must_all, *must_any):
                if _window_term_matches(check_txt, check_lower, term, compiled_cache=compiled_cache):
                    if term not in found:
                        found.append(term)
            for grp in must_groups:
                for term in grp:
                    if _window_term_matches(
                        check_txt, check_lower, term, compiled_cache=compiled_cache
                    ):
                        if term not in found:
                            found.append(term)
                        break
            return found

        raw_win_bytes = window_logic.get("window_bytes")
        raw_win_tokens = window_logic.get("window_tokens")
        window_bytes = int(raw_win_bytes) if raw_win_bytes else None
        window_tokens = int(raw_win_tokens) if raw_win_tokens else None
        use_bounded_span = bool(
            window_bytes
            or window_tokens
            or window_unit in {"LOCAL_BYTES", "TOKEN_WINDOW", "BYTES", "TOKENS"}
        )

        broad_cap_info: tuple[int, int] | None = None

        def _verify_windows(
            cand_doc_set: set[str],
            *,
            min_groups_override: int | None = None,
        ) -> tuple[dict[tuple[str, str, str], tuple[int, float, list[str]]], set[int] | None]:
            nonlocal broad_cap_info
            eff_cands = _apply_doc_exclude(cand_doc_set)
            passing: set[int] = set()
            v_map: dict[tuple[str, str, str], tuple[int, float, list[str]]] = {}
            if not eff_cands:
                return v_map, passing

            verify_cands: list[str]
            is_broad_large = len(handle.docs) > 5_000 and len(eff_cands) > 600
            if is_broad_large:
                max_verify_docs = 400
                broad_cap_info = (max_verify_docs, len(eff_cands))
                q_text = (
                    rank_query.strip()
                    or " ".join(must_all[:4] or must_any[:4] or [t for g in must_groups for t in g[:2]])
                )
                prioritized: list[str] = []
                seen_p: set[str] = set()
                if q_text:
                    with contextlib.suppress(Exception):
                        z_hits = self._query_zvec_channel(
                            handle,
                            profile="statistical_bm25_v1",
                            query_text=q_text,
                            strictness_tier="MODERATE",
                            allowed_chunk_ords=None,
                            allowed_zvec_filter=None,
                            topk=min(zvec_index.MAX_TOPK, 2000),
                        )
                        for zh in z_hits:
                            if 0 <= zh.pk < len(handle.chunks):
                                did = handle.chunks[zh.pk].doc_id
                                if did in eff_cands and did not in seen_p:
                                    seen_p.add(did)
                                    prioritized.append(did)
                                    if len(prioritized) >= max_verify_docs:
                                        break
                if len(prioritized) < max_verify_docs:
                    for did in sorted(eff_cands):
                        if did not in seen_p:
                            prioritized.append(did)
                            seen_p.add(did)
                            if len(prioritized) >= max_verify_docs:
                                break
                verify_cands = prioritized
                eff_cands_iter: Any = verify_cands
            else:
                eff_cands_iter = sorted(eff_cands)

            if use_bounded_span:
                eff_bytes = max(64, window_bytes or 512)
                primary_terms = (
                    [pattern]
                    if pattern
                    else (must_all[:1] or must_any or (must_groups[0][:4] if must_groups else []))
                )
                for doc_id in eff_cands_iter:
                    doc = handle.docs.get(doc_id)
                    if doc is None or not doc.chunk_ords:
                        continue
                    if must_groups and (
                        doc.native_metadata.get("wiki_card_type")
                        or doc.native_metadata.get("doc_kind") == "wiki_card"
                    ):
                        continue
                    doc_raw = handle.read_bytes(doc.raw_bin_offset, doc.raw_byte_length)
                    doc_str = doc_raw.decode("utf-8", errors="replace")
                    tok_spans: list[tuple[int, int]] | None = None
                    if window_tokens:
                        tok_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", doc_str)]
                    match_spans: list[tuple[int, int]] = []
                    if pattern and compiled_re is not None:
                        match_spans = [(m.start(), m.end()) for m in compiled_re.finditer(doc_str)]
                    else:
                        doc_lower = doc_str.lower()
                        for pt in primary_terms:
                            pt_is_re, pt_pat = _is_window_regex_term(pt)
                            if pt_is_re and pt_pat:
                                with contextlib.suppress(re.error):
                                    for m in re.finditer(pt_pat, doc_str, re.IGNORECASE):
                                        match_spans.append((m.start(), m.end()))
                                continue
                            pt_l = pt_pat.lower()
                            if not pt_l:
                                continue
                            pos = 0
                            while True:
                                idx = doc_lower.find(pt_l, pos)
                                if idx < 0:
                                    break
                                match_spans.append((idx, idx + len(pt_l)))
                                pos = idx + max(1, len(pt_l))
                    if not match_spans:
                        match_spans = [(0, min(len(doc_str), 1))]

                    seen_doc_spans: list[tuple[int, int, int]] = []
                    is_ascii = len(doc_str) == len(doc_raw)
                    doc_extra = wiki_aliases.get(doc_id, "")
                    for c_start, c_end in sorted(match_spans):
                        if window_tokens and tok_spans:
                            t_starts = [ts[0] for ts in tok_spans]
                            lo_idx = max(0, bisect.bisect_left(t_starts, c_start) - window_tokens)
                            hi_idx = min(
                                len(tok_spans) - 1,
                                bisect.bisect_right(t_starts, c_end) + window_tokens,
                            )
                            w_c_start = tok_spans[lo_idx][0]
                            w_c_end = tok_spans[hi_idx][1]
                            if is_ascii:
                                b_start = w_c_start
                                b_end = w_c_end
                                m_b_start = c_start
                            else:
                                b_start = len(doc_str[:w_c_start].encode("utf-8"))
                                b_end = len(doc_str[:w_c_end].encode("utf-8"))
                                m_b_start = len(doc_str[:c_start].encode("utf-8"))
                            win_txt = doc_str[w_c_start:w_c_end]
                        else:
                            m_b_start = (
                                c_start if is_ascii else len(doc_str[:c_start].encode("utf-8"))
                            )
                            m_b_end = c_end if is_ascii else len(doc_str[:c_end].encode("utf-8"))
                            half = eff_bytes // 2
                            b_start = max(0, m_b_start - half)
                            b_end = min(len(doc_raw), m_b_end + half)
                            win_txt = doc_raw[b_start:b_end].decode("utf-8", errors="replace")

                        full_win_txt = f"{doc.title}\n{win_txt}"
                        win_res = _window_passes_logic_scored(
                            full_win_txt,
                            window_logic,
                            min_groups_override=min_groups_override,
                            extra_doc_context=doc_extra,
                            compiled_cache=compiled_cache,
                        )
                        if win_res is None:
                            continue
                        win_anchors, grp_hits = win_res
                        if pattern and not self._matches_pattern(
                            full_win_txt, pattern, compiled_re=compiled_re
                        ):
                            continue
                        cord = handle.find_chunk_for_offset(doc_id, m_b_start)
                        if cord is None:
                            cord = doc.chunk_ords[0]
                        if any(
                            prev_cord == cord
                            and min(b_end, prev_end) - max(b_start, prev_start)
                            > 0.75 * max(1, min(b_end - b_start, prev_end - prev_start))
                            for prev_cord, prev_start, prev_end in seen_doc_spans
                        ):
                            continue
                        seen_doc_spans.append((cord, b_start, b_end))
                        passing.add(cord)
                        meta = handle.chunks[cord]
                        merged_anchors = list(
                            dict.fromkeys([*([pattern] if pattern else []), *win_anchors])
                        )
                        win_id = f"b:{doc_id}:{cord}:{b_start}-{b_end}"
                        score = 1.5 + 0.5 * len(merged_anchors) + 0.6 * grp_hits
                        v_map[(doc_id, meta.chunk_id, win_id)] = (cord, score, merged_anchors)
            elif window_unit == "SLIDING_3_CHUNKS":
                for doc_id in eff_cands_iter:
                    doc = handle.docs.get(doc_id)
                    if doc is None:
                        continue
                    if must_groups and (
                        doc.native_metadata.get("wiki_card_type")
                        or doc.native_metadata.get("doc_kind") == "wiki_card"
                    ):
                        continue
                    doc_extra = wiki_aliases.get(doc_id, "")
                    for cord in doc.chunk_ords:
                        meta = handle.chunks[cord]
                        win_text = handle.read_window_text(meta, "SLIDING_3_CHUNKS")
                        win_res = _window_passes_logic_scored(
                            win_text,
                            window_logic,
                            min_groups_override=min_groups_override,
                            extra_doc_context=doc_extra,
                            compiled_cache=compiled_cache,
                        )
                        if win_res is None:
                            continue
                        win_anchors, grp_hits = win_res
                        if pattern and not self._matches_pattern(
                            win_text, pattern, compiled_re=compiled_re
                        ):
                            continue
                        passing.add(cord)
                        direct = _chunk_direct_anchors(
                            meta, doc, is_first=(cord == doc.chunk_ords[0])
                        )
                        w_start = (
                            handle.chunks[handle.chunk_id_to_ord[meta.prev_chunk_id]].start_byte
                            if meta.prev_chunk_id and meta.prev_chunk_id in handle.chunk_id_to_ord
                            else meta.start_byte
                        )
                        w_end = (
                            handle.chunks[handle.chunk_id_to_ord[meta.next_chunk_id]].end_byte
                            if meta.next_chunk_id and meta.next_chunk_id in handle.chunk_id_to_ord
                            else meta.end_byte
                        )
                        win_id = f"s3:{doc_id}:{cord}:{w_start}-{w_end}"
                        merged_anchors = list(dict.fromkeys([*direct, *win_anchors]))
                        score = (
                            (2.0 if direct else 1.1)
                            + 0.5 * len(merged_anchors)
                            + 0.25 * len(direct)
                            + 0.6 * grp_hits
                        )
                        v_map[(doc_id, meta.chunk_id, win_id)] = (cord, score, merged_anchors)
            elif window_unit == "DOC":
                for doc_id in eff_cands_iter:
                    doc = handle.docs.get(doc_id)
                    if doc is None or not doc.chunk_ords:
                        continue
                    if must_groups and (
                        doc.native_metadata.get("wiki_card_type")
                        or doc.native_metadata.get("doc_kind") == "wiki_card"
                    ):
                        continue
                    raw_txt = handle.read_bytes(doc.raw_bin_offset, doc.raw_byte_length).decode(
                        "utf-8", errors="replace"
                    )
                    doc_text = f"{doc.title}\n{raw_txt}"
                    win_res = _window_passes_logic_scored(
                        doc_text,
                        window_logic,
                        min_groups_override=min_groups_override,
                        extra_doc_context=wiki_aliases.get(doc_id, ""),
                        compiled_cache=compiled_cache,
                    )
                    if win_res is None:
                        continue
                    win_anchors, grp_hits = win_res
                    if pattern and not self._matches_pattern(
                        doc_text, pattern, compiled_re=compiled_re
                    ):
                        continue
                    passing.update(doc.chunk_ords)
                    emitted_any = False
                    for cord in doc.chunk_ords:
                        meta = handle.chunks[cord]
                        direct = _chunk_direct_anchors(
                            meta, doc, is_first=(cord == doc.chunk_ords[0])
                        )
                        if not direct and len(doc.chunk_ords) > 1:
                            continue
                        emitted_any = True
                        merged_anchors = list(dict.fromkeys([*direct, *win_anchors]))
                        win_id = f"doc:{doc_id}:{meta.start_byte}-{meta.end_byte}"
                        score = (
                            1.0 + 0.5 * len(merged_anchors) + 0.4 * len(direct) + 0.6 * grp_hits
                        )
                        v_map[(doc_id, meta.chunk_id, win_id)] = (cord, score, merged_anchors)
                    if not emitted_any:
                        cord = doc.chunk_ords[0]
                        meta = handle.chunks[cord]
                        merged_anchors = list(
                            dict.fromkeys([*([pattern] if pattern else []), *win_anchors])
                        )
                        v_map[(doc_id, meta.chunk_id, f"doc:{doc_id}:c0")] = (
                            cord,
                            1.0 + 0.5 * len(merged_anchors) + 0.6 * grp_hits,
                            merged_anchors,
                        )
            else:  # SECTION
                for doc_id in eff_cands_iter:
                    doc = handle.docs.get(doc_id)
                    if doc is None:
                        continue
                    if must_groups and (
                        doc.native_metadata.get("wiki_card_type")
                        or doc.native_metadata.get("doc_kind") == "wiki_card"
                    ):
                        continue
                    doc_extra = wiki_aliases.get(doc_id, "")
                    for sec_id, sec_ords in doc.section_chunk_ords.items():
                        if not sec_ords:
                            continue
                        first_meta = handle.chunks[sec_ords[0]]
                        last_meta = handle.chunks[sec_ords[-1]]
                        sec_text = handle.read_window_text(first_meta, "SECTION")
                        win_res = _window_passes_logic_scored(
                            sec_text,
                            window_logic,
                            min_groups_override=min_groups_override,
                            extra_doc_context=doc_extra,
                            compiled_cache=compiled_cache,
                        )
                        if win_res is None:
                            continue
                        win_anchors, grp_hits = win_res
                        if pattern and not self._matches_pattern(
                            sec_text, pattern, compiled_re=compiled_re
                        ):
                            continue
                        passing.update(sec_ords)
                        win_id = f"sec:{sec_id}:{first_meta.start_byte}-{last_meta.end_byte}"
                        emitted_sec = False
                        for cord in sec_ords:
                            meta = handle.chunks[cord]
                            direct = _chunk_direct_anchors(
                                meta, doc, is_first=(cord == doc.chunk_ords[0])
                            )
                            if not direct and len(sec_ords) > 1:
                                continue
                            emitted_sec = True
                            merged_anchors = list(dict.fromkeys([*direct, *win_anchors]))
                            score = (
                                1.1
                                + 0.5 * len(merged_anchors)
                                + 0.4 * len(direct)
                                + 0.6 * grp_hits
                            )
                            v_map[(doc_id, meta.chunk_id, win_id)] = (cord, score, merged_anchors)
                        if not emitted_sec:
                            merged_anchors = list(
                                dict.fromkeys([*([pattern] if pattern else []), *win_anchors])
                            )
                            v_map[(doc_id, first_meta.chunk_id, win_id)] = (
                                first_meta.chunk_ord,
                                1.1 + 0.5 * len(merged_anchors) + 0.6 * grp_hits,
                                merged_anchors,
                            )
            if is_broad_large:
                if window_unit == "DOC" and len(eff_cands) <= 10_000:
                    broad_passing: set[int] = set(passing)
                    for did in eff_cands:
                        dmeta = handle.docs.get(did)
                        if dmeta and not (
                            dmeta.native_metadata.get("wiki_card_type")
                            or dmeta.native_metadata.get("doc_kind") == "wiki_card"
                        ):
                            broad_passing.update(dmeta.chunk_ords)
                    return v_map, broad_passing
                if len(eff_cands) > 10_000:
                    return v_map, None
            return v_map, passing

        verified_by_key, passing_chunk_ords = _verify_windows(candidate_docs)

        # Graceful quorum fallback for LogicalRAG must_cooccur_groups when strict conjunction matches 0 windows
        if (
            not passing_chunk_ords
            and not verified_by_key
            and must_groups
            and explicit_min_groups is None
            and len(must_groups) >= 2
        ):
            if sqlite_ctx is not None:
                fb_conn, fb_base_docs, fb_sorted_groups, fb_df_map = sqlite_ctx
                for k_try in range(len(must_groups) - 1, 0, -1):
                    # Pigeonhole guarantee: any doc matching >= k_try of N groups must hit
                    # at least one of the (N - k_try + 1) smallest unrestricted groups.
                    needed = min(len(fb_sorted_groups), len(must_groups) - k_try + 1)
                    for pos in range(needed):
                        f_gi, f_is_idx, f_tups = fb_sorted_groups[pos]
                        if f_gi in unrestricted_group_sets or not f_is_idx:
                            continue
                        unrestricted_group_sets[f_gi] = self._query_group_docs_sqlite(
                            handle,
                            fb_conn,
                            f_tups,
                            fb_df_map,
                            restrict_doc_ids=fb_base_docs,
                            include_wiki_aliases=include_wiki_aliases,
                        )
                    cnt_map: dict[str, int] = {}
                    for gset in unrestricted_group_sets.values():
                        for d in gset:
                            cnt_map[d] = cnt_map.get(d, 0) + 1
                    if not cnt_map:
                        continue
                    quorum_pool = set(
                        sorted(cnt_map.keys(), key=lambda d: (-cnt_map[d], d))[:800]
                    )
                    q_map, q_passing = _verify_windows(quorum_pool, min_groups_override=k_try)
                    if q_passing:
                        verified_by_key = q_map
                        passing_chunk_ords = q_passing
                        fallback_note = f"quorum({k_try}/{len(must_groups)})"
                        break
            elif fallback_mem_pool:
                for k_try in range(len(must_groups) - 1, 0, -1):
                    q_map, q_passing = _verify_windows(
                        fallback_mem_pool, min_groups_override=k_try
                    )
                    if q_passing:
                        verified_by_key = q_map
                        passing_chunk_ords = q_passing
                        fallback_note = f"quorum({k_try}/{len(must_groups)})"
                        break

        passing_docs_count = (
            len({handle.chunks[c].doc_id for c in passing_chunk_ords})
            if passing_chunk_ords is not None
            else (broad_cap_info[1] if broad_cap_info else 0)
        )
        passing_chunk_count = len(passing_chunk_ords) if passing_chunk_ords is not None else len(verified_by_key)
        if explain_out is not None:
            lw_ms = (time.perf_counter() - lw_started) * 1000.0
            grp_desc = (
                " ∩ ".join(group_explain_parts)
                if group_explain_parts
                else (
                    f"all={len(must_all)} any={len(must_any)}"
                    if (must_all or must_any)
                    else f"pattern='{pattern}'"
                )
            )
            fb_suffix = f" | fallback={fallback_note}" if fallback_note != "none" else ""
            if must_groups and not verified_by_key and not passing_chunk_ords:
                fb_suffix = " | fallback=lexical_passthrough(0 window hits)"
            elif broad_cap_info is not None:
                fb_suffix += f" | broad_cap(verified={broad_cap_info[0]}/{broad_cap_info[1]} docs; tighten groups or use SECTION)"
            explain_out.append(
                f"unit={window_unit} | total={len(handle.docs)} | {grp_desc} -> "
                f"pass={passing_docs_count} docs ({passing_chunk_count} chunks, {lw_ms:.1f}ms){fb_suffix}"
            )

        ordered = sorted(
            verified_by_key.values(),
            key=lambda item: (-item[1], -len(item[2]), item[0]),
        )[:limit]
        return ordered, passing_chunk_ords

    def _run_layer2_ripgrep(
        self,
        handle: SnapshotHandle,
        pattern: str,
        *,
        strictness_tier: str,
        allowed_doc_ids: set[str] | None,
        window_logic: dict[str, Any] | None,
        limit: int = 120,
    ) -> list[tuple[int, float, list[str]]]:
        hits, _passing = self._run_layer2_local_window(
            handle,
            pattern,
            strictness_tier=strictness_tier,
            allowed_doc_ids=allowed_doc_ids,
            window_logic=window_logic,
            limit=limit,
        )
        return hits

    @staticmethod
    def _sql_phrase_body_candidates(
        conn: sqlite3.Connection,
        toks: Sequence[str],
        *,
        df_map: dict[str, int] | None = None,
    ) -> list[int]:
        """Exact body-cooccurrence candidate ordinals via DF-sorted SQLite EXISTS (releases GIL)."""
        uniq = list(dict.fromkeys(toks))
        if not uniq:
            return []
        local_df = df_map if df_map is not None else sidecar.df_body(conn, uniq)
        if any(local_df.get(t, 0) == 0 for t in uniq):
            return []
        ordered = sorted(uniq, key=lambda t: (local_df.get(t, 0), t))
        if len(ordered) == 1:
            return [
                int(r[0])
                for r in conn.execute(
                    "SELECT chunk_ord FROM tf WHERE term = ? AND tf_body > 0",
                    (ordered[0],),
                )
            ]
        exists_sql = " AND ".join(
            "EXISTS (SELECT 1 FROM tf b WHERE b.chunk_ord = a.chunk_ord AND b.term = ? AND b.tf_body > 0)"
            for _ in ordered[1:]
        )
        sql = f"SELECT a.chunk_ord FROM tf a WHERE a.term = ? AND a.tf_body > 0 AND {exists_sql}"
        return [int(r[0]) for r in conn.execute(sql, (ordered[0], *ordered[1:]))]

    @staticmethod
    def _sql_phrase_body_count_capped(
        conn: sqlite3.Connection,
        toks: Sequence[str],
        *,
        limit: int,
        df_map: dict[str, int],
    ) -> int:
        """Fast capped body-cooccurrence count via DF-sorted SQLite EXISTS + LIMIT."""
        uniq = list(dict.fromkeys(toks))
        if not uniq or any(df_map.get(t, 0) == 0 for t in uniq):
            return 0
        ordered = sorted(uniq, key=lambda t: (df_map.get(t, 0), t))
        if len(ordered) == 1:
            return min(int(df_map.get(ordered[0], 0)), limit + 1)
        exists_sql = " AND ".join(
            "EXISTS (SELECT 1 FROM tf b WHERE b.chunk_ord = a.chunk_ord AND b.term = ? AND b.tf_body > 0)"
            for _ in ordered[1:]
        )
        sql = (
            "SELECT COUNT(*) FROM ("
            f"SELECT 1 FROM tf a WHERE a.term = ? AND a.tf_body > 0 AND {exists_sql} LIMIT ?"
            ")"
        )
        row = conn.execute(sql, (ordered[0], *ordered[1:], limit + 1)).fetchone()
        return int(row[0]) if row else 0

    def _build_expand_deps(self, handle: SnapshotHandle) -> expand.ExpandDeps:
        """Build ``expand.ExpandDeps`` backed by ``term_stats.sqlite`` (with in-memory fallback)."""
        ts_conn = handle.open_term_stats()
        meta_doc_count = len(handle.docs)
        fallback_df: dict[str, int] | None = None
        fallback_len: dict[str, int] | None = None
        fallback_tf: dict[str, dict[str, int]] | None = None

        def _ensure_fallback() -> (
            tuple[dict[str, int], dict[str, int], dict[str, dict[str, int]], int]
        ):
            nonlocal fallback_df, fallback_len, fallback_tf
            if fallback_df is not None and fallback_len is not None and fallback_tf is not None:
                return fallback_df, fallback_len, fallback_tf, max(1, len(handle.chunks))
            df_counts: dict[str, int] = {}
            len_map: dict[str, int] = {}
            tf_map: dict[str, dict[str, int]] = {}
            total_len = 0
            for meta in handle.chunks:
                toks = sag2_v1.tokens(handle.read_chunk_text(meta))
                len_map[meta.chunk_id] = len(toks)
                total_len += len(toks)
                counts: dict[str, int] = {}
                for tok in toks:
                    counts[tok] = counts.get(tok, 0) + 1
                tf_map[meta.chunk_id] = counts
                for tok in counts:
                    df_counts[tok] = df_counts.get(tok, 0) + 1
            fallback_df = df_counts
            fallback_len = len_map
            fallback_tf = tf_map
            return fallback_df, fallback_len, fallback_tf, total_len

        def analyze_fn(analyzer_version: str, text: str) -> Envelope[list[str]]:
            analyzer = get_analyzer(analyzer_version)
            return Envelope.ok(list(analyzer.tokens(text)))

        def term_stats_fn(req: TermStatsRequest) -> Envelope[TermStats]:
            if ts_conn is not None:
                meta = sidecar.read_meta(ts_conn)
                n_chunks = int(meta.get("n_chunks", len(handle.chunks)))
                avg_len = float(meta.get("body_total_len", 0)) / max(1, n_chunks)
                df_map = sidecar.df_body(ts_conn, req.terms) if req.terms else {}
                tf_out: dict[str, dict[str, int]] = {}
                len_out: dict[str, int] = {}
                if req.chunk_ids:
                    ords_by_id, _missing = sidecar.chunk_ord(ts_conn, req.chunk_ids)
                    ords = list(ords_by_id.values())
                    id_by_ord = {ord_v: cid for cid, ord_v in ords_by_id.items()}
                    tf_by_ord = sidecar.tf_body(ts_conn, ords, req.terms)
                    len_by_ord = sidecar.chunk_body_len(ts_conn, ords)
                    tf_out = {id_by_ord[o]: v for o, v in tf_by_ord.items()}
                    len_out = {id_by_ord[o]: blk_len for o, blk_len in len_by_ord.items()}
                return Envelope.ok(
                    TermStats(
                        index_ref=handle.corpus_version,
                        analyzer_version=sag2_v1.ANALYZER_VERSION,
                        n_chunks=n_chunks,
                        avg_chunk_len=avg_len,
                        df=df_map,
                        tf=tf_out,
                        chunk_len=len_out,
                    )
                )
            df_counts, len_map, tf_map, total_len = _ensure_fallback()
            n_chunks = len(handle.chunks)
            avg_len = float(total_len) / max(1, n_chunks)
            df_map = {t: df_counts.get(t, 0) for t in req.terms}
            tf_out = {
                cid: {t: tf_map[cid].get(t, 0) for t in req.terms if tf_map[cid].get(t, 0) > 0}
                for cid in req.chunk_ids
                if cid in tf_map
            }
            len_out = {cid: len_map[cid] for cid in req.chunk_ids if cid in len_map}
            return Envelope.ok(
                TermStats(
                    index_ref=handle.corpus_version,
                    analyzer_version=sag2_v1.ANALYZER_VERSION,
                    n_chunks=n_chunks,
                    avg_chunk_len=avg_len,
                    df=df_map,
                    tf=tf_out,
                    chunk_len=len_out,
                )
            )

        def phrase_stats_fn(req: PhraseStatsRequest) -> Envelope[PhraseStats]:
            phrases = list(dict.fromkeys(tuple(ph) for ph in req.phrases))
            if ts_conn is not None:
                meta = sidecar.read_meta(ts_conn)
                n_chunks = int(meta.get("n_chunks", len(handle.chunks)))
                limit_cap = req.max_candidate_chunks
                if (
                    len(handle.chunks) > 20_000
                    and limit_cap is not None
                    and limit_cap >= jev.PHRASE_CANDIDATE_LIMIT
                ):
                    # Keep bounded per-phrase admission active on >20k chunks without dumping all
                    limit_cap = max(limit_cap, 4_000)
                elif len(handle.chunks) > 20_000 and limit_cap is None:
                    limit_cap = 4_000
                if len(handle.chunks) > 20_000:
                    all_ph_toks = list({t for ph in phrases for t in ph})
                    ph_df_map = sidecar.df_body(ts_conn, all_ph_toks) if all_ph_toks else {}
                    ph_cands_map = {
                        ph: self._sql_phrase_body_candidates(ts_conn, ph, df_map=ph_df_map)
                        for ph in phrases
                    }
                    if limit_cap is not None:
                        cand_union = {ord_v for ords in ph_cands_map.values() for ord_v in ords}
                        cand_count = len(cand_union)
                        if cand_count > limit_cap:
                            return Envelope.fail(
                                ErrorCode.budget_exhausted,
                                f"phrase candidate count {cand_count} exceeds {limit_cap}",
                                "storage.phrase_stats",
                                details={
                                    "kind": "phrase_candidate_limit",
                                    "candidate_chunks": cand_count,
                                    "phrase_count": len(req.phrases),
                                    "max_candidate_chunks": limit_cap,
                                },
                            )
                    candidates: dict[int, list[tuple[str, ...]]] = {}
                    for ph, ords in ph_cands_map.items():
                        for ordinal in ords:
                            candidates.setdefault(ordinal, []).append(ph)
                else:
                    if limit_cap is not None:
                        cand_count = phrase_storage._candidate_chunk_count(ts_conn, phrases)
                        if cand_count > limit_cap:
                            return Envelope.fail(
                                ErrorCode.budget_exhausted,
                                f"phrase candidate count {cand_count} exceeds {limit_cap}",
                                "storage.phrase_stats",
                                details={
                                    "kind": "phrase_candidate_limit",
                                    "candidate_chunks": cand_count,
                                    "phrase_count": len(req.phrases),
                                    "max_candidate_chunks": limit_cap,
                                },
                            )
                    candidates = phrase_storage._phrase_candidates(ts_conn, phrases)
                counts = dict.fromkeys(phrases, 0)
                for cand_ord, cand_phrases in candidates.items():
                    if 0 <= cand_ord < len(handle.chunks):
                        stream = handle.get_chunk_tokens(cand_ord)
                        for ph in cand_phrases:
                            if phrase_storage.contains_phrase(stream, ph):
                                counts[ph] += 1
                return Envelope.ok(
                    PhraseStats(
                        index_ref=handle.corpus_version,
                        analyzer_version=sag2_v1.ANALYZER_VERSION,
                        n_chunks=n_chunks,
                        df=[counts[tuple(ph)] for ph in req.phrases],
                    )
                )

            counts = dict.fromkeys(phrases, 0)
            for cand_ord in range(len(handle.chunks)):
                stream = handle.get_chunk_tokens(cand_ord)
                for ph in phrases:
                    if phrase_storage.contains_phrase(stream, ph):
                        counts[ph] += 1
            return Envelope.ok(
                PhraseStats(
                    index_ref=handle.corpus_version,
                    analyzer_version=sag2_v1.ANALYZER_VERSION,
                    n_chunks=len(handle.chunks),
                    df=[counts[tuple(ph)] for ph in req.phrases],
                )
            )

        per_phrase_limit = 250 if len(handle.chunks) > 20_000 else jev.PER_PHRASE_CANDIDATE_LIMIT

        def phrase_candidate_counts_fn(
            _meta: RequestMeta, phrase_strs: set[str]
        ) -> Envelope[dict[str, int]]:
            if ts_conn is None:
                return Envelope.ok({p: 1 for p in phrase_strs})
            counts: dict[str, int] = {}
            if len(handle.chunks) > 20_000:
                tok_map = {p_str: sag2_v1.tokens(p_str) for p_str in phrase_strs}
                all_toks = list({t for toks in tok_map.values() if len(toks) >= 2 for t in toks})
                df_map = sidecar.df_body(ts_conn, all_toks) if all_toks else {}
                for p_str, toks in tok_map.items():
                    if len(toks) < 2:
                        counts[p_str] = 0
                    else:
                        counts[p_str] = self._sql_phrase_body_count_capped(
                            ts_conn,
                            toks,
                            limit=per_phrase_limit,
                            df_map=df_map,
                        )
            else:
                for p_str in phrase_strs:
                    toks = sag2_v1.tokens(p_str)
                    if len(toks) < 2:
                        counts[p_str] = 0
                    else:
                        counts[p_str] = len(phrase_storage._body_candidates(ts_conn, toks))
            return Envelope.ok(counts)

        _ = meta_doc_count
        return expand.ExpandDeps(
            analyze=analyze_fn,
            term_stats=term_stats_fn,
            phrase_stats=phrase_stats_fn,
            max_candidates_per_phrase=per_phrase_limit,
            phrase_candidate_counts=phrase_candidate_counts_fn,
        )

    def _query_zvec_channel(
        self,
        handle: SnapshotHandle,
        *,
        profile: str,
        query_text: str,
        strictness_tier: str,
        allowed_chunk_ords: set[int] | None,
        allowed_zvec_filter: str | None,
        topk: int,
    ) -> list[zvec_index.ZvecHit]:
        if allowed_chunk_ords is not None and len(allowed_chunk_ords) == 0:
            return []
        use_exact = allowed_chunk_ords is None or allowed_zvec_filter is not None
        overfetch = topk if use_exact else min(zvec_index.MAX_TOPK, max(topk * 25, 2000))

        if profile == "neural_sparse_opensearch_v1":
            with self._snapshot_lock:
                inv_path = handle.snapshot_dir / "neural_sparse.inv"
                if handle.sparse_inv is None and inv_path.is_file():
                    handle.sparse_inv = sparse_inverted_index.SparseInvertedIndex.open_read_only(
                        inv_path
                    )
                if handle.sparse_inv is None and handle.sparse_col is None:
                    sparse_dir = handle.snapshot_dir / "neural_sparse.zvec"
                    if not sparse_dir.exists():
                        raise ValueError(
                            f"neural_sparse index not built for {handle.corpus_version}; "
                            "run snapshot_indexer --build-sparse"
                        )
                    with self._maybe_redirect_stdout():
                        handle.sparse_col = zvec_index.open_read_only(sparse_dir)
                sparse_inv = handle.sparse_inv
                sparse_col = handle.sparse_col
            clean_query = sanitize_neural_sparse_query(query_text)
            if not clean_query:
                return []
            encoder = self._get_sparse_encoder()
            with self._sparse_lock:
                q_vec = self._sparse_query_cache.get(clean_query)
                if q_vec is not None:
                    self._sparse_query_cache.move_to_end(clean_query)
                else:
                    q_vec = encoder.encode_query_dict(clean_query)
                    self._sparse_query_cache[clean_query] = q_vec
                    if len(self._sparse_query_cache) > _SPARSE_QUERY_CACHE_MAX:
                        self._sparse_query_cache.popitem(last=False)
            if not q_vec:
                return []
            if sparse_inv is not None:
                return sparse_inv.query(
                    q_vec,
                    topk=topk,
                    allowed_chunk_ords=allowed_chunk_ords,
                )
            hits = zvec_index.query_sparse(
                sparse_col,
                q_vec,
                topk=overfetch,
                filter=allowed_zvec_filter,
            )
        else:
            with self._snapshot_lock:
                if handle.bm25_col is None:
                    bm25_dir = handle.snapshot_dir / "bm25.zvec"
                    if not bm25_dir.exists():
                        raise ValueError(
                            f"bm25.zvec not built for {handle.corpus_version}; "
                            "run snapshot_indexer --build-bm25"
                        )
                    with self._maybe_redirect_stdout():
                        handle.bm25_col = zvec_index.open_read_only(bm25_dir)
                bm25_col = handle.bm25_col
            terms = list(dict.fromkeys(sag2_v1.tokens(query_text)))
            if not terms:
                return []
            op = "AND" if strictness_tier == "STRICT" and 1 <= len(terms) <= 4 else "OR"
            hits = zvec_index.query(
                bm25_col,
                terms,
                operator=op,
                topk=overfetch,
                filter=allowed_zvec_filter,
            )
            if op == "AND" and len(hits) < min(3, topk):
                hits = zvec_index.query(
                    bm25_col,
                    terms,
                    operator="OR",
                    topk=overfetch,
                    filter=allowed_zvec_filter,
                )

        if allowed_chunk_ords is not None and allowed_zvec_filter is None:
            hits = [h for h in hits if h.pk in allowed_chunk_ords]
        return hits[:topk]

    @staticmethod
    def _build_zvec_ord_filter(chunk_ords: set[int] | None) -> str | None:
        if chunk_ords is None or not (0 < len(chunk_ords) <= 2048):
            return None
        ord_list = ", ".join(str(x) for x in sorted(chunk_ords))
        return f"{zvec_index.ORD_FIELD} in ({ord_list})"

    def _expand_and_retrieve_hop(
        self,
        handle: SnapshotHandle,
        *,
        orig_query: str,
        seed_ords: list[int],
        seed_scores: dict[int, float],
        seen_ords: set[int],
        use_sparse: bool,
        allowed_chunk_ords: set[int] | None,
        allowed_zvec_filter: str | None,
        agg_by_ord: dict[int, Any],
        cand_agg_cls: type[Any],
        r1_depth: int,
    ) -> tuple[list[str], list[int], dict[int, float]]:
        """Run SAG2 expansion on ``seed_ords`` + fast inverted-index/BM25 retrieval."""
        if not seed_ords or not orig_query:
            return [], [], {}

        seeds: list[ExpansionSeed] = []
        for cord in seed_ords:
            meta = handle.chunks[cord]
            agg = agg_by_ord[cord]
            sc = seed_scores.get(cord, max(float(agg.rrf_score), float(agg.best_score), 1e-6))
            seeds.append(
                ExpansionSeed(
                    chunk_id=meta.chunk_id,
                    body=handle.read_chunk_text(meta),
                    score=sc,
                )
            )

        deps = self._build_expand_deps(handle)
        req_meta = RequestMeta(request_id="sag2_expand", corpus_id=handle.corpus_version)
        expand_env = expand.run_expand_terms(
            ExpandTermsRequest(
                meta=req_meta,
                question=orig_query,
                seeds=seeds,
                limit=jev.TERM_LIMIT,
                max_candidate_chunks=jev.PHRASE_CANDIDATE_LIMIT,
            ),
            deps,
        )
        if (
            expand_env.data is None
            and expand_env.error is not None
            and expand_env.error.code == ErrorCode.budget_exhausted
        ):
            def _empty_phrase_stats_fn(req: PhraseStatsRequest) -> Envelope[PhraseStats]:
                return Envelope.ok(
                    PhraseStats(
                        index_ref=handle.corpus_version,
                        analyzer_version=sag2_v1.ANALYZER_VERSION,
                        n_chunks=len(handle.chunks),
                        df=[0 for _ in req.phrases],
                    )
                )

            word_only_deps = expand.ExpandDeps(
                analyze=deps.analyze,
                term_stats=deps.term_stats,
                phrase_stats=_empty_phrase_stats_fn,
                max_candidates_per_phrase=0,
                phrase_candidate_counts=lambda _meta, phrase_strs: Envelope.ok(
                    {p: 0 for p in phrase_strs}
                ),
            )
            expand_env = expand.run_expand_terms(
                ExpandTermsRequest(
                    meta=req_meta,
                    question=orig_query,
                    seeds=seeds,
                    limit=jev.TERM_LIMIT,
                    max_candidate_chunks=None,
                ),
                word_only_deps,
            )

        expanded_objs = [
            t
            for t in (list(expand_env.data.terms) if expand_env.data is not None else [])
            if not _HEX_ID_RE.search(t.term)
            and not _RM3_OPAQUE_ID_RE.search(t.term)
            and t.term.lower() not in {"wiki", "msgs", "refs"}
        ]
        expanded_terms = [t.term for t in expanded_objs]
        if not expanded_objs:
            return [], [], {}
        if allowed_chunk_ords is not None and len(allowed_chunk_ords) == 0:
            return expanded_terms, [], {}

        cleaned_orig_for_rank = _HEX_ID_RE.sub(" ", orig_query).strip()
        ranking_tokens = list(
            dict.fromkeys(
                [
                    *sag2_v1.tokens(cleaned_orig_for_rank),
                    *(
                        tok
                        for t in expanded_objs
                        for tok in t.tokens
                        if not _HEX_ID_RE.fullmatch(tok) and not _RM3_OPAQUE_ID_RE.fullmatch(tok)
                    ),
                ]
            )
        )[: jev.RANKING_TERM_LIMIT]
        ranking_text = " ".join(ranking_tokens) if ranking_tokens else cleaned_orig_for_rank
        combined_sparse_query = f"{cleaned_orig_for_rank} {' '.join(expanded_terms[:10])}".strip()

        small_scope_ords = (
            sorted(allowed_chunk_ords)
            if allowed_chunk_ords is not None and len(allowed_chunk_ords) <= 512
            else None
        )
        scoped_docs_for_r1 = (
            [
                handle.docs[d]
                for d in {
                    handle.chunks[c].doc_id
                    for c in allowed_chunk_ords
                    if 0 <= c < len(handle.chunks)
                }
                if d in handle.docs
            ]
            if allowed_chunk_ords is not None and len(allowed_chunk_ords) <= 1024
            else list(handle.docs.values())
        )
        allowed_doc_ids_for_title = (
            {d.doc_id for d in scoped_docs_for_r1}
            if allowed_chunk_ords is not None and len(allowed_chunk_ords) <= 1024
            else None
        )
        small_scope_ph_q = ",".join("?" for _ in small_scope_ords) if small_scope_ords is not None else ""
        has_term_stats_db = handle.open_term_stats() is not None

        shared_overfetch = min(zvec_index.MAX_TOPK, max(max(r1_depth * 4, 400) * 25, 2000))
        ext_bm25_topk = min(zvec_index.MAX_TOPK, r1_depth + len(seen_ords))
        shared_bm25_topk = max(shared_overfetch, ext_bm25_topk)

        # Pre-fetch df_body once so unfiltered high-DF word terms (> 2048 + len(seen_ords))
        # avoid full SQLite term scans and reuse the single shared ranking_text Zvec query.
        df_by_tok: dict[str, int] = {}
        if has_term_stats_db and allowed_chunk_ords is None:
            word_toks = list(
                dict.fromkeys(
                    et.tokens[0]
                    for et in expanded_objs
                    if et.kind == "word" and et.tokens
                )
            )
            ts_conn = handle.open_term_stats()
            if word_toks and ts_conn is not None:
                df_ph = ",".join("?" for _ in word_toks)
                with contextlib.suppress(sqlite3.OperationalError):
                    for term_val, df_val in ts_conn.execute(
                        f"SELECT term, df_body FROM term WHERE term IN ({df_ph})",
                        tuple(word_toks),
                    ).fetchall():
                        df_by_tok[str(term_val)] = int(df_val)

        fast_high_df_indices: list[tuple[int, str]] = []
        other_expanded_indices: list[tuple[int, Any]] = []
        high_df_cutoff = 2048 + len(seen_ords)
        for idx, et in enumerate(expanded_objs):
            if (
                has_term_stats_db
                and allowed_chunk_ords is None
                and et.kind == "word"
                and et.tokens
                and df_by_tok.get(et.tokens[0], 0) > high_df_cutoff
            ):
                fast_high_df_indices.append((idx, et.tokens[0]))
            else:
                other_expanded_indices.append((idx, et))

        needs_shared_ranking = has_term_stats_db and (
            allowed_chunk_ords is None or bool(other_expanded_indices)
        )
        shared_ranking_fut = (
            self._query_pool.submit(
                self._query_zvec_channel,
                handle,
                profile="statistical_bm25_v1",
                query_text=ranking_text,
                strictness_tier="MODERATE",
                allowed_chunk_ords=None,
                allowed_zvec_filter=None,
                topk=shared_bm25_topk,
            )
            if needs_shared_ranking
            else None
        )

        def _discover_for_expanded_obj(et: Any) -> list[zvec_index.ZvecHit]:
            worker_conn = handle.open_term_stats() if has_term_stats_db else None
            if worker_conn is not None:
                if et.kind == "word" and et.tokens:
                    tok = et.tokens[0]
                    if small_scope_ords is not None:
                        cand_rows = worker_conn.execute(
                            "SELECT DISTINCT chunk_ord FROM tf "
                            "WHERE term = ? AND (tf_title > 0 OR tf_body > 0) "
                            f"AND chunk_ord IN ({small_scope_ph_q})",
                            (tok, *small_scope_ords),
                        ).fetchall()
                    else:
                        cand_rows = worker_conn.execute(
                            "SELECT DISTINCT chunk_ord FROM tf "
                            "WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
                            (tok,),
                        ).fetchall()
                    term_cands = {int(r[0]) for r in cand_rows}
                else:
                    tok_tuple = tuple(et.tokens)
                    term_cands = set(
                        self._sql_phrase_body_candidates(worker_conn, tok_tuple)
                        if len(handle.chunks) > 20_000
                        else phrase_storage._body_candidates(worker_conn, tok_tuple)
                    )
                    if allowed_chunk_ords is not None:
                        term_cands &= allowed_chunk_ords
                    verified_phrase_cands: set[int] = set()
                    for cand_ord in term_cands:
                        if 0 <= cand_ord < len(handle.chunks):
                            stream = sag2_v1.tokens(handle.read_chunk_text(handle.chunks[cand_ord]))
                            if phrase_storage.contains_phrase(stream, tok_tuple):
                                verified_phrase_cands.add(cand_ord)
                    et_lower = et.term.lower()
                    title_cands = self._title_candidate_doc_ids(
                        handle,
                        tok_tuple,
                        is_regex=False,
                        allowed_doc_ids=allowed_doc_ids_for_title,
                    )
                    title_docs_iter = (
                        [handle.docs[d] for d in title_cands if d in handle.docs]
                        if title_cands is not None
                        else scoped_docs_for_r1
                    )
                    for doc in title_docs_iter:
                        if et_lower in doc.title.lower():
                            verified_phrase_cands.update(doc.chunk_ords)
                    term_cands = verified_phrase_cands

                if allowed_chunk_ords is not None:
                    term_cands &= allowed_chunk_ords
                term_cands -= seen_ords
                if term_cands:
                    if len(term_cands) <= 2048:
                        zh = self._query_zvec_channel(
                            handle,
                            profile="statistical_bm25_v1",
                            query_text=ranking_text,
                            strictness_tier="MODERATE",
                            allowed_chunk_ords=term_cands,
                            allowed_zvec_filter=self._build_zvec_ord_filter(term_cands),
                            topk=r1_depth,
                        )
                    elif shared_ranking_fut is not None:
                        zh = shared_ranking_fut.result()[:shared_overfetch]
                    else:
                        zh = self._query_zvec_channel(
                            handle,
                            profile="statistical_bm25_v1",
                            query_text=ranking_text,
                            strictness_tier="MODERATE",
                            allowed_chunk_ords=term_cands,
                            allowed_zvec_filter=None,
                            topk=min(zvec_index.MAX_TOPK, max(r1_depth * 4, 400)),
                        )
                    return [h for h in zh if h.pk in term_cands][:r1_depth]
                return []

            zh = self._query_zvec_channel(
                handle,
                profile="statistical_bm25_v1",
                query_text=" ".join(et.tokens) or et.term,
                strictness_tier="MODERATE",
                allowed_chunk_ords=allowed_chunk_ords,
                allowed_zvec_filter=allowed_zvec_filter,
                topk=min(zvec_index.MAX_TOPK, r1_depth + len(seen_ords)),
            )
            return [h for h in zh if h.pk not in seen_ords][:r1_depth]

        sparse_exists_for_hop = use_sparse and self._has_sparse_index(handle.snapshot_dir)
        reuse_shared_for_ext_bm25 = (
            shared_ranking_fut is not None
            and allowed_chunk_ords is None
            and ext_bm25_topk >= 3
        )
        ext_bm25_fut = (
            None
            if reuse_shared_for_ext_bm25
            else self._query_pool.submit(
                self._query_zvec_channel,
                handle,
                profile="statistical_bm25_v1",
                query_text=ranking_text,
                strictness_tier="MODERATE",
                allowed_chunk_ords=allowed_chunk_ords,
                allowed_zvec_filter=allowed_zvec_filter,
                topk=ext_bm25_topk,
            )
        )
        ext_sparse_fut = (
            self._query_pool.submit(
                self._query_zvec_channel,
                handle,
                profile="neural_sparse_opensearch_v1",
                query_text=combined_sparse_query,
                strictness_tier="MODERATE",
                allowed_chunk_ords=allowed_chunk_ords,
                allowed_zvec_filter=allowed_zvec_filter,
                topk=ext_bm25_topk,
            )
            if sparse_exists_for_hop
            else None
        )

        # Launch rare-word / phrase / scoped discovery concurrently with shared_ranking_fut.
        other_futs = [
            (idx, self._query_pool.submit(_discover_for_expanded_obj, et))
            for idx, et in other_expanded_indices
        ]

        results_by_idx: list[list[zvec_index.ZvecHit]] = [[] for _ in expanded_objs]

        if fast_high_df_indices and shared_ranking_fut is not None:
            shared_hits = shared_ranking_fut.result()[:shared_overfetch]
            cand_hits = [h for h in shared_hits if h.pk not in seen_ords]
            unique_fast_toks = list(dict.fromkeys(tok for _, tok in fast_high_df_indices))
            hits_by_tok: dict[str, list[zvec_index.ZvecHit]] = {tok: [] for tok in unique_fast_toks}
            ts_conn = handle.open_term_stats()
            if ts_conn is not None and cand_hits:
                offset = 0
                batch_sizes = (128, 256, 512)
                b_idx = 0
                total_cand = len(cand_hits)
                while offset < total_cand:
                    rem_toks = [t for t in unique_fast_toks if len(hits_by_tok[t]) < r1_depth]
                    if not rem_toks:
                        break
                    step = batch_sizes[b_idx] if b_idx < len(batch_sizes) else 512
                    b_idx += 1
                    batch = cand_hits[offset : offset + step]
                    offset += step
                    ph_o = ",".join("?" for _ in batch)
                    ph_t = ",".join("?" for _ in rem_toks)
                    matched_by_ord: dict[int, set[str]] = {}
                    for cord_val, term_val in ts_conn.execute(
                        f"SELECT chunk_ord, term FROM tf "
                        f"WHERE chunk_ord IN ({ph_o}) AND term IN ({ph_t}) "
                        "AND (tf_title > 0 OR tf_body > 0)",
                        (*[h.pk for h in batch], *rem_toks),
                    ).fetchall():
                        matched_by_ord.setdefault(int(cord_val), set()).add(str(term_val))
                    for h in batch:
                        matched_terms = matched_by_ord.get(h.pk)
                        if not matched_terms:
                            continue
                        for tok in rem_toks:
                            if tok in matched_terms and len(hits_by_tok[tok]) < r1_depth:
                                hits_by_tok[tok].append(h)
            for idx, tok in fast_high_df_indices:
                results_by_idx[idx] = list(hits_by_tok[tok])

        for idx, fut in other_futs:
            results_by_idx[idx] = fut.result()

        per_term_lists: list[list[zvec_index.ZvecHit]] = results_by_idx

        ext_bm25 = (
            shared_ranking_fut.result()[:ext_bm25_topk]
            if reuse_shared_for_ext_bm25 and shared_ranking_fut is not None
            else ext_bm25_fut.result()  # type: ignore[union-attr]
        )
        per_term_lists.append([h for h in ext_bm25 if h.pk not in seen_ords][:r1_depth])

        if ext_sparse_fut is not None:
            ext_sparse = ext_sparse_fut.result()
            per_term_lists.append([h for h in ext_sparse if h.pk not in seen_ords][:r1_depth])

        taken_hop: set[int] = set(seen_ords)
        hop_interleaved: list[zvec_index.ZvecHit] = []
        for rank_idx in range(r1_depth):
            for rows in per_term_lists:
                if rank_idx >= len(rows):
                    continue
                zh = rows[rank_idx]
                if zh.pk in taken_hop or zh.pk < 0 or zh.pk >= len(handle.chunks):
                    continue
                if self._is_wiki_card_ord(handle, zh.pk):
                    continue
                taken_hop.add(zh.pk)
                hop_interleaved.append(zh)
                if len(hop_interleaved) >= r1_depth:
                    break
            if len(hop_interleaved) >= r1_depth:
                break

        hop_scores: dict[int, float] = {}
        hop_best_hits: dict[int, float] = {}
        for hop_rank, zh in enumerate(hop_interleaved, start=1):
            cord = zh.pk
            hop_scores[cord] = hop_scores.get(cord, 0.0) + 1.0 / (jev.FUSION_OFFSET + hop_rank)
            hop_best_hits[cord] = max(hop_best_hits.get(cord, 0.0), float(zh.score))

        hop_sorted_ords = [
            cord
            for cord, _sc in sorted(
                hop_scores.items(),
                key=lambda kv: (-kv[1], -hop_best_hits.get(kv[0], 0.0), kv[0]),
            )
        ]

        for cord in hop_sorted_ords:
            agg = agg_by_ord.setdefault(cord, cand_agg_cls(chunk_ord=cord))
            agg.record_score(hop_best_hits.get(cord, 0.0), "sag2_r1")
            if "sag2_r1" not in agg.qi_ids:
                agg.qi_ids.append("sag2_r1")
            for t in expanded_terms[:3]:
                if t not in agg.anchors:
                    agg.anchors.append(t)

        return expanded_terms, hop_sorted_ords, hop_best_hits

    @staticmethod
    def _build_chunk_token_set(handle: SnapshotHandle, cord: int) -> set[str]:
        meta = handle.chunks[cord]
        txt = f"{meta.title} {handle.read_chunk_text(meta)[:800]}"
        return set(sag2_v1.tokens(txt))

    @staticmethod
    def _select_doc_diverse_ords(
        handle: SnapshotHandle, pool_ords: list[int], limit: int
    ) -> list[int]:
        """Select unique-document leading chunks first, then backfill in pool order."""
        if limit <= 0 or not pool_ords:
            return []
        chosen: list[int] = []
        chosen_set: set[int] = set()
        seen_docs: set[str] = set()
        for cord in pool_ords:
            if len(chosen) >= limit:
                break
            did = handle.chunks[cord].doc_id
            if did not in seen_docs:
                seen_docs.add(did)
                chosen.append(cord)
                chosen_set.add(cord)
        if len(chosen) < limit:
            for cord in pool_ords:
                if len(chosen) >= limit:
                    break
                if cord not in chosen_set:
                    chosen.append(cord)
                    chosen_set.add(cord)
        return chosen

    def _rank_dpp(
        self,
        handle: SnapshotHandle,
        pool_ords: list[int],
        *,
        protected_head: list[int],
        rel_scores: dict[int, float],
        agg_by_ord: dict[int, Any],
        top_k: int,
    ) -> list[int]:
        """Greedy DPP / document-diverse selection preserving doc-diverse head (incremental Jaccard)."""
        eff_head = (
            self._select_doc_diverse_ords(
                handle, protected_head, min(top_k, len(protected_head))
            )
            if protected_head
            else []
        )
        protected_set = set(eff_head)
        rem_k = max(0, top_k - len(eff_head))
        doc_counts: dict[str, int] = {}
        selected_tokens: list[set[str]] = []
        for cord in eff_head:
            did = handle.chunks[cord].doc_id
            doc_counts[did] = doc_counts.get(did, 0) + 1
            selected_tokens.append(self._build_chunk_token_set(handle, cord))

        candidates = sorted(
            [c for c in pool_ords if c not in protected_set],
            key=lambda c: (-rel_scores.get(c, 0.0), -agg_by_ord[c].rrf_score, c),
        )[: max(60, top_k * 5)]

        # Run sag2_v1.tokens sequentially (GIL + jieba makes multi-threading 13x slower here).
        tok_cache = {c: self._build_chunk_token_set(handle, c) for c in candidates}
        tok_len = {c: len(t) for c, t in tok_cache.items()}

        head_diverse_slots = (
            min(
                4,
                top_k,
                len(
                    {
                        handle.chunks[c].doc_id
                        for c in candidates
                        if rel_scores.get(c, 0.0) >= 0.25
                    }
                ),
            )
            if not protected_head
            else 0
        )

        # Maintain max Jaccard against all selected chunks incrementally per candidate
        max_jacc_by_cord: dict[int, float] = {}
        for cord in candidates:
            c_toks = tok_cache[cord]
            c_len = tok_len[cord]
            max_jacc = 0.0
            if c_toks:
                for s_toks in selected_tokens:
                    if not s_toks:
                        continue
                    inter = len(c_toks & s_toks)
                    if inter > 0:
                        jacc = inter / float(c_len + len(s_toks) - inter)
                        if jacc > max_jacc:
                            max_jacc = jacc
            max_jacc_by_cord[cord] = max_jacc

        chosen: list[int] = []
        remaining = list(candidates)
        for _ in range(rem_k):
            if not remaining:
                break
            best_c: int | None = None
            best_key: tuple[float, float, int] | None = None
            for cord in remaining:
                did = handle.chunks[cord].doc_id
                cnt = doc_counts.get(did, 0)
                if cnt == 0:
                    doc_penalty = 1.0
                elif not protected_head and len(chosen) < head_diverse_slots:
                    doc_penalty = 0.42**cnt
                elif not protected_head and cnt == 1:
                    doc_penalty = 0.75
                else:
                    doc_penalty = 0.20**cnt
                max_jacc = max_jacc_by_cord[cord]
                util = rel_scores.get(cord, 0.0) * doc_penalty * (1.0 - 0.15 * max_jacc)
                key = (util, float(agg_by_ord[cord].rrf_score), -cord)
                if best_key is None or key > best_key:
                    best_key = key
                    best_c = cord
            if best_c is None:
                break
            chosen.append(best_c)
            remaining.remove(best_c)
            best_did = handle.chunks[best_c].doc_id
            doc_counts[best_did] = doc_counts.get(best_did, 0) + 1
            best_toks = tok_cache[best_c]
            if best_toks:
                best_len = tok_len[best_c]
                for cord in remaining:
                    c_toks = tok_cache[cord]
                    if not c_toks:
                        continue
                    inter = len(c_toks & best_toks)
                    if inter > 0:
                        jacc = inter / float(tok_len[cord] + best_len - inter)
                        if jacc > max_jacc_by_cord[cord]:
                            max_jacc_by_cord[cord] = jacc

        return [*eff_head, *chosen][:top_k]

    @staticmethod
    def _parse_linked_doc_ids(meta: dict[str, Any]) -> list[str]:
        raw = meta.get("linked_doc_ids")
        if isinstance(raw, list):
            vals = [str(x).strip() for x in raw if str(x).strip()]
            if vals:
                return vals
        raw_json = meta.get("linked_doc_ids_json")
        if isinstance(raw_json, str) and raw_json.strip():
            with contextlib.suppress(Exception):
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    vals = [str(x).strip() for x in parsed if str(x).strip()]
                    if vals:
                        return vals
        raw_out = meta.get("out_links_json")
        if isinstance(raw_out, str) and raw_out.strip():
            with contextlib.suppress(Exception):
                parsed_out = json.loads(raw_out)
                if isinstance(parsed_out, list):
                    return [
                        str(x.get("target_doc_id") or "").strip()
                        for x in parsed_out
                        if isinstance(x, dict) and str(x.get("target_doc_id") or "").strip()
                    ]
        return []

    @staticmethod
    def _is_wiki_card_ord(handle: SnapshotHandle, cord: int) -> bool:
        if cord < 0 or cord >= len(handle.chunks):
            return False
        dmeta = handle.docs.get(handle.chunks[cord].doc_id)
        return bool(dmeta and dmeta.native_metadata.get("wiki_card_type"))

    @staticmethod
    def _is_hub_or_wiki_ord(handle: SnapshotHandle, cord: int) -> bool:
        if cord < 0 or cord >= len(handle.chunks):
            return False
        dmeta = handle.docs.get(handle.chunks[cord].doc_id)
        if not dmeta:
            return False
        nm = dmeta.native_metadata
        return bool(nm.get("wiki_card_type") or nm.get("source_type") == "corpusmap_hub")

    @staticmethod
    def _resolve_chunk_jev_context(handle: SnapshotHandle, meta: ChunkMeta) -> str:
        """Resolve chunk-specific section context line (even on multi-chunk documents)."""
        doc_meta = handle.docs.get(meta.doc_id)
        if doc_meta is None:
            return ""
        spans = handle._doc_spans_cache.get(meta.doc_id)
        if spans is None:
            parsed_spans: list[tuple[int, int, str]] = []
            raw_spans = doc_meta.native_metadata.get("stage1_section_spans_json")
            span_objs: Any = None
            if isinstance(raw_spans, str) and raw_spans.strip():
                with contextlib.suppress(Exception):
                    span_objs = json.loads(raw_spans)
            elif isinstance(raw_spans, list):
                span_objs = raw_spans
            if isinstance(span_objs, list):
                for item in span_objs:
                    if not isinstance(item, dict):
                        continue
                    with contextlib.suppress(TypeError, ValueError):
                        sb = int(item.get("start_byte", 0))
                        eb = int(item.get("end_byte", 0))
                        ctx = str(item.get("context_line") or "").strip()
                        if eb >= sb and ctx:
                            parsed_spans.append((sb, eb, ctx))
            spans = parsed_spans
            handle._doc_spans_cache[meta.doc_id] = spans
        if spans:
            best_ctx = ""
            best_overlap = 0
            for sb, eb, ctx in spans:
                overlap = min(meta.end_byte, eb) - max(meta.start_byte, sb)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_ctx = ctx
            if best_overlap > 0 and best_ctx:
                return best_ctx
            mid = meta.start_byte + max(0, (meta.end_byte - meta.start_byte) // 2)
            for sb, eb, ctx in spans:
                if sb <= mid < eb:
                    return ctx
        source_type = str(doc_meta.native_metadata.get("source_type") or "")
        if len(doc_meta.chunk_ords) > 1 and source_type != "slack":
            return ""
        return str(doc_meta.native_metadata.get("stage1_context_line") or "").strip()

    def _pool_primary_ords_from_wiki_cands(
        self,
        handle: SnapshotHandle,
        *,
        wiki_cands: list[int],
        existing_ords: list[int],
        agg_by_ord: dict[int, Any],
        cand_agg_cls: type[Any],
        max_lex_for_wiki: float,
        orig_query: str,
        qi_joined: str,
        allowed_chunk_ords: set[int] | None,
        max_pooled: int = 12,
    ) -> list[int]:
        """Pool primary chunks linked or cited by top wiki cards BEFORE JEV."""
        if not wiki_cands or max_lex_for_wiki <= 0.0:
            return []
        q_full = f"{orig_query} {qi_joined}".strip()
        q_low = q_full.lower()
        q_toks = set(sag2_v1.tokens(q_full))
        mentioned_herb_prods = {
            did.split("/", 1)[1]
            for did in handle.docs
            if did.startswith("herb_map/") and did.split("/", 1)[1].lower() in q_low
        }
        prod_lows = {p.lower() for p in mentioned_herb_prods}
        q_info_toks = {
            t for t in q_toks if len(t) >= 3 and t not in _KWIC_STOPWORDS and t not in prod_lows
        }
        existing_head = set(existing_ords[:10])
        pooled_ords: list[int] = []
        seen_pooled: set[int] = set()

        def _doc_query_relevance_key(did: str) -> tuple[int, int, float] | None:
            dmeta = handle.docs.get(did)
            if dmeta is None or not dmeta.chunk_ords:
                return None
            doc_toks = set(sag2_v1.tokens(dmeta.title))
            for c in dmeta.chunk_ords[:3]:
                doc_toks.update(handle.get_chunk_tokens(c))
            ov = len(q_info_toks & doc_toks)
            in_r0 = max(
                (agg_by_ord[c].rrf_score for c in dmeta.chunk_ords if c in agg_by_ord),
                default=0.0,
            )
            dnm = dmeta.native_metadata
            try:
                tmsg_idx = int(dnm.get("thread_msg_index") or 0)
            except (TypeError, ValueError):
                tmsg_idx = 0
            c0 = handle.chunks[dmeta.chunk_ords[0]]
            is_substantive_reply = (
                1
                if (
                    dnm.get("source_type") == "slack"
                    and tmsg_idx > 0
                    and (c0.end_byte - c0.start_byte) >= 180
                )
                else 0
            )
            return (-ov, -is_substantive_reply, -in_r0)

        def _rank_linked_docs(linked_ids: list[str], limit_docs: int) -> list[str]:
            if len(linked_ids) <= 2 or not q_info_toks:
                return linked_ids[:limit_docs]
            scored: list[tuple[int, int, float, int, str]] = []
            for idx, lid in enumerate(linked_ids[:24]):
                rel_key = _doc_query_relevance_key(lid)
                if rel_key is None:
                    continue
                scored.append((*rel_key, idx, lid))
            if not scored:
                return linked_ids[:limit_docs]
            scored.sort()
            return [lid for *_rest, lid in scored[:limit_docs]]

        def _rank_cited_spans(
            raw_text: str, limit_spans: int
        ) -> list[tuple[str, int, int]]:
            dedup: list[tuple[str, int, int]] = []
            seen_spans: set[tuple[str, int, int]] = set()
            for raw_did, sb_str, eb_str in _WIKI_SOURCE_PTR_RE.findall(raw_text):
                src_did = raw_did.strip()
                if not src_did:
                    continue
                if mentioned_herb_prods and not any(
                    src_did.startswith(f"{p}/") for p in mentioned_herb_prods
                ):
                    continue
                sb = int(sb_str)
                eb = int(eb_str)
                span_key = (src_did, sb, eb)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)
                dedup.append(span_key)
            if not dedup or len(dedup) <= 1 or not q_info_toks:
                return dedup[:limit_spans]
            scored_spans: list[tuple[int, int, float, int, tuple[str, int, int]]] = []
            for idx, (src_did, sb, eb) in enumerate(dedup):
                dmeta = handle.docs.get(src_did)
                if dmeta is None or not dmeta.chunk_ords:
                    continue
                chunk_ov = 0
                for c in dmeta.chunk_ords:
                    ch = handle.chunks[c]
                    if ch.start_byte < eb and ch.end_byte > sb:
                        chunk_ov = max(chunk_ov, len(q_info_toks & set(handle.get_chunk_tokens(c))))
                base_key = _doc_query_relevance_key(src_did)
                if base_key is None:
                    continue
                combined_ov = -(chunk_ov * 2 + (-base_key[0]))
                scored_spans.append(
                    (combined_ov, base_key[1], base_key[2], idx, (src_did, sb, eb))
                )
            if not scored_spans:
                return dedup[:limit_spans]
            scored_spans.sort()
            return [sp for *_rest, sp in scored_spans[:limit_spans]]

        def _pick_chunks_for_doc(did: str, start_b: int = 0, end_b: int = 0) -> list[int]:
            dmeta = handle.docs.get(did)
            if dmeta is None or not dmeta.chunk_ords:
                return []
            permitted = [
                c
                for c in dmeta.chunk_ords
                if not self._is_wiki_card_ord(handle, c)
                and (allowed_chunk_ords is None or c in allowed_chunk_ords)
            ]
            if not permitted:
                return []
            if end_b > start_b:
                overlaps = [
                    (
                        min(handle.chunks[c].end_byte, end_b)
                        - max(handle.chunks[c].start_byte, start_b),
                        c,
                    )
                    for c in permitted
                    if handle.chunks[c].start_byte < end_b
                    and handle.chunks[c].end_byte > start_b
                ]
                if overlaps:
                    overlaps.sort(key=lambda item: (-item[0], item[1]))
                    return [c for _, c in overlaps[:2]]
            in_agg = [c for c in permitted if c in agg_by_ord]
            if in_agg:
                return [
                    max(
                        in_agg,
                        key=lambda c: (
                            agg_by_ord[c].rrf_score,
                            agg_by_ord[c].best_score,
                            -c,
                        ),
                    )
                ]
            if q_toks and len(permitted) > 1:
                best_c = permitted[0]
                best_ov = -1
                for c in permitted[:24]:
                    htoks = set(sag2_v1.tokens(handle.chunks[c].heading_path))
                    btoks = set(handle.get_chunk_tokens(c))
                    ov = len(q_toks & (htoks | btoks))
                    if ov > best_ov:
                        best_ov = ov
                        best_c = c
                return [best_c]
            return [permitted[0]]

        inspected = 0
        for wcord in wiki_cands:
            if inspected >= 8 or len(pooled_ords) >= max_pooled:
                break
            wagg = agg_by_ord[wcord]
            w_lex = float(wagg.best_score)
            if w_lex < 2.0 or (w_lex / max_lex_for_wiki) < 0.32:
                continue
            wdid = handle.chunks[wcord].doc_id
            wdoc = handle.docs.get(wdid)
            wnm = wdoc.native_metadata if wdoc else {}
            wtype = str(wnm.get("wiki_card_type") or "")
            if wtype not in {
                "episodic_section",
                "entity_evolution",
                "homonym_disambiguation",
                "issue_directory",
            }:
                continue
            inspected += 1

            target_cords: list[int] = []
            if wtype == "episodic_section":
                tgt_did = str(wnm.get("target_doc_id") or "")
                try:
                    t_start = int(wnm.get("target_start_byte") or 0)
                    t_end = int(wnm.get("target_end_byte") or 0)
                except (TypeError, ValueError):
                    t_start, t_end = 0, 0
                linked = self._parse_linked_doc_ids(wnm)
                all_members = list(dict.fromkeys([*([tgt_did] if tgt_did else []), *linked]))
                if mentioned_herb_prods and all_members:
                    all_members = [
                        lid
                        for lid in all_members
                        if any(lid.startswith(f"{p}/") for p in mentioned_herb_prods)
                    ]
                if len(all_members) > 1:
                    for lid in _rank_linked_docs(all_members, 4):
                        target_cords.extend(_pick_chunks_for_doc(lid))
                elif all_members and tgt_did and all_members[0] == tgt_did:
                    target_cords.extend(_pick_chunks_for_doc(tgt_did, t_start, t_end))
                elif all_members:
                    target_cords.extend(_pick_chunks_for_doc(all_members[0]))
            else:
                linked = self._parse_linked_doc_ids(wnm)
                if mentioned_herb_prods and linked:
                    linked = [
                        lid
                        for lid in linked
                        if any(lid.startswith(f"{p}/") for p in mentioned_herb_prods)
                    ]
                w_raw_txt = (
                    "\n".join(
                        handle.read_chunk_text(handle.chunks[c]) for c in wdoc.chunk_ords
                    )
                    if (wdoc is not None and wdoc.chunk_ords)
                    else handle.read_chunk_text(handle.chunks[wcord])
                )
                for src_did, sb, eb in _rank_cited_spans(w_raw_txt, 6):
                    target_cords.extend(_pick_chunks_for_doc(src_did, sb, eb))
                for lid in _rank_linked_docs(linked, 5):
                    target_cords.extend(_pick_chunks_for_doc(lid))

            for pcord in target_cords:
                if (
                    pcord in existing_head
                    or pcord in seen_pooled
                    or self._is_wiki_card_ord(handle, pcord)
                    or (allowed_chunk_ords is not None and pcord not in allowed_chunk_ords)
                ):
                    continue
                seen_pooled.add(pcord)
                if pcord not in agg_by_ord:
                    agg_by_ord[pcord] = cand_agg_cls(
                        chunk_ord=pcord,
                        best_score=round(0.65 * w_lex, 4),
                        best_tier=wagg.best_tier,
                        matched_condition_id=wagg.matched_condition_id,
                        qi_ids=list(wagg.qi_ids),
                        anchors=list(wagg.anchors),
                        layer2_hits=max(1, wagg.layer2_hits),
                        rrf_score=0.55 * wagg.rrf_score,
                    )
                else:
                    pagg = agg_by_ord[pcord]
                    pagg.layer2_hits = max(1, pagg.layer2_hits)
                    pagg.rrf_score = max(pagg.rrf_score, 0.55 * wagg.rrf_score)
                pooled_ords.append(pcord)
                if len(pooled_ords) >= max_pooled:
                    break
        return pooled_ords

    def _protect_top_exact_lexical_bridges(
        self,
        handle: SnapshotHandle,
        *,
        final_ords: list[int],
        r0_source_pool: list[int],
        admitted_pool: list[int],
        all_jev_scores: dict[int, float],
        rel_scores: dict[int, float],
        agg_by_ord: dict[int, Any],
        max_pool_lex: float,
        top_k: int,
        is_mock_jev: bool,
        apply_score_threshold: bool,
    ) -> list[int]:
        """Keep top exact-lexical R0 bridge hits visible when JEV scores weakly or in SORT_ONLY."""
        if max_pool_lex <= 0.0 or not final_ords:
            return final_ords
        strong_jev_cnt = sum(1 for c in final_ords[:4] if all_jev_scores.get(c, 0.0) >= 0.35)
        if is_mock_jev:
            if strong_jev_cnt >= 3:
                return final_ords
            min_norm = 0.85
            max_rescue = 1
            top_guard_n = 5
            base_pos = 3
        else:
            if strong_jev_cnt >= 3 and apply_score_threshold:
                return final_ords
            min_norm = 0.80
            max_rescue = 2
            top_guard_n = 6
            base_pos = 3 if strong_jev_cnt < 3 else 4

        admitted_set = set(admitted_pool)
        top_set = set(final_ords[:top_guard_n])
        top_docs = {handle.chunks[c].doc_id for c in final_ords[:top_guard_n]}
        bridge_cands = [
            c
            for c in r0_source_pool[:6]
            if c in admitted_set
            and not self._is_wiki_card_ord(handle, c)
            and (float(agg_by_ord[c].best_score) / max_pool_lex) >= min_norm
        ]
        bridge_cands.sort(
            key=lambda c: (-float(agg_by_ord[c].best_score), -rel_scores.get(c, 0.0), c)
        )
        out = list(final_ords)
        rescued = 0
        for bc in bridge_cands:
            if rescued >= max_rescue:
                break
            bdoc = handle.chunks[bc].doc_id
            if bc not in top_set and bdoc not in top_docs:
                without_bc = [c for c in out if c != bc]
                ins_pos = min(base_pos + rescued, len(without_bc))
                out = [*without_bc[:ins_pos], bc, *without_bc[ins_pos:]][:top_k]
                top_set = set(out[:top_guard_n])
                top_docs = {handle.chunks[c].doc_id for c in out[:top_guard_n]}
                rescued += 1
        return out

    @staticmethod
    def _select_large_scale_jev_pool(
        handle: SnapshotHandle,
        primary_pool: list[int],
        protected: list[int],
        *,
        bm25_ords: list[int],
        sparse_ords: list[int],
        l2_ords: list[int],
        limit: int,
    ) -> tuple[list[int], int]:
        """Assemble a doc-diverse JEV candidate pool with guaranteed sparse/BM25/L2 heads."""
        if limit <= 0 or not primary_pool:
            return [], 0
        pool_set = set(primary_pool)
        n_chunks = len(handle.chunks)
        selected: list[int] = []
        selected_set: set[int] = set()
        seen_docs: set[str] = set()

        def _add_ord(cord: int) -> bool:
            if (
                len(selected) >= limit
                or cord in selected_set
                or cord not in pool_set
                or not (0 <= cord < n_chunks)
            ):
                return False
            selected_set.add(cord)
            selected.append(cord)
            seen_docs.add(handle.chunks[cord].doc_id)
            return True

        def _add_unique_docs(cands: list[int], max_add: int) -> None:
            added = 0
            for cord in cands:
                if len(selected) >= limit or added >= max_add:
                    break
                if cord in selected_set or cord not in pool_set or not (0 <= cord < n_chunks):
                    continue
                did = handle.chunks[cord].doc_id
                if did in seen_docs:
                    continue
                if _add_ord(cord):
                    added += 1

        for cord in protected:
            if len(selected) >= limit:
                break
            _add_ord(cord)

        _add_unique_docs(sparse_ords, 16)
        _add_unique_docs(bm25_ords, 16)
        _add_unique_docs(l2_ords, 8)
        _add_unique_docs(primary_pool, limit - len(selected))

        for cord in primary_pool:
            if len(selected) >= limit:
                break
            _add_ord(cord)

        pool_prefix = primary_pool[:limit]
        filtered_count = sum(1 for c in pool_prefix if c not in selected_set)
        return selected[:limit], max(0, filtered_count)

    def _score_chunk_ords_with_jev(
        self,
        handle: SnapshotHandle,
        *,
        query: str,
        chunk_ords: list[int],
        evidence_ords: list[int],
        mock_scores: Any,
        rules: JudgeRules,
        jev_stats: dict[str, int] | None = None,
    ) -> dict[int, float]:
        if not chunk_ords or not query:
            return {}

        use_cache = mock_scores is None
        out: dict[int, float] = {}
        uncached_ords: list[int] = []
        rules_sig = f"{rules.version}|{rules.criterion}"
        ev_key = ",".join(str(c) for c in evidence_ords)
        if use_cache:
            with self._jev_cache_lock:
                for cord in chunk_ords:
                    ckey = (handle.corpus_version, query, ev_key, rules_sig, cord)
                    cached = self._jev_score_cache.get(ckey)
                    if cached is not None:
                        self._jev_score_cache.move_to_end(ckey)
                        out[cord] = cached
                        self._last_jev_cache_hits += 1
                        if jev_stats is not None:
                            jev_stats["cache_hits"] = jev_stats.get("cache_hits", 0) + 1
                    else:
                        uncached_ords.append(cord)
        else:
            uncached_ords = list(chunk_ords)

        if not uncached_ords:
            return out

        def _jev_heading(meta: ChunkMeta) -> str:
            ctx_line = self._resolve_chunk_jev_context(handle, meta)
            if ctx_line:
                return f"{meta.heading_path} | Context: {ctx_line}"
            return meta.heading_path

        sec_inputs = []
        cid_to_ord: dict[str, int] = {}
        for cord in uncached_ords:
            meta = handle.chunks[cord]
            cid_to_ord[meta.chunk_id] = cord
            sec_inputs.append(
                {
                    "id": meta.chunk_id,
                    "chunk_id": meta.chunk_id,
                    "doc_id": meta.doc_id,
                    "title": meta.title,
                    "heading_path": _jev_heading(meta),
                    "text": handle.read_chunk_text(meta),
                }
            )
        ev_inputs = []
        for cord in evidence_ords:
            meta = handle.chunks[cord]
            ev_inputs.append(
                {
                    "id": meta.chunk_id,
                    "chunk_id": meta.chunk_id,
                    "doc_id": meta.doc_id,
                    "title": meta.title,
                    "heading_path": _jev_heading(meta),
                    "text": handle.read_chunk_text(meta),
                }
            )
        jev_out = self.jev_score_sections(
            {
                "query": query,
                "sections": sec_inputs,
                "evidence": ev_inputs,
                "mock_scores": mock_scores,
                "rules": {
                    "version": rules.version,
                    "criterion": rules.criterion,
                    "criteria_true": rules.criteria_true,
                    "criteria_false": rules.criteria_false,
                },
            }
        )
        for entry in jev_out.get("results") or []:
            if entry.get("status") == "judged":
                cord = cid_to_ord.get(str(entry["id"]))
                if cord is not None:
                    score_val = float(entry["jev_score"])
                    out[cord] = score_val
                    with self._jev_cache_lock:
                        self._last_jev_scored_count += 1
                        if jev_stats is not None:
                            jev_stats["scored_count"] = jev_stats.get("scored_count", 0) + 1
                        if use_cache:
                            ckey = (handle.corpus_version, query, ev_key, rules_sig, cord)
                            self._jev_score_cache[ckey] = score_val
                            if len(self._jev_score_cache) > _JEV_SESSION_CACHE_MAX:
                                self._jev_score_cache.popitem(last=False)
        return out

    def _run_sag2_round1_and_fuse(
        self,
        handle: SnapshotHandle,
        *,
        orig_query: str,
        profiles_to_run: tuple[str, ...],
        allowed_chunk_ords: set[int] | None,
        allowed_zvec_filter: str | None,
        r0_ranked_pool: list[int],
        agg_by_ord: dict[int, Any],
        cand_agg_cls: type[Any],
        top_k: int,
        r0_scores_override: dict[int, float] | None = None,
    ) -> tuple[list[str], list[int], list[int], list[int]]:
        """Execute 0-JEV SAG2 Round-1 fusion preserving doc-diverse R0 seeds."""
        protected_ords = self._select_doc_diverse_ords(
            handle, r0_ranked_pool, jev.PROTECTED
        )
        seed_ords = self._select_doc_diverse_ords(handle, r0_ranked_pool, jev.SEED_K)
        if not seed_ords or not orig_query:
            fallback = self._select_doc_diverse_ords(handle, r0_ranked_pool, top_k)
            return [], protected_ords, [], fallback

        seed_scores: dict[int, float] = {}
        if r0_scores_override:
            for cord, val in r0_scores_override.items():
                seed_scores[cord] = float(val)

        use_sparse = "neural_sparse_opensearch_v1" in profiles_to_run
        expanded_terms, r1_sorted_ords, _r1_hits = self._expand_and_retrieve_hop(
            handle,
            orig_query=orig_query,
            seed_ords=seed_ords,
            seed_scores=seed_scores,
            seen_ords=set(r0_ranked_pool),
            use_sparse=use_sparse,
            allowed_chunk_ords=allowed_chunk_ords,
            allowed_zvec_filter=allowed_zvec_filter,
            agg_by_ord=agg_by_ord,
            cand_agg_cls=cand_agg_cls,
            r1_depth=max(top_k * 2, jev.POOL),
        )
        if not expanded_terms or not r1_sorted_ords:
            fallback = self._select_doc_diverse_ords(handle, r0_ranked_pool, top_k)
            return expanded_terms, protected_ords, [], fallback

        r0_rank_by_ord = {cord: idx for idx, cord in enumerate(r0_ranked_pool, start=1)}
        r1_rank_by_ord = {cord: idx for idx, cord in enumerate(r1_sorted_ords, start=1)}
        fused_scores: dict[int, float] = {}
        pool_ords = list(dict.fromkeys([*r0_ranked_pool, *r1_sorted_ords]))
        for cord in pool_ords:
            r0_part = (
                1.0 / (jev.FUSION_OFFSET + r0_rank_by_ord[cord])
                if cord in r0_rank_by_ord
                else 0.0
            )
            r1_part = (
                0.88 / (jev.FUSION_OFFSET + r1_rank_by_ord[cord])
                if cord in r1_rank_by_ord
                else 0.0
            )
            fused_val = r0_part + r1_part
            fused_scores[cord] = fused_val

        protected_head = protected_ords[: min(jev.PROTECTED, top_k)]
        fused_final_ords = self._rank_dpp(
            handle,
            pool_ords,
            protected_head=protected_head,
            rel_scores=fused_scores,
            agg_by_ord=agg_by_ord,
            top_k=top_k,
        )
        return expanded_terms, protected_ords, r1_sorted_ords, fused_final_ords

    def multi_condition_search(self, params: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        self._last_jev_cache_hits = 0
        self._last_jev_scored_count = 0
        handle = self._resolve_snapshot(params)
        sub_queries = list(params.get("sub_queries") or [])
        if not sub_queries:
            raise ValueError("multi_condition_search requires at least one entry in 'sub_queries'")

        profile = str(params.get("profile") or "statistical_bm25_v1")
        if profile not in {
            "statistical_bm25_v1",
            "neural_sparse_opensearch_v1",
            "hybrid",
            "adaptive_hybrid",
        }:
            raise ValueError(f"Unsupported lexical profile: {profile!r}")

        top_k = max(1, min(int(params.get("top_k", 12)), 200))
        merge_policy = str(params.get("multi_qi_merge_policy") or "RRF_WITH_PER_QI_QUOTA")
        enable_sag2 = bool(
            params.get("enable_entity_expansion", False) or params.get("enable_sag2", False)
        )
        per_qi_quota = int(params.get("per_qi_quota", 2))
        raw_boost = params.get("ranking_boost_terms") or []
        ranking_boost_terms = [str(t).strip() for t in raw_boost if str(t).strip()]

        # Layer 1: Metadata pre-filter with tri-state include_missing_metadata
        hard_filter = params.get("hard_scope_filter") or {}
        allowed_doc_ids: set[str] | None = None
        allowed_chunk_ords: set[int] | None = None
        allowed_zvec_filter: str | None = None
        if isinstance(hard_filter, dict) and any(
            hard_filter.get(k) is not None for k in ("doc_ids", "time_range", "must_match_metadata")
        ):
            explicit_docs = hard_filter.get("doc_ids")
            explicit_set = {str(d) for d in explicit_docs} if explicit_docs is not None else None
            time_range = hard_filter.get("time_range")
            must_match = hard_filter.get("must_match_metadata")
            include_missing = bool(hard_filter.get("include_missing_metadata", True))

            allowed_doc_ids = set()
            allowed_chunk_ords = set()
            for doc_id, doc in handle.docs.items():
                if explicit_set is not None and doc_id not in explicit_set:
                    is_scoped_wiki = False
                    if doc.native_metadata.get("doc_kind") == "wiki_card":
                        linked_ids = self._parse_linked_doc_ids(doc.native_metadata)
                        if linked_ids:
                            is_scoped_wiki = all(str(lid) in explicit_set for lid in linked_ids)
                    if not is_scoped_wiki:
                        continue
                if not _matches_tri_state_filter(
                    doc,
                    time_range=time_range,
                    must_match_metadata=must_match,
                    include_missing_metadata=include_missing,
                ):
                    continue
                allowed_doc_ids.add(doc_id)
                allowed_chunk_ords.update(doc.chunk_ords)

            allowed_zvec_filter = self._build_zvec_ord_filter(allowed_chunk_ords)

        # Layer 2 + Layer 3 per sub_query (Round 0)
        @dataclass
        class _CandAgg:
            chunk_ord: int
            best_score: float = 0.0
            best_tier: str = "MODERATE"
            matched_condition_id: str | None = None
            qi_ids: list[str] = field(default_factory=list)
            anchors: list[str] = field(default_factory=list)
            layer2_hits: int = 0
            rrf_score: float = 0.0

            def record_score(self, score: float, cond_id: str) -> None:
                if cond_id and (self.matched_condition_id is None or score >= self.best_score):
                    self.matched_condition_id = cond_id
                self.best_score = max(self.best_score, score)

        sparse_available = self._has_sparse_index(handle.snapshot_dir)
        if profile == "hybrid":
            profiles_to_run: tuple[str, ...] = (
                ("statistical_bm25_v1", "neural_sparse_opensearch_v1")
                if sparse_available
                else ("statistical_bm25_v1",)
            )
        elif profile == "adaptive_hybrid":
            profiles_to_run = (
                ("statistical_bm25_v1", "neural_sparse_opensearch_v1")
                if sparse_available
                else ("statistical_bm25_v1",)
            )
        else:
            profiles_to_run = (profile,)

        agg_by_ord: dict[int, _CandAgg] = {}
        per_qi_ranked: list[list[int]] = []
        bm25_channel_ords: list[int] = []
        sparse_channel_ords: list[int] = []
        l2_channel_ords: list[int] = []
        layer2_total_hits = 0
        local_window_hits = 0
        local_window_explain: list[str] = []
        disable_local_window = bool(params.get("disable_local_window", False))
        adaptive_weights_trace: list[dict[str, Any]] = []
        used_sparse_in_r0 = False
        enable_jev_rerank = bool(params.get("enable_jev_rerank", False))
        apply_score_threshold = bool(params.get("apply_score_threshold", False))
        min_jev_score = float(params.get("min_jev_score", 0.15))
        min_lexical_ratio = float(params.get("min_lexical_ratio", 0.35))
        min_raw_lexical_score = float(params.get("min_raw_lexical_score", 1.2))
        large_scale = len(handle.chunks) > 200_000
        jev_pool_limit = max(
            jev.SEED_K,
            min(int(params.get("jev_top_k", jev.POOL)), jev.MAX_DEPTH),
        )
        if large_scale:
            jev_pool_limit = min(jev.MAX_DEPTH, max(jev_pool_limit, 72))
        effective_top_k = max(top_k, jev_pool_limit) if large_scale else top_k
        effective_top_k = min(effective_top_k, 200)
        r1_jev_pool_limit = min(jev_pool_limit, 30) if large_scale else jev_pool_limit

        def _matches_must_not(cord: int, terms: list[str] | set[str]) -> bool:
            if not terms:
                return False
            meta_ex = handle.chunks[cord]
            c_low = (
                f"{meta_ex.doc_id} {meta_ex.title} "
                f"{handle.read_chunk_text(meta_ex)}"
            ).lower()
            return any(ex in c_low for ex in terms)

        def _accumulate_zvec_hits(
            z_hits: list[zvec_index.ZvecHit],
            ch_weight: float,
            *,
            c_cond_id: str,
            c_tier: str,
            c_qi_id: str,
            c_anchors: list[str],
            c_must_not: list[str],
            c_title_boost: list[str],
            c_scores: dict[int, float],
            channel_sink: list[int] | None = None,
            channel_cap: int = 30,
        ) -> None:
            sink_added = 0
            for rank_idx, zh in enumerate(z_hits):
                cord = zh.pk
                if cord < 0 or cord >= len(handle.chunks):
                    continue
                if _matches_must_not(cord, c_must_not):
                    continue
                if channel_sink is not None and sink_added < channel_cap:
                    channel_sink.append(cord)
                    sink_added += 1
                agg = agg_by_ord.setdefault(cord, _CandAgg(chunk_ord=cord))
                agg.record_score(zh.score, c_cond_id)
                if c_tier == "STRICT" or agg.best_tier != "STRICT":
                    agg.best_tier = c_tier
                if c_qi_id not in agg.qi_ids:
                    agg.qi_ids.append(c_qi_id)
                for tok in c_anchors:
                    if tok not in agg.anchors:
                        agg.anchors.append(tok)
                title_bonus = 0.0
                if c_title_boost:
                    t_low = (
                        f"{handle.chunks[cord].title} "
                        f"{handle.chunks[cord].heading_path}"
                    ).lower()
                    t_hits = sum(1 for tt in c_title_boost if tt in t_low)
                    if t_hits > 0:
                        title_bonus = 0.008 * (t_hits / len(c_title_boost))
                rr_contrib = ch_weight / (60.0 + rank_idx + 1.0) + title_bonus
                c_scores[cord] = c_scores.get(cord, 0.0) + rr_contrib

        orig_query = str(
            params.get("original_query")
            or " ".join(
                str(sq.get("qi_text") or "")
                for sq in sub_queries
                if str(sq.get("qi_text") or "").strip()
            )
        ).strip()
        is_followup_search = bool(
            params.get("is_followup_search", False) or params.get("decouple_q0", False)
        )
        user_qi_texts = [
            str(sq.get("qi_text") or "").strip()
            for sq in sub_queries
            if str(sq.get("qi_text") or "").strip()
        ]
        qi_joined = "; ".join(dict.fromkeys(user_qi_texts))
        # Decouple Q0 from follow-up sub-query scoring so Hop-1 anchors never pin already-read docs.
        if is_followup_search and qi_joined:
            jev_query = qi_joined
        elif orig_query and qi_joined and qi_joined.casefold() != orig_query.casefold():
            jev_query = f"{orig_query}\nCurrent retrieval focus: {qi_joined}"
        else:
            jev_query = orig_query or qi_joined

        effective_sub_queries: list[dict[str, Any]] = list(sub_queries)
        cleaned_orig_query = _HEX_ID_RE.sub(" ", orig_query).strip()
        if (
            cleaned_orig_query
            and not is_followup_search
            and len(sub_queries) == 1
            and not params.get("disable_q0_anchor")
        ):
            orig_toks = [
                tok
                for tok in sag2_v1.tokens(cleaned_orig_query)
                if len(tok) >= 3 and tok not in _KWIC_STOPWORDS
            ]
            unique_orig_toks = list(dict.fromkeys(orig_toks))
            if len(unique_orig_toks) >= 2:
                covered_qi_toks = {
                    tok
                    for qt in user_qi_texts
                    for tok in sag2_v1.tokens(_HEX_ID_RE.sub(" ", qt))
                }
                for sq in sub_queries:
                    for cond in sq.get("conditions") or []:
                        lcq = str(cond.get("lexical_chunk_query") or "").strip()
                        if lcq:
                            covered_qi_toks.update(sag2_v1.tokens(_HEX_ID_RE.sub(" ", lcq)))
                coverage = sum(
                    1 for tok in unique_orig_toks if tok in covered_qi_toks
                ) / len(unique_orig_toks)
                if coverage < 0.75:
                    q0_words = [
                        w
                        for w in cleaned_orig_query.split()
                        if not _HEX_ID_RE.fullmatch(w)
                    ]
                    q0_query_text = " ".join(q0_words).strip()
                    if q0_query_text:
                        effective_sub_queries.append(
                            {
                                "qi_id": "_q0_anchor",
                                "qi_text": q0_query_text,
                                "weight": 0.85,
                                "top_k_per_condition": max(top_k, 16),
                                "conditions": [
                                    {
                                        "condition_id": "_q0_lexical_anchor",
                                        "strictness_tier": "MODERATE",
                                        "lexical_chunk_query": q0_query_text,
                                    }
                                ],
                            }
                        )

        per_qi_weights: list[float] = []
        all_must_not_terms: set[str] = set()
        for sq in effective_sub_queries:
            per_qi_weights.append(float(sq.get("weight", 1.0)))
            qi_id = str(sq.get("qi_id") or f"qi_{len(per_qi_ranked)}")
            qi_text = str(sq.get("qi_text") or "")
            chan_pref = str(sq.get("channel_preference") or "auto").strip().lower()
            conditions = list(sq.get("conditions") or [])
            per_cond_k = max(
                1,
                min(int(sq.get("top_k_per_condition", 20)), 250 if large_scale else 100),
            )
            if enable_sag2:
                per_cond_k = max(
                    per_cond_k,
                    top_k,
                    jev.SEED_K,
                    jev_pool_limit if enable_jev_rerank else 30,
                )
            if large_scale:
                per_cond_k = max(per_cond_k, 120)

            qi_local_scores: dict[int, float] = {}
            for cond in conditions:
                cond_id = str(cond.get("condition_id") or "").strip()
                tier = str(cond.get("strictness_tier") or "MODERATE")
                raw_lex_query = str(cond.get("lexical_chunk_query") or qi_text).strip()
                lex_query = _strip_query_instruction_prefix(raw_lex_query)
                rg_pat = cond.get("ripgrep_pattern")
                window_logic = None if disable_local_window else cond.get("active_hop_window_logic")
                must_not_terms = [
                    str(t).strip().lower()
                    for t in (cond.get("must_not_contain") or [])
                    if str(t).strip()
                ]
                if must_not_terms:
                    all_must_not_terms.update(must_not_terms)
                eff_cond_k = (
                    min(zvec_index.MAX_TOPK, per_cond_k * 2) if must_not_terms else per_cond_k
                )
                title_boost_terms = [
                    str(t).strip().lower()
                    for t in (cond.get("title_terms") or [])
                    if str(t).strip()
                ]

                eff_rg_pat = str(rg_pat).strip() if rg_pat else None
                auto_date_rg = False
                if eff_rg_pat and "|" not in eff_rg_pat:
                    date_alt = _build_scoped_date_regex(eff_rg_pat)
                    if date_alt:
                        eff_rg_pat = date_alt
                elif (
                    not eff_rg_pat
                    and not window_logic
                    and allowed_doc_ids is not None
                    and len(allowed_doc_ids) <= 500
                ):
                    date_alt = _build_scoped_date_regex(lex_query)
                    if date_alt:
                        eff_rg_pat = date_alt
                        auto_date_rg = True

                cond_allowed_ords = allowed_chunk_ords
                cond_zvec_filter = allowed_zvec_filter

                # Layer 2 deterministic full-corpus grep + LocalWindow pushdown
                if eff_rg_pat or window_logic:
                    cond_explain: list[str] = []
                    l2_hits, l2_passing_ords = self._run_layer2_local_window(
                        handle,
                        str(eff_rg_pat or ""),
                        strictness_tier=tier,
                        allowed_doc_ids=allowed_doc_ids,
                        window_logic=window_logic,
                        limit=max(per_cond_k * 2, top_k * 2, 120 if large_scale else 60),
                        explain_out=cond_explain if window_logic else None,
                        rank_query=lex_query,
                    )
                    for ex_msg in cond_explain:
                        local_window_explain.append(f"cond={cond_id or 'c_0'} {ex_msg}")
                    layer2_total_hits += len(l2_hits)
                    if window_logic:
                        local_window_hits += len(l2_hits)
                        l2_weight = 0.65
                        uses_cnf_groups = bool(
                            isinstance(window_logic, dict)
                            and window_logic.get("must_cooccur_groups")
                        )
                        if l2_passing_ords is not None and (l2_passing_ords or not uses_cnf_groups):
                            cond_allowed_ords = (
                                allowed_chunk_ords & l2_passing_ords
                                if allowed_chunk_ords is not None
                                else l2_passing_ords
                            )
                            cond_zvec_filter = self._build_zvec_ord_filter(cond_allowed_ords)
                    elif auto_date_rg:
                        l2_weight = 0.12
                    elif len(l2_hits) <= 8:
                        l2_weight = 0.45
                    elif len(l2_hits) <= 20:
                        l2_weight = 0.25
                    else:
                        l2_weight = 0.10

                    l2_sink_added = 0
                    for rank_idx, (cord, l2_sc, anchors) in enumerate(l2_hits):
                        if _matches_must_not(cord, must_not_terms):
                            continue
                        if l2_sink_added < 15:
                            l2_channel_ords.append(cord)
                            l2_sink_added += 1
                        agg = agg_by_ord.setdefault(cord, _CandAgg(chunk_ord=cord))
                        agg.layer2_hits += 1
                        agg.record_score(l2_sc, cond_id)
                        agg.best_tier = tier
                        if qi_id not in agg.qi_ids:
                            agg.qi_ids.append(qi_id)
                        for a in anchors:
                            if a not in agg.anchors:
                                agg.anchors.append(a)
                        qi_local_scores[cord] = qi_local_scores.get(
                            cord, 0.0
                        ) + l2_weight / (60.0 + rank_idx + 1.0)

                # Layer 3 orthogonal / adaptive dual-channel lexical + neural sparse
                anchor_tokens = sag2_v1.tokens(lex_query)[:6]

                if profile == "adaptive_hybrid":
                    run_bm25 = chan_pref != "sparse"
                    run_sparse = sparse_available and chan_pref != "bm25"
                    if run_bm25 and run_sparse:
                        sparse_fut = self._query_pool.submit(
                            self._query_zvec_channel,
                            handle,
                            profile="neural_sparse_opensearch_v1",
                            query_text=lex_query,
                            strictness_tier=tier,
                            allowed_chunk_ords=cond_allowed_ords,
                            allowed_zvec_filter=cond_zvec_filter,
                            topk=eff_cond_k,
                        )
                        bm25_hits = self._query_zvec_channel(
                            handle,
                            profile="statistical_bm25_v1",
                            query_text=lex_query,
                            strictness_tier=tier,
                            allowed_chunk_ords=cond_allowed_ords,
                            allowed_zvec_filter=cond_zvec_filter,
                            topk=eff_cond_k,
                        )
                        sparse_hits = sparse_fut.result()
                    else:
                        bm25_hits = (
                            self._query_zvec_channel(
                                handle,
                                profile="statistical_bm25_v1",
                                query_text=lex_query,
                                strictness_tier=tier,
                                allowed_chunk_ords=cond_allowed_ords,
                                allowed_zvec_filter=cond_zvec_filter,
                                topk=eff_cond_k,
                            )
                            if run_bm25
                            else []
                        )
                        sparse_hits = (
                            self._query_zvec_channel(
                                handle,
                                profile="neural_sparse_opensearch_v1",
                                query_text=lex_query,
                                strictness_tier=tier,
                                allowed_chunk_ords=cond_allowed_ords,
                                allowed_zvec_filter=cond_zvec_filter,
                                topk=eff_cond_k,
                            )
                            if run_sparse
                            else []
                        )
                    clean_for_shatter = sanitize_neural_sparse_query(lex_query or qi_text)
                    wp_shatter = (
                        self._count_wp_shatter(clean_for_shatter)
                        if (sparse_available and chan_pref == "auto")
                        else 0
                    )
                    w_bm25, w_sparse = _compute_adaptive_channel_weights(
                        clean_for_shatter,
                        bm25_hits,
                        sparse_hits=sparse_hits if sparse_available else None,
                        wp_shatter=wp_shatter,
                        preference=chan_pref,
                        sparse_available=sparse_available,
                    )
                    adaptive_weights_trace.append(
                        {
                            "qi_id": qi_id,
                            "condition_id": cond_id,
                            "preference": chan_pref,
                            "wp_shatter": wp_shatter,
                            "b_sharp": round(_compute_bm25_sharpness(bm25_hits), 4),
                            "s_sharp": round(_compute_bm25_sharpness(sparse_hits), 4),
                            "w_bm25": w_bm25,
                            "w_sparse": w_sparse,
                        }
                    )
                    if w_bm25 > 0.0 and bm25_hits:
                        _accumulate_zvec_hits(
                            bm25_hits,
                            w_bm25,
                            c_cond_id=cond_id,
                            c_tier=tier,
                            c_qi_id=qi_id,
                            c_anchors=anchor_tokens,
                            c_must_not=must_not_terms,
                            c_title_boost=title_boost_terms,
                            c_scores=qi_local_scores,
                            channel_sink=bm25_channel_ords,
                        )
                    if w_sparse > 0.0 and sparse_hits:
                        used_sparse_in_r0 = True
                        _accumulate_zvec_hits(
                            sparse_hits,
                            w_sparse,
                            c_cond_id=cond_id,
                            c_tier=tier,
                            c_qi_id=qi_id,
                            c_anchors=anchor_tokens,
                            c_must_not=must_not_terms,
                            c_title_boost=title_boost_terms,
                            c_scores=qi_local_scores,
                            channel_sink=sparse_channel_ords,
                        )
                else:
                    for prof in profiles_to_run:
                        if prof == "neural_sparse_opensearch_v1":
                            used_sparse_in_r0 = True
                        z_hits = self._query_zvec_channel(
                            handle,
                            profile=prof,
                            query_text=lex_query,
                            strictness_tier=tier,
                            allowed_chunk_ords=cond_allowed_ords,
                            allowed_zvec_filter=cond_zvec_filter,
                            topk=eff_cond_k,
                        )
                        _accumulate_zvec_hits(
                            z_hits,
                            1.0,
                            c_cond_id=cond_id,
                            c_tier=tier,
                            c_qi_id=qi_id,
                            c_anchors=anchor_tokens,
                            c_must_not=must_not_terms,
                            c_title_boost=title_boost_terms,
                            c_scores=qi_local_scores,
                            channel_sink=(
                                sparse_channel_ords
                                if prof == "neural_sparse_opensearch_v1"
                                else bm25_channel_ords
                            ),
                        )

            ordered_qi = [
                cord
                for cord, _sc in sorted(qi_local_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            per_qi_ranked.append(ordered_qi)

        # Layer 4: Fair Multi-Qi Merge (NO Q0 weight bias, NO Q0 top-1 forced pinning)
        quota_selected: dict[int, list[int]] = {i: [] for i in range(len(per_qi_ranked))}
        pool_target = max(top_k * 5, jev.POOL, 250 if large_scale else 0)
        final_ords: list[int] = []
        selected_set: set[int] = set()

        if merge_policy == "PER_QI_ROUND_ROBIN":
            cursors = [0] * len(per_qi_ranked)
            while len(final_ords) < pool_target and any(
                cursors[i] < len(lst) for i, lst in enumerate(per_qi_ranked)
            ):
                for qi_idx, lst in enumerate(per_qi_ranked):
                    while cursors[qi_idx] < len(lst):
                        cord = lst[cursors[qi_idx]]
                        cursors[qi_idx] += 1
                        if self._is_wiki_card_ord(handle, cord):
                            continue
                        if cord not in selected_set:
                            selected_set.add(cord)
                            final_ords.append(cord)
                            if len(quota_selected[qi_idx]) < per_qi_quota:
                                quota_selected[qi_idx].append(cord)
                            break
                    if len(final_ords) >= pool_target:
                        break
            for rank_pos, cord in enumerate(final_ords, start=1):
                agg_by_ord[cord].rrf_score = 1.0 / (60.0 + rank_pos)
        else:
            # RRF_WITH_PER_QI_QUOTA: equal weight 1.0 per user Qi (0.85 for optional _q0_anchor)
            k_rrf = 60.0
            for qi_idx, lst in enumerate(per_qi_ranked):
                w_qi = per_qi_weights[qi_idx] if qi_idx < len(per_qi_weights) else 1.0
                for rank_pos, cord in enumerate(lst, start=1):
                    agg_by_ord[cord].rrf_score += w_qi / (k_rrf + rank_pos)

            # Apply soft global ranking_boost_terms strictly as additive bonus
            if ranking_boost_terms:
                boost_lower = [t.lower() for t in ranking_boost_terms]
                for cord, agg in agg_by_ord.items():
                    meta = handle.chunks[cord]
                    text_sample = f"{meta.title} {handle.read_chunk_text(meta)[:1000]}".lower()
                    hits_count = sum(1 for bt in boost_lower if bt in text_sample)
                    if hits_count > 0:
                        agg.rrf_score += 0.005 * (hits_count / len(boost_lower))

            eff_quota = max(0, per_qi_quota)
            if eff_quota > 0 and per_qi_ranked:
                cursors = [0] * len(per_qi_ranked)
                for _ in range(eff_quota):
                    for qi_idx, lst in enumerate(per_qi_ranked):
                        if len(final_ords) >= pool_target:
                            break
                        while cursors[qi_idx] < len(lst):
                            cord = lst[cursors[qi_idx]]
                            cursors[qi_idx] += 1
                            if self._is_wiki_card_ord(handle, cord):
                                continue
                            if cord not in selected_set:
                                selected_set.add(cord)
                                final_ords.append(cord)
                                quota_selected[qi_idx].append(cord)
                                break
                    if len(final_ords) >= pool_target:
                        break

            globally_ranked = sorted(
                (a for a in agg_by_ord.values() if not self._is_wiki_card_ord(handle, a.chunk_ord)),
                key=lambda a: (-a.rrf_score, -a.best_score, a.chunk_ord),
            )
            for agg in globally_ranked:
                if len(final_ords) >= pool_target:
                    break
                if agg.chunk_ord not in selected_set:
                    selected_set.add(agg.chunk_ord)
                    final_ords.append(agg.chunk_ord)

            consensus_sorted = sorted(
                final_ords,
                key=lambda cord: (
                    -agg_by_ord[cord].rrf_score,
                    -agg_by_ord[cord].best_score,
                    cord,
                ),
            )
            quota_ords = sorted(
                [cord for qi_idx in sorted(quota_selected) for cord in quota_selected[qi_idx]],
                key=lambda cord: (
                    -agg_by_ord[cord].rrf_score,
                    -agg_by_ord[cord].best_score,
                    cord,
                ),
            )
            ordered_final: list[int] = []
            seen_final: set[int] = set()
            lead_n = min(len(consensus_sorted), 3 if top_k >= 8 else 1)
            for cord in consensus_sorted[:lead_n]:
                if cord not in seen_final:
                    seen_final.add(cord)
                    ordered_final.append(cord)
            for cord in quota_ords:
                if cord not in seen_final:
                    seen_final.add(cord)
                    ordered_final.append(cord)
            for cord in consensus_sorted:
                if cord not in seen_final:
                    seen_final.add(cord)
                    ordered_final.append(cord)
            final_ords = ordered_final[:pool_target]

        # Sidecar Wiki Card Separation (I5) + Pre-JEV Candidate Pooling:
        # 1) Exclude wiki_card sidecars from primary candidate pool BEFORE JEV/DPP
        # 2) Pool target primary chunks referenced by top matched episodic/wiki cards into R0
        wiki_cands = [cord for cord in agg_by_ord if self._is_wiki_card_ord(handle, cord)]
        wiki_cands.sort(key=lambda c: (-agg_by_ord[c].rrf_score, -agg_by_ord[c].best_score, c))
        max_lex_for_wiki = max((float(a.best_score) for a in agg_by_ord.values()), default=0.0)
        final_ords = [c for c in final_ords if not self._is_wiki_card_ord(handle, c)][:pool_target]
        pooled_primary_ords = self._pool_primary_ords_from_wiki_cands(
            handle,
            wiki_cands=wiki_cands,
            existing_ords=final_ords,
            agg_by_ord=agg_by_ord,
            cand_agg_cls=_CandAgg,
            max_lex_for_wiki=max_lex_for_wiki,
            orig_query=orig_query,
            qi_joined=qi_joined,
            allowed_chunk_ords=allowed_chunk_ords,
            max_pooled=12,
        )
        for pcord in pooled_primary_ords:
            if pcord not in final_ords:
                final_ords.append(pcord)

        # True JEV-in-the-Loop SAG2 (H=1..2) vs 0-JEV SAG2 vs standalone JEV rerank
        sag2_used = False
        expanded_terms: list[str] = []
        protected_ords: list[int] = []
        r1_new_ords: list[int] = []
        jev_reranked = False
        all_jev_scores: dict[int, float] = {}
        sag2_max_hops = max(1, min(int(params.get("sag2_max_hops", 1)), 2))
        sag2_hops_executed = 0
        mock_jev_scores = params.get("mock_jev_scores")

        pre_jev_filtered = 0
        req_jev_stats = {"cache_hits": 0, "scored_count": 0}
        l2_jev_floor = 0.10 if min_jev_score >= 0.15 else 0.02

        def _pre_gate_for_jev(
            candidate_ords: list[int],
            protected: list[int],
            limit: int,
            *,
            use_channel_protection: bool = False,
        ) -> tuple[list[int], int]:
            if (
                large_scale
                and use_channel_protection
                and mock_jev_scores is None
                and not apply_score_threshold
            ):
                return self._select_large_scale_jev_pool(
                    handle,
                    candidate_ords,
                    protected,
                    bm25_ords=bm25_channel_ords,
                    sparse_ords=sparse_channel_ords,
                    l2_ords=l2_channel_ords,
                    limit=limit,
                )
            if (
                not apply_score_threshold
                or mock_jev_scores is not None
                or len(candidate_ords) <= 12
            ):
                return candidate_ords[:limit], 0
            max_lex_val = max(
                (float(agg_by_ord[c].best_score) for c in candidate_ords), default=0.0
            )
            selected: list[int] = []
            selected_local: set[int] = set()
            for c in (*protected, *candidate_ords[: min(10, limit)]):
                if c in agg_by_ord and c not in selected_local:
                    selected_local.add(c)
                    selected.append(c)
                    if len(selected) >= limit:
                        break
            if len(selected) < limit:
                for c in candidate_ords[min(10, limit) :]:
                    if c in selected_local:
                        continue
                    agg_c = agg_by_ord[c]
                    raw_c = float(agg_c.best_score)
                    ratio_c = (raw_c / max_lex_val) if max_lex_val > 0.0 else 0.0
                    if agg_c.layer2_hits > 0 or (ratio_c >= 0.28 and raw_c >= 1.0):
                        selected_local.add(c)
                        selected.append(c)
                        if len(selected) >= limit:
                            break
            pool_prefix = candidate_ords[:limit]
            filtered_count = sum(1 for c in pool_prefix if c not in selected_local)
            return selected[:limit], max(0, filtered_count)

        def _filter_by_threshold(
            candidate_ords: list[int], max_lex_val: float, is_jev: bool
        ) -> list[int]:
            if not apply_score_threshold:
                return candidate_ords
            out: list[int] = []
            for cord in candidate_ords:
                agg = agg_by_ord[cord]
                raw_lex = float(agg.best_score)
                lex_ratio = (raw_lex / max_lex_val) if max_lex_val > 0.0 else 0.0
                has_l2 = agg.layer2_hits > 0
                jev_prob = all_jev_scores.get(cord)
                if is_jev:
                    if jev_prob is not None and jev_prob >= min_jev_score:
                        out.append(cord)
                        continue
                    if jev_prob is not None and jev_prob >= l2_jev_floor and has_l2:
                        out.append(cord)
                elif (
                    raw_lex >= min_raw_lexical_score and lex_ratio >= min_lexical_ratio
                ) or has_l2:
                    out.append(cord)
            return out

        def _fuse_jev_rel_scores(
            cands: list[int],
            jev_scores: dict[int, float],
            max_lex_val: float,
            max_rrf_val: float,
        ) -> dict[int, float]:
            lex_d = max_lex_val if max_lex_val > 0.0 else 1.0
            rrf_d = max_rrf_val if max_rrf_val > 0.0 else 1.0
            out_scores: dict[int, float] = {}
            for cord in cands:
                nlex = float(agg_by_ord[cord].best_score) / lex_d
                rrf_r = agg_by_ord[cord].rrf_score / rrf_d
                if cord in jev_scores:
                    jv = jev_scores[cord]
                    if jv >= 0.35:
                        out_scores[cord] = jv + 0.012 * nlex + 0.012 * rrf_r
                    else:
                        scale = max(0.0, 1.0 - (jv / 0.35))
                        raw_low = (
                            0.72 * jv
                            + (0.012 + 0.20 * scale) * nlex
                            + (0.012 + 0.038 * scale) * rrf_r
                        )
                        out_scores[cord] = min(0.349, raw_low)
                else:
                    out_scores[cord] = min(0.349, 0.20 * nlex + 0.05 * rrf_r)
            return out_scores

        if enable_sag2 and enable_jev_rerank and final_ords and jev_query:
            sag2_used = True
            r0_pool = list(final_ords)
            protected_ords = self._select_doc_diverse_ords(handle, r0_pool, jev.PROTECTED)
            if mock_jev_scores is None and pooled_primary_ords:
                for pcord in pooled_primary_ords[:4]:
                    if pcord not in protected_ords:
                        protected_ords.append(pcord)
            r0_eval_ords, r0_filtered = _pre_gate_for_jev(
                r0_pool, protected_ords, jev_pool_limit, use_channel_protection=True
            )
            pre_jev_filtered += r0_filtered
            r0_jev_scores = self._score_chunk_ords_with_jev(
                handle,
                query=jev_query,
                chunk_ords=r0_eval_ords,
                evidence_ords=[],
                mock_scores=mock_jev_scores,
                rules=SAG2_JEV_RULES,
                jev_stats=req_jev_stats,
            )
            if r0_jev_scores:
                jev_reranked = True
                r0_rank_pos = {c: idx for idx, c in enumerate(r0_pool)}
                all_jev_scores.update(r0_jev_scores)
                non_hub_qualified = [
                    c
                    for c, sc in r0_jev_scores.items()
                    if float(sc) >= min_jev_score
                    and not self._is_hub_or_wiki_ord(handle, c)
                ]
                seed_cands = (
                    [c for c in r0_jev_scores if not self._is_hub_or_wiki_ord(handle, c)]
                    if len(non_hub_qualified) >= 2
                    else list(r0_jev_scores.keys())
                )
                seed_ords = sorted(
                    seed_cands,
                    key=lambda c: (-r0_jev_scores[c], r0_rank_pos.get(c, 10**9), c),
                )[: jev.SEED_K]
                expanded_seed_ords: set[int] = set(seed_ords)
                evidence_ords = list(seed_ords)
                all_seen_ords = set(r0_pool)
                pool_ords = list(r0_pool)
                use_sparse_sag2 = used_sparse_in_r0 and sparse_available

                for _hop in range(sag2_max_hops):
                    if not seed_ords:
                        break
                    hop_seed_scores = {c: max(all_jev_scores.get(c, 1e-6), 1e-6) for c in seed_ords}
                    hop_orig_query = (
                        qi_joined
                        if (is_followup_search and qi_joined)
                        else (orig_query or qi_joined)
                    )
                    hop_terms, hop_new_ords, _hop_hits = self._expand_and_retrieve_hop(
                        handle,
                        orig_query=hop_orig_query,
                        seed_ords=seed_ords,
                        seed_scores=hop_seed_scores,
                        seen_ords=all_seen_ords,
                        use_sparse=use_sparse_sag2,
                        allowed_chunk_ords=allowed_chunk_ords,
                        allowed_zvec_filter=allowed_zvec_filter,
                        agg_by_ord=agg_by_ord,
                        cand_agg_cls=_CandAgg,
                        r1_depth=max(top_k * 2, r1_jev_pool_limit),
                    )
                    for t in hop_terms:
                        if t not in expanded_terms:
                            expanded_terms.append(t)
                    if all_must_not_terms and hop_new_ords:
                        hop_new_ords = [
                            c for c in hop_new_ords if not _matches_must_not(c, all_must_not_terms)
                        ]
                    if not hop_new_ords:
                        break
                    sag2_hops_executed += 1
                    all_seen_ords.update(hop_new_ords)
                    for c in hop_new_ords:
                        if c not in pool_ords:
                            pool_ords.append(c)
                        r1_new_ords.append(c)

                    # Faithful SAG2 Round-1/2 judging: judge
                    # [protected, seeds, new_hits[:jev_pool_limit]] against
                    # enriched shared evidence [prior_evidence, new_hits[:SEED_K]].
                    bridge_evidence = list(
                        dict.fromkeys([*evidence_ords, *hop_new_ords[: jev.SEED_K]])
                    )[: jev.SEED_K * 2]
                    hop_cands_for_eval = (
                        self._select_doc_diverse_ords(handle, hop_new_ords, len(hop_new_ords))
                        if (large_scale and mock_jev_scores is None)
                        else hop_new_ords
                    )
                    hop_eval_ords, hop_filtered = _pre_gate_for_jev(
                        hop_cands_for_eval, [], r1_jev_pool_limit
                    )
                    pre_jev_filtered += hop_filtered
                    cands_raw = [
                        *protected_ords,
                        *evidence_ords,
                        *hop_eval_ords,
                    ]
                    eval_cap = max(r1_jev_pool_limit + jev.PROTECTED + jev.SEED_K, jev.POOL)
                    eval_cands = list(dict.fromkeys(cands_raw))[:eval_cap]
                    if eval_cands:
                        hop_jev = self._score_chunk_ords_with_jev(
                            handle,
                            query=jev_query,
                            chunk_ords=eval_cands,
                            evidence_ords=bridge_evidence,
                            mock_scores=mock_jev_scores,
                            rules=SAG2_JEV_RULES,
                            jev_stats=req_jev_stats,
                        )
                        for c, sc in hop_jev.items():
                            all_jev_scores[c] = float(sc)

                    unexpanded_raw = [c for c in pool_ords if c not in expanded_seed_ords]
                    non_hub_unexp = [
                        c
                        for c in unexpanded_raw
                        if all_jev_scores.get(c, 0.0) >= min_jev_score
                        and not self._is_hub_or_wiki_ord(handle, c)
                    ]
                    unexpanded_cands = (
                        [c for c in unexpanded_raw if not self._is_hub_or_wiki_ord(handle, c)]
                        if len(non_hub_unexp) >= 2
                        else unexpanded_raw
                    )
                    unexpanded_sorted = sorted(
                        unexpanded_cands,
                        key=lambda c: (-all_jev_scores.get(c, 0.0), -agg_by_ord[c].rrf_score, c),
                    )
                    seed_ords = unexpanded_sorted[: jev.SEED_K]
                    expanded_seed_ords.update(seed_ords)
                    evidence_ords = sorted(
                        [c for c in pool_ords if c in all_jev_scores],
                        key=lambda c: (-all_jev_scores[c], -agg_by_ord[c].rrf_score, c),
                    )[: jev.SEED_K * 2]

                max_pool_lex = max(
                    (float(agg_by_ord[c].best_score) for c in pool_ords), default=0.0
                )
                admitted_pool = _filter_by_threshold(pool_ords, max_pool_lex, True)
                max_rrf = max((agg_by_ord[c].rrf_score for c in admitted_pool), default=1.0) or 1.0
                rel_scores = _fuse_jev_rel_scores(
                    admitted_pool, all_jev_scores, max_pool_lex, max_rrf
                )
                final_ords = self._rank_dpp(
                    handle,
                    admitted_pool,
                    protected_head=[],
                    rel_scores=rel_scores,
                    agg_by_ord=agg_by_ord,
                    top_k=effective_top_k,
                )
                final_ords = self._protect_top_exact_lexical_bridges(
                    handle,
                    final_ords=final_ords,
                    r0_source_pool=r0_pool,
                    admitted_pool=admitted_pool,
                    all_jev_scores=all_jev_scores,
                    rel_scores=rel_scores,
                    agg_by_ord=agg_by_ord,
                    max_pool_lex=max_pool_lex,
                    top_k=effective_top_k,
                    is_mock_jev=mock_jev_scores is not None,
                    apply_score_threshold=apply_score_threshold,
                )
            else:
                max_r0_lex = max((float(agg_by_ord[c].best_score) for c in r0_pool), default=0.0)
                final_ords = _filter_by_threshold(r0_pool, max_r0_lex, False)[:effective_top_k]
        elif enable_sag2 and final_ords:
            sag2_used = True
            expanded_terms, protected_ords, r1_new_ords, final_ords = (
                self._run_sag2_round1_and_fuse(
                    handle,
                    orig_query=(
                        qi_joined if (is_followup_search and qi_joined) else orig_query
                    ),
                    profiles_to_run=profiles_to_run,
                    allowed_chunk_ords=allowed_chunk_ords,
                    allowed_zvec_filter=allowed_zvec_filter,
                    r0_ranked_pool=final_ords,
                    agg_by_ord=agg_by_ord,
                    cand_agg_cls=_CandAgg,
                    top_k=effective_top_k,
                )
            )
            if r1_new_ords:
                sag2_hops_executed = 1
            if apply_score_threshold and final_ords:
                max_sag_lex = max(
                    (float(agg_by_ord[c].best_score) for c in final_ords), default=0.0
                )
                final_ords = _filter_by_threshold(final_ords, max_sag_lex, False)[:effective_top_k]
        elif enable_jev_rerank and final_ords:
            pool_for_jev = list(final_ords)
            jev_top_k = max(
                1,
                min(
                    int(
                        params.get(
                            "jev_top_k",
                            jev_pool_limit if large_scale else len(pool_for_jev),
                        )
                    ),
                    len(pool_for_jev),
                ),
            )
            if large_scale:
                jev_top_k = min(len(pool_for_jev), max(jev_top_k, jev_pool_limit))
            pooled_prot = pooled_primary_ords[:3] if mock_jev_scores is None else []
            pool_eval_ords, r0_filtered = _pre_gate_for_jev(
                pool_for_jev, pooled_prot, jev_top_k, use_channel_protection=True
            )
            pre_jev_filtered += r0_filtered
            if jev_query and pool_eval_ords:
                jev_map = self._score_chunk_ords_with_jev(
                    handle,
                    query=jev_query,
                    chunk_ords=pool_eval_ords,
                    evidence_ords=[],
                    mock_scores=mock_jev_scores,
                    rules=DEFAULT_JEV_RULES,
                    jev_stats=req_jev_stats,
                )
                if jev_map:
                    all_jev_scores.update(jev_map)
                    jev_reranked = True
                    max_pool_lex = max(
                        (float(agg_by_ord[c].best_score) for c in pool_for_jev), default=0.0
                    )
                    head = _filter_by_threshold(pool_eval_ords, max_pool_lex, True)
                    max_rrf = max((agg_by_ord[c].rrf_score for c in head), default=1.0) or 1.0
                    rel_scores = _fuse_jev_rel_scores(head, jev_map, max_pool_lex, max_rrf)
                    ranked_head = self._rank_dpp(
                        handle,
                        head,
                        protected_head=[],
                        rel_scores=rel_scores,
                        agg_by_ord=agg_by_ord,
                        top_k=min(effective_top_k, len(head)),
                    )
                    tail = [] if apply_score_threshold else pool_for_jev[jev_top_k:]
                    final_ords = (ranked_head + tail)[:effective_top_k]
                    if mock_jev_scores is None:
                        final_ords = self._protect_top_exact_lexical_bridges(
                            handle,
                            final_ords=final_ords,
                            r0_source_pool=pool_for_jev,
                            admitted_pool=final_ords,
                            all_jev_scores=all_jev_scores,
                            rel_scores=rel_scores,
                            agg_by_ord=agg_by_ord,
                            max_pool_lex=max_pool_lex,
                            top_k=effective_top_k,
                            is_mock_jev=False,
                            apply_score_threshold=apply_score_threshold,
                        )
                else:
                    max_pool_lex = max(
                        (float(agg_by_ord[c].best_score) for c in pool_for_jev), default=0.0
                    )
                    final_ords = _filter_by_threshold(pool_for_jev, max_pool_lex, False)[:effective_top_k]
            else:
                max_pool_lex = max(
                    (float(agg_by_ord[c].best_score) for c in pool_for_jev), default=0.0
                )
                final_ords = _filter_by_threshold(pool_for_jev, max_pool_lex, False)[:effective_top_k]
        else:
            selected_pool = self._select_doc_diverse_ords(
                handle,
                final_ords,
                len(final_ords) if apply_score_threshold else effective_top_k,
            )
            max_sel_lex = max(
                (float(agg_by_ord[c].best_score) for c in selected_pool), default=0.0
            )
            final_ords = _filter_by_threshold(selected_pool, max_sel_lex, False)[:effective_top_k]

        protected_seed_doc_ids = (
            list(dict.fromkeys(handle.chunks[c].doc_id for c in protected_ords))
            if sag2_used
            else []
        )

        final_ords = [c for c in final_ords if not self._is_wiki_card_ord(handle, c)]

        matched_wiki_cards: list[dict[str, Any]] = []
        seen_wiki_docs: set[str] = set()
        if wiki_cands:
            q_full = f"{orig_query} {qi_joined}".strip()
            q_low = q_full.lower()
            mentioned_herb_prods = {
                did.split("/", 1)[1]
                for did in handle.docs
                if did.startswith("herb_map/") and did.split("/", 1)[1].lower() in q_low
            }
            mentioned_prods_low = {p.lower() for p in mentioned_herb_prods}
            q_toks = set(sag2_v1.tokens(q_full))
            admitted_doc_ids = {handle.chunks[c].doc_id for c in final_ords[:effective_top_k]}
            strong_doc_ids = {
                handle.chunks[c].doc_id
                for c in final_ords[:6]
                if all_jev_scores.get(c, 0.0) >= 0.40
            }
            zero_qualified = len(final_ords) == 0
            allowed_wiki_types = (
                {"entity_evolution", "homonym_disambiguation", "issue_directory"}
                if zero_qualified
                else {"entity_evolution", "homonym_disambiguation"}
            )
            for wcord in wiki_cands:
                wmeta = handle.chunks[wcord]
                wdid = wmeta.doc_id
                if wdid in seen_wiki_docs:
                    continue
                seen_wiki_docs.add(wdid)
                wdoc = handle.docs.get(wdid)
                wnm = wdoc.native_metadata if wdoc else {}
                wtype = str(wnm.get("wiki_card_type") or "")
                if wtype not in allowed_wiki_types:
                    continue
                wagg = agg_by_ord[wcord]
                w_lex = float(wagg.best_score)
                w_ratio = (w_lex / max_lex_for_wiki) if max_lex_for_wiki > 0.0 else 0.0
                if w_lex < 2.0 or w_ratio < 0.28:
                    continue
                linked = self._parse_linked_doc_ids(wnm)
                if mentioned_herb_prods and linked:
                    linked = [
                        lid
                        for lid in linked
                        if any(lid.startswith(f"{p}/") for p in mentioned_herb_prods)
                    ]
                    if not linked:
                        continue
                if jev_reranked:
                    clean_title = re.sub(
                        r"^(?:#+\s*)?(?:\[Entity Wiki\]|\[Disambiguation\]\s*'?"
                        r"|\[Issue Directory\]|Disambiguation:|Entity Wiki:)\s*",
                        "",
                        str(wmeta.title or ""),
                        flags=re.IGNORECASE,
                    )
                    clean_title = re.sub(r"'\s*Tracks\s*&\s*Scopes$", "", clean_title).strip()
                    core_title = re.sub(r"\s*\([^)]*\)\s*$", "", clean_title).strip()
                    ent_toks = [
                        t
                        for t in sag2_v1.tokens(core_title or clean_title)
                        if t not in {"wix", "herb", "force", "the", "and"}
                        and t not in mentioned_prods_low
                    ]
                    title_overlap = sum(1 for t in ent_toks if t in q_toks)
                    has_title_match = bool(ent_toks) and (
                        title_overlap == len(ent_toks)
                        or (title_overlap >= 1 and w_ratio >= 0.35)
                        or title_overlap >= 2
                    )
                    strong_links = sum(
                        1 for lid in linked if lid in strong_doc_ids or lid in admitted_doc_ids
                    )
                    high_lex_match = w_ratio >= 0.50 and w_lex >= 3.5
                    high_conf_rescue = zero_qualified and w_ratio >= 0.40
                    if not (
                        has_title_match
                        or strong_links >= 1
                        or high_lex_match
                        or high_conf_rescue
                    ):
                        continue
                raw_txt = handle.read_chunk_text(wmeta).strip()
                preview = (
                    raw_txt if len(raw_txt) <= 700 else f"{raw_txt[:695].rsplit(' ', 1)[0]} ..."
                )
                matched_wiki_cards.append(
                    {
                        "doc_id": wdid,
                        "doc_title": wmeta.title,
                        "wiki_card_type": wtype,
                        "preview": preview,
                        "linked_doc_ids": linked[:12],
                        "lexical_score": round(w_lex, 4),
                    }
                )
                if len(matched_wiki_cards) >= 5:
                    break

        final_max_lex = max(
            (float(agg_by_ord[c].best_score) for c in (final_ords or agg_by_ord.keys())),
            default=0.0,
        )
        kwic_query_tokens = list(dict.fromkeys(sag2_v1.tokens(orig_query))) if orig_query else []
        results: list[dict[str, Any]] = []
        for cord in final_ords[:effective_top_k]:
            meta = handle.chunks[cord]
            agg = agg_by_ord[cord]
            norm_lex = (
                round(float(agg.best_score) / final_max_lex, 4) if final_max_lex > 0.0 else 0.0
            )
            results.append(
                {
                    "chunk_id": meta.chunk_id,
                    "doc_id": meta.doc_id,
                    "doc_title": meta.title,
                    "section_id": meta.section_id,
                    "heading_path": meta.heading_path,
                    "byte_range": [meta.start_byte, meta.end_byte],
                    "matched_qi_ids": agg.qi_ids,
                    **(
                        {"matched_condition_id": agg.matched_condition_id}
                        if agg.matched_condition_id is not None
                        else {}
                    ),
                    "strictness_tier": agg.best_tier,
                    "lexical_score": round(agg.best_score, 4),
                    "norm_lexical_score": norm_lex,
                    **(
                        {"jev_score": round(float(all_jev_scores[cord]), 4)}
                        if cord in all_jev_scores
                        else {}
                    ),
                    "rrf_score": round(agg.rrf_score, 6),
                    "matched_anchors": agg.anchors[:6],
                    "preview_snippet": _build_preview_snippet(
                        handle, meta, agg.anchors, query_terms=kwic_query_tokens
                    ),
                    **(
                        {"epistemic_hint": meta.epistemic_hint}
                        if meta.epistemic_hint is not None
                        else {}
                    ),
                }
            )

        jev_band_counts = {
            "strong_ge_05": sum(1 for sc in all_jev_scores.values() if sc >= 0.50),
            "moderate_025_05": sum(1 for sc in all_jev_scores.values() if 0.25 <= sc < 0.50),
            "weak_015_025": sum(1 for sc in all_jev_scores.values() if 0.15 <= sc < 0.25),
            "noise_lt_015": sum(1 for sc in all_jev_scores.values() if sc < 0.15),
            "pre_jev_filtered": pre_jev_filtered,
            "jev_cache_hits": req_jev_stats["cache_hits"],
            "jev_scored_count": req_jev_stats["scored_count"],
        }

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "corpus_version": handle.corpus_version,
            "profile": profile,
            "lexical_profile_id": profile,
            "merge_policy": merge_policy,
            "top_k": effective_top_k,
            "total_candidates": len(agg_by_ord),
            "layer2_hits": layer2_total_hits,
            "local_window_hits": local_window_hits,
            **(
                {"local_window_explain": local_window_explain}
                if local_window_explain
                else {}
            ),
            "jev_reranked": jev_reranked,
            "threshold_applied": apply_score_threshold,
            "qualified_candidates": len(results),
            "sag2_used": sag2_used,
            "sag2_hops_executed": sag2_hops_executed,
            "expanded_terms": expanded_terms,
            "protected_seed_doc_ids": protected_seed_doc_ids,
            "matched_wiki_cards": matched_wiki_cards,
            "jev_band_counts": jev_band_counts,
            "fusion_trace": {
                "top1_protected": False,
                "sag2_used": sag2_used,
                "sag2_max_hops": sag2_max_hops if sag2_used else 0,
                "sag2_hops_executed": sag2_hops_executed,
                "sag2_protected_count": jev.PROTECTED if sag2_used else 0,
                "sag2_expanded_count": len(expanded_terms),
                "sag2_r1_new_candidates": len(r1_new_ords),
                "protected_seed_chunk_ids": [handle.chunks[c].chunk_id for c in protected_ords],
                "per_qi_counts": [len(lst) for lst in per_qi_ranked],
                **(
                    {"adaptive_channel_weights": adaptive_weights_trace}
                    if adaptive_weights_trace
                    else {}
                ),
                "quota_selected_chunk_ids": {
                    str(qi_idx): [handle.chunks[c].chunk_id for c in cids[:effective_top_k]]
                    for qi_idx, cids in quota_selected.items()
                },
            },
            "results": results,
            "latency_ms": round(elapsed_ms, 2),
        }

    # ------------------------------------------------------------------
    # JEV-1.14.0 Section Scoring
    # ------------------------------------------------------------------

    def jev_score_sections(self, params: dict[str, Any]) -> dict[str, Any]:
        query = str(params.get("query") or "").strip()
        sections = list(params.get("sections") or [])
        if not query:
            raise ValueError("jev_score_sections requires a non-empty 'query'")
        if not sections:
            return {"results": [], "mode": "empty"}

        threshold_promote = float(params.get("threshold_promote", 0.35))
        threshold_demote = float(params.get("threshold_demote", 0.12))
        mock_scores = params.get("mock_scores")
        use_mock = isinstance(mock_scores, dict) or os.environ.get("AR_M3_MOCK_JEV") == "1"

        def classify(score: float) -> str:
            if score >= threshold_promote:
                return "PROMOTE"
            if score < threshold_demote:
                return "DEMOTE"
            return "KEEP"

        if use_mock:
            q_toks = set(sag2_v1.tokens(query))
            scored: list[dict[str, Any]] = []
            for idx, sec in enumerate(sections):
                sec_id = str(sec.get("id") or sec.get("chunk_id") or f"sec_{idx}")
                if isinstance(mock_scores, dict) and sec_id in mock_scores:
                    sc = float(mock_scores[sec_id])
                else:
                    body = (
                        f"{sec.get('title', '')} {sec.get('heading_path', '')} "
                        f"{sec.get('text', '')}"
                    )
                    s_toks = set(sag2_v1.tokens(body))
                    overlap = len(q_toks & s_toks) / max(1, len(q_toks))
                    sc = min(0.99, max(0.01, overlap))
                scored.append(
                    {
                        "id": sec_id,
                        "jev_score": round(sc, 6),
                        "action": classify(sc),
                        "status": "judged",
                    }
                )
            scored.sort(key=lambda item: (-item["jev_score"], item["id"]))
            return {
                "mode": "mock",
                "threshold_promote": threshold_promote,
                "threshold_demote": threshold_demote,
                "results": scored,
            }

        candidates: list[JudgeCandidate] = []
        id_order: list[str] = []
        for idx, sec in enumerate(sections):
            sec_id = str(sec.get("id") or sec.get("chunk_id") or f"sec_{idx}")
            heading_str = str(sec.get("heading_path") or sec.get("title") or "")
            heading_parts = [p.strip() for p in heading_str.split(">") if p.strip()]
            candidates.append(
                JudgeCandidate(
                    chunk_id=sec_id,
                    title=str(sec.get("title") or ""),
                    heading_path=heading_parts,
                    body=str(sec.get("text") or ""),
                )
            )
            id_order.append(sec_id)

        evidence_candidates: list[JudgeCandidate] = []
        for idx, ev in enumerate(list(params.get("evidence") or [])):
            if not isinstance(ev, dict):
                continue
            ev_id = str(ev.get("id") or ev.get("chunk_id") or f"ev_{idx}")
            ev_heading_str = str(ev.get("heading_path") or ev.get("title") or "")
            ev_heading_parts = [p.strip() for p in ev_heading_str.split(">") if p.strip()]
            evidence_candidates.append(
                JudgeCandidate(
                    chunk_id=ev_id,
                    title=str(ev.get("title") or ""),
                    heading_path=ev_heading_parts,
                    body=str(ev.get("text") or ""),
                )
            )

        raw_rules = params.get("rules")
        if isinstance(raw_rules, dict) and raw_rules.get("criterion"):
            rules_obj = JudgeRules(
                version=str(raw_rules.get("version") or SAG2_JEV_RULES.version),
                criterion=str(raw_rules["criterion"]),
                criteria_true=str(raw_rules.get("criteria_true") or SAG2_JEV_RULES.criteria_true),
                criteria_false=str(
                    raw_rules.get("criteria_false") or SAG2_JEV_RULES.criteria_false
                ),
            )
        else:
            rules_obj = DEFAULT_JEV_RULES

        req = JudgeRequest(
            meta=RequestMeta(
                request_id=f"jev_{int(time.time() * 1000)}",
                corpus_id=str(params.get("corpus_version") or "m3_jev"),
            ),
            question=query,
            candidates=candidates,
            evidence=evidence_candidates,
            rules=rules_obj,
        )
        with self._maybe_redirect_stdout():
            env = run_jev_judge(req, settings=self.settings)

        if not env.ok or env.data is None:
            err_msg = env.error.message if env.error else "Unknown JEV judge failure"
            raise RuntimeError(f"JEV scoring failed: {err_msg}")

        by_id = {j.chunk_id: j for j in env.data.judgments}
        results: list[dict[str, Any]] = []
        for sec_id in id_order:
            j = by_id.get(sec_id)
            if j is None or j.status != "judged" or j.score is None:
                results.append(
                    {
                        "id": sec_id,
                        "jev_score": 0.0,
                        "action": "KEEP",
                        "status": "failed",
                        "error_reason": j.error_reason if j else "missing judgment",
                    }
                )
            else:
                sc = float(j.score)
                results.append(
                    {
                        "id": sec_id,
                        "jev_score": round(sc, 6),
                        "action": classify(sc),
                        "status": "judged",
                        "model_id": j.model_id,
                    }
                )
        results.sort(key=lambda item: (-item["jev_score"], item["id"]))
        return {
            "mode": "live",
            "threshold_promote": threshold_promote,
            "threshold_demote": threshold_demote,
            "results": results,
        }

    # ------------------------------------------------------------------
    # Neural Sparse Encoding
    # ------------------------------------------------------------------

    def encode_neural_sparse(self, params: dict[str, Any]) -> dict[str, Any]:
        texts = [str(t) for t in (params.get("texts") or [])]
        mode = str(params.get("mode") or "query")
        if mode not in {"query", "document"}:
            raise ValueError(f"Unsupported encode_neural_sparse mode: {mode!r}")
        top_k_terms = int(params.get("top_k_terms", 256))
        max_length = int(params.get("max_length", 512))

        encoder = self._get_sparse_encoder()
        with self._sparse_lock:
            if mode == "query":
                vectors = [
                    {str(k): v for k, v in encoder.encode_query_dict(t).items()}
                    for t in texts
                ]
            else:
                raw_vecs = encoder.encode_documents_batch(
                    texts,
                    top_k_terms=top_k_terms,
                    max_length=max_length,
                )
                vectors = [{str(k): v for k, v in vec.items()} for vec in raw_vecs]

        return {
            "mode": mode,
            "model_ref": encoder.model_ref,
            "device": self._sparse_device,
            "vectors": vectors,
        }

    # ------------------------------------------------------------------
    # Entity Mention Extraction (+ Optional SQLite Persistence)
    # ------------------------------------------------------------------

    def _extract_entities_from_text(self, text: str) -> list[dict[str, Any]]:
        mentions: list[dict[str, Any]] = []
        seen_spans: set[tuple[int, int, str]] = set()
        raw_bytes = text.encode("utf-8")

        def to_byte_offset(char_pos: int) -> int:
            return len(text[:char_pos].encode("utf-8"))

        # 1. Packaged regex/canonical entity patterns
        sch = self._get_entity_schema()
        if sch is not None:
            for hit in entity_patterns.scan(text, sch):
                b_start = to_byte_offset(hit.start)
                b_end = to_byte_offset(hit.end)
                key = (b_start, b_end, hit.surface)
                if key in seen_spans or b_end > len(raw_bytes):
                    continue
                seen_spans.add(key)
                mentions.append(
                    {
                        "entity_text": hit.surface,
                        "entity_label": hit.type or "PATTERN_ENTITY",
                        "start_byte": b_start,
                        "end_byte": b_end,
                        "confidence": 0.92,
                        "source_engine": f"pattern:{hit.pattern}",
                    }
                )

        # 2. Proper-noun multi-word capitalized phrases for multi-hop bridge linking
        for match in _CAPITALIZED_ENTITY_RE.finditer(text):
            surface = match.group(0).strip()
            if len(surface) < 3 or surface.lower() in {
                "the",
                "this",
                "that",
                "these",
                "those",
                "when",
                "where",
                "what",
                "which",
            }:
                continue
            b_start = to_byte_offset(match.start())
            b_end = to_byte_offset(match.end())
            key = (b_start, b_end, surface)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            mentions.append(
                {
                    "entity_text": surface,
                    "entity_label": "PROPER_ENTITY",
                    "start_byte": b_start,
                    "end_byte": b_end,
                    "confidence": 0.78,
                    "source_engine": "deterministic_proper_noun",
                }
            )

        mentions.sort(key=lambda m: (m["start_byte"], -m["end_byte"]))
        return mentions[:64]

    def extract_entities(self, params: dict[str, Any]) -> dict[str, Any]:
        mode = str(params.get("mode") or "patterns")
        if mode not in {"patterns", "auto", "gliner"}:
            raise ValueError(f"Unsupported extract_entities mode: {mode!r}")

        if mode == "gliner" and not self.settings.effective_gliner_dir:
            raise FileNotFoundError(
                "GLiNER model directory unavailable; set AR_GLINER_MODEL_DIR or mount gliner2_test"
            )

        text = params.get("text")
        doc_id = str(params.get("doc_id") or "")
        chunk_id = str(params.get("chunk_id") or "")
        handle: SnapshotHandle | None = None
        if params.get("snapshot_dir") or self.active_snapshot_key:
            handle = self._resolve_snapshot(params)
            if text is None and chunk_id and chunk_id in handle.chunk_id_to_ord:
                meta = handle.chunks[handle.chunk_id_to_ord[chunk_id]]
                doc_id = doc_id or meta.doc_id
                text = handle.read_chunk_text(meta)

        text_str = str(text or "")
        mentions = self._extract_entities_from_text(text_str)
        persisted = 0

        should_persist = (
            bool(params.get("persist_to_sqlite", False))
            and handle is not None
            and bool(mentions)
            and bool(doc_id)
            and bool(chunk_id)
        )
        if should_persist:
            w_conn = sqlite3.connect(str(handle.sqlite_path), timeout=30.0)
            try:
                w_conn.execute("BEGIN")
                for m in mentions:
                    w_conn.execute(
                        """
                        INSERT INTO entity_mentions (
                            corpus_version, doc_id, chunk_id, entity_text, entity_label,
                            start_byte, end_byte, confidence, source_engine
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            handle.corpus_version,
                            doc_id,
                            chunk_id,
                            m["entity_text"],
                            m["entity_label"],
                            m["start_byte"],
                            m["end_byte"],
                            m["confidence"],
                            m["source_engine"],
                        ),
                    )
                w_conn.commit()
                persisted = len(mentions)
            except Exception:
                w_conn.rollback()
                raise
            finally:
                w_conn.close()

        return {
            "mode": mode,
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "mentions": mentions,
            "persisted_count": persisted,
        }

    # ------------------------------------------------------------------
    # Slot Graph Validation (adapts to strategy.decompose.validate_graph)
    # ------------------------------------------------------------------

    _LEADING_STARTER_RE = re.compile(
        r"^\s*(?:What|Who|Where|When|Which|Why|How|Whose|Whom|Is|Are|Was|Were|Did|Does|Do|"
        r"Can|Could|Should|Would|Find|Identify|Determine|Locate|Check|Verify|List|Compare|"
        r"Extract|Search|Resolve|Confirm|Calculate|Count|Name)\b\s*",
        re.ASCII,
    )

    def validate_slot_graph(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate a ``SlotGraphNode[]`` plan against DAG, provenance, and status bounds."""
        question_raw = params.get("question")
        question = str(question_raw).strip() if isinstance(question_raw, str) else ""
        evidence_context_raw = params.get("evidence_context")
        evidence_context = (
            str(evidence_context_raw).strip() if isinstance(evidence_context_raw, str) else ""
        )
        raw_slots = params.get("slots")

        errors: set[str] = set()
        if not question:
            errors.add("empty_question")
        if not isinstance(raw_slots, list) or not (1 <= len(raw_slots) <= 6):
            errors.add("slot_count")
            return {
                "valid": False,
                "errors": sorted(errors),
                "ready_slot_ids": [],
            }

        valid_statuses = {"pending", "active", "resolved", "blocked"}
        valid_target_types = {"entity", "location", "reason", "event", "number", "yes_no"}
        slot_id_re = re.compile(r"^\??[A-Za-z][A-Za-z0-9_-]*$")
        brace_ref_re = re.compile(r"\{([A-Za-z0-9_?-]+)\}")

        parsed_slots: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw in raw_slots:
            if not isinstance(raw, dict):
                errors.add("invalid_slot")
                continue
            sid = str(raw.get("slot_id") or "").strip()
            if not sid or slot_id_re.fullmatch(sid) is None:
                errors.add("slot_id")
            if sid in seen_ids:
                errors.add("duplicate_slot")
            seen_ids.add(sid)

            status = raw.get("status")
            if not isinstance(status, str) or status not in valid_statuses:
                errors.add("invalid_status")

            q_template = str(raw.get("question_template") or "").strip()
            if not q_template:
                errors.add("description")

            sf_raw = raw.get("surface_form")
            surface_form: str | None = None
            if sf_raw is not None:
                if not isinstance(sf_raw, str) or not sf_raw.strip():
                    errors.add("surface_form")
                else:
                    surface_form = sf_raw.strip()

            exp_raw = raw.get("expected_type")
            expected_type = "entity"
            if exp_raw is not None:
                if not isinstance(exp_raw, str) or not exp_raw.strip():
                    errors.add("expected_type")
                else:
                    cand_type = exp_raw.strip()
                    if cand_type in valid_target_types:
                        expected_type = cand_type

            res_raw = raw.get("resolved_entity")
            resolved_entity: str | None = None
            if isinstance(res_raw, str) and res_raw.strip():
                resolved_entity = res_raw.strip()

            deps_raw = [] if raw.get("depends_on") is None else raw.get("depends_on")
            if not isinstance(deps_raw, list) or any(not isinstance(d, str) for d in deps_raw):
                errors.add("invalid_depends_on")
                depends_on: list[str] = []
            else:
                depends_on = [d.strip() for d in deps_raw]
                if len(set(depends_on)) != len(depends_on):
                    errors.add("duplicate_dependency")

            parsed_slots.append(
                {
                    "slot_id": sid,
                    "surface_form": surface_form,
                    "question_template": q_template,
                    "depends_on": depends_on,
                    "expected_type": expected_type,
                    "resolved_entity": resolved_entity,
                    "status": status if isinstance(status, str) else "pending",
                }
            )

        ids = [s["slot_id"] for s in parsed_slots]
        mapping = {s["slot_id"]: s for s in parsed_slots}

        def _ancestors(sid: str, path: frozenset[str] = frozenset()) -> set[str]:
            if sid in path:
                errors.add("cycle")
                return set()
            entry = mapping.get(sid)
            if entry is None:
                return set()
            res: set[str] = set()
            for dep in entry["depends_on"]:
                res.add(dep)
                res.update(_ancestors(dep, path | {sid}))
            return res

        for idx, slot in enumerate(parsed_slots):
            sid = slot["slot_id"]
            deps = slot["depends_on"]
            if any(dep not in mapping for dep in deps):
                errors.add("unknown_dependency")
            if any(dep in mapping and dep not in ids[:idx] for dep in deps):
                errors.add("forward_reference")

            parents = _ancestors(sid) - {sid}
            sources: list[str] = [question] if question else []
            if evidence_context:
                sources.append(evidence_context)
            for anc_slot in parsed_slots[:idx]:
                if anc_slot["slot_id"] in parents:
                    if anc_slot["resolved_entity"]:
                        sources.append(anc_slot["resolved_entity"])
                    if anc_slot["surface_form"]:
                        sources.append(anc_slot["surface_form"])
                    if anc_slot["question_template"]:
                        sources.append(anc_slot["question_template"])

            dep_bare = {d.lstrip("?") for d in deps}
            dep_q = {d if d.startswith("?") else f"?{d}" for d in deps}
            q_tmpl = slot["question_template"]

            if set(decompose.REF.findall(q_tmpl)) - dep_q:
                errors.add("unbound_reference")
            for b_ref in brace_ref_re.findall(q_tmpl):
                if b_ref not in deps and b_ref.lstrip("?") not in dep_bare:
                    errors.add("unbound_reference")

            # Strip declared dependency placeholders before checking lexical provenance
            cleaned_tmpl = decompose.REF.sub(" ", q_tmpl)
            cleaned_tmpl = brace_ref_re.sub(
                lambda m, deps=deps, dep_bare=dep_bare: (
                    " "
                    if (m.group(1) in deps or m.group(1).lstrip("?") in dep_bare)
                    else m.group(0)
                ),
                cleaned_tmpl,
            )

            sf = slot["surface_form"]
            if sf is not None and question:
                stripped_sf = self._LEADING_STARTER_RE.sub("", sf)
                if sf not in question and not decompose._sourced(sf, sources):
                    sf_phrases = [m.group() for m in decompose.CAPITAL.finditer(stripped_sf)]
                    sf_phrases.extend(
                        next(g for g in m.groups() if g is not None)
                        for m in decompose.QUOTED.finditer(stripped_sf)
                    )
                    if any(not decompose._sourced(ph, sources) for ph in sf_phrases):
                        errors.add("provenance")

            if question and cleaned_tmpl.strip():
                has_cjk_in_sources = any(decompose.CJK.search(s) for s in sources)
                if (
                    not decompose.CJK.search(question)
                    and decompose.CJK.search(cleaned_tmpl)
                    and not has_cjk_in_sources
                ):
                    errors.add("language")
                if decompose.CJK.search(question) and not decompose.CJK.search(cleaned_tmpl):
                    errors.add("language")
                stripped_tmpl = self._LEADING_STARTER_RE.sub("", cleaned_tmpl)
                phrases = [m.group() for m in decompose.CAPITAL.finditer(stripped_tmpl)]
                phrases.extend(
                    next(g for g in m.groups() if g is not None)
                    for m in decompose.QUOTED.finditer(stripped_tmpl)
                )
                for phrase in phrases:
                    if not decompose._sourced(phrase, sources):
                        errors.add("provenance")

        # Cross-verify 1..4 slot DAGs via canonical decompose.validate_graph (structural only)
        if (
            question
            and 1 <= len(parsed_slots) <= 4
            and "slot_id" not in errors
            and "duplicate_slot" not in errors
        ):
            norm_id_map: dict[str, str] = {}
            for slot in parsed_slots:
                bare = slot["slot_id"].lstrip("?").replace("-", "_")
                norm_id_map[slot["slot_id"]] = f"?{bare}"
            if len(set(norm_id_map.values())) == len(parsed_slots):
                adapted_slots: list[decompose.Slot] = []
                for slot in parsed_slots:
                    norm_sid = norm_id_map[slot["slot_id"]]
                    norm_deps = [
                        norm_id_map.get(d, f"?{d.lstrip('?')}") for d in slot["depends_on"]
                    ]
                    desc = brace_ref_re.sub(
                        lambda m, deps=slot["depends_on"]: (
                            norm_id_map.get(m.group(1), f"?{m.group(1).lstrip('?')}")
                            if (
                                m.group(1) in deps
                                or m.group(1).lstrip("?") in {d.lstrip("?") for d in deps}
                            )
                            else m.group(0)
                        ),
                        slot["question_template"],
                    )
                    for ref_tok in decompose.REF.findall(desc):
                        if ref_tok in norm_id_map:
                            desc = desc.replace(ref_tok, norm_id_map[ref_tok])
                    sf = slot["surface_form"]
                    spans = (
                        [question, sf] if (sf and sf in question and sf != question) else [question]
                    )
                    adapted_slots.append(
                        decompose.Slot(
                            slot_id=norm_sid,
                            target_type=slot["expected_type"],
                            description=desc or "empty",
                            depends_on=norm_deps,
                            question_spans=spans,
                        )
                    )
                adapted_graph = decompose.SlotGraph(
                    action="single_slot" if len(adapted_slots) == 1 else "decompose",
                    slots=adapted_slots,
                    terminal_slot=adapted_slots[-1].slot_id,
                )
                for dec_err in decompose.validate_graph(question, adapted_graph):
                    if dec_err in {"terminal_slot", "provenance", "language"}:
                        continue
                    errors.add(dec_err)

        is_valid = len(errors) == 0
        ready_slot_ids: list[str] = []
        active_slot_id: str | None = None
        if is_valid:
            ready_slot_ids = [
                slot["slot_id"]
                for slot in parsed_slots
                if slot["status"] in {"pending", "active"}
                and all(mapping[dep]["status"] == "resolved" for dep in slot["depends_on"])
            ]
            active_slots = [slot["slot_id"] for slot in parsed_slots if slot["status"] == "active"]
            ready_active = [sid for sid in active_slots if sid in ready_slot_ids]
            if ready_active:
                active_slot_id = ready_active[0]
            elif active_slots:
                active_slot_id = active_slots[0]
            elif ready_slot_ids:
                active_slot_id = ready_slot_ids[0]

        response: dict[str, Any] = {
            "valid": is_valid,
            "errors": sorted(errors),
            "ready_slot_ids": ready_slot_ids,
        }
        if active_slot_id is not None and active_slot_id != "":
            response["active_slot_id"] = active_slot_id
        return response

    # ------------------------------------------------------------------
    # RPC Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        req_id = str(request.get("request_id") or "unknown")
        if request.get("rpc_version") != RPC_VERSION:
            return {
                "rpc_version": RPC_VERSION,
                "request_id": req_id,
                "ok": False,
                "error": {
                    "code": "INVALID_RPC_VERSION",
                    "message": (
                        f"Expected rpc_version={RPC_VERSION!r}, "
                        f"got {request.get('rpc_version')!r}"
                    ),
                },
                "timing_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }

        method = request.get("method")
        if method not in VALID_METHODS:
            return {
                "rpc_version": RPC_VERSION,
                "request_id": req_id,
                "ok": False,
                "error": {
                    "code": "UNKNOWN_METHOD",
                    "message": f"Unknown RPC method: {method!r}",
                },
                "timing_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }

        params = request.get("params")
        if not isinstance(params, dict):
            return {
                "rpc_version": RPC_VERSION,
                "request_id": req_id,
                "ok": False,
                "error": {
                    "code": "INVALID_PARAMS",
                    "message": "'params' must be a JSON object",
                },
                "timing_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }

        try:
            with self._maybe_redirect_stdout():
                if method == "ping":
                    with self._snapshot_lock:
                        loaded_snaps = list(self.snapshots.keys())
                    result: Any = {
                        "status": "ok",
                        "pid": os.getpid(),
                        "rpc_version": RPC_VERSION,
                        "loaded_snapshots": loaded_snaps,
                        "sparse_model_loaded": self._sparse_encoder is not None,
                        "rg_executable": RG_EXECUTABLE,
                    }
                elif method == "open_snapshot":
                    result = self.open_snapshot(params)
                elif method == "multi_condition_search":
                    result = self.multi_condition_search(params)
                elif method == "jev_score_sections":
                    result = self.jev_score_sections(params)
                elif method == "encode_neural_sparse":
                    result = self.encode_neural_sparse(params)
                elif method == "validate_slot_graph":
                    result = self.validate_slot_graph(params)
                else:  # extract_entities
                    result = self.extract_entities(params)
            return {
                "rpc_version": RPC_VERSION,
                "request_id": req_id,
                "ok": True,
                "result": result,
                "timing_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }
        except Exception as exc:
            return {
                "rpc_version": RPC_VERSION,
                "request_id": req_id,
                "ok": False,
                "error": {
                    "code": type(exc).__name__,
                    "message": str(exc),
                },
                "timing_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }


def serve_stdio(
    in_stream: Any | None = None,
    out_stream: Any | None = None,
    *,
    state: M3DaemonState | None = None,
    max_workers: int | None = None,
) -> int:
    """Serve line-delimited JSON-RPC v1.5.0 requests concurrently until EOF."""
    proto_out = out_stream or sys.stdout
    proto_in = in_stream or sys.stdin
    daemon = state or M3DaemonState()
    if max_workers is None:
        raw_workers = os.environ.get("AR_DAEMON_MAX_WORKERS", "4").strip()
        try:
            eff_workers = max(1, min(16, int(raw_workers)))
        except ValueError:
            eff_workers = 4
    else:
        eff_workers = max(1, min(16, int(max_workers)))

    if eff_workers <= 1:
        try:
            while True:
                raw_line = proto_in.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    if not isinstance(req, dict):
                        raise ValueError("RPC request line must decode to a JSON object")
                    resp = daemon.dispatch(req)
                except Exception as exc:
                    resp = {
                        "rpc_version": RPC_VERSION,
                        "request_id": "parse_error",
                        "ok": False,
                        "error": {
                            "code": "INVALID_JSON",
                            "message": str(exc),
                        },
                        "timing_ms": 0.0,
                    }
                proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                proto_out.flush()
        finally:
            daemon.close()
        return 0

    write_lock = threading.Lock()
    in_flight = threading.Semaphore(eff_workers * 2)
    prev_concurrent = daemon._concurrent_mode
    daemon._concurrent_mode = True
    redirect_cm: contextlib.AbstractContextManager[Any] = (
        contextlib.redirect_stdout(sys.stderr)
        if proto_out is not sys.stdout and sys.stdout is not sys.stderr
        else contextlib.nullcontext()
    )

    def _write_resp(resp: dict[str, Any]) -> None:
        line_out = json.dumps(resp, ensure_ascii=False) + "\n"
        with write_lock:
            proto_out.write(line_out)
            proto_out.flush()

    def _run_request(req: dict[str, Any]) -> None:
        try:
            resp = daemon.dispatch(req)
        except Exception as exc:
            resp = {
                "rpc_version": RPC_VERSION,
                "request_id": str(req.get("request_id") or "unknown"),
                "ok": False,
                "error": {
                    "code": type(exc).__name__,
                    "message": str(exc),
                },
                "timing_ms": 0.0,
            }
        finally:
            in_flight.release()
        _write_resp(resp)

    try:
        with redirect_cm:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=eff_workers, thread_name_prefix="m3-rpc"
            ) as executor:
                pending: set[concurrent.futures.Future[None]] = set()
                while True:
                    raw_line = proto_in.readline()
                    if not raw_line:
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        req = json.loads(line)
                        if not isinstance(req, dict):
                            raise ValueError("RPC request line must decode to a JSON object")
                    except Exception as exc:
                        _write_resp(
                            {
                                "rpc_version": RPC_VERSION,
                                "request_id": "parse_error",
                                "ok": False,
                                "error": {
                                    "code": "INVALID_JSON",
                                    "message": str(exc),
                                },
                                "timing_ms": 0.0,
                            }
                        )
                        continue

                    # Serialize open_snapshot against surrounding requests so initial loads settle cleanly.
                    if req.get("method") == "open_snapshot":
                        for fut in list(pending):
                            fut.result()
                        pending.clear()
                        resp = daemon.dispatch(req)
                        _write_resp(resp)
                        continue

                    pending = {f for f in pending if not f.done()}
                    in_flight.acquire()
                    try:
                        fut = executor.submit(_run_request, req)
                        pending.add(fut)
                    except Exception:
                        in_flight.release()
                        raise
                executor.shutdown(wait=True)
    finally:
        daemon._concurrent_mode = prev_concurrent
        daemon.close()
    return 0


def main() -> int:
    # Reserve the original stdout pipe strictly for JSON-RPC frames.
    proto_out = sys.stdout
    sys.stdout = sys.stderr
    return serve_stdio(sys.stdin, proto_out)


if __name__ == "__main__":
    raise SystemExit(main())


SearchDaemonState = M3DaemonState
