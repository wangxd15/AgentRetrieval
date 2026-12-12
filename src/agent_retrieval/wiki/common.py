"""Shared constants, lifecycle state taxonomy, regexes, and UTF-8 line/byte coordinates."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final

from agent_retrieval.config import REPO_ROOT, Settings

DEFAULT_VAR_DIR: Final = REPO_ROOT / "var"
DEFAULT_OPENAI_CHAT_URL: Final = Settings().openai_base_url.rstrip("/") + "/chat/completions"
PASS1_MODEL: Final = Settings().effective_openai_preprocess_model
PASS234_MODEL: Final = Settings().openai_model
PASS1_EFFORT: Final = "low"
PASS234_EFFORT: Final = "medium"
RETRY_BACKOFF_S: Final = (2.0, 4.0, 8.0, 15.0, 25.0, 35.0)
RETRYABLE_STATUS_CODES: Final = frozenset({429, 500, 502, 503, 504, 524, 529})

_VALID_STATES: Final = frozenset(
    {
        "CONFIRMED_FACT",
        "DECIDED",
        "COMPLETED_SUCCEEDED",
        "FAILED",
        "OPEN_TODO",
        "PROPOSAL_ONLY",
        "SUPERSEDED",
        "PROPOSED",
        "IN_PROGRESS",
        "ATTEMPT_FAILED",
        "REPEATED_FAILURE",
    }
)

_LIFECYCLE_STATE_MAP: Final[dict[str, str]] = {
    "PROPOSAL_ONLY": "PROPOSED",
    "PROPOSED": "PROPOSED",
    "OPEN_TODO": "IN_PROGRESS",
    "IN_PROGRESS": "IN_PROGRESS",
    "FAILED": "ATTEMPT_FAILED",
    "ATTEMPT_FAILED": "ATTEMPT_FAILED",
    "REPEATED_FAILURE": "REPEATED_FAILURE",
    "SUPERSEDED": "SUPERSEDED",
    "COMPLETED_SUCCEEDED": "COMPLETED_SUCCEEDED",
    "DECIDED": "DECIDED",
    "CONFIRMED_FACT": "CONFIRMED_FACT",
}

_FAILURE_STATES: Final = frozenset({"FAILED", "ATTEMPT_FAILED", "REPEATED_FAILURE"})
_DEAD_END_STATES: Final = frozenset({"FAILED", "ATTEMPT_FAILED", "REPEATED_FAILURE", "SUPERSEDED"})


def normalize_lifecycle_state(raw_state: str, *, repeated_failure_count: int = 0) -> str:
    """Normalize legacy/v1.1 state labels into canonical 6-state + confirmed taxonomy."""
    s = (raw_state or "CONFIRMED_FACT").strip().upper()
    mapped = _LIFECYCLE_STATE_MAP.get(s, s if s in _VALID_STATES else "CONFIRMED_FACT")
    if mapped in _FAILURE_STATES and repeated_failure_count >= 2:
        return "REPEATED_FAILURE"
    return mapped
_MONTHS: Final[dict[str, int]] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_GENERIC_RESOLUTION_STOPWORDS: Final = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "about",
        "wix",
        "user",
        "users",
        "site",
        "page",
        "project",
        "feature",
        "product",
        "system",
        "service",
        "issue",
        "article",
        "team",
        "app",
        "plan",
        "account",
        "data",
        "settings",
        "option",
        "options",
        "management",
        "support",
        "help",
        "guide",
        "how",
        "session",
        "meeting",
        "slack",
        "pull",
        "request",
        "thread",
    }
)
_BOILERPLATE_SKIP_LINE_RE: Final = re.compile(
    r"^(?:-\s*Product Navigation Map:|\[Chronological Context:)",
    re.IGNORECASE,
)
_H2_SPLIT_RE: Final = re.compile(r"(?m)^##\s+(.+?)\s*$")
_TURN_LINE_RE: Final = re.compile(r"^(?:\[D\d+:\d+\]\s+\[|\[(?:USER|ASSISTANT)\s*\|)")
_NUMBERED_FACT_RE: Final = re.compile(r"^(\d+)\.\s+(.+)$")
_SLUG_BAD_RE: Final = re.compile(r"[^a-z0-9]+")
_EID_MAP_RE: Final = re.compile(r"(eid_[0-9a-z_-]+)\s*\(([^,)]+)", re.IGNORECASE)
_PR_URL_NUM_RE: Final = re.compile(r"(?:PR\s*#\s*|/pull/)(\d+)", re.IGNORECASE)
_SRC_CITE_RE: Final = re.compile(
    r"\[\[source:\s*([^\]#]+)#L(\d+)-L(\d+)\s*\(bytes\s+(\d+)\.\.(\d+)\)\]\]"
)
_SHARED_MEDIA_LINE_RE: Final = re.compile(
    r"\[(?:Shared\s+Image|Image|Photo|Attachment)\s*:\s*([^\]]+)\]",
    re.IGNORECASE,
)

_ISO_YMD_RE: Final = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_DMY_MONTH_RE: Final = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r"),?\s+(\d{4})\b", re.IGNORECASE
)
_MONTH_DY_RE: Final = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.IGNORECASE
)
_MONTH_Y_RE: Final = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.IGNORECASE)
_YM_RE: Final = re.compile(r"\b(\d{4})-(\d{2})\b")
_YEAR_RE: Final = re.compile(r"\b((?:19|20)\d{2})\b")


def _slugify(text: str, max_len: int = 44) -> str:
    s = _SLUG_BAD_RE.sub("_", text.strip().lower()).strip("_")
    return (s[:max_len] or "item").strip("_")


def _norm_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", text.lower())).strip()


def _dump_jsonl_line(obj: dict[str, Any]) -> str:
    """Serialize JSONL line while escaping ECMA-262 LineTerminators for Node readline."""
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n"


def _parse_sortable_iso_date(raw_expr: str, anchor_iso: str = "") -> str:
    """Deterministically normalize diverse date hints into sortable ISO YYYY-MM-DD."""
    s = (raw_expr or "").strip()
    if not s:
        return anchor_iso or "0000-00-00"

    if m := _ISO_YMD_RE.search(s):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _DMY_MONTH_RE.search(s):
        d = int(m.group(1))
        mo = _MONTHS[m.group(2).lower()]
        y = int(m.group(3))
        if 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _MONTH_DY_RE.search(s):
        mo = _MONTHS[m.group(1).lower()]
        d = int(m.group(2))
        y = int(m.group(3))
        if 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _MONTH_Y_RE.search(s):
        mo = _MONTHS[m.group(1).lower()]
        y = int(m.group(2))
        return f"{y:04d}-{mo:02d}-01"

    if m := _YM_RE.search(s):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-01"

    # Relative hints resolved against anchor_iso if available
    if anchor_iso and re.match(r"^\d{4}-\d{2}-\d{2}$", anchor_iso):
        try:
            base = datetime.strptime(anchor_iso, "%Y-%m-%d")
            low = s.lower()
            if "yesterday" in low:
                return (base - timedelta(days=1)).strftime("%Y-%m-%d")
            if "tomorrow" in low:
                return (base + timedelta(days=1)).strftime("%Y-%m-%d")
            if "next month" in low:
                y = base.year + (1 if base.month == 12 else 0)
                mo = 1 if base.month == 12 else base.month + 1
                return f"{y:04d}-{mo:02d}-01"
            if "last month" in low:
                y = base.year - (1 if base.month == 1 else 0)
                mo = 12 if base.month == 1 else base.month - 1
                return f"{y:04d}-{mo:02d}-01"
            if "last week" in low:
                return (base - timedelta(days=7)).strftime("%Y-%m-%d")
            if "next week" in low:
                return (base + timedelta(days=7)).strftime("%Y-%m-%d")
            if "last year" in low:
                return f"{base.year - 1:04d}-01-01"
        except ValueError:
            pass

    if m := re.search(r"ep(?:isode)?[_-]?0*(\d+)", s, re.IGNORECASE):
        return f"ep-{int(m.group(1)):05d}"

    if m := _YEAR_RE.search(s):
        return f"{m.group(1)}-01-01"

    return anchor_iso or "0000-00-00"


# ---------------------------------------------------------------------------
# Exact UTF-8 Line & Byte Coordinate Index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LineByteIndex:
    """Exact 1-based line -> half-open UTF-8 byte interval [start_byte, end_byte)."""

    lines: list[str]
    line_starts: list[int]  # 1-based index; slot 0 unused
    line_ends: list[int]  # 1-based index; slot 0 unused
    total_bytes: int

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    def span_bytes(self, start_line: int, end_line: int) -> tuple[int, int]:
        if self.num_lines == 0:
            return (0, 0)
        l1 = max(1, min(int(start_line), self.num_lines))
        l2 = max(l1, min(int(end_line), self.num_lines))
        return (self.line_starts[l1], self.line_ends[l2])

    def line_for_byte(self, byte_pos: int) -> int:
        if self.num_lines == 0:
            return 1
        pos = max(0, min(int(byte_pos), max(0, self.total_bytes - 1)))
        lo, hi = 1, self.num_lines
        while lo < hi:
            mid = (lo + hi) // 2
            if pos < self.line_ends[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo


def compute_line_byte_index(raw_text: str) -> LineByteIndex:
    """Build exact 1-based UTF-8 line byte boundaries with zero find/indexOf guessing."""
    raw_bytes = raw_text.encode("utf-8")
    if not raw_text:
        return LineByteIndex(lines=[""], line_starts=[0, 0], line_ends=[0, 0], total_bytes=0)
    raw_lines_keep = raw_text.splitlines(keepends=True)
    plain_lines: list[str] = []
    starts = [0]
    ends = [0]
    offset = 0
    for ln in raw_lines_keep:
        b_len = len(ln.encode("utf-8"))
        starts.append(offset)
        offset += b_len
        ends.append(offset)
        plain_lines.append(ln.rstrip("\r\n"))
    if offset != len(raw_bytes):
        raise ValueError(f"UTF-8 byte accumulation mismatch: {offset} != {len(raw_bytes)}")
    return LineByteIndex(
        lines=plain_lines,
        line_starts=starts,
        line_ends=ends,
        total_bytes=offset,
    )


