"""Canonical 10-key Metadata Schema, Partition Identity Alias Map, and Badge Formatter.

Provides deterministic, zero-LLM structured metadata extraction and normalization across
heterogeneous enterprise and memory benchmarks (`locomo`, `longmemeval_v1`, `memoryagentbench`,
`herb`, `wixqa`, `qasper`, and derived `wiki_card` pages).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Final

CANONICAL_SOURCE_TYPES: Final[tuple[str, ...]] = (
    "slack",
    "email",
    "pr_issue",
    "meeting",
    "agent_session",
    "doc",
    "kb_article",
    "wiki_card",
)

CANONICAL_STATUSES: Final[tuple[str, ...]] = (
    "open",
    "merged",
    "closed",
    "draft",
    "resolved",
    "superseded",
    "active",
    "unknown",
)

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

_ISO_YMD_RE: Final = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_DMY_MONTH_RE: Final = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r"),?\s+(\d{4})\b", re.IGNORECASE
)
_MONTH_DY_RE: Final = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.IGNORECASE
)
_MONTH_Y_RE: Final = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.IGNORECASE)
_YM_RE: Final = re.compile(r"\b(\d{4})-(\d{2})\b")
_COMPACT_YMD_RE: Final = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)")

_EID_WITH_NAME_RE: Final = re.compile(r"\b(eid_[0-9a-z_-]+)\s*\(([^,)\n]{2,64})", re.IGNORECASE)
_HEADER_AUTHOR_RE: Final = re.compile(
    r"(?im)^(?:author|from|sender|assignee|owner|created\s+by|speaker)\s*:\s*([^\n|<]{2,80})"
)
_AT_HANDLE_RE: Final = re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_.-]{2,40})")
_SPEAKERS_HEADER_RE: Final = re.compile(r"(?im)^speakers?\s*:\s*([^\n|]+)")
_TURN_SPEAKER_RE: Final = re.compile(r"(?m)^(?:\[D\d+:\d+\]\s+)?\[([^\|\]]{1,40})\s*\|")
_DIALOGUE_NAME_RE: Final = re.compile(
    r"(?m)^(?!L\d+:)([A-Z][A-Za-z0-9_.-]{1,24}(?:\s+[A-Z][A-Za-z0-9_.-]{1,24})?)\s*:\s+\S"
)
_SLACK_POSTER_RE: Final = re.compile(
    r"(?im)(?:posted\s+by\s+@?([A-Za-z0-9_ .-]{2,36})|^from\s*:\s*@?([A-Za-z0-9_ .-]{2,36}))"
)
_ACTOR_STOPWORDS: Final = frozenset(
    {
        "unknown",
        "none",
        "n/a",
        "document",
        "system",
        "user",
        "assistant",
        "you",
        "me",
        "him",
        "her",
        "them",
        "us",
        "it",
        "that",
        "this",
        "the",
        "a",
        "an",
        "yesterday",
        "today",
        "tomorrow",
    }
)

_PR_REF_RE: Final = re.compile(r"(?:\bPR\s*#\s*|/pull/)(\d{1,7})\b", re.IGNORECASE)
_ISSUE_REF_RE: Final = re.compile(r"(?:\b(?:issue|bug)\s*#\s*|/issues/)(\d{1,7})\b", re.IGNORECASE)
_TICKET_REF_RE: Final = re.compile(r"\b([A-Z]{2,8}-\d{1,7})\b")
_CONTAINER_BRACKET_RE: Final = re.compile(r"^\[[^\|\]]+\|\s*([^\]]+)\]\s*(.*)$")
_RESOLVED_PARTICIPANTS_LINE_RE: Final = re.compile(r"(?im)^-\s*Resolved\s+Participants\s*:\s*(.+)$")
_PR_BY_EID_RE: Final = re.compile(r"\bby\s+(eid_[0-9a-z_-]+)\b", re.IGNORECASE)
_BODY_CREATED_ISO_RE: Final = re.compile(
    r"(?:\bcreated\s*=\s*|\()(\d{4}-\d{2}-\d{2})(?:T\d{2}:\d{2}|\b)"
)
_MEETING_ATTENDEES_LINE_RE: Final = re.compile(r"(?m)^Attendees\s*\n([^\n]+)")


def parse_created_date(raw_expr: str) -> str:
    """Parse common ISO, natural English, or compact YYYYMMDD date strings to `YYYY-MM-DD`."""
    s = (raw_expr or "").strip()
    if not s or s == "0000-00-00":
        return ""

    if m := _ISO_YMD_RE.search(s):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1970 <= y <= 2099 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _DMY_MONTH_RE.search(s):
        d = int(m.group(1))
        mo = _MONTHS[m.group(2).lower()]
        y = int(m.group(3))
        if 1970 <= y <= 2099 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _MONTH_DY_RE.search(s):
        mo = _MONTHS[m.group(1).lower()]
        d = int(m.group(2))
        y = int(m.group(3))
        if 1970 <= y <= 2099 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"

    if m := _MONTH_Y_RE.search(s):
        mo = _MONTHS[m.group(1).lower()]
        y = int(m.group(2))
        if 1970 <= y <= 2099:
            return f"{y:04d}-{mo:02d}-01"

    if m := _YM_RE.search(s):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1970 <= y <= 2099 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-01"

    if m := _COMPACT_YMD_RE.search(s):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= y <= 2099 and 1 <= mo <= 12 and 1 <= d <= 31:
            try:
                datetime(y, mo, d)
                return f"{y:04d}-{mo:02d}-{d:02d}"
            except ValueError:
                pass

    return ""


_SYNTHETIC_ACTOR_PREFIXES: Final[tuple[str, ...]] = (
    "chronological context",
    "prev session",
    "next session",
    "navigation lead",
    "shared image",
    "photo",
    "image",
    "attachment",
    "session ",
    "date",
    "turn ",
    "step ",
    "unknown",
    "none",
    "n/a",
    "document",
    "system",
    "user",
    "assistant",
)


def _clean_actor_token(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().lstrip("@")).strip(" ,;:|[]()\"'")
    if not s or len(s) > 36 or len(s.split()) > 4:
        return ""
    if ":" in s or "=" in s or any(ch in s for ch in (".", "?", "!", ",")):
        return ""
    low = s.lower()
    if not low.startswith("eid_") and s[0].islower():
        return ""
    if (
        low in _ACTOR_STOPWORDS
        or low in _SYNTHETIC_ACTOR_PREFIXES
        or any(low.startswith(p) for p in _SYNTHETIC_ACTOR_PREFIXES)
    ):
        return ""
    return s


def _canonicalize_actor(raw: str, alias_map: dict[str, str] | None = None) -> str:
    raw_s = raw.strip()
    if not raw_s:
        return ""
    if m_eid := _EID_WITH_NAME_RE.search(raw_s):
        eid = m_eid.group(1).strip().lower()
        inner = _clean_actor_token(m_eid.group(2))
        if alias_map and eid in alias_map:
            return alias_map[eid]
        if inner:
            return inner
    raw_low = raw_s.lower()
    stripped_low = raw_low.lstrip("@").strip(" ,;:|[]()\"'")
    if alias_map:
        for key in (raw_low, stripped_low, f"@{stripped_low}", stripped_low.replace(" ", "")):
            if key in alias_map:
                return alias_map[key]
    return _clean_actor_token(raw_s)


def build_partition_identity_alias_map(docs: list[dict[str, Any]]) -> dict[str, str]:
    """Build deterministic lowercase-alias -> canonical name map within a partition."""
    alias_map: dict[str, str] = {}
    canonical_names: list[str] = []

    def _register(alias: str, canonical: str) -> None:
        c = _clean_actor_token(canonical)
        a = alias.strip().lower()
        if not c or not a:
            return
        alias_map.setdefault(a, c)
        if not a.startswith("@"):
            alias_map.setdefault(f"@{a}", c)
        alias_map.setdefault(c.lower(), c)

    for doc in docs:
        meta = doc.get("native_metadata") or {}
        raw_head = str(doc.get("raw_utf8_text") or "")[:2400]
        title = str(doc.get("title") or "")
        combined = f"{title}\n{raw_head}"

        for m in _EID_WITH_NAME_RE.finditer(combined):
            eid = m.group(1).strip()
            full_name = _clean_actor_token(m.group(2))
            if full_name:
                canonical_names.append(full_name)
                _register(eid, full_name)
                _register(full_name.replace(" ", ""), full_name)
                _register(full_name.replace(" ", "."), full_name)
                _register(full_name.replace(" ", "_"), full_name)

        for field_name in ("author", "owner", "speakers", "speaker"):
            val = meta.get(field_name)
            if isinstance(val, str) and val.strip():
                for part in val.split(","):
                    cname = _clean_actor_token(part)
                    if cname:
                        canonical_names.append(cname)
                        _register(cname, cname)
            elif isinstance(val, list):
                for item in val:
                    cname = _clean_actor_token(str(item))
                    if cname:
                        canonical_names.append(cname)
                        _register(cname, cname)

        for m in _SPEAKERS_HEADER_RE.finditer(raw_head):
            for part in m.group(1).split(","):
                cname = _clean_actor_token(part)
                if cname:
                    canonical_names.append(cname)
                    _register(cname, cname)

        for m in _HEADER_AUTHOR_RE.finditer(raw_head):
            cname = _clean_actor_token(m.group(1))
            if cname and " " in cname:
                canonical_names.append(cname)
                _register(cname, cname)
                _register(cname.replace(" ", ""), cname)

    # Second pass: resolve @handles whose stripped handle matches a canonical multi-word name
    by_compact = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in canonical_names}
    for doc in docs:
        raw_head = str(doc.get("raw_utf8_text") or "")[:2400]
        for m in _AT_HANDLE_RE.finditer(raw_head):
            handle = m.group(1).strip().lower()
            compact = re.sub(r"[^a-z0-9]", "", handle)
            if compact in by_compact:
                _register(handle, by_compact[compact])

    return alias_map


def extract_ref_ids(text: str, title: str = "", doc_id: str = "") -> list[str]:
    """Deterministically extract canonical PR/Issue/Ticket reference IDs (capped at 12)."""
    combined = f"{doc_id}\n{title}\n{text[:4000]}"
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        if val not in seen and len(found) < 12:
            seen.add(val)
            found.append(val)

    for m in _PR_REF_RE.finditer(combined):
        _add(f"PR#{int(m.group(1))}")
    for m in _ISSUE_REF_RE.finditer(combined):
        _add(f"ISSUE-{int(m.group(1))}")
    for m in _TICKET_REF_RE.finditer(combined):
        tok = m.group(1).upper()
        # Avoid common non-ticket false positives such as UTF-8, ISO-8601, L1-L2, or generic HTTP codes
        prefix = tok.split("-", 1)[0]
        if prefix in {"UTF", "ISO", "SHA", "HTTP", "HTTPS", "UUID", "API", "BM"}:
            continue
        if prefix == "PR":
            _add(f"PR#{int(tok.split('-', 1)[1])}")
        else:
            _add(tok)
    return found


def _infer_source_type(doc: dict[str, Any]) -> str:
    meta = doc.get("native_metadata") or {}
    doc_id = str(doc.get("doc_id") or "")
    doc_type = str(doc.get("doc_type") or "")
    doc_kind = str(meta.get("doc_kind") or "").strip().lower()
    raw_st = str(meta.get("source_type") or "").strip().lower()
    title_low = str(doc.get("title") or "").lower()

    if doc_kind == "wiki_card" or doc_id.startswith("wiki_entity::") or doc_id.startswith("wiki_disambig::"):
        return "wiki_card"
    if raw_st in CANONICAL_SOURCE_TYPES:
        return raw_st
    if "slack" in raw_st:
        return "slack"
    if "email" in raw_st or "mail" in raw_st:
        return "email"
    if "pr" in raw_st or "pull" in raw_st or "issue" in raw_st or "github" in raw_st:
        return "pr_issue"
    if "meeting" in raw_st or "transcript" in raw_st:
        return "meeting"
    if doc_type == "AI_CONVERSATION" or "session" in raw_st or "locomo" in doc_id or "sharegpt" in doc_id:
        return "agent_session"
    if "wixqa" in doc_id or "kb" in raw_st or doc_kind in ("kb", "article", "help_article"):
        return "kb_article"
    if "slack" in title_low:
        return "slack"
    if "meeting" in title_low:
        return "meeting"
    return "doc"


def _infer_native_status(doc: dict[str, Any], source_type: str) -> str:
    meta = doc.get("native_metadata") or {}
    for k in ("native_status", "status", "state"):
        raw = str(meta.get(k) or "").strip().lower()
        if raw in CANONICAL_STATUSES:
            return raw
        if raw in ("merged", "completed", "done"):
            return "merged" if source_type == "pr_issue" else "resolved"
        if raw in ("resolved", "fixed"):
            return "resolved"
        if raw in ("closed", "rejected", "declined"):
            return "closed"
        if raw in ("superseded", "deprecated", "archived"):
            return "superseded"
        if raw in ("draft", "wip"):
            return "draft"
        if raw in ("open", "active", "in_progress"):
            return "open" if source_type == "pr_issue" else "active"

    raw_head = str(doc.get("raw_utf8_text") or "")[:4000].lower()
    if source_type == "pr_issue":
        if re.search(r"\bmerged\s*=\s*true\b|\bstatus\s*:\s*merged\b|\bpull request merged\b", raw_head):
            return "merged"
        if re.search(r"\bstate\s*=\s*closed\b|\bstatus\s*:\s*closed\b", raw_head):
            return "closed"
        if re.search(r"\bstate\s*=\s*open\b|\bstatus\s*:\s*open\b", raw_head):
            return "open"
    return "unknown"


def extract_canonical_metadata(
    doc: dict[str, Any],
    *,
    partition_key: str = "",
    scope_group: str = "",
    alias_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Deterministically normalize heterogeneous document metadata into the 10-key schema."""
    meta = doc.get("native_metadata") or {}
    doc_id = str(doc.get("doc_id") or "")
    title = str(doc.get("title") or "")
    raw_text = str(doc.get("raw_utf8_text") or "")
    raw_head = raw_text[:2400]

    eff_pk = str(meta.get("partition_key") or partition_key or "").strip()
    source_type = _infer_source_type(doc)

    # Container resolution: channel, meeting topic, sample/session container, or product
    container = str(meta.get("container") or meta.get("channel") or "").strip()
    if not container:
        if m_cb := _CONTAINER_BRACKET_RE.match(title.strip()):
            bracket_right = m_cb.group(1).strip()
            trailing = m_cb.group(2).strip()
            if source_type in ("slack", "meeting") and trailing and len(trailing) <= 64:
                container = trailing
            elif source_type == "pr_issue" and meta.get("product"):
                container = str(meta["product"]).strip()
            else:
                container = bracket_right
        elif meta.get("sample_id"):
            container = str(meta["sample_id"]).strip()
        elif meta.get("source_session_id"):
            container = str(meta["source_session_id"]).strip()
        elif meta.get("product"):
            container = str(meta["product"]).strip()
        elif meta.get("source"):
            container = str(meta["source"]).strip()

    # Sortable created_date resolution (explicit metadata/body ISO before doc_id batch date)
    created_date = ""
    body_iso = ""
    if m_biso := _BODY_CREATED_ISO_RE.search(raw_head):
        body_iso = m_biso.group(1)
    for candidate in (
        meta.get("created_date"),
        meta.get("session_date"),
        meta.get("timestamp"),
        meta.get("created_at"),
        meta.get("date"),
        body_iso,
        title,
        raw_text[:500],
        doc_id,
    ):
        if candidate:
            parsed_d = parse_created_date(str(candidate))
            if parsed_d:
                created_date = parsed_d
                break

    # Author & Owner resolution (never scan dialogue prose for prepositions like "from yesterday")
    raw_author = str(meta.get("author") or "").strip()
    if not raw_author and source_type != "agent_session":
        if m_auth := _HEADER_AUTHOR_RE.search(raw_head):
            raw_author = m_auth.group(1).strip()
        elif source_type == "pr_issue":
            if m_pr_by := _PR_BY_EID_RE.search(raw_head):
                raw_author = m_pr_by.group(1).strip()
        elif source_type in ("slack", "email"):
            if m_post := _SLACK_POSTER_RE.search(raw_head):
                raw_author = (m_post.group(1) or m_post.group(2) or "").strip()
    author = _canonicalize_actor(raw_author, alias_map)

    raw_owner = str(meta.get("owner") or meta.get("assignee") or "").strip()
    owner = _canonicalize_actor(raw_owner, alias_map) or author

    # Participants list resolution
    participants: list[str] = []
    seen_p: set[str] = set()

    def _add_actor(raw_name: str) -> None:
        canon = _canonicalize_actor(raw_name, alias_map)
        if canon and canon.lower() not in seen_p and len(participants) < 12:
            seen_p.add(canon.lower())
            participants.append(canon)

    if author:
        _add_actor(author)
    if owner:
        _add_actor(owner)

    sp_raw = meta.get("speakers")
    if isinstance(sp_raw, str):
        for part in sp_raw.split(","):
            _add_actor(part)
    elif isinstance(sp_raw, list):
        for item in sp_raw:
            _add_actor(str(item))

    if source_type != "agent_session":
        for m_rp in _RESOLVED_PARTICIPANTS_LINE_RE.finditer(raw_head):
            rp_line = m_rp.group(1)
            for m_eid in _EID_WITH_NAME_RE.finditer(rp_line):
                _add_actor(m_eid.group(2))
        if m_att := _MEETING_ATTENDEES_LINE_RE.search(raw_head):
            for part in m_att.group(1).split(","):
                _add_actor(part)

    for m in _SPEAKERS_HEADER_RE.finditer(raw_head):
        for part in m.group(1).split(","):
            _add_actor(part)

    for m in _TURN_SPEAKER_RE.finditer(raw_head):
        sp = m.group(1).strip()
        if sp.upper() not in {"USER", "ASSISTANT", "SYSTEM", "TOOL"}:
            _add_actor(sp)

    if source_type != "agent_session":
        for m in _DIALOGUE_NAME_RE.finditer(raw_head):
            _add_actor(m.group(1))

        for m in _AT_HANDLE_RE.finditer(raw_head):
            _add_actor(m.group(1))

    project_scope = str(
        meta.get("project_scope")
        or meta.get("product")
        or meta.get("sample_id")
        or meta.get("scope_group")
        or scope_group
        or ""
    ).strip()

    native_status = _infer_native_status(doc, source_type)
    ref_ids = extract_ref_ids(raw_head, title=title, doc_id=doc_id)

    return {
        "partition_key": eff_pk,
        "source_type": source_type,
        "container": container,
        "created_date": created_date,
        "author": author,
        "owner": owner,
        "participants": participants,
        "project_scope": project_scope,
        "native_status": native_status,
        "ref_ids": ref_ids,
    }


def attach_canonical_metadata(doc: dict[str, Any], canonical: dict[str, Any]) -> None:
    """Attach canonical metadata onto `doc['native_metadata']` without clobbering native keys."""
    meta = doc.setdefault("native_metadata", {})
    meta["canonical_metadata_json"] = json.dumps(canonical, ensure_ascii=False)
    if canonical.get("created_date") and not meta.get("created_date"):
        meta["created_date"] = canonical["created_date"]
    if canonical.get("source_type") and not meta.get("canonical_source_type"):
        meta["canonical_source_type"] = canonical["source_type"]
    if canonical.get("participants") and not meta.get("participants_json"):
        meta["participants_json"] = json.dumps(canonical["participants"], ensure_ascii=False)
    if canonical.get("ref_ids") and not meta.get("ref_ids_json"):
        meta["ref_ids_json"] = json.dumps(canonical["ref_ids"], ensure_ascii=False)


def format_canonical_badge(canonical: dict[str, Any], max_len: int = 120, *, doc_id: str = "") -> str:
    """Format a compact single-line badge summarizing non-empty canonical metadata fields."""
    parts: list[str] = []
    st = str(canonical.get("source_type") or "").strip()
    if st and st != "agent_session":
        parts.append(f"type={st}")
    ns = str(canonical.get("native_status") or "").strip()
    if ns and ns != "unknown":
        parts.append(f"status={ns}")
    if dt := str(canonical.get("created_date") or "").strip():
        parts.append(f"date={dt}")
    participants = [str(p).strip() for p in (canonical.get("participants") or []) if str(p).strip()]
    if participants:
        parts.append(f"actors={','.join(participants[:3])}")
    elif author := str(canonical.get("author") or "").strip():
        parts.append(f"author={author}")
    cont = str(canonical.get("container") or "").strip()
    if cont and not (st == "agent_session" and doc_id and cont in doc_id):
        parts.append(f"container={cont}")
    refs = [str(r).strip() for r in (canonical.get("ref_ids") or []) if str(r).strip()]
    if refs:
        parts.append(f"refs={','.join(refs[:2])}")
    badge = " | ".join(parts)
    if len(badge) <= max_len:
        return badge
    return badge[: max_len - 3].rstrip(" |") + "..."
