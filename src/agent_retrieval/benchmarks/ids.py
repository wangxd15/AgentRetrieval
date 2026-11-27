"""ID pure functions (data-adapter SPEC section 2.1) and the collision-aware dedup helper."""

import hashlib

from agent_retrieval.benchmarks.errors import AdapterError


def passage_string(title: str, text: str) -> str:
    """SAG2's passage identity string: the stripped title, one LF, the untouched text."""
    return f"{title.strip()}\n{text}"


def content_digest(s: str) -> str:
    """Full sha256 of the UTF-8 bytes, 64 lowercase hex characters."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def content_id(s: str) -> str:
    """The 16-character id: first 16 hex characters of the digest."""
    return content_digest(s)[:16]


def register_passage(seen: dict[str, str], s: str, *, record: int) -> tuple[str, bool]:
    """Look up ``s`` in the dedup table ``seen`` (content_id -> content_digest).

    Returns ``(content_id, is_new)``. The same id with the same digest is an exact duplicate
    (``is_new`` False). The same id with a different digest is a collision and fails the ingest.
    """
    digest = content_digest(s)
    cid = digest[:16]
    known = seen.get(cid)
    if known is None:
        seen[cid] = digest
        return cid, True
    if known != digest:
        raise AdapterError(
            "id_collision",
            f"record {record}: two different passages share content_id {cid}",
            record=record,
            content_id=cid,
        )
    return cid, False
