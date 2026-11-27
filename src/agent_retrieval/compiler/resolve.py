"""Canonical keys, entity ids and the hashes derived from them (entities SPEC section 2.4)."""

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

_WS = re.compile(r"\s+")


def sha(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def canon_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def canonical_key(text: str) -> str:
    """NFKC, casefold, collapse whitespace, strip leading and trailing punctuation.

    Punctuation inside the string is kept, so identifiers such as ``ENG-2041`` survive.
    """
    s = _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()
    start, end = 0, len(s)
    while start < end and (_is_punct(s[start]) or s[start] == " "):
        start += 1
    while end > start and (_is_punct(s[end - 1]) or s[end - 1] == " "):
        end -= 1
    return s[start:end]


def atomic_write(path: Path, text: str) -> None:
    """Write ``text`` next to ``path`` and ``os.replace`` it, so readers never see a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def entity_id(type_: str, namespace: str, key: str) -> str:
    """``ent_`` + sha256(type, namespace, key)[:16]. Never depends on identity."""
    return "ent_" + sha(type_, namespace, key)[:16]


def split_entity_id(parent_id: str, op_seq: int, index: int) -> str:
    return "ent_" + sha(parent_id, str(op_seq), str(index))[:16]


def fragment_entity_id(focus_id: str, type_: str, key: str, anchor: str) -> str:
    """Id of a same-name entity split off a focus entity by a dynamic resolution call.

    ``anchor`` ties the id to the evidence that produced it (the request hash, or a mention's
    doc and byte start), so two objects that merely share a name never collapse into one id.
    """
    return "ent_" + sha("fragment", focus_id, type_, key, anchor)[:16]


def new_entity_id(type_: str, key: str, anchor: str) -> str:
    """Id of an object an LLM declared new ("not any candidate").

    ``anchor`` is where the evidence is (doc and byte start) or the request hash. Without it, two
    distinct objects that share a name (two different ``Alex``) would land on one id, and the id
    would change whenever identity did (SPEC 2.4 rule 5).
    """
    return "ent_" + sha(type_, "*", key, "new", anchor)[:16]


def asserted_entity_id(parent_id: str, mention_ids: list[str]) -> str:
    """Id of the part of a name group that an LLM or human decision actually confirmed."""
    return "ent_" + sha("asserted", parent_id, *sorted(mention_ids))[:16]


def mention_id(doc_id: str, text_version: str, start: int, end: int, label: str, tag: str) -> str:
    return "men_" + sha(doc_id, text_version, str(start), str(end), label, tag)[:16]
