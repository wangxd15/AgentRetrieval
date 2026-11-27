"""Deterministic identifier extraction from the regexes listed in a schema (SPEC section 2.3)."""

import re
from dataclasses import dataclass

from agent_retrieval.compiler.resolve import canonical_key
from agent_retrieval.compiler.schema import PatternSpec, Schema

_PLACEHOLDER = re.compile(r"<([^<>]+)>")


@dataclass(frozen=True)
class PatternHit:
    pattern: str
    type: str
    start: int  # character offsets into the scanned text
    end: int
    surface: str
    kind: str  # "identifier" when the hit carries a namespace, else "name"
    namespace: str
    key: str


def _namespace(spec: PatternSpec, groups: tuple[str | None, ...]) -> str | None:
    if spec.ns_rule == "global":
        return "*"
    if spec.ns_rule == "constant":
        return spec.ns_value or "*"
    if spec.ns_rule == "from_match" and spec.ns_template:
        # Placeholders fill from capture groups in order of appearance; ``<PREFIX>`` is the key
        # prefix. A template whose placeholders cannot be filled yields no namespace.
        names = _PLACEHOLDER.findall(spec.ns_template)
        values: list[str] = []
        gi = 0
        for n in names:
            if n == "PREFIX":
                key = groups[(spec.key_group or 1) - 1] or ""
                values.append(key.rsplit("-", 1)[0])
            else:
                if gi >= len(groups) or groups[gi] is None:
                    return None
                values.append(groups[gi] or "")
                gi += 1
        out = spec.ns_template
        for n, v in zip(names, values, strict=True):
            out = out.replace(f"<{n}>", v, 1)
        return out
    return None  # name_fallback


def _key(spec: PatternSpec, whole: str, groups: tuple[str | None, ...]) -> str:
    if spec.key_group is not None:
        return groups[spec.key_group - 1] or ""
    if groups:
        last = [g for g in groups if g is not None]
        return last[-1] if last else whole
    return whole


def scan(text: str, schema: Schema, enabled: set[str] | None = None) -> list[PatternHit]:
    """Pattern hits with overlaps resolved: longest span wins, then schema order."""
    cands: list[tuple[int, PatternHit]] = []
    for order, spec in enumerate(schema.patterns):
        if enabled is not None and spec.name not in enabled:
            continue
        for m in spec.regex.finditer(text):
            groups = m.groups()
            if spec.key_group is not None and any(g is not None for g in groups[spec.key_group :]):
                continue  # a longer id (deal or case number), not a ticket key
            start, end = m.span()
            surface = m.group(0)
            lead = len(surface) - len(surface.lstrip())
            start += lead
            surface = surface.strip()
            if not surface:
                continue
            ns = _namespace(spec, groups)
            kind = "identifier" if ns is not None else "name"
            key = (
                canonical_key(_key(spec, surface, groups))
                if kind == "name"
                else (_key(spec, surface, groups).casefold().strip())
            )
            cands.append(
                (
                    order,
                    PatternHit(spec.name, spec.type, start, end, surface, kind, ns or "*", key),
                )
            )
    cands.sort(key=lambda c: (-(c[1].end - c[1].start), c[0], c[1].start))
    kept: list[PatternHit] = []
    for _, hit in cands:
        if all(hit.end <= k.start or hit.start >= k.end for k in kept):
            kept.append(hit)
    kept.sort(key=lambda h: (h.start, h.end))
    return kept
