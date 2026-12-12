"""Post-verification uncovered speaker fact extraction and Wiki card backfill."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any, Final

from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.wiki.common import LineByteIndex, _GENERIC_RESOLUTION_STOPWORDS, _SRC_CITE_RE
from agent_retrieval.wiki.models import Pass1UnitResult
from agent_retrieval.wiki.planner import PartitionPlan, SlidingWindowUnit

_BACKFILL_COMMON_STOPWORDS: Final = frozenset(
    {
        *_GENERIC_RESOLUTION_STOPWORDS,
        "said",
        "told",
        "noted",
        "reported",
        "mentioned",
        "described",
        "stated",
        "asked",
        "shared",
        "discussed",
        "also",
        "been",
        "were",
        "have",
        "having",
        "their",
        "there",
        "where",
        "when",
        "that",
        "this",
        "they",
        "them",
        "what",
        "which",
        "while",
        "after",
        "before",
        "during",
        "since",
        "until",
        "because",
        "found",
        "other",
        "another",
        "named",
        "called",
        "obtained",
        "identified",
        "considered",
        "confirmed",
        "attended",
        "visually",
        "conclusively",
        "whether",
        "previously",
        "usually",
        "excerpts",
        "accounts",
        "reconciled",
        "placeholder",
        "year-only",
        "unnamed",
        "context",
        "shown",
        "several",
        "however",
        "although",
        "small",
        "using",
        "making",
        "taking",
        "feeling",
        "tried",
        "tries",
        "latest",
        "known",
        "adjusted",
        "especially",
        "close",
        "clear",
        "represents",
    }
)


_MAX_CARD_UTF8_BYTES: Final = 31_200
_CONCRETE_INSTANCE_RE: Final = re.compile(
    r"\b(?:won|win|lost|game|match|tournament|hike|hiked|trip|visited|bought|got|adopted|"
    r"breeder|shelter|gift|shoes|figurines|roses|dahlias|made|painted|drew|book|wrote|class|"
    r"workshop|moved|met|married|died|accident|award|race|parade|speech|mentor|school|"
    r"university|degree|job|career|office|military|\d+)\b",
    re.IGNORECASE,
)


def _refresh_card_index_terms(card: dict[str, Any]) -> None:
    """Rebuild compact, balanced `stage1_index_terms` from all sections of a compiled card."""
    raw_text = str(card.get("raw_utf8_text") or "")
    nm = card.setdefault("native_metadata", {})
    existing = [t.strip() for t in str(nm.get("stage1_index_terms") or "").split("|") if t.strip()]
    seen = {t.lower() for t in existing}
    cur_sec = 0
    token_counts: Counter[str] = Counter()
    bullet_rows: list[tuple[int, bool, list[str]]] = []
    for ln in raw_text.splitlines():
        st = ln.strip()
        if m_sec := re.match(r"^## ([2-7])\.", st):
            cur_sec = int(m_sec.group(1))
            continue
        if st.startswith("## "):
            cur_sec = 0
            continue
        if cur_sec == 0 or not st.startswith("- "):
            continue
        cleaned = _SRC_CITE_RE.sub("", st)
        cleaned = re.sub(r"^-\s*(?:`[^`]+`:?\s*)?(?:\([^)]*\)\s*)?", "", cleaned)
        cleaned = re.sub(r"\[[^\]]*\]:?\s*", " ", cleaned)
        is_concrete_or_media = (cur_sec == 4) or bool(_CONCRETE_INSTANCE_RE.search(cleaned))
        line_toks: list[str] = []
        for tok in sag2_v1.tokens(cleaned):
            tl = tok.lower()
            if (
                len(tl) >= 4
                and tl not in _BACKFILL_COMMON_STOPWORDS
                and tl not in seen
                and not tl.isdigit()
                and not re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", tl)
            ):
                token_counts[tl] += 1
                line_toks.append(tl)
        if line_toks:
            bullet_rows.append((cur_sec, is_concrete_or_media, line_toks))

    # Tiered round-robin ordering:
    # 1) concrete/media bullets in ##7 and ##4, 2) remaining concrete bullets, 3) all other tokens
    ordered_candidates: list[str] = []
    chosen_set = set(seen)
    tiers = [
        [r for r in bullet_rows if r[1] and r[0] in (7, 4)],
        [r for r in bullet_rows if r[1] and r[0] not in (7, 4)],
        [r for r in bullet_rows if not r[1]],
    ]
    for tier_rows in tiers:
        per_row_sorted = [
            sorted(dict.fromkeys(r[2]), key=lambda t: token_counts[t]) for r in tier_rows
        ]
        max_len = max((len(lst) for lst in per_row_sorted), default=0)
        for col in range(max_len):
            for lst in per_row_sorted:
                if col < len(lst):
                    tok = lst[col]
                    if tok not in chosen_set:
                        chosen_set.add(tok)
                        ordered_candidates.append(tok)

    terms = list(existing)
    total_chars = len(" | ".join(terms))
    for tok in ordered_candidates:
        if len(terms) >= 140:
            break
        sep_len = 3 if terms else 0
        if total_chars + sep_len + len(tok) > 1400:
            continue
        terms.append(tok)
        total_chars += sep_len + len(tok)
    nm["stage1_index_terms"] = " | ".join(terms)[:1400]


def _extract_speaker_card_map(
    *,
    verified_cards: list[dict[str, Any]],
    plan: PartitionPlan,
    docs_by_id: dict[str, dict[str, Any]],
) -> dict[str, list[tuple[dict[str, Any], str]]]:
    """Map `partition_key -> [(speaker_card, lower_name), ...]` for conversation speaker cards."""
    by_pk: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    participants_by_pk: dict[str, set[str]] = defaultdict(set)
    for pk, dids in plan.partitions.items():
        for did in dids[:3]:
            raw_txt = str((docs_by_id.get(did) or {}).get("raw_utf8_text") or "")
            first_line = raw_txt.splitlines()[0] if raw_txt else ""
            if m_sp := re.search(r"Speakers:\s*([^\n|]+)", first_line, re.IGNORECASE):
                for part in m_sp.group(1).split(","):
                    sp = part.strip().lower()
                    if sp:
                        participants_by_pk[pk].add(sp)

    for c in verified_cards:
        nm = c.get("native_metadata") or {}
        if nm.get("wiki_card_type") != "entity_evolution":
            continue
        pk = str(nm.get("partition_key") or "")
        txt = str(c.get("raw_utf8_text") or "")
        if "| Type: `PERSON`" not in txt:
            continue
        first_ln = txt.splitlines()[0] if txt else ""
        cname = first_ln[2:].strip() if first_ln.startswith("# ") else ""
        clow = cname.lower()
        if not clow:
            continue
        parts = participants_by_pk.get(pk)
        if parts:
            if clow in parts or (
                len(clow.split()) == 1 and "'" not in clow and "\u2019" not in clow
            ):
                by_pk[pk].append((c, clow))
        elif "'" not in clow and "\u2019" not in clow and len(clow.split()) <= 2:
            by_pk[pk].append((c, clow))
    return by_pk


def _insert_backfilled_bullets_into_card(
    *,
    card: dict[str, Any],
    bullets: list[dict[str, Any]],
    new_doc_ids: list[str],
    allowed_docs: set[str],
    line_indexes: dict[str, LineByteIndex],
) -> int:
    """Append compact zero-loss turn bullets as `## 7` within `_MAX_CARD_UTF8_BYTES`."""
    if not bullets:
        return 0
    txt = str(card.get("raw_utf8_text") or "").rstrip()

    nm = card.setdefault("native_metadata", {})
    try:
        linked = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
    except json.JSONDecodeError:
        linked = []
    added_docs: list[str] = []
    for did in new_doc_ids:
        if did in allowed_docs and did not in linked:
            linked.append(did)
            added_docs.append(did)
    if added_docs and re.search(r"(?m)^## Linked Raw Sources\s*\n", txt):
        txt = txt + "\n" + "".join(f"- `{d}`\n" for d in added_docs).rstrip()

    sec7_header = "## 7. Supplemental Turn Fact Ledger\n"
    m_linked = re.search(r"(?m)^## Linked Raw Sources\b", txt)
    if m_linked:
        prefix = txt[: m_linked.start()].rstrip()
        suffix = "\n\n" + txt[m_linked.start() :].lstrip("\n") + "\n"
    else:
        prefix = txt
        suffix = "\n"

    base_bytes = len((prefix + "\n\n" + sec7_header + suffix).encode("utf-8"))
    bullet_sizes = [len((b["text"] + "\n").encode("utf-8")) for b in bullets]
    if base_bytes + sum(bullet_sizes) <= _MAX_CARD_UTF8_BYTES:
        chosen = list(bullets)
    else:
        used_bytes = base_bytes
        chosen = []
        prioritized = [
            b for b in bullets if b["is_concrete"]
        ] + [b for b in bullets if not b["is_concrete"]]
        for b in prioritized:
            b_bytes = len((b["text"] + "\n").encode("utf-8"))
            if used_bytes + b_bytes <= _MAX_CARD_UTF8_BYTES:
                chosen.append(b)
                used_bytes += b_bytes
        chosen.sort(key=lambda b: int(b["idx"]))

    if not chosen:
        return 0

    chosen_doc_ids = {str(b["doc_id"]) for b in chosen}
    # Keep newly linked docs limited to actually inserted bullets plus any originally linked docs
    orig_linked = linked[: len(linked) - len(added_docs)]
    final_added = [d for d in added_docs if d in chosen_doc_ids]
    nm["linked_doc_ids_json"] = json.dumps([*orig_linked, *final_added], ensure_ascii=False)
    if final_added != added_docs and m_linked:
        # Rebuild suffix without unchosen doc_ids
        raw_orig = str(card.get("raw_utf8_text") or "").rstrip()
        m_orig_lrs = re.search(r"(?m)^## Linked Raw Sources\b", raw_orig)
        if m_orig_lrs:
            orig_lrs = raw_orig[m_orig_lrs.start() :].rstrip()
            tail_str = "".join(f"- `{d}`\n" for d in final_added).rstrip()
            suffix = "\n\n" + orig_lrs + ("\n" + tail_str if tail_str else "") + "\n"

    ledger_body = sec7_header + "".join(b["text"] + "\n" for b in chosen)
    card["raw_utf8_text"] = prefix + "\n\n" + ledger_body.rstrip() + suffix
    _refresh_card_index_terms(card)

    # Strict deterministic pointer verification
    for m in _SRC_CITE_RE.finditer(card["raw_utf8_text"]):
        did, l1, l2, sb, eb = (
            m.group(1).strip(),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
        if did not in allowed_docs or did not in line_indexes:
            raise ValueError(f"Backfill pointer partition error: {did} in {card['doc_id']}")
        lidx = line_indexes[did]
        if not (1 <= l1 <= l2 <= lidx.num_lines and 0 <= sb <= eb <= lidx.total_bytes):
            raise ValueError(f"Backfill invalid byte span {did}#L{l1}-L{l2} ({sb}..{eb})")
    return len(chosen)


def _backfill_uncovered_speaker_facts(
    *,
    verified_cards: list[dict[str, Any]],
    plan: PartitionPlan,
    windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Deterministically backfill Pass-1 speaker facts dropped by Pass-2 LLM macro-compression."""
    if plan.isolation_mode != "isolated_conversation":
        return {"cards_updated": 0, "facts_backfilled": 0}

    win_by_pk: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
    for w in windows:
        win_by_pk[w.partition_key].append(w)

    speakers_by_pk = _extract_speaker_card_map(
        verified_cards=verified_cards, plan=plan, docs_by_id=docs_by_id
    )
    cards_updated = 0
    facts_backfilled = 0

    for pk, speaker_cards in speakers_by_pk.items():
        if not speaker_cards:
            continue
        allowed_docs = set(plan.partitions.get(pk, []))
        speaker_names = {nm for _, nm in speaker_cards}

        # Precompute per-card existing coverage inside ## 2 & ## 3 and media lines in ## 4
        per_card_state: dict[str, dict[str, Any]] = {}
        for card, cname_low in speaker_cards:
            raw_txt = str(card.get("raw_utf8_text") or "")
            sec23_match = re.split(
                r"(?m)^## (?:4|5|6|7|Linked Raw Sources)\b", raw_txt, maxsplit=1
            )[0]
            covered_bullets: dict[str, list[tuple[int, int, set[str]]]] = defaultdict(list)
            card_fact_sigs: list[set[str]] = []
            for ln in sec23_body_lines(sec23_match):
                plain_ln = _SRC_CITE_RE.sub("", ln)
                toks_ln = {
                    t.lower()
                    for t in sag2_v1.tokens(plain_ln)
                    if (len(t) >= 4 or t.isdigit())
                    and t.lower() not in _BACKFILL_COMMON_STOPWORDS
                    and t.lower() not in speaker_names
                }
                if toks_ln:
                    card_fact_sigs.append(toks_ln)
                for m in _SRC_CITE_RE.finditer(ln):
                    covered_bullets[m.group(1).strip()].append(
                        (int(m.group(2)), int(m.group(3)), toks_ln)
                    )
            sec4_lines: set[tuple[str, int]] = set()
            m_s4 = re.search(r"(?m)^## 4\.[\s\S]*?(?=\n## |\Z)", raw_txt)
            if m_s4:
                for m in _SRC_CITE_RE.finditer(m_s4.group(0)):
                    did_m, l1_m, l2_m = m.group(1).strip(), int(m.group(2)), int(m.group(3))
                    for ln_x in range(l1_m, l2_m + 1):
                        sec4_lines.add((did_m, ln_x))
            per_card_state[card["doc_id"]] = {
                "card": card,
                "cname": cname_low,
                "covered": covered_bullets,
                "card_fact_sigs": card_fact_sigs,
                "sec4_lines": sec4_lines,
                "new_bullets": [],
                "new_doc_ids": [],
            }

        part_wins = sorted(win_by_pk.get(pk, []), key=lambda x: x.order_key)
        for w in part_wins:
            p1 = pass1_results.get(w.unit_id)
            if not p1:
                continue
            cand_items: list[dict[str, Any]] = []
            ep_spans: list[tuple[str, int, int]] = []
            for ev in p1.episodic_events:
                if ev.get("origin") == "assistant_proposal" or ev.get("state") == "PROPOSAL_ONLY":
                    continue
                el1, el2 = int(ev["start_line"]), int(ev["end_line"])
                ep_spans.append((ev["doc_id"], el1, el2))
                cand_items.append(
                    {
                        "doc_id": ev["doc_id"],
                        "l1": el1,
                        "l2": el2,
                        "actor": str(ev.get("speaker_or_actor") or ""),
                        "iso": str(ev.get("iso_date") or w.anchor_iso or "0000-00-00"),
                        "fact": str(ev.get("fact") or "").strip(),
                    }
                )
            for sa in p1.semantic_attributes:
                sa_did = str(sa["doc_id"])
                sa_l1, sa_l2 = int(sa["start_line"]), int(sa["end_line"])
                if any(
                    edid == sa_did and el1 <= sa_l2 and sa_l1 <= el2
                    for edid, el1, el2 in ep_spans
                ):
                    continue
                subj = str(sa.get("subject") or "").strip()
                attr = str(sa.get("attribute") or "").strip()
                val = str(sa.get("value") or "").strip()
                cond = str(sa.get("scope_condition") or "").strip()
                if not subj or not val:
                    continue
                stmt = f"{subj} {attr}: {val}" + (f" ({cond})" if cond else "")
                cand_items.append(
                    {
                        "doc_id": sa_did,
                        "l1": sa_l1,
                        "l2": sa_l2,
                        "actor": subj,
                        "iso": w.anchor_iso or "0000-00-00",
                        "fact": stmt,
                    }
                )

            cand_items.sort(key=lambda it: (it["iso"], it["doc_id"], it["l1"], it["l2"]))
            for it in cand_items:
                did, l1, l2, fact_txt = it["doc_id"], it["l1"], it["l2"], it["fact"]
                if not fact_txt or did not in allowed_docs or did not in line_indexes:
                    continue
                lidx = line_indexes[did]
                l1 = max(1, min(l1, lidx.num_lines))
                l2 = max(l1, min(l2, lidx.num_lines))
                sb, eb = lidx.span_bytes(l1, l2)
                actor_low = it["actor"].lower().replace("\u2019", "'")

                for card, cname_low in speaker_cards:
                    if not re.search(
                        rf"(?<![\w']){re.escape(cname_low)}(?!'s\b|\w)", actor_low
                    ):
                        continue
                    st = per_card_state[card["doc_id"]]
                    local_fact = fact_txt
                    if any((did, ln_x) in st["sec4_lines"] for ln_x in range(l1, l2 + 1)):
                        local_fact = re.sub(
                            r",?\s+and\s+shared\s+a\s+(?:photo|photograph|image|picture)\b.*$",
                            "",
                            local_fact,
                            flags=re.IGNORECASE,
                        ).strip()
                        if re.search(
                            r"\bshared\s+a\s+(?:photo|photograph|image|picture)\b",
                            local_fact,
                            re.IGNORECASE,
                        ):
                            continue
                    fact_toks = {
                        t.lower()
                        for t in sag2_v1.tokens(local_fact)
                        if (len(t) >= 4 or t.isdigit())
                        and t.lower() not in _BACKFILL_COMMON_STOPWORDS
                        and t.lower() not in speaker_names
                    }
                    if not fact_toks:
                        continue
                    already = False
                    for b_l1, b_l2, b_toks in st["covered"].get(did, ()):
                        if b_l1 <= l2 and l1 <= b_l2:
                            overlap_ratio = len(fact_toks & b_toks) / max(1, len(fact_toks))
                            if overlap_ratio >= 0.65:
                                already = True
                                break
                    if already:
                        continue
                    is_concrete = bool(_CONCRETE_INSTANCE_RE.search(local_fact))
                    if not is_concrete and any(
                        len(fact_toks & prev_sig) / max(1, len(fact_toks)) >= 0.70
                        for prev_sig in st["card_fact_sigs"]
                    ):
                        continue

                    compact_fact = re.sub(
                        rf"^{re.escape(cname_low)}\s+(?:said\s+{re.escape(cname_low)}\s+|"
                        r"announced\s+that\s+|reported\s+that\s+|mentioned\s+that\s+|"
                        r"explained\s+that\s+|shared\s+that\s+)?",
                        "",
                        local_fact,
                        flags=re.IGNORECASE,
                    ).strip()
                    if len(compact_fact) > 160:
                        compact_fact = compact_fact[:157].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
                    bullet = (
                        f"- `{it['iso']}`: {compact_fact} "
                        f"[[source: {did}#L{l1}-L{l2} (bytes {sb}..{eb})]]"
                    )
                    st["new_bullets"].append(
                        {
                            "idx": len(st["new_bullets"]),
                            "doc_id": did,
                            "text": bullet,
                            "is_concrete": is_concrete,
                        }
                    )
                    st["new_doc_ids"].append(did)
                    st["covered"].setdefault(did, []).append((l1, l2, fact_toks))
                    st["card_fact_sigs"].append(fact_toks)

        for st in per_card_state.values():
            if st["new_bullets"]:
                inserted = _insert_backfilled_bullets_into_card(
                    card=st["card"],
                    bullets=st["new_bullets"],
                    new_doc_ids=st["new_doc_ids"],
                    allowed_docs=allowed_docs,
                    line_indexes=line_indexes,
                )
                if inserted > 0:
                    cards_updated += 1
                    facts_backfilled += inserted

    return {"cards_updated": cards_updated, "facts_backfilled": facts_backfilled}


def sec23_body_lines(sec23_text: str) -> list[str]:
    in_23 = False
    out: list[str] = []
    for ln in sec23_text.splitlines():
        s = ln.strip()
        if s.startswith("## 2.") or s.startswith("## 3."):
            in_23 = True
            continue
        if s.startswith("## "):
            in_23 = False
            continue
        if in_23 and s.startswith("- "):
            out.append(s)
    return out

