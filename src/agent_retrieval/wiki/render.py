"""Wiki Card / Disambiguation rendering, KG timeline events, and primary-doc metadata attachment."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any

from agent_retrieval.compiler.canonical_metadata import attach_canonical_metadata, build_partition_identity_alias_map, extract_canonical_metadata
from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.wiki.common import LineByteIndex, _DEAD_END_STATES, _FAILURE_STATES, _GENERIC_RESOLUTION_STOPWORDS, _slugify, normalize_lifecycle_state
from agent_retrieval.wiki.models import LocalWikiNode, Pass1UnitResult
from agent_retrieval.wiki.planner import PartitionPlan, SlidingWindowUnit

def build_kg_events_for_node(
    node: LocalWikiNode,
    *,
    wiki_doc_id: str,
) -> list[dict[str, Any]]:
    """Build deterministic atomic timeline event rows for SQLite `kg_events` ingestion."""
    events: list[dict[str, Any]] = []
    failure_total = sum(
        1
        for ev in node.chronological_evolution
        if str(ev.get("state") or "").upper() in _FAILURE_STATES
    )
    failure_seen = 0

    for idx, ev in enumerate(node.chronological_evolution):
        raw_st = str(ev.get("state") or "CONFIRMED_FACT").upper()
        if raw_st in _FAILURE_STATES:
            failure_seen += 1
        norm_state = normalize_lifecycle_state(
            raw_st,
            repeated_failure_count=failure_total if raw_st in _FAILURE_STATES else 0,
        )
        refs = [r for r in (ev.get("source_ref_ids") or []) if r in node.source_map]
        src = node.source_map[refs[0]] if refs else None
        src_doc = src.doc_id if src else (node.linked_doc_ids[0] if node.linked_doc_ids else "")
        l1 = src.start_line if src else 1
        l2 = src.end_line if src else 1
        sb = src.start_byte if src else 0
        eb = src.end_byte if src else 0
        ev_seed = f"{node.partition_key}|{wiki_doc_id}|evo|{idx}|{ev.get('iso_date', '')}|{src_doc}|{l1}"
        ev_id = f"kgev_{hashlib.sha1(ev_seed.encode('utf-8')).hexdigest()[:16]}"
        events.append(
            {
                "event_id": ev_id,
                "partition_key": node.partition_key,
                "wiki_doc_id": wiki_doc_id,
                "entity_name": node.canonical_name,
                "entity_type": node.entity_type,
                "iso_date": str(ev.get("iso_date") or ""),
                "display_time": str(ev.get("display_time") or ev.get("iso_date") or ""),
                "lifecycle_state": norm_state,
                "actor": str(ev.get("actor") or ""),
                "summary": str(ev.get("event_or_change") or "").strip(),
                "rationale": str(ev.get("rationale") or "").strip(),
                "source_doc_id": src_doc,
                "start_line": l1,
                "end_line": l2,
                "start_byte": sb,
                "end_byte": eb,
            }
        )

    if not events:
        for idx, it in enumerate(node.current_snapshot):
            norm_state = normalize_lifecycle_state(str(it.get("state") or "CONFIRMED_FACT"))
            refs = [r for r in (it.get("source_ref_ids") or []) if r in node.source_map]
            src = node.source_map[refs[0]] if refs else None
            src_doc = src.doc_id if src else (node.linked_doc_ids[0] if node.linked_doc_ids else "")
            l1 = src.start_line if src else 1
            l2 = src.end_line if src else 1
            sb = src.start_byte if src else 0
            eb = src.end_byte if src else 0
            ev_seed = f"{node.partition_key}|{wiki_doc_id}|snap|{idx}|{src_doc}|{l1}"
            ev_id = f"kgev_{hashlib.sha1(ev_seed.encode('utf-8')).hexdigest()[:16]}"
            events.append(
                {
                    "event_id": ev_id,
                    "partition_key": node.partition_key,
                    "wiki_doc_id": wiki_doc_id,
                    "entity_name": node.canonical_name,
                    "entity_type": node.entity_type,
                    "iso_date": "",
                    "display_time": "",
                    "lifecycle_state": norm_state,
                    "actor": "",
                    "summary": str(it.get("claim") or "").strip(),
                    "rationale": "",
                    "source_doc_id": src_doc,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )
    return events


def render_wiki_card_doc(node: LocalWikiNode, *, card_seq: int = 0) -> dict[str, Any]:
    """Render an Entity Timeline Wiki page grounded in `[[source: doc#L1-L2 (bytes a..b)]]` refs."""
    part_slug = _slugify(node.partition_key, max_len=28)
    ent_slug = _slugify(node.canonical_name, max_len=36)
    h6 = hashlib.sha1(f"{node.partition_key}|{node.canonical_name}".encode()).hexdigest()[:6]
    doc_id = f"wiki_entity::{part_slug}_{ent_slug}_{h6}"

    def _cites(refs: list[str]) -> str:
        return " ".join(node.source_map[r].citation_str() for r in refs if r in node.source_map)

    kg_events = build_kg_events_for_node(node, wiki_doc_id=doc_id)
    valid_dates = sorted(
        {str(ev.get("iso_date") or "") for ev in node.chronological_evolution if ev.get("iso_date") and ev.get("iso_date") != "0000-00-00"}
    )

    lines = [
        f"# {node.canonical_name}",
        "",
        (
            "> [Navigation Lead — Derived Hippocampal Entity Wiki; verify exact wording and "
            "edge conditions via raw document pointers below]"
        ),
        "",
        "## 1. Identity & Aliases",
        f"- Partition: `{node.partition_key}` | Type: `{node.entity_type}`",
        f"- Aliases: {', '.join(node.aliases) if node.aliases else node.canonical_name}",
    ]
    if node.chronological_evolution:
        span_str = (
            f" ({valid_dates[0]} .. {valid_dates[-1]})"
            if len(valid_dates) >= 2
            else (f" ({valid_dates[0]})" if valid_dates else "")
        )
        lines.append(
            f"- Timeline Coverage: {len(node.chronological_evolution)} event(s){span_str} | Sources: {len(node.linked_doc_ids)} doc(s)"
        )
    if node.identity_definition:
        lines.append(f"- Definition: {node.identity_definition}")
    if node.disambiguation_note:
        lines.append(f"- Disambiguation / Merge Basis: {node.disambiguation_note}")

    lines.extend(["", "## 2. Current Snapshot (Latest Valid State)"])
    if node.current_snapshot:
        for it in node.current_snapshot:
            lines.append(f"- [{it['state']}] {it['claim']} {_cites(it['source_ref_ids'])}")
    else:
        lines.append("- (See chronological evolution below)")

    # Detect Known Dead Ends / Superseded / Failure-Loop items
    failure_count = sum(
        1
        for ev in node.chronological_evolution
        if str(ev.get("state") or "").upper() in _FAILURE_STATES
    ) + sum(
        1
        for it in node.current_snapshot
        if str(it.get("state") or "").upper() in _FAILURE_STATES
    )
    dead_end_bullets: list[str] = []
    for ev in node.chronological_evolution:
        raw_st = str(ev.get("state") or "").upper()
        if raw_st in _DEAD_END_STATES:
            norm_st = normalize_lifecycle_state(raw_st, repeated_failure_count=failure_count)
            tag = f"REPEATED_FAILURE (x{failure_count})" if norm_st == "REPEATED_FAILURE" else norm_st
            rat_s = f" | rationale={ev['rationale']}" if ev.get("rationale") else ""
            dead_end_bullets.append(
                f"- `{ev['iso_date']}` [{tag}]: {ev['event_or_change']}{rat_s} {_cites(ev['source_ref_ids'])}"
            )
    for it in node.current_snapshot:
        raw_st = str(it.get("state") or "").upper()
        if raw_st in _DEAD_END_STATES and not dead_end_bullets:
            norm_st = normalize_lifecycle_state(raw_st, repeated_failure_count=failure_count)
            tag = f"REPEATED_FAILURE (x{failure_count})" if norm_st == "REPEATED_FAILURE" else norm_st
            dead_end_bullets.append(f"- [{tag}]: {it['claim']} {_cites(it['source_ref_ids'])}")
    if dead_end_bullets:
        lines.extend(["", "## 2b. Known Dead Ends & Superseded Paths", *dead_end_bullets])

    lines.extend(["", "## 3. Chronological Evolution & Instance Directory"])
    if node.chronological_evolution:
        for ev in node.chronological_evolution:
            actor_s = f" | actor={ev['actor']}" if ev["actor"] else ""
            rat_s = f" | rationale={ev['rationale']}" if ev["rationale"] else ""
            cites_s = _cites(ev["source_ref_ids"])
            raw_st = str(ev.get("state") or "CONFIRMED_FACT").upper()
            disp_st = (
                f"REPEATED_FAILURE (x{failure_count})"
                if raw_st in _FAILURE_STATES and failure_count >= 2
                else ev["state"]
            )
            lines.append(
                f"- `{ev['iso_date']}` ({ev['display_time']}) [{disp_st}{actor_s}]: "
                f"{ev['event_or_change']}{rat_s} {cites_s}"
            )
    else:
        lines.append("- (Single-state entity)")

    if node.shared_media:
        lines.extend(["", "## 4. Shared Media & Visual Artifacts Index"])
        for sm in node.shared_media:
            dt_s = sm["display_time"] or "undated"
            act_s = f" | actor={sm['actor']}" if sm["actor"] else ""
            lines.append(
                f"- [{dt_s}{act_s}] {sm['description']} {_cites(sm['source_ref_ids'])}"
            )

    if node.procedures_and_exceptions:
        lines.extend(["", "## 5. Verified Procedures & Exceptions"])
        for pr in node.procedures_and_exceptions:
            cond_s = f"IF {pr['condition']} -> " if pr["condition"] else ""
            exc_s = f" | EXCEPTIONS: {pr['exceptions']}" if pr["exceptions"] else ""
            lines.append(f"- {cond_s}{pr['steps']}{exc_s} {_cites(pr['source_ref_ids'])}")

    if node.open_items:
        lines.extend(["", "## 6. Open Items & Pending Actions"])
        for op in node.open_items:
            own = f" | owner={op['owner']}" if op["owner"] else ""
            dl = f" | due={op['deadline']}" if op["deadline"] else ""
            lines.append(f"- [OPEN_TODO{own}{dl}] {op['item']} {_cites(op['source_ref_ids'])}")

    lines.extend(["", "## Linked Raw Sources"])
    for did in node.linked_doc_ids:
        lines.append(f"- `{did}`")

    media_tokens = list(
        dict.fromkeys(
            tok
            for sm in node.shared_media
            for tok in sag2_v1.tokens(sm.get("description", ""))
            if len(tok) >= 3
        )
    )[:12]
    content_seed_lines = [
        *[str(it.get("claim") or "") for it in node.current_snapshot],
        *[str(ev.get("event_or_change") or "") for ev in node.chronological_evolution],
    ]
    salient_body_tokens: list[str] = []
    seen_salient = {t.lower() for t in [node.canonical_name, *node.aliases, *media_tokens]}
    for ln_txt in content_seed_lines:
        added_this_line = 0
        for tok in sag2_v1.tokens(ln_txt):
            tl = tok.lower()
            if (
                len(tl) >= 4
                and tl not in _GENERIC_RESOLUTION_STOPWORDS
                and tl not in seen_salient
                and not tl.isdigit()
            ):
                seen_salient.add(tl)
                salient_body_tokens.append(tl)
                added_this_line += 1
                if added_this_line >= 2:
                    break
        if len(salient_body_tokens) >= 28:
            break
    idx_terms = " | ".join(
        list(
            dict.fromkeys(
                [
                    node.canonical_name,
                    *node.aliases[:6],
                    node.scope_group,
                    *media_tokens,
                    *salient_body_tokens[:28],
                ]
            )
        )
    )[:640]
    actors = list(
        dict.fromkeys(
            str(ev.get("actor") or "").strip()
            for ev in node.chronological_evolution
            if str(ev.get("actor") or "").strip()
        )
    )[:12]
    wiki_doc: dict[str, Any] = {
        "benchmark_id": node.partition_key.split("::", 1)[0],
        "doc_id": doc_id,
        "doc_type": "MARKDOWN",
        "title": f"[Entity Wiki] {node.canonical_name}",
        "source_uri": f"w14://wiki_entity/{doc_id}",
        "raw_utf8_text": "\n".join(lines) + "\n",
        "native_metadata": {
            "doc_kind": "wiki_card",
            "wiki_card_type": "entity_evolution",
            "is_corpusmap_page": True,
            "partition_key": node.partition_key,
            "scope_group": node.scope_group,
            "linked_doc_ids_json": json.dumps(node.linked_doc_ids, ensure_ascii=False),
            "stage1_index_terms": idx_terms,
            "kg_events_json": json.dumps(kg_events, ensure_ascii=False),
        },
    }
    canon = extract_canonical_metadata(
        wiki_doc,
        partition_key=node.partition_key,
        scope_group=node.scope_group,
    )
    if valid_dates:
        canon["created_date"] = valid_dates[-1]
    if actors:
        canon["participants"] = actors
    attach_canonical_metadata(wiki_doc, canon)
    return wiki_doc


def render_disambig_card_doc(pk: str, sg: str, grp: dict[str, Any]) -> dict[str, Any]:
    part_slug = _slugify(pk, max_len=28)
    h6 = hashlib.sha1(f"{pk}|{grp['head']}".encode()).hexdigest()[:6]
    doc_id = f"wiki_disambig::{part_slug}_{_slugify(grp['head'], 28)}_{h6}"
    lines = [
        f"# Disambiguation: {grp['head']}",
        "",
        f"> [Navigation Lead within `{pk}` — Distinct entities confirmed NOT merged]",
        "",
    ]
    for e in grp["entries"]:
        lines.append(
            f"- **{e['name']}** (`{e['type']}`): {e['note']} -> sources: {', '.join(e['docs'])}"
        )
    return {
        "benchmark_id": pk.split("::", 1)[0],
        "doc_id": doc_id,
        "doc_type": "MARKDOWN",
        "title": f"[Disambiguation] {grp['head']}",
        "source_uri": f"w14://wiki_disambig/{doc_id}",
        "raw_utf8_text": "\n".join(lines) + "\n",
        "native_metadata": {
            "doc_kind": "wiki_card",
            "wiki_card_type": "homonym_disambiguation",
            "is_corpusmap_page": True,
            "partition_key": pk,
            "scope_group": sg,
            "linked_doc_ids_json": json.dumps(grp["linked_doc_ids"], ensure_ascii=False),
            "stage1_index_terms": " ".join(e["name"] for e in grp["entries"][:6]),
        },
    }

def _attach_primary_doc_metadata(
    *,
    docs_by_id: dict[str, dict[str, Any]],
    plan: PartitionPlan,
    windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    resolved_links_by_pk: dict[str, list[dict[str, str]]],
    final_cards: list[dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
) -> None:
    """Attach clean, non-mutating `stage1_*` metadata & strictly intra-partition links."""
    win_by_doc: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
    for w in windows:
        for s in w.doc_slices:
            if s.doc_id in plan.target_doc_ids:
                win_by_doc[s.doc_id].append(w)

    # Map primary doc -> partition_key(s)
    doc_to_pks: dict[str, list[str]] = defaultdict(list)
    for pk, dids in plan.partitions.items():
        for did in dids:
            doc_to_pks[did].append(pk)

    wiki_by_linked_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cards_by_pk_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in final_cards:
        nm = c.get("native_metadata") or {}
        pk_c = str(nm.get("partition_key") or "")
        if pk_c:
            cards_by_pk_all[pk_c].append(c)
        try:
            lds = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
        except json.JSONDecodeError:
            lds = []
        for ld in lds:
            wiki_by_linked_doc[str(ld)].append(c)

    alias_map_by_pk: dict[str, dict[str, str]] = {}
    for pk, pdids in plan.partitions.items():
        pdocs = [docs_by_id[d] for d in pdids if d in docs_by_id]
        alias_map_by_pk[pk] = build_partition_identity_alias_map(pdocs)

    for did in plan.target_doc_ids:
        doc = docs_by_id[did]
        meta = doc.setdefault("native_metadata", {})
        ws = win_by_doc.get(did, [])
        if ws:
            p1s = [pass1_results[w.unit_id] for w in ws if w.unit_id in pass1_results]
            summaries = [p.window_summary for p in p1s if p.window_summary]
            entities = list(dict.fromkeys(e["canonical_name"] for p in p1s for e in p.entities))[
                :16
            ]
            terms = list(dict.fromkeys(t for p in p1s for t in p.index_terms))[:24]
            evs = [
                {
                    "timestamp": e["iso_date"],
                    "actor": e["speaker_or_actor"],
                    "fact": e["fact"],
                    "state": e["state"],
                }
                for p in p1s
                for e in p.episodic_events
                if e["doc_id"] == did
            ][:24]
            stage1_obj = {
                "summary": " ".join(summaries[:2])[:420],
                "core_entities": entities,
                "episodic_facts": evs,
            }
            meta["stage1_meta_json"] = json.dumps(stage1_obj, ensure_ascii=False)
            # Propagate partition companion/pet aliases onto sessions referencing generic pet nouns
            pks_did = doc_to_pks.get(did, [])
            if plan.isolation_mode == "isolated_conversation" and len(pks_did) == 1:
                raw_low = str(doc.get("raw_utf8_text") or "").lower()
                if re.search(r"\b(?:dogs?|pup(?:py|pies|s)?|pets?|cats?)\b", raw_low):
                    m_sp = re.search(
                        r"Speakers:\s*([^\n|]+)",
                        raw_low.splitlines()[0] if raw_low else "",
                    )
                    sp_toks = {s.strip() for s in m_sp.group(1).split(",")} if m_sp else set()
                    prop_aliases: list[str] = []
                    for wc in cards_by_pk_all.get(pks_did[0], []):
                        wtxt = str(wc.get("raw_utf8_text") or "")
                        if "| Type: `PERSON`" in wtxt or "Type: `PLACE_OR_ORG`" in wtxt:
                            continue
                        first_ln = wtxt.splitlines()[0] if wtxt else ""
                        cname = first_ln[2:].strip() if first_ln.startswith("# ") else ""
                        if (
                            not cname
                            or "'" in cname
                            or "\u2019" in cname
                            or len(cname.split()) > 2
                            or len(cname) > 20
                        ):
                            continue
                        wlow = wtxt.lower()
                        if (
                            re.search(r"\b(?:dog|puppy|pup|pet|cat)\b", wlow)
                            and (not sp_toks or any(sp in wlow for sp in sp_toks))
                            and cname.lower() not in raw_low
                            and cname not in terms
                        ):
                            prop_aliases.append(cname)
                    for w_part in windows:
                        if w_part.partition_key != pks_did[0]:
                            continue
                        p1_part = pass1_results.get(w_part.unit_id)
                        if not p1_part:
                            continue
                        for ent in p1_part.entities:
                            if ent.get("entity_type") in ("PERSON", "PLACE_OR_ORG"):
                                continue
                            cname = str(ent.get("canonical_name") or "").strip()
                            bdef = str(ent.get("brief_definition") or "").lower()
                            if (
                                not cname
                                or "'" in cname
                                or "\u2019" in cname
                                or len(cname.split()) > 2
                                or len(cname) > 20
                            ):
                                continue
                            if (
                                re.search(r"\b(?:dog|puppy|pup|pet|cat)\b", bdef)
                                and (not sp_toks or any(sp in bdef for sp in sp_toks))
                                and cname.lower() not in raw_low
                                and cname not in terms
                            ):
                                prop_aliases.append(cname)
                    terms = list(dict.fromkeys([*terms, *prop_aliases[:8]]))[:32]
            meta["stage1_index_terms"] = " ".join(terms)[:480]
            meta["stage1_context_line"] = (
                summaries[0][:220] if summaries else str(doc.get("title") or "")
            )
            spans = []
            for w in ws:
                p1 = pass1_results.get(w.unit_id)
                if not p1:
                    continue
                for s in w.doc_slices:
                    if s.doc_id == did:
                        spans.append(
                            {
                                "start_byte": s.start_byte,
                                "end_byte": s.end_byte,
                                "index_terms": " ".join(p1.index_terms[:10]),
                                "context_line": p1.window_summary[:180],
                            }
                        )
            if spans:
                meta["stage1_section_spans_json"] = json.dumps(spans, ensure_ascii=False)

        # Strictly intra-partition related docs (only when doc belongs to a single clean partition)
        pks = doc_to_pks.get(did, [])
        if len(pks) == 1:
            pk = pks[0]
            allowed_in_pk = set(plan.partitions[pk])
            rel_list: list[dict[str, str]] = []
            seen_rel: set[str] = {did}
            # Merge existing out_links ONLY if strictly inside allowed_in_pk
            raw_out = meta.get("out_links_json")
            if isinstance(raw_out, str) and raw_out.strip():
                try:
                    for ol in json.loads(raw_out):
                        tid = (
                            str(ol.get("target_doc_id") or "").strip()
                            if isinstance(ol, dict)
                            else ""
                        )
                        if (
                            tid
                            and tid not in seen_rel
                            and tid in allowed_in_pk
                            and tid in docs_by_id
                        ):
                            seen_rel.add(tid)
                            rel_list.append(
                                {
                                    "target_doc_id": tid,
                                    "target_title": str(
                                        ol.get("target_title")
                                        or docs_by_id[tid].get("title")
                                        or tid
                                    ),
                                    "relation": str(ol.get("relation") or "out_link"),
                                }
                            )
                except json.JSONDecodeError:
                    pass
            # Resolved intra-partition coreference links
            for rl in resolved_links_by_pk.get(pk, []):
                other = (
                    rl["to_doc_id"]
                    if rl["from_doc_id"] == did
                    else (rl["from_doc_id"] if rl["to_doc_id"] == did else "")
                )
                if (
                    other
                    and other not in seen_rel
                    and other in allowed_in_pk
                    and other in docs_by_id
                ):
                    seen_rel.add(other)
                    rel_list.append(
                        {
                            "target_doc_id": other,
                            "target_title": str(docs_by_id[other].get("title") or other),
                            "relation": f"entity:{rl['entity'] or 'resolved_link'}",
                        }
                    )
            # In-partition entity wiki peers
            for wc in wiki_by_linked_doc.get(did, []):
                if (wc.get("native_metadata") or {}).get("partition_key") != pk:
                    continue
                if wc["doc_id"] not in seen_rel:
                    seen_rel.add(wc["doc_id"])
                    rel_list.append(
                        {
                            "target_doc_id": wc["doc_id"],
                            "target_title": str(wc["title"]),
                            "relation": "entity_wiki",
                        }
                    )
            if rel_list:
                meta["stage1_related_docs_json"] = json.dumps(rel_list[:6], ensure_ascii=False)

        primary_pk = pks[0] if len(pks) == 1 else (pks[0] if pks else "")
        primary_sg = str(plan.partition_meta.get(primary_pk, {}).get("scope_group") or "")
        canon = extract_canonical_metadata(
            doc,
            partition_key=primary_pk,
            scope_group=primary_sg,
            alias_map=alias_map_by_pk.get(primary_pk),
        )
        attach_canonical_metadata(doc, canon)

    # Upgrade existing `herb_map/<Product>` hubs with verified Wiki pointers
    if plan.benchmark == "herb":
        cards_by_pk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in final_cards:
            nm = c.get("native_metadata") or {}
            cards_by_pk[str(nm.get("partition_key") or "")].append(c)
        for pk, pcards in cards_by_pk.items():
            prod = str(plan.partition_meta.get(pk, {}).get("scope_group") or "")
            hdoc = docs_by_id.get(f"herb_map/{prod}")
            if not hdoc or not pcards:
                continue
            dir_lines = ["## Cross-Artifact Hippocampal Entity Wiki Directory"]
            for c in pcards[:24]:
                nm = c.get("native_metadata") or {}
                try:
                    lds = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
                except json.JSONDecodeError:
                    lds = []
                ptr_str = ", ".join(f"[{x}]" for x in lds[:5])
                dir_lines.append(
                    f"- **[{c['doc_id']}] {c['title']}** ({len(lds)} sources): {ptr_str}"
                )
            dir_pat = (
                r"\n+## (?:Cross-Artifact Hippocampal Entity Wiki Directory"
                r"|Cross-Artifact Entity Wiki Directory)\b[\s\S]*?(?=\n## |\Z)"
            )
            base = re.sub(
                dir_pat,
                "",
                str(hdoc.get("raw_utf8_text") or "").rstrip(),
            ).rstrip()
            hdoc["raw_utf8_text"] = base + "\n\n" + "\n".join(dir_lines) + "\n"
            h_meta = hdoc.setdefault("native_metadata", {})
            h_meta["stage1_index_terms"] = " ".join(c["title"] for c in pcards[:10])[:320]

