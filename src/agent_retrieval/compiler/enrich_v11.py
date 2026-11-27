"""Zero-LLM Deterministic v1.1 Memory Enricher (`enrich_v11`).

Upgrades an existing normalized or Pass-1..4 compiled benchmark corpus in-place into a new
output directory WITHOUT making any LLM API calls:
1. Attaches Canonical 10-key Metadata (`canonical_metadata_json` + non-clobbering flat fields)
   with partition-local Identity Alias Resolution across all raw docs & wiki cards.
2. Enriches `wiki_entity::*` cards with:
   - Timeline Coverage header inside `## 1. Identity & Aliases`
   - `## 2b. Known Dead Ends & Superseded Paths` (detecting `FAILED` / `ATTEMPT_FAILED` /
     `REPEATED_FAILURE (xN)` / `SUPERSEDED` bullets while preserving exact `[[source: ...]]`
     byte spans verbatim)
   - Structured `kg_events_json` inside `native_metadata` for SQLite `kg_events` persistence.
3. Supports scoped slices (`--scope-query-ids` / `--scope-query-ids-file`) so `LongMemEval-v1`
   or similar multi-haystack corpora only materialize the target subset cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Final

from agent_retrieval.compiler.canonical_metadata import (
    attach_canonical_metadata,
    build_partition_identity_alias_map,
    extract_canonical_metadata,
)
from agent_retrieval.compiler.hippocampal_compiler import (
    _DEAD_END_STATES,
    _FAILURE_STATES,
    _SRC_CITE_RE,
    _dump_jsonl_line,
    normalize_lifecycle_state,
)
from agent_retrieval.compiler.resolve import atomic_write

_BULLET_META_RE: Final = re.compile(
    r"^-\s+(?:`([^`]*)`\s*)?(?:\(([^)]*)\)\s*)?\[([^\]]+)\]\s*:?\s*(.*)$"
)


def _infer_doc_partition_key(doc: dict[str, Any], benchmark: str) -> tuple[str, str]:
    """Resolve `(partition_key, scope_group)` for a doc without needing LLM pass artifacts."""
    meta = doc.get("native_metadata") or {}
    if meta.get("partition_key"):
        pk = str(meta["partition_key"])
        sg = str(meta.get("scope_group") or pk.split("::", 1)[-1])
        return pk, sg

    b = benchmark.lower()
    did = str(doc.get("doc_id") or "")
    if "locomo" in b:
        sid = str(meta.get("sample_id") or did.split("__", 1)[0])
        return f"locomo::{sid}", sid
    if "herb" in b:
        prod = str(meta.get("product") or (did.split("/", 1)[0] if "/" in did else "unknown"))
        return f"herb::{prod}", prod
    if "memoryagentbench" in b:
        m = re.match(r"^(mab_(?:ar|cr|lru)_r\d+)__", did)
        rid = m.group(1) if m else str(meta.get("source") or "mab")
        return f"mab::{rid}", rid
    if "longmemeval" in b:
        sid = str(meta.get("source_session_id") or did)
        return f"{b}::{sid}", sid
    return f"{b}::global", b


def _extract_bullets_and_enrich_wiki_card(doc: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """Parse Section 2/3 bullets into `kg_events`, inject `## 2b` if needed, preserve byte ptrs."""
    raw_txt = str(doc.get("raw_utf8_text") or "")
    lines = raw_txt.splitlines()
    if not lines:
        return [], False

    meta = doc.setdefault("native_metadata", {})
    pk = str(meta.get("partition_key") or "")
    wiki_doc_id = str(doc.get("doc_id") or "")
    entity_name = lines[0][2:].strip() if lines[0].startswith("# ") else str(doc.get("title") or wiki_doc_id)
    entity_type = "CONCEPT"
    for ln in lines[:16]:
        if "| Type: `" in ln:
            m_t = re.search(r"Type:\s*`([^`]+)`", ln)
            if m_t:
                entity_type = m_t.group(1).strip()
                break

    sec2_bullets: list[tuple[str, str, list[tuple[str, int, int, int, int]], str]] = []
    sec3_bullets: list[tuple[str, str, str, str, str, list[tuple[str, int, int, int, int]], str]] = []
    section = ""
    for ln in lines:
        s = ln.strip()
        if s.startswith("## "):
            section = s
            continue
        if not s.startswith("- "):
            continue
        if not (section.startswith("## 2.") or section.startswith("## 3.")):
            continue
        cites = [
            (m.group(1).strip(), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
            for m in _SRC_CITE_RE.finditer(s)
        ]
        plain = _SRC_CITE_RE.sub("", s).strip()
        m_b = _BULLET_META_RE.match(plain)
        if not m_b:
            continue
        iso_date = (m_b.group(1) or "").strip()
        disp_time = (m_b.group(2) or iso_date).strip()
        bracket_inner = (m_b.group(3) or "").strip()
        body_text = (m_b.group(4) or "").strip()

        parts = [p.strip() for p in bracket_inner.split("|")]
        raw_state = parts[0].split(" ", 1)[0].strip().upper() if parts else "CONFIRMED_FACT"
        actor = ""
        for p in parts[1:]:
            if p.lower().startswith("actor="):
                actor = p.split("=", 1)[1].strip()

        rationale = ""
        if " | rationale=" in body_text:
            body_text, rationale = body_text.split(" | rationale=", 1)
            body_text = body_text.strip()
            rationale = rationale.strip()

        if section.startswith("## 2."):
            sec2_bullets.append((raw_state, body_text, cites, s))
        else:
            sec3_bullets.append((iso_date, disp_time, raw_state, actor, body_text, rationale, cites, s))

    failure_count = sum(1 for _, _, st, _, _, _, _, _ in sec3_bullets if st in _FAILURE_STATES)
    if failure_count == 0:
        failure_count = sum(1 for st, _, _, _ in sec2_bullets if st in _FAILURE_STATES)

    kg_events: list[dict[str, Any]] = []
    dead_end_lines: list[str] = []

    for idx, (iso_date, disp_time, raw_st, actor, body_text, rationale, cites, orig_line) in enumerate(sec3_bullets):
        norm_st = normalize_lifecycle_state(
            raw_st,
            repeated_failure_count=failure_count if raw_st in _FAILURE_STATES else 0,
        )
        src_doc, l1, l2, sb, eb = cites[0] if cites else ("", 1, 1, 0, 0)
        ev_seed = f"{pk}|{wiki_doc_id}|evo|{idx}|{iso_date}|{src_doc}|{l1}"
        kg_events.append(
            {
                "event_id": f"kgev_{hashlib.sha1(ev_seed.encode('utf-8')).hexdigest()[:16]}",
                "partition_key": pk,
                "wiki_doc_id": wiki_doc_id,
                "entity_name": entity_name,
                "entity_type": entity_type,
                "iso_date": iso_date,
                "display_time": disp_time,
                "lifecycle_state": norm_st,
                "actor": actor,
                "summary": body_text,
                "rationale": rationale,
                "source_doc_id": src_doc,
                "start_line": l1,
                "end_line": l2,
                "start_byte": sb,
                "end_byte": eb,
            }
        )
        if raw_st in _DEAD_END_STATES:
            cite_tail = " ".join(
                f"[[source: {d}#L{a}-L{b} (bytes {s0}..{e0})]]" for d, a, b, s0, e0 in cites
            )
            tag = f"REPEATED_FAILURE (x{failure_count})" if norm_st == "REPEATED_FAILURE" else norm_st
            rat_s = f" | rationale={rationale}" if rationale else ""
            dead_end_lines.append(f"- `{iso_date}` [{tag}]: {body_text}{rat_s} {cite_tail}".rstrip())

    if not kg_events:
        for idx, (raw_st, body_text, cites, _) in enumerate(sec2_bullets):
            norm_st = normalize_lifecycle_state(raw_st)
            src_doc, l1, l2, sb, eb = cites[0] if cites else ("", 1, 1, 0, 0)
            ev_seed = f"{pk}|{wiki_doc_id}|snap|{idx}|{src_doc}|{l1}"
            kg_events.append(
                {
                    "event_id": f"kgev_{hashlib.sha1(ev_seed.encode('utf-8')).hexdigest()[:16]}",
                    "partition_key": pk,
                    "wiki_doc_id": wiki_doc_id,
                    "entity_name": entity_name,
                    "entity_type": entity_type,
                    "iso_date": "",
                    "display_time": "",
                    "lifecycle_state": norm_st,
                    "actor": "",
                    "summary": body_text,
                    "rationale": "",
                    "source_doc_id": src_doc,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )
            if raw_st in _DEAD_END_STATES:
                cite_tail = " ".join(
                    f"[[source: {d}#L{a}-L{b} (bytes {s0}..{e0})]]" for d, a, b, s0, e0 in cites
                )
                dead_end_lines.append(f"- [{norm_st}]: {body_text} {cite_tail}".rstrip())

    meta["kg_events_json"] = json.dumps(kg_events, ensure_ascii=False)

    modified = False
    valid_dates = sorted({e["iso_date"] for e in kg_events if e["iso_date"] and e["iso_date"] != "0000-00-00"})
    try:
        linked_docs = json.loads(str(meta.get("linked_doc_ids_json") or "[]"))
    except json.JSONDecodeError:
        linked_docs = []

    if sec3_bullets and "- Timeline Coverage:" not in raw_txt:
        span = (
            f" ({valid_dates[0]} .. {valid_dates[-1]})"
            if len(valid_dates) >= 2
            else (f" ({valid_dates[0]})" if valid_dates else "")
        )
        cov_line = f"- Timeline Coverage: {len(sec3_bullets)} event(s){span} | Sources: {len(linked_docs)} doc(s)"
        new_lines: list[str] = []
        inserted_cov = False
        for ln in lines:
            new_lines.append(ln)
            if not inserted_cov and ln.startswith("- Aliases:"):
                new_lines.append(cov_line)
                inserted_cov = True
        if inserted_cov:
            lines = new_lines
            raw_txt = "\n".join(lines) + "\n"
            modified = True

    if dead_end_lines and "## 2b. Known Dead Ends" not in raw_txt:
        m_sec3 = re.search(r"(?m)^## 3\.\s+", raw_txt)
        sec2b_block = "## 2b. Known Dead Ends & Superseded Paths\n" + "\n".join(dead_end_lines) + "\n\n"
        if m_sec3:
            raw_txt = raw_txt[: m_sec3.start()] + sec2b_block + raw_txt[m_sec3.start() :]
        else:
            raw_txt = raw_txt.rstrip() + "\n\n" + sec2b_block
        modified = True

    if modified:
        doc["raw_utf8_text"] = raw_txt if raw_txt.endswith("\n") else raw_txt + "\n"

    return kg_events, bool(dead_end_lines)


def _load_scope_query_ids(scope_raw: str | None, scope_file: Path | None) -> set[str] | None:
    out: set[str] = set()
    if scope_raw:
        for item in scope_raw.split(","):
            if item.strip():
                out.add(item.strip())
    if scope_file:
        data = json.loads(scope_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item.strip():
                    out.add(item.strip())
                elif isinstance(item, dict) and item.get("query_id"):
                    out.add(str(item["query_id"]).strip())
        elif isinstance(data, dict) and isinstance(data.get("query_ids"), list):
            for item in data["query_ids"]:
                if str(item).strip():
                    out.add(str(item).strip())
    return out or None


def enrich_corpus_v11(
    *,
    input_dir: Path,
    output_dir: Path,
    benchmark: str,
    scope_query_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministically upgrade a normalized/compiled corpus with v1.1 metadata & `kg_events`."""
    t0 = time.monotonic()
    corpus_in = input_dir / "corpus.normalized.jsonl"
    if not corpus_in.is_file():
        raise FileNotFoundError(f"Missing corpus JSONL: {corpus_in}")

    all_docs: list[dict[str, Any]] = []
    with corpus_in.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_docs.append(json.loads(line))

    if scope_query_ids:
        q_path = input_dir / "queries.dev.normalized.jsonl"
        allowed_raw: set[str] = set()
        if q_path.is_file():
            with q_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    q = json.loads(line)
                    if str(q.get("query_id") or "") in scope_query_ids:
                        for did in q.get("scoped_doc_ids") or []:
                            allowed_raw.add(str(did))
        docs: list[dict[str, Any]] = []
        for d in all_docs:
            did = str(d.get("doc_id") or "")
            nm = d.get("native_metadata") or {}
            pk = str(nm.get("partition_key") or "")
            sg = str(nm.get("scope_group") or "")
            if did in allowed_raw or (sg and sg in scope_query_ids) or any(pk.endswith(f"::{qid}") for qid in scope_query_ids):
                docs.append(d)
                continue
            if nm.get("doc_kind") == "wiki_card":
                try:
                    lds = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
                except json.JSONDecodeError:
                    lds = []
                if any(str(ld) in allowed_raw for ld in lds):
                    docs.append(d)
    else:
        docs = all_docs

    docs_by_pk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pk_info: dict[str, tuple[str, str]] = {}
    for d in docs:
        pk, sg = _infer_doc_partition_key(d, benchmark)
        docs_by_pk[pk].append(d)
        pk_info[str(d["doc_id"])] = (pk, sg)

    alias_by_pk = {
        pk: build_partition_identity_alias_map(pdocs) for pk, pdocs in docs_by_pk.items()
    }

    wiki_cards_enriched = 0
    kg_events_emitted = 0
    dead_end_cards = 0
    docs_with_dates = 0
    docs_with_actors = 0

    for d in docs:
        did = str(d["doc_id"])
        pk, sg = pk_info[did]
        nm = d.setdefault("native_metadata", {})

        is_wiki_entity = (
            nm.get("doc_kind") == "wiki_card" and nm.get("wiki_card_type") == "entity_evolution"
        ) or did.startswith("wiki_entity::")
        if is_wiki_entity:
            kg_evs, has_dead = _extract_bullets_and_enrich_wiki_card(d)
            wiki_cards_enriched += 1
            kg_events_emitted += len(kg_evs)
            if has_dead:
                dead_end_cards += 1

        canon = extract_canonical_metadata(
            d,
            partition_key=pk,
            scope_group=sg,
            alias_map=alias_by_pk.get(pk),
        )
        if is_wiki_entity and nm.get("kg_events_json"):
            try:
                parsed_evs = json.loads(str(nm["kg_events_json"]))
                dates = sorted(
                    {str(e.get("iso_date") or "") for e in parsed_evs if e.get("iso_date") and e.get("iso_date") != "0000-00-00"}
                )
                actors = list(
                    dict.fromkeys(
                        str(e.get("actor") or "").strip() for e in parsed_evs if str(e.get("actor") or "").strip()
                    )
                )[:12]
                if dates:
                    canon["created_date"] = dates[-1]
                if actors:
                    canon["participants"] = actors
            except json.JSONDecodeError:
                pass
        attach_canonical_metadata(d, canon)
        if canon.get("created_date"):
            docs_with_dates += 1
        if canon.get("participants"):
            docs_with_actors += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_corpus = output_dir / f"corpus.normalized.jsonl.tmp.{os.getpid()}"
    with tmp_corpus.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(_dump_jsonl_line(d))
    os.replace(tmp_corpus, output_dir / "corpus.normalized.jsonl")

    copied_side_files: list[str] = []
    for fname in (
        "queries.dev.normalized.jsonl",
        "queries.holdout.normalized.jsonl",
        "queries.test.normalized.jsonl",
        "queries.wixqa_79.normalized.jsonl",
        "manifest.json",
        "haystack_doc_ids.json",
        "sag2_corpus_doc_ids.json",
        "w14_m1_build_report.json",
    ):
        src = input_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)
            copied_side_files.append(fname)

    n_docs = len(docs)
    report = {
        "schema_version": "v1.1.enrich.v1",
        "benchmark": benchmark,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "scoped_queries": len(scope_query_ids) if scope_query_ids else None,
        "docs_enriched": n_docs,
        "partitions": len(docs_by_pk),
        "wiki_cards_enriched": wiki_cards_enriched,
        "kg_events_emitted": kg_events_emitted,
        "dead_end_cards": dead_end_cards,
        "canonical_metadata_coverage": round(n_docs / max(1, n_docs), 4),
        "created_date_coverage": round(docs_with_dates / max(1, n_docs), 4),
        "participants_coverage": round(docs_with_actors / max(1, n_docs), 4),
        "copied_side_files": copied_side_files,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    atomic_write(
        output_dir / "v11_enrich_report.json",
        json.dumps(report, ensure_ascii=False, indent=2),
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-LLM deterministic v1.1 Metadata & Event-Timeline Wiki enricher"
    )
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scope-query-ids", default=None)
    parser.add_argument("--scope-query-ids-file", default=None)
    args = parser.parse_args(argv)

    scope_ids = _load_scope_query_ids(
        args.scope_query_ids,
        Path(args.scope_query_ids_file) if args.scope_query_ids_file else None,
    )
    rep = enrich_corpus_v11(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        benchmark=args.benchmark,
        scope_query_ids=scope_ids,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
