"""Partition planning and sliding-window construction with real [PRE_CONTEXT] & [LOOKAHEAD] anchors."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.wiki.common import LineByteIndex, _BOILERPLATE_SKIP_LINE_RE, _NUMBERED_FACT_RE, _TURN_LINE_RE, _parse_sortable_iso_date, _slugify

@dataclass
class DocSliceRef:
    """Binds a window's prompt lines back to an exact raw document + UTF-8 byte interval."""

    doc_id: str
    title: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    anchor_iso: str = ""
    session_label: str = ""


@dataclass
class SlidingWindowUnit:
    unit_id: str
    partition_key: str
    scope_group: str
    benchmark: str
    primary_doc_id: str
    order_key: tuple[int, str, int]
    header_context: str
    pre_context_text: str
    target_numbered_text: str
    lookahead_text: str
    doc_slices: list[DocSliceRef]
    default_line_doc_id: str
    default_start_line: int
    default_end_line: int
    anchor_iso: str = ""
    unit_kind: str = "standard"  # standard | slack_thread | fact_list


@dataclass
class PartitionPlan:
    benchmark: str
    # isolated_conversation | isolated_query_haystack | isolated_episodic_run
    # | isolated_document | shared_enterprise | shared_kb
    isolation_mode: str
    target_doc_ids: set[str]
    partitions: dict[str, list[str]]  # partition_key -> ordered raw doc_ids
    partition_meta: dict[str, dict[str, Any]] = field(default_factory=dict)


def _bm25_blind_query_pool(
    docs: list[dict[str, Any]],
    target_queries: list[dict[str, Any]],
    *,
    docs_by_id: dict[str, dict[str, Any]],
    top_k: int = 15,
) -> set[str]:
    """Select BM25 top-k + 1-hop ``out_links_json`` candidates strictly from question text."""
    if not docs or not target_queries or top_k <= 0:
        return set()

    doc_tfs: list[tuple[str, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for d in docs:
        did = str(d["doc_id"])
        toks = sag2_v1.tokens(f"{d.get('title') or ''} {d.get('raw_utf8_text') or ''}")
        tf = Counter(toks)
        dlen = len(toks)
        doc_tfs.append((did, tf, dlen))
        total_len += dlen
        for term in tf:
            df[term] += 1

    n_docs = len(doc_tfs)
    avg_len = total_len / max(1, n_docs)
    selected: set[str] = set()

    for q in target_queries:
        q_toks = set(sag2_v1.tokens(str(q.get("question") or "")))
        if not q_toks:
            continue
        scored: list[tuple[float, str]] = []
        for did, tf, dlen in doc_tfs:
            score = 0.0
            for t in q_toks:
                if t not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                denom = tf[t] + 1.2 * (0.25 + 0.75 * dlen / max(1.0, avg_len))
                score += idf * tf[t] * 2.2 / denom
            if score > 0.0:
                scored.append((-score, did))
        scored.sort()
        for _, did in scored[:top_k]:
            selected.add(did)
            gmeta = docs_by_id[did].get("native_metadata") or {}
            raw_links = gmeta.get("out_links_json")
            if isinstance(raw_links, str) and raw_links.strip():
                try:
                    for lk in json.loads(raw_links):
                        tgt = str(lk.get("target_doc_id") or "") if isinstance(lk, dict) else ""
                        if tgt and tgt in docs_by_id:
                            selected.add(tgt)
                except json.JSONDecodeError:
                    pass
    return selected


def resolve_partition_plan(
    *,
    benchmark: str,
    docs: list[dict[str, Any]],
    queries: list[dict[str, Any]] | None = None,
    scope_query_ids: set[str] | None = None,
    scope_products: set[str] | None = None,
    scope_runs: set[str] | None = None,
) -> PartitionPlan:
    """Resolve strict isolation boundaries & target document sets per benchmark."""
    b = benchmark.lower()
    docs_by_id = {str(d["doc_id"]): d for d in docs}
    target_doc_ids: set[str] = set()
    partitions: dict[str, list[str]] = defaultdict(list)
    partition_meta: dict[str, dict[str, Any]] = {}

    if "locomo" in b:
        by_sample: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for d in docs:
            did = str(d["doc_id"])
            meta = d.get("native_metadata") or {}
            sid = str(meta.get("sample_id") or did.split("__", 1)[0])
            snum = int(meta.get("session_num") or 0)
            by_sample[sid].append((snum, did))
            target_doc_ids.add(did)
        for sid, pairs in sorted(by_sample.items()):
            pairs.sort()
            pk = f"locomo::{sid}"
            partitions[pk] = [did for _, did in pairs]
            partition_meta[pk] = {"scope_group": sid, "sample_id": sid}
        return PartitionPlan(
            b, "isolated_conversation", target_doc_ids, dict(partitions), partition_meta
        )

    if "longmemeval_v1" in b or "longmemeval_s" in b:
        for q in queries or []:
            qid = str(q.get("query_id") or "")
            if scope_query_ids is not None and qid not in scope_query_ids:
                continue
            scoped = [str(did) for did in (q.get("scoped_doc_ids") or []) if str(did) in docs_by_id]
            if not scoped:
                continue

            # Sort chronologically by timestamp if present in doc title/meta
            def _lme_sort_key(did: str) -> tuple[str, str]:
                d = docs_by_id[did]
                iso = _parse_sortable_iso_date(str(d.get("title") or ""))
                return (iso, did)

            scoped_sorted = sorted(dict.fromkeys(scoped), key=_lme_sort_key)
            pk = f"lme_v1::{qid}"
            partitions[pk] = scoped_sorted
            partition_meta[pk] = {
                "scope_group": qid,
                "query_id": qid,
                "question_time": str(q.get("question_time") or ""),
            }
            target_doc_ids.update(scoped_sorted)
        return PartitionPlan(
            b, "isolated_query_haystack", target_doc_ids, dict(partitions), partition_meta
        )

    if "memoryagentbench" in b:
        by_run: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for d in docs:
            did = str(d["doc_id"])
            m = re.match(r"^(mab_(?:ar|cr|lru)_r\d+)__", did)
            if not m:
                continue
            run_id = m.group(1)
            if scope_runs is not None and run_id not in scope_runs:
                continue
            meta = d.get("native_metadata") or {}
            ep_idx = int(meta.get("episode_index") or 0)
            by_run[run_id].append((ep_idx, did))
            target_doc_ids.add(did)
        for run_id, pairs in sorted(by_run.items()):
            pairs.sort()
            pk = f"mab::{run_id}"
            partitions[pk] = [did for _, did in pairs]
            partition_meta[pk] = {"scope_group": run_id, "run_id": run_id}
        return PartitionPlan(
            b, "isolated_episodic_run", target_doc_ids, dict(partitions), partition_meta
        )

    if "qasper" in b:
        for d in docs:
            did = str(d["doc_id"])
            pk = f"qasper::{did}"
            partitions[pk] = [did]
            partition_meta[pk] = {"scope_group": did}
            target_doc_ids.add(did)
        return PartitionPlan(
            b, "isolated_document", target_doc_ids, dict(partitions), partition_meta
        )

    if "herb" in b:
        by_prod: dict[str, list[str]] = defaultdict(list)
        for d in docs:
            did = str(d["doc_id"])
            meta = d.get("native_metadata") or {}
            if meta.get("source_type") == "corpusmap_hub" or did.startswith("herb_map/"):
                continue
            if meta.get("source_type") == "urls":
                continue
            prod = str(meta.get("product") or (did.split("/", 1)[0] if "/" in did else "unknown"))
            if scope_products is not None and prod not in scope_products:
                continue
            by_prod[prod].append(did)
            target_doc_ids.add(did)
        for prod, dids in sorted(by_prod.items()):
            pk = f"herb::{prod}"
            partitions[pk] = dids
            partition_meta[pk] = {"scope_group": prod, "product": prod}
        return PartitionPlan(
            b, "shared_enterprise", target_doc_ids, dict(partitions), partition_meta
        )

    # Shared KB fallback (`wixqa` etc.): strictly zero-oracle BM25 top-k + 1-hop out_links
    selected: set[str] = set()
    if scope_query_ids is not None and queries:
        target_queries = [q for q in queries if str(q.get("query_id")) in scope_query_ids]
        selected = _bm25_blind_query_pool(docs, target_queries, docs_by_id=docs_by_id, top_k=15)
    else:
        selected = set(docs_by_id)

    pk = f"{b}::kb"
    ordered_kb = sorted(selected)
    partitions[pk] = ordered_kb
    partition_meta[pk] = {"scope_group": b}
    return PartitionPlan(b, "shared_kb", selected, dict(partitions), partition_meta)


def _format_numbered_lines(
    idx: LineByteIndex, start_line: int, end_line: int, *, skip_nav_boilerplate: bool = True
) -> str:
    out: list[str] = []
    for ln_no in range(start_line, end_line + 1):
        txt = idx.lines[ln_no - 1]
        if skip_nav_boilerplate and _BOILERPLATE_SKIP_LINE_RE.match(txt.strip()):
            continue
        if len(txt) > 3500:
            txt = f"{txt[:3400]} ... [LINE_TRUNCATED_FOR_DISPLAY len={len(txt)}]"
        out.append(f"L{ln_no}: {txt}")
    return "\n".join(out)


def _segment_doc_line_ranges(
    idx: LineByteIndex, *, is_dialogue: bool, max_chars: int = 8_000
) -> list[tuple[int, int]]:
    """Split a single document into logical line-boundary ranges without ever mid-line cutting."""
    total_chars = sum(len(ln) + 1 for ln in idx.lines)
    if total_chars <= max_chars or idx.num_lines <= 8:
        return [(1, max(1, idx.num_lines))]

    ranges: list[tuple[int, int]] = []
    cur_start = 1
    cur_chars = 0
    for ln_no, ln_txt in enumerate(idx.lines, start=1):
        is_boundary = (
            (not is_dialogue and ln_txt.startswith("## ") and cur_chars >= 1800)
            or (is_dialogue and _TURN_LINE_RE.match(ln_txt) and cur_chars >= 3600)
            or (cur_chars >= max_chars and cur_chars > 0)
        )

        if is_boundary and ln_no > cur_start:
            ranges.append((cur_start, ln_no - 1))
            cur_start = ln_no
            cur_chars = len(ln_txt) + 1
        else:
            cur_chars += len(ln_txt) + 1
    if cur_start <= idx.num_lines:
        ranges.append((cur_start, idx.num_lines))
    return ranges


def build_sliding_windows(
    *,
    plan: PartitionPlan,
    docs_by_id: dict[str, dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
) -> tuple[list[SlidingWindowUnit], dict[str, dict[str, Any]]]:
    """Construct chronological sliding windows with real pre-context & lookahead anchors."""
    windows: list[SlidingWindowUnit] = []
    doc_primary_iso: dict[str, str] = {}
    parsed_fact_cache: dict[str, dict[str, Any]] = {}

    if plan.benchmark == "herb":
        # Group 1-message Slack docs per product by (channel_title, date_bucket)
        for pk, dids in sorted(plan.partitions.items()):
            prod = str(plan.partition_meta[pk]["scope_group"])
            slack_groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
            non_slack: list[str] = []
            for did in dids:
                d = docs_by_id[did]
                meta = d.get("native_metadata") or {}
                if meta.get("source_type") == "slack":
                    ch = str(d.get("title") or did).split("]", 1)[-1].strip()
                    m_dt = re.search(r"/(\d{8})-", did)
                    db = m_dt.group(1) if m_dt else "00000000"
                    slack_groups[(ch, db)].append((db, did))
                else:
                    non_slack.append(did)

            # Build multi-message Slack channel thread windows with real adjacent message anchors
            for (ch, db), items in sorted(slack_groups.items()):
                items.sort(key=lambda x: x[1])
                ordered_dids = [did for _, did in items]
                # Chunk into windows of up to 10 messages / 5200 chars
                batches: list[list[str]] = []
                cur_b: list[str] = []
                cur_c = 0
                for did in ordered_dids:
                    txt = str(docs_by_id[did]["raw_utf8_text"])
                    if cur_b and (len(cur_b) >= 10 or cur_c + len(txt) > 5200):
                        batches.append(cur_b)
                        cur_b = [did]
                        cur_c = len(txt)
                    else:
                        cur_b.append(did)
                        cur_c += len(txt)
                if cur_b:
                    batches.append(cur_b)

                def _slack_msg_text(did_m: str) -> str:
                    raw_m = str(docs_by_id[did_m]["raw_utf8_text"])
                    lidx_m = line_indexes[did_m]
                    lines_m = [
                        f"L{ln}: {t}"
                        for ln, t in enumerate(lidx_m.lines, start=1)
                        if not _BOILERPLATE_SKIP_LINE_RE.match(t.strip())
                        and not t.startswith("# [")
                    ]
                    ts_m = _parse_sortable_iso_date(raw_m)
                    doc_primary_iso[did_m] = ts_m
                    return (
                        f"[MSG doc_id={did_m} | iso={ts_m} | lines L1..L{lidx_m.num_lines}]\n"
                        + "\n".join(lines_m)
                    )

                for b_idx, batch_dids in enumerate(batches):
                    pre_dids = batches[b_idx - 1][-2:] if b_idx > 0 else []
                    look_dids = batches[b_idx + 1][:2] if b_idx + 1 < len(batches) else []
                    pre_txt = "\n\n".join(_slack_msg_text(d) for d in pre_dids)[:700]
                    look_txt = "\n\n".join(_slack_msg_text(d) for d in look_dids)[:700]
                    target_txt = "\n\n".join(_slack_msg_text(d) for d in batch_dids)
                    slices: list[DocSliceRef] = []
                    for mdid in batch_dids:
                        lidx_m = line_indexes[mdid]
                        slices.append(
                            DocSliceRef(
                                doc_id=mdid,
                                title=str(docs_by_id[mdid].get("title") or mdid),
                                start_line=1,
                                end_line=lidx_m.num_lines,
                                start_byte=0,
                                end_byte=lidx_m.total_bytes,
                                anchor_iso=_parse_sortable_iso_date(
                                    str(docs_by_id[mdid]["raw_utf8_text"])
                                ),
                            )
                        )
                    anchor = _parse_sortable_iso_date(
                        str(docs_by_id[batch_dids[0]]["raw_utf8_text"]),
                        anchor_iso=f"{db[:4]}-{db[4:6]}-{db[6:8]}"
                        if len(db) == 8
                        else "0000-00-00",
                    )
                    windows.append(
                        SlidingWindowUnit(
                            unit_id=f"{pk}::slack::{_slugify(ch)}_{db}_{b_idx}",
                            partition_key=pk,
                            scope_group=prod,
                            benchmark=plan.benchmark,
                            primary_doc_id=batch_dids[0],
                            order_key=(0, f"{anchor}_{ch}", b_idx),
                            header_context=(
                                f"Product={prod} | Channel={ch} | Date={db} "
                                f"| Messages={len(batch_dids)}"
                            ),
                            pre_context_text=pre_txt,
                            target_numbered_text=target_txt,
                            lookahead_text=look_txt,
                            doc_slices=slices,
                            default_line_doc_id=batch_dids[0],
                            default_start_line=1,
                            default_end_line=line_indexes[batch_dids[0]].num_lines,
                            anchor_iso=anchor,
                            unit_kind="slack_thread",
                        )
                    )

            # Non-slack HERB docs (PRs, meetings)
            for did in non_slack:
                d = docs_by_id[did]
                lidx = line_indexes[did]
                meta = d.get("native_metadata") or {}
                st = str(meta.get("source_type") or "doc")
                anchor = _parse_sortable_iso_date(str(d.get("raw_utf8_text") or ""))
                doc_primary_iso[did] = anchor
                ranges = _segment_doc_line_ranges(
                    lidx, is_dialogue=(st == "meeting_transcripts"), max_chars=8_500
                )
                for w_idx, (l1, l2) in enumerate(ranges):
                    pre_txt = (
                        _format_numbered_lines(lidx, ranges[w_idx - 1][0], ranges[w_idx - 1][1])[
                            -650:
                        ]
                        if w_idx > 0
                        else ""
                    )
                    look_txt = (
                        _format_numbered_lines(lidx, ranges[w_idx + 1][0], ranges[w_idx + 1][1])[
                            :650
                        ]
                        if w_idx + 1 < len(ranges)
                        else ""
                    )
                    sb, eb = lidx.span_bytes(l1, l2)
                    windows.append(
                        SlidingWindowUnit(
                            unit_id=f"{pk}::doc::{did}::w{w_idx}",
                            partition_key=pk,
                            scope_group=prod,
                            benchmark=plan.benchmark,
                            primary_doc_id=did,
                            order_key=(1, anchor + did, w_idx),
                            header_context=(
                                f"Product={prod} | SourceType={st} | Doc={did} "
                                f"| Title={d.get('title', '')}"
                            ),
                            pre_context_text=pre_txt,
                            target_numbered_text=_format_numbered_lines(lidx, l1, l2),
                            lookahead_text=look_txt,
                            doc_slices=[
                                DocSliceRef(did, str(d.get("title") or did), l1, l2, sb, eb, anchor)
                            ],
                            default_line_doc_id=did,
                            default_start_line=l1,
                            default_end_line=l2,
                            anchor_iso=anchor,
                            unit_kind="standard",
                        )
                    )
        return windows, parsed_fact_cache

    # All non-HERB benchmarks (`locomo`, `longmemeval_v1`, `memoryagentbench`, `wixqa`, `qasper`)
    seen_doc_windows: dict[str, list[tuple[int, int, str, str]]] = {}
    for pk, dids in sorted(plan.partitions.items()):
        sg = str(plan.partition_meta[pk]["scope_group"])
        is_conv_stream = plan.isolation_mode in ("isolated_conversation", "isolated_query_haystack")
        prior_session_tail = ""
        for seq_idx, did in enumerate(dids):
            d = docs_by_id[did]
            lidx = line_indexes[did]
            meta = d.get("native_metadata") or {}
            doc_type = str(d.get("doc_type") or "")
            raw_txt = str(d.get("raw_utf8_text") or "")

            # Deterministic fast exact parsing for MAB factconsolidation numbered lists (`cr_*`)
            if plan.benchmark == "memoryagentbench" and "factconsolidation" in str(
                meta.get("source") or ""
            ):
                parsed_lines: list[tuple[int, str, str]] = []
                for ln_no, ln_txt in enumerate(lidx.lines, start=1):
                    if m_nf := _NUMBERED_FACT_RE.match(ln_txt.strip()):
                        parsed_lines.append((ln_no, m_nf.group(1), m_nf.group(2).strip()))
                ep_idx = int(meta.get("episode_index") or seq_idx)
                parsed_fact_cache[did] = {
                    "kind": "factconsolidation",
                    "episode_index": ep_idx,
                    "facts": parsed_lines,
                }
                continue

            anchor = _parse_sortable_iso_date(
                str(meta.get("session_date") or d.get("title") or raw_txt[:300])
            )
            doc_primary_iso[did] = anchor
            is_dialogue = doc_type == "AI_CONVERSATION" or "session" in did.lower()
            ranges = _segment_doc_line_ranges(lidx, is_dialogue=is_dialogue, max_chars=7_500)

            next_doc_head = ""
            if is_conv_stream and seq_idx + 1 < len(dids):
                ndid = dids[seq_idx + 1]
                nlidx = line_indexes[ndid]
                next_doc_head = (
                    f"[Next Session {ndid}]\n"
                    + _format_numbered_lines(nlidx, 1, min(6, nlidx.num_lines))[:450]
                )

            for w_idx, (l1, l2) in enumerate(ranges):
                if w_idx > 0:
                    pre_txt = _format_numbered_lines(
                        lidx, ranges[w_idx - 1][0], ranges[w_idx - 1][1]
                    )[-650:]
                elif is_conv_stream and prior_session_tail:
                    pre_txt = prior_session_tail
                else:
                    pre_txt = ""

                if w_idx + 1 < len(ranges):
                    look_txt = _format_numbered_lines(
                        lidx, ranges[w_idx + 1][0], ranges[w_idx + 1][1]
                    )[:650]
                elif next_doc_head:
                    look_txt = next_doc_head
                else:
                    look_txt = ""

                sb, eb = lidx.span_bytes(l1, l2)
                ep_ord = int(meta.get("episode_index") or meta.get("session_num") or seq_idx)
                windows.append(
                    SlidingWindowUnit(
                        unit_id=f"{pk}::{did}::w{w_idx}",
                        partition_key=pk,
                        scope_group=sg,
                        benchmark=plan.benchmark,
                        primary_doc_id=did,
                        order_key=(ep_ord, anchor + did, w_idx),
                        header_context=(
                            f"Partition={pk} | Doc={did} | Title={d.get('title', '')} "
                            f"| DateAnchor={anchor}"
                        ),
                        pre_context_text=pre_txt,
                        target_numbered_text=_format_numbered_lines(lidx, l1, l2),
                        lookahead_text=look_txt,
                        doc_slices=[
                            DocSliceRef(
                                did,
                                str(d.get("title") or did),
                                l1,
                                l2,
                                sb,
                                eb,
                                anchor,
                                str(d.get("title") or did),
                            )
                        ],
                        default_line_doc_id=did,
                        default_start_line=l1,
                        default_end_line=l2,
                        anchor_iso=anchor,
                        unit_kind="standard",
                    )
                )
            if is_conv_stream:
                prior_session_tail = (
                    f"[Prev Session {did} | Date={anchor}]\n"
                    + _format_numbered_lines(lidx, max(1, lidx.num_lines - 6), lidx.num_lines)[
                        -550:
                    ]
                )
            seen_doc_windows.setdefault(did, []).append((seq_idx, 0, pk, anchor))

    return windows, parsed_fact_cache

