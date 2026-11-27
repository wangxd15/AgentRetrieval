"""Normalization adapters for HERB, QASPER, LoCoMo, and MemoryAgentBench (Stage W8.5)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from agent_retrieval.benchmarks import herb as herb_adapter
from agent_retrieval.benchmarks.normalize_unified import (
    DEFAULT_DATASETS_ROOT,
    NORMALIZER_SEED,
    SPLIT_QUOTAS,
    SplitCounts,
    _finalize_manifest,
    _normalize_answers,
    _write_jsonl_rows,
    stratified_split_indices,
)

NEW_BENCHMARKS = ("herb", "qasper", "locomo", "memoryagentbench")
SPLIT_QUOTAS.update(
    {
        "herb": SplitCounts(dev=80, holdout=79, test=79),
        "qasper": SplitCounts(dev=335, holdout=335, test=335),
        "locomo": SplitCounts(dev=400, holdout=586, test=1000),
        "memoryagentbench": SplitCounts(dev=210, holdout=400, test=1061),
    }
)

_LOCOMO_DIA_RE = re.compile(r"D:?(\d+):0*(\d+)")
_HERB_EID_RE = re.compile(r"\beid_[A-Za-z0-9_]+\b")
_HERB_CUST_RE = re.compile(r"\bCUST-\d+\b")
_HERB_REPO_RE = re.compile(r"github\.com/[A-Za-z0-9_.-]+/([A-Za-z0-9_.-]+)", re.IGNORECASE)
_HERB_CODENAME_RE = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]{2,}\b|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]+\b")
_HERB_INTRO_LINE_RE = re.compile(
    r"^(?:here (?:is|are)|based on|the following|below (?:is|are)|summary|in summary)\b.*:$",
    re.IGNORECASE,
)
_MAB_AR_SOURCES = frozenset({"ruler_qa1_197K", "ruler_qa2_421K", "eventqa_131072"})
_MAB_CR_SOURCES = frozenset(
    {
        "factconsolidation_sh_32k",
        "factconsolidation_sh_64k",
        "factconsolidation_mh_32k",
        "factconsolidation_mh_64k",
    }
)
_MAB_LRU_SOURCES = frozenset({"detective_qa"})
_MAB_TTL_SOURCES = frozenset(
    {
        "icl_banking77_5900shot_balance",
        "icl_clinic150_7050shot_balance",
        "icl_nlu_8296shot_balance",
        "icl_trec_coarse_6600shot_balance",
        "icl_trec_fine_6400shot_balance",
    }
)
_MAB_BASE_DEV_SIZE = 160
_MAB_BASE_HOLDOUT_SIZE = 300
_MAB_TTL_DEV_SIZE = 50
_MAB_TTL_HOLDOUT_SIZE = 100


def _segment_stream_into_episodes(text: str, *, max_chars: int = 3500) -> list[str]:
    """Split a long memory stream into ~3,500-char boundary-aligned episodes."""
    stripped = text.strip()
    if not stripped:
        return []
    blocks = re.split(
        r"(?=\nDocument \d+:|\nCHAPTER\s+[IVXLC0-9]+|\nPart\s+[A-Za-z0-9]+)",
        stripped,
    )
    raw_units: list[str] = []
    for blk in blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        if len(blk_s) <= max_chars:
            raw_units.append(blk_s)
            continue
        cur: list[str] = []
        cur_len = 0
        for line in blk_s.split("\n"):
            add_len = len(line) + 1
            if cur and cur_len + add_len > max_chars:
                raw_units.append("\n".join(cur))
                cur = [line]
                cur_len = len(line)
            else:
                cur.append(line)
                cur_len += add_len
        if cur:
            raw_units.append("\n".join(cur))

    episodes: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in raw_units:
        add_len = len(unit) + 2
        if buf and buf_len + add_len > max_chars:
            episodes.append("\n\n".join(buf))
            buf = [unit]
            buf_len = len(unit)
        elif len(unit) > max_chars:
            if buf:
                episodes.append("\n\n".join(buf))
                buf = []
                buf_len = 0
            for pos in range(0, len(unit), max_chars):
                episodes.append(unit[pos : pos + max_chars])
        else:
            buf.append(unit)
            buf_len += add_len
    if buf:
        episodes.append("\n\n".join(buf))
    return episodes


def _split_herb_answer_into_nuggets(answer: str, *, max_nuggets: int = 10) -> list[str]:
    """Decompose a multi-bullet or paragraph HERB reference answer into atomic claims."""
    raw = answer.strip()
    if not raw:
        return []
    nuggets: list[str] = []
    seen: set[str] = set()
    for raw_line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", raw_line).strip()
        if len(line) < 8 or _HERB_INTRO_LINE_RE.match(line):
            continue
        key = line.lower()
        if key not in seen:
            seen.add(key)
            nuggets.append(line)
    if not nuggets or (len(nuggets) == 1 and len(nuggets[0]) > 180):
        candidate_text = nuggets[0] if len(nuggets) == 1 else raw
        sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", candidate_text)
            if len(s.strip()) >= 8 and not _HERB_INTRO_LINE_RE.match(s.strip())
        ]
        if len(sents) > 1:
            nuggets = sents
    if not nuggets:
        return [raw]
    return nuggets[:max_nuggets]


def _load_herb_metadata_lookups(
    meta_dir: Path,
) -> tuple[
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
    dict[str, list[str]],
    dict[str, Any],
]:
    """Load allowed HERB metadata files ONLY (never Oracle product team/customers)."""
    emp_path = meta_dir / "employee.json"
    cust_path = meta_dir / "customers_data.json"
    sf_path = meta_dir / "salesforce_team.json"
    for p in (emp_path, cust_path, sf_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing HERB metadata file: {p}")

    raw_emp = json.loads(emp_path.read_text(encoding="utf-8"))
    raw_cust = json.loads(cust_path.read_text(encoding="utf-8"))
    raw_sf = json.loads(sf_path.read_text(encoding="utf-8"))

    emp_map: dict[str, dict[str, str]] = {}
    if isinstance(raw_emp, dict):
        for eid, info in raw_emp.items():
            if not isinstance(info, dict):
                continue
            eid_str = str(info.get("employee_id") or eid).strip()
            emp_map[eid_str] = {
                "employee_id": eid_str,
                "name": str(info.get("name") or "").strip(),
                "role": str(info.get("role") or "").strip(),
                "location": str(info.get("location") or "").strip(),
                "org": str(info.get("org") or "").strip(),
            }

    cust_map: dict[str, dict[str, str]] = {}
    if isinstance(raw_cust, list):
        for item in raw_cust:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id") or "").strip()
            if cid:
                cust_map[cid] = {
                    "id": cid,
                    "name": str(item.get("name") or "").strip(),
                    "role": str(item.get("role") or "").strip(),
                    "company": str(item.get("company") or "").strip(),
                }

    # Walk salesforce_team hierarchy to capture org leadership & reporting paths per eid.
    org_links: dict[str, list[str]] = defaultdict(list)

    def _walk_sf(node: Any, chain: list[str]) -> None:
        if isinstance(node, list):
            for child in node:
                _walk_sf(child, chain)
            return
        if not isinstance(node, dict):
            return
        eid = str(node.get("employee_id") or "").strip()
        name = str(node.get("name") or "").strip()
        role = str(node.get("role") or "").strip()
        org = str(node.get("org") or "").strip()
        loc = str(node.get("location") or "").strip()
        label = f"{name} ({role}{', ' + org if org else ''})".strip()
        if eid and eid not in emp_map:
            emp_map[eid] = {
                "employee_id": eid,
                "name": name,
                "role": role,
                "location": loc,
                "org": org,
            }
        next_chain = [*chain, label] if name else chain
        if eid and chain:
            org_links[eid].append(" > ".join(next_chain))
        for val in node.values():
            if isinstance(val, list):
                _walk_sf(val, next_chain)

    _walk_sf(raw_sf, [])
    raw_meta = {
        "employee": raw_emp,
        "customers_data": raw_cust,
        "salesforce_team": raw_sf,
    }
    return emp_map, cust_map, dict(org_links), raw_meta


def _format_herb_metadata_markdown(stem: str, payload: Any) -> str:
    """Format HERB metadata JSON into chunk-friendly Markdown sections (<=2,500 chars each)."""
    if stem == "employee" and isinstance(payload, dict):
        by_org: dict[str, list[str]] = defaultdict(list)
        for eid in sorted(payload):
            info = payload[eid]
            if not isinstance(info, dict):
                continue
            org = str(info.get("org") or "general").strip()
            line = (
                f"- `{info.get('employee_id', eid)}` | **{info.get('name', '')}** | "
                f"Role: {info.get('role', '')} | Location: {info.get('location', '')} | Org: {org}"
            )
            by_org[org].append(line)
        sections = ["# HERB Employee Directory (`metadata/employee`)"]
        for org in sorted(by_org):
            lines = by_org[org]
            for start in range(0, len(lines), 18):
                part = start // 18 + 1
                suffix = f" (Part {part})" if len(lines) > 18 else ""
                sections.append(f"## Org: {org}{suffix}\n" + "\n".join(lines[start : start + 18]))
        return "\n\n".join(sections)

    if stem == "customers_data" and isinstance(payload, list):
        sections = ["# HERB Customer Directory (`metadata/customers_data`)"]
        lines = [
            f"- `{item.get('id', '')}` | **{item.get('name', '')}** | "
            f"Company: {item.get('company', '')} | Role: {item.get('role', '')}"
            for item in payload
            if isinstance(item, dict)
        ]
        for start in range(0, len(lines), 18):
            sections.append(
                f"## Customers Group {start // 18 + 1}\n" + "\n".join(lines[start : start + 18])
            )
        return "\n\n".join(sections)

    if stem == "salesforce_team" and isinstance(payload, list):
        sections = ["# HERB Organizational Hierarchy (`metadata/salesforce_team`)"]

        def _render_team_node(node: dict[str, Any], depth: int = 0) -> list[str]:
            indent = "  " * depth
            out = [
                f"{indent}- `{node.get('employee_id', '')}` **{node.get('name', '')}** "
                f"({node.get('role', '')}, {node.get('location', '')}, org={node.get('org', '')})"
            ]
            for k, v in node.items():
                if isinstance(v, list) and v:
                    out.append(f"{indent}  - *{k}*:")
                    for child in v:
                        if isinstance(child, dict):
                            out.extend(_render_team_node(child, depth + 2))
            return out

        for idx, vp in enumerate(payload, start=1):
            if not isinstance(vp, dict):
                continue
            org = str(vp.get("org") or f"org_{idx}").strip()
            vp_name = str(vp.get("name") or "").strip()
            lines = _render_team_node(vp, 0)
            for start in range(0, len(lines), 22):
                part = start // 22 + 1
                suffix = f" (Part {part})" if len(lines) > 22 else ""
                sections.append(
                    f"## VP Org: {org} — {vp_name}{suffix}\n" + "\n".join(lines[start : start + 22])
                )
        return "\n\n".join(sections)

    return json.dumps(payload, indent=2, ensure_ascii=False)


def normalize_herb(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize HERB (6,362 cited artifacts + 3 Markdown metadata + 30 Entity<=>Artifact maps)."""
    herb_dir = raw_root / "HERB"
    products_dir = herb_dir / "products"
    meta_dir = herb_dir / "metadata"
    if not products_dir.is_dir():
        raise FileNotFoundError(f"Missing HERB products/ dir: {products_dir}")

    emp_map, cust_map, org_links, raw_meta_objs = _load_herb_metadata_lookups(meta_dir)

    out_dir = out_root / "herb"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_sources: list[str] = []
    cited_doc_ids: set[str] = set()
    raw_questions: list[dict[str, Any]] = []
    strata: list[str] = []
    loaded_products: list[tuple[str, str, dict[str, list[object]]]] = []

    for prod_path in sorted(products_dir.glob("*.json")):
        rel_name = f"products/{prod_path.name}"
        raw_sources.append(str(prod_path))
        product = prod_path.stem
        # Obey HERB RAG rule: never read or pass Oracle product["team"] / product["customers"].
        full_data = herb_adapter._load_product(prod_path.read_bytes(), rel_name)
        safe_data = {
            k: v
            for k, v in full_data.items()
            if k not in ("team", "customers")
        }
        loaded_products.append((product, rel_name, safe_data))
        for q_idx, q_text, answer, citations in herb_adapter._content_questions(
            product, full_data, rel_name
        ):
            gold_ids = [f"{product}/{cid}" for cid in citations]
            cited_doc_ids.update(gold_ids)
            qid = f"herb_{product}_{q_idx:03d}"
            raw_questions.append(
                {
                    "query_id": qid,
                    "product": product,
                    "question": q_text,
                    "answer": answer,
                    "gold_ids": gold_ids,
                }
            )
            strata.append(product)

    corpus_rows: list[dict[str, Any]] = []
    emitted_ids: set[str] = set()
    source_type_counts: Counter[str] = Counter()

    for product, rel_name, data in loaded_products:
        obs_eids: dict[str, list[str]] = defaultdict(list)
        obs_custs: dict[str, list[str]] = defaultdict(list)
        obs_channels: dict[str, list[str]] = defaultdict(list)
        obs_repos: Counter[str] = Counter()
        obs_codenames: Counter[str] = Counter()
        non_slack_artifacts: list[tuple[str, str, str]] = []
        channel_rep_links: list[dict[str, str]] = []

        for kind in herb_adapter.KINDS:
            for record in data.get(kind, []):
                if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                    continue
                doc_id = f"{product}/{record['id']}"
                if doc_id not in cited_doc_ids or doc_id in emitted_ids:
                    continue
                emitted_ids.add(doc_id)
                title, body = herb_adapter._render(kind, record, rel_name)
                combined_scan = f"{title}\n{body}"

                found_eids = list(dict.fromkeys(_HERB_EID_RE.findall(combined_scan)))
                found_custs = list(dict.fromkeys(_HERB_CUST_RE.findall(combined_scan)))
                for eid in found_eids:
                    if doc_id not in obs_eids[eid]:
                        obs_eids[eid].append(doc_id)
                for cid in found_custs:
                    if doc_id not in obs_custs[cid]:
                        obs_custs[cid].append(doc_id)
                for repo in _HERB_REPO_RE.findall(combined_scan):
                    obs_repos[repo] += 1
                for cname in _HERB_CODENAME_RE.findall(combined_scan):
                    if cname != product and len(cname) >= 5:
                        obs_codenames[cname] += 1

                if kind == "slack":
                    ch_list = obs_channels[title]
                    if not ch_list:
                        channel_rep_links.append(
                            {
                                "target_doc_id": doc_id,
                                "target_title": f"[{product} | slack] {title}",
                            }
                        )
                    ch_list.append(doc_id)
                else:
                    non_slack_artifacts.append((kind, doc_id, title))

                resolved_people: list[str] = []
                for eid in found_eids[:8]:
                    emp = emp_map.get(eid)
                    if emp and emp.get("name"):
                        parts = [emp["name"]]
                        if emp.get("role"):
                            parts.append(emp["role"])
                        if emp.get("org"):
                            parts.append(emp["org"])
                        resolved_people.append(f"{eid} ({', '.join(parts)})")
                    else:
                        resolved_people.append(eid)

                resolved_customers: list[str] = []
                for cid in found_custs[:8]:
                    cu = cust_map.get(cid)
                    if cu and cu.get("name"):
                        resolved_customers.append(
                            f"{cid} ({cu['name']}, {cu.get('role', '')} at {cu.get('company', '')})"
                        )
                    else:
                        resolved_customers.append(cid)

                map_doc_id = f"herb_map/{product}"
                header_lines = [
                    f"# [{product} | {kind}] {title}".strip(),
                    "",
                    "[Artifact Metadata]",
                    f"- Product: {product}",
                    f"- Artifact ID: {doc_id} | Source Type: {kind}",
                ]
                if resolved_people:
                    header_lines.append(f"- Resolved Participants: {'; '.join(resolved_people)}")
                if resolved_customers:
                    header_lines.append(f"- Resolved Customers: {'; '.join(resolved_customers)}")
                header_lines.append(
                    f"- Product Navigation Map: [{map_doc_id}] {product} Entity & Artifact Map"
                )
                enriched_body = "\n".join(header_lines) + "\n\n" + body

                source_type_counts[kind] += 1
                corpus_rows.append(
                    {
                        "benchmark_id": "herb",
                        "doc_id": doc_id,
                        "source_uri": f"herb://{rel_name}#{record['id']}",
                        "doc_type": "MARKDOWN",
                        "title": f"[{product} | {kind}] {title}".strip(),
                        "raw_utf8_text": enriched_body,
                        "native_metadata": {
                            "product": product,
                            "source_type": kind,
                            "doc_kind": "product_artifact",
                            "out_links_json": json.dumps(
                                [
                                    {
                                        "target_doc_id": map_doc_id,
                                        "target_title": f"{product} Entity & Artifact Map",
                                    }
                                ],
                                ensure_ascii=False,
                            ),
                        },
                    }
                )

        # Build compact Entity <=> Artifact navigation map strictly from cited artifacts + metadata/
        map_doc_id = f"herb_map/{product}"
        top_codenames = [
            f"{name} ({cnt})" for name, cnt in obs_codenames.most_common(12) if cnt >= 2
        ] or [name for name, _ in obs_codenames.most_common(8)]
        top_repos = [f"{r} ({cnt})" for r, cnt in obs_repos.most_common(6)]
        codename_str = ", ".join(top_codenames) if top_codenames else "none"
        repo_str = ", ".join(top_repos) if top_repos else "none"
        chan_str = ", ".join(sorted(obs_channels)[:20]) if obs_channels else "none"
        map_lines = [
            f"# {product} — Entity & Artifact Navigation Map",
            "",
            "> [Navigation Index Only — Read linked primary artifacts before citing claims]",
            "",
            "## Product Overview & Observed Codenames / Channels / Repos",
            f"- Product: {product}",
            f"- Observed Codewords / Project Aliases: {codename_str}",
            f"- Observed GitHub Repositories: {repo_str}",
            f"- Observed Slack Channels ({len(obs_channels)}): {chan_str}",
            "",
            "## Observed Team & Speakers (Resolved via metadata/employee)",
        ]
        if obs_eids:
            for eid in sorted(obs_eids, key=lambda x: len(obs_eids[x]), reverse=True)[:40]:
                emp = emp_map.get(eid)
                if emp and emp.get("name"):
                    emp_desc = (
                        f"**{emp['name']}** — {emp.get('role', '')}, org={emp.get('org', '')}, "
                        f"loc={emp.get('location', '')}"
                    )
                else:
                    emp_desc = eid
                org_note = f" | org_path: {org_links[eid][0]}" if org_links.get(eid) else ""
                art_refs = ", ".join(f"[{d}]" for d in obs_eids[eid][:6])
                cnt = len(obs_eids[eid])
                map_lines.append(
                    f"- `{eid}` ({emp_desc}{org_note}) -> {cnt} artifact(s): {art_refs}"
                )
        else:
            map_lines.append("- (No employee `eid_*` identifiers observed in cited artifacts.)")

        map_lines.extend(["", "## Observed Customers (Resolved via metadata/customers_data)"])
        if obs_custs:
            for cid in sorted(obs_custs, key=lambda x: len(obs_custs[x]), reverse=True)[:30]:
                cu = cust_map.get(cid)
                cu_desc = (
                    f"**{cu['name']}** ({cu.get('role', '')} at {cu.get('company', '')})"
                    if cu and cu.get("name")
                    else cid
                )
                art_refs = ", ".join(f"[{d}]" for d in obs_custs[cid][:6])
                map_lines.append(f"- `{cid}` ({cu_desc}) -> {art_refs}")
        else:
            map_lines.append("- (No `CUST-*` identifiers observed in cited artifacts.)")

        map_lines.extend(
            ["", "## Key Documents, PRs, URLs, Meeting Transcripts & Active Slack Channels"]
        )
        for kind, did, title in non_slack_artifacts[:45]:
            map_lines.append(f"- [{kind}] [{did}] {title}")
        for ch_name in sorted(obs_channels)[:15]:
            dids = obs_channels[ch_name]
            sample_refs = ", ".join(f"[{d}]" for d in dids[:4])
            map_lines.append(
                f"- [slack #{ch_name}] ({len(dids)} msgs): {sample_refs}"
            )

        out_targets: list[dict[str, str]] = [
            {"target_doc_id": did, "target_title": f"[{product} | {kind}] {title}"}
            for kind, did, title in non_slack_artifacts[:12]
        ] + channel_rep_links[:8]
        source_type_counts["corpusmap_hub"] += 1
        corpus_rows.append(
            {
                "benchmark_id": "herb",
                "doc_id": map_doc_id,
                "source_uri": f"herb://map/{product}",
                "doc_type": "MARKDOWN",
                "title": f"[HERB Entity & Artifact Map] {product}",
                "raw_utf8_text": "\n".join(map_lines),
                "native_metadata": {
                    "product": product,
                    "source_type": "corpusmap_hub",
                    "doc_kind": "wiki_card",
                    "is_corpusmap_page": True,
                    "out_links_json": json.dumps(out_targets[:20], ensure_ascii=False),
                },
            }
        )

    for stem in herb_adapter.METADATA_FILES:
        m_path = meta_dir / f"{stem}.json"
        if not m_path.exists():
            raise FileNotFoundError(f"Missing HERB metadata file: {m_path}")
        raw_sources.append(str(m_path))
        doc_id = f"metadata/{stem}"
        md_text = _format_herb_metadata_markdown(stem, raw_meta_objs[stem])
        source_type_counts["metadata"] += 1
        corpus_rows.append(
            {
                "benchmark_id": "herb",
                "doc_id": doc_id,
                "source_uri": f"herb://metadata/{stem}.json",
                "doc_type": "MARKDOWN",
                "title": f"metadata/{stem}",
                "raw_utf8_text": md_text,
                "native_metadata": {
                    "product": "global",
                    "source_type": "metadata",
                    "doc_kind": "metadata_directory",
                },
            }
        )

    corpus_count = _write_jsonl_rows(out_dir / "corpus.normalized.jsonl", corpus_rows)

    quota = SPLIT_QUOTAS["herb"]
    if len(raw_questions) < quota.dev + quota.holdout:
        dev_n = len(raw_questions) // 3
        holdout_n = len(raw_questions) // 3
    else:
        dev_n, holdout_n = quota.dev, quota.holdout
    assignments = stratified_split_indices(
        strata, dev_size=dev_n, holdout_size=holdout_n, seed=NORMALIZER_SEED
    )
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}

    for rq, split in zip(raw_questions, assignments, strict=True):
        gold_ev = [
            {
                "doc_id": gid,
                "evidence_role": "DIRECT_ANSWER",
                "required_for_full_recall": True,
            }
            for gid in rq["gold_ids"]
        ]
        split_with_ev[split] += 1
        nuggets = _split_herb_answer_into_nuggets(rq["answer"])
        split_rows[split].append(
            {
                "benchmark_id": "herb",
                "split": split,
                "query_id": rq["query_id"],
                "question": rq["question"],
                "eval_track": "COVERAGE_NUGGETS",
                "is_unanswerable": False,
                "gold_answers": [rq["answer"]],
                "gold_nuggets": nuggets,
                "sub_dataset": rq["product"],
                "gold_doc_count": len(gold_ev),
                "gold_evidence": gold_ev,
            }
        )

    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="herb",
        raw_sources=raw_sources,
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={"source_type_counts": dict(sorted(source_type_counts.items()))},
    )


def _format_qasper_paper_markdown(pid: str, pval: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    title = str(pval.get("title") or pid).strip()
    blocks: list[str] = [f"# {title}"]
    abstract = str(pval.get("abstract") or "").strip()
    if abstract:
        blocks.append(f"## Abstract\n{abstract}")
    sections = pval.get("full_text") or []
    for idx, sec in enumerate(sections, start=1):
        sec_name = str(sec.get("section_name") or f"Section {idx}").strip()
        paras = [str(p).strip() for p in (sec.get("paragraphs") or []) if str(p).strip()]
        if paras:
            blocks.append(f"## {sec_name}\n" + "\n\n".join(paras))
    figs_tables = pval.get("figures_and_tables") or []
    ft_lines = []
    for ft in figs_tables:
        if not isinstance(ft, dict):
            continue
        cap = str(ft.get("caption") or "").strip()
        fname = str(ft.get("file") or "").strip()
        if cap:
            ft_lines.append(f"- [{fname}] {cap}" if fname else f"- {cap}")
    if ft_lines:
        blocks.append("## Figures and Tables\n" + "\n".join(ft_lines))
    return (
        "\n\n".join(blocks),
        {
            "paper_id": pid,
            "num_sections": len(sections),
            "num_figures_tables": len(ft_lines),
        },
    )


def _extract_qasper_answers(qa: dict[str, Any]) -> tuple[str, bool, str, list[str]]:
    """Return (sub_dataset, is_unanswerable, eval_track, gold_answers)."""
    raw_list = [a.get("answer") or {} for a in (qa.get("answers") or []) if isinstance(a, dict)]
    extractive_cands: list[str] = []
    yes_no_cands: list[str] = []
    free_cands: list[str] = []
    unans_votes = 0

    for a in raw_list:
        if a.get("unanswerable"):
            unans_votes += 1
            continue
        spans = [str(s).strip() for s in (a.get("extractive_spans") or []) if str(s).strip()]
        if spans:
            joined = ", ".join(spans)
            extractive_cands.append(joined)
            if len(spans) == 1:
                extractive_cands.append(spans[0])
        elif a.get("yes_no") is not None:
            yes_no_cands.append("Yes" if a["yes_no"] else "No")
        elif str(a.get("free_form_answer") or "").strip():
            free_cands.append(str(a["free_form_answer"]).strip())

    if extractive_cands:
        return "extractive", False, "ACCURACY_EXACT", _normalize_answers(extractive_cands)
    if yes_no_cands:
        return "yes_no", False, "ACCURACY_EXACT", _normalize_answers(yes_no_cands)
    if free_cands:
        return "abstractive", False, "COVERAGE_NUGGETS", _normalize_answers(free_cands)
    return "unanswerable", True, "ACCURACY_EXACT", []


def normalize_qasper(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize QASPER dev open-corpus papers (281 full NLP papers, 1,005 QAs)."""
    q_path = raw_root / "qasper" / "qasper-dev-v0.3.json"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing QASPER dev file: {q_path}")

    raw_papers: dict[str, Any] = json.loads(q_path.read_text(encoding="utf-8"))
    out_dir = out_root / "qasper"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    raw_questions: list[dict[str, Any]] = []
    strata: list[str] = []
    type_counts: Counter[str] = Counter()

    for pid in sorted(raw_papers):
        pval = raw_papers[pid]
        title = str(pval.get("title") or pid).strip()
        doc_id = f"qasper_{pid}"
        raw_text, meta = _format_qasper_paper_markdown(pid, pval)
        corpus_rows.append(
            {
                "benchmark_id": "qasper",
                "doc_id": doc_id,
                "source_uri": f"qasper://{pid}",
                "doc_type": "MARKDOWN",
                "title": title,
                "raw_utf8_text": raw_text,
                "native_metadata": meta,
            }
        )
        for qa in pval.get("qas") or []:
            qid_raw = str(qa.get("question_id") or "").strip()
            q_raw = str(qa.get("question") or "").strip()
            if not q_raw:
                continue
            q_text = (
                q_raw
                if title.lower() in q_raw.lower()
                else f'In the paper "{title}": {q_raw}'
            )
            sub_ds, is_unans, eval_track, gold_answers = _extract_qasper_answers(qa)
            type_counts[sub_ds] += 1
            strata.append(sub_ds)
            raw_questions.append(
                {
                    "query_id": f"qasper_{pid}_{qid_raw}",
                    "doc_id": doc_id,
                    "question": q_text,
                    "sub_dataset": sub_ds,
                    "is_unanswerable": is_unans,
                    "eval_track": eval_track,
                    "gold_answers": gold_answers,
                }
            )

    corpus_count = _write_jsonl_rows(out_dir / "corpus.normalized.jsonl", corpus_rows)
    quota = SPLIT_QUOTAS["qasper"]
    assignments = stratified_split_indices(
        strata, dev_size=quota.dev, holdout_size=quota.holdout, seed=NORMALIZER_SEED
    )
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}

    for rq, split in zip(raw_questions, assignments, strict=True):
        gold_ev = (
            []
            if rq["is_unanswerable"]
            else [
                {
                    "doc_id": rq["doc_id"],
                    "evidence_role": "DIRECT_ANSWER",
                    "required_for_full_recall": True,
                }
            ]
        )
        if gold_ev:
            split_with_ev[split] += 1
        row: dict[str, Any] = {
            "benchmark_id": "qasper",
            "split": split,
            "query_id": rq["query_id"],
            "question": rq["question"],
            "eval_track": rq["eval_track"],
            "is_unanswerable": rq["is_unanswerable"],
            "gold_answers": rq["gold_answers"],
            "sub_dataset": rq["sub_dataset"],
            "gold_doc_count": len(gold_ev),
            "gold_evidence": gold_ev,
        }
        if rq["eval_track"] == "COVERAGE_NUGGETS" and rq["gold_answers"]:
            row["gold_nuggets"] = [rq["gold_answers"][0]]
        if rq["is_unanswerable"]:
            row["gold_negative_explanations"] = [
                "The referenced paper does not report enough information to answer this question."
            ]
        split_rows[split].append(row)

    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="qasper",
        raw_sources=[str(q_path)],
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={"answer_type_counts": dict(sorted(type_counts.items()))},
    )


def _format_locomo_session(
    sample_id: str,
    sess_num: int,
    date_label: str,
    turns: list[dict[str, Any]],
    *,
    total_sessions: int = 1,
    prev_doc_id: str | None = None,
    next_doc_id: str | None = None,
) -> dict[str, Any]:
    doc_id = f"{sample_id}__session_{sess_num}"
    speakers: list[str] = []
    nodes: list[dict[str, Any]] = []
    turn_blocks: list[str] = []
    prev_id: str | None = None
    first_speaker: str | None = None

    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("speaker") or "Speaker").strip()
        if speaker and speaker not in speakers:
            speakers.append(speaker)
        if first_speaker is None:
            first_speaker = speaker
        role = "user" if speaker == first_speaker else "assistant"
        dia_id = str(turn.get("dia_id") or f"D{sess_num}:{idx + 1}").strip()
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        blip = str(turn.get("blip_caption") or "").strip()
        turn_body = (
            f"[{dia_id}] [{speaker} | {date_label}] {text}"
            if date_label
            else f"[{dia_id}] [{speaker}] {text}"
        )
        if blip:
            turn_body += f" [Shared Image: {blip}]"
        msg_id = f"{doc_id}::m_{idx}"
        node: dict[str, Any] = {
            "msg_id": msg_id,
            "parent_msg_id": prev_id,
            "role": role,
            "epistemic_hint": "USER_QUERY" if role == "user" else "CONFIRMED_FACT",
            "raw_utf8_text": turn_body,
        }
        if date_label:
            node["timestamp"] = date_label
        nodes.append(node)
        turn_blocks.append(turn_body)
        prev_id = msg_id

    if not nodes:
        fallback = f"[{first_speaker or 'Speaker'}] (empty session)"
        nodes.append(
            {
                "msg_id": f"{doc_id}::m_0",
                "parent_msg_id": None,
                "role": "user",
                "epistemic_hint": "USER_QUERY",
                "raw_utf8_text": fallback,
            }
        )
        turn_blocks.append(fallback)

    speaker_label = ", ".join(speakers) if speakers else "Speaker"
    date_part = f" | Date: {date_label}" if date_label else ""
    header = (
        f"# {sample_id} Session {sess_num} of {total_sessions}"
        f"{date_part} | Speakers: {speaker_label}"
    )
    prev_ref = prev_doc_id or "none"
    next_ref = next_doc_id or "none"
    chron_ctx = f"[Chronological Context: Prev={prev_ref} | Next={next_ref}]"
    blocks = [header, chron_ctx, *turn_blocks]

    neighbor_links: list[dict[str, str]] = []
    if prev_doc_id:
        neighbor_links.append(
            {
                "target_doc_id": prev_doc_id,
                "target_title": f"{sample_id} Previous Chronological Session",
            }
        )
    if next_doc_id:
        neighbor_links.append(
            {
                "target_doc_id": next_doc_id,
                "target_title": f"{sample_id} Next Chronological Session",
            }
        )

    title = (
        f"{sample_id} Session {sess_num} ({date_label})"
        if date_label
        else f"{sample_id} Session {sess_num}"
    )
    meta_dict: dict[str, Any] = {
        "sample_id": sample_id,
        "session_num": sess_num,
        "total_sessions": total_sessions,
        "session_date": date_label,
        "speakers": speaker_label,
    }
    if neighbor_links:
        meta_dict["out_links_json"] = json.dumps(neighbor_links, ensure_ascii=False)
    return {
        "benchmark_id": "locomo",
        "doc_id": doc_id,
        "source_uri": f"locomo://{sample_id}/session_{sess_num}",
        "doc_type": "AI_CONVERSATION",
        "title": title,
        "raw_utf8_text": "\n\n".join(blocks),
        "conversation_lineage": nodes,
        "native_metadata": meta_dict,
    }


def normalize_locomo(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize LoCoMo multi-session conversational memory benchmark (10 convs, 1,986 QAs)."""
    raw_path = raw_root / "locomo-mc10" / "raw" / "locomo10.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing LoCoMo raw file: {raw_path}")

    convs: list[dict[str, Any]] = json.loads(raw_path.read_text(encoding="utf-8"))
    out_dir = out_root / "locomo"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    raw_questions: list[dict[str, Any]] = []
    strata: list[str] = []
    cat_counts: Counter[str] = Counter()

    for conv_obj in convs:
        sample_id = str(conv_obj["sample_id"]).strip()
        conv = conv_obj["conversation"]
        sess_nums = sorted(
            int(k.split("_", 1)[1])
            for k in conv
            if k.startswith("session_")
            and k[len("session_") :].isdigit()
            and isinstance(conv[k], list)
        )
        total_sessions = len(sess_nums)
        conv_doc_ids: list[str] = []
        sess_doc_by_num: dict[int, str] = {}
        for idx_s, s_num in enumerate(sess_nums):
            date_label = str(conv.get(f"session_{s_num}_date_time") or "").strip()
            prev_did = f"{sample_id}__session_{sess_nums[idx_s - 1]}" if idx_s > 0 else None
            next_did = (
                f"{sample_id}__session_{sess_nums[idx_s + 1]}"
                if idx_s + 1 < total_sessions
                else None
            )
            doc = _format_locomo_session(
                sample_id,
                s_num,
                date_label,
                conv[f"session_{s_num}"],
                total_sessions=total_sessions,
                prev_doc_id=prev_did,
                next_doc_id=next_did,
            )
            corpus_rows.append(doc)
            conv_doc_ids.append(doc["doc_id"])
            sess_doc_by_num[s_num] = doc["doc_id"]

        for q_idx, qa in enumerate(conv_obj.get("qa") or []):
            cat = int(qa["category"])
            is_unans = cat == 5
            stratum = f"cat_{cat}_abs" if is_unans else f"cat_{cat}"
            cat_counts[stratum] += 1
            ev_doc_ids: list[str] = []
            seen_ev: set[str] = set()
            if not is_unans:
                for raw_ev in qa.get("evidence") or []:
                    for s_str, _t_str in _LOCOMO_DIA_RE.findall(str(raw_ev)):
                        did = sess_doc_by_num.get(int(s_str))
                        if did and did not in seen_ev:
                            seen_ev.add(did)
                            ev_doc_ids.append(did)
            raw_questions.append(
                {
                    "query_id": f"locomo_{sample_id}_{q_idx:04d}",
                    "question": str(qa["question"]).strip(),
                    "category": cat,
                    "sub_dataset": stratum,
                    "is_unanswerable": is_unans,
                    "gold_answers": [] if is_unans else _normalize_answers([qa.get("answer")]),
                    "scoped_doc_ids": conv_doc_ids,
                    "ev_doc_ids": ev_doc_ids,
                }
            )
            strata.append(stratum)

    corpus_count = _write_jsonl_rows(out_dir / "corpus.normalized.jsonl", corpus_rows)
    quota = SPLIT_QUOTAS["locomo"]
    assignments = stratified_split_indices(
        strata, dev_size=quota.dev, holdout_size=quota.holdout, seed=NORMALIZER_SEED
    )
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}

    for rq, split in zip(raw_questions, assignments, strict=True):
        gold_ev = [
            {
                "doc_id": did,
                "evidence_role": "DIRECT_ANSWER",
                "required_for_full_recall": True,
            }
            for did in rq["ev_doc_ids"]
        ]
        if gold_ev:
            split_with_ev[split] += 1
        eval_track = "COVERAGE_NUGGETS" if rq["category"] == 3 else "ACCURACY_EXACT"
        row: dict[str, Any] = {
            "benchmark_id": "locomo",
            "split": split,
            "query_id": rq["query_id"],
            "question": rq["question"],
            "eval_track": eval_track,
            "is_unanswerable": rq["is_unanswerable"],
            "gold_answers": rq["gold_answers"],
            "scoped_doc_ids": rq["scoped_doc_ids"],
            "sub_dataset": rq["sub_dataset"],
            "gold_doc_count": len(gold_ev),
            "gold_evidence": gold_ev,
        }
        if rq["is_unanswerable"]:
            row["gold_nuggets"] = ["llm_abstention_checker|"]
        elif eval_track == "COVERAGE_NUGGETS" and rq["gold_answers"]:
            row["gold_nuggets"] = [rq["gold_answers"][0]]
        split_rows[split].append(row)

    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="locomo",
        raw_sources=[str(raw_path)],
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={"category_counts": dict(sorted(cat_counts.items()))},
    )


def _mab_stratum(source: str) -> str:
    if source.startswith("ruler_qa1"):
        return "ar_ruler_qa1"
    if source.startswith("ruler_qa2"):
        return "ar_ruler_qa2"
    if source.startswith("eventqa"):
        return "ar_eventqa"
    if source.startswith("factconsolidation_sh"):
        return "cr_fact_sh"
    if source.startswith("factconsolidation_mh"):
        return "cr_fact_mh"
    if source == "icl_banking77_5900shot_balance":
        return "ttl_banking77"
    if source == "icl_clinic150_7050shot_balance":
        return "ttl_clinic150"
    if source == "icl_nlu_8296shot_balance":
        return "ttl_nlu"
    if source == "icl_trec_coarse_6600shot_balance":
        return "ttl_trec_coarse"
    if source == "icl_trec_fine_6400shot_balance":
        return "ttl_trec_fine"
    if source.startswith("icl_"):
        return f"ttl_{source[len('icl_'):]}"
    return f"lru_{source}"


def _clean_mab_question(source: str, raw_q: str) -> str:
    text = raw_q.strip()
    if source == "detective_qa" and "Now Answer the Question:" in text:
        text = text.split("Now Answer the Question:", 1)[1].strip()
        text = re.sub(r"\s*Output:\s*$", "", text).strip()
    elif source in _MAB_TTL_SOURCES and text:
        text = (
            f"{text}\n\n(Retrieval Instruction: Search the in-context labeled examples "
            "(`label: <id>`) across the scoped episodes, match the utterance intent/domain, "
            "and output ONLY the exact integer class label ID inside \\boxed{<label_id>}.)"
        )
    return text


def _normalize_mab_answers(source: str, raw_ans: Any) -> list[str]:
    base = _normalize_answers(raw_ans if isinstance(raw_ans, list) else [raw_ans])
    if source == "detective_qa" and base:
        expanded: list[str] = []
        for item in base:
            expanded.append(item)
            m = re.match(r"^([A-D])\.\s*(.+)$", item)
            if m:
                expanded.append(m.group(2).strip())
                expanded.append(m.group(1).strip())
        return _normalize_answers(expanded)
    return base


def _extract_mab_rows(
    specs: tuple[tuple[str, Path, frozenset[str]], ...],
    *,
    raw_sources: list[str],
    corpus_rows: list[dict[str, Any]],
    source_counts: Counter[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    questions: list[dict[str, Any]] = []
    strata: list[str] = []
    for tag, pf_path, allowed in specs:
        if not pf_path.exists():
            raise FileNotFoundError(f"Missing MemoryAgentBench file: {pf_path}")
        raw_sources.append(str(pf_path))
        tb = pq.read_table(pf_path, columns=["context", "questions", "answers", "metadata"])
        for row_idx in range(tb.num_rows):
            meta = tb["metadata"][row_idx].as_py() or {}
            source = str(meta.get("source") or "").strip()
            if source not in allowed:
                continue
            ctx_text = str(tb["context"][row_idx].as_py() or "")
            episodes = _segment_stream_into_episodes(ctx_text, max_chars=3500)
            total_eps = len(episodes)
            ctx_prefix = f"mab_{tag.lower()}_r{row_idx:03d}"
            scoped_doc_ids = [f"{ctx_prefix}__ep_{ep_idx:03d}" for ep_idx in range(total_eps)]
            concluding_ids = scoped_doc_ids[-2:] if total_eps >= 4 else []

            for ep_idx, ep_text in enumerate(episodes):
                doc_id = scoped_doc_ids[ep_idx]
                header = (
                    f"## {source} — Episode {ep_idx + 1} of {total_eps} "
                    f"(Sequential Order {ep_idx + 1}/{total_eps}; "
                    "later episodes supersede earlier episodes if facts change)"
                )
                extra_banner = ""
                out_links: list[dict[str, str]] = []
                if source == "detective_qa" and ep_idx == 0 and total_eps >= 4:
                    extra_banner = (
                        f"[Narrative Structure: {total_eps} chronological episodes "
                        f"({scoped_doc_ids[0]} .. {scoped_doc_ids[-1]}); the final resolution and "
                        "culprit identity are revealed in the concluding episodes]\n\n"
                    )
                    for cid in concluding_ids:
                        if cid != doc_id:
                            out_links.append(
                                {
                                    "target_doc_id": cid,
                                    "target_title": f"{source} Concluding Episode ({cid})",
                                }
                            )
                if ep_idx + 1 < total_eps:
                    next_id = scoped_doc_ids[ep_idx + 1]
                    if all(x["target_doc_id"] != next_id for x in out_links):
                        out_links.append(
                            {
                                "target_doc_id": next_id,
                                "target_title": f"{source} Episode {ep_idx + 2} of {total_eps}",
                            }
                        )
                nat_meta: dict[str, Any] = {
                    "source": source,
                    "split_bucket": tag,
                    "episode_index": ep_idx,
                    "total_episodes": total_eps,
                    "timestamp": f"ep_{ep_idx:04d}",
                }
                if out_links:
                    nat_meta["out_links_json"] = json.dumps(out_links, ensure_ascii=False)
                corpus_rows.append(
                    {
                        "benchmark_id": "memoryagentbench",
                        "doc_id": doc_id,
                        "source_uri": f"mab://{source}/row_{row_idx}/ep_{ep_idx}",
                        "doc_type": "MARKDOWN",
                        "title": f"{source} Episode {ep_idx + 1} of {total_eps}",
                        "raw_utf8_text": f"{header}\n\n{extra_banner}{ep_text}",
                        "native_metadata": nat_meta,
                    }
                )

            qs = tb["questions"][row_idx].as_py() or []
            ans_list = tb["answers"][row_idx].as_py() or []
            stratum = _mab_stratum(source)
            for q_idx, (q_raw, a_raw) in enumerate(zip(qs, ans_list, strict=True)):
                q_clean = _clean_mab_question(source, str(q_raw))
                g_ans = _normalize_mab_answers(source, a_raw)
                if not q_clean or not g_ans:
                    continue
                source_counts[stratum] += 1
                strata.append(stratum)
                questions.append(
                    {
                        "query_id": f"{ctx_prefix}_q{q_idx:03d}",
                        "question": q_clean,
                        "gold_answers": g_ans,
                        "scoped_doc_ids": scoped_doc_ids,
                        "sub_dataset": stratum,
                    }
                )
    return questions, strata


def normalize_memoryagentbench(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize MemoryAgentBench across all 4 competencies (AR/TTL/LRU/CR), zero leakage."""
    mab_dir = raw_root / "memoryagentbench" / "data"
    base_specs = (
        ("AR", mab_dir / "Accurate_Retrieval-00000-of-00001.parquet", _MAB_AR_SOURCES),
        ("CR", mab_dir / "Conflict_Resolution-00000-of-00001.parquet", _MAB_CR_SOURCES),
        ("LRU", mab_dir / "Long_Range_Understanding-00000-of-00001.parquet", _MAB_LRU_SOURCES),
    )
    ttl_specs = (
        ("TTL", mab_dir / "Test_Time_Learning-00000-of-00001.parquet", _MAB_TTL_SOURCES),
    )
    out_dir = out_root / "memoryagentbench"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_rows: list[dict[str, Any]] = []
    raw_sources: list[str] = []
    source_counts: Counter[str] = Counter()

    # Split base (AR+CR+LRU) and TTL independently so existing 1,171 split IDs stay invariant.
    base_questions, base_strata = _extract_mab_rows(
        base_specs, raw_sources=raw_sources, corpus_rows=corpus_rows, source_counts=source_counts
    )
    ttl_questions, ttl_strata = _extract_mab_rows(
        ttl_specs, raw_sources=raw_sources, corpus_rows=corpus_rows, source_counts=source_counts
    )

    corpus_count = _write_jsonl_rows(out_dir / "corpus.normalized.jsonl", corpus_rows)

    base_dev = (
        _MAB_BASE_DEV_SIZE
        if len(base_questions) >= _MAB_BASE_DEV_SIZE + _MAB_BASE_HOLDOUT_SIZE
        else max(1, len(base_questions) // 4)
    )
    base_holdout = (
        _MAB_BASE_HOLDOUT_SIZE
        if len(base_questions) >= _MAB_BASE_DEV_SIZE + _MAB_BASE_HOLDOUT_SIZE
        else max(1, len(base_questions) // 4)
    )
    base_assignments = stratified_split_indices(
        base_strata, dev_size=base_dev, holdout_size=base_holdout, seed=NORMALIZER_SEED
    )

    ttl_dev = (
        _MAB_TTL_DEV_SIZE
        if len(ttl_questions) >= _MAB_TTL_DEV_SIZE + _MAB_TTL_HOLDOUT_SIZE
        else max(1, len(ttl_questions) // 4)
    )
    ttl_holdout = (
        _MAB_TTL_HOLDOUT_SIZE
        if len(ttl_questions) >= _MAB_TTL_DEV_SIZE + _MAB_TTL_HOLDOUT_SIZE
        else max(1, len(ttl_questions) // 4)
    )
    ttl_assignments = (
        stratified_split_indices(
            ttl_strata, dev_size=ttl_dev, holdout_size=ttl_holdout, seed=NORMALIZER_SEED
        )
        if ttl_questions
        else []
    )

    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}

    for rq, split in (
        list(zip(base_questions, base_assignments, strict=True))
        + list(zip(ttl_questions, ttl_assignments, strict=True))
    ):
        split_rows[split].append(
            {
                "benchmark_id": "memoryagentbench",
                "split": split,
                "query_id": rq["query_id"],
                "question": rq["question"],
                "eval_track": "ACCURACY_EXACT",
                "is_unanswerable": False,
                "gold_answers": rq["gold_answers"],
                "scoped_doc_ids": rq["scoped_doc_ids"],
                "sub_dataset": rq["sub_dataset"],
                "gold_doc_count": 0,
                "gold_evidence": [],
            }
        )

    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="memoryagentbench",
        raw_sources=raw_sources,
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={
            "gold_evidence_available": False,
            "stratum_counts": dict(sorted(source_counts.items())),
        },
    )


def normalize_one(name: str, raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Dispatch normalization for any of the 4 W8.5 new benchmarks."""
    if name == "herb":
        return normalize_herb(raw_root, out_root)
    if name == "qasper":
        return normalize_qasper(raw_root, out_root)
    if name == "locomo":
        return normalize_locomo(raw_root, out_root)
    if name == "memoryagentbench":
        return normalize_memoryagentbench(raw_root, out_root)
    raise ValueError(f"Unsupported new benchmark: {name!r}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Normalize W8.5 new benchmarks.")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(NEW_BENCHMARKS),
        choices=list(NEW_BENCHMARKS),
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--out-root", type=Path, default=None)
    args = parser.parse_args()
    from agent_retrieval.benchmarks.normalize_unified import DEFAULT_VAR_DIR
    out_dir = args.out_root or (DEFAULT_VAR_DIR / "normalized_benchmarks")
    summary = {b: normalize_one(b, args.raw_root, out_dir) for b in args.benchmarks}
    print(
        json.dumps(
            {
                b: {
                    "corpus_doc_count": m["corpus_doc_count"],
                    "query_split_counts": m["query_split_counts"],
                    "doc_recall_denominator_total": m["doc_recall_denominator_total"],
                }
                for b, m in summary.items()
            },
            indent=2,
        )
    )
