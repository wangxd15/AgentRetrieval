"""Unified Stage W-1 benchmark normalization pipeline.

Normalizes MuSiQue, WixQA, LongMemEval-v2, and EnterpriseRAG-Bench into TypeBox-validated JSONL
artifacts aligned strictly with `agent/src/contracts/core-schemas.ts`:
  - `corpus.normalized.jsonl` (`NormalizedCorpusDocSchema`)
  - `queries.{dev,holdout,test}.normalized.jsonl` (`NormalizedEvalQuerySchema`)
  - `manifest.json` (counts, split denominators, SHA-256 digests, and dataset notes)

Zero mutation of source datasets; deterministic splitting with fixed seed `20261114`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

NORMALIZER_SEED = 20261114
from agent_retrieval.config.settings import REPO_ROOT as _REPO_ROOT
DEFAULT_DATASETS_ROOT = Path(os.environ.get("AR_SHARED_DATASETS_DIR") or (_REPO_ROOT / "datasets"))
DEFAULT_VAR_DIR = Path(os.environ.get("AR_VAR_DIR") or (_REPO_ROOT / "var"))
ALL_BENCHMARKS = (
    "musique",
    "wixqa",
    "longmemeval_s",
    "longmemeval_v1",
    "enterpriserag_bench",
    "herb",
    "qasper",
    "locomo",
    "memoryagentbench",
)


@dataclass(frozen=True)
class SplitCounts:
    dev: int
    holdout: int
    test: int


SPLIT_QUOTAS: dict[str, SplitCounts] = {
    "musique": SplitCounts(dev=200, holdout=200, test=4434),
    "wixqa": SplitCounts(dev=100, holdout=100, test=200),
    "longmemeval_s": SplitCounts(dev=100, holdout=100, test=222),
    "longmemeval_v1": SplitCounts(dev=100, holdout=100, test=300),
    "enterpriserag_bench": SplitCounts(dev=150, holdout=150, test=200),
}


def sha1_12(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_list_field(raw: Any) -> list[str]:
    """Parse list-like or stringified Python/JSON list values cleanly into unique-order strings."""
    if raw is None:
        return []
    values: Iterable[Any]
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        parsed: Any = None
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(stripped)
                except (ValueError, SyntaxError):
                    parsed = [stripped]
        else:
            parsed = [stripped]
        values = parsed if isinstance(parsed, (list, tuple)) else [parsed]
    elif hasattr(raw, "as_py"):
        py_val = raw.as_py()
        if isinstance(py_val, (list, tuple)):
            values = py_val
        elif py_val is not None:
            values = [py_val]
        else:
            values = []
    elif hasattr(raw, "tolist") and not isinstance(raw, (str, bytes)):
        converted = raw.tolist()
        values = converted if isinstance(converted, (list, tuple)) else [converted]
    elif isinstance(raw, (list, tuple, set)):
        values = raw
    else:
        values = [raw]

    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if item is None:
            continue
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _allocate_proportional_counts(
    target_total: int,
    weights_by_key: dict[str, float],
    caps_by_key: dict[str, int] | None = None,
) -> dict[str, int]:
    """Allocate `target_total` integer slots proportionally with optional per-key caps."""
    keys = sorted(weights_by_key.keys())
    if not keys or target_total <= 0:
        return {k: 0 for k in keys}

    caps = {k: (caps_by_key[k] if caps_by_key is not None else target_total) for k in keys}
    max_possible = sum(max(0, caps[k]) for k in keys)
    remaining_target = min(target_total, max_possible)
    alloc = {k: 0 for k in keys}
    active = [k for k in keys if caps[k] > 0]

    # Water-fill any strata that hit their cap before final largest-remainder rounding.
    while remaining_target > 0 and active:
        active_weight = sum(max(0.0, weights_by_key[k]) for k in active)
        use_uniform = active_weight <= 0.0
        exact: dict[str, float] = {}
        for k in active:
            w = 1.0 if use_uniform else max(0.0, weights_by_key[k])
            denom = float(len(active)) if use_uniform else active_weight
            exact[k] = (w * remaining_target) / denom

        capped_any = False
        for k in list(active):
            avail = caps[k] - alloc[k]
            if exact[k] >= avail:
                alloc[k] += avail
                remaining_target -= avail
                active.remove(k)
                capped_any = True
        if capped_any:
            continue

        floors = {k: int(exact[k]) for k in active}
        for k, fl in floors.items():
            alloc[k] += fl
        leftover = remaining_target - sum(floors.values())
        ranked = sorted(active, key=lambda k: (-(exact[k] - floors[k]), k))
        for k in ranked[:leftover]:
            alloc[k] += 1
        remaining_target = 0

    return alloc


def stratified_split_indices(
    strata: Sequence[str],
    *,
    dev_size: int,
    holdout_size: int,
    seed: int = NORMALIZER_SEED,
) -> list[str]:
    """Deterministically assign 'dev', 'holdout', or 'test' labels preserving strata proportions."""
    total = len(strata)
    if dev_size + holdout_size > total:
        raise ValueError(
            f"Requested dev({dev_size}) + holdout({holdout_size}) exceeds total records ({total})"
        )

    rng = random.Random(seed)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(strata):
        by_stratum[label].append(idx)

    for indices in by_stratum.values():
        rng.shuffle(indices)

    dev_alloc = _allocate_proportional_counts(
        dev_size,
        {k: float(len(v)) for k, v in by_stratum.items()},
        {k: len(v) for k, v in by_stratum.items()},
    )
    assignments = ["test"] * total
    remaining_by_stratum: dict[str, list[int]] = {}
    for key, idxs in by_stratum.items():
        take = dev_alloc.get(key, 0)
        for pos in idxs[:take]:
            assignments[pos] = "dev"
        remaining_by_stratum[key] = idxs[take:]

    holdout_alloc = _allocate_proportional_counts(
        holdout_size,
        {k: float(len(v)) for k, v in remaining_by_stratum.items()},
        {k: len(v) for k, v in remaining_by_stratum.items()},
    )
    for key, idxs in remaining_by_stratum.items():
        take = holdout_alloc.get(key, 0)
        for pos in idxs[:take]:
            assignments[pos] = "holdout"

    return assignments


def _dump_jsonl_line(row: dict[str, Any]) -> str:
    # Escape U+2028/U+2029 so JS/Node readline never splits inside valid UTF-8 JSON records.
    return (
        json.dumps(row, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
        + "\n"
    )


def _write_jsonl_rows(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(_dump_jsonl_line(row))
            count += 1
    return count


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def _finalize_manifest(
    *,
    benchmark_id: str,
    raw_sources: list[str],
    out_dir: Path,
    file_names: list[str],
    corpus_count: int,
    split_counts: dict[str, int],
    split_with_gold_evidence: dict[str, int],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    files_info: dict[str, dict[str, Any]] = {}
    for rel in file_names:
        fpath = out_dir / rel
        if fpath.exists():
            files_info[rel] = {
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }

    manifest: dict[str, Any] = {
        "schema_version": "1.5.0",
        "benchmark_id": benchmark_id,
        "seed": NORMALIZER_SEED,
        "generated_at": datetime.now(UTC).isoformat(),
        "raw_sources": raw_sources,
        "corpus_doc_count": corpus_count,
        "query_split_counts": split_counts,
        "doc_recall_denominator_by_split": split_with_gold_evidence,
        "doc_recall_denominator_total": sum(split_with_gold_evidence.values()),
        "files": files_info,
    }
    if extra:
        manifest.update(extra)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _normalize_answers(raw_values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for val in raw_values:
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            text = ", ".join(str(x).strip() for x in val if x is not None and str(x).strip())
        else:
            text = str(val).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _musique_para_doc(
    title: str,
    body: str,
    *,
    source_dataset: str,
    in_sag2_corpus: bool,
) -> dict[str, Any]:
    clean_title = title.strip()
    clean_body = body.strip() or clean_title or "[empty paragraph]"
    doc_id = f"musique_p_{sha1_12(f'{clean_title}\n{clean_body}')}"
    return {
        "benchmark_id": "musique",
        "doc_id": doc_id,
        "source_uri": f"musique://paragraph/{doc_id}",
        "doc_type": "FLAT_TEXT",
        "title": clean_title or doc_id,
        "raw_utf8_text": clean_body,
        "native_metadata": {
            "source_dataset": source_dataset,
            "in_sag2_corpus": in_sag2_corpus,
        },
    }


def _build_question_decomposition(
    raw_decomp: Any,
    para_idx_to_doc_id: dict[int, str],
) -> list[dict[str, Any]]:
    """Map raw MuSiQue `question_decomposition` to `GoldDecompositionStepSchema`."""
    if not isinstance(raw_decomp, list):
        return []
    step_ids = [f"s{idx + 1}" for idx in range(len(raw_decomp))]
    steps: list[dict[str, Any]] = []
    for idx, raw_step in enumerate(raw_decomp):
        if not isinstance(raw_step, dict):
            continue
        sub_q = str(raw_step.get("question") or "").strip()
        gold_ans = str(raw_step.get("answer") or "").strip()
        refs = [
            step_ids[int(m) - 1]
            for m in re.findall(r"(?<!\w)#(\d+)\b", sub_q)
            if 1 <= int(m) <= idx
        ]
        depends_on = list(dict.fromkeys(refs))
        step_obj: dict[str, Any] = {
            "step_id": step_ids[idx],
            "sub_question": sub_q,
            "gold_answer": gold_ans,
        }
        p_idx = raw_step.get("paragraph_support_idx")
        if isinstance(p_idx, int) and not isinstance(p_idx, bool) and p_idx in para_idx_to_doc_id:
            step_obj["support_doc_id"] = para_idx_to_doc_id[p_idx]
        if depends_on:
            step_obj["depends_on"] = depends_on
        steps.append(step_obj)
    return steps


def _select_stratified_subset(
    rows: Sequence[dict[str, Any]],
    strata: Sequence[str],
    target_count: int,
    *,
    seed: int = NORMALIZER_SEED,
) -> list[dict[str, Any]]:
    """Deterministically select `target_count` items stratified by `strata`."""
    if target_count <= 0 or not rows:
        return []
    if len(rows) <= target_count:
        return list(rows)
    rng = random.Random(seed)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(strata):
        by_stratum[label].append(idx)
    for indices in by_stratum.values():
        rng.shuffle(indices)
    alloc = _allocate_proportional_counts(
        target_count,
        {k: float(len(v)) for k, v in by_stratum.items()},
        {k: len(v) for k, v in by_stratum.items()},
    )
    chosen_indices: list[int] = []
    for key in sorted(by_stratum):
        chosen_indices.extend(by_stratum[key][: alloc.get(key, 0)])
    chosen_indices.sort()
    return [rows[i] for i in chosen_indices]


def _build_musique_supporting_evidence(
    row: dict[str, Any],
) -> list[dict[str, Any]]:
    decomp = row.get("question_decomposition") or []
    final_hop_para_idx = (
        decomp[-1].get("paragraph_support_idx")
        if decomp and isinstance(decomp[-1], dict)
        else None
    )
    supporting_paras: list[tuple[int | None, str]] = []
    seen_doc_ids: set[str] = set()
    for para in row.get("paragraphs") or []:
        if not para.get("is_supporting"):
            continue
        doc_rec = _musique_para_doc(
            str(para.get("title") or ""),
            str(para.get("paragraph_text") or ""),
            source_dataset="sag2_musique",
            in_sag2_corpus=True,
        )
        doc_id = doc_rec["doc_id"]
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        supporting_paras.append((para.get("idx"), doc_id))

    matched_final = (
        final_hop_para_idx is not None
        and any(idx == final_hop_para_idx for idx, _ in supporting_paras)
    )
    evidence_units: list[dict[str, Any]] = []
    for pos, (p_idx, doc_id) in enumerate(supporting_paras):
        is_direct = (
            (p_idx == final_hop_para_idx)
            if matched_final
            else (pos == len(supporting_paras) - 1)
        )
        evidence_units.append(
            {
                "doc_id": doc_id,
                "evidence_role": "DIRECT_ANSWER" if is_direct else "BRIDGE_CLUE",
                "required_for_full_recall": True,
            }
        )
    return evidence_units


def normalize_musique(
    raw_root: Path,
    out_root: Path,
    *,
    unans_target: int = 300,
) -> dict[str, Any]:
    """Normalize MuSiQue using clean `sag2-musique` (11,656 docs) + 300 20-doc scoped `__unans`."""
    sag_corpus_path = raw_root / "SAG-Benchmark" / "sag2" / "dataset" / "musique_corpus.json"
    sag_questions_path = raw_root / "SAG-Benchmark" / "sag2" / "dataset" / "musique.json"
    dev_path = raw_root / "MuSiQue" / "musique_full_v1.0_dev.jsonl"

    use_sag2 = sag_corpus_path.exists() and sag_questions_path.exists()
    if not use_sag2 and not dev_path.exists():
        raise FileNotFoundError(f"Missing MuSiQue dataset file: {dev_path}")

    out_dir = out_root / "musique"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_map: dict[str, dict[str, Any]] = {}
    # Tuple of (raw_row, is_answerable, query_id, scoped_doc_ids_or_none, sub_dataset)
    prepared_rows: list[tuple[dict[str, Any], bool, str, list[str] | None, str]] = []
    raw_sources: list[str] = []
    sag2_doc_ids: list[str] = []
    extra_manifest: dict[str, Any] = {}
    file_names = [
        "corpus.normalized.jsonl",
        "queries.dev.normalized.jsonl",
        "queries.holdout.normalized.jsonl",
        "queries.test.normalized.jsonl",
    ]

    if use_sag2:
        raw_sources.extend([str(sag_corpus_path), str(sag_questions_path)])
        sag_corpus = json.loads(sag_corpus_path.read_text(encoding="utf-8"))
        for item in sag_corpus:
            doc_rec = _musique_para_doc(
                str(item.get("title") or ""),
                str(item.get("text") or ""),
                source_dataset="sag2_musique",
                in_sag2_corpus=True,
            )
            corpus_map.setdefault(doc_rec["doc_id"], doc_rec)
        sag2_doc_ids = list(corpus_map.keys())

        sag_questions = json.loads(sag_questions_path.read_text(encoding="utf-8"))
        sag_q_ids: set[str] = set()
        for row in sag_questions:
            qid = str(row["id"]).strip()
            sag_q_ids.add(qid)
            prepared_rows.append((row, True, qid, None, "sag2_musique"))

        selected_unans: list[dict[str, Any]] = []
        if dev_path.exists() and unans_target > 0:
            raw_sources.append(str(dev_path))
            unans_non_twin_20: list[dict[str, Any]] = []
            unans_twin_20: list[dict[str, Any]] = []
            unans_other: list[dict[str, Any]] = []
            for row in _iter_jsonl(dev_path):
                if bool(row.get("answerable", False)):
                    continue
                paras = row.get("paragraphs") or []
                rid = str(row["id"]).strip()
                if len(paras) == 20 and rid not in sag_q_ids:
                    unans_non_twin_20.append(row)
                elif len(paras) == 20:
                    unans_twin_20.append(row)
                else:
                    unans_other.append(row)

            candidate_pool = unans_non_twin_20
            if len(candidate_pool) < unans_target:
                candidate_pool = candidate_pool + unans_twin_20
            if len(candidate_pool) < unans_target:
                candidate_pool = candidate_pool + unans_other

            pool_strata = [
                str(len(r.get("question_decomposition") or [])) for r in candidate_pool
            ]
            selected_unans = _select_stratified_subset(
                candidate_pool, pool_strata, unans_target, seed=NORMALIZER_SEED
            )

            for row in selected_unans:
                scoped_ids: list[str] = []
                for para in row.get("paragraphs") or []:
                    doc_rec = _musique_para_doc(
                        str(para.get("title") or ""),
                        str(para.get("paragraph_text") or ""),
                        source_dataset="musique_full_v1.0_dev_unans",
                        in_sag2_corpus=False,
                    )
                    did = doc_rec["doc_id"]
                    corpus_map.setdefault(did, doc_rec)
                    scoped_ids.append(did)
                qid = f"{str(row['id']).strip()}__unans"
                prepared_rows.append((row, False, qid, scoped_ids, "musique_unans_20doc"))

        (out_dir / "sag2_corpus_doc_ids.json").write_text(
            json.dumps(sag2_doc_ids, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        file_names.append("sag2_corpus_doc_ids.json")
        extra_manifest = {
            "sag2_corpus_doc_count": len(sag2_doc_ids),
            "unans_query_count": len(selected_unans),
            "unans_extra_doc_count": len(corpus_map) - len(sag2_doc_ids),
        }
    else:
        raw_sources.append(str(dev_path))
        raw_list = list(_iter_jsonl(dev_path))
        id_counts = Counter(str(r["id"]).strip() for r in raw_list)
        seen_qids_legacy: set[str] = set()
        for row in raw_list:
            answerable = bool(row.get("answerable", False))
            raw_id = str(row["id"]).strip()
            is_collision = id_counts[raw_id] > 1 or raw_id in seen_qids_legacy
            qid = f"{raw_id}__unans" if (not answerable and is_collision) else raw_id
            seen_qids_legacy.add(qid)
            scoped_ids_legacy: list[str] = []
            for para in row.get("paragraphs") or []:
                doc_rec = _musique_para_doc(
                    str(para.get("title") or ""),
                    str(para.get("paragraph_text") or ""),
                    source_dataset="musique_full_v1.0_dev",
                    in_sag2_corpus=False,
                )
                did = doc_rec["doc_id"]
                corpus_map.setdefault(did, doc_rec)
                scoped_ids_legacy.append(did)
            prepared_rows.append(
                (
                    row,
                    answerable,
                    qid,
                    None if answerable else scoped_ids_legacy,
                    "musique_full_v1.0_dev",
                )
            )

    seen_query_ids: set[str] = set()
    strata: list[str] = []
    for row, answerable, qid, _, _ in prepared_rows:
        if qid in seen_query_ids:
            raise ValueError(f"Duplicate MuSiQue query_id detected: {qid}")
        seen_query_ids.add(qid)
        decomp = row.get("question_decomposition") or []
        strata.append(f"{int(answerable)}_{len(decomp)}")

    quota = SPLIT_QUOTAS["musique"]
    if len(prepared_rows) < quota.dev + quota.holdout:
        dev_n = max(1, len(prepared_rows) // 4)
        holdout_n = max(1, len(prepared_rows) // 4)
    else:
        dev_n, holdout_n = quota.dev, quota.holdout

    assignments = stratified_split_indices(strata, dev_size=dev_n, holdout_size=holdout_n)
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}

    for (row, answerable, qid, scoped_ids, sub_dataset), split in zip(
        prepared_rows, assignments, strict=True
    ):
        is_unanswerable = not answerable
        gold_answers = (
            []
            if is_unanswerable
            else _normalize_answers([row.get("answer"), *(row.get("answer_aliases") or [])])
        )
        para_idx_to_doc_id: dict[int, str] = {}
        for para in row.get("paragraphs") or []:
            p_idx = para.get("idx")
            if isinstance(p_idx, int) and not isinstance(p_idx, bool):
                doc_rec = _musique_para_doc(
                    str(para.get("title") or ""),
                    str(para.get("paragraph_text") or ""),
                    source_dataset=sub_dataset,
                    in_sag2_corpus=(sub_dataset == "sag2_musique"),
                )
                para_idx_to_doc_id[p_idx] = doc_rec["doc_id"]

        evidence_units = [] if is_unanswerable else _build_musique_supporting_evidence(row)
        if evidence_units:
            split_with_ev[split] += 1

        decomp_steps = _build_question_decomposition(
            row.get("question_decomposition"), para_idx_to_doc_id
        )
        entry: dict[str, Any] = {
            "benchmark_id": "musique",
            "split": split,
            "query_id": qid,
            "question": str(row["question"]).strip(),
            "eval_track": "ACCURACY_EXACT",
            "is_unanswerable": is_unanswerable,
            "gold_answers": gold_answers,
            "sub_dataset": sub_dataset,
            "gold_doc_count": len(evidence_units),
            "gold_evidence": evidence_units,
        }
        if is_unanswerable:
            entry["gold_nuggets"] = ["llm_abstention_checker|require_non_empty=true"]
        if scoped_ids is not None:
            entry["scoped_doc_ids"] = scoped_ids
        if decomp_steps:
            entry["question_decomposition"] = decomp_steps

        split_rows[split].append(entry)

    corpus_count = _write_jsonl_rows(out_dir / "corpus.normalized.jsonl", corpus_map.values())
    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="musique",
        raw_sources=raw_sources,
        out_dir=out_dir,
        file_names=file_names,
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra=extra_manifest or None,
    )


def build_wixqa_clean_linkgraph_corpus(corpus_path: Path) -> Iterator[dict[str, Any]]:
    """Parse WixQA HTML into clean Markdown headings/tables + bidirectional link graph ($0)."""
    from agent_retrieval.benchmarks.wixqa_html import (
        SmartDocMetadata,
        _build_metadata_header,
        _resolve_in_snapshot_links,
        build_slug_index,
        parse_wix_html,
    )

    slug_to_doc, raw_rows = build_slug_index(corpus_path, selected_ids=None)
    ordered_ids = list(raw_rows.keys())
    articles: dict[str, Any] = {}
    for doc_id in ordered_ids:
        row = raw_rows[doc_id]
        title = str(row.get("title") or "").strip() or doc_id
        url = str(row.get("url") or "").strip()
        article_type = str(row.get("article_type") or "").strip() or "article"
        fallback_contents = str(row.get("contents") or "").strip() or title
        html_content = str(row.get("html_content") or "")
        articles[doc_id] = parse_wix_html(
            doc_id=doc_id,
            title=title,
            url=url,
            article_type=article_type,
            html_content=html_content,
            fallback_contents=fallback_contents,
            slug_to_doc=slug_to_doc,
        )

    outlinks_map, backlinks_map = _resolve_in_snapshot_links(articles)
    for doc_id in ordered_ids:
        art = articles[doc_id]
        out_links = outlinks_map.get(doc_id, [])
        backlinks = backlinks_map.get(doc_id, [])
        meta = SmartDocMetadata(doc_id=doc_id, out_links=out_links, backlinks=backlinks)
        header = _build_metadata_header(meta, art.article_type)
        enriched_md = f"{header}\n\n{art.markdown}" if header else art.markdown
        yield {
            "benchmark_id": "wixqa",
            "doc_id": art.doc_id,
            "source_uri": art.url or f"wixqa://article/{art.doc_id}",
            "doc_type": "MARKDOWN",
            "title": art.title,
            "raw_utf8_text": enriched_md,
            "native_metadata": {
                "url": art.url,
                "article_type": art.article_type,
                "doc_kind": "kb_article",
                "out_links_count": len(out_links),
                "in_links_count": len(backlinks),
                "out_links_json": json.dumps(
                    [
                        {"target_doc_id": x.target_doc_id, "target_title": x.target_title}
                        for x in out_links[:25]
                    ],
                    ensure_ascii=False,
                ),
                "in_links_json": json.dumps(
                    [
                        {"target_doc_id": x.target_doc_id, "target_title": x.target_title}
                        for x in backlinks[:25]
                    ],
                    ensure_ascii=False,
                ),
            },
        }


def normalize_wixqa(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize WixQA KB corpus + expert-written & simulated curated queries."""
    wix_root = raw_root / "WixQA"
    corpus_path = wix_root / "wix_kb_corpus" / "wix_kb_corpus.jsonl"
    exp_path = wix_root / "wixqa_expertwritten" / "test.jsonl"
    sim_path = wix_root / "wixqa_simulated" / "test.jsonl"
    for p in (corpus_path, exp_path, sim_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing WixQA file: {p}")

    out_dir = out_root / "wixqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    tagged_rows: list[tuple[str, str, dict[str, Any]]] = []
    for subset_tag, subset_path in (("exp", exp_path), ("sim", sim_path)):
        for idx, row in enumerate(_iter_jsonl(subset_path)):
            tagged_rows.append((subset_tag, f"{subset_tag}_{idx:04d}", row))

    quota = SPLIT_QUOTAS["wixqa"]
    if len(tagged_rows) < quota.dev + quota.holdout:
        dev_n = max(1, len(tagged_rows) // 4)
        holdout_n = max(1, len(tagged_rows) // 4)
    else:
        dev_n, holdout_n = quota.dev, quota.holdout

    strata = [tag for tag, _, _ in tagged_rows]
    assignments = stratified_split_indices(strata, dev_size=dev_n, holdout_size=holdout_n)

    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}
    wixqa_79_rows: list[dict[str, Any]] = []
    for subset_tag, query_id, row, split in (
        (t, qid, r, sp)
        for (t, qid, r), sp in zip(tagged_rows, assignments, strict=True)
    ):
        article_ids = parse_list_field(row.get("article_ids"))
        sub_dataset = "wixqa_expertwritten" if subset_tag == "exp" else "wixqa_simulated"
        evidence_units = [
            {
                "doc_id": doc_id,
                "evidence_role": "DIRECT_ANSWER",
                "required_for_full_recall": True,
            }
            for doc_id in article_ids
        ]
        if evidence_units:
            split_with_ev[split] += 1
        gold_answers = _normalize_answers([row.get("answer")])
        entry = {
            "benchmark_id": "wixqa",
            "split": split,
            "query_id": query_id,
            "question": str(row["question"]).strip(),
            "eval_track": "COVERAGE_NUGGETS",
            "is_unanswerable": False,
            "gold_answers": gold_answers,
            "sub_dataset": sub_dataset,
            "gold_doc_count": len(article_ids),
            "gold_evidence": evidence_units,
        }
        split_rows[split].append(entry)
        if len(article_ids) >= 2:
            wixqa_79_rows.append(entry)

    corpus_count = _write_jsonl_rows(
        out_dir / "corpus.normalized.jsonl",
        build_wixqa_clean_linkgraph_corpus(corpus_path),
    )
    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    wixqa_79_count = _write_jsonl_rows(
        out_dir / "queries.wixqa_79.normalized.jsonl", wixqa_79_rows
    )
    return _finalize_manifest(
        benchmark_id="wixqa",
        raw_sources=[str(corpus_path), str(exp_path), str(sim_path)],
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
            "queries.wixqa_79.normalized.jsonl",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={
            "wixqa_79_query_count": wixqa_79_count,
            "linkgraph_enabled": True,
            "clean_html_markdown": True,
        },
    )


def _trajectory_to_doc(row: dict[str, Any]) -> dict[str, Any]:
    traj_id = str(row["id"]).strip()
    domain = str(row.get("domain") or "").strip()
    environment = str(row.get("environment") or "").strip()
    goal = str(row.get("goal") or "").strip()
    outcome = str(row.get("outcome") or "").strip()
    start_url = str(row.get("start_url") or "").strip()

    nodes: list[dict[str, Any]] = []
    text_blocks: list[str] = [
        f"# Trajectory {traj_id} [{domain}/{environment}]",
        f"Goal: {goal}" if goal else "Goal: (unspecified)",
        f"Outcome: {outcome}" if outcome else "Outcome: (unspecified)",
        f"Start URL: {start_url}" if start_url else "",
    ]

    root_id = f"{traj_id}_root"
    nodes.append(
        {
            "msg_id": root_id,
            "parent_msg_id": None,
            "role": "user",
            "epistemic_hint": "USER_QUERY",
            "raw_utf8_text": f"Goal: {goal}\nEnvironment: {environment}\nOutcome: {outcome}",
        }
    )
    prev_id = root_id

    for idx, state in enumerate(row.get("states") or []):
        step = state.get("step", idx)
        url = str(state.get("url") or "").strip()
        thought = str(state.get("thought") or "").strip()
        action = str(state.get("action") or "").strip() if state.get("action") is not None else ""
        axtree = str(state.get("accessibility_tree") or "").strip()

        if thought or action:
            act_id = f"{traj_id}_s{idx}_act"
            act_parts = (
                f"Thought: {thought}" if thought else "",
                f"Action: {action}" if action else "",
            )
            act_text = "\n".join(p for p in act_parts if p)
            nodes.append(
                {
                    "msg_id": act_id,
                    "parent_msg_id": prev_id,
                    "role": "tool_call" if action else "assistant",
                    "epistemic_hint": "CONFIRMED_FACT" if outcome == "success" else "PROPOSAL_ONLY",
                    "tool_call_id": f"step_{step}",
                    "tool_status": "ok",
                    "raw_utf8_text": act_text,
                }
            )
            prev_id = act_id
            text_blocks.append(f"## Step {step} @ {url}\n{act_text}")

        obs_text = axtree or (f"URL: {url}" if url else f"Step {step} observation")
        obs_id = f"{traj_id}_s{idx}_obs"
        nodes.append(
            {
                "msg_id": obs_id,
                "parent_msg_id": prev_id,
                "role": "tool_result",
                "tool_call_id": f"step_{step}",
                "tool_status": "ok",
                "raw_utf8_text": f"URL: {url}\n{obs_text}" if url else obs_text,
            }
        )
        prev_id = obs_id
        if axtree:
            text_blocks.append(f"[State {idx} Accessibility Tree | {url}]\n{axtree}")

    raw_utf8_text = "\n\n".join(part for part in text_blocks if part)
    title_prefix = f"{domain}:{traj_id}" if domain else traj_id
    title = f"{title_prefix} - {goal[:80]}".strip() if goal else title_prefix

    return {
        "benchmark_id": "longmemeval_s",
        "doc_id": traj_id,
        "source_uri": start_url or f"lme2://trajectory/{traj_id}",
        "doc_type": "AI_CONVERSATION",
        "title": title,
        "raw_utf8_text": raw_utf8_text,
        "conversation_lineage": nodes,
        "native_metadata": {
            "domain": domain,
            "environment": environment,
            "goal": goal,
            "outcome": outcome,
            "start_url": start_url,
        },
    }


def normalize_longmemeval_s(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize text-only LongMemEval-v2 small benchmark (422 queries, 200 trajectories)."""
    lme_root = raw_root / "longmemeval-v2"
    q_path = lme_root / "questions.jsonl"
    t_path = lme_root / "trajectories.jsonl"
    haystack_path = lme_root / "haystacks" / "lme_v2_small.json"
    for p in (q_path, t_path, haystack_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing LongMemEval-v2 file: {p}")

    out_dir = out_root / "longmemeval_s"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_count = _write_jsonl_rows(
        out_dir / "corpus.normalized.jsonl",
        (_trajectory_to_doc(row) for row in _iter_jsonl(t_path)),
    )

    haystacks: dict[str, list[str]] = json.loads(haystack_path.read_text(encoding="utf-8"))
    text_only_questions = [row for row in _iter_jsonl(q_path) if row.get("image") is None]
    strata = [
        f"{row.get('domain', '')}::{row.get('question_type', '')}"
        for row in text_only_questions
    ]

    quota = SPLIT_QUOTAS["longmemeval_s"]
    if len(text_only_questions) < quota.dev + quota.holdout:
        dev_n = max(1, len(text_only_questions) // 4)
        holdout_n = max(1, len(text_only_questions) // 4)
    else:
        dev_n, holdout_n = quota.dev, quota.holdout

    assignments = stratified_split_indices(strata, dev_size=dev_n, holdout_size=holdout_n)
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}
    filtered_haystacks: dict[str, list[str]] = {}

    for row, split in zip(text_only_questions, assignments, strict=True):
        qid = str(row["id"]).strip()
        qtype = str(row.get("question_type") or "").strip()
        is_unanswerable = qtype.endswith("-abs")
        raw_ans = row.get("answer")
        neg_explanations: list[str] = []
        if is_unanswerable:
            gold_answers: list[str] = []
            neg_explanations = (
                _normalize_answers(raw_ans)
                if isinstance(raw_ans, list)
                else _normalize_answers([raw_ans])
            )
        elif isinstance(raw_ans, list):
            gold_answers = _normalize_answers(raw_ans)
        else:
            gold_answers = _normalize_answers([raw_ans])

        entry: dict[str, Any] = {
            "benchmark_id": "longmemeval_s",
            "split": split,
            "query_id": qid,
            "question": str(row["question"]).strip(),
            "eval_track": "HYBRID",
            "is_unanswerable": is_unanswerable,
            "gold_answers": gold_answers,
            "gold_evidence": [],
        }
        if neg_explanations:
            entry["gold_negative_explanations"] = neg_explanations
        eval_fn = str(row.get("eval_function") or "").strip()
        if eval_fn:
            entry["gold_nuggets"] = [eval_fn]
        if qid in haystacks:
            scoped_hs = [str(x) for x in haystacks[qid]]
            filtered_haystacks[qid] = scoped_hs
            entry["scoped_doc_ids"] = scoped_hs
        split_rows[split].append(entry)

    (out_dir / "haystack_doc_ids.json").write_text(
        json.dumps(filtered_haystacks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="longmemeval_s",
        raw_sources=[str(q_path), str(t_path), str(haystack_path)],
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
            "haystack_doc_ids.json",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={
            "image_questions_excluded": True,
            "gold_evidence_available": False,
            "haystack_query_count": len(filtered_haystacks),
        },
    )


def _format_lme_v1_session_doc(
    doc_id: str,
    orig_sid: str,
    session_date: str,
    turns: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    date_label = session_date.strip()
    header = f"# Session {orig_sid} | Date: {date_label}" if date_label else f"# Session {orig_sid}"
    blocks: list[str] = [header]
    nodes: list[dict[str, Any]] = []
    prev_id: str | None = None

    for idx, turn in enumerate(turns):
        raw_role = str(turn.get("role") or "user").strip().lower()
        role = "user" if raw_role == "user" else "assistant"
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        role_tag = role.upper()
        prefix = f"[{role_tag} | {date_label}]" if date_label else f"[{role_tag}]"
        turn_text = f"{prefix} {content}"
        msg_id = f"{doc_id}::m_{idx}"
        node: dict[str, Any] = {
            "msg_id": msg_id,
            "parent_msg_id": prev_id,
            "role": role,
            "epistemic_hint": "USER_QUERY" if role == "user" else "CONFIRMED_FACT",
            "raw_utf8_text": turn_text,
        }
        if date_label:
            node["timestamp"] = date_label
        nodes.append(node)
        blocks.append(turn_text)
        prev_id = msg_id

    if not nodes:
        fallback = (
            f"[USER | {date_label}] (empty session)" if date_label else "[USER] (empty session)"
        )
        nodes.append(
            {
                "msg_id": f"{doc_id}::m_0",
                "parent_msg_id": None,
                "role": "user",
                "epistemic_hint": "USER_QUERY",
                "raw_utf8_text": fallback,
            }
        )
        blocks.append(fallback)

    title = f"Session {orig_sid} ({date_label})" if date_label else f"Session {orig_sid}"
    return {
        "benchmark_id": "longmemeval_v1",
        "doc_id": doc_id,
        "source_uri": f"longmemeval_v1://session/{orig_sid}",
        "doc_type": "AI_CONVERSATION",
        "title": title,
        "raw_utf8_text": "\n\n".join(blocks),
        "conversation_lineage": nodes,
        "native_metadata": {
            "source_session_id": orig_sid,
            "session_date": date_label,
        },
    }


def normalize_longmemeval_v1(raw_root: Path, out_root: Path) -> dict[str, Any]:
    """Normalize LongMemEval-v1 cleaned multi-session memory benchmark (500 queries)."""
    lme_path = raw_root / "longmemeval-cleaned" / "longmemeval_s_cleaned.json"
    if not lme_path.exists():
        raise FileNotFoundError(f"Missing LongMemEval-v1 cleaned file: {lme_path}")

    raw_items: list[dict[str, Any]] = json.loads(lme_path.read_text(encoding="utf-8"))
    out_dir = out_root / "longmemeval_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disambiguate reused haystack session IDs appearing with distinct timestamps across questions
    # so temporal arithmetic per session remains exact with zero overwrites.
    doc_id_by_key: dict[tuple[str, str], str] = {}
    used_doc_ids: set[str] = set()
    corpus_docs: list[dict[str, Any]] = []

    for row in raw_items:
        sids = row.get("haystack_session_ids") or []
        dates = row.get("haystack_dates") or []
        sessions = row.get("haystack_sessions") or []
        for sid_raw, dt_raw, turns in zip(sids, dates, sessions, strict=True):
            orig_sid = str(sid_raw).strip()
            dt = str(dt_raw or "").strip()
            key = (orig_sid, dt)
            if key in doc_id_by_key:
                continue
            if orig_sid not in used_doc_ids:
                doc_id = orig_sid
            else:
                doc_id = f"{orig_sid}__d_{sha1_12(dt)[:6]}"
            used_doc_ids.add(doc_id)
            doc_id_by_key[key] = doc_id
            corpus_docs.append(_format_lme_v1_session_doc(doc_id, orig_sid, dt, turns or []))

    corpus_count = _write_jsonl_rows(out_dir / "corpus.normalized.jsonl", corpus_docs)

    strata = [
        (
            f"{row.get('question_type', 'unknown')}::"
            f"{'abs' if str(row['question_id']).endswith('_abs') else 'ans'}"
        )
        for row in raw_items
    ]
    quota = SPLIT_QUOTAS["longmemeval_v1"]
    if len(raw_items) < quota.dev + quota.holdout:
        dev_n = max(1, len(raw_items) // 4)
        holdout_n = max(1, len(raw_items) // 4)
    else:
        dev_n, holdout_n = quota.dev, quota.holdout

    assignments = stratified_split_indices(strata, dev_size=dev_n, holdout_size=holdout_n)
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}
    haystack_map: dict[str, list[str]] = {}

    for row, split in zip(raw_items, assignments, strict=True):
        qid = str(row["question_id"]).strip()
        qtype = str(row.get("question_type") or "").strip()
        q_date = str(row.get("question_date") or "").strip()
        q_text = str(row["question"]).strip()
        prompt_question = f"[Current Date: {q_date}]\n{q_text}" if q_date else q_text
        is_unanswerable = qid.endswith("_abs")

        sids = [str(s).strip() for s in (row.get("haystack_session_ids") or [])]
        dates = [str(d or "").strip() for d in (row.get("haystack_dates") or [])]
        sid_to_dt: dict[str, str] = {}
        scoped_doc_ids: list[str] = []
        for orig_sid, dt in zip(sids, dates, strict=True):
            sid_to_dt[orig_sid] = dt
            doc_id = doc_id_by_key[(orig_sid, dt)]
            if doc_id not in scoped_doc_ids:
                scoped_doc_ids.append(doc_id)

        raw_ans = row.get("answer")
        if is_unanswerable:
            gold_answers: list[str] = []
            neg_explanations = _normalize_answers([raw_ans])
            evidence_units: list[dict[str, Any]] = []
        else:
            gold_answers = _normalize_answers([raw_ans])
            neg_explanations = []
            ev_role = "TEMPORAL_UPDATE" if qtype == "knowledge-update" else "DIRECT_ANSWER"
            seen_ev_docs: set[str] = set()
            evidence_units = []
            for ans_sid_raw in row.get("answer_session_ids") or []:
                ans_sid = str(ans_sid_raw).strip()
                if ans_sid not in sid_to_dt:
                    continue
                ev_doc_id = doc_id_by_key[(ans_sid, sid_to_dt[ans_sid])]
                if ev_doc_id not in seen_ev_docs:
                    seen_ev_docs.add(ev_doc_id)
                    evidence_units.append(
                        {
                            "doc_id": ev_doc_id,
                            "evidence_role": ev_role,
                            "required_for_full_recall": True,
                        }
                    )

        if evidence_units:
            split_with_ev[split] += 1

        entry: dict[str, Any] = {
            "benchmark_id": "longmemeval_v1",
            "split": split,
            "query_id": qid,
            "question": prompt_question,
            "eval_track": "HYBRID",
            "is_unanswerable": is_unanswerable,
            "gold_answers": gold_answers,
            "gold_doc_count": len(evidence_units),
            "gold_evidence": evidence_units,
            "scoped_doc_ids": scoped_doc_ids,
        }
        if q_date:
            entry["question_time"] = q_date
        if qtype:
            entry["sub_dataset"] = qtype
        if is_unanswerable:
            entry["gold_nuggets"] = ["llm_abstention_checker|require_non_empty=true"]
        if neg_explanations:
            entry["gold_negative_explanations"] = neg_explanations

        haystack_map[qid] = scoped_doc_ids
        split_rows[split].append(entry)

    (out_dir / "haystack_doc_ids.json").write_text(
        json.dumps(haystack_map, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="longmemeval_v1",
        raw_sources=[str(lme_path)],
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
            "haystack_doc_ids.json",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={
            "gold_evidence_available": True,
            "haystack_query_count": len(haystack_map),
        },
    )


def _select_stratified_erb_slice_ids(
    doc_source_type: dict[str, str],
    gold_doc_ids: set[str],
    target_docs: int,
    *,
    seed: int = NORMALIZER_SEED,
) -> set[str]:
    """Select 100% of present Gold docs plus seeded fillers matching `source_type` mix."""
    total_unique = len(doc_source_type)
    effective_target = min(max(0, target_docs), total_unique)
    gold_present = {did for did in doc_source_type if did in gold_doc_ids}
    if effective_target <= len(gold_present):
        return gold_present

    total_by_src: Counter[str] = Counter()
    gold_by_src: Counter[str] = Counter()
    non_gold_by_src: dict[str, list[str]] = defaultdict(list)
    for did, st in doc_source_type.items():
        total_by_src[st] += 1
        if did in gold_present:
            gold_by_src[st] += 1
        else:
            non_gold_by_src[st].append(did)

    remaining_budget = effective_target - len(gold_present)
    desire_weights: dict[str, float] = {}
    caps: dict[str, int] = {}
    for st, non_gold_list in non_gold_by_src.items():
        ideal_total = (effective_target * total_by_src[st]) / total_unique
        desire_weights[st] = max(0.0, ideal_total - gold_by_src[st])
        caps[st] = len(non_gold_list)

    if sum(desire_weights.values()) <= 0.0:
        desire_weights = {st: float(len(lst)) for st, lst in non_gold_by_src.items()}

    filler_alloc = _allocate_proportional_counts(remaining_budget, desire_weights, caps)
    rng = random.Random(seed)
    selected = set(gold_present)
    for st in sorted(non_gold_by_src):
        candidates = non_gold_by_src[st]
        rng.shuffle(candidates)
        selected.update(candidates[: filler_alloc.get(st, 0)])
    return selected


def normalize_enterpriserag_bench(
    raw_root: Path,
    out_root: Path,
    *,
    dev_slice_target_docs: int = 50000,
) -> dict[str, Any]:
    """Stream-normalize EnterpriseRAG-Bench (511,962 docs, 500 questions; stratified 50k slice)."""
    erb_root = raw_root / "EnterpriseRAG-Bench" / "data"
    docs_parquet = erb_root / "documents" / "test.parquet"
    qs_parquet = erb_root / "questions" / "test.parquet"
    for p in (docs_parquet, qs_parquet):
        if not p.exists():
            raise FileNotFoundError(f"Missing EnterpriseRAG-Bench file: {p}")

    out_dir = out_root / "enterpriserag_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    q_table = pq.read_table(qs_parquet)
    q_cols = q_table.to_pydict()
    num_qs = len(q_cols["question_id"])
    q_strata = [str(x or "unknown") for x in q_cols["question_type"]]

    quota = SPLIT_QUOTAS["enterpriserag_bench"]
    if num_qs < quota.dev + quota.holdout:
        dev_n = max(1, num_qs // 4)
        holdout_n = max(1, num_qs // 4)
    else:
        dev_n, holdout_n = quota.dev, quota.holdout

    assignments = stratified_split_indices(q_strata, dev_size=dev_n, holdout_size=holdout_n)
    split_rows: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": [], "test": []}
    split_with_ev: dict[str, int] = {"dev": 0, "holdout": 0, "test": 0}
    all_gold_doc_ids: set[str] = set()

    for i in range(num_qs):
        split = assignments[i]
        qid = str(q_cols["question_id"][i]).strip()
        qtype = str(q_cols["question_type"][i] or "").strip()
        is_unanswerable = qtype == "info_not_found"
        expected_ids = parse_list_field(q_cols["expected_doc_ids"][i])
        answer_facts = parse_list_field(q_cols["answer_facts"][i])
        gold_ans_raw = q_cols["gold_answer"][i]
        gold_answers = [] if is_unanswerable else _normalize_answers([gold_ans_raw])

        for did in expected_ids:
            all_gold_doc_ids.add(did)

        evidence_units = [
            {
                "doc_id": did,
                "evidence_role": "DIRECT_ANSWER",
                "required_for_full_recall": True,
            }
            for did in expected_ids
        ]
        if evidence_units:
            split_with_ev[split] += 1

        entry: dict[str, Any] = {
            "benchmark_id": "enterpriserag_bench",
            "split": split,
            "query_id": qid,
            "question": str(q_cols["question"][i]).strip(),
            "eval_track": "HYBRID",
            "is_unanswerable": is_unanswerable,
            "gold_answers": gold_answers,
            "gold_evidence": evidence_units,
        }
        if answer_facts:
            entry["gold_nuggets"] = answer_facts
        split_rows[split].append(entry)

    corpus_path = out_dir / "corpus.normalized.jsonl"
    dev_slice_path = out_dir / "corpus.dev_slice.normalized.jsonl"
    meta_table = pq.read_table(docs_parquet, columns=["doc_id", "source_type"])
    raw_id_col = meta_table.column("doc_id").to_pylist()
    raw_src_col = meta_table.column("source_type").to_pylist()
    raw_row_count = len(raw_id_col)
    doc_id_counts: Counter[str] = Counter()
    doc_source_type: dict[str, str] = {}
    for raw_did, raw_src in zip(raw_id_col, raw_src_col, strict=True):
        did = str(raw_did).strip()
        doc_id_counts[did] += 1
        if did not in doc_source_type:
            doc_source_type[did] = str(raw_src or "").strip()
    collision_ids = {did for did, cnt in doc_id_counts.items() if cnt > 1}
    collision_buckets: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    selected_slice_doc_ids = _select_stratified_erb_slice_ids(
        doc_source_type, all_gold_doc_ids, dev_slice_target_docs, seed=NORMALIZER_SEED
    )

    pf = pq.ParquetFile(docs_parquet)
    corpus_count = 0
    dev_slice_count = 0
    corpus_source_type_counts: Counter[str] = Counter()
    dev_slice_source_type_counts: Counter[str] = Counter()

    def _emit_doc_record(
        record: dict[str, Any],
        cf: Any,
        sf: Any,
    ) -> None:
        nonlocal corpus_count, dev_slice_count
        line = _dump_jsonl_line(record)
        cf.write(line)
        corpus_count += 1
        st = str((record.get("native_metadata") or {}).get("source_type") or "").strip()
        corpus_source_type_counts[st] += 1
        did = str(record["doc_id"])
        if did in selected_slice_doc_ids:
            sf.write(line)
            dev_slice_count += 1
            dev_slice_source_type_counts[st] += 1

    with (
        corpus_path.open("w", encoding="utf-8") as cf,
        dev_slice_path.open("w", encoding="utf-8") as sf,
    ):
        for batch in pf.iter_batches(
            batch_size=8192,
            columns=["doc_id", "source_type", "title", "content"],
        ):
            col_id = batch.column("doc_id").to_pylist()
            col_src = batch.column("source_type").to_pylist()
            col_title = batch.column("title").to_pylist()
            col_content = batch.column("content").to_pylist()

            for doc_id_raw, src_raw, title_raw, content_raw in zip(
                col_id, col_src, col_title, col_content, strict=True
            ):
                doc_id = str(doc_id_raw).strip()
                source_type = str(src_raw or "").strip()
                title = str(title_raw or "").strip() or doc_id
                content = str(content_raw or "").strip() or title
                if doc_id in collision_ids:
                    collision_buckets[doc_id].append((source_type, title, content))
                    continue

                doc_type = "MARKDOWN" if "# " in content else "FLAT_TEXT"
                record = {
                    "benchmark_id": "enterpriserag_bench",
                    "doc_id": doc_id,
                    "source_uri": f"erb://{source_type or 'doc'}/{doc_id}",
                    "doc_type": doc_type,
                    "title": title,
                    "raw_utf8_text": content,
                    "native_metadata": {"source_type": source_type},
                }
                _emit_doc_record(record, cf, sf)

        for did in sorted(collision_buckets):
            variants = collision_buckets[did]
            variant_sections = [
                (
                    f"# [Collision Variant {idx}/{len(variants)} | "
                    f"source_type={st or 'doc'} | title={ti}]\n{co}"
                )
                for idx, (st, ti, co) in enumerate(variants, start=1)
            ]
            merged_record = {
                "benchmark_id": "enterpriserag_bench",
                "doc_id": did,
                "source_uri": f"erb://{variants[0][0] or 'doc'}/{did}",
                "doc_type": "MARKDOWN",
                "title": variants[0][1],
                "raw_utf8_text": "\n\n".join(variant_sections),
                "native_metadata": {
                    "source_type": variants[0][0],
                    "merged_collision_variants": len(variants),
                    "variant_source_types": ",".join(v[0] for v in variants),
                },
            }
            _emit_doc_record(merged_record, cf, sf)

    split_counts = {
        sp: _write_jsonl_rows(out_dir / f"queries.{sp}.normalized.jsonl", rows)
        for sp, rows in split_rows.items()
    }
    return _finalize_manifest(
        benchmark_id="enterpriserag_bench",
        raw_sources=[str(docs_parquet), str(qs_parquet)],
        out_dir=out_dir,
        file_names=[
            "corpus.normalized.jsonl",
            "corpus.dev_slice.normalized.jsonl",
            "queries.dev.normalized.jsonl",
            "queries.holdout.normalized.jsonl",
            "queries.test.normalized.jsonl",
        ],
        corpus_count=corpus_count,
        split_counts=split_counts,
        split_with_gold_evidence=split_with_ev,
        extra={
            "dev_slice_target_docs": dev_slice_target_docs,
            "dev_slice_doc_count": dev_slice_count,
            "dev_slice_source_type_counts": dict(sorted(dev_slice_source_type_counts.items())),
            "corpus_source_type_counts": dict(sorted(corpus_source_type_counts.items())),
            "total_unique_gold_doc_ids": len(all_gold_doc_ids),
            "raw_document_rows": raw_row_count,
            "merged_collision_doc_ids": len(collision_buckets),
        },
    )


def run_normalization(
    benchmarks: Sequence[str],
    *,
    raw_root: Path = DEFAULT_DATASETS_ROOT,
    out_root: Path | None = None,
    enterpriserag_target_docs: int = 50000,
) -> dict[str, dict[str, Any]]:
    var_dir = Path(os.environ.get("AR_VAR_DIR") or DEFAULT_VAR_DIR)
    resolved_out = out_root or (var_dir / "normalized_benchmarks")
    resolved_out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    for name in benchmarks:
        if name == "musique":
            results[name] = normalize_musique(raw_root, resolved_out)
        elif name == "wixqa":
            results[name] = normalize_wixqa(raw_root, resolved_out)
        elif name == "longmemeval_s":
            results[name] = normalize_longmemeval_s(raw_root, resolved_out)
        elif name == "longmemeval_v1":
            results[name] = normalize_longmemeval_v1(raw_root, resolved_out)
        elif name == "enterpriserag_bench":
            results[name] = normalize_enterpriserag_bench(
                raw_root,
                resolved_out,
                dev_slice_target_docs=enterpriserag_target_docs,
            )
        elif name in ("herb", "qasper", "locomo", "memoryagentbench"):
            from agent_retrieval.benchmarks.normalize_benchmarks import normalize_one

            results[name] = normalize_one(name, raw_root, resolved_out)
        else:
            raise ValueError(f"Unsupported benchmark '{name}'. Choose from {ALL_BENCHMARKS}.")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize W-1 retrieval benchmarks into canonical JSONL."
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(ALL_BENCHMARKS),
        choices=list(ALL_BENCHMARKS),
        help="Benchmarks to normalize (default: all 4 primary tracks).",
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument(
        "--enterpriserag-target-docs",
        type=int,
        default=50000,
        help="Target doc count for EnterpriseRAG stratified dev slice (default: 50000).",
    )
    args = parser.parse_args(argv)

    summary = run_normalization(
        args.benchmarks,
        raw_root=args.raw_root,
        out_root=args.out_root,
        enterpriserag_target_docs=args.enterpriserag_target_docs,
    )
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
