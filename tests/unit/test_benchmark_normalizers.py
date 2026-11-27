"""Unit tests for the unified Stage W-1 benchmark normalization pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agent_retrieval.benchmarks.normalize_unified import (
    NORMALIZER_SEED,
    normalize_enterpriserag_bench,
    normalize_longmemeval_s,
    normalize_longmemeval_v1,
    normalize_musique,
    normalize_wixqa,
    parse_list_field,
    stratified_split_indices,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class _ArrowLikeList:
    def __init__(self, value: list[str]) -> None:
        self._value = value

    def as_py(self) -> list[str]:
        return list(self._value)


class _NumpyLikeList:
    def __init__(self, value: list[str]) -> None:
        self._value = value

    def tolist(self) -> list[str]:
        return list(self._value)


def test_parse_list_field_variants() -> None:
    assert parse_list_field(None) == []
    assert parse_list_field("   ") == []
    assert parse_list_field('["doc_a", "doc_b", "doc_a"]') == ["doc_a", "doc_b"]
    assert parse_list_field("['doc_1', 'doc_2', None]") == ["doc_1", "doc_2"]
    assert parse_list_field("single_id") == ["single_id"]
    assert parse_list_field(_ArrowLikeList(["x", "y", "x"])) == ["x", "y"]
    assert parse_list_field(_NumpyLikeList(["p", "q"])) == ["p", "q"]
    assert parse_list_field([" a ", "", "b", "a"]) == ["a", "b"]


def test_stratified_split_indices_deterministic_and_proportional() -> None:
    strata = ["A"] * 12 + ["B"] * 8
    first = stratified_split_indices(strata, dev_size=5, holdout_size=5, seed=NORMALIZER_SEED)
    second = stratified_split_indices(strata, dev_size=5, holdout_size=5, seed=NORMALIZER_SEED)
    assert first == second
    assert first.count("dev") == 5
    assert first.count("holdout") == 5
    assert first.count("test") == 10

    a_dev = sum(1 for s, sp in zip(strata, first, strict=True) if s == "A" and sp == "dev")
    b_dev = sum(1 for s, sp in zip(strata, first, strict=True) if s == "B" and sp == "dev")
    assert a_dev == 3
    assert b_dev == 2

    with pytest.raises(ValueError, match="exceeds total records"):
        stratified_split_indices(strata, dev_size=11, holdout_size=10)


def test_normalize_musique_dedup_and_hop_roles(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    out_root = tmp_path / "normalized"

    shared_para = {
        "idx": 0,
        "title": "Project Orin",
        "paragraph_text": "Project Orin uses gateway GW-9.",
        "is_supporting": True,
    }
    rows = []
    for idx in range(4):
        answerable = idx < 3
        rows.append(
            {
                "id": f"mq_{idx}",
                "question": f"Which incident delayed Orin gateway #{idx}?",
                "answerable": answerable,
                "answer": f"INC-{idx}" if answerable else "",
                "answer_aliases": [f"Incident {idx}"] if answerable else [],
                "question_decomposition": [
                    {"id": 1, "paragraph_support_idx": 0},
                    {"id": 2, "paragraph_support_idx": 1},
                ],
                "paragraphs": [
                    shared_para,
                    {
                        "idx": 1,
                        "title": f"Incident {idx}",
                        "paragraph_text": f"GW-9 triggered INC-{idx}.",
                        "is_supporting": True,
                    },
                    {
                        "idx": 2,
                        "title": "Distractor",
                        "paragraph_text": f"Unrelated note {idx}.",
                        "is_supporting": False,
                    },
                ],
            }
        )

    _write_jsonl(raw_root / "MuSiQue" / "musique_full_v1.0_dev.jsonl", rows)
    manifest = normalize_musique(raw_root, out_root)

    # Shared paragraph across 4 queries deduplicates once, plus 4*2 unique = 9 docs.
    assert manifest["corpus_doc_count"] == 9
    assert sum(manifest["query_split_counts"].values()) == 4
    assert manifest["doc_recall_denominator_total"] == 3

    corpus = _read_jsonl(out_root / "musique" / "corpus.normalized.jsonl")
    assert len({row["doc_id"] for row in corpus}) == 9

    all_queries = (
        _read_jsonl(out_root / "musique" / "queries.dev.normalized.jsonl")
        + _read_jsonl(out_root / "musique" / "queries.holdout.normalized.jsonl")
        + _read_jsonl(out_root / "musique" / "queries.test.normalized.jsonl")
    )
    by_id = {q["query_id"]: q for q in all_queries}
    assert by_id["mq_3"]["is_unanswerable"] is True
    assert by_id["mq_3"]["gold_answers"] == []
    assert by_id["mq_3"]["gold_evidence"] == []
    roles = [ev["evidence_role"] for ev in by_id["mq_0"]["gold_evidence"]]
    assert roles == ["BRIDGE_CLUE", "DIRECT_ANSWER"]


def test_normalize_wixqa_combines_subsets_and_parses_article_ids(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    out_root = tmp_path / "normalized"

    _write_jsonl(
        raw_root / "WixQA" / "wix_kb_corpus" / "wix_kb_corpus.jsonl",
        [
            {
                "id": "kb_1",
                "title": "Domain Setup",
                "contents": "Point A records to Wix IP.",
                "url": "https://support.wix.com/kb_1",
                "article_type": "how_to",
            },
            {
                "id": "kb_2",
                "title": "DNS Propagation",
                "contents": "Wait up to 48 hours.",
                "url": "https://support.wix.com/kb_2",
                "article_type": "reference",
            },
        ],
    )
    _write_jsonl(
        raw_root / "WixQA" / "wixqa_expertwritten" / "test.jsonl",
        [
            {
                "question": "How connect domain?",
                "answer": "Point A records.",
                "article_ids": '["kb_1"]',
            },
            {"question": "How long DNS?", "answer": "Up to 48h.", "article_ids": ["kb_2"]},
        ],
    )
    _write_jsonl(
        raw_root / "WixQA" / "wixqa_simulated" / "test.jsonl",
        [
            {
                "question": "DNS setup & wait?",
                "answer": "Set A record then wait.",
                "article_ids": "['kb_1', 'kb_2']",
            },
            {"question": "Where check URL?", "answer": "Dashboard.", "article_ids": ["kb_1"]},
        ],
    )

    manifest = normalize_wixqa(raw_root, out_root)
    assert manifest["corpus_doc_count"] == 2
    assert sum(manifest["query_split_counts"].values()) == 4
    assert manifest["doc_recall_denominator_total"] == 4

    queries = (
        _read_jsonl(out_root / "wixqa" / "queries.dev.normalized.jsonl")
        + _read_jsonl(out_root / "wixqa" / "queries.holdout.normalized.jsonl")
        + _read_jsonl(out_root / "wixqa" / "queries.test.normalized.jsonl")
    )
    assert any(q["query_id"] == "sim_0000" and len(q["gold_evidence"]) == 2 for q in queries)
    assert all(q["eval_track"] == "COVERAGE_NUGGETS" for q in queries)


def test_normalize_longmemeval_s_excludes_images_and_keeps_tree(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    out_root = tmp_path / "normalized"
    lme_root = raw_root / "longmemeval-v2"

    _write_jsonl(
        lme_root / "trajectories.jsonl",
        [
            {
                "id": "traj_1",
                "domain": "mail",
                "environment": "webmail",
                "goal": "Archive message",
                "outcome": "success",
                "start_url": "https://mail.local",
                "states": [
                    {
                        "step": 0,
                        "url": "https://mail.local/inbox",
                        "thought": "Select mail",
                        "action": "click(row_1)",
                        "accessibility_tree": "[button Archive]",
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        lme_root / "questions.jsonl",
        [
            {
                "id": "q_img",
                "question": "What color icon?",
                "answer": "blue",
                "image": "img.png",
                "question_type": "visual",
                "domain": "mail",
            },
            {
                "id": "q_abs",
                "question": "When did user upgrade RAM?",
                "answer": "Unknown",
                "image": None,
                "question_type": "single-session-abs",
                "domain": "mail",
            },
            *[
                {
                    "id": f"q_txt_{i}",
                    "question": f"What happened step {i}?",
                    "answer": "Archived",
                    "image": None,
                    "question_type": "single-session-user",
                    "domain": "mail",
                    "eval_function": "contains('Archived')",
                }
                for i in range(3)
            ],
        ],
    )
    haystack_path = lme_root / "haystacks" / "lme_v2_small.json"
    haystack_path.parent.mkdir(parents=True, exist_ok=True)
    haystack_path.write_text(
        json.dumps({"q_img": ["traj_1"], "q_abs": ["traj_1"], "q_txt_0": ["traj_1"]}),
        encoding="utf-8",
    )

    manifest = normalize_longmemeval_s(raw_root, out_root)
    assert manifest["corpus_doc_count"] == 1
    assert sum(manifest["query_split_counts"].values()) == 4
    assert manifest["image_questions_excluded"] is True
    assert manifest["gold_evidence_available"] is False

    corpus = _read_jsonl(out_root / "longmemeval_s" / "corpus.normalized.jsonl")
    assert corpus[0]["doc_type"] == "AI_CONVERSATION"
    assert len(corpus[0]["conversation_lineage"]) == 3

    haystack_path_out = out_root / "longmemeval_s" / "haystack_doc_ids.json"
    filtered_haystacks = json.loads(haystack_path_out.read_text())
    assert "q_img" not in filtered_haystacks
    assert filtered_haystacks["q_abs"] == ["traj_1"]


def test_normalize_enterpriserag_bench_parquet_and_dev_slice(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    out_root = tmp_path / "normalized"
    erb_data = raw_root / "EnterpriseRAG-Bench" / "data"
    (erb_data / "documents").mkdir(parents=True, exist_ok=True)
    (erb_data / "questions").mkdir(parents=True, exist_ok=True)

    docs_table = pa.table(
        {
            "doc_id": ["d1", "d2", "d3", "d4", "d5"],
            "source_type": ["wiki", "git", "slack", "wiki", "wiki"],
            "title": ["Doc 1", "Doc 2", "Doc 3", "Doc 4", "Doc 5"],
            "content": [
                "# Header 1\nBody",
                "Plain text 2",
                "Slack message 3",
                "Filler 4",
                "Filler 5",
            ],
        }
    )
    pq.write_table(docs_table, erb_data / "documents" / "test.parquet")

    qs_table = pa.table(
        {
            "question_id": ["q1", "q2", "q3", "q4"],
            "question": ["What is d1?", "What is d2?", "Compare everything?", "What is missing?"],
            "question_type": ["fact", "fact", "high_level", "info_not_found"],
            "expected_doc_ids": [["d1"], ["d2", "d3"], [], []],
            "answer_facts": [["Fact A"], ["Fact B"], ["Fact C"], []],
            "gold_answer": ["Ans 1", "Ans 2", "Ans 3", ""],
        }
    )
    pq.write_table(qs_table, erb_data / "questions" / "test.parquet")

    manifest = normalize_enterpriserag_bench(raw_root, out_root, dev_slice_target_docs=4)
    assert manifest["corpus_doc_count"] == 5
    assert manifest["dev_slice_doc_count"] == 4
    assert manifest["doc_recall_denominator_total"] == 2
    assert sum(manifest["query_split_counts"].values()) == 4

    dev_slice_path = out_root / "enterpriserag_bench" / "corpus.dev_slice.normalized.jsonl"
    dev_slice_ids = {row["doc_id"] for row in _read_jsonl(dev_slice_path)}
    assert {"d1", "d2", "d3"}.issubset(dev_slice_ids)


def test_normalize_enterpriserag_bench_collision_merge(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    out_root = tmp_path / "normalized"
    erb_data = raw_root / "EnterpriseRAG-Bench" / "data"
    (erb_data / "documents").mkdir(parents=True, exist_ok=True)
    (erb_data / "questions").mkdir(parents=True, exist_ok=True)

    docs_table = pa.table(
        {
            "doc_id": ["d_dup", "d_dup", "d_other"],
            "source_type": ["jira", "confluence", "slack"],
            "title": ["Ticket Original", "Ticket Updated", "Slack Thread"],
            "content": [
                "Priya Desai cost-ops approval\u2028line",
                "Updated ~$0.9k spend\u2029para",
                "Unrelated note",
            ],
        }
    )
    pq.write_table(docs_table, erb_data / "documents" / "test.parquet")

    qs_table = pa.table(
        {
            "question_id": ["q1", "q2"],
            "question": ["Who approves cleanup?", "What happened on Slack?"],
            "question_type": ["conflicting_info", "fact"],
            "expected_doc_ids": [["d_dup"], ["d_other"]],
            "answer_facts": [["Priya Desai cost-ops"], ["Slack note"]],
            "gold_answer": ["cost-ops", "Unrelated note"],
        }
    )
    pq.write_table(qs_table, erb_data / "questions" / "test.parquet")

    manifest = normalize_enterpriserag_bench(raw_root, out_root, dev_slice_target_docs=2)
    assert manifest["corpus_doc_count"] == 2
    assert manifest["raw_document_rows"] == 3
    assert manifest["merged_collision_doc_ids"] == 1

    corpus_path = out_root / "enterpriserag_bench" / "corpus.normalized.jsonl"
    corpus_raw_lines = corpus_path.read_text(encoding="utf-8").splitlines()
    assert len(corpus_raw_lines) == 2
    assert "\u2028" not in corpus_raw_lines[0]
    assert "\u2029" not in corpus_raw_lines[0]
    corpus = [json.loads(line) for line in corpus_raw_lines]
    by_id = {row["doc_id"]: row for row in corpus}
    assert sorted(by_id) == ["d_dup", "d_other"]
    merged = by_id["d_dup"]
    assert merged["doc_type"] == "MARKDOWN"
    assert "Priya Desai cost-ops approval\u2028line" in merged["raw_utf8_text"]
    assert "Updated ~$0.9k spend\u2029para" in merged["raw_utf8_text"]
    assert merged["native_metadata"]["merged_collision_variants"] == 2
    assert merged["native_metadata"]["variant_source_types"] == "jira,confluence"


def test_normalize_longmemeval_v1_disambiguates_dates_and_abstention(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    out_root = tmp_path / "normalized"
    v1_path = raw_root / "longmemeval-cleaned" / "longmemeval_s_cleaned.json"
    v1_path.parent.mkdir(parents=True, exist_ok=True)
    v1_path.write_text(
        json.dumps(
            [
                {
                    "question_id": "v1_q1",
                    "question_type": "temporal-reasoning",
                    "question": "How many days passed since I bought the camera?",
                    "answer": 14,
                    "question_date": "2023/05/15 (Mon) 09:00",
                    "haystack_dates": ["2023/05/01 (Mon) 10:00", "2023/05/02 (Tue) 11:00"],
                    "haystack_session_ids": ["s_shared", "s_other"],
                    "haystack_sessions": [
                        [
                            {"role": "user", "content": "Bought camera on May 1."},
                            {"role": "assistant", "content": "Nice!"},
                        ],
                        [
                            {"role": "user", "content": "Went jogging."},
                            {"role": "assistant", "content": "Great!"},
                        ],
                    ],
                    "answer_session_ids": ["s_shared"],
                },
                {
                    "question_id": "v1_q2",
                    "question_type": "single-session-user",
                    "question": "What lens did I mention in June?",
                    "answer": "35mm prime",
                    "question_date": "2023/06/10 (Sat) 12:00",
                    "haystack_dates": ["2023/06/01 (Thu) 09:00"],
                    "haystack_session_ids": ["s_shared"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "Looking at a 35mm prime lens."}],
                    ],
                    "answer_session_ids": ["s_shared"],
                },
                {
                    "question_id": "v1_q3_abs",
                    "question_type": "single-session-assistant",
                    "question": "What unrecorded flight did I take?",
                    "answer": "I did not mention any flight.",
                    "question_date": "2023/07/01 (Sat) 08:00",
                    "haystack_dates": ["2023/06/01 (Thu) 09:00"],
                    "haystack_session_ids": ["s_shared"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "Looking at a 35mm prime lens."}],
                    ],
                    "answer_session_ids": [],
                },
            ]
        ),
        encoding="utf-8",
    )

    manifest = normalize_longmemeval_v1(raw_root, out_root)
    assert manifest["corpus_doc_count"] == 3
    assert sum(manifest["query_split_counts"].values()) == 3
    assert manifest["gold_evidence_available"] is True

    corpus = _read_jsonl(out_root / "longmemeval_v1" / "corpus.normalized.jsonl")
    doc_by_id = {row["doc_id"]: row for row in corpus}
    shared_docs = [did for did in doc_by_id if did == "s_shared" or did.startswith("s_shared__d_")]
    assert len(shared_docs) == 2

    all_queries = []
    for split_name in ("dev", "holdout", "test"):
        split_file = out_root / "longmemeval_v1" / f"queries.{split_name}.normalized.jsonl"
        if split_file.exists():
            all_queries.extend(_read_jsonl(split_file))
    q_by_id = {q["query_id"]: q for q in all_queries}

    assert q_by_id["v1_q1"]["gold_answers"] == ["14"]
    assert q_by_id["v1_q1"]["is_unanswerable"] is False
    assert len(q_by_id["v1_q1"]["gold_evidence"]) == 1
    q1_doc = doc_by_id[q_by_id["v1_q1"]["gold_evidence"][0]["doc_id"]]
    q2_doc = doc_by_id[q_by_id["v1_q2"]["gold_evidence"][0]["doc_id"]]
    assert q1_doc["doc_id"] != q2_doc["doc_id"]
    assert q1_doc["doc_id"] == "s_shared"
    assert q2_doc["doc_id"].startswith("s_shared__d_")
    assert "May 1" in q1_doc["raw_utf8_text"]
    assert "35mm prime" in q2_doc["raw_utf8_text"]

    assert q_by_id["v1_q3_abs"]["is_unanswerable"] is True
    assert q_by_id["v1_q3_abs"]["gold_evidence"] == []
    haystack_raw = (out_root / "longmemeval_v1" / "haystack_doc_ids.json").read_text(
        encoding="utf-8"
    )
    haystack_map = json.loads(haystack_raw)
    assert haystack_map["v1_q1"] == ["s_shared", "s_other"]
    assert haystack_map["v1_q2"] == [q2_doc["doc_id"]]

