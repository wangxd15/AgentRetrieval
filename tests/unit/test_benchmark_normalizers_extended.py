"""Unit tests for Stage W9 normalizer upgrades (WixQA LinkGraph, HERB RAG Map, LoCoMo, MAB TTL)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from agent_retrieval.benchmarks.normalize_benchmarks import (
    _format_locomo_session,
    _split_herb_answer_into_nuggets,
    normalize_herb,
    normalize_memoryagentbench,
)
from agent_retrieval.benchmarks.normalize_unified import build_wixqa_clean_linkgraph_corpus


def test_wixqa_clean_linkgraph_resolves_headings_tables_and_bidirectional_links(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "wix_kb_corpus.jsonl"
    rows = [
        {
            "id": "art_a",
            "title": "Connecting a Domain",
            "url": "https://support.wix.com/en/article/connecting-a-domain",
            "article_type": "article",
            "contents": "Fallback text",
            "html_content": (
                "<h2>DNS Setup</h2>"
                "<div>Step one: open domain settings.</div>"
                '<div>See <a href="https://support.wix.com/en/article/transferring-domain">'
                "Transferring Domain</a>.</div>"
                "<table><tr><th>Record</th><th>Value</th></tr>"
                "<tr><td>A</td><td>185.230.63.107</td></tr></table>"
            ),
        },
        {
            "id": "art_b",
            "title": "Transferring Domain",
            "url": "https://support.wix.com/en/article/transferring-domain",
            "article_type": "article",
            "contents": "Unlock your domain before transfer.",
            "html_content": "<h2>Transfer Checklist</h2><p>Unlock at current registrar.</p>",
        },
    ]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    docs = {d["doc_id"]: d for d in build_wixqa_clean_linkgraph_corpus(corpus_path)}
    assert len(docs) == 2

    a_text = docs["art_a"]["raw_utf8_text"]
    assert "## DNS Setup" in a_text
    assert "| Record | Value |" in a_text
    assert "[art_b] Transferring Domain" in a_text
    a_out = json.loads(docs["art_a"]["native_metadata"]["out_links_json"])
    assert a_out == [{"target_doc_id": "art_b", "target_title": "Transferring Domain"}]

    b_in = json.loads(docs["art_b"]["native_metadata"]["in_links_json"])
    assert b_in == [{"target_doc_id": "art_a", "target_title": "Connecting a Domain"}]
    assert "Referenced By (Backlinks):" in docs["art_b"]["raw_utf8_text"]


def test_herb_rag_compliance_metadata_resolution_and_nuggets(tmp_path: Path) -> None:
    raw_root = tmp_path / "datasets"
    herb_dir = raw_root / "HERB"
    (herb_dir / "products").mkdir(parents=True)
    (herb_dir / "metadata").mkdir(parents=True)

    # Allowed metadata
    (herb_dir / "metadata" / "employee.json").write_text(
        json.dumps(
            {
                "eid_alice": {
                    "employee_id": "eid_alice",
                    "name": "Alice Wu",
                    "role": "UX Researcher",
                    "location": "San Francisco",
                    "org": "einstein",
                }
            }
        ),
        encoding="utf-8",
    )
    (herb_dir / "metadata" / "customers_data.json").write_text(
        json.dumps(
            [
                {
                    "id": "CUST-0009",
                    "name": "Frank Lewis",
                    "role": "PM",
                    "company": "BlueWave",
                }
            ]
        ),
        encoding="utf-8",
    )
    (herb_dir / "metadata" / "salesforce_team.json").write_text(
        json.dumps(
            [
                {
                    "employee_id": "eid_vp1",
                    "name": "Hannah Taylor",
                    "role": "VP of Engineering",
                    "location": "SF",
                    "org": "einstein",
                    "ux_researchers": [
                        {
                            "employee_id": "eid_alice",
                            "name": "Alice Wu",
                            "role": "UX Researcher",
                            "location": "San Francisco",
                            "org": "einstein",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    # Product JSON containing Oracle-only sentinel fields that MUST NOT be read or emitted
    product_payload = {
        "team": [{"employee_id": "ORACLE_SECRET_TEAM_SENTINEL", "name": "Oracle Forbidden"}],
        "customers": [{"id": "ORACLE_SECRET_CUSTOMER_SENTINEL", "name": "Oracle Cust"}],
        "slack": [
            {
                "id": "slk_1",
                "Channel": {"name": "dev-synthx"},
                "Message": {
                    "User": {
                        "userId": "eid_alice",
                        "timestamp": "2026-08-10T10:00:00",
                        "text": "Customer CUST-0009 requested GraphQL support in synthCoreX.",
                    },
                    "Reactions": [],
                },
                "ThreadReplies": [],
            }
        ],
        "documents": [],
        "meeting_transcripts": [],
        "meeting_chats": [],
        "urls": [],
        "prs": [],
        "answerable_questions": [
            {
                "type": "content",
                "question": "What improvements were requested for SynthProd?",
                "ground_truth": [
                    "- Add GraphQL support for customer accounts.",
                    "- Improve latency of alert endpoints.",
                ],
                "citations": ["slk_1"],
            }
        ],
        "unanswerable_questions": [],
    }
    (herb_dir / "products" / "SynthProd.json").write_text(
        json.dumps(product_payload), encoding="utf-8"
    )

    out_root = tmp_path / "norm"
    normalize_herb(raw_root, out_root)

    corpus_text = (out_root / "herb" / "corpus.normalized.jsonl").read_text(encoding="utf-8")
    assert "ORACLE_SECRET_TEAM_SENTINEL" not in corpus_text
    assert "ORACLE_SECRET_CUSTOMER_SENTINEL" not in corpus_text

    docs = {
        json.loads(line)["doc_id"]: json.loads(line)
        for line in corpus_text.splitlines()
        if line.strip()
    }
    assert "SynthProd/slk_1" in docs
    assert "herb_map/SynthProd" in docs
    assert docs["metadata/employee"]["doc_type"] == "MARKDOWN"
    slk_text = docs["SynthProd/slk_1"]["raw_utf8_text"]
    assert "Alice Wu" in slk_text
    assert "CUST-0009 (Frank Lewis, PM at BlueWave)" in slk_text
    assert "herb_map/SynthProd" in docs["SynthProd/slk_1"]["native_metadata"]["out_links_json"]

    map_text = docs["herb_map/SynthProd"]["raw_utf8_text"]
    assert "Navigation Index Only" in map_text
    assert "Alice Wu" in map_text
    assert "SynthProd/slk_1" in map_text

    all_qs = []
    for sp in ("dev", "holdout", "test"):
        p = out_root / "herb" / f"queries.{sp}.normalized.jsonl"
        all_qs.extend(
            json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    assert len(all_qs) == 1
    assert all_qs[0]["gold_nuggets"] == [
        "Add GraphQL support for customer accounts.",
        "Improve latency of alert endpoints.",
    ]

    # Verify intro headers stripped while preserving meaningful bullets
    split_res = _split_herb_answer_into_nuggets(
        "Based on the provided documents:\n- Fix bug A in Slack.\n2. Update PR #12 tests."
    )
    assert split_res == ["Fix bug A in Slack.", "Update PR #12 tests."]


def test_locomo_chronological_session_headers_and_links() -> None:
    doc = _format_locomo_session(
        "conv-9",
        2,
        "1:15 pm on 14 May, 2023",
        [
            {"speaker": "Alice", "dia_id": "D2:1", "text": "Hi Bob!"},
            {"speaker": "Bob", "dia_id": "D2:2", "text": "Hello Alice!"},
        ],
        total_sessions=5,
        prev_doc_id="conv-9__session_1",
        next_doc_id="conv-9__session_3",
    )
    assert "Session 2 of 5" in doc["raw_utf8_text"]
    assert "Speakers: Alice, Bob" in doc["raw_utf8_text"]
    assert "Prev=conv-9__session_1 | Next=conv-9__session_3" in doc["raw_utf8_text"]
    links = json.loads(doc["native_metadata"]["out_links_json"])
    assert [x["target_doc_id"] for x in links] == ["conv-9__session_1", "conv-9__session_3"]


def test_mab_includes_ttl_without_mixing_base_splits(tmp_path: Path) -> None:
    mab_dir = tmp_path / "datasets" / "memoryagentbench" / "data"
    mab_dir.mkdir(parents=True)

    def _write_pq(path: Path, rows: list[dict[str, object]]) -> None:
        tb = pa.table(
            {
                "context": [r["context"] for r in rows],
                "questions": [r["questions"] for r in rows],
                "answers": [r["answers"] for r in rows],
                "metadata": [r["metadata"] for r in rows],
            }
        )
        pq.write_table(tb, path)

    _write_pq(
        mab_dir / "Accurate_Retrieval-00000-of-00001.parquet",
        [
            {
                "context": "Episode fact 1.",
                "questions": [f"AR Q{i}?" for i in range(4)],
                "answers": [[f"ans{i}"] for i in range(4)],
                "metadata": {"source": "ruler_qa1_197K"},
            }
        ],
    )
    _write_pq(
        mab_dir / "Conflict_Resolution-00000-of-00001.parquet",
        [
            {
                "context": "1. Alice lives in Rome.\n\n2. Alice lives in Milan.",
                "questions": ["Where does Alice live?", "Second CR Q?"],
                "answers": [["Milan"], ["Milan"]],
                "metadata": {"source": "factconsolidation_mh_32k"},
            }
        ],
    )
    long_det = "\n\n".join(f"CHAPTER {i}: Clue segment " + ("text " * 650) for i in range(1, 7))
    _write_pq(
        mab_dir / "Long_Range_Understanding-00000-of-00001.parquet",
        [
            {
                "context": long_det,
                "questions": ["Now Answer the Question: Who is guilty? Output:"],
                "answers": [["B. Holmes"]],
                "metadata": {"source": "detective_qa"},
            }
        ],
    )
    _write_pq(
        mab_dir / "Test_Time_Learning-00000-of-00001.parquet",
        [
            {
                "context": "transfer delayed\nlabel: 73\n\nlimit increase\nlabel: 71",
                "questions": [f"Utterance {i}?" for i in range(4)],
                "answers": [[str(i)] for i in range(4)],
                "metadata": {"source": "icl_banking77_5900shot_balance"},
            }
        ],
    )

    out_root = tmp_path / "norm"
    manifest = normalize_memoryagentbench(tmp_path / "datasets", out_root)
    assert sum(manifest["query_split_counts"].values()) == 11
    corpus_docs = {
        json.loads(line)["doc_id"]: json.loads(line)
        for line in (out_root / "memoryagentbench" / "corpus.normalized.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    ep0_links = json.loads(corpus_docs["mab_lru_r000__ep_000"]["native_metadata"]["out_links_json"])
    target_ids = {x["target_doc_id"] for x in ep0_links}
    # Episode 1 of detective_qa links directly to concluding episodes + next episode
    assert any(tid.endswith("__ep_001") for tid in target_ids)
    assert len(ep0_links) >= 2
