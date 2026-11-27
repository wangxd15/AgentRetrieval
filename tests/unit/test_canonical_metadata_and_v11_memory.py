"""Unit tests for v1.1 Canonical Metadata, Identity Alias Resolution, 6-State Wiki & enrich_v11."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_retrieval.compiler import canonical_metadata as cm
from agent_retrieval.compiler import enrich_v11
from agent_retrieval.compiler import hippocampal_compiler as w14
from agent_retrieval.daemon import search_daemon as m3_daemon


def _make_doc(
    doc_id: str,
    raw_text: str,
    *,
    doc_type: str = "MARKDOWN",
    title: str = "",
    native_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "benchmark_id": "test",
        "doc_id": doc_id,
        "doc_type": doc_type,
        "title": title or doc_id,
        "source_uri": f"mem://{doc_id}",
        "raw_utf8_text": raw_text,
        "native_metadata": native_metadata or {},
    }


def test_canonical_metadata_and_alias_normalization() -> None:
    docs = [
        _make_doc(
            "EdgeForce/20260814-0-aaa",
            "Author: eid_102 (Ian Miller)\nPosted by @ianmiller on 2026-08-14 regarding PR#42 and INC-9.\n",
            title="[EdgeForce | slack] #eng-core",
            native_metadata={"product": "EdgeForce", "source_type": "slack"},
        ),
        _make_doc(
            "EdgeForce/pr/42",
            "Author: @ianmiller\nStatus: Merged\nFixes ISSUE-17 and PR#42.",
            title="[EdgeForce | PR] Fix UTF-8 slicer",
            native_metadata={"product": "EdgeForce", "source_type": "pr_links"},
        ),
    ]
    alias_map = cm.build_partition_identity_alias_map(docs)
    assert alias_map["eid_102"] == "Ian Miller"
    assert alias_map["@ianmiller"] == "Ian Miller"

    c_slack = cm.extract_canonical_metadata(
        docs[0], partition_key="herb::EdgeForce", scope_group="EdgeForce", alias_map=alias_map
    )
    assert set(c_slack.keys()) == {
        "partition_key",
        "source_type",
        "container",
        "created_date",
        "author",
        "owner",
        "participants",
        "project_scope",
        "native_status",
        "ref_ids",
    }
    assert c_slack["source_type"] == "slack"
    assert c_slack["created_date"] == "2026-08-14"
    assert c_slack["author"] == "Ian Miller"
    assert "Ian Miller" in c_slack["participants"]
    assert "PR#42" in c_slack["ref_ids"]
    assert "INC-9" in c_slack["ref_ids"]

    c_pr = cm.extract_canonical_metadata(
        docs[1], partition_key="herb::EdgeForce", scope_group="EdgeForce", alias_map=alias_map
    )
    assert c_pr["source_type"] == "pr_issue"
    assert c_pr["author"] == "Ian Miller"
    assert c_pr["native_status"] == "merged"
    assert "ISSUE-17" in c_pr["ref_ids"]

    badge = cm.format_canonical_badge(c_slack)
    assert "type=slack" in badge
    assert "date=2026-08-14" in badge
    assert "actors=Ian Miller" in badge

    herb_pr = _make_doc(
        "ActionGenie/github_com_salesforce_onForceX_pull_1",
        (
            "# [ActionGenie | prs] Integrate Slack Events API\n\n"
            "[Artifact Metadata]\n"
            "- Product: ActionGenie\n"
            "- Artifact ID: ActionGenie/github_com_salesforce_onForceX_pull_1 | Source Type: prs\n"
            "- Resolved Participants: eid_13cb0e90 (Julia Davis, Software Engineer, slack); eid_4bcfb482 (Bob Garcia, Software Engineer, slack)\n\n"
            "https://github.com/salesforce/onForceX/pull/1 state=closed merged=True created=2026-08-10T08:15:00 by eid_13cb0e90\n"
        ),
        title="[ActionGenie | prs] Integrate Slack Events API",
        native_metadata={"product": "ActionGenie", "source_type": "prs"},
    )
    herb_slack = _make_doc(
        "ActionGenie/20260814-0-5b042",
        (
            "# [ActionGenie | slack] develop-ianmiller-ActionGenie\n\n"
            "- Resolved Participants: eid_13cb0e90 (Julia Davis, Software Engineer, slack)\n\n"
            "eid_13cb0e90 (2026-08-10T22:50:00): Hi team, please check PR#1.\n"
        ),
        title="[ActionGenie | slack] develop-ianmiller-ActionGenie",
        native_metadata={"product": "ActionGenie", "source_type": "slack"},
    )
    h_alias = cm.build_partition_identity_alias_map([herb_pr, herb_slack])
    h_pr_meta = cm.extract_canonical_metadata(herb_pr, partition_key="herb::ActionGenie", scope_group="ActionGenie", alias_map=h_alias)
    assert h_pr_meta["native_status"] == "merged"
    assert h_pr_meta["author"] == "Julia Davis"
    assert h_pr_meta["created_date"] == "2026-08-10"
    assert h_pr_meta["container"] == "ActionGenie"
    assert "Bob Garcia" in h_pr_meta["participants"]
    assert "PR#1" in h_pr_meta["ref_ids"]
    h_pr_badge = cm.format_canonical_badge(h_pr_meta, doc_id=herb_pr["doc_id"])
    assert "type=pr_issue | status=merged | date=2026-08-10" in h_pr_badge

    h_slack_meta = cm.extract_canonical_metadata(herb_slack, partition_key="herb::ActionGenie", scope_group="ActionGenie", alias_map=h_alias)
    assert h_slack_meta["container"] == "develop-ianmiller-ActionGenie"
    assert h_slack_meta["created_date"] == "2026-08-10"


def test_tri_state_filter_supports_canonical_lists_and_missing_safe() -> None:
    d_locomo = _make_doc(
        "conv-26__session_1",
        (
            "[Chronological Context: Prev=none | Next=conv-26__session_2]\n"
            "2023-05-08\n"
            "[D1:1] [Caroline] Went to support group, back from yesterday when I took it for a ride. Can you hear from you about the tournament?\n"
            "[D1:2] [Melanie] From the tournament I heard good news!\n"
        ),
        doc_type="AI_CONVERSATION",
        native_metadata={"sample_id": "conv-26", "speakers": "Caroline, Melanie", "session_date": "1:56 pm on 8 May, 2023"},
    )
    canon = cm.extract_canonical_metadata(d_locomo, partition_key="locomo::conv-26", scope_group="conv-26")
    assert canon["author"] == ""
    assert canon["owner"] == ""
    assert canon["participants"] == ["Caroline", "Melanie"]
    assert cm.format_canonical_badge(canon, doc_id="conv-26__session_1") == "date=2023-05-08 | actors=Caroline,Melanie"
    cm.attach_canonical_metadata(d_locomo, canon)

    doc_meta = m3_daemon.DocMeta(
        doc_id="conv-26__session_1",
        title="conv-26 Session 1",
        raw_bin_offset=0,
        raw_byte_length=40,
        created_at="2023-05-08T00:00:00Z",
        native_metadata=d_locomo["native_metadata"],
        chunk_ords=[0],
        chunk_starts=[0],
        section_chunk_ords={},
    )
    doc_undated = m3_daemon.DocMeta(
        doc_id="doc_undated",
        title="Undated",
        raw_bin_offset=0,
        raw_byte_length=10,
        created_at="",
        native_metadata={"canonical_metadata_json": json.dumps({"source_type": "doc", "created_date": ""})},
        chunk_ords=[1],
        chunk_starts=[0],
        section_chunk_ords={},
    )

    # Case-insensitive list membership & fallback into canonical_metadata_json
    assert m3_daemon._matches_tri_state_filter(
        doc_meta,
        time_range=["2023-05-01", "2023-05-31"],
        must_match_metadata={"source_type": "agent_session", "participants": "caroline"},
        include_missing_metadata=False,
    )
    assert not m3_daemon._matches_tri_state_filter(
        doc_meta,
        time_range=["2024-01-01", "2024-12-31"],
        must_match_metadata=None,
        include_missing_metadata=True,
    )
    # Undated doc with created_date="" MUST pass when include_missing_metadata=True, fail when False
    assert m3_daemon._matches_tri_state_filter(
        doc_undated,
        time_range=["2023-05-01", "2023-05-31"],
        must_match_metadata=None,
        include_missing_metadata=True,
    )
    assert not m3_daemon._matches_tri_state_filter(
        doc_undated,
        time_range=["2023-05-01", "2023-05-31"],
        must_match_metadata=None,
        include_missing_metadata=False,
    )


def test_wiki_card_6_state_dead_ends_and_kg_events() -> None:
    raw_doc = "L1\nRetry 1 failed due to OOM\nRetry 2 failed due to OOM\nFinal v2 succeeded\n"
    lidx = w14.compute_line_byte_index(raw_doc)
    cat = {
        "R1": w14.SourceCatalogItem("R1", "doc1", 2, 2, *lidx.span_bytes(2, 2), "Retry 1 failed"),
        "R2": w14.SourceCatalogItem("R2", "doc1", 3, 3, *lidx.span_bytes(3, 3), "Retry 2 failed"),
        "R3": w14.SourceCatalogItem("R3", "doc1", 4, 4, *lidx.span_bytes(4, 4), "Final v2 succeeded"),
    }
    node = w14.LocalWikiNode(
        node_id="n1",
        partition_key="herb::EdgeForce",
        scope_group="EdgeForce",
        canonical_name="Batch Indexer",
        entity_type="PROJECT_OR_WORKSTREAM",
        aliases=["Batch Indexer"],
        identity_definition="Batch indexer workstream",
        disambiguation_note="",
        current_snapshot=[
            {"claim": "Final v2 succeeded cleanly", "state": "COMPLETED_SUCCEEDED", "source_ref_ids": ["R3"]}
        ],
        chronological_evolution=[
            {
                "iso_date": "2026-08-01",
                "display_time": "Aug 1",
                "event_or_change": "Single-worker v1 failed on OOM",
                "state": "FAILED",
                "actor": "Alice",
                "rationale": "memory limit",
                "source_ref_ids": ["R1"],
            },
            {
                "iso_date": "2026-08-02",
                "display_time": "Aug 2",
                "event_or_change": "Bigger batch failed on OOM again",
                "state": "ATTEMPT_FAILED",
                "actor": "Alice",
                "rationale": "oom again",
                "source_ref_ids": ["R2"],
            },
            {
                "iso_date": "2026-08-03",
                "display_time": "Aug 3",
                "event_or_change": "Streaming chunked v2 completed",
                "state": "COMPLETED_SUCCEEDED",
                "actor": "Bob",
                "rationale": "bounded memory",
                "source_ref_ids": ["R3"],
            },
        ],
        procedures_and_exceptions=[],
        open_items=[],
        linked_doc_ids=["doc1"],
        source_map=cat,
    )

    card = w14.render_wiki_card_doc(node)
    txt = card["raw_utf8_text"]
    assert "## 2b. Known Dead Ends & Superseded Paths" in txt
    assert "REPEATED_FAILURE (x2)" in txt
    assert "- Timeline Coverage: 3 event(s) (2026-08-01 .. 2026-08-03) | Sources: 1 doc(s)" in txt

    kg_events = json.loads(card["native_metadata"]["kg_events_json"])
    assert len(kg_events) == 3
    assert kg_events[0]["lifecycle_state"] == "REPEATED_FAILURE"
    assert kg_events[2]["lifecycle_state"] == "COMPLETED_SUCCEEDED"
    assert kg_events[0]["start_byte"] == lidx.span_bytes(2, 2)[0]
    assert kg_events[0]["end_byte"] == lidx.span_bytes(2, 2)[1]


def test_enrich_v11_zero_llm_upgrade_preserves_byte_citations(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir(parents=True)

    raw_s1 = "### Date: 2023-05-08\n[D1:1] [Caroline] Tried ceramics first, failed firing.\n"
    raw_s2 = "### Date: 2023-05-15\n[D2:1] [Caroline] Switched to watercolor painting.\n"
    l1 = w14.compute_line_byte_index(raw_s1)
    l2 = w14.compute_line_byte_index(raw_s2)
    sb1, eb1 = l1.span_bytes(2, 2)
    sb2, eb2 = l2.span_bytes(2, 2)

    raw_doc1 = _make_doc(
        "conv-99__session_1",
        raw_s1,
        doc_type="AI_CONVERSATION",
        title="conv-99 Session 1",
        native_metadata={"sample_id": "conv-99", "session_num": 1, "speakers": "Caroline, Melanie"},
    )
    raw_doc2 = _make_doc(
        "conv-99__session_2",
        raw_s2,
        doc_type="AI_CONVERSATION",
        title="conv-99 Session 2",
        native_metadata={"sample_id": "conv-99", "session_num": 2, "speakers": "Caroline, Melanie"},
    )
    wiki_card = _make_doc(
        "wiki_entity::locomo_conv_99_caroline_abc123",
        (
            "# Caroline\n\n"
            "## 1. Identity & Aliases\n"
            "- Partition: `locomo::conv-99` | Type: `PERSON`\n"
            "- Aliases: Caroline\n\n"
            "## 2. Current Snapshot (Latest Valid State)\n"
            f"- [CONFIRMED_FACT] Switched to watercolor painting [[source: conv-99__session_2#L2-L2 (bytes {sb2}..{eb2})]]\n\n"
            "## 3. Chronological Evolution & Instance Directory\n"
            f"- `2023-05-08` (8 May 2023) [FAILED | actor=Caroline]: Ceramics kiln attempt failed | rationale=cracked clay [[source: conv-99__session_1#L2-L2 (bytes {sb1}..{eb1})]]\n"
            f"- `2023-05-15` (15 May 2023) [CONFIRMED_FACT | actor=Caroline]: Switched to watercolor painting [[source: conv-99__session_2#L2-L2 (bytes {sb2}..{eb2})]]\n\n"
            "## Linked Raw Sources\n"
            "- `conv-99__session_1`\n"
            "- `conv-99__session_2`\n"
        ),
        title="[Entity Wiki] Caroline",
        native_metadata={
            "doc_kind": "wiki_card",
            "wiki_card_type": "entity_evolution",
            "partition_key": "locomo::conv-99",
            "scope_group": "conv-99",
            "linked_doc_ids_json": json.dumps(["conv-99__session_1", "conv-99__session_2"]),
        },
    )

    with (in_dir / "corpus.normalized.jsonl").open("w", encoding="utf-8") as f:
        for d in (raw_doc1, raw_doc2, wiki_card):
            f.write(w14._dump_jsonl_line(d))

    report = enrich_v11.enrich_corpus_v11(input_dir=in_dir, output_dir=out_dir, benchmark="locomo")
    assert report["docs_enriched"] == 3
    assert report["wiki_cards_enriched"] == 1
    assert report["kg_events_emitted"] == 2
    assert report["dead_end_cards"] == 1

    out_docs = [json.loads(line) for line in (out_dir / "corpus.normalized.jsonl").read_text("utf-8").splitlines() if line.strip()]
    out_raw1 = next(d for d in out_docs if d["doc_id"] == "conv-99__session_1")
    out_wiki = next(d for d in out_docs if d["doc_id"].startswith("wiki_entity::"))

    canon1 = json.loads(out_raw1["native_metadata"]["canonical_metadata_json"])
    assert canon1["created_date"] == "2023-05-08"
    assert canon1["source_type"] == "agent_session"
    assert "Caroline" in canon1["participants"]

    assert "## 2b. Known Dead Ends & Superseded Paths" in out_wiki["raw_utf8_text"]
    assert f"[[source: conv-99__session_1#L2-L2 (bytes {sb1}..{eb1})]]" in out_wiki["raw_utf8_text"]
    evs = json.loads(out_wiki["native_metadata"]["kg_events_json"])
    assert len(evs) == 2
    assert evs[0]["lifecycle_state"] == "ATTEMPT_FAILED"
    assert evs[0]["start_byte"] == sb1 and evs[0]["end_byte"] == eb1
