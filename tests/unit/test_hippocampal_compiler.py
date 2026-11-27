"""Unit tests for W14 Module M1 3-pass Hippocampal Compiler & strict Wiki scope guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
from tests.unit.test_sag2_h2_kwic_and_date_regex import _build_w8_snapshot

from agent_retrieval.daemon import search_daemon as m3_daemon, snapshot_indexer
from agent_retrieval.compiler import hippocampal_compiler as w14


def test_compute_line_byte_index_multibyte_roundtrip() -> None:
    raw = "Line1: alpha βeta 😊\nLine2: 中文字符 & café\r\nLine3: end"
    idx = w14.compute_line_byte_index(raw)
    raw_b = raw.encode("utf-8")

    assert idx.num_lines == 3
    assert idx.total_bytes == len(raw_b)

    for ln in range(1, idx.num_lines + 1):
        sb, eb = idx.span_bytes(ln, ln)
        sliced = raw_b[sb:eb].decode("utf-8").rstrip("\r\n")
        assert sliced == idx.lines[ln - 1]
        assert idx.line_for_byte(sb) == ln

    sb12, eb12 = idx.span_bytes(1, 2)
    assert raw_b[sb12:eb12].decode("utf-8") == "Line1: alpha βeta 😊\nLine2: 中文字符 & café\r\n"

    serialized = w14._dump_jsonl_line({"raw_utf8_text": "a\u2028b\u2029c"})
    assert "\u2028" not in serialized and "\u2029" not in serialized
    assert json.loads(serialized)["raw_utf8_text"] == "a\u2028b\u2029c"


def test_parse_sortable_iso_date_and_sequence_order() -> None:
    assert w14._parse_sortable_iso_date("May 2023") == "2023-05-01"
    assert w14._parse_sortable_iso_date("August 2023") == "2023-08-01"
    assert w14._parse_sortable_iso_date("August 2023") > w14._parse_sortable_iso_date("May 2023")
    assert w14._parse_sortable_iso_date("next month", "2023-07-15") == "2023-08-01"
    assert w14._parse_sortable_iso_date("yesterday", "2023-07-01") == "2023-06-30"
    assert w14._parse_sortable_iso_date("ep_0031") > w14._parse_sortable_iso_date("ep_0029")


def test_build_sliding_windows_chronological_context_and_herb_threads() -> None:
    docs = [
        {
            "doc_id": "conv-41__session_1",
            "title": "conv-41 | Session 1 | 2023-05-01",
            "raw_utf8_text": (
                "### Date: 2023-05-01\n"
                "[D1:1] [Melanie] Adopted a puppy named Biscuit.\n"
                "[D1:2] [Caroline] Congrats on Biscuit!"
            ),
            "native_metadata": {"sample_id": "conv-41", "session_num": 1},
        },
        {
            "doc_id": "conv-41__session_2",
            "title": "conv-41 | Session 2 | 2023-06-10",
            "raw_utf8_text": (
                "### Date: 2023-06-10\n"
                "[D2:1] [Melanie] Took the puppy to vet checkup."
            ),
            "native_metadata": {"sample_id": "conv-41", "session_num": 2},
        },
    ]
    plan = w14.resolve_partition_plan(benchmark="locomo", docs=docs)
    docs_by_id = {d["doc_id"]: d for d in docs}
    lidx = {did: w14.compute_line_byte_index(d["raw_utf8_text"]) for did, d in docs_by_id.items()}
    wins, _ = w14.build_sliding_windows(plan=plan, docs_by_id=docs_by_id, line_indexes=lidx)

    assert len(wins) == 2
    assert wins[0].primary_doc_id == "conv-41__session_1"
    assert "D2:1" in wins[0].lookahead_text
    assert wins[1].primary_doc_id == "conv-41__session_2"
    assert "Biscuit" in wins[1].pre_context_text

    # HERB multi-message Slack grouping by (channel, date_bucket)
    herb_docs = [
        {
            "doc_id": "EdgeForce/slack/20250105-01",
            "title": "[EdgeForce] #eng-launch",
            "raw_utf8_text": "2025-01-05 Alice: Let's ship flag A.",
            "native_metadata": {"source_type": "slack", "product": "EdgeForce"},
        },
        {
            "doc_id": "EdgeForce/slack/20250105-02",
            "title": "[EdgeForce] #eng-launch",
            "raw_utf8_text": "2025-01-05 Bob: Actually cancel flag A due to latency.",
            "native_metadata": {"source_type": "slack", "product": "EdgeForce"},
        },
    ]
    h_plan = w14.resolve_partition_plan(benchmark="herb", docs=herb_docs)
    h_by_id = {d["doc_id"]: d for d in herb_docs}
    h_lidx = {did: w14.compute_line_byte_index(d["raw_utf8_text"]) for did, d in h_by_id.items()}
    h_wins, _ = w14.build_sliding_windows(plan=h_plan, docs_by_id=h_by_id, line_indexes=h_lidx)

    assert len(h_wins) == 1
    assert h_wins[0].unit_kind == "slack_thread"
    assert len(h_wins[0].doc_slices) == 2
    assert "doc_id=EdgeForce/slack/20250105-01" in h_wins[0].target_numbered_text
    assert "doc_id=EdgeForce/slack/20250105-02" in h_wins[0].target_numbered_text


def test_partition_isolation_and_m3_daemon_all_scope_guard(tmp_path: Path) -> None:
    docs = [
        {
            "doc_id": "conv-41__session_1",
            "title": "conv-41 s1",
            "raw_utf8_text": "[D1:1] [Melanie] Got a puppy named Biscuit.",
            "native_metadata": {"sample_id": "conv-41", "session_num": 1},
        },
        {
            "doc_id": "conv-47__session_1",
            "title": "conv-47 s1",
            "raw_utf8_text": "[D1:1] [John] Adopted a puppy named Rex.",
            "native_metadata": {"sample_id": "conv-47", "session_num": 1},
        },
    ]
    plan = w14.resolve_partition_plan(benchmark="locomo", docs=docs)
    assert plan.isolation_mode == "isolated_conversation"
    assert sorted(plan.partitions) == ["locomo::conv-41", "locomo::conv-47"]

    # Pass 3 must NOT cross-link conv-41 puppy with conv-47 puppy
    cat41 = {
        "R1": w14.SourceCatalogItem("R1", "conv-41__session_1", 1, 1, 0, 12, "Biscuit"),
    }
    cat47 = {
        "R1": w14.SourceCatalogItem("R1", "conv-47__session_1", 1, 1, 0, 12, "Rex"),
    }
    n41 = w14.LocalWikiNode(
        node_id="n41",
        partition_key="locomo::conv-41",
        scope_group="conv-41",
        canonical_name="Puppy Biscuit",
        entity_type="CONCEPT",
        aliases=["puppy"],
        identity_definition="Melanie's puppy in conv-41",
        disambiguation_note="",
        current_snapshot=[
            {"claim": "Puppy Biscuit", "state": "CONFIRMED_FACT", "source_ref_ids": ["R1"]}
        ],
        chronological_evolution=[],
        procedures_and_exceptions=[],
        open_items=[],
        linked_doc_ids=["conv-41__session_1"],
        source_map=cat41,
    )
    n47 = w14.LocalWikiNode(
        node_id="n47",
        partition_key="locomo::conv-47",
        scope_group="conv-47",
        canonical_name="Puppy Rex",
        entity_type="CONCEPT",
        aliases=["puppy"],
        identity_definition="John's puppy in conv-47",
        disambiguation_note="",
        current_snapshot=[
            {"claim": "Puppy Rex", "state": "CONFIRMED_FACT", "source_ref_ids": ["R1"]}
        ],
        chronological_evolution=[],
        procedures_and_exceptions=[],
        open_items=[],
        linked_doc_ids=["conv-47__session_1"],
        source_map=cat47,
    )
    # Fail immediately if Pass 3 tries to invoke LLM in isolated mode
    client = w14.W14CachedLlmClient(cache_dir=tmp_path / "c", api_key="k")
    try:
        res_nodes, disambig, audit = w14.run_pass3_cross_doc_resolution(
            plan=plan,
            nodes_by_pk={"locomo::conv-41": [n41], "locomo::conv-47": [n47]},
            client=client,
        )
    finally:
        client.close()
    assert audit == []
    assert not disambig
    assert res_nodes["locomo::conv-41"][0].linked_doc_ids == ["conv-41__session_1"]
    assert res_nodes["locomo::conv-47"][0].linked_doc_ids == ["conv-47__session_1"]

    # Real M3Daemon hard_scope_filter: all() allows 100%-in-scope wiki, blocks mixed-scope & empty
    snap_docs: list[dict[str, Any]] = [
        {
            "doc_id": "conv-41__s1",
            "title": "conv-41 s1",
            "chunks": [("conv-41__s1::s0::c_0", "conv-41__s1::s0", "S1", "biscuit alpha token")],
        },
        {
            "doc_id": "conv-41__s2",
            "title": "conv-41 s2",
            "chunks": [("conv-41__s2::s0::c_0", "conv-41__s2::s0", "S2", "cedarbrook beta token")],
        },
        {
            "doc_id": "conv-47__s1",
            "title": "conv-47 s1",
            "chunks": [("conv-47__s1::s0::c_0", "conv-47__s1::s0", "S1", "puppy gamma token")],
        },
        {
            "doc_id": "wiki_entity::in_scope_only",
            "title": "[Entity Wiki] Biscuit Cedarbrook",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids_json": json.dumps(["conv-41__s1", "conv-41__s2"]),
                "stage1_index_terms": "biscuit cedarbrook puppy valid",
            },
            "chunks": [
                ("wiki_entity::in_scope_only::c_0", "w1", "W1", "biscuit cedarbrook valid puppy")
            ],
        },
        {
            "doc_id": "wiki_entity::mixed_leak",
            "title": "[Entity Wiki] Biscuit Cedarbrook Mix",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids_json": json.dumps(["conv-41__s1", "conv-47__s1"]),
                "stage1_index_terms": "biscuit cedarbrook puppy leaked",
            },
            "chunks": [
                ("wiki_entity::mixed_leak::c_0", "w2", "W2", "biscuit cedarbrook leaked puppy")
            ],
        },
        {
            "doc_id": "wiki_entity::empty_links",
            "title": "[Entity Wiki] Biscuit Cedarbrook Empty",
            "native_metadata": {
                "doc_kind": "wiki_card",
                "wiki_card_type": "entity_evolution",
                "linked_doc_ids_json": "[]",
                "stage1_index_terms": "biscuit cedarbrook puppy empty",
            },
            "chunks": [
                ("wiki_entity::empty_links::c_0", "w3", "W3", "biscuit cedarbrook empty puppy")
            ],
        },
    ]
    for i in range(16):
        snap_docs.append(
            {
                "doc_id": f"conv-41__noise_{i}",
                "title": f"Noise {i}",
                "chunks": [
                    (
                        f"conv-41__noise_{i}::s0::c_0",
                        f"conv-41__noise_{i}::s0",
                        "Noise",
                        f"casual weather greeting day {i} in city",
                    )
                ],
            }
        )
    snap_dir = _build_w8_snapshot(tmp_path, snap_docs, name="snap_w14_scope_guard")
    snapshot_indexer.build_snapshot_indexes(snap_dir, build_bm25=True, build_rg=True)
    daemon = m3_daemon.M3DaemonState()
    daemon.open_snapshot({"snapshot_dir": str(snap_dir)})
    scope_ids = ["conv-41__s1", "conv-41__s2"] + [f"conv-41__noise_{i}" for i in range(16)]
    resp = daemon.multi_condition_search(
        {
            "snapshot_dir": str(snap_dir),
            "profile": "statistical_bm25_v1",
            "top_k": 20,
            "enable_sag2": False,
            "enable_jev_rerank": False,
            "hard_scope_filter": {"doc_ids": scope_ids},
            "sub_queries": [
                {
                    "qi_id": "qi_0",
                    "qi_text": "biscuit cedarbrook",
                    "conditions": [
                        {
                            "condition_id": "c_0",
                            "strictness_tier": "MODERATE",
                            "lexical_chunk_query": "biscuit cedarbrook",
                        }
                    ],
                }
            ],
        }
    )

    wiki_doc_ids = {w["doc_id"] for w in resp.get("matched_wiki_cards", [])}
    assert "wiki_entity::in_scope_only" in wiki_doc_ids
    assert "wiki_entity::mixed_leak" not in wiki_doc_ids
    assert "wiki_entity::empty_links" not in wiki_doc_ids


def test_compile_m1_end_to_end_4pass_with_pass3_disambig_and_pass4_revise_quarantine(
    tmp_path: Path,
) -> None:
    var_dir = tmp_path / "var"
    in_dir = var_dir / "normalized_benchmarks" / "wixqa"
    in_dir.mkdir(parents=True)

    d1_text = (
        "### Wix Portfolio Billing\n"
        "Portfolio sites allow up to 50 galleries.\n"
        "Pro plan required for client invoicing."
    )
    d2_text = (
        "### Wix Portfolio Gallery Updates\n"
        "On 2025-02-10 gallery limit increased to 100.\n"
        "Exception: Free tier remains capped at 10 galleries."
    )
    d3_text = (
        "### Wix CMS Collections\n"
        "CMS collections use dynamic dataset bindings.\n"
        "CMS limits differ from Wix Portfolio galleries."
    )
    docs = [
        {"doc_id": "kb_port_1", "title": "Wix Portfolio", "raw_utf8_text": d1_text},
        {"doc_id": "kb_port_2", "title": "Portfolio Limits", "raw_utf8_text": d2_text},
        {"doc_id": "kb_cms_1", "title": "Wix CMS", "raw_utf8_text": d3_text},
    ]
    with (in_dir / "corpus.normalized.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    def _msg(obj: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(obj)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    def _handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = {str(m.get("role")): str(m.get("content") or "") for m in body["messages"]}
        sys_p = msgs.get("system", "")
        usr_p = msgs.get("user", "")

        if "Hippocampal Memory Indexer" in sys_p:
            assert body["model"] == w14.PASS1_MODEL
            assert body["reasoning_effort"] == w14.PASS1_EFFORT
            if "kb_port_1" in usr_p:
                return _msg(
                    {
                        "window_summary": "Wix Portfolio initial billing rules.",
                        "has_substantive_memory": True,
                        "entities": [
                            {
                                "canonical_name": "Wix Portfolio",
                                "surface_forms": ["Portfolio"],
                                "entity_type": "PRODUCT_OR_FEATURE",
                                "brief_definition": "Wix Portfolio Showcase app",
                            }
                        ],
                        "episodic_events": [
                            {
                                "fact": "Wix Portfolio initially allowed 50 galleries.",
                                "speaker_or_actor": "Document",
                                "origin": "human_or_doc",
                                "state": "CONFIRMED_FACT",
                                "rationale": "",
                                "raw_time_expr": "",
                                "iso_date": "2024-01-01",
                                "line_span": [2, 2],
                            }
                        ],
                        "procedural_rules": [],
                        "semantic_attributes": [],
                        "unresolved_references": [],
                        "index_terms": ["portfolio", "galleries", "50"],
                    }
                )
            if "kb_port_2" in usr_p:
                return _msg(
                    {
                        "window_summary": "Wix Portfolio updated limit and Free exception.",
                        "has_substantive_memory": True,
                        "entities": [
                            {
                                "canonical_name": "Wix Portfolio",
                                "surface_forms": ["Portfolio"],
                                "entity_type": "PRODUCT_OR_FEATURE",
                                "brief_definition": "Wix Portfolio Showcase app",
                            },
                            {
                                "canonical_name": "Wix Showcase Bogus",
                                "surface_forms": ["Showcase"],
                                "entity_type": "CONCEPT",
                                "brief_definition": "Bad merged node for quarantine test",
                            },
                        ],
                        "episodic_events": [
                            {
                                "fact": "Wix Portfolio increased limit to 100 galleries.",
                                "speaker_or_actor": "Document",
                                "origin": "human_or_doc",
                                "state": "DECIDED",
                                "rationale": "capacity upgrade",
                                "raw_time_expr": "2025-02-10",
                                "iso_date": "2025-02-10",
                                "line_span": [2, 2],
                            }
                        ],
                        "procedural_rules": [
                            {
                                "title": "Portfolio Gallery Limit",
                                "trigger_condition": "Using Wix Portfolio galleries",
                                "action_steps": "Pro plan supports up to 100 galleries.",
                                "exceptions_or_guardrails": "Free tier capped at 10 galleries.",
                                "line_span": [2, 3],
                            }
                        ],
                        "semantic_attributes": [],
                        "unresolved_references": [],
                        "index_terms": ["portfolio", "100", "free tier", "exception"],
                    }
                )
            return _msg(
                {
                    "window_summary": "Wix CMS dynamic dataset bindings.",
                    "has_substantive_memory": True,
                    "entities": [
                        {
                            "canonical_name": "Wix CMS",
                            "surface_forms": ["CMS"],
                            "entity_type": "PRODUCT_OR_FEATURE",
                            "brief_definition": "Wix Content Management System",
                        }
                    ],
                        "episodic_events": [
                            {
                                "fact": "Wix CMS manages dataset collections.",
                                "speaker_or_actor": "Document",
                                "origin": "human_or_doc",
                                "state": "CONFIRMED_FACT",
                                "rationale": "",
                                "raw_time_expr": "",
                                "iso_date": "2024-06-01",
                                "line_span": [2, 2],
                            }
                        ],
                        "procedural_rules": [
                            {
                                "title": "CMS Dataset Binding",
                                "trigger_condition": "Dynamic CMS collection page",
                                "action_steps": "Bind elements via CMS dataset.",
                                "exceptions_or_guardrails": "Distinct from Portfolio galleries.",
                                "line_span": [3, 3],
                            }
                        ],
                    "semantic_attributes": [],
                    "unresolved_references": [],
                    "index_terms": ["wix cms", "dataset", "collections"],
                }
            )

        if "Local Hippocampal Knowledge Graph" in sys_p:
            if "kb_port_1" in usr_p:
                return _msg(
                    {
                        "resolved_links": [],
                        "wiki_nodes": [
                            {
                                "canonical_name": "Wix Portfolio",
                                "entity_type": "PRODUCT_OR_FEATURE",
                                "aliases": ["Portfolio", "Gallery"],
                                "identity_definition": "Wix Portfolio Showcase app",
                                "disambiguation_note": "",
                                "current_snapshot": [
                                    {
                                        "claim": "Up to 50 galleries initially.",
                                        "state": "CONFIRMED_FACT",
                                        "source_ref_ids": ["R2"],
                                    }
                                ],
                                "chronological_evolution": [],
                                "procedures_and_exceptions": [],
                                "open_items": [],
                            }
                        ],
                    }
                )
            if "kb_port_2" in usr_p:
                return _msg(
                    {
                        "resolved_links": [],
                        "wiki_nodes": [
                            {
                                "canonical_name": "Wix Portfolio Showcase",
                                "entity_type": "PRODUCT_OR_FEATURE",
                                "aliases": ["Portfolio", "Gallery"],
                                "identity_definition": "Wix Portfolio Showcase gallery limits",
                                "disambiguation_note": "",
                                "current_snapshot": [
                                    {
                                        "claim": "Up to 100 galleries on Pro plan.",
                                        "state": "DECIDED",
                                        "source_ref_ids": ["R2"],
                                    }
                                ],
                                "chronological_evolution": [
                                    {
                                        "iso_date": "2025-02-10",
                                        "display_time": "2025-02-10",
                                        "event_or_change": "Increased limit to 100 galleries.",
                                        "state": "DECIDED",
                                        "actor": "Document",
                                        "rationale": "capacity upgrade",
                                        "source_ref_ids": ["R2"],
                                    }
                                ],
                                "procedures_and_exceptions": [
                                    {
                                        "condition": "Gallery quota",
                                        "steps": "Pro plan supports 100.",
                                        "exceptions": "Free tier capped at 10 galleries.",
                                        "source_ref_ids": ["R3"],
                                    }
                                ],
                                "open_items": [],
                            },
                            {
                                "canonical_name": "Bad Unrelated Merge",
                                "entity_type": "CONCEPT",
                                "aliases": ["Bogus"],
                                "identity_definition": "Conflated concept",
                                "disambiguation_note": "",
                                "current_snapshot": [
                                    {
                                        "claim": "Hallucinated claim",
                                        "state": "CONFIRMED_FACT",
                                        "source_ref_ids": ["R2"],
                                    }
                                ],
                                "chronological_evolution": [],
                                "procedures_and_exceptions": [
                                    {
                                        "condition": "Any",
                                        "steps": "Bad merge",
                                        "exceptions": "",
                                        "source_ref_ids": ["R2"],
                                    }
                                ],
                                "open_items": [],
                            },
                        ],
                    }
                )
            return _msg(
                {
                    "resolved_links": [],
                    "wiki_nodes": [
                        {
                            "canonical_name": "Wix CMS",
                            "entity_type": "PRODUCT_OR_FEATURE",
                            "aliases": ["CMS", "Gallery"],
                            "identity_definition": "Wix Content Management System",
                            "disambiguation_note": "",
                            "current_snapshot": [
                                {
                                    "claim": "Uses dataset bindings.",
                                    "state": "CONFIRMED_FACT",
                                    "source_ref_ids": ["R2"],
                                }
                            ],
                            "chronological_evolution": [],
                            "procedures_and_exceptions": [
                                {
                                    "condition": "CMS page",
                                    "steps": "Use dataset binding.",
                                    "exceptions": "Distinct from Portfolio.",
                                    "source_ref_ids": ["R3"],
                                }
                            ],
                            "open_items": [],
                        }
                    ],
                }
            )

        if "Cross-Document Entity Resolution" in sys_p:
            # Find node_ids dynamically from prompt
            nids = [
                tok.split("node_id=", 1)[1].split(" ", 1)[0]
                for tok in usr_p.splitlines()
                if "node_id=" in tok
            ]
            res_out = []
            for nid in nids:
                if "portfolio" in nid.lower():
                    res_out.append(
                        {
                            "local_node_id": nid,
                            "verdict": "LINK",
                            "cluster_key": "C_PORT",
                            "canonical_name": "Wix Portfolio",
                            "argument_or_reason": "Both docs describe Wix Portfolio gallery caps.",
                        }
                    )
                elif "cms" in nid.lower():
                    res_out.append(
                        {
                            "local_node_id": nid,
                            "verdict": "ADD_DISTINCT",
                            "cluster_key": "C_CMS",
                            "canonical_name": "Wix CMS",
                            "argument_or_reason": "CMS collections are distinct from Portfolio.",
                        }
                    )
            return _msg({"resolutions": res_out})

        if "Adversarial Knowledge Verifier" in sys_p:
            audits = []
            for ln in usr_p.splitlines():
                if ln.startswith("=== CARD ") and "wiki_doc_id=" in ln:
                    wid = ln.split("wiki_doc_id=", 1)[1].rstrip(" =")
                    if "bad_unrelated_merge" in wid:
                        audits.append(
                            {
                                "wiki_doc_id": wid,
                                "verdict": "FAIL",
                                "false_entity_merges": ["Merges unrelated concepts"],
                                "unsupported_or_hallucinated_claims": [],
                                "epistemic_or_temporal_errors": [],
                                "omitted_critical_constraints": [],
                            }
                        )
                    elif "portfolio" in wid:
                        audits.append(
                            {
                                "wiki_doc_id": wid,
                                "verdict": "FAIL",
                                "false_entity_merges": [],
                                "unsupported_or_hallucinated_claims": [],
                                "epistemic_or_temporal_errors": ["Mark 50 limit superseded"],
                                "omitted_critical_constraints": [],
                            }
                        )
                    else:
                        audits.append(
                            {
                                "wiki_doc_id": wid,
                                "verdict": "PASS",
                                "false_entity_merges": [],
                                "unsupported_or_hallucinated_claims": [],
                                "epistemic_or_temporal_errors": [],
                                "omitted_critical_constraints": [],
                            }
                        )
            return _msg({"audits": audits})

        if "revising a single failed Entity Wiki card" in sys_p:
            wid = usr_p.splitlines()[0].split("wiki_doc_id:", 1)[1].strip()
            if "bad_unrelated_merge" in wid:
                return _msg({"wiki_doc_id": wid, "quarantine": True, "revised_markdown": ""})
            lidx2 = w14.compute_line_byte_index(d2_text)
            sb2, eb2 = lidx2.span_bytes(2, 2)
            rev_md = (
                "# Wix Portfolio\n\n"
                "## 2. Current Snapshot (Latest Valid State)\n"
                "- [DECIDED] Pro limit is 100 galleries "
                f"[[source: kb_port_2#L2-L2 (bytes {sb2}..{eb2})]]"
            )
            return _msg({"wiki_doc_id": wid, "quarantine": False, "revised_markdown": rev_md})

        raise AssertionError(f"Unexpected LLM call: model={body['model']} sys={sys_p[:80]}")

    report = w14.compile_m1_benchmark(
        benchmark="wixqa",
        var_dir=var_dir,
        transport=httpx2.MockTransport(_handler),
        api_key="unit-test-key",
    )

    assert report["episodic_section_cards"] == 0
    assert report["pass4_verifier"]["revised_kept"] == 1
    assert report["pass4_verifier"]["quarantined_dropped"] == 1
    assert report["pass4_verifier"]["llm_initial_pass"] >= 1
    assert report["disambig_cards"] >= 1

    out_corpus = var_dir / "normalized_benchmarks_w14m1" / "wixqa" / "corpus.normalized.jsonl"
    raw_lines = out_corpus.read_text(encoding="utf-8").splitlines()
    emitted = [json.loads(line) for line in raw_lines if line]
    wiki_docs = {
        d["doc_id"]: d
        for d in emitted
        if (d.get("native_metadata") or {}).get("doc_kind") == "wiki_card"
    }
    assert any("portfolio" in did for did in wiki_docs)
    assert any("wix_cms" in did for did in wiki_docs)
    assert any(did.startswith("wiki_disambig::") for did in wiki_docs)
    assert not any("bad_unrelated_merge" in did for did in wiki_docs)

    # Confirm primary doc kb_port_2 has non-empty Stage-1 spans & entity_wiki link
    kb_p2 = next(d for d in emitted if d["doc_id"] == "kb_port_2")
    p2_meta = kb_p2["native_metadata"]
    assert p2_meta.get("stage1_section_spans_json")
    assert p2_meta.get("stage1_related_docs_json")


def test_mab_factconsolidation_counterfactual_supersede(tmp_path: Path) -> None:
    var_dir = tmp_path / "var"
    in_dir = var_dir / "normalized_benchmarks" / "memoryagentbench"
    in_dir.mkdir(parents=True)

    docs = [
        {
            "doc_id": "mab_cr_r002__ep_0001",
            "title": "Run 002 Ep 1",
            "raw_utf8_text": (
                "0. AlphaCorp headquarters is in Seattle.\n"
                "1. BetaBot runs Python 3.12."
            ),
            "native_metadata": {"source": "factconsolidation_mh_64k", "episode_index": 1},
        },
        {
            "doc_id": "mab_cr_r002__ep_0009",
            "title": "Run 002 Ep 9",
            "raw_utf8_text": "0. AlphaCorp headquarters moved to Austin.\n",
            "native_metadata": {"source": "factconsolidation_mh_64k", "episode_index": 9},
        },
        {
            "doc_id": "mab_cr_r001__ep_0001",
            "title": "Other Run Ep 1",
            "raw_utf8_text": "0. AlphaCorp should never cross runs.\n",
            "native_metadata": {"source": "factconsolidation_mh_32k", "episode_index": 1},
        },
    ]
    with (in_dir / "corpus.normalized.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    seen_prompts: list[str] = []

    def _msg(obj: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(obj)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    def _handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = {str(m.get("role")): str(m.get("content") or "") for m in body["messages"]}
        sys_p = msgs.get("system", "")
        usr_p = msgs.get("user", "")
        assert "Hippocampal Memory Indexer" not in sys_p, "factconsolidation skips Pass 1 LLM!"
        assert body["model"] == w14.PASS234_MODEL
        assert body["reasoning_effort"] == w14.PASS234_EFFORT
        seen_prompts.append(usr_p)

        if "Local Hippocampal Knowledge Graph" in sys_p:
            assert "mab_cr_r001" not in usr_p
            assert usr_p.index("ep_index=0001") < usr_p.index("ep_index=0009")
            return _msg(
                {
                    "resolved_links": [],
                    "wiki_nodes": [
                        {
                            "canonical_name": "AlphaCorp",
                            "entity_type": "PLACE_OR_ORG",
                            "aliases": ["AlphaCorp headquarters"],
                            "identity_definition": "Company tracked across episodic updates.",
                            "disambiguation_note": "",
                            "current_snapshot": [
                                {
                                    "claim": "AlphaCorp headquarters moved to Austin.",
                                    "state": "CONFIRMED_FACT",
                                    "source_ref_ids": ["R2"],
                                }
                            ],
                            "chronological_evolution": [
                                {
                                    "iso_date": "ep-00001",
                                    "display_time": "ep_0001",
                                    "event_or_change": "Headquarters was in Seattle (old).",
                                    "state": "SUPERSEDED",
                                    "actor": "Document",
                                    "rationale": "Superseded in ep_0009",
                                    "source_ref_ids": ["R1"],
                                },
                                {
                                    "iso_date": "ep-00009",
                                    "display_time": "ep_0009",
                                    "event_or_change": "Headquarters moved to Austin.",
                                    "state": "CONFIRMED_FACT",
                                    "actor": "Document",
                                    "rationale": "Latest update",
                                    "source_ref_ids": ["R2"],
                                },
                            ],
                            "procedures_and_exceptions": [],
                            "open_items": [],
                        }
                    ],
                }
            )

        if "Adversarial Knowledge Verifier" in sys_p:
            audits = []
            for ln in usr_p.splitlines():
                if ln.startswith("=== CARD ") and "wiki_doc_id=" in ln:
                    wid = ln.split("wiki_doc_id=", 1)[1].rstrip(" =")
                    audits.append(
                        {
                            "wiki_doc_id": wid,
                            "verdict": "PASS",
                            "false_entity_merges": [],
                            "unsupported_or_hallucinated_claims": [],
                            "epistemic_or_temporal_errors": [],
                            "omitted_critical_constraints": [],
                        }
                    )
            return _msg({"audits": audits})

        raise AssertionError(f"Unexpected call: {sys_p[:60]}")

    report = w14.compile_m1_benchmark(
        benchmark="memoryagentbench",
        var_dir=var_dir,
        scope_runs={"mab_cr_r002"},
        transport=httpx2.MockTransport(_handler),
        api_key="unit-test-key",
    )

    assert report["partitions_compiled"] == 1
    assert report["verified_wiki_cards"] == 1
    out_corpus = (
        var_dir / "normalized_benchmarks_w14m1" / "memoryagentbench" / "corpus.normalized.jsonl"
    )
    cards = [
        json.loads(line)
        for line in out_corpus.read_text(encoding="utf-8").splitlines()
        if line and json.loads(line)["doc_id"].startswith("wiki_entity::")
    ]
    assert len(cards) == 1
    txt = cards[0]["raw_utf8_text"]
    assert "[CONFIRMED_FACT] AlphaCorp headquarters moved to Austin." in txt
    assert "[SUPERSEDED" in txt
    assert "mab_cr_r002__ep_0001#L1-L1" in txt
    assert "mab_cr_r002__ep_0009#L1-L1" in txt
    assert "mab_cr_r001" not in txt


def test_pass2_multi_group_consolidation_and_pass4_full_excerpts(tmp_path: Path) -> None:
    docs = [
        {
            "doc_id": f"conv-26__session_{i}",
            "title": f"Session {i}",
            "raw_utf8_text": f"Caroline update in session {i}.\nDetail line two for session {i}.\n",
            "native_metadata": {"sample_id": "conv-26", "session_num": i},
        }
        for i in range(1, 17)
    ]
    plan = w14.resolve_partition_plan(benchmark="locomo", docs=docs)
    docs_by_id = {d["doc_id"]: d for d in docs}
    lidx = {did: w14.compute_line_byte_index(d["raw_utf8_text"]) for did, d in docs_by_id.items()}

    def _mk_item(s_idx: int) -> tuple[str, w14.SourceCatalogItem]:
        did = f"conv-26__session_{s_idx}"
        sb, eb = lidx[did].span_bytes(1, 1)
        rid = f"R{s_idx}"
        return rid, w14.SourceCatalogItem(rid, did, 1, 1, sb, eb, f"session {s_idx}")

    cat1 = dict(_mk_item(i) for i in range(1, 13))
    cat2 = dict(_mk_item(i) for i in range(13, 17))
    nd_early = w14.LocalWikiNode(
        node_id="locomo::conv-26::early",
        partition_key="locomo::conv-26",
        scope_group="conv-26",
        canonical_name="Caroline",
        entity_type="PERSON",
        aliases=["Caroline"],
        identity_definition="Artist exploring adoption",
        disambiguation_note="",
        current_snapshot=[
            {"claim": "Earlier goal", "state": "OPEN_TODO", "source_ref_ids": ["R1"]}
        ],
        chronological_evolution=[
            {
                "iso_date": f"2023-01-{i:02d}",
                "display_time": f"s{i}",
                "event_or_change": f"Early note {i}",
                "state": "CONFIRMED_FACT",
                "actor": "Caroline",
                "rationale": "",
                "source_ref_ids": [f"R{i}"],
            }
            for i in range(1, 13)
        ],
        procedures_and_exceptions=[],
        open_items=[],
        linked_doc_ids=[f"conv-26__session_{i}" for i in range(1, 13)],
        source_map=cat1,
    )
    nd_late = w14.LocalWikiNode(
        node_id="locomo::conv-26::late",
        partition_key="locomo::conv-26",
        scope_group="conv-26",
        canonical_name="Caroline",
        entity_type="PERSON",
        aliases=["Caroline"],
        identity_definition="Artist pursuing adoption",
        disambiguation_note="",
        current_snapshot=[
            {
                "claim": "Newest adoption interview passed",
                "state": "COMPLETED_SUCCEEDED",
                "source_ref_ids": ["R16"],
            }
        ],
        chronological_evolution=[
            {
                "iso_date": f"2023-10-{i:02d}",
                "display_time": f"s{i}",
                "event_or_change": f"Late note {i}",
                "state": "CONFIRMED_FACT",
                "actor": "Caroline",
                "rationale": "",
                "source_ref_ids": [f"R{i}"],
            }
            for i in range(13, 17)
        ],
        procedures_and_exceptions=[],
        open_items=[],
        linked_doc_ids=[f"conv-26__session_{i}" for i in range(13, 17)],
        source_map=cat2,
    )

    consolidated = w14._consolidate_same_name_nodes(
        "locomo::conv-26", "conv-26", [nd_early, nd_late]
    )
    assert len(consolidated) == 1
    merged = consolidated[0]
    assert merged.current_snapshot[0]["claim"] == "Newest adoption interview passed"
    assert len(merged.linked_doc_ids) == 16

    card = w14.render_wiki_card_doc(merged)
    seen_verifier_prompts: list[str] = []

    def _handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = {str(m.get("role")): str(m.get("content") or "") for m in body["messages"]}
        usr_p = msgs.get("user", "")
        seen_verifier_prompts.append(usr_p)
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "audits": [
                                        {
                                            "wiki_doc_id": card["doc_id"],
                                            "verdict": "PASS",
                                            "false_entity_merges": [],
                                            "unsupported_or_hallucinated_claims": [],
                                            "epistemic_or_temporal_errors": [],
                                            "omitted_critical_constraints": [],
                                        }
                                    ]
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    cli = w14.W14CachedLlmClient(
        cache_dir=tmp_path / "c", api_key="k", transport=httpx2.MockTransport(_handler)
    )
    try:
        kept, stats = w14.run_pass4_deterministic_and_adversarial_verifier(
            cards=[card],
            plan=plan,
            line_indexes=lidx,
            docs_by_id=docs_by_id,
            client=cli,
            max_workers=2,
        )
    finally:
        cli.close()

    assert len(kept) == 1
    assert stats["llm_initial_pass"] == 1
    assert seen_verifier_prompts
    for i in range(1, 17):
        assert f"conv-26__session_{i}#" in seen_verifier_prompts[0]


def test_resolve_partition_plan_shared_kb_zero_oracle_bm25_and_out_links() -> None:
    """Scoped shared_kb uses only question BM25 + 1-hop out_links and never reads gold_evidence."""
    docs = [
        {
            "doc_id": "kb_seed_1",
            "title": "Billing Cycle",
            "raw_utf8_text": "Configure billing cycle invoices and automated payment retries.",
            "native_metadata": {
                "out_links_json": json.dumps([{"target_doc_id": "kb_linked_1"}]),
            },
        },
        {
            "doc_id": "kb_linked_1",
            "title": "Retry Schedule",
            "raw_utf8_text": "Payment retry attempts run over 14 days.",
            "native_metadata": {},
        },
        {
            "doc_id": "kb_oracle_only_decoy",
            "title": "Unrelated Gardening Guide",
            "raw_utf8_text": "Water tomatoes deeply twice weekly during summer months.",
            "native_metadata": {},
        },
    ]
    queries = [
        {
            "query_id": "q1",
            "question": "How do automated billing payment retries work?",
            "gold_evidence": [{"doc_id": "kb_oracle_only_decoy"}],
        }
    ]
    plan = w14.resolve_partition_plan(
        benchmark="wixqa",
        docs=docs,
        queries=queries,
        scope_query_ids={"q1"},
    )
    assert plan.isolation_mode == "shared_kb"
    assert "kb_seed_1" in plan.target_doc_ids
    assert "kb_linked_1" in plan.target_doc_ids
    assert "kb_oracle_only_decoy" not in plan.target_doc_ids


def test_w16_chronicle_origins_and_shared_media_index() -> None:
    """Deterministic SharedMedia capture, earliest causal origin retention, and card rendering."""
    raw_doc = (
        "### Date: 13 October, 2023\n"
        "[D17:1] [Caroline] Hey Mel! Check out this abstract sunrise painting! "
        "[Shared Image: a vibrant abstract painting of orange and blue swirling clouds]\n"
        "[D17:2] [Melanie] Love those sunset hues!"
    )
    docs = {
        "conv-26__session_17": {
            "doc_id": "conv-26__session_17",
            "title": "conv-26 | Session 17",
            "raw_utf8_text": raw_doc,
            "native_metadata": {"sample_id": "conv-26", "session_num": 17},
        }
    }
    plan = w14.resolve_partition_plan(benchmark="locomo", docs=list(docs.values()))
    lidx = {"conv-26__session_17": w14.compute_line_byte_index(raw_doc)}
    wins, _ = w14.build_sliding_windows(plan=plan, docs_by_id=docs, line_indexes=lidx)
    p1 = {
        wins[0].unit_id: w14.Pass1UnitResult(
            unit_id=wins[0].unit_id,
            window_summary="Casual hello.",
            has_substantive_memory=False,
            entities=[],
            episodic_events=[],
            procedural_rules=[],
            semantic_attributes=[],
            unresolved_references=[],
            index_terms=["painting"],
        )
    }
    digest, catalog = w14._build_partition_digest_and_catalog(
        pk="locomo::conv-26",
        part_windows=wins,
        pass1_results=p1,
        line_indexes=lidx,
        docs_by_id=docs,
    )
    assert "SharedMedia [R2]" in digest
    assert "vibrant abstract painting" in digest
    assert catalog["R2"].start_line == 2 and catalog["R2"].end_line == 2

    built = w14._materialize_local_node(
        pk="locomo::conv-26",
        scope_group="conv-26",
        nd={
            "canonical_name": "Caroline",
            "entity_type": "PERSON",
            "aliases": ["Caroline"],
            "identity_definition": "Caroline persona in conv-26",
            "current_snapshot": [],
            "chronological_evolution": [],
            "shared_media": [
                {
                    "display_time": "2023-10-13",
                    "actor": "Caroline",
                    "description": "Shared vibrant abstract painting of swirling clouds",
                    "source_ref_ids": ["R2"],
                }
            ],
        },
        catalog=catalog,
    )
    assert built is not None
    card = w14.render_wiki_card_doc(built)
    assert "## 4. Shared Media & Visual Artifacts Index" in card["raw_utf8_text"]
    assert "conv-26__session_17#L2-L2" in card["raw_utf8_text"]
    assert "vibrant" in card["native_metadata"]["stage1_index_terms"].lower()

    # Check merge preserves earliest causal origin when > 120 chronicle items exist
    evo_many = [
        {
            "iso_date": f"2023-01-{(i % 28) + 1:02d}",
            "display_time": f"Day {i}",
            "event_or_change": "Initial causal hobby trigger: dad gifted starter racket."
            if i == 0
            else f"Episode event {i}",
            "state": "CONFIRMED_FACT",
            "actor": "John",
            "rationale": "",
            "source_ref_ids": ["R2"],
        }
        for i in range(132)
    ]
    n_big = w14.LocalWikiNode(
        node_id="n_big",
        partition_key="locomo::conv-26",
        scope_group="conv-26",
        canonical_name="John",
        entity_type="PERSON",
        aliases=["John"],
        identity_definition="John",
        disambiguation_note="",
        current_snapshot=[],
        chronological_evolution=evo_many,
        procedures_and_exceptions=[],
        open_items=[],
        linked_doc_ids=["conv-26__session_17"],
        source_map={"R2": catalog["R2"]},
    )
    merged = w14._merge_node_cluster(
        partition_key="locomo::conv-26",
        scope_group="conv-26",
        cluster_nodes=[n_big],
        canonical_name="John",
        disambiguation_note="",
    )
    assert len(merged.chronological_evolution) == 120
    assert any(
        "Initial causal hobby trigger" in e["event_or_change"]
        for e in merged.chronological_evolution
    )


def test_w17_zero_loss_speaker_backfill_and_subentity_consolidation() -> None:
    """Test intra-partition plural merging, zero-loss speaker backfill, and pet alias index."""
    s2_txt = (
        "# conv-44 Session 2 of 28 | Date: 2 April, 2023 | Speakers: Andrew, Audrey\n\n"
        "[D2:1] [Audrey | 2:42 pm on 2 April, 2023] We adopted another puppy called Pixie!\n"
    )
    s11_txt = (
        "# conv-44 Session 11 of 28 | Date: 8 July, 2023 | Speakers: Andrew, Audrey\n\n"
        "[D11:4] [Audrey | 9:48 am on 8 July, 2023] I got lucky finding a breeder nearby "
        "that has the dogs I wanted.\n"
    )
    docs = {
        "conv-44__session_2": {
            "doc_id": "conv-44__session_2",
            "doc_type": "AI_CONVERSATION",
            "title": "conv-44 | Session 2",
            "raw_utf8_text": s2_txt,
            "native_metadata": {"sample_id": "conv-44", "session_num": 2},
        },
        "conv-44__session_11": {
            "doc_id": "conv-44__session_11",
            "doc_type": "AI_CONVERSATION",
            "title": "conv-44 | Session 11",
            "raw_utf8_text": s11_txt,
            "native_metadata": {"sample_id": "conv-44", "session_num": 11},
        },
    }
    plan = w14.resolve_partition_plan(benchmark="locomo", docs=list(docs.values()))
    lidx = {did: w14.compute_line_byte_index(d["raw_utf8_text"]) for did, d in docs.items()}
    wins, _ = w14.build_sliding_windows(plan=plan, docs_by_id=docs, line_indexes=lidx)
    sb2, eb2 = lidx["conv-44__session_2"].span_bytes(3, 3)
    sb11, eb11 = lidx["conv-44__session_11"].span_bytes(3, 3)
    p1 = {
        wins[0].unit_id: w14.Pass1UnitResult(
            unit_id=wins[0].unit_id,
            window_summary="Audrey adopted Pixie.",
            has_substantive_memory=True,
            entities=[
                {
                    "canonical_name": "Pixie",
                    "surface_forms": ["Pixie"],
                    "entity_type": "PRODUCT_OR_FEATURE",
                    "brief_definition": "Puppy adopted by Audrey.",
                }
            ],
            episodic_events=[
                {
                    "doc_id": "conv-44__session_2",
                    "start_line": 3,
                    "end_line": 3,
                    "start_byte": sb2,
                    "end_byte": eb2,
                    "speaker_or_actor": "Audrey",
                    "origin": "human_or_doc",
                    "state": "COMPLETED_SUCCEEDED",
                    "rationale": "",
                    "raw_time_expr": "2 April, 2023",
                    "iso_date": "2023-04-02",
                    "fact": "Audrey adopted another puppy named Pixie.",
                }
            ],
            procedural_rules=[],
            semantic_attributes=[],
            unresolved_references=[],
            index_terms=["Audrey", "Pixie", "puppy"],
        ),
        wins[1].unit_id: w14.Pass1UnitResult(
            unit_id=wins[1].unit_id,
            window_summary="Audrey mentioned a breeder.",
            has_substantive_memory=True,
            entities=[],
            episodic_events=[
                {
                    "doc_id": "conv-44__session_11",
                    "start_line": 3,
                    "end_line": 3,
                    "start_byte": sb11,
                    "end_byte": eb11,
                    "speaker_or_actor": "Audrey",
                    "origin": "human_or_doc",
                    "state": "COMPLETED_SUCCEEDED",
                    "rationale": "",
                    "raw_time_expr": "8 July, 2023",
                    "iso_date": "2023-07-08",
                    "fact": "Audrey found a nearby breeder with the dogs Audrey wanted.",
                }
            ],
            procedural_rules=[],
            semantic_attributes=[],
            unresolved_references=[],
            index_terms=["Audrey", "breeder", "dogs"],
        ),
    }

    r2_cat = w14.SourceCatalogItem("R1", "conv-44__session_2", 3, 3, sb2, eb2, "adopted Pixie")
    audrey_node = w14._materialize_local_node(
        pk="locomo::conv-44",
        scope_group="conv-44",
        nd={
            "canonical_name": "Audrey",
            "entity_type": "PERSON",
            "aliases": ["Audrey"],
            "identity_definition": "Dog owner in conv-44",
            "current_snapshot": [
                {
                    "claim": "Audrey adopted Pixie.",
                    "state": "COMPLETED_SUCCEEDED",
                    "source_ref_ids": ["R1"],
                }
            ],
            "chronological_evolution": [],
        },
        catalog={"R1": r2_cat},
    )
    dogs_a = w14._materialize_local_node(
        pk="locomo::conv-44",
        scope_group="conv-44",
        nd={
            "canonical_name": "Audrey's dogs",
            "entity_type": "CONCEPT",
            "aliases": ["Audrey's dogs"],
            "identity_definition": "Audrey's dog household",
            "current_snapshot": [
                {"claim": "Includes Pixie.", "state": "CONFIRMED_FACT", "source_ref_ids": ["R1"]}
            ],
            "chronological_evolution": [],
        },
        catalog={"R1": r2_cat},
    )
    dogs_b = w14._materialize_local_node(
        pk="locomo::conv-44",
        scope_group="conv-44",
        nd={
            "canonical_name": "Audrey's four dogs",
            "entity_type": "CONCEPT",
            "aliases": ["Audrey's four dogs"],
            "identity_definition": "Audrey's four mixed-breed dogs",
            "current_snapshot": [
                {"claim": "Four mixed breeds.", "state": "CONFIRMED_FACT", "source_ref_ids": ["R1"]}
            ],
            "chronological_evolution": [],
        },
        catalog={"R1": r2_cat},
    )
    assert audrey_node and dogs_a and dogs_b
    merged_list = w14._consolidate_same_name_nodes("locomo::conv-44", "conv-44", [dogs_a, dogs_b])
    assert len(merged_list) == 1, "Audrey's dogs & Audrey's four dogs must merge in-partition"

    audrey_card = w14.render_wiki_card_doc(audrey_node)
    stats = w14._backfill_uncovered_speaker_facts(
        verified_cards=[audrey_card],
        plan=plan,
        windows=wins,
        pass1_results=p1,
        line_indexes=lidx,
        docs_by_id=docs,
    )
    assert stats["facts_backfilled"] == 1
    assert "## 7. Supplemental Turn Fact Ledger" in audrey_card["raw_utf8_text"]
    assert len(audrey_card["raw_utf8_text"].encode("utf-8")) <= 31_200
    assert "nearby breeder" in audrey_card["raw_utf8_text"]
    assert f"conv-44__session_11#L3-L3 (bytes {sb11}..{eb11})" in audrey_card["raw_utf8_text"]
    assert "breeder" in audrey_card["native_metadata"]["stage1_index_terms"].lower()

    w14._attach_primary_doc_metadata(
        docs_by_id=docs,
        plan=plan,
        windows=wins,
        pass1_results=p1,
        resolved_links_by_pk={},
        final_cards=[audrey_card],
        line_indexes=lidx,
    )
    assert "Pixie" in docs["conv-44__session_11"]["native_metadata"]["stage1_index_terms"]


