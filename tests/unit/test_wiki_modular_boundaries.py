"""Unit and architectural boundary checks for the standalone `agent_retrieval.wiki` package."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from agent_retrieval.compiler import hippocampal_compiler as legacy_hc
from agent_retrieval.wiki import (
    W14CachedLlmClient,
    WikiCompiler,
    build_sliding_windows,
    compute_line_byte_index,
    render_wiki_card_doc,
    resolve_partition_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WIKI_ROOT = REPO_ROOT / "src" / "agent_retrieval" / "wiki"
LEGACY_FACADE = REPO_ROOT / "src" / "agent_retrieval" / "compiler" / "hippocampal_compiler.py"


def _module_name_for(path: Path) -> str:
    rel = path.relative_to(WIKI_ROOT)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return "agent_retrieval.wiki" + ("." + ".".join(parts) if parts else "")


def test_wiki_facade_preserves_symbol_identity_and_line_budget() -> None:
    facade_lines = LEGACY_FACADE.read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) < 120, f"hippocampal_compiler.py facade must stay < 120 lines (got {len(facade_lines)})"

    assert WikiCompiler is legacy_hc.WikiCompiler
    assert W14CachedLlmClient is legacy_hc.W14CachedLlmClient
    assert resolve_partition_plan is legacy_hc.resolve_partition_plan
    assert build_sliding_windows is legacy_hc.build_sliding_windows
    assert render_wiki_card_doc is legacy_hc.render_wiki_card_doc
    assert compute_line_byte_index is legacy_hc.compute_line_byte_index


def test_wiki_package_module_graph_is_acyclic_and_decoupled() -> None:
    py_files = sorted(WIKI_ROOT.rglob("*.py"))
    assert len(py_files) >= 10, f"expected >= 10 .py modules in wiki package, got {len(py_files)}"

    name_by_file = {p: _module_name_for(p) for p in py_files}
    valid_modules = set(name_by_file.values())
    adj: dict[str, list[str]] = {m: [] for m in valid_modules}

    for path, mod_name in name_by_file.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "hippocampal_compiler" not in node.module, (
                    f"{mod_name} must not import legacy facade ({node.module})"
                )
                assert not node.module.startswith("agent_retrieval.daemon"), (
                    f"{mod_name} must not depend on daemon ({node.module})"
                )
                if node.module in valid_modules and node.module != mod_name:
                    adj[mod_name].append(node.module)
                elif node.module.startswith("agent_retrieval.wiki") and node.module not in valid_modules:
                    for alias in node.names:
                        candidate = f"{node.module}.{alias.name}"
                        if candidate in valid_modules and candidate != mod_name:
                            adj[mod_name].append(candidate)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "hippocampal_compiler" not in alias.name, (
                        f"{mod_name} must not import legacy facade ({alias.name})"
                    )
                    assert not alias.name.startswith("agent_retrieval.daemon"), (
                        f"{mod_name} must not depend on daemon ({alias.name})"
                    )
                    if alias.name in valid_modules and alias.name != mod_name:
                        adj[mod_name].append(alias.name)

    state: dict[str, str] = {}
    stack: list[str] = []
    cycles: list[str] = []

    def dfs(node: str) -> None:
        state[node] = "visiting"
        stack.append(node)
        for nxt in adj.get(node, []):
            st = state.get(nxt)
            if st == "visiting":
                idx = stack.index(nxt)
                cycles.append(" -> ".join([*stack[idx:], nxt]))
            elif st is None:
                dfs(nxt)
        stack.pop()
        state[node] = "done"

    for mod in sorted(valid_modules):
        if mod not in state:
            dfs(mod)

    assert cycles == [], f"intra-wiki circular imports detected: {cycles}"


class _StubWikiLlmClient:
    """In-process stub implementing `complete` and `summary_dict` for unit tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(
        self,
        *,
        stage: str,
        model: str,
        prompt_sha: str,
        prompt: str,
        system_prompt: str | None = None,
        effort: str = "low",
        max_tokens: int | None = None,
    ) -> str:
        del model, system_prompt, prompt_sha, effort, max_tokens
        self.calls.append(stage)
        if stage == "pass1_extract":
            return json.dumps(
                {
                    "window_summary": "Failover cluster promotes standby-b in 14 seconds.",
                    "has_substantive_memory": True,
                    "entities": [
                        {
                            "canonical_name": "standby-b",
                            "surface_forms": ["standby-b", "eu-central standby"],
                            "entity_type": "PRODUCT_OR_FEATURE",
                            "brief_definition": "eu-central failover cluster standby node",
                        }
                    ],
                    "episodic_events": [
                        {
                            "fact": "standby-b promoted in 14 seconds with token_bucket_limit=2400",
                            "speaker_or_actor": "infra-bot",
                            "origin": "human_or_doc",
                            "state": "COMPLETED_SUCCEEDED",
                            "rationale": "",
                            "raw_time_expr": "2026-03-01",
                            "iso_date": "2026-03-01",
                            "line_span": [1, 2],
                        }
                    ],
                    "procedural_rules": [
                        {
                            "title": "Primary drain pre-check",
                            "trigger_condition": "Before draining primary-a",
                            "action_steps": "Confirm token_bucket_limit=2400",
                            "exceptions_or_guardrails": "",
                            "line_span": [1, 2],
                        }
                    ],
                    "semantic_attributes": [],
                    "unresolved_references": [],
                    "index_terms": ["standby-b", "token_bucket_limit", "eu-central"],
                }
            )
        if stage.startswith("pass2"):
            catalog_refs = re.findall(r"^(R\d+):", prompt, re.MULTILINE) or ["R1"]
            cname = "standby-b primary" if "runbook_1" in prompt else "standby-b secondary"
            return json.dumps(
                {
                    "resolved_links": [],
                    "wiki_nodes": [
                        {
                            "canonical_name": cname,
                            "entity_type": "PRODUCT_OR_FEATURE",
                            "aliases": ["eu-central standby"],
                            "identity_definition": "eu-central failover cluster target",
                            "disambiguation_note": "",
                            "current_snapshot": [
                                {
                                    "claim": "Promotes in 14 seconds with token_bucket_limit=2400.",
                                    "state": "COMPLETED_SUCCEEDED",
                                    "source_ref_ids": catalog_refs,
                                }
                            ],
                            "chronological_evolution": [
                                {
                                    "iso_date": "2026-03-01",
                                    "display_time": "2026-03-01",
                                    "event_or_change": "standby-b failover validated",
                                    "state": "COMPLETED_SUCCEEDED",
                                    "actor": "infra-bot",
                                    "source_ref_ids": catalog_refs[:1],
                                }
                            ],
                            "procedures_and_exceptions": [],
                            "open_items": [],
                        }
                    ],
                }
            )
        if stage == "pass3_entity_resolution":
            nids = [
                tok.split("node_id=", 1)[1].split(" ", 1)[0]
                for tok in prompt.splitlines()
                if "node_id=" in tok
            ]
            return json.dumps(
                {
                    "resolutions": [
                        {
                            "local_node_id": nid,
                            "verdict": "LINK",
                            "cluster_key": "C_STANDBY_B",
                            "canonical_name": "standby-b",
                            "argument_or_reason": "Both docs describe standby-b failover behavior.",
                        }
                        for nid in nids
                    ]
                }
            )
        if stage.startswith("pass4"):
            audits = []
            for ln in prompt.splitlines():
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
            return json.dumps({"audits": audits})
        raise AssertionError(f"Unexpected stage in stub client: {stage}")

    def summary_dict(self) -> dict[str, Any]:
        return {"stub": True, "calls": len(self.calls)}


def test_wiki_compiler_compiles_synthetic_collection_end_to_end(tmp_path: Path) -> None:
    src_jsonl = tmp_path / "corpus.normalized.jsonl"
    out_dir = tmp_path / "wiki_out"
    docs = [
        {
            "benchmark_id": "custom_docs",
            "doc_id": "runbook_1",
            "source_uri": "runbooks/failover.md",
            "doc_type": "MARKDOWN",
            "title": "Gateway Failover Runbook",
            "raw_utf8_text": "Failover cluster promotes standby-b in 14 seconds.\nConfirm token_bucket_limit=2400 before draining primary-a.\n",
            "native_metadata": {"partition_key": "custom::infra", "scope_group": "infra"},
        },
        {
            "benchmark_id": "custom_docs",
            "doc_id": "runbook_2",
            "source_uri": "runbooks/dr.md",
            "doc_type": "MARKDOWN",
            "title": "DR Checklist",
            "raw_utf8_text": "standby-b remains active during primary-a maintenance.\nCheck eu-central health probe.\n",
            "native_metadata": {"partition_key": "custom::infra", "scope_group": "infra"},
        },
    ]
    src_jsonl.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    stub = _StubWikiLlmClient()
    compiler = WikiCompiler(var_dir=tmp_path / "var", llm_client=stub)  # type: ignore[arg-type]
    report = compiler.compile(
        collection_name="custom_docs",
        source_jsonl=src_jsonl,
        output_dir=out_dir,
        pass1_workers=1,
        pass234_workers=1,
    )

    assert report["verified_wiki_cards"] >= 1, f"report={report}, calls={stub.calls}"
    assert report["entity_cards"] >= 1
    assert "pass1_extract" in stub.calls

    emitted_docs = [
        json.loads(line)
        for line in (out_dir / "corpus.normalized.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    wiki_cards = [
        d for d in emitted_docs if (d.get("native_metadata") or {}).get("doc_kind") == "wiki_card"
    ]
    assert len(wiki_cards) >= 1
    kg_events = json.loads(wiki_cards[0]["native_metadata"]["kg_events_json"])
    assert len(kg_events) >= 1
    assert kg_events[0]["entity_name"] == "standby-b"
