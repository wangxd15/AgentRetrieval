"""End-to-end 4-pass Hippocampal Entity-Wiki compiler orchestrator (`WikiCompiler`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import httpx2

from agent_retrieval.compiler.resolve import atomic_write
from agent_retrieval.wiki.common import DEFAULT_VAR_DIR, _dump_jsonl_line, compute_line_byte_index
from agent_retrieval.wiki.llm_client import W14CachedLlmClient
from agent_retrieval.wiki.passes.backfill import _backfill_uncovered_speaker_facts
from agent_retrieval.wiki.passes.pass1_extract import run_pass1_extraction
from agent_retrieval.wiki.passes.pass2_compile import run_pass2_partition_compilation
from agent_retrieval.wiki.passes.pass3_resolve import run_pass3_cross_doc_resolution
from agent_retrieval.wiki.passes.pass4_verify import run_pass4_deterministic_and_adversarial_verifier
from agent_retrieval.wiki.planner import build_sliding_windows, resolve_partition_plan
from agent_retrieval.wiki.render import _attach_primary_doc_metadata, render_disambig_card_doc, render_wiki_card_doc

def compile_m1_benchmark(
    *,
    benchmark: str,
    var_dir: Path = DEFAULT_VAR_DIR,
    input_dir: Path | None = None,
    source_jsonl: Path | None = None,
    output_dir: Path | None = None,
    scope_query_ids: set[str] | None = None,
    scope_products: set[str] | None = None,
    scope_runs: set[str] | None = None,
    pass1_workers: int = 4,
    pass234_workers: int = 2,
    transport: httpx2.BaseTransport | None = None,
    api_key: str | None = None,
    llm_client: W14CachedLlmClient | None = None,
) -> dict[str, Any]:
    """Run full W14 Module M1 4-pass compilation for a benchmark and emit normalized corpus."""
    t0 = time.monotonic()
    in_dir = input_dir or (source_jsonl.parent if source_jsonl else var_dir / "normalized_benchmarks" / benchmark)
    out_dir = output_dir or (var_dir / "normalized_benchmarks_w14m1" / benchmark)
    corpus_in = source_jsonl or (in_dir / "corpus.normalized.jsonl")
    if not corpus_in.is_file():
        raise FileNotFoundError(f"Missing corpus JSONL: {corpus_in}")

    docs: list[dict[str, Any]] = []
    with corpus_in.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    docs_by_id = {str(d["doc_id"]): d for d in docs}

    queries: list[dict[str, Any]] = []
    q_path = in_dir / "queries.dev.normalized.jsonl"
    if q_path.is_file():
        with q_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    queries.append(json.loads(line))

    plan = resolve_partition_plan(
        benchmark=benchmark,
        docs=docs,
        queries=queries,
        scope_query_ids=scope_query_ids,
        scope_products=scope_products,
        scope_runs=scope_runs,
    )
    line_indexes = {
        did: compute_line_byte_index(str(docs_by_id[did].get("raw_utf8_text") or ""))
        for did in plan.target_doc_ids
    }
    windows, parsed_fact_cache = build_sliding_windows(
        plan=plan,
        docs_by_id=docs_by_id,
        line_indexes=line_indexes,
    )

    owns_client = llm_client is None
    client = llm_client or W14CachedLlmClient(
        cache_dir=var_dir / "cache" / "w14_m1_llm",
        api_key=api_key,
        transport=transport,
    )
    try:
        pass1_results = run_pass1_extraction(
            windows=windows,
            client=client,
            line_indexes=line_indexes,
            max_workers=pass1_workers,
        )
        nodes_by_pk, resolved_links_by_pk = run_pass2_partition_compilation(
            plan=plan,
            windows=windows,
            pass1_results=pass1_results,
            parsed_fact_cache=parsed_fact_cache,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
            client=client,
            max_workers=pass234_workers,
        )
        final_nodes_by_pk, disambig_by_pk, res_log = run_pass3_cross_doc_resolution(
            plan=plan,
            nodes_by_pk=nodes_by_pk,
            client=client,
            max_workers=pass234_workers,
        )

        candidate_cards: list[dict[str, Any]] = []
        seen_card_ids: set[str] = set(docs_by_id)
        for pk in sorted(final_nodes_by_pk):
            for idx_n, nd in enumerate(final_nodes_by_pk[pk]):
                card_doc = render_wiki_card_doc(nd, card_seq=idx_n)
                base_id = str(card_doc["doc_id"])
                uid = base_id
                suf = 2
                while uid in seen_card_ids:
                    uid = f"{base_id}_{suf}"
                    suf += 1
                card_doc["doc_id"] = uid
                seen_card_ids.add(uid)
                candidate_cards.append(card_doc)
            sg = str(plan.partition_meta[pk]["scope_group"])
            for grp in disambig_by_pk.get(pk, []):
                card_doc = render_disambig_card_doc(pk, sg, grp)
                base_id = str(card_doc["doc_id"])
                uid = base_id
                suf = 2
                while uid in seen_card_ids:
                    uid = f"{base_id}_{suf}"
                    suf += 1
                card_doc["doc_id"] = uid
                seen_card_ids.add(uid)
                candidate_cards.append(card_doc)

        verified_cards, verifier_stats = run_pass4_deterministic_and_adversarial_verifier(
            cards=candidate_cards,
            plan=plan,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
            client=client,
            max_workers=pass234_workers,
        )
        backfill_stats = _backfill_uncovered_speaker_facts(
            verified_cards=verified_cards,
            plan=plan,
            windows=windows,
            pass1_results=pass1_results,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
        )
    finally:
        if owns_client:
            client.close()

    _attach_primary_doc_metadata(
        docs_by_id=docs_by_id,
        plan=plan,
        windows=windows,
        pass1_results=pass1_results,
        resolved_links_by_pk=resolved_links_by_pk,
        final_cards=verified_cards,
        line_indexes=line_indexes,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_corpus = out_dir / f"corpus.normalized.jsonl.tmp.{os.getpid()}"
    with tmp_corpus.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(_dump_jsonl_line(d))
        for c in verified_cards:
            f.write(_dump_jsonl_line(c))
    os.replace(tmp_corpus, out_dir / "corpus.normalized.jsonl")

    copied_side_files: list[str] = []
    for fname in (
        "queries.dev.normalized.jsonl",
        "queries.wixqa_79.normalized.jsonl",
        "manifest.json",
        "haystack_doc_ids.json",
        "sag2_corpus_doc_ids.json",
    ):
        src = in_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
            copied_side_files.append(fname)

    report = {
        "schema_version": "w14.m1.v1",
        "benchmark": benchmark,
        "isolation_mode": plan.isolation_mode,
        "partitions_compiled": len(plan.partitions),
        "target_docs_compiled": len(plan.target_doc_ids),
        "total_input_docs": len(docs),
        "sliding_windows": len(windows),
        "local_nodes_total": sum(len(v) for v in nodes_by_pk.values()),
        "verified_wiki_cards": len(verified_cards),
        "entity_cards": sum(
            1
            for c in verified_cards
            if c["native_metadata"]["wiki_card_type"] == "entity_evolution"
        ),
        "disambig_cards": sum(
            1
            for c in verified_cards
            if c["native_metadata"]["wiki_card_type"] == "homonym_disambiguation"
        ),
        "episodic_section_cards": 0,
        "pass3_resolutions_logged": len(res_log),
        "pass4_verifier": verifier_stats,
        "w17_backfill_stats": backfill_stats,
        "llm_usage_by_stage": client.summary_dict(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "copied_side_files": copied_side_files,
        "output_dir": str(out_dir),
    }
    atomic_write(
        out_dir / "w14_m1_build_report.json", json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


class WikiCompiler:
    """Standalone domain-neutral 4-pass Hippocampal Entity-Wiki compiler facade."""

    def __init__(
        self,
        *,
        var_dir: Path = DEFAULT_VAR_DIR,
        llm_client: W14CachedLlmClient | None = None,
    ) -> None:
        self.var_dir = var_dir
        self.llm_client = llm_client

    def compile(
        self,
        *,
        collection_name: str,
        input_dir: Path | None = None,
        source_jsonl: Path | None = None,
        output_dir: Path | None = None,
        scope_query_ids: set[str] | None = None,
        scope_products: set[str] | None = None,
        scope_runs: set[str] | None = None,
        pass1_workers: int = 4,
        pass234_workers: int = 2,
        transport: httpx2.BaseTransport | None = None,
        api_key: str | None = None,
        llm_client: W14CachedLlmClient | None = None,
    ) -> dict[str, Any]:
        return compile_m1_benchmark(
            benchmark=collection_name,
            var_dir=self.var_dir,
            input_dir=input_dir,
            source_jsonl=source_jsonl,
            output_dir=output_dir,
            scope_query_ids=scope_query_ids,
            scope_products=scope_products,
            scope_runs=scope_runs,
            pass1_workers=pass1_workers,
            pass234_workers=pass234_workers,
            transport=transport,
            api_key=api_key,
            llm_client=llm_client or self.llm_client,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="4-Pass Lossless Hippocampal Entity-Wiki Compiler"
    )
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--var-dir", default=os.environ.get("AR_VAR_DIR", str(DEFAULT_VAR_DIR)))
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--scope-query-ids", default=None, help="Comma-separated query_ids")
    parser.add_argument("--scope-products", default=None, help="Comma-separated HERB product names")
    parser.add_argument("--scope-runs", default=None, help="Comma-separated MAB run prefixes")
    parser.add_argument("--pass1-workers", type=int, default=4)
    parser.add_argument("--pass234-workers", type=int, default=2)
    args = parser.parse_args(argv)

    rep = compile_m1_benchmark(
        benchmark=args.benchmark,
        var_dir=Path(args.var_dir),
        input_dir=Path(args.input_dir) if args.input_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        scope_query_ids={x.strip() for x in args.scope_query_ids.split(",") if x.strip()}
        if args.scope_query_ids
        else None,
        scope_products={x.strip() for x in args.scope_products.split(",") if x.strip()}
        if args.scope_products
        else None,
        scope_runs={x.strip() for x in args.scope_runs.split(",") if x.strip()}
        if args.scope_runs
        else None,
        pass1_workers=args.pass1_workers,
        pass234_workers=args.pass234_workers,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
    return 0

