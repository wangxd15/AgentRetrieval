"""Pass 3: Shared-domain cross-document semantic Entity Resolution and disambiguation clustering."""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import re
from collections import defaultdict
from typing import Any, Final

from agent_retrieval.compiler.llm_client import parse_json
from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.wiki.common import PASS234_EFFORT, PASS234_MODEL, _GENERIC_RESOLUTION_STOPWORDS, _norm_phrase, _slugify
from agent_retrieval.wiki.llm_client import W14CachedLlmClient, W14FatalLlmError
from agent_retrieval.wiki.models import LocalWikiNode, SourceCatalogItem
from agent_retrieval.wiki.planner import PartitionPlan

PASS3_RESOLVE_SYSTEM_PROMPT: Final = """You are performing Cross-Document Entity Resolution
(CorpusMap Stage 3 & Linger Wiki Routing). A naive system merges entities just because their
names look similar. YOU MUST NOT DO THAT.

For each Candidate Group sharing surface words across documents within the same workspace/KB,
examine each local node's `identity_definition`, `entity_type`, `aliases`, and `sample_claims`,
and decide one of THREE verdicts:
1. `"LINK"`: Assign nodes proving the EXACT SAME real-world entity / feature / project / person
   to the same `cluster_key`, and write a concrete `argument` explaining the shared identity!
2. `"ADD_DISTINCT"`: Keep a node in its OWN distinct `cluster_key` when names overlap
   superficially but definitions/scopes refer to DIFFERENT entities (e.g., `Wix Portfolio` vs
   `Wix CMS`; `Model X v1` vs `Project Y`). Provide a `disambiguation_note` contrasting them.
3. `"UNRESOLVED"`: If evidence is insufficient to prove whether two nodes are the same or
   distinct, assign `"verdict": "UNRESOLVED"` so they are NEVER falsely merged.

Return STRICT JSON only:
{
  "resolutions": [
    {
      "local_node_id": "exact local node_id from input",
      "verdict": "LINK | ADD_DISTINCT | UNRESOLVED",
      "cluster_key": "shared cluster id like 'C1' for LINKed entities, or unique id",
      "canonical_name": "best canonical name from observed aliases",
      "argument_or_reason": "Concrete evidence proving sameness, distinction, or ambiguity"
    }
  ]
}"""

PASS3_RESOLVE_SHA: Final = hashlib.sha256(PASS3_RESOLVE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _node_tokens(n: LocalWikiNode, ignore_words: set[str]) -> set[str]:
    txt = " ".join([n.canonical_name, *n.aliases[:5]])
    return {
        t
        for t in sag2_v1.tokens(txt)
        if len(t) >= 3 and t not in _GENERIC_RESOLUTION_STOPWORDS and t not in ignore_words
    }


def _merge_node_cluster(
    *,
    partition_key: str,
    scope_group: str,
    cluster_nodes: list[LocalWikiNode],
    canonical_name: str,
    disambiguation_note: str,
) -> LocalWikiNode:
    """Deterministically combine LINKed LocalWikiNodes without losing any source_ref or citation."""
    merged_refs: dict[str, SourceCatalogItem] = {}
    ref_remap: dict[tuple[str, str], str] = {}

    def _remap(node: LocalWikiNode, refs: list[str]) -> list[str]:
        out: list[str] = []
        for r in refs:
            key = (node.node_id, r)
            if key not in ref_remap:
                it = node.source_map[r]
                new_id = f"R{len(merged_refs) + 1}"
                merged_refs[new_id] = SourceCatalogItem(
                    new_id,
                    it.doc_id,
                    it.start_line,
                    it.end_line,
                    it.start_byte,
                    it.end_byte,
                    it.raw_excerpt,
                )
                ref_remap[key] = new_id
            nr = ref_remap[key]
            if nr not in out:
                out.append(nr)
        return out

    aliases: list[str] = [canonical_name]
    defs: list[str] = []
    notes: list[str] = [disambiguation_note] if disambiguation_note else []
    snap: list[dict[str, Any]] = []
    evo: list[dict[str, Any]] = []
    media: list[dict[str, Any]] = []
    procs: list[dict[str, Any]] = []
    opens: list[dict[str, Any]] = []
    linked_docs: list[str] = []

    seen_snap_claims: set[str] = set()
    for nd in reversed(cluster_nodes):
        for item in nd.current_snapshot:
            ckey = _norm_phrase(item["claim"])
            if ckey and ckey in seen_snap_claims:
                continue
            seen_snap_claims.add(ckey)
            refs = _remap(nd, item["source_ref_ids"])
            snap.append({**item, "source_ref_ids": refs})

    seen_evo_keys: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    seen_media_keys: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    for nd in cluster_nodes:
        for a in nd.aliases:
            if a not in aliases:
                aliases.append(a)
        if nd.identity_definition and nd.identity_definition not in defs:
            defs.append(nd.identity_definition)
        if nd.disambiguation_note and nd.disambiguation_note not in notes:
            notes.append(nd.disambiguation_note)
        for did in nd.linked_doc_ids:
            if did not in linked_docs:
                linked_docs.append(did)
        for item in nd.chronological_evolution:
            refs = _remap(nd, item["source_ref_ids"])
            span_sig = tuple((merged_refs[r].doc_id, merged_refs[r].start_line) for r in refs)
            ekey = (_norm_phrase(item["event_or_change"]), span_sig)
            if ekey not in seen_evo_keys:
                seen_evo_keys.add(ekey)
                evo.append({**item, "source_ref_ids": refs})
        for item in nd.shared_media:
            refs = _remap(nd, item["source_ref_ids"])
            span_sig = tuple((merged_refs[r].doc_id, merged_refs[r].start_line) for r in refs)
            mkey = (_norm_phrase(item["description"]), span_sig)
            if mkey not in seen_media_keys:
                seen_media_keys.add(mkey)
                media.append({**item, "source_ref_ids": refs})
        for item in nd.procedures_and_exceptions:
            refs = _remap(nd, item["source_ref_ids"])
            procs.append({**item, "source_ref_ids": refs})
        for item in nd.open_items:
            refs = _remap(nd, item["source_ref_ids"])
            opens.append({**item, "source_ref_ids": refs})

    evo.sort(key=lambda e: (e["iso_date"], e["source_ref_ids"][0]))
    kept_evo = evo if len(evo) <= 120 else (evo[:24] + evo[-96:])
    h_name = hashlib.sha1(canonical_name.encode("utf-8")).hexdigest()[:6]
    cid = f"{partition_key}::merged::{_slugify(canonical_name)}_{h_name}"
    return LocalWikiNode(
        node_id=cid,
        partition_key=partition_key,
        scope_group=scope_group,
        canonical_name=canonical_name,
        entity_type=cluster_nodes[0].entity_type,
        aliases=aliases[:16],
        identity_definition=" | ".join(defs[:2]),
        disambiguation_note=" | ".join(notes[:2]),
        current_snapshot=snap[:28],
        chronological_evolution=kept_evo,
        procedures_and_exceptions=procs[:12],
        open_items=opens[:10],
        linked_doc_ids=linked_docs,
        source_map=merged_refs,
        shared_media=media[:48],
    )


def _canonical_intra_partition_merge_key(partition_key: str, nd: LocalWikiNode) -> str:
    """Normalize intra-partition aliases (incl. conversational sub-entity plural/count drift)."""
    base = _norm_phrase(nd.canonical_name) or nd.canonical_name.lower()
    if not partition_key.startswith("locomo::") or nd.entity_type == "PERSON":
        return base
    raw = nd.canonical_name.lower().replace("\u2019", "'")
    raw = re.sub(r"'s\b", "", raw)
    norm = _norm_phrase(raw)
    drop_toks = {"s", "two", "three", "four", "five", "project", "projects"}
    cleaned: list[str] = []
    for tok in norm.split():
        if tok in drop_toks:
            continue
        if len(tok) >= 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
        cleaned.append(tok)
    return " ".join(cleaned) or base


def _consolidate_same_name_nodes(
    partition_key: str,
    scope_group: str,
    nodes: list[LocalWikiNode],
) -> list[LocalWikiNode]:
    """Merge LocalWikiNodes inside the same partition that share normalized canonical_name."""
    by_name: dict[str, list[LocalWikiNode]] = defaultdict(list)
    order: list[str] = []
    for nd in nodes:
        nkey = _canonical_intra_partition_merge_key(partition_key, nd)
        if nkey not in by_name:
            order.append(nkey)
        by_name[nkey].append(nd)
    consolidated: list[LocalWikiNode] = []
    for nkey in order:
        grp = by_name[nkey]
        if len(grp) == 1:
            consolidated.append(grp[0])
        else:
            consolidated.append(
                _merge_node_cluster(
                    partition_key=partition_key,
                    scope_group=scope_group,
                    cluster_nodes=grp,
                    canonical_name=grp[-1].canonical_name,
                    disambiguation_note="",
                )
            )
    return consolidated


def run_pass3_cross_doc_resolution(
    *,
    plan: PartitionPlan,
    nodes_by_pk: dict[str, list[LocalWikiNode]],
    client: W14CachedLlmClient,
    model: str = PASS234_MODEL,
    max_workers: int = 2,
) -> tuple[dict[str, list[LocalWikiNode]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Perform semantic Entity Resolution ONLY in shared domains (`herb`, `wixqa`)."""
    final_nodes: dict[str, list[LocalWikiNode]] = {}
    disambig_groups_by_pk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    resolution_audit_log: list[dict[str, Any]] = []

    batch_tasks: list[
        tuple[
            str,
            str,
            list[list[int]],
            list[LocalWikiNode],
            str,
            dict[str, LocalWikiNode],
            dict[str, int],
        ]
    ] = []

    for pk, nodes in sorted(nodes_by_pk.items()):
        sg = str(plan.partition_meta[pk]["scope_group"])
        if plan.isolation_mode not in ("shared_enterprise", "shared_kb"):
            # Isolated partitions: NO cross-partition resolution; keep local nodes as-is!
            final_nodes[pk] = nodes
            continue

        ignore_words = {t for t in sag2_v1.tokens(sg)}
        # Build token -> nodes connected components within this shared partition
        tok_to_idx: dict[str, list[int]] = defaultdict(list)
        node_toks = [_node_tokens(n, ignore_words) for n in nodes]
        for idx, toks in enumerate(node_toks):
            for t in toks:
                tok_to_idx[t].append(idx)

        visited = [False] * len(nodes)
        ambiguous_components: list[list[int]] = []
        solo_indices: list[int] = []
        for i in range(len(nodes)):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for t in node_toks[cur]:
                    if len(tok_to_idx[t]) > 18:
                        continue
                    for nxt in tok_to_idx[t]:
                        if not visited[nxt]:
                            visited[nxt] = True
                            stack.append(nxt)
            distinct_docs = {d for idx in comp for d in nodes[idx].linked_doc_ids}
            if len(comp) >= 2 and len(distinct_docs) >= 2:
                ambiguous_components.append(comp)
            else:
                solo_indices.extend(comp)

        final_nodes[pk] = [
            nodes[i]
            for i in solo_indices
            if len(nodes[i].linked_doc_ids) >= 2 or nodes[i].procedures_and_exceptions
        ]

        # Batch ambiguous components (6/call) for semantic LINK / ADD_DISTINCT / UNRESOLVED
        for c_start in range(0, len(ambiguous_components), 6):
            comp_batch = ambiguous_components[c_start : c_start + 6]
            prompt_blocks: list[str] = []
            local_lookup: dict[str, LocalWikiNode] = {}
            node_to_group: dict[str, int] = {}
            for g_i, comp in enumerate(comp_batch, start=1):
                prompt_blocks.append(f"## Candidate Group G{g_i} (Partition={pk})")
                for idx in comp[:10]:
                    nd = nodes[idx]
                    local_lookup[nd.node_id] = nd
                    node_to_group[nd.node_id] = g_i
                    sample_claims = "; ".join(
                        c["claim"][:110] for c in nd.current_snapshot[:2]
                    ) or "; ".join(
                        e["event_or_change"][:110] for e in nd.chronological_evolution[:2]
                    )
                    prompt_blocks.append(
                        f"- node_id={nd.node_id} | docs={nd.linked_doc_ids[:4]} | "
                        f"type={nd.entity_type} | name='{nd.canonical_name}' | "
                        f"aliases={nd.aliases[:5]}\n"
                        f"  definition: {nd.identity_definition[:180]}\n"
                        f"  sample_evidence: {sample_claims}"
                    )
            batch_tasks.append(
                (
                    pk,
                    sg,
                    comp_batch,
                    nodes,
                    "\n".join(prompt_blocks),
                    local_lookup,
                    node_to_group,
                )
            )

    def _run_resolution_batch(
        task: tuple[
            str,
            str,
            list[list[int]],
            list[LocalWikiNode],
            str,
            dict[str, LocalWikiNode],
            dict[str, int],
        ],
    ) -> tuple[
        str,
        str,
        list[list[int]],
        dict[str, LocalWikiNode],
        dict[str, int],
        list[Any],
    ]:
        pk, sg, comp_batch, _nodes, prompt_text, local_lookup, node_to_group = task
        try:
            raw = client.complete(
                stage="pass3_entity_resolution",
                model=model,
                prompt_sha=PASS3_RESOLVE_SHA,
                system_prompt=PASS3_RESOLVE_SYSTEM_PROMPT,
                prompt=prompt_text,
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
            res_list = parsed.get("resolutions") if isinstance(parsed, dict) else []
        except W14FatalLlmError:
            raise
        except Exception:
            res_list = []
        return (
            pk,
            sg,
            comp_batch,
            local_lookup,
            node_to_group,
            res_list if isinstance(res_list, list) else [],
        )

    if max_workers <= 1 or len(batch_tasks) <= 1:
        batch_outcomes = [_run_resolution_batch(t) for t in batch_tasks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_outcomes = list(pool.map(_run_resolution_batch, batch_tasks))

    for pk, sg, comp_batch, local_lookup, node_to_group, res_list in batch_outcomes:
        kept_nodes = final_nodes[pk]
        clusters_by_group: dict[int, dict[str, list[tuple[LocalWikiNode, str, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        distinct_by_group: dict[int, list[tuple[LocalWikiNode, str]]] = defaultdict(list)
        resolved_ids: set[str] = set()
        for r in res_list:
            if not isinstance(r, dict):
                continue
            nid = str(r.get("local_node_id") or "").strip()
            nd = local_lookup.get(nid)
            if nd is None or nid in resolved_ids:
                continue
            g_i = node_to_group[nid]
            resolved_ids.add(nid)
            verdict = str(r.get("verdict") or "UNRESOLVED").strip().upper()
            ckey = str(r.get("cluster_key") or nid).strip()
            cname = str(r.get("canonical_name") or nd.canonical_name).strip()
            arg = str(r.get("argument_or_reason") or "").strip()
            resolution_audit_log.append(
                {
                    "partition_key": pk,
                    "local_node_id": nid,
                    "verdict": verdict,
                    "cluster_key": ckey,
                    "argument": arg,
                }
            )
            if verdict == "LINK":
                clusters_by_group[g_i][ckey].append((nd, cname, arg))
            elif verdict == "ADD_DISTINCT":
                distinct_by_group[g_i].append((nd, arg))
                if len(nd.linked_doc_ids) >= 2 or nd.procedures_and_exceptions:
                    kept_nd = copy.deepcopy(nd)
                    if arg:
                        kept_nd.disambiguation_note = arg
                    kept_nodes.append(kept_nd)
            else:
                # UNRESOLVED: never merge across documents; preserve only if locally resonant
                if len(nd.linked_doc_ids) >= 2 or nd.procedures_and_exceptions:
                    kept_nodes.append(nd)

        for g_i in range(1, len(comp_batch) + 1):
            g_clusters = clusters_by_group.get(g_i, {})
            g_distinct = distinct_by_group.get(g_i, [])
            for members in g_clusters.values():
                doc_union = {d for nd, _, _ in members for d in nd.linked_doc_ids}
                if len(doc_union) >= 2:
                    merged = _merge_node_cluster(
                        partition_key=pk,
                        scope_group=sg,
                        cluster_nodes=[m[0] for m in members],
                        canonical_name=members[0][1],
                        disambiguation_note=members[0][2],
                    )
                    kept_nodes.append(merged)

            if len(g_distinct) + (1 if len(g_clusters) >= 1 else 0) >= 2:
                entries_d = []
                for nd, note in g_distinct:
                    entries_d.append(
                        {
                            "name": nd.canonical_name,
                            "type": nd.entity_type,
                            "note": note,
                            "docs": nd.linked_doc_ids[:4],
                        }
                    )
                for members in g_clusters.values():
                    all_d = list(
                        dict.fromkeys(d for nd, _, _ in members for d in nd.linked_doc_ids)
                    )[:4]
                    entries_d.append(
                        {
                            "name": members[0][1],
                            "type": members[0][0].entity_type,
                            "note": members[0][2],
                            "docs": all_d,
                        }
                    )
                all_disambig_docs = list(
                    dict.fromkeys(d for ed in entries_d for d in ed["docs"])
                )
                if len(all_disambig_docs) >= 2:
                    disambig_groups_by_pk[pk].append(
                        {
                            "head": entries_d[0]["name"],
                            "entries": entries_d,
                            "linked_doc_ids": all_disambig_docs,
                        }
                    )

    return final_nodes, dict(disambig_groups_by_pk), resolution_audit_log

