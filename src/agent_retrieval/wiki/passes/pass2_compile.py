"""Pass 2: Intra-partition coreference clarification and local entity Wiki node compilation."""

from __future__ import annotations

import concurrent.futures
import hashlib
import re
from collections import defaultdict
from typing import Any, Final

from agent_retrieval.compiler.llm_client import parse_json
from agent_retrieval.wiki.common import LineByteIndex, PASS234_EFFORT, PASS234_MODEL, _GENERIC_RESOLUTION_STOPWORDS, _SHARED_MEDIA_LINE_RE, _norm_phrase, _parse_sortable_iso_date, _slugify
from agent_retrieval.wiki.llm_client import W14CachedLlmClient, W14FatalLlmError
from agent_retrieval.wiki.models import LocalWikiNode, Pass1UnitResult, SourceCatalogItem
from agent_retrieval.wiki.passes.pass3_resolve import _consolidate_same_name_nodes
from agent_retrieval.wiki.planner import PartitionPlan, SlidingWindowUnit

PASS2_SYSTEM_PROMPT: Final = """You are compiling a Local Hippocampal Knowledge Graph &
Entity Wiki for a SINGLE isolated partition (one multi-session conversation, one user history,
one document, or one workspace artifact group).

Input contains:
1. `<source_catalog>`: Numbered ground-truth source references `R1`, `R2`, ... mapping to exact
   raw `[doc_id#Lstart-Lend]` spans.
2. `<chronological_windows>`: Pass-1 extracted summaries, entities, episodic events, semantic
   attributes, procedures, and unresolved references across turns/sections.

Tasks:
1. **Intra-Partition Coreference & State Resolution**:
   - Unify all aliases, codenames, and unresolved references pointing to the SAME subject inside
     this partition (e.g., `"the diving spot"` in session_29 -> `"Phuket"` in session_27;
     `"the updated policy"` -> canonical feature name).
   - Resolve counterfactual or chronological overwrites: if a later event (`later iso_date` or
     higher `episode_index`) updates or contradicts an earlier state/value, mark the newer value
     as `Current Snapshot` and preserve the earlier value as `SUPERSEDED` (along with initial causal
     origin) in `chronological_evolution` with explicit rationale!
   - Track failure & retry loops explicitly using the 6-state lifecycle (`PROPOSED`, `IN_PROGRESS`,
     `ATTEMPT_FAILED`, `REPEATED_FAILURE`, `SUPERSEDED`, `COMPLETED_SUCCEEDED`), preserving failed
     attempts cleanly so dead ends are never mistaken for confirmed facts.
   - Preserve per-instance chronicle completeness: keep BOTH executive overview
     (`identity_definition`) AND a directory-style entry in `chronological_evolution` for EVERY
     distinct recurring instance (every individual game/match, hike, trip, artwork, book, release)
     with exact `source_ref_ids` — NEVER collapse instances into vague summaries.
   - Extract all `[SharedMedia ...]` / `[Shared Image: ...]` visual attachments into
     `shared_media` (who shared it, visual description, date/context, exact `source_ref_ids`).
   - Keep genuinely distinct homonyms separated (`disambiguation_note`).
2. **Resonance Selection**:
   - Compile a `wiki_node` ONLY for important entities/projects meeting ANY resonance criterion:
     (a) mentioned across >= 2 distinct sessions/windows/docs, OR
     (b) >= 3 substantive facts/events, OR
     (c) has any state change / `DECIDED` / `FAILED` / `SUPERSEDED` reversal, OR
     (d) has a multi-step procedure / exception rule, OR
     (e) shared visual media (`[SharedMedia ...]`).
3. **Strict Citation Grounding**:
   - EVERY claim in `current_snapshot`, `chronological_evolution`, `shared_media`,
     `procedures_and_exceptions`, and `open_items` MUST cite exact IDs from `<source_catalog>`
     (e.g., `["R3", "R7"]`). NEVER invent ref IDs or copy unsupplied facts.
   - NEVER promote an `assistant_proposal` (`PROPOSAL_ONLY`) or `FAILED` path to `CONFIRMED_FACT`!

Return STRICT JSON only:
{
  "resolved_links": [
    {"from_doc_id": "...", "to_doc_id": "...", "entity": "...", "note": "same entity reason"}
  ],
  "wiki_nodes": [
    {
      "canonical_name": "...",
      "entity_type": "PERSON|PROJECT_OR_WORKSTREAM|PRODUCT_OR_FEATURE|PLACE_OR_ORG|CONCEPT",
      "aliases": ["..."],
      "identity_definition": "1-2 sentences defining who/what this entity is inside this partition",
      "disambiguation_note": "Optional distinction from similar-named entities here, else ''",
      "current_snapshot": [
        {
          "claim": "...",
          "state": "CONFIRMED_FACT|DECIDED|COMPLETED_SUCCEEDED|PROPOSED|IN_PROGRESS|ATTEMPT_FAILED|REPEATED_FAILURE|SUPERSEDED",
          "source_ref_ids": ["R1"]
        }
      ],
      "chronological_evolution": [
        {
          "iso_date": "YYYY-MM-DD",
          "display_time": "...",
          "event_or_change": "...",
          "state": "...",
          "actor": "...",
          "rationale": "...",
          "source_ref_ids": ["R1"]
        }
      ],
      "shared_media": [
        {"display_time": "...", "actor": "...", "description": "...", "source_ref_ids": ["R5"]}
      ],
      "procedures_and_exceptions": [
        {"condition": "...", "steps": "...", "exceptions": "...", "source_ref_ids": ["R2"]}
      ],
      "open_items": [
        {"item": "...", "owner": "...", "deadline": "...", "source_ref_ids": ["R4"]}
      ]
    }
  ]
}"""

PASS2_PROMPT_SHA: Final = hashlib.sha256(PASS2_SYSTEM_PROMPT.encode("utf-8")).hexdigest()

def _build_partition_digest_and_catalog(
    *,
    pk: str,
    part_windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, SourceCatalogItem]]:
    """Render chronological digest + exact numbered SourceCatalog (`R1`, `R2`, ...) for Pass 2."""
    catalog: dict[str, SourceCatalogItem] = {}
    ref_by_key: dict[tuple[str, int, int], str] = {}

    def _register_ref(did: str, l1: int, l2: int, sb: int, eb: int) -> str:
        k = (did, l1, l2)
        if k in ref_by_key:
            return ref_by_key[k]
        rid = f"R{len(catalog) + 1}"
        lidx = line_indexes[did]
        excerpt = "\n".join(lidx.lines[max(0, l1 - 1) : min(lidx.num_lines, l2)])[:420]
        catalog[rid] = SourceCatalogItem(rid, did, l1, l2, sb, eb, excerpt)
        ref_by_key[k] = rid
        return rid

    ordered_ws = sorted(part_windows, key=lambda x: x.order_key)
    win_blocks: list[str] = []
    for w in ordered_ws:
        p1 = pass1_results.get(w.unit_id)
        if p1 is None:
            continue
        # Deterministically preserve inline media/photo/attachment lines regardless of trivia filter
        window_media: list[tuple[str, int, int, int, str]] = []
        for s in w.doc_slices:
            lidx_s = line_indexes[s.doc_id]
            for ln_no in range(s.start_line, min(s.end_line, lidx_s.num_lines) + 1):
                ln_txt = lidx_s.lines[ln_no - 1].strip()
                if _SHARED_MEDIA_LINE_RE.search(ln_txt):
                    sb_m, eb_m = lidx_s.span_bytes(ln_no, ln_no)
                    window_media.append((s.doc_id, ln_no, sb_m, eb_m, ln_txt[:340]))
        if (
            not p1.has_substantive_memory
            and not p1.episodic_events
            and not p1.procedural_rules
            and not window_media
        ):
            continue
        # Register window primary doc slice
        win_rid = _register_ref(
            w.default_line_doc_id,
            w.default_start_line,
            w.default_end_line,
            *line_indexes[w.default_line_doc_id].span_bytes(
                w.default_start_line, w.default_end_line
            ),
        )
        title_s = docs_by_id[w.primary_doc_id].get("title", "")
        lines = [
            f"### Window [{win_rid}] doc={w.primary_doc_id} | date={w.anchor_iso} | "
            f"title={title_s}",
            f"- Summary: {p1.window_summary}",
        ]
        if p1.entities:
            ent_desc = "; ".join(
                f"{e['canonical_name']} ({e['entity_type']}: {e.get('brief_definition', '')[:80]})"
                for e in p1.entities[:10]
            )
            lines.append(f"- Entities: {ent_desc}")
        for ev in p1.episodic_events:
            rid = _register_ref(
                ev["doc_id"], ev["start_line"], ev["end_line"], ev["start_byte"], ev["end_byte"]
            )
            rat = f" | rationale={ev['rationale']}" if ev["rationale"] else ""
            ev_dt = ev["iso_date"] or w.anchor_iso
            lines.append(
                f"- Event [{rid}] [{ev_dt} | {ev['state']} | {ev['origin']} | "
                f"by={ev['speaker_or_actor']}]: {ev['fact']}{rat}"
            )
        for sa in p1.semantic_attributes:
            rid = _register_ref(
                sa["doc_id"], sa["start_line"], sa["end_line"], sa["start_byte"], sa["end_byte"]
            )
            cond = f" (when {sa['scope_condition']})" if sa["scope_condition"] else ""
            lines.append(f"- Attr [{rid}] {sa['subject']}.{sa['attribute']} = {sa['value']}{cond}")
        for pr in p1.procedural_rules:
            rid = _register_ref(
                pr["doc_id"], pr["start_line"], pr["end_line"], pr["start_byte"], pr["end_byte"]
            )
            lines.append(
                f"- Procedure [{rid}] {pr['title']}: IF [{pr['trigger_condition']}] -> "
                f"DO [{pr['action_steps']}] | EXCEPTIONS [{pr['exceptions_or_guardrails']}]"
            )
        for did_m, ln_no_m, sb_m, eb_m, txt_m in window_media:
            rid_m = _register_ref(did_m, ln_no_m, ln_no_m, sb_m, eb_m)
            lines.append(f"- SharedMedia [{rid_m}] [{w.anchor_iso}]: {txt_m}")
        if p1.unresolved_references:
            lines.append(f"- UnresolvedRefs: {', '.join(p1.unresolved_references)}")
        win_blocks.append("\n".join(lines))

    cat_lines = [
        f"{rid}: {item.doc_id}#L{item.start_line}-L{item.end_line} "
        f"(bytes {item.start_byte}..{item.end_byte})"
        for rid, item in catalog.items()
    ]
    digest_str = (
        "<source_catalog>\n"
        + "\n".join(cat_lines)
        + "\n</source_catalog>\n\n<chronological_windows>\n"
        + "\n\n".join(win_blocks)
        + "\n</chronological_windows>"
    )
    return digest_str, catalog


def _compile_mab_factconsolidation_partition(
    *,
    pk: str,
    dids: list[str],
    docs_by_id: dict[str, dict[str, Any]],
    parsed_fact_cache: dict[str, dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
    client: W14CachedLlmClient,
    model: str = PASS234_MODEL,
    max_workers: int = 2,
) -> tuple[list[LocalWikiNode], list[dict[str, str]]]:
    """Build exact overwrite/multi-hop Entity Wiki nodes for MAB `factconsolidation` (`cr_*`)."""
    # Group numbered facts by exact subject/entity phrase overlap across >= 2 episodes
    # Each fact row: (ep_idx, did, ln_no, fact_text, entities_or_subj)
    all_facts: list[tuple[int, str, int, int, int, str]] = []
    subj_to_rows: dict[str, list[tuple[int, str, int, int, int, str]]] = defaultdict(list)

    for did in dids:
        info = parsed_fact_cache.get(did)
        if not info:
            continue
        ep_idx = int(info["episode_index"])
        lidx = line_indexes[did]
        for ln_no, _num, ftxt in info["facts"]:
            sb, eb = lidx.span_bytes(ln_no, ln_no)
            row = (ep_idx, did, ln_no, sb, eb, ftxt)
            all_facts.append(row)
            # Extract capitalized subject / quoted phrases deterministically for conflict blocking
            for m in re.finditer(
                r"\b(?:[A-Z][A-Za-z0-9'.-]+"
                r"(?:\s+(?:of|the|de|la|von|and)?\s*[A-Z0-9][A-Za-z0-9'.-]+){0,4})\b",
                ftxt,
            ):
                cand = _norm_phrase(m.group(0))
                if len(cand) >= 4 and cand not in _GENERIC_RESOLUTION_STOPWORDS:
                    subj_to_rows[cand].append(row)

    # Select subjects appearing in >= 2 distinct episodes (prime counterfactual targets)
    candidate_clusters: list[tuple[str, list[tuple[int, str, int, int, int, str]]]] = []
    seen_row_sets: set[frozenset[tuple[str, int]]] = set()
    for subj, rows in sorted(
        subj_to_rows.items(), key=lambda kv: (-len({r[1] for r in kv[1]}), kv[0])
    ):
        ep_docs = {r[1] for r in rows}
        if len(ep_docs) < 2 or len(rows) > 16:
            continue
        sig = frozenset((r[1], r[2]) for r in rows)
        if sig in seen_row_sets:
            continue
        seen_row_sets.add(sig)
        candidate_clusters.append((subj, sorted(rows, key=lambda r: (r[0], r[2]))))

    nodes: list[LocalWikiNode] = []
    if not candidate_clusters:
        return nodes, []

    def _compile_cluster_batch(c_start: int) -> list[LocalWikiNode]:
        batch = candidate_clusters[c_start : c_start + 15]
        catalog: dict[str, SourceCatalogItem] = {}
        blocks: list[str] = []
        for idx_c, (subj, rows) in enumerate(batch, start=1):
            b_lines = [f"Cluster {idx_c}: candidate_entity='{subj}'"]
            for ep_idx, did, ln_no, sb, eb, ftxt in rows:
                rid = f"R{len(catalog) + 1}"
                catalog[rid] = SourceCatalogItem(rid, did, ln_no, ln_no, sb, eb, ftxt)
                b_lines.append(f"  - [{rid}] ep_index={ep_idx:04d} ({did}#L{ln_no}): {ftxt}")
            blocks.append("\n".join(b_lines))

        cat_lines = [
            f"{rid}: {it.doc_id}#L{it.start_line}-L{it.end_line} "
            f"(bytes {it.start_byte}..{it.end_byte})"
            for rid, it in catalog.items()
        ]
        digest = (
            f"Partition: {pk} (Sequential episodic memory; HIGHER `ep_index` SUPERSEDES lower "
            "`ep_index` when an entity attribute changes.)\n"
            "<source_catalog>\n"
            + "\n".join(cat_lines)
            + "\n</source_catalog>\n\n<chronological_windows>\n"
            + "\n\n".join(blocks)
            + "\n</chronological_windows>"
        )
        try:
            raw = client.complete(
                stage="pass2_local_wiki",
                model=model,
                prompt_sha=PASS2_PROMPT_SHA,
                system_prompt=PASS2_SYSTEM_PROMPT,
                prompt=digest,
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
        except W14FatalLlmError:
            raise
        except Exception:
            return []
        batch_nodes: list[LocalWikiNode] = []
        raw_nodes = parsed.get("wiki_nodes") if isinstance(parsed, dict) else None
        for nd in raw_nodes if isinstance(raw_nodes, list) else []:
            built = _materialize_local_node(
                pk=pk, scope_group=pk.split("::", 1)[-1], nd=nd, catalog=catalog
            )
            if built is not None:
                batch_nodes.append(built)
        return batch_nodes

    # Batch multi-episode clusters (up to 15/call) into Pass-2 overwrite verification
    starts = list(range(0, len(candidate_clusters), 15))
    if max_workers <= 1 or len(starts) <= 1:
        batch_nodes_list = [_compile_cluster_batch(s) for s in starts]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_nodes_list = list(pool.map(_compile_cluster_batch, starts))
    for batch_nodes in batch_nodes_list:
        nodes.extend(batch_nodes)
    return _consolidate_same_name_nodes(pk, pk.split("::", 1)[-1], nodes), []


def _materialize_local_node(
    *, pk: str, scope_group: str, nd: dict[str, Any], catalog: dict[str, SourceCatalogItem]
) -> LocalWikiNode | None:
    if not isinstance(nd, dict):
        return None
    cname = str(nd.get("canonical_name") or "").strip()
    if not cname:
        return None
    valid_refs = set(catalog)
    linked_docs: list[str] = []

    def _keep_refs(raw_list: Any) -> list[str]:
        kept: list[str] = []
        for r in raw_list if isinstance(raw_list, list) else []:
            rs = str(r).strip()
            if rs in valid_refs and rs not in kept:
                kept.append(rs)
                did = catalog[rs].doc_id
                if did not in linked_docs:
                    linked_docs.append(did)
        return kept

    snap: list[dict[str, Any]] = []
    for item in nd.get("current_snapshot") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        claim = str(item.get("claim") or "").strip()
        if claim and refs:
            snap.append(
                {
                    "claim": claim,
                    "state": str(item.get("state") or "CONFIRMED_FACT"),
                    "source_ref_ids": refs,
                }
            )

    evo: list[dict[str, Any]] = []
    for item in nd.get("chronological_evolution") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        desc = str(item.get("event_or_change") or "").strip()
        if desc and refs:
            raw_dt = str(item.get("iso_date") or item.get("display_time") or "")
            anchor = catalog[refs[0]].doc_id
            evo.append(
                {
                    "iso_date": _parse_sortable_iso_date(raw_dt, _parse_sortable_iso_date(anchor)),
                    "display_time": str(item.get("display_time") or raw_dt).strip(),
                    "event_or_change": desc,
                    "state": str(item.get("state") or "CONFIRMED_FACT").strip(),
                    "actor": str(item.get("actor") or "").strip(),
                    "rationale": str(item.get("rationale") or "").strip(),
                    "source_ref_ids": refs,
                }
            )
    evo.sort(key=lambda e: (e["iso_date"], e["source_ref_ids"][0]))

    procs: list[dict[str, Any]] = []
    for item in nd.get("procedures_and_exceptions") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        steps = str(item.get("steps") or "").strip()
        if steps and refs:
            procs.append(
                {
                    "condition": str(item.get("condition") or "").strip(),
                    "steps": steps,
                    "exceptions": str(item.get("exceptions") or "").strip(),
                    "source_ref_ids": refs,
                }
            )

    opens: list[dict[str, Any]] = []
    for item in nd.get("open_items") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        txt = str(item.get("item") or "").strip()
        if txt and refs:
            opens.append(
                {
                    "item": txt,
                    "owner": str(item.get("owner") or "").strip(),
                    "deadline": str(item.get("deadline") or "").strip(),
                    "source_ref_ids": refs,
                }
            )

    media: list[dict[str, Any]] = []
    for item in nd.get("shared_media") or []:
        if not isinstance(item, dict):
            continue
        refs = _keep_refs(item.get("source_ref_ids"))
        desc = str(item.get("description") or item.get("caption") or "").strip()
        if desc and refs:
            media.append(
                {
                    "display_time": str(item.get("display_time") or "").strip(),
                    "actor": str(item.get("actor") or "").strip(),
                    "description": desc,
                    "source_ref_ids": refs,
                }
            )

    if not linked_docs or (not snap and not evo and not procs and not opens and not media):
        return None
    aliases = [str(a).strip() for a in (nd.get("aliases") or []) if str(a).strip()]
    node_id = f"{pk}::{_slugify(cname)}_{hashlib.sha1(cname.encode('utf-8')).hexdigest()[:6]}"
    return LocalWikiNode(
        node_id=node_id,
        partition_key=pk,
        scope_group=scope_group,
        canonical_name=cname,
        entity_type=str(nd.get("entity_type") or "CONCEPT_OR_EVENT").strip(),
        aliases=list(dict.fromkeys([cname, *aliases])),
        identity_definition=str(nd.get("identity_definition") or "").strip(),
        disambiguation_note=str(nd.get("disambiguation_note") or "").strip(),
        current_snapshot=snap,
        chronological_evolution=evo,
        procedures_and_exceptions=procs,
        open_items=opens,
        linked_doc_ids=linked_docs,
        source_map={
            r: catalog[r]
            for s in (snap, evo, procs, opens, media)
            for it in s
            for r in it["source_ref_ids"]
        },
        shared_media=media,
    )


def run_pass2_partition_compilation(
    *,
    plan: PartitionPlan,
    windows: list[SlidingWindowUnit],
    pass1_results: dict[str, Pass1UnitResult],
    parsed_fact_cache: dict[str, dict[str, Any]],
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
    client: W14CachedLlmClient,
    max_workers: int = 2,
    model: str = PASS234_MODEL,
) -> tuple[dict[str, list[LocalWikiNode]], dict[str, list[dict[str, str]]]]:
    """Run Pass 2 intra-partition clarification & local entity Wiki synthesis (`glm-5.3`)."""
    win_by_pk: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
    for w in windows:
        win_by_pk[w.partition_key].append(w)

    nodes_by_pk: dict[str, list[LocalWikiNode]] = {}
    links_by_pk: dict[str, list[dict[str, str]]] = {}

    pks = sorted(plan.partitions)
    mab_pks: list[str] = []
    other_pks: list[str] = []
    for pk in pks:
        dids = plan.partitions[pk]
        if plan.benchmark == "memoryagentbench" and dids and dids[0] in parsed_fact_cache:
            mab_pks.append(pk)
        else:
            other_pks.append(pk)

    for pk in mab_pks:
        dids = plan.partitions[pk]
        ns, lks = _compile_mab_factconsolidation_partition(
            pk=pk,
            dids=dids,
            docs_by_id=docs_by_id,
            parsed_fact_cache=parsed_fact_cache,
            line_indexes=line_indexes,
            client=client,
            model=model,
            max_workers=max_workers,
        )
        nodes_by_pk[pk] = ns
        links_by_pk[pk] = lks

    group_items: list[tuple[str, str, set[str], list[SlidingWindowUnit]]] = []
    for pk in other_pks:
        dids = plan.partitions[pk]
        sg = str(plan.partition_meta[pk]["scope_group"])
        nodes_by_pk[pk] = []
        links_by_pk[pk] = []
        p_wins = sorted(win_by_pk.get(pk, []), key=lambda x: x.order_key)
        if not p_wins:
            continue

        # Chunk chronologically at <= 22,000 chars if a partition has massive transcripts/haystacks
        if plan.isolation_mode in ("shared_enterprise", "shared_kb"):
            # Compile per primary doc/thread group first (CorpusMap Stage 2!),
            # leaving cross-doc merging strictly to Pass 3 semantic adjudication!
            by_doc: dict[str, list[SlidingWindowUnit]] = defaultdict(list)
            for w in p_wins:
                by_doc[w.primary_doc_id].append(w)
            groups = list(by_doc.values())
        else:
            # Split long partition chronologically with 1-window overlap
            groups = []
            cur_g: list[SlidingWindowUnit] = []
            cur_chars = 0
            for w in p_wins:
                w_len = len(pass1_results[w.unit_id].window_summary) + 120 * max(
                    1, len(pass1_results[w.unit_id].episodic_events)
                )
                if cur_g and (cur_chars + w_len > 20_000 or len(cur_g) >= 24):
                    groups.append(cur_g)
                    cur_g = [cur_g[-1], w]  # 1-window overlap for chronological continuity
                    cur_chars = w_len
                else:
                    cur_g.append(w)
                    cur_chars += w_len
            if cur_g:
                groups.append(cur_g)

        allowed_doc_set = set(dids)
        for g in groups:
            group_items.append((pk, sg, allowed_doc_set, g))

    def _compile_group_item(
        item: tuple[str, str, set[str], list[SlidingWindowUnit]],
    ) -> tuple[str, list[LocalWikiNode], list[dict[str, str]]]:
        pk, sg, allowed_doc_set, g = item
        digest, catalog = _build_partition_digest_and_catalog(
            pk=pk,
            part_windows=g,
            pass1_results=pass1_results,
            line_indexes=line_indexes,
            docs_by_id=docs_by_id,
        )
        if not catalog:
            return pk, [], []
        try:
            raw = client.complete(
                stage="pass2_local_wiki",
                model=model,
                prompt_sha=PASS2_PROMPT_SHA,
                system_prompt=PASS2_SYSTEM_PROMPT,
                prompt=f"Partition={pk}\n\n{digest}",
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
            if not isinstance(parsed, dict):
                return pk, [], []
        except W14FatalLlmError:
            raise
        except Exception:
            return pk, [], []

        group_links: list[dict[str, str]] = []
        for rl in parsed.get("resolved_links") or []:
            if not isinstance(rl, dict):
                continue
            fd = str(rl.get("from_doc_id") or "").strip()
            td = str(rl.get("to_doc_id") or "").strip()
            if fd in allowed_doc_set and td in allowed_doc_set and fd != td:
                group_links.append(
                    {
                        "from_doc_id": fd,
                        "to_doc_id": td,
                        "entity": str(rl.get("entity") or "").strip(),
                        "note": str(rl.get("note") or "").strip(),
                    }
                )
        group_nodes: list[LocalWikiNode] = []
        for nd in parsed.get("wiki_nodes") or []:
            built = _materialize_local_node(pk=pk, scope_group=sg, nd=nd, catalog=catalog)
            if built is not None:
                # Keep ONLY intra-partition doc IDs
                built.linked_doc_ids = [d for d in built.linked_doc_ids if d in allowed_doc_set]
                if built.linked_doc_ids:
                    group_nodes.append(built)
        return pk, group_nodes, group_links

    if max_workers <= 1 or len(group_items) <= 1:
        compiled_groups = [_compile_group_item(it) for it in group_items]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            compiled_groups = list(pool.map(_compile_group_item, group_items))

    for pk, g_nodes, g_links in compiled_groups:
        nodes_by_pk[pk].extend(g_nodes)
        links_by_pk[pk].extend(g_links)

    if plan.isolation_mode not in ("shared_enterprise", "shared_kb"):
        for pk in other_pks:
            sg = str(plan.partition_meta[pk]["scope_group"])
            if nodes_by_pk[pk]:
                nodes_by_pk[pk] = _consolidate_same_name_nodes(pk, sg, nodes_by_pk[pk])

    return nodes_by_pk, links_by_pk

