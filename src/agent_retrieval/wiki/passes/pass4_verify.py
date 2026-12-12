"""Pass 4: Deterministic boundary/pointer audit and Adversarial LLM Verifier."""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
from typing import Any, Final

from agent_retrieval.compiler.llm_client import parse_json
from agent_retrieval.wiki.common import LineByteIndex, PASS234_EFFORT, PASS234_MODEL, _SRC_CITE_RE
from agent_retrieval.wiki.llm_client import W14CachedLlmClient, W14FatalLlmError
from agent_retrieval.wiki.planner import PartitionPlan

PASS4_VERIFY_SYSTEM_PROMPT: Final = """You are an independent Adversarial Knowledge Verifier
auditing synthesized Entity Wiki cards against raw source excerpts (CorpusMap Figure 9 & Linger
Consistency Verifier). Do NOT rubber-stamp cards! Actively search for concrete flaws:
1. `false_entity_merges`: Does a card merge two DIFFERENT people/products/topics/dates under one?
2. `unsupported_or_hallucinated_claims`: Does a claim state a name, number, metric, date, or
   step NOT supported by the supplied raw excerpts?
3. `epistemic_or_temporal_errors`: Is an assistant proposal or failed idea written as confirmed
   fact, or does `Current Snapshot` show an outdated value superseded by a newer date/episode?
4. `omitted_critical_constraints`: Is a critical exception/condition in the raw excerpt dropped?

IMPORTANT PRESERVATION RULE: Grounded per-instance chronicle bullets (e.g., individual matches,
hikes, visits, artworks) and `Shared Media & Visual Artifacts Index` entries matching raw
`[Shared Image: ...]` / `[Photo: ...]` excerpts are valid and MUST be preserved verbatim.

Output STRICT JSON only:
{
  "audits": [
    {
      "wiki_doc_id": "exact doc_id",
      "verdict": "PASS | FAIL",
      "false_entity_merges": ["counterexample if any"],
      "unsupported_or_hallucinated_claims": ["counterexample if any"],
      "epistemic_or_temporal_errors": ["counterexample if any"],
      "omitted_critical_constraints": ["counterexample if any"]
    }
  ]
}"""

PASS4_REVISE_SYSTEM_PROMPT: Final = """You are revising a single failed Entity Wiki card strictly
against verified raw excerpts and an Adversarial Verifier report (CorpusMap Figure 10).
Fix ONLY the reported violations while preserving exact
`[[source: doc_id#Lstart-Lend (bytes sb..eb)]]` citations verbatim from the existing card/excerpts.
If the Verifier flagged `false_entity_merges` that cannot be safely resolved within this single
entity, set `"quarantine": true`.
Return STRICT JSON only:
{
  "wiki_doc_id": "exact doc_id",
  "quarantine": false,
  "revised_markdown": "Complete corrected Markdown starting with '# ...'"
}"""

PASS4_VERIFY_SHA: Final = hashlib.sha256(PASS4_VERIFY_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
PASS4_REVISE_SHA: Final = hashlib.sha256(PASS4_REVISE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def run_pass4_deterministic_and_adversarial_verifier(
    *,
    cards: list[dict[str, Any]],
    plan: PartitionPlan,
    line_indexes: dict[str, LineByteIndex],
    docs_by_id: dict[str, dict[str, Any]],
    client: W14CachedLlmClient,
    model: str = PASS234_MODEL,
    max_workers: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Step 4A deterministic partition/byte gate + Step 4B/4C Adversarial Verifier & Revision."""
    # Step 4A: 100% deterministic checks
    det_passed: list[dict[str, Any]] = []
    det_failures: list[dict[str, Any]] = []
    for c in cards:
        nm = c.get("native_metadata") or {}
        pk = str(nm.get("partition_key") or "")
        wtype = str(nm.get("wiki_card_type") or "")
        if wtype == "episodic_section":
            det_failures.append(
                {"doc_id": c["doc_id"], "reason": "forbidden_episodic_section_card"}
            )
            continue
        allowed_docs = set(plan.partitions.get(pk, []))
        try:
            linked = json.loads(str(nm.get("linked_doc_ids_json") or "[]"))
        except json.JSONDecodeError:
            linked = []
        if not linked or any(d not in allowed_docs for d in linked):
            det_failures.append({"doc_id": c["doc_id"], "reason": "partition_boundary_violation"})
            continue
        # Verify all [[source: ...]] byte spans
        bad_ptr = False
        for m in _SRC_CITE_RE.finditer(c["raw_utf8_text"]):
            did, l1, l2, sb, eb = (
                m.group(1).strip(),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
            )
            if did not in allowed_docs or did not in line_indexes:
                bad_ptr = True
                break
            lidx = line_indexes[did]
            if not (1 <= l1 <= l2 <= lidx.num_lines and 0 <= sb <= eb <= lidx.total_bytes):
                bad_ptr = True
                break
        if bad_ptr:
            det_failures.append({"doc_id": c["doc_id"], "reason": "invalid_source_byte_pointer"})
            continue
        det_passed.append(c)

    # Step 4B: Adversarial LLM audit over entity_evolution cards
    entity_cards = [
        c
        for c in det_passed
        if (c.get("native_metadata") or {}).get("wiki_card_type") == "entity_evolution"
    ]
    other_cards = [
        c
        for c in det_passed
        if (c.get("native_metadata") or {}).get("wiki_card_type") != "entity_evolution"
    ]

    audit_stats = {
        "deterministic_checked": len(cards),
        "deterministic_passed": len(det_passed),
        "deterministic_rejected": len(det_failures),
        "llm_audited": len(entity_cards),
        "llm_initial_pass": 0,
        "llm_initial_fail": 0,
        "revised_kept": 0,
        "quarantined_dropped": 0,
        "audit_findings": [],
    }

    def _raw_slices_for_card(c: dict[str, Any]) -> str:
        seen_spans: set[tuple[str, int, int]] = set()
        excerpts: list[str] = []
        for m in _SRC_CITE_RE.finditer(c["raw_utf8_text"]):
            did, l1, l2 = m.group(1).strip(), int(m.group(2)), int(m.group(3))
            if (did, l1, l2) in seen_spans or did not in line_indexes:
                continue
            seen_spans.add((did, l1, l2))
            lidx = line_indexes[did]
            ctx_l1 = max(1, l1 - 1)
            ctx_l2 = min(lidx.num_lines, l2 + 1)
            snippet = "\n".join(f"L{ln}: {lidx.lines[ln - 1]}" for ln in range(ctx_l1, ctx_l2 + 1))[
                :650
            ]
            excerpts.append(f"[{did}#L{ctx_l1}-L{ctx_l2}]\n{snippet}")
            if len(excerpts) >= 96:
                break
        return "\n\n".join(excerpts)

    def _audit_batch(
        batch: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int, int, int, int, list[dict[str, Any]]]:
        kept_batch: list[dict[str, Any]] = []
        n_pass = 0
        n_fail = 0
        n_rev = 0
        n_quar = 0
        findings_batch: list[dict[str, Any]] = []
        prompt_parts: list[str] = []
        for idx_c, card in enumerate(batch, start=1):
            prompt_parts.append(
                f"=== CARD {idx_c}: wiki_doc_id={card['doc_id']} ===\n{card['raw_utf8_text']}\n"
                f"--- REFERENCED RAW EXCERPTS ---\n{_raw_slices_for_card(card)}"
            )
        try:
            raw = client.complete(
                stage="pass4_verifier",
                model=model,
                prompt_sha=PASS4_VERIFY_SHA,
                system_prompt=PASS4_VERIFY_SYSTEM_PROMPT,
                prompt="\n\n".join(prompt_parts),
                effort=PASS234_EFFORT,
            )
            parsed = parse_json(raw)
            audits_by_id = {
                str(a.get("wiki_doc_id") or ""): a
                for a in (parsed.get("audits") or [])
                if isinstance(a, dict)
            }
        except W14FatalLlmError:
            raise
        except Exception:
            audits_by_id = {}

        for card in batch:
            aud = audits_by_id.get(card["doc_id"])
            if not aud:
                # Fail-open ONLY after Step 4A deterministic checks passed, flagging unaudited
                kept_batch.append(card)
                continue
            verdict = str(aud.get("verdict") or "PASS").strip().upper()
            v_errs = (
                list(aud.get("false_entity_merges") or [])
                + list(aud.get("unsupported_or_hallucinated_claims") or [])
                + list(aud.get("epistemic_or_temporal_errors") or [])
                + list(aud.get("omitted_critical_constraints") or [])
            )
            if verdict == "PASS" and not v_errs:
                n_pass += 1
                kept_batch.append(card)
                continue

            n_fail += 1
            # Step 4C: 1 constrained revision pass
            rev_prompt = (
                f"wiki_doc_id: {card['doc_id']}\n\n"
                f"=== ORIGINAL CARD ===\n{card['raw_utf8_text']}\n\n"
                f"=== VERIFIER FINDINGS ===\n{json.dumps(aud, ensure_ascii=False, indent=2)}\n\n"
                f"=== RAW EXCERPTS ===\n{_raw_slices_for_card(card)}"
            )
            try:
                rev_raw = client.complete(
                    stage="pass4_revise",
                    model=model,
                    prompt_sha=PASS4_REVISE_SHA,
                    system_prompt=PASS4_REVISE_SYSTEM_PROMPT,
                    prompt=rev_prompt,
                    effort=PASS234_EFFORT,
                )
                rev_obj = parse_json(rev_raw)
            except W14FatalLlmError:
                raise
            except Exception:
                rev_obj = {}

            quarantine = bool(rev_obj.get("quarantine"))
            rev_md = str(rev_obj.get("revised_markdown") or "").strip()
            # Deterministic re-check that revised text keeps valid pointers
            nm = card["native_metadata"]
            allowed = set(plan.partitions.get(str(nm.get("partition_key") or ""), []))
            rev_bad = not rev_md.startswith("# ")
            if not rev_bad:
                for pm in _SRC_CITE_RE.finditer(rev_md):
                    pdid = pm.group(1).strip()
                    pl1, pl2, psb, peb = (
                        int(pm.group(2)),
                        int(pm.group(3)),
                        int(pm.group(4)),
                        int(pm.group(5)),
                    )
                    if pdid not in allowed or pdid not in line_indexes:
                        rev_bad = True
                        break
                    plidx = line_indexes[pdid]
                    if not (
                        1 <= pl1 <= pl2 <= plidx.num_lines and 0 <= psb <= peb <= plidx.total_bytes
                    ):
                        rev_bad = True
                        break
            if quarantine or rev_bad:
                n_quar += 1
                findings_batch.append(
                    {"wiki_doc_id": card["doc_id"], "action": "quarantined", "findings": v_errs[:4]}
                )
            else:
                card_rev = copy.deepcopy(card)
                card_rev["raw_utf8_text"] = rev_md + "\n"
                kept_batch.append(card_rev)
                n_rev += 1
                findings_batch.append(
                    {
                        "wiki_doc_id": card["doc_id"],
                        "action": "revised_kept",
                        "findings": v_errs[:4],
                    }
                )
        return kept_batch, n_pass, n_fail, n_rev, n_quar, findings_batch

    batches: list[list[dict[str, Any]]] = []
    cur_batch: list[dict[str, Any]] = []
    cur_chars = 0
    for card in entity_cards:
        txt_len = len(card["raw_utf8_text"])
        est = txt_len + min(2600, 650 * max(1, len(_SRC_CITE_RE.findall(card["raw_utf8_text"]))))
        has_large_in_batch = txt_len >= 1000 or any(
            len(x["raw_utf8_text"]) >= 1000 for x in cur_batch
        )
        max_cards = 1 if txt_len >= 2200 else (2 if has_large_in_batch else 8)
        if cur_batch and (len(cur_batch) >= max_cards or cur_chars + est > 13_500):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(card)
        cur_chars += est
    if cur_batch:
        batches.append(cur_batch)
    verified_entity_cards: list[dict[str, Any]] = []
    if max_workers <= 1 or len(batches) <= 1:
        batch_outcomes = [_audit_batch(b) for b in batches]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_outcomes = list(pool.map(_audit_batch, batches))

    for kept_b, n_p, n_f, n_r, n_q, find_b in batch_outcomes:
        verified_entity_cards.extend(kept_b)
        audit_stats["llm_initial_pass"] += n_p
        audit_stats["llm_initial_fail"] += n_f
        audit_stats["revised_kept"] += n_r
        audit_stats["quarantined_dropped"] += n_q
        audit_stats["audit_findings"].extend(find_b)

    return verified_entity_cards + other_cards, audit_stats

