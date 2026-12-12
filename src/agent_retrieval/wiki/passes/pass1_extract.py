"""Pass 1: CoALA 3-mode contextual sliding-window extraction."""

from __future__ import annotations

import concurrent.futures
import hashlib
from typing import Any, Final

from agent_retrieval.compiler.llm_client import parse_json
from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.wiki.common import LineByteIndex, PASS1_MODEL, _VALID_STATES, _parse_sortable_iso_date
from agent_retrieval.wiki.llm_client import W14CachedLlmClient, W14FatalLlmError
from agent_retrieval.wiki.models import Pass1UnitResult
from agent_retrieval.wiki.planner import SlidingWindowUnit

PASS1_SYSTEM_PROMPT: Final = """You are a precision Hippocampal Memory Indexer building
evidence-grounded structured memories. Read ONLY `[TARGET_WINDOW]` to extract records (use
`[PRE_CONTEXT]` and `[LOOKAHEAD_ANCHOR]` ONLY as read-only context to resolve pronouns,
implicit references, and whether a proposal was confirmed or rejected).

Return STRICT JSON only (no prose, no markdown fence) matching:
{
  "window_summary": "1-2 concise factual sentences describing only the target window",
  "has_substantive_memory": true,
  "entities": [
    {
      "canonical_name": "Explicit unambiguous entity/project/person/feature name",
      "surface_forms": ["exact form in text", "alias"],
      "entity_type": "PERSON | PROJECT_OR_WORKSTREAM | PRODUCT_OR_FEATURE | PLACE_OR_ORG | CONCEPT",
      "brief_definition": "1-sentence context-grounded definition (never invent facts)"
    }
  ],
  "episodic_events": [
    {
      "fact": "Self-contained 3rd-person statement (ZERO pronouns; replace with explicit names!)",
      "speaker_or_actor": "Who stated/acted, or 'Document'",
      "origin": "human_or_doc | assistant_proposal",
      "state": "CONFIRMED_FACT|DECIDED|COMPLETED_SUCCEEDED|PROPOSED|IN_PROGRESS|ATTEMPT_FAILED|REPEATED_FAILURE|SUPERSEDED",
      "rationale": "Stated reason/trade-off/cause if mentioned, else ''",
      "raw_time_expr": "Exact time expression or ''",
      "iso_date": "YYYY-MM-DD (or YYYY-MM-01) resolved from the window timestamp, else ''",
      "doc_id": "Doc ID if multi-doc Slack thread, else omit",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "procedural_rules": [
    {
      "title": "Short rule/workflow name",
      "trigger_condition": "When/scope where this applies",
      "action_steps": "Exact verified steps/behavior",
      "exceptions_or_guardrails": "Exceptions, unsupported cases, or limits explicitly stated",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "semantic_attributes": [
    {
      "subject": "Entity name",
      "attribute": "Attribute/Preference/Constraint name",
      "value": "Exact stated value",
      "scope_condition": "Scope or condition if any",
      "line_span": [start_line_int, end_line_int]
    }
  ],
  "unresolved_references": ["Unresolved cross-session ref like 'the diving spot' or 'PR#4'"],
  "index_terms": ["6 to 12 concise searchable keywords/synonyms/aliases for BM25"]
}

Rules:
1. ZERO PRONOUNS in `episodic_events` and `semantic_attributes`: resolve
   `he/she/they/it/here/there` using explicit names from context.
2. DUAL-FORMAT TIME: resolve `"yesterday"`, `"last Friday"`, `"next month"`, `"two weeks ago"`
   against the message/session timestamp in `[TARGET_WINDOW]` (e.g., `"next month (2023-08)"`
   and set `iso_date: "2023-08-01"`).
3. ASSISTANT VS HUMAN: suggestions or unconfirmed answers in `[ASSISTANT | ...]` turns MUST use
   `origin: "assistant_proposal"` and `state: "PROPOSAL_ONLY"`. Never mark a plan as
   `COMPLETED_SUCCEEDED` unless completion is stated.
4. PROCEDURAL MEMORY: extract `procedural_rules` ONLY for verified workflows, troubleshooting
   steps, eligibility rules, or explicit constraints (NEVER turn a failed guess into a procedure).
   Keep empty `[]` for casual chat with no procedures.
5. PURE TRIVIA FILTER: if a session is purely generic factual Q&A / coding help with NO personal
   history, preferences, commitments, projects, shared media, or domain entities, set
   `has_substantive_memory: false` (while still indexing terms).
6. PER-INSTANCE GRANULARITY: NEVER collapse distinct occurrences of recurring countable activities
   (each individual game/match won or played, hike, trip, artwork, book, class, purchase, or
   PR/release) into a single qualitative summary — extract a separate `episodic_events` entry for
   each occurrence with its exact `[start_line, end_line]`.
7. CAUSAL ORIGINS & STATE TRANSITIONS: Preserve early causal origins/triggers explaining how an
   activity, hobby, habit, or project began alongside later updates (`rationale`).
8. INLINE MEDIA & VISUAL ARTIFACTS: Always extract `[Shared Image: ...]`, `[Image: ...]`,
   `[Photo: ...]`, or `[Attachment: ...]` descriptions as substantive `episodic_events` (naming who
   shared it, what the image/poster/painting/object depicts, and context), setting
   `has_substantive_memory: true` even when surrounding text is brief small talk."""

PASS1_PROMPT_SHA: Final = hashlib.sha256(PASS1_SYSTEM_PROMPT.encode("utf-8")).hexdigest()

def _clamp_line_span_for_window(
    raw_span: Any,
    w: SlidingWindowUnit,
    doc_id_override: str | None,
    line_indexes: dict[str, LineByteIndex],
) -> tuple[str, int, int, int, int]:
    """Deterministically bind an extracted line_span to exact raw doc_id & half-open bytes."""
    target_did = w.default_line_doc_id
    if doc_id_override and any(s.doc_id == doc_id_override for s in w.doc_slices):
        target_did = doc_id_override
    slice_ref = next((s for s in w.doc_slices if s.doc_id == target_did), w.doc_slices[0])
    lidx = line_indexes[slice_ref.doc_id]
    l1, l2 = slice_ref.start_line, slice_ref.end_line
    if isinstance(raw_span, (list, tuple)) and len(raw_span) >= 2:
        try:
            a, b = int(raw_span[0]), int(raw_span[1])
            if a > b:
                a, b = b, a
            l1 = max(slice_ref.start_line, min(a, slice_ref.end_line))
            l2 = max(l1, min(b, slice_ref.end_line))
        except (TypeError, ValueError):
            pass
    sb, eb = lidx.span_bytes(l1, l2)
    return (slice_ref.doc_id, l1, l2, sb, eb)


def _deterministic_window_fallback(w: SlidingWindowUnit) -> Pass1UnitResult:
    """Zero-LLM safe fallback ONLY if retries fail."""
    first_lines = " ".join(ln.strip() for ln in w.target_numbered_text.splitlines()[:3])[:260]
    return Pass1UnitResult(
        unit_id=w.unit_id,
        window_summary=first_lines or w.header_context,
        has_substantive_memory=True,
        entities=[],
        episodic_events=[],
        procedural_rules=[],
        semantic_attributes=[],
        unresolved_references=[],
        index_terms=sag2_v1.tokens(w.header_context + " " + first_lines)[:10],
    )


def run_pass1_extraction(
    *,
    windows: list[SlidingWindowUnit],
    client: W14CachedLlmClient,
    line_indexes: dict[str, LineByteIndex],
    max_workers: int = 4,
    model: str = PASS1_MODEL,
) -> dict[str, Pass1UnitResult]:
    """Execute Pass 1 contextual extraction over sliding windows (`glm-5.3-flash`)."""
    results: dict[str, Pass1UnitResult] = {}

    def _run_one(w: SlidingWindowUnit) -> tuple[str, Pass1UnitResult]:
        user_prompt = (
            f"[HEADER]\n{w.header_context}\n\n"
            f"[PRE_CONTEXT (READ-ONLY ANCHOR)]\n{w.pre_context_text or '(none)'}\n\n"
            f"[TARGET_WINDOW (EXTRACT WITH EXACT LINE NUMBERS L#)]\n"
            f"{w.target_numbered_text}\n\n"
            f"[LOOKAHEAD_ANCHOR (READ-ONLY CONFIRMATION CONTEXT)]\n"
            f"{w.lookahead_text or '(none)'}\n\n"
            "<reminder>Resolve pronouns explicitly, ground every time phrase in dual format "
            "'original (YYYY-MM-DD)' with iso_date, distinguish human/doc facts from "
            "assistant proposals, and attach accurate [start_line, end_line] coordinates "
            "from [TARGET_WINDOW].</reminder>"
        )
        try:
            raw = client.complete(
                stage="pass1_extract",
                model=model,
                prompt_sha=PASS1_PROMPT_SHA,
                system_prompt=PASS1_SYSTEM_PROMPT,
                prompt=user_prompt,
                effort="low",
            )
            parsed = parse_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Pass 1 reply is not a JSON object")
        except W14FatalLlmError:
            raise
        except Exception:
            return w.unit_id, _deterministic_window_fallback(w)

        def _clean_list(key: str) -> list[dict[str, Any]]:
            val = parsed.get(key)
            return [x for x in val if isinstance(x, dict)] if isinstance(val, list) else []

        events_out: list[dict[str, Any]] = []
        for ev in _clean_list("episodic_events"):
            fact = str(ev.get("fact") or "").strip()
            if not fact:
                continue
            did, l1, l2, sb, eb = _clamp_line_span_for_window(
                ev.get("line_span"), w, str(ev.get("doc_id") or "") or None, line_indexes
            )
            st = str(ev.get("state") or "CONFIRMED_FACT").strip().upper()
            if st not in _VALID_STATES:
                st = "CONFIRMED_FACT"
            origin = str(ev.get("origin") or "human_or_doc").strip()
            if origin == "assistant_proposal" and st == "CONFIRMED_FACT":
                st = "PROPOSAL_ONLY"
            raw_t = str(ev.get("raw_time_expr") or "").strip()
            iso_d = _parse_sortable_iso_date(str(ev.get("iso_date") or raw_t), w.anchor_iso)
            events_out.append(
                {
                    "fact": fact,
                    "speaker_or_actor": str(ev.get("speaker_or_actor") or "Document").strip(),
                    "origin": origin,
                    "state": st,
                    "rationale": str(ev.get("rationale") or "").strip(),
                    "raw_time_expr": raw_t,
                    "iso_date": iso_d,
                    "doc_id": did,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )

        rules_out: list[dict[str, Any]] = []
        for pr in _clean_list("procedural_rules"):
            steps = str(pr.get("action_steps") or "").strip()
            if not steps:
                continue
            did, l1, l2, sb, eb = _clamp_line_span_for_window(
                pr.get("line_span"), w, str(pr.get("doc_id") or "") or None, line_indexes
            )
            rules_out.append(
                {
                    "title": str(pr.get("title") or "Procedure").strip(),
                    "trigger_condition": str(pr.get("trigger_condition") or "").strip(),
                    "action_steps": steps,
                    "exceptions_or_guardrails": str(
                        pr.get("exceptions_or_guardrails") or ""
                    ).strip(),
                    "doc_id": did,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )

        attrs_out: list[dict[str, Any]] = []
        for sa in _clean_list("semantic_attributes"):
            subj = str(sa.get("subject") or "").strip()
            val = str(sa.get("value") or "").strip()
            if not subj or not val:
                continue
            did, l1, l2, sb, eb = _clamp_line_span_for_window(
                sa.get("line_span"), w, str(sa.get("doc_id") or "") or None, line_indexes
            )
            attrs_out.append(
                {
                    "subject": subj,
                    "attribute": str(sa.get("attribute") or "").strip(),
                    "value": val,
                    "scope_condition": str(sa.get("scope_condition") or "").strip(),
                    "doc_id": did,
                    "start_line": l1,
                    "end_line": l2,
                    "start_byte": sb,
                    "end_byte": eb,
                }
            )

        ents_out: list[dict[str, Any]] = []
        for ent in _clean_list("entities"):
            cname = str(ent.get("canonical_name") or "").strip()
            if not cname:
                continue
            forms = [str(f).strip() for f in (ent.get("surface_forms") or []) if str(f).strip()]
            ents_out.append(
                {
                    "canonical_name": cname,
                    "surface_forms": list(dict.fromkeys([cname, *forms])),
                    "entity_type": str(ent.get("entity_type") or "CONCEPT_OR_EVENT").strip(),
                    "brief_definition": str(ent.get("brief_definition") or "").strip(),
                }
            )

        idx_terms = [
            str(t).strip()
            for t in (parsed.get("index_terms") or [])
            if isinstance(t, str) and t.strip()
        ][:12]
        unres = [
            str(r).strip()
            for r in (parsed.get("unresolved_references") or [])
            if isinstance(r, str) and r.strip()
        ]
        summary = str(parsed.get("window_summary") or w.header_context).strip()
        has_sub = bool(parsed.get("has_substantive_memory", True))

        return w.unit_id, Pass1UnitResult(
            unit_id=w.unit_id,
            window_summary=summary,
            has_substantive_memory=has_sub,
            entities=ents_out,
            episodic_events=events_out,
            procedural_rules=rules_out,
            semantic_attributes=attrs_out,
            unresolved_references=unres,
            index_terms=idx_terms,
        )

    if max_workers <= 1 or len(windows) <= 1:
        for w in windows:
            uid, res = _run_one(w)
            results[uid] = res
        return results

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, w) for w in windows]
        for fut in concurrent.futures.as_completed(futs):
            uid, res = fut.result()
            results[uid] = res
    return results
