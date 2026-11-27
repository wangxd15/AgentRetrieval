"""Gold artifacts: the only module that knows where gold lives (SPEC sections 1, 5 item 6).

Only ``adapters`` and ``evaluation`` may import this module. It is deliberately not re-exported
by ``adapters/__init__.py``.
"""

from collections.abc import Iterable
from pathlib import Path

from agent_retrieval.benchmarks import store
from agent_retrieval.contracts import GoldCase


def gold_path(corpus_id: str, *, var_dir: Path) -> Path:
    return var_dir / "gold" / store.check_corpus_id(corpus_id) / "gold.jsonl"


def write_gold_cases(corpus_id: str, cases: Iterable[GoldCase], *, var_dir: Path) -> None:
    store.write_jsonl_atomic(
        gold_path(corpus_id, var_dir=var_dir), (_gold_row(case) for case in cases)
    )


def _gold_row(case: GoldCase) -> dict[str, object]:
    """Serialise one case; ``reference_answer`` and ``answer_facts`` only when they are set.

    Gold files written before S4 carry neither key, and re-preparing a corpus without answers
    must reproduce those bytes (stage-s4 P5).
    """
    row = case.model_dump(mode="json")
    if row["reference_answer"] is None:
        del row["reference_answer"]
    if not row["answer_facts"]:
        del row["answer_facts"]
    return row


def load_gold_cases(corpus_id: str, *, var_dir: Path) -> list[GoldCase]:
    """Read gold in `musique.json` order. Requires a completely prepared corpus."""
    store.read_meta(corpus_id, var_dir=var_dir)  # corpus_not_prepared / format_mismatch
    return [
        GoldCase.model_validate(row)
        for row in store.iter_jsonl(gold_path(corpus_id, var_dir=var_dir))
    ]
