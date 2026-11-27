"""Artifact layout under $AR_VAR_DIR, atomic writes, and JSONL reading (SPEC sections 2.3, 4.6)."""

import json
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ValidationError

from agent_retrieval.benchmarks.errors import AdapterError
from agent_retrieval.contracts import ContractModel, CorpusMeta, Document, Unit

FORMAT: Final = "adapters-v1"
DATASET_DIR: Final = "data/sag2"  # the SAG2 namespace; other datasets use data_dir(..., dataset=)
_CORPUS_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class DocumentRow(ContractModel):
    """One line of documents.jsonl: a document and its units, nothing else."""

    document: Document
    units: list[Unit]


def check_corpus_id(corpus_id: str) -> str:
    """corpus_id becomes a path component, so it must match the SPEC section 2.3 pattern."""
    if not _CORPUS_ID_RE.fullmatch(corpus_id):
        raise AdapterError("bad_corpus_id", f"corpus_id {corpus_id!r} does not match the pattern")
    return corpus_id


def data_dir(var_dir: Path, dataset: str = "sag2") -> Path:
    """``$AR_VAR_DIR/data/<dataset>/``: one pinned-source namespace per dataset (S1c)."""
    if dataset == "sag2":
        return var_dir / DATASET_DIR
    return var_dir / "data" / check_corpus_id(dataset)


def corpus_dir(var_dir: Path, corpus_id: str) -> Path:
    return var_dir / "corpus" / check_corpus_id(corpus_id)


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` as UTF-8 with LF newlines via a sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_jsonl_atomic(path: Path, rows: Iterable[BaseModel | dict[str, object]]) -> None:
    """One compact JSON object per line. Non-ASCII stays raw so line splitting is a real test.

    A failure part-way removes the temp file and leaves any previous ``path`` untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                data = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
                f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
                f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def iter_jsonl(path: Path) -> Iterator[object]:
    """Yield parsed lines. Iterates the file object, not ``splitlines()`` (U+2028, U+0085)."""
    with path.open("r", encoding="utf-8", newline="\n") as f:
        for line in f:
            if line.strip("\n"):
                yield json.loads(line)


def read_meta(corpus_id: str, *, var_dir: Path) -> CorpusMeta:
    """Read meta.json; its absence means the corpus is not (completely) prepared."""
    path = corpus_dir(var_dir, corpus_id) / "meta.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise AdapterError(
            "corpus_not_prepared",
            f"corpus {corpus_id!r} has no meta.json; run prepare_corpus first",
            corpus_id=corpus_id,
        ) from None
    try:
        meta = CorpusMeta.model_validate_json(raw)
    except ValidationError:
        raise AdapterError(
            "format_mismatch",
            f"meta.json of corpus {corpus_id!r} does not parse as CorpusMeta; prepare again",
            corpus_id=corpus_id,
        ) from None
    if meta.format != FORMAT:
        raise AdapterError(
            "format_mismatch",
            f"corpus {corpus_id!r} was prepared as {meta.format!r}, code writes {FORMAT!r}",
            corpus_id=corpus_id,
            found=meta.format,
            expected=FORMAT,
        )
    return meta


def write_meta(meta: CorpusMeta, *, var_dir: Path) -> None:
    text = json.dumps(meta.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    write_text_atomic(corpus_dir(var_dir, meta.corpus_id) / "meta.json", text)


def remove_meta(corpus_id: str, *, var_dir: Path) -> None:
    (corpus_dir(var_dir, corpus_id) / "meta.json").unlink(missing_ok=True)
