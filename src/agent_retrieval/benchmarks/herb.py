"""HERB adapter (data-adapter SPEC section 4.10; S4 slice A).

Source: ``<herb_dir>/products/<Product>.json`` (30 files) and ``<herb_dir>/metadata/*.json`` (3).
Following the CorpusMap paper's HERB setup, the corpus is the artifacts cited by the ``content``
questions plus the three metadata files, and the questions are the ``content`` ones. The other
question types, the unanswerable questions, and uncited artifacts are not emitted. Files are
pinned in place (path + sha256, no copy; SPEC A11).

``doc_id`` and gold ids are ``<product>/<artifact id>``: artifact ids repeat across products (and
rarely within one), and a citation is only meaningful inside its own product (entities SPEC Q2).
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from agent_retrieval.benchmarks import gold, inplace, store
from agent_retrieval.benchmarks.errors import AdapterError
from agent_retrieval.benchmarks.ids import content_id, passage_string
from agent_retrieval.contracts import (
    CorpusMeta,
    CorpusSource,
    Coverage,
    Document,
    GoldCase,
    Question,
    SourceRange,
    SourceRef,
    Unit,
)

DATASET: Final = "herb"
METADATA_FILES: Final = ("customers_data", "employee", "salesforce_team")
# Artifact lists of a product file, in emission order.
KINDS: Final = ("slack", "documents", "meeting_transcripts", "meeting_chats", "urls", "prs")
PRODUCT_KEYS: Final = frozenset(
    {"team", "customers", "answerable_questions", "unanswerable_questions", *KINDS}
)
QUESTION_KEYS: Final = frozenset({"question", "ground_truth", "citations", "type"})
# One "/" separates the product from the artifact id; everything else as in the other adapters.
DOC_ID: Final = re.compile(r"[A-Za-z0-9_.~-]+/[A-Za-z0-9_.~-]+")
CONTENT_TYPE: Final = "content"


def pin_herb_files(herb_dir: Path, var_dir: Path) -> dict[str, dict[str, object]]:
    """Pin the product files found under ``products/`` and the three metadata files in place."""
    products_dir = herb_dir / "products"
    if not products_dir.is_dir():
        raise AdapterError("missing_source_file", "HERB products/ directory not found")
    files = {f"products/{p.name}": p for p in sorted(products_dir.glob("*.json"))}
    if not files:
        raise AdapterError("missing_source_file", "HERB products/ has no *.json files")
    for name in METADATA_FILES:
        files[f"metadata/{name}.json"] = herb_dir / "metadata" / f"{name}.json"
    return inplace.pin_in_place(DATASET, files, var_dir)


def _bad(file: str, message: str, **details: str | int) -> AdapterError:
    return AdapterError("unexpected_field", f"{file}: {message}", file=file, **details)


def _text(value: object, file: str, where: str) -> str:
    if not isinstance(value, str):
        raise AdapterError("invalid_text", f"{file}: {where} is not a string", file=file)
    return value


def _render(kind: str, record: dict[str, object], file: str) -> tuple[str, str]:
    """(title, text) of one cited artifact. Only the kinds the content questions cite exist."""
    where = f"{kind} {record.get('id')!r}"
    try:
        if kind == "slack":
            channel, message = record["Channel"], record["Message"]
            if not isinstance(channel, dict) or not isinstance(message, dict):
                raise KeyError(kind)
            user = message["User"]
            if record["ThreadReplies"] or message["Reactions"]:
                raise _bad(file, f"{where} has replies or reactions, which are not rendered")
            if not isinstance(user, dict):
                raise KeyError(kind)
            title = _text(channel["name"], file, where)
            body = _text(user["text"], file, where)
            if not body.strip():
                raise AdapterError("empty_field", f"{file}: {where} has an empty message")
            stamp = _text(user["timestamp"], file, where)
            return title, f"{_text(user['userId'], file, where)} ({stamp}): {body}"
        if kind == "prs":
            lines = [_text(record["summary"], file, where)]
            lines.append(
                f"{_text(record['link'], file, where)} state={_text(record['state'], file, where)} "
                f"merged={_text(record['merged'], file, where)} "
                f"created={_text(record['created_at'], file, where)} by "
                f"{_user_login(record['user'], file, where)}"
            )
            reviews = record["reviews"]
            if not isinstance(reviews, list):
                raise KeyError(kind)
            for review in reviews:
                if not isinstance(review, dict):
                    raise KeyError(kind)
                lines.append(
                    f"Review {_text(review['state'], file, where)} by "
                    f"{_user_login(review['user'], file, where)} "
                    f"({_text(review['submitted_at'], file, where)}): "
                    f"{_text(review['comment'], file, where)}"
                )
            return _text(record["title"], file, where), "\n".join(lines)
        if kind == "meeting_transcripts":
            return _text(record["id"], file, where), _text(record["transcript"], file, where)
        if kind == "urls":
            return _text(record["link"], file, where), _text(record["description"], file, where)
    except KeyError:
        raise _bad(file, f"{where} lacks an expected field") from None
    raise _bad(file, f"{where}: kind {kind} is cited but not rendered")


def _user_login(value: object, file: str, where: str) -> str:
    if not isinstance(value, dict):
        raise _bad(file, f"{where} has a malformed user")
    return _text(value["login"], file, where)


def _row(
    doc_id: str, title: str, text: str, locator: str, metadata: dict[str, str]
) -> store.DocumentRow:
    if DOC_ID.fullmatch(doc_id) is None:
        raise AdapterError(
            "invalid_text", f"{locator}: doc_id has characters outside [A-Za-z0-9_.~/-]"
        )
    if not title.strip() or not text.strip():
        raise AdapterError("empty_field", f"{locator}: title or text is empty", doc_id=doc_id)
    title = title.strip()
    document = Document(
        doc_id=doc_id,
        text_version=content_id(passage_string(title, text)),
        title=title,
        text=text,
        source_ref=SourceRef(dataset=DATASET, official_id=doc_id, locator=locator),
        metadata=dict(metadata),
    )
    unit = Unit(
        unit_id=f"{doc_id}#u0",
        doc_id=doc_id,
        parent_id=None,
        order=0,
        heading_path=[],
        source_ranges=[SourceRange(start=0, end=len(text.encode("utf-8")))],
        derived=True,
    )
    return store.DocumentRow(document=document, units=[unit])


def _load_product(raw: bytes, name: str) -> dict[str, list[object]]:
    try:
        loaded: object = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("invalid_text", f"{name} is not valid UTF-8 JSON", file=name) from None
    if (
        not isinstance(loaded, dict)
        or set(loaded) != PRODUCT_KEYS
        or not all(isinstance(v, list) for v in loaded.values())
    ):
        raise _bad(name, "top-level keys differ from the expected product layout")
    return {str(k): list(v) for k, v in loaded.items()}


def _content_questions(
    product: str, data: dict[str, list[object]], name: str
) -> Iterator[tuple[int, str, str, list[str]]]:
    """(row, question, reference answer, citations) of each content question, in file order."""
    for index, item in enumerate(data["answerable_questions"]):
        if not isinstance(item, dict) or set(item) != QUESTION_KEYS:
            raise _bad(name, f"answerable_questions[{index}] keys differ from the expected set")
        if item["type"] != CONTENT_TYPE:
            continue
        truth, citations = item["ground_truth"], item["citations"]
        if isinstance(truth, list) and all(isinstance(t, str) for t in truth):
            answer = "\n".join(truth)
        elif isinstance(truth, str):
            answer = truth
        else:
            raise AdapterError(
                "invalid_text",
                f"{name}: answerable_questions[{index}] ground_truth is not text",
                file=name,
                record=index,
            )
        question = item["question"]
        if (
            not isinstance(question, str)
            or not question.strip()
            or not answer.strip()
            or not isinstance(citations, list)
            or not citations
            or not all(isinstance(c, str) and c for c in citations)
            or len(set(citations)) != len(citations)
        ):
            raise AdapterError(
                "empty_field",
                f"{name}: answerable_questions[{index}] has an empty or malformed field",
                file=name,
                record=index,
            )
        yield index, question.strip(), answer, [str(c) for c in citations]


def prepare(
    source: CorpusSource,
    *,
    var_dir: Path,
    doc_allowlist: Path | None = None,
    question_allowlist: Path | None = None,
) -> CorpusMeta:
    """Parse the pinned files and write documents, questions, gold, then ``meta.json`` last.

    A citation must resolve inside its own product (``gold_not_in_corpus`` otherwise). An id that
    names two different artifacts of one product is ``id_collision`` when cited.
    """
    corpus_id = store.check_corpus_id(source.corpus_id)
    if doc_allowlist is not None or question_allowlist is not None:
        raise AdapterError(
            "allowlist_not_applicable",
            "doc_allowlist and question_allowlist are only supported for enterprise-rag-bench "
            "and wixqa",
            dataset=source.dataset,
        )
    pins = inplace.read_pin_index(DATASET, var_dir)
    if pins is None:
        raise AdapterError("not_pinned", "HERB is not pinned; run pin_herb_files first")
    dataset_files: dict[str, str] = {}
    products: list[tuple[str, str, dict[str, list[object]]]] = []  # (product, file, data)
    metadata_rows: list[store.DocumentRow] = []
    for name in sorted(pins):
        raw, digest = inplace.read_pinned(DATASET, name, var_dir)
        dataset_files[name] = digest
        if name.startswith("products/"):
            products.append((Path(name).stem, name, _load_product(raw, name)))
    for stem in METADATA_FILES:
        name = f"metadata/{stem}.json"
        raw, _ = inplace.read_pinned(DATASET, name, var_dir)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise AdapterError("invalid_text", f"{name} is not valid UTF-8", file=name) from None
        doc_id = f"metadata/{stem}"
        metadata_rows.append(_row(doc_id, stem, text, name, {"kind": "metadata"}))

    questions: list[Question] = []
    cases: list[GoldCase] = []
    cited: set[str] = set()
    for product, name, data in products:
        for index, question, answer, citations in _content_questions(product, data, name):
            qid = f"{product}-{index:03d}"
            gold_ids = [f"{product}/{c}" for c in citations]
            cited.update(gold_ids)
            questions.append(Question(question_id=qid, question=question))
            cases.append(
                GoldCase(
                    question_id=qid,
                    gold_sources=gold_ids,
                    strata={"product": product, "type": CONTENT_TYPE},
                    reference_answer=answer,
                )
            )

    rows: list[store.DocumentRow] = []
    emitted: dict[str, dict[str, object]] = {}
    n_records = len(METADATA_FILES)
    for product, name, data in products:
        for kind in KINDS:
            for index, record in enumerate(data[kind]):
                n_records += 1
                if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                    raise _bad(name, f"{kind}[{index}] is not a record with a string id")
                doc_id = f"{product}/{record['id']}"
                if doc_id not in cited:
                    continue
                if doc_id in emitted:
                    if emitted[doc_id] != record:
                        raise AdapterError(
                            "id_collision",
                            f"{name}: two different artifacts share id {record['id']}",
                            file=name,
                            doc_id=doc_id,
                        )
                    continue
                emitted[doc_id] = record
                title, text = _render(kind, record, name)
                rows.append(
                    _row(
                        doc_id,
                        title,
                        text,
                        f"{name}:{kind}[{index}]",
                        {"product": product, "kind": kind},
                    )
                )
    for case in cases:
        for gold_id in case.gold_sources:
            if gold_id not in emitted:
                raise AdapterError(
                    "gold_not_in_corpus",
                    f"question {case.question_id}: cited artifact {gold_id} is not in its product",
                    question_id=case.question_id,
                    doc_id=gold_id,
                )
    rows.extend(metadata_rows)

    meta = CorpusMeta(
        format=store.FORMAT,
        dataset=source.dataset,
        corpus_id=corpus_id,
        dataset_files=dataset_files,
        n_records=n_records,
        n_documents=len(rows),
        duplicate_groups=[],
        n_questions=len(questions),
        coverage=Coverage(
            complete=False,
            unit="document",
            covered=len(rows),
            total=n_records,
            reason="reduced; cited by content questions",
        ),
    )
    store.remove_meta(corpus_id, var_dir=var_dir)
    base = store.corpus_dir(var_dir, corpus_id)
    store.write_jsonl_atomic(base / "documents.jsonl", rows)
    store.write_jsonl_atomic(base / "questions.jsonl", questions)
    gold.write_gold_cases(corpus_id, cases, var_dir=var_dir)
    store.write_meta(meta, var_dir=var_dir)
    return meta
