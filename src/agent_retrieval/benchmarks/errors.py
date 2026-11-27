"""AdapterError: the exception adapters raise on bad data or drifted inputs (SPEC section 6)."""

from typing import Final

from agent_retrieval.contracts import ErrorCode, JsonScalar

# kind -> ErrorCode, exactly the table of data-adapter SPEC section 6 plus `not_pinned`.
KIND_CODES: Final[dict[str, ErrorCode]] = {
    "bad_corpus_id": ErrorCode.invalid_request,
    "missing_source_file": ErrorCode.invalid_request,
    "source_changed_since_pin": ErrorCode.version_conflict,
    "pinned_file_changed": ErrorCode.version_conflict,
    "not_pinned": ErrorCode.not_found,
    "unexpected_field": ErrorCode.invalid_request,
    "empty_field": ErrorCode.invalid_request,
    "invalid_text": ErrorCode.invalid_request,
    "duplicate_question_id": ErrorCode.invalid_request,
    "gold_not_in_corpus": ErrorCode.invalid_request,
    "hops_mismatch": ErrorCode.invalid_request,
    "id_collision": ErrorCode.internal_error,
    "corpus_not_prepared": ErrorCode.not_found,
    "format_mismatch": ErrorCode.version_conflict,
    "allowlist_not_applicable": ErrorCode.invalid_request,
    "allowlist_not_in_corpus": ErrorCode.invalid_request,
    "question_not_found": ErrorCode.invalid_request,
}


class AdapterError(Exception):
    """A data or drift failure. The message never carries passage text, questions, or answers.

    ``details`` holds scalars only (kind, file name, record index, question_id, content_id), so the
    facade can copy it into ``Error.details`` unchanged.
    """

    def __init__(self, kind: str, message: str, **details: JsonScalar) -> None:
        super().__init__(message)
        self.kind = kind
        self.code = KIND_CODES[kind]
        self.message = message
        self.details: dict[str, JsonScalar] = {"kind": kind, **details}

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"
