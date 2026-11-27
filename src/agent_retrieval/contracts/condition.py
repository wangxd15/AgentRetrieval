"""Typed conditions and their execution report (contracts SPEC section 2.6.1, S2)."""

import json
import math
import re
import unicodedata
from typing import Annotated, Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from agent_retrieval.contracts.common import ContractModel, JsonScalar

Scope = Literal["doc", "window", "chunk"]
# The analyzer's definition (storage/analyzer/sag2_v1.py); contracts cannot import storage.
_ASCII_WHITESPACE: Final = re.compile(r"[ \t\n\v\f\r]")


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def check_phrase_tokens(tokens: list[str]) -> list[str]:
    """A phrase is at least two analyzer tokens (shared by PhraseCond and index).

    Each token must look like analyzer output: not blank, no ASCII whitespace, and equal to its
    own NFKC-lowercased form (stage-s3 section 4.1). Anything else could never match the token
    stream, so it fails here instead of silently matching nothing.
    """
    if len(tokens) < 2:
        raise ValueError("a phrase needs at least 2 tokens")
    if any(not token.strip() for token in tokens):
        raise ValueError("phrase tokens must not be blank")
    for token in tokens:
        if _ASCII_WHITESPACE.search(token):
            raise ValueError(f"phrase token contains ASCII whitespace: {token!r}")
        if token != unicodedata.normalize("NFKC", token).lower():
            raise ValueError(f"phrase token is not NFKC-lowercased: {token!r}")
    return tokens


def canonical_scalar_json(value: JsonScalar) -> str:
    """The one JSON spelling of a metadata scalar; text equality is MetaCond's equality.

    Type-strict: ``1`` -> ``1``, ``1.0`` -> ``1.0``, ``True`` -> ``true``, ``"1"`` -> ``"1"``,
    ``None`` -> ``null``. ``-0.0`` is written ``0.0`` (they are equal numbers); NaN, the
    infinities, non-scalars and strings that are not valid UTF-8 raise ``ValueError``. Storage
    (``doc_meta.value_json``) and strategy (R1/R2) both compare values through this function.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):  # before int: bool is an int subclass
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{value!r} has no JSON form")
        return repr(value + 0.0)  # + 0.0 turns -0.0 into 0.0
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("string is not encodable as UTF-8") from None
        return json.dumps(value, ensure_ascii=False)
    raise ValueError(f"{type(value).__name__} is not a JSON scalar")


class TermCond(ContractModel):
    """Every term of ``text`` (index analyzer) occurs inside the scope."""

    kind: Literal["term"] = "term"
    text: str
    scope: Scope
    include_title: bool = False  # True: the title counts for every scope unit of its document

    _text = field_validator("text")(_non_blank)


class PatternCond(ContractModel):
    """A raw-text literal (a phrase is a literal) or regex whose whole match lies in the scope."""

    kind: Literal["pattern"] = "pattern"
    pattern: str
    mode: Literal["literal", "regex"]  # regex dialect: Rust regex, as PatternExpr
    case_sensitive: bool = False
    scope: Scope
    include_title: bool = False

    _pattern = field_validator("pattern")(_non_blank)


class PhraseCond(ContractModel):
    """``tokens`` occur as consecutive analyzer tokens inside the scope (S3).

    Judged on the index analyzer's token stream, not on raw text, so ``Jean-Luc`` (which the
    analyzer indexes as ``jean, luc, jean-luc``) and accented names match the way SAG2's stored
    token stream matches them. Built by strategy only; the condition parser never produces it.
    """

    kind: Literal["phrase"] = "phrase"
    tokens: list[str]  # analyzer tokens in stream order; at least 2
    scope: Scope
    include_title: bool = False  # True: the title's token stream counts for the document's units

    _tokens = field_validator("tokens")(check_phrase_tokens)


class MetaCond(ContractModel):
    """Document-level: the value under ``key`` equals one of ``values``; a missing key is unknown.

    Comparison is type-strict: 1, 1.0, true and "1" are four different values.
    """

    kind: Literal["meta"] = "meta"
    key: str
    values: list[JsonScalar] = Field(min_length=1)

    _key = field_validator("key")(_non_blank)

    @model_validator(mode="after")
    def _finite_values(self) -> Self:
        for value in self.values:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"values must be finite, got {value!r}")
        return self


class AndCond(ContractModel):
    kind: Literal["and"] = "and"
    items: "list[Condition]" = Field(min_length=1)


class OrCond(ContractModel):
    kind: Literal["or"] = "or"
    items: "list[Condition]" = Field(min_length=1)


class NotCond(ContractModel):
    kind: Literal["not"] = "not"
    item: "Condition"


Condition = Annotated[
    TermCond | PatternCond | PhraseCond | MetaCond | AndCond | OrCond | NotCond,
    Field(discriminator="kind"),
]

for _model in (AndCond, OrCond, NotCond):
    _model.model_rebuild()


class ConditionReport(ContractModel):
    """What the condition stage actually did; carried from storage through strategy."""

    effective: list[Condition]  # executed conditions, top level ANDed, caller filters merged in
    universe: int = Field(ge=0)  # chunks the conditions were evaluated over (the whole corpus)
    satisfied: int = Field(ge=0)  # chunks for which every condition is true
    unknown: int = Field(ge=0)  # chunks whose result is unknown; never returned
    exhaustive: bool  # False: the ranking pool could not cover every satisfying chunk

    @model_validator(mode="after")
    def _counts_fit(self) -> Self:
        if self.satisfied + self.unknown > self.universe:
            raise ValueError(
                f"satisfied ({self.satisfied}) + unknown ({self.unknown}) "
                f"exceeds universe ({self.universe})"
            )
        return self


__all__ = [
    "AndCond",
    "Condition",
    "ConditionReport",
    "MetaCond",
    "NotCond",
    "OrCond",
    "PatternCond",
    "PhraseCond",
    "Scope",
    "TermCond",
    "canonical_scalar_json",
    "check_phrase_tokens",
]
