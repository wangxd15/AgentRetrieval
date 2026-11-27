"""``analyze``: the index analyzer as a public function (storage SPEC section 2.1, S2).

Callers that must check a term condition on their own, such as the evaluation checker, tokenize
text exactly as the index did without reaching into the analyzer package.
"""

from __future__ import annotations

from agent_retrieval.contracts import Envelope, ErrorCode
from agent_retrieval.storage.analyzer import UnknownAnalyzerVersion, get_analyzer

STEP = "storage.analyze"


def analyze(analyzer_version: str, text: str) -> Envelope[list[str]]:
    """Tokens of ``text`` in order, duplicates kept; unknown version -> ``invalid_request``."""
    try:
        analyzer = get_analyzer(analyzer_version)
    except UnknownAnalyzerVersion:
        return Envelope[list[str]].fail(
            ErrorCode.invalid_request,
            f"analyzer_version {analyzer_version!r} is not registered",
            STEP,
            details={"analyzer_version": analyzer_version},
        )
    return Envelope[list[str]].ok(analyzer.tokens(text))
