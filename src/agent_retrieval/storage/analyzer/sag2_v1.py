"""``sag2-analyzer-v1``: a port of SAG2's tokenizer (storage SPEC section 4.1).

Ported from ``sag2/scripts/sag2.py:40-49,58-61,69-89`` of SAG-Benchmark (MIT; see NOTICE.md).
The port exists so that Zvec's ``match_string`` and the sidecar agree word for word: Zvec's
whitespace tokenizer splits on ASCII whitespace only, so every token this module returns must
already be NFKC-normalized, lowercased, and free of ASCII whitespace.

Two behaviours are process-level and match SAG2 exactly:

* importing this module replaces ``jieba.finalseg.re_skip`` so that connected ASCII tokens such
  as ``half-ounce`` and ``A.H.G.`` survive as one word (SAG2 patches it at import too);
* one ``jieba.Tokenizer`` (default dictionary, ``HMM=True``) is shared by every call.

Any change that would alter the output - dictionary, patch, stopwords, normalization - needs a
new version string. ``sag2-analyzer-v1`` is never edited in place.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Final

import jieba  # type: ignore[import-untyped]
import jieba.finalseg  # type: ignore[import-untyped]  # the re_skip patch targets this module
import regex  # type: ignore[import-untyped]

ANALYZER_VERSION: Final = "sag2-analyzer-v1"
STOPWORDS_NAME: Final = "stopwords_sag2_v1.txt"
STOPWORDS_SHA256: Final = "d4d472134cb017829a70b592120908c26675649f54f75089f6a5571da39efb8f"
STOPWORDS_COUNT: Final = 61

# SAG2's own bound; kept because queries repeat and ``tokens`` is on the build hot path.
_CACHE_SIZE: Final = 8192

HAS_SEPARATOR: Final = re.compile(r"[._-]")
SEPARATORS: Final = re.compile(r"[._-]")
HAS_LATIN: Final = re.compile(r"[a-z]")
HAS_CONTENT: Final = regex.compile(r"[\p{L}\p{N}]")
_ASCII_WHITESPACE: Final = re.compile(r"[ \t\n\v\f\r]")

# SAG2: "Match jieba-rs' connected ASCII tokens, including its search-mode component words.
# Python jieba otherwise splits half-ounce and A.H.G. before FTS receives them."
jieba.setLogLevel(jieba.logging.WARNING)
jieba.finalseg.re_skip = re.compile(r"([a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*%?)")
TOKENIZER: Final = jieba.Tokenizer()


class AnalyzerConfigError(RuntimeError):
    """The packaged stopword file does not match the hash or count this version pins."""


class AnalyzerOutputError(ValueError):
    """A token violates the output contract (storage SPEC section 6: ``internal_error``)."""


def stopwords_path() -> Path:
    return Path(__file__).with_name(STOPWORDS_NAME)


def load_stopwords(path: Path | None = None) -> frozenset[str]:
    """Read the packaged stopword file, verifying its sha256 and word count first."""
    source = stopwords_path() if path is None else path
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != STOPWORDS_SHA256:
        raise AnalyzerConfigError(
            f"{source}: sha256 {digest} != {STOPWORDS_SHA256} pinned by {ANALYZER_VERSION}"
        )
    words = [
        line for line in data.decode("utf-8").splitlines() if line and not line.startswith("#")
    ]
    if len(words) != STOPWORDS_COUNT:
        raise AnalyzerConfigError(f"{source}: {len(words)} words, expected {STOPWORDS_COUNT}")
    return frozenset(words)


_STOPWORDS: frozenset[str] = load_stopwords()


def stopwords() -> frozenset[str]:
    """The active stopword set: the pinned file's words unless a test swapped them."""
    return _STOPWORDS


def replace_stopwords(words: frozenset[str]) -> None:
    """Test hook: swap the stopword set without touching the pinned file or its hash."""
    global _STOPWORDS
    _STOPWORDS = words
    _cached_tokens.cache_clear()


def normalize(text: str) -> str:
    """Step 1 of the SPEC: NFKC, then lowercase."""
    return unicodedata.normalize("NFKC", text).lower()


def _check_token(token: str) -> None:
    if not token:
        raise AnalyzerOutputError("empty token")
    if _ASCII_WHITESPACE.search(token):
        raise AnalyzerOutputError(f"token contains ASCII whitespace: {token!r}")
    if token != normalize(token):
        raise AnalyzerOutputError(f"token is not NFKC-lowercased: {token!r}")


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_tokens(text: str) -> tuple[str, ...]:
    stopword_set = _STOPWORDS
    words: list[str] = []
    for word in TOKENIZER.cut(normalize(text), HMM=True):
        if HAS_SEPARATOR.search(word):
            words.extend(
                part for part in SEPARATORS.split(word) if len(part) >= 2 and HAS_LATIN.search(part)
            )
        for length in (2, 3):
            if len(word) > length:
                words.extend(
                    word[i : i + length]
                    for i in range(len(word) - length + 1)
                    if TOKENIZER.FREQ.get(word[i : i + length], 0) > 0
                )
        words.append(word)
    tokens = tuple(word for word in words if HAS_CONTENT.search(word) and word not in stopword_set)
    for token in tokens:
        _check_token(token)
    return tokens


def tokens(text: str) -> list[str]:
    """Tokens in order, duplicates kept (SAG2 ``tokenize``)."""
    return list(_cached_tokens(text))


def config() -> dict[str, str]:
    """Analyzer configuration recorded in ``meta.json`` next to ``analyzer_version``."""
    return {
        "version": ANALYZER_VERSION,
        "jieba_version": jieba.__version__,
        "regex_version": regex.__version__,
        "stopwords_sha256": STOPWORDS_SHA256,
    }
