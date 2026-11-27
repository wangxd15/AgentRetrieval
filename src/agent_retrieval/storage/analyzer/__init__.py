"""Versioned text analyzers (storage SPEC section 4.1).

Callers ask for an analyzer by version string, never by module name: the version string is what
``meta.json`` records and what a generation is tied to, so an unknown version must be an explicit
error, never a fallback. Registering a new version means a new module and a new entry here; existing
versions stay byte-for-byte as they were.
"""

from __future__ import annotations

from types import ModuleType
from typing import Final, Protocol

from agent_retrieval.storage.analyzer import sag2_v1
from agent_retrieval.storage.analyzer.sag2_v1 import AnalyzerConfigError, AnalyzerOutputError

__all__ = [
    "ANALYZER_VERSIONS",
    "Analyzer",
    "AnalyzerConfigError",
    "AnalyzerOutputError",
    "UnknownAnalyzerVersion",
    "analyzer_config",
    "get_analyzer",
]

ANALYZER_VERSIONS: Final = ("sag2-analyzer-v1",)

_REGISTRY: Final[dict[str, ModuleType]] = {
    sag2_v1.ANALYZER_VERSION: sag2_v1,
}


class UnknownAnalyzerVersion(LookupError):
    """``analyzer_version`` is not one this build implements."""


class Analyzer(Protocol):
    """The interface every analyzer version implements."""

    version: str

    def tokens(self, text: str) -> list[str]:
        """Tokens in order, duplicates kept. Every token is non-empty, NFKC-lowercased, and
        free of ASCII whitespace."""
        ...

    def config(self) -> dict[str, str]:
        """Version, dependency versions, and the stopword-file sha256, for ``meta.json``."""
        ...


class _Analyzer:
    """A registered analyzer module adapted to the protocol, with its version pinned."""

    __slots__ = ("_module", "version")

    def __init__(self, module: ModuleType) -> None:
        self._module = module
        self.version: str = str(module.ANALYZER_VERSION)

    def tokens(self, text: str) -> list[str]:
        result: list[str] = self._module.tokens(text)
        return result

    def config(self) -> dict[str, str]:
        config: dict[str, str] = self._module.config()
        return config


_ANALYZERS: Final[dict[str, _Analyzer]] = {
    version: _Analyzer(module) for version, module in _REGISTRY.items()
}


def get_analyzer(version: str) -> Analyzer:
    """The analyzer registered under ``version``; ``UnknownAnalyzerVersion`` otherwise."""
    try:
        return _ANALYZERS[version]
    except KeyError:
        raise UnknownAnalyzerVersion(
            f"{version!r} is not a registered analyzer version; known: {sorted(_ANALYZERS)}"
        ) from None


def analyzer_config(version: str) -> dict[str, str]:
    """The configuration ``meta.json`` records for ``version``."""
    return get_analyzer(version).config()
