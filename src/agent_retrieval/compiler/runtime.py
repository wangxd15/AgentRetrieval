"""Process-wide runtime for the entities module: settings and injectable HTTP transports.

Tests call ``configure`` with ``httpx2.MockTransport`` instances and temp directories; production
code never calls it, so ``get`` builds a default from ``Settings()`` (reads ``.env``).
"""

from dataclasses import dataclass, field
from pathlib import Path

import httpx2
from pydantic import SecretStr

from agent_retrieval.config import Settings


@dataclass
class Runtime:
    settings: Settings
    gliner_transport: httpx2.BaseTransport | None = None
    llm_transport: httpx2.BaseTransport | None = None
    api_key: SecretStr | None = None  # tests inject a sentinel; production uses load_secret
    schema_dirs: list[Path] = field(default_factory=list)  # searched before the packaged dir

    @property
    def entities_dir(self) -> Path:
        return self.settings.effective_entities_dir

    @property
    def llm_cache_dir(self) -> Path:
        return self.settings.effective_cache_dir / "entities" / "llm"


_current: Runtime | None = None


def configure(rt: Runtime) -> None:
    global _current
    _current = rt


def reset() -> None:
    global _current
    _current = None


def get() -> Runtime:
    global _current
    if _current is None:
        _current = Runtime(settings=Settings())
    return _current
