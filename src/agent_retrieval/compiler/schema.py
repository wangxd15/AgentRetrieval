"""Schema files: GLiNER labels and patterns (``<corpus>-labels-v<n>``) and CM catalogs."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from agent_retrieval.compiler import runtime

PACKAGED_DIR: Final = Path(__file__).parent / "schemas"


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class PatternSpec:
    name: str
    type: str
    regex: re.Pattern[str]
    ns_rule: str  # from_match | constant | global | name_fallback
    ns_template: str | None
    ns_value: str | None
    key_group: int | None


@dataclass(frozen=True)
class Schema:
    schema_id: str
    sha256: str
    labels: list[str]
    threshold: float
    kinds: dict[str, str]  # type -> "name" | "identifier"
    patterns: list[PatternSpec] = field(default_factory=list)

    @property
    def types(self) -> list[str]:
        return sorted(self.kinds)


def _find(schema_id: str) -> Path:
    for d in [*runtime.get().schema_dirs, PACKAGED_DIR]:
        p = d / f"{schema_id}.json"
        if p.is_file():
            return p
    raise SchemaError(f"schema {schema_id!r} not found")


def load_schema(schema_id: str) -> Schema:
    path = _find(schema_id)
    raw = path.read_bytes()
    try:
        d: dict[str, Any] = json.loads(raw)
        kinds = {t["type"]: t["kind"] for t in d["types"]}
        pats: list[PatternSpec] = []
        for p in d.get("patterns", []):
            ns = p["namespace"]
            pats.append(
                PatternSpec(
                    name=p["name"],
                    type=p["type"],
                    regex=re.compile(p["regex"]),
                    ns_rule=ns["rule"],
                    ns_template=ns.get("template"),
                    ns_value=ns.get("value"),
                    key_group=p.get("key_group"),
                )
            )
        g = d.get("gliner", {})
        labels = list(g.get("labels", []))
        threshold = float(g.get("threshold", 0.5))
    except (ValueError, KeyError, TypeError, AttributeError, re.error) as e:
        # a malformed schema is a request error at the call site, not a crash mid-transaction
        # (JSONDecodeError is a ValueError; float() and re.compile() raise their own kinds)
        raise SchemaError(f"schema {schema_id!r} is malformed: {e}") from e
    return Schema(
        schema_id=schema_id,
        sha256=hashlib.sha256(raw).hexdigest(),
        labels=labels,
        threshold=threshold,
        kinds=kinds,
        patterns=pats,
    )


def catalog_path(corpus_id: str, schema_id: str) -> Path:
    return runtime.get().entities_dir / corpus_id / "catalogs" / f"{schema_id}.json"
