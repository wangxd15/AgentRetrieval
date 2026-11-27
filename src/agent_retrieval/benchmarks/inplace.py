"""In-place pins for small read-only datasets (WixQA, HERB): path + sha256 + size, no copy.

Same contract as the Enterprise pin (data-adapter SPEC A11): ``var/data/<dataset>/files.json``
records ``{name: {path, sha256, bytes}}`` once and never overwrites it. Later pins only verify;
``read_pinned`` hashes the bytes it returns, so the check and the use see the same bytes.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Final

from agent_retrieval.benchmarks import store
from agent_retrieval.benchmarks.errors import AdapterError

FILES_JSON: Final = "files.json"
_SHA256: Final = re.compile(r"[0-9a-f]{64}")


def _index_path(dataset: str, var_dir: Path) -> Path:
    return store.data_dir(var_dir, dataset=dataset) / FILES_JSON


def read_pin_index(dataset: str, var_dir: Path) -> dict[str, dict[str, object]] | None:
    """``{name: {path, sha256, bytes}}``, or None when nothing has been pinned yet."""
    try:
        raw = _index_path(dataset, var_dir).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        loaded: object = json.loads(raw)
    except json.JSONDecodeError:
        raise AdapterError(
            "pinned_file_changed", f"{FILES_JSON} is not valid JSON", file=FILES_JSON
        ) from None
    if not isinstance(loaded, dict):
        raise AdapterError("pinned_file_changed", f"{FILES_JSON} is not a name -> entry map")
    for name, entry in loaded.items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("sha256"), str)
            or _SHA256.fullmatch(str(entry["sha256"])) is None
            or not isinstance(entry.get("bytes"), int)
            or isinstance(entry.get("bytes"), bool)
        ):
            raise AdapterError(
                "pinned_file_changed",
                f"{FILES_JSON} entry {name!r} is not {{path, sha256, bytes}}",
                file=FILES_JSON,
            )
    return {str(k): dict(v) for k, v in loaded.items()}


def pin_in_place(
    dataset: str, files: dict[str, Path], var_dir: Path
) -> dict[str, dict[str, object]]:
    """Record ``files`` (logical name -> source path) once, or verify them against the pin.

    A missing file is ``missing_source_file``. A changed name set, path or sha256 against an
    existing pin fails; to pin another version, delete ``var/data/<dataset>/``.
    """
    for name, path in files.items():
        if not path.is_file():
            raise AdapterError("missing_source_file", f"dataset file {name} not found", file=name)
    data = {name: path.read_bytes() for name, path in files.items()}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()}
    sizes = {name: len(raw) for name, raw in data.items()}
    del data
    pinned = read_pin_index(dataset, var_dir)
    if pinned is not None:
        if set(pinned) != set(files):
            raise AdapterError(
                "pinned_file_changed",
                f"{FILES_JSON} lists a different set of files than the source directory",
                file=FILES_JSON,
            )
        for name, path in files.items():
            entry = pinned[name]
            if Path(str(entry["path"])) != path.resolve():
                raise AdapterError(
                    "pinned_file_changed",
                    f"pinned {name} came from another path; delete var/data/{dataset}/ to re-pin",
                    file=name,
                )
            if entry["sha256"] != hashes[name] or entry["bytes"] != sizes[name]:
                raise AdapterError(
                    "source_changed_since_pin",
                    f"source file {name} differs from the pinned sha256; delete "
                    f"var/data/{dataset}/ to pin the new version",
                    file=name,
                )
        return dict(pinned)
    recorded = {
        name: {"path": str(path.resolve()), "sha256": hashes[name], "bytes": sizes[name]}
        for name, path in files.items()
    }
    target = _index_path(dataset, var_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    part.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(part, target)
    return recorded


def read_pinned(dataset: str, name: str, var_dir: Path) -> tuple[bytes, str]:
    """Read one pinned file and check it against the pin. Returns (bytes, sha256)."""
    pinned = read_pin_index(dataset, var_dir)
    if pinned is None:
        raise AdapterError("not_pinned", f"{name} is not pinned; run the pin step first", file=name)
    if name not in pinned:
        raise AdapterError(
            "pinned_file_changed", f"{FILES_JSON} has no entry for {name}", file=name
        )
    entry = pinned[name]
    try:
        raw = Path(str(entry["path"])).read_bytes()
    except FileNotFoundError:
        raise AdapterError(
            "pinned_file_changed", f"pinned file {name} is missing", file=name
        ) from None
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        raise AdapterError(
            "pinned_file_changed", f"pinned file {name} differs from its pinned sha256", file=name
        )
    return raw, digest


def parse_jsonl(raw: bytes, name: str) -> list[object]:
    """Parse JSONL bytes. Splits on LF only (U+2028 inside strings must not split a record)."""
    rows: list[object] = []
    for index, line in enumerate(raw.split(b"\n")):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AdapterError(
                "invalid_text", f"{name}[{index}] is not valid UTF-8 JSON", file=name, record=index
            ) from None
    return rows
