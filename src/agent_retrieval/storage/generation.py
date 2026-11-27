"""Generation directories, ``meta.json``, and the ``current`` symlink (storage SPEC section 4.2).

A generation is written in place under ``$AR_VAR_DIR/indexes/<corpus_id>/<generation>/``. It is
born ``building``, becomes ``ready`` only after the build has verified itself, and is made
"current" by an atomic ``current`` symlink swap done by :meth:`IndexStore.publish`. Readers see
the complete old or the complete new generation, never a half-built one.

Generation names are opaque to callers: ``g-<UTC stamp>-<4 hex>``. The random suffix keeps two
builds that start within the same second from colliding (I4).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from agent_retrieval.config import Settings
from agent_retrieval.contracts import Envelope, ErrorCode, IndexRef, IndexStatus, JsonScalar
from agent_retrieval.storage.analyzer import UnknownAnalyzerVersion, get_analyzer

GENERATION_PATTERN: Final = r"g-\d{8}T\d{6}Z-[0-9a-f]{4}"
GENERATION_RE: Final = re.compile(GENERATION_PATTERN)

META_NAME: Final = "meta.json"
SIDECAR_NAME: Final = "sidecar.sqlite"
ZVEC_DIR: Final = "zvec"
DOCS_DIR: Final = "docs"
CURRENT_NAME: Final = "current"
CURRENT_TMP_NAME: Final = "current.tmp"


def document_path(generation_dir: Path, doc_ord: int) -> Path:
    """``docs/<ord // 1000:04d>/<ord:08d>.txt`` under a generation (SPEC section 4.5).

    Defined once here because three modules need it: the writer (``build``), the ripgrep route
    (``rg_adapter``) and the reader (``read``). A generation's layout must not be restated by
    each of its consumers.
    """
    return generation_dir / DOCS_DIR / f"{doc_ord // 1000:04d}" / f"{doc_ord:08d}.txt"


BUILD_STATS_KEY: Final = "build_stats"
ANALYZER_CONFIG_KEY: Final = "analyzer_config"
ZVEC_VERSION_KEY: Final = "zvec_version"

# S2.A1 (SPEC section 4.2). Format 2 = Zvec ``chunk_ord`` field, sidecar ``doc_meta`` / ``window`` /
# ``chunk_window`` tables and the ``tf_term`` index. A ``meta.json`` without the key is format 1.
STORAGE_FORMAT_KEY: Final = "storage_format"
WINDOW_RECIPE_KEY: Final = "window_recipe"
STORAGE_FORMAT: Final = 2
DEFAULT_WINDOW_RECIPE: Final = "windows-v1"


def storage_format(meta: Mapping[str, object]) -> int:
    """The layout version of a generation's ``meta.json``; a missing key means format 1."""
    value = meta.get(STORAGE_FORMAT_KEY)
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"meta.json {STORAGE_FORMAT_KEY} must be a positive integer: {value!r}")
    return value


# The IndexRef keys stored in meta.json; everything else there is build-local metadata.
_REF_FIELDS: Final = (
    "corpus_id",
    "generation",
    "status",
    "analyzer_version",
    "chunk_recipe",
    "doc_count",
    "chunk_count",
    "coverage",
    "created_at",
)

# One writer per corpus within a process; publishing is a directory-level operation, so the two
# symlink steps below must not interleave on the shared ``current.tmp`` name.
_PUBLISH_LOCK: Final = threading.Lock()


def _utc_stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def new_generation(now: datetime | None = None, suffix: str | None = None) -> str:
    """``g-<UTC timestamp>-<4 hex>``; ``suffix`` exists for deterministic tests."""
    moment = datetime.now(UTC) if now is None else now
    tail = secrets.token_hex(2) if suffix is None else suffix
    if not re.fullmatch(r"[0-9a-f]{4}", tail):
        raise ValueError(f"generation suffix must be 4 lowercase hex digits, got {tail!r}")
    return f"g-{_utc_stamp(moment)}-{tail}"


def default_root() -> Path:
    """``$AR_VAR_DIR`` from the settings; tests pass ``tmp_path`` instead."""
    return Settings().var_dir


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Temp file in the same directory, ``fsync``, ``os.replace``, then ``fsync`` the directory."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)


class IndexStore:
    """Filesystem layout of one ``$AR_VAR_DIR``: ``indexes/<corpus_id>/<generation>/``.

    Public functions construct it from :func:`default_root`; tests pass ``tmp_path``. It only
    reads and writes paths and ``meta.json``; the content of a generation belongs to
    :mod:`agent_retrieval.storage.build`.
    """

    __slots__ = ("root",)

    def __init__(self, root: Path) -> None:
        self.root = root

    # ---- paths ---------------------------------------------------------------------------
    def corpus_dir(self, corpus_id: str) -> Path:
        return self.root / "indexes" / corpus_id

    def generation_dir(self, corpus_id: str, generation: str) -> Path:
        return self.corpus_dir(corpus_id) / generation

    def current_link(self, corpus_id: str) -> Path:
        return self.corpus_dir(corpus_id) / CURRENT_NAME

    # ---- meta ----------------------------------------------------------------------------
    def create_generation(self, corpus_id: str, *, now: datetime | None = None) -> tuple[str, Path]:
        """Create ``indexes/<corpus_id>/<generation>/``; the name never repeats an existing dir."""
        parent = self.corpus_dir(corpus_id)
        parent.mkdir(parents=True, exist_ok=True)
        for _ in range(16):
            generation = new_generation(now)
            path = self.generation_dir(corpus_id, generation)
            try:
                path.mkdir()
            except FileExistsError:
                continue
            _fsync_directory(parent)
            return generation, path
        raise RuntimeError(f"could not allocate a generation name under {parent}")

    def write_meta(self, generation_dir: Path, meta: Mapping[str, object]) -> None:
        """Atomically replace ``meta.json`` (temp + fsync + rename + dir fsync)."""
        payload = json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True)
        _write_bytes_atomic(generation_dir / META_NAME, payload.encode("utf-8") + b"\n")

    def read_meta(self, generation_dir: Path) -> dict[str, object]:
        raw = json.loads((generation_dir / META_NAME).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{generation_dir / META_NAME} is not a JSON object")
        return {str(k): v for k, v in raw.items()}

    def read_index_ref(self, generation_dir: Path) -> IndexRef:
        """The ``IndexRef`` subset of ``meta.json``; the extra keys stay build-local."""
        raw = self.read_meta(generation_dir)
        return IndexRef.model_validate_json(
            json.dumps({key: raw[key] for key in _REF_FIELDS}, ensure_ascii=False)
        )

    # ---- current -------------------------------------------------------------------------
    def current_generation(self, corpus_id: str) -> str | None:
        """The generation ``current`` points at, or None when the link is absent."""
        try:
            target = os.readlink(self.current_link(corpus_id))
        except FileNotFoundError:
            return None
        except OSError:
            return None
        # ``current`` is a relative link; its target is the generation directory name.
        return Path(target).name

    def resolve(self, corpus_id: str, generation: str | None = None) -> Envelope[IndexRef]:
        """Resolve the named generation, or ``current`` when ``generation`` is None."""
        if generation is None:
            generation = self.current_generation(corpus_id)
            if generation is None:
                return Envelope.fail(
                    ErrorCode.not_ready,
                    f"corpus {corpus_id!r} has no current generation",
                    "storage.resolve",
                    details={"corpus_id": corpus_id},
                )
        elif GENERATION_RE.fullmatch(generation) is None:
            return Envelope.fail(
                ErrorCode.not_found,
                f"{generation!r} is not a generation name",
                "storage.resolve",
                details={"corpus_id": corpus_id, "generation": generation},
            )
        path = self.generation_dir(corpus_id, generation)
        if not path.is_dir():
            return Envelope.fail(
                ErrorCode.not_found,
                f"generation {generation!r} of corpus {corpus_id!r} does not exist",
                "storage.resolve",
                details={"corpus_id": corpus_id, "generation": generation},
            )
        try:
            meta = self.read_meta(path)
            raw_status = meta.get("status")
            status = IndexStatus(raw_status if isinstance(raw_status, str) else "")
        except (OSError, ValueError):
            return Envelope.fail(
                ErrorCode.not_ready,
                f"generation {generation!r} has no readable meta.json",
                "storage.resolve",
                details={"corpus_id": corpus_id, "generation": generation},
            )
        if status is not IndexStatus.ready:
            return Envelope.fail(
                ErrorCode.not_ready,
                f"generation {generation!r} is {status.value}, not ready",
                "storage.resolve",
                details={"corpus_id": corpus_id, "generation": generation},
            )
        try:
            ref = self.read_index_ref(path)
        except (OSError, ValueError, KeyError, ValidationError):
            return Envelope.fail(
                ErrorCode.not_ready,
                f"meta.json of generation {generation!r} does not parse as an IndexRef",
                "storage.resolve",
                details={"corpus_id": corpus_id, "generation": generation},
            )
        try:
            get_analyzer(ref.analyzer_version)
        except UnknownAnalyzerVersion:
            return Envelope.fail(
                ErrorCode.version_conflict,
                f"generation {generation!r} was built with analyzer "
                f"{ref.analyzer_version!r}, which this build does not implement",
                "storage.resolve",
                details={"corpus_id": corpus_id, "analyzer_version": ref.analyzer_version},
            )
        return Envelope.ok(ref)

    def publish(self, corpus_id: str, generation: str) -> Envelope[IndexRef]:
        """Point ``current`` at a ready generation: symlink ``current.tmp``, ``os.replace``."""
        path = self.generation_dir(corpus_id, generation)
        if not path.is_dir():
            return Envelope.fail(
                ErrorCode.not_found,
                f"generation {generation!r} of corpus {corpus_id!r} does not exist",
                "storage.publish",
                details={"corpus_id": corpus_id, "generation": generation},
            )
        resolved = self.resolve(corpus_id, generation)
        if resolved.status.value == "error":
            # Rewritten to the publish step so the caller sees where it failed; not_ready for
            # a building generation, version_conflict for an unknown analyzer.
            assert resolved.error is not None
            return Envelope.fail(
                resolved.error.code,
                resolved.error.message,
                "storage.publish",
                details=resolved.error.details,
            )
        assert resolved.data is not None

        parent = self.corpus_dir(corpus_id)
        link = self.current_link(corpus_id)
        tmp = parent / CURRENT_TMP_NAME
        with _PUBLISH_LOCK:
            tmp.unlink(missing_ok=True)
            os.symlink(generation, tmp)
            try:
                os.replace(tmp, link)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            _fsync_directory(parent)
        return resolved


def _store_failure(step: str, corpus_id: str, generation: str | None = None) -> Envelope[IndexRef]:
    """The settings could not produce a storage root (e.g. ``AR_VAR_DIR`` under ``/mnt/``).

    ``details["kind"] = "config"`` makes the cause machine-readable: it is the environment, not
    a defect in the caller or in this code (SPEC section 10).
    """
    details: dict[str, JsonScalar] = {"corpus_id": corpus_id, "kind": "config"}
    if generation is not None:
        details["generation"] = generation
    return Envelope.fail(
        ErrorCode.internal_error,
        "storage root is not usable; check AR_VAR_DIR (config error)",
        step,
        details=details,
    )


def publish(corpus_id: str, generation: str) -> Envelope[IndexRef]:
    """Public ``publish`` (SPEC section 2.1): switch ``current`` to a ready generation."""
    try:
        store = IndexStore(default_root())
    except Exception:  # every settings failure must stay in an Envelope
        return _store_failure("storage.publish", corpus_id, generation)
    try:
        return store.publish(corpus_id, generation)
    except OSError as exc:  # symlink/fsync failure is an I/O fault, not a code defect
        return Envelope.fail(
            ErrorCode.upstream_error,
            f"could not update the current symlink: {type(exc).__name__}: {exc}",
            "storage.publish",
            details={"corpus_id": corpus_id, "generation": generation},
        )


def resolve_index(corpus_id: str, generation: str | None = None) -> Envelope[IndexRef]:
    """Public ``resolve_index`` (SPEC section 2.1): the named or current ready generation."""
    try:
        store = IndexStore(default_root())
    except Exception:  # every settings failure must stay in an Envelope
        return _store_failure("storage.resolve", corpus_id, generation)
    try:
        return store.resolve(corpus_id, generation)
    except OSError as exc:
        return Envelope.fail(
            ErrorCode.upstream_error,
            f"could not read the generation: {type(exc).__name__}: {exc}",
            "storage.resolve",
            details={"corpus_id": corpus_id},
        )
