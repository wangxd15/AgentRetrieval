"""The ``rg`` subprocess: arguments, ``--json`` parsing, and match attribution (SPEC 4.5, 2.3).

Only this module starts ``rg`` (storage-index SPEC section 1). The argument list is exactly the
one in section 4.5, and every flag is there for a measured failure mode:

* ``--no-config --no-ignore --hidden`` — a user's rg config does not leak in, and ``var/`` (which
  ``.gitignore`` ignores) is still searched.
* ``--text`` — rg silently skips a file that contains NUL when it walks a directory (PR1). Our
  files may hold NUL bytes in the body; without this flag those documents disappear.
* ``--encoding none`` — rg's BOM sniffing strips a leading U+FEFF from the file, after which every
  offset in it is 3 bytes short (PR2 controls, SPEC 8.4 AR5). The title sits at the file head.
* ``--json`` — ``absolute_offset`` is the line's byte offset and ``submatches[].start/end`` are
  byte offsets inside that line (PR1).

``--crlf``, ``-U`` and ``--sort`` are deliberately absent: ``$`` must not cross ``\\r`` (same as
Python ``re``), a match must not span a line, and ordering happens in Python (decision I7).

The file layout is section 4.5: one file per document at
``docs/<ord // 1000:04d>/<ord:08d>.txt`` holding ``title + "\\n" + text``; the body starts at file
offset ``title_bytes + 1``. Offsets are the only currency that leaves this module: a
:class:`AttributedMatch` carries field-relative byte offsets and the exact bytes of the match.

Nothing here splits text: lines are only split by rg itself. In particular ``str.splitlines`` is
never used, because it also breaks at U+2028 and U+0085 (section 8.4).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from agent_retrieval.contracts import ErrorCode, PatternExpr
from agent_retrieval.storage.generation import DOCS_DIR

Field = Literal["title", "body"]

RG_EXECUTABLE: Final = "rg"
RG_TIMEOUT_SECONDS: Final = 60  # SPEC 2.1: the only budget a pattern request has
RG_BASE_FLAGS: Final = ("--no-config", "--no-ignore", "--hidden", "--text", "--encoding", "none")

_DOC_PATH_RE: Final = re.compile(r"(?:^|/)(\d{4})/(\d{8})\.txt\Z")
# rg --json (15.1) prints compact JSON with the type tag first for begin/match/end. Begin and end
# lines carry no match, and on a pattern that hits a third of the corpus decoding them was ~35% of
# the scan's CPU (S2.A2 measurement); any other line, the one-per-run summary included, is decoded
# as before.
_NON_MATCH_PREFIXES: Final = (b'{"type":"begin"', b'{"type":"end"')


class RgFailure(Exception):
    """An ``rg`` failure; ``code`` is the ``ErrorCode`` the public function must report."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RgSubmatch:
    """One match as an absolute byte interval of a document file."""

    doc_ord: int
    start: int
    end: int
    text: bytes


@dataclass(frozen=True)
class ChunkRange:
    """One chunk's body range, relative to ``Document.text``."""

    ord: int
    start: int
    end: int


@dataclass(frozen=True)
class DocLayout:
    """What attribution needs about one document: its title size and its chunks in order."""

    ord: int
    title_bytes: int
    chunks: tuple[ChunkRange, ...]


@dataclass(frozen=True)
class AttributedMatch:
    """One match after the offset -> field -> chunk mapping (SPEC 2.3 rules 2 and 3)."""

    doc_ord: int
    chunk_ord: int
    field: Field
    start: int  # relative to the UTF-8 encoding of the title or of the text
    end: int
    text: bytes
    file_offset: int  # absolute start in the document file; the ordering key of SPEC 2.3 rule 4


@dataclass(frozen=True)
class _RunResult:
    returncode: int
    stderr: bytes


def check_pattern(pattern: str) -> None:
    """Reject patterns the route cannot serve (SPEC 2.3 rule 1 and section 6).

    An empty pattern is not an rg failure — rg reports an empty match at every position and
    exits 0 (PR3) — so it has to be refused here. A pattern holding NUL cannot travel through
    argv at all, and a ``\\n`` needs multiline matching, which this route does not do.
    """
    if pattern == "":
        raise RgFailure(ErrorCode.invalid_request, "the pattern is empty")
    if "\n" in pattern:
        raise RgFailure(
            ErrorCode.unsupported,
            "a pattern containing '\\n' needs multiline matching, which the pattern route "
            "does not support",
        )
    if "\x00" in pattern:
        raise RgFailure(ErrorCode.invalid_request, "a pattern cannot contain a NUL byte")


def match_args(atom: PatternExpr) -> list[str]:
    """The argv (after the executable) that scans every document for matches."""
    args = [*RG_BASE_FLAGS, "--json"]
    args += _pattern_args(atom)
    return [*args, DOCS_DIR]


def files_args(atom: PatternExpr) -> list[str]:
    """The argv that lists the files with at least one match (§4.5 ``doc_set``)."""
    args = [*RG_BASE_FLAGS, "-l"]
    args += _pattern_args(atom)
    return [*args, DOCS_DIR]


def _pattern_args(atom: PatternExpr) -> list[str]:
    args: list[str] = []
    if atom.mode == "literal":
        args.append("-F")
    args.append("-s" if atom.case_sensitive else "-i")
    return [*args, "-e", atom.pattern]


def classify_failure(stderr: bytes) -> ErrorCode:
    """Exit code 2: the first stderr line decides the error code (SPEC 2.3 rule 5)."""
    first = stderr.split(b"\n", 1)[0].decode("utf-8", "replace")
    if first.startswith("rg: regex parse error"):
        return ErrorCode.invalid_request
    if first.startswith("rg: the literal"):
        return ErrorCode.unsupported
    return ErrorCode.upstream_error


def ord_of_path(path_text: str) -> int:
    """The document ordinal encoded in an rg-reported path; ``internal_error`` otherwise."""
    found = _DOC_PATH_RE.search(path_text)
    if found is None:
        raise RgFailure(
            ErrorCode.internal_error,
            f"rg reported {path_text!r}, which is not a document file of this generation",
        )
    shard, ordinal = found.group(1), int(found.group(2))
    if shard != f"{ordinal // 1000:04d}":
        raise RgFailure(
            ErrorCode.internal_error,
            f"rg reported {path_text!r}, which is not at its shard's path",
        )
    return ordinal


def parse_message(raw: bytes) -> list[RgSubmatch]:
    """The submatches of one ``rg --json`` line; every other message type yields nothing.

    ``lines`` is normally ``{"text": ...}``; rg switches to ``{"bytes": <base64>}`` for a line
    that is not valid UTF-8 (PR1), so the parser tolerates both. The match bytes are sliced out
    of the line's own bytes rather than taken from ``submatch.match``, so they are exactly what
    the file holds.
    """
    if raw.startswith(_NON_MATCH_PREFIXES):
        return []
    try:
        message = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise RgFailure(
            ErrorCode.upstream_error, f"rg emitted a line that is not JSON: {exc}"
        ) from exc
    if not isinstance(message, dict) or message.get("type") != "match":
        return []
    try:
        data = message["data"]
        doc_ord = ord_of_path(_path_text(data["path"]))
        line = _line_bytes(data["lines"])
        base = int(data["absolute_offset"])
        found: list[RgSubmatch] = []
        for submatch in data["submatches"]:
            start, end = int(submatch["start"]), int(submatch["end"])
            text = line[start:end]
            if len(text) != end - start:
                raise RgFailure(
                    ErrorCode.internal_error,
                    f"rg reported bytes [{start}, {end}) of a {len(line)}-byte line",
                )
            found.append(RgSubmatch(doc_ord, base + start, base + end, text))
    except (KeyError, TypeError, ValueError) as exc:
        raise RgFailure(ErrorCode.upstream_error, f"unexpected rg --json message: {exc!r}") from exc
    return found


def _path_text(path: object) -> str:
    if isinstance(path, dict):
        text = path.get("text")
        if isinstance(text, str):
            return text
    raise RgFailure(ErrorCode.internal_error, f"rg reported a path without text: {path!r}")


def _line_bytes(lines: object) -> bytes:
    if isinstance(lines, dict):
        text = lines.get("text")
        if isinstance(text, str):
            return text.encode("utf-8")
        encoded = lines.get("bytes")
        if isinstance(encoded, str):
            try:
                return base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise RgFailure(
                    ErrorCode.upstream_error, "rg's base64 line does not decode"
                ) from exc
    raise RgFailure(ErrorCode.upstream_error, "rg reported a line without text or bytes")


def classify_span(doc_ord: int, title_bytes: int, start: int, end: int) -> tuple[Field, int, int]:
    """The field of a file interval and its field-relative offsets (SPEC 2.3 rule 2).

    The file is ``title + "\\n" + text``, so bytes in ``[0, title_bytes)`` are the title and
    bytes from ``title_bytes + 1`` on are the body. rg never matches across the separator (no
    multiline), so a match either ends inside the title or starts after the separator; anything
    else is a defect and reported as ``internal_error``.
    """
    body_origin = title_bytes + 1
    if end <= title_bytes:
        return "title", start, end
    if start >= body_origin:
        return "body", start - body_origin, end - body_origin
    raise RgFailure(
        ErrorCode.internal_error,
        f"match [{start}, {end}) of document {doc_ord} straddles the title/body separator",
    )


def attribute(span: RgSubmatch, layout: DocLayout) -> AttributedMatch:
    """Map a file interval to its field and its chunk (SPEC 2.3 rules 2 and 3)."""
    field, start, end = classify_span(layout.ord, layout.title_bytes, span.start, span.end)
    return AttributedMatch(
        doc_ord=layout.ord,
        chunk_ord=_chunk_for(layout, field, start),
        field=field,
        start=start,
        end=end,
        text=span.text,
        file_offset=span.start,
    )


def _chunk_for(layout: DocLayout, field: Field, start: int) -> int:
    """The chunk a match belongs to: title -> first chunk; body -> containment, gap, fallback.

    In an overlap the earlier chunk wins (chunking SPEC 4.3 rule 6: it is the sentence's own
    chunk), so the chunks are scanned in ``chunk_order`` and the first container is taken. A
    start that falls in a gap belongs to the last chunk starting before it, and a start before
    every chunk to the first chunk (decision I6: every match belongs to exactly one chunk).
    """
    chunks = layout.chunks
    if not chunks:
        raise RgFailure(ErrorCode.internal_error, f"document {layout.ord} has no chunks")
    if field == "title":
        return chunks[0].ord
    for chunk in chunks:
        if chunk.start <= start < chunk.end:
            return chunk.ord
    preceding: ChunkRange | None = None
    for chunk in chunks:
        if chunk.start <= start and (preceding is None or chunk.start > preceding.start):
            preceding = chunk
    return chunks[0].ord if preceding is None else preceding.ord


def scan_spans(
    generation_dir: Path, atom: PatternExpr, consume: Callable[[RgSubmatch], None]
) -> None:
    """Stream every match of the generation to ``consume`` as a file interval, unattributed.

    Files arrive in no fixed order. rg prints one file's matches together in practice, which lets
    the condition engine (S2) fold a document as soon as it ends; its result does not depend on
    that (a document seen twice is folded twice and the two results are OR-ed). Nothing is
    accumulated here, so a pattern with millions of matches costs no memory.
    """
    check_pattern(atom.pattern)
    if not (generation_dir / DOCS_DIR).is_dir():
        return  # a generation with no documents has no docs/ directory at all

    def on_line(line: bytes) -> None:
        for span in parse_message(line):
            consume(span)

    run = _run(match_args(atom), cwd=generation_dir, consume=on_line)
    _check_exit(run, "scan")


def scan(
    generation_dir: Path,
    atom: PatternExpr,
    layout_for: Callable[[int], DocLayout],
) -> list[AttributedMatch]:
    """Every match in the generation, attributed; ``layout_for`` loads a document's layout."""
    submatches: list[RgSubmatch] = []
    scan_spans(generation_dir, atom, submatches.append)
    return [attribute(span, layout_for(span.doc_ord)) for span in submatches]


def doc_set(generation_dir: Path, atom: PatternExpr) -> frozenset[int]:
    """The ordinals of the documents with at least one match, title included (§4.5).

    ``rg -l`` lists a file once and keeps going; title and body share the file, so a title hit
    counts as a document hit without a second scan.
    """
    check_pattern(atom.pattern)
    if not (generation_dir / DOCS_DIR).is_dir():
        return frozenset()
    found: set[int] = set()

    def consume(line: bytes) -> None:
        found.add(ord_of_path(line.decode("utf-8", "strict").rstrip("\n")))

    run = _run(files_args(atom), cwd=generation_dir, consume=consume)
    _check_exit(run, "list")
    return frozenset(found)


def combine(
    include: Sequence[frozenset[int]],
    exclude: Sequence[frozenset[int]],
    universe: frozenset[int] | None,
) -> frozenset[int]:
    """``(intersection of include, or universe when include is empty) minus union of exclude``.

    A pure NOT (no include) needs the universe it subtracts from: with ``None`` the result is
    undefined and raises ``ValueError`` (SPEC 4.5, ``docs/04`` section 2.4).
    """
    if not include:
        if universe is None:
            raise ValueError(
                "a pure NOT needs an explicit universe (the corpus's document ordinals)"
            )
        base = universe
    else:
        base = include[0]
        for part in include[1:]:
            base = base & part
    for part in exclude:
        base = base - part
    return base


def _check_exit(run: _RunResult, what: str) -> None:
    """0 matched, 1 matched nothing (both normal), 2 inspected on stderr (SPEC 2.3 rule 5)."""
    if run.returncode in (0, 1):
        return
    code = classify_failure(run.stderr)
    raise RgFailure(code, f"rg {what} failed (exit {run.returncode}): {_first_line(run.stderr)}")


def _first_line(stderr: bytes) -> str:
    return stderr.split(b"\n", 1)[0].decode("utf-8", "replace")[:500]


def _run(args: Sequence[str], *, cwd: Path, consume: Callable[[bytes], None]) -> _RunResult:
    """Run rg in ``cwd``, hand each stdout line to ``consume``, return the exit status.

    stdout is consumed line by line so a 200 KB line costs one object, not one buffered stream.
    stderr goes to a temporary file rather than a pipe: a full pipe would block rg while this
    thread waits on stdout. A watchdog kills the child after ``RG_TIMEOUT_SECONDS`` so a hung
    scan becomes ``timeout`` instead of an eternal read.

    The child starts its own session and is killed with the whole process group
    (``start_new_session=True`` + ``os.killpg``). Killing only the direct child leaves a
    wrapper's grandchild alive holding the stdout pipe, and the read here would then still
    block until that grandchild exits (decision I14).
    """
    executable = shutil.which(RG_EXECUTABLE)
    if executable is None:
        raise RgFailure(ErrorCode.upstream_error, f"`{RG_EXECUTABLE}` is not on PATH")
    timed_out = threading.Event()
    with tempfile.TemporaryFile() as stderr_file:
        try:
            process = subprocess.Popen(
                [executable, *args],
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                start_new_session=True,
            )
        except (OSError, ValueError) as exc:
            raise RgFailure(
                ErrorCode.upstream_error, f"could not start rg: {type(exc).__name__}: {exc}"
            ) from exc
        timer = threading.Timer(RG_TIMEOUT_SECONDS, _kill_group, (process, timed_out))
        timer.daemon = True
        timer.start()
        returncode = -1  # a consume() failure leaves the child killed and this loop unfinished
        try:
            assert process.stdout is not None
            for line in process.stdout:
                if line.strip():
                    consume(line)
            returncode = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                _kill_group(process, timed_out=None)
                process.wait()
            stderr_file.seek(0)
            stderr = stderr_file.read()
    if timed_out.is_set() and returncode < 0:
        raise RgFailure(
            ErrorCode.timeout,
            f"rg did not finish within RG_TIMEOUT_SECONDS={RG_TIMEOUT_SECONDS}",
        )
    return _RunResult(returncode, stderr)


def _kill_group(process: subprocess.Popen[bytes], timed_out: threading.Event | None) -> None:
    """SIGKILL the child's whole session, then reap it. ``timed_out`` records who asked."""
    if timed_out is not None:
        timed_out.set()
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # Already gone, or the group was reaped with the child; process.kill is the fallback.
        with contextlib.suppress(ProcessLookupError):
            process.kill()


__all__ = [
    "RG_BASE_FLAGS",
    "RG_EXECUTABLE",
    "RG_TIMEOUT_SECONDS",
    "AttributedMatch",
    "ChunkRange",
    "DocLayout",
    "Field",
    "RgFailure",
    "RgSubmatch",
    "attribute",
    "check_pattern",
    "classify_failure",
    "classify_span",
    "combine",
    "doc_set",
    "files_args",
    "match_args",
    "ord_of_path",
    "parse_message",
    "scan",
    "scan_spans",
]
