"""Cross-process live-run serialization (TESTING_POLICY section 4, CONTEXT_MAP section 9).

One live model-backed run at a time across all worktrees, coordinated by
``$AR_CACHE_DIR/.live.lock``. Every worktree's ``AR_CACHE_DIR`` points at the same directory, so
the lock is global; worktrees do not share an index, a cache or a var dir, and this is the only
resource they contend for.

The lock is an advisory ``flock`` on an ordinary file. Holder identity is written into the file
so a refused caller can say who holds it; the lock itself is the kernel's, not the file's contents.
"""

import fcntl
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

LOCK_NAME = ".live.lock"


class LiveLockHeld(RuntimeError):
    """Another process holds the live lock. Carries the holder's text (may be empty)."""

    def __init__(self, holder: str) -> None:
        self.holder = holder
        detail = f"held by {holder}" if holder else "held by an unidentified process"
        super().__init__(f"live lock {detail}")


@contextmanager
def live_lock(cache_dir: Path, *, holder: str) -> Generator[Path]:
    """Take ``$AR_CACHE_DIR/.live.lock`` for the duration of the block.

    ``holder`` describes the caller (``run_id`` for the runner, a test name for a probe) and is
    written into the file. Raises ``LiveLockHeld`` when the lock is busy; the caller maps that to
    exit code 75 (evaluation SPEC section 2.5). The file is created if missing and is never
    deleted, so its inode stays stable for every worktree.

    ``cache_dir`` must be on ext4: ``flock`` is unreliable on 9p, so a path under ``/mnt/`` is
    refused with ``ValueError`` before anything is opened.
    """
    resolved = Path(cache_dir).resolve()
    if resolved == Path("/mnt") or Path("/mnt") in resolved.parents:
        raise ValueError(f"AR_CACHE_DIR must not be under /mnt/ (9p): {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    path = resolved / LOCK_NAME

    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            with open(path, encoding="utf-8", errors="replace") as f:
                held_by = f.read(4096).strip()
            raise LiveLockHeld(held_by) from None
        os.ftruncate(fd, 0)
        os.write(fd, f"{holder}\n".encode())
        os.fsync(fd)
        try:
            yield path
        finally:
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
