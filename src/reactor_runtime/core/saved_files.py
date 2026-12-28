"""The parts every feature that keeps a session's files on disk shares.

A recording and a step result are each a folder under a session's id, described
by an index file, served over HTTP by content type, and deleted a fixed time
after it is finished. The rules they have in common live here, so they stay the
same for both.
"""

from __future__ import annotations

import mimetypes
import os
import re
import stat
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from reactor_runtime.log import get_logger

logger = get_logger(__name__)

# How much of a file a copy reads at a time.
_COPY_BYTES = 64 * 1024

# How often a reaper looks for folders that have aged out.
_REAP_INTERVAL_SECONDS = 30.0

# How long stopping a reaper waits for a sweep under way.
_STOP_WAIT_SECONDS = 2.0

_SESSION_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def is_session_id(value: str) -> bool:
    """Return whether *value* is a lowercase UUID, the only id a folder is named after.

    A caller chooses a session's id, so an id is checked before it is joined onto
    a root: one such as ``../weights`` would otherwise point outside it.
    """
    return _SESSION_ID_RE.fullmatch(value) is not None


def content_type_of(name: str) -> str:
    """Return the media type a kept file is served with, guessed from its name."""
    content_type, _ = mimetypes.guess_type(name)
    return content_type or "application/octet-stream"


class FileEntry(TypedDict):
    """How an index file lists one kept file."""

    name: str
    content_type: str
    size: int


def file_entry(path: Path, name: str) -> FileEntry:
    """Return the entry an index file lists a kept file with.

    Args:
        path: Where the file is on disk.
        name: The name the file is listed and served under.
    """
    return {"name": name, "content_type": content_type_of(name), "size": path.stat().st_size}


class CopyCancelledError(Exception):
    """A copy was stopped before its end, because nobody wants it any more."""


def copy_regular_file(
    source: Path, destination: Path, cancelled: threading.Event | None = None
) -> int:
    """Copy a finished file with a 64 KiB buffer, and return its size in bytes.

    Args:
        source: The file to copy. A symbolic link is refused, not followed.
        destination: Where the copy goes. A file already there is replaced.
        cancelled: Stops the copy at the next 64 KiB once it is set.

    Raises:
        CopyCancelledError: *cancelled* was set. *destination* then holds a partial
            copy, which the caller removes.
        OSError: *source* is missing, cannot be read, or is a symbolic link, or
            *destination* cannot be written.
        ValueError: *source* is not a regular file, or its size or modification
            time changed during the copy. *destination* then holds a partial
            copy, which the caller removes.
    """
    fd = os.open(source, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as reader:
        before = os.fstat(reader.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("not a regular file")
        with destination.open("wb") as writer:
            while chunk := reader.read(_COPY_BYTES):
                if cancelled is not None and cancelled.is_set():
                    raise CopyCancelledError
                writer.write(chunk)
        after = os.fstat(reader.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("the file changed while it was copied")
        return after.st_size


def write_atomically(path: Path, data: bytes) -> None:
    """Write *data* to *path* whole, so a reader never sees part of it.

    A write that fails leaves the folder as it was, a file already at *path*
    included.
    """
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class Reaper:
    """A thread that deletes what has aged out, for as long as the process keeps files.

    It outlives any one session: :meth:`start` runs once there is something to
    age out, and :meth:`stop` when the process winds down. Both may be called
    from any thread.
    """

    def __init__(self, name: str, sweep: Callable[[float], None]) -> None:
        """Prepare the thread without starting it.

        Args:
            name: The thread's name.
            sweep: Deletes everything that has aged out by the Unix time it is
                given. One that raises is logged, and runs again at the next turn.
        """
        self._name = name
        self._sweep = sweep
        self._lock = threading.Lock()
        # The running thread, and the event that ends it. Each thread has an event
        # of its own, so a start cannot revive one that a stop gave up waiting for.
        self._running: tuple[threading.Thread, threading.Event] | None = None

    def start(self) -> None:
        """Start sweeping, at once and then every 30 seconds. Does nothing while it runs."""
        with self._lock:
            if self._running is not None:
                return
            ended = threading.Event()
            thread = threading.Thread(target=self._run, args=(ended,), name=self._name, daemon=True)
            thread.start()
            self._running = thread, ended

    def stop(self) -> None:
        """Stop sweeping, waiting up to 2 seconds for a sweep under way.

        Idempotent; safe when never started.
        """
        with self._lock:
            running, self._running = self._running, None
        if running is not None:
            thread, ended = running
            ended.set()
            thread.join(timeout=_STOP_WAIT_SECONDS)

    def _run(self, ended: threading.Event) -> None:
        while not ended.is_set():
            try:
                self._sweep(time.time())
            except Exception:
                logger.exception("failed to delete aged-out files", reaper=self._name)
            ended.wait(_REAP_INTERVAL_SECONDS)
