"""Keeping the artifacts of each session on disk, :class:`ArtifactStore`.

Each artifact has a folder of its own under one root. While the model fills it
the folder has a name that ends in ``.open``, and nothing outside the store can
find it. A submit writes ``artifact.json``, which lists the files, and then
renames the folder, so an artifact is either whole or not there. After that its
files never change.

A submitted artifact is deleted 30 minutes later, whether or not its session is
still running. Its path stays taken for the rest of the session, so one path
never names two different artifacts.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import IO, Any

from reactor_runtime.artifacts.names import (
    MAX_SEGMENTS,
    RECORD_FILE,
    check_file_name,
    check_path,
    overlapping,
)
from reactor_runtime.core import ArtifactsConfig
from reactor_runtime.core.saved_files import (
    CopyCancelledError,
    FileEntry,
    Reaper,
    copy_regular_file,
    file_entry,
)
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

# How long an artifact is kept after it is submitted.
_RETENTION_SECONDS = 1800.0
# How long close() lets work under way finish. A submit copies nothing and a copy
# stops when it is told to, so it is short, and the whole runtime has 10 seconds
# to shut down.
_DRAIN_SECONDS = 2.0


@dataclass(frozen=True)
class SubmittedArtifact:
    """An artifact that is complete and can be read.

    Attributes:
        session_id: The session the model saved it in.
        path: The path the model saved it at.
        files: The names of its files, sorted, without ``artifact.json``.
    """

    session_id: str
    path: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class HeldFile:
    """A file of a submitted artifact that stays on disk until it is let go.

    Attributes:
        path: Where the file is.
        content_type: The media type to serve it with.
        release: Lets go of it. Call it once, when the file has been read: it
            deletes an artifact that aged out meanwhile, so it can do disk work.
    """

    path: Path
    content_type: str
    release: Callable[[], None]


class _State(Enum):
    OPEN = auto()
    SUBMITTING = auto()
    SUBMITTED = auto()
    # Discarded, or aged out. An aged-out artifact keeps its path taken.
    GONE = auto()


@dataclass(eq=False)
class _Artifact:
    key: str
    session: _Session
    path: str
    folder: Path
    state: _State = _State.OPEN
    # The entry of each file, by name, as artifact.json lists it.
    files: dict[str, FileEntry] = field(default_factory=dict)
    # The names of the files the model writes itself, and those it has open. Their
    # size is known, and counted, once it submits.
    written: set[str] = field(default_factory=set)
    handles: list[IO[Any]] = field(default_factory=list)
    # The bytes of its files that count against the limits.
    size: int = 0
    # How many calls need the folder to stay, whatever becomes of the artifact.
    users: int = 0
    # Set when a discard, or the end of the session, arrives during a submit. A
    # submit that fails then discards the artifact instead of leaving it open.
    abandoned: bool = False
    submitted_at: float = 0.0
    # What artifact.json holds, once it is submitted.
    record: dict[str, Any] = field(default_factory=dict)


@dataclass(eq=False)
class _Session:
    number: int
    session_id: str
    ended: bool = False
    artifacts: dict[str, _Artifact] = field(default_factory=dict)


@dataclass(eq=False)
class _Copy:
    """A file on its way into an artifact. It holds its name and its room while it is wanted."""

    artifact: _Artifact
    name: str
    size: int
    # Set by a caller that stopped waiting, and by whatever ends the artifact.
    cancelled: threading.Event


class ArtifactStore:
    """Take the files of each artifact, and keep the ones that are submitted.

    Every method may be called from any thread. :meth:`add`, :meth:`submit`,
    :meth:`discard` and :meth:`end_session` do disk work, so a caller on an event
    loop runs them on a worker thread.
    """

    def __init__(
        self,
        config: ArtifactsConfig,
        on_submitted: Callable[[SubmittedArtifact], None],
        *,
        root: Path | None = None,
    ) -> None:
        """Bind the store to its limits and the callback for a finished submit.

        Args:
            config: The manifest's artifact limits.
            on_submitted: Called once an artifact is complete, on the thread that
                submitted it, before the submit returns.
            root: Where to keep the folders. A fresh temporary directory, made
                with the first artifact, when omitted.
        """
        self._config = config
        self._on_submitted = on_submitted
        self._root = root
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._reaper = Reaper("artifacts-reaper", self._reap_expired)
        # By the number the runtime gives each session. One that ended stays only
        # as long as it has an artifact.
        self._sessions: dict[int, _Session] = {}
        self._artifacts: dict[str, _Artifact] = {}
        self._copies: set[_Copy] = set()
        # The bytes of every artifact's files, until they are off the disk.
        self._disk_used = 0
        # The adds and submits under way, which close() waits for.
        self._work_running = 0
        self._closed = False
        # Set when close() gave up waiting: the last of that work then deletes
        # what it wrote after the root was deleted.
        self._root_left = False

    @property
    def root(self) -> Path | None:
        """The directory the folders are kept in, or ``None`` before the first artifact."""
        return self._root

    def start_session(self, number: int, session_id: str) -> None:
        """Take the artifacts of a new session from here on.

        The session before it still takes artifacts until :meth:`end_session`: a
        new session can start while the model is finishing the last one. An
        earlier session that ran under the same id is forgotten, and its
        artifacts deleted, so its paths are free again.

        Args:
            number: The session's number, higher than every earlier one.
            session_id: The id the artifacts are kept and served under.
        """
        with self._lock:
            replaced = [s for s in self._sessions.values() if s.session_id == session_id]
            for session in replaced:
                del self._sessions[session.number]
            forgotten = [
                artifact
                for session in replaced
                for artifact in session.artifacts.values()
                if self._retire(artifact)
            ]
            self._sessions[number] = _Session(number, session_id)
        self._delete(forgotten)

    def end_session(self, number: int) -> None:
        """Take no more artifacts of a session, and discard those it did not submit.

        One being submitted is kept if its submit succeeds.
        """
        with self._lock:
            session = self._sessions.get(number)
            if session is None:
                return
            session.ended = True
            unfinished = [
                artifact for artifact in list(session.artifacts.values()) if self._discard(artifact)
            ]
            self._forget_if_over(session)
        self._delete(unfinished)

    def create(self, number: int, path: str) -> str:
        """Reserve *path* in a session, and return the new artifact's key.

        Args:
            number: The number of the session.
            path: The artifact's path.

        Raises:
            ValueError: *path* breaks the rules of
                :func:`~reactor_runtime.artifacts.names.check_path`, or the
                session has as many artifacts as it may.
            FileExistsError: *path* is taken, sits inside the path of another
                artifact of the session, or contains one.
            RuntimeError: No such session is running, or the runtime is shutting
                down.
        """
        check_path(path)
        key = uuid.uuid4().hex
        with self._lock:
            if self._closed:
                raise RuntimeError("the runtime is shutting down and takes no more artifacts")
            session = self._sessions.get(number)
            if session is None or session.ended:
                raise RuntimeError(f"no session is running to take artifact {path!r}")
            taken = overlapping(path, session.artifacts)
            if taken is not None:
                raise FileExistsError(f"artifact path {path!r} collides with artifact {taken!r}")
            limit = self._config.max_artifacts_per_session
            if len(session.artifacts) >= limit:
                raise ValueError(f"the session already has {limit} artifacts, as many as it may")
            folder = self._ensure_root() / f"{key}.open"
            folder.mkdir()
            artifact = _Artifact(key, session, path, folder)
            session.artifacts[path] = artifact
            self._artifacts[key] = artifact
        return key

    def add(
        self,
        key: str,
        name: str,
        source: bytes | Path,
        move: bool = False,
        cancelled: threading.Event | None = None,
    ) -> None:
        """Put one complete file in an artifact.

        Args:
            key: The artifact.
            name: The file's name in the artifact.
            source: The file's bytes, or where it is on disk.
            move: Take the file at *source* away instead of copying it. On the
                disk the store uses this takes no time, whatever the size.
            cancelled: Set by the caller when it no longer wants the file. The copy
                stops, and its name and its room are free again at once.

        Raises:
            ValueError: *name* breaks the rules of
                :func:`~reactor_runtime.artifacts.names.check_file_name`, the
                artifact would be larger than it may, or *source* is not a
                regular file, a symbolic link included, or changed meanwhile.
            FileExistsError: The artifact has a file of that name, or one that
                sits inside it or contains it.
            RuntimeError: The artifact was submitted or discarded.
            OSError: *source* cannot be read, or there is no room left for
                artifacts.
        """
        check_file_name(name)
        cancelled = cancelled or threading.Event()
        if isinstance(source, bytes):
            size = len(source)
        else:
            info = source.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("not a regular file")
            size = info.st_size
        artifact = self._artifact(key)
        # Beside the artifact's folder, so taking it in is a rename.
        incoming = artifact.folder.with_name(f"{key}.{uuid.uuid4().hex}.copy")
        with self._work(), self._copying(artifact, name, size, cancelled) as copy:
            try:
                if move and isinstance(source, Path) and self._take_in(copy, source):
                    return
                if isinstance(source, bytes):
                    incoming.write_bytes(source)
                elif copy_regular_file(source, incoming, cancelled) != size:
                    raise ValueError("the file changed while it was copied")
                self._take_in(copy, incoming)
            except CopyCancelledError:
                # An error only for a caller that still waits: something else then
                # ended the artifact, or the store.
                with self._lock:
                    self._check_open(artifact)
                return
            finally:
                incoming.unlink(missing_ok=True)
        if move and isinstance(source, Path):
            source.unlink(missing_ok=True)

    def open_file(self, key: str, name: str, mode: str, options: Mapping[str, Any]) -> IO[Any]:
        """Open a file of an artifact for the model to write itself.

        The file belongs to the artifact: whatever ends the artifact closes it, and
        nothing can come between the check that the artifact is open and the file.

        Args:
            key: The artifact.
            name: The file's name in the artifact. A name opened before can be opened
                again.
            mode: The mode, as the built-in ``open()`` takes it.
            options: What else ``open()`` takes.

        Raises:
            ValueError: *name* breaks the rules of
                :func:`~reactor_runtime.artifacts.names.check_file_name`.
            FileExistsError: The artifact has another file that *name* equals,
                sits inside, or contains.
            RuntimeError: The artifact was submitted or discarded.
            OSError: The file cannot be opened.
        """
        check_file_name(name)
        artifact = self._artifact(key)
        with self._lock:
            self._check_open(artifact)
            self._check_free(artifact, name, artifact.written - {name})
            with _place_for(artifact, name) as target:
                try:
                    file = open(target, mode, **options)  # noqa: SIM115 - closed with the artifact
                except BaseException:
                    # open() can make the file and then fail, on an encoding say.
                    if name not in artifact.written:
                        target.unlink(missing_ok=True)
                    raise
            artifact.written.add(name)
            # A model can open one file at every step, so forget those it closed.
            artifact.handles = [handle for handle in artifact.handles if not handle.closed]
            artifact.handles.append(file)
        return file

    def submit(self, key: str, metadata: dict[str, Any]) -> None:
        """Complete an artifact, so that it can be read and never changes again.

        A submit that raises leaves the artifact open, unless it was discarded in
        the meantime.

        Args:
            key: The artifact.
            metadata: What the model says about the artifact, as JSON values.

        Raises:
            TypeError: *metadata* is not a dict, or holds a value JSON has no
                form for.
            ValueError: The artifact has no files, the files the model wrote make it
                larger than it may be, or *metadata* holds a number JSON has no
                form for, such as NaN.
            RuntimeError: The artifact was submitted or discarded, one of its
                files is still being added, or the runtime is shutting down.
            OSError: The artifact cannot be written, or the files the model wrote
                take more room than there is left for artifacts.
        """
        if not isinstance(metadata, dict):
            raise TypeError(f"artifact metadata must be a dict, got {type(metadata).__name__}")
        # As artifact.json will hold it, whatever the model does to its dict next.
        metadata = json.loads(json.dumps(metadata, allow_nan=False))
        artifact = self._artifact(key)
        with self._work(), self._submitting(artifact):
            self._close_handles(artifact)
            written = {
                name: file_entry(artifact.folder / name, name)
                for name in artifact.written
                if (artifact.folder / name).is_file()
            }
            by_name = artifact.files | written
            if not by_name:
                raise ValueError(f"artifact {artifact.path!r} has no files")
            files = [by_name[name] for name in sorted(by_name)]
            now = time.time()
            record = {
                "path": artifact.path,
                "session_id": artifact.session.session_id,
                "submitted_at": _timestamp(now),
                "size": sum(entry["size"] for entry in files),
                "files": files,
                "metadata": metadata,
            }
            with self._room_for(artifact, sum(entry["size"] for entry in written.values())):
                _write_record(artifact.folder, record)
                with self._lock:
                    # A later session under the same id can have deleted the artifact.
                    if artifact.state is _State.GONE:
                        raise RuntimeError(f"artifact {artifact.path!r} was discarded")
                    artifact.folder = artifact.folder.rename(artifact.folder.with_name(key))
                    artifact.files = by_name
                    artifact.record = record
                    artifact.submitted_at = now
                    artifact.state = _State.SUBMITTED
            submitted = SubmittedArtifact(
                session_id=artifact.session.session_id,
                path=artifact.path,
                files=tuple(entry["name"] for entry in files),
            )
            try:
                self._on_submitted(submitted)
            except Exception:
                logger.exception("artifact callback failed", path=artifact.path)

    def discard(self, key: str) -> bool:
        """Delete an artifact that is not submitted, and free its path.

        Does nothing to one that is submitted or already discarded. One being
        submitted is deleted if its submit fails.

        Returns:
            Whether the artifact was open, and is deleted now.
        """
        with self._lock:
            artifact = self._artifacts.get(key)
            if artifact is None or not self._discard(artifact):
                return False
        self._delete([artifact])
        return True

    def close(self, drain_seconds: float = _DRAIN_SECONDS) -> None:
        """Take nothing more, let submits under way finish, and delete every artifact.

        Copies under way stop at once, and leave a file they were to move where it
        was. Blocks while it waits, so the runner calls it off the event loop.
        Idempotent; safe when no artifact was ever made.

        Args:
            drain_seconds: How long the work under way may keep running.
        """
        with self._idle:
            self._closed = True
            for copy in self._copies:
                copy.cancelled.set()
            if not self._idle.wait_for(lambda: self._work_running == 0, timeout=drain_seconds):
                logger.warning(
                    "shutting down with artifacts still being written", running=self._work_running
                )
                self._root_left = True
            artifacts = list(self._artifacts.values())
        self._reaper.stop()
        for artifact in artifacts:
            self._close_handles(artifact, quietly=True)
        self._remove_root()

    # -- reading -------------------------------------------------------------------

    def submitted(self, session_id: str) -> list[dict[str, Any]] | None:
        """Return what ``artifact.json`` holds for each artifact of a session.

        Args:
            session_id: The session to list.

        Returns:
            The records of the artifacts that are submitted and not aged out, in
            the order they were created, or ``None`` when no session of that id is
            known: none ran, or it ended and nothing it saved is left.
        """
        with self._lock:
            session = self._session(session_id)
            if session is None:
                return None
            return [
                artifact.record
                for artifact in session.artifacts.values()
                if artifact.state is _State.SUBMITTED
            ]

    def hold(self, session_id: str, address: str) -> HeldFile | None:
        """Find a submitted artifact's record, or one of its files, and keep it on disk.

        Args:
            session_id: The session the artifact belongs to.
            address: The artifact's path, for its ``artifact.json``, or the path
                followed by ``/`` and a file's name. No artifact's path sits inside
                another's, so an address names one thing at most.

        Returns:
            The file, for the caller to release once it is read, or ``None`` when
            nothing submitted is at *address*.
        """
        # A path and a file's name have so many segments at most. A caller writes
        # the address, so a longer one costs nothing under the lock.
        segments = address.split("/", 2 * MAX_SEGMENTS)
        if len(segments) > 2 * MAX_SEGMENTS:
            return None
        with self._lock:
            session = self._session(session_id)
            if session is None:
                return None
            for end in range(1, min(len(segments), MAX_SEGMENTS) + 1):
                artifact = session.artifacts.get("/".join(segments[:end]))
                if artifact is None or artifact.state is not _State.SUBMITTED:
                    continue
                if end == len(segments):
                    name, content_type = RECORD_FILE, "application/json"
                else:
                    entry = artifact.files.get("/".join(segments[end:]))
                    if entry is None:
                        return None
                    name, content_type = entry["name"], entry["content_type"]
                artifact.users += 1
                release = partial(self._release, artifact)
                return HeldFile(artifact.folder / name, content_type, release)
        return None

    def _session(self, session_id: str) -> _Session | None:
        """Return the session of an id. The caller holds the lock."""
        return next((s for s in self._sessions.values() if s.session_id == session_id), None)

    # -- the work under way ----------------------------------------------------------

    @contextmanager
    def _work(self) -> Iterator[None]:
        """Have :meth:`close` wait for the block, which writes under the root."""
        with self._lock:
            self._work_running += 1
        try:
            yield
        finally:
            with self._idle:
                self._work_running -= 1
                self._idle.notify_all()
                last = self._root_left and self._work_running == 0
            if last:
                self._remove_root()

    @contextmanager
    def _copying(
        self, artifact: _Artifact, name: str, size: int, cancelled: threading.Event
    ) -> Iterator[_Copy]:
        """Hold a file's name and its room in *artifact* while it is brought in."""
        copy = _Copy(artifact, name, size, cancelled)
        with self._lock:
            self._check_open(artifact)
            self._check_free(artifact, name, artifact.written)
            self._check_room(artifact, size)
            self._copies.add(copy)
        try:
            yield copy
        finally:
            with self._lock:
                self._copies.discard(copy)

    def _take_in(self, copy: _Copy, arriving: Path) -> bool:
        """Make *arriving* a file of the artifact by renaming it.

        The file is where it was or in the artifact, and never in between, so a
        shutdown or a discard at the same moment cannot lose it.

        Returns:
            ``False`` when *arriving* is on another disk, so it has to be copied.

        Raises:
            CopyCancelledError: Nobody wants the file any more.
        """
        artifact = copy.artifact
        with self._lock:
            if copy.cancelled.is_set():
                raise CopyCancelledError
            self._check_open(artifact)
            with _place_for(artifact, copy.name) as target:
                try:
                    os.rename(arriving, target)
                except OSError as error:
                    if error.errno == errno.EXDEV:
                        return False
                    raise
                # The size is what the limits were checked against.
                info = target.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size != copy.size:
                    os.rename(target, arriving)
                    raise ValueError("the file changed while it was moved")
            artifact.files[copy.name] = file_entry(target, copy.name)
            self._copies.discard(copy)
            self._count(artifact, copy.size)
        return True

    @contextmanager
    def _submitting(self, artifact: _Artifact) -> Iterator[None]:
        """Hold *artifact* closed to every other change while it is submitted."""
        with self._lock:
            self._check_open(artifact)
            for copy in self._wanted_copies():
                if copy.artifact is artifact:
                    raise RuntimeError(f"artifact file {copy.name!r} is still being added")
            artifact.state = _State.SUBMITTING
            artifact.users += 1
        try:
            yield
        finally:
            with self._lock:
                if artifact.state is _State.SUBMITTING:
                    artifact.state = _State.OPEN
                    if artifact.abandoned:
                        self._drop(artifact)
                        self._forget_if_over(artifact.session)
            self._release(artifact)

    def _release(self, artifact: _Artifact) -> None:
        """Let go of an artifact's folder, and delete it if nothing else kept it."""
        with self._lock:
            artifact.users -= 1
            last = artifact.users == 0 and artifact.state is _State.GONE
        if last:
            self._delete([artifact])

    def _close_handles(self, artifact: _Artifact, *, quietly: bool = False) -> None:
        """Close the files the model has open. *quietly* ignores what cannot be written."""
        while True:
            with self._lock:
                if not artifact.handles:
                    return
                handle = artifact.handles.pop()
            try:
                handle.close()
            except OSError:
                if not quietly:
                    raise

    # -- the state of one artifact, under the lock ---------------------------------

    def _artifact(self, key: str) -> _Artifact:
        with self._lock:
            artifact = self._artifacts.get(key)
        if artifact is None:
            raise RuntimeError("the artifact was discarded, or has aged out")
        return artifact

    def _check_open(self, artifact: _Artifact) -> None:
        """Refuse an artifact that takes no more changes. The caller holds the lock."""
        if self._closed:
            raise RuntimeError("the runtime is shutting down and takes no more artifacts")
        if artifact.state is _State.GONE:
            raise RuntimeError(f"artifact {artifact.path!r} was discarded")
        if artifact.state is _State.SUBMITTING:
            raise RuntimeError(f"artifact {artifact.path!r} is being submitted")
        if artifact.state is _State.SUBMITTED:
            raise RuntimeError(f"artifact {artifact.path!r} was already submitted")

    def _check_free(self, artifact: _Artifact, name: str, written: Iterable[str]) -> None:
        """Refuse a name that meets a file of the artifact, or one of *written*.

        The caller holds the lock.
        """
        arriving = [copy.name for copy in self._wanted_copies() if copy.artifact is artifact]
        taken = overlapping(name, (*artifact.files, *arriving, *written))
        if taken is not None:
            raise FileExistsError(f"artifact file {name!r} collides with file {taken!r}")

    def _wanted_copies(self) -> Iterator[_Copy]:
        """Yield the copies that were not cancelled. The caller holds the lock."""
        return (copy for copy in self._copies if not copy.cancelled.is_set())

    def _discard(self, artifact: _Artifact) -> bool:
        """Drop an open artifact, or one being submitted once its submit fails.

        The caller holds the lock. Returns whether the folder is to be deleted now.
        """
        if artifact.state is _State.SUBMITTING:
            artifact.abandoned = True
        return artifact.state is _State.OPEN and self._drop(artifact)

    def _drop(self, artifact: _Artifact) -> bool:
        """Retire an artifact and free its path. The caller holds the lock."""
        artifact.session.artifacts.pop(artifact.path, None)
        return self._retire(artifact)

    def _retire(self, artifact: _Artifact) -> bool:
        """Put an artifact out of reach, and return whether its folder is to be deleted now.

        The caller holds the lock, and deletes the folder once it has let go of
        it: a large one takes a while, and the lock is what a model waits on. A
        folder still in use is deleted when its last user releases it.
        """
        if artifact.state is _State.GONE:
            return False
        artifact.state = _State.GONE
        del self._artifacts[artifact.key]
        for copy in self._copies:
            if copy.artifact is artifact:
                copy.cancelled.set()
        # The artifact can stay for as long as its session, to keep its path taken.
        artifact.files = {}
        artifact.record = {}
        return artifact.users == 0

    def _forget_if_over(self, session: _Session) -> None:
        """Forget a session that ended and has no artifact left. The caller holds the lock."""
        if session.ended and all(a.state is _State.GONE for a in session.artifacts.values()):
            self._sessions.pop(session.number, None)

    # -- room on disk, under the lock ------------------------------------------------

    def _check_room(self, artifact: _Artifact, size: int) -> None:
        """Refuse *size* more bytes than the limits leave. The caller holds the lock."""
        copies = list(self._wanted_copies())
        arriving = sum(copy.size for copy in copies if copy.artifact is artifact)
        if artifact.size + arriving + size > self._config.max_artifact_bytes:
            raise ValueError(
                f"artifact {artifact.path!r} would be larger than {self._config.max_artifact_bytes}"
                " bytes, the most an artifact may hold"
            )
        if self._disk_used + sum(c.size for c in copies) + size > self._config.max_disk_bytes:
            raise OSError(
                errno.ENOSPC,
                f"artifacts would take more than {self._config.max_disk_bytes} bytes of disk",
            )

    def _count(self, artifact: _Artifact, size: int) -> None:
        """Count *size* more bytes, or fewer, against the limits. The caller holds the lock."""
        artifact.size += size
        self._disk_used += size

    @contextmanager
    def _room_for(self, artifact: _Artifact, size: int) -> Iterator[None]:
        """Count *size* more bytes against the limits, and give them back if the block raises."""
        with self._lock:
            self._check_room(artifact, size)
            self._count(artifact, size)
        try:
            yield
        except BaseException:
            with self._lock:
                self._count(artifact, -size)
            raise

    # -- where the folders are, and how long they stay --------------------------------

    def _ensure_root(self) -> Path:
        """Return the root, making it with the first artifact. The caller holds the lock."""
        if self._root is None:
            self._root = Path(tempfile.mkdtemp(prefix="reactor-artifacts-"))
        self._root.mkdir(parents=True, exist_ok=True)
        self._reaper.start()
        return self._root

    def _remove_root(self) -> None:
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)

    def _delete(self, artifacts: Iterable[_Artifact]) -> None:
        """Delete the folders of retired artifacts, and give their bytes back."""
        for artifact in artifacts:
            self._close_handles(artifact, quietly=True)
            shutil.rmtree(artifact.folder, ignore_errors=True)
            with self._lock:
                self._count(artifact, -artifact.size)

    def _reap_expired(self, now: float) -> None:
        """Delete every artifact submitted longer ago than the retention."""
        with self._lock:
            expired = [
                artifact
                for artifact in self._artifacts.values()
                if artifact.state is _State.SUBMITTED
                and now - artifact.submitted_at > _RETENTION_SECONDS
            ]
            unused = [artifact for artifact in expired if self._retire(artifact)]
            for artifact in expired:
                self._forget_if_over(artifact.session)
        self._delete(unused)
        for artifact in expired:
            logger.debug(
                "deleted an aged-out artifact",
                session_id=artifact.session.session_id,
                path=artifact.path,
            )


@contextmanager
def _place_for(artifact: _Artifact, name: str) -> Iterator[Path]:
    """Make the folders a file goes in, and remove them again if it does not end up there.

    An empty one left behind would take the name of a file to come.
    """
    target = artifact.folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        yield target
    finally:
        for folder in target.parents:
            if folder == artifact.folder:
                break
            try:
                folder.rmdir()
            except OSError:
                break


def _write_record(folder: Path, record: dict[str, Any]) -> None:
    """Write ``artifact.json`` in a folder that nothing can read yet.

    So it goes straight to its place: a file beside it, for a rename, could be one
    of the model's.
    """
    path = folder / RECORD_FILE
    try:
        path.write_bytes(json.dumps(record).encode())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _timestamp(now: float) -> str:
    """Return a Unix time as an RFC 3339 string in UTC, such as ``2026-01-31T14:03:21.512Z``."""
    text = datetime.fromtimestamp(now, UTC).isoformat(timespec="milliseconds")
    return text.replace("+00:00", "Z")
