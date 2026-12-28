"""Files a model saves for a client to fetch, :class:`Artifact`."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Literal, get_args, overload

from reactor_runtime.interface.internal.reactor_core import (
    CURRENT_SESSION,
    RUNNING_MODEL,
    ArtifactOps,
)
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

_TextMode = Literal["w", "a", "x"]
_BinaryMode = Literal["wb", "ab", "xb"]
_WRITE_MODES = (*get_args(_TextMode), *get_args(_BinaryMode))


class Artifact:
    """A set of files a model saves at a path it chooses, for a client to fetch. Experimental.

    A model makes one with :meth:`create`, adds files to it over any part of the
    session, and submits it once::

        async def process_output(self, outcome: StepOutcome) -> Output | None:
            art = Artifact.create("clips/7")
            await art.add(outcome.result.clip_path)
            await art.submit(metadata={"language": "en"})
            return outcome.to_output()

    A file the model writes piece by piece comes from :meth:`open_file`. One file
    kept open across many steps is one download for the client, where a file for
    each step is many. In an ``async with`` block, an artifact that is not
    submitted, because the block raised or forgot to, is discarded::

        async with Artifact.create("transcripts/3") as art:
            log = art.open_file("transcript.jsonl", "w")
            async for line in self.transcribe():
                log.write(line)
            await art.submit()

    Nothing can be read before :meth:`submit`. After it the artifact is complete
    and never changes, and ``GET /events`` carries an ``artifact_submitted`` fact
    with the session's id, the path and the names of the files.
    ``GET /sessions/{session_id}/artifacts`` lists the session's artifacts, and
    ``GET /sessions/{session_id}/artifacts/{path}`` returns the ``artifact.json``
    of one, with its files and metadata, or one file when its name follows the
    path. They are kept for 30 minutes, whether or not the session is still
    running.

    An artifact that is not submitted when the ``@session_ended`` hook returns is
    discarded. Submitting one inside that hook works. A runtime that shuts down
    gives the hook its grace period, and takes no more artifacts after that: every
    method that needs one then raises ``RuntimeError``.

    The path is 1 to 8 segments joined by ``/``, each of 1 to 128 letters, digits,
    ``.``, ``_`` or ``-``. It names one artifact for the whole session: a path that
    is taken, sits inside the path of another artifact, or contains one, is
    refused.

    The manifest's ``runtime.artifacts`` block sets the limits: 2 GiB for one
    artifact (``max_artifact_size``), 1000 artifacts for one session
    (``max_artifacts_per_session``), and 20 GiB for every artifact on disk
    (``max_disk_size``).

    :meth:`create` finds the running model by itself, so call it from the model's
    own code: a step hook, a command handler, a lifecycle hook, ``run()``, or a
    task or ``asyncio.to_thread()`` call one of them started. :meth:`add`,
    :meth:`submit` and :meth:`discard` do their disk work on a worker thread and are
    awaited, so ``generate()``, which is not async, cannot call them. It can write to
    a file :meth:`open_file` returned.

    An artifact belongs to the session its caller was started in. A task that
    outlives its session is refused, rather than saving into the next one. A
    ``run()`` the author wrote serves every session, so there it is the one running
    at the call.

    Experimental: this class and the files it writes may change in a minor
    release.

    Attributes:
        path: The path the artifact is saved at.
    """

    def __init__(self, path: str, key: str, ops: ArtifactOps) -> None:
        """Bind an artifact :meth:`create` reserved. A model calls :meth:`create` instead."""
        self.path = path
        self._key = key
        self._ops = ops

    @classmethod
    def create(cls, path: str) -> Artifact:
        """Reserve *path* in the running session and return an empty artifact.

        Args:
            path: Where the artifact is saved, such as ``clips/7``.

        Raises:
            ValueError: *path* breaks the rules above, or the session has as many
                artifacts as it may.
            FileExistsError: *path* is taken, sits inside the path of another
                artifact, or contains one.
            RuntimeError: The caller is not a running model, the session it was
                started in is over, or the runtime is shutting down.
        """
        model = RUNNING_MODEL.get()
        ops = model._artifact_ops if model is not None else None
        if model is None or ops is None:
            raise RuntimeError(
                "Artifact.create() finds no running model: call it from the model's hooks, "
                "command handlers or run(), or from a task they start"
            )
        session = CURRENT_SESSION.get()
        if session is None:
            session = model._sessions_started
        return cls(path, ops.create(session, path), ops)

    async def add(
        self, source: str | os.PathLike[str] | bytes, name: str | None = None, *, move: bool = False
    ) -> None:
        """Put one complete file in the artifact.

        The file is copied on a worker thread. The model's loop keeps running
        meanwhile, but a hook or a command handler that awaits this still holds
        the next step back until the copy ends. For a large file the model has no
        more use for, *move* avoids the copy.

        A call that is cancelled stops the copy, and the same name can be added
        again at once. One that is cancelled as the file goes in, after the copy, can
        still add it.

        Args:
            source: The path of a finished file, or a file's contents as bytes. A
                symbolic link is refused.
            name: The file's name in the artifact, which also sets the content
                type it is served with. It follows the rules of the artifact's
                path, so ``meta/info.json`` puts it in a folder, and
                ``artifact.json`` is reserved. By default the name of *source*;
                bytes need one.
            move: Take the file away from *source* instead of copying it. When
                both are on the same disk this takes no time, whatever the size.
                A call that raises leaves the file where it was.

        Raises:
            TypeError: *source* is neither a path nor bytes.
            ValueError: *name* breaks the rules or is missing for bytes, the
                artifact would be larger than it may, or *source* is not a regular
                file or changed during the copy.
            FileExistsError: The artifact has a file of that name, or one that
                sits inside it or contains it.
            OSError: *source* cannot be read, or there is no room left on disk for
                artifacts.
            RuntimeError: The artifact was submitted or discarded, or the runtime
                is shutting down.
        """
        contents: bytes | Path
        if isinstance(source, bytes):
            contents = source
        elif isinstance(source, str | os.PathLike):
            contents = Path(source)
            name = contents.name if name is None else name
        else:
            raise TypeError(f"an artifact file is a path or bytes, got {type(source).__name__}")
        if name is None:
            raise ValueError("an artifact file given as bytes needs a name")
        cancelled = threading.Event()
        try:
            await asyncio.to_thread(self._ops.add, self._key, name, contents, move, cancelled)
        except asyncio.CancelledError:
            # The worker thread goes on without its caller, up to the next chunk.
            cancelled.set()
            raise

    @overload
    def open_file(self, name: str, mode: _BinaryMode = "wb", **kwargs: Any) -> IO[bytes]: ...

    @overload
    def open_file(self, name: str, mode: _TextMode, **kwargs: Any) -> IO[str]: ...

    def open_file(self, name: str, mode: str = "wb", **kwargs: Any) -> IO[Any]:
        """Open a file of the artifact, for the model to write over time.

        The file is the one the built-in ``open()`` returns, so it works with any
        library that writes to a file object. It is closed with the artifact, by
        :meth:`submit`, :meth:`discard` or the session's end, when the model has not
        closed it. Its size counts toward the limits once it is submitted.

        Args:
            name: The file's name in the artifact, under the rules of :meth:`add`.
                A name opened before can be opened again, to append to it for
                example.
            mode: ``w``, ``wb``, ``a``, ``ab``, ``x`` or ``xb``, as ``open()``
                takes them.
            **kwargs: What else ``open()`` takes, such as ``encoding``.

        Raises:
            ValueError: *name* breaks the rules, or *mode* is not one of these.
            FileExistsError: The artifact has another file that *name* equals,
                sits inside, or contains, or *mode* is ``x`` or ``xb`` and the
                file exists.
            OSError: The file cannot be opened.
            RuntimeError: The artifact was submitted or discarded, or is being
                submitted, or the runtime is shutting down.
        """
        if mode not in _WRITE_MODES:
            raise ValueError(f"an artifact file opens in one of {_WRITE_MODES}, got {mode!r}")
        return self._ops.open_file(self._key, name, mode, kwargs)

    async def submit(self, metadata: dict[str, Any] | None = None) -> None:
        """Complete the artifact, so that it can be read and never changes again.

        Closes the files :meth:`open_file` returned, and returns once the artifact
        is on disk. ``GET /events`` carries its fact right after, and before the one
        of a step the model completes later. A call that raises leaves the artifact
        open: the model can correct it and submit again, or discard it. A call that
        is cancelled may still complete.

        Args:
            metadata: What to say about the artifact in its ``artifact.json``, so
                a client can choose what to download. Strings, numbers, booleans,
                ``None``, and lists and dicts of them.

        Raises:
            TypeError: *metadata* is not a dict, or holds a value that is not one
                of those.
            ValueError: The artifact has no files, the files the model wrote make it
                larger than it may be, or *metadata* holds NaN or an infinity.
            OSError: The artifact cannot be written, or there is no room left on
                disk for the files the model wrote.
            RuntimeError: The artifact was submitted or discarded, one of its files
                is still being added, or the runtime is shutting down.
        """
        await asyncio.to_thread(self._ops.submit, self._key, {} if metadata is None else metadata)

    async def discard(self) -> None:
        """Delete the artifact, close its files, and free its path.

        Does nothing to an artifact that is submitted or already discarded.
        """
        await asyncio.to_thread(self._ops.discard, self._key)

    async def __aenter__(self) -> Artifact:
        """Return the artifact, to be discarded at the end of the block unless it is submitted."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Discard the artifact unless the block submitted or discarded it."""
        discarded = await asyncio.to_thread(self._ops.discard, self._key)
        if discarded and exc_type is None:
            logger.warning("artifact was not submitted, so it was discarded", path=self.path)
