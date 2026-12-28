"""The engine half of the model layer — :class:`ReactorCore`.

The machinery a model author never touches: the model's own thread and asyncio
loop, its media buffers, the inbound queue, and the outbound slots.
``ReactorCore`` owns the *how*; :class:`ReactorApp` supplies the *what* —
handler semantics — by overriding the loop hooks. Everything that reaches the
model from the outside arrives through a handful of thread-safe entrypoints,
which is what keeps the bridge above it thin.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, ClassVar, TypeVar, cast, get_type_hints

import numpy.typing as npt

from reactor_runtime.core.local_file import LocalFile, OwnedLocalFile, adopt_files, discard_files
from reactor_runtime.core.model import Command, ReactorEvent
from reactor_runtime.core.service import StepResultsConfig
from reactor_runtime.core.values import (
    CommandFailure,
    CompletedStep,
    ConnId,
    InputFrame,
    MediaBundle,
    MediaChunk,
    RequestedStep,
    StepRefusal,
    TrackData,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.input_buffer import InputBuffer
from reactor_runtime.interface.internal.subclass_guard import refuse_replaced_private_names
from reactor_runtime.interface.tracks import MediaInput, Metadata, Output
from reactor_runtime.interface.tracks.output import all_output_tracks, encode_metadata

if TYPE_CHECKING:
    # The app package imports this module, so the step type is named for the
    # checker only; nothing here builds one.
    from reactor_runtime.interface.app.step_completed import StepCompleted

logger = logging.getLogger(__name__)

RequestId = str
"""A client-originated request id, carried end-to-end so a reply can correlate."""

_Holder = TypeVar("_Holder")

STEP_SESSION: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "reactor_step_session", default=None
)
"""The session the step being emitted began in, set by the step loop around its emit.

A step reports the session it began in, and its media is stamped with the
same number, so both count toward one session even when the session changes
while the step emits. An emit made outside a step leaves it unset and is
stamped with the session the model is in when it emits.
"""

RUNNING_MODEL: contextvars.ContextVar[ReactorCore | None] = contextvars.ContextVar(
    "reactor_running_model", default=None
)
"""The model whose loop the code runs on, set for the life of the loop.

A task and an ``asyncio.to_thread()`` call the model starts see it too. It is how
a model's code reaches the runtime without holding its own model.
"""

CURRENT_SESSION: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "reactor_current_session", default=None
)
"""The session the running code works for, set by each loop that runs the model's hooks.

A task and an ``asyncio.to_thread()`` call a hook starts keep the number of the
session it ran in, also when they outlive it, so what they save cannot land in the
next one. It is unset in a ``run()`` the author wrote, which serves every session.
"""

BroadcastSink = Callable[[ModelMessage], None]

AddressedSink = Callable[[ConnId, "ModelMessage | CommandFailure | None", RequestId | None], None]
"""Delivers a reply to one connection, correlated by its request id.

A :class:`ModelMessage` is the handler's typed answer. A :class:`CommandFailure`
is the reason it could not produce one. A ``None`` message is the bodyless
acknowledgement of a command whose handler completed without returning one. All
three resolve the client's awaited command, so it never waits on a reply that
does not come.
"""

MediaSink = Callable[[MediaChunk], None]
"""Receives each finished media chunk the model emits, unpaced, on the model thread."""

StepSink = Callable[[CompletedStep], None]
"""Receives each step the model reports finished, on the model thread."""

FrameTimingSink = Callable[[ConnId, int, str, str, float], None]
"""Receives one frame's time in one stage that only the model sees, on the model thread.

The arguments are the connection that sent the frame, the session of the step
that read it (counted as the model counts session starts, so a report that
lands after its session ended can be told apart), the track, the stage and
the milliseconds: ``input_wait``, the frame's wait in the model's input
buffer until a step read it. It goes to that connection only, since frames
from several connections share one input buffer.
"""

CommandTimingSink = Callable[[ConnId, int, "CommandTimes"], None]
"""Receives when a command reached each point on its way to and through its handler.

The arguments are the connection that sent the command, the session it ran
in (counted as the model counts session starts, so a report that lands after
its session ended can be told apart), and the times themselves. Called on the
model thread.
"""

FailureSink = Callable[[BaseException], None]
"""Receives the exception that ended :meth:`ReactorCore.run`, on the model thread."""

SessionDoneSink = Callable[[], None]
"""Told that the model is done with the session that ended, on the model thread."""

StepRefusalSink = Callable[[StepRefusal], None]
"""Receives each step a client requested that the model refused, on the model thread."""


@dataclass(frozen=True)
class MediaOps:
    """Operations the runtime exposes over its downstream media consumers.

    Bound alongside the sinks; the model reaches them through its
    :attr:`ReactorCore.output` handle. Like the sinks, each operation is a
    one-way call carrying only plain values, so the boundary between the
    model and the runtime stays a set of serialisable messages. Each fans
    out to every live connection and is remembered for connections that
    open later.

    Attributes:
        flush: Drop queued media, then cut playout to black, or with ``True``
            keep the last frame on screen. The second argument names the
            tracks to drop, or is ``None`` for every track.
        set_rate: Re-pace queued media at a new frames-per-second immediately.
        set_depth: Bound how many frames may queue between model and wire.
    """

    flush: Callable[[bool, frozenset[str] | None], None]
    set_rate: Callable[[float], None]
    set_depth: Callable[[int], None]


@dataclass(frozen=True)
class ArtifactOps:
    """Operations the runtime exposes over the files a model saves.

    The model reaches them through :class:`~reactor_runtime.Artifact`. They may
    be called from any thread. ``add`` and ``submit`` do disk work, so the model
    side calls them from a worker thread, and what they raise reaches the model's
    own call.

    Attributes:
        create: Reserve a path in the session of the given number, counted as the
            model counts session starts, and return the key of the new artifact.
        add: Put a file, given as its name and its contents or where it is on
            disk, in the artifact of the given key. The flag asks to move the file
            rather than copy it. The event is set once the caller no longer wants
            the file.
        open_file: Open the file of the given name for the model to write itself, in
            the given mode and with what else ``open()`` takes. The file is closed
            with the artifact.
        submit: Complete an artifact with the given metadata.
        discard: Delete an artifact that is not submitted, and return whether it
            still was one.
        end_session: Take no more artifacts of a session, and discard those it did
            not submit.
    """

    create: Callable[[int, str], str]
    add: Callable[[str, str, bytes | Path, bool, threading.Event], None]
    open_file: Callable[[str, str, str, Mapping[str, Any]], IO[Any]]
    submit: Callable[[str, dict[str, Any]], None]
    discard: Callable[[str], bool]
    end_session: Callable[[int], None]


class OutputStream:
    """The model's handle onto its outbound media stream, bound as ``self.output``.

    Emission and playout control in one place: :meth:`emit` hands a finished
    output downstream, :attr:`fps` is the live playout rate, and :meth:`flush`
    drops everything queued, or only the tracks it names, and cuts playout to
    black, or holds the last frame.

    There is no single buffer behind this handle — queued media lives
    downstream, in each connection's own pacer and transport — so every operation fans out
    to all live connections and applies to connections that join later.
    Operations invoked before the runtime binds its consumers (for example
    inside ``load()``) are remembered and applied at bind time.
    """

    def __init__(self, core: ReactorCore) -> None:
        self._core = core
        # While a family class reads what the model flushes, the tracks of each
        # flush the model asks for: None for every track.
        self._flush_record: list[frozenset[str] | None] | None = None

    @property
    def fps(self) -> float:
        """The playout rate, in frames per second.

        Reading it returns the rate unmeasured chunks are tagged with — the
        model's declared :attr:`ReactorCore.fps` until it is reassigned here.
        Assigning re-paces already-queued frames on every connection
        immediately and tags subsequent emits with the new rate. A later
        chunk emitted with a measured ``compute_time`` supersedes it, so this
        is the between-emits control rather than a pin — on a pipeline that
        declares no ``fps`` (driven with measured throughput every yield)
        the assignment lasts one chunk.
        """
        return float(self._core.fps)

    @fps.setter
    def fps(self, fps: float) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self._core.fps = fps
        ops = self._core._media_ops
        if ops is not None:
            ops.set_rate(float(fps))

    async def emit(
        self,
        output: Output,
        *,
        compute_time: float | None = None,
        drop: bool = False,
    ) -> None:
        """Hand a finished output downstream as a media chunk.

        Converts the typed *output* into a neutral bundle and hands it to the
        bound media sink as a :class:`MediaChunk`, tagged with the rate its
        frames should play out at: the measured throughput when *compute_time*
        is given, else :attr:`fps`.

        By default this call waits while a downstream consumer's bounded
        queue is full, throttling a producer that outruns the playout rate.
        The wait runs on a worker thread, so the model loop keeps dispatching
        commands and lifecycle events. Pass ``drop=True`` for a producer that
        prefers skipping frames to waiting — the overflow is discarded
        downstream and this call returns as soon as the chunk is handed over.

        Args:
            output: The produced output, one payload per declared track.
            compute_time: Wall-clock seconds spent producing it, if measured.
            drop: Discard overflow downstream instead of waiting for room.
        """
        await self._emit_bundle(self._core._to_bundle(output), compute_time=compute_time, drop=drop)

    async def _emit_together(
        self,
        outputs: Sequence[Output],
        *,
        compute_time: float | None = None,
        drop: bool = False,
    ) -> None:
        """Hand several outputs, each one frame of distinct tracks, downstream as one chunk.

        Their frames play on the same tick, at one rate, as if one output held
        every track; a connection's pacer then sees one stream of chunks
        rather than one per output, each overwriting the other's rate.
        """
        tracks: dict[str, TrackData] = {}
        for output in outputs:
            tracks.update(self._core._to_bundle(output).tracks)
        await self._emit_bundle(MediaBundle(tracks=tracks), compute_time=compute_time, drop=drop)

    async def _emit_bundle(
        self, bundle: MediaBundle, *, compute_time: float | None, drop: bool
    ) -> None:
        """Hand *bundle* to the bound media sink as a chunk, as :meth:`emit` does."""
        emitted_at = time.perf_counter()
        core = self._core
        n_frames = bundle.frame_count
        fps = core._playout_rate(n_frames, compute_time)
        core._last_emit_fps = fps
        if core._out_media is not None:
            session = STEP_SESSION.get()
            chunk = MediaChunk(
                bundle=bundle,
                fps=fps,
                n_frames=n_frames,
                wait=not drop,
                session=core._sessions_started if session is None else session,
                emitted_at=emitted_at,
                flushes=core._flushes,
            )
            await asyncio.to_thread(core._out_media, chunk)
        await asyncio.sleep(0)

    def flush(self, *, hold: bool = False, tracks: Collection[str] | None = None) -> None:
        """Drop queued media on every connection, then cut playout to black or hold it.

        Call it when generation resets or restarts, so nothing of the old
        content plays after the cut. Releases a producer blocked in
        :meth:`emit` and discards the rest of its chunk, and a chunk an
        :meth:`emit` started before the flush handed over, which may still be
        on its way to the connections, does not play either. The audio a
        transport holds for its wire is dropped too, so the sound stops at
        the cut. The session recording is not flushed — a playout cut is not
        an archive boundary.

        With *tracks*, only the named output tracks lose their queued media:
        the frames queued on every other track keep playing at their pace,
        and a producer blocked in :meth:`emit` carries on with the rest of its
        chunk, without the named tracks. Nothing is sent in their place: a
        named video track keeps its last frame on screen, and *hold* has no
        effect. ``flush(tracks=["main_audio"])`` stops a model's sound at once
        while the picture already queued plays on. A connection whose
        transport cannot drop single tracks drops all of its queued media
        instead, so a flushed track never plays past the cut.

        Args:
            hold: Keep the last frame on screen instead of cutting to black,
                until the next emitted frame replaces it. For a model that
                cuts what it was saying and carries on rendering, such as an
                avatar returning to idle. No effect with *tracks*.
            tracks: The names of the output tracks to flush, or ``None`` (the
                default) for every track.

        Raises:
            ValueError: *tracks* is empty, or names a track that no output of
                the model declares.
        """
        names = None if tracks is None else _flushed_tracks(tracks)
        if self._flush_record is not None:
            self._flush_record.append(names)
        ops = self._core._media_ops
        if ops is not None:
            self._core._flushes += 1
            ops.flush(hold, names)

    @contextlib.contextmanager
    def _recording_flushes(self) -> Iterator[list[frozenset[str] | None]]:
        """Record the tracks of each flush made inside the block, ``None`` for every track."""
        record: list[frozenset[str] | None] = []
        self._flush_record = record
        try:
            yield record
        finally:
            self._flush_record = None


@dataclass(frozen=True)
class CommandEnvelope:
    """A validated command plus the addressing a reply needs.

    Attributes:
        command: The validated command to dispatch.
        conn_id: The connection that sent it, when known.
        request_id: The request id to correlate a reply against, when present.
        received_at: When the command reached the runtime, on the monotonic
            clock, when known.
        submitted_at: When it was put on the model's queue, on the monotonic
            clock, when known.
        held_ms: How long it was held for the session's starting input before
            it was validated, in milliseconds.
        step_request_id: The request id of the step request that carries this
            command, when it is one of a step's state keys or commands. A
            failure of its handler then answers that step instead.
        step_entry: The entry of the step request the command came from, such
            as ``state.prompt`` or ``commands[2]``, named in that answer.
    """

    command: Command
    conn_id: ConnId | None
    request_id: RequestId | None
    received_at: float | None = None
    submitted_at: float | None = None
    held_ms: float = 0.0
    step_request_id: RequestId | None = None
    step_entry: str | None = None


@dataclass(frozen=True)
class CommandTimes:
    """When a command reached each point on its way to and through its handler.

    Every time is on the monotonic clock, in seconds.

    Attributes:
        received_at: The command reached the runtime.
        submitted_at: It was put on the model's queue, when known.
        held_ms: How long it was held for the session's starting input, in
            milliseconds, between arriving and being put on the queue.
        taken: The model loop took it off its queue.
        started: The step lock was held and its handler started.
        finished: Its handler returned and its reply or failure was written.
    """

    received_at: float
    submitted_at: float | None
    held_ms: float
    taken: float
    started: float
    finished: float


FrameSource = Callable[[], InputFrame]
"""Produces one checked input frame. Called on the model's thread, where the copy happens."""


@dataclass(frozen=True)
class StepEnvelope:
    """A client's request for one step of a stepped session, checked.

    The request's state values and commands reach the model as ordinary
    commands, posted ahead of it.

    Attributes:
        media_input: The frames to write to each input track before the
            step, by track name, in the order the client sent them. Each was
            checked when the request was admitted; it is decoded on the
            model's thread, so copying a request's media never stalls the
            runtime loop.
        conn_id: The connection that asked for the step.
        request_id: The request id every reply to the step carries.
        max_message_size: The largest message the connection took when the
            request was admitted, carried to the step's result; ``None`` when
            unknown.
        stream_generation: The opening of the connection's output streams the
            request was admitted on, carried to the step's result.
    """

    media_input: Mapping[str, tuple[FrameSource, ...]]
    conn_id: ConnId
    request_id: RequestId
    max_message_size: int | None = None
    stream_generation: int | None = None


@dataclass(frozen=True)
class PushEnvelope:
    """Input frames a client of a stepped session pushed outside any step, checked.

    Attributes:
        media_input: The frames to write to each input track, by track name,
            in the order the client sent them, at most as many as the track's
            buffer holds. Each is decoded on the model's thread, as a step
            request's are.
        conn_id: The connection that pushed them.
    """

    media_input: Mapping[str, Sequence[FrameSource]]
    conn_id: ConnId


Inbound = CommandEnvelope | StepEnvelope | PushEnvelope | ReactorEvent
"""One item of the model's inbound queue: a command, a step request, pushed frames,
or a reactor event."""


class ReactorCore:
    """The model's loop, buffers, inbound queue, and outbound slots.

    Subclassed by :class:`ReactorApp`, which fills the loop hooks with the
    dispatcher. On its own, ``ReactorCore`` accepts commands and reactor events
    onto one queue and routes media into the input buffers; nothing drains the
    queue until a subclass supplies the drain loop via :meth:`_background_coros`.

    Commands and reactor events share the queue so they keep the order they
    were posted in. A command sent after a session start reaches the model after
    that start, and a session end reaches it after the commands sent before it.
    """

    fps: float = 30.0
    """The declared playout rate, tagging unmeasured emits. Adjustable at any
    time through :attr:`OutputStream.fps` on the :attr:`output` handle."""

    buffer_size: ClassVar[int | None] = None
    """How many frames may queue between the model and each wire — the
    buffered-latency bound a model declares. ``None`` accepts the runtime
    default; a declared value must be positive (rejected at startup
    otherwise), and the bound is never applied below one emitted chunk."""

    output: OutputStream
    """The model's handle onto its outbound media stream."""

    # Set in __init__, and declared here so that a subclass naming one of them
    # in its class body is refused like any other private name of the runtime.
    _loop: asyncio.AbstractEventLoop
    _thread: threading.Thread | None
    _loop_task: asyncio.Task[None] | None
    _inbound_q: asyncio.Queue[Inbound] | None
    _queued_push: tuple[PushEnvelope, dict[str, deque[FrameSource]]] | None
    _out_broadcast: BroadcastSink | None
    _out_addressed: AddressedSink | None
    _out_media: MediaSink | None
    _out_step: StepSink | None
    _out_command_timing: CommandTimingSink | None
    _out_frame_timing: FrameTimingSink | None
    _out_step_refusal: StepRefusalSink | None
    _out_session_done: SessionDoneSink | None
    _step_results: StepResultsConfig
    _artifact_ops: ArtifactOps | None
    _sessions_started: int
    _last_emit_fps: float | None
    _media_ops: MediaOps | None
    _flushes: int
    _on_failure: FailureSink | None
    _crash: BaseException | None
    _crash_closed: bool
    _crash_lock: threading.Lock
    _input_buffers: dict[str, InputBuffer]

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Refuse a subclass that replaces a method or a private name the runtime owns.

        The runtime calls its private methods and reads its private attributes
        by name, so a subclass that defines one of them, even as an unrelated
        helper, breaks the runtime with no error of its own: a ``_fail`` helper,
        for example, stops command dispatch at the first refused command. A
        private name is one with a single leading underscore, defined or
        annotated in the body of a runtime class. Classes inside the
        ``reactor_runtime`` package, such as the applications built on
        :class:`ReactorApp`, may override the hooks meant for them.

        Raises:
            TypeError: The subclass defines ``crash``, or inherits one other than the
                runtime's (from a mixin before the runtime's base); or the subclass,
                or a class before the runtime's in its bases, defines a private
                name a runtime class defines.
        """
        super().__init_subclass__(**kwargs)
        if getattr(cls, "crash", None) is not ReactorCore.crash:
            raise TypeError(
                f"{cls.__name__}.crash: crash() is the runtime's and cannot be overridden; give "
                'the method another name, and use @event(name="crash") if clients send a '
                "command called crash"
            )
        refuse_replaced_private_names(cls)

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = None
        self._loop_task = None

        self._inbound_q = None
        # The push last put on the inbound queue, and its frames by track, until
        # the queue takes it or anything else is put behind it. Kept on the
        # model loop only.
        self._queued_push = None

        self._out_broadcast = None
        self._out_addressed = None
        self._out_media = None
        self._out_step = None
        self._out_command_timing = None
        self._out_frame_timing = None
        self._out_step_refusal = None
        self._out_session_done = None
        # How the runtime saves each finished step, as the manifest says; off
        # until the bridge binds the runtime's.
        self._step_results = StepResultsConfig()
        self._artifact_ops = None
        # How many session starts the model has received, kept by the
        # subclass's dispatcher. A step report carries it, so the runtime can
        # set apart a late report from a session that has ended.
        self._sessions_started = 0
        # The rate the last emission played at, which a step reported through
        # complete_step() is saved at.
        self._last_emit_fps = None
        self._media_ops = None
        # How many flushes the model has asked for since its outbound ops were
        # bound. Each emitted chunk carries it, so a flush cuts a chunk the
        # model emitted before it even while the chunk is on its way.
        self._flushes = 0
        self._on_failure = None
        self._crash = None
        # Set with the lifecycle's last read of _crash: a crash() after it
        # changes nothing, as its docstring says.
        self._crash_closed = False
        self._crash_lock = threading.Lock()
        self.output = OutputStream(self)

        self._input_buffers = {}
        self._wire_input_buffers()

    # -- author hooks ---------------------------------------------------------

    def load(self, config_path: Path | None) -> None:
        """Load weights and allocate resources, once, before any client connects.

        Args:
            config_path: Path to the model's config file (from ``runtime.config``
                in ``reactor.yaml``), or ``None`` when none is configured. The
                runtime does not parse it; the model reads and interprets it
                however it wants (for example ``yaml.safe_load`` the contents).
        """

    async def run(self) -> None:
        """Drive the model. Overridden by :class:`ReactorApp`."""
        raise NotImplementedError(f"{type(self).__name__} must implement run()")

    async def emit(
        self, output: Output, *, compute_time: float | None = None, drop: bool = False
    ) -> None:
        """Hand a finished output downstream — an alias of ``self.output.emit``.

        See :meth:`OutputStream.emit` for the contract. By default the call
        waits while downstream is full, throttling the model to the playout
        rate; ``drop=True`` discards the overflow instead.

        Metadata a payload carries is encoded here, on the model thread, so a
        value the wire cannot take is raised at the emit that produced it rather
        than dropped quietly further down.

        Args:
            output: The produced output, one payload per declared track. A
                payload passed as a :class:`TrackPayload` also carries the
                metadata to send with its frame.
            compute_time: Wall-clock seconds spent producing it, if measured.
            drop: Retained for source compatibility; overflow is now handled by
                each downstream consumer, so this has no effect here.

        Raises:
            ValueError: If a track's metadata cannot be sent: an audio track
                carrying any, entries that do not line up with a batch, or a
                mapping that is not JSON-serialisable.
        """
        await self.output.emit(output, compute_time=compute_time, drop=drop)

    async def send(self, message: ModelMessage) -> None:
        """Broadcast a typed message to every connected client."""
        if self._out_broadcast is not None:
            self._out_broadcast(message)

    async def complete_step(self, step: StepCompleted) -> None:
        """Report that one step is done.

        The default step loop calls this after each step that ran. A model with
        its own ``run()`` calls it each time it finishes a unit of work, for
        example a built clip. The runtime counts each report against the
        session's step limit and, when the model's manifest turns step results
        on, saves it. It also logs each report once at DEBUG as ``step
        completed``, with the step's number in the session as ``step``, its
        ``elapsed`` as ``elapsed_seconds`` when set, and its ``error`` when the
        step failed; the record shows when the process runs with
        ``REACTOR_LOG_LEVEL=DEBUG``. The output is handed over as it is, so a model must not
        change its arrays after reporting them.

        Each :class:`LocalFile` in ``step.files`` is copied before this call
        returns, on a worker thread, so the event loop keeps running while the
        call waits. The caller may remove its originals once it returns. A step
        with ``error`` set does not open its files.

        A report counts toward the session the model is in when the call is
        made. A ``run()`` whose unit of work began in a session that has since
        ended reports into the session it is in by then, so such a loop checks
        for a session change itself when that matters.

        Args:
            step: What the step produced.

        Raises:
            OSError: A local file cannot be opened or read. The step is not
                reported; report it again, with ``error`` set, to count it.
            ValueError: A local file is not a regular file, or it changed
                during the copy. The step is not reported.
        """
        session = self._sessions_started
        files = await self._take_step_files(step)
        self._report_step(step, session, files=files)

    async def _take_step_files(self, step: StepCompleted) -> dict[str, bytes | OwnedLocalFile]:
        """Return the files a step report keeps, with each local file copied into the runtime's own.

        A step with no local file needs no copy, so it stays on the loop. A
        cancelled caller does not stop a copy already running; its copies are
        discarded when it ends.
        """
        if step.error is not None:
            return {}
        if not any(isinstance(value, LocalFile) for value in step.files.values()):
            return dict(cast("Mapping[str, bytes]", step.files))
        copying = asyncio.ensure_future(asyncio.to_thread(adopt_files, step.files))
        try:
            return await asyncio.shield(copying)
        except asyncio.CancelledError:
            copying.add_done_callback(_discard_taken_files)
            raise

    def crash(self, error: BaseException) -> None:
        """End the model loop as crashed with *error*, from any thread.

        The outcome is the one a raise out of :meth:`run` has: the runtime
        logs *error*, ends the session wherever it is, idle between sessions
        included, with an error the client sees, and the process exits as a
        failure. Use it for a failure the application learns of outside a
        step, where nothing raises: a model server link lost between sessions
        is one, wired as ``ModelClient.connect(..., on_lost=self.crash)``.

        Safe to call from any thread, including the model loop's own. A call
        made before the loop starts, from :meth:`load` for one, ends the loop
        as soon as it starts. Only the first call counts, and a call made after
        the loop has stopped changes nothing. The name is the runtime's: a
        subclass that defines its own ``crash`` is refused when it is defined.

        Args:
            error: Why the model cannot go on; it becomes the session's error.
        """
        with self._crash_lock:
            if self._crash is not None or self._crash_closed:
                return
            self._crash = error
            task = self._loop_task
        if task is not None and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(task.cancel)

    def _report_step(
        self,
        step: StepCompleted,
        session: int,
        fps: float | None = None,
        stages: Mapping[str, float] | None = None,
        request: RequestedStep | None = None,
        *,
        files: Mapping[str, bytes | OwnedLocalFile],
    ) -> None:
        """Hand a step report to the bound sink, stamped with *session* and its playout rate.

        *fps* is the rate the step's media was emitted at. Without it, the
        report carries the rate of the last emission, or :attr:`fps` before
        any. *stages* is the time the step spent in each of its frame stages,
        in milliseconds, when the step loop timed them. *request* is the client
        request the step answers, in a stepped session. *files* are the step's
        files as :meth:`_take_step_files` returned them; the sink owns them
        from here, and they are discarded when no sink is bound.
        """
        if self._out_step is None:
            discard_files(files)
            return
        try:
            bundle = self._to_bundle(step.output) if step.output is not None else None
            data = step.data
            assert data is None or isinstance(data, bytes), (
                "StepCompleted encodes its data when built"
            )
            if fps is None:
                fps = self._last_emit_fps if self._last_emit_fps is not None else float(self.fps)
            self._out_step(
                CompletedStep(
                    bundle=bundle,
                    files=dict(files),
                    error=step.error,
                    elapsed=step.elapsed,
                    data=data,
                    session=session,
                    fps=fps,
                    stages=dict(stages or {}),
                    request=request,
                )
            )
        except BaseException:
            discard_files(files)
            raise

    def _playout_rate(self, n_frames: int, compute_time: float | None) -> float:
        """Return the rate *n_frames* play at: their measured throughput, else :attr:`fps`."""
        if compute_time is not None and compute_time > 0:
            return n_frames / compute_time
        return float(self.fps)

    # -- outbound binding (called once by the bridge) -------------------------

    def _bind_timing(
        self,
        *,
        command_timing: CommandTimingSink | None = None,
        frame_timing: FrameTimingSink | None = None,
    ) -> None:
        """Bind the runtime's timing sinks. Called once by the bridge, beside :meth:`bind_output`.

        Kept apart from :meth:`bind_output`, which a model may override with
        the signature it was written against: a new sink here does not break
        that override.
        """
        self._out_command_timing = command_timing
        self._out_frame_timing = frame_timing

    def _bind_step_refusal(self, step_refusal: StepRefusalSink | None) -> None:
        """Bind the sink for refused step requests. Called once by the bridge.

        Kept apart from :meth:`bind_output` for the reason :meth:`_bind_timing`
        is: a model's override of that keeps working.
        """
        self._out_step_refusal = step_refusal

    def _bind_session_done(self, session_done: SessionDoneSink | None) -> None:
        """Bind the sink told when the model is done with a session. Called once by the bridge."""
        self._out_session_done = session_done

    def _has_crashed(self) -> bool:
        """Return whether :meth:`crash` was called, though the loop can still be unwinding."""
        with self._crash_lock:
            return self._crash is not None

    def _report_session_done(self) -> None:
        """Tell the runtime that no hook of the session that ended is still running."""
        if self._out_session_done is not None:
            self._out_session_done()

    def _bind_step_results(self, config: StepResultsConfig) -> None:
        """Bind how the runtime saves each finished step. Called once by the bridge.

        A model reads it to skip work for files the runtime would not keep,
        and to encode the ones it keeps with the manifest's codec settings.
        Until it is called, step results are off.
        """
        self._step_results = config

    def _enter_session(self) -> int:
        """Return the number of the session under way, and have the calling loop work for it.

        A loop calls it each time it takes up work, so the hooks it runs, and all
        that they start, belong to that session.
        """
        CURRENT_SESSION.set(self._sessions_started)
        return self._sessions_started

    def _bind_artifacts(self, ops: ArtifactOps) -> None:
        """Bind where the model's artifacts are kept. Called once by the bridge."""
        self._artifact_ops = ops

    def bind_output(
        self,
        *,
        broadcast: BroadcastSink,
        addressed: AddressedSink,
        media: MediaSink,
        media_ops: MediaOps | None = None,
        step: StepSink | None = None,
    ) -> None:
        """Bind the outbound sinks. Called once before the loop starts.

        Pushes the playout settings declared or set before binding — the
        model's ``buffer_size`` class attribute, and a rate assigned to
        ``self.output.fps`` during ``load()`` — down to the media consumers.

        Raises:
            ValueError: If the model declares a non-positive ``buffer_size``.
                Binding runs before the loop starts, so this surfaces as a
                startup failure rather than a silently inherited default.
        """
        if self.buffer_size is not None and self.buffer_size <= 0:
            raise ValueError(f"buffer_size must be positive, got {self.buffer_size}")
        self._out_broadcast = broadcast
        self._out_addressed = addressed
        self._out_media = media
        self._media_ops = media_ops
        self._out_step = step
        if media_ops is not None:
            if self.buffer_size is not None:
                media_ops.set_depth(self.buffer_size)
            if "fps" in self.__dict__:
                media_ops.set_rate(float(self.fps))

    def bind_failure(self, callback: FailureSink) -> None:
        """Bind the sink that receives an unrecoverable crash of :meth:`run`.

        The callback fires at most once, on the model thread, after the loop's
        background tasks have been cancelled. A caller that lives on another
        loop marshals from within the callback.
        """
        self._on_failure = callback

    # -- thread-safe ingress (called by the bridge from the runtime thread) ---

    def submit_command(
        self, command: Command, conn_id: ConnId | None, request_id: RequestId | None
    ) -> None:
        """Enqueue a validated command onto the model loop."""
        self._enqueue(CommandEnvelope(command, conn_id, request_id))

    def _submit_command_at(
        self,
        command: Command,
        conn_id: ConnId | None,
        request_id: RequestId | None,
        received_at: float | None = None,
        held_ms: float = 0.0,
        *,
        step_request_id: RequestId | None = None,
        step_entry: str | None = None,
    ) -> None:
        """Enqueue a validated command with when it reached the runtime. Called by the bridge.

        *received_at* is on the monotonic clock; with it, the dispatcher
        reports how long the command waited. *held_ms* is how long it was held
        for the session's starting input before validation, which the
        dispatcher reports apart from parsing. Kept apart from
        :meth:`submit_command`, which a model may override with the signature
        it was written against: a command for such a model goes through its
        override, untimed. *step_request_id* names the step request that
        carries the command, so a failure of its handler answers that step, and
        *step_entry* the request's entry it came from.
        """
        if type(self).submit_command is not ReactorCore.submit_command:
            self.submit_command(command, conn_id, request_id)
            return
        self._enqueue(
            CommandEnvelope(
                command,
                conn_id,
                request_id,
                received_at,
                time.monotonic(),
                held_ms,
                step_request_id,
                step_entry,
            )
        )

    def submit_step(self, step: StepEnvelope) -> None:
        """Enqueue a validated step request onto the model loop.

        It takes its place in the same queue as commands, so it is handled
        after every command posted before it.
        """
        self._enqueue(step)

    def submit_push(self, push: PushEnvelope) -> None:
        """Enqueue frames a client pushed onto the model loop.

        They take their place in the same queue as commands and step requests,
        so they are written after every step posted before them has run, and
        before any step posted after them. Only each track's newest frames are
        kept, as many as its buffer holds: the buffer would evict the others.
        Frames the same connection pushes while its last push is still at the
        queue's tail join that push, within the same bound, so pushes that
        wait behind a long step hold no more than the buffers keep.
        """
        self._enqueue(
            PushEnvelope(
                media_input={
                    track: self._newest(track, frames) for track, frames in push.media_input.items()
                },
                conn_id=push.conn_id,
            )
        )

    def _newest(self, track: str, frames: Iterable[FrameSource]) -> deque[FrameSource]:
        """*frames*, but only as many of the newest as *track*'s buffer holds."""
        buffer = self._input_buffers.get(track)
        return deque(frames, maxlen=None if buffer is None else buffer.frame_bound)

    def post_reactor_event(self, event: ReactorEvent) -> None:
        """Enqueue a reactor-authoritative event onto the model loop."""
        self._enqueue(event)

    def push_media(
        self, track: str, frame: InputFrame, source: ConnId | None = None, session: int = 0
    ) -> int:
        """Route an inbound frame, pushed for *session*, into its track's buffer.

        *source* is the connection that sent it.

        Returns:
            How many buffered frames of the same session the track's bound
            evicted to make room.
        """
        if self._loop.is_closed():
            return 0
        buffer = self._input_buffers.get(track)
        if buffer is None:
            logger.debug("media for unknown input track %r", track)
            return 0
        return buffer.push(frame, source, session)

    def _enqueue(self, item: Inbound) -> None:
        """Thread-safe put onto the inbound queue.

        The queue exists from :meth:`start_thread` on, so an item posted after
        the thread is spawned but before its loop runs waits on the loop and
        is delivered, in order, once the loop starts. Only an item posted
        before the thread is spawned, or after the loop closed, is dropped.
        """
        queue = self._inbound_q
        if queue is None or self._loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._put, queue, item)

    def _put(self, queue: asyncio.Queue[Inbound], item: Inbound) -> None:
        """Put *item* on *queue*, on the model loop, joining a push to the one at its tail.

        A push joins the push last put when both come from the same connection
        and that push is still queued with nothing behind it, so its frames are
        written where they would have been. Each track keeps only as many of
        the newest frames as its buffer holds.
        """
        queued = self._queued_push
        if not isinstance(item, PushEnvelope):
            self._queued_push = None
        elif queued is not None and queued[0].conn_id == item.conn_id:
            held = queued[1]
            for track, frames in item.media_input.items():
                held.setdefault(track, self._newest(track, ())).extend(frames)
            return
        else:
            held = {
                track: self._newest(track, frames) for track, frames in item.media_input.items()
            }
            item = PushEnvelope(media_input=held, conn_id=item.conn_id)
            self._queued_push = (item, held)
        queue.put_nowait(item)

    def _took(self, item: Inbound) -> None:
        """Note that the inbound queue handed out *item*: no later push joins it now."""
        if self._queued_push is not None and self._queued_push[0] is item:
            self._queued_push = None

    # -- thread lifecycle (start_thread is the only thing that spawns) --------

    def start_thread(self) -> None:
        """Spawn the model thread running its own asyncio loop.

        The inbound queue is made here, before the thread runs, not on the
        thread: the runtime is ready, and posts events, as soon as this
        returns, which can be before the thread's loop starts.
        """
        self._inbound_q = asyncio.Queue()
        self._thread = threading.Thread(target=self._run, name="model", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Cancel the model loop from another thread."""
        if self._loop_task is not None and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._loop_task.cancel)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._lifecycle())
        finally:
            self._loop.close()
            # Nothing runs a hook from here on, so the runtime must not wait for
            # one. Last, so that it learns of a crash first.
            self._report_session_done()

    async def _lifecycle(self) -> None:
        """Bootstrap loop-bound state, start the drain loop, then run the model.

        A ``run()`` that raises anything but cancellation is an unrecoverable
        crash: the model loop is gone and there is nothing left to serve. So is
        a :meth:`crash` call, which cancels the loop carrying its error. The
        crash is reported through the bound failure sink once the background
        tasks are cancelled, so the owner can end the session rather than keep
        serving a dead loop. Any other cancellation is the normal stop and
        reports nothing.

        A recorded :meth:`crash` is read again once ``run()`` is over, however
        it ended, so it is reported even when ``run()`` called it and then
        returned or raised before its cancellation could land. It wins over
        anything ``run()`` raised, which is still logged. That read is the
        last: a :meth:`crash` after it changes nothing.
        """
        RUNNING_MODEL.set(self)
        # start_thread made the queue; a loop run without it makes its own.
        if self._inbound_q is None:
            self._inbound_q = asyncio.Queue()
        with self._crash_lock:
            self._loop_task = asyncio.current_task()
            crashed_early = self._crash is not None
        self._on_loop_ready()
        tasks = [asyncio.create_task(coro) for coro in self._background_coros()]
        raised: BaseException | None = None
        cancelled = False
        try:
            if not crashed_early:
                await self.run()
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            raised = exc
        finally:
            for task in tasks:
                task.cancel()
        with self._crash_lock:
            recorded = self._crash
            self._crash_closed = True
        if recorded is not None:
            when = "before its loop started" if crashed_early else "while it ran"
            logger.error("model crashed %s: %s", when, recorded)
            if raised is not None and raised is not recorded:
                logger.warning("model run() also raised", exc_info=raised)
            crash: BaseException | None = recorded
        elif raised is not None:
            logger.error("model run() crashed", exc_info=raised)
            crash = raised
        else:
            if cancelled:
                logger.info("model loop cancelled")
            crash = None
        if crash is not None and self._on_failure is not None:
            self._on_failure(crash)

    # -- subclass loop hooks --------------------------------------------------

    @classmethod
    def supports_stepped(cls) -> bool:
        """Return whether the model can serve a stepped session.

        Only a :class:`ReactorApp` that keeps its ``run()`` runs a step per
        request; an engine on its own has no step loop at all.
        """
        return False

    def _on_loop_ready(self) -> None:
        """Create loop-bound state. Overridden by subclasses."""

    def _background_coros(self) -> list[Coroutine[Any, Any, None]]:
        """Return the coroutines to run alongside ``run()``. Overridden by subclasses."""
        return []

    # -- internals ------------------------------------------------------------

    def _to_bundle(self, output: Output) -> MediaBundle:
        """Convert a typed output into a neutral media bundle."""
        tracks: dict[str, TrackData] = {}
        for name, info in type(output).__tracks__.items():
            data = getattr(output, name)
            tracks[name] = TrackData(
                info=info,
                data=data,
                metadata=_encode_metadata(info, data, output.__metadata__.get(name)),
            )
        return MediaBundle(tracks=tracks)

    def _wire_input_buffers(self) -> None:
        """Build a buffer per inbound track and bind the readable input handle."""
        holder = self._find_holder(MediaInput)
        if holder is None:
            return
        attr_name, input_cls = holder
        buffers = {name: _input_buffer(info) for name, info in input_cls.__tracks__.items()}
        self._input_buffers.update(buffers)
        setattr(self, attr_name, input_cls(**buffers))

    @classmethod
    def _find_holder(cls, base: type[_Holder]) -> tuple[str, type[_Holder]] | None:
        """Find the attribute annotated as a concrete subclass of *base*."""
        try:
            hints = get_type_hints(cls)
        except Exception:
            return None
        for attr_name, hint in hints.items():
            if isinstance(hint, type) and issubclass(hint, base) and hint is not base:
                return attr_name, hint
        return None


def _flushed_tracks(tracks: Collection[str]) -> frozenset[str]:
    """The output track names a flush names, checked."""
    if isinstance(tracks, str):
        raise ValueError(f"tracks must be a collection of track names, not the string {tracks!r}")
    names = frozenset(tracks)
    if not names:
        raise ValueError("tracks names no track: pass None to flush every track")
    unknown = sorted(names - all_output_tracks().keys())
    if unknown:
        raise ValueError(f"tracks names {unknown}, which no output declares")
    return names


def _discard_taken_files(copying: asyncio.Future[dict[str, bytes | OwnedLocalFile]]) -> None:
    """Discard the copies of a step file handoff whose caller was cancelled."""
    if not copying.cancelled() and copying.exception() is None:
        discard_files(copying.result())


def _input_buffer(info: TrackInfo) -> InputBuffer:
    """Build the buffer for one input track, bounded as the track declares."""
    if info.buffer_seconds is None:
        return InputBuffer()
    # At most one frame per millisecond of the bound, however few samples each carries.
    return InputBuffer(
        max_samples=math.ceil(info.rate * info.buffer_seconds),
        max_frames=math.ceil(info.buffer_seconds * 1000),
    )


def _encode_metadata(
    info: TrackInfo, data: npt.NDArray[Any], metadata: Metadata | list[Metadata] | None
) -> bytes | list[bytes] | None:
    """Encode one track's metadata into the bytes the transport carries.

    Args:
        info: The track the metadata was given for.
        data: The payload it accompanies, which decides how many entries fit.
        metadata: What the author attached, if anything.

    Returns:
        The encoded metadata, shaped the way *data* is: one value for a frame,
        one per frame for a batch.

    Raises:
        ValueError: If the track cannot carry metadata, the entries do not line
            up with a batch, or a mapping is not JSON-serialisable.
    """
    if metadata is None:
        return None
    if info.kind is not TrackKind.VIDEO:
        raise ValueError(f"track '{info.name}' is audio, which carries no frame metadata")
    if not isinstance(metadata, list):
        return _encode_frame_metadata(info.name, metadata)
    if data.ndim != 4:
        raise ValueError(
            f"track '{info.name}' carries one frame, so it takes one metadata value, "
            f"not a list of {len(metadata)}"
        )
    if len(metadata) != data.shape[0]:
        raise ValueError(
            f"track '{info.name}' carries {len(metadata)} metadata entries "
            f"for {data.shape[0]} frames"
        )
    return [_encode_frame_metadata(info.name, entry) for entry in metadata]


def _encode_frame_metadata(track: str, metadata: Metadata) -> bytes:
    """Encode one frame's metadata, leaving bytes the author built untouched."""
    try:
        return encode_metadata(metadata)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"track '{track}' metadata is not JSON-serialisable: {exc}") from exc
