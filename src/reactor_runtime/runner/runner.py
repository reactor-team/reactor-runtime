"""The runner — one model and its session, composed.

The :class:`Runner` orchestrates a single model and the session around it. It
composes the session machinery rather than inheriting it, *is* the
:class:`~reactor_runtime.core.transport.ConnectionSink` transports push facts
through, and binds the model's outbound path back down onto its connections.
Process lifecycle lives elsewhere; the runner only owns session and model
orchestration, exposing the four :class:`~reactor_runtime.core.service.ServiceComponent`
verbs so the service can drive it.

The deliberate work is in :meth:`start`: the model class is resolved, its
contract read from the class, the model instantiated and loaded, the bridge
built and its outbound bound, and only then is the model spawned and the session
declared ready.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import importlib.metadata
import itertools
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Coroutine, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from reactor_runtime.artifacts import ArtifactStore, SubmittedArtifact
from reactor_runtime.codes import INVALID_COMMAND, STREAM_REFUSED, UNRESOLVED_UPLOAD
from reactor_runtime.core import (
    JOURNAL_EVENTS,
    ClientConnected,
    ClientDisconnected,
    ClientStatsBatch,
    CommandFailure,
    CompletedStep,
    Connection,
    ConnectionSink,
    ConnId,
    DecodedStep,
    EndReason,
    EvictionCause,
    FileUploaded,
    Health,
    HealthStatus,
    InputFrame,
    LiveKitBlockError,
    LiveKitConfig,
    MediaBundle,
    MediaChunk,
    MessageObserver,
    ReplyRoute,
    RuntimeConfig,
    RuntimeState,
    ServiceComponent,
    SessionEnded,
    SessionEvent,
    SessionStarted,
    SessionState,
    StartingInputApplied,
    TrackDirection,
    TrackKind,
    Transition,
    TransitionEvent,
    TypeSpec,
    UploadedFile,
)
from reactor_runtime.core.local_file import discard_files
from reactor_runtime.core.saved_files import is_session_id
from reactor_runtime.event_stream import EventStream
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.bridge import ModelBridge
from reactor_runtime.interface.internal.reactor_core import ArtifactOps, CommandTimes, MediaOps
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.log import clear_session_id, get_logger, set_session_id, set_state
from reactor_runtime.manifest import check_livekit_block, import_model_class, resolve_livekit
from reactor_runtime.message_gateway import InboundCommand, InboundPush, MessageGateway
from reactor_runtime.metrics import (
    UNKNOWN_COMMAND,
    CommandMetrics,
    MetricsRecorder,
    ModelMetrics,
    RuntimeMetrics,
)
from reactor_runtime.model_server.errors import ClientClosed, ModelServerLost
from reactor_runtime.protocol import Channel, Codec, ProtocolVersion, select
from reactor_runtime.recording import ClipResult, Recorder, RecorderError
from reactor_runtime.runner import client_stats, runtime_stats
from reactor_runtime.runner.client_stats import ClientStatsGate
from reactor_runtime.runner.connection_manager import ConnectionManager
from reactor_runtime.runner.offer_epochs import OfferEpochs
from reactor_runtime.runner.pushed_streams import PushedStreams
from reactor_runtime.runner.runtime_stats import ModelInput, ModelOutput
from reactor_runtime.runner.session_start import (
    Generation,
    InvalidSessionStartError,
    SessionStart,
    StartingCommand,
    parse_session_start,
)
from reactor_runtime.runner.stages import RunnerStages
from reactor_runtime.runner.state_machine import SessionStateMachine
from reactor_runtime.runner.stepped import EncodedResult, StepHost, StepRequests
from reactor_runtime.runner.system_client import SYSTEM_CONN_ID, SystemConnection
from reactor_runtime.runner.upload_resolution import declares_upload, resolve_uploads
from reactor_runtime.service import ShutdownHook, no_shutdown
from reactor_runtime.step_results import SavedStep, StepStore
from reactor_runtime.transport.router import (
    SessionNotRunningError,
    SessionTransitionError,
    UnknownSessionError,
)
from reactor_runtime.upload_store import UnknownUploadError, UploadStore
from reactor_wire.v1 import common_pb2, data_pb2

_RUNNING_STATES = frozenset({SessionState.WAITING, SessionState.STREAMING, SessionState.ORPHANED})

# The states a stale wire can land in. An offer is only admitted while a
# session runs, so a connection whose negotiation completes after the session
# moved on arrives in one of these — and must not join the registry.
_STALE_CONNECTION_STATES = frozenset(
    {SessionState.READY, SessionState.CLOSING, SessionState.TERMINATED}
)

# The lifecycle word reported for each session state. Coarser than the session
# machine on purpose: an outside observer cares whether the process is loading,
# free, occupied, or finished — not which serving sub-state the session is in.
_RUNTIME_STATES: dict[SessionState, RuntimeState] = {
    SessionState.CREATED: RuntimeState.LOADING,
    SessionState.READY: RuntimeState.AVAILABLE,
    SessionState.WAITING: RuntimeState.SERVING,
    SessionState.STREAMING: RuntimeState.SERVING,
    SessionState.ORPHANED: RuntimeState.SERVING,
    SessionState.CLOSING: RuntimeState.SERVING,
    SessionState.TERMINATED: RuntimeState.TERMINATED,
}


def _stamp_log_state(state: SessionState) -> None:
    """Bind the log's state context to *state*, at both granularities.

    Records carry the machine's own word and the coarse word the health route
    serves, so a reader can filter by whichever vocabulary the surface they are
    looking at showed them.
    """
    set_state(state.name.lower(), _RUNTIME_STATES[state].value)


def _recording_id_from(params: Mapping[str, Any]) -> str:
    """Resolve a session's recording id from its start parameters.

    A ``session_id`` in *params* is adopted as the recording id, so a caller can
    align both clips and logs with the id it knows the session by; a recording
    itself takes only a lowercase UUID (see ``Runner._start_recorder``). Absent
    one, a fresh id is minted per session so sequential recordings in a reused
    process never overwrite each other.
    """
    return str(params.get("session_id") or uuid.uuid4())


# The most characters of an error's text the journal carries. A failed load can
# raise a message tens of KB long (a strict state-dict load lists every missing
# and unexpected key), and the journal replays it to every consumer.
_ERROR_TEXT_LIMIT = 4096
_TRUNCATED = "… (truncated)"


def _same_frame(frame: InputFrame) -> InputFrame:
    """Return *frame*: the source of a stream frame the runtime already decoded."""
    return frame


def _error_text(error: BaseException) -> str:
    """Word *error* for the journal: its message, or its ``repr`` when the message is empty.

    A text longer than :data:`_ERROR_TEXT_LIMIT` characters is cut so that,
    with the marker that says so, it is exactly that long. The traceback and
    the whole message stay in the log; the journal carries the words a status
    can show.
    """
    text = str(error) or repr(error)
    if len(text) > _ERROR_TEXT_LIMIT:
        return text[: _ERROR_TEXT_LIMIT - len(_TRUNCATED)] + _TRUNCATED
    return text


def _lost_model_server(error: BaseException) -> bool:
    """Say whether *error* is, wraps, or was raised while handling a lost model server.

    The search follows ``__cause__``, ``__context__`` unless the error was
    raised ``from None``, and the members of an exception group, so a model
    that re-raises the loss under its own error still counts. A
    :class:`~reactor_runtime.model_server.ClientClosed` does not: the
    application closed its own client. Only the type counts, never the
    message.
    """
    seen: set[int] = set()
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ModelServerLost) and not isinstance(current, ClientClosed):
            return True
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None and not current.__suppress_context__:
            pending.append(current.__context__)
    return False


# How long a command or notification that references an upload waits with none of
# the upload's bytes arriving. A client references an upload over the data channel
# while its bytes are still being delivered on a separate request, so the reference
# waits for them instead of dropping the command; a transfer that keeps delivering
# is waited for until it completes, and one that never starts or stops for this
# long fails.
_UPLOAD_RESOLVE_TIMEOUT_SECONDS = 10.0


# A runtime process hosts exactly one session, so its id is fixed rather than
# minted: an all-zero UUID every client addresses. Routes still carry and
# validate the id, but this is the only value the runtime accepts.
SESSION_ID = "00000000-0000-0000-0000-000000000000"

# A standalone runtime has no cluster; it reports a constant so the client's
# session schema, which requires the field, is satisfied.
_CLUSTER = "local"
# The WebRTC transport version the descriptor names when no WebRTC router has
# registered one, as in a runner driven without the HTTP surface. A mounted
# router registers its own (``transport.webrtc.version.TRANSPORT_VERSION``),
# which the descriptor reads first, so the two cannot disagree on a server.
_WEBRTC_TRANSPORT_VERSION = "1.0"
# Client track directions are the mirror of the model's: a track the model sends
# out is one the client only receives, and one the model takes in is one the
# client only sends.
_CLIENT_DIRECTION = {"out": "recvonly", "in": "sendonly"}

# The close reason a drain sends to clients. The runtime initiates this stop,
# so the runtime words it; every other close reason arrives from the platform.
# Kept within the 64-character bound the stop route enforces on the platform's.
_DRAIN_CLOSE_REASON = "Session ended: the server is shutting down."

# The close reason a session that reached its steps sends to clients, which the
# runtime words for the same reason as the drain's.
_STEPS_CLOSE_REASON = "Session ended: the requested steps are complete."
# The most broadcast messages one saved step's result.json keeps, the latest
# ones. A model that broadcasts without reporting steps would otherwise grow
# the buffer for as long as its session runs.
_STEP_MESSAGES_LIMIT = 256

logger = get_logger(__name__)


def _server_version() -> str:
    """Return this runtime's package version, or a zero placeholder if unknown."""
    try:
        return importlib.metadata.version("reactor-runtime")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


class Runner(ServiceComponent, ConnectionSink):
    """Orchestrates one model and its session, transport- and platform-neutral.

    Composes the session state machine, the connection multiplexer, the inbound
    message gateway, and the egress journal, and builds the model bridge in
    :meth:`start`. It is the connection sink every transport reports into, and
    funnels each session transition through one listener.
    """

    name = "runner"
    # The assembly adds the transports component, so they stop after the runner (serve._assemble).
    depends_on: tuple[str, ...] = ()

    def __init__(self, cfg: RuntimeConfig, metrics: RuntimeMetrics | None = None) -> None:
        """Wire the session machinery and local components that need no model.

        The bridge is built later, in :meth:`start`, once the model class is
        known; everything here is model-independent.

        Args:
            cfg: The configuration for this runtime process.
            metrics: The registry the session instruments observe on. A runner
                built without one records on a registry of its own, so the
                instruments are always live and only the assembled process
                serves them.
        """
        self._cfg = cfg
        # The manifest's LiveKit block until the model class is imported, then
        # that block laid over the ones the class and its bases bring.
        self._livekit = cfg.livekit
        self._metrics = metrics or RuntimeMetrics(version=_server_version(), model=cfg.model_ref)
        self._sm = SessionStateMachine()
        # The log's state context starts at the machine's starting state, so the
        # model-load window — records written before any transition — is already
        # stamped; every later move re-stamps in _dispatch_transition.
        _stamp_log_state(self._sm.current_state)
        self._sm.on_transition(self._dispatch_transition)
        # The session surface of the metrics is one listener over the same moves
        # the journal carries, so no session code below calls an instrument.
        self._metrics_recorder = MetricsRecorder(self._metrics, state=self._sm.current_state)
        self._sm.on_transition(self._metrics_recorder.observe)
        self._command_metrics = CommandMetrics(self._metrics)
        self._model_metrics = ModelMetrics(self._metrics)
        # The same emissions, counted per session for the runtime's own stats.
        self._model_output = ModelOutput()
        # The stages the runtime times itself, per connection, which a report
        # adds to each connection's reading beside its transport's.
        self._stages = RunnerStages()
        self._output_kinds: dict[str, TrackKind] = {}
        self._model_input = ModelInput()
        self._input_kinds: dict[str, TrackKind] = {}
        self._runtime_stats_interval = runtime_stats.INTERVAL_SECONDS
        self._runtime_stats_task: asyncio.Task[None] | None = None
        self._events = EventStream()
        self._uploads = UploadStore()
        self._recorder = Recorder(
            cfg.recording,
            on_clip_ready=self._on_clip_ready,
            on_chunk_ready=self._on_chunk_ready,
        )
        # Saves each reported step as a folder when the manifest turns step
        # results on, and is None otherwise, so nothing is captured or written.
        self._step_store = (
            StepStore(cfg.step_results, self._on_step_saved) if cfg.step_results.enabled else None
        )
        # Keeps the artifacts a model submits. It makes nothing on disk until the
        # model creates one.
        self._artifact_store = ArtifactStore(cfg.artifacts, self._on_artifact_submitted)
        # The messages the model broadcast since its last step report, kept for
        # the next saved step's result.json. The model thread appends and takes
        # them; the lock orders that against the reset at a session start.
        self._step_messages: deque[dict[str, Any]] = deque(maxlen=_STEP_MESSAGES_LIMIT)
        self._step_messages_lock = threading.Lock()
        # The connections that carry video and were handed the model's media
        # since its last step report, so the step's stages go to them alone.
        self._step_recipients: set[ConnId] = set()
        self._step_recipients_lock = threading.Lock()
        self._connections = ConnectionManager(state_machine=self._sm)
        self._offer_epochs = OfferEpochs()
        # Where the answer to each transport command off the protocol path goes,
        # by connection and request id, until the answer is sent.
        self._reply_routes: dict[tuple[ConnId, str], ReplyRoute] = {}
        # Playout settings the model set through its output handle, remembered
        # so a connection that opens later starts with them.
        self._media_rate: float | None = None
        self._media_depth: int | None = None
        # Bumped by every flush. A media fan-out captures it at entry and
        # abandons the remaining connections when a flush of every track
        # lands after it, so a flush that lands mid-broadcast cuts every
        # connection, not just the one whose pacer happened to be blocked.
        self._media_generation = 0
        # The generation of the last flush of every track, and of the last
        # flush of each track a flush named: a chunk emitted before a flush of
        # some tracks goes on without them. Pacers read the mapping while the
        # model thread flushes, so a flush replaces it whole rather than
        # editing it.
        self._full_flush_at = 0
        self._track_flush_at: Mapping[str, int] = MappingProxyType({})
        # One codec per wire version, built on first use. Inbound decode is
        # driven by the version a connection negotiated; outbound encode picks
        # the codec for each target connection, so a mixed-version session is
        # addressed in each client's own version.
        self._codecs: dict[ProtocolVersion, Codec] = {}
        # Which client stats batches are journalled: each connection's last
        # accepted time, to drop a batch that follows it too soon.
        self._client_stats = ClientStatsGate()
        # Each registered connection's current wire, numbered as it registers,
        # so a push that arrived on a wire since closed or replaced is told apart.
        self._wires: dict[ConnId, int] = {}
        # The (connection, track) pairs whose live frames were dropped for want
        # of the track's claim, so each is logged once per wire.
        self._unclaimed_media: set[tuple[ConnId, str]] = set()
        self._wire_numbers = itertools.count(1)
        # The streams clients push on the data channel, in any session.
        self._pushed_streams = PushedStreams(
            self._write_stream_frames, self._claim_stream_track, self._refuse_stream
        )
        # The stepped path: a client's step requests, in each connection's
        # arrival order, and the StepResult that answers each.
        self._steps = StepRequests(
            StepHost(
                bridge=lambda: self._bridge,
                session_running=lambda: self._sm.current_state in _RUNNING_STATES,
                generation=lambda: self._session_start.generation,
                sessions_posted=lambda: self._sessions_posted,
                starting_input_done=lambda: self._starting_input_done,
                connections=self._connections,
                journal=self._sm.send,
                resolve_uploads=self._resolve_command_uploads,
                command_metrics=self._command_metrics,
                command_label=self._command_label,
                codec_for=self._codec_for,
                spawn=self._spawn,
                push_streams=self._push_streams,
            ),
            upload_wait=_UPLOAD_RESOLVE_TIMEOUT_SECONDS,
        )
        self._gateway = MessageGateway(
            sink=self,
            on_command=self._submit_client_command,
            on_step=self._steps.submit_client_step,
            on_push=self._steps.submit_client_push,
        )
        self._bridge: ModelBridge | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._inbound: set[asyncio.Task[None]] = set()
        self._teardown: set[asyncio.Task[None]] = set()
        self._orphan_task: asyncio.Task[None] | None = None
        self._session_id = SESSION_ID
        # The session's own id, resolved per session as the start transition is
        # applied (see _dispatch_transition): the id a recording is stored and
        # addressed under, and the id stamped on the session's log records.
        # Separate from the fixed transport session id so a
        # caller can align both with the id it knows the session by; a session
        # started without one mints a fresh id, so sequential recordings in a
        # reused process never share a directory and the logs of one session are
        # never read as another's. The construction value is an unused placeholder.
        self._recording_id = SESSION_ID
        # The shape the live session started with — its starting input and its
        # step limit — resolved at the start transition like the recording id,
        # so a rejected start cannot replace it.
        self._session_start = SessionStart()
        # Set once the live session's starting input has been submitted. Client
        # commands wait on it, so they reach the model after the list. A new
        # event per session; set outside a session, so nothing waits there.
        self._starting_input_done = asyncio.Event()
        self._starting_input_done.set()
        # How many steps the model has reported in the current session, which
        # numbers each step_completed fact. Reset when a session starts.
        self._steps_completed = 0
        # The request ids of the current session's starting commands, so a
        # handler failure is tied to the session that sent the command.
        self._starting_request_ids: set[str] = set()
        # Set once a starting command's handler failed in a session with a step
        # count and the runtime recorded the remaining steps as errors; later
        # reports from the model in that session are dropped.
        self._steps_failed = False
        # How many session starts have been posted to the model. A step report
        # carries the model's own count, so one from an earlier session is
        # recognised and dropped.
        self._sessions_posted = 0
        # Set each time the model is done with the session that is closing.
        self._model_done = asyncio.Event()
        # Cleared for good once the process is going down, when a hook that has
        # not returned must not hold it.
        self._waits_for_model = True
        self._accepting = True
        # The transports mounted on the HTTP surface, as the descriptor lists them.
        self._transports: list[dict[str, str]] = []
        # The process-shutdown hook, wired by the assembly so the runner can ask
        # the service to bring the process down when the session is terminated
        # (a failed model load, or a crashed model loop). A no-op until then, so
        # the runner stays usable on its own.
        self.request_shutdown: ShutdownHook = no_shutdown

    # -- lifecycle (ServiceComponent) -----------------------------------------

    async def start(self) -> None:
        """Resolve and bring up the model, then declare the session ready.

        The ordering is deliberate: resolve the class, read its contract from
        the class, lay the manifest's ``runtime.livekit`` block over the ones
        the class brings in its ``manifest`` and check the result against it,
        instantiate and load it, build the bridge and bind the outbound path
        before the model thread spins, spawn it, and only then send
        ``INITIALIZATION_SUCCESS`` so the session leaves ``CREATED``. The
        block is checked before the load so a mistake in it costs seconds, not
        a weights load.

        Bringing the model up is the one step that can fail outright. A failure
        here is terminal for the process — there is no model to serve — so it is
        caught and turned into ``INITIALIZATION_FAIL`` (moving the session to
        ``TERMINATED``, with the exception's message as ``detail.error``) rather
        than raised; the dispatch on that move asks the service to bring the
        process down. ``start`` itself always returns.

        The model load runs off the event loop (it may block while it reads
        weights), so the HTTP surface — already up by the time this runs — stays
        responsive throughout: a client subscribed to ``/events`` observes the
        ``initializing`` self-loop journalled before the load, then the
        ``initialization_success``/``initialization_fail`` transition when it ends.
        """
        self._loop = asyncio.get_running_loop()
        logger.info("loading model", model=self._cfg.model_ref)
        # Journal the loading phase before the (blocking) load, so a consumer
        # replaying /events sees the runtime is initializing during the load
        # window rather than nothing until READY. A self-loop on CREATED: no
        # state change, no side effect (the bridge is not built yet).
        self._sm.send(SessionEvent.INITIALIZING)
        started_at = time.monotonic()

        def load_failed(error: Exception) -> None:
            self._model_metrics.load_failed(since=started_at)
            logger.exception("model failed to load; terminating the session")
            self._fail_initialization(error)

        try:
            model_cls = import_model_class(self._cfg.model_ref)
            contract = ModelContract.of(model_cls)
            livekit = resolve_livekit(model_cls, self._cfg.livekit)
        except Exception as error:
            load_failed(error)
            return
        try:
            check_livekit_block(livekit, contract)
        except LiveKitBlockError as mismatch:
            # A manifest mistake, not a model that failed to load: reported on
            # its own and kept out of the load-failure count.
            logger.error(
                "a LiveKit block does not match the model; terminating the session",
                reason=str(mismatch),
            )
            self._fail_initialization(mismatch)
            return
        self._livekit = livekit
        try:
            model = model_cls()
            await asyncio.to_thread(model.load, self._cfg.config_path)
            bridge = ModelBridge(model, contract)
            bridge.bind_outbound(
                broadcast=self._broadcast_message,
                addressed=self._send_addressed,
                media=self._emit_media,
                media_ops=MediaOps(
                    flush=self._flush_media,
                    set_rate=self._set_media_rate,
                    set_depth=self._set_media_depth,
                ),
                failure=self._on_model_failure,
                session_done=self._on_session_done,
                step=self._on_step_completed,
                command_timing=self._on_command_timing,
                frame_timing=self._on_frame_timing,
                step_refusal=self._steps.on_refusal,
                step_results=self._cfg.step_results,
                artifacts=ArtifactOps(
                    create=self._artifact_store.create,
                    add=self._artifact_store.add,
                    open_file=self._artifact_store.open_file,
                    submit=self._artifact_store.submit,
                    discard=self._artifact_store.discard,
                    end_session=self._artifact_store.end_session,
                ),
            )
            bridge.start()
        except Exception as error:
            load_failed(error)
            return
        self._model_metrics.loaded(since=started_at)
        self._bridge = bridge
        self._command_metrics.declare(contract.commands)
        self._output_kinds = {
            name: info.kind
            for name, info in contract.tracks.items()
            if info.direction is TrackDirection.OUT
        }
        self._model_metrics.declare(self._output_kinds.keys())
        self._model_output.declare(self._output_kinds.keys())
        self._input_kinds = {
            name: info.kind
            for name, info in contract.tracks.items()
            if info.direction is TrackDirection.IN
        }
        self._model_input.declare(self._input_kinds.keys())
        self._pushed_streams.declare(
            {
                name: info
                for name, info in contract.tracks.items()
                if info.direction is TrackDirection.IN
            }
        )
        self._sm.send(SessionEvent.INITIALIZATION_SUCCESS)
        logger.info(
            "model loaded; session ready",
            model=type(model).__name__,
            tracks=len(contract.tracks),
            commands=len(contract.commands),
        )

    async def drain(self) -> None:
        """Stop accepting new sessions and let an active one end on grace.

        A running session is asked to stop. It, or one that was closing already,
        is given the grace period to unwind to ready, its ``@session_ended`` hook
        included; the model itself stays up until :meth:`stop`. The stop carries
        a close reason authored here — the runtime initiates this stop, so the
        runtime words it — and the clients are told before their connections
        close, the same notice a platform-reasoned stop sends.
        """
        self._accepting = False
        if self._sm.current_state in _RUNNING_STATES:
            self._sm.send(
                SessionEvent.STOP_SESSION,
                reason=EndReason.STOPPED,
                close_reason=_DRAIN_CLOSE_REASON,
            )
        await self._await_closed(self._cfg.grace_period)

    async def stop(self) -> None:
        """Release the model, bringing its thread down last.

        Any session teardown still in flight is awaited first, so connection
        closes finish before the model thread goes down — the model is the last
        thing released even when ``stop`` races a session that is still closing.
        A ``@session_ended`` hook still running had its time in :meth:`drain`, and
        is not waited for.
        """
        self._stop_waiting_for_model()
        self._cancel_orphan_timeout()
        task = self._cancel_runtime_stats()
        if task is not None:
            # Waits for the reporter to finish without raising its
            # cancellation, which it never caught if it had not started yet.
            await asyncio.wait([task])
        await self._drain_teardown()
        await asyncio.to_thread(self._recorder.close)
        await asyncio.to_thread(self._artifact_store.close)
        if self._step_store is not None:
            await asyncio.to_thread(self._step_store.close)
        if self._bridge is not None:
            await self._bridge.stop()

    async def _await_closed(self, grace: float) -> None:
        """Wait up to *grace* seconds for a closing session to be over, in ready or terminated.

        The loop yields to the event loop before testing the deadline, so even a
        zero grace period gives the clean-up already scheduled a turn to run. A
        session still closing at the deadline finishes in :meth:`stop`.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + grace
        while self._sm.current_state is SessionState.CLOSING:
            await asyncio.sleep(0)
            if loop.time() >= deadline:
                return
            await asyncio.sleep(0.01)

    def health(self) -> Health:
        """Report unhealthy only for a terminated session.

        Every other state is healthy: a model still loading is working as
        intended, just not yet available — :meth:`state` carries that word.
        """
        if self._sm.current_state is SessionState.TERMINATED:
            return Health(HealthStatus.UNHEALTHY, "session terminated")
        return Health.healthy()

    def state(self) -> RuntimeState:
        """Report the lifecycle word for the session's current state."""
        return _RUNTIME_STATES[self._sm.current_state]

    # -- inbound (ConnectionSink) ---------------------------------------------

    def connection_opened(self, conn: Connection) -> bool:
        """Register a connection whose wire can carry frames to the client.

        The model's playout settings (rate, queue depth) apply to every
        connection, so one that opens after they were set receives them here.

        A wire that connects after its session moved on — its negotiation
        finishing once teardown began, after the session unwound to ready, or
        with a later session already running — is closed instead of registered.
        Registered, it would sit outside its own session's teardown snapshot
        and receive another session's traffic. The cross-session case is caught
        by the epoch stamped on the offer at admission; a connection with no
        stamp (a transport that does not stamp, or a directly driven test) is
        gated on state alone.

        Returns:
            Whether the connection is registered.
        """
        stale_epoch = self._offer_epochs.consume(conn.id)
        if self._sm.current_state in _STALE_CONNECTION_STATES or stale_epoch:
            logger.warning(
                "refusing a connection that does not belong to the live session",
                conn_id=conn.id,
                state=self._sm.current_state.name.lower(),
            )
            if self._loop is not None:
                self._spawn_teardown(conn.close())
            return False
        # A new handle on a known id is a new wire: its streams start over.
        self._steps.connection_closed(conn.id)
        self._pushed_streams.end_from(conn.id)
        self._forget_unclaimed_media(conn.id)
        self._wires[conn.id] = next(self._wire_numbers)
        self._connections.register(conn)
        if self._media_depth is not None:
            conn.set_media_depth(self._media_depth)
        if self._media_rate is not None:
            conn.set_media_rate(self._media_rate)
        return True

    def connection_closed(self, conn_id: ConnId) -> None:
        """Drop a previously opened connection that has gone away, ending the streams it pushed."""
        self._wires.pop(conn_id, None)
        self._forget_unclaimed_media(conn_id)
        self._pushed_streams.end_from(conn_id)
        self._connections.drop(conn_id)
        self._client_stats.forget(conn_id)
        self._steps.connection_closed(conn_id)

    def connection_answered(self, conn_id: ConnId, answer: Mapping[str, str]) -> None:
        """Record a transport's negotiation answer for a connection.

        The answer is an opaque, transport-agnostic payload (for WebRTC, the SDP
        answer as ``{"type", "sdp"}``); the runner does not parse it. It arrives
        before the connection's wire connects, so it rides a ``CONNECTION_ANSWERED``
        self-loop — a move that changes no state and touches no occupancy count
        — whose detail carries the connection id and the answer for the egress
        journal to hand back to the offering client. An answer for a session
        that is no longer active is rejected by the machine and dropped.
        """
        self._sm.send(SessionEvent.CONNECTION_ANSWERED, conn_id=conn_id, answer=dict(answer))

    def message_received(
        self, conn_id: ConnId, payload: bytes, version: ProtocolVersion, channel: Channel
    ) -> None:
        """Hand an inbound frame to the gateway for decoding and dispatch.

        The gateway decodes asynchronously, so the work is scheduled on the
        runtime loop and tracked until it completes. The frame is decoded in the
        codec the connection negotiated (*version*) and as the family its
        physical *channel* carries.

        The arrival is stamped here, the first place in the runtime that sees the
        frame, and rides any command it carries. A frame that arrives while the
        loop is busy waits before the gateway reads it, and the wait belongs to
        the command's ingress rather than being invisible.
        """
        wire = self._wires.get(conn_id)
        self._dispatch_inbound(
            lambda received_at: self._gateway.handle(
                conn_id, payload, channel, version, received_at=received_at, wire=wire
            )
        )

    def decoded_step_received(
        self, conn_id: ConnId, step: DecodedStep, version: ProtocolVersion
    ) -> None:
        """Hand a step request or push whose encoded frames the transport decoded to the gateway.

        Scheduled and stamped as :meth:`message_received` does a frame, so the
        request keeps its place among the connection's messages.
        """
        wire = self._wires.get(conn_id)
        self._dispatch_inbound(
            lambda received_at: self._gateway.handle(
                conn_id,
                step.payload,
                Channel.DATA,
                version,
                received_at=received_at,
                pictures=step.pictures,
                wire=wire,
            )
        )

    def _dispatch_inbound(self, handle: Callable[[float], Coroutine[Any, Any, None]]) -> None:
        """Stamp an inbound frame's arrival and schedule *handle* with it on the runtime loop.

        Both kinds of inbound frame go through here, so they keep the order
        they arrived in. The task is tracked until it completes.
        """
        if self._loop is None:
            return
        task = self._loop.create_task(handle(time.monotonic()))
        self._inbound.add(task)
        task.add_done_callback(self._inbound.discard)

    def command_received(
        self,
        conn_id: ConnId,
        name: str,
        args: Mapping[str, Any],
        request_id: str,
        reply: ReplyRoute = ReplyRoute.PROTOCOL,
    ) -> None:
        """Submit a command a transport received outside the Reactor protocol.

        The command takes the path a decoded command takes: it waits for the
        session's starting input, has its inline uploads resolved, is checked
        against the contract, and is journalled. It is stamped on arrival, as
        :meth:`message_received` stamps a frame, and scheduled on the runtime
        loop, so a transport calls this from that loop. Its answer goes where
        *reply* says.
        """
        if self._loop is None:
            return
        if reply is not ReplyRoute.PROTOCOL:
            self._reply_routes[(conn_id, request_id)] = reply
        command = InboundCommand(
            name=name,
            args=dict(args),
            uploads={},
            conn_id=conn_id,
            request_id=request_id,
            received_at=time.monotonic(),
        )
        task = self._loop.create_task(self._submit_client_command(command))
        self._inbound.add(task)
        task.add_done_callback(self._inbound.discard)

    def media_received(self, conn_id: ConnId, track: str, frame: InputFrame) -> None:
        """Route an inbound media frame to its track on the model.

        Frames the track's buffer drops to make room are counted for the
        session's ``runtime_stats``, so input the model never read is visible.
        Each frame is pushed for the live session, so a frame of an earlier
        session that the push evicts is not counted against this one.

        A stepped session drops the frames of a live input track: its steps
        read only the frames their requests carry, so each step is a function
        of its request.

        A live input track takes frames only from the connection that holds
        its claim (``publish_requested``, ``claim_input_track``); every other
        connection's frames are dropped. A transport can deliver frames the
        model must not read as the holder's: a client that streams on a track
        it never claimed, or the silence a WebRTC receiver still plays out
        after its client released the track. The first frame dropped from a
        connection on a track is logged.
        """
        if self._session_start.generation is Generation.STEPPED:
            return
        if self._connections.publisher(track) != conn_id:
            self._note_unclaimed_media(conn_id, track)
            return
        if self._bridge is not None:
            dropped = self._bridge.push_media(
                track, frame, source=conn_id, session=self._sessions_posted
            )
            if track in self._input_kinds:
                self._model_input.received(track, dropped)

    def _note_unclaimed_media(self, conn_id: ConnId, track: str) -> None:
        """Log, once per wire and track, that a connection's live frames are dropped."""
        if (conn_id, track) in self._unclaimed_media:
            return
        self._unclaimed_media.add((conn_id, track))
        logger.info(
            "dropping live frames from a connection that does not hold the track",
            conn_id=conn_id,
            track=track,
            holder=self._connections.publisher(track),
        )

    def _forget_unclaimed_media(self, conn_id: ConnId) -> None:
        """Let the next unclaimed frame of *conn_id*'s new wire be logged again."""
        self._unclaimed_media = {key for key in self._unclaimed_media if key[0] != conn_id}

    def _write_stream_frames(
        self, conn_id: ConnId, frames: Mapping[str, Sequence[InputFrame]]
    ) -> None:
        """Write the frames of a client's pushed streams to their input tracks.

        In a stepped session they take their place in the connection's order
        among its step requests, as pushed frames do. In a streamed session
        they go straight to each track's buffer, as a live track's frames do,
        and the frames a buffer drops to make room are counted.
        """
        bridge = self._bridge
        if bridge is None:
            return
        if self._session_start.generation is Generation.STEPPED:
            bridge.push_frames(
                {
                    track: [functools.partial(_same_frame, frame) for frame in track_frames]
                    for track, track_frames in frames.items()
                },
                conn_id=conn_id,
            )
            return
        for track, track_frames in frames.items():
            for frame in track_frames:
                dropped = bridge.push_media(
                    track, frame, source=conn_id, session=self._sessions_posted
                )
                self._model_input.received(track, dropped)

    def _push_streams(self, push: InboundPush) -> None:
        """Feed a push's stream entries to their streams, unless its wire has gone.

        Inbound frames are decoded as tasks, so a push can be read after its
        connection closed, or after a reconnect registered a new wire on the
        same id; its streams would then open for a client that is not there. A
        push that arrived before its connection registered has no wire, and is
        taken while the connection is registered.
        """
        current = self._wires.get(push.conn_id)
        if current is None or push.wire not in (None, current):
            if any(entry.HasField("stream_id") for entry in push.tracks):
                logger.debug("dropped stream frames pushed on a closed wire", conn_id=push.conn_id)
            return
        self._pushed_streams.push(push)

    def _claim_stream_track(self, conn_id: ConnId, track: str) -> bool:
        """Claim *track* for a client's stream, granted too when the client already holds it."""
        return self._connections.publisher(track) == conn_id or self._connections.publish_track(
            conn_id, track
        )

    def _refuse_stream(self, conn_id: ConnId, track: str, stream_id: str, reason: str) -> None:
        """Tell a client the runtime refused a stream it pushed, with ``stream_refused``."""
        logger.info("refused a pushed stream", track=track, reason=reason, conn_id=conn_id)
        message = data_pb2.DataServerMessage(
            kind=common_pb2.MessageKind.MESSAGE_KIND_NOTIFICATION,
            error=common_pb2.Error(
                code=STREAM_REFUSED, message=reason, track=track, stream_id=stream_id
            ),
        )
        self._connections.send_response(
            conn_id, lambda version: self._codec_for(version).encode(message)
        )

    def keepalive(self, conn_id: ConnId) -> None:
        """Note liveness for a connection."""
        self._connections.note_keepalive(conn_id)

    def resume_track(self, conn_id: ConnId, name: str) -> None:
        """Resume an outbound track for one connection, at the client's request.

        In a stepped session the track's next encoded step frames on the
        connection start at a keyframe.
        """
        self._steps.track_resumed(conn_id, name)
        self._connections.resume_track(conn_id, name)

    def pause_track(self, conn_id: ConnId, name: str) -> None:
        """Pause an outbound track for one connection, at the client's request."""
        self._connections.pause_track(conn_id, name)

    def publish_requested(self, conn_id: ConnId, name: str, request_id: str) -> None:
        """Arbitrate a publish-track claim first-come-first-served, then reply.

        The claim is granted when the track is unheld, or already held by the
        requesting connection, such as one that claimed it by pushing a stream
        to it; either way the outcome is sent back to the requesting
        connection on whichever channel its codec places the reply, correlated
        by *request_id*, so the client's pending request resolves instead of
        timing out. Routing through ``send_response`` keeps channel selection
        the codec's decision, the same path the schema reply takes.
        """
        if self._connections.publisher(name) == conn_id:
            self._connections.resume_track(conn_id, name)
            granted = True
        else:
            granted = self._connections.publish_track(conn_id, name)
        self._connections.send_response(
            conn_id,
            lambda version: self._codec_for(version).encode_publish_response(
                request_id, granted=granted
            ),
        )

    def claim_input_track(self, conn_id: ConnId, name: str) -> bool:
        """Claim an inbound track for a connection, first come, first served, with no reply."""
        return self._connections.publish_track(conn_id, name)

    def unpublish_track(self, conn_id: ConnId, name: str) -> None:
        """Release an inbound track a connection had claimed, ending the streams it pushed to it."""
        self._pushed_streams.end_track(conn_id, name)
        self._connections.unpublish_track(conn_id, name)

    def file_uploaded(self, conn_id: ConnId, upload_id: str) -> None:
        """Resolve a client's out-of-band upload and cross it into the model.

        Only fetched and dispatched when the model declares a ``@file_uploaded``
        hook, so an upload no model reads costs no byte copy. The fetch is
        asynchronous, so it is scheduled on the runtime loop and tracked until it
        completes.
        """
        if self._loop is None or self._bridge is None:
            return
        if self._bridge.contract.lifecycle.file_uploaded is None:
            return
        task = self._loop.create_task(self._dispatch_file_uploaded(conn_id, upload_id))
        self._inbound.add(task)
        task.add_done_callback(self._inbound.discard)

    def schema_requested(self, conn_id: ConnId, request_id: str) -> None:
        """Answer a client's schema request, correlated by *request_id*.

        The reply carries the model's rendered OpenAPI contract and is sent to
        the requesting connection on whichever channel its wire version places
        it. A request that arrives before the model is loaded is dropped.
        """
        if self._bridge is None:
            return
        openapi = self._render_schema()
        self._connections.send_response(
            conn_id,
            lambda version: self._codec_for(version).encode_schema_response(request_id, openapi),
        )

    def clip_requested(self, conn_id: ConnId, duration_seconds: float, request_id: str) -> None:
        """Resolve a snap-clip request and reply, correlated by *request_id*.

        The recorder returns the clip's marker range and playlist URL at once;
        the reply rides whichever channel the connection's codec places it on. A
        request the recorder cannot serve is answered with a clip-failed reply.
        """
        self._reply_clip(conn_id, request_id, lambda: self._recorder.request_clip(duration_seconds))

    def recording_requested(self, conn_id: ConnId, request_id: str) -> None:
        """Resolve a full-session recording request and reply, correlated by *request_id*."""
        self._reply_clip(conn_id, request_id, lambda: self._recorder.request_recording())

    def client_stats_received(self, conn_id: ConnId, batch: ClientStatsBatch) -> None:
        """Log a client-reported quality batch and journal it on the egress stream.

        The client is the only vantage point onto its own receive-side
        quality, so each fact is passed on as reported, tagged with the
        session and the connection it came from. *conn_id* is the runtime's
        own identity for the connection, and the session id is the one the
        session is known by, never ``_session_id``, the fixed transport id.
        Neither is ever anything the payload claims, because the payload
        carries neither.

        Logging: one line for the connection-wide reading, when the batch
        carries one, and one per track. At that rate per connection the lines
        are for local debugging, so they are logged at debug. Their session id
        comes from the log's session context. A reading's metrics go under one
        ``metrics`` field: their names are the client's to choose, so they are
        logged as data inside that value, never as field names of their own,
        and can neither take the place of the runtime's own fields nor break
        the log line's format.

        Journalling: the whole batch as one ``metric`` journal fact named
        ``client_stats``, a self-loop like every other journal fact, so it
        reaches an external consumer on :attr:`events` with the session id and
        the connection id in its ``detail``. A metric value that isn't a
        finite number is left out, since JSON has no way to carry it
        (:func:`client_stats.to_detail`).

        A batch counts only while a session is running, judged by the
        session's state rather than by its id, which any value can be: outside
        a session there is no session to tag it with, so it is neither logged
        nor journalled, and it leaves the limits alone.

        Limits: the client chooses how often it sends and how much, and the
        journal keeps a bounded number of facts, so :class:`ClientStatsGate`
        drops a batch that follows the connection's last one by less than a
        second, or that is larger than the SDK ever sends, before it is logged
        or journalled.
        """
        if self._sm.current_state not in _RUNNING_STATES:
            return
        dropped = self._client_stats.accept(conn_id, batch)
        if dropped is not None:
            logger.debug("client stats batch dropped", conn_id=conn_id, reason=dropped)
            return

        if batch.connection_stat is not None:
            logger.debug(
                "client connection stats",
                conn_id=conn_id,
                timestamp=batch.connection_stat.timestamp,
                metrics=dict(batch.connection_stat.metrics),
            )
        for stat in batch.track_stats:
            logger.debug(
                "client stats",
                conn_id=conn_id,
                track_name=stat.track_name,
                kind=stat.kind,
                direction=stat.direction,
                codec=stat.codec,
                paused=stat.paused,
                timestamp=stat.timestamp,
                metrics=dict(stat.metrics),
            )

        self._sm.send(
            SessionEvent.METRIC,
            name="client_stats",
            session_id=self._recording_id,
            conn_id=conn_id,
            **client_stats.to_detail(batch),
        )

    def _reply_clip(
        self, conn_id: ConnId, request_id: str, resolve: Callable[[], ClipResult]
    ) -> None:
        """Resolve a clip request and send the clip-ready or clip-failed reply.

        A stepped session streams nothing and is not recorded, so a clip of it
        is refused.
        """
        try:
            if self._session_start.generation is Generation.STEPPED:
                raise RecorderError("a stepped session is not recorded, so it has no clips")
            clip = resolve().to_dict()
        except (RecorderError, ValueError) as error:
            reason = str(error) or "clip request failed"
            self._connections.send_response(
                conn_id,
                lambda version: self._codec_for(version).encode_clip_failed(request_id, reason),
            )
            return
        self._connections.send_response(
            conn_id,
            lambda version: self._codec_for(version).encode_clip_ready(request_id, clip),
        )

    def _on_clip_ready(self, clip: ClipResult) -> None:
        """Journal a clip once its boundary segment lands, hopping onto the loop.

        The recorder fires this from its own watcher thread, so the emit is
        scheduled on the runtime loop where the egress journal is single-writer.
        """
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._emit_clip_ready, clip)

    def _emit_clip_ready(self, clip: ClipResult) -> None:
        """Journal a clip-ready fact as a self-loop move on the session machine."""
        self._sm.send(
            SessionEvent.CLIP_READY,
            session_id=clip.session_id,
            kind=clip.kind,
            start_marker=clip.start_marker,
            end_marker=clip.end_marker,
            now_marker=clip.now_marker,
            predicted_ready_at_ms=clip.predicted_ready_at_ms,
            playlist_url=clip.playlist_url,
        )

    def _on_command_timing(self, conn_id: ConnId, session: int, times: CommandTimes) -> None:
        """Add a command's stages, from the times the model reported, on the loop.

        The model reports from its own thread; the stages are the loop's.
        A report that arrives after the loop closed, at shutdown, is dropped,
        and so is one from an earlier session: its connection id may already
        belong to a connection of the current one.
        """
        loop = self._loop
        if loop is None:
            return

        def add() -> None:
            if session == self._sessions_posted:
                self._stages.add_command(conn_id, times)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(add)

    def _on_frame_timing(
        self, conn_id: ConnId, session: int, track: str, stage: str, ms: float
    ) -> None:
        """Add a frame's time in a stage the model timed to its sender's stages, on the loop.

        The model reports from its own thread; the stages are the loop's.
        A report that arrives after the loop closed, at shutdown, is dropped,
        and so is one from an earlier session: its connection id may already
        belong to a connection of the current one.
        """
        loop = self._loop
        if loop is None:
            return

        def add() -> None:
            if session == self._sessions_posted:
                self._stages.add_frame(conn_id, track, stage, ms)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(add)

    def _on_step_completed(self, step: CompletedStep) -> None:
        """Record a step the model reported finished, hopping onto the loop.

        The model reports from its own thread, so the journal move is scheduled
        on the runtime loop, where the state machine and the journal are
        single-writer. A step reported before a crash hops before the crash
        does, so its fact is journalled first.

        The messages the model broadcast since its last report are taken here,
        on the model's thread, so they belong to this step and not the next.
        So are the connections its media was handed to, which the step's
        stages go to.
        """
        with self._step_recipients_lock:
            recipients = tuple(self._step_recipients)
            self._step_recipients.clear()
        messages: tuple[dict[str, Any], ...] = ()
        if self._step_store is not None:
            with self._step_messages_lock:
                # A late report from an earlier session is dropped on the loop,
                # so it must not take the messages the current session sent.
                if step.session == self._sessions_posted:
                    messages = tuple(self._step_messages)
                    self._step_messages.clear()
        encoded = self._steps.encode_result(step)
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._record_step, step, messages, recipients, encoded)
        else:
            discard_files(step.files)

    def _record_step(
        self,
        step: CompletedStep,
        messages: tuple[dict[str, Any], ...] = (),
        recipients: tuple[ConnId, ...] = (),
        encoded: EncodedResult | None = None,
    ) -> None:
        """Number a reported step, journal it, and close a session that reached its steps.

        The detail of the ``step_completed`` fact carries the step's number
        within the session, whether a step result follows for it, and its
        error. When step results are on, the step is offered to the store,
        with *messages* for its ``result.json``; ``saved`` is whether the
        store took it, so ``saved: true`` always means a folder follows.

        The step that brings a running session to its ``steps`` stops it, with
        a close reason the clients are told. A model keeps stepping until the
        session end reaches it, so a step reported after the stop is journalled
        with its number and stops nothing.

        A report from an earlier session, one that arrives after a quick stop
        and restart, is dropped: it is neither journalled nor counted, so it
        cannot close the session that followed. So is a report that arrives
        after the runtime recorded the session's remaining steps as errors
        (see :meth:`_fail_remaining_steps`), so no step past ``steps`` is
        saved.

        The step's stages go to *recipients*, the connections its media was
        handed to.
        A step a client requested keeps the number the model gave it when it
        accepted it, and is answered with its result, carrying that number,
        once journalled.
        """
        if step.session != self._sessions_posted:
            discard_files(step.files)
            logger.debug(
                "dropping a step report from an earlier session",
                reported_session=step.session,
                current_session=self._sessions_posted,
            )
            if step.request is not None:
                self._steps.end_request(step.request.conn_id, step.request.request_id, encoded)
            return
        if self._steps_failed:
            discard_files(step.files)
            # The failure took the messages sent before it, so these were sent
            # after it, and no step is left for them.
            logger.debug(
                "dropping a step report after the session's remaining steps failed",
                messages=len(messages),
            )
            if step.request is not None:
                self._steps.end_request(step.request.conn_id, step.request.request_id, encoded)
            return
        saved = self._save_step(step, messages)
        if step.stages and step.bundle is not None:
            self._stages.add_step(
                recipients,
                [
                    d.info.name
                    for d in step.bundle.tracks.values()
                    if d.info.kind is TrackKind.VIDEO
                ],
                step.stages,
            )
        if step.request is not None:
            self._steps.send_result(step, self._steps_completed, saved=saved, encoded=encoded)
        limit = self._session_start.steps
        if (
            limit is not None
            and self._steps_completed == limit
            and self._sm.current_state in _RUNNING_STATES
        ):
            logger.info("session reached its steps; stopping", steps=limit)
            self._sm.send(
                SessionEvent.STOP_SESSION,
                reason=EndReason.STOPPED,
                close_reason=_STEPS_CLOSE_REASON,
            )

    def _save_step(self, step: CompletedStep, messages: tuple[dict[str, Any], ...] = ()) -> bool:
        """Number a step of the current session, log it, offer it to the store, and journal it.

        The log record is the one :meth:`ReactorCore.complete_step` documents.

        Returns:
            Whether the store took the step, so a folder follows for it.
        """
        # A requested step was numbered when the model accepted it; its report
        # carries that number.
        if step.request is not None:
            self._steps_completed = step.request.index
        else:
            self._steps_completed += 1
        logger.debug(
            "step completed",
            step=self._steps_completed,
            elapsed_seconds=None if step.elapsed is None else round(step.elapsed, 4),
            error=step.error,
        )
        saved = self._step_store is not None and self._step_store.admit(
            self._recording_id, self._steps_completed, step, messages
        )
        if not saved:
            discard_files(step.files)
        self._sm.send(
            SessionEvent.STEP_COMPLETED,
            step=self._steps_completed,
            saved=saved,
            error=step.error,
        )
        return saved

    def _fail_remaining_steps(
        self, limit: int, error: str, captured: tuple[dict[str, Any], ...] = ()
    ) -> None:
        """End a session with a step count whose starting command failed in its handler.

        The session cannot do what its starting input asked, so every step from
        the next one up to *limit* is recorded with *error*: numbered,
        journalled, and saved like an error step the model reports. Then the
        session stops with :attr:`~reactor_runtime.core.model.EndReason.ERROR`
        and *error* as its close reason. The model is healthy, so the process
        keeps running and the next session starts as usual.

        The steps go to the store as one range, which a full save queue does
        not drop, so each of them gets its folder. *limit* is bounded by
        ``MAX_STEPS``, so journalling one fact per step stays short.

        The messages the model broadcast before the failure go with the first
        of these steps: *captured*, taken on the model's thread as it reported
        the failure, then any still pending.
        """
        messages = captured
        if self._step_store is not None:
            with self._step_messages_lock:
                messages = (*captured, *self._step_messages)
                self._step_messages.clear()
        self._steps_failed = True
        first = self._steps_completed + 1
        saved = self._step_store is not None and self._step_store.admit_failed(
            self._recording_id, first, limit, error, messages
        )
        for step in range(first, limit + 1):
            self._steps_completed = step
            self._sm.send(SessionEvent.STEP_COMPLETED, step=step, saved=saved, error=error)
        self._sm.send(SessionEvent.STOP_SESSION, reason=EndReason.ERROR, close_reason=error)

    def _on_step_saved(self, saved: SavedStep) -> None:
        """Journal a step whose folder is complete, hopping onto the loop.

        The store fires this from its own writer thread, so the emit is
        scheduled on the runtime loop where the egress journal is single-writer.
        """
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._emit_step_saved, saved)

    def _emit_step_saved(self, saved: SavedStep) -> None:
        """Journal a step-result-ready fact as a self-loop move on the session machine.

        The detail names the session, because a folder can finish after its
        session has ended. It also carries what the folder's ``result.json``
        records about the step: the measured facts of each video track, and
        the time the step took to generate, so a consumer has them without
        reading the folder.
        """
        self._sm.send(
            SessionEvent.STEP_RESULT_READY,
            session_id=saved.session_id,
            step=saved.step,
            files=list(saved.files),
            usage=[entry.to_dict() for entry in saved.usage],
            generate_s=saved.generate_s,
        )

    def _on_artifact_submitted(self, artifact: SubmittedArtifact) -> None:
        """Journal an artifact that is complete on disk, hopping onto the loop.

        The store fires this from the worker thread the model submitted it on, so
        the emit is scheduled on the runtime loop where the egress journal is
        single-writer.
        """
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._emit_artifact_submitted, artifact)

    def _emit_artifact_submitted(self, artifact: SubmittedArtifact) -> None:
        """Journal an artifact-submitted fact as a self-loop move on the session machine.

        The detail names the session, because the model can submit an artifact
        while it finishes a session that has ended. It leaves out the metadata,
        which the model sizes: the journal keeps its history in memory.
        """
        self._sm.send(
            SessionEvent.ARTIFACT_SUBMITTED,
            session_id=artifact.session_id,
            path=artifact.path,
            files=list(artifact.files),
        )

    def _on_model_failure(self, error: BaseException) -> None:
        """End the session for a model that crashed, hopping onto the loop.

        The model reports its run-loop crash from its own thread, so the
        terminal move is scheduled on the runtime loop, where the state machine
        and the egress journal are single-writer.
        """
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(
                self._evict_on_failure, _error_text(error), _lost_model_server(error)
            )

    def _evict_on_failure(self, error: str, lost_model_server: bool) -> None:
        """Evict the session to terminated, carrying the crash as its reason."""
        detail: dict[str, Any] = {"reason": EndReason.ERROR, "error": error}
        if lost_model_server:
            detail["cause"] = EvictionCause.MODEL_SERVER_LOST
        self._sm.send(SessionEvent.EVICTION, **detail)

    def _on_session_done(self) -> None:
        """End the wait for the model to handle a session's end, hopping onto the loop.

        The hop puts it behind every fact the hook journalled the same way, so
        those are on the egress stream before the session unwinds to ready.
        """
        loop = self._loop
        if loop is not None:
            # The model's loop can outlive the runtime's at shutdown.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._model_done.set)

    def _stop_waiting_for_model(self) -> None:
        """Let a closing session finish without its hook, now and from here on."""
        self._waits_for_model = False
        self._model_done.set()

    def _fail_initialization(self, error: BaseException) -> None:
        """End a boot whose model did not come up, carrying the error as its detail."""
        self._sm.send(SessionEvent.INITIALIZATION_FAIL, error=_error_text(error))

    def _on_chunk_ready(self, recording_id: str, idx: int) -> None:
        """Journal a recording segment once it closes, hopping onto the loop.

        The recorder fires this from its own watcher thread, so the emit is
        scheduled on the runtime loop where the egress journal is single-writer.
        """
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._emit_chunk_ready, recording_id, idx)

    def _emit_chunk_ready(self, recording_id: str, idx: int) -> None:
        """Journal a chunk-ready fact as a self-loop move on the session machine."""
        self._sm.send(SessionEvent.CHUNK_READY, recording_id=recording_id, idx=idx)

    # -- session control (driven by the HTTP routes) --------------------------

    def start_session(self, params: Mapping[str, Any]) -> None:
        """Open a session, moving it from ready to waiting for a client.

        The session id is fixed (:data:`SESSION_ID`), so this only drives the
        state machine. The start is **not** idempotent: it is legal only from
        ``READY``, and a request from any other state — the model still loading
        (``CREATED``), a session already open, a previous one still ``CLOSING``,
        or a ``TERMINATED`` process — is rejected without touching the session.
        The rejection surfaces the current state so the caller can report the
        precise reason. The parameters seed the session's initial state.

        A ``session_id`` in *params* is adopted as this session's own id: the id
        its recording is stored and addressed under, and the id stamped on every
        log record the session writes. A caller can therefore align both clips and
        logs with the id it knows the session by. Absent one, a fresh id is minted
        per session so sequential recordings never overwrite each other. The id is
        resolved as the machine accepts the start, so a rejected request leaves a
        live session's id untouched. The transport session id is unaffected: it is
        always :data:`SESSION_ID`.

        The body may also carry ``starting_input``, ``steps``, and
        ``generation`` (see :mod:`reactor_runtime.runner.session_start`). A
        stepped generation is refused for a model that cannot run one (see
        :meth:`_check_generation`). Their shape, and each
        starting command against the model's contract, are checked before the
        session moves, so a body the model could not apply is rejected without
        touching the session (see :meth:`_check_starting_input`). A session that has either one
        connects the system client as it starts (see
        :mod:`reactor_runtime.runner.system_client`). A session with ``steps``
        then opens streaming; one with only a starting input stays waiting for
        a client.

        Args:
            params: The initial session parameters supplied by the caller.

        Raises:
            InvalidSessionStartError: If a session-shaping key has the wrong
                shape, or a starting command fails the model's contract.
            SessionTransitionError: If the session is not in a startable state.
        """
        start = parse_session_start(params)
        self._check_generation(start)
        self._check_starting_input(start)
        if not self._sm.send(SessionEvent.START_SESSION, params=dict(params)):
            raise SessionTransitionError("start", self._sm.current_state)
        self._offer_epochs.session_started()
        self._reply_routes.clear()
        self._model_metrics.session_started()
        self._begin_session_inputs()

    def _check_generation(self, start: SessionStart) -> None:
        """Refuse a stepped session for a model that cannot run one.

        Only the default step loop of ``ReactorApp`` runs a step per request. A
        model that drives its own ``run()``, a ``ReactorPipeline`` among them,
        is refused rather than started in a mode it would ignore, and so is a
        model that overrides ``submit_command()``, which drops the step request
        a command belongs to.

        Raises:
            InvalidSessionStartError: Naming the model and why it cannot step.
        """
        if start.generation is not Generation.STEPPED or self._bridge is None:
            return
        if not self._bridge.supports_stepped:
            raise InvalidSessionStartError(
                f"generation 'stepped' needs a model that runs the default ReactorApp step "
                f"loop and command path; {self._bridge.contract.model} drives its own run() "
                f"or overrides submit_command()"
            )

    def _check_starting_input(self, start: SessionStart) -> None:
        """Refuse a starting input whose commands the model's contract rejects.

        Each command is checked as a client's would be: it must exist, carry
        only arguments it declares, and give each one a value of the right
        type within its constraints. The check reads nothing but the command
        and the contract, so it runs before the session starts and a session
        that starts never has a starting command refused for its arguments.
        An upload argument is checked as a reference only; its bytes arrive
        after the start and are resolved when the command runs.

        Raises:
            InvalidSessionStartError: Naming the first refused command, by its
                key in the body, and why.
        """
        starting = start.starting_input
        if starting is None or self._bridge is None:
            return
        # Each state key runs as the set_<key> command its field generates.
        checks = [
            (f"starting_input.state.{key}", f"set_{key}", {key: value})
            for key, value in starting.state.items()
        ]
        checks += [
            (f"starting_input.commands[{index}]", command.command, dict(command.data))
            for index, command in enumerate(starting.commands)
        ]
        refusal = self._first_refusal(checks)
        if refusal is not None:
            raise InvalidSessionStartError(refusal)

    def _first_refusal(self, checks: list[tuple[str, str, dict[str, Any]]]) -> str | None:
        """Return why the first of *checks* fails the contract, or ``None`` when none does.

        Each check is ``(key, command name, arguments)``; the reason names the
        key the caller wrote the command under, and the field that failed.
        """
        assert self._bridge is not None
        for key, name, args in checks:
            outcome = self._bridge.check_command(name, args)
            if not outcome.accepted:
                return outcome.refusal(key)
        return None

    def stop_session(self, *, moderated: bool = False, reason: str = "") -> None:
        """Close the active session, leaving the model loaded and ready again.

        Not idempotent, like :meth:`start_session`: a stop is legal only from a
        running state, so one with no running session (``READY``/``CREATED``),
        a session already ``CLOSING``, or a ``TERMINATED`` process is rejected
        and surfaces the current state.

        A moderated stop is a content-moderation verdict against the session:
        it ends with :attr:`~reactor_runtime.core.model.EndReason.MODERATED`
        and the clients are told why before their connections close.

        *reason* is the platform's human-readable description of why the
        session is ending (for example ``"Session ended: the model was
        updated."``). When set, the clients receive a session-ended notice
        carrying it verbatim before their connections close. A moderated stop
        outranks it: a stop carrying both sends only the moderation notice.
        Delivery is best-effort: a session with no live client, or a send that
        fails, is logged and the stop runs regardless.

        Args:
            moderated: Whether the stop enforces a moderation verdict.
            reason: The platform's close reason, empty for a plain stop.

        Raises:
            SessionTransitionError: If there is no running session to stop.
        """
        end_reason = EndReason.MODERATED if moderated else EndReason.STOPPED
        detail: dict[str, Any] = {"reason": end_reason}
        if reason:
            detail["close_reason"] = reason
        if not self._sm.send(SessionEvent.STOP_SESSION, **detail):
            raise SessionTransitionError("stop", self._sm.current_state)

    def new_conn_id(self, transport: str) -> ConnId:
        """Mint a fresh connection id and claim it for *transport*.

        The connection manager is the single owner of the id namespace, so the
        runner forwards rather than keeping a second counter that could diverge.
        """
        return self._connections.new_conn_id(transport)

    def claim_conn_id(self, conn_id: ConnId, transport: str) -> bool:
        """Claim *conn_id* for *transport*, unless another transport holds it.

        Returns:
            Whether the claim is new.

        Raises:
            ConnectionIdClaimedError: If another transport holds *conn_id*.
        """
        return self._connections.claim_conn_id(conn_id, transport)

    def release_conn_id(self, conn_id: ConnId, transport: str) -> None:
        """Release a new claim on *conn_id* whose connection *transport* refused."""
        self._connections.release_conn_id(conn_id, transport)

    def connection_failed(self, conn_id: ConnId, transport: str, reason: str) -> None:
        """Journal a connection a transport could not open, as an ``error`` entry.

        The entry carries *reason*, the connection's id, and the transport, so
        a reader of ``/events`` learns why the connection it asked for never
        opened. The session itself is left as it was.

        A failure for a connection admitted in an earlier session, or reported
        after its session moved on, is logged and not journalled, the same
        way :meth:`connection_opened` refuses a wire that connects too late:
        it belongs to a session that is over. So is a failure from a transport
        that no longer holds the id: claims end with their session, and a
        connection of the next session may have the id now, with its own stamp.
        """
        if self._connections.claim_holder(conn_id) != transport:
            logger.info(
                "a connection of an earlier session could not be opened",
                conn_id=conn_id,
                transport=transport,
                reason=reason,
            )
            return
        stale_epoch = self._offer_epochs.consume(conn_id)
        if self._sm.current_state in _STALE_CONNECTION_STATES or stale_epoch:
            logger.info(
                "a connection of an earlier session could not be opened",
                conn_id=conn_id,
                transport=transport,
                reason=reason,
            )
            return
        logger.info(
            "a connection could not be opened", conn_id=conn_id, transport=transport, reason=reason
        )
        self._sm.send(SessionEvent.ERROR, message=reason, conn_id=conn_id, transport=transport)

    def _selected_transport(self) -> dict[str, str]:
        """Name WebRTC, at the version its router registered, as the session's transport."""
        for transport in self._transports:
            if transport["protocol"] == "webrtc":
                return dict(transport)
        return {"protocol": "webrtc", "version": _WEBRTC_TRANSPORT_VERSION}

    def add_transport(self, protocol: str, version: str) -> None:
        """Record a transport this runtime serves, for the descriptor's ``transports`` list."""
        self._transports.append({"protocol": protocol, "version": version})

    def session_epoch(self) -> int:
        """Return the number of the live session's epoch, which changes at every session start."""
        return self._offer_epochs.current

    def livekit_config(self) -> LiveKitConfig:
        """Return how a LiveKit room reaches the model: the manifest's block over the class's."""
        return self._livekit

    def offer_admitted(self, conn_id: ConnId) -> None:
        """Stamp an admitted offer with the session it was admitted into.

        A transport calls this as it accepts a connection offer. The stamp is
        compared when the wire connects: negotiation is asynchronous, so a wire
        can reach its connected state after its session ended, and if the next
        session is already running by then the state alone looks valid. A
        re-offer on the same id restamps it.
        """
        self._offer_epochs.stamp(conn_id)

    def require_session_running(self, sid: str) -> None:
        """Admit a request only against the live, correctly-addressed session.

        Args:
            sid: The session id the request addressed.

        Raises:
            SessionNotRunningError: If no session is currently live.
            UnknownSessionError: If *sid* is not this runtime's session id.
        """
        if self._sm.current_state not in _RUNNING_STATES:
            raise SessionNotRunningError
        if sid != self._session_id:
            raise UnknownSessionError

    def track_map(self) -> Mapping[str, Any]:
        """Return the model's declared track manifest for connection setup.

        Empty until the model is loaded; a transport reads it to negotiate the
        media a connection carries.
        """
        if self._bridge is None:
            return {}
        return {
            name: {
                "kind": info.kind.value,
                "direction": info.direction.value,
                "rate": info.rate,
            }
            for name, info in self._bridge.contract.tracks.items()
        }

    # -- read-only surface (read by the HTTP route groups) --------------------

    @property
    def events(self) -> EventStream:
        """The egress journal an HTTP egress route streams out."""
        return self._events

    @property
    def uploads(self) -> UploadStore:
        """The upload store the HTTP upload routes write into and the runner reads."""
        return self._uploads

    @property
    def recorder(self) -> Recorder:
        """The recorder the HTTP clip routes read and the runner drives."""
        return self._recorder

    @property
    def step_store(self) -> StepStore | None:
        """The store saved steps are kept in, or ``None`` when step results are off."""
        return self._step_store

    @property
    def artifact_store(self) -> ArtifactStore:
        """The store the artifacts a model submits are kept in."""
        return self._artifact_store

    def descriptor(self) -> dict[str, Any]:
        """Describe the session in the shape the client validates against.

        The client requires a fixed session shape — ``cluster``, ``model``,
        ``server_info``, and a ``capabilities`` block it builds its transceivers
        from — and names track directions from the client's perspective, the
        mirror of the model's. This renders that shape from the model's
        contract; ``model`` and ``capabilities`` fill in once the model is
        loaded. The ``commands`` list is intentionally empty here — a client
        reads the model's command contract from the ``/schema`` endpoint, not
        from the session descriptor. ``capabilities.protocol_version`` names
        the wire version the runtime speaks, ``"v1"``. Each input track in
        ``capabilities`` carries ``"streams": true``: it takes streams a client
        pushes on the data channel (see ``TrackFrames.stream_id`` in the wire
        protocol).
        Output tracks carry no ``streams`` field.

        ``selected_transport`` names WebRTC, the transport a client connects
        over by default, and ``transports`` lists every transport the runtime
        serves, each as ``{"protocol": ..., "version": ...}``.
        ``generation`` names how the live session generates, ``"streamed"`` or
        ``"stepped"``, and reads ``"streamed"`` outside a session.
        ``recording.enabled`` says whether the session is recorded: false for a
        stepped session, which is never recorded, for a model that declares no
        output video track, and for a model that turns recording off.
        """
        starting = self._session_start.starting_input
        running = self._sm.current_state in _RUNNING_STATES
        generation = self._session_start.generation if running else Generation.STREAMED
        # Before the model loads its tracks are unknown, so only the config decides.
        emits_video = self._bridge is None or TrackKind.VIDEO in self._output_kinds.values()
        descriptor: dict[str, Any] = {
            "session_id": self._session_id,
            "state": self._sm.current_state.name.lower(),
            "cluster": _CLUSTER,
            "model": {"name": ""},
            "server_info": {"server_version": _server_version()},
            "selected_transport": self._selected_transport(),
            "transports": [dict(transport) for transport in self._transports],
            "recording": {
                "enabled": self._cfg.recording.enabled
                and generation is Generation.STREAMED
                and emits_video,
                "chunk_seconds": self._cfg.recording.chunk_seconds,
            },
            "step_results": {"enabled": self._cfg.step_results.enabled},
            # Always present, so a client can tell a runtime that honours the
            # start's ``generation`` from one that ignores the key. Outside a
            # session it names the mode a start without the key gets.
            "generation": generation.value,
        }
        if starting is not None and running:
            descriptor["starting_input"] = {"applied": len(starting.as_commands())}
        if self._bridge is None:
            return descriptor
        contract = self._bridge.contract
        descriptor["model"] = {"name": self._cfg.model_name or contract.model}
        descriptor["capabilities"] = {
            "protocol_version": ProtocolVersion.V1.value,
            "tracks": [
                {
                    "name": name,
                    "kind": info.kind.value,
                    "direction": _CLIENT_DIRECTION[info.direction.value],
                    **({"streams": True} if info.direction is TrackDirection.IN else {}),
                }
                for name, info in contract.tracks.items()
            ],
            "commands": [],
        }
        return descriptor

    def schema(self) -> dict[str, Any]:
        """Return the model's command contract as an OpenAPI document.

        The full per-model contract a client uses to drive the model, served by
        the ``/schema`` route. Empty until the model is loaded.
        """
        if self._bridge is None:
            return {}
        return self._render_schema()

    # -- internals ------------------------------------------------------------

    def _render_schema(self) -> dict[str, Any]:
        """Render the loaded model's contract as an OpenAPI document.

        Titled with the name the manifest publishes the model under, so the
        document a client reads over the wire is the one the schema command
        renders from the same directory.
        """
        assert self._bridge is not None
        contract = self._bridge.contract
        return contract.render_schema(name=self._cfg.model_name).to_openapi()

    async def _submit_client_command(self, command: InboundCommand) -> None:
        """Submit a client's command once the session's starting input is submitted.

        A client that connects while the starting input still runs, for
        example while a starting command waits for its upload, has its commands
        held until the list is done, so the model sees the starting input first.
        In a stepped session a command also takes its place in the connection's
        step order, so a step request sent after a command that waits for an
        upload does not run before it.
        """
        held_from = time.monotonic()
        if command.conn_id is None or self._session_start.generation is not Generation.STEPPED:
            await self._starting_input_done.wait()
            await self._submit_command(command, held_ms=(time.monotonic() - held_from) * 1000.0)
            return
        async with self._steps.order.hold(command.conn_id):
            await self._starting_input_done.wait()
            await self._submit_command(command, held_ms=(time.monotonic() - held_from) * 1000.0)

    async def _submit_command(
        self,
        command: InboundCommand,
        *,
        upload_wait: float = _UPLOAD_RESOLVE_TIMEOUT_SECONDS,
        held_ms: float = 0.0,
    ) -> str | None:
        """Submit a decoded command to the model through the bridge.

        Each upload the command references is resolved to its bytes through the
        store and merged into the arguments before validation, so the model
        receives a file rather than a reference. A reference arrives one of two
        ways: beside the arguments, keyed by parameter name, which is how a
        single top-level file travels; or inline in an argument as a mapping
        with an ``upload_id``, which is the only way a file nested in a list,
        dict, or dataclass can travel and is accepted for a single file too.
        Inline references are found by
        walking the command's declared types, never by inspecting values, so a
        mapping of the model's own that carries an ``upload_id`` key is left
        alone. A command that references an upload the store cannot produce,
        in either form, is journalled as an error and dropped rather than
        submitted half-resolved. An accepted command is journalled on
        the egress stream so a consumer can audit or moderate it; a command the
        contract rejects is journalled as an error instead and never reaches the
        model. The journalled argument record carries the scalar arguments, never
        the resolved file bytes. Each upload waits for its bytes until none of
        them arrive for *upload_wait* seconds, so a transfer that keeps
        delivering, however slowly, is waited for until it completes or the
        session ends.

        This is also where the command instruments are recorded, because the
        branches below are the outcomes a command that reached the runtime can
        have. The guard above is not one of them: a command arrives over a
        connection, a connection needs a running session, and a session needs a
        loaded model, so a client cannot reach this method before the bridge
        exists.

        Returns:
            Why the command was refused before it reached the model, or
            ``None`` when the model received it.
        """
        if self._bridge is None:
            return None
        label = self._command_label(command.name)
        inline = self._inline_upload_fields(command.name, command.args)
        resolve_started = time.monotonic()
        try:
            args = await self._resolve_command_uploads(
                command.name, command.args, command.uploads, upload_wait
            )
        except UnknownUploadError:
            self._command_metrics.unresolved_upload(label)
            refusal = f"command {command.name!r} references an unresolved upload"
            self._sm.send(SessionEvent.ERROR, message=refusal)
            if command.conn_id is not None:
                self._reject_command(
                    command.conn_id, command.request_id, UNRESOLVED_UPLOAD, refusal
                )
            return refusal
        # The wait for a client's bytes is the client's latency, so ingress starts
        # again where that wait ended. Counted whole, one command with a file
        # parameter reports the upload and hides the runtime's own cost.
        started_at = command.received_at
        if command.uploads or inline:
            started_at += time.monotonic() - resolve_started
        outcome = await self._bridge.submit_command(
            command.name,
            args,
            conn_id=command.conn_id,
            request_id=command.request_id,
            received_at=started_at,
            held_ms=held_ms,
        )
        if outcome.accepted:
            self._command_metrics.accepted(label, since=started_at)
            self._sm.send(
                SessionEvent.COMMAND,
                name=command.name,
                args=dict(command.args),
                conn_id=command.conn_id,
            )
            return None
        self._command_metrics.rejected(label, since=started_at)
        refusal = f"command {command.name!r} rejected ({outcome.field}: {outcome.reason})"
        self._sm.send(SessionEvent.ERROR, message=refusal)
        if command.conn_id is not None:
            self._reject_command(
                command.conn_id,
                command.request_id,
                INVALID_COMMAND,
                outcome.reason or "command rejected",
            )
        return refusal

    async def _resolve_command_uploads(
        self,
        name: str,
        raw_args: Mapping[str, Any],
        uploads: Mapping[str, str],
        upload_wait: float,
    ) -> dict[str, Any]:
        """Return command *name*'s arguments with every upload it references resolved to a file.

        A command that references no upload returns without waiting.

        Raises:
            UnknownUploadError: An upload's bytes were not complete, and none
                of them arrived for *upload_wait* seconds.
        """
        args = dict(raw_args)
        inline = self._inline_upload_fields(name, args)
        for param, upload_id in uploads.items():
            args[param] = await self._fetch_upload(upload_id, upload_wait)

        async def fetch(upload_id: str) -> UploadedFile:
            return await self._fetch_upload(upload_id, upload_wait)

        for param, spec in inline.items():
            args[param] = await resolve_uploads(spec, args[param], fetch)
        return args

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run *coro* as a task on the runtime loop that the runner tracks until it ends."""
        task = asyncio.get_running_loop().create_task(coro)
        self._inbound.add(task)
        task.add_done_callback(self._inbound.discard)

    def _inline_upload_fields(self, name: str, args: Mapping[str, Any]) -> dict[str, TypeSpec]:
        """Return the present arguments of command *name* whose type carries an upload.

        The contract decides which fields to walk: a field typed as an upload,
        or as a container holding one, may hold inline references and is
        returned with its declared type; every other field is not. An unknown
        command has no fields to walk and is left for the bridge to reject.
        """
        if self._bridge is None:
            return {}
        spec = self._bridge.contract.commands.get(name)
        if spec is None:
            return {}
        return {
            param: field.spec
            for param, field in spec.command.__command_fields__.items()
            if param in args and declares_upload(field.spec)
        }

    async def _fetch_upload(
        self, upload_id: str, wait_seconds: float = _UPLOAD_RESOLVE_TIMEOUT_SECONDS
    ) -> UploadedFile:
        """Read one upload, waiting until none of its bytes arrive for *wait_seconds*."""
        return await self._uploads.fetch(upload_id, wait_seconds=wait_seconds)

    def _command_label(self, name: str) -> str:
        """Return a command name that is safe to label a metric with.

        A client puts any string in a command frame, and a label value that a
        client chooses is a label value without a bound. The names the model
        declares are bounded, so a declared name labels itself and every other
        name shares one series.
        """
        if self._bridge is not None and name in self._bridge.contract.commands:
            return name
        return UNKNOWN_COMMAND

    async def _dispatch_file_uploaded(self, conn_id: ConnId, upload_id: str) -> None:
        """Fetch an out-of-band upload and hand it to the model as a reactor event.

        An upload the store cannot produce is journalled as an error and dropped;
        a resolved one crosses into the model as a trusted :class:`FileUploaded`.
        """
        if self._bridge is None:
            return
        try:
            file = await self._fetch_upload(upload_id)
        except UnknownUploadError:
            self._sm.send(
                SessionEvent.ERROR, message=f"file upload {upload_id!r} could not be resolved"
            )
            return
        self._bridge.dispatch_reactor_event(FileUploaded(file=file, conn_id=conn_id))

    def _codec_for(self, version: ProtocolVersion) -> Codec:
        """Return the codec for *version*, building and caching it on first use."""
        codec = self._codecs.get(version)
        if codec is None:
            codec = select(version)
            self._codecs[version] = codec
        return codec

    def _emit_media(self, chunk: MediaChunk) -> None:
        """Fan one emitted media chunk out to the recorder and the connections.

        Called off the model loop (emit dispatches to a worker thread). Both
        consumers bound their queue the same way — never below the emission
        being handed over — so a whole chunk fits each of them and the fan-out
        costs the producer nothing while they keep up. A consumer that falls
        behind honours ``chunk.wait``, and a chunk emitted with ``drop=True``
        leaves every consumer non-blocking.

        The connections are served first so the archive is never in front of
        the session. A pacer that makes the producer wait is throttling it to
        the playout rate it asked for, and drains on its own thread meanwhile;
        the recorder's wait is bounded instead, because an encoder can stall
        outright. Feeding the recorder second keeps that bounded stall off the
        live path, and leaves its queue the whole broadcast to drain into.

        A stepped session streams nothing: its media reaches the client in each
        step's result, so a chunk emitted during one goes to no consumer.
        """
        if self._session_start.generation is Generation.STEPPED:
            return
        for track in chunk.bundle.tracks:
            self._model_metrics.emitted(track, chunk.n_frames)
            # A chunk the model emitted for an earlier session (from its
            # session-end hook, say, after the next session started) still
            # plays out, but it is not this session's output.
            self._model_output.emitted(track, chunk.n_frames, chunk.session)
        # A chunk is judged by the flushes the model had asked for when it
        # emitted it, not when it got here: one emitted just before a flush can
        # reach this point after the flush, and must not play.
        generation = self._media_generation if chunk.flushes is None else chunk.flushes
        sent = self._connections.broadcast_media(
            dataclasses.replace(chunk, cut=functools.partial(self._cut, generation)),
            abort=lambda: self._full_flush_at > generation,
        )
        # Media from an earlier session (its session-end hook, say) reached
        # nobody for this session's steps.
        if chunk.session is None or chunk.session == self._sessions_posted:
            with self._step_recipients_lock:
                self._step_recipients.update(sent)
        # The archive takes the whole chunk even when a flush cut the broadcast
        # short: a playout cut is not an archive boundary.
        self._recorder.on_chunk(chunk)

    def _flush_media(self, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        """Drop queued media in every connection, then cut playout to black or hold it.

        The model's ``output.flush()`` lands here. With *tracks*, only those
        tracks are dropped. The recorder is not flushed: its stream is the
        session's archive, and a playout cut is not an archive boundary.
        """
        generation = self._media_generation + 1
        if tracks is None:
            self._full_flush_at = generation
        else:
            self._track_flush_at = MappingProxyType(
                {**self._track_flush_at, **dict.fromkeys(tracks, generation)}
            )
        self._media_generation = generation
        self._connections.flush_media(hold=hold, tracks=tracks)

    def _cut(self, generation: int, frame: MediaBundle) -> MediaBundle | None:
        """What the flushes since *generation* leave of *frame*: ``None`` when nothing.

        A connection's pacer calls it under its own lock right before queueing
        the frame. A flush is recorded here before any connection is flushed,
        so a frame is either queued before the pacer's flush, which drops it,
        or cut here.
        """
        if self._full_flush_at > generation:
            return None
        flushed = {name for name, at in self._track_flush_at.items() if at > generation}
        if not flushed:
            return frame
        kept = frame.without(flushed)
        return kept if kept.tracks else None

    def _set_media_rate(self, fps: float) -> None:
        """Re-pace every connection now and remember the rate for new ones."""
        self._media_rate = fps
        self._connections.set_media_rate(fps)

    def _set_media_depth(self, depth: int) -> None:
        """Bound every connection's queue now and remember it for new ones."""
        self._media_depth = depth
        self._connections.set_media_depth(depth)

    def _broadcast_message(self, message: ModelMessage) -> None:
        """Broadcast a model message, encoded for each connection's codec.

        When step results are on, the message is also kept for the next saved
        step's ``result.json``. The model broadcasts and reports steps from its
        own thread, so a message lands with the step it was sent before.
        """
        wire = message.to_wire_format()
        data = wire["data"]
        if self._step_store is not None:
            with self._step_messages_lock:
                self._step_messages.append(wire)
        self._connections.broadcast(
            lambda version: self._codec_for(version).encode_model_message(message.name, data)[1],
            observe=lambda observer: observer.message_sent(message.name, data, None),
        )

    def _send_addressed(
        self,
        conn_id: ConnId,
        message: ModelMessage | CommandFailure | None,
        request_id: str | None,
    ) -> None:
        """Send a model's reply to one connection, in its codec, correlated.

        A :class:`CommandFailure` is a handler's reported failure and travels as
        an error frame. A ``None`` message is the bodyless acknowledgement of a
        command whose handler returned nothing. Both are sent only when there is
        a request id to correlate, so every response the client receives can be
        matched to the command that caused it, and both are withheld from legacy
        clients, whose commands are fire-and-forget. A failure is journalled
        either way, so a reply the client cannot be told about is still auditable.
        A connection that observes messages also receives each of the three as
        plain data.
        """
        if isinstance(message, CommandFailure):
            self._on_handler_failure(message, conn_id, request_id)
            if request_id is not None:
                self._reject_command(conn_id, request_id, message.code, message.message)
            return
        route = self._reply_route(conn_id, request_id)
        if message is None:
            if request_id is None or route is ReplyRoute.NONE:
                return

            def acknowledge(observer: MessageObserver) -> None:
                observer.command_acknowledged(request_id)

            if route is ReplyRoute.OBSERVER:
                self._connections.observe(conn_id, acknowledge)
                return
            self._connections.send_command_ack(
                conn_id,
                lambda version: self._codec_for(version).encode_command_ack(request_id)[1],
                observe=acknowledge,
            )
            return
        if route is ReplyRoute.NONE:
            return
        data = message.to_wire_format()["data"]

        def observe(observer: MessageObserver) -> None:
            observer.message_sent(message.name, data, request_id)

        if route is ReplyRoute.OBSERVER:
            self._connections.observe(conn_id, observe)
            return
        self._connections.send(
            conn_id,
            lambda version: self._codec_for(version).encode_model_message(
                message.name, data, request_id=request_id
            )[1],
            observe=observe,
        )

    def _reply_route(self, conn_id: ConnId, request_id: str | None) -> ReplyRoute:
        """Take where the answer to *request_id* on *conn_id* goes; it is answered once."""
        if request_id is None:
            return ReplyRoute.PROTOCOL
        return self._reply_routes.pop((conn_id, request_id), ReplyRoute.PROTOCOL)

    def _on_handler_failure(
        self, failure: CommandFailure, conn_id: ConnId, request_id: str | None
    ) -> None:
        """Journal a handler's failure, hopping onto the loop.

        The model reports the failure from its own thread, so the journal move is
        scheduled on the runtime loop, where the state machine and the egress
        journal are single-writer.

        A failure that may fail the session's remaining steps takes the
        messages the model broadcast before it here, on the model's thread, so
        a step the model reports before the loop runs the failure cannot take
        them with it.
        """
        captured: tuple[dict[str, Any], ...] = ()
        if self._step_store is not None and self._fails_remaining_steps(conn_id, request_id):
            with self._step_messages_lock:
                captured = tuple(self._step_messages)
                self._step_messages.clear()
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(
                self._emit_handler_failure, failure, conn_id, request_id, captured
            )

    @property
    def _runs_unattended(self) -> bool:
        """Whether the session generates its steps with no client of its own.

        A streamed session with a step count does: the system client occupies
        it and the model streams until the steps are done. A stepped session
        steps only when a client asks, so with or without a step count it
        waits for a client, and its orphan timer runs, as any live session's
        does.
        """
        start = self._session_start
        return start.steps is not None and start.generation is not Generation.STEPPED

    def _fails_remaining_steps(self, conn_id: ConnId, request_id: str | None) -> bool:
        """Whether a failure of this command ends a session with a step count.

        Only one of the live session's own starting commands does: a real
        client's failed command, or one from an earlier session, only answers
        its caller.
        """
        return (
            self._runs_unattended
            and conn_id == SYSTEM_CONN_ID
            and request_id in self._starting_request_ids
        )

    def _emit_handler_failure(
        self,
        failure: CommandFailure,
        conn_id: ConnId,
        request_id: str | None,
        captured: tuple[dict[str, Any], ...] = (),
    ) -> None:
        """Journal a handler failure as a self-loop move on the session machine.

        Carries the connection and the request id so the entry lines up with the
        :attr:`SessionEvent.COMMAND` move that admitted the command, rather than
        leaving an operator to match the two by timestamp.

        In a session with a step count, a failure of one of its own starting
        commands, whether the handler raised
        :class:`~reactor_runtime.CommandError` or any other
        exception, means the session cannot do what it was started for: its
        remaining steps are recorded with the failure's message and the session
        ends (see :meth:`_fail_remaining_steps`). A failure of a command a real
        client sent only answers that client.
        """
        self._sm.send(
            SessionEvent.ERROR,
            message=f"command handler failed ({failure.code}: {failure.message})",
            conn_id=conn_id,
            request_id=request_id,
        )
        limit = self._session_start.steps
        if (
            limit is not None
            and self._fails_remaining_steps(conn_id, request_id)
            and self._sm.current_state in _RUNNING_STATES
        ):
            logger.info(
                "a starting command's handler failed; failing the remaining steps",
                code=failure.code,
                first=self._steps_completed + 1,
                last=limit,
            )
            self._fail_remaining_steps(limit, failure.message, captured)

    def _reject_command(self, conn_id: ConnId, request_id: str, code: str, detail: str) -> None:
        """Answer a command with an error, correlated by *request_id*.

        Covers a payload the contract rejects, an upload that cannot be
        resolved, and a handler that raised. The reply is withheld from legacy
        clients, whose commands are fire-and-forget. A connection that observes
        messages receives the failure as plain data. A command a transport
        handed up off the protocol path is answered where it asked.
        """
        route = self._reply_route(conn_id, request_id)
        if route is ReplyRoute.NONE:
            return

        def fail(observer: MessageObserver) -> None:
            observer.command_failed(request_id, code, detail)

        if route is ReplyRoute.OBSERVER:
            self._connections.observe(conn_id, fail)
            return
        self._connections.send_command_ack(
            conn_id,
            lambda version: self._codec_for(version).encode_command_error(request_id, code, detail)[
                1
            ],
            observe=fail,
        )

    def _broadcast_moderation_notice(self) -> None:
        """Tell every client the session is ending on a moderation verdict.

        Broadcast synchronously as the session enters ``CLOSING``, before the
        connection teardown is spawned, so the frame is queued on each ordered
        channel ahead of its close and the client sees the verdict rather than a
        bare disconnect.
        """
        self._connections.broadcast_response(
            lambda version: self._codec_for(version).encode_moderation(
                action="terminate",
                message="Session terminated due to policy violation.",
            )
        )

    def _broadcast_session_ended(self, reason: str) -> None:
        """Tell every client why the platform is ending the session.

        *reason* is the platform-authored, human-readable description and is
        delivered verbatim. Broadcast synchronously as the session enters
        ``CLOSING``, before the connection teardown is spawned, so the frame is
        queued on each ordered channel ahead of its close and the client sees
        the reason rather than a bare disconnect. Best-effort by contract: a
        session with no live client or a broadcast that raises logs a warning,
        and the stop proceeds either way.
        """
        if self._connections.count == 0:
            logger.warning("no live client to notify of session end", reason=reason)
            return
        try:
            self._connections.broadcast_response(
                lambda version: self._codec_for(version).encode_session_ended(reason=reason)
            )
        except Exception:
            logger.warning(
                "failed to send session-ended notice; stopping anyway",
                reason=reason,
                exc_info=True,
            )

    def _dispatch_transition(self, transition: Transition) -> None:
        """Run every side effect a session transition drives, in one place.

        Each move is journalled on the egress stream as a single transition fact
        whose detail carries whatever the move recorded — a connection id, the
        negotiation answer, an end reason, or a journal signal's payload.
        Session-boundary and per-connection moves cross into the model as
        authoritative reactor events. State-entry side effects run only when the
        state actually changes, so a self-loop — a negotiation answer or a
        journal fact riding out during teardown — can never re-run them: a move
        that changes the state re-arms the orphan timer for the state just
        entered, so a session left without a client closes itself; entering
        ``CLOSING`` clears the session's uploaded files, tears the connections
        down, and, once they have closed and the model is done with the session,
        unwinds it to ready, carrying the end reason through; and entering
        ``TERMINATED`` asks the service to bring the process down, as a failure
        for an eviction that carries an error (a crashed model loop) and clean
        for any other end (a model that refused to load, or an idle eviction). A
        crash evicts straight to
        ``TERMINATED`` without passing through ``CLOSING``, so that move runs the
        same teardown on its way out — minus the ``CLEANUP_COMPLETE`` unwind,
        which would declare a dead model ready again. Real moves log at info; journal
        self-loops log at debug so a per-segment ``chunk_ready`` does not flood
        the log.

        The session boundary is where the session's recording id and its start
        shape resolve, off the start parameters, so a rejected start cannot
        touch them; both the log's
        session context and the recorder's directory read it from there. Binding
        the log context is also part of this boundary, so every record written
        while a session is live names it, the opening and the closing move
        included. A terminal move releases nothing — the process is exiting, and
        its last records belong to the session that brought it down. The log's state
        context re-stamps here too, before the move's own line, so a record
        reads the state the process was in when it was written.
        """
        if transition.is_session_start:
            params = transition.detail.get("params", {})
            self._recording_id = _recording_id_from(params)
            self._session_start = parse_session_start(params)
            set_session_id(self._recording_id)
            with self._step_messages_lock:
                self._step_messages.clear()
        if transition.from_state is not transition.to_state:
            _stamp_log_state(transition.to_state)
        log = logger.debug if transition.event in JOURNAL_EVENTS else logger.info
        # The fixed transport id (SESSION_ID) is deliberately not a field here:
        # one constant value per process carries nothing, and squatting on
        # session_id would mask the id the session is known by.
        log(
            "session transition",
            event=transition.event.name.lower(),
            from_state=transition.from_state.name.lower(),
            to_state=transition.to_state.name.lower(),
        )
        self._events.emit(TransitionEvent(transition))
        if self._bridge is not None:
            self._dispatch_reactor_events(transition, self._bridge)
        if (
            transition.is_session_start
            and self._bridge is not None
            and self._session_start.generation is Generation.STREAMED
        ):
            self._start_recorder()
        entered = transition.from_state is not transition.to_state
        if entered:
            self._reset_orphan_timeout(transition.to_state)
            self._sync_runtime_stats(transition.to_state)
        if entered and transition.to_state is SessionState.CLOSING and self._loop is not None:
            reason = transition.detail.get("reason", EndReason.STOPPED)
            close_reason = transition.detail.get("close_reason", "")
            # One stop, one notice: a moderation verdict outranks a close-reason
            # token, so a stop carrying both explains itself once.
            if reason is EndReason.MODERATED:
                self._broadcast_moderation_notice()
            elif close_reason:
                self._broadcast_session_ended(close_reason)
            self._uploads.clear()
            self._starting_input_done.set()
            self._client_stats.clear()
            self._spawn_teardown(self._close_session(reason))
        if entered and transition.to_state is SessionState.TERMINATED:
            self._stop_waiting_for_model()
            if transition.event is SessionEvent.EVICTION and self._loop is not None:
                self._uploads.clear()
                self._starting_input_done.set()
                self._spawn_teardown(asyncio.to_thread(self._recorder.stop))
                self._spawn_teardown(self._connections.close_all())
                self._steps.connections_closed()
                self._pushed_streams.reset()
            # The event decides the exit status, so a move's detail only says
            # what happened. An eviction for an error is a model loop that
            # crashed, and the process exits as a failure. Any other end exits
            # clean: a failed load refused to serve before it had anything to
            # serve, and an idle eviction was asked for.
            crashed = (
                transition.event is SessionEvent.EVICTION
                and transition.detail.get("reason") is EndReason.ERROR
            )
            self.request_shutdown(failure=crashed)

    def _begin_session_inputs(self) -> None:
        """Connect the system client and submit the starting input, as the session asks.

        Runs once the start has been applied, so ``SessionStarted`` is already
        posted to the model. A session with a starting input or a step count
        gets the system client next, so the model sees it connect before the
        first starting command arrives. Client commands wait until the list has
        been submitted. Only a start calls this, so a client that joins or
        reconnects later does not apply the list again.

        The system client occupies the session only when a streamed session has
        a step count, because it is then the session's only client and the
        session must stream until its steps are done. Any other session, a
        stepped one included, waits for a client: applying its starting input leaves it waiting, and
        its orphan timer keeps running from the start, as it does for any
        session that no client has joined yet.
        """
        done = asyncio.Event()
        self._starting_input_done = done
        self._steps_completed = 0
        self._starting_request_ids = set()
        self._steps_failed = False
        start = self._session_start
        if start.starting_input is not None or self._runs_unattended:
            self._connections.register(
                SystemConnection(), system=True, occupies=self._runs_unattended
            )
        if start.starting_input is None or self._loop is None:
            done.set()
            return
        commands = start.starting_input.as_commands()
        logger.info("applying the starting input", commands=len(commands))
        task = self._loop.create_task(self._apply_starting_input(commands, done))
        self._inbound.add(task)
        task.add_done_callback(self._inbound.discard)

    async def _apply_starting_input(
        self, commands: tuple[StartingCommand, ...], done: asyncio.Event
    ) -> None:
        """Submit each starting command on the normal command path, in order.

        A starting command is sent by the system client, and is validated, has
        its uploads resolved, and is journalled exactly as a client's command
        is. Its arguments were checked against the contract when the session
        started, so what can still fail here is what only running it shows,
        such as an upload whose bytes never arrive. In a session that waits for
        a client, that command is journalled as an error and the rest still
        run. A streamed session with a step count has no client to wait for a
        correction, so the first such command ends it with
        :attr:`~reactor_runtime.core.model.EndReason.START_REFUSED`, the
        refusal as its close reason, and the rest are not sent.
        One that names an upload waits for the bytes until none of them arrive
        for the orphan timeout (at least 10 s), because the caller seeds them only after the
        session has started, and a large file can take longer than that to
        arrive in full. The list stops when its session ends.

        Once the list is submitted, the system client leaves a session that
        waits for a client, so it waits for one of its own as any live session
        does. A streamed session with a step count keeps it until the end.
        Then :class:`StartingInputApplied` follows the last command into the
        model, which opens its step loop: no step runs before the starting
        input has landed, and a live session takes its first step only once a
        client of its own has joined.
        """
        upload_wait = max(self._cfg.orphan_timeout, _UPLOAD_RESOLVE_TIMEOUT_SECONDS)
        try:
            for command in commands:
                if self._starting_input_done is not done:
                    return
                if self._sm.current_state not in _RUNNING_STATES:
                    return
                request_id = uuid.uuid4().hex
                self._starting_request_ids.add(request_id)
                refusal = await self._submit_command(
                    InboundCommand(
                        name=command.command,
                        args=dict(command.data),
                        uploads={},
                        conn_id=SYSTEM_CONN_ID,
                        request_id=request_id,
                        received_at=time.monotonic(),
                    ),
                    upload_wait=upload_wait,
                )
                if (
                    refusal is not None
                    and self._runs_unattended
                    and self._starting_input_done is done
                    and self._sm.current_state in _RUNNING_STATES
                ):
                    logger.info(
                        "a starting command was refused; ending the session", reason=refusal
                    )
                    self._sm.send(
                        SessionEvent.STOP_SESSION,
                        reason=EndReason.START_REFUSED,
                        close_reason=refusal,
                    )
                    return
        finally:
            if self._starting_input_done is done and self._sm.current_state in _RUNNING_STATES:
                if not self._runs_unattended:
                    self._connections.drop(SYSTEM_CONN_ID)
                if self._bridge is not None:
                    self._bridge.dispatch_reactor_event(StartingInputApplied())
            done.set()

    def _start_recorder(self) -> None:
        """Arm the recorder for the session, best-effort.

        Recording reads the model's output through the media fan-out
        (:meth:`_emit_media`), so starting it only opens its directory and
        workers. Recording must never break the session: a recorder that fails to
        start logs and is left disabled rather than raising into the transition
        path.

        The recording is stored and addressed under the session's id when that
        id is a lowercase UUID. The recorder names a directory after it and
        takes no other shape, so a session started under any other id is
        recorded under a fresh UUID, which ``chunk_ready`` and every clip carry.
        """
        recording_id = self._recording_id
        if not is_session_id(recording_id):
            recording_id = str(uuid.uuid4())
            logger.info(
                "session id is not a lowercase UUID; recording it under a fresh id",
                recording_id=recording_id,
            )
        try:
            self._recorder.start(recording_id)
        except Exception:
            logger.exception("failed to start the recorder; continuing without recording")

    def _dispatch_reactor_events(self, transition: Transition, bridge: ModelBridge) -> None:
        """Cross session and connection facts into the model as reactor events.

        Lifecycle facts are authoritative — authored by the runtime, never the
        client — so they pass to the model unvalidated.
        """
        if transition.is_session_start:
            self._sessions_posted += 1
            # Before the model hears of the session: from then on its thread
            # can emit and save files, and every frame it emits for this session
            # counts.
            self._artifact_store.start_session(self._sessions_posted, self._recording_id)
            self._model_output.reset(self._sessions_posted)
            self._stages.reset()
            with self._step_recipients_lock:
                self._step_recipients.clear()
            self._model_input.reset()
            bridge.dispatch_reactor_event(
                SessionStarted(
                    self._session_id,
                    starting_input=self._session_start.starting_input is not None,
                    stepped=self._session_start.generation is Generation.STEPPED,
                    steps=self._session_start.steps,
                )
            )
        if transition.is_session_end:
            self._pushed_streams.reset()
            clear_session_id()
        if transition.event is SessionEvent.CONNECTION_OPENED:
            bridge.dispatch_reactor_event(
                ClientConnected(
                    transition.detail["conn_id"],
                    self._connections.count,
                    system=bool(transition.detail.get("system", False)),
                )
            )
        if transition.event is SessionEvent.CONNECTION_CLOSED:
            bridge.dispatch_reactor_event(
                ClientDisconnected(transition.detail["conn_id"], self._connections.count)
            )

    # -- orphan timeout + teardown --------------------------------------------

    def _reset_orphan_timeout(self, state: SessionState) -> None:
        """Re-arm the orphan timer for the state just entered.

        A session waiting for its first client or left without one (``WAITING`` /
        ``ORPHANED``) is given ``orphan_timeout`` seconds to gain a client before
        it times out and closes; entering any other state cancels the timer.
        """
        self._cancel_orphan_timeout()
        if state in (SessionState.WAITING, SessionState.ORPHANED):
            self._arm_orphan_timeout()

    def _arm_orphan_timeout(self) -> None:
        """Start the orphan timer, unless it is disabled or the loop is absent."""
        if self._loop is None or self._cfg.orphan_timeout <= 0:
            return
        self._orphan_task = self._loop.create_task(self._orphan_timeout())

    def _cancel_orphan_timeout(self) -> None:
        """Cancel a pending orphan timer, if any."""
        if self._orphan_task is not None:
            self._orphan_task.cancel()
            self._orphan_task = None

    async def _orphan_timeout(self) -> None:
        """Close a session that has stayed client-less past the orphan timeout."""
        try:
            await asyncio.sleep(self._cfg.orphan_timeout)
        except asyncio.CancelledError:
            return
        self._sm.send(SessionEvent.TIMEOUT, reason=EndReason.TIMED_OUT)

    # -- runtime stats --------------------------------------------------------

    def _sync_runtime_stats(self, state: SessionState) -> None:
        """Run the runtime stats reporter while a session runs, and only then."""
        if state in _RUNNING_STATES:
            if self._runtime_stats_task is None and self._loop is not None:
                self._runtime_stats_task = self._loop.create_task(self._report_runtime_stats())
        else:
            self._cancel_runtime_stats()

    def _cancel_runtime_stats(self) -> asyncio.Task[None] | None:
        """Cancel the runtime stats reporter, returning its task to await, if one ran."""
        task, self._runtime_stats_task = self._runtime_stats_task, None
        if task is not None:
            task.cancel()
        return task

    async def _report_runtime_stats(self) -> None:
        """Journal a ``runtime_stats`` reading on a fixed cadence until cancelled.

        A reading that fails to build is logged and skipped rather than ending
        the reporter: stats are best-effort, so one bad sample must not stop
        them for the rest of the session.
        """
        try:
            while True:
                await asyncio.sleep(self._runtime_stats_interval)
                try:
                    self._journal_runtime_stats()
                except Exception:
                    logger.warning("runtime stats reading failed", exc_info=True)
        except asyncio.CancelledError:
            return

    def _journal_runtime_stats(self) -> None:
        """Journal the runtime's own view of the session as one ``metric`` fact.

        The fact is a self-loop named ``runtime_stats``, the runtime's
        counterpart to a client's ``client_stats``: what the model emitted on
        each output track over the last window, and each connection's latest
        transport reading, in the metrics its transport names. Shaped by
        :func:`runtime_stats.to_detail`.
        """
        if self._sm.current_state not in _RUNNING_STATES:
            return
        self._sm.send(
            SessionEvent.METRIC,
            name="runtime_stats",
            session_id=self._recording_id,
            **runtime_stats.to_detail(
                observed_at_ms=int(time.time() * 1000),
                model_output=self._model_output.take(),
                output_kinds=self._output_kinds,
                readings=self._stages.merge(self._connections.take_stages()),
                model_input=self._model_input.take(),
                input_kinds=self._input_kinds,
            ),
        )

    async def _close_session(self, reason: EndReason) -> None:
        """Close the session on every side, then mark cleanup complete.

        Its connections and its recording close first, side by side, and then the
        model ends it (see :meth:`_end_model_session`). ``CLEANUP_COMPLETE``
        waits for all three. Waiting on the wires means the model thread
        :meth:`stop` releases last cannot go while connection-close coroutines
        are still in flight. Waiting on the recorder means every ``chunk_ready``
        for the session, its final segment included, is journalled before the
        session unwinds to ready, so a consumer that stops following the session
        there has seen all of its recording; it also keeps the next session's
        start from finding the recorder still busy with this one. A wire or a
        recorder that fails to close is logged rather than left to abort the
        teardown, so neither can strand the session in ``CLOSING``. Waiting on
        the model means no hook of this session runs inside the next one. How
        long closing the wires took is logged before ``CLEANUP_COMPLETE``, with
        the error when a close failed.
        """
        if self._recorder.recording:
            await asyncio.gather(self._close_connections(reason), self._finish_recording())
        else:
            await self._close_connections(reason)
        await self._end_model_session(reason)
        self._sm.send(SessionEvent.CLEANUP_COMPLETE, reason=reason)

    async def _end_model_session(self, reason: EndReason) -> None:
        """Tell the model its session ended, and wait until it is done with it.

        The model is done once its ``@session_ended`` hook returned or raised. The
        wait has no limit of its own, as no other hook has one: it ends early only
        when the process goes down or the model's loop is over. A session evicted
        while it closed has no model left to tell.
        """
        if self._bridge is None or self._sm.current_state is not SessionState.CLOSING:
            return
        self._model_done.clear()
        started = time.monotonic()
        self._bridge.dispatch_reactor_event(SessionEnded(self._session_id, reason))
        if not (self._waits_for_model and self._bridge.handles_events):
            return
        await self._model_done.wait()
        hook_s = round(time.monotonic() - started, 3)
        if self._waits_for_model:
            logger.info("model finished the session", hook_s=hook_s)
        elif self._sm.current_state is SessionState.CLOSING:
            logger.warning("shutting down with @session_ended still running", hook_s=hook_s)

    async def _close_connections(self, reason: EndReason) -> None:
        """Close every connection, logging a failure instead of raising it.

        How long the close took is logged either way, so a slow teardown shows.
        A commanded close reports no connection back as closed, so every
        connection's output streams are freed here either way.
        """
        started = time.monotonic()
        try:
            await self._connections.close_all()
        except Exception:
            logger.exception(
                "error closing session connections during teardown",
                reason=reason.value,
                teardown_s=round(time.monotonic() - started, 3),
            )
        else:
            logger.info(
                "session connections closed",
                reason=reason.value,
                teardown_s=round(time.monotonic() - started, 3),
            )
        finally:
            self._steps.connections_closed()
            self._pushed_streams.reset()

    async def _finish_recording(self) -> None:
        """Stop the recorder off the loop, logging a failure instead of raising it.

        The recorder announces its last segments from inside ``stop``, onto the
        loop, before ``stop`` returns, so they are journalled before this
        coroutine resumes.
        """
        try:
            await asyncio.to_thread(self._recorder.stop)
        except Exception:
            logger.exception("error stopping the recorder during teardown")

    def _spawn_teardown(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run a session-teardown coroutine in the background, tracked to completion."""
        if self._loop is None:
            return
        task = self._loop.create_task(coro)
        self._teardown.add(task)
        task.add_done_callback(self._teardown.discard)

    async def _drain_teardown(self) -> None:
        """Await every outstanding teardown task, surfacing none of their errors."""
        if self._teardown:
            await asyncio.gather(*tuple(self._teardown), return_exceptions=True)
