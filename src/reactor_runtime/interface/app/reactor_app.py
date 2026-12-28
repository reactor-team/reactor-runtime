"""The application authoring base, :class:`ReactorApp`.

What an author subclasses. It joins the two halves of the model layer: the
:class:`ReactorCore` engine it inherits (thread, loop, buffers, queue) and the
:class:`ModelContract` it assembles. Declaring a subclass resolves the contract
once, from a single traversal of the class, and caches it on the class — the
commands its ``@event`` handlers expose, the messages they return, its tracks,
and its lifecycle hooks.

This class supplies the *what* the engine leaves open: the dispatch loop that
drains the engine's inbound queue into handlers, one item at a time, in the
order the items were posted. A command validates nothing — that happened at
the bridge — and turns back into a handler call, replying with the handler's
returned message to the one connection that sent it. A reactor event runs its
lifecycle hook and maintains :attr:`connected` from the live client count.

It also owns the typed, client-settable state. An application that declares
``state: MyState`` (an :class:`InputState` subclass) gets one ``set_<field>``
command per public field, stamped onto the class before the contract is built
so the same contract that powers ``@event`` handlers discovers, validates, and
documents it. ``self.state`` is session-scoped: built from field defaults when
a session starts, before ``@session_started`` runs, and cleared after
``@session_ended`` returns.

Two pieces of loop-bound state go with it. The step lock serializes every
command handler, every lifecycle hook, and the build and clear of ``self.state``
at the session boundaries, so a ``run()`` that takes the same lock around one
unit of work never has a handler land inside it and never sees its state
replaced or cleared under it. The live gate is
set while a session has started, its starting input (if any) has been
applied, and at least one client is connected; a ``run()`` waits on it and
checks it between units of work.

The default ``run()`` is the step loop. Each turn takes the step lock and calls
``process_input()``, ``generate()``, and ``process_output()`` in that order, then
emits the media the step produced and reports the step with
:meth:`complete_step`. An author who needs a different loop overrides
``run()``. That replaces the loop and only the loop: the dispatch layer above
stays, the three hooks are never called for that class, and the loop calls
:meth:`complete_step` itself when it finishes a unit of work.

A stepped session drives the same loop one step per client request. The
request's state values and commands reach the model as ordinary commands ahead
of it; when the request reaches the front of the inbound queue, its frames are
written to the input tracks and the three hooks run once, with nothing else
dispatched in between. Nothing is emitted in a stepped session; the step's
report is its result.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, ClassVar, get_type_hints

from reactor_runtime.codes import INTERNAL_ERROR
from reactor_runtime.core.local_file import OwnedLocalFile
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    FileUploaded,
    ReactorEvent,
    SessionEnded,
    SessionStarted,
    StartingInputApplied,
)
from reactor_runtime.core.values import (
    CommandFailure,
    ConnId,
    RequestedStep,
    StepRefusal,
    StepRefusalKind,
)
from reactor_runtime.interface.app.class_manifest import class_livekit_layers
from reactor_runtime.interface.app.input_state import InputState
from reactor_runtime.interface.app.outcome import StepOutcome
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.decorators import (
    EVENT_ATTR,
    GENERATED_SETTER_ATTR,
    RESERVED_PARAMS,
    EventHandler,
    make_command,
)
from reactor_runtime.interface.events.errors import ApplicationError, CommandError
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import (
    STEP_SESSION,
    CommandEnvelope,
    CommandTimes,
    PushEnvelope,
    ReactorCore,
    RequestId,
    StepEnvelope,
)
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import Output
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

# A refused step waits this long before the loop asks again. Refusing is one
# call and one raise, so without the wait a paused application spins a core
# on the model thread; with it, a change of state is noticed within a frame
# period. The same pause ReactorPipeline takes on an idle yield.
_REFUSED_SLEEP = 0.005


class ReactorApp(ReactorCore):
    """Base class an author subclasses to define the application the runtime drives.

    Write ``generate()`` and the runtime drives it one step at a time. Override
    ``process_input()`` to refuse a step or shape what the model gets, and
    ``process_output()`` to turn the model's result into media and messages.
    Decorate methods with ``@event`` to expose commands, and with the lifecycle
    decorators to hook session and connection events — ``@session_started`` is
    the hook for once-per-session initialization. A model has one method per
    hook kind; a subclass extends an inherited hook by overriding that method
    and calling ``super()``. Declaring the subclass resolves the contract and
    caches it on the class, reachable through :meth:`ModelContract.of`.

    Override ``run()`` to write your own loop against ``emit()``, ``send()``,
    ``@event``, :attr:`connected`, and the tracks. The three step hooks are then
    not called.

    Class attributes:
        fps: The nominal rate, in frames per second, an emitted chunk plays out
            at. Declare it on the class to pin playout; leave it out and the
            step loop paces playout from the measured ``generate()`` time. The
            pin is read from the class, so ``type(self).fps = 24`` in ``load()``
            pins too, while ``self.output.fps = 24`` only sets the rate the next
            unmeasured chunks are tagged with. A hand-written ``run()`` that
            passes ``compute_time`` to :meth:`emit` paces itself and this is
            only the fallback.
        state: Optional. Annotate with an :class:`InputState` subclass to declare
            the client-settable state. Every public field becomes a
            ``set_<field>`` command, inherited fields included; a hand-written
            ``@event`` of the same name wins over the generated one. A subclass
            that names its own state class gets setters for that class, so a
            field declared again there is set with its new constraints.
        manifest: Optional. The settings of ``reactor.yaml``'s ``runtime``
            section that the class brings itself, written as the manifest
            writes them. Only settings that describe the model, and not one
            deployment of it, may be set: today only ``livekit``, the room
            signals. Deployment settings such as ``max_batch`` stay in
            ``reactor.yaml``. A subclass inherits the block, and the runtime
            lays the layers when the model loads: the base classes first,
            then each subclass, then ``reactor.yaml``. Each layer adds RPC
            methods and media inputs to the ones below it, replaces those it
            names again, and removes those it sets to null (an RPC entry's
            ``command`` or ``message``, a media input's track); ``topics``
            is replaced whole. The block takes the shapes YAML reads into:
            the ``livekit`` block, each RPC entry, and ``media_inputs`` are
            ``dict`` objects, and ``rpc`` and ``topics`` are ``list`` objects;
            other mapping and sequence types are refused. A ``manifest`` that
            is not a mapping (``None`` included), a key the class cannot set,
            or a block of the wrong shape raises :class:`TypeError` when the
            class is defined; a block that names a command, message, or input
            track the model lacks stops the model from loading, as the
            manifest's does::

                class Talker(ReactorApp):
                    manifest: ClassVar[Mapping[str, Any]] = {
                        "livekit": {
                            "rpc": [{"method": "lk.clear_buffer", "command": "clear_buffer"}],
                            "media_inputs": {"lk.audio_stream": "agent_audio"},
                        },
                    }

    Lifecycle:
        connected: An :class:`asyncio.Event` set while at least one client is
            connected and cleared when the last one leaves, so a ``run`` loop can
            gate generation on having an audience.
        state: The live :class:`InputState` instance while a session is live
            and ``None`` between sessions, on a class that declares ``state:``.
            A class that declares no ``state:`` owns the attribute itself; the
            base class never writes it.
    """

    __reactor_contract__: ClassVar[ModelContract]
    __app_state__: ClassVar[type[InputState] | None] = None

    manifest: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    state: Any = None
    connected: asyncio.Event
    _clients: dict[ConnId, ClientInfo]
    _session_active: bool
    _starting_input_pending: bool
    _live: asyncio.Event
    _step_lock: asyncio.Lock
    _step_requested: asyncio.Event
    _gate_drops: int
    _stepped: bool
    _steps_accepted: int
    _step_limit: int | None
    _pending_step: tuple[StepEnvelope, asyncio.Future[None]] | None
    _failed_step_calls: dict[tuple[ConnId, str], StepRefusal]
    _step_posted: asyncio.Event
    _fps_pinned: bool
    _last_refusal: str | None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        class_livekit_layers(cls)
        # Stamp the state's auto-setters before the contract is built, so they
        # are discovered as ordinary commands.
        state_cls = _resolve_state_class(cls)
        if state_cls is not None:
            cls.__app_state__ = state_cls
            _stamp_auto_setters(cls, state_cls)
        cls.__reactor_contract__ = ModelContract.build(cls)

    def __init__(self) -> None:
        super().__init__()
        # Only an app that declared `state:` has its attribute owned here. One
        # that did not may use the name for its own purposes, and the base
        # class never touches it.
        if self.__app_state__ is not None:
            self.state = None

    # -- the step, three calls ------------------------------------------------

    async def process_input(self) -> Any:
        """Decide whether a step can happen now and what the model gets.

        The application half of a step. Read ``self.state``, drain the
        :class:`MediaInput` holder the class declared with ``try_read()``, and
        return the step input ``generate()`` receives. Raise
        :class:`ApplicationError` with the reason to refuse the step; the model
        is not called and the loop asks again. In a stepped session the reason
        answers the client's request; the state and frames the request set stay
        as they are.

        Runs under the step lock. Does not call the model, ``emit()``,
        ``send()``, or ``flush()``.

        Returns:
            The step input. The type is the author's. The default returns
            ``self.state``, ``None`` when no state is declared, and never refuses.
        """
        return getattr(self, "state", None)

    def generate(self, input: Any, /) -> Any:
        """Run one step of inference.

        The model half of a step. Synchronous; blocking GPU work is expected.
        Reads its argument and its own attributes, never ``self.state`` or the
        media tracks. Returns the step result, an :class:`Output` when the
        default ``process_output()`` is used, or raises the model's own exception
        when the step is invalid for the model. A raise is not a refusal;
        refusing is :class:`ApplicationError` in :meth:`process_input`.

        Args:
            input: What :meth:`process_input` returned.

        Returns:
            The step result. The type is the author's.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define generate(), or override run() to drive "
            "the model with its own loop."
        )

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        """Turn what ``generate()`` did into what the client receives.

        The application half again. Receives the :class:`StepOutcome` the
        runtime built: ``outcome.result`` when ``generate()`` returned,
        ``outcome.error`` when it raised. Run the step's effects here: ``await
        self.send()`` for a message, which goes on the wire before the step's
        media; ``self.output.flush()``; recovery from a model error. Return the
        :class:`Output` to emit, or ``None`` to emit nothing.

        The loop reports every step this method returns from, with the media it
        emitted and the time ``generate()`` took. Return a
        :class:`StepCompleted` instead to write that report: the loop emits its
        ``output`` and reports it as given, with the measured time when its
        ``elapsed`` is unset. Use this to keep extra ``files`` with the step, to
        return ``data`` with a requested step's result, or to mark a recovered
        step with an ``error``.

        A :class:`LocalFile` in the returned report is copied after this method
        returns, when the loop reports the step, so the file must still exist
        then: keep it in a directory the model owns, not a ``TemporaryDirectory``
        opened here, and remove it on a later step or in ``@session_ended``. A
        file the runtime cannot take over (missing, not a regular file, or
        changed during the copy) fails the step, with the reason in its
        ``error``, and the loop goes on; media the step emitted has already
        gone out.

        Runs under the step lock.

        This is the one place a model failure is decided. When ``outcome.error``
        is set, either recover or re-raise:

        * Recover an error the model is known to raise: reset the model half,
          send a message, ``flush()`` if the picture must cut, and return
          ``None`` or an :class:`Output`. The loop continues with the next step.
        * Re-raise anything else. A raise out of this method is a crash of the
          model, not of the step: the runtime logs the traceback, stops the
          command and lifecycle dispatchers, and ends the session with an error
          the client sees. The loop is not restarted; whatever runs the process
          decides whether to restart it. This is the same outcome an uncaught
          exception in a hand-written ``run()`` has.

        The default re-raises, so a model whose ``generate()`` fails ends the
        session loudly instead of serving a dead model in silence. A refusal is
        not a failure: :class:`ApplicationError` from :meth:`process_input` never
        reaches this method.

        Args:
            outcome: What ``generate()`` did.

        Returns:
            The media to emit on the declared tracks, the step's report, or
            ``None``. The default re-raises an error and otherwise returns
            ``outcome.to_output()``.
        """
        if outcome.error is not None:
            raise outcome.error
        return outcome.to_output()

    async def run(self) -> None:
        """Drive the model one step at a time. Override for a different loop.

        Steps run while a session is live and at least one client is connected.
        Each turn waits for a step request, takes the step lock, runs the three
        hooks, releases the lock, emits the media the step produced, reports the
        step with :meth:`complete_step`, yields once so handlers already
        waiting get their turn, and requests the next step. Every step that is
        not refused and does not raise is reported, including one that emitted
        nothing and one whose error ``process_output()`` recovered from.
        A productive step is not paced here: a fast model waits in :meth:`emit`
        on a full wire. A refused step waits a few milliseconds before the next
        request, so a paused application does not spin a core.

        In a stepped session the loop takes a step only when a client requests
        one: it writes the request's input frames, then runs the three hooks.
        Nothing is emitted; the step's report carries its media to the client
        that asked. A refused step is answered with its reason and is not
        reported.

        Playout is paced from the measured ``generate()`` time unless the author
        declares ``fps`` on the class. Whether ``fps`` is pinned is read when
        the loop starts, so a ``load()`` that assigns ``type(self).fps`` counts;
        an assignment to ``self.output.fps`` does not pin.

        When the gate drops, the input buffers reset, so the next session or
        client starts from empty tracks. A drop and a re-set that both land
        while a step is blocked in :meth:`emit` still count as a drop: the loop
        compares the number of drops, not the gate's current value.

        Raises:
            Exception: Whatever :meth:`process_output` raised, which by default is
                the error :meth:`generate` raised. It ends the model loop: the
                runtime reports the crash, ends the session with an error, and
                does not start the loop again. A model that expects an error
                recovers from it in :meth:`process_output` instead.
        """
        self._fps_pinned = _fps_is_author_pinned(type(self))
        self._step_requested.set()
        while True:
            await self._next_turn()
            pending = self._pending_step
            if pending is not None:
                self._pending_step = None
                self._step_posted.clear()
                request, done = pending
                try:
                    await self._run_requested_step(request)
                finally:
                    # The inbound queue waits on this, so the next command is
                    # dispatched only once the step is over.
                    if not done.done():
                        done.set_result(None)
                continue
            # The session this turn serves. The next one can start before the
            # reset below, and its frames must survive it.
            served = self._sessions_started
            try:
                await self._run_streamed()
            finally:
                for buffer in self._input_buffers.values():
                    buffer.reset(through_session=served)

    async def _run_streamed(self) -> None:
        """Run steps back to back while the gate stays open.

        The streamed half of :meth:`run`, called each time the gate opens.
        :meth:`run` resets the input buffers once it returns, so the next
        session or client starts from empty tracks.

        A class built on :class:`ReactorApp` inside this package that drives
        a streamed session differently overrides this method rather than
        :meth:`run`, so it keeps serving stepped sessions. An override must
        return once the gate drops, which it reads as :attr:`_gate_drops`
        changing from its value on entry, and must hold :attr:`_step_lock`
        wherever it reads or writes what a command handler or a lifecycle
        hook also touches. Overriding :meth:`_run_requested_step` as well is
        optional: without it, a stepped session runs the three step hooks
        once per request. An author overrides :meth:`run` or the three step
        hooks, never this.
        """
        drops = self._gate_drops
        while self._live.is_set() and self._gate_drops == drops:
            # 1. Wait for a step request. While this await is pending the
            #    event loop runs the handlers that arrived; each takes the
            #    step lock, so none can run once the lock below is held.
            await self._step_requested.wait()
            self._step_requested.clear()

            # The step lock is held from the first line of process_input()
            # to the return of process_output(). Both hooks are async and
            # may await; the lock is what stops a handler, a lifecycle
            # hook, or the session boundary's write to self.state from
            # landing in one of those gaps.
            async with self._step_lock:
                # The step belongs to the session it began in, even if
                # that session ends while it emits.
                session = self._enter_session()
                # 2. The application gate.
                input_started = time.perf_counter()
                try:
                    input = await self.process_input()
                except ApplicationError as refused:
                    # Frames a refused turn read belong to no step.
                    self._report_input_waits(session, report=False)
                    # One record per change of reason, not one per turn.
                    reason = f"{type(refused).__name__}: {refused}"
                    if reason != self._last_refusal:
                        logger.debug(
                            "step refused",
                            reason=str(refused),
                            kind=type(refused).__name__,
                        )
                        self._last_refusal = reason
                    returned = None
                    outcome = None
                else:
                    self._last_refusal = None
                    input_ms = (time.perf_counter() - input_started) * 1000.0
                    self._report_input_waits(session)
                    # 3. The model.
                    outcome = self._generate(input)

                    # 4. The application collects the outcome into media,
                    #    sends its messages, or recovers. A raise ends the
                    #    loop.
                    output_started = time.perf_counter()
                    returned = await self.process_output(outcome)
                    stages = self._step_stages(
                        input_ms,
                        outcome.elapsed,
                        (time.perf_counter() - output_started) * 1000.0,
                    )

            # 5. Emit outside the lock, so a handler can run while the
            #    wire is full, then report the step that ran.
            if outcome is not None:
                report = _step_report(returned, outcome)
                rate = None
                if report.output is not None:
                    pace = None if self._fps_pinned else outcome.elapsed
                    # The media is the step's, so it carries the
                    # session the step began in, as the report does.
                    token = STEP_SESSION.set(session)
                    try:
                        await self.emit(report.output, compute_time=pace)
                    finally:
                        STEP_SESSION.reset(token)
                    frames = self._to_bundle(report.output).frame_count
                    rate = self._playout_rate(frames, pace)
                report, files = await self._take_returned_files(report)
                self._report_step(report, session, rate, stages, files=files)

            # A refused turn waits a little before asking again; a
            # productive turn yields once so handler tasks already
            # runnable get their turn, then asks again right away.
            await asyncio.sleep(_REFUSED_SLEEP if outcome is None else 0)
            self._step_requested.set()

    @staticmethod
    def _step_stages(
        input_ms: float, generate_s: float | None, output_ms: float
    ) -> dict[str, float]:
        """The time one step spent in each of its frame stages, in milliseconds, for its report."""
        stages = {"process_input": input_ms}
        if generate_s is not None:
            stages["generate"] = generate_s * 1000.0
        stages["process_output"] = output_ms
        return stages

    def _report_input_waits(self, session: int, report: bool = True) -> None:
        """Report each frame the step read, as ``input_wait``, to the connection that sent it.

        The wait runs from the frame's arrival in the input buffer until the
        read took it. Frames from several connections share one buffer, so
        each wait goes to its sender only, not into the step's report. With
        *report* false, the waits are dropped.
        """
        sink = self._out_frame_timing
        for track, buffer in self._input_buffers.items():
            for source, ms in buffer.take_read_waits():
                if report and sink is not None and source is not None:
                    sink(source, session, track, "input_wait", ms)

    @classmethod
    def supports_stepped(cls) -> bool:
        """Return whether the class runs a step when a client requests one.

        A class that overrides ``run()`` drives its own loop, so it has no step
        to run on request. A class that overrides ``submit_command()`` takes a
        command without the step request that carries it, so a failed handler
        could not stop its step. A class that keeps both runs one.
        """
        return cls.run is ReactorApp.run and cls.submit_command is ReactorCore.submit_command

    def _generate(self, input: Any) -> StepOutcome:
        """Call ``generate()`` and build the step's outcome, the one place one is built.

        Synchronous on purpose: nothing changes under the model while it runs.
        """
        started = time.perf_counter()
        try:
            result = self.generate(input)
        except Exception as error:
            return StepOutcome(error=error, elapsed=time.perf_counter() - started)
        return StepOutcome(result=result, elapsed=time.perf_counter() - started)

    async def _next_turn(self) -> None:
        """Wait until the gate is open or a client has requested a step."""
        if self._live.is_set() or self._pending_step is not None:
            return
        live = asyncio.ensure_future(self._live.wait())
        posted = asyncio.ensure_future(self._step_posted.wait())
        try:
            await asyncio.wait({live, posted}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            live.cancel()
            posted.cancel()

    async def _run_requested_step(self, request: StepEnvelope) -> None:
        """Write a step request's frames and run its step, under the step lock.

        The frames go to their input tracks, then ``process_input()`` decides.
        An :class:`ApplicationError` from it refuses the step and the client is
        told why; the frames stay buffered. An accepted step takes the next
        number in the session, and is reported with it once
        ``process_output()`` returns, with the request it answers.
        """
        async with self._step_lock:
            session = self._enter_session()
            self._write_step_media(request, session)
            try:
                input = await self.process_input()
            except ApplicationError as refused:
                self._refuse_step(request, session, str(refused) or type(refused).__name__)
                return
            accepted = self._accept_step(request)
            outcome = self._generate(input)
            returned = await self.process_output(outcome)
        report, files = await self._take_returned_files(_step_report(returned, outcome))
        self._report_step(report, session, request=accepted, files=files)

    def _write_step_media(self, request: StepEnvelope, session: int) -> None:
        """Write a step request's frames to their input tracks. The caller holds the step lock."""
        for track, frames in request.media_input.items():
            buffer = self._input_buffers.get(track)
            if buffer is not None:
                for decode in frames:
                    buffer.push(decode(), request.conn_id, session)

    def _accept_step(self, request: StepEnvelope) -> RequestedStep:
        """Give a step request that will run the next step number in the session."""
        self._steps_accepted += 1
        return RequestedStep(
            request.conn_id,
            request.request_id,
            self._steps_accepted,
            max_message_size=request.max_message_size,
            stream_generation=request.stream_generation,
        )

    async def _take_returned_files(
        self, report: StepCompleted
    ) -> tuple[StepCompleted, dict[str, bytes | OwnedLocalFile]]:
        """Take over the local files of a report ``process_output()`` returned.

        A file the runtime cannot take over fails the step, not the session:
        the model's code has already returned, so it has no call to catch the
        error on. The failed report keeps the step's time and carries the
        reason; media the step emitted has already gone out.
        """
        try:
            return report, await self._take_step_files(report)
        except (OSError, ValueError) as error:
            reason = (
                (error.strerror or type(error).__name__)
                if isinstance(error, OSError)
                else str(error)
            )
            logger.warning("step file handoff failed", error=str(error))
            return StepCompleted(
                error=f"a step file could not be handed over: {reason}",
                elapsed=report.elapsed,
            ), {}

    def _refuse_step(
        self,
        request: StepEnvelope,
        session: int,
        reason: str,
        *,
        kind: StepRefusalKind = StepRefusalKind.REFUSED,
    ) -> None:
        """Tell the client its step did not run, and why."""
        self._send_step_refusal(
            StepRefusal(request.conn_id, request.request_id, session, reason, kind)
        )

    def _send_step_refusal(self, refusal: StepRefusal) -> None:
        """Hand a refusal to the bound sink, if one is bound."""
        logger.debug("requested step refused", reason=refusal.reason, kind=refusal.kind)
        if self._out_step_refusal is not None:
            self._out_step_refusal(refusal)

    # -- engine hooks ---------------------------------------------------------

    def _on_loop_ready(self) -> None:
        """Create the loop-bound state the dispatcher and the step loop share."""
        self.connected = asyncio.Event()
        self._clients = {}
        self._session_active = False
        self._starting_input_pending = False
        self._live = asyncio.Event()
        self._step_lock = asyncio.Lock()
        self._step_requested = asyncio.Event()
        self._gate_drops = 0
        self._stepped = False
        self._steps_accepted = 0
        self._step_limit = None
        self._pending_step = None
        self._step_posted = asyncio.Event()
        self._failed_step_calls = {}
        # Meaningful only once run() starts, which reads whether fps is pinned.
        self._fps_pinned = False
        # The reason last logged for a refused step, kept across gate openings.
        self._last_refusal = None

    def _background_coros(self) -> list[Coroutine[Any, Any, None]]:
        """Run the inbound drain loop alongside ``run()``."""
        return [self._inbound_loop()]

    async def _inbound_loop(self) -> None:
        """Drain the inbound queue, dispatching each item before taking the next.

        Commands, step requests, pushed frames, and reactor events are handled
        one at a time in the order they were posted, so a command never runs
        ahead of a session start or a client connection posted before it, and a
        step request runs after every command and frame posted before it. A
        handler or hook
        therefore must not wait for a later reactor event: that event is queued
        behind it.
        """
        queue = self._inbound_q
        assert queue is not None
        while True:
            item = await queue.get()
            self._took(item)
            if isinstance(item, CommandEnvelope):
                await self._dispatch_command(item)
            elif isinstance(item, StepEnvelope):
                await self._dispatch_step(item)
            elif isinstance(item, PushEnvelope):
                await self._dispatch_push(item)
            else:
                try:
                    await self._dispatch_reactor_event(item)
                finally:
                    # Here and not in the dispatch, which a subclass extends with
                    # work of its own for the session's end. After a crash the end
                    # of the loop reports it, once the runtime knows of the crash,
                    # so that a dead model never looks ready.
                    if isinstance(item, SessionEnded) and not self._has_crashed():
                        self._report_session_done()

    async def _dispatch_step(self, request: StepEnvelope) -> None:
        """Hand a step request to the step loop and wait until the step is over.

        The queue is not drained while the step runs, so no command, lifecycle
        hook, or later request is dispatched between its frames and its step. A
        request that arrives while no session is running is answered not ready,
        and one in a session that does not step is refused, both at once, as is
        one that arrives after the session took its ``steps``. One whose state
        key or command handler failed is refused with that failure, and its step
        does not run.
        """
        failed = self._failed_step_calls.pop((request.conn_id, request.request_id), None)
        if failed is not None:
            self._send_step_refusal(replace(failed, session=self._sessions_started))
            return
        refused = self._step_closed()
        if refused is not None:
            reason, kind = refused
            self._refuse_step(request, self._sessions_started, reason, kind=kind)
            return
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._pending_step = (request, done)
        self._step_posted.set()
        await done

    async def _dispatch_push(self, push: PushEnvelope) -> None:
        """Write frames a client pushed to their input tracks.

        A track's buffer keeps its newest frames when it is full, as it does
        for any input. Frames pushed while no stepped session runs are dropped:
        only a stepped session's steps read them.
        """
        if not self._session_active or not self._stepped:
            logger.debug("pushed frames dropped: no stepped session is running")
            return
        async with self._step_lock:
            session = self._sessions_started
            for track, frames in push.media_input.items():
                buffer = self._input_buffers.get(track)
                if buffer is not None:
                    for decode in frames:
                        buffer.push(decode(), push.conn_id, session)

    def _step_closed(self) -> tuple[str, StepRefusalKind] | None:
        """Say why the session takes no step now, or ``None`` when it takes one.

        Nothing but a step changes this between a request's calls and its step,
        so the answer for a request's first call is the answer for its step.
        """
        if not self._session_active:
            return "no session is running", StepRefusalKind.NOT_READY
        if not self._stepped:
            return "the session is not stepped", StepRefusalKind.REFUSED
        # The runtime ends the session once its last step is reported, but
        # requests already queued behind that step reach here first.
        if self._step_limit is not None and self._steps_accepted >= self._step_limit:
            return (
                f"the session already took its {self._step_limit} steps",
                StepRefusalKind.REFUSED,
            )
        return None

    # -- command dispatch -----------------------------------------------------

    async def _dispatch_command(self, envelope: CommandEnvelope) -> None:
        """Invoke a command's handler and reply to the sender with its return.

        The command arrived validated, so its fields populate the handler call
        directly; any reserved parameter the handler declares is injected. When
        the handler returns a :class:`ModelMessage`, it is sent addressed to the
        connection that issued the command — never broadcast — correlated with
        the command's request id; a handler that returns nothing is answered
        with a bodyless acknowledgement so an awaiting client still resolves.

        A handler that raises answers with a failure instead. A
        :class:`CommandError` carries the author's own code and message to the
        client unchanged. Any other exception answers with ``internal_error`` and
        keeps its detail in the log, because the text of an unplanned exception
        can name paths, queries, or credentials. Either way the loop survives,
        and the client resolves rather than waits.

        The handler runs under the step lock, so it lands between two units of
        a ``run()`` loop that holds the same lock, never inside one. The time a
        command reached each point on its way to and through its handler goes
        to the runtime's command timing sink.

        One of a step request's calls is skipped once an earlier call of the
        same request failed, so a request stops at its first failure. It is
        also skipped when the session takes no step now, for example once it
        took its ``steps``, so a request its step refuses changes nothing.
        """
        step = envelope.step_request_id
        if step is not None and envelope.conn_id is not None:
            if (envelope.conn_id, step) in self._failed_step_calls:
                logger.debug(
                    "skipping a step request's call after an earlier one failed",
                    command=type(envelope.command).name,
                )
                return
            if self._step_closed() is not None:
                logger.debug(
                    "skipping a step request's call the session takes no step for",
                    command=type(envelope.command).name,
                )
                return
        taken = time.monotonic()
        async with self._step_lock:
            session = self._sessions_started
            started = time.monotonic()
            try:
                await self._run_command(envelope)
            finally:
                self._report_command_timing(envelope, session, taken, started, time.monotonic())

    def _report_command_timing(
        self,
        envelope: CommandEnvelope,
        session: int,
        taken: float,
        started: float,
        finished: float,
    ) -> None:
        """Report when *envelope* reached each point on its way to and through its handler.

        *taken* is when the model loop took it off its queue, *started* when
        the step lock was held and its handler started, *finished* when its
        reply or failure was written back to the sender.
        """
        sink = self._out_command_timing
        if sink is None or envelope.conn_id is None or envelope.received_at is None:
            return
        sink(
            envelope.conn_id,
            session,
            CommandTimes(
                received_at=envelope.received_at,
                submitted_at=envelope.submitted_at,
                held_ms=envelope.held_ms,
                taken=taken,
                started=started,
                finished=finished,
            ),
        )

    async def _run_command(self, envelope: CommandEnvelope) -> None:
        """Call the handler and answer the sender. Caller holds the step lock."""
        command = envelope.command
        spec = self.__reactor_contract__.commands.get(type(command).name)
        if spec is None:
            return
        kwargs: dict[str, Any] = {
            name: getattr(command, name) for name in type(command).__command_fields__
        }
        for name in spec.reserved:
            kwargs[name] = self._reserved(name, envelope.conn_id)
        try:
            if spec.is_async:
                result = await spec.handler(self, **kwargs)
            else:
                result = spec.handler(self, **kwargs)
        except CommandError as exc:
            logger.warning(
                "command handler reported a failure",
                command=spec.name,
                code=exc.code,
            )
            self._fail(envelope, CommandFailure(exc.code, exc.message))
            return
        except Exception:
            logger.exception("error in command handler", command=spec.name)
            self._fail(
                envelope,
                CommandFailure(INTERNAL_ERROR, "The handler raised an unexpected error."),
            )
            return
        if envelope.conn_id is None:
            return
        if isinstance(result, ModelMessage):
            self._reply(envelope.conn_id, result, envelope.request_id)
        elif envelope.request_id is not None:
            self._reply(envelope.conn_id, None, envelope.request_id)

    # -- reactor-event dispatch -----------------------------------------------

    async def _dispatch_reactor_event(self, event: ReactorEvent) -> None:
        """Run the lifecycle hook for one reactor event and track liveness.

        Connection events keep :attr:`connected` and the per-client registry in
        step before and after the hook runs, so a ``@connected`` hook sees its
        client and a ``@disconnected`` hook can still address it. A session end
        clears occupancy outright — the session's connections are torn down
        wholesale without a per-connection close — so :attr:`connected` reads
        false for a ``run`` loop gating on it and the client registry does not
        leak across sessions. Upload events run their hooks directly.

        The session's :attr:`state` is built from field defaults before the
        ``@session_started`` hook runs, so once-per-session initialization can
        write to it, and cleared only after the ``@session_ended`` hook returns,
        which may still read the ending session's values. A client leaving and
        rejoining within one session sees the same instance. Both writes share
        the hook's step-lock acquisition, and take it even when no hook is
        registered, so a step suspended in ``process_input()`` or
        ``process_output()`` finishes on the state it started with.

        The live gate, :attr:`_live`, is a session that has started and a client
        that is connected. A session that starts with a starting input keeps
        the gate shut until :class:`StartingInputApplied` arrives, so the step
        loop's first step sees the state the starting commands set; the
        connection count, and so :attr:`connected`, is unaffected. A session
        end drops the gate before its hook runs, so a ``run()`` loop that
        checks the gate between units of work stops at the next boundary
        instead of waiting for the hook to take the step lock.
        :meth:`_before_session_ended` runs under the same lock acquisition,
        just before the hook. Artifacts the session did not submit are discarded
        just after it, so the hook can still submit one.
        """
        hooks = self.__reactor_contract__.lifecycle
        if isinstance(event, ClientConnected):
            self._clients[event.conn_id] = self._make_client(
                event.conn_id, time.monotonic(), system=event.system
            )
            self._set_connected(event.total)
            await self._invoke_hook(hooks.connected, event.conn_id)
        elif isinstance(event, ClientDisconnected):
            self._set_connected(event.total)
            await self._invoke_hook(hooks.disconnected, event.conn_id)
            self._clients.pop(event.conn_id, None)
        elif isinstance(event, SessionStarted):
            self._sessions_started += 1
            self._enter_session()
            self._session_active = True
            self._starting_input_pending = event.starting_input
            self._stepped = event.stepped
            self._steps_accepted = 0
            self._step_limit = event.steps
            self._update_live()
            # The state is written under the step lock, hook or no hook: a step
            # suspended in one of its hooks holds the lock and must not see the
            # attribute change under it.
            async with self._step_lock:
                if self.__app_state__ is not None:
                    self.state = self.__app_state__()
                await self._call_hook(hooks.session_started, None)
        elif isinstance(event, StartingInputApplied):
            self._starting_input_pending = False
            self._update_live()
        elif isinstance(event, SessionEnded):
            self._session_active = False
            self._starting_input_pending = False
            self._failed_step_calls.clear()
            self._set_connected(0)
            async with self._step_lock:
                await self._before_session_ended()
                await self._call_hook(hooks.session_ended, None)
                if self._artifact_ops is not None:
                    await asyncio.to_thread(self._artifact_ops.end_session, self._sessions_started)
                self._clients.clear()
                if self.__app_state__ is not None:
                    self.state = None
                # A stepped session never opens the gate, so the loop's reset
                # at a gate drop does not run for it.
                if self._stepped:
                    for buffer in self._input_buffers.values():
                        buffer.reset()
                self._stepped = False
        elif isinstance(event, FileUploaded):
            await self._invoke_hook(hooks.file_uploaded, event.conn_id, uploaded_file=event.file)

    async def _before_session_ended(self) -> None:
        """Close what the class holds for the ending session, before ``@session_ended`` runs.

        Called once per session end, after the live gate has dropped and under
        the step lock the ``@session_ended`` hook then runs under, so no step
        runs between the two and the hook sees what this left. Does nothing
        here. A class built on :class:`ReactorApp` inside this package
        overrides it to end its own units of work at the session's end; an
        author writes a ``@session_ended`` hook instead.
        """

    async def _invoke_hook(
        self, hook: Callable[..., Any] | None, conn_id: ConnId | None, **extra: Any
    ) -> None:
        """Call one lifecycle hook under the step lock, injecting reserved parameters.

        The lock puts the hook between two units of a ``run()`` loop, like a
        command handler. A missing hook takes no lock: there is nothing to put
        between two units.
        """
        if hook is None:
            return
        async with self._step_lock:
            await self._call_hook(hook, conn_id, **extra)

    async def _call_hook(
        self, hook: Callable[..., Any] | None, conn_id: ConnId | None, **extra: Any
    ) -> None:
        """Call one lifecycle hook. The caller holds the step lock.

        A hook that raises is logged and swallowed, so a faulty hook cannot tear
        the reactor loop down.
        """
        if hook is None:
            return
        kwargs = dict(extra)
        for name in _hook_reserved(hook):
            kwargs[name] = self._reserved(name, conn_id)
        try:
            if inspect.iscoroutinefunction(hook):
                await hook(self, **kwargs)
            else:
                hook(self, **kwargs)
        except Exception:
            logger.exception("error in lifecycle handler", handler=_qualname(hook))

    # -- internals ------------------------------------------------------------

    def _set_connected(self, total: int) -> None:
        """Hold :attr:`connected` set while any client is connected."""
        if total > 0:
            self.connected.set()
        else:
            self.connected.clear()
        self._update_live()

    def _update_live(self) -> None:
        """Reconcile the live gate from session liveness, the starting input, and the client count.

        A stepped session keeps the gate shut: its loop runs a step only when a
        client requests one.

        Every drop of the gate is counted, so a loop that was blocked while the
        gate dropped and came back still sees that a boundary passed.
        """
        if (
            self.connected.is_set()
            and self._session_active
            and not self._starting_input_pending
            and not self._stepped
        ):
            self._live.set()
        elif self._live.is_set():
            self._live.clear()
            self._gate_drops += 1

    def _reserved(self, name: str, conn_id: ConnId | None) -> Any:
        """Resolve a reserved handler parameter for the addressed connection."""
        if name == "client":
            return self._client_for(conn_id)
        return None

    def _client_for(self, conn_id: ConnId | None) -> ClientInfo | None:
        """Return the handle for *conn_id*, building one if the registry lacks it.

        A command posted before its connection's ``ClientConnected`` event
        finds no entry, so a missing entry is filled rather than dropped.
        """
        if conn_id is None:
            return None
        client = self._clients.get(conn_id)
        if client is None:
            client = self._make_client(conn_id, time.monotonic())
            self._clients[conn_id] = client
        return client

    def _make_client(
        self, conn_id: ConnId, joined_at: float, *, system: bool = False
    ) -> ClientInfo:
        """Build a client handle bound to the addressed sink for *conn_id*."""
        return ClientInfo(
            id=conn_id,
            joined_at=joined_at,
            system=system,
            _send=lambda message: self._reply(conn_id, message, None),
        )

    def _fail(self, envelope: CommandEnvelope, failure: CommandFailure) -> None:
        """Answer a command with a failure, when there is a client to answer.

        A bodyless acknowledgement without a request id says nothing, so the
        success path drops it. A failure carries a code and a message the client
        can act on, so it goes out whether or not the command was correlated.
        """
        if envelope.conn_id is None:
            return
        if envelope.step_request_id is not None:
            # The step request's result carries the first failure; the calls
            # after it are skipped, so there is no later one to report.
            self._failed_step_calls.setdefault(
                (envelope.conn_id, envelope.step_request_id),
                StepRefusal(
                    envelope.conn_id,
                    envelope.step_request_id,
                    self._sessions_started,
                    f"{type(envelope.command).name} failed ({failure.code}): {failure.message}",
                    StepRefusalKind.COMMAND_FAILED,
                    code=failure.code,
                    entry=envelope.step_entry,
                ),
            )
        self._reply(envelope.conn_id, failure, envelope.request_id)

    def _reply(
        self,
        conn_id: ConnId,
        message: ModelMessage | CommandFailure | None,
        request_id: RequestId | None,
    ) -> None:
        """Send a reply to one connection through the addressed sink, if bound.

        A :class:`CommandFailure` is the reason a handler could not answer. A
        ``None`` message is the bodyless acknowledgement of a command whose
        handler returned nothing, correlated by *request_id*.
        """
        if self._out_addressed is not None:
            self._out_addressed(conn_id, message, request_id)


def _step_report(returned: Output | StepCompleted | None, outcome: StepOutcome) -> StepCompleted:
    """Return the report for a step whose ``process_output()`` returned *returned*."""
    if not isinstance(returned, StepCompleted):
        return StepCompleted(output=returned, elapsed=outcome.elapsed)
    if returned.elapsed is None:
        return replace(returned, elapsed=outcome.elapsed)
    return returned


def _hook_reserved(hook: Callable[..., Any]) -> tuple[str, ...]:
    """Return the reserved parameters a lifecycle hook declares, in registry order."""
    try:
        sig = inspect.signature(hook)
    except (TypeError, ValueError):
        return ()
    return tuple(name for name in RESERVED_PARAMS if name in sig.parameters)


def _qualname(hook: Callable[..., Any]) -> str:
    """Best-effort readable name for a handler, for logging."""
    return getattr(hook, "__qualname__", repr(hook))


def _fps_is_author_pinned(cls: type) -> bool:
    """Return whether the application (or an intermediate base) pins ``fps`` itself.

    A loop that measures its own compute time paces playout from it unless the
    author declares ``fps``. The walk covers the author's own classes but stops
    at :class:`ReactorCore`, whose ``fps`` is the framework default rather than
    an author's choice, so a subclass that inherits a pinned rate from an
    intermediate base counts as pinned even without redeclaring it.
    """
    for klass in cls.__mro__:
        if klass is ReactorCore:
            break
        if "fps" in vars(klass):
            return True
    return False


# -- typed state: the `state:` annotation and its generated setters -----------


def _resolve_state_class(cls: type) -> type[InputState] | None:
    """Return the :class:`InputState` subclass named by the ``state`` annotation.

    A ``state`` annotation the class carries but that cannot be resolved, such
    as a forward reference to a class defined later in the module, is reported
    with a warning: the app would otherwise serve a schema with no ``set_``
    commands and no signal as to why.
    """
    raw = cls.__dict__.get("__annotations__", {}).get("state")
    if isinstance(raw, type):
        hint: Any = raw
    else:
        try:
            hint = get_type_hints(cls).get("state")
        except Exception as exc:
            if raw is not None:
                logger.warning(
                    "state annotation could not be resolved; no set_ commands generated",
                    app=cls.__qualname__,
                    annotation=str(raw),
                    error=str(exc),
                )
            return None
    if isinstance(hint, type) and issubclass(hint, InputState):
        return hint
    return None


def _existing_command_names(cls: type) -> set[str]:
    """Collect the command names claimed by hand-written ``@event`` handlers on *cls*.

    A setter a parent app generated is left out. It describes the parent's
    state class, and the state class this app names may declare the same field
    with a different default or new constraints, so the app generates its own.
    """
    names: set[str] = set()
    for klass in cls.__mro__:
        for attr in vars(klass).values():
            handler = getattr(attr, EVENT_ATTR, None)
            if isinstance(handler, EventHandler) and not hasattr(attr, GENERATED_SETTER_ATTR):
                names.add(handler.name)
    return names


def _stamp_auto_setters(cls: type, state_cls: type[InputState]) -> None:
    """Stamp a ``set_<field>`` command handler for each public state field.

    Each handler carries the same :class:`EventHandler` metadata an ``@event``
    decorator produces, so the contract treats it identically. A field whose
    ``set_`` name is already claimed by a hand-written handler is skipped, so an
    author can override the generated setter. A setter a parent app generated
    does not block one: this app stamps its own under the same name, and the
    contract takes the most-derived definition.
    """
    existing = _existing_command_names(cls)
    try:
        hints = get_type_hints(state_cls)
    except Exception:
        hints = dict(getattr(state_cls, "__annotations__", {}))

    for field_name, info in state_cls._public_fields.items():
        command_name = f"set_{field_name}"
        if command_name in existing:
            continue
        field_type = hints.get(field_name, Any)
        command = make_command(command_name, [(field_name, field_type, info)])
        handler = _make_setter(field_name)
        setattr(
            handler,
            EVENT_ATTR,
            EventHandler(
                name=command_name,
                description=info.description or f"Set {field_name}.",
                command=command,
                is_async=False,
                reserved=(),
            ),
        )
        setattr(handler, GENERATED_SETTER_ATTR, field_name)
        setattr(cls, command_name, handler)


def _make_setter(field_name: str) -> Callable[..., None]:
    """Build the handler that writes one field onto the live state."""

    def handler(self: Any, **kwargs: Any) -> None:
        if self.state is None:
            return
        setattr(self.state, field_name, kwargs[field_name])

    return handler
