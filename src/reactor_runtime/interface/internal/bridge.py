"""The single door to the model — :class:`ModelBridge`.

Everything that crosses between the session/transport world and the model's own
thread goes through here, and nowhere else. The bridge has three inbound faces
split by *authority* — a client-authored command is validated against the
contract before it is admitted, a reactor-authoritative event is trusted and
passed straight through, and media rides its own plane — plus one outbound face
bound once at start, and the start/stop of the model itself.

Each method takes only serialisable arguments. Today the call hops a thread onto
the model's queues; the same surface is what later becomes the process boundary,
so nothing here reaches into model internals beyond the handful of entrypoints
:class:`~reactor_runtime.interface.internal.reactor_core.ReactorCore` exposes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reactor_runtime.core.model import Command, ReactorEvent
from reactor_runtime.core.service import StepResultsConfig
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.internal.reactor_core import (
    AddressedSink,
    ArtifactOps,
    BroadcastSink,
    CommandTimingSink,
    FailureSink,
    FrameSource,
    FrameTimingSink,
    MediaOps,
    MediaSink,
    PushEnvelope,
    ReactorCore,
    RequestId,
    SessionDoneSink,
    StepEnvelope,
    StepRefusalSink,
    StepSink,
)
from reactor_runtime.interface.model.contract import ContractError, ModelContract


@dataclass(frozen=True)
class CommandOutcome:
    """The result of admitting a command at the bridge.

    Validation is the only thing that can reject a command synchronously; once
    admitted it is dispatched asynchronously on the model thread, so an accepted
    outcome means *valid and enqueued*, not *handled*.

    Attributes:
        accepted: Whether the command passed validation and was enqueued.
        field: The offending field on rejection, else ``None``.
        reason: Why it was rejected, else ``None``.
    """

    accepted: bool
    field: str | None = None
    reason: str | None = None

    @classmethod
    def accept(cls) -> CommandOutcome:
        """Return an accepted outcome."""
        return cls(accepted=True)

    @classmethod
    def reject(cls, field: str, reason: str) -> CommandOutcome:
        """Return a rejected outcome carrying the failing field and reason."""
        return cls(accepted=False, field=field, reason=reason)

    def refusal(self, key: str) -> str:
        """Return why the command written under *key* failed the contract."""
        reason = str(self.reason)
        # A constraint's reason already opens with the field it names.
        if not reason.startswith(f"{self.field}:"):
            reason = f"{self.field}: {reason}"
        return f"{key} is refused: {reason}"


class ModelBridge:
    """The one boundary between the runner and the model.

    Built with a model and the contract computed from its class — the bridge
    never builds the contract, it receives both fully formed. Outbound is bound
    once via :meth:`bind_outbound`, then :meth:`start` spawns the model.

    Args:
        model: The engine to drive.
        contract: The model's contract, used to validate inbound commands.
    """

    def __init__(self, model: ReactorCore, contract: ModelContract) -> None:
        self._model = model
        self._contract = contract
        self._outbound_bound = False

    @property
    def contract(self) -> ModelContract:
        """The model's contract."""
        return self._contract

    @property
    def supports_stepped(self) -> bool:
        """Whether the model can serve a stepped session.

        True for a model that runs the default step loop of ``ReactorApp``. A
        model that drives its own ``run()``, such as a ``ReactorPipeline``,
        has no step to run on request; one that overrides ``submit_command()``
        cannot tie a failed handler to its step.
        """
        return self._model.supports_stepped()

    @property
    def handles_events(self) -> bool:
        """Whether the model's loop can still run a hook: ``False`` once it is over."""
        return not self._model._loop.is_closed()

    # -- inbound: user-authored, validated --------------------------------

    async def submit_command(
        self,
        name: str,
        raw_args: dict[str, Any],
        *,
        conn_id: ConnId | None,
        request_id: RequestId | None,
        received_at: float | None = None,
        held_ms: float = 0.0,
    ) -> CommandOutcome:
        """Validate a client command against the contract and admit it.

        A payload that fails the contract is rejected here and never reaches
        the model; a valid one is turned into a typed command and enqueued with
        its addressing for a reply.

        Args:
            name: The command name from the wire.
            raw_args: The raw argument mapping from the wire.
            conn_id: The connection that sent it, when known.
            request_id: The request id to correlate a reply against, or ``None``
                for a command no reply answers.
            received_at: When the command reached the runtime, on the
                monotonic clock, so the model can report how long it waited.
            held_ms: How long the command was held for the session's starting
                input after it arrived, so the model reports that wait apart.

        Returns:
            An accepted outcome when the command was valid and enqueued, else a
            rejected one carrying the failing field and reason.
        """
        try:
            command = self._contract.validate(name, raw_args)
        except ContractError as error:
            return CommandOutcome.reject(error.field, error.reason)
        self._model._submit_command_at(command, conn_id, request_id, received_at, held_ms)
        return CommandOutcome.accept()

    def check_command(self, name: str, raw_args: dict[str, Any]) -> CommandOutcome:
        """Validate a command against the contract without admitting it.

        The same check :meth:`submit_command` runs, for a caller that must know
        a command is valid before it can send it. Nothing reaches the model.
        An upload argument passes as an unresolved ``upload_id`` reference.

        Args:
            name: The command name.
            raw_args: The raw argument mapping.

        Returns:
            An accepted outcome when the command is valid, else a rejected one
            carrying the failing field and reason.
        """
        try:
            self._contract.validate(name, raw_args)
        except ContractError as error:
            return CommandOutcome.reject(error.field, error.reason)
        return CommandOutcome.accept()

    def submit_step(
        self,
        calls: Sequence[tuple[str, str, dict[str, Any]]],
        media_input: Mapping[str, Sequence[FrameSource]],
        *,
        conn_id: ConnId,
        request_id: RequestId,
        max_message_size: int | None = None,
        stream_generation: int | None = None,
    ) -> tuple[str, CommandOutcome] | None:
        """Check a step request's calls, then admit them and the step, or none of it.

        Every call is checked against the contract first. A request whose
        calls all pass is admitted whole: each call is posted as a command
        that carries the request's id and its entry, then the step, with
        nothing between them, so the step reaches the model after every
        command submitted before it. A request with a call that fails posts
        nothing.

        Args:
            calls: The request's calls in order, each as its entry (such as
                ``state.prompt`` or ``commands[2]``), the command name, and
                its arguments with every upload resolved.
            media_input: The checked frames to write to each input track, by
                name.
            conn_id: The connection that asked for the step.
            request_id: The request id the step's response carries.
            max_message_size: The largest message the connection takes, carried
                to the step's result.
            stream_generation: The opening of the connection's output streams
                the request was admitted on, carried to the step's result.

        Returns:
            ``None`` when the request was admitted, else the first call that
            failed the contract, as its entry and the rejected outcome.
        """
        checked: list[tuple[str, Command]] = []
        for entry, name, raw_args in calls:
            try:
                checked.append((entry, self._contract.validate(name, raw_args)))
            except ContractError as error:
                return entry, CommandOutcome.reject(error.field, error.reason)
        for entry, command in checked:
            self._model._submit_command_at(
                command, conn_id, None, step_request_id=request_id, step_entry=entry
            )
        self._model.submit_step(
            StepEnvelope(
                media_input={track: tuple(frames) for track, frames in media_input.items()},
                conn_id=conn_id,
                request_id=request_id,
                max_message_size=max_message_size,
                stream_generation=stream_generation,
            )
        )
        return None

    def push_frames(
        self, media_input: Mapping[str, Sequence[FrameSource]], *, conn_id: ConnId
    ) -> None:
        """Admit frames a client pushed outside any step, in their place among its requests.

        They are posted to the same queue as commands and steps, so the model
        writes them after every step posted before them has run and before any
        step posted after them. Nothing is checked here: every frame was checked
        against its input track when it arrived.

        Args:
            media_input: The checked frames to write to each input track, by
                name.
            conn_id: The connection that pushed them.
        """
        self._model.submit_push(
            PushEnvelope(
                media_input={track: tuple(frames) for track, frames in media_input.items()},
                conn_id=conn_id,
            )
        )

    def input_overflow(self, track: str, frames: int, samples: int = 0) -> str | None:
        """Say how *track*'s input buffer is bounded, when *frames* do not fit it together.

        Args:
            track: The input track's name.
            frames: How many frames would be written to it at once.
            samples: How many audio samples those frames carry.

        Returns:
            The bound in words when the frames do not all fit, so some would
            be evicted before the model reads them; ``None`` when they fit or
            the track takes no input.
        """
        buffer = self._model._input_buffers.get(track)
        if buffer is None or buffer.holds(frames, samples):
            return None
        return buffer.describe_bound()

    # -- inbound: reactor-authoritative, trusted --------------------------

    def dispatch_reactor_event(self, event: ReactorEvent) -> None:
        """Hand the model an authoritative fact, unvalidated.

        Reactor events are authored by the runtime, never by a client, so they
        are trusted and pass straight to the model. Uploads belong here too — the
        runtime has already fetched and vouched for the bytes.
        """
        self._model.post_reactor_event(event)

    # -- inbound: media plane ---------------------------------------------

    def push_media(
        self, track: str, frame: InputFrame, source: ConnId | None = None, session: int = 0
    ) -> int:
        """Route an inbound frame, pushed for *session*, to its track's buffer.

        *source* is the connection that sent it.

        Returns:
            How many buffered frames of the same session the track's bound
            evicted to make room.
        """
        return self._model.push_media(track, frame, source, session)

    # -- outbound: bound once before start --------------------------------

    def bind_outbound(
        self,
        *,
        broadcast: BroadcastSink,
        addressed: AddressedSink,
        media: MediaSink,
        media_ops: MediaOps | None = None,
        failure: FailureSink | None = None,
        session_done: SessionDoneSink | None = None,
        step: StepSink | None = None,
        command_timing: CommandTimingSink | None = None,
        frame_timing: FrameTimingSink | None = None,
        step_refusal: StepRefusalSink | None = None,
        step_results: StepResultsConfig | None = None,
        artifacts: ArtifactOps | None = None,
    ) -> None:
        """Wire the model's outbound paths down into the runner. Call once.

        ``broadcast`` delivers a message to every client; ``addressed`` delivers
        one to a single connection, correlated to a request id when it is a reply
        (a ``None`` message is the bodyless acknowledgement of a command that
        returned nothing); ``media`` receives each emitted :class:`MediaChunk` —
        a chunk asking for backpressure (``chunk.wait``) may hold the caller
        until downstream has room, and the model side dispatches the call to a
        worker thread accordingly. ``media_ops`` carries the playout operations
        behind the model's ``output`` handle, each a one-way call with plain
        arguments. ``failure`` receives the exception that ends the model's run
        loop, at most once, on the model thread — it is how the owner learns
        the model died rather than idled. ``session_done`` is called on the
        model thread once the model has handled a session's end, its
        ``@session_ended`` hook included, and once more when its loop is over.
        ``step`` receives each
        :class:`~reactor_runtime.core.CompletedStep` the model reports, on the
        model thread. ``step_refusal`` receives, on the model thread, each
        step a client requested that the model refused.

        Args:
            broadcast: Sink for a message sent to all clients.
            addressed: Sink for a reply sent to one connection.
            media: Sink for each emitted media chunk.
            media_ops: Operations over the downstream media consumers, for
                the model's ``output`` handle.
            failure: Sink for an unrecoverable crash of the model's run loop.
            session_done: Told that the model is done with the session that ended.
            step: Sink for each step the model reports finished.
            command_timing: Sink for how long each command waited and ran.
            frame_timing: Sink for a frame's time in a stage only the model
                sees, for the connection that sent the frame.
            step_refusal: Sink for each requested step the model refused.
            step_results: How the runtime saves each finished step, for the
                model to read; ``None`` leaves step results off.
            artifacts: Operations over the files the model saves, for its
                :class:`~reactor_runtime.Artifact`; ``None`` leaves it none.

        Raises:
            RuntimeError: If outbound has already been bound.
        """
        if self._outbound_bound:
            raise RuntimeError("bind_outbound must be called once")
        self._model.bind_output(
            broadcast=broadcast,
            addressed=addressed,
            media=media,
            media_ops=media_ops,
            step=step,
        )
        self._model._bind_timing(command_timing=command_timing, frame_timing=frame_timing)
        self._model._bind_step_refusal(step_refusal)
        self._model._bind_session_done(session_done)
        if step_results is not None:
            self._model._bind_step_results(step_results)
        if artifacts is not None:
            self._model._bind_artifacts(artifacts)
        if failure is not None:
            self._model.bind_failure(failure)
        self._outbound_bound = True

    # -- lifecycle --------------------------------------------------------

    def start(self) -> None:
        """Spawn the model thread.

        Raises:
            RuntimeError: If :meth:`bind_outbound` has not been called.
        """
        if not self._outbound_bound:
            raise RuntimeError("bind_outbound must be called before start")
        self._model.start_thread()

    async def stop(self) -> None:
        """Cancel the model loop."""
        self._model.stop()
