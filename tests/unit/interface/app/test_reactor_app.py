import asyncio
import threading
import time
from typing import Any

import pytest

from reactor_runtime import (
    ClientInfo,
    CommandError,
    ModelMessage,
    Output,
    ReactorApp,
    Video,
    connected,
    disconnected,
    event,
    session_ended,
    session_started,
)
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    Command,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import CommandFailure, ConnId
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, RequestId
from reactor_runtime.runner.stages import command_stages

Addressed = list[tuple[ConnId, ModelMessage | CommandFailure | None, RequestId | None]]


class Out(Output):
    main: Video


class BrightnessSet(ModelMessage):
    value: int


class Model(ReactorApp):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[Any, ...]] = []
        self.value: int | None = None

    @event(name="set_value")
    async def set_value(self, value: int = 0) -> BrightnessSet:
        self.value = value
        return BrightnessSet(value=value)

    @event(name="touch")
    async def touch(self, client: ClientInfo) -> None:
        self.calls.append(("touch", client.id))

    @event(name="boom")
    async def boom(self) -> None:
        raise RuntimeError("kaboom /srv/secret.db")

    @event(name="refuse")
    async def refuse(self) -> None:
        raise CommandError("quota_exceeded", "No credits remain for this session.")

    @connected
    async def on_connect(self, client: ClientInfo) -> None:
        self.calls.append(("connected", client.id))

    @disconnected
    def on_disconnect(self) -> None:
        self.calls.append(("disconnected",))

    @session_started
    def on_start(self) -> None:
        self.calls.append(("session_started",))

    @session_ended
    async def on_end(self) -> None:
        self.calls.append(("session_ended",))

    async def run(self) -> None:
        await asyncio.Event().wait()


def _ready(model: Model) -> Addressed:
    """Bring a model's loop-bound state up and capture its addressed sends."""
    addressed: Addressed = []
    model._on_loop_ready()
    model.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn_id, message, request_id: addressed.append(
            (conn_id, message, request_id)
        ),
        media=lambda chunk: None,
    )
    return addressed


def _cmd(name: str, **args: Any) -> Command:
    """Validate raw args into the typed command the contract resolves."""
    return Model.__reactor_contract__.validate(name, args)


async def test_command_invokes_handler_and_replies_to_sender() -> None:
    model = Model()
    addressed = _ready(model)
    envelope = CommandEnvelope(_cmd("set_value", value=7), ConnId(1001), "req-1")
    await model._dispatch_command(envelope)
    assert model.value == 7
    assert addressed == [(ConnId(1001), BrightnessSet(value=7), "req-1")]


async def test_command_returning_none_acks_with_a_bodyless_reply() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("touch"), ConnId(1001), "req-2"))
    assert model.calls == [("touch", ConnId(1001))]
    assert addressed == [(ConnId(1001), None, "req-2")]


async def test_command_returning_none_without_a_request_id_sends_nothing() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("touch"), ConnId(1001), None))
    assert model.calls == [("touch", ConnId(1001))]
    assert addressed == []


async def test_reserved_client_is_the_sending_connection() -> None:
    model = Model()
    _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("touch"), ConnId(1234), "req-3"))
    assert model.calls == [("touch", ConnId(1234))]


async def test_an_uncaught_handler_exception_answers_with_a_generic_failure() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("boom"), ConnId(1001), "req-4"))
    # The client learns the command failed, and the exception's own text — which
    # can name a path or a credential — stays in the log.
    assert addressed == [
        (
            ConnId(1001),
            CommandFailure("internal_error", "The handler raised an unexpected error."),
            "req-4",
        )
    ]


async def test_a_command_error_answers_with_the_author_s_code_and_message() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("refuse"), ConnId(1001), "req-5"))
    assert addressed == [
        (
            ConnId(1001),
            CommandFailure("quota_exceeded", "No credits remain for this session."),
            "req-5",
        )
    ]


async def test_an_uncorrelated_failure_reaches_the_sink_for_the_journal() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("refuse"), ConnId(1001), None))
    # The model reports every failure. Whether one without a request id can be put
    # on the wire is the runner's call, which journals it and sends nothing.
    assert addressed == [
        (
            ConnId(1001),
            CommandFailure("quota_exceeded", "No credits remain for this session."),
            None,
        )
    ]


async def test_a_failure_is_dropped_without_an_originating_connection() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("refuse"), None, "req-6"))
    assert addressed == []


async def test_return_value_is_dropped_without_an_originating_connection() -> None:
    model = Model()
    addressed = _ready(model)
    await model._dispatch_command(CommandEnvelope(_cmd("set_value", value=3), None, "req-7"))
    assert model.value == 3
    assert addressed == []


async def test_a_handler_and_a_hook_can_tell_the_system_client_apart() -> None:
    seen: list[tuple[str, bool]] = []

    class Watching(ReactorApp):
        @event(name="touch")
        async def touch(self, client: ClientInfo) -> None:
            seen.append(("touch", client.system))

        @connected
        async def on_connect(self, client: ClientInfo) -> None:
            seen.append(("connected", client.system))

        async def run(self) -> None:
            await asyncio.Event().wait()

    model = Watching()
    model._on_loop_ready()
    model.bind_output(
        broadcast=lambda message: None, addressed=lambda *args: None, media=lambda chunk: None
    )
    await model._dispatch_reactor_event(ClientConnected(ConnId(0), 1, system=True))
    await model._dispatch_reactor_event(ClientConnected(ConnId(1002), 2))
    command = Watching.__reactor_contract__.validate("touch", {})
    await model._dispatch_command(CommandEnvelope(command, ConnId(0), None))
    await model._dispatch_command(CommandEnvelope(command, ConnId(1002), None))

    assert seen == [
        ("connected", True),
        ("connected", False),
        ("touch", True),
        ("touch", False),
    ]


async def test_client_connected_sets_the_event_and_fires_the_hook() -> None:
    model = Model()
    _ready(model)
    await model._dispatch_reactor_event(ClientConnected(ConnId(1001), 1))
    assert model.connected.is_set()
    assert ("connected", ConnId(1001)) in model.calls
    assert ConnId(1001) in model._clients


async def test_client_disconnected_clears_the_event_and_forgets_the_client() -> None:
    model = Model()
    _ready(model)
    await model._dispatch_reactor_event(ClientConnected(ConnId(1001), 1))
    await model._dispatch_reactor_event(ClientDisconnected(ConnId(1001), 0))
    assert not model.connected.is_set()
    assert ("disconnected",) in model.calls
    assert ConnId(1001) not in model._clients


async def test_session_started_and_ended_hooks_fire() -> None:
    model = Model()
    _ready(model)
    await model._dispatch_reactor_event(SessionStarted("s-1"))
    await model._dispatch_reactor_event(SessionEnded("s-1", EndReason.STOPPED))
    assert ("session_started",) in model.calls
    assert ("session_ended",) in model.calls


class ClosingModel(Model):
    """Records when its session-end seam runs, and what it sees then.

    The seam is the runtime's own, for its app classes: a class outside the
    runtime may not replace it, so this one declares a module inside it.
    """

    __module__ = "reactor_runtime.tests"

    async def _before_session_ended(self) -> None:
        self.calls.append(("before", self._live.is_set(), self._step_lock.locked()))
        await asyncio.sleep(0)


async def test_the_session_end_seam_runs_after_the_gate_drops_under_the_hooks_lock() -> None:
    model = ClosingModel()
    _ready(model)
    await model._dispatch_reactor_event(SessionStarted("s-1"))
    await model._dispatch_reactor_event(ClientConnected(ConnId(1001), 1))
    assert model._live.is_set()

    await model._dispatch_reactor_event(SessionEnded("s-1", EndReason.STOPPED))

    ends = [call for call in model.calls if call[0] in ("before", "session_ended")]
    assert ends == [("before", False, True), ("session_ended",)]


async def test_the_session_end_seam_does_nothing_on_a_reactor_app() -> None:
    model = Model()
    _ready(model)
    await model._dispatch_reactor_event(SessionStarted("s-1"))

    await model._before_session_ended()

    assert model.calls == [("session_started",)]


async def test_session_end_clears_occupancy_without_a_per_client_close() -> None:
    model = Model()
    _ready(model)
    await model._dispatch_reactor_event(ClientConnected(ConnId(1001), 1))
    assert model.connected.is_set()
    await model._dispatch_reactor_event(SessionEnded("s-1", EndReason.STOPPED))
    assert not model.connected.is_set()
    assert model._clients == {}


async def test_client_send_routes_addressed_without_a_request_id() -> None:
    model = Model()
    addressed = _ready(model)
    client = model._client_for(ConnId(1001))
    assert client is not None
    await client.send(BrightnessSet(value=9))
    assert addressed == [(ConnId(1001), BrightnessSet(value=9), None)]


def test_events_posted_before_the_model_loop_runs_are_delivered_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The runtime is ready as soon as the model thread is spawned, so an event can
    # arrive before the thread's loop runs. Hold the loop back to post in that
    # window: the session start and the command must still reach the model.
    model = Model()
    addressed: Addressed = []
    model.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn_id, message, request_id: addressed.append(
            (conn_id, message, request_id)
        ),
        media=lambda chunk: None,
    )
    gate = threading.Event()
    run = model._run

    def held_run() -> None:
        gate.wait(5)
        run()

    monkeypatch.setattr(model, "_run", held_run)
    model.start_thread()
    try:
        model.post_reactor_event(ClientConnected(ConnId(1001), 1))
        model.submit_command(_cmd("set_value", value=42), ConnId(1001), "req-9")
        gate.set()
        deadline = time.monotonic() + 2
        while model.value != 42 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert model.value == 42
        assert (ConnId(1001), BrightnessSet(value=42), "req-9") in addressed
    finally:
        model.stop()
        time.sleep(0.1)


def test_loops_drain_the_queues_on_the_model_thread() -> None:
    model = Model()
    addressed: Addressed = []
    model.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn_id, message, request_id: addressed.append(
            (conn_id, message, request_id)
        ),
        media=lambda chunk: None,
    )
    model.start_thread()
    try:
        time.sleep(0.15)  # let the loop bootstrap its queues and dispatchers
        model.post_reactor_event(ClientConnected(ConnId(1001), 1))
        model.submit_command(_cmd("set_value", value=42), ConnId(1001), "req-9")
        time.sleep(0.25)
        assert model.value == 42
        assert (ConnId(1001), BrightnessSet(value=42), "req-9") in addressed
        assert model.connected.is_set()
    finally:
        model.stop()
        time.sleep(0.1)


def _timed(model: Model) -> list[tuple[ConnId, dict[str, float]]]:
    """Bring a model up and capture each command's stages from its command timing reports."""
    timings: list[tuple[ConnId, dict[str, float]]] = []
    model._on_loop_ready()
    model.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn_id, message, request_id: None,
        media=lambda chunk: None,
    )
    model._bind_timing(
        command_timing=lambda conn_id, _session, times: timings.append(
            (conn_id, command_stages(times))
        ),
    )
    return timings


async def test_a_command_reports_its_wait_for_the_handler_and_the_handlers_run() -> None:
    model = Model()
    timings = _timed(model)
    received_at = time.monotonic() - 0.05

    await model._dispatch_command(
        CommandEnvelope(_cmd("set_value", value=1), ConnId(1001), "req-t", received_at)
    )

    [(conn_id, stages)] = timings
    assert conn_id == ConnId(1001)
    assert stages["dispatch"] >= 50.0
    assert stages["handler"] >= 0.0


async def test_a_failing_handler_still_reports_its_times() -> None:
    model = Model()
    timings = _timed(model)

    await model._dispatch_command(
        CommandEnvelope(_cmd("boom"), ConnId(1001), "req-b", time.monotonic())
    )

    assert len(timings) == 1


async def test_a_command_without_an_arrival_time_or_a_connection_reports_nothing() -> None:
    model = Model()
    timings = _timed(model)

    await model._dispatch_command(CommandEnvelope(_cmd("set_value", value=1), ConnId(1001), "r"))
    await model._dispatch_command(
        CommandEnvelope(_cmd("set_value", value=1), None, "r", time.monotonic())
    )

    assert timings == []


async def test_a_command_reports_the_parts_of_its_wait() -> None:
    model = Model()
    timings = _timed(model)
    now = time.monotonic()

    await model._dispatch_command(
        CommandEnvelope(_cmd("set_value", value=1), ConnId(1001), "req-p", now - 0.05, now - 0.02)
    )

    [(_, split)] = timings
    assert split["start_wait"] == 0.0
    assert split["parse"] == pytest.approx(30.0, abs=1.0)
    assert split["model_queue"] >= 20.0
    assert split["lock_wait"] >= 0.0
    total = split["parse"] + split["model_queue"] + split["lock_wait"]
    assert total == pytest.approx(split["dispatch"], abs=0.01)


async def test_a_command_held_for_the_starting_input_reports_the_hold_apart_from_parse() -> None:
    model = Model()
    timings = _timed(model)
    now = time.monotonic()

    await model._dispatch_command(
        CommandEnvelope(
            _cmd("set_value", value=1), ConnId(1001), "req-h", now - 0.05, now - 0.02, 25.0
        )
    )

    [(_, split)] = timings
    assert split["start_wait"] == 25.0
    assert split["parse"] == pytest.approx(5.0, abs=1.0)
