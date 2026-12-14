"""The streamed loop of a ReactorRobotApp: camera readers, the synchronizer and the policy.

Frames are pushed into the app's camera tracks as the transport pushes them,
and robot states arrive as ``observe`` commands; the policy records what each
``generate()`` call got.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot import app as robot_app
from reactor_runtime.apps.robot.app import NO_OBSERVATION
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import CompletedStep, ConnId, InputFrame
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.decorators import event
from reactor_runtime.interface.events.errors import ApplicationError
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, Inbound
from reactor_runtime.interface.model.contract import ModelContract

CONN = ConnId(1001)
VIEWER = ConnId(1002)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class StateCamera(MediaInput):
    state: Video


class RecordingPolicy(ReactorRobotApp):
    """Records every observation and the thread ``generate()`` ran on."""

    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"
    media: TwoCameras
    delay_s = 0.0

    def __init__(self) -> None:
        super().__init__()
        self.observations: list[Observation] = []
        self.threads: set[int] = set()
        self.called_at: list[float] = []

    def generate(self, input: Observation, /) -> Actions:
        self.called_at.append(time.monotonic())
        self.threads.add(threading.get_ident())
        if self.delay_s:
            time.sleep(self.delay_s)
        self.observations.append(input)
        return Actions([[float(input.step)]], dt_ms=10.0)


class SlowPolicy(RecordingPolicy):
    delay_s = 0.03


class PacedPolicy(RecordingPolicy):
    fps = 40


class SlowPacedPolicy(RecordingPolicy):
    fps = 1


class BlockingPolicy(RecordingPolicy):
    """Blocks in ``generate()`` until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()

    def generate(self, input: Observation, /) -> Actions:
        self.entered.set()
        self.release.wait(5.0)
        try:
            return super().generate(input)
        finally:
            self.returned.set()


class BlockingPolicyWithCommand(BlockingPolicy):
    """A blocking policy with a command of its own, which waits for the step lock."""

    @event(name="hold", description="A command that does nothing.")
    def _hold(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(RecordingPolicy)


def _ready(app: RecordingPolicy) -> list[CompletedStep]:
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda *args: None,
        media=lambda chunk: None,
        step=steps.append,
    )
    return steps


async def _go_live(app: RecordingPolicy) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))
    app._join(role=ROBOT, embodiment=None, client=ClientInfo(id=CONN, joined_at=0.0))


@asynccontextmanager
async def _running(app: RecordingPolicy) -> AsyncIterator[asyncio.Task[None]]:
    task = asyncio.create_task(app.run())
    try:
        yield task
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _frame(value: int, stamp: int | None) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)


def _capture(app: RecordingPolicy, n: int, *, state: bool = True) -> None:
    """Send capture *n* as a robot does: both camera frames and the state, one stamp."""
    stamp = 1_000 * (n + 1)
    app._input_buffers["scene"].push(_frame(n % 256, stamp), CONN, app._sessions_started)
    app._input_buffers["wrist"].push(_frame(n % 256, stamp), CONN, app._sessions_started)
    if state:
        app._observe(capture_time_us=stamp, state={"n": n})


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


async def test_each_step_gets_one_observation_whose_frames_and_state_match() -> None:
    app = RecordingPolicy()
    steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        for n in range(3):
            _capture(app, n)
            await _until(lambda n=n: len(app.observations) == n + 1)
        await _until(lambda: len(steps) == 3)

    assert [obs.step for obs in app.observations] == [0, 1, 2]
    for n, obs in enumerate(app.observations):
        assert obs.capture_time_us == 1_000 * (n + 1)
        assert set(obs.frames) == {"scene", "wrist"}
        assert (obs.frames["scene"] == n).all()
        assert (obs.frames["wrist"] == n).all()
        assert dict(obs.state) == {"n": n}
        assert dict(obs.skew_us) == {"scene": 0, "wrist": 0}
    assert [step.bundle for step in steps] == [None, None, None]


async def test_states_sent_before_the_gate_opens_join_the_first_frames() -> None:
    app = RecordingPolicy()
    _ready(app)
    await app._dispatch_reactor_event(SessionStarted("s"))
    app._observe(capture_time_us=1_000, state={"n": 0})
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))
    app._join(role=ROBOT, embodiment=None, client=ClientInfo(id=CONN, joined_at=0.0))
    async with _running(app):
        _capture(app, 0, state=False)
        await _until(lambda: len(app.observations) == 1)

    assert dict(app.observations[0].state) == {"n": 0}


async def test_no_complete_capture_means_no_generate_call() -> None:
    app = RecordingPolicy()
    steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        # Frames without their state, and a state for a capture with no frames, too far
        # from the frames' stamp to join them.
        _capture(app, 0, state=False)
        app._observe(capture_time_us=100_000, state={"n": -1})
        await asyncio.sleep(0.05)

    assert app.observations == []
    assert steps == []
    assert app._sync.stats().taken == 0


async def test_the_default_process_input_refuses_with_no_observation() -> None:
    app = RecordingPolicy()
    _ready(app)
    with pytest.raises(ApplicationError, match=NO_OBSERVATION):
        await app.process_input()


async def test_a_frame_without_a_capture_stamp_is_dropped_and_counted() -> None:
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    async with _running(app):
        app._input_buffers["scene"].push(_frame(1, None), CONN, app._sessions_started)
        await _until(lambda: app._unstamped == 1)

    assert app._sync.stats().pushed == 0


async def test_streamed_frames_from_a_role_that_does_not_step_or_no_role_are_dropped() -> None:
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 2))
    app._join(role=OPERATOR, embodiment=None, client=ClientInfo(id=VIEWER, joined_at=0.0))
    stranger = ConnId(VIEWER + 1)
    await app._dispatch_reactor_event(ClientConnected(stranger, 3))
    async with _running(app):
        for source in (VIEWER, stranger):
            for camera in ("scene", "wrist"):
                app._input_buffers[camera].push(_frame(7, 1_000), source, app._sessions_started)
        await _until(lambda: app._input_buffers["wrist"].available == 0)
        assert app._sync.stats().pushed == 0
        app._observe(capture_time_us=1_000, state={"n": 0})
        _capture(app, 1)
        await _until(lambda: len(app.observations) == 1)

    assert [obs.capture_time_us for obs in app.observations] == [2_000]


async def test_the_first_unstamped_frame_of_each_session_is_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    with caplog.at_level(logging.WARNING, logger=robot_app.__name__):
        async with _running(app):
            for _ in range(2):
                app._input_buffers["scene"].push(_frame(1, None), CONN, app._sessions_started)
            await _until(lambda: app._unstamped == 2)
        await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
        await _go_live(app)
        assert app._unstamped == 0
        async with _running(app):
            app._input_buffers["wrist"].push(_frame(1, None), CONN, app._sessions_started)
            await _until(lambda: app._unstamped == 1)

    cameras = [
        getattr(record, "reactor_fields", {}).get("camera")
        for record in caplog.records
        if "unstamped frames refused" in record.getMessage()
    ]
    assert cameras == ["scene", "wrist"]


async def test_stopping_the_loop_waits_for_a_generate_call_in_flight() -> None:
    app = BlockingPolicy()
    _ready(app)
    await _go_live(app)
    task = asyncio.create_task(app.run())
    _capture(app, 0)
    await _until(app.entered.is_set)

    task.cancel()
    await asyncio.sleep(0.05)
    # The model still runs on its thread, so the loop has not ended.
    assert not task.done()

    app.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert app.returned.is_set()


async def test_the_first_capture_of_a_reopened_gate_survives_the_old_readers() -> None:
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(app.observations) == 1)
        await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
        await _go_live(app)
        _capture(app, 1)
        await _until(lambda: len(app.observations) == 2)

    assert app.observations[1].capture_time_us == 2_000


async def test_a_gate_drop_ends_the_wait_for_the_next_slot() -> None:
    app = SlowPacedPolicy()
    _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(app.observations) == 1)
        # The next slot is a second away; the next session steps well before it.
        await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
        await _go_live(app)
        _capture(app, 1)
        await _until(lambda: len(app.observations) == 2, within=0.5)


async def test_a_completed_capture_wakes_a_refused_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # With no fallback in sight, only the push can wake the loop in time.
    monkeypatch.setattr(robot_app, "_REFUSED_SLEEP", 10.0)
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(app.observations) == 1, within=0.5)


async def test_generate_runs_off_the_event_loop() -> None:
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(app.observations) == 1)

    assert app.threads
    assert threading.get_ident() not in app.threads


async def test_a_slow_model_skips_captures_instead_of_queueing_them() -> None:
    app = SlowPolicy()
    _ready(app)
    await _go_live(app)
    sent = 0
    async with _running(app):
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            _capture(app, sent)
            sent += 1
            await asyncio.sleep(0.002)
        # The captures keep coming while the model runs on its thread.
        await asyncio.sleep(0.05)

    stamps = [obs.capture_time_us for obs in app.observations]
    assert stamps == sorted(set(stamps))
    assert 2 <= len(stamps) < sent // 3
    stats = app._sync.stats()
    assert stats.skipped + stats.dropped > 0
    # The loop is cancelled while generate() may still run on its thread, so
    # the last capture taken may not have been recorded yet.
    assert len(stamps) <= stats.taken <= len(stamps) + 1


async def test_a_class_fps_spaces_the_steps() -> None:
    app = PacedPolicy()
    _ready(app)
    await _go_live(app)
    sent = 0
    async with _running(app):
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            _capture(app, sent)
            sent += 1
            await asyncio.sleep(0.002)

    gaps = np.diff(app.called_at)
    assert len(app.called_at) >= 3
    # 40 steps a second, so 25 ms apart; the grid never starts one early.
    assert gaps.min() >= 0.02
    assert len(app.called_at) <= 0.3 * 40 + 2


async def test_the_last_client_leaving_drops_what_the_synchronizer_holds() -> None:
    app = RecordingPolicy()
    _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0, state=False)
        await _until(lambda: app._sync.stats().buffered["scene"] == 1)
        await app._dispatch_reactor_event(ClientDisconnected(CONN, 0))
        await _until(lambda: not any(app._sync.stats().buffered.values()))

    assert app.observations == []


def test_a_camera_named_state_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match="camera named 'state'"):

        class Clashing(ReactorRobotApp):
            media: StateCamera


async def test_the_pacer_keeps_a_grid_and_skips_missed_slots() -> None:
    pacer = PolicyPacer(100)
    assert pacer.period == pytest.approx(0.01)
    started = time.monotonic()
    for _ in range(3):
        await pacer.wait()
        pacer.started()
    assert time.monotonic() - started >= 0.02

    # A step that overruns by more than a slot starts a new grid from its start.
    await asyncio.sleep(0.03)
    await pacer.wait()
    late = time.monotonic()
    pacer.started()
    await pacer.wait()
    assert time.monotonic() - late >= 0.009


async def test_a_set_interrupt_ends_the_pacer_wait() -> None:
    pacer = PolicyPacer(1)
    pacer.started()
    interrupt = asyncio.Event()
    interrupt.set()
    started = time.monotonic()
    await pacer.wait(interrupt)
    assert time.monotonic() - started < 0.1


async def test_a_pacer_without_a_rate_never_waits() -> None:
    pacer = PolicyPacer(None)
    pacer.started()
    started = time.monotonic()
    await pacer.wait()
    assert time.monotonic() - started < 0.005


def test_a_pacer_refuses_a_rate_that_is_not_positive() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        PolicyPacer(0)


def _envelope(app: ReactorRobotApp, name: str, request_id: str, **data: object) -> CommandEnvelope:
    command = ModelContract.of(type(app)).validate(name, data)
    return CommandEnvelope(command, CONN, request_id)


async def test_a_streamed_observe_reaches_the_synchronizer_while_generate_runs() -> None:
    app = BlockingPolicyWithCommand()
    replies: list[object] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: replies.append(request),
        media=lambda chunk: None,
        step=lambda step: None,
    )
    queue: asyncio.Queue[Inbound] = asyncio.Queue()
    app._inbound_q = queue
    inbound = asyncio.create_task(app._inbound_loop())
    await _go_live(app)
    app._roles[CONN] = ROBOT
    try:
        async with _running(app):
            _capture(app, 0)
            await _until(app.entered.is_set)
            # generate() holds the step lock; a command queued now waits for it,
            # and so does everything queued behind it, but not an observe.
            app._put(queue, _envelope(app, "hold", "h"))
            await asyncio.sleep(0.01)
            app._put(queue, _envelope(app, "observe", "o", capture_time_us=2_000, state={"n": 1}))
            await _until(lambda: "o" in replies)

            assert app._sync.stats().buffered["state"] == 1
            assert [e.capture_time_us for e in app._observed.entries()][-1] == 2_000
            assert "h" not in replies, "the queued command ran inside the step"
            app.release.set()
            await _until(lambda: "h" in replies)
    finally:
        app.release.set()
        inbound.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await inbound


async def test_an_observe_that_is_a_call_of_a_step_request_keeps_its_place_in_the_queue() -> None:
    app = RecordingPolicy()
    _ready(app)
    queue: asyncio.Queue[Inbound] = asyncio.Queue()
    envelope = _envelope(app, "observe", "o", capture_time_us=2_000, state={})
    envelope = dataclasses.replace(envelope, step_request_id="r1")

    app._put(queue, envelope)

    assert queue.qsize() == 1
    assert app._observed.entries() == ()
