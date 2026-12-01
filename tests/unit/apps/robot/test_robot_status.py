"""A ReactorRobotApp reports its session in ``robot_status`` and each step's latency.

Commands go through the contract as a client's would; captures are pushed into
the camera track and the ``observe`` command as a robot sends them. Every
message broadcast, and every reply to one connection, is recorded.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot import app as robot_app
from reactor_runtime.apps.robot.messages import ActionsMessage
from reactor_runtime.apps.robot.roles import COMMAND_NOT_ALLOWED, OPERATOR, ROBOT, Joined
from reactor_runtime.apps.robot.status import (
    CLOCK_OFFSET,
    GET_ROBOT_STATUS,
    INVALID_CLOCK_OFFSET,
    STATUS_INTERVAL_S,
    SYNC_COUNTS,
    LatencyWindow,
    RobotStatus,
    parse_clock_offset,
    runtime_now_us,
)
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import CommandFailure, CompletedStep, ConnId, InputFrame
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class OneCamera(MediaInput):
    scene: Video


class StatusPolicy(ReactorRobotApp):
    """Returns one row per step and fails on the steps listed in ``failing``."""

    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"
    media: OneCamera
    failing: frozenset[int] = frozenset()

    def generate(self, input: Observation, /) -> Actions:
        if input.step in self.failing:
            raise RuntimeError(f"no grip on step {input.step}")
        return Actions([[float(input.step)]], dt_ms=20.0)


class FirstStepFails(StatusPolicy):
    failing = frozenset({0})


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(StatusPolicy)


Reply = tuple[ConnId, Any, Any]


class Wire:
    """What the app sent: broadcasts, replies to one connection, and step reports."""

    def __init__(self, app: ReactorRobotApp) -> None:
        self.sent: list[ModelMessage] = []
        self.replies: list[Reply] = []
        self.steps: list[CompletedStep] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=self.sent.append,
            addressed=lambda conn, message, request: self.replies.append((conn, message, request)),
            media=lambda chunk: None,
            step=self.steps.append,
        )

    def statuses(self) -> list[RobotStatus]:
        return [message for message in self.sent if isinstance(message, RobotStatus)]


async def _live(app: ReactorRobotApp, *conns: ConnId) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    for total, conn in enumerate(conns, start=1):
        await app._dispatch_reactor_event(ClientConnected(conn, total))


async def _command(
    app: ReactorRobotApp, conn: ConnId, name: str, request_id: str = "r", **data: Any
) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, request_id))


@asynccontextmanager
async def _running(app: ReactorRobotApp) -> AsyncIterator[None]:
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


def _capture(app: ReactorRobotApp, stamp: int, n: int = 0) -> None:
    """Send one capture as a robot does: the camera frame and the state, one stamp."""
    frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
    app._input_buffers["scene"].push(frame, ARM, app._sessions_started)
    app._observe(capture_time_us=stamp, state={"n": n})


def test_every_robot_app_declares_get_robot_status_and_clock_offset() -> None:
    commands = ModelContract.of(StatusPolicy).commands

    assert GET_ROBOT_STATUS in commands
    assert CLOCK_OFFSET in commands
    roles = StatusPolicy.command_roles()
    assert roles[GET_ROBOT_STATUS] == frozenset({ROBOT, OPERATOR})
    assert roles[CLOCK_OFFSET] == frozenset({ROBOT})


def test_robot_status_goes_on_the_wire_with_every_field() -> None:
    app = StatusPolicy()
    Wire(app)

    wire = app.robot_status().to_wire_format()

    assert wire["type"] == "robot_status"
    assert set(wire["data"]) == {
        "runtime_time_us",
        "steps",
        "connections",
        "refusing",
        "sync",
        "buffered",
        "observe",
        "unstamped",
        "actions_failed",
        "executed_timeouts",
        "clock_offset_us",
        "capture_to_action_p50_ms",
        "capture_to_action_p95_ms",
        "view_emitted",
        "view_stamps",
        "policy_enabled",
    }
    assert set(wire["data"]["sync"]) == set(SYNC_COUNTS)
    assert set(wire["data"]["observe"]) == {"accepted", "refused", "evicted", "buffered"}
    assert set(wire["data"]["buffered"]) == {"scene", "state"}


async def test_a_join_that_changes_the_roles_sends_the_status_to_everyone() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM, VIEWER)
    wire.sent.clear()

    await _command(app, ARM, "join", "join-1", role=ROBOT)

    [(conn, joined, request_id)] = wire.replies
    assert (conn, request_id) == (ARM, "join-1")
    assert isinstance(joined, Joined)
    [status] = wire.statuses()
    assert status.connections == {ROBOT: 1, OPERATOR: 1}


async def test_a_join_that_changes_nothing_sends_the_status_to_the_joiner_after_joined() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM, VIEWER)
    await _command(app, ARM, "join", role=ROBOT)
    wire.sent.clear()
    wire.replies.clear()

    await _command(app, ARM, "join", "join-2", role=ROBOT)

    assert wire.statuses() == []
    [(_, joined, request_id), (conn, status, unsolicited)] = wire.replies
    assert isinstance(joined, Joined)
    assert request_id == "join-2"
    assert conn == ARM
    assert isinstance(status, RobotStatus)
    assert unsolicited is None
    assert status.connections == {ROBOT: 1, OPERATOR: 1}


async def test_a_refused_join_sends_no_status() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    wire.sent.clear()

    await _command(app, ARM, "join", role="pilot")

    [(_, failure, _)] = wire.replies
    assert isinstance(failure, CommandFailure)
    assert wire.statuses() == []


async def test_a_connection_leaving_sends_the_status_and_one_arriving_does_not() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app)

    # A connection that just arrived has not settled its wire format yet.
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 2))
    assert wire.statuses() == []

    await app._dispatch_reactor_event(ClientDisconnected(VIEWER, 1))

    assert [status.connections for status in wire.statuses()] == [{ROBOT: 0, OPERATOR: 1}]


async def test_get_robot_status_answers_the_sender_only() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM, VIEWER)
    wire.sent.clear()

    await _command(app, VIEWER, GET_ROBOT_STATUS, "status-1")

    [(conn, status, request_id)] = wire.replies
    assert (conn, request_id) == (VIEWER, "status-1")
    assert isinstance(status, RobotStatus)
    assert wire.statuses() == []
    before, after = status.runtime_time_us, runtime_now_us()
    assert 0 <= after - before < 1_000_000


async def test_the_status_counts_what_the_session_received_and_ran() -> None:
    app = FirstStepFails()
    wire = Wire(app)
    await _live(app, ARM)
    await _command(app, ARM, "join", role=ROBOT)
    async with _running(app):
        for n in range(3):
            _capture(app, 1_000 * (n + 1), n)
            await _until(lambda n=n: len(wire.steps) == n + 1)
        await _command(app, ARM, "observe", "bad", capture_time_us="late", state={})
        unstamped = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8))
        app._input_buffers["scene"].push(unstamped, ARM, app._sessions_started)
        await _until(lambda: app._unstamped == 1)

    status = app.robot_status()
    assert status.steps == 3
    assert status.actions_failed == 1
    assert status.unstamped == 1
    assert status.refusing == ["scene"]
    assert status.sync["pushed"] >= 6
    assert status.sync["taken"] == 3
    assert status.sync["jumps"] == 0
    assert status.observe == {"accepted": 3, "refused": 1, "evicted": 0, "buffered": 3}
    assert status.connections == {ROBOT: 1, OPERATOR: 0}
    # A camera refused sends the status at once, naming it.
    assert wire.statuses()[-1].refusing == ["scene"]


async def test_a_new_session_counts_from_zero() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    await _command(app, ARM, "join", role=ROBOT)
    await _command(app, ARM, CLOCK_OFFSET, offset_us=5)
    async with _running(app):
        _capture(app, 1_000)
        await _until(lambda: len(wire.steps) == 1)

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
    await _live(app, ARM)

    status = app.robot_status()
    assert status.steps == 0
    assert all(count == 0 for name, count in status.sync.items() if name != "resets")
    assert status.observe["accepted"] == 0
    assert status.clock_offset_us is None
    assert status.capture_to_action_p50_ms is None


async def test_the_status_goes_out_every_interval_while_the_loop_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert STATUS_INTERVAL_S == 1.0
    monkeypatch.setattr(robot_app, "STATUS_INTERVAL_S", 0.02)
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    wire.sent.clear()

    async with _running(app):
        await _until(lambda: len(wire.statuses()) >= 3)
    sent = len(wire.statuses())
    await asyncio.sleep(0.06)

    assert len(wire.statuses()) == sent


async def test_without_a_clock_offset_the_latency_is_unknown() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    await _command(app, ARM, "join", role=ROBOT)
    async with _running(app):
        _capture(app, 1_000)
        await _until(lambda: len(wire.steps) == 1)

    [actions] = [m for m in wire.sent if isinstance(m, ActionsMessage)]
    assert actions.capture_to_action_ms is None
    status = app.robot_status()
    assert status.clock_offset_us is None
    assert (status.capture_to_action_p50_ms, status.capture_to_action_p95_ms) == (None, None)


async def test_the_latency_runs_from_the_capture_on_the_robot_clock_to_the_actions() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    await _command(app, ARM, "join", role=ROBOT)
    # The robot's clock runs 7 s behind the runtime's.
    offset_us = 7_000_000
    wire.sent.clear()
    await _command(app, ARM, CLOCK_OFFSET, offset_us=offset_us)
    # Knowing the offset is a change of state, so every connection hears of it.
    assert wire.statuses()[-1].clock_offset_us == offset_us
    async with _running(app):
        for n in range(3):
            # Each capture was taken 30 ms ago, on the robot's clock.
            _capture(app, runtime_now_us() - offset_us - 30_000, n)
            await _until(lambda n=n: len(wire.steps) == n + 1)

    delivered = [m for m in wire.sent if isinstance(m, ActionsMessage)]
    assert len(delivered) == 3
    for actions in delivered:
        assert actions.capture_to_action_ms is not None
        assert 30.0 <= actions.capture_to_action_ms < 1_000.0
    status = app.robot_status()
    assert status.capture_to_action_p50_ms is not None
    assert status.capture_to_action_p95_ms is not None
    assert 30.0 <= status.capture_to_action_p50_ms <= status.capture_to_action_p95_ms < 1_000.0


@pytest.mark.parametrize("offset_us", [None, "5", 1.5, True, [3]])
async def test_a_clock_offset_that_is_not_an_integer_is_refused(offset_us: Any) -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    await _command(app, ARM, "join", role=ROBOT)
    wire.replies.clear()

    await _command(app, ARM, CLOCK_OFFSET, "offset", offset_us=offset_us)

    [(_, failure, request_id)] = wire.replies
    assert request_id == "offset"
    assert isinstance(failure, CommandFailure)
    assert failure.code == INVALID_CLOCK_OFFSET
    assert app.robot_status().clock_offset_us is None


async def test_only_a_role_that_steps_may_report_a_clock_offset() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, VIEWER)

    await _command(app, VIEWER, CLOCK_OFFSET, "offset", offset_us=10)

    [(_, failure, _)] = wire.replies
    assert isinstance(failure, CommandFailure)
    assert failure.code == COMMAND_NOT_ALLOWED
    assert app.robot_status().clock_offset_us is None


async def test_a_clock_jump_forgets_the_offset_and_the_latency() -> None:
    app = StatusPolicy()
    wire = Wire(app)
    await _live(app, ARM)
    await _command(app, ARM, "join", role=ROBOT)
    await _command(app, ARM, CLOCK_OFFSET, offset_us=0)
    app._observe(capture_time_us=100_000_000, state={})
    wire.sent.clear()

    # The robot restarted: its clock is back near zero.
    app._observe(capture_time_us=1_000, state={})

    [status] = wire.statuses()
    assert status.sync["jumps"] == 1
    assert status.clock_offset_us is None


def test_the_latency_window_applies_the_offset_when_read() -> None:
    window = LatencyWindow(size=4)
    for capture, sent in [(0, 10_000), (0, 20_000), (0, 30_000), (0, 40_000), (0, 50_000)]:
        window.add(capture, sent)

    assert len(window) == 4
    assert window.percentiles(None) == (None, None)
    p50, p95 = window.percentiles(5_000)
    assert p50 == pytest.approx(30.0)
    assert p95 == pytest.approx(43.5)
    assert window.latency_ms(1_000, 9_000, 2_000) == pytest.approx(6.0)
    window.clear()
    assert window.percentiles(0) == (None, None)


@pytest.mark.parametrize(
    ("value", "parsed"),
    [(0, 0), (-1520, -1520), (12.0, 12), (12.5, None), (True, None), ("3", None), (None, None)],
)
def test_parse_clock_offset(value: Any, parsed: int | None) -> None:
    assert parse_clock_offset(value) == parsed
