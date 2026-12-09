"""How a ReactorRobotApp waits for the robot's ``executed`` report: ``trigger`` and ``executed``.

Captures are pushed into the app's camera track and its ``observe`` command as
a robot sends them; the reports go through the ``executed`` command handler.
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
from reactor_runtime.apps.robot.executed import (
    INVALID_EXECUTED,
    ExecutedError,
    ExecutedReports,
    parse_executed,
)
from reactor_runtime.apps.robot.messages import ActionsMessage
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core.model import ClientConnected, ClientDisconnected, SessionStarted
from reactor_runtime.core.values import CompletedStep, ConnId, InputFrame
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.errors import CommandError
from reactor_runtime.interface.events.messages import ModelMessage

CONN = ConnId(1001)
OPERATOR_CONN = ConnId(1002)
BACK = ConnId(1003)


class OneCamera(MediaInput):
    scene: Video


class TickPolicy(ReactorRobotApp):
    """Returns a two-row chunk and records the observations it saw."""

    media: OneCamera
    failing: frozenset[int] = frozenset()

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        if input.step in self.failing:
            raise RuntimeError(f"no grip on step {input.step}")
        return Actions([[0.0], [1.0]], dt_ms=10.0)


class ExecutedPolicy(TickPolicy):
    trigger = "executed"


class FlakyExecutedPolicy(ExecutedPolicy):
    failing = frozenset({0})


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(TickPolicy)


def _ready(app: TickPolicy) -> tuple[list[ModelMessage], list[CompletedStep]]:
    sent: list[ModelMessage] = []
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda *args: None,
        media=lambda chunk: None,
        step=steps.append,
    )
    return sent, steps


async def _go_live(app: TickPolicy) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))
    app._join(role=ROBOT, client=ClientInfo(id=CONN, joined_at=0.0))


@asynccontextmanager
async def _running(app: TickPolicy) -> AsyncIterator[asyncio.Task[None]]:
    task = asyncio.create_task(app.run())
    try:
        yield task
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _stamp(n: int) -> int:
    return 1_000 * (n + 1)


def _capture(app: TickPolicy, n: int, conn: ConnId = CONN) -> None:
    """Send capture *n* as the robot on *conn* does: the camera frame and the state, one stamp."""
    frame = InputFrame(data=np.full((2, 2, 3), n % 256, dtype=np.uint8), capture_time_us=_stamp(n))
    app._input_buffers["scene"].push(frame, conn, app._sessions_started)
    app._observe(capture_time_us=_stamp(n), state={"n": n})


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


async def _stays(condition: Callable[[], bool], for_s: float = 0.15) -> None:
    deadline = time.monotonic() + for_s
    while time.monotonic() < deadline:
        assert condition()
        await asyncio.sleep(0.005)


def _actions(sent: list[ModelMessage]) -> list[ActionsMessage]:
    return [message for message in sent if isinstance(message, ActionsMessage)]


# -- the setting ---------------------------------------------------------------


def test_trigger_defaults_to_tick() -> None:
    assert TickPolicy.trigger == "tick"


@pytest.mark.parametrize("trigger", ["executd", None, 1])
def test_a_trigger_that_is_not_tick_or_executed_fails_when_the_class_is_defined(
    trigger: Any,
) -> None:
    with pytest.raises(TypeError, match="trigger must be one of tick, executed"):
        type("Bad", (TickPolicy,), {"trigger": trigger})


def test_executed_is_a_command_of_the_contract() -> None:
    assert "executed" in TickPolicy.command_roles()


def test_a_subclass_cannot_declare_its_own_executed() -> None:
    from reactor_runtime import event

    with pytest.raises(ValueError, match="duplicate command name 'executed'"):

        class Shadowing(ReactorRobotApp):
            @event(name="executed")
            def mine(self, step: int) -> None:
                pass


# -- the wait ------------------------------------------------------------------


async def test_with_executed_the_loop_advances_only_after_the_previous_chunk_is_reported() -> None:
    app = ExecutedPolicy()
    sent, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        # The first step of the session does not wait.
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        await _stays(lambda: len(steps) == 1)
        app._executed(step=0, rows=2)
        await _until(lambda: len(steps) == 2)
        _capture(app, 2)
        await _stays(lambda: len(steps) == 2)
        app._executed(step=1, rows=1)
        await _until(lambda: len(steps) == 3)

    assert [a.step for a in _actions(sent)] == [0, 1, 2]
    assert [(o.step, o.executed_rows) for o in app.seen] == [(0, None), (1, 2), (2, 1)]


async def test_with_executed_the_next_observation_is_the_newest_capture_once_reported() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        for n in (1, 2, 3):
            _capture(app, n)
        await _stays(lambda: len(steps) == 1)
        app._executed(step=0, rows=2)
        await _until(lambda: len(steps) == 2)

    assert app.seen[1].capture_time_us == _stamp(3)


async def test_a_report_for_another_step_does_not_end_the_wait() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        app._executed(step=7, rows=2)
        await _stays(lambda: len(steps) == 1)
        app._executed(step=0, rows=0)
        await _until(lambda: len(steps) == 2)

    assert app.seen[1].executed_rows == 0


async def test_a_step_that_sent_no_chunk_does_not_wait() -> None:
    app = FlakyExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        await _until(lambda: len(steps) == 2)

    assert steps[0].error == "RuntimeError: no grip on step 0"
    assert app.seen[1].executed_rows is None


async def test_with_tick_the_loop_never_waits_but_a_report_still_reaches_the_observation() -> None:
    app = TickPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        await _until(lambda: len(steps) == 2)
        app._executed(step=1, rows=2)
        _capture(app, 2)
        await _until(lambda: len(steps) == 3)
        _capture(app, 3)
        await _until(lambda: len(steps) == 4)

    assert [o.executed_rows for o in app.seen] == [None, None, 2, None]


async def test_the_last_client_leaving_drops_the_wait() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        assert app._reports.awaiting == 0
        await app._dispatch_reactor_event(ClientDisconnected(CONN, 0))
        assert app._reports.held() == 0


async def test_a_robot_that_leaves_while_an_operator_stays_is_not_owed_its_report() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    app._roles[CONN] = ROBOT
    await app._dispatch_reactor_event(ClientConnected(OPERATOR_CONN, 2))
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        assert app._reports.awaiting == 0
        await app._dispatch_reactor_event(ClientDisconnected(CONN, 1))
        assert app._reports.held() == 0
        await app._dispatch_reactor_event(ClientConnected(BACK, 2))
        app._roles[BACK] = ROBOT
        # The new connection never got step 0's chunk and does not answer it.
        _capture(app, 1, BACK)
        await _until(lambda: len(steps) == 2)

    assert app.seen[1].capture_time_us == _stamp(1)


async def test_an_operator_leaving_keeps_the_wait() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    app._roles[CONN] = ROBOT
    await app._dispatch_reactor_event(ClientConnected(OPERATOR_CONN, 2))
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        await app._dispatch_reactor_event(ClientDisconnected(OPERATOR_CONN, 1))
        assert app._reports.awaiting == 0


async def test_a_reset_wakes_a_wait_in_progress() -> None:
    reports = ExecutedReports()
    reports.sent(0, wait=True)
    waiting = asyncio.create_task(reports.wait())
    await asyncio.sleep(0)
    assert not waiting.done()
    reports.reset()
    await asyncio.wait_for(waiting, 0.1)


async def test_a_chunk_sent_without_a_wait_ends_a_wait_in_progress() -> None:
    reports = ExecutedReports()
    reports.sent(0, wait=True)
    waiting = asyncio.create_task(reports.wait())
    await asyncio.sleep(0)
    reports.sent(1, wait=False)
    await asyncio.wait_for(waiting, 0.1)


async def test_a_robot_clock_jump_drops_the_wait() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        # A robot that restarted is not owed the old chunk's report.
        _capture(app, 20_000)
        await _until(lambda: len(steps) == 2)

    assert app.seen[1].capture_time_us == _stamp(20_000)
    assert app.seen[1].executed_rows is None


async def test_a_new_session_does_not_wait() -> None:
    app = ExecutedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
    await app._dispatch_reactor_event(SessionStarted("t"))
    assert app._reports.held() == 0


# -- the message ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "rows", "reason"),
    [
        (None, 1, "needs step"),
        (0, None, "needs rows"),
        ("0", 1, "step must be an integer"),
        (0, 1.5, "rows must be an integer"),
        (True, 1, "step must be an integer"),
        (-1, 1, "step must be zero or more"),
        (0, -2, "rows must be zero or more"),
    ],
)
def test_a_malformed_executed_is_refused(step: Any, rows: Any, reason: str) -> None:
    app = ExecutedPolicy()
    _ready(app)
    with pytest.raises(CommandError, match=reason) as refused:
        app._executed(step=step, rows=rows)
    assert refused.value.code == INVALID_EXECUTED
    assert app._reports.held() == 0


def test_integral_floats_are_taken_as_integers() -> None:
    assert parse_executed(3.0, 8.0) == (3, 8)


def test_an_infinite_rows_is_refused() -> None:
    with pytest.raises(ExecutedError):
        parse_executed(0, float("inf"))


async def test_the_reports_count_only_for_the_newest_chunk_sent() -> None:
    reports = ExecutedReports()
    assert not reports.report(0, 1)
    reports.sent(0, wait=True)
    reports.sent(1, wait=True)
    assert not reports.report(0, 2)
    assert reports.awaiting == 1
    waiting = asyncio.create_task(reports.wait())
    await asyncio.sleep(0.01)
    assert not waiting.done()
    assert reports.report(1, 2)
    await asyncio.wait_for(waiting, 1.0)
    assert reports.awaiting is None
    assert reports.take_rows() == 2
    assert reports.take_rows() is None
    reports.reset()
    assert reports.held() == 0
