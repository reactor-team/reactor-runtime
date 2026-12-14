"""How a ReactorRobotApp bounds its wait for the robot's ``executed`` report.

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
from reactor_runtime.apps.robot.executed import ExecutedReports
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import CompletedStep, ConnId, InputFrame
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.messages import ModelMessage

CONN = ConnId(1001)


class OneCamera(MediaInput):
    scene: Video


class BoundedPolicy(ReactorRobotApp):
    """Waits at most 50 ms for each report and records the observations it saw."""

    media: OneCamera
    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"
    trigger = "executed"
    executed_timeout_ms = 50

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return Actions([[0.0], [1.0]], dt_ms=10.0)


class UnboundedPolicy(BoundedPolicy):
    executed_timeout_ms = None


class LongPolicy(BoundedPolicy):
    executed_timeout_ms = 10_000


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(BoundedPolicy)


def _ready(app: BoundedPolicy) -> tuple[list[ModelMessage], list[CompletedStep]]:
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


async def _go_live(app: BoundedPolicy) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))
    app._join(role=ROBOT, embodiment=None, client=ClientInfo(id=CONN, joined_at=0.0))


@asynccontextmanager
async def _running(app: BoundedPolicy) -> AsyncIterator[asyncio.Task[None]]:
    task = asyncio.create_task(app.run())
    try:
        yield task
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _stamp(n: int) -> int:
    return 1_000 * (n + 1)


def _capture(app: BoundedPolicy, n: int) -> None:
    """Send capture *n* as a robot does: the camera frame and the state, one stamp."""
    frame = InputFrame(data=np.full((2, 2, 3), n % 256, dtype=np.uint8), capture_time_us=_stamp(n))
    app._input_buffers["scene"].push(frame, CONN, app._sessions_started)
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


# -- the setting ---------------------------------------------------------------


def test_the_executed_wait_is_unbounded_by_default() -> None:
    assert ReactorRobotApp.executed_timeout_ms is None


@pytest.mark.parametrize("timeout_ms", [0, -5, float("inf"), float("nan"), True, "50"])
def test_a_timeout_that_is_not_a_positive_number_fails_when_the_class_is_defined(
    timeout_ms: Any,
) -> None:
    with pytest.raises(TypeError, match="executed_timeout_ms must be None or a finite number"):
        type("Bad", (BoundedPolicy,), {"executed_timeout_ms": timeout_ms})


# -- the loop ------------------------------------------------------------------


async def test_past_the_timeout_the_loop_goes_on_with_no_rows_and_counts_the_miss() -> None:
    app = BoundedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        # No report for step 0: the loop goes on once 50 ms have passed.
        await _until(lambda: len(steps) == 2)
        assert app.robot_status().executed_timeouts == 1
        # A report for the chunk whose wait timed out counts for nothing.
        app._executed(step=0, rows=2)
        assert app._reports.awaiting == 1
        app._executed(step=1, rows=1)
        _capture(app, 2)
        await _until(lambda: len(steps) == 3)

    assert [(o.step, o.executed_rows) for o in app.seen] == [(0, None), (1, None), (2, 1)]
    assert app.robot_status().executed_timeouts == 1


async def test_a_report_in_time_ends_the_wait_and_counts_no_miss() -> None:
    app = LongPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        await _stays(lambda: len(steps) == 1)
        app._executed(step=0, rows=2)
        await _until(lambda: len(steps) == 2)

    assert app.seen[1].executed_rows == 2
    assert app.robot_status().executed_timeouts == 0


async def test_without_a_timeout_the_loop_waits_for_the_report() -> None:
    app = UnboundedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        await _stays(lambda: len(steps) == 1, for_s=0.3)

    assert app.robot_status().executed_timeouts == 0


async def test_a_new_session_counts_the_misses_from_zero() -> None:
    app = BoundedPolicy()
    _, steps = _ready(app)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        await _until(lambda: app.robot_status().executed_timeouts == 1)
    await app._dispatch_reactor_event(SessionStarted("t"))

    assert app.robot_status().executed_timeouts == 0


# -- the reports ---------------------------------------------------------------


async def test_the_reports_expire_a_wait_only_past_its_deadline() -> None:
    reports = ExecutedReports(timeout_s=0.5)
    reports.sent(3, wait=True, now=10.0)
    assert reports.remaining(now=10.2) == pytest.approx(0.3)
    assert reports.expire(now=10.4) is None
    assert reports.awaiting == 3
    waiting = asyncio.create_task(reports.wait())
    assert reports.expire(now=10.5) == 3
    await asyncio.wait_for(waiting, 1.0)
    assert reports.awaiting is None
    assert reports.remaining(now=11.0) is None
    assert not reports.report(3, 2)
    assert reports.take_rows() is None
    assert reports.held() == 0


def test_a_report_past_the_deadline_does_not_count_before_expire_runs() -> None:
    reports = ExecutedReports(timeout_s=0.5)
    reports.sent(3, wait=True, now=10.0)
    assert not reports.report(3, 2, now=10.5)
    assert reports.awaiting == 3
    assert reports.expire(now=10.5) == 3
    assert reports.take_rows() is None


def test_a_report_within_the_deadline_counts() -> None:
    reports = ExecutedReports(timeout_s=0.5)
    reports.sent(3, wait=True, now=10.0)
    assert reports.report(3, 2, now=10.4)
    assert reports.awaiting is None
    assert reports.take_rows() == 2


def test_reports_without_a_timeout_never_expire() -> None:
    reports = ExecutedReports()
    reports.sent(0, wait=True, now=0.0)
    assert reports.remaining(now=1e9) is None
    assert reports.expire(now=1e9) is None
    assert reports.awaiting == 0


def test_a_chunk_sent_without_a_wait_has_no_deadline() -> None:
    reports = ExecutedReports(timeout_s=0.1)
    reports.sent(0, wait=False, now=0.0)
    assert reports.expire(now=5.0) is None
    assert reports.report(0, 1)
    assert reports.take_rows() == 1
