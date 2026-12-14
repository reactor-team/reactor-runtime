"""Each saved step keeps what the robot reported it played of the chunk before it.

``step.json`` carries ``executed_step`` and ``executed_rows``: the robot's
``executed`` report the step's observation took. Streamed steps run in the
app's own loop, with ``trigger`` ``"tick"`` and ``"executed"``; stepped steps
go through the app's inbound queue as a client's requests do, each carrying
its capture's state, and its report on the step before, as calls.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.executed import ExecutedReports
from reactor_runtime.apps.robot.results import STEP_FILE
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core import StepResultsConfig
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import CompletedStep, ConnId, InputFrame, StepRefusal
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
SAVING = StepResultsConfig(enabled=True)


class OneCamera(MediaInput):
    scene: Video


class TickArm(ReactorRobotApp):
    """Returns a three-row chunk and records the observations it saw."""

    media: OneCamera
    episodes = "implicit"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return Actions([[0.0], [1.0], [2.0]], dt_ms=10.0)


class ExecutedArm(TickArm):
    trigger = "executed"


class TimedArm(ExecutedArm):
    executed_timeout_ms = 30.0


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (TickArm, ExecutedArm, TimedArm):
        register_model(cls)


def _stamp(n: int) -> int:
    return 1_000 * (n + 1)


def _frame(n: int) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), n % 256, dtype=np.uint8), capture_time_us=_stamp(n))


def _executed(step: CompletedStep) -> tuple[Any, Any]:
    data = step.files[STEP_FILE]
    assert isinstance(data, bytes)
    record = json.loads(data)
    return record["executed_step"], record["executed_rows"]


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


# -- streamed ----------------------------------------------------------------------


class Streamed:
    """An app in a streamed session with its robot joined, saving step results."""

    def __init__(self, app: TickArm) -> None:
        self.app = app
        self.steps: list[CompletedStep] = []
        app._on_loop_ready()
        app._bind_step_results(SAVING)
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda *args: None,
            media=lambda chunk: None,
            step=self.steps.append,
        )

    async def live(self) -> None:
        await self.app._dispatch_reactor_event(SessionStarted("s"))
        await self.app._dispatch_reactor_event(ClientConnected(ARM, 1))
        self.app._join(role=ROBOT, client=ClientInfo(id=ARM, joined_at=0.0))

    def capture(self, n: int) -> None:
        self.app._input_buffers["scene"].push(_frame(n), ARM, self.app._sessions_started)
        self.app._observe(capture_time_us=_stamp(n), state={"n": n})

    async def step(self, n: int) -> None:
        """Send capture *n* and wait for the step it runs."""
        count = len(self.steps)
        self.capture(n)
        await _until(lambda: len(self.steps) == count + 1)


@asynccontextmanager
async def _streamed(app: TickArm) -> AsyncIterator[Streamed]:
    harness = Streamed(app)
    await harness.live()
    task = asyncio.create_task(app.run())
    try:
        yield harness
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_a_streamed_step_keeps_the_report_its_observation_took() -> None:
    async with _streamed(ExecutedArm()) as streamed:
        await streamed.step(0)
        streamed.app._executed(step=0, rows=2)
        await streamed.step(1)
        streamed.app._executed(step=1, rows=3)
        await streamed.step(2)

    assert [_executed(step) for step in streamed.steps] == [(None, None), (0, 2), (1, 3)]
    assert [o.executed_rows for o in streamed.app.seen] == [None, 2, 3]


async def test_with_tick_a_step_the_robot_did_not_report_on_keeps_null() -> None:
    async with _streamed(TickArm()) as streamed:
        await streamed.step(0)
        await streamed.step(1)
        streamed.app._executed(step=1, rows=1)
        await streamed.step(2)
        await streamed.step(3)

    assert [_executed(step) for step in streamed.steps] == [
        (None, None),
        (None, None),
        (1, 1),
        (None, None),
    ]


async def test_a_robot_that_never_reports_leaves_every_step_null() -> None:
    async with _streamed(TimedArm()) as streamed:
        for n in range(3):
            await streamed.step(n)

    assert [_executed(step) for step in streamed.steps] == [(None, None)] * 3
    assert streamed.app.robot_status().executed_timeouts == 2


async def test_a_report_that_came_after_its_wait_timed_out_is_not_saved() -> None:
    async with _streamed(TimedArm()) as streamed:
        await streamed.step(0)
        streamed.capture(1)
        await _until(lambda: len(streamed.steps) == 2)
        streamed.app._executed(step=0, rows=3)
        await streamed.step(2)

    assert [_executed(step) for step in streamed.steps] == [(None, None)] * 3


# -- stepped -----------------------------------------------------------------------


class Stepped:
    """An app in a stepped session with its robot joined, saving step results."""

    def __init__(self, app: TickArm) -> None:
        self.app = app
        self.steps: list[CompletedStep] = []
        self.refusals: list[StepRefusal] = []
        app._on_loop_ready()
        app._bind_step_results(SAVING)
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda *args: None,
            media=lambda chunk: None,
            step=self.steps.append,
        )
        app._bind_step_refusal(self.refusals.append)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        app._inbound_q = self.queue
        self.tasks: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        self.tasks = [
            asyncio.create_task(self.app._inbound_loop()),
            asyncio.create_task(self.app.run()),
        ]
        self.queue.put_nowait(SessionStarted("s", stepped=True))
        self.queue.put_nowait(ClientConnected(ARM, 1))
        self._command("join", None, role=ROBOT)
        await self.settle()

    def _command(self, name: str, request: str | None, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, ARM, None, step_request_id=request))

    def step(self, n: int, executed: tuple[int, int] | None = None) -> None:
        """Request a step on capture *n*, with a report on an earlier step's chunk if given."""
        request = f"r{n}"
        if executed is not None:
            self._command("executed", request, step=executed[0], rows=executed[1])
        self._command("observe", request, capture_time_us=_stamp(n), state={"n": n})
        frame = _frame(n)
        media = {"scene": (functools.partial(lambda frame: frame, frame),)}
        self.queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id=request))

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


@asynccontextmanager
async def _stepped(app: TickArm) -> AsyncIterator[Stepped]:
    harness = Stepped(app)
    await harness.start()
    try:
        yield harness
    finally:
        await harness.stop()


@pytest.mark.parametrize("cls", [TickArm, ExecutedArm])
async def test_a_stepped_step_keeps_the_report_its_request_carried(cls: type[TickArm]) -> None:
    async with _stepped(cls()) as stepped:
        stepped.step(0)
        await stepped.settle()
        stepped.step(1, executed=(0, 2))
        await stepped.settle()
        stepped.step(2, executed=(1, 3))
        await stepped.settle()

    assert stepped.refusals == []
    assert [_executed(step) for step in stepped.steps] == [(None, None), (0, 2), (1, 3)]
    assert [o.executed_rows for o in stepped.app.seen] == [None, 2, 3]
    assert stepped.app._reports.awaiting is None


async def test_a_stepped_robot_that_never_reports_leaves_every_step_null() -> None:
    async with _stepped(ExecutedArm()) as stepped:
        for n in range(3):
            stepped.step(n)
            await stepped.settle()

    assert stepped.refusals == []
    assert [_executed(step) for step in stepped.steps] == [(None, None)] * 3


async def test_a_stepped_report_on_an_older_chunk_is_not_saved() -> None:
    async with _stepped(TickArm()) as stepped:
        stepped.step(0)
        await stepped.settle()
        stepped.step(1)
        await stepped.settle()
        stepped.step(2, executed=(0, 2))
        await stepped.settle()

    assert [_executed(step) for step in stepped.steps] == [(None, None)] * 3


# -- the reports -------------------------------------------------------------------


def test_take_returns_the_step_with_the_rows_once() -> None:
    reports = ExecutedReports()
    reports.sent(4, wait=False)
    assert reports.take() is None

    assert reports.report(4, 2)
    assert reports.take() == (4, 2)
    assert reports.take() is None
