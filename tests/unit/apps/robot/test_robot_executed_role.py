"""A ReactorRobotApp takes the ``executed`` report only from a role that steps.

Captures are pushed into the app's camera track and its ``observe`` handler as
the robot sends them; the reports go through the contract and the app's command
dispatch, as a client's would, so the sender's role is checked.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, ClassVar

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.roles import COMMAND_NOT_ALLOWED, OPERATOR, ROBOT, Role
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import CommandFailure, CompletedStep, ConnId, InputFrame
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class OneCamera(MediaInput):
    scene: Video


class Policy(ReactorRobotApp):
    """Waits for the robot's report on each chunk and records the observations it saw."""

    media: OneCamera
    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"
    trigger = "executed"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return Actions([[0.0], [1.0]], dt_ms=10.0)


class TickPolicy(Policy):
    """Never waits for a report."""

    trigger = "tick"


class PilotPolicy(Policy):
    """Roles of its own: ``pilot`` steps, ``judge`` does not."""

    roles: ClassVar[Mapping[str, Role]] = {"pilot": Role(step=True), "judge": Role()}
    default_role = "judge"


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Policy)
    register_model(TickPolicy)
    register_model(PilotPolicy)


Reply = tuple[ConnId, Any, Any]


def _ready(app: Policy) -> tuple[list[Reply], list[CompletedStep]]:
    replies: list[Reply] = []
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: replies.append((conn, message, request)),
        media=lambda chunk: None,
        step=steps.append,
    )
    return replies, steps


async def _live(app: Policy, robot: str, operator: str) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 2))
    await _send(app, ARM, "join", role=robot)
    await _send(app, VIEWER, "join", role=operator)


async def _send(app: Policy, conn: ConnId, name: str, request_id: str = "r", **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, request_id))


@asynccontextmanager
async def _running(app: Policy) -> AsyncIterator[None]:
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _stamp(n: int) -> int:
    return 1_000 * (n + 1)


def _capture(app: Policy, n: int) -> None:
    """Send capture *n* as the robot does: the camera frame and the state, one stamp."""
    frame = InputFrame(data=np.full((2, 2, 3), n % 256, dtype=np.uint8), capture_time_us=_stamp(n))
    app._input_buffers["scene"].push(frame, ARM, app._sessions_started)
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


def _failures(replies: list[Reply], conn: ConnId) -> list[tuple[CommandFailure, Any]]:
    return [
        (message, request)
        for to, message, request in replies
        if to == conn and isinstance(message, CommandFailure)
    ]


def test_executed_is_open_only_to_the_roles_that_step() -> None:
    assert Policy.command_roles()["executed"] == {ROBOT}
    assert PilotPolicy.command_roles()["executed"] == {"pilot"}


async def test_the_robots_report_advances_the_loop_and_the_operators_does_not() -> None:
    app = Policy()
    replies, steps = _ready(app)
    await _live(app, ROBOT, OPERATOR)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)

        await _send(app, VIEWER, "executed", "executed-0", step=0, rows=2)
        await _stays(lambda: len(steps) == 1)
        assert app._reports.awaiting == 0

        await _send(app, ARM, "executed", "executed-0", step=0, rows=1)
        await _until(lambda: len(steps) == 2)

    [(failure, request_id)] = _failures(replies, VIEWER)
    assert request_id == "executed-0"
    assert failure.code == COMMAND_NOT_ALLOWED
    assert "'operator'" in failure.message
    assert "'executed'" in failure.message
    assert _failures(replies, ARM) == []
    # Only the robot's rows reach the observation.
    assert [o.executed_rows for o in app.seen] == [None, 1]


async def test_an_operators_report_never_reaches_the_observation_under_tick() -> None:
    app = TickPolicy()
    replies, steps = _ready(app)
    await _live(app, ROBOT, OPERATOR)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        await _send(app, VIEWER, "executed", step=0, rows=2)
        _capture(app, 1)
        await _until(lambda: len(steps) == 2)

    assert [o.executed_rows for o in app.seen] == [None, None]
    assert app._reports.held() == 1
    assert [failure.code for failure, _ in _failures(replies, VIEWER)] == [COMMAND_NOT_ALLOWED]


async def test_a_connection_that_never_joined_plays_the_default_role_and_is_refused() -> None:
    app = Policy()
    replies, _ = _ready(app)
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 1))
    app._reports.sent(0, wait=True)

    await _send(app, VIEWER, "executed", step=0, rows=2)

    assert [failure.code for failure, _ in _failures(replies, VIEWER)] == [COMMAND_NOT_ALLOWED]
    assert app._reports.awaiting == 0


async def test_with_roles_of_its_own_the_report_counts_from_the_role_that_steps() -> None:
    app = PilotPolicy()
    replies, steps = _ready(app)
    await _live(app, "pilot", "judge")
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(steps) == 1)
        _capture(app, 1)
        await _send(app, VIEWER, "executed", step=0, rows=2)
        await _stays(lambda: len(steps) == 1)
        await _send(app, ARM, "executed", step=0, rows=2)
        await _until(lambda: len(steps) == 2)

    assert [failure.code for failure, _ in _failures(replies, VIEWER)] == [COMMAND_NOT_ALLOWED]
    assert _failures(replies, ARM) == []
