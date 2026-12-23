"""A stop that arrives while a step runs keeps that step's chunk from the robot.

``end_episode``, ``reset`` and ``set_policy_enabled(false)`` wait on the step
lock for the running step, so they are put through the app's inbound queue as
a client's commands are: the queue notes the stop at once, and the step's
delivery reads it. ``generate()`` blocks until the test releases it, so the
command always lands while the step runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.messages import ActionsMessage, EpisodeEnded
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.apps.robot.status import RobotStatus
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, Inbound
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)
STRANGER = ConnId(1003)


class OneCamera(MediaInput):
    scene: Video


class BlockingPolicy(ReactorRobotApp):
    """Blocks in ``generate()`` until the test releases it, then answers with one row."""

    media: OneCamera
    episodes = "implicit"

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def generate(self, input: Observation, /) -> Actions:
        self.calls += 1
        self.entered.set()
        self.release.wait(5.0)
        return Actions([[float(input.step)]], dt_ms=10.0)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(BlockingPolicy)


class Harness:
    """The app wired to a wire log and an inbound queue drained as the runtime drains it."""

    def __init__(self, app: BlockingPolicy) -> None:
        self.app = app
        self.sent: list[Any] = []
        self.replies: list[tuple[ConnId, Any, Any]] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=self.sent.append,
            addressed=lambda conn, message, request: self.replies.append((conn, message, request)),
            media=lambda chunk: None,
            step=lambda step: None,
        )
        self.queue: asyncio.Queue[Inbound] = asyncio.Queue()
        app._inbound_q = self.queue

    def put(self, conn: ConnId, name: str, request_id: str = "r", **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.app._put(self.queue, CommandEnvelope(command, conn, request_id))

    def actions(self) -> list[ActionsMessage]:
        return [message for message in self.sent if isinstance(message, ActionsMessage)]

    def answered(self, request_id: str) -> bool:
        return any(request == request_id for _, _, request in self.replies)


@asynccontextmanager
async def _session(app: BlockingPolicy) -> AsyncIterator[Harness]:
    harness = Harness(app)
    inbound = asyncio.create_task(app._inbound_loop())
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 2))
    await app._dispatch_reactor_event(ClientConnected(STRANGER, 3))
    harness.put(ARM, "join", "j1", role=ROBOT)
    harness.put(VIEWER, "join", "j2", role=OPERATOR)
    await _until(lambda: harness.answered("j1") and harness.answered("j2"))
    runner = asyncio.create_task(app.run())
    try:
        yield harness
    finally:
        app.release.set()
        for task in (runner, inbound):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def _capture(app: BlockingPolicy, n: int) -> None:
    stamp = 1_000 * (n + 1)
    frame = InputFrame(data=np.full((2, 2, 3), n, dtype=np.uint8), capture_time_us=stamp)
    app._input_buffers["scene"].push(frame, ARM, app._sessions_started)
    app._observe(capture_time_us=stamp, state={"n": n})


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


async def _step_in_progress(harness: Harness) -> None:
    _capture(harness.app, 0)
    await _until(harness.app.entered.is_set)


@pytest.mark.parametrize(
    ("name", "data"),
    [("end_episode", {}), ("reset", {}), ("set_policy_enabled", {"enabled": False})],
)
async def test_a_stop_that_arrives_while_generate_runs_drops_that_steps_chunk(
    name: str, data: dict[str, Any]
) -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)

        harness.put(VIEWER, name, "stop", **data)
        await asyncio.sleep(0.01)
        assert not harness.answered("stop"), "the stop ran inside the step"
        app.release.set()
        await _until(lambda: harness.answered("stop"))

        assert harness.actions() == []
        assert app._stops == {}


async def test_the_episode_still_ends_after_the_dropped_chunk() -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)

        harness.put(VIEWER, "end_episode", "stop", result="success")
        app.release.set()
        await _until(lambda: harness.answered("stop"))

        [ended] = [message for message in harness.sent if isinstance(message, EpisodeEnded)]
        assert ended.result == "success"
        assert ended.steps == 1
        assert harness.actions() == []


async def test_the_next_episode_sends_its_chunks_again() -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)
        harness.put(VIEWER, "end_episode", "stop")
        app.release.set()
        await _until(lambda: harness.answered("stop"))

        # An implicit episode starts with the next step, which nothing stops.
        _capture(app, 1)
        await _until(lambda: len(harness.actions()) == 1)

        [sent] = harness.actions()
        assert sent.episode_id == 2


async def test_a_stop_the_sender_may_not_send_drops_nothing() -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)

        # The stranger never joined, and the robot may not turn the policy off.
        harness.put(STRANGER, "end_episode", "s1")
        harness.put(ARM, "set_policy_enabled", "s2", enabled=False)
        assert app._stops == {}
        app.release.set()
        await _until(lambda: len(harness.actions()) == 1)
        await _until(lambda: harness.answered("s1") and harness.answered("s2"))


async def test_an_end_episode_for_another_episode_drops_nothing() -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)

        harness.put(VIEWER, "end_episode", "other", episode_id=7)
        assert app._stops == {}
        app.release.set()
        await _until(lambda: len(harness.actions()) == 1)


async def test_turning_the_policy_on_is_not_a_stop() -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)

        harness.put(VIEWER, "set_policy_enabled", "on", enabled=True)
        assert app._stops == {}
        app.release.set()
        await _until(lambda: len(harness.actions()) == 1)


async def test_executed_and_get_robot_status_run_while_generate_runs() -> None:
    app = BlockingPolicy()
    async with _session(app) as harness:
        await _step_in_progress(harness)

        harness.put(ARM, "executed", "x", step=0, rows=1)
        harness.put(VIEWER, "get_robot_status", "status")
        await _until(lambda: harness.answered("x") and harness.answered("status"))

        assert app.entered.is_set()
        assert not app.release.is_set()
        [status] = [
            message
            for _, message, request in harness.replies
            if request == "status" and isinstance(message, RobotStatus)
        ]
        assert status.policy_enabled


async def test_turning_the_policy_off_in_a_stepped_session_is_not_a_stop() -> None:
    app = BlockingPolicy()
    harness = Harness(app)
    await app._dispatch_reactor_event(SessionStarted("s", stepped=True))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 1))
    app._roles[VIEWER] = OPERATOR

    harness.put(VIEWER, "set_policy_enabled", "off", enabled=False)
    harness.put(VIEWER, "reset", "reset")

    assert len(app._stops) == 1
