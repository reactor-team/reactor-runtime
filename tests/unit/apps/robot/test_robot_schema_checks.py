"""A ReactorRobotApp checks each state and each chunk against its declared schemas.

Streamed states go through the contract and the app's command dispatch as a
client's would; streamed steps run on the app's policy loop. Stepped requests
go through the app's inbound queue with its loop running, in a stepped session.
"""

from __future__ import annotations

import asyncio
import functools
import json
import pickle
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import (
    Action,
    Actions,
    ActionSchema,
    Observation,
    ReactorRobotApp,
    StateSchema,
    StateValue,
)
from reactor_runtime.apps.robot.messages import ActionsFailed, ActionsMessage
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.codes import INVALID_COMMAND
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import (
    CommandFailure,
    CompletedStep,
    ConnId,
    InputFrame,
    StepRefusal,
)
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)

GOOD_STATE = {"arm": [0.1, 0.2, 0.3], "gripper": 0.5}
"""A state that matches :class:`Arm`'s schema, with a bare number for the one-item gripper."""


class Wrist(MediaInput):
    wrist: Video


class Arm(ReactorRobotApp):
    """A three-joint arm whose chunk has ``width`` columns, unnamed."""

    episodes = "implicit"
    media: Wrist
    state_schema = StateSchema(
        [
            StateValue("arm", unit="rad", items=("a", "b", "c"), limits=(-1.0, 1.0)),
            StateValue("gripper", unit="fraction", open=0.0, closed=1.0),
        ]
    )
    action_schema = ActionSchema(
        period_ms=50,
        actions=[
            Action("arm", unit="rad", mode="absolute", items=("a", "b", "c")),
            Action("gripper", unit="fraction", mode="absolute"),
        ],
    )
    width = 4
    names: tuple[str, ...] | None = None

    def __init__(self) -> None:
        super().__init__()
        self.observations: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.observations.append(input)
        chunk = np.arange(2 * self.width, dtype=float).reshape(2, self.width)
        return Actions(chunk, dt_ms=50, names=self.names)


class WideArm(Arm):
    width = 5


class NamedArm(Arm):
    names = ("w", "x", "y", "z")


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Arm)


# -- the state, streamed ------------------------------------------------------


async def _streamed(app: Arm) -> tuple[list[Any], list[ModelMessage], list[CompletedStep]]:
    replies: list[Any] = []
    sent: list[ModelMessage] = []
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda conn, message, request: replies.append(message),
        media=lambda chunk: None,
        step=steps.append,
    )
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    app._join(role=ROBOT, embodiment=None, client=ClientInfo(id=ARM, joined_at=0.0))
    replies.clear()
    return replies, sent, steps


async def _observe(app: Arm, state: dict[str, Any], stamp: int = 1_000) -> None:
    command = ModelContract.of(type(app)).validate(
        "observe", {"capture_time_us": stamp, "state": state}
    )
    await app._dispatch_command(CommandEnvelope(command, ARM, "r"))


BAD_STATES = [
    ({"gripper": 0.5}, "the state lacks the 'arm' group"),
    ({**GOOD_STATE, "arm": [0.1, 0.2]}, "'arm' group holds 2 values, but has 3 items"),
    ({**GOOD_STATE, "arm": [0.1, 0.2, 1.5]}, "'arm' item 'c' is 1.5, outside its limits"),
    ({**GOOD_STATE, "arm": [0.1, "x", 0.3]}, "'arm' item 'b' is not a finite number"),
    ({**GOOD_STATE, "arm": [0.1, 10**400, 0.3]}, "'arm' item 'b' is not a finite number"),
    ({**GOOD_STATE, "gripper": True}, "'gripper' group must be a list of 1 numbers"),
]


async def test_a_state_that_matches_the_schema_is_kept_with_its_other_keys() -> None:
    app = Arm()
    replies, _, _ = await _streamed(app)

    await _observe(app, {**GOOD_STATE, "camera_ok": True})

    assert replies == [None]
    [entry] = app._observed.entries()
    assert dict(entry.state) == {**GOOD_STATE, "camera_ok": True}


@pytest.mark.parametrize(("state", "reason"), BAD_STATES)
async def test_a_state_that_breaks_the_schema_is_refused_before_the_synchronizer(
    state: dict[str, Any], reason: str
) -> None:
    app = Arm()
    replies, _, _ = await _streamed(app)

    await _observe(app, state)

    [failure] = replies
    assert isinstance(failure, CommandFailure)
    assert failure.code == INVALID_COMMAND
    assert reason in failure.message
    assert app._observed.entries() == ()
    assert app._sync.stats().pushed == 0


async def test_a_class_without_a_state_schema_takes_any_state() -> None:
    class Free(ReactorRobotApp):
        media: Wrist

    app = Free()
    replies: list[Any] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: replies.append(message),
        media=lambda chunk: None,
        step=lambda step: None,
    )
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    app._join(role=ROBOT, embodiment=None, client=ClientInfo(id=ARM, joined_at=0.0))
    command = ModelContract.of(Free).validate("observe", {"capture_time_us": 1, "state": {}})
    await app._dispatch_command(CommandEnvelope(command, ARM, "r"))

    assert len(app._observed.entries()) == 1


# -- the chunk, streamed ------------------------------------------------------


@asynccontextmanager
async def _running(app: Arm) -> AsyncIterator[None]:
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _capture(app: Arm, stamp: int = 1_000) -> None:
    frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
    app._input_buffers["wrist"].push(frame, ARM, app._sessions_started)
    app._observe(capture_time_us=stamp, state=GOOD_STATE)


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


async def _streamed_step(app: Arm) -> tuple[list[ModelMessage], CompletedStep]:
    _, sent, steps = await _streamed(app)
    async with _running(app):
        _capture(app)
        await _until(lambda: len(steps) == 1)
    return sent, steps[0]


async def test_a_streamed_chunk_takes_the_schema_names() -> None:
    sent, step = await _streamed_step(Arm())

    [message] = [m for m in sent if isinstance(m, ActionsMessage)]
    assert message.names == ["arm.a", "arm.b", "arm.c", "gripper.gripper"]
    assert step.error is None


async def test_a_streamed_chunk_keeps_names_the_policy_gave() -> None:
    sent, _ = await _streamed_step(NamedArm())

    [message] = [m for m in sent if isinstance(m, ActionsMessage)]
    assert message.names == ["w", "x", "y", "z"]


async def test_a_streamed_chunk_of_the_wrong_width_fails_the_step() -> None:
    sent, step = await _streamed_step(WideArm())

    reason = "ValueError: the chunk has 5 columns, but the action_schema has 4"
    assert [m for m in sent if isinstance(m, ActionsMessage)] == []
    [failed] = [m for m in sent if isinstance(m, ActionsFailed)]
    assert failed.reason == reason
    assert step.error == reason


# -- stepped ------------------------------------------------------------------


class Stepped:
    """An app in a stepped session, with its inbound queue drained and its loop running."""

    def __init__(self, app: Arm) -> None:
        self.app = app
        self.refusals: list[StepRefusal] = []
        self.steps: list[CompletedStep] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda conn, message, request: None,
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

    def _command(self, name: str, step: str | None, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, ARM, None, step_request_id=step))

    async def step(self, state: dict[str, Any]) -> None:
        self._command("observe", "r1", capture_time_us=1_000, state=state)
        frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=1_000)
        media = {"wrist": (functools.partial(lambda frame: frame, frame),)}
        self.queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id="r1"))
        await self.settle()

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
async def _stepped(app: Arm) -> AsyncIterator[Stepped]:
    harness = Stepped(app)
    await harness.start()
    try:
        yield harness
    finally:
        await harness.stop()


async def test_a_stepped_request_with_a_good_state_runs_and_names_its_chunk() -> None:
    async with _stepped(Arm()) as stepped:
        await stepped.step(GOOD_STATE)

    assert stepped.refusals == []
    [step] = stepped.steps
    assert step.error is None
    assert step.data is not None
    assert json.loads(step.data)["names"] == ["arm.a", "arm.b", "arm.c", "gripper.gripper"]


@pytest.mark.parametrize(("state", "reason"), BAD_STATES)
async def test_a_stepped_request_whose_state_breaks_the_schema_is_refused(
    state: dict[str, Any], reason: str
) -> None:
    async with _stepped(Arm()) as stepped:
        await stepped.step(state)

    [refusal] = stepped.refusals
    assert refusal.code == INVALID_COMMAND
    assert reason in refusal.reason
    assert stepped.steps == []
    assert stepped.app.observations == []


async def test_a_stepped_chunk_of_the_wrong_width_fails_the_step() -> None:
    async with _stepped(WideArm()) as stepped:
        await stepped.step(GOOD_STATE)

    [step] = stepped.steps
    assert step.error == "ValueError: the chunk has 5 columns, but the action_schema has 4"


# -- reading a group ----------------------------------------------------------


def test_a_group_of_a_named_chunk_reads_its_columns() -> None:
    actions = Actions([[1, 2, 3], [4, 5, 6]], dt_ms=10, names=["arm.a", "arm.b", "gripper.gripper"])

    np.testing.assert_array_equal(actions["arm"], [[1, 2], [4, 5]])
    np.testing.assert_array_equal(actions["gripper"], [[3], [6]])
    assert not actions["arm"].flags.writeable
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(actions))["arm"], [[1, 2], [4, 5]])


def test_an_unknown_group_lists_the_known_ones() -> None:
    actions = Actions([[1, 2]], dt_ms=10, names=["arm.a", "gripper.gripper"])

    with pytest.raises(KeyError, match=r"no group 'base'; its groups are \['arm', 'gripper'\]"):
        actions["base"]


def test_an_unnamed_chunk_has_no_groups() -> None:
    with pytest.raises(KeyError, match=r"not named <group>\.<item>"):
        Actions([[1, 2]], dt_ms=10)["arm"]
