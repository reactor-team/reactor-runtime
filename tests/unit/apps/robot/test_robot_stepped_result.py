"""A ReactorRobotApp delivers a stepped step's actions to the robot and to everyone else.

The robot that requested the step reads the ``actions`` fields in the step's
result data; every other connection gets the ``actions`` message itself, with
the same fields a streamed step sends. Requests go through the app's inbound
queue with its loop running, in a stepped session with a robot and an
operator connected; a streamed run of the same policy gives the fields to
compare with.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.messages import (
    INVALID_ACTIONS,
    STEP_FAILED,
    ActionsFailed,
    ActionsMessage,
    EpisodeEnded,
    actions_data,
)
from reactor_runtime.apps.robot.results import EPISODE_FILE, STEP_FILE
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.apps.robot.stepped import send_to_others
from reactor_runtime.core import StepResultsConfig
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import CompletedStep, ConnId, InputFrame, StepRefusal
from reactor_runtime.interface.app.outcome import StepOutcome
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import Output

ARM = ConnId(1001)
OPERATOR = ConnId(1002)
VIEWER = ConnId(1003)


class OneCamera(MediaInput):
    scene: Video


class ChunkArm(ReactorRobotApp):
    """Returns a two-row chunk whose values name the step it came from."""

    episodes = "implicit"
    media: OneCamera

    def generate(self, input: Observation, /) -> Actions:
        return Actions(
            [[float(input.step), 0.5], [float(input.step), 1.5]],
            dt_ms=20.0,
            names=["shoulder", "elbow"],
            extra={"n": dict(input.state)["n"]},
        )


class FlakyArm(ChunkArm):
    """Raises on its first step."""

    def generate(self, input: Observation, /) -> Actions:
        if input.step == 0:
            raise RuntimeError("no grip")
        return super().generate(input)


class UnserializableArm(ChunkArm):
    def generate(self, input: Observation, /) -> Actions:
        return Actions([[1.0]], dt_ms=10.0, extra={"handle": object()})


class DataArm(ChunkArm):
    """A process_output() that returns step data of its own."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        return StepCompleted(data={"mine": True})


class ExecutedArm(ChunkArm):
    """Waits for the robot's executed report before a streamed step."""

    trigger = "executed"


class LimitedArm(ChunkArm):
    """Ends each episode at its second step."""

    max_episode_steps = 2


class ErrorArm(ChunkArm):
    """A process_output() that reports an error for a step whose actions went out."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        return StepCompleted(error="mine")


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (ChunkArm, FlakyArm, UnserializableArm, DataArm, ErrorArm, LimitedArm, ExecutedArm):
        register_model(cls)


def _frame(stamp: int, value: int = 0) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)


class Stepped:
    """An app in a stepped session with a robot and an operator, recording what each gets."""

    def __init__(self, app: ChunkArm) -> None:
        self.app = app
        self.refusals: list[StepRefusal] = []
        self.steps: list[CompletedStep] = []
        self.broadcast: list[ModelMessage] = []
        self.addressed: list[tuple[ConnId, Any]] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=self.broadcast.append,
            addressed=lambda conn, message, request: self.addressed.append((conn, message)),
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
        self.queue.put_nowait(ClientConnected(OPERATOR, 2))
        self._command("join", None, role=ROBOT)
        await self.settle()

    def _command(self, name: str, step: str | None, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, ARM, None, step_request_id=step))

    def step(self, request_id: str, stamp: int, n: int) -> None:
        self._command("observe", request_id, capture_time_us=stamp, state={"n": n})
        frame = _frame(stamp, n)
        media = {"scene": (functools.partial(lambda frame: frame, frame),)}
        self.queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id=request_id))

    def to(self, conn: ConnId, kind: type[ModelMessage]) -> list[Any]:
        return [
            message for to, message in self.addressed if to == conn and isinstance(message, kind)
        ]

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def _stepped(app: ChunkArm) -> Stepped:
    harness = Stepped(app)
    await harness.start()
    return harness


@pytest.fixture
async def stepped() -> Any:
    harness = await _stepped(ChunkArm())
    yield harness
    await harness.stop()


def _data(step: CompletedStep) -> dict[str, Any]:
    assert step.data is not None
    data: dict[str, Any] = json.loads(step.data)
    return data


FIELDS = {field.name for field in dataclasses.fields(ActionsMessage)}


async def test_the_robot_reads_the_actions_in_the_step_result(stepped: Stepped) -> None:
    stepped.step("r1", 50_000, 7)
    await stepped.settle()

    assert stepped.refusals == []
    [step] = stepped.steps
    assert step.error is None
    assert step.request is not None
    assert step.request.conn_id == ARM
    data = _data(step)
    assert set(data) == FIELDS
    assert data["step"] == 0
    assert data["capture_time_us"] == 50_000
    assert data["episode_id"] == 1
    assert data["episode_step"] == 0
    assert data["chunk"] == [[0.0, 0.5], [0.0, 1.5]]
    assert data["dt_ms"] == 20.0
    assert data["names"] == ["shoulder", "elbow"]
    assert data["extra"] == {"n": 7}
    assert data["generate_ms"] >= 0.0
    assert data["observation_age_ms"] >= 0.0


async def test_the_operator_gets_the_actions_message_and_the_robot_does_not(
    stepped: Stepped,
) -> None:
    stepped.step("r1", 50_000, 7)
    stepped.step("r2", 80_000, 8)
    await stepped.settle()

    sent = stepped.to(OPERATOR, ActionsMessage)
    assert [(m.step, m.capture_time_us) for m in sent] == [(0, 50_000), (1, 80_000)]
    assert stepped.to(ARM, ActionsMessage) == []
    assert not any(isinstance(m, ActionsMessage) for m in stepped.broadcast)
    for message, step in zip(sent, stepped.steps, strict=True):
        assert actions_data(message) == _data(step)


async def test_the_fields_are_the_streamed_ones_for_the_same_capture(stepped: Stepped) -> None:
    streamed = ChunkArm()
    streamed._on_loop_ready()
    broadcast: list[ModelMessage] = []
    streamed.bind_output(
        broadcast=broadcast.append,
        addressed=lambda *args: None,
        media=lambda chunk: None,
        step=lambda step: None,
    )
    task = asyncio.create_task(streamed.run())
    try:
        await streamed._dispatch_reactor_event(SessionStarted("s"))
        await streamed._dispatch_reactor_event(ClientConnected(ARM, 1))
        streamed._join(role=ROBOT, client=ClientInfo(id=ARM, joined_at=0.0))
        await asyncio.sleep(0.02)
        streamed._input_buffers["scene"].push(_frame(50_000, 7), ARM, streamed._sessions_started)
        # The policy steps as soon as the capture is whole, so the frame is on
        # its view first, as the stepped step emits it before generate().
        for _ in range(200):
            if streamed._views is not None and streamed._views.emitted.get("scene") == 1:
                break
            await asyncio.sleep(0.005)
        streamed._observe(capture_time_us=50_000, state={"n": 7})
        for _ in range(200):
            await asyncio.sleep(0.005)
            if any(isinstance(m, ActionsMessage) for m in broadcast):
                break
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    [from_streamed] = [m for m in broadcast if isinstance(m, ActionsMessage)]

    stepped.step("r1", 50_000, 7)
    await stepped.settle()
    from_stepped = _data(stepped.steps[0])

    expected = actions_data(from_streamed)
    assert set(from_stepped) == set(expected)
    timing = {"generate_ms", "observation_age_ms", "capture_to_action_ms"}
    for name in set(expected) - timing:
        assert from_stepped[name] == expected[name], name


async def test_a_raising_generate_fails_the_result_tells_the_operator_and_goes_on() -> None:
    harness = await _stepped(FlakyArm())
    try:
        harness.step("r1", 50_000, 1)
        harness.step("r2", 80_000, 2)
        await harness.settle()
        assert not any(task.done() for task in harness.tasks)
    finally:
        await harness.stop()

    failed, ran = harness.steps
    assert failed.error == "The policy failed on this step."
    assert failed.data is None
    [notice] = harness.to(OPERATOR, ActionsFailed)
    assert (notice.step, notice.capture_time_us) == (0, 50_000)
    assert notice.code == STEP_FAILED
    assert notice.reason == failed.error
    assert harness.to(ARM, ActionsFailed) == []
    assert ran.error is None
    assert _data(ran)["step"] == 1
    assert harness.app.robot_status().actions_failed == 1


async def test_an_extra_that_is_not_json_fails_the_result() -> None:
    harness = await _stepped(UnserializableArm())
    try:
        harness.step("r1", 50_000, 1)
        await harness.settle()
    finally:
        await harness.stop()

    [step] = harness.steps
    assert step.error is not None
    assert "handle" not in step.error
    assert step.data is None
    [notice] = harness.to(OPERATOR, ActionsFailed)
    assert notice.code == INVALID_ACTIONS
    assert notice.reason == step.error
    assert harness.to(OPERATOR, ActionsMessage) == []


async def test_the_actions_replace_the_data_process_output_returned() -> None:
    harness = await _stepped(DataArm())
    try:
        harness.step("r1", 50_000, 3)
        await harness.settle()
    finally:
        await harness.stop()

    [step] = harness.steps
    assert _data(step)["extra"] == {"n": 3}
    [message] = harness.to(OPERATOR, ActionsMessage)
    assert actions_data(message) == _data(step)


async def test_the_requester_reads_the_actions_others_got_even_if_process_output_failed() -> None:
    harness = await _stepped(ErrorArm())
    try:
        harness.step("r1", 50_000, 3)
        await harness.settle()
    finally:
        await harness.stop()

    [step] = harness.steps
    assert step.error is None
    [message] = harness.to(OPERATOR, ActionsMessage)
    assert actions_data(message) == _data(step)


async def test_a_stepped_chunk_is_not_awaited_for_an_executed_report() -> None:
    # With trigger = "executed", a streamed chunk would be awaited: the
    # stepped one must not be, as the next request is its own trigger.
    harness = await _stepped(ExecutedArm())
    try:
        harness.step("r1", 50_000, 1)
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    assert len(harness.steps) == 1
    assert harness.app._reports.awaiting is None


def test_send_to_others_skips_the_requester() -> None:
    sent: list[tuple[ConnId, Any, Any]] = []
    message = ActionsFailed(step=0, capture_time_us=1, code=STEP_FAILED, reason="x")

    send_to_others(
        lambda conn, msg, request: sent.append((conn, msg, request)),
        [ARM, OPERATOR, VIEWER],
        ARM,
        message,
    )
    send_to_others(None, [OPERATOR], ARM, message)

    assert sent == [(OPERATOR, message, None), (VIEWER, message, None)]


async def test_a_stepped_episode_ends_at_max_episode_steps() -> None:
    harness = await _stepped(LimitedArm())
    try:
        for n in range(3):
            harness.step(f"r{n}", 50_000 + n * 10_000, n)
            await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    [ended] = [m for m in harness.broadcast if isinstance(m, EpisodeEnded)]
    assert (ended.episode_id, ended.reason, ended.steps) == (1, "max_episode_steps", 2)
    # The implicit mode starts the next episode on the next step.
    assert [_data(step)["episode_id"] for step in harness.steps] == [1, 1, 2]


async def test_a_stepped_step_result_keeps_its_step_and_episode_files() -> None:
    app = ChunkArm()
    harness = Stepped(app)
    app._bind_step_results(StepResultsConfig(enabled=True))
    await harness.start()
    try:
        harness.step("r1", 50_000, 7)
        await harness.settle()
    finally:
        await harness.stop()

    [step] = harness.steps
    assert {STEP_FILE, EPISODE_FILE} <= set(step.files)
    record, episode = step.files[STEP_FILE], step.files[EPISODE_FILE]
    assert isinstance(record, bytes)
    assert isinstance(episode, bytes)
    fields = json.loads(record)
    assert (fields["step"], fields["capture_time_us"], fields["episode_id"]) == (0, 50_000, 1)
    assert json.loads(episode)["episode_id"] == 1
