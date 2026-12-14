"""Every episode ends in a saved folder: the step that ends it, or one more for its end.

Streamed steps run one at a time with ``_policy_step()``; stepped steps go
through the app's inbound queue as a client's requests do. Every step report
the app hands to its step sink is recorded, with the files it keeps.
"""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.messages import EpisodeEnded
from reactor_runtime.apps.robot.results import EPISODE_FILE, STEP_FILE, step_record
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core import CompletedStep, StepResultsConfig
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import ConnId, InputFrame, StepRefusal
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(5001)
OPERATOR = ConnId(5002)
SAVING = StepResultsConfig(enabled=True)


class OneCamera(MediaInput):
    scene: Video


class Policy(ReactorRobotApp):
    media: OneCamera

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[float(input.step)]], dt_ms=10.0)


class LimitedPolicy(Policy):
    max_episode_steps = 2


class FailingPolicy(LimitedPolicy):
    """Raises on the step that reaches the limit."""

    def generate(self, input: Observation, /) -> Actions:
        if input.step == 1:
            raise RuntimeError("no grip")
        return super().generate(input)


class SteppedPolicy(Policy):
    episodes = "implicit"


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (Policy, LimitedPolicy, FailingPolicy, SteppedPolicy):
        register_model(cls)


def _ready[T: ReactorApp](
    app: T, step_results: StepResultsConfig = SAVING
) -> tuple[T, list[ModelMessage], list[CompletedStep]]:
    sent: list[ModelMessage] = []
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app._bind_step_results(step_results)
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda conn, message, request: None,
        media=lambda chunk: None,
        step=steps.append,
    )
    return app, sent, steps


async def _live(app: ReactorRobotApp) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await _send(app, "join", role=ROBOT)


async def _send(app: ReactorApp, name: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, ARM, "r"))


async def _step(app: ReactorRobotApp, stamp: int) -> bool:
    frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
    app._take_frame("scene", frame, None)
    app._observe(capture_time_us=stamp, state={"t": stamp})
    return await app._policy_step(PolicyPacer(None))


def _json(step: CompletedStep, name: str) -> dict[str, Any]:
    data = step.files[name]
    assert isinstance(data, bytes)
    return json.loads(data)


def _is_end(step: CompletedStep) -> bool:
    return _json(step, STEP_FILE)["episode_end"]


async def _end_episode(app: ReactorRobotApp) -> None:
    await _send(app, "end_episode", result="failure", detail="dropped it")


async def _reset(app: ReactorRobotApp) -> None:
    await _send(app, "reset")


async def _robot_leaves(app: ReactorRobotApp) -> None:
    await app._dispatch_reactor_event(ClientDisconnected(ARM, 0))


async def _session_ends(app: ReactorRobotApp) -> None:
    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))


ENDINGS = [
    (_end_episode, "failure", "end_episode", "dropped it"),
    (_reset, "aborted", "reset", None),
    (_robot_leaves, "aborted", "robot_left", None),
    (_session_ends, "aborted", "session_ended", None),
]


# -- streamed ----------------------------------------------------------------------


@pytest.mark.parametrize(("end", "result", "reason", "detail"), ENDINGS)
async def test_an_episode_ended_between_steps_gets_a_folder_for_its_end(
    end: Callable[[ReactorRobotApp], Any], result: str, reason: str, detail: str | None
) -> None:
    app, sent, steps = _ready(Policy())
    await _live(app)
    await _send(app, "start_episode", task="stack")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)
    await end(app)

    assert len(steps) == 3
    *ran, last = steps
    assert [_is_end(step) for step in ran] == [False, False]
    assert last.error is None
    assert set(last.files) == {STEP_FILE, EPISODE_FILE}
    record = _json(last, STEP_FILE)
    assert set(record) == set(_json(ran[0], STEP_FILE))
    assert record["episode_end"] is True
    assert record["episode_id"] == 1
    assert record["sent"] is False
    assert all(
        value is None
        for key, value in record.items()
        if key not in {"episode_id", "sent", "episode_end"}
    )
    [ended] = [m for m in sent if isinstance(m, EpisodeEnded)]
    episode = _json(last, EPISODE_FILE)
    assert episode == {
        "episode_id": 1,
        "task": "stack",
        "seed": None,
        "metadata": {},
        "steps": 2,
        "duration_ms": ended.duration_ms,
        "result": result,
        "reason": reason,
        "detail": detail,
    }


async def test_an_episode_with_no_step_still_gets_its_end() -> None:
    app, _, steps = _ready(Policy())
    await _live(app)
    await _send(app, "start_episode")
    await _send(app, "end_episode")

    [last] = steps
    assert _is_end(last)
    assert _json(last, EPISODE_FILE)["steps"] == 0


async def test_the_step_that_ends_its_episode_is_its_last_folder() -> None:
    app, _, steps = _ready(LimitedPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)
    await _send(app, "reset")

    assert len(steps) == 2
    assert not _is_end(steps[1])
    assert _json(steps[1], EPISODE_FILE)["reason"] == "max_episode_steps"


async def test_a_step_that_ends_its_episode_and_keeps_no_file_is_followed_by_its_end() -> None:
    app, _, steps = _ready(FailingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)

    assert len(steps) == 3
    assert steps[1].error == "RuntimeError: no grip"
    assert _is_end(steps[2])
    assert _json(steps[2], EPISODE_FILE)["reason"] == "max_episode_steps"


async def test_a_reset_with_no_episode_running_saves_nothing() -> None:
    app, _, steps = _ready(Policy())
    await _live(app)
    await _send(app, "reset")

    assert steps == []


async def test_without_step_results_no_end_is_reported() -> None:
    app, _, steps = _ready(Policy(), StepResultsConfig())
    await _live(app)
    await _send(app, "start_episode")
    assert await _step(app, 1_000)
    await _send(app, "end_episode")

    assert len(steps) == 1


def test_every_step_json_says_whether_it_is_an_episode_end() -> None:
    record = step_record(
        step=0,
        capture_time_us=1,
        episode_id=1,
        episode_step=0,
        actions=None,
        sent=False,
        generate_ms=0.0,
        observation_age_ms=0.0,
        capture_to_action_ms=None,
        observation=None,
    )
    assert record["episode_end"] is False


# -- stepped -----------------------------------------------------------------------


class Stepped:
    """An app in a stepped session with a robot and an operator, saving step results."""

    def __init__(self, app: SteppedPolicy) -> None:
        self.app, self.sent, self.steps = _ready(app)
        self.refusals: list[StepRefusal] = []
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
        self.command("join", None, role=ROBOT)
        await self.settle()

    def command(self, name: str, request: str | None, **data: Any) -> None:
        validated = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(validated, ARM, None, step_request_id=request))

    def step(self, request: str, stamp: int) -> None:
        self.command("observe", request, capture_time_us=stamp, state={"t": stamp})
        frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
        media = {"scene": (functools.partial(lambda frame: frame, frame),)}
        self.queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id=request))

    async def settle(self) -> None:
        for _ in range(60):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def test_a_stepped_episode_end_takes_the_next_step_number() -> None:
    stepped = Stepped(SteppedPolicy())
    await stepped.start()
    try:
        stepped.step("r1", 10_000)
        await stepped.settle()
        stepped.command("end_episode", None)
        await stepped.settle()
        stepped.step("r2", 20_000)
        await stepped.settle()
    finally:
        await stepped.stop()

    assert stepped.refusals == []
    first, end, second = stepped.steps
    assert first.request is not None
    assert first.request.index == 1
    assert end.request is None
    assert _is_end(end)
    assert _json(end, EPISODE_FILE)["reason"] == "end_episode"
    # The end took step 2, so the next request is step 3, in the next episode.
    assert second.request is not None
    assert second.request.index == 3
    assert _json(second, STEP_FILE)["episode_id"] == 2


STEPPED_ENDINGS: list[tuple[Callable[[Stepped], None], str]] = [
    (lambda stepped: stepped.command("end_episode", None), "end_episode"),
    (lambda stepped: stepped.command("reset", None), "reset"),
    (lambda stepped: stepped.queue.put_nowait(ClientDisconnected(ARM, 1)), "robot_left"),
    (
        lambda stepped: stepped.queue.put_nowait(SessionEnded("s", EndReason.STOPPED)),
        "session_ended",
    ),
]


@pytest.mark.parametrize(("end", "reason"), STEPPED_ENDINGS)
async def test_a_stepped_episode_ended_between_requests_gets_a_folder_for_its_end(
    end: Callable[[Stepped], None], reason: str
) -> None:
    stepped = Stepped(SteppedPolicy())
    await stepped.start()
    try:
        stepped.step("r1", 10_000)
        await stepped.settle()
        end(stepped)
        await stepped.settle()
    finally:
        await stepped.stop()

    ran, last = stepped.steps
    assert not _is_end(ran)
    assert _is_end(last)
    assert last.request is None
    episode = _json(last, EPISODE_FILE)
    assert (episode["episode_id"], episode["steps"], episode["reason"]) == (1, 1, reason)
