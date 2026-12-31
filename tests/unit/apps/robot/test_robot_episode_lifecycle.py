"""A ReactorRobotApp runs its policy inside episodes: idle, running, ended, idle again.

The life cycle is driven as a client drives it, with ``start_episode``,
``end_episode`` and ``reset`` through the contract, and by connections
joining and leaving. Captures go in as a robot sends them, and the policy
records every ``generate()`` call with the phase it ran in.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.episodes import (
    END_EPISODE,
    EPISODE_RUNNING,
    NO_EPISODE,
    NOT_IN_EPISODE,
    RESET,
    START_EPISODE,
    EpisodeLifecycle,
)
from reactor_runtime.apps.robot.messages import EpisodeStarted
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import (
    CommandFailure,
    ConnId,
    InputFrame,
    StepRefusal,
)
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class Camera(MediaInput):
    scene: Video


class ExplicitPolicy(ReactorRobotApp):
    """Records the phase of every ``generate()`` call; episodes start on ``start_episode``."""

    media: Camera

    def __init__(self) -> None:
        super().__init__()
        self.phases: list[str] = []

    def generate(self, input: Observation, /) -> Actions:
        self.phases.append(self.episode_phase())
        return Actions([[float(input.step)]], dt_ms=10.0)


class ImplicitPolicy(ExplicitPolicy):
    """The same policy, whose first observation starts an episode."""

    episodes = "implicit"


class ExecutedPolicy(ExplicitPolicy):
    """Waits for the robot's report of each chunk, and records every observation."""

    trigger = "executed"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return super().generate(input)


class TickRowsPolicy(ExecutedPolicy):
    trigger = "tick"


class PausedImplicitPolicy(ImplicitPolicy):
    """Holds ``process_input()`` once it has an observation, until the test lets it go on."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.go_on = asyncio.Event()

    async def process_input(self) -> Observation:
        observation = await super().process_input()
        self.entered.set()
        await self.go_on.wait()
        return observation


class SteppedPolicy(ExplicitPolicy):
    """Takes a step request with no capture, so a stepped step reaches ``generate()``."""

    async def process_input(self) -> Observation:
        return Observation(step=0, capture_time_us=0, frames={}, state={})


class ImplicitSteppedPolicy(SteppedPolicy):
    episodes = "implicit"


type Policy = ExplicitPolicy | ImplicitPolicy


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (
        ExplicitPolicy,
        ImplicitPolicy,
        SteppedPolicy,
        ImplicitSteppedPolicy,
        ExecutedPolicy,
        TickRowsPolicy,
        PausedImplicitPolicy,
    ):
        register_model(cls)


Reply = tuple[ConnId, Any, Any]


def _ready(app: ReactorApp) -> list[Reply]:
    replies: list[Reply] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: replies.append((conn, message, request)),
        media=lambda chunk: None,
        step=lambda step: None,
    )
    return replies


async def _live(
    app: ReactorRobotApp,
    *conns: ConnId,
    stepped: bool = False,
    robots: tuple[ConnId, ...] = (ARM,),
) -> None:
    """Start a session and connect *conns*, joined as robots if in *robots*, else as operators."""
    await app._dispatch_reactor_event(SessionStarted("s", stepped=stepped))
    for total, conn in enumerate(conns, start=1):
        await app._dispatch_reactor_event(ClientConnected(conn, total))
        await _send(app, conn, "join", None, role=ROBOT if conn in robots else OPERATOR)


async def _send(
    app: ReactorApp, conn: ConnId, name: str, request_id: str | None = "r", **data: Any
) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, request_id))


def _failures(replies: list[Reply]) -> list[str]:
    return [message.code for _, message, _ in replies if isinstance(message, CommandFailure)]


@asynccontextmanager
async def _running(app: ReactorApp) -> AsyncIterator[None]:
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


class Robot:
    """Sends one capture after another, as a robot streaming its camera and state does."""

    def __init__(self, app: ReactorRobotApp) -> None:
        self.app = app
        self.sent = 0

    def capture(self) -> None:
        stamp = 1_000 * (self.sent + 1)
        frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
        self.app._input_buffers["scene"].push(frame, ARM, self.app._sessions_started)
        self.app._observe(capture_time_us=stamp, state={"n": self.sent})
        self.sent += 1

    async def stream(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.capture()
            await asyncio.sleep(0.005)

    async def until_generated(self, app: ExplicitPolicy, count: int, within: float = 2.0) -> None:
        deadline = time.monotonic() + within
        while len(app.phases) < count:
            if time.monotonic() > deadline:
                raise AssertionError(f"generate() ran {len(app.phases)} times, not {count}")
            self.capture()
            await asyncio.sleep(0.005)


# -- the life cycle on its own --------------------------------------------------


def test_a_life_cycle_goes_idle_running_ended_and_back_to_idle() -> None:
    episodes = EpisodeLifecycle()
    assert (episodes.phase, episodes.running, episodes.started) == ("idle", False, 0)

    assert episodes.start()
    assert (episodes.phase, episodes.running, episodes.started) == ("running", True, 1)
    assert episodes.end()
    assert (episodes.phase, episodes.running) == ("ended", False)
    assert not episodes.reset(), "no episode was running"
    assert episodes.phase == "idle"


def test_an_ended_episode_is_followed_by_the_next_without_a_reset() -> None:
    episodes = EpisodeLifecycle()
    episodes.start()
    episodes.end()

    assert episodes.start()
    assert (episodes.phase, episodes.started) == ("running", 2)


def test_reset_ends_a_running_episode_and_leaves_the_session_idle() -> None:
    episodes = EpisodeLifecycle()
    episodes.start()

    assert episodes.reset()
    assert episodes.phase == "idle"
    assert episodes.started == 1


def test_a_start_while_running_and_an_end_while_not_change_nothing() -> None:
    episodes = EpisodeLifecycle()
    assert not episodes.end()
    assert episodes.phase == "idle"

    episodes.start()
    assert not episodes.start()
    assert (episodes.phase, episodes.started) == ("running", 1)

    episodes.end()
    assert not episodes.end()
    assert episodes.phase == "ended"


def test_clear_forgets_every_episode() -> None:
    episodes = EpisodeLifecycle()
    episodes.start()

    episodes.clear()

    assert (episodes.phase, episodes.started) == ("idle", 0)


# -- the class ----------------------------------------------------------------


def test_episodes_are_explicit_unless_the_class_says_otherwise() -> None:
    assert ReactorRobotApp.episodes == "explicit"
    assert ExplicitPolicy.episodes == "explicit"
    assert ImplicitPolicy.episodes == "implicit"


@pytest.mark.parametrize("mode", ["auto", None, 1])
def test_an_unknown_episodes_mode_fails_when_the_class_is_defined(mode: object) -> None:
    with pytest.raises(TypeError, match=r"\.episodes must be one of explicit, implicit"):

        class Broken(ReactorRobotApp):
            episodes = mode


def test_every_robot_app_declares_the_episode_commands_open_to_every_role() -> None:
    contract = ModelContract.of(ExplicitPolicy)

    for name in (START_EPISODE, END_EPISODE, RESET):
        assert name in contract.commands
        assert ExplicitPolicy.command_roles()[name] == {ROBOT, OPERATOR}


@pytest.mark.parametrize("name", [START_EPISODE, END_EPISODE, RESET])
def test_a_subclass_cannot_declare_its_own_episode_command(name: str) -> None:
    from reactor_runtime import event

    with pytest.raises(ValueError, match=f"duplicate command name '{name}'"):

        class Shadowing(ReactorRobotApp):
            @event(name=name)
            def mine(self) -> None:
                pass


# -- the commands --------------------------------------------------------------


@pytest.mark.parametrize("cls", [ExplicitPolicy, ImplicitPolicy])
async def test_the_commands_walk_every_transition(cls: type[Policy]) -> None:
    app = cls()
    replies = _ready(app)
    await _live(app, ARM, VIEWER)
    assert app.episode_phase() == "idle"

    await _send(app, VIEWER, START_EPISODE, "start-1")
    assert app.episode_phase() == "running"
    await _send(app, ARM, END_EPISODE, "end-1")
    assert app.episode_phase() == "ended"
    await _send(app, VIEWER, RESET, "reset-1")
    assert app.episode_phase() == "idle"
    await _send(app, ARM, START_EPISODE, "start-2")
    await _send(app, VIEWER, END_EPISODE, "end-2")
    await _send(app, ARM, START_EPISODE, "start-3")
    assert app.episode_phase() == "running"
    await _send(app, VIEWER, RESET, "reset-2")
    assert app.episode_phase() == "idle"

    assert _failures(replies) == []
    answered = [(request, message) for _, message, request in replies if request is not None]
    # Each start is answered with the episode it started, every other command
    # with a bodyless acknowledgement.
    assert [
        message.episode_id if isinstance(message, EpisodeStarted) else message
        for request, message in answered
        if request.startswith("start")
    ] == [1, 2, 3]
    assert [request for request, _ in answered] == [
        "start-1",
        "end-1",
        "reset-1",
        "start-2",
        "end-2",
        "start-3",
        "reset-2",
    ]
    assert app._episodes.started == 3


@pytest.mark.parametrize("cls", [ExplicitPolicy, ImplicitPolicy])
async def test_a_start_while_running_is_refused_and_the_episode_goes_on(
    cls: type[Policy],
) -> None:
    app = cls()
    replies = _ready(app)
    await _live(app, ARM)
    await _send(app, ARM, START_EPISODE)

    await _send(app, ARM, START_EPISODE, "again")

    assert _failures(replies) == [EPISODE_RUNNING]
    assert replies[-1][2] == "again"
    assert app.episode_phase() == "running"
    assert app._episodes.started == 1


@pytest.mark.parametrize("cls", [ExplicitPolicy, ImplicitPolicy])
async def test_an_end_while_no_episode_runs_is_refused(cls: type[Policy]) -> None:
    app = cls()
    replies = _ready(app)
    await _live(app, ARM)

    await _send(app, ARM, END_EPISODE, "idle")
    await _send(app, ARM, START_EPISODE)
    await _send(app, ARM, END_EPISODE)
    await _send(app, ARM, END_EPISODE, "ended")

    assert _failures(replies) == [NO_EPISODE, NO_EPISODE]
    failures = [message for _, message, _ in replies if isinstance(message, CommandFailure)]
    assert "idle" in failures[0].message
    assert "ended" in failures[1].message
    assert app.episode_phase() == "ended"


@pytest.mark.parametrize("cls", [ExplicitPolicy, ImplicitPolicy])
async def test_reset_is_never_refused(cls: type[Policy]) -> None:
    app = cls()
    replies = _ready(app)
    await _live(app, ARM)

    await _send(app, ARM, RESET)
    await _send(app, ARM, RESET)

    assert _failures(replies) == []
    assert app.episode_phase() == "idle"


# -- the robot leaving and the session's bounds ------------------------------------


@pytest.mark.parametrize("cls", [ExplicitPolicy, ImplicitPolicy])
async def test_the_robot_leaving_ends_the_episode(cls: type[Policy]) -> None:
    app = cls()
    _ready(app)
    await _live(app, ARM, VIEWER)
    await _send(app, VIEWER, START_EPISODE)

    await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))

    assert app.episode_phase() == "ended"


@pytest.mark.parametrize("cls", [ExplicitPolicy, ImplicitPolicy])
async def test_an_operator_leaving_leaves_the_episode_running(cls: type[Policy]) -> None:
    app = cls()
    _ready(app)
    await _live(app, ARM, VIEWER)
    await _send(app, ARM, START_EPISODE)

    await app._dispatch_reactor_event(ClientDisconnected(VIEWER, 1))

    assert app.episode_phase() == "running"


async def test_a_robot_leaving_while_another_stays_leaves_the_episode_running() -> None:
    app = ExplicitPolicy()
    _ready(app)
    second = ConnId(1003)
    await _live(app, ARM, second, robots=(ARM, second))
    await _send(app, ARM, START_EPISODE)

    await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))
    assert app.episode_phase() == "running"
    await app._dispatch_reactor_event(ClientDisconnected(second, 0))
    assert app.episode_phase() == "ended"


async def test_the_last_connection_leaving_ends_the_episode_whatever_its_role() -> None:
    app = ExplicitPolicy()
    _ready(app)
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 1))
    await _send(app, VIEWER, "join", None, role=OPERATOR)
    await _send(app, VIEWER, START_EPISODE)

    await app._dispatch_reactor_event(ClientDisconnected(VIEWER, 0))

    assert app.episode_phase() == "ended"


@pytest.mark.parametrize("event", [SessionStarted("next"), SessionEnded("s", EndReason.STOPPED)])
async def test_a_session_bound_drops_the_episodes(event: Any) -> None:
    app = ExplicitPolicy()
    _ready(app)
    await _live(app, ARM)
    await _send(app, ARM, START_EPISODE)

    await app._dispatch_reactor_event(event)

    assert app.episode_phase() == "idle"
    assert app._episodes.started == 0


# -- generate() only inside an episode: streamed ---------------------------------------


async def test_explicit_the_policy_waits_for_start_episode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="reactor_runtime.apps.robot.app")
    app = ExplicitPolicy()
    _ready(app)
    await _live(app, ARM)
    robot = Robot(app)
    async with _running(app):
        await robot.stream(0.05)
        assert app.phases == []
        assert app._last_refusal is not None
        assert NOT_IN_EPISODE in app._last_refusal
        [record] = [r for r in caplog.records if r.message == "step refused"]
        assert getattr(record, "reactor_fields", {}) == {"code": NOT_IN_EPISODE}

        await _send(app, ARM, START_EPISODE)
        await robot.until_generated(app, 2)

    assert set(app.phases) == {"running"}


async def test_explicit_end_episode_and_reset_stop_the_policy_until_the_next_start() -> None:
    app = ExplicitPolicy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    robot = Robot(app)
    async with _running(app):
        await _send(app, ARM, START_EPISODE)
        await robot.until_generated(app, 1)

        await _send(app, VIEWER, END_EPISODE)
        ran = len(app.phases)
        await robot.stream(0.05)
        assert len(app.phases) == ran

        await _send(app, ARM, START_EPISODE)
        await robot.until_generated(app, ran + 1)

        await _send(app, VIEWER, RESET)
        ran = len(app.phases)
        await robot.stream(0.05)
        assert len(app.phases) == ran

    assert set(app.phases) == {"running"}


async def test_explicit_the_robot_leaving_stops_the_policy() -> None:
    app = ExplicitPolicy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    robot = Robot(app)
    async with _running(app):
        await _send(app, ARM, START_EPISODE)
        await robot.until_generated(app, 1)

        await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))
        ran = len(app.phases)
        await robot.stream(0.05)

        assert len(app.phases) == ran
    assert app.episode_phase() == "ended"


async def test_implicit_the_first_observation_starts_an_episode() -> None:
    app = ImplicitPolicy()
    _ready(app)
    await _live(app, ARM)
    robot = Robot(app)
    async with _running(app):
        await asyncio.sleep(0.02)
        assert app.episode_phase() == "idle", "no observation yet, so no episode"

        await robot.until_generated(app, 2)

    assert set(app.phases) == {"running"}
    assert app._episodes.started == 1


async def test_implicit_the_next_observation_after_an_end_starts_the_next_episode() -> None:
    app = ImplicitPolicy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    robot = Robot(app)
    async with _running(app):
        await robot.until_generated(app, 1)
        await _send(app, VIEWER, END_EPISODE)
        assert app.episode_phase() == "ended"

        await robot.until_generated(app, len(app.phases) + 1)
        assert app._episodes.started == 2

        await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))
        assert app.episode_phase() == "ended"
        # The robot comes back: frames count only from a connection that joined as it.
        await app._dispatch_reactor_event(ClientConnected(ARM, 2))
        await _send(app, ARM, "join", None, role=ROBOT)
        await robot.until_generated(app, len(app.phases) + 1)

    assert set(app.phases) == {"running"}
    assert app._episodes.started == 3


@pytest.mark.parametrize("end", [END_EPISODE, RESET, "robot_left"])
async def test_an_ended_episode_leaves_no_executed_wait_to_the_next(end: str) -> None:
    app = ExecutedPolicy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    robot = Robot(app)
    async with _running(app):
        await _send(app, VIEWER, START_EPISODE)
        await robot.until_generated(app, 1)
        assert app._reports.awaiting == 0
        # Episode 1 ends with its chunk unreported.
        if end == "robot_left":
            await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))
            await app._dispatch_reactor_event(ClientConnected(ARM, 2))
            await _send(app, ARM, "join", None, role=ROBOT)
        else:
            await _send(app, VIEWER, end)
        assert app._reports.held() == 0

        await _send(app, VIEWER, START_EPISODE)
        await robot.until_generated(app, 2)

    assert app._episodes.started == 2
    assert app.seen[1].executed_rows is None


async def test_rows_reported_in_one_episode_do_not_reach_the_next() -> None:
    app = TickRowsPolicy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    robot = Robot(app)
    async with _running(app):
        await _send(app, VIEWER, START_EPISODE)
        await robot.until_generated(app, 1)
        await _send(app, VIEWER, END_EPISODE)
        app._executed(step=app.seen[-1].step, rows=1)
        await _send(app, VIEWER, START_EPISODE)
        ran = len(app.seen)
        await robot.until_generated(app, ran + 1)

    assert app.seen[ran].executed_rows is None


async def test_a_step_held_in_process_input_when_the_last_client_leaves_ends_its_episode() -> None:
    app = PausedImplicitPolicy()
    _ready(app)
    await _live(app, ARM)
    robot = Robot(app)
    async with _running(app):
        robot.capture()
        await asyncio.wait_for(app.entered.wait(), 2.0)
        assert app.episode_phase() == "idle"

        left = asyncio.create_task(app._dispatch_reactor_event(ClientDisconnected(ARM, 0)))
        await asyncio.sleep(0.01)
        app.go_on.set()
        await asyncio.wait_for(left, 2.0)

        assert not app._episodes.running
    assert app.phases == ["running"]
    assert app.episode_phase() == "ended"


# -- generate() only inside an episode: stepped ---------------------------------------


class Stepped:
    """An app in a stepped session, with its inbound queue drained and its loop running."""

    def __init__(self, app: SteppedPolicy) -> None:
        self.app = app
        self.replies = _ready(app)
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
        self.command("join", role=ROBOT)
        await self.settle()

    def command(self, name: str, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, ARM, None))

    def step(self, request_id: str) -> None:
        self.queue.put_nowait(StepEnvelope(media_input={}, conn_id=ARM, request_id=request_id))

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def test_explicit_a_step_request_outside_an_episode_is_refused() -> None:
    harness = Stepped(SteppedPolicy())
    await harness.start()
    try:
        harness.step("before")
        await harness.settle()
        harness.command(START_EPISODE)
        harness.step("during")
        await harness.settle()
        harness.command(END_EPISODE)
        harness.step("after")
        await harness.settle()
    finally:
        await harness.stop()

    assert [(r.request_id, r.reason) for r in harness.refusals] == [
        ("before", NOT_IN_EPISODE),
        ("after", NOT_IN_EPISODE),
    ]
    assert harness.app.phases == ["running"]


async def test_implicit_a_step_request_starts_an_episode() -> None:
    harness = Stepped(ImplicitSteppedPolicy())
    await harness.start()
    try:
        assert harness.app.episode_phase() == "idle"
        harness.step("first")
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    assert harness.app.phases == ["running"]
    assert harness.app._episodes.started == 1
