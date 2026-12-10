"""A ReactorRobotApp checks the sender's role on every command, step request and push.

Commands go through the contract as a client's would, then to the app's
command dispatch; step requests and pushes go through its inbound queue with
its loop running, in a stepped session. The replies and refusals are what each
connection would read back.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, cast

import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import InputField, Observation, ReactorRobotApp, RobotState, event
from reactor_runtime.apps.robot.app import NO_OBSERVATION
from reactor_runtime.apps.robot.roles import COMMAND_NOT_ALLOWED, OPERATOR, ROBOT, Joined, Role
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import (
    CommandFailure,
    ConnId,
    InputFrame,
    StepRefusal,
    StepRefusalKind,
)
from reactor_runtime.interface.internal.input_buffer import InputBuffer
from reactor_runtime.interface.internal.reactor_core import (
    CommandEnvelope,
    PushEnvelope,
    StepEnvelope,
)
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class Camera(MediaInput):
    scene: Video


class ArmState(RobotState):
    task: str = InputField(default="", roles=(OPERATOR,))
    speed: float = InputField(default=1.0)


class Arm(ReactorRobotApp):
    """Records every handler call; never takes an observation."""

    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"
    media: Camera
    state: ArmState

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.generated = 0

    @event(name="home", roles=(ROBOT,))
    def home(self) -> None:
        self.calls.append("home")

    @event(name="stop", roles=(OPERATOR,))
    def stop(self) -> None:
        self.calls.append("stop")

    @event(name="ping")
    def ping(self) -> None:
        self.calls.append("ping")

    def generate(self, input: Observation, /) -> None:
        self.generated += 1


class ArenaState(RobotState):
    task: str = InputField(default="", roles=("judge",))
    speed: float = InputField(default=1.0)


class Arena(Arm):
    """Roles of its own, with a default other than ``operator``."""

    roles: ClassVar[Mapping[str, Role]] = {"pilot": Role(step=True), "judge": Role()}
    default_role = "judge"
    state: ArenaState

    @event(name="home", roles=("pilot",))
    def home(self) -> None:
        self.calls.append("home")

    @event(name="stop", roles=("judge",))
    def stop(self) -> None:
        self.calls.append("stop")


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Arm)
    register_model(Arena)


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


async def _live(app: ReactorApp, *conns: ConnId) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    for total, conn in enumerate(conns, start=1):
        await app._dispatch_reactor_event(ClientConnected(conn, total))


async def _send(
    app: ReactorApp, conn: ConnId | None, name: str, request_id: str | None = "r", **data: Any
) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, request_id))


def _failure(replies: list[Reply]) -> CommandFailure:
    failure = replies[-1][1]
    assert isinstance(failure, CommandFailure)
    return failure


async def test_an_operator_sending_a_robot_command_is_refused_and_the_handler_never_runs() -> None:
    app = Arm()
    replies = _ready(app)
    await _live(app, VIEWER)
    await _send(app, VIEWER, "join", role=OPERATOR)

    await _send(app, VIEWER, "home", "home-1")

    conn, failure, request_id = replies[-1]
    assert (conn, request_id) == (VIEWER, "home-1")
    assert isinstance(failure, CommandFailure)
    assert failure.code == COMMAND_NOT_ALLOWED
    assert "'operator'" in failure.message
    assert "'home'" in failure.message
    assert "robot" in failure.message
    assert app.calls == []


async def test_the_robot_sends_its_own_commands() -> None:
    app = Arm()
    replies = _ready(app)
    await _live(app, ARM)
    await _send(app, ARM, "join", role=ROBOT)

    await _send(app, ARM, "home", "home-1")

    assert app.calls == ["home"]
    assert replies[-1] == (ARM, None, "home-1")


async def test_the_robot_cannot_send_an_operator_command() -> None:
    app = Arm()
    replies = _ready(app)
    await _live(app, ARM)
    await _send(app, ARM, "join", role=ROBOT)

    await _send(app, ARM, "stop")

    assert _failure(replies).code == COMMAND_NOT_ALLOWED
    assert app.calls == []


async def test_a_command_that_names_no_roles_is_open_to_every_role() -> None:
    app = Arm()
    _ready(app)
    await _live(app, ARM, VIEWER)
    await _send(app, ARM, "join", role=ROBOT)
    await _send(app, VIEWER, "join", role=OPERATOR)

    await _send(app, ARM, "ping")
    await _send(app, VIEWER, "ping")

    assert app.calls == ["ping", "ping"]


async def test_the_runtimes_own_connection_is_checked_as_the_default_role() -> None:
    app = Arm()
    replies = _ready(app)
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(VIEWER, 1, system=True))

    await _send(app, VIEWER, "home")
    assert _failure(replies).code == COMMAND_NOT_ALLOWED

    await _send(app, VIEWER, "stop")
    assert app.calls == ["stop"]


async def test_join_is_open_to_every_role() -> None:
    app = Arm()
    replies = _ready(app)
    await _live(app, VIEWER)

    await _send(app, VIEWER, "join", role=ROBOT)
    await _send(app, VIEWER, "home")

    assert isinstance(replies[0][1], Joined)
    assert app.calls == ["home"]


async def test_a_generated_setter_is_checked_against_its_field_roles() -> None:
    app = Arm()
    replies = _ready(app)
    await _live(app, ARM)
    await _send(app, ARM, "join", role=ROBOT)

    await _send(app, ARM, "set_task", task="pick")
    assert _failure(replies).code == COMMAND_NOT_ALLOWED
    assert "'set_task'" in _failure(replies).message
    assert app.state.task == ""

    await _send(app, ARM, "set_speed", speed=2.0)
    assert app.state.speed == 2.0


async def test_observe_is_refused_from_a_role_that_does_not_step() -> None:
    app = Arm()
    replies = _ready(app)
    await _live(app, ARM, VIEWER)
    await _send(app, ARM, "join", role=ROBOT)
    await _send(app, VIEWER, "join", role=OPERATOR)

    await _send(app, VIEWER, "observe", capture_time_us=10, state={"joints": [0.0]})

    failure = _failure(replies)
    assert failure.code == COMMAND_NOT_ALLOWED
    assert "'operator'" in failure.message
    assert "'observe'" in failure.message
    assert list(app._observed.entries()) == []

    await _send(app, ARM, "observe", capture_time_us=20, state={"joints": [0.0]})
    assert [entry.capture_time_us for entry in app._observed.entries()] == [20]


async def test_a_command_with_no_connection_is_not_checked() -> None:
    app = Arm()
    _ready(app)
    await _live(app)

    await _send(app, None, "home", None)
    await _send(app, None, "set_task", None, task="pick")

    assert app.calls == ["home"]
    assert app.state.task == "pick"


async def test_a_class_with_its_own_roles_checks_them() -> None:
    app = Arena()
    replies = _ready(app)
    await _live(app, ARM, VIEWER)
    await _send(app, ARM, "join", role="pilot")
    await _send(app, VIEWER, "join", role="judge")

    await _send(app, VIEWER, "home", "judge-home")
    await _send(app, ARM, "home")
    await _send(app, VIEWER, "observe", capture_time_us=10, state={})

    refusals = [message for _, message, _ in replies if isinstance(message, CommandFailure)]
    assert [failure.code for failure in refusals] == [COMMAND_NOT_ALLOWED] * 2
    assert "'judge'" in refusals[0].message
    assert "pilot" in refusals[0].message
    assert app.calls == ["home"]


class Stepped:
    """An app in a stepped session, with its inbound queue drained and its loop running."""

    def __init__(self, app: Arm) -> None:
        self.app = app
        self.replies = _ready(app)
        self.refusals: list[StepRefusal] = []
        app._bind_step_refusal(self.refusals.append)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        app._inbound_q = self.queue
        self.tasks: list[asyncio.Task[None]] = []

    async def start(self, *conns: ConnId) -> None:
        self.tasks = [
            asyncio.create_task(self.app._inbound_loop()),
            asyncio.create_task(self.app.run()),
        ]
        self.queue.put_nowait(SessionStarted("s", stepped=True))
        for total, conn in enumerate(conns, start=1):
            self.queue.put_nowait(ClientConnected(conn, total))
        await self.settle()

    def command(self, conn: ConnId, name: str, step: str | None = None, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, conn, None, step_request_id=step))

    def step(self, conn: ConnId, request_id: str, *commands: tuple[str, dict[str, Any]]) -> None:
        # The runtime posts a request's commands ahead of it, as a client's own.
        for name, data in commands:
            self.command(conn, name, request_id, **data)
        self.queue.put_nowait(StepEnvelope(media_input={}, conn_id=conn, request_id=request_id))

    def push(self, conn: ConnId, *values: int) -> None:
        frames = tuple(
            functools.partial(InputFrame, data=np.full((2, 2, 3), v, dtype=np.uint8))
            for v in values
        )
        self.queue.put_nowait(PushEnvelope(media_input={"scene": frames}, conn_id=conn))

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


@pytest.fixture
async def stepped() -> Any:
    harness = Stepped(Arm())
    await harness.start(ARM, VIEWER)
    harness.command(ARM, "join", role=ROBOT)
    harness.command(VIEWER, "join", role=OPERATOR)
    await harness.settle()
    yield harness
    await harness.stop()


async def test_a_step_request_from_a_role_that_does_not_step_is_refused(stepped: Stepped) -> None:
    stepped.step(VIEWER, "view-1")
    await stepped.settle()

    [refusal] = stepped.refusals
    assert (refusal.conn_id, refusal.request_id) == (VIEWER, "view-1")
    assert refusal.kind is StepRefusalKind.REFUSED
    assert "'operator'" in refusal.reason
    assert "may not request a step" in refusal.reason
    assert stepped.app.generated == 0


async def test_a_connection_that_has_not_joined_neither_steps_nor_pushes() -> None:
    harness = Stepped(Arm())
    await harness.start(ARM)
    scene = cast(InputBuffer, harness.app.media.scene)

    harness.step(ARM, "early-1")
    harness.push(ARM, 1)
    await harness.settle()

    [refusal] = harness.refusals
    assert (refusal.conn_id, refusal.request_id) == (ARM, "early-1")
    assert refusal.kind is StepRefusalKind.REFUSED
    assert "has not joined" in refusal.reason
    assert scene.try_read(1) is None
    assert harness.app.generated == 0
    await harness.stop()


async def test_a_step_request_from_the_robot_reaches_the_policy(stepped: Stepped) -> None:
    stepped.step(ARM, "arm-1")
    await stepped.settle()

    [refusal] = stepped.refusals
    assert (refusal.conn_id, refusal.request_id) == (ARM, "arm-1")
    assert refusal.reason.startswith(NO_OBSERVATION), "process_input() decided, not the role check"


async def test_a_step_request_call_from_a_role_that_does_not_step_is_not_allowed(
    stepped: Stepped,
) -> None:
    stepped.step(VIEWER, "view-1", ("stop", {}), ("ping", {}))
    await stepped.settle()

    assert stepped.app.calls == []
    [refusal] = stepped.refusals
    assert refusal.request_id == "view-1"
    assert refusal.kind is StepRefusalKind.COMMAND_FAILED
    assert refusal.code == COMMAND_NOT_ALLOWED
    assert "'operator'" in refusal.reason
    assert "'stop'" in refusal.reason
    assert not stepped.app._failed_step_calls


async def test_a_step_request_call_the_robot_may_not_send_fails_its_step(
    stepped: Stepped,
) -> None:
    stepped.step(ARM, "arm-1", ("home", {}), ("stop", {}))
    await stepped.settle()

    assert stepped.app.calls == ["home"]
    [refusal] = stepped.refusals
    assert refusal.kind is StepRefusalKind.COMMAND_FAILED
    assert refusal.code == COMMAND_NOT_ALLOWED
    assert "'stop'" in refusal.reason


async def test_frames_pushed_by_a_role_that_does_not_step_are_dropped(stepped: Stepped) -> None:
    scene = cast(InputBuffer, stepped.app.media.scene)

    stepped.push(VIEWER, 1, 2)
    await stepped.settle()
    assert scene.try_read(1) is None

    stepped.push(ARM, 3)
    await stepped.settle()
    read = scene.try_read(1)
    assert read is not None
    assert [int(frame.data[0, 0, 0]) for frame in read] == [3]
