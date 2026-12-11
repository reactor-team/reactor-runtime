"""An operator turns a ReactorRobotApp's policy off and on with ``set_policy_enabled``.

Captures are pushed into the app's camera track and its ``observe`` handler as
the robot sends them; the commands go through the contract and the app's
command dispatch, as a client's would, so the sender's role is checked.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, ClassVar

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video, session_ended, session_started
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.roles import COMMAND_NOT_ALLOWED, OPERATOR, ROBOT, Role
from reactor_runtime.apps.robot.status import INVALID_POLICY_ENABLED, RobotStatus
from reactor_runtime.core.model import ClientConnected, EndReason, SessionEnded, SessionStarted
from reactor_runtime.core.values import CommandFailure, CompletedStep, ConnId, InputFrame
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class OneCamera(MediaInput):
    scene: Video


class Policy(ReactorRobotApp):
    """Records the observations it saw and answers each with a two-row chunk."""

    media: OneCamera
    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return Actions([[0.0], [1.0]], dt_ms=10.0)


class ExecutedPolicy(Policy):
    """Waits for the robot's report on each chunk."""

    trigger = "executed"


class PilotPolicy(Policy):
    """Roles of its own: ``pilot`` steps, ``judge`` does not."""

    roles: ClassVar[Mapping[str, Role]] = {"pilot": Role(step=True), "judge": Role()}
    default_role = "judge"


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Policy)
    register_model(ExecutedPolicy)
    register_model(PilotPolicy)


Reply = tuple[ConnId, Any, Any]


class Wire:
    """What the app sends: broadcasts, addressed replies and step reports."""

    def __init__(self, app: Policy) -> None:
        self.sent: list[Any] = []
        self.replies: list[Reply] = []
        self.steps: list[CompletedStep] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=self.sent.append,
            addressed=lambda conn, message, request: self.replies.append((conn, message, request)),
            media=lambda chunk: None,
            step=self.steps.append,
        )

    def statuses(self) -> list[RobotStatus]:
        return [message for message in self.sent if isinstance(message, RobotStatus)]

    def failures(self, conn: ConnId) -> list[tuple[CommandFailure, Any]]:
        return [
            (message, request)
            for to, message, request in self.replies
            if to == conn and isinstance(message, CommandFailure)
        ]


async def _live(app: Policy, robot: str = ROBOT, operator: str = OPERATOR) -> None:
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


# -- the command ----------------------------------------------------------------


def test_set_policy_enabled_is_open_only_to_the_roles_that_do_not_step() -> None:
    assert Policy.command_roles()["set_policy_enabled"] == {OPERATOR}
    assert PilotPolicy.command_roles()["set_policy_enabled"] == {"judge"}
    assert "set_policy_enabled" in ModelContract.of(ReactorRobotApp).commands


def test_a_subclass_cannot_declare_its_own_set_policy_enabled() -> None:
    from reactor_runtime import event

    with pytest.raises(ValueError, match="duplicate command name 'set_policy_enabled'"):

        class Shadowing(ReactorRobotApp):
            @event(name="set_policy_enabled")
            def mine(self, enabled: bool) -> None:
                pass


async def test_the_robot_may_not_turn_the_policy_off() -> None:
    app = Policy()
    wire = Wire(app)
    await _live(app)

    await _send(app, ARM, "set_policy_enabled", "off-1", enabled=False)

    [(failure, request_id)] = wire.failures(ARM)
    assert request_id == "off-1"
    assert failure.code == COMMAND_NOT_ALLOWED
    assert "'robot'" in failure.message
    assert "'set_policy_enabled'" in failure.message
    assert app.policy_enabled


@pytest.mark.parametrize("enabled", [None, 0, 1, "false", [True]])
async def test_an_enabled_that_is_not_a_boolean_is_refused(enabled: Any) -> None:
    app = Policy()
    wire = Wire(app)
    await _live(app)
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)

    data = {} if enabled is None else {"enabled": enabled}
    await _send(app, VIEWER, "set_policy_enabled", "bad", **data)

    [(failure, request_id)] = wire.failures(VIEWER)
    assert request_id == "bad"
    assert failure.code == INVALID_POLICY_ENABLED
    assert "enabled" in failure.message
    assert not app.policy_enabled


# -- the policy loop --------------------------------------------------------------


async def test_while_off_generate_is_not_called_and_on_again_it_takes_the_newest_capture() -> None:
    app = Policy()
    wire = Wire(app)
    await _live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(wire.steps) == 1)

        await _send(app, VIEWER, "set_policy_enabled", enabled=False)
        for n in (1, 2, 3):
            _capture(app, n)
        await _stays(lambda: len(wire.steps) == 1)
        assert len(app.seen) == 1

        await _send(app, VIEWER, "set_policy_enabled", enabled=True)
        await _until(lambda: len(wire.steps) == 2)

    assert [o.capture_time_us for o in app.seen] == [_stamp(0), _stamp(3)]
    assert [o.step for o in app.seen] == [0, 1]
    assert wire.failures(VIEWER) == []


async def test_turning_it_off_drops_the_wait_for_the_executed_report() -> None:
    app = ExecutedPolicy()
    wire = Wire(app)
    await _live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: len(wire.steps) == 1)
        assert app._reports.awaiting == 0

        await _send(app, VIEWER, "set_policy_enabled", enabled=False)
        assert app._reports.awaiting is None

        await _send(app, VIEWER, "set_policy_enabled", enabled=True)
        _capture(app, 1)
        await _until(lambda: len(wire.steps) == 2)

    assert [o.executed_rows for o in app.seen] == [None, None]


async def test_with_roles_of_its_own_the_role_that_does_not_step_turns_it_off() -> None:
    app = PilotPolicy()
    wire = Wire(app)
    await _live(app, "pilot", "judge")

    await _send(app, ARM, "set_policy_enabled", enabled=False)
    assert app.policy_enabled
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)

    assert not app.policy_enabled
    assert [failure.code for failure, _ in wire.failures(ARM)] == [COMMAND_NOT_ALLOWED]
    assert wire.failures(VIEWER) == []


async def test_the_policy_is_on_again_when_a_session_ends_or_starts() -> None:
    app = Policy()
    Wire(app)
    await _live(app)
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
    assert app.policy_enabled

    await _live(app)
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)
    await app._dispatch_reactor_event(SessionStarted("t"))
    assert app.policy_enabled


# -- robot_status -----------------------------------------------------------------


async def test_robot_status_shows_the_policy_and_goes_to_everyone_when_it_changes() -> None:
    app = Policy()
    wire = Wire(app)
    await _live(app)
    assert app.robot_status().policy_enabled
    wire.sent.clear()

    await _send(app, VIEWER, "set_policy_enabled", enabled=False)
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)
    await _send(app, VIEWER, "set_policy_enabled", enabled=True)

    assert [status.policy_enabled for status in wire.statuses()] == [False, True]
    assert app.robot_status().to_wire_format()["data"]["policy_enabled"] is True


async def test_a_refused_command_sends_no_status() -> None:
    app = Policy()
    wire = Wire(app)
    await _live(app)
    wire.sent.clear()

    await _send(app, ARM, "set_policy_enabled", enabled=False)
    await _send(app, VIEWER, "set_policy_enabled", enabled="no")

    assert wire.statuses() == []
    assert app.robot_status().policy_enabled


async def test_the_session_hooks_see_the_policy_switched_on() -> None:
    class Hooked(Policy):
        def __init__(self) -> None:
            super().__init__()
            self.hooks: list[tuple[str, bool]] = []

        @session_started
        def started(self) -> None:
            self.hooks.append(("started", self.policy_enabled))

        @session_ended
        def ended(self) -> None:
            self.hooks.append(("ended", self.policy_enabled))

    app = Hooked()
    Wire(app)
    await _live(app)
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)
    assert not app.policy_enabled
    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
    await _send(app, VIEWER, "set_policy_enabled", enabled=False)
    await app._dispatch_reactor_event(SessionStarted("s2"))

    assert app.hooks == [("started", True), ("ended", True), ("started", True)]
