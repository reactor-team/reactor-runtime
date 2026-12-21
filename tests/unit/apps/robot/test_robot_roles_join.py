"""A ReactorRobotApp gives each connection a role, taken with ``join`` and answered with ``joined``.

The commands go through the contract as a client's would, then to the app's
command dispatch; the replies are what each connection would read back.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import pytest

from reactor_runtime import ApplicationError, ReactorApp
from reactor_runtime.apps.robot import ReactorRobotApp, event
from reactor_runtime.apps.robot.roles import (
    ALREADY_JOINED,
    COMMAND_NOT_ALLOWED,
    DEFAULT_ROLES,
    NOT_JOINED,
    OBSERVE,
    OPERATOR,
    ROBOT,
    UNKNOWN_ROLE,
    Joined,
    Role,
)
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import CommandFailure, ConnId
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class Policy(ReactorRobotApp):
    """A policy that never steps: only its commands run here."""

    async def process_input(self) -> None:
        raise ApplicationError("no observation")


class Arena(Policy):
    """A policy with roles of its own, and a default other than ``operator``."""

    roles: ClassVar[Mapping[str, Role]] = {"pilot": Role(step=True), "judge": Role()}
    default_role = "judge"


class Desk(Policy):
    """A policy with a command only an operator may send."""

    @event(name="home", description="Go home.", roles=(OPERATOR,))
    def home(self) -> None:
        pass


class Window(Policy):
    """A policy that reads four instants, 1 / 30 s apart."""

    fps = 30
    history = 4


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Policy)
    register_model(Arena)
    register_model(Desk)
    register_model(Window)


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


async def _join(app: ReactorApp, conn: ConnId, request_id: str = "j", **data: Any) -> None:
    await _send(app, conn, "join", request_id, **data)


async def _send(app: ReactorApp, conn: ConnId, name: str, request_id: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, request_id))


def _client(conn: ConnId) -> ClientInfo:
    return ClientInfo(id=conn, joined_at=0.0)


def _commands(cls: type[ReactorRobotApp], role: str) -> list[str]:
    return [command for command, roles in cls.command_roles().items() if role in roles]


def test_every_robot_app_declares_join() -> None:
    schema = ModelContract.of(Policy).render_schema(name="policy")

    assert "join" in schema.commands
    assert "join" in ModelContract.of(ReactorRobotApp).commands


def test_the_default_roles_are_robot_which_steps_and_operator() -> None:
    assert dict(DEFAULT_ROLES) == {ROBOT: Role(step=True), OPERATOR: Role(step=False)}
    assert ReactorRobotApp.roles == DEFAULT_ROLES
    assert ReactorRobotApp.default_role == OPERATOR
    assert Joined.name == "joined"


async def test_join_in_an_existing_role_answers_joined_to_that_connection() -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, ARM, VIEWER)

    await _join(app, ARM, "join-1", role=ROBOT)

    [(conn, message, request_id)] = replies
    assert (conn, request_id) == (ARM, "join-1")
    assert isinstance(message, Joined)
    assert message.to_wire_format()["data"] == {
        "role": ROBOT,
        "step": True,
        "commands": _commands(Policy, ROBOT),
        "history": 1,
        "period_us": None,
    }
    assert app.role_of(_client(ARM)) == ROBOT
    assert app.role_of(_client(VIEWER)) is None


async def test_join_as_operator_answers_a_role_that_does_not_step() -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, VIEWER)

    await _join(app, VIEWER, role=OPERATOR)

    [(_, message, _)] = replies
    assert message.to_wire_format()["data"] == {
        "role": OPERATOR,
        "step": False,
        "commands": _commands(Policy, OPERATOR),
        "history": 1,
        "period_us": None,
    }


async def test_joined_gives_the_history_and_the_period_of_the_model() -> None:
    app = Window()
    replies = _ready(app)
    await _live(app, ARM)

    await _join(app, ARM, role=ROBOT)

    data = replies[0][1].to_wire_format()["data"]
    assert (data["history"], data["period_us"]) == (4, 33_333)


async def test_joined_lists_the_commands_the_role_may_send() -> None:
    app = Desk()
    replies = _ready(app)
    await _live(app, ARM, VIEWER)

    await _join(app, ARM, role=ROBOT)
    await _join(app, VIEWER, role=OPERATOR)

    robot = replies[0][1].to_wire_format()["data"]["commands"]
    operator = replies[1][1].to_wire_format()["data"]["commands"]
    assert "join" in robot
    assert "join" in operator
    assert OBSERVE in robot
    assert OBSERVE not in operator
    assert "home" in operator
    assert "home" not in robot


async def test_a_command_joined_does_not_list_is_refused() -> None:
    app = Desk()
    replies = _ready(app)
    await _live(app, ARM)
    await _join(app, ARM, role=ROBOT)
    assert "home" not in replies[0][1].to_wire_format()["data"]["commands"]

    command = ModelContract.of(Desk).validate("home", {})
    await app._dispatch_command(CommandEnvelope(command, ARM, "home-1"))

    failure = replies[1][1]
    assert isinstance(failure, CommandFailure)
    assert failure.code == COMMAND_NOT_ALLOWED


@pytest.mark.parametrize(
    ("data", "said"),
    [
        ({"role": "pilot"}, "got 'pilot'"),
        ({"role": "Robot"}, "got 'Robot'"),
        ({"role": 3}, "got 3"),
        ({}, "join needs role"),
    ],
)
async def test_a_role_that_does_not_exist_is_refused(data: dict[str, Any], said: str) -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, ARM)

    await _join(app, ARM, "bad", **data)

    [(conn, failure, request_id)] = replies
    assert (conn, request_id) == (ARM, "bad")
    assert isinstance(failure, CommandFailure)
    assert failure.code == UNKNOWN_ROLE
    assert said in failure.message
    assert "robot, operator" in failure.message
    assert app.role_of(_client(ARM)) is None


async def test_a_refused_join_keeps_the_supplied_role_out_of_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, ARM)
    with caplog.at_level(logging.DEBUG):
        await _join(app, ARM, "bad", role="private-role")

    failure = replies[0][1]
    assert isinstance(failure, CommandFailure)
    assert "private-role" in failure.message
    assert any(record.message == "join refused" for record in caplog.records)
    for record in caplog.records:
        assert "private-role" not in record.message
        assert "private-role" not in str(getattr(record, "reactor_fields", {}))


async def test_a_connection_whose_join_was_refused_may_join_again() -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, ARM)
    await _join(app, ARM, "bad", role="pilot")

    await _join(app, ARM, "good", role=ROBOT)

    assert isinstance(replies[1][1], Joined)
    assert app.role_of(_client(ARM)) == ROBOT


@pytest.mark.parametrize("role", [OPERATOR, ROBOT, "pilot"])
async def test_a_second_join_is_refused_and_keeps_the_role(role: str) -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, ARM)
    await _join(app, ARM, role=ROBOT)

    await _join(app, ARM, "again", role=role)

    (conn, failure, request_id) = replies[1]
    assert (conn, request_id) == (ARM, "again")
    assert isinstance(failure, CommandFailure)
    assert failure.code == ALREADY_JOINED
    assert "'robot'" in failure.message
    assert app.role_of(_client(ARM)) == ROBOT


async def test_a_command_before_join_is_refused_and_not_run() -> None:
    app = Policy()
    replies = _ready(app)
    await _live(app, ARM)

    await _send(app, ARM, "observe", "early", capture_time_us=1, state={})

    [(conn, failure, request_id)] = replies
    assert (conn, request_id) == (ARM, "early")
    assert isinstance(failure, CommandFailure)
    assert failure.code == NOT_JOINED
    assert "observe" in failure.message
    assert len(app._observed) == 0
    assert app.role_of(_client(ARM)) is None


async def test_the_runtimes_own_connection_plays_the_default_role_without_joining() -> None:
    app = Arena()
    replies = _ready(app)
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1, system=True))

    await _send(app, ARM, "observe", "starting", capture_time_us=1, state={})

    [(conn, failure, request_id)] = replies
    assert (conn, request_id) == (ARM, "starting")
    assert isinstance(failure, CommandFailure)
    assert failure.code == COMMAND_NOT_ALLOWED
    assert "'judge'" in failure.message
    assert app.role_of(ClientInfo(id=ARM, joined_at=0.0, system=True)) == "judge"


async def test_any_number_of_connections_play_the_same_role() -> None:
    app = Policy()
    replies = _ready(app)
    conns = [ConnId(1001 + n) for n in range(3)]
    await _live(app, *conns)

    for conn in conns:
        await _join(app, conn, role=ROBOT)

    assert all(isinstance(message, Joined) for _, message, _ in replies)
    assert [app.role_of(_client(conn)) for conn in conns] == [ROBOT] * 3


async def test_a_class_declares_its_own_roles_and_default() -> None:
    app = Arena()
    replies = _ready(app)
    await _live(app, ARM, VIEWER)

    await _join(app, ARM, role="pilot")
    await _join(app, VIEWER, "refused", role=ROBOT)

    assert replies[0][1].to_wire_format()["data"] == {
        "role": "pilot",
        "step": True,
        "commands": _commands(Arena, "pilot"),
        "history": 1,
        "period_us": None,
    }
    failure = replies[1][1]
    assert isinstance(failure, CommandFailure)
    assert failure.code == UNKNOWN_ROLE
    assert "pilot, judge" in failure.message
    assert app.role_of(_client(ARM)) == "pilot"
    assert app.role_of(_client(VIEWER)) is None


async def test_a_connection_that_leaves_drops_its_role() -> None:
    app = Policy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    await _join(app, ARM, role=ROBOT)
    await _join(app, VIEWER, role=ROBOT)

    await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))

    assert app._roles == {VIEWER: ROBOT}
    assert app.role_of(_client(ARM)) is None


async def test_the_disconnected_hook_still_reads_the_role() -> None:
    from reactor_runtime import disconnected

    seen: list[str | None] = []

    class Watching(Policy):
        @disconnected
        def left(self, client: ClientInfo) -> None:
            seen.append(self.role_of(client))

    app = Watching()
    _ready(app)
    await _live(app, ARM)
    await _join(app, ARM, role=ROBOT)

    await app._dispatch_reactor_event(ClientDisconnected(ARM, 0))

    assert seen == [ROBOT]
    assert app._roles == {}


async def test_the_session_end_drops_every_role() -> None:
    app = Policy()
    _ready(app)
    await _live(app, ARM, VIEWER)
    await _join(app, ARM, role=ROBOT)

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))

    assert app._roles == {}


def test_a_subclass_cannot_declare_its_own_join() -> None:
    from reactor_runtime import event

    with pytest.raises(ValueError, match="duplicate command name 'join'"):

        class Shadowing(ReactorRobotApp):
            @event(name="join")
            def mine(self, role: str) -> None:
                pass


def test_a_subclass_cannot_override_join_under_its_method_name() -> None:
    from reactor_runtime import event

    with pytest.raises(TypeError, match=r"replaces ReactorRobotApp\._join"):

        class Overriding(ReactorRobotApp):
            @event(name="join")
            def _join(self, role: str) -> None:
                pass


@pytest.mark.parametrize(
    ("roles", "default_role", "said"),
    [
        ({}, "operator", "non-empty mapping"),
        (["robot"], "robot", "non-empty mapping"),
        ({"": Role()}, "", "non-empty strings"),
        ({"robot": True}, "robot", "must be a Role"),
        (DEFAULT_ROLES, "pilot", "default_role must be one of its roles"),
    ],
)
def test_invalid_role_settings_fail_when_the_class_is_defined(
    roles: Any, default_role: Any, said: str
) -> None:
    with pytest.raises(TypeError, match=said):
        type("Broken", (ReactorRobotApp,), {"roles": roles, "default_role": default_role})
