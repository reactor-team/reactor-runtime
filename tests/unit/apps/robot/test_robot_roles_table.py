"""A ReactorRobotApp builds, when it is defined, the table of the roles that may send each command.

Roles are named with the robot ``event`` and ``InputField``; the table follows
the class's bases and its overrides the way its contract does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar

import pytest

from reactor_runtime import InputField as CoreInputField
from reactor_runtime import InputState
from reactor_runtime import event as base_event
from reactor_runtime.apps.robot import InputField, ReactorRobotApp, RobotState, Role, event
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT, RoleFieldInfo
from reactor_runtime.core.fields import FieldInfo
from reactor_runtime.interface.model.contract import ModelContract

EVERY = frozenset({ROBOT, OPERATOR})


class ArmState(RobotState):
    task: str = InputField(default="", description="What to do.", roles=(OPERATOR,))
    speed: float = InputField(default=1.0, ge=0.0, le=2.0)


class Arm(ReactorRobotApp):
    """A policy with commands of each kind: open, restricted, inherited by its subclasses."""

    state: ArmState

    @event(name="home", description="Go home.", roles=(OPERATOR,))
    def home(self) -> None:
        pass

    @event(name="calibrate", roles=(ROBOT, OPERATOR))
    def calibrate(self) -> None:
        pass

    @event(name="stop")
    def stop(self) -> None:
        pass

    @base_event(name="ping")
    def ping(self) -> None:
        pass


class Narrowed(Arm):
    """Narrows one command, opens another, and keeps a third as a plain method."""

    @event(name="stop", roles=(ROBOT,))
    def stop(self) -> None:
        pass

    @event(name="home")
    def home(self) -> None:
        pass

    def calibrate(self) -> None:
        pass


class NarrowedState(ArmState):
    task: str = InputField(default="")
    speed: float = InputField(default=1.0, roles=(ROBOT,))


class Restated(Narrowed):
    """Names a state class that redeclares the fields with other roles."""

    state: NarrowedState


class PilotsState(RobotState):
    task: str = InputField(default="")


class Pilots(ReactorRobotApp):
    """Roles of its own: an open command covers them, not the default ones."""

    roles: ClassVar[Mapping[str, Role]] = {"pilot": Role(step=True), "judge": Role()}
    default_role = "judge"
    state: PilotsState

    @event(name="home", roles=("judge",))
    def home(self) -> None:
        pass

    @event(name="go")
    def go(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for model in (Arm, Narrowed, Restated, Pilots):
        register_model(model)


def test_the_table_has_every_command_of_the_contract() -> None:
    for model in (ReactorRobotApp, Arm, Narrowed, Restated):
        contract = ModelContract.build(model)
        assert set(model.command_roles()) == set(contract.commands)


def test_join_is_open_to_every_role_and_observe_to_the_roles_that_step() -> None:
    assert ReactorRobotApp.command_roles() == {
        "observe": {ROBOT},
        "join": EVERY,
        "clock_offset": {ROBOT},
        "get_robot_status": EVERY,
        "executed": {ROBOT},
        "set_policy_enabled": {OPERATOR},
        "start_episode": EVERY,
        "end_episode": EVERY,
        "reset": EVERY,
    }
    assert Arm.command_roles()["observe"] == {ROBOT}
    assert Arm.command_roles()["join"] == EVERY


def test_a_command_takes_the_roles_its_event_names() -> None:
    table = Arm.command_roles()
    assert table["home"] == {OPERATOR}
    assert table["calibrate"] == EVERY
    assert table["stop"] == EVERY
    assert table["ping"] == EVERY


def test_a_generated_setter_takes_the_roles_of_its_field() -> None:
    table = Arm.command_roles()
    assert table["set_task"] == {OPERATOR}
    assert table["set_speed"] == EVERY


def test_a_subclass_inherits_the_table_and_its_redefinitions_win() -> None:
    table = Narrowed.command_roles()
    assert table["stop"] == {ROBOT}
    assert table["home"] == EVERY
    assert table["calibrate"] == EVERY, "a plain method keeps the inherited command"
    assert table["set_task"] == {OPERATOR}
    assert table["ping"] == EVERY
    assert Arm.command_roles()["stop"] == EVERY, "the base keeps its own table"
    assert Arm.command_roles()["home"] == {OPERATOR}


def test_a_redeclared_state_field_sets_its_setter_roles() -> None:
    table = Restated.command_roles()
    assert table["set_task"] == EVERY
    assert table["set_speed"] == {ROBOT}
    assert table["stop"] == {ROBOT}


def test_an_open_command_covers_the_class_roles() -> None:
    table = Pilots.command_roles()
    assert table["home"] == {"judge"}
    assert table["go"] == {"pilot", "judge"}
    assert table["set_task"] == {"pilot", "judge"}
    assert table["join"] == {"pilot", "judge"}
    assert table["observe"] == {"pilot"}, "only the roles that step"


def test_a_role_the_class_does_not_have_fails_the_class() -> None:
    with pytest.raises(TypeError, match=r"command 'dance' names roles 'pilot'"):

        class _Dancer(ReactorRobotApp):
            @event(name="dance", roles=("pilot", OPERATOR))
            def dance(self) -> None:
                pass


def test_an_inherited_role_the_subclass_drops_fails_the_class() -> None:
    with pytest.raises(TypeError, match=r"command '(home|set_task)' names roles 'operator'"):

        class _Narrower(Arm):
            roles: ClassVar[Mapping[str, Role]] = {ROBOT: Role(step=True)}
            default_role = ROBOT


class GuestState(RobotState):
    note: str = InputField(default="", roles=("guest",))


def test_a_field_role_the_class_does_not_have_fails_the_class() -> None:
    with pytest.raises(TypeError, match=r"command 'set_note' names roles 'guest'"):

        class _Guests(ReactorRobotApp):
            state: GuestState


def test_roles_on_a_command_parameter_fail_the_class() -> None:
    with pytest.raises(TypeError, match=r"parameter 'speed' of .*declares roles"):

        class _Misplaced(ReactorRobotApp):
            @event(name="go")
            def go(self, speed: float = InputField(default=1.0, roles=(ROBOT,))) -> None:
                pass


@pytest.mark.parametrize("roles", ["robot", (), ("",), (3,)])
def test_event_refuses_malformed_roles(roles: object) -> None:
    with pytest.raises(TypeError, match="role"):
        event(name="bad", roles=roles)  # type: ignore[ty:invalid-argument-type] # malformed on purpose


@pytest.mark.parametrize("roles", ["robot", (), ("",)])
def test_input_field_refuses_malformed_roles(roles: object) -> None:
    with pytest.raises(TypeError, match="role"):
        InputField(default=0, roles=roles)  # type: ignore[ty:invalid-argument-type] # malformed on purpose


def test_input_field_keeps_the_base_declaration() -> None:
    info = InputField(default=1.0, description="d", ge=0.0, le=2.0, choices=[1.0], roles=(ROBOT,))
    assert isinstance(info, FieldInfo)
    assert isinstance(info, RoleFieldInfo)
    assert info.default == 1.0
    assert (info.description, info.ge, info.le, info.choices) == ("d", 0.0, 2.0, [1.0])
    assert info.roles == {ROBOT}
    assert InputField(default=0).roles is None
    with pytest.raises(TypeError, match="default_factory"):
        InputField(default_factory=list)


def test_the_robot_event_builds_the_same_contract_as_the_base() -> None:
    contract = ModelContract.build(Arm)
    assert contract.commands["home"].description == "Go home."
    assert set(contract.commands) >= {"home", "calibrate", "stop", "ping", "set_task", "set_speed"}


class RequiredState(RobotState):
    task: str = InputField(roles=(OPERATOR,))


def test_a_robot_field_with_no_default_is_required() -> None:
    with pytest.raises(TypeError, match="task"):
        RequiredState()  # type: ignore[ty:missing-argument] — the check this test makes at run time
    assert RequiredState(task="stack").task == "stack"


class PlainState(InputState):
    task: str = InputField(default="", roles=(OPERATOR,))


class CoreState(InputState):
    speed: float = CoreInputField(default=1.0)


def test_a_state_that_uses_the_robot_input_field_must_be_a_robot_state() -> None:
    with pytest.raises(TypeError, match=r"must derive from RobotState"):

        class _Plain(ReactorRobotApp):
            state: PlainState


def test_a_plain_input_state_with_core_fields_needs_no_robot_state() -> None:
    class _Core(ReactorRobotApp):
        state: CoreState

    assert ModelContract.of(_Core).commands["set_speed"] is not None
