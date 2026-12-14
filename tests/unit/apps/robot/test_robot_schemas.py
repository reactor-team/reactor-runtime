"""A ReactorRobotApp declares its state and its action chunk, resolved when the class is defined."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import (
    DROID,
    Action,
    ActionSchema,
    ReactorRobotApp,
    StateSchema,
    StateValue,
)
from reactor_runtime.apps.robot.embodiment import Embodiment
from reactor_runtime.apps.robot.schemas import Group


class Wrist(MediaInput):
    wrist: Video


@pytest.fixture(autouse=True)
def _isolated(isolate_interface_registries: None, register: Callable[..., None]) -> None:
    register(Wrist)


def _policy(
    state: object = None, actions: object = None, embodiment: Embodiment | None = DROID
) -> type[ReactorRobotApp]:
    """Define a policy with the given schemas, as a class body would."""
    return type(
        "Policy",
        (ReactorRobotApp,),
        {
            "__annotations__": {"media": Wrist},
            "embodiment": embodiment,
            "state_schema": state,
            "action_schema": actions,
        },
    )


def _actions(*groups: Action, period_ms: float = 66.7, horizon: int | None = None) -> ActionSchema:
    return ActionSchema(period_ms=period_ms, horizon=horizon, actions=list(groups))


def test_the_cosmos_droid_example_resolves_items_from_the_embodiment() -> None:
    class CosmosDroid(ReactorRobotApp):
        media: Wrist
        embodiment = DROID
        state_schema = StateSchema(
            [
                StateValue("joint_position", unit="rad"),
                StateValue("gripper", unit="fraction", open=0.0, closed=1.0),
            ]
        )
        action_schema = ActionSchema(
            period_ms=66.7,
            horizon=15,
            actions=[
                Action("joint_position", unit="rad", mode="absolute"),
                Action("gripper", unit="fraction", mode="absolute", open=0.0, closed=1.0),
            ],
        )

    joints = tuple(f"j{n}" for n in range(1, 8))
    assert CosmosDroid.state_groups() == (
        Group(name="joint_position", unit="rad", items=joints),
        Group(name="gripper", unit="fraction", items=("gripper",), open=0.0, closed=1.0),
    )
    assert CosmosDroid.action_groups() == (
        Group(name="joint_position", unit="rad", items=joints, mode="absolute"),
        Group(
            name="gripper",
            unit="fraction",
            items=("gripper",),
            open=0.0,
            closed=1.0,
            mode="absolute",
        ),
    )
    assert CosmosDroid.state_schema is not None
    assert CosmosDroid.state_schema.values[0].items is None


def test_a_class_without_schemas_has_no_groups() -> None:
    class Policy(ReactorRobotApp):
        media: Wrist

    assert Policy.state_groups() == ()
    assert Policy.action_groups() == ()


def test_a_gripper_resolves_without_an_embodiment() -> None:
    policy = _policy(StateSchema([StateValue("left_gripper", unit="fraction")]), embodiment=None)

    assert policy.state_groups()[0].items == ("gripper",)


@pytest.mark.parametrize(
    ("rotation", "items"),
    [
        ("quat_wxyz", ("qw", "qx", "qy", "qz")),
        ("quat_xyzw", ("qx", "qy", "qz", "qw")),
        ("axis_angle", ("rx", "ry", "rz")),
        ("rot6d", ("r1", "r2", "r3", "r4", "r5", "r6")),
        ("euler_xyz", ("roll", "pitch", "yaw")),
    ],
)
def test_an_ee_pose_takes_position_and_rotation_items(
    rotation: str, items: tuple[str, ...]
) -> None:
    policy = _policy(
        StateSchema([StateValue("right_ee_pose", unit="m", frame="base", rotation=rotation)])
    )

    assert policy.state_groups()[0].items == ("x", "y", "z", *items)


def test_given_items_are_kept_and_limits_expand_to_one_pair_per_item() -> None:
    policy = _policy(
        actions=_actions(
            Action("base_velocity", unit="m/s", mode="delta", items=("vx", "vy"), limits=(-1, 1)),
            Action("tool", unit="none", mode="absolute", items=["a"], limits=[(0, 2)]),
        )
    )

    base, tool = policy.action_groups()
    assert base.items == ("vx", "vy")
    assert base.limits == ((-1.0, 1.0), (-1.0, 1.0))
    assert tool.limits == ((0.0, 2.0),)


def test_a_subclass_resolves_against_its_own_embodiment() -> None:
    three_joints = Embodiment(name="small", cameras=("wrist",), arm_joints=3)

    class Base(ReactorRobotApp):
        media: Wrist
        embodiment = DROID
        state_schema = StateSchema([StateValue("joint_position", unit="rad")])

    class Small(Base):
        embodiment = three_joints

    assert len(Base.state_groups()[0].items) == 7
    assert Small.state_groups()[0].items == ("j1", "j2", "j3")


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (StateValue("joint_position", unit="radians"), r"\['joint_position'\]\.unit must be"),
        (StateValue("gripper", unit="rad", rotation="quat_wxyz"), r"only an ee_pose"),
        (StateValue("ee_pose", unit="m", frame="base", rotation="quat"), r"rotation must be"),
        (StateValue("ee_pose", unit="m", frame="base"), r"rotation is required"),
        (StateValue("ee_pose", unit="m", rotation="rot6d"), r"frame is required"),
        (StateValue("joint_position", unit="rad", open=0.0, closed=1.0), r"only a gripper"),
        (StateValue("gripper", unit="fraction", open=1.0, closed=1.0), r"must differ"),
        (StateValue("gripper", unit="fraction", open=1.0), r"must both be numbers"),
        (StateValue("joint_position", unit="rad", limits=[(0, 1)] * 6), r"6 pairs for 7 items"),
        (StateValue("joint_position", unit="rad", limits=(1, 0)), r"low is above its high"),
        (
            StateValue("tool", unit="none", items=("a",), limits=[(0, 1, 2)]),
            r"not a \(low, high\)",
        ),
        (StateValue("my_sensor", unit="none"), r"items is required"),
        (StateValue("base_velocity", unit="m/s"), r"items is required"),
        (StateValue("tool", unit="none", items=("a", "a")), r"names an item twice"),
        (StateValue("", unit="none", items=("a",)), r"not a non-empty string"),
    ],
)
def test_a_state_group_that_does_not_resolve_fails_when_the_class_is_defined(
    value: StateValue, match: str
) -> None:
    with pytest.raises(TypeError, match=r"Policy\.state_schema.*" + match):
        _policy(StateSchema([value]))


def test_a_joint_group_without_an_embodiment_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match=r"Policy\.state_schema.*declares no embodiment"):
        _policy(StateSchema([StateValue("joint_velocity", unit="rad/s")]), embodiment=None)


def test_a_group_named_twice_fails_when_the_class_is_defined() -> None:
    group = StateValue("gripper", unit="fraction")

    with pytest.raises(TypeError, match=r"Policy\.state_schema names the group 'gripper' twice"):
        _policy(StateSchema([group, group]))


@pytest.mark.parametrize(
    ("schema", "match"),
    [
        (_actions(Action("gripper", unit="fraction", mode="relative")), r"mode must be one of"),
        (_actions(Action("gripper", unit="fraction", mode="delta"), period_ms=0), r"period_ms"),
        (
            _actions(Action("gripper", unit="fraction", mode="delta"), period_ms=float("inf")),
            r"period_ms",
        ),
        (_actions(Action("gripper", unit="fraction", mode="delta"), horizon=0), r"horizon"),
        (ActionSchema(period_ms=10, actions=[]), r"non-empty list"),
        (
            ActionSchema(period_ms=10, actions=[StateValue("gripper", unit="none")]),  # type: ignore[ty:invalid-argument-type]  # the wrong type is the point
            r"every entry must be of type Action",
        ),
        ("actions", r"must be an ActionSchema or None"),
    ],
)
def test_an_action_schema_that_does_not_resolve_fails_when_the_class_is_defined(
    schema: Any, match: str
) -> None:
    with pytest.raises(TypeError, match=r"Policy\.action_schema.*" + match):
        _policy(actions=schema)


def test_a_state_schema_of_the_wrong_type_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match=r"Policy\.state_schema must be a StateSchema or None"):
        _policy(state=[StateValue("gripper", unit="none")])
