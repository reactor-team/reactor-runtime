"""A ReactorRobotApp names its robot with ``embodiment``, and uses only that robot's cameras."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import (
    DROID,
    Columns,
    DroidActions,
    DroidProprio,
    Embodiment,
    ReactorRobotApp,
    RobotField,
)
from reactor_runtime.interface.model.contract import ContractError, ModelContract


class WristAndExterior(MediaInput):
    wrist: Video
    exterior_1: Video


class WristAndScene(MediaInput):
    wrist: Video
    scene: Video


class DroidPolicy(ReactorRobotApp):
    media: WristAndExterior
    embodiment = DROID
    proprio: DroidProprio
    actions: DroidActions
    horizon = 15


@pytest.fixture(autouse=True)
def _isolated(
    isolate_interface_registries: None,
    register: Callable[..., None],
    register_model: Callable[[type], None],
) -> None:
    register(WristAndExterior, WristAndScene)
    register_model(DroidPolicy)
    register(DroidPolicy.__robot_actions_message__)


def test_droid_has_a_wrist_camera_and_two_exterior_cameras() -> None:
    assert DROID.name == "droid"
    assert DROID.cameras == ("wrist", "exterior_1", "exterior_2")


def test_a_class_may_use_a_subset_of_the_embodiment_cameras() -> None:
    class Policy(ReactorRobotApp):
        media: WristAndExterior
        embodiment = DROID

    assert Policy.embodiment is DROID


def test_a_class_without_embodiment_takes_any_camera() -> None:
    class Policy(ReactorRobotApp):
        media: WristAndScene

    assert Policy.embodiment is None


def test_a_camera_outside_the_embodiment_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match=r"Policy declares a camera named 'scene'.*'droid'"):

        class Policy(ReactorRobotApp):
            media: WristAndScene
            embodiment = DROID


def test_an_embodiment_that_is_not_one_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match=r"Policy.embodiment must be an Embodiment or None"):

        class Policy(ReactorRobotApp):
            media: WristAndExterior
            embodiment = "droid"


def test_a_camera_on_an_embodiment_without_cameras_says_so() -> None:
    blind = Embodiment(name="blind", cameras=())

    with pytest.raises(
        TypeError, match=r"camera named 'wrist'.*'blind' embodiment.*it declares no cameras$"
    ):

        class Policy(ReactorRobotApp):
            media: WristAndScene
            embodiment = blind


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"name": ""}, ValueError, "name must not be empty"),
        ({"name": 3}, TypeError, "name must be a string"),
        ({"cameras": "wrist"}, TypeError, "must be a tuple"),
        ({"cameras": ["wrist"]}, TypeError, "must be a tuple"),
        ({"cameras": {"wrist"}}, TypeError, "must be a tuple"),
        ({"cameras": ("wrist", "wrist")}, ValueError, "names a camera twice"),
        ({"cameras": ("",)}, ValueError, "camera name must not be empty"),
    ],
)
def test_bad_values_are_refused(kwargs: dict[str, Any], error: type[Exception], match: str) -> None:
    values: dict[str, Any] = {"name": "arm", "cameras": ("wrist",), **kwargs}

    with pytest.raises(error, match=match):
        Embodiment(**values)


def test_droid_proprio_is_seven_joints_and_a_gripper() -> None:
    assert [field.name for field in dataclasses.fields(DroidProprio)] == [
        "joint_position",
        "gripper",
    ]


def test_a_droid_policy_refuses_a_state_with_six_joints() -> None:
    state = {"joint_position": [0.0] * 6, "gripper": 0.0}

    with pytest.raises(ContractError, match="length 6 < min_length"):
        ModelContract.of(DroidPolicy).validate("observe", {"capture_time_us": 1, **state})


def test_a_policy_adds_to_the_droid_state_with_a_subclass() -> None:
    class WithVelocity(DroidProprio):
        joint_velocity: list[float] = RobotField(unit="rad/s", length=7)

    names = [field.name for field in dataclasses.fields(WithVelocity)]
    assert names == ["joint_position", "gripper", "joint_velocity"]


def test_droid_actions_are_eight_columns_at_15_hz() -> None:
    assert DroidActions.column_count() == 8
    assert DroidActions.period_ms == pytest.approx(1000 / 15)


def test_a_policy_uses_droid_actions_with_its_own_horizon() -> None:
    assert DroidPolicy.__robot_actions__ is DroidActions
    assert DroidPolicy.__robot_actions_message__.__robot_horizon__ == 15
    chunk = DroidActions(joint_position=np.zeros((15, 7)), gripper=np.ones(15))

    assert chunk.names is not None
    assert chunk.names[-1] == "gripper"
    assert chunk.rows == 15


def test_a_joint_range_added_by_a_subclass_keeps_the_droid_layout() -> None:
    class MyActions(DroidActions):
        joint_position: Columns = RobotField(unit="rad", mode="absolute", length=7, ge=-3.0, le=3.0)

    assert (
        MyActions.schema_extras()["x-reactor-columns"]
        == (DroidActions.schema_extras()["x-reactor-columns"])
    )
