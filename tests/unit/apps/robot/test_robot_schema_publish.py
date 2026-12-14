"""A ReactorRobotApp publishes its embodiment, state and actions as ``x-reactor.robot``."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import (
    DROID,
    Action,
    ActionSchema,
    ReactorRobotApp,
    StateSchema,
    StateValue,
)
from reactor_runtime.interface.model.contract import ModelContract


class DroidCameras(MediaInput):
    wrist: Video
    exterior_1: Video


@pytest.fixture(autouse=True)
def _isolated(isolate_interface_registries: None, register: Callable[..., None]) -> None:
    register(DroidCameras)


def _robot(model: type) -> object:
    return (
        ModelContract.of(model).render_schema(name="policy").to_openapi()["x-reactor"].get("robot")
    )


def test_the_cosmos_droid_example_renders_its_robot_section() -> None:
    class CosmosDroid(ReactorRobotApp):
        media: DroidCameras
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
                Action("joint_position", unit="rad", mode="absolute", limits=(-3.0, 3.0)),
                Action("gripper", unit="fraction", mode="absolute", open=0.0, closed=1.0),
            ],
        )

    joints = [f"j{n}" for n in range(1, 8)]
    assert _robot(CosmosDroid) == {
        "embodiment": {
            "name": "droid",
            "cameras": ["wrist", "exterior_1", "exterior_2"],
            "arms": 1,
            "arm_joints": 7,
            "gripper": "parallel",
        },
        "state": [
            {"name": "joint_position", "unit": "rad", "items": joints},
            {
                "name": "gripper",
                "unit": "fraction",
                "items": ["gripper"],
                "open": 0.0,
                "closed": 1.0,
            },
        ],
        "actions": {
            "period_ms": 66.7,
            "horizon": 15,
            "columns": 8,
            "groups": [
                {
                    "name": "joint_position",
                    "unit": "rad",
                    "mode": "absolute",
                    "items": joints,
                    "limits": [[-3.0, 3.0]] * 7,
                    "start": 0,
                    "stop": 7,
                },
                {
                    "name": "gripper",
                    "unit": "fraction",
                    "mode": "absolute",
                    "items": ["gripper"],
                    "open": 0.0,
                    "closed": 1.0,
                    "start": 7,
                    "stop": 8,
                },
            ],
        },
    }


def test_only_the_declared_parts_are_published() -> None:
    class Policy(ReactorRobotApp):
        media: DroidCameras
        action_schema = ActionSchema(
            period_ms=50,
            actions=[Action("gripper", unit="fraction", mode="delta")],
        )

    assert _robot(Policy) == {
        "actions": {
            "period_ms": 50.0,
            "columns": 1,
            "groups": [
                {
                    "name": "gripper",
                    "unit": "fraction",
                    "mode": "delta",
                    "items": ["gripper"],
                    "start": 0,
                    "stop": 1,
                }
            ],
        }
    }


def test_a_policy_that_declares_nothing_renders_no_robot_section() -> None:
    class Policy(ReactorRobotApp):
        media: DroidCameras

    schema = ModelContract.of(Policy).render_schema(name="policy")

    assert schema.robot is None
    assert list(schema.to_openapi()["x-reactor"]) == ["tracks"]


def test_a_model_that_is_not_a_robot_policy_renders_no_robot_section() -> None:
    class Plain(ReactorApp):
        media: DroidCameras

    schema = ModelContract.of(Plain).render_schema(name="plain")

    assert ModelContract.of(Plain).robot_schema is None
    assert schema.robot is None
    assert list(schema.to_openapi()["x-reactor"]) == ["tracks"]
