"""A policy declares the robot state it reads as a Proprio type, and observe takes that type."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import (
    DROID,
    Actions,
    Observation,
    Proprio,
    ReactorRobotApp,
    RobotField,
    RobotFieldInfo,
)
from reactor_runtime.core.values import InputFrame
from reactor_runtime.interface.model.contract import ContractError, ModelContract


class ArmProprio(Proprio):
    joint_position: list[float] = RobotField(unit="rad", length=7, ge=-3.0, le=3.0)
    gripper: float = RobotField(unit="fraction", ge=0.0, le=1.0, open=0.0, closed=1.0)


class ArmWithVelocity(ArmProprio):
    joint_velocity: list[float] = RobotField(unit="rad/s", length=7, default=None)


class Wrist(MediaInput):
    wrist: Video


class ArmPolicy(ReactorRobotApp):
    media: Wrist
    embodiment = DROID
    proprio: ArmProprio
    fps = 10
    sync_tolerance_ms = 0

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[0.0]], dt_ms=10.0)


class WindowPolicy(ArmPolicy):
    history = 3


class EmbodimentOnly(ReactorRobotApp):
    media: Wrist
    embodiment = DROID


class Untyped(ReactorRobotApp):
    media: Wrist


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for model in (ArmPolicy, WindowPolicy, EmbodimentOnly, Untyped):
        register_model(model)


def _state(**overrides: Any) -> dict[str, Any]:
    return {"joint_position": [0.0] * 7, "gripper": 0.5, **overrides}


def _state_schema(model: type) -> dict[str, Any]:
    document = ModelContract.of(model).render_schema().to_openapi()
    body = document["paths"]["/events/observe"]["post"]["requestBody"]
    return body["content"]["application/json"]["schema"]["properties"]["state"]


class TestDeclaration:
    def test_a_proprio_is_a_frozen_dataclass_with_keyword_fields(self) -> None:
        state = ArmProprio(joint_position=[0.0] * 7, gripper=0.5)

        assert dataclasses.is_dataclass(state)
        with pytest.raises(dataclasses.FrozenInstanceError):
            state.gripper = 1.0  # type: ignore[ty:invalid-assignment]  # the refusal under test

    def test_a_subclass_inherits_the_fields_and_adds_its_own(self) -> None:
        names = [field.name for field in dataclasses.fields(ArmWithVelocity)]

        assert names == ["joint_position", "gripper", "joint_velocity"]

    def test_a_field_with_an_underscore_is_refused(self) -> None:
        with pytest.raises(TypeError, match="starts with an underscore"):

            class Hidden(Proprio):
                _offset: float = 0.0

    def test_an_unsupported_type_is_refused(self) -> None:
        with pytest.raises(TypeError, match="Odd: unsupported field type"):

            class Odd(Proprio):
                value: complex

    def test_a_default_that_breaks_its_constraints_is_refused(self) -> None:
        with pytest.raises(TypeError, match="violates its own InputField constraints"):

            class Bad(Proprio):
                gripper: float = RobotField(0.5, ge=0.0, le=0.1)

    def test_the_policy_proprio_annotation_must_name_a_proprio(self) -> None:
        with pytest.raises(TypeError, match="must be annotated with a Proprio subclass"):

            class Wrong(ReactorRobotApp):
                media: Wrist
                proprio: dict

    def test_the_generated_observe_is_the_runtimes_own(self) -> None:
        assert ModelContract.of(ArmPolicy).commands["observe"].handler is ArmPolicy._observe


class TestRobotField:
    def test_items_set_the_length(self) -> None:
        info = RobotField(items=("a", "b"))

        assert isinstance(info, RobotFieldInfo)
        assert (info.min_length, info.max_length) == (2, 2)

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"items": ("a", "b"), "length": 3}, ValueError, "but length is 3"),
            ({"length": 0}, ValueError, "at least 1"),
            ({"items": "ab"}, TypeError, "single string"),
            ({"items": ("a", "a")}, ValueError, "twice"),
            ({"open": float("nan")}, ValueError, "finite"),
        ],
    )
    def test_bad_values_are_refused(
        self, kwargs: dict[str, Any], error: type[Exception], match: str
    ) -> None:
        with pytest.raises(error, match=match):
            RobotField(**kwargs)

    def test_only_set_attributes_become_schema_keys(self) -> None:
        info = RobotField(unit="rad", items=("j1", "j2"))

        assert info.schema_extras() == {"x-reactor-unit": "rad", "x-reactor-items": ["j1", "j2"]}


class TestObserveContract:
    def test_observe_takes_the_state_as_the_proprio_type(self) -> None:
        command = ModelContract.of(ArmPolicy).validate(
            "observe", {"capture_time_us": 1, "state": _state()}
        )

        assert vars(command)["state"] == ArmProprio(joint_position=[0.0] * 7, gripper=0.5)

    @pytest.mark.parametrize(
        ("state", "reason"),
        [
            (_state(joint_position=[0.0] * 6), "joint_position: length 6 < min_length(7)"),
            (_state(joint_position=[4.0] * 7), "joint_position: [0]: 4.0 > le(3.0)"),
            (_state(gripper=2.0), "gripper: 2.0 > le(1.0)"),
            ({"joint_position": [0.0] * 7}, "missing required field 'gripper'"),
            (_state(extra=1), "unexpected field 'extra'"),
        ],
    )
    def test_a_state_that_breaks_the_type_is_refused(
        self, state: dict[str, Any], reason: str
    ) -> None:
        with pytest.raises(ContractError) as excinfo:
            ModelContract.of(ArmPolicy).validate("observe", {"capture_time_us": 1, "state": state})

        assert excinfo.value.field == "state"
        assert excinfo.value.reason == reason

    def test_a_policy_without_a_proprio_takes_any_object(self) -> None:
        command = ModelContract.of(Untyped).validate(
            "observe", {"capture_time_us": 1, "state": {"anything": [1, 2]}}
        )

        assert vars(command)["state"] == {"anything": [1, 2]}


class TestSchema:
    def test_the_state_shows_the_fields_their_constraints_and_robot_metadata(self) -> None:
        state = _state_schema(ArmPolicy)

        assert state["required"] == ["joint_position", "gripper"]
        assert state["additionalProperties"] is False
        joints = state["properties"]["joint_position"]
        assert (joints["minItems"], joints["maxItems"]) == (7, 7)
        assert (joints["items"]["minimum"], joints["items"]["maximum"]) == (-3.0, 3.0)
        assert joints["x-reactor-unit"] == "rad"
        gripper = state["properties"]["gripper"]
        assert (gripper["x-reactor-open"], gripper["x-reactor-closed"]) == (0.0, 1.0)

    def test_the_state_names_the_embodiment(self) -> None:
        assert _state_schema(ArmPolicy)["x-reactor-embodiment"] == "droid"

    def test_an_embodiment_without_a_proprio_is_named_on_an_untyped_state(self) -> None:
        state = _state_schema(EmbodimentOnly)

        assert state["x-reactor-embodiment"] == "droid"
        assert state["type"] == "object"
        assert "properties" not in state

    def test_a_policy_with_neither_keeps_the_built_in_observe(self) -> None:
        assert "x-reactor-embodiment" not in _state_schema(Untyped)
        assert (
            ModelContract.of(Untyped).commands["observe"].handler
            is (ReactorRobotApp.__dict__["_observe"])
        )


def _frame(stamp: int) -> InputFrame:
    return InputFrame(data=np.zeros((4, 6, 3), dtype=np.uint8), capture_time_us=stamp)


async def _observation(app: ReactorRobotApp, stamp: int, state: Any) -> Observation:
    app._take_frame("wrist", _frame(stamp), None)
    app._observe(capture_time_us=stamp, state=state)
    obs = await app.process_input()
    assert isinstance(obs, Observation)
    return obs


class TestObservation:
    async def test_obs_proprio_is_the_declared_type(self) -> None:
        app = ArmPolicy()
        app._on_loop_ready()

        obs = await _observation(app, 1_000, ArmProprio(joint_position=[0.1] * 7, gripper=0.2))

        assert obs.proprio == ArmProprio(joint_position=[0.1] * 7, gripper=0.2)
        assert obs.state == {"joint_position": [0.1] * 7, "gripper": 0.2}

    async def test_with_history_obs_proprio_holds_each_field_over_the_window(self) -> None:
        app = WindowPolicy()
        app._on_loop_ready()

        for index, stamp in enumerate((0, 100_000, 200_000)):
            obs = await _observation(
                app, stamp, ArmProprio(joint_position=[float(index)] * 7, gripper=index / 10)
            )

        window = ArmProprio.window()
        assert isinstance(obs.proprio, window)
        assert obs.proprio.gripper == [0.0, 0.1, 0.2]
        assert obs.proprio.joint_position[-1] == [2.0] * 7

    async def test_without_a_proprio_obs_proprio_is_none(self) -> None:
        app = Untyped()
        app._on_loop_ready()

        obs = await _observation(app, 1_000, {"joints": [1.0]})

        assert obs.proprio is None
        assert obs.state == {"joints": [1.0]}
