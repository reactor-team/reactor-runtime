"""A policy declares its actions as an ActionChunk type, and the schema shows the columns."""

from __future__ import annotations

import asyncio
import pickle
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import (
    ActionChunk,
    Actions,
    Column,
    Columns,
    Observation,
    ReactorRobotApp,
    RobotField,
)
from reactor_runtime.apps.robot.messages import INVALID_ACTIONS, ActionsFailed, ActionsMessage
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.model.contract import ModelContract

CONN = ConnId(7)


class ArmActions(ActionChunk, period_ms=50.0):
    joint_position: Columns = RobotField(unit="rad", mode="absolute", length=3)
    gripper: Column = RobotField(unit="fraction", mode="absolute", ge=0.0, le=1.0)


class NamedJoints(ActionChunk, period_ms=50.0):
    joint_position: Columns = RobotField(items=("shoulder", "elbow"))


class ArmWithBase(ArmActions):
    base_velocity: Columns = RobotField(unit="m/s", length=2)


def _arm(rows: int = 4, gripper: float = 0.5) -> ArmActions:
    return ArmActions(
        joint_position=np.arange(rows * 3, dtype=float).reshape(rows, 3),
        gripper=np.full(rows, gripper),
    )


class TestDeclaration:
    def test_the_fields_lay_out_the_columns_in_order(self) -> None:
        groups = ArmActions.groups()

        assert [(group.name, group.start, group.stop) for group in groups] == [
            ("joint_position", 0, 3),
            ("gripper", 3, 4),
        ]
        assert ArmActions.column_count() == 4

    def test_a_subclass_appends_its_fields(self) -> None:
        assert [group.name for group in ArmWithBase.groups()] == [
            "joint_position",
            "gripper",
            "base_velocity",
        ]
        assert ArmWithBase.period_ms == 50.0

    def test_a_field_declared_again_keeps_its_place(self) -> None:
        class Limited(ArmActions):
            joint_position: Columns = RobotField(unit="rad", mode="absolute", length=3, ge=-1.0)

        assert [(group.name, group.start, group.stop) for group in Limited.groups()] == [
            ("joint_position", 0, 3),
            ("gripper", 3, 4),
        ]
        assert Limited.schema_extras()["x-reactor-columns"] == [
            "joint_position.0",
            "joint_position.1",
            "joint_position.2",
            "gripper",
        ]
        assert Limited.groups()[0].info.ge == -1.0

    @pytest.mark.parametrize(
        ("body", "match"),
        [
            ({"__annotations__": {"x": float}, "x": RobotField()}, "a Column or Columns"),
            ({"__annotations__": {"x": Columns}, "x": RobotField()}, "needs a length"),
            ({"__annotations__": {"x": Column}, "x": RobotField(length=2)}, "one value per row"),
            ({"__annotations__": {"x": Column}, "x": RobotField(1.0)}, "has no default"),
            ({"__annotations__": {"rows": Column}, "rows": RobotField()}, "cannot be named"),
        ],
    )
    def test_a_bad_field_fails_when_the_class_is_defined(
        self, body: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(TypeError, match=match):
            type("Bad", (ActionChunk,), body, period_ms=10.0)

    def test_a_bad_period_fails(self) -> None:
        with pytest.raises(ValueError, match="period_ms"):
            type("Bad", (ActionChunk,), {}, period_ms=0)


class TestChunk:
    def test_a_chunk_is_actions_with_named_columns_and_the_period(self) -> None:
        chunk = _arm()

        assert isinstance(chunk, Actions)
        assert (chunk.rows, chunk.columns) == (4, 4)
        assert chunk.dt_ms == 50.0
        assert chunk.names == (
            "joint_position.0",
            "joint_position.1",
            "joint_position.2",
            "gripper",
        )

    def test_item_names_name_the_columns(self) -> None:
        chunk = NamedJoints(joint_position=[[0.0, 1.0]])

        assert chunk.names == ("joint_position.shoulder", "joint_position.elbow")

    def test_each_field_reads_back_as_its_block(self) -> None:
        chunk = _arm()

        assert chunk.joint_position.shape == (4, 3)
        assert chunk.gripper.shape == (4,)
        assert np.array_equal(chunk.joint_position, np.arange(12, dtype=float).reshape(4, 3))
        assert not chunk.gripper.flags.writeable

    def test_a_float_field_takes_a_column_block_too(self) -> None:
        chunk = ArmActions(joint_position=np.zeros((4, 3)), gripper=np.zeros((4, 1)))

        assert chunk.gripper.shape == (4,)

    @pytest.mark.parametrize(
        ("blocks", "error", "match"),
        [
            (
                {"joint_position": np.zeros((4, 2)), "gripper": np.zeros(4)},
                ValueError,
                r"\(rows, 3\)",
            ),
            ({"joint_position": np.zeros((3, 3)), "gripper": np.zeros(4)}, ValueError, "rows"),
            (
                {"joint_position": np.zeros((4, 3)), "gripper": np.full(4, 2.0)},
                ValueError,
                "above 1.0",
            ),
            ({"joint_position": np.zeros((4, 3))}, TypeError, "missing the 'gripper' block"),
            (
                {"joint_position": np.zeros((4, 3)), "gripper": np.zeros(4), "x": 1},
                TypeError,
                "no field 'x'",
            ),
            (
                {"joint_position": [["a"] * 3] * 4, "gripper": np.zeros(4)},
                TypeError,
                "numbers only",
            ),
        ],
    )
    def test_a_bad_block_is_refused(
        self, blocks: dict[str, Any], error: type[Exception], match: str
    ) -> None:
        with pytest.raises(error, match=match):
            ArmActions(**blocks)

    def test_a_chunk_without_a_period_cannot_be_built(self) -> None:
        class NoPeriod(ActionChunk):
            gripper: Column = RobotField()

        with pytest.raises(ValueError, match="no period_ms"):
            NoPeriod(gripper=[0.0])

    def test_a_chunk_pickles_as_its_type(self) -> None:
        chunk = ArmActions(
            joint_position=np.zeros((4, 3)), gripper=np.zeros(4), extra={"note": "x"}
        )

        copy = pickle.loads(pickle.dumps(chunk))

        assert type(copy) is ArmActions
        assert np.array_equal(copy.chunk, chunk.chunk)
        assert dict(copy.extra) == {"note": "x"}


class OneCamera(MediaInput):
    scene: Video


class ArmPolicy(ReactorRobotApp):
    episodes = "implicit"
    media: OneCamera
    actions: ArmActions
    horizon = 4
    returns = "chunk"

    def generate(self, input: Observation, /) -> Actions:
        if self.returns == "untyped":
            return Actions([[0.0]], dt_ms=10.0)
        if self.returns == "subclass":
            return ArmWithBase(
                joint_position=np.zeros((4, 3)), gripper=np.zeros(4), base_velocity=np.zeros((4, 2))
            )
        if self.returns == "short":
            return _arm(rows=2)
        return _arm()


class LongerPolicy(ArmPolicy):
    horizon = 8


def _schemas() -> dict[str, Any]:
    return ModelContract.of(ArmPolicy).render_schema().to_openapi()["components"]["schemas"]


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None,
    register_model: Callable[[type], None],
    register: Callable[..., None],
) -> None:
    register_model(ArmPolicy)
    register_model(LongerPolicy)
    # The policy's actions message registers when the class is defined, at import.
    register(ArmPolicy.__robot_actions_message__)


class TestPolicy:
    def test_the_actions_annotation_must_name_a_chunk_type(self) -> None:
        with pytest.raises(TypeError, match="must be annotated with an ActionChunk subclass"):

            class Wrong(ReactorRobotApp):
                media: OneCamera
                actions: Actions

    def test_the_actions_message_shows_the_column_layout(self) -> None:
        chunk = _schemas()["ArmActionsMessage"]["properties"]["chunk"]

        assert (chunk["minItems"], chunk["maxItems"]) == (4, 4)
        assert (chunk["items"]["minItems"], chunk["items"]["maxItems"]) == (4, 4)
        assert chunk["x-reactor-period-ms"] == 50.0
        assert chunk["x-reactor-horizon"] == 4
        assert chunk["x-reactor-columns"] == [
            "joint_position.0",
            "joint_position.1",
            "joint_position.2",
            "gripper",
        ]
        gripper = chunk["x-reactor-groups"][1]
        assert gripper["name"] == "gripper"
        assert (gripper["start"], gripper["stop"]) == (3, 4)
        assert (gripper["minimum"], gripper["maximum"]) == (0.0, 1.0)
        assert gripper["x-reactor-mode"] == "absolute"

    def test_a_subclass_with_another_horizon_gets_its_own_message(self) -> None:
        message = LongerPolicy.__robot_actions_message__

        assert message is not ArmPolicy.__robot_actions_message__
        assert message.__robot_horizon__ == 8

    def test_a_bad_horizon_fails_when_the_class_is_defined(self) -> None:
        with pytest.raises(TypeError, match="horizon must be None or an int of at least 1"):

            class Bad(ReactorRobotApp):
                media: OneCamera
                horizon = 0

    def test_the_policy_message_keeps_the_actions_name(self) -> None:
        message = ArmPolicy.__robot_actions_message__

        assert issubclass(message, ActionsMessage)
        assert message.name == "actions"


def _ready(app: ArmPolicy) -> list[ModelMessage]:
    sent: list[ModelMessage] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda *args: None,
        media=lambda chunk: None,
        step=lambda step: None,
    )
    return sent


@asynccontextmanager
async def _running(app: ArmPolicy) -> AsyncIterator[None]:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))
    app._join(role=ROBOT, client=ClientInfo(id=CONN, joined_at=0.0))
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _capture(app: ArmPolicy) -> None:
    frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=1_000)
    app._input_buffers["scene"].push(frame, CONN, app._sessions_started)
    app._observe(capture_time_us=1_000, state={})


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


class TestDelivery:
    async def test_a_chunk_goes_out_in_the_policy_actions_message(self) -> None:
        app = ArmPolicy()
        sent = _ready(app)

        async with _running(app):
            _capture(app)
            await _until(lambda: any(isinstance(message, ActionsMessage) for message in sent))

        message = next(message for message in sent if isinstance(message, ActionsMessage))
        assert type(message) is ArmPolicy.__robot_actions_message__
        assert message.names == [
            "joint_position.0",
            "joint_position.1",
            "joint_position.2",
            "gripper",
        ]
        assert message.dt_ms == 50.0
        assert len(message.chunk) == 4

    @pytest.mark.parametrize(
        ("returns", "reason"),
        [
            ("untyped", "declares actions: ArmActions"),
            ("subclass", "returned ArmWithBase, but ArmPolicy declares actions: ArmActions"),
            ("short", "a chunk of 2 rows, but ArmPolicy.horizon is 4"),
        ],
    )
    async def test_actions_that_break_the_declarations_fail_the_step(
        self, returns: str, reason: str
    ) -> None:
        app = ArmPolicy()
        app.returns = returns
        sent = _ready(app)

        async with _running(app):
            _capture(app)
            await _until(lambda: any(isinstance(message, ActionsFailed) for message in sent))

        failed = next(message for message in sent if isinstance(message, ActionsFailed))
        assert failed.code == INVALID_ACTIONS
        assert reason not in failed.reason
        assert not any(isinstance(message, ActionsMessage) for message in sent)
