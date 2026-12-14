"""A robot may send its embodiment with ``join``, and the policy refuses one it is not built for.

The commands go through the contract as a client's would, then to the app's
command dispatch; the replies are what the connection would read back.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from reactor_runtime import ApplicationError, MediaInput, Video
from reactor_runtime.apps.robot import DROID, ReactorRobotApp
from reactor_runtime.apps.robot.roles import EMBODIMENT_MISMATCH, ROBOT, Joined
from reactor_runtime.codes import INVALID_COMMAND
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import CommandFailure, ConnId
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)


class DroidCameras(MediaInput):
    wrist: Video
    exterior_1: Video


class Droid(ReactorRobotApp):
    """A DROID policy that uses the wrist camera and the first exterior one."""

    media: DroidCameras
    embodiment = DROID

    async def process_input(self) -> None:
        raise ApplicationError("no observation")


class AnyRobot(ReactorRobotApp):
    """A policy that declares no embodiment."""

    media: DroidCameras

    async def process_input(self) -> None:
        raise ApplicationError("no observation")


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Droid)
    register_model(AnyRobot)


async def _join(app: ReactorRobotApp, **data: Any) -> Any:
    replies: list[Any] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: replies.append(message),
        media=lambda chunk: None,
        step=lambda step: None,
    )
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    command = ModelContract.of(type(app)).validate("join", {"role": ROBOT, **data})
    await app._dispatch_command(CommandEnvelope(command, ARM, "j"))
    return replies[0]


async def test_a_robot_of_the_policy_embodiment_joins() -> None:
    app = Droid()

    reply = await _join(
        app, embodiment={"name": "droid", "cameras": ["wrist", "exterior_1", "exterior_2"]}
    )

    assert isinstance(reply, Joined)
    assert app._roles == {ARM: ROBOT}


@pytest.mark.parametrize("embodiment", [{"name": "droid"}, {"name": "droid", "cameras": None}])
async def test_a_robot_that_names_no_cameras_joins_on_its_name(embodiment: Any) -> None:
    reply = await _join(Droid(), embodiment=embodiment)

    assert isinstance(reply, Joined)


async def test_a_robot_of_another_embodiment_is_refused_naming_both() -> None:
    app = Droid()

    reply = await _join(app, embodiment={"name": "franka", "cameras": ["wrist"]})

    assert isinstance(reply, CommandFailure)
    assert reply.code == EMBODIMENT_MISMATCH
    assert "'franka'" in reply.message
    assert "'droid'" in reply.message
    assert app._roles == {}


async def test_a_robot_without_a_camera_the_policy_uses_is_refused() -> None:
    app = Droid()

    reply = await _join(app, embodiment={"name": "droid", "cameras": ["wrist", "exterior_2"]})

    assert isinstance(reply, CommandFailure)
    assert reply.code == EMBODIMENT_MISMATCH
    assert "'exterior_1'" in reply.message
    assert app._roles == {}


async def test_a_robot_that_sends_no_embodiment_joins_a_policy_that_has_one() -> None:
    reply = await _join(Droid())

    assert isinstance(reply, Joined)


async def test_a_policy_without_an_embodiment_takes_any_robot() -> None:
    reply = await _join(AnyRobot(), embodiment={"name": "franka", "cameras": []})

    assert isinstance(reply, Joined)


@pytest.mark.parametrize(
    "embodiment",
    ["droid", {"cameras": ["wrist"]}, {"name": "droid", "cameras": "wrist"}],
)
async def test_a_malformed_embodiment_is_an_invalid_command(embodiment: Any) -> None:
    app = AnyRobot()

    reply = await _join(app, embodiment=embodiment)

    assert isinstance(reply, CommandFailure)
    assert reply.code == INVALID_COMMAND
    assert app._roles == {}
