"""Every observation and every ``actions`` names its episode, and clients hear each boundary.

The life cycle is driven as a client drives it, with ``start_episode``,
``end_episode`` and ``reset`` through the contract, and by connections and the
session ending. Captures go in as the camera reader and ``observe`` hand them
over, steps run one at a time with ``_policy_step()``, and every message the
app broadcasts is recorded.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import Actions, Episode, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.messages import ActionsMessage, EpisodeEnded, EpisodeStarted
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.apps.robot.status import RobotStatus
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.app.outcome import StepOutcome
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import Output

ARM = ConnId(3001)
VIEWER = ConnId(3002)


class OneCamera(MediaInput):
    scene: Video


class EpisodePolicy(ReactorRobotApp):
    """Records the observations it is handed and returns a one-row chunk."""

    media: OneCamera

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Observation] = []

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return Actions([[float(input.step)]], dt_ms=10.0)


class ImplicitPolicy(EpisodePolicy):
    episodes = "implicit"


class EndingPolicy(EpisodePolicy):
    """A process_output() that ends the episode its step ran in, before the actions leave."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        await self._finish_episode("end_episode")
        return await super().process_output(outcome)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (EpisodePolicy, ImplicitPolicy, EndingPolicy):
        register_model(cls)


def _ready[T: ReactorApp](app: T) -> tuple[T, list[ModelMessage]]:
    sent: list[ModelMessage] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda conn, message, request: None,
        media=lambda chunk: None,
        step=lambda step: None,
    )
    return app, sent


async def _live(app: ReactorRobotApp, *conns: ConnId) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    for total, conn in enumerate(conns, start=1):
        await app._dispatch_reactor_event(ClientConnected(conn, total))
    await _send(app, ARM, "join", role=ROBOT)


async def _send(app: ReactorApp, conn: ConnId, name: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, "r"))


def _capture(app: ReactorRobotApp, stamp: int) -> None:
    frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
    app._take_frame("scene", frame, None)
    app._observe(capture_time_us=stamp, state={"t": stamp})


async def _step(app: ReactorRobotApp, stamp: int) -> bool:
    _capture(app, stamp)
    return await app._policy_step(PolicyPacer(None))


def _of[M: ModelMessage](sent: list[ModelMessage], kind: type[M]) -> list[M]:
    return [message for message in sent if isinstance(message, kind)]


def _boundaries(sent: list[ModelMessage]) -> list[tuple[str, int]]:
    return [
        (message.name, message.episode_id)
        for message in sent
        if isinstance(message, EpisodeStarted | EpisodeEnded)
    ]


# -- the episode on the observation and on the actions --------------------------------


async def test_each_observation_and_actions_names_its_episode_and_step_in_it() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM)

    await _send(app, ARM, "start_episode")
    assert await _step(app, 1_000)
    assert await _step(app, 2_000)
    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    assert await _step(app, 3_000)

    assert [obs.episode for obs in app.seen] == [Episode(1), Episode(1), Episode(2)]
    actions = _of(sent, ActionsMessage)
    assert [(a.step, a.episode_id, a.episode_step) for a in actions] == [
        (0, 1, 0),
        (1, 1, 1),
        (2, 2, 0),
    ]
    assert actions[0].to_wire_format()["data"]["episode_id"] == 1


async def test_implicit_the_first_observation_names_the_episode_it_starts() -> None:
    app, sent = _ready(ImplicitPolicy())
    await _live(app, ARM)

    assert await _step(app, 1_000)
    await _send(app, ARM, "end_episode")
    assert await _step(app, 2_000)

    assert [obs.episode for obs in app.seen] == [Episode(1), Episode(2)]
    assert [(a.episode_id, a.episode_step) for a in _of(sent, ActionsMessage)] == [
        (1, 0),
        (2, 0),
    ]


async def test_an_observation_built_outside_an_episode_names_none() -> None:
    app, _ = _ready(EpisodePolicy())
    await _live(app, ARM)
    _capture(app, 1_000)

    obs = await app.process_input()

    assert isinstance(obs, Observation)
    assert obs.episode is None


# -- no chunk of an ended episode leaves -------------------------------------------------


async def test_no_actions_leave_once_the_episode_ended() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    assert await _step(app, 1_000)

    await _send(app, ARM, "end_episode")

    assert not await _step(app, 2_000)
    assert [a.episode_id for a in _of(sent, ActionsMessage)] == [1]
    assert isinstance([m for m in sent if not isinstance(m, RobotStatus)][-1], EpisodeEnded)


async def test_a_chunk_whose_episode_ends_before_it_leaves_is_never_sent() -> None:
    app, sent = _ready(EndingPolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")

    assert await _step(app, 1_000)

    assert len(app.seen) == 1
    assert _of(sent, ActionsMessage) == []
    assert app.episode_phase() == "ended"


# -- the boundaries every client hears ---------------------------------------------------


async def test_every_boundary_is_broadcast_with_its_reason_steps_and_duration() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM)

    await _send(app, ARM, "start_episode")
    for n in range(3):
        assert await _step(app, 1_000 * (n + 1))
    await _send(app, ARM, "end_episode", outcome="success", reason="in the bin")
    await _send(app, ARM, "start_episode")
    await _send(app, ARM, "reset")

    assert _boundaries(sent) == [
        ("episode_started", 1),
        ("episode_ended", 1),
        ("episode_started", 2),
        ("episode_ended", 2),
    ]
    first, second = _of(sent, EpisodeEnded)
    assert (first.outcome, first.ended_by, first.steps) == ("success", "end_episode", 3)
    assert (second.outcome, second.ended_by, second.steps) == ("aborted", "reset", 0)
    assert first.duration_ms >= 0.0
    assert second.duration_ms >= 0.0
    assert first.to_wire_format() == {
        "type": "episode_ended",
        "data": {
            "episode_id": 1,
            "outcome": "success",
            "ended_by": "end_episode",
            "reason": "in the bin",
            "steps": 3,
            "duration_ms": first.duration_ms,
        },
    }


async def test_episode_started_goes_out_before_the_episodes_first_actions() -> None:
    app, sent = _ready(ImplicitPolicy())
    await _live(app, ARM)

    assert await _step(app, 1_000)

    kinds = [m.name for m in sent if isinstance(m, EpisodeStarted | ActionsMessage)]
    assert kinds == ["episode_started", "actions"]


async def test_refused_commands_broadcast_no_boundary() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM)

    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "reset")
    await _send(app, ARM, "start_episode")
    await _send(app, ARM, "start_episode")

    assert _boundaries(sent) == [("episode_started", 1)]


async def test_the_robot_leaving_broadcasts_robot_left_to_who_stays() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM, VIEWER)
    await _send(app, VIEWER, "join", role=OPERATOR)
    await _send(app, ARM, "start_episode")
    assert await _step(app, 1_000)

    await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))

    ended = _of(sent, EpisodeEnded)
    assert [(e.episode_id, e.outcome, e.ended_by, e.steps) for e in ended] == [
        (1, "aborted", "robot_left", 1)
    ]


async def test_the_session_ending_broadcasts_the_end_of_its_running_episode() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))

    assert [(e.episode_id, e.outcome, e.ended_by) for e in _of(sent, EpisodeEnded)] == [
        (1, "aborted", "session_ended")
    ]


async def test_a_new_session_numbers_its_episodes_from_one_again() -> None:
    app, sent = _ready(EpisodePolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))

    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    assert await _step(app, 1_000)

    assert _boundaries(sent) == [
        ("episode_started", 1),
        ("episode_ended", 1),
        ("episode_started", 1),
    ]
    assert [(a.episode_id, a.episode_step) for a in _of(sent, ActionsMessage)] == [(1, 0)]


async def test_start_episode_answers_its_sender_with_the_episode_it_started() -> None:
    app, sent = _ready(EpisodePolicy())
    replies: list[tuple[ConnId, Any, Any]] = []
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda conn, message, request: replies.append((conn, message, request)),
        media=lambda chunk: None,
        step=lambda step: None,
    )
    await _live(app, ARM, VIEWER)
    await _send(app, VIEWER, "join", role=OPERATOR)
    await _send(app, ARM, "start_episode")
    await _send(app, ARM, "end_episode")
    replies.clear()

    await _send(app, VIEWER, "start_episode")

    [(conn, reply, request_id)] = [r for r in replies if isinstance(r[1], EpisodeStarted)]
    assert (conn, request_id) == (VIEWER, "r")
    assert reply.episode_id == 2
    assert _of(sent, EpisodeStarted)[-1] == reply
