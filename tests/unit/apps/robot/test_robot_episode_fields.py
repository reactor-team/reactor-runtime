"""start_episode carries a task, a seed and metadata, and end_episode may abort.

The life cycle is driven as a client drives it, through the contract; the
policy's hooks, the observations it is handed and every message the app
sends are recorded.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import (
    Actions,
    Episode,
    Observation,
    ReactorRobotApp,
    episode_ended,
    episode_started,
)
from reactor_runtime.apps.robot.episodes import (
    INVALID_EPISODE,
    NO_EPISODE,
    RESULTS,
    EpisodeResult,
)
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.messages import EpisodeEnded, EpisodeStarted
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import CommandFailure, ConnId, InputFrame
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(5001)


class OneCamera(MediaInput):
    scene: Video


class FieldsPolicy(ReactorRobotApp):
    """Records the episodes its hooks hear and the observations it is handed."""

    media: OneCamera

    def __init__(self) -> None:
        super().__init__()
        self.heard: list[tuple[str, Episode]] = []
        self.seen: list[Observation] = []

    @episode_started
    def begin(self, episode: Episode) -> None:
        self.heard.append(("started", episode))

    @episode_ended
    def finish(self, episode: Episode) -> None:
        self.heard.append(("ended", episode))

    def generate(self, input: Observation, /) -> Actions:
        self.seen.append(input)
        return Actions([[0.0]], dt_ms=10.0)


class ImplicitFieldsPolicy(FieldsPolicy):
    episodes = "implicit"


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (FieldsPolicy, ImplicitFieldsPolicy):
        register_model(cls)


class Wire:
    """What the app broadcasts and the replies addressed to the client."""

    def __init__(self) -> None:
        self.sent: list[ModelMessage] = []
        self.replies: list[Any] = []

    def failures(self) -> list[str]:
        return [reply.code for reply in self.replies if isinstance(reply, CommandFailure)]

    def of[M: ModelMessage](self, kind: type[M]) -> list[M]:
        return [message for message in self.sent if isinstance(message, kind)]


async def _live[T: ReactorRobotApp](app: T) -> tuple[T, Wire]:
    wire = Wire()
    app._on_loop_ready()
    app.bind_output(
        broadcast=wire.sent.append,
        addressed=lambda conn, message, request: wire.replies.append(message),
        media=lambda chunk: None,
        step=lambda step: None,
    )
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await _send(app, "join", role=ROBOT)
    return app, wire


async def _send(app: ReactorApp, name: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, ARM, "r"))


async def _step(app: ReactorRobotApp, stamp: int) -> bool:
    frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)
    app._take_frame("scene", frame, None)
    app._observe(capture_time_us=stamp, state={"t": stamp})
    return await app._policy_step(PolicyPacer(None))


# -- start_episode ---------------------------------------------------------------------


async def test_the_episode_keeps_what_start_episode_gave_and_its_hooks_hear_it() -> None:
    app, _ = await _live(FieldsPolicy())

    await _send(app, "start_episode", task="pick the cube", seed=7, metadata={"operator": "ana"})
    await _send(app, "end_episode")

    started = Episode(1, task="pick the cube", seed=7, metadata={"operator": "ana"})
    ended = Episode(
        1,
        result="aborted",
        reason="end_episode",
        task="pick the cube",
        seed=7,
        metadata={"operator": "ana"},
    )
    assert app.heard == [("started", started), ("ended", ended)]


async def test_every_observation_of_the_episode_has_its_task() -> None:
    app, _ = await _live(FieldsPolicy())
    await _send(app, "start_episode", task="pick the cube")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)
    await _send(app, "end_episode")
    await _send(app, "start_episode")
    assert await _step(app, 3_000)

    assert [obs.task for obs in app.seen] == ["pick the cube", "pick the cube", None]
    assert app.seen[0].episode == Episode(1, task="pick the cube")


async def test_episode_started_carries_the_task_seed_and_metadata() -> None:
    app, wire = await _live(FieldsPolicy())

    await _send(app, "start_episode", task="stack", seed=3, metadata={"try": 2})
    await _send(app, "end_episode")
    await _send(app, "start_episode")

    first, second = wire.of(EpisodeStarted)
    assert first.to_wire_format() == {
        "type": "episode_started",
        "data": {"episode_id": 1, "task": "stack", "seed": 3, "metadata": {"try": 2}},
    }
    assert second.to_wire_format()["data"] == {
        "episode_id": 2,
        "task": None,
        "seed": None,
        "metadata": {},
    }


async def test_a_whole_number_seed_sent_as_a_float_is_an_integer() -> None:
    app, _ = await _live(FieldsPolicy())

    await _send(app, "start_episode", seed=7.0)

    [(_, episode)] = app.heard
    assert episode.seed == 7
    assert isinstance(episode.seed, int)


async def test_an_episode_started_by_an_observation_has_no_task() -> None:
    app, wire = await _live(ImplicitFieldsPolicy())

    assert await _step(app, 1_000)

    assert app.seen[0].task is None
    assert app.heard == [("started", Episode(1))]
    assert wire.of(EpisodeStarted)[0].metadata == {}


async def test_the_episode_metadata_is_read_only() -> None:
    app, _ = await _live(FieldsPolicy())
    await _send(app, "start_episode", metadata={"try": 2})

    [(_, episode)] = app.heard

    metadata: Any = episode.metadata
    with pytest.raises(TypeError):
        metadata["try"] = 3


async def test_nested_metadata_is_read_only_and_reaches_every_consumer_as_sent() -> None:
    app, wire = await _live(FieldsPolicy())
    sent = {"arm": {"joints": [1, 2]}, "tags": ["a"]}
    await _send(app, "start_episode", metadata=sent)

    [(_, episode)] = app.heard
    nested: Any = episode.metadata["arm"]
    with pytest.raises(TypeError):
        nested["joints"] = []
    assert episode.metadata["arm"]["joints"] == (1, 2)
    assert wire.of(EpisodeStarted)[0].to_wire_format()["data"]["metadata"] == sent


def test_an_episode_with_nested_metadata_survives_a_pickle_round_trip() -> None:
    episode = Episode(
        3,
        result="failure",
        reason="end_episode",
        detail="dropped the cube",
        task="pick the cube",
        seed=7,
        metadata={"arm": {"joints": [1, 2]}, "tags": ["a"]},
    )

    copy = pickle.loads(pickle.dumps(episode))

    assert copy == episode
    assert copy.metadata["arm"]["joints"] == (1, 2)
    nested: Any = copy.metadata["arm"]
    with pytest.raises(TypeError):
        nested["joints"] = []


@pytest.mark.parametrize(
    "fields",
    [
        {"task": 5},
        {"seed": "seven"},
        {"seed": 7.5},
        {"seed": True},
        {"metadata": ["a"]},
        {"metadata": "a"},
    ],
)
async def test_a_malformed_field_is_refused_and_no_episode_starts(fields: dict[str, Any]) -> None:
    app, wire = await _live(FieldsPolicy())

    await _send(app, "start_episode", **fields)

    assert wire.failures() == [INVALID_EPISODE]
    assert app.episode_phase() == "idle"
    assert app.heard == []
    assert wire.of(EpisodeStarted) == []


# -- end_episode -----------------------------------------------------------------------


@pytest.mark.parametrize("result", RESULTS)
async def test_end_episode_ends_with_the_result_and_detail_it_declares(
    result: EpisodeResult,
) -> None:
    app, wire = await _live(FieldsPolicy())
    await _send(app, "start_episode", task="stack")

    await _send(app, "end_episode", result=result, detail="looked at it")

    # A success has no reason; any other result names what ended the episode.
    reason = None if result == "success" else "end_episode"
    [ended] = wire.of(EpisodeEnded)
    assert (ended.result, ended.reason, ended.detail) == (result, reason, "looked at it")
    assert app.heard[-1] == (
        "ended",
        Episode(1, result=result, reason=reason, detail="looked at it", task="stack"),
    )
    assert app.episode_phase() == "ended"


async def test_end_episode_with_no_result_is_aborted() -> None:
    app, wire = await _live(FieldsPolicy())
    await _send(app, "start_episode")

    await _send(app, "end_episode")

    [ended] = wire.of(EpisodeEnded)
    assert (ended.result, ended.reason, ended.detail) == ("aborted", "end_episode", None)


async def test_every_other_end_is_aborted_with_what_ended_it() -> None:
    app, wire = await _live(FieldsPolicy())
    await _send(app, "start_episode")
    await _send(app, "reset")

    [ended] = wire.of(EpisodeEnded)
    assert (ended.result, ended.reason) == ("aborted", "reset")


@pytest.mark.parametrize(
    "fields",
    [
        {"result": "won"},
        {"result": True},
        {"detail": 5},
        {"detail": ["a"]},
        {"episode_id": 0},
        {"episode_id": 1.5},
        {"episode_id": True},
        {"episode_id": "1"},
    ],
)
async def test_a_malformed_end_is_refused_and_the_episode_goes_on(fields: dict[str, Any]) -> None:
    app, wire = await _live(FieldsPolicy())
    await _send(app, "start_episode")

    await _send(app, "end_episode", **fields)

    assert wire.failures() == [INVALID_EPISODE]
    assert app.episode_phase() == "running"
    assert wire.of(EpisodeEnded) == []


async def test_ending_with_no_episode_running_is_refused_as_no_episode() -> None:
    app, wire = await _live(FieldsPolicy())

    await _send(app, "end_episode", result="failure")

    assert wire.failures() == [NO_EPISODE]


async def test_end_episode_with_the_running_id_ends_it() -> None:
    app, wire = await _live(FieldsPolicy())
    await _send(app, "start_episode")

    await _send(app, "end_episode", episode_id=1.0, result="success")

    [ended] = wire.of(EpisodeEnded)
    assert (ended.episode_id, ended.result) == (1, "success")


async def test_end_episode_with_another_id_never_ends_the_running_one() -> None:
    app, wire = await _live(FieldsPolicy())
    await _send(app, "start_episode")
    await _send(app, "end_episode")
    await _send(app, "start_episode")

    # A client that saw episode 1 run ends it late, once episode 2 started.
    await _send(app, "end_episode", episode_id=1)

    assert wire.failures() == [NO_EPISODE]
    assert app.episode_phase() == "running"
    assert len(wire.of(EpisodeEnded)) == 1
