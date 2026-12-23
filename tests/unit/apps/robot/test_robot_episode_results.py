"""Each policy step keeps step.json and episode.json, and max_episode_steps ends an episode.

Steps run one at a time with ``_policy_step()``, captures go in as the camera
reader and ``observe`` hand them over, and every step report the app hands to
its step sink is recorded, with the files it keeps.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from typing import Any

import av
import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp, results
from reactor_runtime.apps.robot import app as robot_app
from reactor_runtime.apps.robot.episodes import EpisodeLifecycle
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.messages import ActionsMessage, EpisodeEnded
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.core import CompletedStep, StepResultsConfig
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.app.outcome import StepOutcome
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import Output

ARM = ConnId(4001)

SCENE_SHAPE = (4, 6, 3)
WRIST_SHAPE = (2, 4, 3)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class ResultsPolicy(ReactorRobotApp):
    """Returns a one-row chunk holding the step, with two named columns."""

    media: TwoCameras

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[float(input.step), 0.5]], dt_ms=10.0, names=["j0", "j1"])


class LimitedPolicy(ResultsPolicy):
    max_episode_steps = 2


class ImplicitLimitedPolicy(ResultsPolicy):
    episodes = "implicit"
    max_episode_steps = 2


class SavingPolicy(ResultsPolicy):
    save_observations = True


class ModelInputPolicy(ResultsPolicy):
    """Hands ``generate()`` a dict of its own built from the observation, as a model wants it."""

    save_observations = True

    async def process_input(self) -> Any:
        observation = await super().process_input()
        return {"step": observation.step, "scene": observation.frames["scene"]}

    def generate(self, input: Any, /) -> Actions:
        return Actions([[float(input["step"]), 0.5]], dt_ms=10.0, names=["j0", "j1"])


class HistoryPolicy(ResultsPolicy):
    save_observations = True
    fps = 10
    history = 3


class EndingPolicy(ResultsPolicy):
    """A process_output() that ends the episode its step ran in."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        await self._finish_episode("end_episode")
        return await super().process_output(outcome)


class SucceedingPolicy(ResultsPolicy):
    """A process_output() that ends the episode its step ran in as a success."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        await self._finish_episode("end_episode", result="success", detail="in the bin")
        return await super().process_output(outcome)


class FailingPolicy(ResultsPolicy):
    def generate(self, input: Observation, /) -> Actions:
        raise RuntimeError("no chunk")


class NanPolicy(ResultsPolicy):
    """A policy whose step.json cannot be written (see :func:`_unsavable_step_json`)."""


class FilingPolicy(ResultsPolicy):
    """A process_output() that keeps its own files, one under a name the class owns."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        return StepCompleted(
            files={
                "notes.txt": b"mine",
                "step.json": b"{}",
                "inputs.mp4": b"not mine to keep",
                "state.json": b"{}",
            }
        )


class FilingNanPolicy(FilingPolicy):
    """Returns files under the class's names from a step whose step.json cannot be written."""


@pytest.fixture
def _unsavable_step_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every step.json fail to encode, as a value JSON cannot hold would.

    Actions refuse such a value in ``extra`` before the step is saved, so the
    failure is forced where the record is encoded.
    """
    encode = robot_app.encode_json

    def refuse_steps(record: Any) -> bytes:
        if "chunk" in record:
            raise ValueError("Out of range float values are not JSON compliant: inf")
        return encode(record)

    monkeypatch.setattr(robot_app, "encode_json", refuse_steps)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (
        ResultsPolicy,
        LimitedPolicy,
        ImplicitLimitedPolicy,
        SavingPolicy,
        ModelInputPolicy,
        HistoryPolicy,
        EndingPolicy,
        SucceedingPolicy,
        FailingPolicy,
        FilingPolicy,
        FilingNanPolicy,
    ):
        register_model(cls)


SAVING = StepResultsConfig(enabled=True)


def _ready[T: ReactorApp](
    app: T, step_results: StepResultsConfig = SAVING
) -> tuple[T, list[ModelMessage], list[CompletedStep]]:
    """Bring *app* up with its sinks recorded, saving step results unless told otherwise."""
    sent: list[ModelMessage] = []
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app._bind_step_results(step_results)
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda conn, message, request: None,
        media=lambda chunk: None,
        step=steps.append,
    )
    return app, sent, steps


async def _live(app: ReactorRobotApp) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await _send(app, "join", role=ROBOT)


async def _send(app: ReactorApp, name: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, ARM, "r"))


async def _step(app: ReactorRobotApp, stamp: int) -> bool:
    shade = stamp // 1_000 % 256
    for camera, shape in (("scene", SCENE_SHAPE), ("wrist", WRIST_SHAPE)):
        frame = InputFrame(data=np.full(shape, shade, dtype=np.uint8), capture_time_us=stamp)
        app._take_frame(camera, frame, None)
    app._observe(capture_time_us=stamp, state={"t": stamp, "grip": [0.1, 0.2]})
    return await app._policy_step(PolicyPacer(None))


def _json(step: CompletedStep, name: str) -> dict[str, Any]:
    data = step.files[name]
    assert isinstance(data, bytes)
    return json.loads(data)


def _streams(data: bytes) -> list[tuple[int, int, int]]:
    """Return the width, height and frame count of each video stream in an MP4."""
    with av.open(io.BytesIO(data), mode="r") as container:
        found: list[tuple[int, int, int]] = []
        for stream in container.streams.video:
            frames = sum(1 for _ in container.decode(stream))
            container.seek(0)
            found.append((stream.width, stream.height, frames))
        return found


# -- step.json --------------------------------------------------------------------------


async def test_each_step_keeps_step_json_with_what_it_did() -> None:
    app, sent, steps = _ready(ResultsPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)

    assert len(steps) == 2
    record = _json(steps[1], "step.json")
    message = [m for m in sent if isinstance(m, ActionsMessage)][1]
    assert record == {
        "step": 1,
        "capture_time_us": 2_000,
        "episode_id": 1,
        "episode_step": 1,
        "sent": True,
        "chunk": [[1.0, 0.5]],
        "dt_ms": 10.0,
        "names": ["j0", "j1"],
        "extra": {},
        "generate_ms": message.generate_ms,
        "observation_age_ms": message.observation_age_ms,
        "capture_to_action_ms": None,
        "task": None,
        "skew_us": {"scene": 0, "wrist": 0},
        "repeated": [],
        "missing": [],
    }
    assert set(steps[0].files) == {"step.json", "episode.json"}


async def test_a_chunk_whose_episode_ended_in_the_step_is_saved_as_not_sent() -> None:
    app, sent, steps = _ready(EndingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    assert [m for m in sent if isinstance(m, ActionsMessage)] == []
    record = _json(steps[0], "step.json")
    assert (record["sent"], record["chunk"], record["capture_to_action_ms"]) == (
        False,
        [[0.0, 0.5]],
        None,
    )
    assert record["observation_age_ms"] >= 0.0


async def test_a_failed_step_keeps_no_file() -> None:
    app, _, steps = _ready(FailingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    assert steps[0].error == "The policy failed on this step."
    assert steps[0].files == {}


@pytest.mark.usefixtures("_unsavable_step_json")
async def test_a_step_json_cannot_hold_is_left_out_and_the_loop_goes_on() -> None:
    app, sent, steps = _ready(NanPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)

    assert len(steps) == 2
    assert [step.error for step in steps] == [None, None]
    assert all("step.json" not in step.files for step in steps)
    assert "episode.json" in steps[0].files
    assert len([m for m in sent if isinstance(m, ActionsMessage)]) == 2


async def test_the_class_files_replace_a_returned_file_of_the_same_name() -> None:
    app, _, steps = _ready(FilingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    assert steps[0].files["notes.txt"] == b"mine"
    assert _json(steps[0], "step.json")["step"] == 0
    # save_observations is off, so the class builds neither: the returned ones are dropped.
    assert set(steps[0].files) == {"notes.txt", "step.json", "episode.json"}


@pytest.mark.usefixtures("_unsavable_step_json")
async def test_a_returned_file_under_a_class_name_is_dropped_when_the_class_cannot_build_it() -> (
    None
):
    app, _, steps = _ready(FilingNanPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    assert set(steps[0].files) == {"notes.txt", "episode.json"}


# -- episode.json -----------------------------------------------------------------------


async def test_every_step_keeps_its_episode_as_it_stands_with_no_reason_while_it_runs() -> None:
    app, _, steps = _ready(ResultsPolicy())
    await _live(app)
    await _send(app, "start_episode")

    for n in range(3):
        assert await _step(app, 1_000 * (n + 1))
    await _send(app, "end_episode")

    episodes = [_json(step, "episode.json") for step in steps]
    assert [(e["episode_id"], e["steps"], e["reason"]) for e in episodes] == [
        (1, 1, None),
        (1, 2, None),
        (1, 3, None),
    ]
    durations = [e["duration_ms"] for e in episodes]
    assert durations == sorted(durations)
    assert durations[0] >= 0.0


async def test_the_step_that_ends_its_episode_keeps_the_reason() -> None:
    app, sent, steps = _ready(EndingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    episode = _json(steps[0], "episode.json")
    ended = [m for m in sent if isinstance(m, EpisodeEnded)]
    assert episode == {
        "episode_id": 1,
        "task": None,
        "seed": None,
        "metadata": {},
        "steps": 1,
        "duration_ms": ended[0].duration_ms,
        "result": "aborted",
        "reason": "end_episode",
        "detail": None,
    }


async def test_each_step_keeps_the_task_seed_and_metadata_start_episode_gave() -> None:
    app, _, steps = _ready(ResultsPolicy())
    await _live(app)
    await _send(app, "start_episode", task="stack", seed=7, metadata={"try": 2})

    assert await _step(app, 1_000)

    episode = _json(steps[0], "episode.json")
    assert (episode["task"], episode["seed"], episode["metadata"]) == ("stack", 7, {"try": 2})
    assert _json(steps[0], "step.json")["task"] == "stack"


async def test_the_step_that_ends_its_episode_keeps_its_result_reason_and_detail() -> None:
    app, _, steps = _ready(SucceedingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    episode = _json(steps[0], "episode.json")
    assert (episode["result"], episode["reason"], episode["detail"]) == (
        "success",
        None,
        "in the bin",
    )


# -- max_episode_steps ------------------------------------------------------------------


async def test_max_episode_steps_ends_the_episode_after_its_last_actions() -> None:
    app, sent, steps = _ready(LimitedPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)
    assert app.episode_phase() == "running"
    assert await _step(app, 2_000)

    assert app.episode_phase() == "ended"
    assert not await _step(app, 3_000)
    tail = [m for m in sent if isinstance(m, ActionsMessage | EpisodeEnded)]
    assert [m.name for m in tail] == ["actions", "actions", "episode_ended"]
    ended = tail[-1]
    assert isinstance(ended, EpisodeEnded)
    assert (ended.episode_id, ended.result, ended.reason, ended.steps) == (
        1,
        "aborted",
        "max_episode_steps",
        2,
    )
    assert [
        (_json(step, "episode.json")["result"], _json(step, "episode.json")["reason"])
        for step in steps
    ] == [(None, None), ("aborted", "max_episode_steps")]
    assert _json(steps[1], "episode.json")["duration_ms"] == ended.duration_ms


async def test_in_implicit_mode_the_next_observation_starts_the_next_episode() -> None:
    app, sent, steps = _ready(ImplicitLimitedPolicy())
    await _live(app)

    for n in range(5):
        assert await _step(app, 1_000 * (n + 1))

    actions = [m for m in sent if isinstance(m, ActionsMessage)]
    assert [(a.episode_id, a.episode_step) for a in actions] == [
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
        (3, 0),
    ]
    assert [(e.episode_id, e.reason) for e in sent if isinstance(e, EpisodeEnded)] == [
        (1, "max_episode_steps"),
        (2, "max_episode_steps"),
    ]
    assert [
        (_json(s, "episode.json")["episode_id"], _json(s, "episode.json")["reason"]) for s in steps
    ] == [
        (1, None),
        (1, "max_episode_steps"),
        (2, None),
        (2, "max_episode_steps"),
        (3, None),
    ]


@pytest.mark.parametrize("value", [0, -1, True, 2.0, "3"])
def test_max_episode_steps_must_be_a_positive_int_or_none(value: object) -> None:
    with pytest.raises(TypeError, match="max_episode_steps"):
        type("Bad", (ResultsPolicy,), {"max_episode_steps": value})


@pytest.mark.parametrize("value", [1, "yes", None])
def test_save_observations_must_be_a_bool(value: object) -> None:
    with pytest.raises(TypeError, match="save_observations"):
        type("Bad", (ResultsPolicy,), {"save_observations": value})


# -- save_observations ------------------------------------------------------------------


async def test_save_observations_keeps_the_frames_and_the_state_observed() -> None:
    app, _, steps = _ready(SavingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    files = steps[0].files
    assert set(files) == {"step.json", "episode.json", "inputs.mp4", "state.json"}
    assert _json(steps[0], "state.json") == {"t": 1_000, "grip": [0.1, 0.2]}
    inputs = files["inputs.mp4"]
    assert isinstance(inputs, bytes)
    assert _streams(inputs) == [(6, 4, 1), (4, 2, 1)]


async def test_a_process_input_that_returns_a_dict_still_saves_each_steps_observation() -> None:
    app, sent, steps = _ready(ModelInputPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)
    assert await _step(app, 2_000)

    assert [message.step for message in sent if isinstance(message, ActionsMessage)] == [0, 1]
    for stamp, step in zip((1_000, 2_000), steps, strict=True):
        assert set(step.files) == {"step.json", "episode.json", "inputs.mp4", "state.json"}
        assert _json(step, "state.json") == {"t": stamp, "grip": [0.1, 0.2]}
        assert _json(step, "step.json")["skew_us"] == {"scene": 0, "wrist": 0}
        inputs = step.files["inputs.mp4"]
        assert isinstance(inputs, bytes)
        assert _streams(inputs) == [(6, 4, 1), (4, 2, 1)]


async def test_with_history_inputs_hold_the_window_of_each_camera() -> None:
    app, _, steps = _ready(HistoryPolicy())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    inputs = steps[0].files["inputs.mp4"]
    assert isinstance(inputs, bytes)
    assert [frames for _, _, frames in _streams(inputs)] == [3, 3]
    assert _json(steps[0], "state.json") == {
        "t": [1_000, 1_000, 1_000],
        "grip": [[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]],
    }


# -- the manifest's step_results ---------------------------------------------------------


async def test_without_step_results_no_file_is_built_and_no_frame_is_encoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*args: Any) -> bytes:
        raise AssertionError("encoded frames no step result keeps")

    monkeypatch.setattr(robot_app, "encode_inputs", never)
    app, sent, steps = _ready(SavingPolicy(), StepResultsConfig())
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    assert len([m for m in sent if isinstance(m, ActionsMessage)]) == 1
    assert steps[0].error is None
    assert steps[0].files == {}


async def test_the_inputs_are_encoded_with_the_manifests_codec_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    used: list[StepResultsConfig] = []
    write = results.write_mp4

    def recording(path: Any, bundle: Any, fps: float, config: StepResultsConfig) -> None:
        used.append(config)
        write(path, bundle, fps, config)

    monkeypatch.setattr(results, "write_mp4", recording)
    config = StepResultsConfig(enabled=True, video_preset="ultrafast", video_crf=40)
    app, _, steps = _ready(SavingPolicy(), config)
    await _live(app)
    await _send(app, "start_episode")

    assert await _step(app, 1_000)

    assert used == [config]
    assert "inputs.mp4" in steps[0].files


# -- the life cycle remembers what ended an episode -------------------------------------


def test_the_life_cycle_keeps_what_ended_the_last_episode() -> None:
    episodes = EpisodeLifecycle()
    assert episodes.reason is None

    episodes.start()
    episodes.end("max_episode_steps")
    assert episodes.reason == "max_episode_steps"
    assert episodes.result == "aborted"

    episodes.start()
    assert episodes.result is None
    episodes.end("end_episode", result="success", detail="in the bin")
    assert (episodes.result, episodes.reason, episodes.detail) == ("success", None, "in the bin")

    episodes.start()
    assert episodes.reason is None
    episodes.reset()
    assert episodes.reason == "reset"

    episodes.clear()
    assert episodes.reason is None
