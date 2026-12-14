"""``save_captures`` keeps every capture of an episode with the step that ends it.

Streamed steps run one at a time with ``_policy_step()``, captures going in as
the camera readers and ``observe`` hand them over, so several captures can
complete between two steps, as with a policy slower than the robot. Stepped
steps go through the app's inbound queue as a client's requests do.
"""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot import captures as robot_captures
from reactor_runtime.apps.robot.captures import (
    CAPTURES_FILE,
    CAPTURES_VIDEO,
    Capture,
    CapturedFrame,
    CaptureRecorder,
)
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.apps.robot.sync import InputSynchronizer
from reactor_runtime.core import CompletedStep, StepResultsConfig
from reactor_runtime.core.local_file import OwnedLocalFile
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.app.outcome import StepOutcome
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import Output

ARM = ConnId(4001)
SAVING = StepResultsConfig(enabled=True, video_preset="ultrafast")
SCENE_SHAPE = (4, 6, 3)
WRIST_SHAPE = (3, 5, 3)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class CapturingPolicy(ReactorRobotApp):
    media: TwoCameras
    save_captures = True
    max_episode_steps = 2

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[float(input.step)]], dt_ms=10.0)


class ImplicitCapturingPolicy(CapturingPolicy):
    episodes = "implicit"


class EndingPolicy(CapturingPolicy):
    """A process_output() that ends the episode its step ran in."""

    max_episode_steps = None

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        await self._finish_episode("end_episode", result="success")
        return await super().process_output(outcome)


class FailingEndPolicy(CapturingPolicy):
    """Its second step raises, and ends the episode at the step limit."""

    def generate(self, input: Observation, /) -> Actions:
        if input.step == 1:
            raise RuntimeError("no grip")
        return super().generate(input)


class FilingPolicy(CapturingPolicy):
    """Returns files under the names save_captures keeps."""

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        return StepCompleted(files={"captures.jsonl": b"mine", "captures.mp4": b"mine"})


class OneCamera(MediaInput):
    scene: Video


class SteppedPolicy(ReactorRobotApp):
    media: OneCamera
    episodes = "implicit"
    save_captures = True
    max_episode_steps = 2

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[float(input.step)]], dt_ms=10.0)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (
        CapturingPolicy,
        ImplicitCapturingPolicy,
        EndingPolicy,
        FailingEndPolicy,
        FilingPolicy,
        SteppedPolicy,
    ):
        register_model(cls)


def _ready[T: ReactorApp](
    app: T, step_results: StepResultsConfig = SAVING
) -> tuple[T, list[CompletedStep]]:
    steps: list[CompletedStep] = []
    app._on_loop_ready()
    app._bind_step_results(step_results)
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: None,
        media=lambda chunk: None,
        step=steps.append,
    )
    return app, steps


async def _live(app: ReactorRobotApp) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(ARM, 1))
    await _send(app, "join", role=ROBOT)


async def _send(app: ReactorApp, name: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, ARM, "r"))


def _capture(app: ReactorRobotApp, stamp: int, *, wrist_skew: int = 0) -> None:
    shade = stamp // 1_000 % 256
    for camera, shape, skew in (("scene", SCENE_SHAPE, 0), ("wrist", WRIST_SHAPE, wrist_skew)):
        frame = InputFrame(data=np.full(shape, shade, dtype=np.uint8), capture_time_us=stamp + skew)
        app._take_frame(camera, frame, None)
    app._observe(capture_time_us=stamp, state={"t": stamp})


async def _step(app: ReactorRobotApp) -> bool:
    return await app._policy_step(PolicyPacer(None))


def _path(step: CompletedStep, name: str) -> Path:
    file = step.files[name]
    assert isinstance(file, OwnedLocalFile)
    return file.path


def _lines(step: CompletedStep) -> list[dict[str, Any]]:
    return [json.loads(line) for line in _path(step, CAPTURES_FILE).read_text().splitlines()]


def _video(step: CompletedStep) -> list[list[tuple[int, int, int]]]:
    """Return each stream's frames of captures.mp4 as (width, height, time in us)."""
    with av.open(str(_path(step, CAPTURES_VIDEO))) as container:
        streams: list[list[tuple[int, int, int]]] = []
        for stream in container.streams.video:
            frames = [
                (frame.width, frame.height, round(float(frame.time) * 1_000_000))
                for frame in container.decode(stream)
                if frame.time is not None
            ]
            container.seek(0)
            streams.append(frames)
        return streams


# -- streamed ----------------------------------------------------------------------


async def test_every_capture_of_the_episode_is_kept_taken_or_not() -> None:
    app, steps = _ready(CapturingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    # A policy slower than the robot: three captures complete before the first step.
    for stamp in (1_000, 2_000, 3_000):
        _capture(app, stamp, wrist_skew=100)
    assert await _step(app)
    for stamp in (4_000, 5_000):
        _capture(app, stamp)
    assert await _step(app)

    assert app.episode_phase() == "ended"
    assert CAPTURES_FILE not in steps[0].files
    lines = _lines(steps[1])
    assert [(line["capture_time_us"], line["taken"], line["step"]) for line in lines] == [
        (1_000, False, None),
        (2_000, False, None),
        (3_000, True, 0),
        (4_000, False, None),
        (5_000, True, 1),
    ]
    assert lines[0]["state"] == {"t": 1_000}
    assert lines[0]["frames"] == {
        "scene": {
            "file": "scene/000000.rgb",
            "width": 6,
            "height": 4,
            "capture_time_us": 1_000,
            "frame": 0,
            "stream": 0,
        },
        "wrist": {
            "file": "wrist/000000.rgb",
            "width": 5,
            "height": 3,
            "capture_time_us": 1_100,
            "frame": 0,
            "stream": 1,
        },
    }
    assert [line["frames"]["scene"]["frame"] for line in lines] == [0, 1, 2, 3, 4]
    scene, wrist = _video(steps[1])
    # Odd sizes are padded to even ones; each frame plays at its capture's time.
    assert scene == [(6, 4, t) for t in (0, 1_000, 2_000, 3_000, 4_000)]
    assert [(w, h) for w, h, _ in wrist] == [(6, 4)] * 5


async def test_the_step_that_ends_its_episode_from_process_output_keeps_them() -> None:
    app, steps = _ready(EndingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    _capture(app, 1_000)
    assert await _step(app)

    assert [(line["capture_time_us"], line["taken"]) for line in _lines(steps[0])] == [
        (1_000, True)
    ]


async def test_an_episode_ended_between_steps_keeps_no_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discarded: list[int] = []
    discard = CaptureRecorder.discard

    def counting(self: CaptureRecorder) -> None:
        discarded.append(len(self))
        discard(self)

    monkeypatch.setattr(CaptureRecorder, "discard", counting)
    app, steps = _ready(CapturingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    _capture(app, 1_000)
    assert await _step(app)
    _capture(app, 2_000)
    await _send(app, "end_episode")

    assert all(CAPTURES_FILE not in step.files for step in steps)
    assert discarded == [2]
    assert app._captures is None


async def test_a_step_that_ends_its_episode_with_an_error_keeps_no_capture() -> None:
    app, steps = _ready(FailingEndPolicy())
    await _live(app)
    await _send(app, "start_episode")

    _capture(app, 1_000)
    assert await _step(app)
    _capture(app, 2_000)
    assert await _step(app)

    assert steps[1].error == "RuntimeError: no grip"
    assert steps[1].files == {}
    assert app._ended_captures is None


async def test_each_episode_keeps_its_own_captures() -> None:
    app, steps = _ready(ImplicitCapturingPolicy())
    await _live(app)

    for n in range(4):
        _capture(app, 1_000 * (n + 1))
        assert await _step(app)

    assert [CAPTURES_FILE in step.files for step in steps] == [False, True, False, True]
    assert [(line["capture_time_us"], line["step"]) for line in _lines(steps[1])] == [
        (1_000, 0),
        (2_000, 1),
    ]
    assert [(line["capture_time_us"], line["step"]) for line in _lines(steps[3])] == [
        (3_000, 2),
        (4_000, 3),
    ]
    # Each episode's video starts at its own first capture.
    assert [t for _, _, t in _video(steps[3])[0]] == [0, 1_000]


async def test_a_capture_before_the_episode_starts_is_not_kept() -> None:
    app, steps = _ready(CapturingPolicy())
    await _live(app)

    _capture(app, 1_000)
    await _send(app, "start_episode")
    for stamp in (2_000, 3_000):
        _capture(app, stamp)
        assert await _step(app)

    assert [line["capture_time_us"] for line in _lines(steps[1])] == [2_000, 3_000]


async def test_files_the_class_returns_under_capture_names_are_dropped() -> None:
    app, steps = _ready(FilingPolicy())
    await _live(app)
    await _send(app, "start_episode")

    _capture(app, 1_000)
    assert await _step(app)

    assert CAPTURES_FILE not in steps[0].files
    assert CAPTURES_VIDEO not in steps[0].files


async def test_without_step_results_nothing_is_kept() -> None:
    app, steps = _ready(CapturingPolicy(), StepResultsConfig())
    await _live(app)
    await _send(app, "start_episode")

    _capture(app, 1_000)
    assert app._captures is None
    assert await _step(app)
    assert steps[0].files == {}


@pytest.mark.parametrize("value", [1, "yes", None])
def test_save_captures_must_be_a_bool(value: object) -> None:
    with pytest.raises(TypeError, match="save_captures"):
        type("Bad", (CapturingPolicy,), {"save_captures": value})


# -- stepped -----------------------------------------------------------------------


async def test_a_stepped_episode_keeps_the_capture_of_every_request() -> None:
    app, steps = _ready(SteppedPolicy())
    queue: asyncio.Queue[Any] = asyncio.Queue()
    app._inbound_q = queue
    app._bind_step_refusal(lambda refusal: None)
    tasks = [asyncio.create_task(app._inbound_loop()), asyncio.create_task(app.run())]

    def command(name: str, request: str | None, **data: Any) -> None:
        validated = ModelContract.of(SteppedPolicy).validate(name, data)
        queue.put_nowait(CommandEnvelope(validated, ARM, None, step_request_id=request))

    async def settle() -> None:
        for _ in range(60):
            await asyncio.sleep(0.005)
            if queue.empty() and app._pending_step is None:
                return

    try:
        queue.put_nowait(SessionStarted("s", stepped=True))
        queue.put_nowait(ClientConnected(ARM, 1))
        command("join", None, role=ROBOT)
        for n in range(2):
            stamp = 10_000 * (n + 1)
            command("observe", f"r{n}", capture_time_us=stamp, state={"n": n})
            frame = InputFrame(data=np.full((2, 4, 3), n, dtype=np.uint8), capture_time_us=stamp)
            media = {"scene": (functools.partial(lambda frame: frame, frame),)}
            queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id=f"r{n}"))
            await settle()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert len(steps) == 2
    assert CAPTURES_FILE not in steps[0].files
    lines = _lines(steps[1])
    assert [(line["capture_time_us"], line["taken"], line["step"]) for line in lines] == [
        (10_000, True, 0),
        (20_000, True, 1),
    ]
    assert lines[1]["state"] == {"n": 1}
    [scene] = _video(steps[1])
    assert scene == [(4, 2, 0), (4, 2, 10_000)]


# -- the recorder and the synchronizer ---------------------------------------------


def _one(stamp: int, shape: tuple[int, int, int] = (2, 2, 3)) -> Capture:
    return Capture(stamp, {"scene": CapturedFrame(np.zeros(shape, np.uint8), stamp)}, None)


def test_a_capture_not_newer_than_the_last_kept_is_refused() -> None:
    recorder = CaptureRecorder(["scene"], SAVING, 1)
    try:
        assert recorder.add(_one(2_000))
        assert not recorder.add(_one(2_000))
        assert not recorder.add(_one(1_000))
        assert recorder.took(2_000, 5)
        assert not recorder.took(3_000, 6)
    finally:
        recorder.discard()


def test_a_frame_of_another_size_or_past_the_backlog_is_unrecorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = CaptureRecorder(["scene"], SAVING, 1)
    try:
        recorder.add(_one(1_000))
        recorder.add(_one(2_000, (4, 4, 3)))
        monkeypatch.setattr(robot_captures, "CAPTURE_BACKLOG", 0)
        recorder.add(_one(3_000))
        files = recorder.finish()
        lines = [json.loads(line) for line in files[CAPTURES_FILE].path.read_text().splitlines()]
        assert [(sorted(line["frames"]), line["unrecorded"]) for line in lines] == [
            (["scene"], []),
            ([], ["scene"]),
            ([], ["scene"]),
        ]
    finally:
        recorder.discard()


def test_a_recorder_with_no_capture_keeps_no_file() -> None:
    recorder = CaptureRecorder(["scene"], SAVING, 1)
    assert recorder.finish() == {}
    recorder.discard()


def test_ready_lists_every_complete_set_without_taking_one() -> None:
    sync = InputSynchronizer(tracks=("scene",), data_tracks=("state",))
    for stamp in (1_000, 2_000, 3_000):
        sync.push("scene", stamp, f"s{stamp}")
    sync.push("state", 1_000, {})
    sync.push("state", 3_000, {})

    assert [ready.capture_time_us for ready in sync.ready()] == [1_000, 3_000]
    assert [ready.capture_time_us for ready in sync.ready(1_000)] == [3_000]
    assert sync.stats().taken == 0
    taken = sync.take()
    assert taken is not None
    assert taken.capture_time_us == 3_000
    assert sync.ready() == []
