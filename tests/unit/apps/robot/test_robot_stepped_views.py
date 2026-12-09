"""A ReactorRobotApp emits a stepped request's frames on the camera views before generate().

Requests go through the app's inbound queue with its loop running, in a
stepped session; the media sink bound with ``bind_output`` records what is
emitted, in the order it is emitted relative to ``generate()``.
"""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Observation, ReactorRobotApp
from reactor_runtime.apps.robot import stepped as stepped_module
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.apps.robot.stepped import StepViews
from reactor_runtime.core.model import ClientConnected, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame, StepRefusal
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import Output

ARM = ConnId(1001)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class ViewedArm(ReactorRobotApp):
    """Notes each ``generate()`` call in the same log the media sink writes to."""

    episodes = "implicit"
    fps = 10
    media: TwoCameras

    def __init__(self) -> None:
        super().__init__()
        self.log: list[tuple[str, Any]] = []

    def generate(self, input: Observation, /) -> None:
        self.log.append(("generate", input.capture_time_us))


class SceneOnly(ViewedArm):
    views = ("scene",)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (ViewedArm, SceneOnly):
        register_model(cls)


def _frame(stamp: int | None, value: int = 0) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)


class Stepped:
    """An app in a stepped session whose media sink logs every emitted chunk."""

    def __init__(self, app: ViewedArm) -> None:
        self.app = app
        self.chunks: list[Any] = []
        self.refusals: list[StepRefusal] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda conn, message, request: None,
            media=self._media,
            step=lambda step: None,
        )
        app._bind_step_refusal(self.refusals.append)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        app._inbound_q = self.queue
        self.tasks: list[asyncio.Task[None]] = []

    def _media(self, chunk: Any) -> None:
        self.chunks.append(chunk)
        for track, payload in chunk.bundle.tracks.items():
            self.app.log.append((track, int(payload.data[0, 0, 0])))

    async def start(self) -> None:
        self.tasks = [
            asyncio.create_task(self.app._inbound_loop()),
            asyncio.create_task(self.app.run()),
        ]
        self.queue.put_nowait(SessionStarted("s", stepped=True))
        self.queue.put_nowait(ClientConnected(ARM, 1))
        self._command("join", None, role=ROBOT)
        await self.settle()

    def _command(self, name: str, step: str | None, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, ARM, None, step_request_id=step))

    def step(self, request_id: str, frames: dict[str, InputFrame], state_us: int) -> None:
        self._command("observe", request_id, capture_time_us=state_us, state={"joints": [0.5]})
        media = {
            name: (functools.partial(lambda frame: frame, frame),) for name, frame in frames.items()
        }
        self.queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id=request_id))

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def _run(app: ViewedArm) -> Stepped:
    harness = Stepped(app)
    await harness.start()
    return harness


async def test_the_request_frames_reach_their_views_before_generate() -> None:
    harness = await _run(ViewedArm())
    try:
        harness.step("r1", {"scene": _frame(50_000, 1), "wrist": _frame(50_000, 2)}, 50_000)
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    assert harness.app.log == [("scene_view", 1), ("wrist_view", 2), ("generate", 50_000)]
    assert all(not chunk.wait for chunk in harness.chunks)
    assert [
        json.loads(chunk.bundle.tracks[track].metadata)
        for chunk in harness.chunks
        for track in chunk.bundle.tracks
    ] == [{"capture_time_us": 50_000}, {"capture_time_us": 50_000}]


async def test_each_requests_frames_play_together_at_the_shortest_camera_interval() -> None:
    harness = await _run(ViewedArm())
    try:
        harness.step("r1", {"scene": _frame(50_000, 1), "wrist": _frame(50_000, 2)}, 50_000)
        await harness.settle()
        harness.step("r2", {"scene": _frame(70_000, 3), "wrist": _frame(90_000, 4)}, 70_000)
        await harness.settle()
    finally:
        await harness.stop()

    # One chunk per request, holding every view's frame of it.
    assert [set(chunk.bundle.tracks) for chunk in harness.chunks] == [
        {"scene_view", "wrist_view"},
        {"scene_view", "wrist_view"},
    ]
    # The first frames have no interval yet, so they play at the model's fps;
    # then at the shortest interval among the cameras (scene: 20 ms, wrist: 40 ms).
    assert harness.chunks[0].fps == pytest.approx(10.0)
    assert harness.chunks[1].fps == pytest.approx(50.0)


async def test_a_refused_request_still_shows_its_frames() -> None:
    harness = await _run(ViewedArm())
    try:
        harness.step("r1", {"scene": _frame(50_000, 1), "wrist": _frame(60_000, 2)}, 50_000)
        await harness.settle()
    finally:
        await harness.stop()

    [refusal] = harness.refusals
    assert "sync_tolerance_ms" in refusal.reason
    assert harness.app.log == [("scene_view", 1), ("wrist_view", 2)]


async def test_only_the_viewed_cameras_are_emitted() -> None:
    harness = await _run(SceneOnly())
    try:
        harness.step("r1", {"scene": _frame(50_000, 1), "wrist": _frame(50_000, 2)}, 50_000)
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.app.log == [("scene_view", 1), ("generate", 50_000)]


async def test_a_failing_emit_loses_its_frames_and_keeps_the_next() -> None:
    views = ViewedArm.view_outputs()
    emitted: list[list[tuple[str, Any]]] = []

    async def emit(outputs: Sequence[Output], interval_s: float | None) -> None:
        names = [next(iter(type(output).__tracks__)) for output in outputs]
        if "scene_view" in names:
            raise RuntimeError("encoder gone")
        emitted.append(
            [
                (name, output.__metadata__.get(name))
                for name, output in zip(names, outputs, strict=True)
            ]
        )

    step_views = StepViews(views, emit)
    await step_views.emit(
        {"scene": [_frame(1_000)], "wrist": [_frame(1_000), _frame(None)], "other": [_frame(5)]},
        arrived_at=0.0,
    )

    # The first frames of scene and wrist went together and were lost; the
    # second wrist frame went on its own.
    assert emitted == [[("wrist_view", None)]]


async def test_a_reset_logs_a_view_s_first_failure_as_a_warning_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    levels: list[str] = []

    class Recorder:
        def warning(self, *args: Any, **kwargs: Any) -> None:
            levels.append("warning")

        def debug(self, *args: Any, **kwargs: Any) -> None:
            levels.append("debug")

    monkeypatch.setattr(stepped_module, "logger", Recorder())

    async def emit(outputs: Sequence[Output], interval_s: float | None) -> None:
        raise RuntimeError("encoder gone")

    step_views = StepViews(ViewedArm.view_outputs(), emit)
    await step_views.emit({"scene": [_frame(1_000)]}, arrived_at=0.0)
    await step_views.emit({"scene": [_frame(2_000)]}, arrived_at=0.0)
    step_views.reset()
    await step_views.emit({"scene": [_frame(3_000)]}, arrived_at=0.0)

    assert levels == ["warning", "debug", "warning"]
