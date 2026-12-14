"""A ReactorRobotApp emits each camera frame its reader takes on the camera's view.

Frames are pushed into the app's camera tracks as the transport pushes them,
and the media sink bound to the app records, or holds up, every chunk emitted.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.roles import ROBOT
from reactor_runtime.apps.robot.views import MAX_VIEW_INTERVAL_S, ViewPacing
from reactor_runtime.core.model import ClientConnected, EndReason, SessionEnded, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame, MediaChunk
from reactor_runtime.interface.client import ClientInfo

CONN = ConnId(1001)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class ViewingPolicy(ReactorRobotApp):
    """Views both cameras and records the step of every ``generate()`` call."""

    media: TwoCameras
    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"

    def __init__(self) -> None:
        super().__init__()
        self.steps: list[int] = []

    def generate(self, input: Observation, /) -> Actions:
        self.steps.append(input.step)
        return Actions([[0.0]], dt_ms=10.0)


class SceneOnly(ViewingPolicy):
    views = ("scene",)


class NoViews(ViewingPolicy):
    views = ()


class SlowModel(ViewingPolicy):
    """A model whose own rate is far below its fast camera's."""

    fps = 2


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(ViewingPolicy)
    register_model(SlowModel)


def _ready(app: ViewingPolicy, media: Callable[[MediaChunk], None]) -> None:
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda *args: None,
        media=media,
        step=lambda step: None,
    )


async def _go_live(app: ViewingPolicy) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))
    app._join(role=ROBOT, embodiment=None, client=ClientInfo(id=CONN, joined_at=0.0))


@asynccontextmanager
async def _running(app: ViewingPolicy) -> AsyncIterator[None]:
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _push(app: ViewingPolicy, camera: str, value: int, stamp: int | None) -> None:
    frame = InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)
    app._input_buffers[camera].push(frame, CONN, app._sessions_started)


def _capture(app: ViewingPolicy, n: int) -> None:
    """Send capture *n* as a robot does: both camera frames and the state, one stamp."""
    stamp = 1_000 * (n + 1)
    _push(app, "scene", n, stamp)
    _push(app, "wrist", n, stamp)
    app._observe(capture_time_us=stamp, state={"n": n})


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


def _view_frames(chunks: list[MediaChunk], track: str) -> list[int]:
    """Return the pixel value of every frame emitted on *track*, in emit order."""
    return [
        int(chunk.bundle.tracks[track].data[0, 0, 0])
        for chunk in chunks
        if track in chunk.bundle.tracks
    ]


async def test_every_frame_read_is_emitted_on_its_view_in_order() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        for n in range(4):
            _push(app, "scene", n, 1_000 * (n + 1))
            await _until(lambda n=n: len(_view_frames(chunks, "scene_view")) == n + 1)
        _push(app, "wrist", 9, 1_000)
        await _until(lambda: len(_view_frames(chunks, "wrist_view")) == 1)

    assert _view_frames(chunks, "scene_view") == [0, 1, 2, 3]
    assert _view_frames(chunks, "wrist_view") == [9]
    for chunk in chunks:
        assert len(chunk.bundle.tracks) == 1
        assert chunk.n_frames == 1
        assert not chunk.wait
    assert app._views is not None
    assert app._views.emitted == {"scene": 4, "wrist": 1}
    assert app._views.dropped == {"scene": 0, "wrist": 0}


def _view_metadata(chunks: list[MediaChunk], track: str) -> list[Any]:
    """Return the metadata of every frame emitted on *track*, decoded, in emit order."""
    found: list[Any] = []
    for chunk in chunks:
        if track in chunk.bundle.tracks:
            metadata = chunk.bundle.tracks[track].metadata
            assert metadata is None or isinstance(metadata, bytes)
            found.append(None if metadata is None else json.loads(metadata))
    return found


async def test_each_view_frame_carries_its_capture_stamp_in_its_metadata() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        for n, stamp in enumerate([1_000, None, 3_000]):
            _push(app, "scene", n, stamp)
            await _until(lambda n=n: len(_view_frames(chunks, "scene_view")) == n + 1)

    assert _view_metadata(chunks, "scene_view") == [
        {"capture_time_us": 1_000},
        None,
        {"capture_time_us": 3_000},
    ]


async def test_an_unstamped_frame_is_still_shown_on_its_view() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        _push(app, "scene", 7, None)
        await _until(lambda: len(_view_frames(chunks, "scene_view")) == 1)

    assert app._unstamped == 1
    assert _view_frames(chunks, "scene_view") == [7]


async def test_only_the_cameras_in_views_are_emitted() -> None:
    app = SceneOnly()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: app.steps == [0])
        await _until(lambda: len(chunks) == 1)
        await asyncio.sleep(0.02)

    assert [set(chunk.bundle.tracks) for chunk in chunks] == [{"scene_view"}]


async def test_a_class_without_views_emits_nothing() -> None:
    app = NoViews()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        _capture(app, 0)
        await _until(lambda: app.steps == [0])
        await asyncio.sleep(0.02)

    assert chunks == []


async def test_a_view_plays_at_its_cameras_frame_interval() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        for n in range(3):
            _push(app, "scene", n, 1_000_000 + 40_000 * n)
            await _until(lambda n=n: len(_view_frames(chunks, "scene_view")) == n + 1)

    rates = [chunk.fps for chunk in chunks]
    # The first frame has no interval yet, so it plays at the model's fps.
    assert rates[0] == pytest.approx(float(app.fps))
    assert rates[1:] == [pytest.approx(25.0), pytest.approx(25.0)]


async def test_two_cameras_at_one_rate_share_one_chunk_per_tick_at_that_rate() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        for n in range(4):
            stamp = 1_000_000 + 33_333 * n
            _push(app, "scene", n, stamp)
            _push(app, "wrist", n, stamp)
            await _until(lambda n=n: len(_view_frames(chunks, "wrist_view")) == n + 1)
            await asyncio.sleep(0.04)

    # Each tick carries both views: one chunk per frame time, not one per camera,
    # so a connection plays them at the cameras' rate without dropping half.
    assert _view_frames(chunks, "scene_view") == [0, 1, 2, 3]
    assert all(set(chunk.bundle.tracks) == {"scene_view", "wrist_view"} for chunk in chunks[1:])
    assert len(chunks) <= 5
    assert [chunk.fps for chunk in chunks[-3:]] == [pytest.approx(30.0, rel=0.01)] * 3


async def test_a_slow_cameras_frame_alone_in_a_tick_never_slows_a_fast_one() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        # Wrist at about 1 fps: two frames 900 ms apart set its interval.
        _push(app, "wrist", 0, 1_000_000)
        await _until(lambda: len(_view_frames(chunks, "wrist_view")) == 1)
        _push(app, "wrist", 1, 1_900_000)
        await _until(lambda: len(_view_frames(chunks, "wrist_view")) == 2)
        # Scene at 30 fps from then on.
        for n in range(6):
            _push(app, "scene", n, 2_000_000 + 33_333 * n)
            await asyncio.sleep(0.034)
        await _until(lambda: len(_view_frames(chunks, "scene_view")) >= 5, within=0.5)

    assert [chunk.fps for chunk in chunks[-3:]] == [pytest.approx(30.0, rel=0.01)] * 3


async def test_a_slow_cameras_late_frame_never_stalls_an_established_fast_one() -> None:
    app = ViewingPolicy()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        _push(app, "wrist", 0, 1_000_000)
        _push(app, "wrist", 1, 1_980_000)
        for n in range(4):
            _push(app, "scene", n, 2_000_000 + 33_333 * n)
            await asyncio.sleep(0.034)
        # A 1 fps wrist frame lands alone between two scene frames.
        _push(app, "wrist", 2, 2_980_000)
        started = time.monotonic()
        for n in range(4, 8):
            _push(app, "scene", n, 2_000_000 + 33_333 * n)
            await asyncio.sleep(0.034)
        await _until(lambda: 7 in _view_frames(chunks, "scene_view"), within=0.5)
        assert time.monotonic() - started < 0.5

    assert 2 in _view_frames(chunks, "wrist_view")


async def test_a_camera_slower_than_one_fps_keeps_the_fast_cameras_playout_rate() -> None:
    app = SlowModel()
    chunks: list[MediaChunk] = []
    _ready(app, chunks.append)
    await _go_live(app)
    async with _running(app):
        # Scene at 30 fps sets the rate.
        for n in range(4):
            _push(app, "scene", n, 1_000_000 + 33_333 * n)
            await asyncio.sleep(0.034)
        await _until(lambda: len(_view_frames(chunks, "scene_view")) >= 3, within=0.5)
        # Wrist sends a frame every 2 s: no interval of it is ever measured,
        # so its frames go at once, but at the scene's rate, not the model's.
        for n, stamp in enumerate((1_100_000, 3_100_000)):
            _push(app, "wrist", 10 + n, stamp)
            await _until(lambda n=n: 10 + n in _view_frames(chunks, "wrist_view"), within=0.5)
            _push(app, "scene", 4 + n, 1_000_000 + 33_333 * (4 + n))
            await asyncio.sleep(0.034)

    wrist = [chunk for chunk in chunks if "wrist_view" in chunk.bundle.tracks]
    assert [chunk.fps for chunk in wrist] == [pytest.approx(30.0, rel=0.05)] * len(wrist)


async def test_a_blocked_view_does_not_delay_generate() -> None:
    app = ViewingPolicy()
    release = threading.Event()
    held: list[MediaChunk] = []

    def blocked(chunk: MediaChunk) -> None:
        held.append(chunk)
        release.wait(5.0)

    _ready(app, blocked)
    await _go_live(app)
    try:
        async with _running(app):
            for n in range(6):
                _capture(app, n)
                await _until(lambda n=n: len(app.steps) == n + 1)
            await asyncio.sleep(0.02)
            views = app._views
            assert views is not None
            # One tick, the views' frames queued for it in one chunk, is stuck
            # in the sink; the rest wait or were dropped.
            assert len(held) == 1
            assert set(held[0].bundle.tracks) <= {"scene_view", "wrist_view"}
            assert views.emitted == {"scene": 0, "wrist": 0}
            assert views.dropped["scene"] >= 6 - 1 - 2
    finally:
        release.set()

    assert app.steps == [0, 1, 2, 3, 4, 5]


async def test_a_failed_emit_loses_only_its_frame() -> None:
    app = SceneOnly()
    chunks: list[MediaChunk] = []

    def failing_once(chunk: MediaChunk) -> None:
        chunks.append(chunk)
        if len(chunks) == 1:
            raise RuntimeError("sink down")

    _ready(app, failing_once)
    await _go_live(app)
    async with _running(app):
        for n in range(2):
            _push(app, "scene", n, 1_000 * (n + 1))
            await _until(lambda n=n: len(chunks) == n + 1)

    assert app._views is not None
    assert app._views.emitted == {"scene": 1}
    assert _view_frames(chunks, "scene_view") == [0, 1]


class HeldScenePolicy(SceneOnly):
    """Views the scene and holds ``generate()`` until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def generate(self, input: Observation, /) -> Actions:
        self.steps.append(input.step)
        self.release.wait(5.0)
        return Actions([[0.0]], dt_ms=10.0)


async def test_a_view_frame_queued_when_the_session_ends_is_not_shown_in_the_next() -> None:
    app = HeldScenePolicy()
    sink_release = threading.Event()
    chunks: list[MediaChunk] = []

    def held(chunk: MediaChunk) -> None:
        chunks.append(chunk)
        sink_release.wait(5.0)

    _ready(app, held)
    await _go_live(app)
    try:
        async with _running(app):
            _capture(app, 0)
            await _until(lambda: app.steps == [0] and len(chunks) == 1)
            # Queued behind the emit the sink holds, while generate() runs.
            _push(app, "scene", 1, 2_000)
            await asyncio.sleep(0.02)
            end = SessionEnded("s", EndReason.STOPPED)
            ended = asyncio.create_task(app._dispatch_reactor_event(end))
            started = asyncio.create_task(app._dispatch_reactor_event(SessionStarted("t")))
            await asyncio.sleep(0.02)
            assert app._sessions_started == 2
            sink_release.set()
            await asyncio.sleep(0.05)
            app.release.set()
            await asyncio.wait_for(asyncio.gather(ended, started), 2.0)
            await asyncio.sleep(0.02)
    finally:
        sink_release.set()
        app.release.set()

    assert _view_frames(chunks, "scene_view") == [0]
    assert [chunk.session for chunk in chunks] == [1]


def test_the_pacing_measures_stamps_and_falls_back_to_arrivals() -> None:
    pacing = ViewPacing()
    assert pacing.interval_s("scene", 1_000_000, 10.0) is None
    assert pacing.interval_s("scene", 1_033_000, 10.5) == pytest.approx(0.033)
    # An unstamped frame is paced by when it arrived.
    assert pacing.interval_s("scene", None, 10.55) == pytest.approx(0.05)
    # Cameras are measured apart.
    assert pacing.interval_s("wrist", 1_000_000, 10.6) is None


def test_the_pacing_ignores_intervals_that_do_not_set_a_rate() -> None:
    pacing = ViewPacing()
    pacing.interval_s("scene", 1_000_000, 0.0)
    # A stamp that does not move forward, then a pause longer than the bound.
    assert pacing.interval_s("scene", 1_000_000, 0.01) is None
    gap_us = round(MAX_VIEW_INTERVAL_S * 1_000_000) + 1
    assert pacing.interval_s("scene", 1_000_000 + gap_us, 2.0) is None
    assert pacing.interval_s("scene", 1_000_000 + gap_us + 20_000, 2.02) == pytest.approx(0.02)
