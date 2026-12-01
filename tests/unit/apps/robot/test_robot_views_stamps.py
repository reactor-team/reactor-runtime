"""A ReactorRobotApp lists the stamps of the frames it emitted on each view.

Output frames carry no capture stamp, so ``actions`` and ``robot_status`` list,
per view and in emit order, the stamps of the frames emitted, for a client to
match them by arrival order. Frames are pushed into the app's camera tracks as
the transport pushes them, and every frame value is its stamp's thousands, so
the frames the media sink saw can be checked against the stamps listed.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.messages import ActionsMessage
from reactor_runtime.apps.robot.status import RobotStatus
from reactor_runtime.apps.robot.views import ViewStamps
from reactor_runtime.core.model import ClientConnected, EndReason, SessionEnded, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame, MediaChunk
from reactor_runtime.interface.events.messages import ModelMessage

CONN = ConnId(1001)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class StampedViews(ReactorRobotApp):
    """Views both cameras and records the step of every ``generate()`` call."""

    media: TwoCameras
    # Steps run without a client starting an episode, as a robot that sends none expects.
    episodes = "implicit"
    require_stamps = False

    def __init__(self) -> None:
        super().__init__()
        self.steps: list[int] = []

    def generate(self, input: Observation, /) -> Actions:
        self.steps.append(input.step)
        return Actions([[0.0]], dt_ms=10.0)


class SceneOnly(StampedViews):
    views = ("scene",)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(StampedViews)


class Wire:
    """What the app sent: every broadcast message and every media chunk."""

    def __init__(self, app: ReactorRobotApp, media: Callable[[MediaChunk], None] | None = None):
        self.sent: list[ModelMessage] = []
        self.chunks: list[MediaChunk] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=self.sent.append,
            addressed=lambda *args: None,
            media=media or self.chunks.append,
            step=lambda step: None,
        )

    def actions(self) -> list[ActionsMessage]:
        return [message for message in self.sent if isinstance(message, ActionsMessage)]

    def statuses(self) -> list[RobotStatus]:
        return [message for message in self.sent if isinstance(message, RobotStatus)]

    def emitted_stamps(self, track: str) -> list[int]:
        """Return the stamp of every frame the sink saw on *track*, in emit order."""
        return [
            1_000 * int(chunk.bundle.tracks[track].data[0, 0, 0])
            for chunk in self.chunks
            if track in chunk.bundle.tracks
        ]


async def _go_live(app: ReactorRobotApp) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    await app._dispatch_reactor_event(ClientConnected(CONN, 1))


@asynccontextmanager
async def _running(app: ReactorRobotApp) -> AsyncIterator[None]:
    task = asyncio.create_task(app.run())
    try:
        yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _push(app: ReactorRobotApp, camera: str, stamp: int | None, value: int | None = None) -> None:
    """Push a frame stamped *stamp* whose pixels are *value*, by default its stamp's thousands."""
    if value is None:
        assert stamp is not None
        value = stamp // 1_000
    frame = InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)
    app._input_buffers[camera].push(frame, CONN, app._sessions_started)


async def _until(condition: Callable[[], bool], within: float = 2.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await asyncio.sleep(0.002)


def _emitted(app: ReactorRobotApp, camera: str) -> int:
    return app._view_stamps.emitted()[camera]


def test_the_record_keeps_the_newest_stamps_in_emit_order_and_counts_them_all() -> None:
    record = ViewStamps(("scene", "wrist"), size=3)
    for stamp in (10, 20, 30, 40):
        record.add("scene", stamp)
    record.add("wrist", None)
    record.add("other", 99)

    assert record.emitted() == {"scene": 4, "wrist": 1}
    assert record.stamps() == {"scene": [20, 30, 40], "wrist": [None]}

    record.reset()
    assert record.emitted() == {"scene": 0, "wrist": 0}
    assert record.stamps() == {"scene": [], "wrist": []}


def test_a_class_without_views_lists_none() -> None:
    record = ViewStamps(())
    record.add("scene", 1)
    assert record.emitted() == {}
    assert record.stamps() == {}


async def test_actions_list_the_stamps_emitted_on_each_view_in_order() -> None:
    app = StampedViews()
    wire = Wire(app)
    await _go_live(app)
    async with _running(app):
        for n in range(1, 4):
            _push(app, "scene", 1_000 * n)
            await _until(lambda n=n: _emitted(app, "scene") == n)
        _push(app, "wrist", 3_000)
        app._observe(capture_time_us=3_000, state={"n": 3})
        await _until(lambda: wire.actions() != [])

    actions = wire.actions()[0]
    assert actions.capture_time_us == 3_000
    assert actions.view_emitted == {"scene": 3, "wrist": 1}
    assert actions.view_stamps == {"scene": [1_000, 2_000, 3_000], "wrist": [3_000]}
    assert actions.view_stamps["scene"] == wire.emitted_stamps("scene_view")
    assert actions.view_stamps["wrist"] == wire.emitted_stamps("wrist_view")


async def test_robot_status_lists_the_same_stamps() -> None:
    app = SceneOnly()
    wire = Wire(app)
    await _go_live(app)
    async with _running(app):
        for n in range(1, 3):
            _push(app, "scene", 1_000 * n)
            await _until(lambda n=n: _emitted(app, "scene") == n)

    status = app.robot_status()
    assert status.view_emitted == {"scene": 2}
    assert status.view_stamps == {"scene": [1_000, 2_000]}
    assert status.view_stamps["scene"] == wire.emitted_stamps("scene_view")
    wire_data = status.to_wire_format()["data"]
    assert wire_data["view_stamps"] == {"scene": [1_000, 2_000]}


async def test_an_unstamped_frame_keeps_its_place_as_null() -> None:
    app = SceneOnly()
    Wire(app)
    await _go_live(app)
    async with _running(app):
        _push(app, "scene", 1_000)
        await _until(lambda: _emitted(app, "scene") == 1)
        _push(app, "scene", None, value=7)
        await _until(lambda: _emitted(app, "scene") == 2)

    assert app.robot_status().view_stamps == {"scene": [1_000, None]}


async def test_frames_dropped_before_their_emit_are_not_listed() -> None:
    app = SceneOnly()
    release = threading.Event()
    wire: Wire

    def blocked(chunk: MediaChunk) -> None:
        wire.chunks.append(chunk)
        release.wait(5.0)

    wire = Wire(app, blocked)
    await _go_live(app)
    try:
        async with _running(app):
            for n in range(1, 7):
                _push(app, "scene", 1_000 * n)
                await asyncio.sleep(0.005)
            views = app._views
            assert views is not None
            await _until(lambda: views.dropped["scene"] > 0)
            release.set()
            await _until(
                lambda: (
                    wire.emitted_stamps("scene_view")[-1:] == [6_000]
                    and _emitted(app, "scene") == len(wire.chunks)
                )
            )
            emitted = views.emitted["scene"]
    finally:
        release.set()

    stamps = app.robot_status().view_stamps["scene"]
    assert len(stamps) == emitted == app.robot_status().view_emitted["scene"]
    assert stamps == wire.emitted_stamps("scene_view")
    assert stamps == sorted(stamps)
    assert stamps[0] == 1_000
    assert stamps[-1] == 6_000


async def test_a_failed_emit_is_not_listed() -> None:
    app = SceneOnly()
    wire: Wire

    def failing_once(chunk: MediaChunk) -> None:
        wire.chunks.append(chunk)
        if len(wire.chunks) == 1:
            raise RuntimeError("sink down")

    wire = Wire(app, failing_once)
    await _go_live(app)
    async with _running(app):
        for n in range(1, 3):
            _push(app, "scene", 1_000 * n)
            await _until(lambda n=n: len(wire.chunks) == n)
        await _until(lambda: _emitted(app, "scene") == 1)

    assert app.robot_status().view_stamps == {"scene": [2_000]}


async def test_a_new_session_counts_the_view_frames_from_zero() -> None:
    app = SceneOnly()
    Wire(app)
    await _go_live(app)
    async with _running(app):
        _push(app, "scene", 1_000)
        await _until(lambda: _emitted(app, "scene") == 1)

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
    status = app.robot_status()
    assert status.view_emitted == {"scene": 0}
    assert status.view_stamps == {"scene": []}
