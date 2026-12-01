"""The pieces of a robot policy's streamed loop: camera readers and the policy pacer.

In a streamed session every camera has its own reader, a task that takes each
frame off the camera's input track as it arrives and hands it on, so frames
reach the :class:`~reactor_runtime.apps.robot.sync.InputSynchronizer` while
``generate()`` runs. Before that, a reader hands the frame to the
:class:`ViewEmitter`, which emits it on the camera's view without the
reader waiting for it. The policy loop asks for an observation at the pace a
:class:`PolicyPacer` sets and, with the class's ``trigger`` set to
``"executed"``, once the robot has reported the previous chunk played
(:class:`~reactor_runtime.apps.robot.executed.ExecutedReports`).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping

from reactor_runtime.apps.robot.views import ViewPacing, view_output
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.internal.input_buffer import BufferClosed, InputBuffer, ReadMode
from reactor_runtime.interface.tracks import Output
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

READ_POLL_S = 0.1
"""How long one blocking read of a camera waits before its reader looks again."""

VIEW_QUEUE = 2
"""How many frames of one camera may wait for its view's emit before the oldest is dropped."""

EmitView = Callable[[Output, float | None], Awaitable[None]]
"""Emits one view frame, with its camera's frame interval in seconds, or ``None``."""


async def read_camera(
    name: str,
    buffer: InputBuffer,
    on_frame: Callable[[str, InputFrame, ConnId | None], None],
    keep_reading: Callable[[], bool],
) -> None:
    """Hand every frame of one camera to *on_frame*, oldest first, until cancelled.

    Each frame is handed on once, in arrival order, on the event loop. The
    reader waits for a frame on a worker thread, at most :data:`READ_POLL_S`
    at a time, and takes it off the track on the event loop, so a cancelled
    reader takes nothing more: a frame that arrives after the cancellation
    stays on the track for whoever reads it next. The reader returns once
    the track has closed, or once *keep_reading* is false, leaving the
    frames still on the track in place.

    Args:
        name: The camera's track name, passed to *on_frame*.
        buffer: The camera's input track.
        on_frame: Called with *name*, each frame and the connection that
            sent it, or ``None`` when the frame names no sender.
        keep_reading: Checked before each take; false ends the reader.
    """
    while keep_reading():
        await asyncio.to_thread(buffer.wait_ready, READ_POLL_S)
        while keep_reading():
            try:
                frames = buffer.try_read_sent(1, mode=ReadMode.FIFO)
            except BufferClosed:
                return
            if frames is None:
                break
            for frame, source in frames:
                on_frame(name, frame, source)


class ViewEmitter:
    """Emit each camera frame on its camera's view, off the camera's reader.

    A reader hands a frame over with :meth:`offer`, which never waits: the
    frame joins a queue of at most :data:`VIEW_QUEUE` frames per view, and an
    emitter task per view, started with :meth:`start`, emits them in order,
    one at a time. While a view's emit is slow, its queue keeps the newest
    frames and drops the oldest, counted in :attr:`dropped`; the reader, the
    other views and the policy loop go on meanwhile. Each frame is emitted
    with its camera's frame interval, as :class:`ViewPacing` measures it.

    An emit that raises loses that frame: the first failure of a view is
    logged as a warning, later ones at debug, and the view goes on with its
    next frame.

    Args:
        views: The output class of each camera's view, by camera name. Frames
            of any other camera are ignored.
        emit: Emits one view frame with its camera's frame interval.
    """

    def __init__(self, views: Mapping[str, type[Output]], emit: EmitView) -> None:
        """Create an emitter with nothing queued and no task running."""
        self._views = dict(views)
        self._emit = emit
        self._pacing = ViewPacing()
        self._pending: dict[str, deque[tuple[InputFrame, float | None]]] = {
            camera: deque(maxlen=VIEW_QUEUE) for camera in self._views
        }
        self._ready = {camera: asyncio.Event() for camera in self._views}
        self._failed: set[str] = set()
        self._tasks: list[asyncio.Task[None]] = []
        self.emitted: dict[str, int] = dict.fromkeys(self._views, 0)
        """Frames emitted on each view, by camera name."""
        self.dropped: dict[str, int] = dict.fromkeys(self._views, 0)
        """Frames each view's queue dropped while its emit was slow, by camera name."""

    def start(self) -> None:
        """Start one emitter task per view on the running event loop."""
        self._tasks = [asyncio.create_task(self._run(camera)) for camera in self._views]

    async def stop(self) -> None:
        """Stop every emitter task and drop the frames still queued.

        An emit in flight is abandoned; whatever it already handed over
        still plays.
        """
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks)
        self._tasks = []
        for pending in self._pending.values():
            pending.clear()

    def offer(self, camera: str, frame: InputFrame) -> None:
        """Queue *frame* for *camera*'s view, if the camera has one, without waiting."""
        pending = self._pending.get(camera)
        if pending is None:
            return
        interval = self._pacing.interval_s(camera, frame.capture_time_us, time.monotonic())
        if len(pending) == pending.maxlen:
            self.dropped[camera] += 1
        pending.append((frame, interval))
        self._ready[camera].set()

    async def _run(self, camera: str) -> None:
        """Emit the frames queued for *camera*'s view, oldest first, until cancelled."""
        pending = self._pending[camera]
        ready = self._ready[camera]
        view = self._views[camera]
        while True:
            await ready.wait()
            ready.clear()
            while pending:
                frame, interval = pending.popleft()
                try:
                    await self._emit(
                        view_output(view, camera, frame.data, frame.capture_time_us), interval
                    )
                except Exception:
                    first = camera not in self._failed
                    self._failed.add(camera)
                    (logger.warning if first else logger.debug)(
                        "view frame not emitted", camera=camera, exc_info=True
                    )
                else:
                    self.emitted[camera] += 1


class PolicyPacer:
    """Space the steps of a policy loop at most one per period, on a fixed grid.

    With a rate, step starts fall on a grid of ``1 / fps`` seconds, so the
    rate does not drift with the time each step takes. A step that starts a
    whole period or more past its slot, after a slow ``generate()`` or a wait
    for an observation, starts a new grid from that moment: missed slots are
    skipped, never made up in a burst. Without a rate, steps run back to back.

    Args:
        fps: Steps per second, or ``None`` for back to back.

    Raises:
        ValueError: *fps* is not greater than zero.
    """

    def __init__(self, fps: float | None) -> None:
        """Create a pacer whose first step may start at once."""
        if fps is not None and not fps > 0:
            raise ValueError(f"a policy runs at a rate greater than zero, got fps={fps}")
        self._period = None if fps is None else 1.0 / fps
        self._due: float | None = None

    @property
    def period(self) -> float | None:
        """Seconds between two step starts, or ``None`` for back to back."""
        return self._period

    async def wait(self, interrupt: asyncio.Event | None = None) -> None:
        """Wait until the next step may start, or until *interrupt* is set."""
        if self._due is None:
            return
        delay = self._due - time.monotonic()
        if delay <= 0:
            return
        if interrupt is None:
            await asyncio.sleep(delay)
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(interrupt.wait(), timeout=delay)

    def started(self) -> None:
        """Note that a step starts now, which sets when the next one may."""
        if self._period is None:
            return
        now = time.monotonic()
        if self._due is None or now - self._due >= self._period:
            self._due = now + self._period
        else:
            self._due += self._period
