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
from collections.abc import Awaitable, Callable, Mapping, Sequence

from reactor_runtime.apps.robot.views import MAX_VIEW_INTERVAL_S, ViewPacing, view_output
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.internal.input_buffer import BufferClosed, InputBuffer, ReadMode
from reactor_runtime.interface.tracks import Output
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

READ_POLL_S = 0.1
"""How long one blocking read of a camera waits before its reader looks again."""

VIEW_QUEUE = 2
"""How many frames of one camera may wait for its view's emit before the oldest is dropped."""

VIEW_GATHER_S = 0.005
"""How long a tick waits, once a frame is queued, for the other views' frames of the same moment."""

EmitViews = Callable[[Sequence[Output], float | None], Awaitable[bool | None]]
"""Emits one frame of each of several views as one chunk, with the interval in seconds it
plays for, or ``None``.

Returns ``False`` when it did not show the frames, which then count as neither
emitted nor shown; anything else counts them as emitted.
"""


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
    """Emit the camera frames on their views, off the cameras' readers, one chunk per tick.

    A reader hands a frame over with :meth:`offer`, which never waits: the
    frame joins a queue of at most :data:`VIEW_QUEUE` frames per view. One
    task, started with :meth:`start`, emits on each tick the newest frame
    queued for every view, together as one chunk, :data:`VIEW_GATHER_S`
    after the first of them was queued so the others of the same moment
    join it: a connection plays every
    view's frame of a tick at once, at one rate, rather than one chunk per
    camera overwriting the rate of the others. Ticks are at most as frequent
    as the fastest camera's frames, as :class:`ViewPacing` measures them, so
    a slower camera's frame rides along in the tick it arrived for; a frame a
    newer one of its camera replaces before its tick is dropped, counted in
    :attr:`dropped`. Each chunk plays for the fastest camera's frame
    interval, the period ticks come at most every.

    An emit that raises loses that tick's frames: the first failure is logged
    as a warning, later ones at debug, and the next tick goes on.

    Args:
        views: The output class of each camera's view, by camera name. Frames
            of any other camera are ignored.
        emit: Emits one frame of each of several views as one chunk, and
            returns ``False`` for frames it did not show. Each frame carries
            its capture stamp in its frame metadata.
    """

    def __init__(
        self,
        views: Mapping[str, type[Output]],
        emit: EmitViews,
    ) -> None:
        """Create an emitter with nothing queued and no task running."""
        self._views = dict(views)
        self._emit = emit
        self._pacing = ViewPacing()
        self._pending: dict[str, deque[tuple[InputFrame, float | None]]] = {
            camera: deque(maxlen=VIEW_QUEUE) for camera in self._views
        }
        self._ready = asyncio.Event()
        # Each camera's newest frame interval and when it was measured, so the
        # tick period follows the fastest camera still sending, whichever
        # cameras a given tick holds.
        self._cadence: dict[str, tuple[float, float]] = {}
        self._failed = False
        self._task: asyncio.Task[None] | None = None
        self.emitted: dict[str, int] = dict.fromkeys(self._views, 0)
        """Frames emitted on each view, by camera name."""
        self.dropped: dict[str, int] = dict.fromkeys(self._views, 0)
        """Frames each view dropped for a newer one of its camera before their tick, by camera."""

    def start(self) -> None:
        """Start the emitter task on the running event loop."""
        if self._views:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Stop the emitter task and drop the frames still queued.

        An emit in flight is abandoned; whatever it already handed over
        still plays.
        """
        if self._task is not None:
            self._task.cancel()
            await asyncio.wait({self._task})
            self._task = None
        for pending in self._pending.values():
            pending.clear()

    def offer(self, camera: str, frame: InputFrame) -> None:
        """Queue *frame* for *camera*'s view, if the camera has one, without waiting."""
        pending = self._pending.get(camera)
        if pending is None:
            return
        now = time.monotonic()
        interval = self._pacing.interval_s(camera, frame.capture_time_us, now)
        if interval is not None:
            self._cadence[camera] = (interval, now)
        if len(pending) == pending.maxlen:
            self.dropped[camera] += 1
        pending.append((frame, interval))
        self._ready.set()

    def _take_tick(self) -> list[tuple[str, InputFrame]]:
        """Take the newest frame queued for each view, counting the older ones dropped."""
        frames: list[tuple[str, InputFrame]] = []
        for camera, pending in self._pending.items():
            if not pending:
                continue
            self.dropped[camera] += len(pending) - 1
            frame, _ = pending[-1]
            pending.clear()
            frames.append((camera, frame))
        return frames

    def _tick_timing(self) -> tuple[float | None, bool]:
        """Return the tick period, and whether the queued frames go at once.

        The period is the shortest frame interval of the cameras sending, a
        camera sending while it sent a frame within
        :data:`MAX_VIEW_INTERVAL_S`; ``None`` when no camera is, and the
        chunk then plays at the model's ``fps``. It is also the chunk's
        playout interval, so a frame that goes at once keeps the fast
        cameras' rate.

        The frames go at once when a camera with a frame queued never had an
        interval measured, as at its first frames or for a camera slower than
        one frame per :data:`MAX_VIEW_INTERVAL_S`: its frames do not wait for
        a faster camera's pace. A camera whose interval was measured but went
        stale neither sends the frames at once nor counts in the period.
        """
        now = time.monotonic()
        intervals: list[float] = []
        emit_now = False
        for camera, pending in self._pending.items():
            cadence = self._cadence.get(camera)
            if cadence is None:
                emit_now = emit_now or bool(pending)
            elif now - cadence[1] <= MAX_VIEW_INTERVAL_S:
                intervals.append(cadence[0])
        return (min(intervals) if intervals else None), emit_now

    async def _run(self) -> None:
        """Emit a tick of the views' newest frames whenever one is queued, until cancelled."""
        last_tick: float | None = None
        while True:
            await self._ready.wait()
            self._ready.clear()
            if len(self._views) > 1:
                # The frames of one capture reach their readers a moment
                # apart; a short wait lets the others join the first's tick.
                await asyncio.sleep(VIEW_GATHER_S)
            # At most one tick per period of the fastest camera sending, so a
            # camera out of phase with it joins the next tick. The period is
            # looked at again on every frame queued meanwhile: a faster camera
            # that starts sending shortens the wait.
            while True:
                period, emit_now = self._tick_timing()
                if last_tick is None or emit_now or period is None:
                    break
                remaining = last_tick + period - time.monotonic()
                if remaining <= 0:
                    break
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._ready.wait(), remaining)
                self._ready.clear()
            frames = self._take_tick()
            if not frames:
                continue
            last_tick = time.monotonic()
            outputs = [
                view_output(self._views[camera], camera, f.data, f.capture_time_us)
                for camera, f in frames
            ]
            try:
                shown = await self._emit(outputs, period)
            except Exception:
                (logger.warning if not self._failed else logger.debug)(
                    "view frames not emitted", exc_info=True
                )
                self._failed = True
            else:
                if shown is False:
                    continue
                for camera, _ in frames:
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
