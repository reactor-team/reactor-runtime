"""Per-connection media pacer.

A model emits finished media in bursts, one :class:`MediaChunk` per inference,
at whatever rate its compute finishes; a client needs frames at a smooth, steady
cadence. :class:`MediaPacer` is the seam between the two on one WebRTC
connection: it takes the connection's share of each chunk, splits any batch into
single frames, and a dedicated thread drains them to the wire at the chunk's
declared rate. When the queue runs dry nothing is sent — the client keeps the
frame it has — and a single black frame marks each boundary (connection start,
or a flush) so the wire never replays stale content.

One pacer lives per connection and dies with it, so there is no cross-session
state to reset — a fresh connection starts with a fresh pacer. Everything above it hands the
pacer a chunk and never sees a frame.

Three stages::

    submit(MediaChunk)  ->  Queue  ->  pacing thread  ->  on_frame(MediaBundle)
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from reactor_runtime.core.values import (
    MediaBundle,
    MediaChunk,
    TrackData,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.transport.webrtc.frame_stages import FrameStageWindow

logger = logging.getLogger(__name__)

DEFAULT_FRAME_DIMENSIONS: tuple[int, int, int] = (720, 1280, 3)
"""Black-frame shape used until the first real video frame reveals the true size."""

FrameSink = Callable[[MediaBundle], None]
"""Receives one single-frame bundle per tick, at the pacer's cadence."""


class MediaPacer:
    """Drains submitted media to a wire at a steady FPS.

    The producer calls :meth:`submit`; a dedicated thread, started by
    :meth:`start`, delivers one frame per tick to the frame sink. When no new
    frame is ready nothing is sent — the client keeps its current frame;
    a single black frame stands in at each boundary (connection start, or a
    flush) before real media arrives.

    Args:
        video_tracks: The connection's outbound video tracks, used to synthesise
            black frames before the first real frame arrives.
        on_frame: The sink one single-frame bundle is handed to each tick.
        queue_depth: How many frames may sit queued between the model and the
            wire — the buffered-latency bound. Never applied below one chunk,
            so a model that batches always fits a whole chunk.
        fps: The initial pacing rate, used until the first chunk sets its own.
        stages: Where each video frame's wait for its tick is added up, as the
            ``output_pacing`` stage, or ``None`` to not time it.
    """

    def __init__(
        self,
        video_tracks: dict[str, TrackInfo],
        on_frame: FrameSink,
        *,
        queue_depth: int = 10,
        fps: float = 30.0,
        stages: FrameStageWindow | None = None,
    ) -> None:
        self._video_tracks = {
            name: info for name, info in video_tracks.items() if info.kind is TrackKind.VIDEO
        }
        self._on_frame = on_frame
        self._stages = stages

        # The queue is unbounded in itself; the depth is the bound, checked on
        # submit. The effective capacity never sits below one chunk, so a
        # batching model always fits a whole chunk regardless of the depth.
        # Each frame carries the time it was queued, to time its wait for its tick.
        self._queue: queue.Queue[tuple[MediaBundle, float]] = queue.Queue()
        self._depth = queue_depth
        # Signalled by the pacing thread after each dequeue so a blocking
        # submit (chunk.wait) can sleep until room opens instead of polling.
        self._room = threading.Condition()
        # Bumped by a flush of every track; a submit in flight notices and
        # abandons the rest of its chunk, so flushed content cannot trickle back in.
        self._epoch = 0
        # Bumped by every flush, with the count at the last flush of each track
        # a flush named: a submit in flight leaves those tracks out of the rest
        # of its chunk.
        self._flushes = 0
        self._track_flush_at: dict[str, int] = {}

        self._interval = 1.0 / fps if fps > 0 else 1.0 / 30.0

        self._thread: threading.Thread | None = None
        # The single source of truth for whether pacing runs: set = stopped.
        self._stop = threading.Event()
        self._stop.set()
        self._lifecycle_lock = threading.Lock()
        # Held for a whole tick, from taking the frame to handing it to the
        # sink, and by a flush that has to land between two ticks.
        self._dispatch_lock = threading.Lock()
        # Set once by stop(), under ``_room``: a stopped pacer is finished and
        # takes no more media. ``_stop`` cannot mark this, because it is also
        # set before start(), when submissions are still accepted.
        self._closed = False

        # One black frame marks a boundary (start of the connection, or a
        # flush); after it the pacer repeats the last metadata-carrying frame
        # (video only) as a gap-fill until new media arrives, so metadata
        # reaches the client even during brief underruns.
        self._boundary_black_pending = True
        # The video tracks the pending black frame covers, or ``None`` for all.
        self._black_tracks: frozenset[str] | None = None
        self._frame_dims: tuple[int, int, int] | None = None
        self._last_frame: MediaBundle | None = None

        # Frames the queue bound has cost this pacer, for the life of the
        # connection. A dropped frame takes its audio with it, so the count is
        # part of how a session reports its outbound media health.
        self._dropped_frames = 0

    @property
    def dropped_frames(self) -> int:
        """How many frames the queue bound has discarded, cumulatively."""
        return self._dropped_frames

    def submit(self, chunk: MediaChunk) -> int:
        """Split *chunk* into single frames, adopt its rate, and enqueue them.

        The pacing rate is updated to the chunk's ``fps`` so a dynamic-rate model
        paces at the throughput it is actually producing. The queue bound is the
        configured depth, never applied below one chunk, so a batching model
        always fits a whole chunk.

        When the chunk asks for backpressure (``chunk.wait``), a full queue makes
        this call wait until the pacing thread drains room — throttling the
        producer to the playout rate. Otherwise frames beyond the capacity are
        dropped from the tail, so a producer that prefers skipping to waiting
        never stalls.

        Args:
            chunk: A finished media chunk, possibly batched.

        Returns:
            The number of frames actually enqueued.
        """
        if chunk.fps > 0:
            self._interval = 1.0 / chunk.fps
        self._add_emit_stage(chunk)
        epoch = self._epoch
        flushes = self._flushes
        enqueued = 0
        aborted = False
        for frame in chunk.frames():
            # One authoritative bound: the configured depth, never below one
            # chunk so a batching model's whole chunk always fits. Re-read
            # each iteration so a concurrent set_depth applies mid-chunk.
            capacity = max(self._depth, chunk.n_frames)
            # The checks and the put share one critical section with stop(),
            # so a frame either lands before stop() drains the queue or is
            # refused.
            with self._room:
                if self._closed:
                    aborted = True
                    break
                if chunk.wait:
                    while (
                        not self._stop.is_set()
                        and self._epoch == epoch
                        and self._queue.qsize() >= capacity
                    ):
                        self._room.wait(timeout=0.1)
                    if self._stop.is_set() or self._epoch != epoch:
                        aborted = True
                        break
                else:
                    # A flush mid-chunk abandons the rest of it on this path too;
                    # the flushed run's tail must not trickle in after the cut.
                    if self._epoch != epoch:
                        aborted = True
                        break
                    if self._queue.qsize() >= capacity:
                        break
                kept = self._without_flushed(frame, flushes)
                if kept.tracks:
                    self._queue.put_nowait((kept, time.perf_counter()))
            enqueued += 1
        if enqueued < chunk.n_frames and not chunk.wait and not aborted:
            dropped = chunk.n_frames - enqueued
            self._dropped_frames += dropped
            logger.warning(
                "Media pacer queue full; dropped %d of %d frames",
                dropped,
                chunk.n_frames,
            )
        return enqueued

    def set_rate(self, fps: float) -> None:
        """Set the playout rate, re-pacing already-queued frames immediately.

        A subsequent chunk's own ``fps`` tag supersedes it, so this is the
        between-emits control rather than a pin.
        """
        if fps > 0:
            self._interval = 1.0 / fps

    def set_depth(self, depth: int) -> None:
        """Set the queue bound, waking any producer blocked on the old one."""
        if depth <= 0:
            return
        with self._room:
            self._depth = depth
            self._room.notify_all()

    def flush(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        """Drop queued frames, then cut playout to black or hold the last frame.

        The queue is drained and any producer blocked in a backpressure submit
        abandons the rest of its chunk, so none of the flushed content plays
        afterwards. Without *hold* the boundary black is re-armed and the next
        tick emits it. With *hold* nothing is sent until new media arrives, a
        boundary black still pending included, so the client keeps the frame
        it has. Either way the last frame is forgotten, and no gap-fill
        repeats it: the frame the pacer last handed over may still have been
        on its way to the wire, and a flush further down drops it.

        With *tracks*, only those tracks leave the queued frames, and a
        producer blocked in a backpressure submit carries on with the rest of
        its chunk without them; every other track plays on at its pace. A
        named video track is cut to black on the next tick, or with *hold*
        keeps its last frame, and stops being repeated as a gap-fill.

        A flush that must land between two ticks, so no frame taken before it
        is handed over after it, runs inside :meth:`between_ticks`.
        """
        with self._room:
            self._flushes += 1
            if tracks is None:
                self._epoch += 1
                while True:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break
                self._boundary_black_pending = not hold
                self._black_tracks = None
                self._last_frame = None
            else:
                for name in tracks:
                    self._track_flush_at[name] = self._flushes
                kept: list[tuple[MediaBundle, float]] = []
                while True:
                    try:
                        bundle, queued_at = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    bundle = bundle.without(tracks)
                    if bundle.tracks:
                        kept.append((bundle, queued_at))
                for item in kept:
                    self._queue.put_nowait(item)
                video = frozenset(
                    name
                    for name, info in self._video_tracks.items()
                    if name in tracks or info.name in tracks
                )
                if video:
                    if self._last_frame is not None:
                        self._last_frame = self._last_frame.without(video)
                    if not hold:
                        self._boundary_black_pending = True
                        pending = self._black_tracks
                        self._black_tracks = video if pending is None else pending | video
            self._room.notify_all()

    def between_ticks(self) -> threading.Lock:
        """Return the lock a tick holds from taking its frame to handing it over.

        Holding it keeps the pacing thread between two ticks, so a flush made
        while it is held, here and further down the wire, is one cut: nothing
        the pacer took before it reaches the sink after it.
        """
        return self._dispatch_lock

    def start(self) -> None:
        """Start the pacing thread, idempotently. A stopped pacer stays stopped."""
        with self._lifecycle_lock:
            if not self._stop.is_set() or self._closed:
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._pacing_loop, name="media-pacer")
            self._thread.start()

    def stop(self) -> None:
        """Stop the pacing thread, wait for it to finish, and release held media.

        Stopping is final: from then on :meth:`submit` enqueues nothing and
        :meth:`start` does nothing. Once the thread has stopped, the queued
        frames and the last delivered frame are dropped, also on a pacer that
        was never started. A frame is a view into the model's whole output
        array, so a stopped pacer that kept one would keep that array alive
        for as long as the pacer itself is reachable.

        Raises:
            RuntimeError: If the thread does not stop within two seconds.
        """
        with self._lifecycle_lock:
            self._stop.set()
            thread = self._thread
            self._thread = None
        # Refuse further media, and wake any producer blocked in a backpressure
        # submit, so teardown cannot deadlock behind a queue nobody will drain.
        with self._room:
            self._closed = True
            self._room.notify_all()
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                raise RuntimeError("media pacer thread did not stop within 2s")
        with self._room:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._last_frame = None

    def _pacing_loop(self) -> None:
        """Deliver one frame per tick at a steady cadence until stopped."""
        next_tick = time.perf_counter()
        try:
            while not self._stop.is_set():
                interval = self._interval
                self._emit_one_tick()
                next_tick += interval
                now = time.perf_counter()
                # If a stall (GC pause, slow sink) put the schedule more than a
                # full interval behind, resume at the next clean boundary rather
                # than rapid-firing catch-up frames.
                if next_tick < now - interval:
                    next_tick = now + interval
                self._sleep_until(next_tick)
        except Exception:
            logger.exception("Media pacer loop crashed")
            self._stop.set()

    def _add_emit_stage(self, chunk: MediaChunk) -> None:
        """Add ``emit`` for the chunk's video: the model's ``emit`` call until the chunk got here.

        A chunk with several frames counts once.
        """
        if self._stages is None or chunk.emitted_at is None:
            return
        ms = (time.perf_counter() - chunk.emitted_at) * 1000.0
        for data in chunk.bundle.tracks.values():
            if data.info.kind is TrackKind.VIDEO:
                self._stages.add(data.info.name, "emit", ms)

    def _emit_one_tick(self) -> None:
        """Emit the next queued frame, the boundary black, or a gap-fill repeat, as one step.

        The whole tick holds :meth:`between_ticks`, so a flush lands before the
        frame is taken or after it is handed over, never in between.
        """
        with self._dispatch_lock:
            self._emit_one_tick_locked()

    def _emit_one_tick_locked(self) -> None:
        """Emit the next queued frame, the boundary black, or a gap-fill repeat.

        A real frame is dispatched and remembered as the last frame. An empty
        queue after the boundary black repeats the last real frame (video only,
        with its metadata) as a gap-fill — audio is excluded to avoid replaying
        it as a stutter. The single boundary black marks a transition (connection
        start or flush) so the client moves off stale content exactly once; after
        a flush ``_last_frame`` is cleared, so the gap-fill stays silent until
        new media arrives.
        """
        try:
            item, queued_at = self._queue.get_nowait()
        except queue.Empty:
            item = None
        else:
            with self._room:
                self._room.notify_all()
            if self._stages is not None:
                waited_ms = (time.perf_counter() - queued_at) * 1000.0
                for data in item.tracks.values():
                    if data.info.kind is TrackKind.VIDEO:
                        self._stages.add(data.info.name, "output_pacing", waited_ms)

        if item is not None:
            video = item.get_tracks_by_kind(TrackKind.VIDEO)
            if video and video[0].data.ndim == 3:
                shape = video[0].data.shape
                self._frame_dims = (shape[0], shape[1], shape[2])
            if self._boundary_black_pending and self._black_tracks is not None:
                item = self._with_black(item, self._black_tracks)
            self._boundary_black_pending = False
            self._black_tracks = None
            self._last_frame = item
            self._dispatch(item)
        elif self._boundary_black_pending:
            self._boundary_black_pending = False
            black = self._black_bundle(self._black_tracks)
            self._black_tracks = None
            self._dispatch(black)
        elif self._last_frame is not None:
            # Only repeat as a gap-fill when the last frame carried metadata —
            # the goal is to keep metadata reaching the client during underruns,
            # not to repeat video the client already holds.
            video_only = self._video_only(self._last_frame)
            if any(t.metadata is not None for t in video_only.tracks.values()):
                self._dispatch(video_only)

    def _dispatch(self, bundle: MediaBundle) -> None:
        """Hand one frame to the sink, isolating its failure from the loop."""
        try:
            self._on_frame(bundle)
        except Exception:
            logger.exception("Media pacer frame sink raised; continuing")

    _SLEEP_CHUNK = 0.005

    def _sleep_until(self, deadline: float) -> None:
        """Sleep until *deadline*, waking immediately on stop.

        Waits in chunks down to ``_SLEEP_CHUNK`` then spin-waits the final stretch,
        since OS sleep granularity overshoots short sleeps by several milliseconds.
        """
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0 or self._stop.is_set():
                return
            if remaining > self._SLEEP_CHUNK and self._stop.wait(timeout=self._SLEEP_CHUNK):
                return

    @staticmethod
    def _video_only(bundle: MediaBundle) -> MediaBundle:
        """Return a copy of *bundle* carrying only its video tracks.

        A gap-fill repeats the last video frame but not its audio, which would
        otherwise be replayed and heard as a stutter. The video track is reused
        whole, metadata included: the repeat puts the same picture on the wire, so
        a client that reads metadata to interpret what it is looking at has to be
        told the same thing about it.
        """
        return MediaBundle(
            tracks={
                name: track
                for name, track in bundle.tracks.items()
                if track.info.kind is TrackKind.VIDEO
            }
        )

    def _without_flushed(self, frame: MediaBundle, flushes: int) -> MediaBundle:
        """*frame* without the tracks flushed since the flush count *flushes*."""
        if self._flushes == flushes:
            return frame
        return frame.without({name for name, at in self._track_flush_at.items() if at > flushes})

    def _with_black(self, item: MediaBundle, tracks: frozenset[str]) -> MediaBundle:
        """*item* with a black frame on each of *tracks* it carries no frame for."""
        black = self._black_bundle(tracks)
        missing = {
            name: data
            for name, data in black.tracks.items()
            if name not in item.tracks and data.info.name not in item.tracks
        }
        if not missing:
            return item
        return MediaBundle(tracks={**item.tracks, **missing})

    def _black_bundle(self, tracks: frozenset[str] | None = None) -> MediaBundle:
        """Build a black frame for each outbound video track, or for each of *tracks*."""
        dims = self._frame_dims or DEFAULT_FRAME_DIMENSIONS
        black = np.zeros(dims, dtype=np.uint8)
        return MediaBundle(
            tracks={
                name: TrackData(info=info, data=black)
                for name, info in self._video_tracks.items()
                if tracks is None or name in tracks or info.name in tracks
            }
        )
