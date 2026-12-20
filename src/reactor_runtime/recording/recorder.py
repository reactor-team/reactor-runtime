"""The local recorder.

A standalone runtime records the model's output to local disk and serves the
clips straight back over HTTP, with no object store in the loop. The recorder
taps the runtime's media fan-out through :meth:`Recorder.on_chunk`, encodes the
frames into fMP4 HLS segments under a per-recording directory, and answers the
clip-manifest math behind ``GET /clips``.

A clip request resolves immediately to a marker range and a path-only playlist
URL the client polls; the bytes for the boundary segment may still be in flight.
Separately, once that boundary segment has actually landed on disk the recorder
notifies an external consumer (the runner journals it on ``/events``), so a
director learns a clip is genuinely fetchable rather than merely requested.

A segment is fetchable as soon as it is on disk under its final name, which
:class:`~reactor_runtime.recording.chunk_encoder.ChunkEncoder`'s output
contract makes it only once whole, at the next segment boundary. A model that
stops emitting (a pause, say) would leave a requested clip's boundary segment open
indefinitely, so the recorder seals it instead: once the output has been idle
for longer than the model's own cadence and a clip is waiting, it closes the
encoder, which writes the segment out at its real length, and moves the timeline
up to the next boundary. The next frame opens a fresh encoder there. Every
segment index keeps covering the stretch of the grid it names; the skipped
remainder of the sealed segment carries no media.
"""

from __future__ import annotations

import math
import queue
import re
import shutil
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import urlencode

import numpy as np
import numpy.typing as npt

from reactor_runtime.core import MediaBundle, MediaChunk, RecordingConfig, TrackKind
from reactor_runtime.log import get_logger
from reactor_runtime.recording.chunk_encoder import (
    ChunkEncoder,
    EncoderStoppedError,
    part_init_filename,
)
from reactor_runtime.recording.markers import MarkerBookkeeper, end_segment

logger = get_logger(__name__)

# The fixed frame rate the recorded media is encoded at. A chunk's frames are
# resampled onto this grid from the chunk's own rate, so the recorded PTS derives
# from the model's declared cadence rather than the wall-clock arrival time — a
# model that runs slower or faster than real time still records at true duration.
RECORDING_FPS = 30

# How many grid frames may sit queued between the model thread and the encoder.
# Never applied below one emission's worth, so a model that batches always fits
# a whole emission: the queue absorbs a burst and drains it between emissions,
# rather than gating the burst at its own depth.
_FEED_DEPTH = 4
# How long one emission may wait, in total, for the encoder to make room. Bounds
# the producer's exposure to a wedged encoder: past the deadline the rest of the
# emission is counted and abandoned, so a stalled recording costs the recording
# rather than the session.
_FEED_WAIT_SECONDS = 1.0
# How long stop() waits for the frames already queued to reach the encoder
# before it closes the encoder anyway. Past it, the rest of the queue is lost
# rather than teardown waiting on an encoder that has fallen behind.
_DRAIN_SECONDS = 1.0
# How often the feed reports dropped frames. An encoder that stays behind loses
# frames on every emission, so the count is carried on every recording's summary
# and only the periodic warning is rate-limited.
_DROP_LOG_INTERVAL_SECONDS = 5.0
# How much audio may sit in the jitter buffer on top of the emission just handed
# over, in grid slots. A model's audio is framed on its own boundaries rather
# than the video's, so an emission carries a little more or less than its slots
# drain; two slots absorb that wobble without the buffer running dry on the
# short ones. Past that the audio belongs to frames the encoder was too far
# behind to take — their video is not in the recording, so pairing it with later
# video would hold the rest of the session that far out of sync.
_AUDIO_BACKLOG_FRAMES = 2

_INIT_FILENAME = "init.mp4"
# Written into a recording's directory once it is finished, with every segment
# on disk. It starts the recording's retention window.
_COMPLETE_MARKER = ".complete"
# Written instead when the recording ended with its final segment unclosed. That
# segment never reaches its final name, so a range ending in it is gone rather
# than pending; the marker ages the recording out like a finished one.
_INCOMPLETE_MARKER = ".incomplete"
_END_MARKERS = (_COMPLETE_MARKER, _INCOMPLETE_MARKER)
# Written when a seal fixes where the next part starts, before any of its frames
# are encoded, so the segments from there on are known to need that part's init
# checked against ``init.mp4`` before they are served.
_PART_MARKER_GLOB = "part_*.start"
_PART_MARKER_PATTERN = "part_{:05d}.start"
_HLS_MEDIA_TYPE = "application/vnd.apple.mpegurl"

# How long a finished recording is kept on disk before it is reaped. Clips stay
# fetchable for a window after the session ends — long enough for a client to
# pull the last snap — then the directory is deleted so recordings do not
# accumulate across the sequential sessions one process serves, and a later
# session cannot read an earlier one's bytes. Only a finished recording (one
# that carries its completion marker) ages out; the live one is never touched.
_RETENTION_SECONDS = 300.0
# How often the reaper sweeps the recordings root for aged-out directories.
_REAP_INTERVAL_SECONDS = 30.0
# How long the output must sit idle, at least, before a waiting clip's open
# segment is sealed. The bound that applies is usually the cadence below: a
# model hands frames over in emissions, and the gap between two of them is not
# a pause.
_IDLE_MIN_SECONDS = 1.0
# How many of the model's own emission intervals the output must stay idle for
# before a waiting clip's segment is sealed. Above one, so an emission that runs
# a little late is not taken for a pause; sealing mid-stream would cost the
# recording a gap of up to a segment.
_IDLE_CADENCE_FACTOR = 1.5
# How many of the latest gaps between emissions the cadence is read from. A
# pause is one long gap among regular ones, so a robust middle of a few recent
# gaps follows the model's cadence without being stretched by a pause.
_CADENCE_WINDOW = 5
# A recording id is a lowercase UUID. Validating an id against this shape before
# joining it onto the recordings root closes the path-traversal vector on
# ``start`` (which empties the directory) and on ``/clips`` and
# ``/clips/chunks/{id}/{file}``.
_SESSION_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
# init plus the zero-padded fMP4 segments the encoder produces; anything else is
# not a recording artifact. A segment still being written carries a ``.tmp``
# suffix, so it never matches.
_CHUNK_FILENAME_RE = re.compile(r"^(init\.mp4|chunk_\d{5}\.m4s)$")

_AudioArray = npt.NDArray[Any]
_FeedItem = tuple[npt.NDArray[Any], _AudioArray | None]


class _Slot(Enum):
    """The answer to asking the feed queue for room for one grid frame.

    Separates the two reasons room is refused, because only one of them is a
    fact about the recording's health: frames abandoned because the encoder is
    behind are the recording losing media, while frames abandoned because the
    recording is stopping are teardown and say nothing about the encoder.
    """

    TAKEN = "taken"
    """There is room; the frame can be queued."""
    FULL = "full"
    """The encoder is behind, and any wait the chunk asked for has run out."""
    WINDING_DOWN = "winding_down"
    """The recording is stopping, so the rest of the emission is moot."""


class RecorderError(Exception):
    """Base for a clip request the recorder cannot serve."""


class RecorderDisabledError(RecorderError):
    """Recording is off, was never started, or the encoder crashed."""


class NoMediaYetError(RecorderDisabledError):
    """A clip was requested before the first real frame was recorded."""


class ClipSessionGoneError(Exception):
    """The addressed recording is unknown or has aged out (an HTTP 410)."""


@dataclass(frozen=True)
class ClipResult:
    """The immediate, pollable outcome of a clip or recording request.

    The recorder returns this without waiting for the boundary segment to close,
    so ``end_marker`` may point inside a segment ffmpeg is still writing. The
    client polls ``playlist_url`` until the manifest endpoint answers ``200``.

    Markers are positions on the recording's segment grid. A recording sealed
    while the model was idle skips the rest of the sealed segment, up to
    ``chunk_seconds`` per seal, and that skipped stretch holds no media. So
    ``end_marker - start_marker`` can exceed the media a clip holds, and a full
    recording's ``end_marker`` counts every skipped stretch. Use the markers to
    address segments, not to measure duration.

    Attributes:
        session_id: The recording id the clip belongs to.
        kind: ``"snap"`` for a tail clip, ``"recording"`` for the whole session.
        start_marker: Clip start, in seconds on the recording timeline.
        end_marker: Clip end, in seconds on the recording timeline.
        now_marker: The timeline position when the request was resolved.
        predicted_ready_at_ms: Unix epoch in milliseconds when the boundary
            segment is expected to be servable: when the media timeline
            reaches the next segment boundary, or at once when the model is
            already idle and the segment is about to be sealed.
        playlist_url: A path-only ``/clips?...`` URL the client absolutises.
    """

    session_id: str
    kind: str
    start_marker: float
    end_marker: float
    now_marker: float
    predicted_ready_at_ms: int
    playlist_url: str

    def to_dict(self) -> dict[str, Any]:
        """Return the clip as a plain dict for wire encoding and journalling."""
        return {
            "session_id": self.session_id,
            "kind": self.kind,
            "start_marker": self.start_marker,
            "end_marker": self.end_marker,
            "now_marker": self.now_marker,
            "predicted_ready_at_ms": self.predicted_ready_at_ms,
            "playlist_url": self.playlist_url,
        }


@dataclass(frozen=True)
class ClipManifest:
    """A ready HLS manifest body (an HTTP 200)."""

    body: str
    media_type: str = _HLS_MEDIA_TYPE


@dataclass(frozen=True)
class Pending:
    """The boundary segment has not landed yet (an HTTP 202 with a retry hint)."""

    retry_after: int = 2


@dataclass(frozen=True)
class Gone:
    """The addressed recording is unknown, has aged out, or never closed the range (an HTTP 410)."""


ClipReadyCallback = Callable[[ClipResult], None]
"""Notified once a requested clip's boundary segment is on disk."""

ChunkReadyCallback = Callable[[str, int], None]
"""Notified with ``(recording_id, idx)`` once a recording segment has closed."""


class Recorder:
    """Records one session's output and serves its clips from local disk.

    Owned by the runner and constructed from the recording config. The runner
    calls :meth:`start` on the session-start boundary and :meth:`stop` on close;
    in between, the recorder taps the model's output buffer, encodes fMP4
    segments, and answers :meth:`request_clip` / :meth:`request_recording` for
    the wire and :meth:`manifest` / :meth:`chunk_path` for the ``/clips`` routes.

    Recording is best-effort: an encoder failure disables the recorder for the
    rest of the session and surfaces as a failed clip request, but never breaks
    the media path it taps.

    A clip requested while the model is not emitting is served without waiting
    for the model to resume: the open segment is sealed once the output has
    been idle for longer than the model's cadence, and the recording continues
    at the next segment boundary when frames return.
    """

    def __init__(
        self,
        config: RecordingConfig,
        *,
        on_clip_ready: ClipReadyCallback | None = None,
        on_chunk_ready: ChunkReadyCallback | None = None,
    ) -> None:
        """Bind the recorder to its config and the readiness notifications.

        Args:
            config: The recorder's tunables, including the directory clips are
                written under.
            on_clip_ready: Called when a requested clip's boundary segment lands
                on disk, on a recorder-owned thread.
            on_chunk_ready: Called with ``(recording_id, idx)`` when a recording
                segment has closed, on a recorder-owned thread, so the recording
                can be mirrored as it is produced.
        """
        self._config = config
        self._on_clip_ready = on_clip_ready
        self._on_chunk_ready = on_chunk_ready
        # The recordings root is materialised on the first start, so a disabled
        # recorder (the common case) never creates a directory.
        self._root: Path | None = None

        self._session_id: str | None = None
        self._session_dir: Path | None = None
        self._markers: MarkerBookkeeper | None = None
        self._encoder: ChunkEncoder | None = None
        self._video_track: str | None = None
        self._audio_track: str | None = None
        self._audio_sample_rate = 48_000
        self._has_audio = False
        self._started = False
        self._disabled = False

        # The queue is unbounded in itself; the depth is the bound, checked as
        # each frame is queued. The effective capacity never sits below one
        # emission, so a batching model always fits a whole emission.
        self._feed_queue: queue.Queue[_FeedItem | None] = queue.Queue()
        # Signalled by the feed worker after each dequeue so a producer waiting
        # for room sleeps until the encoder takes a frame instead of polling.
        self._feed_room = threading.Condition()
        self._feed_thread: threading.Thread | None = None
        self._feed_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None
        self._watch_stop = threading.Event()
        # The process-lifetime reaper that ages finished recordings out of the
        # root. Started once the root is materialised and stopped by close(); it
        # outlives any one session, so it is not reset between them.
        self._reaper_thread: threading.Thread | None = None
        self._reaper_stop = threading.Event()
        # Orders a start's claim of the active directory against the reaper's
        # decision to delete one, so a sweep already in flight when a session
        # starts cannot remove the directory that session has just claimed.
        self._reaper_lock = threading.Lock()

        self._pending: list[tuple[int, ClipResult]] = []
        self._pending_lock = threading.Lock()

        # Held by the model thread while it hands an emission over, and taken
        # without waiting by the feed worker to seal an idle segment, so a seal
        # never interleaves with an emission: the timeline the seal reads and
        # moves is the one the encoder has fully written.
        self._emission_lock = threading.Lock()
        # The segment the next encoder starts at, and the size the first one
        # opened at; both carry a recording across a seal.
        self._next_segment = 0
        self._frame_size: tuple[int, int] | None = None
        # When the model last handed frames over, and how far apart its
        # emissions run, which is what tells a pause from the gap between two
        # emissions.
        self._last_emission_at: float | None = None
        self._emission_gaps: deque[float] = deque(maxlen=_CADENCE_WINDOW)
        self._emission_interval = 0.0
        self._last_emission_media = 0.0
        # The segments this recording's later parts start at, and each part's
        # init checked against the first one's once it was on disk. The live
        # recording knows both, so serving it does not list or read the
        # directory on every poll.
        self._part_starts: list[int] = []
        self._part_verdicts: dict[int, _PartInit] = {}
        # Whether this session already reported a later part whose init differs
        # from the first one's, so the error is logged once.
        self._part_mismatch_logged = False

        # The highest media-segment index already announced as closed, and whether
        # the init segment has been, so each segment is announced exactly once.
        # Guarded so the watch thread and a concurrent stop never double-announce.
        self._announced_init = False
        self._announced_chunk_idx = -1
        self._chunk_lock = threading.Lock()

        self._dropped_frames = 0
        # When the feed last warned about dropped frames. Zero until it has, so
        # the first loss of a session is always reported.
        self._dropped_logged_at = 0.0
        # Fractional grid frames carried between chunks so resampling a chunk's
        # own rate onto the fixed recording grid accumulates no rounding drift.
        self._grid_debt = 0.0
        self._audio_jitter_buf: list[_AudioArray] = []
        self._audio_buffered_samples = 0

    @property
    def enabled(self) -> bool:
        """Whether recording is turned on by config."""
        return self._config.enabled

    @property
    def recording(self) -> bool:
        """Whether a session is being recorded: started and not yet stopped."""
        return self._started

    @property
    def disabled(self) -> bool:
        """Whether the recorder cannot currently serve a clip request."""
        # Read once: a seal on the feed worker can clear it between two reads.
        encoder = self._encoder
        return self._disabled or not self._started or (encoder is not None and encoder.failed)

    # -- lifecycle ------------------------------------------------------------

    def start(self, session_id: str) -> None:
        """Begin recording the session's output under *session_id*.

        The recording is stored and addressed under *session_id*: a director
        passes the platform's session id so a clip is fetched by the same id the
        platform stores it under, and a session started without one is given a
        freshly minted id so sequential recordings never share a directory.
        Opens the recording directory and starts the feed and watch workers;
        frames arrive through :meth:`on_chunk`, fed by the runner's media
        fan-out. The start log lists explicitly selected tracks; tracks chosen
        automatically are logged when the first output resolves them. A no-op
        when recording is disabled or already running.

        Args:
            session_id: The id this recording is stored and addressed under.

        Raises:
            ValueError: If *session_id* is not a lowercase UUID. The id names a
                directory the start empties, so an id like ``../weights`` or an
                absolute path must never reach the filesystem.
        """
        if not self._config.enabled or self._started:
            return
        if not _SESSION_ID_RE.match(session_id):
            raise ValueError(f"a recording id must be a lowercase UUID, got {session_id!r}")
        self._reset_session_state()
        if self._root is None:
            self._root = (
                Path(self._config.recording_dir)
                if self._config.recording_dir
                else Path(tempfile.mkdtemp(prefix="reactor-recordings-"))
            )
            self._root.mkdir(parents=True, exist_ok=True)
        self._ensure_reaper()
        self._session_id = session_id
        # A session recorded under an id used before would inherit that run's
        # files: its completion marker reads as finished, its part markers
        # would misattribute this run's segments, and its segments would be
        # served as this run's before they are written. So the directory
        # starts empty. Claiming and emptying it under the reaper's lock makes
        # the pair atomic against a sweep, so neither a sweep in flight nor a
        # later one can delete a live recording.
        with self._reaper_lock:
            self._session_dir = self._root / self._session_id
            shutil.rmtree(self._session_dir, ignore_errors=True)
            self._session_dir.mkdir(parents=True, exist_ok=True)
        self._markers = MarkerBookkeeper()
        self._feed_stop.clear()
        self._watch_stop.clear()
        self._feed_thread = threading.Thread(
            target=self._feed_loop, name="recording-feed", daemon=True
        )
        self._watch_thread = threading.Thread(
            target=self._watch_loop, name="recording-watch", daemon=True
        )
        self._feed_thread.start()
        self._watch_thread.start()
        self._started = True
        logger.info(
            "recorder started",
            recording_id=self._session_id,
            session_id=session_id,
            dir=str(self._session_dir),
            tracks=list(
                dict.fromkeys(
                    track
                    for track in (self._config.video_track, self._config.audio_track)
                    if track is not None
                )
            )
            or "chosen from the model's first output",
        )

    def stop(self) -> None:
        """Stop recording, finalise the directory, and release the encoder.

        Blocks while the encoder shuts down and the workers join, so the runner
        runs it off the event loop. The recording directory is left in place so
        its clips stay fetchable after the session ends.
        """
        if not self._started:
            return
        self._disabled = True
        self._feed_stop.set()
        self._feed_queue.put_nowait(None)
        # Release a producer parked on a full queue, so teardown cannot wait
        # behind an encoder that has already stopped draining.
        with self._feed_room:
            self._feed_room.notify_all()
        feed_thread = self._feed_thread
        self._feed_thread = None
        # The stop sentinel sits behind every queued frame, so the feed worker
        # encodes them all before it exits. Closing the encoder only after that
        # keeps the end of the session in the recording.
        if feed_thread is not None:
            feed_thread.join(timeout=_DRAIN_SECONDS)
            if feed_thread.is_alive():
                logger.warning(
                    "recorder encoder fell behind at stop; closing it with frames still queued",
                    session_id=self._session_id,
                    queued=self._feed_queue.qsize(),
                )
        # A seal holds the emission lock until its encoder has closed, so taking
        # it here waits out a seal still writing its segment instead of closing
        # the same encoder a second time and finalising before the first close
        # has written its trailer.
        with self._emission_lock:
            encoder = self._encoder
            closed = encoder.stop() if encoder is not None else True
        if feed_thread is not None:
            feed_thread.join(timeout=2.0)
        # Mark the recording finished so its final segment is servable, then fire
        # any clip whose boundary has now landed before the watcher winds down. An
        # output the encoder could not close is marked incomplete instead: its
        # final segment is never announced or served.
        if self._session_dir is not None:
            try:
                marker = _COMPLETE_MARKER if closed else _INCOMPLETE_MARKER
                (self._session_dir / marker).write_text("")
            except OSError:
                logger.exception(
                    "failed to write recording completion marker",
                    session_id=self._session_id,
                )
        self._fire_ready_chunks()
        self._fire_ready_clips()
        self._watch_stop.set()
        watch_thread = self._watch_thread
        self._watch_thread = None
        if watch_thread is not None:
            watch_thread.join(timeout=2.0)
        self._started = False
        # session_id is named explicitly, like the start's: the recorder outlives
        # the session's ambient log context, which the model retires at its own
        # session-ended dispatch, so a record written on the way out — this one,
        # the marker and callback failures, the feed thread's exit — attributes
        # itself.
        logger.info(
            "recorder stopped",
            recording_id=self._session_id,
            session_id=self._session_id,
            dropped=self._dropped_frames,
        )

    def close(self) -> None:
        """Stop the retention reaper. Idempotent; safe when never started.

        The reaper outlives any one session, so the runner calls this once on
        process teardown rather than on each session's stop. Blocks briefly while
        the reaper thread joins, so the runner runs it off the event loop.
        """
        self._reaper_stop.set()
        reaper = self._reaper_thread
        self._reaper_thread = None
        if reaper is not None:
            reaper.join(timeout=2.0)

    # -- retention ------------------------------------------------------------

    def _ensure_reaper(self) -> None:
        """Start the retention reaper once the root exists, at most once."""
        if self._reaper_thread is not None:
            return
        self._reaper_stop.clear()
        self._reaper_thread = threading.Thread(
            target=self._reap_loop, name="recording-reaper", daemon=True
        )
        self._reaper_thread.start()

    def _reap_loop(self) -> None:
        """Sweep aged-out recordings from the root until close() stops the reaper."""
        while not self._reaper_stop.is_set():
            try:
                self._reap_expired(time.time())
            except Exception:
                logger.exception("recording reaper sweep failed")
            self._reaper_stop.wait(_REAP_INTERVAL_SECONDS)

    def _reap_expired(self, now: float) -> None:
        """Delete every finished recording whose retention window has passed.

        A recording ages out once its end marker, complete or incomplete, is
        older than the retention window. The live session's directory is skipped outright, and a
        recording still in progress carries no marker anyway, so an active
        recording is never removed no matter how long the session runs.

        Each directory is judged and deleted under the same lock a start claims
        the active directory with, and the active directory is read inside that
        lock rather than once per sweep. A sweep that began before a session
        started therefore sees the claim, and a directory is only ever deleted
        while it is unclaimed.
        """
        root = self._root
        if root is None:
            return
        for session_dir in root.iterdir():
            if not session_dir.is_dir():
                continue
            with self._reaper_lock:
                if session_dir == self._session_dir:
                    continue
                finished_at = _ended_at(session_dir)
                if finished_at is None:
                    continue
                if now - finished_at <= _RETENTION_SECONDS:
                    continue
                shutil.rmtree(session_dir, ignore_errors=True)
            logger.info("reaped aged-out recording", recording_id=session_dir.name)

    def _reset_session_state(self) -> None:
        """Clear per-session state so a restart never inherits the last session."""
        self._encoder = None
        self._disabled = False
        self._video_track = None
        self._audio_track = None
        self._audio_sample_rate = 48_000
        self._has_audio = False
        self._dropped_frames = 0
        self._dropped_logged_at = 0.0
        self._grid_debt = 0.0
        self._audio_jitter_buf = []
        self._audio_buffered_samples = 0
        self._next_segment = 0
        self._frame_size = None
        self._last_emission_at = None
        self._emission_gaps.clear()
        self._emission_interval = 0.0
        self._last_emission_media = 0.0
        self._part_starts = []
        self._part_verdicts = {}
        self._part_mismatch_logged = False
        with self._pending_lock:
            self._pending = []
        with self._chunk_lock:
            self._announced_init = False
            self._announced_chunk_idx = -1
        self._drain_feed_queue()

    # -- media fan-out tap ----------------------------------------------------

    def on_chunk(self, chunk: MediaChunk) -> None:
        """Feed one emitted media chunk to the recording.

        Called on the model thread by the runner's media fan-out. The chunk's
        frames are resampled from the chunk's own rate onto the fixed recording
        grid (:data:`RECORDING_FPS`): the chunk represents ``n_frames / fps``
        seconds of media, which is ``that * RECORDING_FPS`` grid frames, so a
        model producing at a rate other than the grid still records at true
        duration. Fractional grid frames carry across chunks so the resampling
        accumulates no drift. The timeline advances by the media actually fed,
        not by wall-clock, so a pause simply stops advancing rather than
        recording dead air.

        The feed queue holds at least a whole emission, so handing a batch over
        costs the model thread nothing while the encoder keeps up. Once the
        queue is full the chunk decides, exactly as it does at the wire: a chunk
        that asks for backpressure (``chunk.wait``) makes this call wait for
        room, bounded by :data:`_FEED_WAIT_SECONDS` across the emission, and one
        that prefers skipping has its overflow dropped and counted. Only the
        encoder falling behind is counted: an emission cut short because the
        recording is stopping is teardown, and reporting it would put phantom
        losses on the summary :meth:`stop` logs.
        """
        if self.disabled:
            return
        with self._emission_lock:
            self._feed_chunk(chunk)

    def _feed_chunk(self, chunk: MediaChunk) -> None:
        """Hand one emission to the feed queue; the body of :meth:`on_chunk`."""
        markers = self._markers
        if markers is None:
            return
        bundle = chunk.bundle
        if self._encoder is None:
            self._build_encoder(bundle)
            if self._encoder is None:
                return
        frames = self._video_frames(bundle)
        if not frames:
            return
        fps = chunk.fps if chunk.fps > 0 else float(RECORDING_FPS)
        self._note_emission(len(frames) / fps)
        if self._has_audio:
            self._buffer_audio(bundle)
        self._grid_debt += (len(frames) / fps) * RECORDING_FPS
        grid_frames = int(self._grid_debt)
        self._grid_debt -= grid_frames
        audio_target = round(self._audio_sample_rate / RECORDING_FPS) if self._has_audio else 0
        # One authoritative bound, never below the emission being queued, so the
        # burst a batching model hands over always fits.
        capacity = max(_FEED_DEPTH, grid_frames)
        deadline = time.monotonic() + _FEED_WAIT_SECONDS
        fed = 0
        outcome = _Slot.TAKEN
        for i in range(grid_frames):
            outcome = self._claim_slot(capacity, wait=chunk.wait, deadline=deadline)
            if outcome is not _Slot.TAKEN:
                break
            video_data = frames[i * len(frames) // grid_frames]
            audio_data = self._take_audio(audio_target) if self._has_audio else None
            self._feed_queue.put_nowait((video_data, audio_data))
            fed += 1
        if outcome is _Slot.FULL:
            self._count_dropped(grid_frames - fed, grid_frames)
        if fed:
            markers.advance(fed / RECORDING_FPS)

    def _note_emission(self, media_seconds: float) -> None:
        """Record when an emission arrived and how far apart emissions run.

        The interval is the larger of the model's wall-time cadence and the
        media the emission carries, so a model slower than real time is judged
        by its actual cadence and one faster than real time by the media it
        buffers ahead. The cadence is the shortest of the first few gaps, then
        the median of the latest ones: a pause is one long gap among regular
        ones and moves neither, while a regular cadence slower than the idle
        floor is learned from its first gap rather than taken for a pause.
        """
        now = time.monotonic()
        last = self._last_emission_at
        if last is not None:
            self._emission_gaps.append(now - last)
        gaps = self._emission_gaps
        if not gaps:
            cadence = 0.0
        elif len(gaps) < 3:
            cadence = min(gaps)
        else:
            cadence = median(gaps)
        self._emission_interval = max(media_seconds, cadence)
        self._last_emission_at = now
        self._last_emission_media = media_seconds

    def _claim_slot(self, capacity: int, *, wait: bool, deadline: float) -> _Slot:
        """Ask the feed queue for room for one more grid frame.

        A chunk that asks for backpressure waits for the encoder to take a
        frame, until *deadline* passes; one that does not reports the full queue
        immediately so its caller can drop. A recording that is stopping answers
        :attr:`_Slot.WINDING_DOWN` on either path, so teardown is never counted
        against the encoder.
        """
        if self._feed_queue.qsize() < capacity:
            return _Slot.TAKEN
        if self._feed_stop.is_set() or self._disabled:
            return _Slot.WINDING_DOWN
        if not wait:
            return _Slot.FULL
        with self._feed_room:
            while self._feed_queue.qsize() >= capacity:
                if self._feed_stop.is_set() or self._disabled:
                    return _Slot.WINDING_DOWN
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return _Slot.FULL
                self._feed_room.wait(timeout=min(remaining, 0.1))
        return _Slot.TAKEN

    def _count_dropped(self, dropped: int, offered: int) -> None:
        """Record the frames an emission could not hand over, and say so.

        Every dropped frame reaches the count, which the recording reports when
        it stops; the warning itself is rate-limited so an encoder that stays
        behind reports the loss periodically rather than once per emission.
        """
        self._dropped_frames += dropped
        now = time.monotonic()
        if now - self._dropped_logged_at < _DROP_LOG_INTERVAL_SECONDS:
            return
        self._dropped_logged_at = now
        logger.warning(
            "recorder feed queue full; dropping frames from an emission",
            dropped=dropped,
            offered=offered,
            dropped_total=self._dropped_frames,
        )

    def _video_frames(self, bundle: MediaBundle) -> list[npt.NDArray[Any]]:
        """Split the recorded video track into single ``(H, W, 3)`` frames.

        A batched track ``(N, H, W, 3)`` becomes ``N`` frames; an unbatched one
        is a single frame. Empty when the bundle carries no video.
        """
        track = bundle.get_track(self._video_track) if self._video_track is not None else None
        if track is None:
            videos = bundle.get_tracks_by_kind(TrackKind.VIDEO)
            track = videos[0] if videos else None
        if track is None:
            return []
        data = track.data
        if data.ndim == 4:
            return [data[i] for i in range(data.shape[0])]
        return [data]

    def _build_encoder(self, bundle: MediaBundle) -> None:
        """Spawn the encoder from a real frame, resolving the tracks on the first.

        The tracks, whether audio is recorded, and its sample rate are resolved
        once per session, from the first emission. A later part, opened after a
        seal, reuses them whatever the emission that opens it carries: they
        decide the init segment, and every part must match the first one's.
        """
        if self._video_track is None:
            self._resolve_tracks(bundle)
            if self._video_track is None:
                return
        assert self._session_dir is not None
        self._encoder = ChunkEncoder(
            output_dir=self._session_dir,
            config=self._config,
            has_audio=self._has_audio,
            audio_sample_rate=self._audio_sample_rate,
            frame_rate=RECORDING_FPS,
            first_segment=self._next_segment,
            frame_size=self._frame_size,
        )

    def _resolve_tracks(self, bundle: MediaBundle) -> None:
        """Pick the output tracks to record from the first emitted *bundle*."""
        video_name = self._config.video_track
        if video_name is None or bundle.get_track(video_name) is None:
            videos = bundle.get_tracks_by_kind(TrackKind.VIDEO)
            if not videos:
                logger.warning(
                    "recorder disabled: recording requires an output video track; none found",
                    tracks=[],
                )
                self._disabled = True
                return
            video_name = videos[0].info.name
        self._video_track = video_name

        audio_name = self._config.audio_track
        audio_td = bundle.get_track(audio_name) if audio_name is not None else None
        if audio_name is None:
            audios = bundle.get_tracks_by_kind(TrackKind.AUDIO)
            audio_td = audios[0] if audios else None
            audio_name = audio_td.info.name if audio_td is not None else None
        self._audio_track = audio_name
        self._has_audio = audio_name is not None and audio_td is not None
        if self._has_audio and audio_td is not None and audio_td.info.rate > 0:
            self._audio_sample_rate = int(audio_td.info.rate)
        tracks = [video_name, *([audio_name] if self._has_audio else [])]
        logger.info("recorder recording output tracks", tracks=tracks)

    def _feed_loop(self) -> None:
        """Drain the feed queue into the encoder, disabling on encoder failure.

        Each item is a video frame and the audio samples for its grid slot, both
        already sized to the recording grid, so the worker only writes bytes and
        the encoder's PTS derives from the fixed input frame rate.
        """
        while True:
            if self._feed_stop.is_set() and self._feed_queue.empty():
                return
            try:
                item = self._feed_queue.get(timeout=0.1)
            except queue.Empty:
                self._seal_if_stalled()
                continue
            # Room opened the moment the frame left the queue, so a producer
            # waiting on capacity is released before the encode, not after it.
            with self._feed_room:
                self._feed_room.notify_all()
            if item is None:
                return
            encoder = self._encoder
            if encoder is None:
                continue
            video, audio = item
            try:
                encoder.feed_video(video)
                if self._has_audio and audio is not None:
                    encoder.feed_audio(audio)
            except EncoderStoppedError:
                # stop() closed the encoder past its drain deadline. The
                # recording is already finalised, so this is not a failure.
                self._drain_feed_queue()
                return
            except Exception:
                logger.exception(
                    "recorder encoder feed failed; disabling recording",
                    session_id=self._session_id,
                )
                self._disabled = True
                self._drain_feed_queue()
                return

    def _seal_if_stalled(self) -> None:
        """Seal the open segment when a clip waits on it and the model has gone quiet.

        Runs on the feed worker, the only thread that drives the encoder, while
        the feed queue is empty. The emission lock is only tried, never waited
        on: an emission in progress means the model is not idle.
        """
        encoder = self._encoder
        if encoder is None or self._feed_stop.is_set() or not self._idle():
            return
        if not self._clip_is_waiting():
            return
        if not self._emission_lock.acquire(blocking=False):
            return
        try:
            if self._encoder is encoder and self._feed_queue.empty() and self._idle():
                self._seal(encoder)
        finally:
            self._emission_lock.release()

    def _idle_after(self) -> float:
        """Return how long the output must stay silent before it counts as idle."""
        return max(_IDLE_MIN_SECONDS, _IDLE_CADENCE_FACTOR * self._emission_interval)

    def _idle(self) -> bool:
        """Return whether the model has been silent for longer than its cadence."""
        last = self._last_emission_at
        if last is None:
            return False
        return time.monotonic() - last >= self._idle_after()

    def _clip_is_waiting(self) -> bool:
        """Return whether a requested clip's boundary segment is still open."""
        session_dir = self._session_dir
        if session_dir is None:
            return False
        with self._pending_lock:
            boundaries = [idx for idx, _ in self._pending]
        return any(not self._boundary_ready(session_dir, idx) for idx in boundaries)

    def _seal(self, encoder: ChunkEncoder) -> None:
        """Close *encoder*, which writes its open segment out, and skip to the next boundary.

        Closing writes the open segment out at the length actually recorded, so
        it is fetchable once this returns. The timeline then moves up to the
        next boundary, where the next emission opens a fresh encoder, so segment
        indices keep naming the same stretch of the grid. Audio still buffered
        belongs to video before the seal and is dropped rather than paired with
        what follows it.
        """
        markers = self._markers
        session_dir = self._session_dir
        if markers is None or session_dir is None or markers.now_marker() <= 0:
            return
        frame_size = encoder.frame_size
        if not encoder.stop():
            logger.error(
                "recorder could not seal an idle segment; disabling recording",
                session_id=self._session_id,
            )
            self._disabled = True
            return
        idle_at = markers.now_marker()
        next_segment = markers.skip_to_boundary(self._config.chunk_seconds)
        sealed = next_segment - 1
        try:
            (session_dir / _PART_MARKER_PATTERN.format(next_segment)).write_text("")
            self._part_starts.append(next_segment)
        except OSError:
            logger.exception(
                "failed to mark where the next recording part starts",
                session_id=self._session_id,
                segment=next_segment,
            )
        self._encoder = None
        self._next_segment = next_segment
        # An encoder that never opened knows no size; the one carried stands.
        self._frame_size = frame_size or self._frame_size
        self._grid_debt = 0.0
        self._audio_jitter_buf = []
        self._audio_buffered_samples = 0
        logger.info(
            "recorder sealed an idle segment for a waiting clip",
            session_id=self._session_id,
            segment=sealed,
            sealed_at=round(idle_at, 3),
            resumes_at=float(next_segment * self._config.chunk_seconds),
        )

    def _buffer_audio(self, bundle: MediaBundle) -> None:
        """Append a chunk's audio to the jitter buffer, keeping the newest samples.

        The whole chunk's audio is buffered once; :meth:`_take_audio` then pulls a
        grid slot's worth per recorded frame, so the audio DTS tracks the video
        PTS regardless of how the chunk's frames map onto the grid.

        The bound is one authoritative limit, never applied below the emission
        just appended, so however much audio a model hands over at once, all of
        it is kept and the grid slots that drain it find real samples rather than
        silence. Above the emission sits :data:`_AUDIO_BACKLOG_FRAMES` of slack
        and no more, which keeps each emission's video paired with its own audio:
        trimming takes the oldest samples, so audio orphaned by frames the
        encoder never took is discarded with them instead of displacing the
        audio that belongs to the video still to be fed.
        """
        if self._audio_track is None:
            return
        track = bundle.get_track(self._audio_track)
        if track is None or track.data.size == 0:
            return
        flat = np.ascontiguousarray(track.data, dtype=np.int16).reshape(-1)
        self._audio_jitter_buf.append(flat)
        self._audio_buffered_samples += int(flat.size)
        slack = _AUDIO_BACKLOG_FRAMES * round(self._audio_sample_rate / RECORDING_FPS)
        cap = int(flat.size) + slack
        while self._audio_buffered_samples > cap:
            head = self._audio_jitter_buf[0]
            drop = self._audio_buffered_samples - cap
            if int(head.size) <= drop:
                self._audio_jitter_buf.pop(0)
                self._audio_buffered_samples -= int(head.size)
            else:
                self._audio_jitter_buf[0] = head[drop:]
                self._audio_buffered_samples -= drop

    def _take_audio(self, target: int) -> _AudioArray | None:
        """Pull exactly *target* samples from the jitter buffer, padding silence."""
        if target <= 0:
            return None
        out = np.zeros(target, dtype=np.int16)
        filled = 0
        while filled < target and self._audio_jitter_buf:
            head = self._audio_jitter_buf[0]
            take = min(int(head.size), target - filled)
            out[filled : filled + take] = head[:take]
            filled += take
            if take == int(head.size):
                self._audio_jitter_buf.pop(0)
            else:
                self._audio_jitter_buf[0] = head[take:]
            self._audio_buffered_samples -= take
        return out.reshape(1, -1)

    def _drain_feed_queue(self) -> None:
        """Discard every queued feed item, releasing anyone waiting for room."""
        while True:
            try:
                self._feed_queue.get_nowait()
            except queue.Empty:
                break
        with self._feed_room:
            self._feed_room.notify_all()

    # -- clip / recording requests --------------------------------------------

    def request_clip(self, duration_seconds: float) -> ClipResult:
        """Resolve a snap-clip of the last *duration_seconds* of output.

        Returns immediately with ``end_marker`` at the current timeline position,
        so the boundary segment may still be in flight; the client polls
        ``/clips`` until it lands.

        Raises:
            RecorderDisabledError: If recording is off or the encoder crashed.
            NoMediaYetError: If no real frame has been recorded yet.
            ValueError: If *duration_seconds* is not positive.
        """
        markers = self._require_started_markers()
        capped = min(float(duration_seconds), float(self._config.clip_max_seconds))
        if capped <= 0:
            raise ValueError("duration_seconds must be positive")
        start, end = markers.compute_clip_range(capped)
        return self._build_result("snap", start, end)

    def request_recording(self) -> ClipResult:
        """Resolve a request for the whole session so far.

        Same promise-then-poll semantics as :meth:`request_clip`.

        Raises:
            RecorderDisabledError: If recording is off or the encoder crashed.
            NoMediaYetError: If no real frame has been recorded yet.
        """
        markers = self._require_started_markers()
        start, end = markers.compute_recording_range()
        return self._build_result("recording", start, end)

    def _require_started_markers(self) -> MarkerBookkeeper:
        """Return the live marker bookkeeper, or raise why a clip cannot be served."""
        if self.disabled:
            raise RecorderDisabledError("recorder disabled or encoder crashed")
        markers = self._markers
        if markers is None or not markers.recording_started:
            raise NoMediaYetError("no media generated yet")
        return markers

    def _build_result(self, kind: str, start: float, end: float) -> ClipResult:
        """Assemble a :class:`ClipResult` and register its boundary for readiness."""
        markers = self._markers
        assert markers is not None
        assert self._session_id is not None
        now = markers.now_marker()
        cs = float(self._config.chunk_seconds)
        wait_s = max(0.0, (math.floor(now / cs) + 1) * cs - now) if cs > 0 else 0.0
        last = self._last_emission_at
        if self._idle():
            # The model has already gone quiet, so the open segment is sealed on
            # the feed worker's next pass rather than when media reaches the
            # boundary.
            wait_s = 0.0
        elif last is not None and time.monotonic() - last > self._last_emission_media:
            # More wall time has passed since the last emission than the media
            # it carried, so the media-time boundary is optimistic: a model that
            # has stopped serves the clip only at the seal, once it goes idle.
            wait_s = max(wait_s, last + self._idle_after() - time.monotonic())
        predicted_ready_at_ms = round((time.time() + wait_s) * 1000)
        query = urlencode(
            {"session_id": self._session_id, "start": f"{start:.3f}", "end": f"{end:.3f}"}
        )
        clip = ClipResult(
            session_id=self._session_id,
            kind=kind,
            start_marker=start,
            end_marker=end,
            now_marker=now,
            predicted_ready_at_ms=predicted_ready_at_ms,
            playlist_url=f"/clips?{query}",
        )
        with self._pending_lock:
            self._pending.append((_boundary_index(end, self._config.chunk_seconds), clip))
        return clip

    # -- clip-ready notification ----------------------------------------------

    def _watch_loop(self) -> None:
        """Poll for landed segments and notify ready clips and closed chunks."""
        while not self._watch_stop.is_set():
            self._fire_ready_chunks()
            self._fire_ready_clips()
            self._watch_stop.wait(0.1)

    def _fire_ready_clips(self) -> None:
        """Notify the consumer for every pending clip whose boundary has landed.

        Selection and removal happen under a single lock hold, so each pending
        clip is claimed by exactly one caller: ``stop()`` and the watch thread can
        run this concurrently without both firing the same clip (and journalling a
        duplicate ``clip_ready`` fact). Callbacks fire outside the lock, on only the
        entries this caller removed.
        """
        session_dir = self._session_dir
        if session_dir is None:
            return
        with self._pending_lock:
            ready = [
                entry for entry in self._pending if self._boundary_ready(session_dir, entry[0])
            ]
            for entry in ready:
                self._pending.remove(entry)
        callback = self._on_clip_ready
        if callback is None:
            return
        for _, clip in ready:
            try:
                callback(clip)
            except Exception:
                logger.exception("clip-ready callback raised", session_id=self._session_id)

    def _fire_ready_chunks(self) -> None:
        """Announce every recording segment that has closed since the last poll.

        Walks the closed media segments in order (and the init segment once it is
        readable), notifying the consumer once per segment so a recording can be
        mirrored as it is produced. A segment counts as closed the same way the
        clip manifest treats it: its file is on disk under its final name.
        """
        session_dir = self._session_dir
        recording_id = self._session_id
        callback = self._on_chunk_ready
        if session_dir is None or recording_id is None or callback is None:
            return
        ready: list[int] = []
        with self._chunk_lock:
            if not self._announced_init and self._init_ready(session_dir):
                self._announced_init = True
                ready.append(-1)
            while self._boundary_ready(session_dir, self._announced_chunk_idx + 1):
                self._announced_chunk_idx += 1
                ready.append(self._announced_chunk_idx)
            next_idx = self._announced_chunk_idx + 1
            if (
                not self._part_mismatch_logged
                and self._part_verdict(session_dir, next_idx) is _PartInit.MISMATCH
            ):
                self._part_mismatch_logged = True
                self._disabled = True
                logger.error(
                    "a resumed recording part wrote an init that differs from init.mp4; "
                    "disabling recording and withholding its segments",
                    session_id=recording_id,
                    segment=next_idx,
                )
        for idx in ready:
            try:
                callback(recording_id, idx)
            except Exception:
                logger.exception("chunk-ready callback raised", session_id=recording_id)

    # -- HTTP serving ---------------------------------------------------------

    def manifest(self, session_id: str, start: float, end: float) -> ClipManifest | Pending | Gone:
        """Resolve a marker range into an HLS manifest, a pending hint, or gone.

        Args:
            session_id: The recording id the clip belongs to.
            start: Clip start in seconds on the recording timeline.
            end: Clip end in seconds on the recording timeline.

        Returns:
            A :class:`ClipManifest` once the boundary segment is on disk, a
            :class:`Pending` while it is still in flight, or :class:`Gone` when
            the recording is unknown or aged out, or ended without closing the
            boundary segment.

        Raises:
            ValueError: If the marker range is malformed.
        """
        if self._root is None or not _SESSION_ID_RE.match(session_id):
            return Gone()
        if not (math.isfinite(start) and start >= 0):
            raise ValueError("start must be a finite non-negative number")
        if not (math.isfinite(end) and end > start):
            raise ValueError("end must be a finite number greater than start")
        cs = self._config.chunk_seconds
        if cs <= 0:
            return Gone()
        session_dir = self._root / session_id
        if not session_dir.is_dir():
            return Gone()
        chunk_start_idx = max(0, math.floor(start / cs))
        chunk_end_idx = max(chunk_start_idx, end_segment(end, cs))
        if not self._boundary_ready(session_dir, chunk_end_idx):
            # A recording that ended incomplete will never close this boundary,
            # and a part whose init differs from the first one's cannot be
            # decoded with the init the manifest names.
            if (session_dir / _INCOMPLETE_MARKER).is_file():
                return Gone()
            if self._part_verdict(session_dir, chunk_end_idx) is _PartInit.MISMATCH:
                return Gone()
            return Pending()
        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:7",
            f"#EXT-X-TARGETDURATION:{cs}",
            "#EXT-X-PLAYLIST-TYPE:VOD",
            f'#EXT-X-MAP:URI="/clips/chunks/{session_id}/{_INIT_FILENAME}"',
        ]
        for idx in range(chunk_start_idx, chunk_end_idx + 1):
            lines.append(f"#EXTINF:{cs:.3f},")
            lines.append(f"/clips/chunks/{session_id}/chunk_{idx:05d}.m4s")
        lines.append("#EXT-X-ENDLIST")
        return ClipManifest(body="\n".join(lines) + "\n")

    def chunk_path(self, session_id: str, filename: str) -> Path | None:
        """Resolve a chunk URL to the file on disk that backs it.

        Args:
            session_id: The recording id from the URL path.
            filename: The segment file name from the URL path.

        Returns:
            The path to serve, or ``None`` when the file name is not a recording
            artifact or the segment does not exist.

        Raises:
            ClipSessionGoneError: If the recording id is malformed or unknown.
        """
        if self._root is None or not _SESSION_ID_RE.match(session_id):
            raise ClipSessionGoneError(session_id)
        session_dir = self._root / session_id
        if not session_dir.is_dir():
            raise ClipSessionGoneError(session_id)
        if not _CHUNK_FILENAME_RE.match(filename):
            return None
        path = session_dir / filename
        return path if path.is_file() else None

    def _boundary_ready(self, session_dir: Path, boundary_idx: int) -> bool:
        """Return whether the boundary segment is on disk and closed."""
        if not self._init_ready(session_dir):
            return False
        # A segment under its final name is closed (ChunkEncoder's output contract).
        boundary = session_dir / f"chunk_{boundary_idx:05d}.m4s"
        if not boundary.is_file():
            return False
        return self._part_verdict(session_dir, boundary_idx) is _PartInit.OK

    def _part_verdict(self, session_dir: Path, segment: int) -> _PartInit:
        """Check *segment*'s part init as :func:`_part_init` does, from memory when live.

        The live recording's parts are the ones its own seals started, and a
        part's init, once written, does not change, so its verdict is kept; a
        recording from an earlier session is read from disk.
        """
        if session_dir != self._session_dir:
            return _part_init(session_dir, segment)
        part = _part_of(tuple(self._part_starts), segment)
        verdict = self._part_verdicts.get(part)
        if verdict is None:
            verdict = _check_part(session_dir, part)
            if verdict is not _PartInit.PENDING:
                self._part_verdicts[part] = verdict
        return verdict

    @staticmethod
    def _init_ready(session_dir: Path) -> bool:
        """Return whether the init segment carries its codec headers yet."""
        # Init is filled before segment 0 gets its final name (ChunkEncoder's
        # output contract), so segment 0 under that name proves init whole.
        init = session_dir / _INIT_FILENAME
        try:
            if init.stat().st_size == 0:
                return False
        except OSError:
            return False
        return (session_dir / "chunk_00000.m4s").is_file()


class _PartInit(Enum):
    """Whether the segment's part can be decoded with the served ``init.mp4``."""

    OK = "ok"
    """The segment belongs to the first part, or its part's init matches."""
    PENDING = "pending"
    """The segment's part has not written its init yet."""
    MISMATCH = "mismatch"
    """The segment's part wrote an init that differs from ``init.mp4``."""


def _part_init(session_dir: Path, segment: int) -> _PartInit:
    """Check the init of the part *segment* was encoded in against ``init.mp4``.

    Parts are found from the markers a seal writes before a part's first frame,
    so a segment is attributed to its part even while that part's init has not
    reached the disk.
    """
    starts = []
    for marker in session_dir.glob(_PART_MARKER_GLOB):
        try:
            starts.append(int(marker.name.removeprefix("part_").removesuffix(".start")))
        except ValueError:
            continue
    return _check_part(session_dir, _part_of(starts, segment))


def _part_of(starts: Iterable[int], segment: int) -> int:
    """Return the first segment of the part *segment* was encoded in, 0 for the first."""
    return max((start for start in starts if start <= segment), default=0)


def _check_part(session_dir: Path, part: int) -> _PartInit:
    """Check the init of the part starting at segment *part* against ``init.mp4``."""
    if part == 0:
        return _PartInit.OK
    try:
        part_init = (session_dir / part_init_filename(part)).read_bytes()
        first_init = (session_dir / _INIT_FILENAME).read_bytes()
    except OSError:
        return _PartInit.PENDING
    if not part_init:
        return _PartInit.PENDING
    return _PartInit.OK if part_init == first_init else _PartInit.MISMATCH


def _ended_at(session_dir: Path) -> float | None:
    """Return when the recording in *session_dir* ended, or ``None`` if it has not."""
    for name in _END_MARKERS:
        try:
            return (session_dir / name).stat().st_mtime
        except OSError:
            continue
    return None


def _boundary_index(end: float, chunk_seconds: int) -> int:
    """Return the index of the segment that contains the clip's end marker."""
    return end_segment(end, chunk_seconds)
