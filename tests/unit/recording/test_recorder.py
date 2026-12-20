import contextlib
import logging
import os
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt
import pytest

from reactor_runtime.core import (
    MediaBundle,
    MediaChunk,
    RecordingConfig,
    TrackData,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.recording import (
    ClipManifest,
    ClipResult,
    ClipSessionGoneError,
    Gone,
    NoMediaYetError,
    Pending,
    Recorder,
    RecorderDisabledError,
)
from reactor_runtime.recording import recorder as recorder_module
from reactor_runtime.recording.chunk_encoder import part_init_filename
from reactor_runtime.recording.recorder import (
    _AUDIO_BACKLOG_FRAMES,
    _DRAIN_SECONDS,
    _FEED_DEPTH,
    _FEED_WAIT_SECONDS,
    _RETENTION_SECONDS,
    RECORDING_FPS,
)

_SID = "00000000-0000-0000-0000-000000000001"
# Ceiling on how long a deliberately stalled encoder stays stalled. Well above
# the deadline the tests measure, and absolute rather than per-frame, so a
# regression that waits forever fails in seconds instead of hanging the suite.
_WEDGE_TIMEOUT_SECONDS = 10.0


def _serving_recorder(root: Path) -> Recorder:
    """A recorder whose serving root is *root*, for file-driven manifest tests."""
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=4))
    recorder._root = root
    return recorder


def _write_segments(root: Path, *names: str) -> Path:
    session_dir = root / _SID
    session_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (session_dir / name).write_bytes(b"data")
    return session_dir


# -- manifest serving ------------------------------------------------------


def test_manifest_serves_a_closed_range(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s", "chunk_00001.m4s")
    result = recorder.manifest(_SID, 0.0, 4.0)
    assert isinstance(result, ClipManifest)
    assert "#EXT-X-MAP" in result.body
    assert f"/clips/chunks/{_SID}/chunk_00000.m4s" in result.body
    assert result.body.endswith("#EXT-X-ENDLIST\n")


def test_manifest_is_pending_while_the_boundary_is_being_written(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    # The encoder writes a segment under a temporary name until it is whole.
    _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s", "chunk_00001.m4s.tmp")
    assert isinstance(recorder.manifest(_SID, 0.0, 8.0), Pending)


def test_manifest_serves_a_segment_as_soon_as_it_is_written(tmp_path: Path) -> None:
    # The boundary segment has no successor and the recording is not finished:
    # its file under the final name is enough.
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s")
    assert isinstance(recorder.manifest(_SID, 0.0, 3.667), ClipManifest)


def test_manifest_never_serves_the_final_segment_of_an_incomplete_recording(
    tmp_path: Path,
) -> None:
    # The encoder could not close the output, so the last segment never reached
    # its final name. A range ending there is gone, not pending forever; earlier
    # ranges are still served.
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s", "chunk_00001.m4s.tmp", ".incomplete")
    assert isinstance(recorder.manifest(_SID, 0.0, 4.0), ClipManifest)
    assert isinstance(recorder.manifest(_SID, 0.0, 8.0), Gone)


def test_manifest_waits_for_init_to_carry_its_headers(tmp_path: Path) -> None:
    # The encoder creates init empty and fills it as the first segment ends.
    recorder = _serving_recorder(tmp_path)
    session_dir = _write_segments(tmp_path, "chunk_00000.m4s")
    (session_dir / "init.mp4").write_bytes(b"")
    assert isinstance(recorder.manifest(_SID, 0.0, 4.0), Pending)


def test_manifest_is_gone_for_an_unknown_recording(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    assert isinstance(recorder.manifest(_SID, 0.0, 4.0), Gone)


def test_manifest_is_gone_for_a_malformed_id(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    assert isinstance(recorder.manifest("not-a-uuid", 0.0, 4.0), Gone)


@pytest.mark.parametrize(("start", "end"), [(-1.0, 4.0), (4.0, 4.0), (5.0, 4.0)])
def test_manifest_rejects_a_bad_range(tmp_path: Path, start: float, end: float) -> None:
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s", "chunk_00001.m4s")
    with pytest.raises(ValueError, match="must be a finite"):
        recorder.manifest(_SID, start, end)


# -- chunk serving ---------------------------------------------------------


def test_chunk_path_resolves_an_existing_segment(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    session_dir = _write_segments(tmp_path, "init.mp4")
    assert recorder.chunk_path(_SID, "init.mp4") == session_dir / "init.mp4"


def test_chunk_path_rejects_a_non_artifact_name(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4")
    assert recorder.chunk_path(_SID, "secrets.txt") is None


def test_chunk_path_never_serves_a_segment_being_written(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s.tmp")
    assert recorder.chunk_path(_SID, "chunk_00000.m4s.tmp") is None
    assert recorder.chunk_path(_SID, "chunk_00000.m4s") is None


def test_chunk_path_is_none_for_a_missing_segment(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    _write_segments(tmp_path, "init.mp4")
    assert recorder.chunk_path(_SID, "chunk_00009.m4s") is None


def test_chunk_path_raises_for_a_malformed_id(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    with pytest.raises(ClipSessionGoneError):
        recorder.chunk_path("../etc", "init.mp4")


def test_chunk_path_raises_for_an_unknown_recording(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    with pytest.raises(ClipSessionGoneError):
        recorder.chunk_path(_SID, "init.mp4")


# -- clip requests ---------------------------------------------------------


def test_request_clip_on_a_disabled_recorder_fails() -> None:
    recorder = Recorder(RecordingConfig(enabled=False))
    with pytest.raises(RecorderDisabledError):
        recorder.request_clip(5.0)


def test_request_clip_before_any_media_fails(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        with pytest.raises(NoMediaYetError):
            recorder.request_clip(5.0)
    finally:
        recorder.stop()


def test_request_clip_resolves_to_a_pollable_result(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        assert recorder._markers is not None
        recorder._markers.advance(1.0)
        clip = recorder.request_clip(30.0)
        assert clip.kind == "snap"
        assert clip.session_id == recorder._session_id
        assert clip.playlist_url.startswith("/clips?")
        assert clip.predicted_ready_at_ms > 0
    finally:
        recorder.stop()


def test_request_recording_covers_the_whole_session(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        assert recorder._markers is not None
        recorder._markers.advance(1.0)
        clip = recorder.request_recording()
        assert clip.kind == "recording"
        assert clip.start_marker == 0.0
    finally:
        recorder.stop()


def test_recorder_stop_names_its_session(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    # The recorder's stop outlives the session's ambient log context, which the
    # model retires at its own session-ended dispatch, so the final record
    # attributes itself the way "recorder started" already does.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    with caplog.at_level(logging.INFO, logger="reactor_runtime.recording.recorder"):
        recorder.stop()
    stops = [r for r in caplog.records if r.message == "recorder stopped"]
    assert stops
    fields = getattr(stops[-1], "reactor_fields", {})
    assert fields["session_id"] == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def test_recorder_start_names_the_explicitly_selected_tracks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = Recorder(
        RecordingConfig(
            enabled=True,
            recording_dir=str(tmp_path),
            video_track="observation",
            audio_track="sound",
        )
    )
    with caplog.at_level(logging.INFO, logger="reactor_runtime.recording.recorder"):
        recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        record = next(record for record in caplog.records if record.message == "recorder started")
        assert (
            getattr(record, "reactor_fields")["tracks"]  # noqa: B009 — dynamic LogRecord fields
            == ["observation", "sound"]
        )
    finally:
        recorder.stop()


def test_recorder_names_resolved_tracks_and_explicitly_records_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = Recorder(RecordingConfig(enabled=True))
    with caplog.at_level(logging.INFO, logger="reactor_runtime.recording.recorder"):
        recorder._resolve_tracks(_av_bundle(64, 64))
        record = caplog.records[-1]
        assert record.message == "recorder recording output tracks"
        assert (
            getattr(record, "reactor_fields")["tracks"]  # noqa: B009 — dynamic LogRecord fields
            == ["main_video", "main_audio"]
        )

        for bundle in (MediaBundle(tracks={}), _audio_bundle()):
            recorder._resolve_tracks(bundle)
            record = caplog.records[-1]
            assert (
                record.message
                == "recorder disabled: recording requires an output video track; none found"
            )
            assert (
                getattr(record, "reactor_fields")["tracks"]  # noqa: B009 — dynamic LogRecord fields
                == []
            )


def test_request_clip_rejects_a_non_positive_duration(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        assert recorder._markers is not None
        recorder._markers.advance(1.0)
        with pytest.raises(ValueError, match="positive"):
            recorder.request_clip(0.0)
    finally:
        recorder.stop()


def test_a_landed_clip_notifies_the_consumer(tmp_path: Path) -> None:
    fired: list[ClipResult] = []
    recorder = Recorder(
        RecordingConfig(enabled=True, recording_dir=str(tmp_path)),
        on_clip_ready=fired.append,
    )
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        assert recorder._markers is not None
        assert recorder._session_dir is not None
        recorder._markers.advance(1.0)
        clip = recorder.request_clip(30.0)
        # The boundary segment lands once the encoder has written it whole.
        for name in ("init.mp4", "chunk_00000.m4s"):
            (recorder._session_dir / name).write_bytes(b"data")
        recorder._fire_ready_clips()
        assert fired == [clip]
    finally:
        recorder.stop()


def test_a_landed_clip_fires_once_under_concurrent_callers(tmp_path: Path) -> None:
    # stop() and the watch thread can both call _fire_ready_clips at once; a
    # clip whose boundary has landed must still be announced exactly once.
    fired: list[ClipResult] = []
    recorder = Recorder(
        RecordingConfig(enabled=True, chunk_seconds=4),
        on_clip_ready=fired.append,
    )
    session_dir = _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s", "chunk_00001.m4s")
    recorder._root = tmp_path
    recorder._session_dir = session_dir
    recorder._session_id = _SID
    clip = ClipResult(
        session_id=_SID,
        kind="snap",
        start_marker=0.0,
        end_marker=4.0,
        now_marker=4.0,
        predicted_ready_at_ms=0,
        playlist_url="/clips?x",
    )
    recorder._pending.append((0, clip))

    threads = [threading.Thread(target=recorder._fire_ready_clips) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert fired == [clip]


# -- chunk announcements ---------------------------------------------------


def test_closed_chunks_are_announced_in_order(tmp_path: Path) -> None:
    fired: list[tuple[str, int]] = []
    recorder = _serving_recorder(tmp_path)
    recorder._on_chunk_ready = lambda rec, idx: fired.append((rec, idx))
    session_dir = _write_segments(tmp_path, "init.mp4", "chunk_00000.m4s", "chunk_00001.m4s.tmp")
    recorder._session_dir = session_dir
    recorder._session_id = _SID

    # init and chunk 0 are written; chunk 1 is still under its temporary name.
    recorder._fire_ready_chunks()
    assert fired == [(_SID, -1), (_SID, 0)]

    # chunk 1 is announced once it is renamed; earlier segments are not again.
    (session_dir / "chunk_00001.m4s.tmp").rename(session_dir / "chunk_00001.m4s")
    recorder._fire_ready_chunks()
    assert fired == [(_SID, -1), (_SID, 0), (_SID, 1)]


def test_init_is_announced_with_the_first_segment(tmp_path: Path) -> None:
    # The encoder creates init empty and fills it before it renames the first
    # segment, so init is announced together with segment 0, never before.
    fired: list[tuple[str, int]] = []
    recorder = _serving_recorder(tmp_path)
    recorder._on_chunk_ready = lambda rec, idx: fired.append((rec, idx))
    session_dir = _write_segments(tmp_path, "chunk_00000.m4s.tmp")
    (session_dir / "init.mp4").write_bytes(b"")
    recorder._session_dir = session_dir
    recorder._session_id = _SID

    recorder._fire_ready_chunks()
    (session_dir / "init.mp4").write_bytes(b"data")
    recorder._fire_ready_chunks()
    assert fired == []

    (session_dir / "chunk_00000.m4s.tmp").rename(session_dir / "chunk_00000.m4s")
    recorder._fire_ready_chunks()
    assert fired == [(_SID, -1), (_SID, 0)]


def test_disabled_recorder_never_starts(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=False, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    assert recorder._session_dir is None


# -- the encode path --------------------------------------------------------


def _video_bundle() -> MediaBundle:
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    info = TrackInfo(
        name="main_video", kind=TrackKind.VIDEO, rate=30.0, direction=TrackDirection.OUT
    )
    return MediaBundle(tracks={"main_video": TrackData(info=info, data=frame)})


def _av_bundle(width: int, height: int) -> MediaBundle:
    """A bundle at a real output size, with the audio slot that pairs with it."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    video = TrackInfo(
        name="main_video", kind=TrackKind.VIDEO, rate=30.0, direction=TrackDirection.OUT
    )
    audio = TrackInfo(
        name="main_audio", kind=TrackKind.AUDIO, rate=48_000.0, direction=TrackDirection.OUT
    )
    samples = np.zeros((1, 1600), dtype=np.int16)
    return MediaBundle(
        tracks={
            "main_video": TrackData(info=video, data=frame),
            "main_audio": TrackData(info=audio, data=samples),
        }
    )


def _audio_bundle() -> MediaBundle:
    bundle = _av_bundle(64, 64)
    return MediaBundle(tracks={"main_audio": bundle.tracks["main_audio"]})


def _batched_bundle(n_frames: int, fps: float = float(RECORDING_FPS)) -> MediaBundle:
    """A batched video track, the shape a model that emits several frames hands over."""
    data = np.zeros((n_frames, 64, 64, 3), dtype=np.uint8)
    info = TrackInfo(
        name="main_video", kind=TrackKind.VIDEO, rate=fps, direction=TrackDirection.OUT
    )
    return MediaBundle(tracks={"main_video": TrackData(info=info, data=data)})


def _batched_av_bundle(n_frames: int, rate: int = 48_000, first: int = 1) -> MediaBundle:
    """A batched emission carrying the audio that spans its frames.

    The samples count up, so a recorded slot names the position it came from and
    a failure prints where the audio it holds was taken from: a test can tell
    audio that was dropped from audio that merely moved. The ramp is folded well
    inside ``int16`` rather than run to its limit, so it stays a rising count
    instead of wrapping into negatives partway through a long emission. *first*
    starts the count elsewhere, so two emissions can be told apart by value.
    """
    video = TrackInfo(
        name="main_video",
        kind=TrackKind.VIDEO,
        rate=float(RECORDING_FPS),
        direction=TrackDirection.OUT,
    )
    audio = TrackInfo(
        name="main_audio", kind=TrackKind.AUDIO, rate=float(rate), direction=TrackDirection.OUT
    )
    n_samples = n_frames * round(rate / RECORDING_FPS)
    samples = (np.arange(n_samples) % 30_000 + first).astype(np.int16).reshape(1, -1)
    return MediaBundle(
        tracks={
            "main_video": TrackData(
                info=video, data=np.zeros((n_frames, 64, 64, 3), dtype=np.uint8)
            ),
            "main_audio": TrackData(info=audio, data=samples),
        }
    )


def _queued_audio(recorder: Recorder) -> npt.NDArray[Any]:
    """Every audio sample sitting in the feed queue, in the order it was queued."""
    slots = [audio for _, audio in list(recorder._feed_queue.queue) if audio is not None]
    if not slots:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate([slot.reshape(-1) for slot in slots])


def _park_feed_worker(recorder: Recorder) -> None:
    """Stop the feed worker so nothing drains what `on_chunk` queues."""
    recorder._feed_stop.set()
    feed_thread = recorder._feed_thread
    assert feed_thread is not None
    feed_thread.join(timeout=2.0)


def _saturate(recorder: Recorder, depth: int) -> None:
    """Fill the feed queue to *depth*, the capacity an emission of that size sees."""
    for _ in range(depth):
        recorder._feed_queue.put_nowait((np.zeros((4, 4, 3), dtype=np.uint8), None))


@contextlib.contextmanager
def _wedged_encoder(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, bundle: MediaBundle | None = None
) -> Iterator[None]:
    """Stall the encoder so the feed worker can never open room in the queue.

    ``_feed_stop`` is left clear, so a full queue is refused for the reason the
    refusal exists — the encoder is behind — rather than short-circuited by the
    recording winding down. The worker takes one frame and stalls inside the
    encoder, so saturating one frame past the emission's capacity leaves the
    queue full for as long as this context is open.

    *bundle* is the emission the encoder is built from, which decides whether the
    recording has an audio track at all; pass one carrying audio to wedge a
    recording that buffers it.
    """
    recorder._build_encoder(bundle if bundle is not None else _batched_bundle(1))
    encoder = recorder._encoder
    assert encoder is not None
    stalled = threading.Event()
    give_up_at = time.monotonic() + _WEDGE_TIMEOUT_SECONDS

    def stall(frame: Any) -> None:
        stalled.wait(max(0.0, give_up_at - time.monotonic()))

    monkeypatch.setattr(encoder, "feed_video", stall)
    try:
        yield
    finally:
        # Released before the recorder is stopped, so teardown never waits out
        # the stall and a failed assertion cannot hang the suite.
        stalled.set()


def test_a_batched_emission_reaches_the_timeline_whole(tmp_path: Path) -> None:
    # A model that batches hands over more frames at once than the queue's own
    # depth. The bound is never applied below the emission being queued, so the
    # whole batch is taken; a queue that gated at its depth instead would keep a
    # fraction of every emission and record a fraction of the media produced.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _park_feed_worker(recorder)
        n_frames = _FEED_DEPTH * 8

        recorder.on_chunk(
            MediaChunk(
                bundle=_batched_bundle(n_frames),
                fps=float(RECORDING_FPS),
                n_frames=n_frames,
                wait=True,
            )
        )

        assert recorder._feed_queue.qsize() == n_frames
        assert recorder._dropped_frames == 0
        markers = recorder._markers
        assert markers is not None
        assert markers.now_marker() == pytest.approx(n_frames / RECORDING_FPS)
    finally:
        recorder.stop()


def test_a_batch_slower_than_the_grid_records_its_true_duration(tmp_path: Path) -> None:
    # The shape a real batching model emits: frames at a rate below the recording
    # grid, so the batch resamples up to more grid frames than it carries. The
    # timeline has to reach the media time the emission represents, since that is
    # what a clip's marker range and the encoded bytes are both read against.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _park_feed_worker(recorder)
        n_frames, fps = 33, 20.0

        recorder.on_chunk(
            MediaChunk(bundle=_batched_bundle(n_frames, fps), fps=fps, n_frames=n_frames, wait=True)
        )

        markers = recorder._markers
        assert markers is not None
        assert markers.now_marker() == pytest.approx(n_frames / fps, abs=1.0 / RECORDING_FPS)
        assert recorder._dropped_frames == 0
    finally:
        recorder.stop()


def test_a_saturated_feed_queue_drops_the_whole_overflow_and_keeps_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An encoder that falls behind costs frames, never the session. A chunk that
    # prefers skipping to waiting has its overflow dropped, and every abandoned
    # frame is counted: a count that stopped at the first one would report a
    # recording losing most of its media as losing a frame.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        with _wedged_encoder(recorder, monkeypatch):
            n_frames = _FEED_DEPTH * 2
            _saturate(recorder, n_frames + 1)

            recorder.on_chunk(
                MediaChunk(
                    bundle=_batched_bundle(n_frames),
                    fps=float(RECORDING_FPS),
                    n_frames=n_frames,
                    wait=False,
                )
            )

            assert recorder._dropped_frames == n_frames
            assert not recorder._disabled
    finally:
        recorder.stop()


def test_a_waiting_emission_gives_up_on_an_encoder_that_never_drains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Backpressure is bounded, so a wedged encoder stalls the recording rather
    # than the session: the emission waits its budget for room, then abandons
    # what is left and hands the model thread back. The wait has to be the
    # deadline expiring and nothing else, so the band excludes a zero wait —
    # an emission that never waited would satisfy "gives up" for the wrong
    # reason and leave the budget itself unmeasured.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        with _wedged_encoder(recorder, monkeypatch):
            n_frames = _FEED_DEPTH * 2
            _saturate(recorder, n_frames + 1)

            started = time.monotonic()
            recorder.on_chunk(
                MediaChunk(
                    bundle=_batched_bundle(n_frames),
                    fps=float(RECORDING_FPS),
                    n_frames=n_frames,
                    wait=True,
                )
            )
            elapsed = time.monotonic() - started

            assert _FEED_WAIT_SECONDS <= elapsed < 2 * _FEED_WAIT_SECONDS
            assert recorder._dropped_frames == n_frames
            assert not recorder._disabled
    finally:
        recorder.stop()


def test_a_recording_that_stops_mid_emission_reports_no_dropped_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Teardown is not encoder pressure. A stop that lands while an emission is
    # parked on a full queue releases it, and the frames it never handed over
    # are not the encoder falling behind — counting them would put phantom
    # losses on the very summary stop() logs as the recording's health.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        with _wedged_encoder(recorder, monkeypatch):
            n_frames = _FEED_DEPTH * 2
            _saturate(recorder, n_frames + 1)
            emitting = threading.Thread(
                target=recorder.on_chunk,
                args=(
                    MediaChunk(
                        bundle=_batched_bundle(n_frames),
                        fps=float(RECORDING_FPS),
                        n_frames=n_frames,
                        wait=True,
                    ),
                ),
                daemon=True,
            )
            emitting.start()
            # Park the emission on the full queue before the stop lands, so the
            # stop is what releases it rather than the deadline.
            time.sleep(0.2)

            recorder.stop()
            emitting.join(timeout=2 * _FEED_WAIT_SECONDS)

            assert not emitting.is_alive()
            assert recorder._dropped_frames == 0
    finally:
        recorder.stop()


def test_a_stop_encodes_the_frames_still_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A session that closes while media is flowing has frames queued but not yet
    # encoded. They are the end of the session, so stop() gets them into the
    # recording before it closes the encoder, and reports no failure for it.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    recorder._build_encoder(_batched_bundle(1))
    encoder = recorder._encoder
    assert encoder is not None
    feed_video = encoder.feed_video
    encoded: list[npt.NDArray[Any]] = []

    def slow_feed(frame: npt.NDArray[Any]) -> None:
        time.sleep(0.005)
        feed_video(frame)
        encoded.append(frame)

    monkeypatch.setattr(encoder, "feed_video", slow_feed)
    n_frames = RECORDING_FPS
    recorder.on_chunk(
        MediaChunk(
            bundle=_batched_bundle(n_frames),
            fps=float(RECORDING_FPS),
            n_frames=n_frames,
            wait=True,
        )
    )

    with caplog.at_level(logging.DEBUG, logger="reactor_runtime.recording.recorder"):
        recorder.stop()

    assert len(encoded) == n_frames
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_stop_that_cannot_close_the_output_marks_the_recording_incomplete(
    tmp_path: Path,
) -> None:
    # A feed stuck inside libav holds the encoder's lock, so the encoder gives up
    # on closing the output. The recording must not claim its final segment is
    # closed: it is marked incomplete, and no clip or chunk is served from it.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    recorder._build_encoder(_batched_bundle(1))
    encoder = recorder._encoder
    assert encoder is not None
    held = threading.Event()
    release = threading.Event()

    def stuck_feed() -> None:
        with encoder._lock:
            held.set()
            release.wait(10.0)

    feeder = threading.Thread(target=stuck_feed, daemon=True)
    feeder.start()
    assert held.wait(5.0)
    try:
        recorder.stop()
    finally:
        release.set()
        feeder.join(5.0)
        recorder.close()

    session_dir = tmp_path / _SID
    assert (session_dir / ".incomplete").is_file()
    assert not (session_dir / ".complete").exists()


def test_a_stop_does_not_wait_out_an_encoder_that_fell_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The drain is bounded: an encoder that cannot take the queued frames costs
    # the end of the recording rather than a teardown that hangs, and says so.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    with _wedged_encoder(recorder, monkeypatch):
        _saturate(recorder, _FEED_DEPTH)
        started = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="reactor_runtime.recording.recorder"):
            recorder.stop()
        elapsed = time.monotonic() - started

    assert _DRAIN_SECONDS <= elapsed < _WEDGE_TIMEOUT_SECONDS
    assert any(r.message.startswith("recorder encoder fell behind") for r in caplog.records)


@pytest.mark.parametrize(
    "n_frames",
    [1, RECORDING_FPS // 2, RECORDING_FPS - 1, RECORDING_FPS, RECORDING_FPS + 1, RECORDING_FPS * 4],
    ids=[
        "one-frame",
        "half-second",
        "just-under",
        "exactly-one-second",
        "just-over",
        "four-second",
    ],
)
def test_an_emission_of_any_size_records_all_of_its_audio(tmp_path: Path, n_frames: int) -> None:
    # Every sample a model hands over belongs in the recording, whatever the size
    # of the emission carrying it. A jitter buffer bounded below the emission
    # would keep only the tail, pair it with the head of the video and pad the
    # rest with silence, so the download would be missing most of its audio and
    # out of sync with what was left.
    #
    # The sizes straddle one second because that is where such a bound starts
    # biting: everything at or under it survives either way, and the loss above
    # it grows with the emission, so a case on each side is what tells a real
    # bound from one that merely looks generous.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _park_feed_worker(recorder)
        bundle = _batched_av_bundle(n_frames)

        recorder.on_chunk(
            MediaChunk(bundle=bundle, fps=float(RECORDING_FPS), n_frames=n_frames, wait=True)
        )

        emitted = bundle.tracks["main_audio"].data.reshape(-1)
        assert np.array_equal(_queued_audio(recorder), emitted)
        assert recorder._audio_buffered_samples == 0
    finally:
        recorder.stop()


def test_audio_left_by_dropped_frames_stays_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Frames the encoder is too far behind to take never pull their audio out of
    # the jitter buffer, so a recorder that only ever appended would grow for as
    # long as the encoder stayed wedged. The bound holds at the emission plus its
    # slack however many emissions pile up behind it.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        n_frames = RECORDING_FPS * 2
        bundle = _batched_av_bundle(n_frames)
        with _wedged_encoder(recorder, monkeypatch, bundle):
            _saturate(recorder, n_frames + 1)
            rate = bundle.tracks["main_audio"].info.rate
            emitted = int(bundle.tracks["main_audio"].data.size)
            cap = emitted + _AUDIO_BACKLOG_FRAMES * round(rate / RECORDING_FPS)

            for _ in range(8):
                recorder.on_chunk(
                    MediaChunk(
                        bundle=bundle, fps=float(RECORDING_FPS), n_frames=n_frames, wait=False
                    )
                )

            assert recorder._audio_buffered_samples <= cap
            # The newest emission survives whole, so the audio that resumes when
            # the encoder catches up is the audio next to the video it will take.
            assert np.array_equal(
                np.concatenate(recorder._audio_jitter_buf)[-emitted:],
                bundle.tracks["main_audio"].data.reshape(-1),
            )
    finally:
        recorder.stop()


def test_a_drop_episode_does_not_leave_the_audio_standing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Audio whose frames the encoder never took is audio whose video is not in
    # the recording. The buffer drains oldest-first, so carrying that audio on
    # would hand it to the next emission's slots ahead of the audio that belongs
    # there, and every emission after a single drop episode would play the
    # previous one's sound — a fixed lag the recording never works off.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        n_frames = RECORDING_FPS
        stranded = _batched_av_bundle(n_frames)
        with _wedged_encoder(recorder, monkeypatch, stranded):
            _saturate(recorder, n_frames + 1)
            recorder.on_chunk(
                MediaChunk(bundle=stranded, fps=float(RECORDING_FPS), n_frames=n_frames, wait=False)
            )
            assert recorder._audio_buffered_samples > 0

        # The encoder catches up and the queue empties, so the next emission is
        # taken whole.
        _park_feed_worker(recorder)
        while not recorder._feed_queue.empty():
            recorder._feed_queue.get_nowait()

        fresh = _batched_av_bundle(n_frames, first=50_000)
        recorder.on_chunk(
            MediaChunk(bundle=fresh, fps=float(RECORDING_FPS), n_frames=n_frames, wait=True)
        )

        slack = _AUDIO_BACKLOG_FRAMES * round(48_000 / RECORDING_FPS)
        paired = _queued_audio(recorder)
        expected = fresh.tracks["main_audio"].data.reshape(-1)
        # Everything past the slack is the emission's own audio, in order, so the
        # displacement is bounded by the slack rather than by the drop episode.
        assert np.array_equal(paired[slack:], expected[: len(paired) - slack])
    finally:
        recorder.stop()


def test_encodes_segments_and_serves_a_manifest(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)))
    recorder.start("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    try:
        bundle = _video_bundle()
        deadline = time.monotonic() + 6.0
        recording_id = recorder._session_id
        assert recording_id is not None
        manifest: object = Pending()
        while time.monotonic() < deadline:
            recorder.on_chunk(MediaChunk(bundle=bundle, fps=30.0, n_frames=1))
            time.sleep(1.0 / 30.0)
            if recorder._markers is not None and recorder._markers.recording_started:
                manifest = recorder.manifest(recording_id, 0.0, 1.0)
                if isinstance(manifest, ClipManifest):
                    break
        assert isinstance(manifest, ClipManifest)
        assert (tmp_path / recording_id / "init.mp4").is_file()
    finally:
        recorder.stop()


def test_a_segment_is_announced_whole_as_soon_as_the_encoder_writes_it(tmp_path: Path) -> None:
    # The encoder writes segment 0 when the media reaches the boundary of
    # segment 1. It is announced then, whole and with init filled, rather than
    # once segment 1 is written too, a segment later.
    seen: dict[int, tuple[float, int, int, bool]] = {}
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)))

    def on_chunk_ready(_: str, idx: int) -> None:
        if idx != 0 or recorder._markers is None:
            return
        session_dir = tmp_path / _SID
        seen[idx] = (
            recorder._markers.now_marker(),
            (session_dir / "chunk_00000.m4s").stat().st_size,
            (session_dir / "init.mp4").stat().st_size,
            (session_dir / "chunk_00001.m4s").exists(),
        )

    recorder._on_chunk_ready = on_chunk_ready
    recorder.start(_SID)
    try:
        deadline = time.monotonic() + 10.0
        while 0 not in seen and time.monotonic() < deadline:
            _emit(recorder, emissions=1, frames=2)
            time.sleep(2 / 30)
    finally:
        recorder.stop()

    assert 0 in seen, "segment 0 was never announced within 10 s"
    announced_at, size, init_size, successor_written = seen[0]
    assert announced_at < 2.0
    assert not successor_written
    assert size == (tmp_path / _SID / "chunk_00000.m4s").stat().st_size
    assert init_size > 0
    assert not list((tmp_path / _SID).glob("*.tmp"))


def test_each_session_takes_its_size_from_its_own_first_frame(tmp_path: Path) -> None:
    # One session keeps one size, and frames of another size are letterboxed
    # into it. The next session starts over from its own first frame.
    second_sid = "00000000-0000-0000-0000-000000000002"
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)))
    for sid, sizes in ((_SID, [(64, 48), (48, 64)]), (second_sid, [(48, 64)])):
        recorder.start(sid)
        try:
            for width, height in sizes:
                for _ in range(15):
                    recorder.on_chunk(
                        MediaChunk(
                            bundle=_av_bundle(width, height), fps=30.0, n_frames=1, wait=True
                        )
                    )
        finally:
            recorder.stop()
    recorder.close()

    for sid, size in ((_SID, (64, 48)), (second_sid, (48, 64))):
        session_dir = tmp_path / sid
        merged = tmp_path / f"{sid}.mp4"
        parts = [session_dir / "init.mp4", *sorted(session_dir.glob("chunk_*.m4s"))]
        merged.write_bytes(b"".join(part.read_bytes() for part in parts))
        with av.open(str(merged)) as container:
            stream = container.streams.video[0]
            assert (stream.width, stream.height) == size


@pytest.mark.parametrize("attempt", range(3))
def test_records_a_real_frame_size_with_audio(tmp_path: Path, attempt: int) -> None:
    # A recording at a size a model actually emits, with audio alongside it, has to
    # close segments and lose almost nothing. An encoder that stalls takes nothing
    # at all and drops every frame, so the bound below separates a stalled encoder
    # from a merely busy host. Repeated, because a stall is timing-dependent.
    root = tmp_path / str(attempt)
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(root)))
    recorder.start(_SID)
    try:
        bundle = _av_bundle(800, 600)
        recording_id = recorder._session_id
        assert recording_id is not None
        deadline = time.monotonic() + 20.0
        manifest: object = Pending()
        offered = 0
        while time.monotonic() < deadline:
            recorder.on_chunk(MediaChunk(bundle=bundle, fps=30.0, n_frames=1))
            offered += 1
            time.sleep(1.0 / 30.0)
            manifest = recorder.manifest(recording_id, 0.0, 1.0)
            if isinstance(manifest, ClipManifest):
                break
        assert isinstance(manifest, ClipManifest)
        assert recorder._dropped_frames < offered // 4
    finally:
        recorder.stop()


# -- sealing an idle segment ----------------------------------------------

# How long a test waits for the feed worker to seal, or to prove it did not.
# Well above the shortened idle threshold the tests set, so a slow host does
# not fail them, and bounded, so a seal that never comes fails in seconds.
_SEAL_TIMEOUT_SECONDS = 5.0


def _wait_for(condition: Any, timeout: float = _SEAL_TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return bool(condition())


def _video_times(session_dir: Path) -> list[float]:
    """Decode init.mp4 plus every segment in order; return each frame's time."""
    parts = [session_dir / "init.mp4", *sorted(session_dir.glob("chunk_*.m4s"))]
    merged = session_dir.parent / "merged.mp4"
    merged.write_bytes(b"".join(part.read_bytes() for part in parts))
    with av.open(str(merged)) as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None
        return [
            float(frame.pts * stream.time_base)
            for frame in container.decode(stream)
            if frame.pts is not None
        ]


@pytest.fixture
def quick_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shorten the idle floor so a seal comes in a fraction of a second."""
    monkeypatch.setattr(recorder_module, "_IDLE_MIN_SECONDS", 0.2)


def _emit(recorder: Recorder, emissions: int, frames: int) -> None:
    """Hand *emissions* batches of *frames* over back to back, faster than real time.

    Each asks for backpressure, so every frame reaches the recording and the
    tests can reason about the timeline exactly.
    """
    for _ in range(emissions):
        recorder.on_chunk(
            MediaChunk(bundle=_batched_bundle(frames), fps=30.0, n_frames=frames, wait=True)
        )


@pytest.mark.usefixtures("quick_idle")
def test_a_clip_waiting_on_an_idle_segment_is_sealed_and_recording_resumes_after_it(
    tmp_path: Path,
) -> None:
    fired: list[ClipResult] = []
    recorder = Recorder(
        RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)),
        on_clip_ready=fired.append,
    )
    recorder.start(_SID)
    try:
        assert recorder._markers is not None
        session_dir = tmp_path / _SID
        # Two thirds of a segment, then the model goes quiet with a clip waiting.
        _emit(recorder, emissions=10, frames=2)
        clip = recorder.request_clip(30.0)
        assert clip.end_marker == pytest.approx(20 / 30)

        assert _wait_for(lambda: fired == [clip])
        assert isinstance(recorder.manifest(_SID, clip.start_marker, clip.end_marker), ClipManifest)
        assert (session_dir / "chunk_00000.m4s").is_file()
        assert (session_dir / "part_00001.start").is_file()
        # The rest of the sealed segment is skipped, so the next frame lands on
        # the boundary where segment 1 begins.
        assert recorder._markers.now_marker() == 1.0

        _emit(recorder, emissions=1, frames=40)
        later = recorder.request_clip(1.0)
        assert later.end_marker == pytest.approx(1.0 + 40 / 30)
    finally:
        recorder.stop()

    times = _video_times(session_dir)
    assert len(times) == 60
    assert times[19] < 20 / 30
    assert times[20] == pytest.approx(1.0)
    assert (session_dir / "chunk_00001.m4s").is_file()


@pytest.mark.usefixtures("quick_idle")
def test_the_live_recording_checks_its_parts_from_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Serving the live recording runs on every poll, so it must not list the
    # directory or re-read the inits once a part's init has been checked.
    fired: list[ClipResult] = []
    recorder = Recorder(
        RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)),
        on_clip_ready=fired.append,
    )
    recorder.start(_SID)
    try:
        session_dir = tmp_path / _SID
        _emit(recorder, emissions=10, frames=2)
        clip = recorder.request_clip(30.0)
        assert _wait_for(lambda: fired == [clip])
        _emit(recorder, emissions=1, frames=40)
        assert _wait_for(
            lambda: recorder._part_verdict(session_dir, 1) is recorder_module._PartInit.OK
        )

        def read_from_disk(*_: object) -> None:
            raise AssertionError("the live recording read its parts from disk")

        monkeypatch.setattr(recorder_module, "_part_init", read_from_disk)
        monkeypatch.setattr(recorder_module, "_check_part", read_from_disk)
        assert recorder._part_starts == [1]
        assert recorder._part_verdict(session_dir, 1) is recorder_module._PartInit.OK
        assert recorder._boundary_ready(session_dir, 0)
    finally:
        recorder.stop()


@pytest.mark.usefixtures("quick_idle")
def test_an_idle_segment_with_no_clip_waiting_stays_open(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        assert recorder._markers is not None
        _emit(recorder, emissions=10, frames=2)
        encoder = recorder._encoder
        time.sleep(0.6)
        assert recorder._encoder is encoder
        assert recorder._markers.now_marker() == pytest.approx(20 / 30)
        assert not list((tmp_path / _SID).glob("part_*.start"))
    finally:
        recorder.stop()


@pytest.mark.usefixtures("quick_idle")
def test_the_gap_between_emissions_is_not_taken_for_a_pause(tmp_path: Path) -> None:
    # A model hands frames over in emissions with quiet stretches between them.
    # With a clip waiting the whole time, none of those stretches seals: each is
    # shorter than the cadence the model itself has shown.
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=4, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _emit(recorder, emissions=1, frames=15)
        recorder.request_clip(30.0)
        encoder = recorder._encoder
        for _ in range(6):
            time.sleep(0.25)
            _emit(recorder, emissions=1, frames=15)
            assert recorder._encoder is encoder
        assert not list((tmp_path / _SID).glob("part_*.start"))
    finally:
        recorder.stop()


@pytest.mark.usefixtures("quick_idle")
def test_a_regular_cadence_slower_than_the_idle_floor_is_not_taken_for_a_pause(
    tmp_path: Path,
) -> None:
    # A model slower than real time: a tenth of a second of media every 0.4 s,
    # twice the idle floor. Once a gap has shown that cadence, a clip waiting
    # through further emissions at it seals nothing.
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=4, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _emit(recorder, emissions=1, frames=3)
        time.sleep(0.4)
        _emit(recorder, emissions=1, frames=3)
        recorder.request_clip(30.0)
        encoder = recorder._encoder
        for _ in range(5):
            time.sleep(0.4)
            _emit(recorder, emissions=1, frames=3)
            assert recorder._encoder is encoder
        assert not list((tmp_path / _SID).glob("part_*.start"))
    finally:
        recorder.stop()


@pytest.mark.usefixtures("quick_idle")
def test_a_clip_ending_on_a_boundary_is_announced_after_the_seal(tmp_path: Path) -> None:
    # Summed frame durations put the end marker a hair past the boundary; the
    # clip still waits on the segment the seal closes, so it is announced.
    fired: list[ClipResult] = []
    recorder = Recorder(
        RecordingConfig(enabled=True, chunk_seconds=4, recording_dir=str(tmp_path)),
        on_clip_ready=fired.append,
    )
    recorder.start(_SID)
    try:
        _emit(recorder, emissions=60, frames=2)
        clip = recorder.request_clip(30.0)
        assert clip.end_marker != 4.0
        assert clip.end_marker == pytest.approx(4.0)
        assert _wait_for(lambda: fired == [clip])
    finally:
        recorder.stop()


def _av_emit(recorder: Recorder, frames: int, rate: int | None) -> None:
    """Hand one emission over, with audio at *rate* or video alone when ``None``."""
    bundle = _batched_av_bundle(frames, rate=rate) if rate else _batched_bundle(frames)
    recorder.on_chunk(MediaChunk(bundle=bundle, fps=30.0, n_frames=frames, wait=True))


@pytest.mark.usefixtures("quick_idle")
@pytest.mark.parametrize(("before", "after"), [(48_000, None), (None, 24_000)])
def test_a_resumed_part_records_the_tracks_the_session_started_with(
    tmp_path: Path, before: int | None, after: int | None
) -> None:
    # The emission that opens a later part decides nothing about the tracks: a
    # video-only emission after a seal keeps the session's audio, and audio
    # appearing after a seal does not change the init the recording serves.
    fired: list[ClipResult] = []
    recorder = Recorder(
        RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)),
        on_clip_ready=fired.append,
    )
    recorder.start(_SID)
    session_dir = tmp_path / _SID
    try:
        for _ in range(10):
            _av_emit(recorder, frames=2, rate=before)
        clip = recorder.request_clip(30.0)
        assert _wait_for(lambda: fired == [clip])
        resolved = (recorder._has_audio, recorder._audio_sample_rate)

        _av_emit(recorder, frames=40, rate=after)
        assert (recorder._has_audio, recorder._audio_sample_rate) == resolved
    finally:
        recorder.stop()

    part_init = (session_dir / "init_00001.mp4").read_bytes()
    assert part_init == (session_dir / "init.mp4").read_bytes()
    assert isinstance(recorder.manifest(_SID, 1.0, 2.0), ClipManifest)


def test_a_part_whose_init_differs_is_withheld(tmp_path: Path) -> None:
    # Only init.mp4 is served, so a later part with a different init could not
    # be decoded: its segments are neither announced nor served.
    fired: list[tuple[str, int]] = []
    recorder = _serving_recorder(tmp_path)
    recorder._on_chunk_ready = lambda rec, idx: fired.append((rec, idx))
    session_dir = _write_segments(
        tmp_path,
        "init.mp4",
        "chunk_00000.m4s",
        "part_00001.start",
        "chunk_00001.m4s",
        "chunk_00002.m4s",
    )
    (session_dir / "init_00001.mp4").write_bytes(b"other")
    recorder._session_dir = session_dir
    recorder._session_id = _SID
    # What the seal that wrote part_00001.start records for the live recording.
    recorder._part_starts = [1]

    recorder._fire_ready_chunks()
    assert fired == [(_SID, -1), (_SID, 0)]
    assert recorder._disabled is True
    assert isinstance(recorder.manifest(_SID, 0.0, 4.0), ClipManifest)
    assert isinstance(recorder.manifest(_SID, 4.0, 8.0), Gone)


def test_a_pause_is_not_learned_as_the_models_cadence(tmp_path: Path) -> None:
    # A pause is one long gap among the model's regular ones: the emission after
    # it keeps the cadence the model showed before it, so the next pause is
    # caught as soon, while a cadence that really changes is followed.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder._emission_gaps.extend([0.5, 0.5])
    recorder._last_emission_at = time.monotonic() - 600.0
    recorder._note_emission(0.1)
    assert recorder._emission_interval == pytest.approx(0.5)

    for _ in range(3):
        recorder._last_emission_at = time.monotonic() - 0.9
        recorder._note_emission(0.1)
    assert recorder._emission_interval == pytest.approx(0.9, abs=0.05)


@pytest.mark.usefixtures("quick_idle")
def test_a_clip_requested_while_idle_is_predicted_ready_at_once(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=4, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _emit(recorder, emissions=10, frames=2)
        assert _wait_for(recorder._idle)
        before_ms = time.time() * 1000
        clip = recorder.request_clip(30.0)
        # Media-time arithmetic would put it 3.3 s out, at the 4 s boundary.
        assert clip.predicted_ready_at_ms <= before_ms + 100
    finally:
        recorder.stop()


@pytest.mark.usefixtures("quick_idle")
def test_a_clip_requested_as_the_model_stops_is_predicted_at_the_seal(tmp_path: Path) -> None:
    # The boundary is a tenth of a second of media away, but the model has gone
    # quiet past the media it last emitted: the clip waits for the seal, once
    # the output has been idle for 1.5x that emission, not for the boundary.
    recorder = Recorder(RecordingConfig(enabled=True, chunk_seconds=1, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        _emit(recorder, emissions=1, frames=27)
        time.sleep(1.0)
        assert not recorder._idle()
        before_ms = time.time() * 1000
        clip = recorder.request_clip(30.0)
        # Media-time arithmetic alone would put it 0.1 s out.
        assert clip.predicted_ready_at_ms >= before_ms + 250
        assert clip.predicted_ready_at_ms <= before_ms + 500
    finally:
        recorder.stop()


def test_stop_waits_for_a_seal_in_progress(tmp_path: Path) -> None:
    # A seal holds the emission lock while its encoder closes; stop() must wait
    # for it rather than close the same encoder alongside it.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    recorder._emission_lock.acquire()
    stopping = threading.Thread(target=recorder.stop)
    try:
        stopping.start()
        time.sleep(0.3)
        assert stopping.is_alive()
    finally:
        recorder._emission_lock.release()
        stopping.join(timeout=5.0)
    assert not stopping.is_alive()


# -- retention -------------------------------------------------------------


# How long a sweep about to delete a directory gives a concurrent start to
# claim it. A start that is free to race wins this in microseconds; a start the
# sweep holds off pays it in full, so it is short.
_CLAIM_LEAD_SECONDS = 0.2
# Ceiling on a sweep reaching its delete and finishing. Generous, so a slow
# machine does not fail the test, but bounded so a regression that never gets
# there fails instead of hanging the suite.
_SWEEP_TIMEOUT_SECONDS = 10.0


def _finished_recording(
    root: Path, name: str, *, finished_at: float, marker: str = ".complete"
) -> Path:
    """A recording directory carrying an end marker aged to *finished_at*."""
    session_dir = root / name
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "init.mp4").write_bytes(b"data")
    path = session_dir / marker
    path.write_text("")
    os.utime(path, (finished_at, finished_at))
    return session_dir


@pytest.mark.parametrize("marker", [".complete", ".incomplete"])
def test_reap_deletes_a_recording_past_its_retention_window(tmp_path: Path, marker: str) -> None:
    recorder = _serving_recorder(tmp_path)
    now = time.time()
    aged = _finished_recording(
        tmp_path, _SID, finished_at=now - _RETENTION_SECONDS - 60, marker=marker
    )
    recorder._reap_expired(now)
    assert not aged.exists()


def test_reap_keeps_a_recently_finished_recording(tmp_path: Path) -> None:
    recorder = _serving_recorder(tmp_path)
    now = time.time()
    fresh = _finished_recording(tmp_path, _SID, finished_at=now - 5)
    recorder._reap_expired(now)
    assert fresh.exists()


def test_reap_never_touches_an_in_progress_recording(tmp_path: Path) -> None:
    # A live recording carries no completion marker, so it is never a candidate
    # for reaping no matter how long the session has been running.
    recorder = _serving_recorder(tmp_path)
    live = tmp_path / _SID
    live.mkdir(parents=True, exist_ok=True)
    (live / "chunk_00000.m4s").write_bytes(b"data")
    old = time.time() - _RETENTION_SECONDS * 10
    os.utime(live, (old, old))
    recorder._reap_expired(time.time())
    assert live.exists()


def test_close_is_idempotent_when_the_reaper_never_started(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.close()
    recorder.close()


@pytest.mark.parametrize("marker", [".complete", ".incomplete"])
def test_start_clears_a_stale_completion_marker_from_a_reused_id(
    tmp_path: Path, marker: str
) -> None:
    # A recording started under an id used before must not inherit the earlier
    # run's end marker, or the reaper would read the live recording as
    # finished and delete it mid-write.
    session_dir = tmp_path / _SID
    session_dir.mkdir(parents=True)
    (session_dir / marker).write_text("")
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        assert not (session_dir / marker).exists()
    finally:
        recorder.stop()
        recorder.close()


def test_start_under_a_reused_id_drops_everything_the_earlier_run_left(tmp_path: Path) -> None:
    # An earlier run's part markers would misattribute this run's segments, and
    # its segments would read as this run's before they are written, so a
    # reused id starts from an empty directory.
    session_dir = tmp_path / _SID
    session_dir.mkdir(parents=True)
    leftovers = [
        "part_00001.start",
        part_init_filename(1),
        "init.mp4",
        "chunk_00000.m4s",
        "chunk_00001.m4s",
    ]
    for name in leftovers:
        (session_dir / name).write_bytes(b"old")
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        assert [name for name in leftovers if (session_dir / name).exists()] == []
    finally:
        recorder.stop()
        recorder.close()


@pytest.mark.parametrize("session_id", ["../victim", "", "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA"])
def test_start_refuses_an_id_that_is_not_a_uuid_before_touching_the_filesystem(
    tmp_path: Path, session_id: str
) -> None:
    # The start empties the directory the id names, so an id that escapes the
    # recordings root would delete a sibling directory's contents.
    root = tmp_path / "recordings"
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "weights.bin").write_bytes(b"keep")
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(root)))
    with pytest.raises(ValueError, match="lowercase UUID"):
        recorder.start(session_id)
    recorder.close()
    assert (victim / "weights.bin").read_bytes() == b"keep"


def test_start_refuses_an_absolute_path_as_an_id(tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "weights.bin").write_bytes(b"keep")
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path / "recordings")))
    with pytest.raises(ValueError, match="lowercase UUID"):
        recorder.start(str(victim))
    recorder.close()
    assert (victim / "weights.bin").read_bytes() == b"keep"


def test_reap_skips_the_active_recording_even_with_a_stale_marker(tmp_path: Path) -> None:
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder.start(_SID)
    try:
        active = recorder._session_dir
        assert active is not None
        marker = active / ".complete"
        marker.write_text("")
        old = time.time() - _RETENTION_SECONDS * 2
        os.utime(marker, (old, old))
        recorder._reap_expired(time.time())
        assert active.exists()
    finally:
        recorder.stop()
        recorder.close()


def test_reap_cannot_delete_a_directory_a_start_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A sweep has judged a directory aged out and is about to delete it when a
    # session starts under that same id. Whichever of the two goes first, the
    # session's directory has to be on disk once both have finished.
    recorder = Recorder(RecordingConfig(enabled=True, recording_dir=str(tmp_path)))
    recorder._root = tmp_path

    def no_reaper(self: Recorder) -> None:
        """Leave the sweep to the test, so only one runs and it is observable."""

    monkeypatch.setattr(Recorder, "_ensure_reaper", no_reaper)
    _finished_recording(tmp_path, _SID, finished_at=time.time() - _RETENTION_SECONDS * 2)

    at_delete = threading.Event()
    start_returned = threading.Event()
    real_rmtree = shutil.rmtree

    def rmtree_after_offering_the_lead(path: Any, **kwargs: Any) -> None:
        at_delete.set()
        start_returned.wait(_CLAIM_LEAD_SECONDS)
        real_rmtree(path, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree_after_offering_the_lead)
    sweep = threading.Thread(target=recorder._reap_expired, args=(time.time(),))
    sweep.start()
    try:
        assert at_delete.wait(_SWEEP_TIMEOUT_SECONDS)
        recorder.start(_SID)
        start_returned.set()
        sweep.join(timeout=_SWEEP_TIMEOUT_SECONDS)
        session_dir = recorder._session_dir
        assert session_dir is not None
        assert session_dir.exists()
    finally:
        recorder.stop()
        recorder.close()
