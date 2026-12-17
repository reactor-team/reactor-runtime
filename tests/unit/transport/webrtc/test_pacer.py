import queue
import threading
import time
import weakref

import numpy as np

from reactor_runtime.core.values import (
    MediaBundle,
    MediaChunk,
    TrackData,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.transport.webrtc.frame_stages import FrameStageWindow
from reactor_runtime.transport.webrtc.pacer import (
    DEFAULT_FRAME_DIMENSIONS,
    MediaPacer,
)


def video_info(name: str = "main") -> TrackInfo:
    return TrackInfo(name=name, kind=TrackKind.VIDEO, direction=TrackDirection.OUT)


def audio_info(name: str = "audio") -> TrackInfo:
    return TrackInfo(name=name, kind=TrackKind.AUDIO, rate=48_000, direction=TrackDirection.OUT)


def video_bundle(
    data: np.ndarray, name: str = "main", metadata: bytes | list[bytes] | None = None
) -> MediaBundle:
    return MediaBundle(
        tracks={name: TrackData(info=video_info(name), data=data, metadata=metadata)}
    )


class Cut:
    """Stands in for the runner's cut of a chunk: drops the tracks flushed so far."""

    def __init__(self) -> None:
        self.flushed: set[str] = set()

    def __call__(self, frame: MediaBundle) -> MediaBundle | None:
        kept = frame.without(self.flushed)
        return kept if kept.tracks else None


def chunk(
    bundle: MediaBundle,
    fps: float = 30.0,
    n_frames: int = 1,
    wait: bool = False,
    cut: Cut | None = None,
) -> MediaChunk:
    return MediaChunk(bundle=bundle, fps=fps, n_frames=n_frames, wait=wait, cut=cut)


def batch(n: int, side: int = 4) -> np.ndarray:
    return np.zeros((n, side, side, 3), dtype=np.uint8)


class Sink:
    def __init__(self) -> None:
        self.seen: list[MediaBundle] = []

    def __call__(self, bundle: MediaBundle) -> None:
        self.seen.append(bundle)


def make_pacer(name: str = "main", queue_depth: int = 10) -> tuple[MediaPacer, Sink]:
    sink = Sink()
    pacer = MediaPacer({name: video_info(name)}, sink, queue_depth=queue_depth)
    return pacer, sink


# --- submit adopts the chunk's rate and splits batches --------------------


def test_submit_splits_a_batched_chunk_into_frames() -> None:
    pacer, _ = make_pacer()
    enqueued = pacer.submit(chunk(video_bundle(batch(3)), n_frames=3))
    assert enqueued == 3


def test_submit_enqueues_a_single_frame() -> None:
    pacer, _ = make_pacer()
    assert pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8)))) == 1


def test_submit_adopts_the_chunk_rate() -> None:
    pacer, _ = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8)), fps=60.0))
    assert pacer._interval == 1.0 / 60.0


def test_set_rate_repaces_queued_frames_immediately() -> None:
    pacer, _ = make_pacer()
    pacer.submit(chunk(video_bundle(batch(3)), fps=30.0, n_frames=3))
    pacer.set_rate(60.0)
    assert pacer._interval == 1.0 / 60.0


def test_a_later_chunk_supersedes_a_set_rate() -> None:
    pacer, _ = make_pacer()
    pacer.set_rate(60.0)
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8)), fps=24.0))
    assert pacer._interval == 1.0 / 24.0


# --- the queue bound is the depth, floored at one chunk --------------------


def test_a_drop_chunk_loses_frames_once_the_queue_is_full() -> None:
    pacer, _ = make_pacer()
    # Nothing drains (the thread is stopped), so a second batch at the bound
    # has nowhere to go.
    assert pacer.submit(chunk(video_bundle(batch(10)), n_frames=10)) == 10
    assert pacer.submit(chunk(video_bundle(batch(10)), n_frames=10)) == 0


def test_a_batch_larger_than_the_depth_is_enqueued_whole() -> None:
    # A model emitting 29 frames per inference must never lose most of every
    # batch to a bound smaller than one of its own chunks.
    pacer, _ = make_pacer()
    assert pacer.submit(chunk(video_bundle(batch(29)), n_frames=29)) == 29


def test_capacity_does_not_grow_past_the_depth() -> None:
    pacer, _ = make_pacer()
    pacer.submit(chunk(video_bundle(batch(29)), n_frames=29))
    assert pacer.submit(chunk(video_bundle(batch(29)), n_frames=29)) == 0


def test_set_depth_rebounds_the_queue() -> None:
    pacer, _ = make_pacer()
    pacer.set_depth(2)
    assert pacer.submit(chunk(video_bundle(batch(5)), n_frames=5)) == 5  # one-chunk floor
    assert pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8)))) == 0


# --- backpressure: a wait chunk throttles the producer ---------------------


def test_a_wait_chunk_blocks_until_the_drain_opens_room() -> None:
    # The one-chunk floor admits any single chunk whole, so backpressure
    # engages against frames a previous chunk left in the queue.
    pacer, sink = make_pacer(queue_depth=4)
    pacer.submit(chunk(video_bundle(batch(4)), fps=200.0, n_frames=4))
    pacer.start()
    try:
        enqueued = pacer.submit(chunk(video_bundle(batch(4)), fps=200.0, n_frames=4, wait=True))
    finally:
        pacer.stop()
    assert enqueued == 4
    assert len(sink.seen) >= 4  # the wait completed by draining, not dropping


def test_flush_releases_a_blocked_wait_submit() -> None:
    pacer, _ = make_pacer(queue_depth=4)
    # 1 fps: the queue cannot drain within the test, so only a flush can
    # release the blocked submit.
    pacer.submit(chunk(video_bundle(batch(4)), fps=1.0, n_frames=4))
    pacer.start()
    result: list[int] = []

    def submit() -> None:
        result.append(pacer.submit(chunk(video_bundle(batch(4)), fps=1.0, n_frames=4, wait=True)))

    thread = threading.Thread(target=submit)
    thread.start()
    try:
        time.sleep(0.1)
        assert thread.is_alive()  # blocked on a full queue
        pacer.flush()
        thread.join(timeout=2.0)
        assert not thread.is_alive()
    finally:
        pacer.stop()
        thread.join(timeout=2.0)
    assert result  # the submit returned
    assert result[0] < 4  # the rest of the chunk was abandoned


def test_stop_releases_a_blocked_wait_submit() -> None:
    pacer, _ = make_pacer(queue_depth=4)
    pacer.submit(chunk(video_bundle(batch(4)), fps=1.0, n_frames=4))
    pacer.start()
    result: list[int] = []

    def submit() -> None:
        result.append(pacer.submit(chunk(video_bundle(batch(4)), fps=1.0, n_frames=4, wait=True)))

    thread = threading.Thread(target=submit)
    thread.start()
    time.sleep(0.1)
    pacer.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert result
    assert result[0] < 4


def test_a_drop_chunk_stops_enqueueing_past_a_flush() -> None:
    # A flush mid-chunk must abandon the rest of a drop chunk too, or the
    # flushed run's tail trickles in after the black cut.
    pacer, _ = make_pacer()

    class FlushingQueue(queue.Queue[tuple[MediaBundle, float]]):
        """Flushes the pacer as a side effect of the first enqueue."""

        puts = 0

        def put_nowait(self, item: tuple[MediaBundle, float]) -> None:
            super().put_nowait(item)
            FlushingQueue.puts += 1
            if FlushingQueue.puts == 1:
                pacer.flush()

    pacer._queue = FlushingQueue()
    enqueued = pacer.submit(chunk(video_bundle(batch(5)), n_frames=5))
    assert enqueued == 1  # the flush landed after the first frame
    assert pacer._queue.qsize() == 0  # and drained it


def test_a_wait_chunk_does_not_block_while_pacing_is_stopped() -> None:
    # Teardown safety: with no thread draining, a wait submit must not sleep
    # on room that will never open.
    pacer, _ = make_pacer(queue_depth=4)
    pacer.submit(chunk(video_bundle(batch(10)), n_frames=10))
    enqueued = pacer.submit(chunk(video_bundle(batch(2)), n_frames=2, wait=True))
    assert enqueued == 0


# --- per-tick emission: boundary black once, then silence ------------------


def test_tick_emits_a_queued_frame() -> None:
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8))))
    pacer._emit_one_tick()
    assert len(sink.seen) == 1
    assert sink.seen[0].tracks["main"].data.shape == (4, 4, 3)


def test_first_tick_with_no_data_emits_one_black_frame() -> None:
    pacer, sink = make_pacer()
    pacer._emit_one_tick()
    assert sink.seen[0].tracks["main"].data.shape == DEFAULT_FRAME_DIMENSIONS
    assert not sink.seen[0].tracks["main"].data.any()


def test_an_empty_queue_after_the_boundary_black_sends_nothing() -> None:
    pacer, sink = make_pacer()
    pacer._emit_one_tick()  # the one boundary black
    pacer._emit_one_tick()
    pacer._emit_one_tick()
    assert len(sink.seen) == 1


def test_underrun_after_real_frames_sends_nothing() -> None:
    # The client keeps the frame it has; no gap-fill duplicates ride the wire.
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8))))
    pacer._emit_one_tick()  # consumes the real frame
    pacer._emit_one_tick()  # queue empty
    assert len(sink.seen) == 1


def test_flush_drains_the_queue_and_rearms_the_boundary_black() -> None:
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(batch(5, side=8)), n_frames=5))
    pacer._emit_one_tick()  # one real frame, capturing (8, 8, 3)
    pacer.flush()
    pacer._emit_one_tick()  # the flush cut: one black frame
    pacer._emit_one_tick()  # then silence
    assert len(sink.seen) == 2
    assert not sink.seen[1].tracks["main"].data.any()


def test_a_hold_flush_drains_the_queue_and_sends_no_black() -> None:
    pacer, sink = make_pacer()
    shown = np.full((8, 8, 3), 200, dtype=np.uint8)
    pacer.submit(chunk(video_bundle(np.stack([shown] * 5)), n_frames=5))
    pacer._emit_one_tick()  # one real frame on screen

    pacer.flush(hold=True)
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    # Nothing more reaches the wire, so the client keeps the frame it shows.
    assert len(sink.seen) == 1
    assert sink.seen[0].tracks["main"].data.any()


def test_a_hold_flush_plays_the_next_frame_without_a_cut() -> None:
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.full((4, 4, 3), 1, dtype=np.uint8))))
    pacer._emit_one_tick()
    pacer.flush(hold=True)

    pacer.submit(chunk(video_bundle(np.full((4, 4, 3), 2, dtype=np.uint8))))
    pacer._emit_one_tick()

    assert [int(b.tracks["main"].data[0, 0, 0]) for b in sink.seen] == [1, 2]


def test_a_hold_flush_repeats_nothing_until_new_media_arrives() -> None:
    """The last frame handed over may never reach the wire, so the hold forgets it."""
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8), metadata=b"pose-7")))
    pacer._emit_one_tick()
    pacer.flush(hold=True)
    pacer._emit_one_tick()  # queue empty: nothing to repeat
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8), metadata=b"pose-8")))
    pacer._emit_one_tick()

    assert [b.tracks["main"].metadata for b in sink.seen] == [b"pose-7", b"pose-8"]


def test_a_hold_flush_releases_a_producer_blocked_on_a_full_queue() -> None:
    pacer, _ = make_pacer(queue_depth=1)
    frames = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    pacer.submit(chunk(video_bundle(frames)))
    pacer._stop.clear()  # a running pacer, so a backpressure submit waits
    enqueued: list[int] = []
    producer = threading.Thread(
        target=lambda: enqueued.append(pacer.submit(chunk(video_bundle(frames), wait=True)))
    )
    producer.start()
    time.sleep(0.05)

    pacer.flush(hold=True)
    producer.join(timeout=1.0)

    assert not producer.is_alive()
    assert enqueued == [0]
    assert pacer._queue.qsize() == 0


def av_bundle(value: int, frames: int = 1) -> MediaBundle:
    """*frames* video frames filled with *value*, with 10 ms of audio each."""
    video = np.full((frames, 4, 4, 3), value, dtype=np.uint8)
    audio = np.full((1, 480 * frames), value, dtype=np.int16)
    return MediaBundle(
        tracks={
            "main": TrackData(info=video_info(), data=video),
            "audio": TrackData(info=audio_info(), data=audio),
        }
    )


def test_a_flush_of_the_audio_keeps_the_queued_video_playing() -> None:
    pacer, sink = make_pacer()
    pacer.submit(chunk(av_bundle(7, frames=3), n_frames=3))
    pacer._emit_one_tick()

    pacer.flush(hold=True, tracks=frozenset({"audio"}))
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    assert [set(b.tracks) for b in sink.seen] == [{"main", "audio"}, {"main"}, {"main"}]
    assert all(int(b.tracks["main"].data[0, 0, 0]) == 7 for b in sink.seen)


def test_a_producer_blocked_by_a_flush_of_the_audio_goes_on_without_it() -> None:
    pacer, sink = make_pacer(queue_depth=1)
    pacer.submit(chunk(av_bundle(1)))
    pacer._stop.clear()  # a running pacer, so a backpressure submit waits
    enqueued: list[int] = []
    cut = Cut()
    producer = threading.Thread(
        target=lambda: enqueued.append(
            pacer.submit(chunk(av_bundle(2, frames=2), n_frames=2, wait=True, cut=cut))
        )
    )
    producer.start()
    time.sleep(0.05)

    cut.flushed.add("audio")  # the runner records a flush before flushing a connection
    pacer.flush(hold=True, tracks=frozenset({"audio"}))
    for _ in range(3):
        pacer._emit_one_tick()
        time.sleep(0.02)
    producer.join(timeout=1.0)
    pacer._stop.set()

    assert not producer.is_alive()
    assert enqueued == [2]
    assert [int(b.tracks["main"].data[0, 0, 0]) for b in sink.seen] == [1, 2, 2]
    assert all("audio" not in b.tracks for b in sink.seen)


def test_a_flush_of_one_video_track_sends_nothing_in_its_place() -> None:
    sink = Sink()
    pacer = MediaPacer({"main": video_info("main"), "side": video_info("side")}, sink)
    frames = {
        name: TrackData(info=video_info(name), data=np.full((3, 4, 4, 3), 9, dtype=np.uint8))
        for name in ("main", "side")
    }
    pacer.submit(chunk(MediaBundle(tracks=frames), n_frames=3))
    pacer._emit_one_tick()

    pacer.flush(tracks=frozenset({"side"}))
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    # No black frame: the client keeps the flushed track's last frame.
    assert [set(b.tracks) for b in sink.seen] == [{"main", "side"}, {"main"}, {"main"}]


def test_a_gap_fill_does_not_repeat_a_track_a_flush_named() -> None:
    sink = Sink()
    pacer = MediaPacer({"main": video_info("main"), "side": video_info("side")}, sink)
    frames = {
        name: TrackData(
            info=video_info(name), data=np.zeros((4, 4, 3), dtype=np.uint8), metadata=b"pose"
        )
        for name in ("main", "side")
    }
    pacer.submit(chunk(MediaBundle(tracks=frames)))
    pacer._emit_one_tick()

    pacer.flush(tracks=frozenset({"side"}))
    pacer._emit_one_tick()  # queue empty: the gap-fill repeats the last frame

    assert set(sink.seen[-1].tracks) == {"main"}


def test_a_producer_whose_tracks_were_all_flushed_stops_waiting_for_room() -> None:
    pacer, _ = make_pacer(queue_depth=1)
    pacer.submit(chunk(video_bundle(np.full((4, 4, 3), 1, dtype=np.uint8))))
    pacer._stop.clear()  # a running pacer, so a backpressure submit waits
    audio = MediaBundle(
        tracks={"audio": TrackData(info=audio_info(), data=np.ones((1, 960), np.int16))}
    )
    enqueued: list[int] = []
    cut = Cut()
    producer = threading.Thread(
        target=lambda: enqueued.append(pacer.submit(chunk(audio, wait=True, cut=cut)))
    )
    producer.start()
    time.sleep(0.05)

    cut.flushed.add("audio")
    pacer.flush(tracks=frozenset({"audio"}))
    producer.join(timeout=1.0)
    pacer._stop.set()

    # Released at once, with nothing queued and the queued video untouched.
    assert not producer.is_alive()
    assert enqueued == [0]
    assert pacer._queue.qsize() == 1


def test_each_frame_of_a_batch_is_paced_out_with_its_own_metadata() -> None:
    pacer, sink = make_pacer()
    batch = np.zeros((3, 4, 4, 3), dtype=np.uint8)
    pacer.submit(chunk(video_bundle(batch, metadata=[b"a", b"b", b"c"]), n_frames=3))
    for _ in range(3):
        pacer._emit_one_tick()
    assert [bundle.tracks["main"].metadata for bundle in sink.seen] == [b"a", b"b", b"c"]


def test_a_gap_fill_repeat_carries_the_metadata_of_the_frame_it_repeats() -> None:
    # The repeat shows the same picture, so a client reading the metadata to
    # interpret it must be told the same thing about it.
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8), metadata=b"pose-7")))
    pacer._emit_one_tick()  # consumes the real frame
    pacer._emit_one_tick()  # queue empty -> gap-fill
    assert [bundle.tracks["main"].metadata for bundle in sink.seen] == [b"pose-7", b"pose-7"]


def test_a_black_frame_carries_no_metadata() -> None:
    pacer, sink = make_pacer()
    pacer._emit_one_tick()
    assert sink.seen[0].tracks["main"].metadata is None


def test_black_uses_the_dimensions_of_the_last_real_frame() -> None:
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((8, 8, 3), dtype=np.uint8))))
    pacer._emit_one_tick()  # captures dims (8, 8, 3)
    pacer.flush()
    pacer._emit_one_tick()  # boundary black at the captured dims
    assert sink.seen[-1].tracks["main"].data.shape == (8, 8, 3)


# --- lifecycle ------------------------------------------------------------


def test_pacing_thread_delivers_submitted_frames() -> None:
    pacer, sink = make_pacer()
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8)), fps=200.0))
    pacer.start()
    try:
        time.sleep(0.05)
    finally:
        pacer.stop()
    assert any(bundle.tracks["main"].data.shape == (4, 4, 3) for bundle in sink.seen)


def test_stop_is_idempotent_before_start() -> None:
    pacer, _ = make_pacer()
    pacer.stop()  # never started; must not raise


def test_stop_releases_the_model_output_it_was_pacing() -> None:
    # Each paced frame is a view into the model's output array, so a stopped
    # pacer must hold neither the last frame it delivered nor the frames still
    # queued, or the whole array outlives the connection.
    frames = batch(10, side=8)
    output = weakref.ref(frames)
    pacer = MediaPacer({"main": video_info()}, lambda bundle: None)
    pacer.submit(chunk(video_bundle(frames), fps=50.0, n_frames=10))
    del frames
    pacer.start()
    try:
        time.sleep(0.05)  # some frames delivered, the rest still queued
    finally:
        pacer.stop()
    assert output() is None


def test_stop_releases_frames_queued_while_the_pacer_never_ran() -> None:
    # A connection can close before its pacer starts, after frames were
    # already submitted; stopping it must still let the output go.
    frames = batch(10, side=8)
    output = weakref.ref(frames)
    pacer = MediaPacer({"main": video_info()}, lambda bundle: None)
    pacer.submit(chunk(video_bundle(frames), n_frames=10))
    del frames
    pacer.stop()
    assert output() is None


def test_a_stopped_pacer_takes_no_more_media() -> None:
    # A broadcast iterates a snapshot of connections, so a submit can reach a
    # pacer after its single stop(); it must not repopulate the queue.
    pacer = MediaPacer({"main": video_info()}, lambda bundle: None)
    pacer.start()
    pacer.stop()
    frames = batch(10, side=8)
    output = weakref.ref(frames)
    assert pacer.submit(chunk(video_bundle(frames), n_frames=10)) == 0
    assert pacer.submit(chunk(video_bundle(frames), n_frames=10, wait=True)) == 0
    del frames
    assert output() is None
    assert pacer.dropped_frames == 0


def test_a_stopped_pacer_does_not_restart() -> None:
    pacer, _ = make_pacer()
    pacer.stop()
    pacer.start()
    assert pacer._thread is None


def test_a_submit_racing_stop_leaves_no_output_behind() -> None:
    # One stop() only, as a connection teardown calls it, with a producer
    # submitting fresh outputs the whole time.
    pacer = MediaPacer({"main": video_info()}, lambda bundle: None, queue_depth=4)
    pacer.start()
    outputs: list[weakref.ref[np.ndarray]] = []
    stop_producing = threading.Event()

    def produce() -> None:
        while not stop_producing.is_set():
            frames = batch(4, side=8)
            outputs.append(weakref.ref(frames))
            pacer.submit(chunk(video_bundle(frames), fps=500.0, n_frames=4))
            del frames

    producer = threading.Thread(target=produce)
    producer.start()
    time.sleep(0.05)
    pacer.stop()
    time.sleep(0.02)  # the producer keeps submitting into the stopped pacer
    stop_producing.set()
    producer.join(timeout=2.0)
    assert not producer.is_alive()
    assert outputs
    assert all(output() is None for output in outputs)


def test_a_batching_model_keeps_the_wire_in_fresh_frames() -> None:
    """Every frame of every batch reaches the sink, in order and exactly once.

    The symptom of a queue that cannot hold a chunk is a wire fed a handful of
    real frames and then nothing until the next batch, so this asserts on what
    actually arrives rather than on the queue's bookkeeping.
    """
    pacer, sink = make_pacer()
    frames_per_batch, batches = 8, 3
    fps = 400.0  # drains a batch in ~20ms, keeping the test quick

    for batch_index in range(batches):
        stamped = batch(frames_per_batch)
        for frame_index in range(frames_per_batch):
            stamped[frame_index, 0, 0, 0] = batch_index * frames_per_batch + frame_index + 1
        pacer.submit(chunk(video_bundle(stamped), fps=fps, n_frames=frames_per_batch))
        pacer.start()
        time.sleep(frames_per_batch / fps * 1.5)
    pacer.stop()

    stamps = [int(bundle.tracks["main"].data[0, 0, 0]) for bundle in sink.seen]
    distinct = [
        stamp for index, stamp in enumerate(stamps) if index == 0 or stamp != stamps[index - 1]
    ]
    assert distinct == list(range(1, frames_per_batch * batches + 1))


def test_dropped_frames_stays_zero_while_whole_chunks_fit() -> None:
    """The capacity floor takes a whole chunk, so nothing is charged as a drop."""
    pacer, _ = make_pacer(queue_depth=2)
    assert pacer.dropped_frames == 0

    pacer.submit(chunk(video_bundle(batch(5)), n_frames=5))

    assert pacer.dropped_frames == 0


def test_dropped_frames_counts_what_the_queue_bound_rejects() -> None:
    """A dropped frame takes its audio with it, so the pacer keeps the tally."""
    pacer, _ = make_pacer(queue_depth=2)
    for _ in range(3):
        pacer.submit(chunk(video_bundle(batch(1)), n_frames=1))
    pacer.submit(chunk(video_bundle(batch(1)), n_frames=1))

    assert pacer.dropped_frames == 2


def test_a_video_frames_wait_for_its_tick_is_timed() -> None:
    stages = FrameStageWindow()
    pacer = MediaPacer({"main": video_info("main")}, Sink(), stages=stages)
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8))))
    time.sleep(0.01)

    pacer._emit_one_tick()  # the queued frame
    pacer._emit_one_tick()  # a gap-fill, which waited for nothing

    [pacing] = stages.take()["main"]
    assert (pacing.name, pacing.frames) == ("output_pacing", 1)
    assert pacing.total_ms >= 10.0


def test_a_chunk_adds_its_emit_once_on_each_video_track() -> None:
    stages = FrameStageWindow()
    pacer = MediaPacer({"main": video_info("main")}, Sink(), stages=stages)
    base = chunk(video_bundle(np.zeros((2, 4, 4, 3), dtype=np.uint8)), n_frames=2)
    pacer.submit(
        MediaChunk(
            bundle=base.bundle,
            fps=base.fps,
            n_frames=2,
            emitted_at=time.perf_counter() - 0.005,
        )
    )

    [emit] = [s for s in stages.take()["main"] if s.name == "emit"]
    assert emit.frames == 1
    assert emit.total_ms >= 5.0


def test_a_chunk_without_an_emit_time_adds_no_emit() -> None:
    stages = FrameStageWindow()
    pacer = MediaPacer({"main": video_info("main")}, Sink(), stages=stages)
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8))))

    assert stages.take() == {}


def test_a_hold_flush_cancels_a_pending_boundary_black() -> None:
    pacer, sink = make_pacer()
    shown = np.full((8, 8, 3), 200, dtype=np.uint8)
    pacer.submit(chunk(video_bundle(shown)))
    pacer._emit_one_tick()
    pacer.flush()  # arms the boundary black

    pacer.flush(hold=True)
    pacer._emit_one_tick()

    # The hold keeps the picture: the pending black is not sent.
    assert len(sink.seen) == 1


def test_a_flush_between_ticks_waits_for_a_tick_that_is_handing_over_a_frame() -> None:
    """A frame taken before the flush is handed over before the flush, never after it."""
    handing_over = threading.Event()
    release = threading.Event()
    seen: list[MediaBundle] = []

    def slow_sink(bundle: MediaBundle) -> None:
        handing_over.set()
        release.wait(timeout=5.0)
        seen.append(bundle)

    pacer = MediaPacer({"main": video_info("main")}, slow_sink, queue_depth=10)
    pacer.submit(chunk(video_bundle(np.zeros((4, 4, 3), dtype=np.uint8))))
    tick = threading.Thread(target=pacer._emit_one_tick)
    tick.start()
    assert handing_over.wait(timeout=5.0)

    flushed = threading.Event()

    def flush() -> None:
        with pacer.between_ticks():
            pacer.flush()
        flushed.set()

    flusher = threading.Thread(target=flush)
    flusher.start()
    # The tick still holds its frame, so the flush cannot land yet.
    assert not flushed.wait(timeout=0.1)
    release.set()
    tick.join(timeout=5.0)
    flusher.join(timeout=5.0)

    assert flushed.is_set()
    assert len(seen) == 1
