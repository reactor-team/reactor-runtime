import threading
import time

import numpy as np

from reactor_runtime.core.values import (
    MediaBundle,
    MediaChunk,
    TrackData,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.transport.livekit.pacer import RoomPacer

VIDEO = TrackInfo(name="main_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
AUDIO = TrackInfo(
    name="main_audio", kind=TrackKind.AUDIO, rate=24_000, direction=TrackDirection.OUT
)


class Cut:
    """Stands in for the runner's cut of a chunk: drops the tracks flushed so far."""

    def __init__(self) -> None:
        self.flushed: set[str] = set()

    def __call__(self, frame: MediaBundle) -> MediaBundle | None:
        kept = frame.without(self.flushed)
        return kept if kept.tracks else None


def av_chunk(
    values: list[int], *, fps: float = 25.0, wait: bool = False, cut: Cut | None = None
) -> MediaChunk:
    """A batch of frames whose pixels and 40 ms audio slices both encode the frame's value."""
    n = len(values)
    video = np.stack([np.full((4, 4, 3), v, dtype=np.uint8) for v in values])
    audio = np.concatenate([np.full(960, v, dtype=np.int16) for v in values]).reshape(1, -1)
    bundle = MediaBundle(
        tracks={
            "main_video": TrackData(info=VIDEO, data=video),
            "main_audio": TrackData(info=AUDIO, data=audio),
        }
    )
    return MediaChunk(bundle=bundle, fps=fps, n_frames=n, wait=wait, cut=cut)


class Sink:
    def __init__(self) -> None:
        self.seen: list[MediaBundle] = []

    def __call__(self, bundle: MediaBundle) -> None:
        self.seen.append(bundle)

    def pixels(self) -> list[int]:
        return [int(b.tracks["main_video"].data[0, 0, 0]) for b in self.seen]


def make_pacer(depth: int = 10) -> tuple[RoomPacer, Sink]:
    sink = Sink()
    return RoomPacer(sink, queue_depth=depth), sink


def test_the_first_frame_the_room_sees_is_the_models() -> None:
    pacer, sink = make_pacer()
    pacer._emit_one_tick()  # nothing queued: nothing sent, not even black

    pacer.submit(av_chunk([7]))
    pacer._emit_one_tick()

    assert sink.pixels() == [7]


def test_each_frame_goes_out_with_its_own_audio_slice_in_order() -> None:
    pacer, sink = make_pacer()
    pacer.submit(av_chunk([1, 2, 3]))

    for _ in range(3):
        pacer._emit_one_tick()

    assert sink.pixels() == [1, 2, 3]
    slices = [b.tracks["main_audio"].data for b in sink.seen]
    assert [s.shape for s in slices] == [(1, 960)] * 3
    assert [int(s[0, 0]) for s in slices] == [1, 2, 3]
    assert all((s == s[0, 0]).all() for s in slices)


def test_an_empty_queue_sends_nothing_after_real_frames() -> None:
    # A subscriber keeps the frame it decoded; nothing is repeated to fill a gap.
    pacer, sink = make_pacer()
    pacer.submit(av_chunk([1]))
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    assert len(sink.seen) == 1


def test_a_plain_flush_cuts_to_one_black_frame_at_the_last_size() -> None:
    pacer, sink = make_pacer()
    pacer.submit(av_chunk([9, 9, 9]))
    pacer._emit_one_tick()

    pacer.flush()
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    assert sink.pixels() == [9, 0]
    black = sink.seen[1].tracks
    assert set(black) == {"main_video"}  # no audio rides the black frame
    assert black["main_video"].data.shape == (4, 4, 3)


def test_a_plain_flush_sends_black_only_on_tracks_with_a_frame_each_at_its_size() -> None:
    side = TrackInfo(name="side_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
    sink = Sink()
    pacer = RoomPacer(sink)
    pacer.submit(av_chunk([9]))
    pacer._emit_one_tick()
    sized = MediaBundle(
        tracks={"side_video": TrackData(info=side, data=np.full((1, 2, 6, 3), 4, np.uint8))}
    )
    pacer.submit(MediaChunk(bundle=sized, fps=25.0, n_frames=1))
    pacer._emit_one_tick()

    pacer.flush()
    pacer._emit_one_tick()

    black = sink.seen[2].tracks
    assert {name: track.data.shape for name, track in black.items()} == {
        "main_video": (4, 4, 3),
        "side_video": (2, 6, 3),
    }


def test_a_plain_flush_sends_no_black_on_a_video_track_with_no_frame_yet() -> None:
    sink = Sink()
    pacer = RoomPacer(sink)
    audio_only = MediaBundle(
        tracks={"main_audio": TrackData(info=AUDIO, data=np.zeros((1, 960), np.int16))}
    )
    pacer.submit(MediaChunk(bundle=audio_only, fps=25.0, n_frames=1))
    pacer._emit_one_tick()

    pacer.flush()
    pacer._emit_one_tick()

    # A video track with no frame yet is not published: a black frame would be its
    # first, and would publish it.
    assert len(sink.seen) == 1


def test_a_plain_flush_sends_no_black_on_a_track_whose_first_frame_the_sink_refused() -> None:
    seen: list[MediaBundle] = []

    def refuse_first(bundle: MediaBundle) -> None:
        if not seen:
            seen.append(bundle)
            raise RuntimeError("the source refused the frame")
        seen.append(bundle)

    pacer = RoomPacer(refuse_first)
    pacer.submit(av_chunk([9]))
    pacer._emit_one_tick()

    pacer.flush()
    pacer._emit_one_tick()

    # The track never took a frame, so it is not published: a black frame would
    # publish it with black first.
    assert len(seen) == 1


def test_a_hold_flush_drops_the_queue_and_sends_nothing() -> None:
    pacer, sink = make_pacer()
    pacer.submit(av_chunk([5, 5, 5]))
    pacer._emit_one_tick()

    pacer.flush(hold=True)
    pacer._emit_one_tick()
    pacer.submit(av_chunk([6]))
    pacer._emit_one_tick()

    assert sink.pixels() == [5, 6]


def test_a_flush_of_the_audio_keeps_the_queued_video_playing() -> None:
    pacer, sink = make_pacer()
    pacer.submit(av_chunk([4, 4, 4]))
    pacer._emit_one_tick()

    pacer.flush(hold=True, tracks=frozenset({"main_audio"}))
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    assert sink.pixels() == [4, 4, 4]
    assert [set(b.tracks) for b in sink.seen] == [
        {"main_video", "main_audio"},
        {"main_video"},
        {"main_video"},
    ]


def test_a_producer_blocked_by_a_flush_of_the_audio_goes_on_without_it() -> None:
    pacer, sink = make_pacer(depth=1)
    pacer.submit(av_chunk([1]))
    pacer._stop.clear()  # a running pacer, so a backpressure submit waits
    enqueued: list[int] = []
    cut = Cut()
    producer = threading.Thread(
        target=lambda: enqueued.append(pacer.submit(av_chunk([2, 2], wait=True, cut=cut)))
    )
    producer.start()
    time.sleep(0.05)

    cut.flushed.add("main_audio")  # the runner records a flush before flushing a connection
    pacer.flush(hold=True, tracks=frozenset({"main_audio"}))
    for _ in range(3):
        pacer._emit_one_tick()
        time.sleep(0.02)
    producer.join(timeout=1.0)
    pacer._stop.set()

    assert not producer.is_alive()
    assert enqueued == [2]
    assert sink.pixels() == [1, 2, 2]
    assert all("main_audio" not in b.tracks for b in sink.seen)


def test_a_flush_of_the_video_sends_nothing_in_its_place_while_the_audio_plays_on() -> None:
    pacer, sink = make_pacer()
    pacer.submit(av_chunk([3, 3, 3]))
    pacer._emit_one_tick()

    pacer.flush(tracks=frozenset({"main_video"}))
    pacer._emit_one_tick()
    pacer._emit_one_tick()

    assert [set(b.tracks) for b in sink.seen] == [
        {"main_video", "main_audio"},
        {"main_audio"},
        {"main_audio"},
    ]


def test_a_producer_whose_tracks_were_all_flushed_stops_waiting_for_room() -> None:
    pacer, _ = make_pacer(depth=1)
    pacer.submit(av_chunk([1]))
    pacer._stop.clear()  # a running pacer, so a backpressure submit waits
    enqueued: list[int] = []
    cut = Cut()
    producer = threading.Thread(
        target=lambda: enqueued.append(pacer.submit(av_chunk([2], wait=True, cut=cut)))
    )
    producer.start()
    time.sleep(0.05)

    cut.flushed.update({"main_video", "main_audio"})
    pacer.flush(tracks=frozenset({"main_video", "main_audio"}))
    producer.join(timeout=1.0)
    pacer._stop.set()

    assert not producer.is_alive()
    assert enqueued == [0]
    assert pacer._queue.qsize() == 0


def test_a_flush_before_any_frame_sends_no_black() -> None:
    pacer, sink = make_pacer()
    pacer.flush()
    pacer._emit_one_tick()

    assert sink.seen == []


def test_a_full_queue_drops_from_the_tail_and_counts_it() -> None:
    pacer, _ = make_pacer(depth=2)

    assert pacer.submit(av_chunk([1, 2])) == 2
    assert pacer.submit(av_chunk([3])) == 0
    assert pacer.dropped_frames == 1


def test_a_batch_larger_than_the_depth_fits_whole() -> None:
    pacer, _ = make_pacer(depth=2)

    assert pacer.submit(av_chunk([1, 2, 3, 4])) == 4


def test_a_flush_releases_a_producer_waiting_for_room() -> None:
    pacer, _ = make_pacer(depth=1)
    pacer.submit(av_chunk([1]))
    pacer._stop.clear()  # a running pacer, so a backpressure submit waits
    enqueued: list[int] = []
    producer = threading.Thread(
        target=lambda: enqueued.append(pacer.submit(av_chunk([2], wait=True)))
    )
    producer.start()
    time.sleep(0.05)

    pacer.flush(hold=True)
    producer.join(timeout=1.0)

    assert not producer.is_alive()
    assert enqueued == [0]


def test_the_pacing_thread_paces_at_the_chunk_rate() -> None:
    pacer, sink = make_pacer(depth=50)
    pacer.submit(av_chunk(list(range(1, 11)), fps=100.0))

    pacer.start()
    time.sleep(0.2)
    pacer.stop()

    assert sink.pixels() == list(range(1, 11))


def test_a_stopped_pacer_takes_no_more_media() -> None:
    pacer, _ = make_pacer()
    pacer.stop()

    assert pacer.submit(av_chunk([1])) == 0
