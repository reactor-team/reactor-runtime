"""Input tracks fed from streams: framing a stream's PCM, and feeding its track."""

import json
from typing import Any

import numpy as np
import pytest

from reactor_runtime.core import ConnId, InputFrame, TrackDirection, TrackInfo, TrackKind
from reactor_runtime.transport.input_streams import (
    MAX_OPEN_INPUT_STREAMS,
    InputStreams,
    StreamFramer,
)

AGENT = TrackInfo(
    name="agent_audio", kind=TrackKind.AUDIO, rate=24_000, direction=TrackDirection.IN
)
CAMERA = TrackInfo(name="camera", kind=TrackKind.VIDEO, direction=TrackDirection.IN)
ALICE, BOB = ConnId(1), ConnId(2)


def pcm(samples: np.ndarray) -> bytes:
    return samples.astype("<i2").tobytes()


# --- framing a stream's PCM ------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 7, 480, 1000, 15_000])
def test_a_stream_at_the_tracks_rate_is_cut_sample_for_sample(chunk: int) -> None:
    samples = (np.arange(24_000) % 20_000 - 10_000).astype(np.int16)
    data = pcm(samples)
    framer = StreamFramer(24_000, 24_000, 1)

    frames = [f for i in range(0, len(data), chunk) for f in framer.push(data[i : i + chunk])]
    frames += framer.flush()

    assert all(f.shape == (1, 240) for f in frames)
    assert np.array_equal(np.concatenate(frames, axis=1)[0], samples)


def test_the_last_frame_of_a_stream_is_what_is_left() -> None:
    framer = StreamFramer(24_000, 24_000, 1)
    framer.push(pcm(np.ones(500, np.int16)))

    (last,) = framer.flush()

    assert last.shape == (1, 20)


def test_a_stereo_stream_is_mixed_down_to_mono() -> None:
    left = np.full(240, 1000, np.int16)
    right = np.full(240, 3000, np.int16)
    framer = StreamFramer(24_000, 24_000, 2)

    (frame,) = framer.push(pcm(np.stack([left, right], axis=1).reshape(-1)))

    assert frame.shape == (1, 240)
    assert (frame == 2000).all()


def test_a_stream_at_another_rate_is_resampled_to_the_tracks() -> None:
    t = np.arange(48_000) / 48_000
    tone = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    framer = StreamFramer(24_000, 48_000, 1)

    frames = framer.push(pcm(tone)) + framer.flush()
    out = np.concatenate(frames, axis=1)[0]

    assert abs(out.size - 24_000) <= 240
    spectrum = np.abs(np.fft.rfft(out.astype(np.float64)))
    assert abs(np.fft.rfftfreq(out.size, 1 / 24_000)[spectrum.argmax()] - 440) < 3


def test_stream_samples_are_read_as_little_endian() -> None:
    framer = StreamFramer(rate=200, stream_rate=200, channels=1)

    (frame,) = framer.push(b"\x01\x00\x00\x01")

    assert frame.tolist() == [[1, 256]]


def test_a_stream_that_ends_before_any_audio_leaves_nothing() -> None:
    assert StreamFramer(24_000, 48_000, 1).flush() == []


def _resampled(data: bytes, stream_rate: int, rate: int, chunk: int) -> np.ndarray:
    framer = StreamFramer(rate, stream_rate, 1)
    frames = [f for i in range(0, len(data), chunk) for f in framer.push(data[i : i + chunk])]
    frames += framer.flush()
    return np.concatenate(frames, axis=1)[0]


def _tones(freqs: list[float], rate: int, samples: int) -> np.ndarray:
    t = np.arange(samples) / rate
    return 2500 * np.sin(2 * np.pi * np.outer(freqs, t)).sum(axis=0)


def test_a_resampled_stream_is_the_same_however_its_bytes_are_chunked() -> None:
    data = pcm(_tones([300, 1000, 3000, 9000], 48_000, 48_000).astype(np.int16))

    outputs = [_resampled(data, 48_000, 24_000, chunk) for chunk in (len(data), 2, 997, 15_000)]

    assert all(np.array_equal(output, outputs[0]) for output in outputs[1:])


@pytest.mark.parametrize(
    ("stream_rate", "rate"), [(48_000, 24_000), (44_100, 24_000), (16_000, 48_000)]
)
def test_a_resampled_stream_matches_its_tones_rendered_at_the_tracks_rate(
    stream_rate: int, rate: int
) -> None:
    freqs = [300, 1000, 3000, 0.4 * min(stream_rate, rate)]
    data = pcm(_tones(freqs, stream_rate, stream_rate).astype(np.int16))

    out = _resampled(data, stream_rate, rate, len(data)).astype(np.float64)
    reference = _tones(freqs, rate, out.size)

    # The first and last few milliseconds hold the filter's start and end.
    edge = rate // 50
    signal, error = reference[edge:-edge], (out - reference)[edge:-edge]
    assert 10 * np.log10(np.sum(signal**2) / np.sum(error**2)) > 60


def test_a_tone_above_the_tracks_band_is_filtered_out_not_folded_back() -> None:
    t = np.arange(48_000) / 48_000
    data = pcm((8000 * np.sin(2 * np.pi * 15_000 * t)).astype(np.int16))

    out = _resampled(data, 48_000, 24_000, len(data)).astype(np.float64)

    edge = 24_000 // 50
    level = np.sqrt(np.mean(out[edge:-edge] ** 2)) / (8000 / np.sqrt(2))
    assert level < 10 ** (-60 / 20)


def test_a_stream_at_a_lower_rate_is_upsampled_to_the_tracks() -> None:
    t = np.arange(16_000) / 16_000
    tone = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    framer = StreamFramer(48_000, 16_000, 1)

    frames = framer.push(pcm(tone)) + framer.flush()
    out = np.concatenate(frames, axis=1)[0]

    assert all(f.shape == (1, 480) for f in frames[:-1])
    assert abs(out.size - 48_000) <= 480
    spectrum = np.abs(np.fft.rfft(out.astype(np.float64)))
    assert abs(np.fft.rfftfreq(out.size, 1 / 48_000)[spectrum.argmax()] - 440) < 3


# --- feeding input tracks ---------------------------------------------------


class Sink:
    def __init__(self) -> None:
        self.frames: list[tuple[ConnId, str, InputFrame]] = []

    def __call__(self, conn_id: ConnId, track: str, frame: InputFrame) -> None:
        self.frames.append((conn_id, track, frame))

    def metadata(self) -> list[dict[str, Any]]:
        return [json.loads(frame.metadata or b"{}") for _, _, frame in self.frames]


def streams(sink: Sink, held_by: ConnId | None = None) -> InputStreams:
    """Input streams whose claims fail for anyone but *held_by*, when it is set."""
    return InputStreams(
        {"agent_audio": AGENT, "camera": CAMERA},
        sink,
        lambda conn_id, _track: held_by is None or conn_id == held_by,
    )


def test_a_stream_feeds_its_track_and_ends_with_an_empty_frame() -> None:
    sink = Sink()
    inputs = streams(sink)
    attributes = {"sample_rate": "24000", "num_channels": "1"}

    assert inputs.open(ALICE, "AUDIO_1", "agent_audio", attributes) is None
    inputs.feed(ALICE, "AUDIO_1", pcm(np.ones(500, np.int16)))
    inputs.end(ALICE, "AUDIO_1")

    shapes = [frame.data.shape for _, _, frame in sink.frames]
    assert shapes == [(1, 240), (1, 240), (1, 20), (1, 0)]
    assert {(conn, track) for conn, track, _ in sink.frames} == {(ALICE, "agent_audio")}
    assert sink.metadata()[0] == {"stream_id": "AUDIO_1", "attributes": attributes}
    assert sink.metadata()[-1] == {"stream_id": "AUDIO_1", "ended": True}


def test_two_senders_may_use_the_same_stream_id() -> None:
    sink = Sink()
    inputs = streams(sink)
    inputs.open(ALICE, "reply", "agent_audio", {})
    inputs.open(BOB, "reply", "agent_audio", {})

    inputs.end(BOB, "reply")

    assert [conn for conn, _, _ in sink.frames] == [BOB]
    inputs.feed(ALICE, "reply", pcm(np.ones(240, np.int16)))
    assert [conn for conn, _, _ in sink.frames] == [BOB, ALICE]


def test_a_stream_that_is_not_open_is_neither_fed_nor_ended() -> None:
    sink = Sink()
    inputs = streams(sink)

    inputs.feed(ALICE, "AUDIO_1", pcm(np.ones(240, np.int16)))
    inputs.end(ALICE, "AUDIO_1")

    assert sink.frames == []


def test_a_sender_that_leaves_ends_its_streams_and_only_its_own() -> None:
    sink = Sink()
    inputs = streams(sink)
    ended: list[str] = []
    inputs.open(ALICE, "a", "agent_audio", {}, on_end=lambda: ended.append("a"))
    inputs.open(BOB, "b", "agent_audio", {}, on_end=lambda: ended.append("b"))

    inputs.end_from(ALICE)

    assert ended == ["a"]
    assert sink.metadata() == [{"stream_id": "a", "ended": True}]


def test_closing_ends_every_open_stream_once() -> None:
    sink = Sink()
    inputs = streams(sink)
    ended: list[str] = []
    inputs.open(ALICE, "a", "agent_audio", {}, on_end=lambda: ended.append("a"))

    inputs.close()
    inputs.close()
    inputs.end(ALICE, "a")

    assert ended == ["a"]
    assert len(sink.frames) == 1


@pytest.mark.parametrize(
    ("track", "attributes", "held_by", "reason"),
    [
        ("no_such_track", {}, None, "is not an input track"),
        ("agent_audio", {"sample_rate": "1000"}, None, "out of range"),
        ("agent_audio", {"num_channels": "two"}, None, "out of range"),
        ("agent_audio", {}, BOB, "another client holds"),
    ],
)
def test_a_refused_stream_says_why_and_feeds_nothing(
    track: str, attributes: dict[str, str], held_by: ConnId | None, reason: str
) -> None:
    sink = Sink()
    inputs = streams(sink, held_by=held_by)

    refused = inputs.open(ALICE, "s", track, attributes)
    inputs.feed(ALICE, "s", pcm(np.ones(240, np.int16)))

    assert refused is not None
    assert reason in refused
    assert sink.frames == []


def test_a_stream_past_the_open_bound_is_refused() -> None:
    inputs = streams(Sink())
    for i in range(MAX_OPEN_INPUT_STREAMS):
        assert inputs.open(ALICE, f"s{i}", "agent_audio", {}) is None

    refused = inputs.open(ALICE, "one too many", "agent_audio", {})

    assert refused is not None
    assert "already open" in refused


def test_the_open_bound_is_counted_per_track() -> None:
    second = TrackInfo(
        name="second_audio", kind=TrackKind.AUDIO, rate=24_000, direction=TrackDirection.IN
    )
    inputs = InputStreams({"agent_audio": AGENT, "second_audio": second}, Sink(), lambda *_: True)
    for i in range(MAX_OPEN_INPUT_STREAMS):
        assert inputs.open(ALICE, f"s{i}", "agent_audio", {}) is None

    assert inputs.open(ALICE, "other", "second_audio", {}) is None


def test_a_stream_without_an_id_is_refused() -> None:
    sink = Sink()
    inputs = streams(sink)

    refused = inputs.open(ALICE, "", "agent_audio", {})

    assert refused is not None
    assert "stream_id" in refused
    inputs.feed(ALICE, "", pcm(np.ones(240, np.int16)))
    assert sink.frames == []


def test_a_stream_id_is_unique_among_its_senders_streams_on_every_track() -> None:
    second = TrackInfo(
        name="second_audio", kind=TrackKind.AUDIO, rate=24_000, direction=TrackDirection.IN
    )
    inputs = InputStreams({"agent_audio": AGENT, "second_audio": second}, Sink(), lambda *_: True)
    assert inputs.open(ALICE, "reply", "agent_audio", {}) is None

    refused = inputs.open(ALICE, "reply", "second_audio", {})

    assert refused is not None
    assert "already open" in refused


def test_an_end_callback_that_ends_another_stream_leaves_teardown_whole() -> None:
    sink = Sink()
    inputs = streams(sink)
    ended: list[str] = []

    def end_a() -> None:
        ended.append("a")
        inputs.end(ALICE, "b")

    inputs.open(ALICE, "a", "agent_audio", {}, on_end=end_a)
    inputs.open(ALICE, "b", "agent_audio", {}, on_end=lambda: ended.append("b"))
    inputs.open(ALICE, "c", "agent_audio", {}, on_end=lambda: ended.append("c"))

    inputs.close()

    inputs.close()

    assert ended == ["a", "b", "c"]
    assert sorted(m["stream_id"] for m in sink.metadata()) == ["a", "b", "c"]


def test_a_second_stream_with_an_id_its_sender_has_open_is_refused() -> None:
    sink = Sink()
    inputs = streams(sink)
    assert inputs.open(ALICE, "reply", "agent_audio", {}) is None

    refused = inputs.open(ALICE, "reply", "agent_audio", {})

    assert refused is not None
    assert "already open" in refused
    inputs.end(ALICE, "reply")
    assert sink.metadata() == [{"stream_id": "reply", "ended": True}]


def test_decoded_audio_frames_are_cut_like_bytes() -> None:
    sink = Sink()
    inputs = streams(sink)
    inputs.open(ALICE, "reply", "agent_audio", {"sample_rate": "24000"})

    inputs.feed_frame(ALICE, "reply", InputFrame(data=np.ones((1, 300), np.int16)))
    inputs.feed_frame(ALICE, "reply", InputFrame(data=np.ones((1, 200), np.int16)))
    inputs.end(ALICE, "reply")

    assert [f.data.shape for _, _, f in sink.frames] == [(1, 240), (1, 240), (1, 20), (1, 0)]


def test_decoded_audio_at_another_rate_is_resampled_to_the_tracks() -> None:
    t = np.arange(48_000) / 48_000
    tone = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16).reshape(1, -1)
    sink = Sink()
    inputs = streams(sink)
    inputs.open(ALICE, "reply", "agent_audio", {"sample_rate": "48000"})

    for start in range(0, tone.shape[1], 4800):
        inputs.feed_frame(ALICE, "reply", InputFrame(data=tone[:, start : start + 4800]))
    inputs.end(ALICE, "reply")
    out = np.concatenate([f.data for _, _, f in sink.frames], axis=1)[0]

    assert abs(out.size - 24_000) <= 240
    spectrum = np.abs(np.fft.rfft(out.astype(np.float64)))
    assert abs(np.fft.rfftfreq(out.size, 1 / 24_000)[spectrum.argmax()] - 440) < 3


def test_a_video_stream_passes_each_frame_on_and_ends_with_an_empty_picture() -> None:
    sink = Sink()
    inputs = streams(sink)
    picture = np.full((4, 6, 3), 7, np.uint8)

    assert inputs.open(ALICE, "clip", "camera", {}) is None
    inputs.feed_frame(ALICE, "clip", InputFrame(data=picture, metadata=b"own", capture_time_us=12))
    inputs.feed(ALICE, "clip", b"bytes feed only an audio stream")
    inputs.end(ALICE, "clip")

    (_, track, first), (_, _, last) = sink.frames
    assert track == "camera"
    assert first.data is picture
    assert first.capture_time_us == 12
    assert sink.metadata() == [
        {"stream_id": "clip", "attributes": {}},
        {"stream_id": "clip", "ended": True},
    ]
    assert last.data.shape == (0, 0, 3)


def test_open_streams_are_counted_and_found_by_sender_and_id() -> None:
    inputs = streams(Sink())
    inputs.open(ALICE, "a", "agent_audio", {})
    inputs.open(BOB, "b", "camera", {})

    assert inputs.open_count == 2
    assert inputs.track_of(ALICE, "a") == "agent_audio"
    assert inputs.track_of(BOB, "a") is None

    inputs.end_from(BOB)

    assert inputs.open_count == 1
