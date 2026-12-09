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
TOPICS = {"lk.audio_stream": "agent_audio", "video.stream": "camera"}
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


def test_a_stream_resampled_in_odd_sized_chunks_stays_continuous() -> None:
    t = np.arange(48_000) / 48_000
    data = pcm((8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16))
    framer = StreamFramer(24_000, 48_000, 1)

    frames = [f for i in range(0, len(data), 997) for f in framer.push(data[i : i + 997])]
    frames += framer.flush()
    out = np.concatenate(frames, axis=1)[0]

    assert abs(out.size - 24_000) <= 240
    spectrum = np.abs(np.fft.rfft(out.astype(np.float64)))
    assert abs(np.fft.rfftfreq(out.size, 1 / 24_000)[spectrum.argmax()] - 440) < 3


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
        TOPICS,
        sink,
        lambda conn_id, _track: held_by is None or conn_id == held_by,
    )


def test_a_stream_feeds_its_track_and_ends_with_an_empty_frame() -> None:
    sink = Sink()
    inputs = streams(sink)
    attributes = {"sample_rate": "24000", "num_channels": "1"}

    assert inputs.open(ALICE, "AUDIO_1", "lk.audio_stream", attributes) is None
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
    inputs.open(ALICE, "reply", "lk.audio_stream", {})
    inputs.open(BOB, "reply", "lk.audio_stream", {})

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
    inputs.open(ALICE, "a", "lk.audio_stream", {}, on_end=lambda: ended.append("a"))
    inputs.open(BOB, "b", "lk.audio_stream", {}, on_end=lambda: ended.append("b"))

    inputs.end_from(ALICE)

    assert ended == ["a"]
    assert sink.metadata() == [{"stream_id": "a", "ended": True}]


def test_closing_ends_every_open_stream_once() -> None:
    sink = Sink()
    inputs = streams(sink)
    ended: list[str] = []
    inputs.open(ALICE, "a", "lk.audio_stream", {}, on_end=lambda: ended.append("a"))

    inputs.close()
    inputs.close()
    inputs.end(ALICE, "a")

    assert ended == ["a"]
    assert len(sink.frames) == 1


@pytest.mark.parametrize(
    ("topic", "attributes", "held_by", "reason"),
    [
        ("unknown.topic", {}, None, "no audio input track takes"),
        ("video.stream", {}, None, "no audio input track takes"),
        ("lk.audio_stream", {"sample_rate": "1000"}, None, "out of range"),
        ("lk.audio_stream", {"num_channels": "two"}, None, "out of range"),
        ("lk.audio_stream", {}, BOB, "another client holds"),
    ],
)
def test_a_refused_stream_says_why_and_feeds_nothing(
    topic: str, attributes: dict[str, str], held_by: ConnId | None, reason: str
) -> None:
    sink = Sink()
    inputs = streams(sink, held_by=held_by)

    refused = inputs.open(ALICE, "s", topic, attributes)
    inputs.feed(ALICE, "s", pcm(np.ones(240, np.int16)))

    assert refused is not None
    assert reason in refused
    assert sink.frames == []


def test_a_stream_past_the_open_bound_is_refused() -> None:
    inputs = streams(Sink())
    for i in range(MAX_OPEN_INPUT_STREAMS):
        assert inputs.open(ALICE, f"s{i}", "lk.audio_stream", {}) is None

    refused = inputs.open(ALICE, "one too many", "lk.audio_stream", {})

    assert refused is not None
    assert "already open" in refused


def test_a_stream_without_an_id_is_refused() -> None:
    sink = Sink()
    inputs = streams(sink)

    refused = inputs.open(ALICE, "", "lk.audio_stream", {})

    assert refused is not None
    assert "stream_id" in refused
    inputs.feed(ALICE, "", pcm(np.ones(240, np.int16)))
    assert sink.frames == []


def test_a_second_stream_with_an_id_its_sender_has_open_is_refused() -> None:
    sink = Sink()
    inputs = streams(sink)
    assert inputs.open(ALICE, "reply", "lk.audio_stream", {}) is None

    refused = inputs.open(ALICE, "reply", "lk.audio_stream", {})

    assert refused is not None
    assert "already open" in refused
    assert inputs.open_count == 1
    inputs.end(ALICE, "reply")
    assert sink.metadata() == [{"stream_id": "reply", "ended": True}]


def test_open_count_counts_the_streams_still_open() -> None:
    inputs = streams(Sink())
    inputs.open(ALICE, "a", "lk.audio_stream", {})
    inputs.open(BOB, "b", "lk.audio_stream", {})
    assert inputs.open_count == 2

    inputs.end(ALICE, "a")

    assert inputs.open_count == 1
