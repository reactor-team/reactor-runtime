"""Input tracks fed from streams: audio a client sends with a start and an end.

A stream is how a client sends audio to an input track as one piece with a
known start and end, such as one utterance, and as fast as it has it rather
than in real time. It names a topic, which maps to the declared input track it
feeds, and carries ``pcm_s16le`` audio. Each transport hands its streams here,
so a model reads them the same way whichever transport they came over: the
LiveKit transport hands over its participants' byte streams, and the runner the
``StreamChunk`` messages a client sends on the Reactor protocol's data channel.

A stream is cut into 10 ms frames at the track's declared rate, in mono, using
the stream's ``sample_rate`` and ``num_channels`` attributes. Each frame's
``metadata`` names the stream, as JSON::

    {"stream_id": "AUDIO_x7Kq", "attributes": {"sample_rate": "24000", "num_channels": "1"}}

and after its last frame comes one with no samples, ``data`` of shape
``(1, 0)``, and ``{"stream_id": "AUDIO_x7Kq", "ended": true}``. A stream ends when
it closes or when its sender leaves. A new stream on the topic never ends one
that is still open: up to :data:`MAX_OPEN_INPUT_STREAMS` feed the track at
once, each to its own end, and their frames interleave in the order they
arrive. A model that plays streams one after another, such as one utterance
each, tells them apart by ``stream_id``. A stream past the bound is refused.

A stream without the attributes is taken to be at the track's rate, in mono;
one whose ``sample_rate`` is not between :data:`MIN_STREAM_RATE` and
:data:`MAX_STREAM_RATE`, or whose ``num_channels`` is not between 1 and
:data:`MAX_STREAM_CHANNELS`, is refused. So is a stream for an input track that
another client holds: each input track has one owner across the session,
whatever its transport.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import av
import numpy as np
import numpy.typing as npt

from reactor_runtime.core import ConnId, InputFrame, TrackInfo, TrackKind
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

FRAME_SECONDS = 0.01
"""The length of each audio frame cut from a stream."""

MIN_STREAM_RATE = 8_000
"""The lowest ``sample_rate`` a stream may declare."""

MAX_STREAM_RATE = 192_000
"""The highest ``sample_rate`` a stream may declare."""

MAX_STREAM_CHANNELS = 8
"""The most ``num_channels`` a stream may declare."""

MAX_OPEN_INPUT_STREAMS = 4
"""How many streams may feed one topic at once.

A sender that closes each stream before it opens the next can still have two
open here: the next stream's start may arrive before the runtime has read the
end of the one before. A stream past the bound is refused, so a stream already
feeding the track is never cut.
"""

_EMPTY = np.empty(0, dtype=np.int16)
_PCM_S16LE = np.dtype("<i2")

MediaSink = Callable[[ConnId, str, InputFrame], None]
"""Receives each input frame: the sender's connection, the input track, the frame."""

InputClaim = Callable[[ConnId, str], bool]
"""Claims an input track for a connection, session-wide; returns whether it was granted."""


class StreamFramer:
    """Cut one stream's ``pcm_s16le`` bytes into 10 ms mono frames at the track's rate.

    Bytes arrive in chunks of any size, so a sample split between two chunks
    is carried over. A stream at the track's rate is cut as it is, sample for
    sample; any other rate is resampled.

    Args:
        rate: The input track's declared rate.
        stream_rate: The stream's own rate.
        channels: The stream's channel count, mixed down to mono.
    """

    def __init__(self, rate: int, stream_rate: int, channels: int) -> None:
        self._channels = channels
        self._stream_rate = stream_rate
        self._frame = max(1, int(rate * FRAME_SECONDS))
        self._bytes = b""
        self._pending: npt.NDArray[np.int16] = _EMPTY
        self._resampler = (
            av.AudioResampler(format="s16", layout="mono", rate=rate)
            if stream_rate != rate
            else None
        )

    def push(self, data: bytes) -> list[npt.NDArray[np.int16]]:
        """Take a chunk of the stream and return the whole frames it completes."""
        data = self._bytes + data
        whole = len(data) - len(data) % (2 * self._channels)
        self._bytes = data[whole:]
        if not whole:
            return []
        samples = np.frombuffer(data[:whole], dtype=_PCM_S16LE).astype(np.int16, copy=False)
        if self._channels > 1:
            samples = samples.reshape(-1, self._channels).mean(axis=1).round().astype(np.int16)
        return self._frames(self._resample(samples))

    def flush(self) -> list[npt.NDArray[np.int16]]:
        """Return what the stream left: the resampler's tail and the last, shorter frame."""
        if self._resampler is not None:
            tail = [frame.to_ndarray().reshape(-1) for frame in self._resampler.resample(None)]
            self._pending = np.concatenate([self._pending, *tail]) if tail else self._pending
        frames = self._frames(_EMPTY)
        if self._pending.size:
            frames.append(self._pending.reshape(1, -1))
            self._pending = _EMPTY
        return frames

    def _resample(self, samples: npt.NDArray[np.int16]) -> npt.NDArray[np.int16]:
        if self._resampler is None:
            return samples
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self._stream_rate
        out = [chunk.to_ndarray().reshape(-1) for chunk in self._resampler.resample(frame)]
        if not out:
            return _EMPTY
        return np.concatenate(out).astype(np.int16)

    def _frames(self, samples: npt.NDArray[np.int16]) -> list[npt.NDArray[np.int16]]:
        pending = np.concatenate([self._pending, samples]) if samples.size else self._pending
        count = pending.size // self._frame
        frames = [
            pending[i * self._frame : (i + 1) * self._frame].reshape(1, -1).copy()
            for i in range(count)
        ]
        self._pending = pending[count * self._frame :]
        return frames


@dataclass
class _Stream:
    """A stream that feeds a topic's input track."""

    stream_id: str
    conn_id: ConnId
    track: str
    framer: StreamFramer
    metadata: bytes
    on_end: Callable[[], None] | None


class InputStreams:
    """Feed the model's input tracks from the streams clients send.

    A stream is known by its sender's connection and its ``stream_id``, so two
    clients may use the same id. Feeding or ending a stream that is not open,
    because it was refused or has ended, does nothing.

    Args:
        inputs: The model's declared input tracks, by name.
        topics: Each stream topic and the input track it feeds. A topic mapped
            to a track the model does not declare is left out.
        sink: Where each input frame goes.
        claim: Claims an input track for a stream's sender.
    """

    def __init__(
        self,
        inputs: Mapping[str, TrackInfo],
        topics: Mapping[str, str],
        sink: MediaSink,
        claim: InputClaim,
    ) -> None:
        self._inputs = dict(inputs)
        self._topics = {topic: track for topic, track in topics.items() if track in self._inputs}
        self._sink = sink
        self._claim = claim
        # Each topic, and the streams open on it in the order they opened.
        self._open: dict[str, dict[tuple[ConnId, str], _Stream]] = {}

    @property
    def topics(self) -> list[str]:
        """The stream topics that feed an input track."""
        return list(self._topics)

    @property
    def open_count(self) -> int:
        """How many streams are open, on every topic."""
        return sum(len(streams) for streams in self._open.values())

    def open(
        self,
        conn_id: ConnId,
        stream_id: str,
        topic: str,
        attributes: Mapping[str, str],
        on_end: Callable[[], None] | None = None,
    ) -> str | None:
        """Start feeding an input track from a stream a client opened.

        Streams already open on the topic go on feeding the track.

        Args:
            conn_id: The sender's connection.
            stream_id: The stream's id: not empty, and unique among its sender's
                open streams.
            topic: What the stream is for; it maps to the input track it feeds.
            attributes: The stream's ``sample_rate`` and ``num_channels``, both optional.
            on_end: Called once when the stream ends, however it ends.

        Returns:
            ``None`` when the stream feeds the track, or why it was refused: its
            id is empty or its sender already has a stream of that id open, its
            topic maps to no audio input track, its format is unusable,
            :data:`MAX_OPEN_INPUT_STREAMS` are open on the topic, or another
            client holds the track.
        """
        if not stream_id:
            return "a stream needs a stream_id"
        if self._find(conn_id, stream_id) is not None:
            return f"a stream with the id {stream_id!r} is already open"
        track = self._topics.get(topic)
        info = self._inputs.get(track or "")
        if track is None or info is None or info.kind is not TrackKind.AUDIO:
            return f"no audio input track takes the stream topic {topic!r}"
        rate = _attribute(
            attributes, "sample_rate", int(info.rate), MIN_STREAM_RATE, MAX_STREAM_RATE
        )
        channels = _attribute(attributes, "num_channels", 1, 1, MAX_STREAM_CHANNELS)
        if rate is None or channels is None:
            logger.warning(
                "refused an input stream with an unusable audio format",
                topic=topic,
                sample_rate=attributes.get("sample_rate"),
                num_channels=attributes.get("num_channels"),
            )
            return "the stream's sample_rate or num_channels is out of range"
        open_count = len(self._open.get(topic, {}))
        if open_count >= MAX_OPEN_INPUT_STREAMS:
            logger.warning(
                "refused an input stream: too many open on its topic",
                topic=topic,
                open_streams=open_count,
            )
            return f"{MAX_OPEN_INPUT_STREAMS} streams are already open on the topic {topic!r}"
        if not self._claim(conn_id, track):
            logger.debug("dropped a stream for an input track another client holds")
            return f"another client holds the input track {track!r}"
        self._open.setdefault(topic, {})[(conn_id, stream_id)] = _Stream(
            stream_id=stream_id,
            conn_id=conn_id,
            track=track,
            framer=StreamFramer(int(info.rate), rate, channels),
            metadata=json.dumps({"stream_id": stream_id, "attributes": dict(attributes)}).encode(),
            on_end=on_end,
        )
        return None

    def feed(self, conn_id: ConnId, stream_id: str, data: bytes) -> None:
        """Feed a chunk of an open stream to its track, as the whole frames it completes."""
        stream = self._find(conn_id, stream_id)
        if stream is None:
            return
        for samples in stream.framer.push(data):
            self._push(stream, samples)

    def end(self, conn_id: ConnId, stream_id: str) -> None:
        """End an open stream: send what it left, then its end frame."""
        for topic, streams in self._open.items():
            stream = streams.get((conn_id, stream_id))
            if stream is not None:
                self._end(topic, stream)
                return

    def end_from(self, conn_id: ConnId) -> None:
        """End every stream a client has open, when it leaves."""
        for topic, stream in self._streams():
            if stream.conn_id == conn_id:
                self._end(topic, stream)

    def end_track(self, conn_id: ConnId, track: str) -> None:
        """End every stream a client has open on *track*, when it gives the track up."""
        for topic, stream in self._streams():
            if stream.conn_id == conn_id and stream.track == track:
                self._end(topic, stream)

    def close(self) -> None:
        """End every open stream."""
        for topic, stream in self._streams():
            self._end(topic, stream)

    def _find(self, conn_id: ConnId, stream_id: str) -> _Stream | None:
        for streams in self._open.values():
            stream = streams.get((conn_id, stream_id))
            if stream is not None:
                return stream
        return None

    def _streams(self) -> list[tuple[str, _Stream]]:
        """Every open stream with its topic, in the order each topic's streams opened."""
        return [(topic, s) for topic, streams in self._open.items() for s in streams.values()]

    def _end(self, topic: str, stream: _Stream) -> None:
        streams = self._open[topic]
        del streams[(stream.conn_id, stream.stream_id)]
        if not streams:
            del self._open[topic]
        if stream.on_end is not None:
            stream.on_end()
        for samples in stream.framer.flush():
            self._push(stream, samples)
        ended = json.dumps({"stream_id": stream.stream_id, "ended": True}).encode()
        self._sink(
            stream.conn_id,
            stream.track,
            InputFrame(data=np.zeros((1, 0), dtype=np.int16), metadata=ended),
        )

    def _push(self, stream: _Stream, samples: npt.NDArray[np.int16]) -> None:
        self._sink(stream.conn_id, stream.track, InputFrame(data=samples, metadata=stream.metadata))


def _attribute(
    attributes: Mapping[str, str], key: str, default: int, low: int, high: int
) -> int | None:
    """Read an integer stream attribute: *default* when absent, ``None`` when unusable."""
    value = attributes.get(key)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if low <= parsed <= high else None
