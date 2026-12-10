"""Input tracks fed from streams: media a client sends with a start and an end.

A stream is how a client sends media to an input track as one piece with a
known start and end, such as one utterance, and as fast as it has it rather
than in real time. It feeds one declared input track. Each transport hands its
streams here, so a model reads them the same way whichever transport they came
over: the LiveKit transport hands over its participants' byte streams, once it
has mapped each one's topic to its track, and the runner hands over the
streams a client pushes on the data channel.

Audio arrives as ``pcm_s16le`` bytes or as decoded mono samples, and is cut
into 10 ms frames at the track's declared rate, in mono, using the stream's
``sample_rate`` and ``num_channels`` attributes. Each frame's ``metadata``
names the stream, as JSON::

    {"stream_id": "AUDIO_x7Kq", "attributes": {"sample_rate": "24000", "num_channels": "1"}}

and after its last frame comes one with no samples, ``data`` of shape
``(1, 0)``, and ``{"stream_id": "AUDIO_x7Kq", "ended": true}``. Video frames
pass through one by one, keeping their capture time, with the stream's
metadata in place of their own; after the last one comes an empty frame of
shape ``(0, 0, 3)`` with the same end metadata.

A stream ends when it closes or when its sender leaves. A new stream on the
track never ends one that is still open: up to :data:`MAX_OPEN_INPUT_STREAMS`
feed the track at once, each to its own end, and their frames interleave in
the order they arrive. A model that plays streams one after another, such as
one utterance each, tells them apart by ``stream_id``. A stream past the bound
is refused.

An audio stream without the attributes is taken to be at the track's rate, in
mono; one whose ``sample_rate`` is not between :data:`MIN_STREAM_RATE` and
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
"""How many streams may feed one input track at once.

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
    """Cut one audio stream into 10 ms mono frames at the track's rate.

    The stream arrives as ``pcm_s16le`` bytes in chunks of any size, so a
    sample split between two chunks is carried over, or as samples already
    mixed down to mono. A stream at the track's rate is cut as it is, sample for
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
        return self.push_samples(samples)

    def push_samples(self, samples: npt.NDArray[np.int16]) -> list[npt.NDArray[np.int16]]:
        """Take mono samples of the stream and return the whole frames they complete."""
        if not samples.size:
            return []
        return self._frames(self._resample(samples.reshape(-1)))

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
    """A stream that feeds an input track."""

    stream_id: str
    conn_id: ConnId
    track: str
    framer: StreamFramer | None
    """Cuts an audio stream into frames; ``None`` for a video stream."""
    metadata: bytes
    on_end: Callable[[], None] | None


class InputStreams:
    """Feed the model's input tracks from the streams clients send.

    A stream is known by its sender's connection and its ``stream_id``, so two
    clients may use the same id. Feeding or ending a stream that is not open,
    because it was refused or has ended, does nothing.

    Args:
        inputs: The model's declared input tracks, by name.
        sink: Where each input frame goes.
        claim: Claims an input track for a stream's sender.
    """

    def __init__(
        self,
        inputs: Mapping[str, TrackInfo],
        sink: MediaSink,
        claim: InputClaim,
    ) -> None:
        self._inputs = dict(inputs)
        self._sink = sink
        self._claim = claim
        # Each input track, and the streams open on it in the order they opened.
        self._open: dict[str, dict[tuple[ConnId, str], _Stream]] = {}

    @property
    def open_count(self) -> int:
        """How many streams are open, on every track."""
        return sum(len(streams) for streams in self._open.values())

    def track_of(self, conn_id: ConnId, stream_id: str) -> str | None:
        """Return the track *conn_id*'s stream *stream_id* feeds; ``None`` when it is not open."""
        stream = self._find(conn_id, stream_id)
        return None if stream is None else stream.track

    def open(
        self,
        conn_id: ConnId,
        stream_id: str,
        track: str,
        attributes: Mapping[str, str],
        on_end: Callable[[], None] | None = None,
    ) -> str | None:
        """Start feeding an input track from a stream a client opened.

        Streams already open on the track go on feeding it.

        Args:
            conn_id: The sender's connection.
            stream_id: The stream's id: not empty, and unique among its sender's
                open streams.
            track: The input track the stream feeds.
            attributes: An audio stream's ``sample_rate`` and ``num_channels``,
                both optional. A video stream's are only passed on in its
                frames' metadata.
            on_end: Called once when the stream ends, however it ends.

        Returns:
            ``None`` when the stream feeds the track, or why it was refused: its
            id is empty or its sender already has a stream of that id open,
            *track* is not an input track of the model, an audio stream's
            format is unusable, :data:`MAX_OPEN_INPUT_STREAMS` are open on the
            track, or another client holds the track.
        """
        if not stream_id:
            return "a stream needs a stream_id"
        if self._find(conn_id, stream_id) is not None:
            return f"a stream with the id {stream_id!r} is already open"
        info = self._inputs.get(track)
        if info is None:
            return f"{track!r} is not an input track of the model"
        framer: StreamFramer | None = None
        if info.kind is TrackKind.AUDIO:
            rate = _attribute(
                attributes, "sample_rate", int(info.rate), MIN_STREAM_RATE, MAX_STREAM_RATE
            )
            channels = _attribute(attributes, "num_channels", 1, 1, MAX_STREAM_CHANNELS)
            if rate is None or channels is None:
                logger.warning(
                    "refused an input stream with an unusable audio format",
                    track=track,
                    sample_rate=attributes.get("sample_rate"),
                    num_channels=attributes.get("num_channels"),
                )
                return "the stream's sample_rate or num_channels is out of range"
            framer = StreamFramer(int(info.rate), rate, channels)
        open_count = len(self._open.get(track, {}))
        if open_count >= MAX_OPEN_INPUT_STREAMS:
            logger.warning(
                "refused an input stream: too many open on its track",
                track=track,
                open_streams=open_count,
            )
            return f"{MAX_OPEN_INPUT_STREAMS} streams are already open on the track {track!r}"
        if not self._claim(conn_id, track):
            logger.debug("dropped a stream for an input track another client holds")
            return f"another client holds the input track {track!r}"
        self._open.setdefault(track, {})[(conn_id, stream_id)] = _Stream(
            stream_id=stream_id,
            conn_id=conn_id,
            track=track,
            framer=framer,
            metadata=json.dumps({"stream_id": stream_id, "attributes": dict(attributes)}).encode(),
            on_end=on_end,
        )
        return None

    def feed(self, conn_id: ConnId, stream_id: str, data: bytes) -> None:
        """Feed a chunk of an open audio stream's ``pcm_s16le`` bytes to its track.

        The track gets the whole frames the chunk completes.
        """
        stream = self._find(conn_id, stream_id)
        if stream is None or stream.framer is None:
            return
        for samples in stream.framer.push(data):
            self._push(stream, samples)

    def feed_frame(self, conn_id: ConnId, stream_id: str, frame: InputFrame) -> None:
        """Feed one decoded frame of an open stream to its track.

        An audio frame holds mono samples at the stream's rate, and the track
        gets the whole frames they complete. A video frame goes on as it is,
        with its capture time and the stream's metadata.
        """
        stream = self._find(conn_id, stream_id)
        if stream is None:
            return
        if stream.framer is None:
            self._sink(
                stream.conn_id,
                stream.track,
                InputFrame(
                    data=frame.data,
                    metadata=stream.metadata,
                    capture_time_us=frame.capture_time_us,
                ),
            )
            return
        samples = np.asarray(frame.data, dtype=np.int16)
        for cut in stream.framer.push_samples(samples):
            self._push(stream, cut)

    def end(self, conn_id: ConnId, stream_id: str) -> None:
        """End an open stream: send what it left, then its end frame."""
        stream = self._find(conn_id, stream_id)
        if stream is not None:
            self._end(stream)

    def end_from(self, conn_id: ConnId) -> None:
        """End every stream a client has open, when it leaves."""
        for stream in self._streams():
            if stream.conn_id == conn_id:
                self._end(stream)

    def end_track(self, conn_id: ConnId, track: str) -> None:
        """End every stream a client has open on *track*, when it gives the track up."""
        for stream in self._streams():
            if stream.conn_id == conn_id and stream.track == track:
                self._end(stream)

    def close(self) -> None:
        """End every open stream."""
        for stream in self._streams():
            self._end(stream)

    def _find(self, conn_id: ConnId, stream_id: str) -> _Stream | None:
        for streams in self._open.values():
            stream = streams.get((conn_id, stream_id))
            if stream is not None:
                return stream
        return None

    def _streams(self) -> list[_Stream]:
        """Every open stream, in the order each track's streams opened."""
        return [stream for streams in self._open.values() for stream in streams.values()]

    def _end(self, stream: _Stream) -> None:
        # An end callback may end a sibling while end_from() or close() walks
        # its snapshot; the sibling is then already gone.
        streams = self._open.get(stream.track)
        key = (stream.conn_id, stream.stream_id)
        if streams is None or streams.get(key) is not stream:
            return
        del streams[key]
        if not streams:
            del self._open[stream.track]
        if stream.on_end is not None:
            stream.on_end()
        if stream.framer is None:
            empty: npt.NDArray[np.generic] = np.zeros((0, 0, 3), dtype=np.uint8)
        else:
            for samples in stream.framer.flush():
                self._push(stream, samples)
            empty = np.zeros((1, 0), dtype=np.int16)
        ended = json.dumps({"stream_id": stream.stream_id, "ended": True}).encode()
        self._sink(stream.conn_id, stream.track, InputFrame(data=empty, metadata=ended))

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
