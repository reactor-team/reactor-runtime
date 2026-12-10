"""Turn the streams a client pushes on the data channel into frames on the model's input tracks.

A push entry that sets ``stream_id`` is part of a stream: a run of frames to
one input track with a start and an end, sent as fast as the client has it
(see ``TrackFrames.stream_id`` in the wire protocol). :class:`PushedStreams`
opens a stream on the first entry that names its id, feeds it the entry's
frames, which are raw, and ends it on the entry that sets ``stream_end`` or when its
client leaves. The frames go through
:class:`~reactor_runtime.transport.input_streams.InputStreams`, the code a
LiveKit byte stream goes through, so a model reads a stream the same way
whichever transport it came over.

A stream the runtime cannot take is refused once, through the refusal
callback, and the client's later entries for it are dropped until one sets
``stream_end``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from reactor_runtime.core import ConnId, InputFrame, TrackInfo, TrackKind
from reactor_runtime.log import get_logger
from reactor_runtime.message_gateway import InboundPush
from reactor_runtime.protocol.frames import (
    FrameEncodingError,
    check_frame,
    decode_frame,
)
from reactor_runtime.transport.input_streams import (
    MAX_STREAM_CHANNELS,
    InputClaim,
    InputStreams,
)
from reactor_wire.v1 import platform_pb2, step_pb2

logger = get_logger(__name__)

REFUSED_STREAMS_KEPT = 16
"""How many refused stream ids are remembered per connection, so their later entries are dropped.

The oldest is forgotten past the bound. An entry for a forgotten id opens a
new stream, which the runtime refuses or takes as any other.
"""

StreamWrite = Callable[[ConnId, Mapping[str, Sequence[InputFrame]]], None]
"""Writes a client's stream frames to the model's input tracks, by track, in order."""

StreamRefusal = Callable[[ConnId, str, str, str], None]
"""Tells a client its stream was refused: the connection, the track, the stream id, why."""

_RAW_ENCODINGS = frozenset({step_pb2.FRAME_ENCODING_UNSPECIFIED, step_pb2.FRAME_ENCODING_RAW})

_WIRE_TRACK_KINDS = {
    platform_pb2.TRACK_KIND_VIDEO: TrackKind.VIDEO,
    platform_pb2.TRACK_KIND_AUDIO: TrackKind.AUDIO,
}


class PushedStreams:
    """The streams clients push to the model's input tracks.

    Args:
        write: Where each push's stream frames go, once the push is read.
        claim: Claims an input track for a stream's client, which may already
            hold it.
        refuse: Tells a client a stream of its was refused.
    """

    def __init__(self, write: StreamWrite, claim: InputClaim, refuse: StreamRefusal) -> None:
        self._write = write
        self._claim = claim
        self._refuse = refuse
        self._inputs: dict[str, TrackInfo] = {}
        self._streams = self._new_streams()
        # Each connection's refused stream ids, oldest first.
        self._refused: dict[ConnId, dict[str, None]] = {}
        # The frames of the push being read, by connection and track; None
        # between pushes, when a stream's end frames are written at once.
        self._pending: dict[ConnId, dict[str, list[InputFrame]]] | None = None

    @property
    def open_count(self) -> int:
        """How many streams are open, on every track and connection."""
        return self._streams.open_count

    def declare(self, inputs: Mapping[str, TrackInfo]) -> None:
        """Take the model's input tracks, which every stream feeds one of."""
        self._inputs = dict(inputs)
        self._streams = self._new_streams()

    def push(self, push: InboundPush) -> None:
        """Feed the push's stream entries to their streams, and write their frames.

        Entries without a ``stream_id`` are left alone. The frames the push
        completes are written together, after the whole push is read.
        """
        if not any(entry.HasField("stream_id") for entry in push.tracks):
            return
        self._pending = {}
        try:
            for entry in push.tracks:
                if entry.HasField("stream_id"):
                    self._read(push.conn_id, entry)
        finally:
            pending, self._pending = self._pending, None
        for conn_id, frames in pending.items():
            self._write(conn_id, frames)

    def end_from(self, conn_id: ConnId) -> None:
        """End every stream a client has open, as it leaves."""
        self._refused.pop(conn_id, None)
        self._streams.end_from(conn_id)

    def end_track(self, conn_id: ConnId, track: str) -> None:
        """End every stream a client has open on *track*, as it gives the track up."""
        self._streams.end_track(conn_id, track)

    def reset(self) -> None:
        """Forget every stream as the session ends, writing nothing more."""
        self._refused.clear()
        self._streams = self._new_streams()

    def _new_streams(self) -> InputStreams:
        return InputStreams(self._inputs, self._sink, self._claim)

    def _read(self, conn_id: ConnId, entry: step_pb2.TrackFrames) -> None:
        stream_id = entry.stream_id
        refused = self._refused.get(conn_id, {})
        if stream_id in refused:
            if entry.stream_end:
                self._forget_refusal(conn_id, stream_id)
            return
        track = self._streams.track_of(conn_id, stream_id)
        if track is None:
            reason = (
                self._kind_problem(entry)
                or _rate_problem(entry)
                or self._opening_frame_problem(entry)
                or self._streams.open(conn_id, stream_id, entry.track, self._attributes(entry))
            )
            if reason is not None:
                self._refuse(conn_id, entry.track, stream_id, reason)
                if not entry.stream_end:
                    self._remember_refusal(conn_id, stream_id)
                return
            track = entry.track
        elif track != entry.track:
            logger.debug(
                "dropped pushed stream frames naming another track than their stream's",
                stream_id=stream_id,
                track=entry.track,
                stream_track=track,
            )
            return
        kind = self._inputs[track].kind
        for frame in entry.frames:
            decoded = _decode(frame, kind)
            if decoded is not None:
                self._streams.feed_frame(conn_id, stream_id, decoded)
        if entry.stream_end:
            self._streams.end(conn_id, stream_id)

    def _kind_problem(self, entry: step_pb2.TrackFrames) -> str | None:
        info = self._inputs.get(entry.track)
        kind = _WIRE_TRACK_KINDS.get(entry.kind)
        if info is None or entry.kind == platform_pb2.TRACK_KIND_UNSPECIFIED or kind is info.kind:
            return None
        return f"{entry.track!r} takes {info.kind}, not {kind or 'another kind'}"

    def _opening_frame_problem(self, entry: step_pb2.TrackFrames) -> str | None:
        """Why the frames of a stream's first entry cannot feed its track, or ``None``."""
        info = self._inputs.get(entry.track)
        if info is None:
            return None
        for frame in entry.frames:
            problem = _frame_problem(frame, info.kind)
            if problem is not None:
                return problem
        return None

    def _attributes(self, entry: step_pb2.TrackFrames) -> dict[str, str]:
        """The format an audio stream's first entry declares, as LiveKit stream attributes."""
        info = self._inputs.get(entry.track)
        if info is None or info.kind is not TrackKind.AUDIO:
            return {}
        attributes: dict[str, str] = {}
        if entry.rate > 0:
            attributes["sample_rate"] = str(round(entry.rate))
        if entry.frames and len(entry.frames[0].shape) == 2:
            attributes["num_channels"] = str(entry.frames[0].shape[0])
        return attributes

    def _sink(self, conn_id: ConnId, track: str, frame: InputFrame) -> None:
        if self._pending is None:
            self._write(conn_id, {track: [frame]})
            return
        self._pending.setdefault(conn_id, {}).setdefault(track, []).append(frame)

    def _remember_refusal(self, conn_id: ConnId, stream_id: str) -> None:
        refused = self._refused.setdefault(conn_id, {})
        refused[stream_id] = None
        while len(refused) > REFUSED_STREAMS_KEPT:
            del refused[next(iter(refused))]

    def _forget_refusal(self, conn_id: ConnId, stream_id: str) -> None:
        refused = self._refused.get(conn_id)
        if refused is None:
            return
        refused.pop(stream_id, None)
        if not refused:
            del self._refused[conn_id]


def _rate_problem(entry: step_pb2.TrackFrames) -> str | None:
    """Why a stream's first entry declares an unusable rate, or ``None``; zero means the track's."""
    if entry.rate == 0 or (math.isfinite(entry.rate) and entry.rate > 0):
        return None
    return f"the stream's rate must be a positive number, or zero for the track's; got {entry.rate}"


def _frame_problem(frame: step_pb2.Frame, kind: TrackKind) -> str | None:
    """Why a frame cannot feed a stream on a track of *kind*, or ``None``."""
    if frame.encoding not in _RAW_ENCODINGS:
        return "a stream carries raw frames only"
    try:
        check_frame(frame, kind)
    except FrameEncodingError as error:
        return str(error)
    if kind is TrackKind.AUDIO and len(frame.shape) == 2 and frame.shape[0] > MAX_STREAM_CHANNELS:
        return f"an audio frame of a stream has at most {MAX_STREAM_CHANNELS} channels"
    return None


def _decode(frame: step_pb2.Frame, kind: TrackKind) -> InputFrame | None:
    """Decode one frame of an open stream, or ``None`` for one it drops."""
    problem = _frame_problem(frame, kind)
    if problem is not None:
        logger.debug("dropped a pushed stream frame", reason=problem)
        return None
    try:
        return decode_frame(frame, kind)
    except FrameEncodingError as error:
        logger.debug("dropped a pushed stream frame", reason=str(error))
        return None
