"""The model's input tracks, fed from the room.

A participant can send media to the session in two ways, and each feeds the
model's declared input tracks:

- **As a track.** A remote track published under a declared input track's name
  feeds that track, which needs the subscribe grant in the session's token.
- **As a byte stream.** A key of the manifest's ``media_inputs`` names a byte
  stream topic, or a remote track name, and the declared input track it feeds.
  A track named there is reserved: only the mapped source feeds it.

A byte stream carries ``pcm_s16le`` audio and has a start and an end. It feeds
its input track through :class:`~reactor_runtime.transport.input_streams.InputStreams`,
which every transport's streams go through, so its frames, their metadata, the
frame that ends it and the streams it refuses are documented there.

Each input track has one owner across the session, whatever its transport: the
first client to feed it holds it, as a WebRTC client's publish request does,
and media from anyone else is dropped. A participant feeding a track holds it
until it unpublishes that track or leaves; one that has fed a byte stream holds
it until it leaves, since an agent sends one stream per utterance. A remote
track refused because another client holds its input waits, and starts
feeding the input once that client frees it, whatever its transport.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from livekit import rtc

from reactor_runtime.core import ConnId, InputFrame, TrackInfo, TrackKind
from reactor_runtime.log import get_logger
from reactor_runtime.transport.input_streams import InputClaim, InputStreams, MediaSink
from reactor_runtime.transport.livekit.participant import TOPIC_CHANNELS

logger = get_logger(__name__)

VIDEO_QUEUE_FRAMES = 4
"""How many decoded frames a remote video track may queue; past it, the oldest is dropped.

The model reads video for its latest picture, so a short queue loses nothing it uses.
"""

AUDIO_QUEUE_FRAMES = 100
"""How many 10 ms frames a remote audio track may queue; past it, the oldest is dropped.

One second: enough to ride out a stall without a gap, and a bound on what a
participant can make the runtime hold.
"""

InputRelease = Callable[[ConnId, str], None]
"""Releases a connection's claim on an input track."""


@dataclass
class _TrackFeed:
    """A remote track that feeds an input track."""

    sender: str
    conn_id: ConnId
    target: str
    task: asyncio.Task[None]


@dataclass
class _WaitingTrack:
    """A remote track refused because another client holds its input track."""

    track: rtc.Track
    sender: str
    conn_id: ConnId
    target: str


@dataclass
class _Hold:
    """A participant's claim on an input track.

    A claim a byte stream took lasts until the participant leaves, whatever
    its tracks do: its sender sends one stream per utterance.
    """

    conn_id: ConnId
    streamed: bool = False


class RoomInputs:
    """Feed the model's input tracks from the room's tracks and byte streams.

    Args:
        inputs: The model's declared input tracks, by name.
        media_inputs: The manifest's ``media_inputs``: each source and the
            input track it feeds.
        sink: Where each input frame goes.
        claim: Claims an input track for a client in the session's arbitration.
        release: Releases a client's claim.
    """

    def __init__(
        self,
        inputs: Mapping[str, TrackInfo],
        media_inputs: Mapping[str, str],
        sink: MediaSink,
        claim: InputClaim,
        release: InputRelease,
    ) -> None:
        self._inputs = dict(inputs)
        self._sink = sink
        self._claim_input = claim
        self._release_input = release
        self._mapped: dict[str, str] = {}
        for source, track in media_inputs.items():
            if source in TOPIC_CHANNELS:
                logger.warning("a media input cannot use a protocol topic", source=source)
            elif track in self._inputs:
                self._mapped[source] = track
        self._reserved = set(self._mapped.values())
        # Each input track a participant holds through the session, and which.
        self._held: dict[str, _Hold] = {}
        # Each remote track feeding an input track, by its track id.
        self._tracks: dict[str, _TrackFeed] = {}
        # Each remote track waiting for its input track to be freed, by its
        # track id, in arrival order: its sender gets no word that it was
        # refused, so the room starts it once a participant frees the input.
        self._waiting: dict[str, _WaitingTrack] = {}
        # The byte streams, which feed their input tracks as every transport's
        # streams do; a claim a stream takes lasts until its sender leaves.
        self._streams = InputStreams(
            self._inputs,
            sink,
            lambda conn_id, track: self._claim(track, conn_id, streamed=True),
        )
        # The readers each participant's media runs on, so its leaving stops them.
        self._readers: dict[str, set[asyncio.Task[None]]] = {}

    @property
    def stream_topics(self) -> list[str]:
        """The byte stream topics that feed an input track."""
        return list(self._mapped)

    def on_byte_stream(self, reader: rtc.ByteStreamReader, sender: str, conn_id: ConnId) -> None:
        """Start feeding an input track from a byte stream a client opened.

        The stream feeds the input track its topic maps to, and streams already
        open on that track go on feeding it. A stream whose topic maps to no
        audio input track, or that :class:`InputStreams` refuses, is closed.
        """
        track = self._mapped.get(reader.info.topic)
        info = self._inputs.get(track or "")
        if track is None or info is None or info.kind is not TrackKind.AUDIO:
            reader.close()
            return
        stream_id = reader.info.stream_id
        refused = self._streams.open(
            conn_id,
            stream_id,
            track,
            dict(reader.info.attributes or {}),
            on_end=reader.close,
        )
        if refused is not None:
            reader.close()
            return
        self._spawn(sender, self._feed(conn_id, stream_id, reader))

    def on_track(self, track: rtc.Track, sender: str, conn_id: ConnId) -> None:
        """Start feeding an input track from a remote track a client published."""
        target = self._mapped.get(track.name)
        if target is None and track.name in self._inputs and track.name not in self._reserved:
            target = track.name
        info = self._inputs.get(target or "")
        if target is None or info is None:
            return
        if (track.kind == rtc.TrackKind.KIND_VIDEO) != (info.kind is TrackKind.VIDEO):
            return
        if not self._feed_track(track, sender, conn_id, target):
            logger.debug("a remote track waits for an input track another client holds")
            self._waiting[track.sid] = _WaitingTrack(track, sender, conn_id, target)

    def on_track_gone(self, sid: str) -> None:
        """Stop feeding from a remote track that was unpublished or unsubscribed.

        Its sender's claim on the input track is released, unless the sender
        still feeds that input from another track, or a byte stream took the
        claim. A track waiting for that input then starts feeding it.
        """
        self._waiting.pop(sid, None)
        feed = self._tracks.pop(sid, None)
        if feed is None:
            return
        feed.task.cancel()
        hold = self._held.get(feed.target)
        if hold is None or hold.conn_id != feed.conn_id or hold.streamed:
            return
        if any(
            other.conn_id == feed.conn_id and other.target == feed.target
            for other in self._tracks.values()
        ):
            return
        del self._held[feed.target]
        self._release_input(feed.conn_id, feed.target)
        self._start_waiting(feed.target)

    def input_freed(self, name: str) -> None:
        """Start a track waiting for input track *name*, which the session has freed.

        The input's holder may be any client of the session, on any transport.
        """
        if name not in self._held:
            self._start_waiting(name)

    def release(self, sender: str, conn_id: ConnId) -> None:
        """Stop a participant that left: end its open streams and free the inputs it held.

        A track waiting for one of those inputs then starts feeding it.
        """
        self._streams.end_from(conn_id)
        for task in self._readers.pop(sender, set()):
            task.cancel()
        for sid in [sid for sid, feed in self._tracks.items() if feed.sender == sender]:
            del self._tracks[sid]
        for sid in [sid for sid, waiting in self._waiting.items() if waiting.sender == sender]:
            del self._waiting[sid]
        freed = [track for track, hold in self._held.items() if hold.conn_id == conn_id]
        for track in freed:
            del self._held[track]
            self._release_input(conn_id, track)
        for track in freed:
            self._start_waiting(track)

    def close(self) -> None:
        """Stop every reader, ending each open stream with its end frame.

        Each stream's reader is closed directly: a reader task cancelled
        before it first runs never reaches its own cleanup.
        """
        self._streams.close()
        for tasks in self._readers.values():
            for task in tasks:
                task.cancel()
        self._readers.clear()
        self._tracks.clear()
        self._waiting.clear()

    def _claim(self, track: str, conn_id: ConnId, *, streamed: bool = False) -> bool:
        """Claim *track* for *conn_id*, or confirm it already holds it."""
        hold = self._held.get(track)
        if hold is not None:
            if hold.conn_id != conn_id:
                return False
            hold.streamed = hold.streamed or streamed
            return True
        if not self._claim_input(conn_id, track):
            return False
        self._held[track] = _Hold(conn_id, streamed)
        return True

    def _feed_track(self, track: rtc.Track, sender: str, conn_id: ConnId, target: str) -> bool:
        """Start feeding *target* from a remote track, if its sender can claim it."""
        if not self._claim(target, conn_id):
            return False
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            task = self._spawn(sender, self._read_video(track, target, conn_id))
        else:
            rate = int(self._inputs[target].rate)
            task = self._spawn(sender, self._read_audio(track, target, rate, conn_id))
        self._tracks[track.sid] = _TrackFeed(sender, conn_id, target, task)
        return True

    def _start_waiting(self, target: str) -> None:
        """Start the first track waiting for *target* that can now claim it."""
        for sid, waiting in list(self._waiting.items()):
            if waiting.target == target and self._feed_track(
                waiting.track, waiting.sender, waiting.conn_id, target
            ):
                del self._waiting[sid]
                return

    def _spawn(self, sender: str, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.get_running_loop().create_task(coro)
        tasks = self._readers.setdefault(sender, set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    async def _feed(self, conn_id: ConnId, stream_id: str, reader: rtc.ByteStreamReader) -> None:
        try:
            async for chunk in reader:
                self._streams.feed(conn_id, stream_id, chunk)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "reading an input byte stream failed", topic=reader.info.topic, exc_info=True
            )
        finally:
            reader.close()
        self._streams.end(conn_id, stream_id)

    async def _read_video(self, track: rtc.Track, target: str, conn_id: ConnId) -> None:
        stream = rtc.VideoStream(track, capacity=VIDEO_QUEUE_FRAMES)
        try:
            async for event in stream:
                frame = event.frame.convert(rtc.VideoBufferType.RGB24)
                data = np.frombuffer(bytes(frame.data), np.uint8)
                picture = data.reshape(frame.height, frame.width, 3).copy()
                self._sink(conn_id, target, InputFrame(data=picture))
        finally:
            await stream.aclose()

    async def _read_audio(self, track: rtc.Track, target: str, rate: int, conn_id: ConnId) -> None:
        stream = rtc.AudioStream(
            track, capacity=AUDIO_QUEUE_FRAMES, sample_rate=rate, num_channels=1
        )
        try:
            async for event in stream:
                samples = np.frombuffer(bytes(event.frame.data), np.int16).reshape(1, -1)
                self._sink(conn_id, target, InputFrame(data=samples.copy()))
        finally:
            await stream.aclose()
