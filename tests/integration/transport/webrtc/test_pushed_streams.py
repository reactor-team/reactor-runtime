"""A stream a client pushes on the data channel, read by the model in a streamed session.

A client sends a stream, such as one utterance of speech, as ``PushFrames``
whose entries name a ``stream_id``, as fast as it has the audio rather than in
real time, and ends it with ``stream_end``. These tests pin that the model
reads it as it reads a LiveKit byte stream: 10 ms frames at its track's rate,
each naming the stream, then one empty frame that ends it. They run over a
real libwebrtc wire and the full runtime: the HTTP signalling routes, the
runner, and its streams.

Requires the native ``reactor_webrtc`` wheel; the module skips cleanly when it
is absent.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

rw = pytest.importorskip("reactor_webrtc")

from tests.integration.transport.webrtc._signalling import (  # noqa: E402
    TIMEOUT_S,
    negotiate,
    new_connection,
    serve,
    trickle,
)

from reactor_runtime import Audio, InputBuffer, MediaInput, ReactorApp, ReadMode  # noqa: E402
from reactor_runtime.transport.webrtc import WebRtcConfig  # noqa: E402
from reactor_runtime.transport.webrtc.peer import _get_factory  # noqa: E402
from reactor_wire.v1 import common_pb2, data_pb2, step_pb2  # noqa: E402

pytestmark = pytest.mark.asyncio

_CLIENT_RATE = 48_000
_TRACK_RATE = 24_000


class _AgentAudio(Audio):
    sample_rate = _TRACK_RATE
    buffer_seconds = 120


class _Speech(MediaInput):
    agent_audio: _AgentAudio


class _Heard:
    """The frames the model has read, shared with the test across threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: list[tuple[tuple[int, ...], dict[str, Any]]] = []

    def add(self, shape: tuple[int, ...], metadata: dict[str, Any]) -> None:
        with self._lock:
            self._frames.append((shape, metadata))

    def frames(self) -> list[tuple[tuple[int, ...], dict[str, Any]]]:
        with self._lock:
            return list(self._frames)


_heard = _Heard()


class _Listener(ReactorApp):
    """Reads every frame of its speech input as it arrives, for thirty seconds."""

    media: _Speech

    def load(self, config_path: Path | None) -> None: ...

    async def run(self) -> None:
        speech = cast(InputBuffer, self.media.agent_audio)
        for _ in range(30 * 100):
            for frame in speech.try_read(speech.available, ReadMode.FIFO) or []:
                _heard.add(frame.data.shape, json.loads(frame.metadata or b"{}"))
            await asyncio.sleep(0.01)


class _Peer:
    """A client with only its two channels: no media goes over RTP."""

    def __init__(self) -> None:
        self.opened = {"control": threading.Event(), "data": threading.Event()}
        self.data_messages: list[data_pb2.DataServerMessage] = []
        self.ice: list[Any] = []
        factory = _get_factory(WebRtcConfig())
        observer = rw.PeerConnectionObserver()
        observer.on_ice_candidate = self.ice.append
        self.pc: Any = factory.create_peer_connection(rw.RtcConfiguration(), observer)
        self.data: Any = self._open("data")
        self.control: Any = self._open("control")
        self.data.on_message(self._on_data)

    def _open(self, label: str) -> Any:
        channel = self.pc.create_data_channel(label)
        opened = self.opened[label]
        channel.on_state_change(
            lambda state: opened.set() if state == rw.DataChannelState.Open else None
        )
        if channel.state() == rw.DataChannelState.Open:
            opened.set()
        return channel

    def _on_data(self, data: bytes, _binary: bool) -> None:
        message = data_pb2.DataServerMessage()
        message.ParseFromString(bytes(data))
        self.data_messages.append(message)

    async def wire_open(self) -> None:
        for label, opened in self.opened.items():
            assert await asyncio.to_thread(opened.wait, TIMEOUT_S), (
                f"the {label} channel never opened"
            )

    def push(self, entry: step_pb2.TrackFrames) -> None:
        self.data.send(
            data_pb2.DataClientMessage(
                kind=common_pb2.MessageKind.MESSAGE_KIND_NOTIFICATION,
                push_frames=step_pb2.PushFrames(tracks=[entry]),
            ).SerializeToString(),
            binary=True,
        )

    def release(self) -> None:
        self.control = self.data = None
        self.pc = None


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(_CLIENT_RATE * seconds)) / _CLIENT_RATE
    return (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)


def _frame(samples: np.ndarray) -> step_pb2.Frame:
    return step_pb2.Frame(
        encoding=step_pb2.FRAME_ENCODING_RAW,
        dtype="int16",
        shape=[1, samples.size],
        data=samples.astype("<i2").tobytes(),
    )


async def _until_ended(stream_id: str) -> list[tuple[tuple[int, ...], dict[str, Any]]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TIMEOUT_S
    while loop.time() < deadline:
        frames = _heard.frames()
        if any(metadata == {"stream_id": stream_id, "ended": True} for _, metadata in frames):
            return frames
        await asyncio.sleep(0.05)
    raise AssertionError(f"the model never read the end of the stream {stream_id!r}")


async def test_a_stream_pushed_faster_than_real_time_reaches_the_model_whole() -> None:
    """One second of speech, pushed at once in ten pieces, is read as one tagged stream."""
    global _heard
    _heard = _Heard()
    peer = _Peer()
    stop = asyncio.Event()
    trickling: asyncio.Task[None] | None = None
    try:
        async with serve(_Listener, "streams:Listener") as http:
            cid = await new_connection(http)
            await negotiate(http, peer.pc, cid, [])
            trickling = asyncio.create_task(trickle(http, cid, peer.ice, stop))
            await peer.wire_open()

            tone = _tone(1.0)
            for piece in np.array_split(tone, 10):
                peer.push(
                    step_pb2.TrackFrames(
                        track="agent_audio",
                        frames=[_frame(piece)],
                        rate=_CLIENT_RATE,
                        stream_id="reply",
                    )
                )
            peer.push(step_pb2.TrackFrames(track="agent_audio", stream_id="reply", stream_end=True))

            frames = await _until_ended("reply")
    finally:
        stop.set()
        if trickling is not None:
            trickling.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trickling
        peer.release()

    *audio, (end_shape, _) = frames
    assert end_shape == (1, 0)
    assert all(shape[0] == 1 and shape[1] <= _TRACK_RATE // 100 for shape, _ in audio)
    assert abs(sum(shape[1] for shape, _ in audio) - _TRACK_RATE) <= _TRACK_RATE // 100
    assert {metadata["stream_id"] for _, metadata in audio} == {"reply"}
    assert audio[0][1]["attributes"] == {"sample_rate": "48000", "num_channels": "1"}
    assert peer.data_messages == []
