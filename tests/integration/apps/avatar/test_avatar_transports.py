"""A ReactorAvatarApp served by the full runtime, driven over WebRTC and in a LiveKit room.

Over WebRTC a client pushes each reply as a stream on the data channel; in a
LiveKit room a participant sends it as a byte stream and calls the LiveKit
avatar protocol's RPC methods, which the class maps itself. Either way the
avatar reports each reply, and ``clear_buffer`` cuts one short.

The WebRTC test needs the native ``reactor_webrtc`` wheel, and the LiveKit
test a LiveKit server at ``LIVEKIT_URL``; each skips without it.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

rw = pytest.importorskip("reactor_webrtc")

from tests.integration.transport.webrtc._signalling import (  # noqa: E402
    TIMEOUT_S,
    negotiate,
    new_connection,
    serve,
    trickle,
)

from reactor_runtime.apps.avatar import (  # noqa: E402
    AvatarInput,
    AvatarOutput,
    ReactorAvatarApp,
)
from reactor_runtime.protocol.common import struct_to_dict  # noqa: E402
from reactor_runtime.transport.webrtc import WebRtcConfig  # noqa: E402
from reactor_runtime.transport.webrtc.peer import _get_factory  # noqa: E402
from reactor_wire.v1 import common_pb2, data_pb2, model_pb2, step_pb2  # noqa: E402

pytestmark = pytest.mark.asyncio

RATE = 24_000
LIVEKIT_URL = os.environ.get("LIVEKIT_URL", "")


class Talker(ReactorAvatarApp):
    """A fake avatar: solid frames at once, so the test runs on a CPU in real time."""

    fps = 25
    frames_per_call = 5

    def load(self, config_path: Path | None) -> None: ...

    def generate(self, input: AvatarInput) -> AvatarOutput:
        return AvatarOutput(frames=np.full((5, 16, 16, 3), input.call % 256, dtype=np.uint8))


@pytest.fixture(autouse=True)
def _portrait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = io.BytesIO()
    Image.new("RGB", (16, 16), (90, 90, 90)).save(out, format="PNG")
    path = tmp_path / "portrait.png"
    path.write_bytes(out.getvalue())
    monkeypatch.setattr(Talker, "default_portrait", str(path))


def _speech(seconds: float) -> np.ndarray:
    return np.full(round(seconds * RATE), 2_000, dtype="<i2")


async def _until(check: Callable[[], bool], within: float = TIMEOUT_S) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + within
    while not check():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.02)


# -- WebRTC -------------------------------------------------------------------


class _Client:
    """A WebRTC client with only its two channels, speaking v1 on the data channel."""

    def __init__(self) -> None:
        self.opened = {"control": threading.Event(), "data": threading.Event()}
        self.messages: list[tuple[str, dict[str, Any]]] = []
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

    def _on_data(self, data: bytes, binary: bool) -> None:
        if not binary:
            return
        message = data_pb2.DataServerMessage()
        message.ParseFromString(bytes(data))
        if message.WhichOneof("payload") == "message":
            self.messages.append((message.message.type, struct_to_dict(message.message.data)))

    def sent(self, name: str) -> list[dict[str, Any]]:
        return [data for type_, data in self.messages if type_ == name]

    async def wire_open(self) -> None:
        for label, opened in self.opened.items():
            assert await asyncio.to_thread(opened.wait, TIMEOUT_S), f"{label} never opened"

    def _send(self, message: data_pb2.DataClientMessage) -> None:
        self.data.send(message.SerializeToString(), binary=True)

    def command(self, name: str, request_id: str) -> None:
        self._send(
            data_pb2.DataClientMessage(
                request_id=request_id,
                kind=common_pb2.MessageKind.MESSAGE_KIND_REQUEST,
                command=model_pb2.Command(type=name),
            )
        )

    def say(self, stream_id: str, speech: np.ndarray, *, end: bool = True) -> None:
        """Push a reply as a stream, faster than real time, in ten pieces."""
        for piece in np.array_split(speech, 10):
            frame = step_pb2.Frame(
                encoding=step_pb2.FRAME_ENCODING_RAW,
                dtype="int16",
                shape=[1, piece.size],
                data=piece.tobytes(),
            )
            entry = step_pb2.TrackFrames(
                track="agent_audio", frames=[frame], rate=RATE, stream_id=stream_id
            )
            self._push(entry)
        if end:
            self._push(
                step_pb2.TrackFrames(track="agent_audio", stream_id=stream_id, stream_end=True)
            )

    def _push(self, entry: step_pb2.TrackFrames) -> None:
        self._send(
            data_pb2.DataClientMessage(
                kind=common_pb2.MessageKind.MESSAGE_KIND_NOTIFICATION,
                push_frames=step_pb2.PushFrames(tracks=[entry]),
            )
        )

    def release(self) -> None:
        self.control = self.data = None
        self.pc = None


@contextlib.asynccontextmanager
async def _connected(http: httpx.AsyncClient) -> AsyncIterator[_Client]:
    client = _Client()
    stop = asyncio.Event()
    cid = await new_connection(http)
    await negotiate(http, client.pc, cid, [])
    trickling = asyncio.create_task(trickle(http, cid, client.ice, stop))
    try:
        await client.wire_open()
        yield client
    finally:
        stop.set()
        trickling.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickling
        client.release()


async def test_over_webrtc_each_reply_is_a_stream_and_clear_buffer_cuts_one() -> None:
    async with serve(Talker, "avatar:Talker") as http, _connected(http) as client:
        client.command("get_state", "first")  # the first message makes the connection v1
        client.say("reply-1", _speech(0.4))
        await _until(lambda: bool(client.sent("playback_finished")))
        assert client.sent("playback_started") == [{}]
        assert client.sent("playback_finished") == [
            {"playback_position": 0.4, "interrupted": False}
        ]

        client.say("reply-2", _speech(5.0), end=False)
        await _until(lambda: len(client.sent("playback_started")) == 2)
        client.command("clear_buffer", "cut")
        await _until(lambda: len(client.sent("playback_finished")) == 2)

        cut = client.sent("playback_finished")[1]
        assert cut["interrupted"] is True
        assert 0 <= cut["playback_position"] < 5.0


# -- LiveKit ------------------------------------------------------------------


async def _answered(room: Any, identity: str, method: str) -> None:
    """Call *method* on *identity* until it answers, within the test's timeout."""
    from livekit import rtc

    loop = asyncio.get_running_loop()
    deadline = loop.time() + TIMEOUT_S
    while True:
        try:
            await room.local_participant.perform_rpc(
                destination_identity=identity, method=method, payload="", response_timeout=2.0
            )
            return
        except rtc.RpcError:
            if loop.time() > deadline:
                raise
            await asyncio.sleep(0.2)


@pytest.mark.skipif(not LIVEKIT_URL, reason="needs a LiveKit server at LIVEKIT_URL")
@pytest.mark.filterwarnings("ignore::jwt.warnings.InsecureKeyLengthWarning")
async def test_in_a_livekit_room_the_class_maps_the_avatar_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit import api, rtc

    from reactor_runtime.core import RuntimeConfig
    from reactor_runtime.http.server import build_app
    from reactor_runtime.metrics import RuntimeMetrics
    from reactor_runtime.runner import Runner
    from reactor_runtime.runner.runner import SESSION_ID
    from reactor_runtime.transport.livekit import LiveKitRouter

    def token(room: str, identity: str) -> str:
        grants = api.VideoGrants(
            room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True
        )
        key = os.environ.get("LIVEKIT_API_KEY", "devkey")
        secret = os.environ.get("LIVEKIT_API_SECRET", "secret")
        return api.AccessToken(key, secret).with_identity(identity).with_grants(grants).to_jwt()

    room_name = f"avatar-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr("reactor_runtime.runner.runner.import_model_class", lambda ref: Talker)
    runner = Runner(RuntimeConfig(model_ref="avatar:Talker"))
    await runner.start()
    agent = rtc.Room()
    calls: dict[str, list[str]] = {"lk.playback_started": [], "lk.playback_finished": []}
    frames: list[rtc.VideoFrameEvent] = []
    readers: list[asyncio.Task[None]] = []

    @agent.on("track_subscribed")
    def watch(track: rtc.Track, *_: Any) -> None:
        if track.kind == rtc.TrackKind.KIND_VIDEO:

            async def read() -> None:
                async for frame in rtc.VideoStream(track):
                    frames.append(frame)

            readers.append(asyncio.ensure_future(read()))

    try:
        runner.start_session({})
        metrics = RuntimeMetrics(version="0.0.0", model="avatar:Talker")
        router = LiveKitRouter(livekit_config=runner.livekit_config)
        app = build_app(runner, [router], runner.health, metrics)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://runtime") as http:
            connections = f"/sessions/{SESSION_ID}/transport/livekit/connections"
            response = await http.post(
                connections, json={"url": LIVEKIT_URL, "token": token(room_name, "model")}
            )
            assert response.status_code == 202, response.text
            await agent.connect(LIVEKIT_URL, token(room_name, "agent"))
            for method, seen in calls.items():

                async def record(call: rtc.RpcInvocationData, seen: list[str] = seen) -> str:
                    seen.append(call.payload)
                    return ""

                agent.local_participant.register_rpc_method(method, record)
            # The avatar renders only while a client is connected, so its first
            # frame means it has taken the agent in, and will read its streams.
            await _until(lambda: bool(frames))
            # LiveKit opens the agent's own sending path on its first send, and
            # can lose a byte stream sent before that path is up; an answered
            # call proves it up. A clear_buffer with nothing playing does nothing.
            await _answered(agent, "model", "lk.clear_buffer")

            writer = await agent.local_participant.stream_bytes(
                "reply",
                topic="lk.audio_stream",
                destination_identities=["model"],
                attributes={"sample_rate": str(RATE), "num_channels": "1"},
            )
            await writer.write(_speech(0.4).tobytes())
            await writer.aclose()
            await _until(lambda: bool(calls["lk.playback_finished"]))

            long = await agent.local_participant.stream_bytes(
                "long-2",
                topic="lk.audio_stream",
                destination_identities=["model"],
                attributes={"sample_rate": str(RATE), "num_channels": "1"},
            )
            await long.write(_speech(5.0).tobytes())
            await _until(lambda: len(calls["lk.playback_started"]) >= 2)
            await agent.local_participant.perform_rpc(
                destination_identity="model", method="lk.clear_buffer", payload=""
            )
            await _until(lambda: len(calls["lk.playback_finished"]) == 2)

        finished, cut = (json.loads(payload) for payload in calls["lk.playback_finished"])
        assert finished == {"playback_position": 0.4, "interrupted": False}
        assert cut["interrupted"] is True
    finally:
        for reader in readers:
            reader.cancel()
        await agent.disconnect()
        runner.stop_session()
        await runner._drain_teardown()
        await runner.stop()
