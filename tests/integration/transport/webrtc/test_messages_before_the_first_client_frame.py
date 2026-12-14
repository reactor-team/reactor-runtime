"""A model message sent before the client has sent anything.

A model may message a client the moment it connects, as a ``@connected`` hook
that hands a joining client a snapshot does. These tests pin that such a
message reaches the client as a binary protobuf frame it can decode, over a
real libwebrtc wire and the full runtime: the HTTP signalling routes, the
runner, and its connection registry. The client sends nothing on either
channel before it reads the message.

Requires the native ``reactor_webrtc`` wheel; the module skips cleanly when it
is absent.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from pathlib import Path
from typing import Any

import pytest

rw = pytest.importorskip("reactor_webrtc")

from tests.integration.transport.webrtc._signalling import (  # noqa: E402
    TIMEOUT_S,
    negotiate,
    new_connection,
    serve,
    trickle,
)

from reactor_runtime import ClientInfo, ModelMessage, ReactorApp, connected  # noqa: E402
from reactor_runtime.protocol.common import struct_to_dict  # noqa: E402
from reactor_runtime.transport.webrtc import WebRtcConfig  # noqa: E402
from reactor_runtime.transport.webrtc.peer import _get_factory  # noqa: E402
from reactor_wire.v1 import data_pb2  # noqa: E402

pytestmark = pytest.mark.asyncio


class Greeting(ModelMessage):
    text: str


class _GreetingModel(ReactorApp):
    """Greets every client as it connects, and otherwise idles."""

    def load(self, config_path: Path | None) -> None: ...

    async def run(self) -> None:
        await asyncio.sleep(30)

    @connected
    async def on_connect(self, client: ClientInfo) -> None:
        await client.send(Greeting(text="hello"))


class _Client:
    """A libwebrtc peer standing in for a client that only listens."""

    def __init__(self) -> None:
        self.data_open = threading.Event()
        self.received = threading.Event()
        self.frames: list[tuple[bytes, bool]] = []
        self.ice: list[Any] = []

        factory = _get_factory(WebRtcConfig())
        observer = rw.PeerConnectionObserver()
        observer.on_ice_candidate = self.ice.append
        # Dropped at teardown, which is what releases the native peer connection.
        self.pc: Any = factory.create_peer_connection(rw.RtcConfiguration(), observer)
        self.control: Any = self.pc.create_data_channel("control")
        self.data: Any = self.pc.create_data_channel("data")
        self.data.on_state_change(
            lambda state: self.data_open.set() if state == rw.DataChannelState.Open else None
        )
        self.data.on_message(self._on_data)

    def _on_data(self, data: bytes, binary: bool) -> None:
        self.frames.append((bytes(data), binary))
        self.received.set()


async def test_a_message_sent_at_connect_reaches_the_client_as_protobuf() -> None:
    async with serve(_GreetingModel, "greeting:Model") as http:
        client = _Client()
        stop = asyncio.Event()
        cid = await new_connection(http)
        await negotiate(http, client.pc, cid, [])
        trickling = asyncio.create_task(trickle(http, cid, client.ice, stop))
        try:
            assert await asyncio.to_thread(client.data_open.wait, TIMEOUT_S), (
                "the data channel never opened"
            )
            assert await asyncio.to_thread(client.received.wait, TIMEOUT_S), (
                "the greeting sent at connect never arrived"
            )

            frame, binary = client.frames[0]
            assert binary, "the greeting arrived as a text frame"
            message = data_pb2.DataServerMessage.FromString(frame)
            assert message.message.type == "greeting"
            assert struct_to_dict(message.message.data) == {"text": "hello"}
        finally:
            stop.set()
            trickling.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trickling
            client.control = client.data = None
            client.pc = None
