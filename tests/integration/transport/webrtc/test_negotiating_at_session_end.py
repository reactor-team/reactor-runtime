"""A connection still negotiating when its session ends, and the next session.

The runner closes a session's connections when it ends, but only the ones that
went live. A connection still negotiating, such as an offer whose ICE checks
have not succeeded, is left with the WebRTC acceptor. These tests pin that the
next session gets back what that connection held: here a pinned media port,
which the next session's offer asks for again. The whole path is real: the HTTP
signalling routes, the runner and its session lifecycle, and libwebrtc on both
sides, so the port is one a native peer actually bound.

Requires the native ``reactor_webrtc`` wheel; the module skips cleanly when it
is absent.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

rw = pytest.importorskip("reactor_webrtc")

from tests.integration.transport.webrtc._signalling import (  # noqa: E402
    PREFIX,
    TIMEOUT_S,
    _ice_from_answer,
    _poll_answer,
    new_connection,
    serve,
    trickle,
)

from reactor_runtime import ReactorApp  # noqa: E402
from reactor_runtime.transport.webrtc import WebRtcConfig  # noqa: E402
from reactor_runtime.transport.webrtc.peer import _get_factory  # noqa: E402

pytestmark = pytest.mark.asyncio


class _IdleModel(ReactorApp):
    """Runs for longer than any test here, and sends nothing."""

    def load(self, config_path: Path | None) -> None: ...

    async def run(self) -> None:
        await asyncio.sleep(60)


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _Client:
    """A libwebrtc peer standing in for a client: both data channels, no media."""

    def __init__(self) -> None:
        self.control_open = threading.Event()
        self.data_open = threading.Event()
        self.ice: list[Any] = []
        factory = _get_factory(WebRtcConfig())
        observer = rw.PeerConnectionObserver()
        observer.on_ice_candidate = self.ice.append
        # Dropped at teardown, which is what releases the native peer connection.
        self.pc: Any = factory.create_peer_connection(rw.RtcConfiguration(), observer)
        self.control: Any = self._open("control", self.control_open)
        self.data: Any = self._open("data", self.data_open)

    def _open(self, label: str, opened: threading.Event) -> Any:
        channel = self.pc.create_data_channel(label)
        channel.on_state_change(
            lambda state: opened.set() if state == rw.DataChannelState.Open else None
        )
        if channel.state() == rw.DataChannelState.Open:
            opened.set()
        return channel

    async def offer(self, http: httpx.AsyncClient, cid: int, port: int) -> httpx.Response:
        """Offer on *cid* with the runtime's side pinned to *port*; return the response."""
        offer = await self.pc.create_offer()
        await self.pc.set_local_description(offer)
        return await http.post(
            f"{PREFIX}/connections/{cid}/sdp_params",
            json={"sdp_offer": offer.sdp, "track_mapping": [], "port_range": [port, port]},
        )

    async def answer(self, http: httpx.AsyncClient, cid: int) -> str:
        response = await _poll_answer(http, cid)
        assert response.status_code == 200, response.text
        return str(response.json()["sdp_answer"])

    async def apply(self, answer: str) -> None:
        await self.pc.set_remote_description(rw.SessionDescription("answer", answer))
        for candidate in _ice_from_answer(answer):
            await self.pc.add_ice_candidate(candidate)

    async def wire_open(self) -> None:
        for opened, label in ((self.control_open, "control"), (self.data_open, "data")):
            assert await asyncio.to_thread(opened.wait, TIMEOUT_S), (
                f"the {label} channel never opened"
            )

    def release(self) -> None:
        self.control = self.data = None
        self.pc = None


def _host_ports(answer: str) -> set[int]:
    """The ports of the host candidates the runtime put in its answer."""
    ports: set[int] = set()
    for candidate in _ice_from_answer(answer):
        fields = candidate.candidate.split()
        if "typ" in fields and fields[fields.index("typ") + 1] == "host":
            ports.add(int(fields[5]))
    return ports


async def _next_session(http: httpx.AsyncClient) -> None:
    """End the running session and start another, as a client's next visit does."""
    response = await http.post("/stop_session", json={})
    assert response.status_code == 200, response.text
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TIMEOUT_S
    while True:
        response = await http.post("/start_session", json={})
        if response.status_code == 200 or loop.time() >= deadline:
            break
        await asyncio.sleep(0.05)
    assert response.status_code == 200, response.text


async def test_a_port_left_negotiating_when_the_session_ended_serves_the_next_session() -> None:
    """The next session's offer gets the pinned port, and its wire opens on it.

    Held by the first session's peer, the port would refuse the offer with a
    409 until that peer's negotiation deadline passed.
    """
    port = _free_udp_port()
    clients: list[_Client] = []
    stop = asyncio.Event()
    trickling: asyncio.Task[None] | None = None
    try:
        async with serve(_IdleModel, "negotiating:Model") as http:
            left = _Client()
            clients.append(left)
            first = await new_connection(http)
            offered = await left.offer(http, first, port)
            assert offered.status_code == 202, offered.text
            # The runtime's peer gathered on the port; the client never answers,
            # so the connection is still negotiating when the session ends.
            assert _host_ports(await left.answer(http, first)) == {port}

            await _next_session(http)

            client = _Client()
            clients.append(client)
            second = await new_connection(http)
            offered = await client.offer(http, second, port)
            assert offered.status_code == 202, offered.text
            answer = await client.answer(http, second)
            # A host candidate on the port means the new peer bound it, so the
            # old peer had let it go first.
            assert _host_ports(answer) == {port}
            await client.apply(answer)
            trickling = asyncio.create_task(trickle(http, second, client.ice, stop))
            await client.wire_open()
    finally:
        stop.set()
        if trickling is not None:
            trickling.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trickling
        for client in clients:
            client.release()
