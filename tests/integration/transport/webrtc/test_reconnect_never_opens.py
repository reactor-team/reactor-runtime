"""A client that re-offers on its connection and never brings the new wire up.

The runtime closes the old wire when the re-offer arrives and keeps the
connection open while the new one negotiates. This test pins what the session
does when the new wire never opens, over the full runtime: the HTTP signalling
routes, the runner and its session lifecycle, and libwebrtc on both sides.

Requires the native ``reactor_webrtc`` wheel; the module skips cleanly when it
is absent.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

import httpx
import pytest

rw = pytest.importorskip("reactor_webrtc")

from tests.integration.transport.webrtc._signalling import (  # noqa: E402
    PREFIX,
    TIMEOUT_S,
    negotiate,
    new_connection,
    serve,
    trickle,
)

from reactor_runtime import ReactorApp  # noqa: E402
from reactor_runtime.transport.webrtc import WebRtcConfig  # noqa: E402
from reactor_runtime.transport.webrtc.peer import _get_factory  # noqa: E402

pytestmark = pytest.mark.asyncio

# Long enough for a loopback wire to open, short enough to wait out.
_NEGOTIATION_TIMEOUT_S = 5.0


class _IdleModel(ReactorApp):
    """Runs for longer than any test here, and sends nothing."""

    def load(self, config_path: Path | None) -> None: ...

    async def run(self) -> None:
        await asyncio.sleep(60)


class _Client:
    """A libwebrtc peer standing in for a client: both data channels, no media."""

    def __init__(self) -> None:
        self.ice: list[Any] = []
        factory = _get_factory(WebRtcConfig())
        observer = rw.PeerConnectionObserver()
        observer.on_ice_candidate = self.ice.append
        # Dropped at teardown, which is what releases the native peer connection.
        self.pc: Any = factory.create_peer_connection(rw.RtcConfiguration(), observer)
        self.control: Any = self.pc.create_data_channel("control")
        self.data: Any = self.pc.create_data_channel("data")

    def release(self) -> None:
        self.control = self.data = None
        self.pc = None


async def _session_reaches(http: httpx.AsyncClient, state: str) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TIMEOUT_S
    current = ""
    while loop.time() < deadline:
        current = (await http.get("/session")).json()["state"]
        if current == state:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"the session stayed {current!r} and never became {state!r}")


async def test_a_reoffer_that_never_connects_orphans_the_session() -> None:
    clients: list[_Client] = []
    stop = asyncio.Event()
    trickling: asyncio.Task[None] | None = None
    try:
        async with serve(
            _IdleModel, "reoffer:Model", negotiation_timeout=_NEGOTIATION_TIMEOUT_S
        ) as http:
            first = _Client()
            clients.append(first)
            cid = await new_connection(http)
            await negotiate(http, first.pc, cid, [])
            trickling = asyncio.create_task(trickle(http, cid, first.ice, stop))
            await _session_reaches(http, "streaming")

            # The second peer offers and never applies the answer, so its ICE
            # checks never start and the new wire cannot open.
            second = _Client()
            clients.append(second)
            offer = await second.pc.create_offer()
            await second.pc.set_local_description(offer)
            response = await http.put(
                f"{PREFIX}/connections/{cid}/sdp_params",
                json={"sdp_offer": offer.sdp, "track_mapping": []},
            )
            assert response.status_code == 202, response.text

            await _session_reaches(http, "orphaned")
    finally:
        stop.set()
        if trickling is not None:
            trickling.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trickling
        for client in clients:
            client.release()
