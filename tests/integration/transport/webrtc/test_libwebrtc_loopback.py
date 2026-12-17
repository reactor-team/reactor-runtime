"""In-process loopback for the libwebrtc WebRTC peer.

Drives :func:`libwebrtc_peer_factory` against a second libwebrtc peer standing in
for a browser client: the stand-in offers one track the model sends on and one it
receives on, plus the data and control channels, and the two negotiate a real connection over
loopback ICE. The test then asserts the seam actually carries traffic both ways —
outbound video reaches the client carrying the metadata the model attached to it,
inbound video surfaces through ``on_media`` carrying what the client attached, and
a data-channel frame surfaces through ``on_message``.

Requires the native ``reactor_webrtc`` wheel; the module skips cleanly when it is
absent.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

rw = pytest.importorskip("reactor_webrtc")

from reactor_runtime.core import ConnId, MediaBundle  # noqa: E402
from reactor_runtime.core.values import (  # noqa: E402
    InputFrame,
    TrackData,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.protocol import Channel, ProtocolVersion  # noqa: E402
from reactor_runtime.serve import _webrtc_config_from_env  # noqa: E402
from reactor_runtime.transport.webrtc import peer as peer_module  # noqa: E402
from reactor_runtime.transport.webrtc.config import (  # noqa: E402
    IceCredentials,
    IceServer,
    WebRtcConfig,
)
from reactor_runtime.transport.webrtc.frames import rgb_to_bgra  # noqa: E402
from reactor_runtime.transport.webrtc.peer import (  # noqa: E402
    WebRTCPeer,
    _get_factory,
    libwebrtc_peer_factory,
)
from reactor_runtime.transport.webrtc.sdp import (  # noqa: E402
    ENCODED_STEP_FRAMES,
    add_session_attribute,
)
from reactor_runtime.transport.webrtc.signaling import (  # noqa: E402
    IceCandidate,
    MappedTrack,
    SdpOffer,
    TrackMap,
)
from reactor_wire.v1 import common_pb2, control_pb2, step_pb2, track_pb2  # noqa: E402

pytestmark = pytest.mark.asyncio

_WIDTH, _HEIGHT = 320, 240
_TIMEOUT_S = 25.0


async def _reached(event: asyncio.Event, timeout_s: float = _TIMEOUT_S) -> bool:
    """Await an event up to a timeout, reporting whether it fired.

    A test asserting that an event does NOT fire pays the timeout in full, so it
    passes a shorter one. The default is the generous window a positive result
    may legitimately need.
    """
    try:
        await asyncio.wait_for(event.wait(), timeout_s)
    except TimeoutError:
        return False
    return True


# How long to wait before calling a connection failed.
#
# Only for the negative controls, which wait this out on every run. A loopback
# connect that is going to succeed does so in well under a second -- the
# positive tests show it -- so five seconds still separates "rejected" from
# "slow" by a wide margin, and it keeps the suite from spending 25 seconds
# proving a negative.
_NOT_CONNECTED_S = 5.0


def _solid_frame(value: int) -> np.ndarray:
    """A solid ``(H, W, 3)`` RGB frame; distinct values keep the encoder busy."""
    return np.full((_HEIGHT, _WIDTH, 3), value % 256, dtype=np.uint8)


def _ice_from_answer(sdp: str) -> list[rw.IceCandidate]:
    """Pull the candidates the peer embedded into its answer.

    The peer answers non-trickle — its gathered candidates ride inside the SDP,
    which a browser parses on ``setRemoteDescription``. The libwebrtc stand-in
    does not, so the test lifts them back out and feeds them in explicitly, one
    per m-section in offer order.
    """
    candidates: list[rw.IceCandidate] = []
    mline_index = -1
    mid: str | None = None
    for line in sdp.replace("\r\n", "\n").split("\n"):
        if line.startswith("m="):
            mline_index += 1
            mid = None
        elif line.startswith("a=mid:"):
            mid = line[len("a=mid:") :].strip()
        elif line.startswith("a=candidate:"):
            candidates.append(
                rw.IceCandidate(
                    candidate=line[len("a=") :].strip(),
                    sdp_mid=mid,
                    sdp_mline_index=max(mline_index, 0),
                )
            )
    return candidates


class _Client:
    """A libwebrtc peer standing in for the browser, driven synchronously.

    Construct via the async `create()` factory, not directly: attaching the
    send track is natively awaitable in `reactor-webrtc`, which `__init__`
    cannot await."""

    def __init__(self, factory: rw.PeerConnectionFactory, *, open_data: bool = True) -> None:
        self.ice: list[rw.IceCandidate] = []
        self.received_video = 0
        self.received_audio = 0
        self.received_pcm: list[tuple[bytes, int, int]] = []
        self.received_metadata: list[bytes] = []
        self.video_track_seen = threading.Event()
        self.audio_track_seen = threading.Event()
        self._recv_tracks: list[rw.Track] = []

        observer = rw.PeerConnectionObserver()
        ice = self.ice
        observer.on_ice_candidate = ice.append
        observer.on_track = self._on_track
        self.pc = factory.create_peer_connection(rw.RtcConfiguration(), observer)

        # Two transceivers the model sends on (client receives) — video and audio —
        # one the client sends on (model receives), plus the two data channels
        # every client opens: ``data`` for messages and ``control`` for signals.
        self.recv = self.pc.add_transceiver(rw.MediaKind.Video, rw.TransceiverDirection.RecvOnly)
        self.recv_audio = self.pc.add_transceiver(
            rw.MediaKind.Audio, rw.TransceiverDirection.RecvOnly
        )
        self.send_track = factory.create_video_track("client-cam")
        self.send = self.pc.add_transceiver(rw.MediaKind.Video, rw.TransceiverDirection.SendOnly)
        # Nothing to attach for metadata in either direction: reactor-webrtc
        # advertises the capability in the offer, the runtime's answer mirrors it,
        # and both peers install their own embed/strip steps on negotiation.
        # ``open_data=False`` leaves the data channel for the test to open later,
        # once the association is up; the control channel alone carries the
        # application section of the offer.
        self.data: rw.DataChannel | None = (
            self.pc.create_data_channel("data") if open_data else None
        )
        self.control = self.pc.create_data_channel("control")

    @classmethod
    async def create(cls, factory: rw.PeerConnectionFactory, *, open_data: bool = True) -> _Client:
        self = cls(factory, open_data=open_data)
        await self.send.set_track(self.send_track)
        return self

    def open_data(self) -> rw.DataChannel:
        """Open the data channel on an association that is already up."""
        self.data = self.pc.create_data_channel("data")
        return self.data

    def _on_track(self, kind: rw.MediaKind, track: rw.Track) -> None:
        self._recv_tracks.append(track)
        if kind == rw.MediaKind.Video:

            def _count_video(_bgra: bytes, _w: int, _h: int, meta: Any = None) -> None:
                self.received_video += 1
                if meta is not None:
                    self.received_metadata.append(bytes(meta.user_data))

            track.on_video_frame(_count_video)
            self.video_track_seen.set()
        elif kind == rw.MediaKind.Audio:

            def _count_audio(pcm: bytes, sample_rate: int, channels: int, _frames: int) -> None:
                self.received_audio += 1
                self.received_pcm.append((pcm, sample_rate, channels))

            track.on_audio_frame(_count_audio)
            self.audio_track_seen.set()

    async def create_offer(self) -> str:
        offer = await self.pc.create_offer()
        await self.pc.set_local_description(offer)
        return offer.sdp

    def track_map(self, audio_rate: float = 0.0) -> TrackMap:
        return TrackMap(
            tracks=(
                MappedTrack(
                    mid=self.recv.mid() or "0",
                    info=TrackInfo(
                        name="out_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT
                    ),
                ),
                MappedTrack(
                    mid=self.recv_audio.mid() or "1",
                    info=TrackInfo(
                        name="out_audio",
                        kind=TrackKind.AUDIO,
                        direction=TrackDirection.OUT,
                        rate=audio_rate,
                    ),
                ),
                MappedTrack(
                    mid=self.send.mid() or "2",
                    info=TrackInfo(
                        name="in_video", kind=TrackKind.VIDEO, direction=TrackDirection.IN
                    ),
                ),
            )
        )

    async def accept_answer(self, sdp: str) -> None:
        await self.pc.set_remote_description(rw.SessionDescription("answer", sdp))
        for candidate in _ice_from_answer(sdp):
            await self.pc.add_ice_candidate(candidate)


async def _trickle_until(client: _Client, peer: WebRTCPeer, stop: asyncio.Event) -> None:
    """Forward the client's ICE candidates to the peer as they are gathered.

    Candidates arrive on a libwebrtc thread after the offer is created, so a
    single drain races the gathering; this keeps forwarding until the wire
    connects. The peer's own candidates travel the other way embedded in the
    answer, so only this direction trickles.
    """
    await _trickle_candidates_until(client.ice, peer, stop)


async def _trickle_candidates_until(
    ice: list[rw.IceCandidate], peer: WebRTCPeer, stop: asyncio.Event
) -> None:
    """Forward the candidates a client gathers into *ice* to the peer, until *stop*."""
    while not stop.is_set():
        pending, ice[:] = ice[:], []
        for candidate in pending:
            await peer.add_ice(
                IceCandidate(
                    candidate=candidate.candidate,
                    sdp_mid=candidate.sdp_mid,
                    sdp_mline_index=candidate.sdp_mline_index,
                )
            )
        await asyncio.sleep(0.05)


async def test_add_ice_accepts_the_end_of_candidates_marker() -> None:
    """The empty end-of-candidates marker is a no-op against the real binding.

    Browsers such as Firefox trickle one empty candidate string per m-section
    (RFC 8838); libwebrtc's own callback never produces one, so only an
    explicit call pins that the binding accepts it instead of raising.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    peer, _answer = await libwebrtc_peer_factory(
        ConnId(100),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=500),
        ProtocolVersion.V1,
    )
    try:
        await peer.add_ice(IceCandidate(""))
        await peer.add_ice(IceCandidate("", sdp_mid="0", sdp_mline_index=0))
    finally:
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_supplied_ice_credentials_are_answered_with_and_used_end_to_end() -> None:
    """Supplied credentials reach the answer and the peer connects using them.

    The connection is the assertion that matters. A string comparison on the
    answer alone would pass even if the media engine ignored the substitution
    entirely, because ``with_ice_credentials`` rewrites the SDP either way; only
    a client that completes connectivity checks against the advertised password
    shows the transport is actually keyed with it.

    That the check can fail is pinned separately by
    ``test_the_loopback_validates_ice_credentials`` — without it this test would
    be vacuous.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()

    credentials = IceCredentials(ufrag="suppliedUfrag01", pwd="aSuppliedPasswordOf22Chars")
    connected = asyncio.Event()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(2),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000, ice_credentials=credentials),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        # Every bundled m-section carries the substituted pair, not just the
        # first: they must agree or the answer is inconsistent rather than
        # substituted.
        ufrags = [
            line.split(":", 1)[1]
            for line in answer.sdp.splitlines()
            if line.startswith("a=ice-ufrag:")
        ]
        assert ufrags, "the answer carries no ICE credentials at all"
        assert set(ufrags) == {credentials.ufrag}, f"mixed ufrags in the answer: {ufrags}"
        assert f"a=ice-pwd:{credentials.pwd}" in answer.sdp

        await client.accept_answer(answer.sdp)
        assert await _reached(connected), (
            "the connection never came up, so the transport was not keyed with "
            "the credentials the answer advertised"
        )
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_the_loopback_validates_ice_credentials() -> None:
    """The control for the test above: a wrong password must NOT connect.

    Without this, a loopback that connected regardless of credentials would make
    the positive test meaningless — it would be asserting that two peers on
    localhost can reach each other, which they can whatever the SDP says.

    The offer carries the password the peer authenticates its own connectivity
    checks with, so corrupting it is what denies the peer a remote: the client
    rejects every check the peer sends, no pair ever validates, and nothing
    reaches DTLS. Corrupting the answer instead would prove less than it looks
    — that breaks the client's checks toward the peer, while the peer's own
    checks still carry the offer's genuine credentials and still authenticate
    the remote, which is the peer's half of RFC 8445's mutual check.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    tampered = re.sub(r"a=ice-pwd:.*", "a=ice-pwd:totallyWrongPasswordXY", offer_sdp)

    connected = asyncio.Event()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(4),
        SdpOffer(sdp=tampered),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert not await _reached(connected, _NOT_CONNECTED_S), (
            "the loopback connected with a mismatched ICE password, so it does "
            "not validate credentials and the positive test proves nothing"
        )
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_connection_without_supplied_credentials_still_connects() -> None:
    """The default path is untouched: nothing supplied, the engine generates."""
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    connected = asyncio.Event()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(3),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        assert "a=ice-ufrag:" in answer.sdp
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "the default path must still connect"
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_stun_none_answers_without_waiting_out_the_gathering_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``STUN_SERVERS=none`` answers once host candidates are in, then connects.

    The gathering timeout is set far above the bound asserted on the answer, so
    an answer that waited on gathering it could never finish fails the bound
    instead of passing slowly.
    """
    monkeypatch.setenv("STUN_SERVERS", "none")
    monkeypatch.delenv("TURN_SERVERS", raising=False)
    config = dataclasses.replace(_webrtc_config_from_env(), ice_gathering_timeout_ms=10_000)
    assert config.ice_servers == ()

    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    connected = asyncio.Event()

    started = time.monotonic()
    peer, answer = await libwebrtc_peer_factory(
        ConnId(4),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        config,
        ProtocolVersion.V1,
    )
    answered_in = time.monotonic() - started
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        assert answered_in < 5.0, f"answer took {answered_in:.2f} s"
        assert "a=candidate:" in answer.sdp, "the answer must carry host candidates"
        assert "typ srflx" not in answer.sdp
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "host candidates alone must connect over loopback"
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def _engine_negotiates(config: WebRtcConfig) -> None:
    """Have the libwebrtc factory answer an offer under *config*, then close the peer.

    Raises whatever the factory raises when the engine refuses the config.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    try:
        peer, answer = await libwebrtc_peer_factory(
            ConnId(5),
            SdpOffer(sdp=offer_sdp),
            client.track_map(),
            config,
            ProtocolVersion.V1,
        )
        assert answer.sdp.startswith("v=0")
        await peer.close()
    finally:
        client.pc = None  # type: ignore[assignment]


@pytest.mark.parametrize(
    ("stun", "turn"),
    [
        ("stun:127.0.0.1:3478", ""),
        ("stuns:127.0.0.1:5349", ""),
        ("stun:127.0.0.1", ""),
        ("stun:[::1]:3478", ""),
        ("stun:127.0.0.1:3478,stuns:127.0.0.1:5349", ""),
        ("none", "user;secret;turn:127.0.0.1:3478"),
        ("none", "user;secret;turns:127.0.0.1:5349?transport=tcp"),
        ("none", "user;secret;stun:127.0.0.1:3478"),
    ],
)
async def test_every_ice_server_the_env_accepts_is_one_the_engine_negotiates_with(
    monkeypatch: pytest.MonkeyPatch, stun: str, turn: str
) -> None:
    """A value that passes the boot check builds a peer that answers.

    Nothing listens on the URLs, so gathering runs to its short timeout and the
    answer carries host candidates.
    """
    monkeypatch.setenv("STUN_SERVERS", stun)
    monkeypatch.setenv("TURN_SERVERS", turn)
    config = dataclasses.replace(_webrtc_config_from_env(), ice_gathering_timeout_ms=200)

    await _engine_negotiates(config)


@pytest.mark.parametrize(
    "url",
    [
        "off",
        "not-a-url",
        "stun.l.google.com:19302",
        "http://127.0.0.1:3478",
        "STUN:127.0.0.1:3478",
        "Stun:127.0.0.1:3478",
        "turn:127.0.0.1:3478",
        "turns:127.0.0.1:5349",
    ],
)
async def test_every_stun_entry_the_env_refuses_is_one_the_engine_refuses(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """The boot check refuses no STUN entry a connection could have used.

    Each entry it refuses also makes the engine fail the peer it is given to, so
    refusing it at boot turns a failure on every connection into one at start.
    """
    monkeypatch.setenv("STUN_SERVERS", url)
    with pytest.raises(SystemExit, match="STUN_SERVERS"):
        _webrtc_config_from_env()

    config = WebRtcConfig(ice_servers=(IceServer(urls=(url,)),), ice_gathering_timeout_ms=200)
    with pytest.raises(RuntimeError, match="ICE server parsing failed"):
        await _engine_negotiates(config)


async def test_a_frame_sent_from_the_connected_callback_reaches_the_client() -> None:
    """The connected callback is where a model greets a joining client.

    The peer connection reports itself connected a moment before the client's
    data channels are handed over, and they arrive still connecting. A callback
    fired on the connection state alone would send into a channel that is not
    there yet, and the frame would be dropped on this side, silently. The
    callback fires once both channels are open, so a frame sent from inside
    it, with nothing awaited first, arrives.

    Whether the dropped frame is noticed depends on how the loop interleaves
    with the engine's threads, so the test also pins what the callback can see
    when it runs: both channels present and open.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()

    greeted = threading.Event()
    received: list[bytes] = []

    def _on_client_message(data: bytes, _binary: bool) -> None:
        received.append(bytes(data))
        greeted.set()

    assert client.data is not None
    client.data.on_message(_on_client_message)

    peer, answer = await libwebrtc_peer_factory(
        ConnId(5),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    channel_states: list[Any] = []

    def _greet() -> None:
        channel_states.extend(
            ch.state() if ch is not None else None
            for ch in (peer._data_channel, peer._control_channel)
        )
        peer.send_message(b"welcome")

    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(_greet)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await asyncio.to_thread(greeted.wait, _TIMEOUT_S), (
            "the frame sent from the connected callback never reached the client"
        )
        assert channel_states == [rw.DataChannelState.Open, rw.DataChannelState.Open]
        assert received == [b"welcome"]
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_chunking_client_exchanges_messages_past_the_plain_limits() -> None:
    """A client whose offer asks for chunking gets it from the runtime.

    The client here comes from the same engine as the peer, so its offer
    declares ``a=x-reactor-dc-chunking`` and the answer mirrors it. Both
    channels are then chunked: the client sends 1 MiB, four times the 256 KiB
    a plain channel takes, and the peer sends 20 MiB, past the 16 MiB at which
    libwebrtc closes a plain channel. Both arrive whole and the channel stays
    open.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    assert "a=x-reactor-dc-chunking:1" in offer_sdp

    inbound = bytes(range(256)) * (4 * 1024)  # 1 MiB
    outbound = bytes(reversed(range(256))) * (80 * 1024)  # 20 MiB
    at_client: list[bytes] = []
    client_got = threading.Event()

    def _on_client_message(data: bytes, _binary: bool) -> None:
        at_client.append(bytes(data))
        client_got.set()

    assert client.data is not None
    client.data.on_message(_on_client_message)

    peer, answer = await libwebrtc_peer_factory(
        ConnId(9),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    assert "a=x-reactor-dc-chunking:1" in answer.sdp
    at_peer: list[bytes] = []
    peer_got = asyncio.Event()
    connected = asyncio.Event()

    def _on_message(payload: bytes, _version: ProtocolVersion, _channel: Channel) -> None:
        at_peer.append(payload)
        peer_got.set()

    peer.on_message(_on_message)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "the peers never connected"
        assert client.data.is_chunked()
        # This side's chunking declares 64 MiB, the step-result bound it checks first.
        assert peer.message_chunking
        assert peer.max_message_size == 64 * 1024 * 1024

        client.data.send(inbound)
        peer.send_message(outbound)
        assert await _reached(peer_got), "the client's 1 MiB message never arrived"
        assert await asyncio.to_thread(client_got.wait, _TIMEOUT_S), (
            "the peer's 20 MiB message never reached the client"
        )
        assert at_peer == [inbound]
        assert at_client == [outbound]
        assert client.data.state() == rw.DataChannelState.Open
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


_MIB = 1024 * 1024
# A step result past the 64 MiB default, inside the raised limit.
_LARGE_STEP_RESULT = 72 * _MIB
_RAISED_LIMIT = 96 * _MIB
# Moving 72 MiB over loopback SCTP takes several times what 20 MiB does.
_LARGE_TIMEOUT_S = 90.0


async def round_trip_a_step_result_past_64_mib() -> None:
    """Send a 72 MiB step result from a runtime whose limit is 96 MiB to a client declaring 96 MiB.

    Builds the process's media engine with the raised limit, so it must run in
    a process that has none yet: reactor-webrtc allows one engine per process.
    The client comes from the same engine, so both sides declare the limit.
    """
    config = WebRtcConfig(ice_gathering_timeout_ms=4000, max_message_size=_RAISED_LIMIT)
    factory = _get_factory(config)
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    assert f"max-message-size={_RAISED_LIMIT}" in offer_sdp
    payload = bytes(range(256)) * (_LARGE_STEP_RESULT // 256)
    at_client: list[bytes] = []
    client_got = threading.Event()

    def _on_client_message(data: bytes, _binary: bool) -> None:
        at_client.append(bytes(data))
        client_got.set()

    assert client.data is not None
    client.data.on_message(_on_client_message)
    peer, answer = await libwebrtc_peer_factory(
        ConnId(21), SdpOffer(sdp=offer_sdp), client.track_map(), config, ProtocolVersion.V1
    )
    assert f"max-message-size={_RAISED_LIMIT}" in answer.sdp
    connected = asyncio.Event()
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "the peers never connected"
        assert peer.max_message_size == _RAISED_LIMIT
        assert await peer.send_step_result(payload), "the engine refused the step result"
        assert await asyncio.to_thread(client_got.wait, _LARGE_TIMEOUT_S), (
            "the 72 MiB step result never reached the client"
        )
        assert [len(message) for message in at_client] == [len(payload)]
        assert at_client[0] == payload
        assert client.data.state() == rw.DataChannelState.Open
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_step_result_past_64_mib_arrives_when_both_sides_raise_the_limit() -> None:
    """A raised ``max_message_size`` carries a step result the 64 MiB default refuses.

    The media engine is process-wide and this module's other tests already hold
    one at the default, so the round trip runs in a fresh interpreter. Its
    traceback, when it fails, is the assertion message.
    """
    script = (
        "import asyncio, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import test_libwebrtc_loopback as loopback\n"
        "asyncio.run(loopback.round_trip_a_step_result_past_64_mib())\n"
    )
    done = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=_LARGE_TIMEOUT_S + 60,
        check=False,
    )
    assert done.returncode == 0, done.stderr


async def test_a_large_frame_sent_just_before_close_still_arrives() -> None:
    """Closing the peer sends what a chunked channel still queues first.

    A 2 MiB frame, eight times what a plain channel takes, has barely started
    to leave when ``close()`` is called right after the send. Letting go of
    the connection at once would discard it; the peer closes the channel
    first, which sends the rest.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    last_words = bytes(range(256)) * (8 * 1024)  # 2 MiB
    at_client: list[bytes] = []
    client_got = threading.Event()

    def _on_client_message(data: bytes, _binary: bool) -> None:
        at_client.append(bytes(data))
        client_got.set()

    assert client.data is not None
    client.data.on_message(_on_client_message)

    peer, answer = await libwebrtc_peer_factory(
        ConnId(10),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    connected = asyncio.Event()
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "the peers never connected"
        peer.send_message(last_words)
        await peer.close()
        assert await asyncio.to_thread(client_got.wait, _TIMEOUT_S), (
            "the frame queued ahead of the close never reached the client"
        )
        assert at_client == [last_words]
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_frame_sent_before_the_wire_opens_arrives_after_the_connected_callback() -> None:
    """A client may send as soon as its own channel opens.

    Here the client opens the control channel alone, sends a ``resume_track``
    on it, and only then opens the data channel. The wire is not open on this
    side until both channels are, so the frame reaches the peer before the
    connection is reported. It must not be lost or delivered ahead of the
    connection: whoever acts on it needs to know the connection exists. The
    peer holds it and delivers it right after the connected callback.
    """
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory, open_data=False)
    offer_sdp = await client.create_offer()
    resume = control_pb2.ControlClientMessage(
        kind=common_pb2.MessageKind.MESSAGE_KIND_NOTIFICATION,
        resume_track=track_pb2.ResumeTrack(name="out_video"),
    ).SerializeToString()

    control_open = threading.Event()
    client.control.on_state_change(
        lambda state: control_open.set() if state == rw.DataChannelState.Open else None
    )

    peer, answer = await libwebrtc_peer_factory(
        ConnId(6),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    events: list[tuple[str, Any]] = []
    delivered = asyncio.Event()

    def _on_message(payload: bytes, version: ProtocolVersion, channel: Channel) -> None:
        events.append(("message", (payload, version, channel)))
        delivered.set()

    peer.on_message(_on_message)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(lambda: events.append(("connected", None)))
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await asyncio.to_thread(control_open.wait, _TIMEOUT_S), (
            "the control channel never opened"
        )
        # The peer adopts the channel on a libwebrtc thread a moment after it
        # opens; give it that moment so the frame is read by the peer, which is
        # what this test is about, rather than racing the adoption itself.
        await asyncio.sleep(0.1)
        assert events == [], "the wire counted as open with only the control channel"
        client.control.send(resume, binary=True)
        await asyncio.sleep(0.1)
        assert events == [], "a frame arrived before the connection was reported"

        client.open_data()
        assert await _reached(delivered), "the early control frame was never delivered"
        assert events == [
            ("connected", None),
            ("message", (resume, ProtocolVersion.V1, Channel.CONTROL)),
        ]
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_loopback_carries_media_and_messages() -> None:
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    tracks = client.track_map()

    messages: list[tuple[bytes, ProtocolVersion, Channel]] = []
    inbound_media: dict[str, int] = {}
    inbound_metadata: list[bytes] = []
    inbound_capture_times: list[int] = []
    client_stamps: list[int] = []
    connected = asyncio.Event()
    loop = asyncio.get_running_loop()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(1),
        SdpOffer(sdp=offer_sdp),
        tracks,
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )

    message_arrived = asyncio.Event()

    def _record_message(payload: bytes, version: ProtocolVersion, channel: Channel) -> None:
        messages.append((payload, version, channel))
        message_arrived.set()

    def _record_media(name: str, frame: InputFrame) -> None:
        inbound_media[name] = inbound_media.get(name, 0) + 1
        if frame.metadata is not None:
            inbound_metadata.append(frame.metadata)
        if frame.capture_time_us is not None:
            inbound_capture_times.append(frame.capture_time_us)

    peer.on_message(_record_message)
    peer.on_media(_record_media)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)

        assert await _reached(connected), "peer connection never reached connected"

        # Wait for the model's outbound track to reach the client before pumping:
        # the frame sink is attached when it arrives.
        assert await asyncio.to_thread(client.video_track_seen.wait, _TIMEOUT_S), (
            "the model's outbound video track never reached the client"
        )

        # Outbound tracks start paused, so a client that wants them says so.
        # This is what a `resume_track` off the control channel reaches.
        peer.resume_track("out_video")
        peer.resume_track("out_audio")

        # Pump media until every leg has produced output: outbound model video
        # and audio must both reach the client, the metadata attached to a frame
        # must arrive with it, and the client's inbound video must surface
        # through on_media. Video and audio ride the same bundle, so the seam
        # pushes them together each tick. A single frame is not enough for the
        # codecs to emit, so pump on a frame-rate cadence.
        video_info = tracks.tracks[0].info
        audio_info = tracks.tracks[1].info
        samples_per_tick = 48_000 // 30  # one 30 fps frame's worth of 48 kHz audio
        deadline = loop.time() + _TIMEOUT_S
        value = 0
        while loop.time() < deadline:
            if (
                client.received_video
                and client.received_audio
                and client.received_metadata
                and inbound_media.get("in_video")
                and inbound_metadata
                and inbound_capture_times
            ):
                break
            value += 1
            audio = np.full((1, samples_per_tick), (value % 100) - 50, dtype=np.int16)
            peer.send_media(
                MediaBundle(
                    tracks={
                        "out_video": TrackData(
                            info=video_info,
                            data=_solid_frame(value),
                            metadata=f'{{"frame":{value}}}'.encode(),
                        ),
                        "out_audio": TrackData(info=audio_info, data=audio),
                    }
                )
            )
            bgra, width, height = rgb_to_bgra(_solid_frame(value + 128))
            # The client declares when it captured the frame, from the clock the
            # transport reads capture times in. What the model sees for it is
            # asserted below: the value this client chose, not an instant the
            # transport picked on its behalf.
            stamp = rw.time_micros()
            client_stamps.append(stamp)
            client.send_track.push_video_frame(
                bgra,
                width,
                height,
                user_data=f'{{"client":{value}}}'.encode(),
                capture_time_us=stamp,
            )
            await asyncio.sleep(0.033)

        assert client.received_video, "outbound model video never reached the client"
        assert client.received_audio, "outbound model audio never reached the client"
        assert inbound_media.get("in_video"), "inbound client video never surfaced via on_media"
        assert client.received_metadata, "frame metadata never reached the client"
        assert client.received_metadata[0].startswith(b'{"frame":'), (
            f"unexpected metadata on the wire: {client.received_metadata[0]!r}"
        )
        assert inbound_capture_times, "the client's capture stamp never surfaced via on_media"
        assert inbound_capture_times[0] in client_stamps, (
            f"capture time {inbound_capture_times[0]} is none of the stamps the client "
            f"declared (first few: {client_stamps[:3]})"
        )
        assert inbound_metadata, "the client's frame metadata never surfaced via on_media"
        assert inbound_metadata[0].startswith(b'{"client":'), (
            f"unexpected inbound metadata: {inbound_metadata[0]!r}"
        )

        # Each RTP stream in a real stats report lands on its track by mid,
        # carrying the codec it negotiated.
        sampled = {t.name: t for t in (await peer.stats()).tracks}
        assert {"out_video", "out_audio", "in_video"} <= sampled.keys(), sampled.keys()
        assert sampled["out_video"].direction is TrackDirection.OUT
        assert sampled["out_video"].kind is TrackKind.VIDEO
        assert (sampled["out_video"].codec or "").startswith("video/")
        assert sampled["out_video"].frame_width == _WIDTH
        assert sampled["out_audio"].kind is TrackKind.AUDIO
        assert (sampled["out_audio"].codec or "").lower() == "audio/opus"
        assert sampled["out_audio"].frames_per_second is None
        assert sampled["in_video"].direction is TrackDirection.IN
        assert (sampled["in_video"].codec or "").startswith("video/")

        # A client data-channel frame must surface through on_message, tagged with
        # the connection's codec version and the channel it arrived on.
        assert client.data is not None
        client.data.send(b"\x08\x01", binary=True)
        assert await _reached(message_arrived), "inbound data-channel frame not surfaced"
        assert messages[0] == (b"\x08\x01", ProtocolVersion.V1, Channel.DATA)
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        await peer.close()
        client.pc = None  # type: ignore[assignment]


@pytest.mark.parametrize("rate", [16_000, 24_000])
async def test_outbound_audio_plays_at_its_pitch_whatever_rate_its_track_declares(
    rate: int,
) -> None:
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    tracks = client.track_map(audio_rate=rate)
    connected = asyncio.Event()
    loop = asyncio.get_running_loop()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(1),
        SdpOffer(sdp=offer_sdp),
        tracks,
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "peer connection never reached connected"
        assert await asyncio.to_thread(client.audio_track_seen.wait, _TIMEOUT_S), (
            "the model's outbound audio track never reached the client"
        )
        peer.resume_track("out_audio")

        # Two seconds of a 440 Hz tone at the declared rate, in real time, 10 ms
        # per bundle, as a model emits it.
        audio_info = tracks.tracks[1].info
        size = rate // 100
        started = loop.time()
        for index in range(200):
            t = np.arange(index * size, (index + 1) * size) / rate
            tone = (8_000 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16).reshape(1, -1)
            peer.send_media(
                MediaBundle(tracks={"out_audio": TrackData(info=audio_info, data=tone)})
            )
            await asyncio.sleep(max(0.0, started + (index + 1) * 0.01 - loop.time()))
        await asyncio.sleep(0.3)

        # The last second the client decoded, which the tone fills end to end.
        _, sample_rate, channels = client.received_pcm[-1]
        pcm = np.frombuffer(b"".join(p for p, _, _ in client.received_pcm), dtype=np.int16)
        mono = pcm.reshape(-1, channels)[:, 0]
        heard = mono[-sample_rate:][: sample_rate // 2]
        assert np.abs(heard).max() > 1_000, "the client heard no tone"
        spectrum = np.abs(np.fft.rfft(heard))
        peak = np.fft.rfftfreq(heard.size, 1 / sample_rate)[int(spectrum.argmax())]
        assert abs(peak - 440.0) < 10, f"heard {peak:.0f} Hz for a 440 Hz tone at {rate} Hz"
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_flush_of_the_audio_silences_it_while_the_video_plays_on() -> None:
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    tracks = client.track_map(audio_rate=48_000)
    connected = asyncio.Event()
    loop = asyncio.get_running_loop()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(1),
        SdpOffer(sdp=offer_sdp),
        tracks,
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "peer connection never reached connected"
        assert await asyncio.to_thread(client.audio_track_seen.wait, _TIMEOUT_S)
        assert await asyncio.to_thread(client.video_track_seen.wait, _TIMEOUT_S)
        peer.resume_track("out_video")
        peer.resume_track("out_audio")
        video_info, audio_info = tracks.tracks[0].info, tracks.tracks[1].info

        def tone(index: int) -> np.ndarray:
            t = np.arange(index * 480, (index + 1) * 480) / 48_000
            return (8_000 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16).reshape(1, -1)

        # A tone queued 200 ms ahead of the wire, as a pacer leaves it, then sent
        # in real time with a video frame every 40 ms; after 400 ms the audio is
        # flushed and only the video goes on.
        # One bundle, so the peer's queue of bundles cannot drop part of it.
        prefill = np.concatenate([tone(index) for index in range(20)], axis=1)
        peer.send_media(MediaBundle(tracks={"out_audio": TrackData(info=audio_info, data=prefill)}))
        started = loop.time()
        for tick in range(80):
            tracks_now = {}
            if tick < 40:
                tracks_now["out_audio"] = TrackData(info=audio_info, data=tone(20 + tick))
            if tick % 4 == 0:
                tracks_now["out_video"] = TrackData(info=video_info, data=_solid_frame(tick))
            if tick == 40:
                peer.flush_media(tracks=frozenset({"out_audio"}))
                video_at_flush = client.received_video
                heard_at_flush = len(client.received_pcm)
            if tracks_now:
                peer.send_media(MediaBundle(tracks=tracks_now))
            await asyncio.sleep(max(0.0, started + (tick + 1) * 0.01 - loop.time()))
        await asyncio.sleep(0.2)

        def loud(frames: list[tuple[bytes, int, int]]) -> int:
            return sum(np.abs(np.frombuffer(p, np.int16)).max() > 1_000 for p, _, _ in frames)

        assert client.received_video - video_at_flush >= 5, "the video stopped at the flush"
        assert loud(client.received_pcm[:heard_at_flush]) >= 5, "no tone before the flush"
        # Each frame is 10 ms. Without the flush the 200 ms queued ahead of the
        # wire, about 20 frames of tone, would still arrive; what does arrive is
        # what was already on its way.
        assert loud(client.received_pcm[heard_at_flush:]) < 12, "the queued tone played on"
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_clients_silence_reaches_the_model_in_full() -> None:
    """A client's all-zero samples reach the model as samples, in real time.

    The engine hands a received audio track nothing for a 10 ms block whose
    samples are all zero, so the peer makes up that silence: every sample the
    client sends between two tones reaches the model. A track the client has
    not sent on yet gets nothing made up, as a viewer that sends no audio.
    """
    rate = 24_000
    size = rate // 100
    factory = _get_factory(WebRtcConfig())
    observer = rw.PeerConnectionObserver()
    client_ice: list[rw.IceCandidate] = []
    observer.on_ice_candidate = client_ice.append
    observer.on_track = lambda *_: None
    pc = factory.create_peer_connection(rw.RtcConfiguration(), observer)
    send = pc.add_transceiver(rw.MediaKind.Audio, rw.TransceiverDirection.SendOnly)
    mic = factory.create_audio_track_with_options(
        "client-mic", source=rw.AudioTrackSource.LocalPush
    )
    await send.set_track(mic)
    pc.create_data_channel("data")
    pc.create_data_channel("control")
    offer = await pc.create_offer()
    await pc.set_local_description(offer)
    tracks = TrackMap(
        tracks=(
            MappedTrack(
                mid=send.mid() or "0",
                info=TrackInfo(
                    name="in_audio", kind=TrackKind.AUDIO, direction=TrackDirection.IN, rate=rate
                ),
            ),
        )
    )
    connected = asyncio.Event()
    received: list[np.ndarray] = []

    peer, answer = await libwebrtc_peer_factory(
        ConnId(1),
        SdpOffer(sdp=offer.sdp),
        tracks,
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda _name, frame: received.append(frame.data.reshape(-1)))
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_candidates_until(client_ice, peer, stop_trickle))
    try:
        await pc.set_remote_description(rw.SessionDescription("answer", answer.sdp))
        for candidate in _ice_from_answer(answer.sdp):
            await pc.add_ice_candidate(candidate)
        assert await _reached(connected), "peer connection never reached connected"

        await asyncio.sleep(0.5)
        assert not received, "the model got audio from a client that sent none"

        # 1 s of a 440 Hz tone, 2 s of all-zero samples, 1 s of tone, in real
        # time, 10 ms per push. Half a second of zeros follows, as a client
        # goes on sending: a sender that stops leaves the receiver to conceal
        # the missing audio with a fading copy of the tone.
        loop = asyncio.get_running_loop()
        started = loop.time()
        for index in range(450):
            if 100 <= index < 300 or index >= 400:
                pcm = np.zeros(size, dtype=np.int16)
            else:
                t = np.arange(index * size, (index + 1) * size) / rate
                pcm = (8_000 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16)
            mic.push_pcm(pcm.tobytes(), rate, 1)
            await asyncio.sleep(max(0.0, started + (index + 1) * 0.01 - loop.time()))
        await asyncio.sleep(0.3)

        samples = np.concatenate(received)
        sounding = np.flatnonzero(samples)
        assert sounding.size, "the model got none of the tone"
        between = sounding[-1] - sounding[0] + 1
        # 4 s were sent from the first sample of tone to the last; the codec
        # moves the edges by a few milliseconds.
        assert abs(between - 4 * rate) <= rate // 10, (
            f"the model got {between} samples from the first tone to the last, for {4 * rate} sent"
        )
        quiet = np.diff(sounding).max() - 1
        assert quiet >= 1.8 * rate, f"the longest silence the model got is {quiet} samples"
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        await peer.close()


def _first_video_codec(sdp: str) -> str:
    """The `rtpmap` codec name for the first payload type on the `m=video` line."""
    video_line = next(line for line in sdp.splitlines() if line.startswith("m=video"))
    first_pt = video_line.split()[3]
    rtpmap = next(line for line in sdp.splitlines() if line.startswith(f"a=rtpmap:{first_pt} "))
    return rtpmap.split(" ", 1)[1].split("/")[0]


async def test_libwebrtc_peer_factory_applies_configured_video_codec_preference() -> None:
    """``WebRtcConfig.supported_video_codecs`` reorders the answer's video codecs.

    Negotiates against a real libwebrtc offer twice: once with the default
    config, to discover which builtin codec libwebrtc puts first on its own,
    then again asking for the other one — proving the config actually reaches
    ``Transceiver.set_codec_preferences`` rather than being silently unused.
    """
    factory = _get_factory(WebRtcConfig())

    default_client = await _Client.create(factory)
    default_offer = await default_client.create_offer()
    default_peer, default_answer = await libwebrtc_peer_factory(
        ConnId(101),
        SdpOffer(sdp=default_offer),
        default_client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=500),
        ProtocolVersion.V1,
    )
    try:
        default_first = _first_video_codec(default_answer.sdp)
    finally:
        await default_peer.close()
        default_client.pc = None  # type: ignore[assignment]

    preferred_name = "VP8" if default_first.upper() == "VP9" else "VP9"
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    peer, answer = await libwebrtc_peer_factory(
        ConnId(102),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(
            ice_gathering_timeout_ms=500,
            supported_video_codecs=({"codec": preferred_name},),
        ),
        ProtocolVersion.V1,
    )
    try:
        assert _first_video_codec(answer.sdp) == preferred_name
        # Reordered, not dropped: the default codec is still offered somewhere.
        assert f" {default_first}/" in answer.sdp
    finally:
        await peer.close()
        client.pc = None  # type: ignore[assignment]


# What the step frame tests let this process carry step frames in, whatever the
# binding's own codecs are: VP8 out, VP8 and VP9 in. libwebrtc carries both in
# every build, so the SDP can negotiate them anywhere.
_STEP_CODECS = peer_module.StepFrameCodecs(
    encode=frozenset({"VP8"}), decode=frozenset({"VP8", "VP9"})
)


async def _stepped_client(factory: rw.PeerConnectionFactory) -> tuple[_Client, str]:
    """A stepped client preferring VP9, then VP8, on both of its video sections."""
    client = await _Client.create(factory)
    for transceiver in (client.recv, client.send):
        await transceiver.set_codec_preferences([rw.VideoCodec.Vp9, rw.VideoCodec.Vp8])
    offer_sdp = await client.create_offer()
    return client, add_session_attribute(offer_sdp, ENCODED_STEP_FRAMES)


async def test_a_stepped_client_negotiates_each_tracks_step_frame_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each video track takes the client's first codec this process can carry it in.

    The output track skips VP9, which this process does not encode, and takes
    VP8; the input track takes VP9, the client's first choice, which it decodes.
    """
    monkeypatch.setattr(peer_module, "_step_frame_codecs", lambda: _STEP_CODECS)
    factory = _get_factory(WebRtcConfig())
    client, offer_sdp = await _stepped_client(factory)

    peer, answer = await libwebrtc_peer_factory(
        ConnId(110),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=500),
        ProtocolVersion.V1,
    )
    try:
        assert "a=x-reactor-encoded-step-frames\r\n" in answer.sdp
        assert peer.step_frame_encodings == {
            "out_video": step_pb2.FRAME_ENCODING_VP8,
            "out_audio": step_pb2.FRAME_ENCODING_RAW,
            "in_video": step_pb2.FRAME_ENCODING_VP9,
        }
    finally:
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_stepped_client_negotiates_vp8_with_the_bindings_own_codecs() -> None:
    """The real capabilities probe, unpatched: VP8 is carried both ways in every build."""
    peer_module._step_frame_codecs.cache_clear()
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    for transceiver in (client.recv, client.send):
        await transceiver.set_codec_preferences([rw.VideoCodec.Vp8])
    offer_sdp = add_session_attribute(await client.create_offer(), ENCODED_STEP_FRAMES)

    peer, answer = await libwebrtc_peer_factory(
        ConnId(113),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=500),
        ProtocolVersion.V1,
    )
    try:
        assert f"a={ENCODED_STEP_FRAMES}\r\n" in answer.sdp
        assert peer.step_frame_encodings["out_video"] == step_pb2.FRAME_ENCODING_VP8
        assert peer.step_frame_encodings["in_video"] == step_pb2.FRAME_ENCODING_VP8
    finally:
        await peer.close()
        client.pc = None  # type: ignore[assignment]
        peer_module._step_frame_codecs.cache_clear()


async def test_an_offer_without_encoded_step_frames_keeps_every_track_raw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client that does not declare encoded step frames connects as it always has."""
    monkeypatch.setattr(peer_module, "_step_frame_codecs", lambda: _STEP_CODECS)
    factory = _get_factory(WebRtcConfig())
    client = await _Client.create(factory)
    offer_sdp = await client.create_offer()
    connected = asyncio.Event()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(111),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        assert ENCODED_STEP_FRAMES not in answer.sdp
        assert set(peer.step_frame_encodings.values()) == {step_pb2.FRAME_ENCODING_RAW}
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "a client without the attribute must still connect"
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]


async def test_a_stepped_connection_sends_no_media_on_its_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stepped session's frames travel in messages, so its media sections stay silent.

    The client resumes the output track and the model's media is handed to the
    peer, as a streamed session would; nothing reaches the client's receiver.
    """
    monkeypatch.setattr(peer_module, "_step_frame_codecs", lambda: _STEP_CODECS)
    factory = _get_factory(WebRtcConfig())
    client, offer_sdp = await _stepped_client(factory)
    connected = asyncio.Event()

    peer, answer = await libwebrtc_peer_factory(
        ConnId(112),
        SdpOffer(sdp=offer_sdp),
        client.track_map(),
        WebRtcConfig(ice_gathering_timeout_ms=4000),
        ProtocolVersion.V1,
    )
    peer.on_message(lambda *_: None)
    peer.on_media(lambda *_: None)
    peer.on_ping(lambda: None)
    peer.on_connected(connected.set)
    peer.on_disconnect(lambda: None)

    stop_trickle = asyncio.Event()
    trickle_task = asyncio.create_task(_trickle_until(client, peer, stop_trickle))
    try:
        await client.accept_answer(answer.sdp)
        assert await _reached(connected), "the stepped client never connected"
        peer.resume_track("out_video")
        peer.resume_track("out_audio")
        info = TrackInfo(name="out_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
        for value in range(30):
            peer.send_media(
                MediaBundle(tracks={"out_video": TrackData(info=info, data=_solid_frame(value))})
            )
            await asyncio.sleep(0.033)

        assert client.received_video == 0
        assert client.received_audio == 0
    finally:
        stop_trickle.set()
        trickle_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await trickle_task
        await peer.close()
        client.pc = None  # type: ignore[assignment]
