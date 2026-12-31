import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import pytest
import reactor_webrtc as rw
from conftest import FakePeer

from reactor_runtime.core import (
    ClientStatsBatch,
    Connection,
    ConnId,
    DecodedStep,
    InputFrame,
    ReplyRoute,
    TrackDirection,
)
from reactor_runtime.metrics import RuntimeMetrics
from reactor_runtime.protocol import Channel, ProtocolVersion
from reactor_runtime.protocol.v1.codec import V1Codec
from reactor_runtime.transport import TooManyConnectionsError
from reactor_runtime.transport.webrtc import (
    PortRangeUnavailableError,
    SdpAnswer,
    SdpOffer,
    TrackMap,
    WebRTCAcceptor,
    WebRtcConfig,
    WebRTCPeer,
    WebRtcPeerFactory,
)
from reactor_runtime.transport.webrtc.acceptor import (
    _MAX_PENDING_ICE_CONNS,
    _MAX_PENDING_ICE_PER_CONN,
)
from reactor_runtime.transport.webrtc.config import IceCredentials, IceServer
from reactor_runtime.transport.webrtc.connection import WebRTCConnection
from reactor_runtime.transport.webrtc.metrics import WebRtcMetrics
from reactor_runtime.transport.webrtc.signaling import IceCandidate
from reactor_runtime.transport.webrtc.stats import OutboundMediaHealth, PeerStats, TrackStat
from reactor_wire.v1 import control_pb2, data_pb2, platform_pb2, step_pb2

_VIDEO_CAPABILITIES = rw.VideoCodecs().capabilities()
requires_h264 = pytest.mark.skipif(
    not (
        _VIDEO_CAPABILITIES.can_encode(rw.VideoCodec.H264)
        and _VIDEO_CAPABILITIES.can_decode(rw.VideoCodec.H264)
    ),
    reason="no H.264 backend on this platform",
)


class FakeSink:
    """A ConnectionSink that records every fact pushed up to it."""

    def __init__(self) -> None:
        self.opened: list[ConnId] = []
        self.closed: list[ConnId] = []
        self.messages: list[tuple[ConnId, bytes]] = []
        self.steps: list[tuple[ConnId, DecodedStep]] = []
        self.media: list[tuple[ConnId, str]] = []
        self.keepalives: list[ConnId] = []
        self.client_stats: list[tuple[ConnId, ClientStatsBatch]] = []
        self.answered: list[tuple[ConnId, dict[str, str]]] = []

    def connection_opened(self, conn: Connection) -> bool:
        self.opened.append(conn.id)
        return True

    def connection_closed(self, conn_id: ConnId) -> None:
        self.closed.append(conn_id)

    def message_received(
        self, conn_id: ConnId, payload: bytes, version: ProtocolVersion, channel: Channel
    ) -> None:
        self.messages.append((conn_id, payload))

    def decoded_step_received(
        self, conn_id: ConnId, step: DecodedStep, version: ProtocolVersion
    ) -> None:
        self.steps.append((conn_id, step))

    def command_received(
        self,
        conn_id: ConnId,
        name: str,
        args: Mapping[str, Any],
        request_id: str,
        reply: ReplyRoute = ReplyRoute.PROTOCOL,
    ) -> None:
        pass

    def media_received(self, conn_id: ConnId, track: str, frame: InputFrame) -> None:
        self.media.append((conn_id, track))

    def keepalive(self, conn_id: ConnId) -> None:
        self.keepalives.append(conn_id)

    def resume_track(self, conn_id: ConnId, name: str) -> None:
        pass

    def pause_track(self, conn_id: ConnId, name: str) -> None:
        pass

    def publish_requested(self, conn_id: ConnId, name: str, request_id: str) -> None:
        pass

    def claim_input_track(self, conn_id: ConnId, name: str) -> bool:
        return True

    def unpublish_track(self, conn_id: ConnId, name: str) -> None:
        pass

    def file_uploaded(self, conn_id: ConnId, upload_id: str) -> None:
        pass

    def schema_requested(self, conn_id: ConnId, request_id: str) -> None:
        pass

    def clip_requested(self, conn_id: ConnId, duration_seconds: float, request_id: str) -> None:
        pass

    def recording_requested(self, conn_id: ConnId, request_id: str) -> None:
        pass

    def client_stats_received(self, conn_id: ConnId, batch: ClientStatsBatch) -> None:
        self.client_stats.append((conn_id, batch))

    def connection_answered(self, conn_id: ConnId, answer: Mapping[str, str]) -> None:
        self.answered.append((conn_id, dict(answer)))


def _metrics() -> RuntimeMetrics:
    return RuntimeMetrics(version="0.0.0", model="fake:Model")


def _acceptor(
    sink: FakeSink,
    peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    metrics: RuntimeMetrics | None = None,
) -> WebRTCAcceptor:
    return WebRTCAcceptor(
        sink=sink,
        config=WebRtcConfig(ping_timeout=0.0, negotiation_timeout=0.0),
        peer_factory=factory_for(peer),
        metrics=WebRtcMetrics(metrics or _metrics()),
        track_names=lambda: ("main_video", "main_audio", "webcam"),
        video_inputs=lambda: ("webcam",),
    )


async def _negotiate(
    acceptor: WebRTCAcceptor,
    conn_id: ConnId,
    offer: SdpOffer,
    tracks: TrackMap,
    version: ProtocolVersion = ProtocolVersion.V1,
) -> SdpAnswer | None:
    """Start an offer and drive its background negotiation to completion.

    ``start_offer`` is synchronous: it queues the negotiation task without
    yielding, so the task can be captured from ``_negotiating`` and awaited
    before draining the answer.
    """
    acceptor.start_offer(conn_id, offer, tracks, version)
    await acceptor._negotiating[conn_id]
    return acceptor.take_answer(conn_id)


async def test_negotiation_produces_the_answer_without_opening(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    answer = await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    assert answer is not None
    assert answer.sdp == "answer-sdp"
    assert sink.opened == []
    # The answer is reported up as a transport-agnostic fact before the wire
    # connects, alongside being stashed for the HTTP poll.
    assert sink.answered == [(ConnId(7), {"type": "answer", "sdp": "answer-sdp"})]


async def test_offer_ice_servers_override_the_configured_ones(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    servers = (
        IceServer(urls=("turn:turn.example:3478",), username="u", credential="p"),
        IceServer(urls=("stun:stun.example:3478",)),
    )
    acceptor.start_offer(ConnId(7), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1, servers)
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.last_config is not None
    assert fake_peer.last_config.ice_servers == servers


async def test_offer_without_ice_servers_keeps_the_configured_ones(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    acceptor.start_offer(ConnId(7), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.last_config is not None
    # The acceptor's configured servers (empty by default) are used untouched.
    assert fake_peer.last_config.ice_servers == ()


async def test_offer_ice_credentials_override_the_configured_ones(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    credentials = IceCredentials(ufrag="suppliedUfrag01", pwd="aSuppliedPasswordOf22Chars")
    acceptor.start_offer(
        ConnId(7),
        SdpOffer("offer"),
        out_av_tracks,
        ProtocolVersion.V1,
        ice_credentials=credentials,
    )
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.last_config is not None
    assert fake_peer.last_config.ice_credentials == credentials


async def test_offer_without_ice_credentials_leaves_the_engine_to_generate_them(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    acceptor.start_offer(ConnId(7), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.last_config is not None
    # The ordinary case: nothing supplied, so the media engine generates its own.
    assert fake_peer.last_config.ice_credentials is None


async def test_offer_port_range_overrides_the_configured_one(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7),
        SdpOffer("offer"),
        out_av_tracks,
        ProtocolVersion.V1,
        port_range=(51820, 51820),
    )
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.last_config is not None
    assert fake_peer.last_config.port_range == (51820, 51820)


async def test_each_override_is_independent_of_the_others(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """Supplying one override must not disturb the configuration of the rest."""
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    servers = (IceServer(urls=("stun:stun.example:3478",)),)
    acceptor.start_offer(
        ConnId(7),
        SdpOffer("offer"),
        out_av_tracks,
        ProtocolVersion.V1,
        ice_servers=servers,
    )
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.last_config is not None
    assert fake_peer.last_config.ice_servers == servers
    assert fake_peer.last_config.ice_credentials is None
    assert fake_peer.last_config.port_range is None


async def test_take_answer_is_none_until_negotiation_completes(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    acceptor.start_offer(ConnId(7), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1)
    # The negotiation task has been queued but not yet run.
    assert acceptor.take_answer(ConnId(7)) is None
    await acceptor._negotiating[ConnId(7)]
    answer = acceptor.take_answer(ConnId(7))
    assert answer is not None
    assert answer.sdp == "answer-sdp"
    # Draining is one-shot.
    assert acceptor.take_answer(ConnId(7)) is None


async def test_connection_opened_only_on_connect(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    assert sink.opened == []
    fake_peer.fire_connected()
    assert sink.opened == [ConnId(7)]
    fake_peer.fire_disconnect()


async def test_offer_that_never_connects_never_reaches_sink(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.fire_disconnect()
    assert sink.opened == []
    assert sink.closed == []


async def test_sink_callbacks_are_wired(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.fire_connected()

    fake_peer.fire_message(b"hello")
    fake_peer.fire_media("webcam", InputFrame(np.zeros((1, 1, 3), dtype=np.uint8)))
    fake_peer.fire_ping()

    assert sink.messages == [(ConnId(7), b"hello")]
    assert sink.media == [(ConnId(7), "webcam")]
    assert sink.keepalives == [ConnId(7)]
    fake_peer.fire_disconnect()


@requires_h264
async def test_a_decoded_step_reaches_the_sink_with_the_connection_id(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.protocol_version = ProtocolVersion.V1
    encoder = rw.VideoCodecs().encoder(rw.VideoCodec.H264, 32, 32)
    encoded = encoder.encode(np.zeros((32, 32, 3), np.uint8))
    assert encoded is not None
    frame = step_pb2.Frame(
        encoding=step_pb2.FRAME_ENCODING_H264, dtype="uint8", shape=[32, 32, 3], data=encoded.data
    )
    _, request = V1Codec().encode(
        data_pb2.DataClientMessage(
            request_id="r1",
            request_step=step_pb2.RequestStep(
                media_input=[step_pb2.TrackFrames(track="webcam", frames=[frame])]
            ),
        )
    )

    fake_peer.fire_message(request)
    for _ in range(200):
        if sink.steps:
            break
        await asyncio.sleep(0.01)

    ((conn_id, step),) = sink.steps
    assert (conn_id, step.payload, list(step.pictures)) == (ConnId(7), request, [(0, 0)])
    assert sink.messages == []


async def test_client_stats_reach_the_sink_with_the_connection_id(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.protocol_version = ProtocolVersion.V1
    _, frame = V1Codec().encode(
        control_pb2.ControlClientMessage(client_stats=platform_pb2.ClientStats())
    )

    fake_peer.fire_message(frame, Channel.CONTROL)

    assert sink.client_stats == [
        (ConnId(7), ClientStatsBatch(track_stats=[], connection_stat=None))
    ]
    assert sink.messages == []


async def test_disconnect_after_open_reports_closed(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.fire_connected()
    fake_peer.fire_disconnect()
    assert sink.closed == [ConnId(7)]


async def test_commanded_close_forgets_without_reporting(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.fire_connected()

    await acceptor._conns[ConnId(7)].close()

    assert ConnId(7) not in acceptor._conns
    assert ConnId(7) not in acceptor._live
    assert sink.closed == []


async def test_add_ice_reaches_connection(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    await acceptor.add_ice(ConnId(7), IceCandidate("cand"))
    assert fake_peer.ice == [IceCandidate("cand")]


async def test_ice_before_offer_is_buffered_then_flushed(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    await acceptor.add_ice(ConnId(7), IceCandidate("early"))
    assert fake_peer.ice == []
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    assert fake_peer.ice == [IceCandidate("early")]


async def test_re_offer_supersedes_a_pending_negotiation(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    acceptor = _acceptor(sink, fake_peer, factory_for)
    acceptor.start_offer(ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1)
    first = acceptor._negotiating[ConnId(7)]
    acceptor.start_offer(ConnId(7), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1)
    second = acceptor._negotiating[ConnId(7)]
    assert second is not first
    with pytest.raises(asyncio.CancelledError):
        await first
    await second
    answer = acceptor.take_answer(ConnId(7))
    assert answer is not None


def _sample(metrics: RuntimeMetrics, name: str, **labels: str) -> float | None:
    return metrics.registry.get_sample_value(name, labels or None)


async def test_an_answered_offer_is_measured(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)

    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)

    assert _sample(metrics, "runtime_webrtc_negotiation_seconds_count", outcome="ok") == 1.0
    # The answer is not a connection: the wire is still cold, so the client has
    # not arrived and there is nothing to measure yet.
    assert _sample(metrics, "runtime_webrtc_connect_seconds_count") == 0.0


async def test_a_negotiation_that_raises_is_measured_as_a_failure(
    fake_peer: FakePeer,
    out_av_tracks: TrackMap,
) -> None:
    def refuses(*args: object, **kwargs: object) -> WebRtcPeerFactory:
        async def factory(
            conn_id: ConnId,
            offer: SdpOffer,
            tracks: TrackMap,
            config: WebRtcConfig,
            version: ProtocolVersion,
            /,
        ) -> tuple[WebRTCPeer, SdpAnswer]:
            raise RuntimeError("no peer today")

        return factory

    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, refuses, metrics)

    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)

    assert _sample(metrics, "runtime_webrtc_negotiation_seconds_count", outcome="failed") == 1.0
    assert _sample(metrics, "runtime_webrtc_negotiation_seconds_count", outcome="ok") is None
    # An offer that produced no connection is reaped by nothing, so the acceptor
    # drops its own bookkeeping rather than holding it for the life of the process.
    assert acceptor._offered_at == {}


async def test_a_live_wire_is_measured_from_the_offer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)

    fake_peer.fire_connected()

    # Measured from the offer, not from the answer: the client waits through both
    # legs, and only the total says how long it took to reach a usable wire.
    assert _sample(metrics, "runtime_webrtc_connect_seconds_count") == 1.0
    fake_peer.fire_disconnect()


async def test_a_reconnect_on_a_live_connection_is_measured(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)
    await _negotiate(acceptor, ConnId(7), SdpOffer("first"), out_av_tracks)
    fake_peer.fire_connected()

    await _negotiate(acceptor, ConnId(7), SdpOffer("second"), out_av_tracks)
    fake_peer.fire_connected()

    # The second offer installs its timestamp, and negotiating it closes the
    # connection the first one left behind. That teardown must not carry off the
    # bookkeeping of the offer that is still waiting, or a reconnect would read
    # as a client that answered and never arrived.
    assert _sample(metrics, "runtime_webrtc_connect_seconds_count") == 2.0
    fake_peer.fire_disconnect()


async def test_an_offer_that_never_connects_measures_no_wire(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)

    fake_peer.fire_disconnect()

    # A client that gives up is an absent connection, not a slow one. Recording a
    # duration for it would report the time it took to fail as a connect time.
    assert _sample(metrics, "runtime_webrtc_connect_seconds_count") == 0.0
    assert _sample(metrics, "runtime_webrtc_negotiation_seconds_count", outcome="ok") == 1.0


async def test_a_superseded_offer_is_not_measured(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)

    acceptor.start_offer(ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1)
    first = acceptor._negotiating[ConnId(7)]
    acceptor.start_offer(ConnId(7), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1)
    second = acceptor._negotiating[ConnId(7)]
    with pytest.raises(asyncio.CancelledError):
        await first
    await second

    # The client abandoned the first offer by re-offering, so it is neither an
    # answer nor a failure and counting it either way would be a lie.
    assert _sample(metrics, "runtime_webrtc_negotiation_seconds_count", outcome="ok") == 1.0
    assert _sample(metrics, "runtime_webrtc_negotiation_seconds_count", outcome="failed") is None


def _capped_acceptor(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    limit: int,
    negotiation_timeout: float = 0.0,
) -> WebRTCAcceptor:
    return WebRTCAcceptor(
        sink=FakeSink(),
        config=WebRtcConfig(
            ping_timeout=0.0, max_connections=limit, negotiation_timeout=negotiation_timeout
        ),
        peer_factory=factory_for(fake_peer),
        metrics=WebRtcMetrics(_metrics()),
    )


async def test_a_new_offer_past_the_ceiling_is_refused(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=1)
    acceptor.start_offer(ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1)

    # The first connection fills the single slot, so a second, distinct
    # connection is refused rather than negotiated into a second native peer.
    with pytest.raises(TooManyConnectionsError):
        acceptor.start_offer(ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1)
    assert ConnId(8) not in acceptor._negotiating
    await acceptor._negotiating[ConnId(7)]


async def test_a_reconnect_is_admitted_at_the_ceiling(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=1)
    await _negotiate(acceptor, ConnId(7), SdpOffer("first"), out_av_tracks)

    # A re-offer on the connection already holding the slot is a reconnect, not a
    # new peer, so it passes even with no slot free.
    acceptor.start_offer(ConnId(7), SdpOffer("again"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(7)]
    assert acceptor.take_answer(ConnId(7)) is not None


async def test_a_reconnect_closes_the_replaced_connection_without_a_drain(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """The client being served is the one reconnecting; the new connection
    waits on the old one's close, so it must not wait on a drain."""
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=0)
    await _negotiate(acceptor, ConnId(7), SdpOffer("first"), out_av_tracks)

    acceptor.start_offer(ConnId(7), SdpOffer("again"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(7)]

    assert fake_peer.closed is True
    assert fake_peer.closed_with_drain is False


async def test_a_freed_slot_admits_a_later_connection(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=1)
    await _negotiate(acceptor, ConnId(7), SdpOffer("first"), out_av_tracks)
    fake_peer.fire_connected()
    fake_peer.fire_disconnect()

    # The first connection dropped and freed the slot, so a fresh connection is
    # admitted: the ceiling bounds concurrency, not the session's lifetime total.
    acceptor.start_offer(ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(8)]


async def test_zero_ceiling_disables_the_cap(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=0)
    tasks = []
    for cid in range(7, 20):
        acceptor.start_offer(ConnId(cid), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1)
        tasks.append(acceptor._negotiating[ConnId(cid)])
    await asyncio.gather(*tasks)


# A port_range that names one port, which is the only shape the acceptor
# reserves: the pin a fronting layer needs, and the only one that can collide.
_PINNED = (51820, 51820)


async def test_a_second_connection_pinned_to_a_held_port_is_refused(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """The one bad ``port_range`` the request boundary cannot judge.

    Structurally valid, and in conflict only with what this acceptor is
    currently negotiating. Left to gathering it is an answer poll that times
    out; refused here it names the port.
    """
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]

    with pytest.raises(PortRangeUnavailableError) as refused:
        acceptor.start_offer(
            ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
        )

    assert refused.value.port == 51820
    assert refused.value.held_by == ConnId(7)
    assert ConnId(8) not in acceptor._negotiating


async def test_only_a_single_port_range_is_measured(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """A range with room to choose is not a claim on any port inside it."""
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]

    # A wider range covering the pinned port still has other ports to gather on,
    # so it is admitted rather than measured against the pin.
    acceptor.start_offer(
        ConnId(8),
        SdpOffer("second"),
        out_av_tracks,
        ProtocolVersion.V1,
        port_range=(51810, 51830),
    )
    await acceptor._negotiating[ConnId(8)]

    # And the reverse: the acceptor knows the range a connection gathers in,
    # never which port inside it the agent took, so a pin within it is not a
    # collision it can claim to have found.
    acceptor.start_offer(
        ConnId(9),
        SdpOffer("third"),
        out_av_tracks,
        ProtocolVersion.V1,
        port_range=(51830, 51830),
    )
    await acceptor._negotiating[ConnId(9)]


async def test_a_reconnect_keeps_its_own_pinned_port(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """A re-offer closes its own peer before building the new one."""
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]

    acceptor.start_offer(
        ConnId(7), SdpOffer("again"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]
    assert acceptor.take_answer(ConnId(7)) is not None


async def test_a_reconnect_that_stops_pinning_releases_the_port(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """The new peer gathers where its own range allows, so the old claim is stale."""
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]

    acceptor.start_offer(ConnId(7), SdpOffer("again"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(7)]

    acceptor.start_offer(
        ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(8)]


async def test_a_superseded_offer_releases_the_port_it_pinned(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """An offer cancelled before it built anything leaves no claim behind.

    The superseded offer never reached a connection, so no teardown runs for
    it; the claim is released by the offer that replaced it. Without that, a
    pin abandoned mid-negotiation would hold its port for the process's life.
    """
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    superseded = acceptor._negotiating[ConnId(7)]

    acceptor.start_offer(ConnId(7), SdpOffer("again"), out_av_tracks, ProtocolVersion.V1)
    replacement = acceptor._negotiating[ConnId(7)]
    with pytest.raises(asyncio.CancelledError):
        await superseded
    await replacement

    acceptor.start_offer(
        ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(8)]


async def test_a_dropped_connection_frees_its_pinned_port(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """The reservation lasts as long as the connection, not the session."""
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]
    fake_peer.fire_connected()
    fake_peer.fire_disconnect()

    acceptor.start_offer(
        ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(8)]


async def test_a_failed_negotiation_frees_its_pinned_port(
    fake_peer: FakePeer,
    out_av_tracks: TrackMap,
) -> None:
    """A negotiation that never produced a peer holds no port either."""

    def refuses(*args: object, **kwargs: object) -> WebRtcPeerFactory:
        async def factory(
            conn_id: ConnId,
            offer: SdpOffer,
            tracks: TrackMap,
            config: WebRtcConfig,
            version: ProtocolVersion,
            /,
        ) -> tuple[WebRTCPeer, SdpAnswer]:
            raise RuntimeError("no peer today")

        return factory

    acceptor = _acceptor(FakeSink(), fake_peer, refuses)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]
    assert acceptor._pinned_ports == {}

    acceptor.start_offer(
        ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(8)]


async def test_a_reaped_connection_frees_its_pinned_port(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """A connection reaped for never going live releases its port with its slot."""
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=0, negotiation_timeout=0.05)
    acceptor.start_offer(
        ConnId(7), SdpOffer("first"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(7)]

    _, deadline = acceptor._deadlines[ConnId(7)]
    await deadline

    acceptor.start_offer(
        ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1, port_range=_PINNED
    )
    await acceptor._negotiating[ConnId(8)]


async def test_pre_offer_ice_is_bounded_per_connection(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
) -> None:
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    for i in range(_MAX_PENDING_ICE_PER_CONN + 50):
        await acceptor.add_ice(ConnId(7), IceCandidate(f"cand-{i}", "0", 0))

    # A connection that buffers ICE before ever offering cannot grow the buffer
    # without bound; candidates past the per-connection cap are dropped.
    assert len(acceptor._pending_ice[ConnId(7)]) == _MAX_PENDING_ICE_PER_CONN


async def test_pre_offer_ice_is_bounded_across_connections(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
) -> None:
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    for cid in range(_MAX_PENDING_ICE_CONNS + 50):
        await acceptor.add_ice(ConnId(cid), IceCandidate("cand", "0", 0))

    # Candidates addressed to a flood of connections that never offer cannot grow
    # the set of buffered connections without bound.
    assert len(acceptor._pending_ice) == _MAX_PENDING_ICE_CONNS


async def test_pre_offer_ice_evicts_the_oldest_connection_at_the_bound(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
) -> None:
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for)
    for cid in range(_MAX_PENDING_ICE_CONNS):
        await acceptor.add_ice(ConnId(cid), IceCandidate("cand", "0", 0))

    # A fresh connection at the bound evicts the oldest pre-offer entry rather
    # than being refused, so junk ids that never offer cannot starve it.
    await acceptor.add_ice(ConnId(9999), IceCandidate("late", "0", 0))
    assert len(acceptor._pending_ice) == _MAX_PENDING_ICE_CONNS
    assert ConnId(0) not in acceptor._pending_ice
    assert ConnId(9999) in acceptor._pending_ice


async def test_negotiation_deadline_reaps_a_connection_that_never_goes_live(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=1, negotiation_timeout=0.05)
    answer = await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    assert answer is not None
    assert ConnId(7) in acceptor._conns

    # The connection answered but never fired connected, so the deadline closes
    # it and frees its slot.
    _, deadline = acceptor._deadlines[ConnId(7)]
    await deadline
    assert ConnId(7) not in acceptor._conns
    assert ConnId(7) not in acceptor._deadlines
    assert fake_peer.closed is True

    # The freed slot admits a fresh connection at the single-slot ceiling.
    acceptor.start_offer(ConnId(8), SdpOffer("second"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(8)]


async def test_the_deadline_is_cancelled_when_the_wire_connects(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=1, negotiation_timeout=0.05)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    fake_peer.fire_connected()

    # A connection that reached its live wire keeps its slot; its deadline is
    # cancelled and never reaps it.
    assert ConnId(7) not in acceptor._deadlines
    await asyncio.sleep(0.1)
    assert ConnId(7) in acceptor._live
    assert fake_peer.closed is False
    fake_peer.fire_disconnect()


async def test_a_reconnects_deadline_survives_the_superseded_teardown(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    acceptor = _capped_acceptor(fake_peer, factory_for, limit=1, negotiation_timeout=0.05)
    await _negotiate(acceptor, ConnId(7), SdpOffer("first"), out_av_tracks)

    # Re-offering closes the superseded connection; that teardown runs after the
    # new offer armed its deadline and must not carry it off.
    await _negotiate(acceptor, ConnId(7), SdpOffer("second"), out_av_tracks)
    assert ConnId(7) in acceptor._deadlines

    # The reconnect never goes live either, so its own deadline reaps it and
    # frees the slot — re-offering cannot pin a slot for the process's life.
    _, deadline = acceptor._deadlines[ConnId(7)]
    await deadline
    assert ConnId(7) not in acceptor._conns
    assert ConnId(7) not in acceptor._deadlines
    acceptor.start_offer(ConnId(8), SdpOffer("third"), out_av_tracks, ProtocolVersion.V1)
    await acceptor._negotiating[ConnId(8)]


async def test_a_failed_negotiation_leaves_no_deadline_behind(
    fake_peer: FakePeer,
    out_av_tracks: TrackMap,
) -> None:
    def refuses(*args: object, **kwargs: object) -> WebRtcPeerFactory:
        async def factory(
            conn_id: ConnId,
            offer: SdpOffer,
            tracks: TrackMap,
            config: WebRtcConfig,
            version: ProtocolVersion,
            /,
        ) -> tuple[WebRTCPeer, SdpAnswer]:
            raise RuntimeError("no peer today")

        return factory

    acceptor = _capped_acceptor(fake_peer, refuses, limit=1, negotiation_timeout=0.05)
    for attempt in range(5):
        acceptor.start_offer(
            ConnId(100 + attempt), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1
        )
        await acceptor._negotiating[ConnId(100 + attempt)]

    # A failed negotiation reaps its own offer, so its deadline is torn down
    # with it: repeated failing offers on distinct ids cannot grow the map.
    assert acceptor._deadlines == {}
    assert acceptor._offered_at == {}


async def test_a_negotiated_connection_seeds_a_child_for_each_of_its_tracks(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)

    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)

    # The tracks are seeded from the offer's own map, so a track that carries
    # nothing reads zero instead of being absent from the scrape.
    assert _sample(metrics, "runtime_webrtc_packets_sent_total", track="main_video") == 0.0
    assert _sample(metrics, "runtime_webrtc_packets_sent_total", track="main_audio") == 0.0
    assert _sample(metrics, "runtime_webrtc_packets_received_total", track="webcam") == 0.0
    assert _sample(metrics, "runtime_webrtc_jitter_seconds_count", track="webcam") == 0.0
    # Loss is seeded per direction, since one instrument carries both.
    assert (
        _sample(metrics, "runtime_webrtc_packets_lost_total", track="main_video", direction="out")
        == 0.0
    )
    assert (
        _sample(metrics, "runtime_webrtc_packets_lost_total", track="webcam", direction="in") == 0.0
    )


class _OpenedSink(FakeSink):
    """A sink that keeps the connection itself, so a test can close it."""

    def __init__(self) -> None:
        super().__init__()
        self.connections: list[Connection] = []

    def connection_opened(self, conn: Connection) -> bool:
        self.connections.append(conn)
        return super().connection_opened(conn)


async def test_the_samples_of_a_live_wire_reach_the_registry(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebRTCConnection, "_STATS_INTERVAL_SECONDS", 0.01)
    peer = FakePeer(
        stats=PeerStats(
            rtt_seconds=0.25,
            available_outgoing_bitrate_bps=2_400_000.0,
            tracks=(
                TrackStat(
                    name="main_video",
                    direction=TrackDirection.OUT,
                    packets_sent=900,
                    packets_lost=11,
                    bytes_sent=240_000,
                    frames_sent=58,
                ),
                TrackStat(
                    name="webcam",
                    direction=TrackDirection.IN,
                    packets_received=300,
                    packets_lost=4,
                    jitter=0.008,
                ),
            ),
            media=OutboundMediaHealth(dropped_bundles=2),
        )
    )
    metrics = _metrics()
    sink = _OpenedSink()
    acceptor = _acceptor(sink, peer, factory_for, metrics)

    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    peer.fire_connected()
    await asyncio.sleep(0.05)
    # The pacer runs a thread of its own that only closing the connection stops.
    for conn in sink.connections:
        await conn.close()

    rtt_samples = _sample(metrics, "runtime_webrtc_rtt_seconds_count")
    jitter_samples = _sample(metrics, "runtime_webrtc_jitter_seconds_count", track="webcam")
    assert rtt_samples is not None
    assert rtt_samples >= 1.0
    assert jitter_samples is not None
    assert jitter_samples >= 1.0
    bandwidth_samples = _sample(metrics, "runtime_webrtc_bandwidth_estimate_bytes_per_second_count")
    assert bandwidth_samples is not None
    assert bandwidth_samples >= 1.0
    # However many samples the loop took, the peer's totals were differenced
    # rather than added up again on each one.
    assert _sample(metrics, "runtime_webrtc_packets_sent_total", track="main_video") == 900.0
    assert _sample(metrics, "runtime_webrtc_bytes_sent_total", track="main_video") == 240_000.0
    assert _sample(metrics, "runtime_webrtc_frames_sent_total", track="main_video") == 58.0
    assert (
        _sample(metrics, "runtime_webrtc_packets_lost_total", track="main_video", direction="out")
        == 11.0
    )
    assert (
        _sample(metrics, "runtime_webrtc_packets_lost_total", track="webcam", direction="in") == 4.0
    )
    assert _sample(metrics, "runtime_media_dropped_bundles_total") == 2.0
    # The pacer's own discards replace whatever the peer reported for frames, and
    # this pacer dropped none.
    assert _sample(metrics, "runtime_media_dropped_frames_total") == 0.0


async def test_reoffers_with_unknown_track_names_keep_metrics_bounded(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
) -> None:
    metrics = _metrics()
    acceptor = _acceptor(FakeSink(), fake_peer, factory_for, metrics)
    counts = []
    try:
        for index in range(10):
            tracks = TrackMap.from_client(
                [{"mid": "0", "name": f"client_{index}", "kind": "video", "direction": "recvonly"}]
            )
            assert await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), tracks) is not None
            counts.append(sum(len(metric.samples) for metric in metrics.registry.collect()))
        assert len(set(counts)) == 1
        assert _sample(metrics, "runtime_webrtc_packets_sent_total", track="unknown") == 0
        assert _sample(metrics, "runtime_webrtc_packets_sent_total", track="client_0") is None
    finally:
        for conn in tuple(acceptor._conns.values()):
            await conn.close()


# ── A peer that fails before it connects, end to end ─────────────────────────


class _OpenChannel:
    """A data channel already open, as the peer sees one handed over by libwebrtc."""

    def __init__(self, label: str) -> None:
        self._label = label

    def label(self) -> str:
        return self._label

    def state(self) -> Any:
        return rw.DataChannelState.Open

    def is_chunked(self) -> bool:
        return False

    def on_message(self, callback: Callable[[bytes, bool], None]) -> None:
        pass

    def on_state_change(self, callback: Callable[[Any], None]) -> None:
        pass


def _real_peer_acceptor(
    sink: FakeSink, peers: list[WebRTCPeer], negotiation_timeout: float
) -> WebRTCAcceptor:
    """An acceptor whose factory builds real, unnegotiated peers driven by the test."""

    async def factory(
        conn_id: int,
        offer: SdpOffer,
        tracks: TrackMap,
        config: WebRtcConfig,
        version: ProtocolVersion,
    ) -> tuple[WebRTCPeer, SdpAnswer]:
        peer = WebRTCPeer()
        peer.protocol_version = version
        peer._config = config
        peer._track_map = tracks
        peer._loop = asyncio.get_running_loop()
        peers.append(peer)
        return peer, SdpAnswer("answer-sdp")

    return WebRTCAcceptor(
        sink=sink,
        config=WebRtcConfig(
            ping_timeout=0.0, max_connections=1, negotiation_timeout=negotiation_timeout
        ),
        peer_factory=factory,
        metrics=WebRtcMetrics(_metrics()),
    )


def _connect(peer: WebRTCPeer) -> None:
    peer._on_connection_state_change(rw.PeerConnectionState.Connecting)
    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_data_channel(cast(Any, _OpenChannel("control")))
    peer._on_data_channel(cast(Any, _OpenChannel("data")))


async def _settle() -> None:
    await asyncio.sleep(0.01)


async def _close_every_connection(acceptor: WebRTCAcceptor) -> None:
    for conn in list(acceptor._conns.values()):
        await conn.close()
    for _, task in list(acceptor._deadlines.values()):
        task.cancel()
    for task in list(acceptor._negotiating.values()):
        task.cancel()
    if acceptor._retiring:
        await asyncio.wait(set(acceptor._retiring))


async def test_a_connection_that_fails_before_connecting_and_recovers_opens(
    out_av_tracks: TrackMap,
) -> None:
    """A dead candidate pair failing first must not cost the connection its live pair."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        (peer,) = peers

        peer._on_connection_state_change(rw.PeerConnectionState.Connecting)
        peer._on_connection_state_change(rw.PeerConnectionState.Failed)
        await _settle()
        assert ConnId(7) in acceptor._conns
        assert sink.closed == []

        _connect(peer)
        await _settle()

        assert sink.opened == [ConnId(7)]
        assert sink.closed == []
        assert ConnId(7) in acceptor._live
        assert ConnId(7) not in acceptor._deadlines
    finally:
        await _close_every_connection(acceptor)


async def test_a_reconnect_that_fails_before_connecting_and_recovers_opens(
    out_av_tracks: TrackMap,
) -> None:
    """The reconnect case: a re-offer on the same id replaces a live connection."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        _connect(peers[0])
        await _settle()
        assert sink.opened == [ConnId(7)]

        await _negotiate(acceptor, ConnId(7), SdpOffer("re-offer"), out_av_tracks)
        old, new = peers
        assert old._stop_event.is_set()
        new._on_connection_state_change(rw.PeerConnectionState.Failed)
        await _settle()
        assert acceptor._conns[ConnId(7)]._peer is new
        _connect(new)
        await _settle()

        assert sink.opened == [ConnId(7), ConnId(7)]
        assert ConnId(7) in acceptor._live
    finally:
        await _close_every_connection(acceptor)


async def test_a_connection_that_fails_before_connecting_and_never_recovers_is_reaped(
    out_av_tracks: TrackMap,
) -> None:
    """The negotiation deadline frees the slot, as for a connection stuck checking."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=0.2)
    try:
        acceptor.start_offer(ConnId(7), SdpOffer("offer"), out_av_tracks, ProtocolVersion.V1)
        # Taken before anything yields, so a slow runner reaping early cannot
        # leave the entry gone by the time the test reads it.
        _, deadline = acceptor._deadlines[ConnId(7)]
        await acceptor._negotiating[ConnId(7)]
        (peer,) = peers

        peer._on_connection_state_change(rw.PeerConnectionState.Failed)
        await deadline

        assert ConnId(7) not in acceptor._conns
        assert peer._stop_event.is_set()
        assert sink.opened == []
        assert sink.closed == []
        # The freed slot admits a fresh connection at the single-slot ceiling.
        assert await _negotiate(acceptor, ConnId(8), SdpOffer("second"), out_av_tracks) is not None
    finally:
        await _close_every_connection(acceptor)


async def test_a_connection_that_fails_before_connecting_waits_for_the_deadline(
    out_av_tracks: TrackMap,
) -> None:
    """Until the deadline passes, an early failure leaves the connection in place."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        (peer,) = peers

        peer._on_connection_state_change(rw.PeerConnectionState.Failed)
        await _settle()

        assert ConnId(7) in acceptor._conns
        assert ConnId(7) in acceptor._deadlines
        assert not peer._stop_event.is_set()
    finally:
        await _close_every_connection(acceptor)


async def test_without_a_deadline_a_connection_that_fails_before_connecting_closes_at_once(
    out_av_tracks: TrackMap,
) -> None:
    """With the deadline off nothing else would reap it, so it goes as soon as it fails."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=0.0)
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        (peer,) = peers

        peer._on_connection_state_change(rw.PeerConnectionState.Failed)
        await _settle()

        assert ConnId(7) not in acceptor._conns
        assert peer._stop_event.is_set()
    finally:
        await _close_every_connection(acceptor)


async def test_a_live_connection_that_fails_closes_at_once(out_av_tracks: TrackMap) -> None:
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        (peer,) = peers
        _connect(peer)
        await _settle()

        peer._on_connection_state_change(rw.PeerConnectionState.Failed)
        await _settle()

        assert sink.closed == [ConnId(7)]
        assert ConnId(7) not in acceptor._conns
    finally:
        await _close_every_connection(acceptor)


# ── Reconnects whose new wire never opens ────────────────────────────────────


async def _reconnect(acceptor: WebRTCAcceptor, peers: list[WebRTCPeer], tracks: TrackMap) -> None:
    """Open connection 7, then re-offer on it and leave the new wire negotiating."""
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), tracks)
    _connect(peers[-1])
    await _settle()
    await _negotiate(acceptor, ConnId(7), SdpOffer("re-offer"), tracks)


async def test_a_reconnect_lost_before_it_connects_reports_the_connection_closed(
    out_av_tracks: TrackMap,
) -> None:
    """The sink holds the connection open across the re-offer, so it must hear the loss."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _reconnect(acceptor, peers, out_av_tracks)
        assert sink.closed == []

        peers[-1]._on_connection_state_change(rw.PeerConnectionState.Closed)
        await _settle()

        assert sink.opened == [ConnId(7)]
        assert sink.closed == [ConnId(7)]
        assert acceptor._replaced == set()
        assert ConnId(7) not in acceptor._conns
    finally:
        await _close_every_connection(acceptor)


async def test_a_reconnect_reaped_by_the_deadline_reports_the_connection_closed(
    out_av_tracks: TrackMap,
) -> None:
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=0.2)
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        _connect(peers[0])
        await _settle()
        acceptor.start_offer(ConnId(7), SdpOffer("re-offer"), out_av_tracks, ProtocolVersion.V1)
        _, deadline = acceptor._deadlines[ConnId(7)]
        await acceptor._negotiating[ConnId(7)]

        await deadline

        assert sink.closed == [ConnId(7)]
        assert acceptor._replaced == set()
        assert ConnId(7) not in acceptor._conns
    finally:
        await _close_every_connection(acceptor)


@pytest.mark.parametrize("outcome", ["raises", "stalls"])
async def test_a_reconnect_that_builds_no_peer_reports_the_connection_closed(
    outcome: str,
    out_av_tracks: TrackMap,
) -> None:
    """The old wire is gone by then, whether the negotiation fails or outlasts its deadline."""
    sink = FakeSink()
    first = FakePeer()
    offers = 0

    async def factory(
        conn_id: ConnId,
        offer: SdpOffer,
        tracks: TrackMap,
        config: WebRtcConfig,
        version: ProtocolVersion,
        /,
    ) -> tuple[FakePeer, SdpAnswer]:
        nonlocal offers
        offers += 1
        if offers == 1:
            return first, SdpAnswer("answer-sdp")
        if outcome == "raises":
            raise RuntimeError("no peer today")
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    acceptor = WebRTCAcceptor(
        sink=sink,
        config=WebRtcConfig(ping_timeout=0.0, negotiation_timeout=0.2),
        peer_factory=cast(WebRtcPeerFactory, factory),
        metrics=WebRtcMetrics(_metrics()),
    )
    try:
        await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
        first.fire_connected()

        acceptor.start_offer(ConnId(7), SdpOffer("re-offer"), out_av_tracks, ProtocolVersion.V1)
        await asyncio.wait({acceptor._negotiating[ConnId(7)]})
        await _settle()

        assert sink.closed == [ConnId(7)]
        assert acceptor._replaced == set()
        assert acceptor._offered_at == {}
    finally:
        await _close_every_connection(acceptor)


async def test_superseded_reconnects_report_the_connection_closed_once(
    out_av_tracks: TrackMap,
) -> None:
    """A second re-offer still owes the sink the close of the wire the first one replaced."""
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _reconnect(acceptor, peers, out_av_tracks)
        await _negotiate(acceptor, ConnId(7), SdpOffer("re-offer again"), out_av_tracks)
        await _settle()
        # The first re-offer ended without a wire, but the client is still
        # reconnecting on the second.
        assert sink.closed == []

        peers[-1]._on_connection_state_change(rw.PeerConnectionState.Closed)
        await _settle()

        assert sink.closed == [ConnId(7)]
        assert acceptor._replaced == set()
    finally:
        await _close_every_connection(acceptor)


async def test_a_reconnect_that_opens_reports_no_close(out_av_tracks: TrackMap) -> None:
    sink = FakeSink()
    peers: list[WebRTCPeer] = []
    acceptor = _real_peer_acceptor(sink, peers, negotiation_timeout=5.0)
    try:
        await _reconnect(acceptor, peers, out_av_tracks)
        _connect(peers[-1])
        await _settle()

        assert sink.opened == [ConnId(7), ConnId(7)]
        assert sink.closed == []
        assert acceptor._replaced == set()

        peers[-1]._on_connection_state_change(rw.PeerConnectionState.Failed)
        await _settle()

        assert sink.closed == [ConnId(7)]
    finally:
        await _close_every_connection(acceptor)


# ── Connections still negotiating when their session ends ────────────────────


class _Epoch:
    """The session number a runner reports, advanced by the test."""

    def __init__(self) -> None:
        self.current = 1

    def __call__(self) -> int:
        return self.current


class _SlowClosePeer(FakePeer):
    """A peer whose close waits until the test lets it finish, as a native close can."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.close_started = asyncio.Event()

    async def close(self, *, drain: bool = True) -> None:
        self.close_started.set()
        await self.release.wait()
        await super().close(drain=drain)


class _FailingClosePeer(FakePeer):
    async def close(self, *, drain: bool = True) -> None:
        raise RuntimeError("the native close failed")


def _session_acceptor(
    sink: FakeSink,
    peers: list[FakePeer],
    epoch: _Epoch | None,
    *,
    limit: int = 1,
    make_peer: Callable[[], FakePeer] = FakePeer,
    built: list[ConnId] | None = None,
    hold: dict[ConnId, asyncio.Event] | None = None,
) -> WebRTCAcceptor:
    """An acceptor that builds a fresh fake peer per offer, under a session number.

    *built* records each connection id as its peer is built, and *hold* blocks
    the build for an id until its event is set, so a test can catch a
    negotiation in flight.
    """

    async def factory(
        conn_id: ConnId,
        offer: SdpOffer,
        tracks: TrackMap,
        config: WebRtcConfig,
        version: ProtocolVersion,
        /,
    ) -> tuple[FakePeer, SdpAnswer]:
        if hold is not None and conn_id in hold:
            await hold[conn_id].wait()
        if built is not None:
            built.append(conn_id)
        # Only the first connection's peer takes *make_peer*: it is the one
        # left behind by the ended session.
        peer = make_peer() if not peers else FakePeer()
        peer.last_config = config
        peers.append(peer)
        return peer, SdpAnswer(f"answer-{conn_id}")

    return WebRTCAcceptor(
        sink=sink,
        config=WebRtcConfig(ping_timeout=0.0, max_connections=limit, negotiation_timeout=30.0),
        peer_factory=cast(WebRtcPeerFactory, factory),
        metrics=WebRtcMetrics(_metrics()),
        session_epoch=epoch,
    )


def _offer(
    acceptor: WebRTCAcceptor,
    conn_id: int,
    tracks: TrackMap,
    port_range: tuple[int, int] | None = _PINNED,
) -> asyncio.Task[None]:
    acceptor.start_offer(
        ConnId(conn_id), SdpOffer("offer"), tracks, ProtocolVersion.V1, port_range=port_range
    )
    return acceptor._negotiating[ConnId(conn_id)]


async def test_a_connection_left_negotiating_frees_its_slot_and_port_for_the_next_session(
    out_av_tracks: TrackMap,
) -> None:
    """The next session's first offer gets the slot and the pinned port at once.

    Held until its 30-second deadline, the answered connection of the ended
    session would refuse the new offer for the port, or at the ceiling.
    """
    sink = FakeSink()
    peers: list[FakePeer] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(sink, peers, epoch, limit=1)
    try:
        await _offer(acceptor, 7, out_av_tracks)
        assert acceptor.take_answer(ConnId(7)) is not None
        (old,) = peers

        epoch.current = 2
        await _offer(acceptor, 8, out_av_tracks)

        assert old.closed is True
        assert old.closed_with_drain is False
        assert acceptor.take_answer(ConnId(8)) is not None
        assert set(acceptor._conns) == {ConnId(8)}
        assert set(acceptor._deadlines) == {ConnId(8)}
        assert set(acceptor._offered_at) == {ConnId(8)}
        assert set(acceptor._offer_epochs) == {ConnId(8)}
        assert {cid for cid, (_, port) in acceptor._pinned_ports.items()} == {ConnId(8)}
        assert acceptor._retiring == set()
        # The ended session's connection never opened, so it is not reported.
        assert sink.opened == []
        assert sink.closed == []
    finally:
        await _close_every_connection(acceptor)


async def test_without_a_session_number_a_left_connection_still_holds_its_slot(
    out_av_tracks: TrackMap,
) -> None:
    """An acceptor built without ``session_epoch`` keeps the deadline as the only reaper."""
    peers: list[FakePeer] = []
    acceptor = _session_acceptor(FakeSink(), peers, None, limit=1)
    try:
        await _offer(acceptor, 7, out_av_tracks, port_range=None)
        with pytest.raises(TooManyConnectionsError):
            _offer(acceptor, 8, out_av_tracks, port_range=None)
        assert peers[0].closed is False
    finally:
        await _close_every_connection(acceptor)


async def test_offers_within_one_session_leave_each_other_negotiating(
    out_av_tracks: TrackMap,
) -> None:
    peers: list[FakePeer] = []
    acceptor = _session_acceptor(FakeSink(), peers, _Epoch(), limit=0)
    try:
        await _offer(acceptor, 7, out_av_tracks, port_range=None)
        await _offer(acceptor, 8, out_av_tracks, port_range=None)

        assert [peer.closed for peer in peers] == [False, False]
        assert set(acceptor._conns) == {ConnId(7), ConnId(8)}
    finally:
        await _close_every_connection(acceptor)


async def test_a_negotiation_in_flight_when_its_session_ends_is_cancelled(
    out_av_tracks: TrackMap,
) -> None:
    """An offer whose answer was never produced is cancelled, and its claims go with it."""
    peers: list[FakePeer] = []
    built: list[ConnId] = []
    stuck = asyncio.Event()
    epoch = _Epoch()
    acceptor = _session_acceptor(
        FakeSink(), peers, epoch, limit=1, built=built, hold={ConnId(7): stuck}
    )
    try:
        in_flight = _offer(acceptor, 7, out_av_tracks)
        await asyncio.sleep(0)
        assert not in_flight.done()

        epoch.current = 2
        replacement = _offer(acceptor, 8, out_av_tracks)
        await replacement

        assert in_flight.cancelled()
        assert built == [ConnId(8)]
        assert acceptor.take_answer(ConnId(8)) is not None
        assert set(acceptor._negotiating) == set()
        assert set(acceptor._conns) == {ConnId(8)}
        assert set(acceptor._pinned_ports) == {ConnId(8)}
    finally:
        await _close_every_connection(acceptor)


async def test_the_next_session_builds_its_peer_only_once_the_left_one_has_closed(
    out_av_tracks: TrackMap,
) -> None:
    """The pinned port is bound by the old peer until its close returns."""
    peers: list[FakePeer] = []
    built: list[ConnId] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(FakeSink(), peers, epoch, make_peer=_SlowClosePeer, built=built)
    try:
        await _offer(acceptor, 7, out_av_tracks)
        old = cast(_SlowClosePeer, peers[0])

        epoch.current = 2
        waiting = _offer(acceptor, 8, out_av_tracks)
        await old.close_started.wait()
        await _settle()
        assert built == [ConnId(7)]
        assert not waiting.done()

        old.release.set()
        await waiting

        assert built == [ConnId(7), ConnId(8)]
        assert old.closed is True
        assert acceptor.take_answer(ConnId(8)) is not None
    finally:
        cast(_SlowClosePeer, peers[0]).release.set()
        await _close_every_connection(acceptor)


async def test_superseding_a_waiting_offer_does_not_cancel_the_left_connections_close(
    out_av_tracks: TrackMap,
) -> None:
    peers: list[FakePeer] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(FakeSink(), peers, epoch, limit=0, make_peer=_SlowClosePeer)
    try:
        await _offer(acceptor, 7, out_av_tracks)
        old = cast(_SlowClosePeer, peers[0])

        epoch.current = 2
        waiting = _offer(acceptor, 8, out_av_tracks)
        await old.close_started.wait()
        replacement = _offer(acceptor, 8, out_av_tracks)
        with pytest.raises(asyncio.CancelledError):
            await waiting

        old.release.set()
        await replacement

        assert old.closed is True
        assert acceptor.take_answer(ConnId(8)) is not None
    finally:
        cast(_SlowClosePeer, peers[0]).release.set()
        await _close_every_connection(acceptor)


async def test_a_left_connection_that_fails_to_close_does_not_block_the_next_session(
    out_av_tracks: TrackMap, caplog: pytest.LogCaptureFixture
) -> None:
    peers: list[FakePeer] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(FakeSink(), peers, epoch, make_peer=_FailingClosePeer)
    try:
        await _offer(acceptor, 7, out_av_tracks)

        epoch.current = 2
        with caplog.at_level(logging.WARNING):
            await _offer(acceptor, 8, out_av_tracks)

        assert acceptor.take_answer(ConnId(8)) is not None
        assert acceptor._retiring == set()
        assert any("error closing WebRTC peer" in r.getMessage() for r in caplog.records)
    finally:
        await _close_every_connection(acceptor)


async def test_a_left_connection_that_connects_late_reaches_nothing(
    out_av_tracks: TrackMap,
) -> None:
    """Its wire came up after it was retired: it must not open, nor clear the new offer."""
    sink = FakeSink()
    peers: list[FakePeer] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(sink, peers, epoch, limit=0)
    try:
        await _offer(acceptor, 7, out_av_tracks)
        old = peers[0]

        epoch.current = 2
        await _offer(acceptor, 7, out_av_tracks)
        new = peers[1]

        old.fire_connected()
        old.fire_disconnect()

        assert sink.opened == []
        assert sink.closed == []
        assert acceptor._conns[ConnId(7)]._peer is new
        assert ConnId(7) in acceptor._deadlines
        assert ConnId(7) in acceptor._offered_at
        assert ConnId(7) in acceptor._pinned_ports

        new.fire_connected()
        assert sink.opened == [ConnId(7)]
    finally:
        await _close_every_connection(acceptor)


async def test_a_live_connection_of_the_ended_session_is_left_to_the_runner(
    out_av_tracks: TrackMap,
) -> None:
    """The runner's teardown closes the connections that went live; the acceptor does not."""
    sink = FakeSink()
    peers: list[FakePeer] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(sink, peers, epoch, limit=0)
    try:
        await _offer(acceptor, 7, out_av_tracks, port_range=None)
        peers[0].fire_connected()
        assert ConnId(7) in acceptor._live

        epoch.current = 2
        await _offer(acceptor, 8, out_av_tracks, port_range=None)

        assert peers[0].closed is False
        assert ConnId(7) in acceptor._conns
        assert ConnId(7) in acceptor._live
    finally:
        await _close_every_connection(acceptor)


async def test_a_reconnect_left_by_an_ended_session_reports_nothing_to_the_next(
    out_av_tracks: TrackMap,
) -> None:
    """The next session can offer on the same id, and never had the old connection open."""
    sink = FakeSink()
    peers: list[FakePeer] = []
    epoch = _Epoch()
    acceptor = _session_acceptor(sink, peers, epoch)
    await _negotiate(acceptor, ConnId(7), SdpOffer("offer"), out_av_tracks)
    peers[-1].fire_connected()
    await _negotiate(acceptor, ConnId(7), SdpOffer("re-offer"), out_av_tracks)

    epoch.current = 2
    await _negotiate(acceptor, ConnId(7), SdpOffer("next session"), out_av_tracks)
    peers[-1].fire_disconnect()

    assert sink.opened == [ConnId(7)]
    assert sink.closed == []
    assert acceptor._replaced == set()
