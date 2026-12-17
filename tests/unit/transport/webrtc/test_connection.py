import asyncio
import logging
from collections.abc import Callable

import numpy as np
import pytest
import reactor_webrtc as rw
from conftest import FakePeer

from reactor_runtime.core import (
    ClientStatsBatch,
    Connection,
    ConnectionOrigin,
    ConnectionOriginSource,
    ConnId,
    DecodedStep,
    InputFrame,
    MediaBundle,
    MediaChunk,
    TransportStatsSource,
)
from reactor_runtime.core.values import TrackData, TrackDirection, TrackInfo, TrackKind
from reactor_runtime.protocol import Channel, ProtocolVersion
from reactor_runtime.protocol.v1.codec import V1Codec
from reactor_runtime.transport.webrtc import (
    OutboundMediaHealth,
    PeerStats,
    SdpOffer,
    TrackMap,
    TrackStat,
    WebRtcConfig,
    WebRTCConnection,
    WebRtcPeerFactory,
)
from reactor_runtime.transport.webrtc.signaling import IceCandidate
from reactor_wire.v1 import control_pb2, data_pb2, platform_pb2, step_pb2

_VIDEO_CAPABILITIES = rw.VideoCodecs().capabilities()
requires_h264 = pytest.mark.skipif(
    not (
        _VIDEO_CAPABILITIES.can_encode(rw.VideoCodec.H264)
        and _VIDEO_CAPABILITIES.can_decode(rw.VideoCodec.H264)
    ),
    reason="no H.264 backend on this platform",
)


async def _connect(
    peer: FakePeer,
    factory: WebRtcPeerFactory,
    tracks: TrackMap,
    *,
    ping_timeout: float = 0.0,
    video_inputs: tuple[str, ...] = (),
) -> WebRTCConnection:
    conn, _ = await WebRTCConnection.create(
        ConnId(1),
        SdpOffer("offer"),
        tracks,
        WebRtcConfig(ping_timeout=ping_timeout),
        ProtocolVersion.V1,
        peer_factory=factory,
        video_inputs=video_inputs,
    )
    return conn


def _idr() -> bytes:
    """One 32x32 H.264 keyframe."""
    encoder = rw.VideoCodecs().encoder(rw.VideoCodec.H264, 32, 32)
    encoded = encoder.encode(np.full((32, 32, 3), 90, dtype=np.uint8))
    assert encoded is not None
    return encoded.data


def _h264_step(request_id: str, track: str, data: bytes) -> bytes:
    frame = step_pb2.Frame(
        encoding=step_pb2.FRAME_ENCODING_H264, dtype="uint8", shape=[32, 32, 3], data=data
    )
    _, payload = V1Codec().encode(
        data_pb2.DataClientMessage(
            request_id=request_id,
            request_step=step_pb2.RequestStep(
                media_input=[step_pb2.TrackFrames(track=track, frames=[frame])]
            ),
        )
    )
    return payload


async def test_create_returns_answer_and_capabilities(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn, answer = await WebRTCConnection.create(
        ConnId(9),
        SdpOffer("offer"),
        out_av_tracks,
        WebRtcConfig(),
        ProtocolVersion.V1,
        peer_factory=factory_for(fake_peer),
    )
    assert answer.sdp == "answer-sdp"
    assert conn.id == ConnId(9)
    assert conn.capabilities.carries_video is True
    assert conn.capabilities.carries_audio is True
    assert conn.protocol_version is ProtocolVersion.V1


async def test_data_only_tracks_carry_no_media(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
) -> None:
    inbound_only = TrackMap.from_client(
        [{"mid": "0", "name": "webcam", "kind": "video", "direction": "sendonly"}]
    )
    conn = await _connect(fake_peer, factory_for(fake_peer), inbound_only)
    assert conn.capabilities.carries_video is False
    assert conn.capabilities.carries_audio is False


async def test_is_a_connection(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    assert isinstance(conn, Connection)
    # Its transport samples the wire, so the runner can read what it measured.
    assert isinstance(conn, TransportStatsSource)
    # Its journal entries name the transport it comes from.
    assert isinstance(conn, ConnectionOriginSource)
    assert conn.origin == ConnectionOrigin(transport="webrtc")


async def test_outbound_commands_delegate_to_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    conn.send_message(b"payload")
    conn.send_message(b"mode")
    conn.resume_track("main_video")
    conn.pause_track("main_video")
    await conn.add_ice(IceCandidate("cand", "0", 0))
    assert fake_peer.messages == [b"payload", b"mode"]
    assert fake_peer.resumed == ["main_video"]
    assert fake_peer.paused == ["main_video"]
    assert fake_peer.ice == [IceCandidate("cand", "0", 0)]


async def test_step_results_and_the_negotiated_size_come_from_the_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    fake_peer.max_message_size = 1234
    fake_peer.message_chunking = False

    assert await conn.send_step_result(b"result") is True

    assert fake_peer.messages == [b"result"]
    assert conn.max_message_size == 1234
    assert conn.message_chunking is False


async def test_each_tracks_step_frame_encoding_comes_from_the_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    fake_peer.step_frame_encodings = {
        "main_video": step_pb2.FRAME_ENCODING_H264,
        "main_audio": step_pb2.FRAME_ENCODING_RAW,
    }

    assert conn.step_frame_encodings == {
        "main_video": step_pb2.FRAME_ENCODING_H264,
        "main_audio": step_pb2.FRAME_ENCODING_RAW,
    }


def _video_chunk(fps: float = 200.0) -> MediaChunk:
    info = TrackInfo(name="main_video", kind=TrackKind.VIDEO)
    data = np.zeros((4, 4, 3), dtype=np.uint8)
    bundle = MediaBundle(tracks={"main_video": TrackData(info=info, data=data)})
    return MediaChunk(bundle=bundle, fps=fps, n_frames=1)


async def test_send_media_paces_a_chunk_to_the_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    # The pacer runs only once the wire is connected; before then a submitted
    # chunk waits without reaching the peer.
    conn.send_media(_video_chunk())
    assert fake_peer.sent_media == []

    fake_peer.fire_connected()
    conn.send_media(_video_chunk())
    await asyncio.sleep(0.1)
    await conn.close()

    assert len(fake_peer.sent_media) >= 1
    delivered = fake_peer.sent_media[0]
    assert delivered.tracks["main_video"].data.shape == (4, 4, 3)


async def test_playout_operations_reach_the_pacer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    conn.set_media_rate(50.0)
    assert conn._pacer._interval == 1.0 / 50.0
    conn.set_media_depth(3)
    assert conn._pacer._depth == 3
    conn.send_media(_video_chunk())
    conn.flush_media()
    assert conn._pacer._queue.qsize() == 0
    # The peer drops what it holds for the wire on the same flush.
    assert fake_peer.flushes == 1
    await conn.close()


async def test_a_hold_flush_keeps_the_last_frame_and_still_flushes_the_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    conn.send_media(_video_chunk())

    conn.flush_media(hold=True)

    assert conn._pacer._queue.qsize() == 0
    # A hold sends nothing, the start-of-connection black included.
    assert conn._pacer._boundary_black_pending is False
    assert fake_peer.flushes == 1
    await conn.close()


async def test_a_flush_of_some_tracks_reaches_the_pacer_and_the_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    flushed: list[frozenset[str] | None] = []
    original = conn._pacer.flush

    def recording_flush(*, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        flushed.append(tracks)
        original(hold=hold, tracks=tracks)

    setattr(conn._pacer, "flush", recording_flush)  # noqa: B010  # a recording stand-in

    conn.flush_media(hold=True, tracks=frozenset({"main_audio"}))

    assert flushed == [frozenset({"main_audio"})]
    assert fake_peer.flushed_tracks == [frozenset({"main_audio"})]
    await conn.close()


async def test_send_media_stops_pacing_after_close(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    fake_peer.fire_connected()
    await conn.close()
    fake_peer.sent_media.clear()
    conn.send_media(_video_chunk())
    await asyncio.sleep(0.05)
    assert fake_peer.sent_media == []


async def test_inbound_message_and_media_forwarded(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    messages: list[tuple[bytes, ProtocolVersion, Channel]] = []
    media: list[tuple[str, InputFrame]] = []
    conn.on_message(lambda payload, version, channel: messages.append((payload, version, channel)))
    conn.on_media(lambda track, frame: media.append((track, frame)))

    frame = InputFrame(np.zeros((1, 1, 3), dtype=np.uint8))
    fake_peer.fire_message(b"hello")
    fake_peer.fire_message(b"notice", Channel.CONTROL)
    fake_peer.fire_media("webcam", frame)

    assert messages == [
        (b"hello", ProtocolVersion.V1, Channel.DATA),
        (b"notice", ProtocolVersion.V1, Channel.CONTROL),
    ]
    assert media == [("webcam", frame)]


async def test_a_client_stats_frame_goes_to_on_client_stats_not_on_message(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    fake_peer.protocol_version = ProtocolVersion.V1
    messages: list[bytes] = []
    batches: list[ClientStatsBatch] = []
    conn.on_message(lambda payload, version, channel: messages.append(payload))
    conn.on_client_stats(batches.append)

    _, stats = V1Codec().encode(
        control_pb2.ControlClientMessage(
            client_stats=platform_pb2.ClientStats(
                track_stats=[platform_pb2.ClientTrackStat(track_name="main_video")]
            )
        )
    )
    _, ping = V1Codec().encode(control_pb2.ControlClientMessage(ping=platform_pb2.Ping()))
    fake_peer.fire_message(stats, Channel.CONTROL)
    fake_peer.fire_message(ping, Channel.CONTROL)

    assert [stat.track_name for batch in batches for stat in batch.track_stats] == ["main_video"]
    assert messages == [ping]


@requires_h264
async def test_an_encoded_step_reaches_on_decoded_step_or_is_refused_to_the_client(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(
        fake_peer, factory_for(fake_peer), out_av_tracks, video_inputs=("webcam",)
    )
    fake_peer.protocol_version = ProtocolVersion.V1
    messages: list[bytes] = []
    steps: list[DecodedStep] = []
    conn.on_message(lambda payload, version, channel: messages.append(payload))
    conn.on_decoded_step(lambda step, version: steps.append(step))

    sent = _h264_step("data_1", "webcam", _idr())
    fake_peer.fire_message(sent)
    fake_peer.fire_message(_h264_step("data_2", "webcam", b"\x00\x00\x01\x41 not an idr"))
    # A hardware decoder can take seconds to give up on a frame it cannot decode.
    for _ in range(1000):
        if len(steps) == 1 and len(fake_peer.messages) == 1:
            break
        await asyncio.sleep(0.01)

    assert messages == []
    (delivered,) = steps
    assert delivered.payload == sent
    assert list(delivered.pictures) == [(0, 0)]
    assert delivered.pictures[0, 0].shape == (32, 32, 3)
    (refused,) = fake_peer.messages
    assert isinstance(refused, bytes)
    answer = data_pb2.DataServerMessage.FromString(refused)
    assert answer.request_id == "data_2"
    assert answer.step_result.failure_code == step_pb2.STEP_FAILURE_CODE_REFUSED


@requires_h264
async def test_step_frames_decode_for_the_model_inputs_not_for_the_tracks_the_client_offers(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
) -> None:
    # The client offers a "screen" input the model lacks, and not the model's
    # "webcam" input, which it sends only inside step requests.
    offered = TrackMap.from_client(
        [
            {"mid": "0", "name": "main_video", "kind": "video", "direction": "recvonly"},
            {"mid": "1", "name": "screen", "kind": "video", "direction": "sendonly"},
        ]
    )
    conn = await _connect(fake_peer, factory_for(fake_peer), offered, video_inputs=("webcam",))
    fake_peer.protocol_version = ProtocolVersion.V1
    steps: list[DecodedStep] = []
    conn.on_decoded_step(lambda step, version: steps.append(step))
    idr = _idr()

    fake_peer.fire_message(_h264_step("data_1", "webcam", idr))
    fake_peer.fire_message(_h264_step("data_2", "screen", idr))
    for _ in range(100):
        if len(steps) == 1 and len(fake_peer.messages) == 1:
            break
        await asyncio.sleep(0.01)

    (delivered,) = steps
    assert list(delivered.pictures) == [(0, 0)]
    (refused,) = fake_peer.messages
    assert isinstance(refused, bytes)
    answer = data_pb2.DataServerMessage.FromString(refused)
    assert answer.request_id == "data_2"
    assert answer.step_result.failure_code == step_pb2.STEP_FAILURE_CODE_REFUSED
    assert conn._steps.decoders == 1


async def test_send_control_delegates_to_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    conn.send_control(b"response")
    assert fake_peer.control_sent == [b"response"]


async def test_ping_reports_keepalive(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    pings: list[int] = []
    conn.on_ping(lambda: pings.append(1))
    fake_peer.fire_ping()
    assert pings == [1]


async def test_close_is_silent(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    events: list[str] = []
    conn.on_connected(lambda: events.append("up"))
    conn.on_disconnect(lambda: events.append("down"))

    fake_peer.fire_connected()
    await conn.close()

    assert fake_peer.closed is True
    assert fake_peer.closed_with_drain is True, "a commanded close drains"
    assert events == ["up"]


async def test_close_fires_on_closed_once_not_disconnect(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    events: list[str] = []
    conn.on_disconnect(lambda: events.append("down"))
    conn.on_closed(lambda: events.append("closed"))

    fake_peer.fire_connected()
    await conn.close()
    await conn.close()

    assert events == ["closed"]


async def test_peer_loss_does_not_fire_on_closed(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    events: list[str] = []
    conn.on_disconnect(lambda: events.append("down"))
    conn.on_closed(lambda: events.append("closed"))

    fake_peer.fire_connected()
    fake_peer.fire_disconnect()

    assert events == ["down"]


async def test_peer_disconnect_reports_loss_once(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    downs: list[int] = []
    conn.on_disconnect(lambda: downs.append(1))

    fake_peer.fire_connected()
    fake_peer.fire_disconnect()
    fake_peer.fire_disconnect()

    assert downs == [1]


async def test_watchdog_times_out_when_no_ping(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks, ping_timeout=0.02)
    conn._WATCHDOG_POLL_SECONDS = 0.01
    downs: list[int] = []
    conn.on_disconnect(lambda: downs.append(1))

    fake_peer.fire_connected()
    await asyncio.sleep(0.12)

    assert downs == [1]
    assert fake_peer.closed is True
    assert fake_peer.closed_with_drain is False, "nothing would take a drain"


async def test_peer_disconnect_does_not_reclose_peer(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    conn.on_disconnect(lambda: None)
    fake_peer.fire_connected()
    fake_peer.fire_disconnect()
    # A peer reports disconnect only after releasing its own wire, so the
    # connection must not close it again on this path.
    assert fake_peer.closed is False


async def test_pings_keep_watchdog_alive(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks, ping_timeout=0.06)
    conn._WATCHDOG_POLL_SECONDS = 0.01
    downs: list[int] = []
    conn.on_disconnect(lambda: downs.append(1))

    fake_peer.fire_connected()
    for _ in range(4):
        await asyncio.sleep(0.02)
        fake_peer.fire_ping()
    assert downs == []
    await conn.close()


async def test_stats_polling_samples(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    peer = FakePeer(stats=PeerStats(rtt_seconds=0.25))
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01
    samples: list[PeerStats] = []
    conn.on_stats(samples.append)

    peer.fire_connected()
    await asyncio.sleep(0.05)

    assert conn.latest_stats == PeerStats(rtt_seconds=0.25)
    assert conn.latest_reading is not None
    assert conn.latest_reading.metrics["connection_rtt_ms"] == 250.0
    assert len(samples) >= 1
    await conn.close()


async def test_a_reading_measures_bitrate_between_samples(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    class SendingPeer(FakePeer):
        """A peer whose track has sent 1 000 more bytes at every sample."""

        sent = 0

        async def stats(self) -> PeerStats:
            self.sent += 1_000
            track = TrackStat(name="main_video", direction=TrackDirection.OUT, bytes_sent=self.sent)
            return PeerStats(tracks=(track,))

    peer = SendingPeer()
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01

    peer.fire_connected()
    await asyncio.sleep(0.05)

    assert conn.latest_reading is not None
    (track,) = conn.latest_reading.tracks
    assert track.metrics["bitrate_bps"] > 0
    await conn.close()


async def test_stage_times_add_up_across_samples_until_taken(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    class EncodingPeer(FakePeer):
        """A peer whose track has encoded 30 more frames, in 60 ms, at every sample."""

        frames = 0

        async def stats(self) -> PeerStats:
            self.frames += 30
            track = TrackStat(
                name="main_video",
                direction=TrackDirection.OUT,
                frames_encoded=self.frames,
                encode_seconds=self.frames * 0.002,
            )
            return PeerStats(tracks=(track,))

    peer = EncodingPeer()
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01

    peer.fire_connected()
    await asyncio.sleep(0.08)
    await conn.close()
    stages = conn.take_frame_stages(["main_video"])

    [encode] = stages["main_video"]
    assert encode.name == "encode"
    # Every sample after the first adds its window, so the take holds several.
    assert encode.frames >= 60
    assert encode.total_ms == pytest.approx(encode.frames * 2.0)
    assert conn.take_frame_stages(["main_video"]) == {}


async def test_every_sample_folds_the_engine_hand_offs(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    class HandingOffPeer(FakePeer):
        """A peer whose engine converted 30 more frames, in 30 ms, at every fold."""

        def fold_handoffs(self) -> None:
            self.frame_stages.add("main_video", "sink_convert", 30.0, 30)

    peer = HandingOffPeer()
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01

    peer.fire_connected()
    await asyncio.sleep(0.05)
    await conn.close()
    stages = conn.take_frame_stages(["main_video"])

    [sink_convert] = stages["main_video"]
    assert sink_convert.name == "sink_convert"
    assert sink_convert.frames >= 30
    assert sink_convert.total_ms == pytest.approx(sink_convert.frames * 1.0)


async def test_stats_carry_the_frames_the_pacer_dropped(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """The pacer is the one place outbound media is lost that the peer cannot see."""
    peer = FakePeer(stats=PeerStats(rtt_seconds=0.25))
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01
    conn._pacer._dropped_frames = 7

    peer.fire_connected()
    await asyncio.sleep(0.05)

    assert conn.latest_stats is not None
    assert conn.latest_stats.media.dropped_frames == 7
    await conn.close()


async def test_stats_loop_survives_a_failed_sample(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    peer = FakePeer(stats=PeerStats(rtt_seconds=0.5))
    peer.stats_fail_times = 1
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01
    peer.fire_connected()
    await asyncio.sleep(0.06)

    # The first sample raised; the sampler kept going and recorded a later one.
    assert conn.latest_stats == PeerStats(rtt_seconds=0.5)
    await conn.close()


async def test_media_health_is_reported_as_what_the_window_cost(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The counters are cumulative; an operator needs the rate, not the total."""
    peer = FakePeer(
        stats=PeerStats(media=OutboundMediaHealth(silence_frames=50, dropped_samples=9_600))
    )
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01
    conn._reported_media = OutboundMediaHealth(silence_frames=20, dropped_samples=4_800)

    with caplog.at_level(logging.INFO):
        peer.fire_connected()
        await asyncio.sleep(0.05)

    reports = [r.getMessage() for r in caplog.records if "outbound media" in r.getMessage()]
    assert reports, "a window that cost something has to say so"
    assert "300 ms of silence inserted" in reports[0]  # 30 frames since the last sample
    assert "100 ms of audio discarded" in reports[0]  # 4800 samples at 48 kHz
    await conn.close()


async def test_a_window_that_cost_nothing_is_not_reported(
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
    caplog: pytest.LogCaptureFixture,
) -> None:
    peer = FakePeer(stats=PeerStats(media=OutboundMediaHealth(silence_frames=7)))
    conn = await _connect(peer, factory_for(peer), out_av_tracks, ping_timeout=0.0)
    conn._STATS_INTERVAL_SECONDS = 0.01
    conn._reported_media = OutboundMediaHealth(silence_frames=7)

    with caplog.at_level(logging.INFO):
        peer.fire_connected()
        await asyncio.sleep(0.05)

    assert not [r for r in caplog.records if "outbound media" in r.getMessage()]
    await conn.close()


async def test_a_hold_flush_forgets_the_last_frame_whatever_the_peer_held(
    fake_peer: FakePeer,
    factory_for: Callable[..., WebRtcPeerFactory],
    out_av_tracks: TrackMap,
) -> None:
    """The last frame may be in flight to the wire when the peer flushes, so it must not repeat."""
    conn = await _connect(fake_peer, factory_for(fake_peer), out_av_tracks)
    conn._pacer._last_frame = _video_chunk().bundle

    conn.flush_media(hold=True)

    assert conn._pacer._last_frame is None
    assert fake_peer.flushes == 1
    await conn.close()
