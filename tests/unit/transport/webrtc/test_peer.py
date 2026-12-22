"""Unit tests for the libwebrtc peer's connection-independent logic.

These exercise the peer without a live libwebrtc connection: inbound frames,
media routing and pause, ICE-config mapping, stats mapping, and the loss/close
lifecycle. Importing the peer pulls in the native ``reactor_webrtc`` module, so
the suite skips cleanly when the wheel is absent.
"""

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import numpy.typing as npt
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
from reactor_runtime.transport.webrtc import peer as peer_module  # noqa: E402
from reactor_runtime.transport.webrtc.config import (  # noqa: E402
    IceServer,
    IceTransportPolicy,
    WebRtcConfig,
)
from reactor_runtime.transport.webrtc.frames import AudioRateConverter  # noqa: E402
from reactor_runtime.transport.webrtc.peer import (  # noqa: E402
    _AUDIO_BUFFER_MAX_SAMPLES,
    _AUDIO_FRAME_SAMPLES,
    _AUDIO_GRACE_TICKS,
    _AUDIO_SILENT_FRAME,
    _FRAME_QUEUE_MAX,
    _MAX_EARLY_FRAMES,
    WebRTCPeer,
    _apply_bitrate_limits,
    _build_rtc_config,
    _is_terminal_state,
    _video_codec_preferences,
    libwebrtc_peer_factory,
)
from reactor_runtime.transport.webrtc.signaling import (  # noqa: E402
    IceCandidate,
    SdpOffer,
    TrackMap,
)
from reactor_runtime.transport.webrtc.stats import SenderTiming  # noqa: E402

# A capture timestamp standing in for one read of libwebrtc's clock.
_CAPTURED_US = 1_000_000


class _FakeTrack:
    def __init__(self) -> None:
        self.pushed: list[tuple[bytes, int, int]] = []
        self.user_data: list[bytes | None] = []
        self.capture_times: list[int | None] = []

    def kind(self) -> Any:
        return rw.MediaKind.Video

    def push_video_frame(
        self,
        bgra: bytes,
        width: int,
        height: int,
        user_data: bytes | None = None,
        capture_time_us: int | None = None,
    ) -> None:
        self.pushed.append((bgra, width, height))
        self.user_data.append(user_data)
        self.capture_times.append(capture_time_us)


class _FakeAudioTrack:
    def __init__(self) -> None:
        self.pushed: list[tuple[bytes, int, int]] = []
        self.capture_times: list[int | None] = []

    def kind(self) -> Any:
        return rw.MediaKind.Audio

    def push_pcm(
        self,
        pcm: bytes,
        sample_rate: int,
        channels: int,
        capture_time_us: int | None = None,
    ) -> None:
        self.pushed.append((pcm, sample_rate, channels))
        self.capture_times.append(capture_time_us)


class _FakeChannel:
    """A data channel as the peer sees it: a label, a state, and its sinks."""

    def __init__(self, label: str = "data", state: Any = None, *, chunked: bool = False) -> None:
        self.sent: list[tuple[bytes, bool]] = []
        self.send_error: Exception | None = None
        # Raised once each, in order, before send_error is.
        self.send_errors: list[Exception] = []
        self.drains: list[float] = []
        self.drain_timeouts: list[float] = []
        self._chunked = chunked
        self._label = label
        self._state = state if state is not None else rw.DataChannelState.Open
        self._on_state_change: Callable[[Any], None] | None = None

    def label(self) -> str:
        return self._label

    def state(self) -> Any:
        return self._state

    def is_chunked(self) -> bool:
        return self._chunked

    def send(self, data: bytes, binary: bool = True) -> None:
        if self.send_errors:
            raise self.send_errors.pop(0)
        if self.send_error is not None:
            raise self.send_error
        self.sent.append((data, binary))

    async def drain(self, timeout: float = 30.0) -> bool:  # noqa: ASYNC109 (reactor_webrtc's signature)
        self.drains.append(timeout)
        return True

    def on_message(self, callback: Callable[[bytes, bool], None]) -> None:
        pass

    def on_state_change(self, callback: Callable[[Any], None]) -> None:
        self._on_state_change = callback

    def open(self) -> None:
        """Move the channel to Open through its transition callback."""
        self._transition(rw.DataChannelState.Open)

    def close(self, drain_timeout: float | None = None) -> None:
        """Move the channel to Closed, recording the drain the caller allowed."""
        if drain_timeout is not None:
            self.drain_timeouts.append(drain_timeout)
        self._state = rw.DataChannelState.Closed
        if self._on_state_change is not None:
            self._on_state_change(self._state)

    def _transition(self, state: Any) -> None:
        self._state = state
        assert self._on_state_change is not None
        self._on_state_change(state)


def _video_bundle(
    name: str, value: int = 1, metadata: bytes | list[bytes] | None = None
) -> MediaBundle:
    info = TrackInfo(name=name, kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
    return MediaBundle(
        tracks={
            name: TrackData(info=info, data=np.full((2, 2, 3), value, np.uint8), metadata=metadata)
        }
    )


# ── Inbound frames and liveness ─────────────────────────────────────────────


async def test_message_sink_delivers_binary_frames_and_reports_ping() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer._connected.set()
    messages: list[tuple[bytes, ProtocolVersion, Channel]] = []
    pings: list[int] = []
    peer.on_message(lambda payload, version, channel: messages.append((payload, version, channel)))
    peer.on_ping(lambda: pings.append(1))

    sink = peer._make_message_sink(Channel.DATA)
    sink(b"\x08\x01", True)
    sink(b"\xff\xff", True)
    await asyncio.sleep(0.01)

    assert messages == [
        (b"\x08\x01", ProtocolVersion.V1, Channel.DATA),
        (b"\xff\xff", ProtocolVersion.V1, Channel.DATA),
    ]
    assert pings == [1, 1]


async def test_a_text_frame_closes_the_connection(caplog: pytest.LogCaptureFixture) -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer._connected.set()
    messages: list[tuple[bytes, ProtocolVersion, Channel]] = []
    disconnects: list[int] = []
    peer.on_message(lambda payload, version, channel: messages.append((payload, version, channel)))
    peer.on_ping(lambda: None)
    peer.on_disconnect(lambda: disconnects.append(1))

    sink = peer._make_message_sink(Channel.DATA)
    with caplog.at_level(logging.WARNING):
        sink(b'{"scope": "application", "data": {}}', False)
        sink(b'{"scope": "application", "data": {}}', False)
        await asyncio.sleep(0.01)
    sink(b"\x08\x01", True)
    await asyncio.sleep(0.01)

    assert messages == []
    assert disconnects == [1]
    assert peer._stop_event.is_set()
    assert len(_warnings(caplog)) == 1
    assert "text frame" in _warnings(caplog)[0]


async def test_control_channel_sink_tags_control() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer._connected.set()
    seen: list[Channel] = []
    peer.on_message(lambda _p, _v, channel: seen.append(channel))
    peer.on_ping(lambda: None)

    peer._make_message_sink(Channel.CONTROL)(b"\x08\x01", True)
    await asyncio.sleep(0.01)

    assert seen == [Channel.CONTROL]


# ── Sending ─────────────────────────────────────────────────────────────────


def test_send_message_and_control_route_by_channel() -> None:
    peer = WebRTCPeer()
    data: Any = _FakeChannel()
    control: Any = _FakeChannel()
    peer._data_channel = data
    peer._control_channel = control

    peer.send_message(b"hi")
    peer.send_control(b"\x01\x02")

    assert data.sent == [(b"hi", True)]
    assert control.sent == [(b"\x01\x02", True)]


@pytest.mark.parametrize(
    "error", [rw.DataChannelMessageTooLarge("too large"), rw.DataChannelQueueFull("full")]
)
def test_a_refused_send_is_logged_as_a_warning(
    caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    """A frame the channel refuses is lost, so the operator hears about it."""
    peer = WebRTCPeer()
    data: Any = _FakeChannel()
    data.send_error = error
    peer._data_channel = data

    with caplog.at_level(logging.DEBUG, logger=peer_module.logger.name):
        peer.send_message(b"x" * 10)

    [record] = [r for r in caplog.records if "send refused" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert "10 bytes on data" in record.getMessage()


def test_repeated_refusals_warn_once_per_channel_and_kind(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model that oversends every step gets one warning, not one per frame."""
    peer = WebRTCPeer()
    data: Any = _FakeChannel()
    control: Any = _FakeChannel("control")
    peer._data_channel = data
    peer._control_channel = control

    with caplog.at_level(logging.DEBUG, logger=peer_module.logger.name):
        data.send_error = rw.DataChannelMessageTooLarge("too large")
        for _ in range(3):
            peer.send_message(b"x")
        data.send_error = rw.DataChannelQueueFull("full")
        peer.send_message(b"x")
        control.send_error = rw.DataChannelMessageTooLarge("too large")
        peer.send_control(b"x")

    refusals = [r for r in caplog.records if "send refused" in r.getMessage()]
    assert [r.levelno for r in refusals] == [
        logging.WARNING,
        logging.DEBUG,
        logging.DEBUG,
        logging.WARNING,
        logging.WARNING,
    ]


def test_a_send_that_races_teardown_stays_quiet(caplog: pytest.LogCaptureFixture) -> None:
    peer = WebRTCPeer()
    data: Any = _FakeChannel()
    data.send_error = RuntimeError("data channel send failed")
    peer._data_channel = data

    with caplog.at_level(logging.DEBUG, logger=peer_module.logger.name):
        peer.send_message(b"x")

    assert [r.levelno for r in caplog.records] == [logging.DEBUG]


def test_send_media_drops_without_out_tracks() -> None:
    peer = WebRTCPeer()
    peer.send_media(_video_bundle("v"))
    assert peer._frame_queue.empty()


def test_send_media_enqueues_and_drops_when_full() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    for _ in range(peer._frame_queue.maxsize + 5):
        peer.send_media(_video_bundle("v"))
    assert peer._frame_queue.full()
    assert peer._frame_queue.qsize() == peer._frame_queue.maxsize


# ── Outbound routing ─────────────────────────────────────────────────────────


def test_push_bundle_routes_video_to_its_track() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    peer._push_bundle(_video_bundle("v", value=9))
    assert len(track.pushed) == 1
    bgra, width, height = track.pushed[0]
    assert (width, height) == (2, 2)
    assert len(bgra) == 2 * 2 * 4


def test_push_bundle_hands_frame_metadata_to_the_track() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    peer._push_bundle(_video_bundle("v", metadata=b'{"seed":7}'))
    assert track.user_data == [b'{"seed":7}']


def test_push_bundle_sends_no_metadata_when_the_frame_carries_none() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    peer._push_bundle(_video_bundle("v"))
    assert track.user_data == [None]


def test_push_bundle_sends_no_metadata_for_an_unsplit_batch() -> None:
    # A bundle reaching the wire holds a single frame, so a list here is a
    # bundle that skipped the split; the frame still goes out, undescribed.
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    peer._push_bundle(_video_bundle("v", metadata=[b"a", b"b"]))
    assert len(track.pushed) == 1
    assert track.user_data == [None]


def test_push_bundle_times_a_frames_wait_since_it_was_queued() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track

    peer._push_bundle(_video_bundle("v"), queued_at=time.perf_counter() - 0.01)

    stages = {s.name: s for s in peer.frame_stages.take()["v"]}
    assert set(stages) == {"feed_wait", "to_bgra", "ingest", "output_queue"}
    assert stages["output_queue"].frames == 1
    assert stages["output_queue"].total_ms >= 10.0
    assert stages["feed_wait"].total_ms >= 10.0
    parts = sum(stages[s].total_ms for s in ("feed_wait", "to_bgra", "ingest"))
    assert parts == pytest.approx(stages["output_queue"].total_ms, abs=0.01)


async def test_video_sink_times_the_parts_of_delivery() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer.on_media(lambda _name, _frame: None)

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, None)
    await asyncio.sleep(0.01)

    stages = {s.name: s for s in peer.frame_stages.take()["cam"]}
    assert set(stages) == {"to_rgb", "loop_wait", "delivery"}
    assert stages["to_rgb"].total_ms + stages["loop_wait"].total_ms <= stages["delivery"].total_ms


async def test_a_data_message_times_its_wait_for_the_loop() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    got: list[Any] = []
    peer.on_message(lambda payload, _version, _channel: got.append(payload))

    peer._deliver(b"x", peer.protocol_version, Channel.DATA, time.perf_counter() - 0.005)
    peer._deliver(b"y", peer.protocol_version, Channel.CONTROL, time.perf_counter() - 0.005)
    await asyncio.sleep(0.01)

    assert got == [b"x", b"y"]
    [wait] = [s for s in peer.message_stages.take() if s.name == "loop_wait"]
    assert wait.messages == 1
    assert wait.total_ms >= 5.0


# ── Inbound metadata ─────────────────────────────────────────────────────────


async def test_video_sink_surfaces_the_metadata_the_sender_attached() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    frames: list[InputFrame] = []
    peer.on_media(lambda _name, frame: frames.append(frame))

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, rw.FrameMetadata(user_data=b'{"pose":1}'))
    await asyncio.sleep(0.01)

    assert frames[0].metadata == b'{"pose":1}'
    assert frames[0].data.shape == (2, 2, 3)


async def test_video_sink_times_a_frames_trip_from_the_decoder() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer.on_media(lambda _name, _frame: None)

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, None)
    await asyncio.sleep(0.01)

    [delivery] = [s for s in peer.frame_stages.take()["cam"] if s.name == "delivery"]
    assert (delivery.name, delivery.frames) == ("delivery", 1)


async def test_delivery_covers_handing_the_frame_to_the_model_input() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer.on_media(lambda _name, _frame: time.sleep(0.01))

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, None)
    await asyncio.sleep(0.05)

    [delivery] = [s for s in peer.frame_stages.take()["cam"] if s.name == "delivery"]
    assert delivery.total_ms >= 10.0


async def test_video_sink_surfaces_the_capture_stamp_beside_the_metadata() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    frames: list[InputFrame] = []
    peer.on_media(lambda _name, frame: frames.append(frame))

    peer._make_video_sink("cam")(
        bytes(2 * 2 * 4),
        2,
        2,
        rw.FrameMetadata(capture_time_us=1_700_000_123_456, user_data=b"{}"),
    )
    await asyncio.sleep(0.01)

    assert frames[0].capture_time_us == 1_700_000_123_456
    assert frames[0].metadata == b"{}"


async def test_video_sink_reads_an_unset_stamp_as_no_capture_time() -> None:
    """Zero is the trailer's "unset", and a sender's clock never reads it.

    A sender on a current transport always declares something, so this is the
    hand-built trailer and the peer that carries the field without filling it —
    still worth pinning, because reading zero as a capture time would put every
    such frame at the epoch.
    """
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    frames: list[InputFrame] = []
    peer.on_media(lambda _name, frame: frames.append(frame))

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, rw.FrameMetadata(user_data=b"{}"))
    await asyncio.sleep(0.01)

    assert frames[0].capture_time_us is None
    assert frames[0].metadata == b"{}"


async def test_video_sink_reads_an_empty_trailer_as_no_metadata() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    frames: list[InputFrame] = []
    peer.on_media(lambda _name, frame: frames.append(frame))

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, rw.FrameMetadata(user_data=b""))
    await asyncio.sleep(0.01)

    assert frames[0].metadata is None


async def test_video_sink_accepts_a_frame_that_carries_no_trailer() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    frames: list[InputFrame] = []
    peer.on_media(lambda _name, frame: frames.append(frame))

    peer._make_video_sink("cam")(bytes(2 * 2 * 4), 2, 2, None)
    await asyncio.sleep(0.01)

    assert frames[0].metadata is None
    assert frames[0].capture_time_us is None


def test_push_bundle_skips_paused_track() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    peer.pause_track("v")
    peer._push_bundle(_video_bundle("v"))
    assert track.pushed == []
    peer.resume_track("v")
    peer._push_bundle(_video_bundle("v"))
    assert len(track.pushed) == 1


def test_push_bundle_buffers_audio_for_the_feeder() -> None:
    peer = WebRTCPeer()
    info = TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT)
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    bundle = MediaBundle(tracks={"a": TrackData(info=info, data=np.zeros((1, 240), np.int16))})
    peer._push_bundle(bundle)
    assert peer._audio_bufs["a"].size == 240


def _audio_tone_bundles(rate: int, bundles: int, hz: float = 440.0) -> list[MediaBundle]:
    """*bundles* bundles of 10 ms each of a tone, on track ``a`` declared at *rate*."""
    info = TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT, rate=rate)
    size = rate // 100
    tone = (8_000 * np.sin(2 * np.pi * hz * np.arange(bundles * size) / rate)).astype(np.int16)
    return [
        MediaBundle(tracks={"a": TrackData(info=info, data=tone[i * size : (i + 1) * size])})
        for i in range(bundles)
    ]


@pytest.mark.parametrize("rate", [16_000, 24_000])
def test_push_bundle_resamples_audio_declared_at_another_rate_to_48_khz(rate: int) -> None:
    peer = WebRTCPeer()
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())

    for bundle in _audio_tone_bundles(rate, 10):
        peer._push_bundle(bundle)

    # 100 ms in, 100 ms out at 48 kHz, give or take the resampler's delay.
    buffered = peer._audio_bufs["a"]
    assert abs(buffered.size - 4_800) <= 96
    peak = np.fft.rfftfreq(buffered.size, 1 / 48_000)[int(np.abs(np.fft.rfft(buffered)).argmax())]
    assert abs(peak - 440.0) < 15


def test_push_bundle_keeps_audio_declared_at_48_khz_as_it_is() -> None:
    peer = WebRTCPeer()
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    [bundle] = _audio_tone_bundles(48_000, 1)

    peer._push_bundle(bundle)

    assert np.array_equal(peer._audio_bufs["a"], bundle.tracks["a"].data)
    assert peer._audio_converters == {}


def test_a_flush_starts_each_tracks_resampling_afresh() -> None:
    peer = WebRTCPeer()
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    first, second = _audio_tone_bundles(24_000, 2)
    peer._push_bundle(first)
    held = peer._audio_converters["a"]

    peer.flush_media()
    assert peer._audio_converters == {}

    peer._push_bundle(second)
    assert peer._audio_converters["a"] is not held


def test_a_bundle_a_flush_made_stale_leaves_no_resampling_state() -> None:
    peer = WebRTCPeer()
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    queued_under = peer._flushes
    peer.flush_media()

    peer._enqueue_audio("a", np.ones(240, np.int16), queued_under, rate=24_000)

    assert peer._audio_converters == {}
    assert peer._audio_bufs == {}


def test_empty_audio_at_another_rate_reaches_no_resampler() -> None:
    peer = WebRTCPeer()
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    info = TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT, rate=24_000)

    peer._push_bundle(
        MediaBundle(tracks={"a": TrackData(info=info, data=np.zeros((1, 0), np.int16))})
    )

    assert peer._audio_converters == {}
    assert peer._audio_bufs == {}

    for bundle in _audio_tone_bundles(24_000, 10):
        peer._push_bundle(bundle)
    assert abs(peer._audio_bufs["a"].size - 4_800) <= 96


@pytest.mark.parametrize("cut", ["flush", "teardown"])
def test_audio_resampling_when_a_cut_lands_leaves_no_samples_or_resampler_state(
    monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    peer = WebRTCPeer()
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    converting = threading.Event()
    release = threading.Event()
    convert = AudioRateConverter.convert

    def slow_convert(
        self: AudioRateConverter, samples: npt.NDArray[np.int16], sample_rate: int
    ) -> npt.NDArray[np.int16]:
        converting.set()
        release.wait(timeout=5.0)
        return convert(self, samples, sample_rate)

    monkeypatch.setattr(AudioRateConverter, "convert", slow_convert)
    [bundle] = _audio_tone_bundles(24_000, 1)
    pusher = threading.Thread(target=peer._push_bundle, args=(bundle, None, peer._flushes))
    pusher.start()
    assert converting.wait(timeout=5.0)

    if cut == "flush":
        cutter = threading.Thread(target=peer.flush_media)
    else:
        cutter = threading.Thread(target=peer._teardown, kwargs={"drain": False})
    cutter.start()
    # The conversion holds the audio lock, so the cut waits for it.
    cutter.join(timeout=0.1)
    assert cutter.is_alive()

    release.set()
    pusher.join(timeout=5.0)
    cutter.join(timeout=5.0)

    assert peer._audio_converters == {}
    assert peer._audio_bufs.get("a") is None


def test_push_bundle_ignores_a_track_the_wire_does_not_hold() -> None:
    peer = WebRTCPeer()
    info = TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT)
    bundle = MediaBundle(tracks={"a": TrackData(info=info, data=np.zeros((1, 240), np.int16))})
    peer._push_bundle(bundle)
    assert peer._audio_bufs == {}


def test_push_bundle_gap_fill_buffers_no_audio() -> None:
    peer = WebRTCPeer()
    track: Any = _FakeTrack()
    peer._out_tracks["v"] = track
    peer._push_bundle(_video_bundle("v"))
    assert len(track.pushed) == 1
    assert peer._audio_bufs == {}


def test_enqueue_audio_caps_the_buffer_depth() -> None:
    peer = WebRTCPeer()
    for _ in range(50):
        peer._enqueue_audio("a", np.zeros(1_000, dtype=np.int16))
    assert peer._audio_bufs["a"].size == _AUDIO_BUFFER_MAX_SAMPLES


def test_enqueue_audio_counts_the_samples_the_cap_discards() -> None:
    peer = WebRTCPeer()
    peer._enqueue_audio("a", np.zeros(_AUDIO_BUFFER_MAX_SAMPLES + 1_500, dtype=np.int16))
    assert peer._dropped_samples == 1_500


def test_send_media_counts_bundles_the_full_queue_rejects() -> None:
    peer = WebRTCPeer()
    peer._out_tracks["v"] = cast(Any, _FakeTrack())
    for _ in range(_FRAME_QUEUE_MAX + 3):
        peer.send_media(_video_bundle("v"))
    assert peer._dropped_bundles == 3


# ── Outbound audio feed ──────────────────────────────────────────────────────


def _audio_peer() -> tuple[WebRTCPeer, _FakeAudioTrack]:
    peer = WebRTCPeer()
    track = _FakeAudioTrack()
    peer._out_tracks["a"] = cast(Any, track)
    return peer, track


def _make_live(peer: WebRTCPeer, track: _FakeAudioTrack, name: str = "a") -> None:
    """Run one real frame through, so the track counts as delivering.

    Silence covers a gap in a running stream, so a track that has never
    delivered gets none — every test about gap-filling has to start here.
    """
    peer._enqueue_audio(name, np.ones(_AUDIO_FRAME_SAMPLES, dtype=np.int16))
    peer._push_audio_frame(name)
    track.pushed.clear()
    track.capture_times.clear()
    peer._silence_frames.clear()


def test_audio_feed_pushes_the_model_samples_when_a_frame_is_ready() -> None:
    peer, track = _audio_peer()
    peer._enqueue_audio("a", np.full(_AUDIO_FRAME_SAMPLES, 7, dtype=np.int16))

    peer._push_audio_frame("a")

    expected = np.full(_AUDIO_FRAME_SAMPLES, 7, dtype=np.int16).tobytes()
    assert track.pushed == [(expected, 48_000, 1)]
    assert peer._silence_frames.get("a", 0) == 0


def test_audio_feed_pushes_silence_when_the_buffer_is_empty() -> None:
    """An empty buffer still owes the wire 10 ms, or the sample clock stalls."""
    peer, track = _audio_peer()
    _make_live(peer, track)

    peer._push_audio_frame("a")

    assert track.pushed == [(np.zeros(_AUDIO_FRAME_SAMPLES, np.int16).tobytes(), 48_000, 1)]
    assert peer._silence_frames["a"] == 1


def test_audio_feed_counts_a_partial_frame_as_silence() -> None:
    peer, track = _audio_peer()
    _make_live(peer, track)
    peer._enqueue_audio("a", np.ones(_AUDIO_FRAME_SAMPLES - 1, dtype=np.int16))

    peer._push_audio_frame("a")

    assert peer._silence_frames["a"] == 1
    assert peer._audio_bufs["a"].size == _AUDIO_FRAME_SAMPLES - 1


def test_a_session_without_audio_reports_no_shortfall() -> None:
    """A wire that carries no audio is owed none, so none is counted missing."""
    peer = WebRTCPeer()
    peer._out_tracks["v"] = cast(Any, _FakeTrack())  # video-only session

    for _ in range(100):  # a second of ticks
        peer._push_audio_tick()

    assert peer._silence_frames == {}


def test_a_track_that_never_delivered_is_fed_but_not_blamed() -> None:
    """The clock runs from the first tick; the model is not charged for it."""
    peer, track = _audio_peer()

    for _ in range(200):  # two seconds of ticks
        peer._push_audio_tick()

    assert len(track.pushed) == 200
    assert all(pcm == _AUDIO_SILENT_FRAME for pcm, _, _ in track.pushed)
    assert peer._silence_frames == {}


def test_a_track_that_goes_quiet_stops_being_covered() -> None:
    """After an unpublish the model owes nothing, so silence stops too."""
    peer, track = _audio_peer()
    _make_live(peer, track)

    for _ in range(300):  # three seconds with nothing arriving
        peer._push_audio_tick()

    # Covered through the grace, then left alone.
    assert len(track.pushed) == _AUDIO_GRACE_TICKS
    assert peer._silence_frames == {"a": _AUDIO_GRACE_TICKS}


def test_a_stall_past_the_grace_keeps_being_counted() -> None:
    """The count is how far the audio sits from where the model put it.

    Silence past the grace stops being the model's fault, but it does not stop
    displacing everything the model sends after it — so it stays on the tally
    even once it stops being warned about.
    """
    peer, track = _audio_peer()
    _make_live(peer, track)

    for _ in range(_AUDIO_GRACE_TICKS + 200):
        peer._push_audio_tick()

    assert peer._silence_frames == {"a": _AUDIO_GRACE_TICKS + 200}


def test_a_track_stalled_past_the_grace_is_no_longer_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model that speaks in bursts would otherwise warn through every gap."""
    peer, track = _audio_peer()
    _make_live(peer, track)
    for _ in range(_AUDIO_GRACE_TICKS):
        peer._push_audio_tick()
    peer._warn_on_audio_underrun()  # the baseline

    for _ in range(200):
        peer._push_audio_tick()
    with caplog.at_level(logging.WARNING):
        peer._warn_on_audio_underrun()

    assert not [r for r in caplog.records if "below real time" in r.getMessage()]


def test_a_gap_inside_the_grace_is_still_covered() -> None:
    """A stall is what silence is for; it has to survive the idle rule."""
    peer, track = _audio_peer()
    _make_live(peer, track)

    for _ in range(_AUDIO_GRACE_TICKS - 1):
        peer._push_audio_tick()

    assert len(track.pushed) == _AUDIO_GRACE_TICKS - 1
    assert all(pcm == _AUDIO_SILENT_FRAME for pcm, _, _ in track.pushed)


def test_audio_arriving_again_reopens_the_grace() -> None:
    """A track that resumes is running again, gaps and all."""
    peer, track = _audio_peer()
    _make_live(peer, track)
    for _ in range(300):
        peer._push_audio_tick()
    covered = len(track.pushed)

    peer._enqueue_audio("a", np.ones(_AUDIO_FRAME_SAMPLES, dtype=np.int16))
    peer._push_audio_tick()  # the real frame
    for _ in range(300):
        peer._push_audio_tick()

    assert len(track.pushed) == covered + 1 + _AUDIO_GRACE_TICKS


def test_audio_feed_survives_a_track_that_raises() -> None:
    peer = WebRTCPeer()

    class _Raising:
        def kind(self) -> Any:
            return rw.MediaKind.Audio

        def push_pcm(
            self, pcm: bytes, rate: int, channels: int, capture_time_us: int | None = None
        ) -> None:
            raise RuntimeError("boom")

    peer._idle_ticks["a"] = 0  # a running track
    peer._out_tracks["a"] = cast(Any, _Raising())
    peer._push_audio_frame("a")

    assert peer._silence_frames["a"] == 1


def test_a_name_that_is_not_an_audio_track_is_left_alone() -> None:
    """The check lives where the counting does, so no caller can bypass it."""
    peer = WebRTCPeer()
    peer._out_tracks["v"] = cast(Any, _FakeTrack())

    peer._push_audio_frame("v")  # a video track
    peer._push_audio_frame("gone")  # a track this wire never held

    assert peer._silence_frames == {}
    assert peer._audio_bufs == {}


# ── Pause and resume ─────────────────────────────────────────────────────────


def _av_bundle() -> MediaBundle:
    video = TrackInfo(name="v", kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
    audio = TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT)
    return MediaBundle(
        tracks={
            "v": TrackData(info=video, data=np.zeros((2, 2, 3), np.uint8)),
            "a": TrackData(info=audio, data=np.ones((1, _AUDIO_FRAME_SAMPLES), np.int16)),
        }
    )


def _wired_peer() -> tuple[WebRTCPeer, _FakeTrack, _FakeAudioTrack]:
    peer = WebRTCPeer()
    video, audio = _FakeTrack(), _FakeAudioTrack()
    peer._out_tracks["v"] = cast(Any, video)
    peer._out_tracks["a"] = cast(Any, audio)
    return peer, video, audio


def test_pausing_video_stops_the_frames_and_leaves_audio_alone() -> None:
    peer, video, audio = _wired_peer()

    peer.pause_track("v")
    for _ in range(3):
        peer._push_bundle(_av_bundle())
        peer._push_audio_tick()

    assert video.pushed == []
    assert len(audio.pushed) == 3


def test_resuming_video_puts_frames_back_on_the_wire() -> None:
    peer, video, _ = _wired_peer()
    peer.pause_track("v")
    peer._push_bundle(_av_bundle())
    assert video.pushed == []

    peer.resume_track("v")
    peer._push_bundle(_av_bundle())

    assert len(video.pushed) == 1


def test_pausing_audio_sends_silence_rather_than_the_models_audio() -> None:
    """The client asked not to hear it, not to lose the clock behind it."""
    peer, _, audio = _wired_peer()

    peer.pause_track("a")
    for _ in range(5):
        peer._push_bundle(_av_bundle())
        peer._push_audio_tick()

    assert len(audio.pushed) == 5
    assert all(pcm == _AUDIO_SILENT_FRAME for pcm, _, _ in audio.pushed)


def test_a_paused_audio_track_is_not_counted_as_under_production() -> None:
    """Otherwise a client that pauses trips the model's under-production warning."""
    peer, _, _ = _wired_peer()

    peer.pause_track("a")
    for _ in range(20):
        peer._push_audio_tick()

    assert peer._silence_frames.get("a", 0) == 0


def test_resuming_audio_puts_the_models_samples_back() -> None:
    peer, _, audio = _wired_peer()
    peer.pause_track("a")
    peer._push_bundle(_av_bundle())
    peer._push_audio_tick()
    assert audio.pushed[0][0] == _AUDIO_SILENT_FRAME

    peer.resume_track("a")
    peer._push_bundle(_av_bundle())
    peer._push_audio_tick()

    assert len(audio.pushed) == 2
    assert audio.pushed[1][0] != _AUDIO_SILENT_FRAME


def test_a_pause_leaves_no_stale_audio_to_replay_on_resume() -> None:
    """The buffer drains during the pause, so resume plays what arrives next."""
    peer, _, audio = _wired_peer()
    peer._push_bundle(_av_bundle())  # a frame's worth arrives
    peer.pause_track("a")

    for _ in range(10):
        peer._push_bundle(_av_bundle())  # discarded while paused
        peer._push_audio_tick()

    assert peer._audio_bufs["a"].size == _AUDIO_FRAME_SAMPLES  # only the pre-pause frame
    assert all(pcm == _AUDIO_SILENT_FRAME for pcm, _, _ in audio.pushed)


# ── Flush ────────────────────────────────────────────────────────────────────


def test_a_flush_drops_the_buffered_audio_and_feeds_silence_next() -> None:
    peer, _, audio = _wired_peer()
    for _ in range(5):
        peer._push_bundle(_av_bundle())  # 50 ms of the model's audio waiting

    peer.flush_media()
    for _ in range(3):
        peer._push_audio_tick()

    # One 10 ms frame per tick, every tick: the sample clock keeps running.
    assert [pcm for pcm, _, _ in audio.pushed] == [_AUDIO_SILENT_FRAME] * 3


def test_audio_sent_after_a_flush_plays_sample_for_sample() -> None:
    peer, _, audio = _wired_peer()
    peer._push_bundle(_av_bundle())
    peer.flush_media()

    after = np.arange(_AUDIO_FRAME_SAMPLES * 2, dtype=np.int16).reshape(1, -1)
    info = TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT)
    peer.send_media(MediaBundle(tracks={"a": TrackData(info=info, data=after)}))
    peer._push_bundle(*peer._frame_queue.get_nowait())
    peer._push_audio_tick()
    peer._push_audio_tick()

    assert b"".join(pcm for pcm, _, _ in audio.pushed) == after.tobytes()


def test_a_flush_drops_the_bundles_waiting_for_the_drain_thread() -> None:
    peer, video, _ = _wired_peer()
    for _ in range(3):
        peer.send_media(_av_bundle())

    peer.flush_media()

    assert peer._frame_queue.empty()
    assert video.pushed == []


def test_a_bundle_already_on_its_way_when_the_flush_lands_is_dropped() -> None:
    peer, video, _ = _wired_peer()
    peer.send_media(_av_bundle())
    in_flight = peer._frame_queue.get_nowait()  # the drain thread has taken it

    peer.flush_media()
    peer._push_bundle(*in_flight)

    assert video.pushed == []
    assert peer._audio_bufs.get("a") is None


def test_audio_of_a_bundle_flushed_mid_push_is_dropped() -> None:
    # The flush lands between the bundle's check and its audio reaching the buffer.
    peer, _, _ = _wired_peer()
    flushes = peer._flushes
    peer.flush_media()

    peer._enqueue_audio("a", np.ones(_AUDIO_FRAME_SAMPLES, dtype=np.int16), flushes)

    assert peer._audio_bufs.get("a") is None


def test_a_flush_clears_every_audio_track() -> None:
    peer, _, _ = _two_audio_peer()
    peer._push_bundle(_two_audio_bundle())

    peer.flush_media()

    assert peer._audio_bufs == {}


def test_a_flush_of_one_track_leaves_the_other_audio_track_buffered() -> None:
    peer, _, _ = _two_audio_peer()
    peer._push_bundle(_two_audio_bundle())

    peer.flush_media(tracks=frozenset({"voice"}))

    assert set(peer._audio_bufs) == {"music"}


def test_a_waiting_bundle_loses_only_the_track_a_flush_names() -> None:
    peer, video, _ = _wired_peer()
    peer.send_media(_av_bundle())

    peer.flush_media(tracks=frozenset({"a"}))
    peer._push_bundle(*peer._frame_queue.get_nowait())

    assert len(video.pushed) == 1
    assert peer._audio_bufs.get("a") is None


def test_audio_flushed_mid_push_is_dropped_and_other_tracks_are_not() -> None:
    peer, _, _ = _two_audio_peer()
    flushes = peer._flushes
    peer.flush_media(tracks=frozenset({"voice"}))
    samples = np.ones(_AUDIO_FRAME_SAMPLES, dtype=np.int16)

    peer._enqueue_audio("voice", samples, flushes)
    peer._enqueue_audio("music", samples, flushes)

    assert set(peer._audio_bufs) == {"music"}


def test_what_a_flush_drops_is_not_counted_as_dropped_media() -> None:
    peer, _, _ = _wired_peer()
    for _ in range(3):
        peer.send_media(_av_bundle())
    peer._push_bundle(_av_bundle())

    peer.flush_media()

    assert (peer._dropped_bundles, peer._dropped_samples) == (0, 0)


def test_the_feed_loop_pushes_through_a_flush_without_a_gap() -> None:
    peer, _, audio = _wired_peer()
    for _ in range(20):
        peer._push_bundle(_av_bundle())
    thread = threading.Thread(target=peer._audio_feed_loop, daemon=True)

    thread.start()
    time.sleep(0.05)
    peer.flush_media()
    time.sleep(0.1)
    peer._stop_event.set()
    thread.join(timeout=1.0)

    assert not thread.is_alive()
    # 150 ms of 10 ms ticks, with headroom for a loaded scheduler, every one a full frame.
    assert len(audio.pushed) >= 10
    assert all(len(pcm) == _AUDIO_FRAME_SAMPLES * 2 for pcm, _, _ in audio.pushed)
    assert audio.pushed[-1][0] == _AUDIO_SILENT_FRAME


# ── Several audio tracks ─────────────────────────────────────────────────────


def _two_audio_peer() -> tuple[WebRTCPeer, _FakeAudioTrack, _FakeAudioTrack]:
    peer = WebRTCPeer()
    voice, music = _FakeAudioTrack(), _FakeAudioTrack()
    for name, track in (("voice", voice), ("music", music)):
        peer._out_tracks[name] = cast(Any, track)
    return peer, voice, music


def _two_audio_bundle(voice_value: int = 111, music_value: int = 222) -> MediaBundle:
    def info(name: str) -> TrackInfo:
        return TrackInfo(name=name, kind=TrackKind.AUDIO, direction=TrackDirection.OUT)

    return MediaBundle(
        tracks={
            "voice": TrackData(
                info=info("voice"),
                data=np.full((1, _AUDIO_FRAME_SAMPLES), voice_value, np.int16),
            ),
            "music": TrackData(
                info=info("music"),
                data=np.full((1, _AUDIO_FRAME_SAMPLES), music_value, np.int16),
            ),
        }
    )


def test_each_audio_track_buffers_on_its_own() -> None:
    """Sharing one buffer would splice the tracks together in time."""
    peer, _, _ = _two_audio_peer()

    peer._push_bundle(_two_audio_bundle())

    assert peer._audio_bufs["voice"].size == _AUDIO_FRAME_SAMPLES
    assert peer._audio_bufs["music"].size == _AUDIO_FRAME_SAMPLES


def test_each_audio_track_gets_only_its_own_samples() -> None:
    peer, voice, music = _two_audio_peer()
    peer._push_bundle(_two_audio_bundle())

    peer._push_audio_tick()

    assert (
        np.frombuffer(voice.pushed[0][0], dtype=np.int16).tolist() == [111] * _AUDIO_FRAME_SAMPLES
    )
    assert (
        np.frombuffer(music.pushed[0][0], dtype=np.int16).tolist() == [222] * _AUDIO_FRAME_SAMPLES
    )


def test_one_tick_feeds_every_audio_track_once() -> None:
    peer, voice, music = _two_audio_peer()
    peer._push_bundle(_two_audio_bundle())

    peer._push_audio_tick()

    assert len(voice.pushed) == 1
    assert len(music.pushed) == 1


def test_an_empty_track_falls_silent_while_the_other_plays() -> None:
    peer, voice, music = _two_audio_peer()
    _make_live(peer, voice, "voice")
    _make_live(peer, music, "music")
    peer._enqueue_audio("voice", np.full(_AUDIO_FRAME_SAMPLES, 111, np.int16))

    peer._push_audio_tick()

    assert voice.pushed[0][0] != _AUDIO_SILENT_FRAME
    assert music.pushed[0][0] == _AUDIO_SILENT_FRAME
    assert peer._silence_frames == {"music": 1}


def test_pausing_one_audio_track_leaves_the_other_playing() -> None:
    peer, voice, music = _two_audio_peer()

    peer.pause_track("voice")
    peer._push_bundle(_two_audio_bundle())
    peer._push_audio_tick()

    assert voice.pushed[0][0] == _AUDIO_SILENT_FRAME  # the clock, not the audio
    assert music.pushed[0][0] != _AUDIO_SILENT_FRAME


def test_resuming_one_audio_track_leaves_the_other_undisturbed() -> None:
    peer, voice, music = _two_audio_peer()
    peer.pause_track("voice")
    peer._push_bundle(_two_audio_bundle())
    peer._push_audio_tick()

    peer.resume_track("voice")
    peer._push_bundle(_two_audio_bundle())
    peer._push_audio_tick()

    assert len(voice.pushed) == 2
    assert voice.pushed[1][0] != _AUDIO_SILENT_FRAME
    assert len(music.pushed) == 2


def test_the_under_production_warning_names_the_starved_track(
    caplog: pytest.LogCaptureFixture,
) -> None:
    peer, _, _ = _two_audio_peer()
    peer._last_silence_sample = (time.monotonic() - 1.0, {"voice": 0, "music": 0})
    peer._silence_frames = {"voice": 20, "music": 0}

    with caplog.at_level(logging.WARNING):
        peer._warn_on_audio_underrun()

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "'voice'" in warnings[0]


def test_the_feeder_leaves_the_video_tracks_alone() -> None:
    """The outbound tracks hold both kinds; only the audio ones are fed."""
    peer, video, audio = _wired_peer()
    _make_live(peer, audio)

    peer._push_audio_tick()

    assert video.pushed == []
    assert len(audio.pushed) == 1
    assert peer._silence_frames == {"a": 1}


def test_media_health_totals_the_silence_of_every_track() -> None:
    peer, _, _ = _two_audio_peer()
    peer._silence_frames = {"voice": 12, "music": 5}

    assert peer._media_health().silence_frames == 17


def test_the_feeder_ignores_a_pause_on_a_track_that_is_not_its_own() -> None:
    peer, _, audio = _wired_peer()

    peer.pause_track("v")
    peer._push_bundle(_av_bundle())
    peer._push_audio_tick()

    assert len(audio.pushed) == 1


def test_audio_feed_loop_keeps_the_wire_fed_through_an_empty_buffer() -> None:
    peer, track = _audio_peer()
    _make_live(peer, track)
    thread = threading.Thread(target=peer._audio_feed_loop, daemon=True)

    thread.start()
    time.sleep(0.15)
    peer._stop_event.set()
    thread.join(timeout=1.0)

    assert not thread.is_alive()
    # 150 ms of 10 ms ticks, with generous headroom for a loaded scheduler.
    assert len(track.pushed) >= 5
    assert all(pcm == _AUDIO_SILENT_FRAME for pcm, _, _ in track.pushed)


# ── ICE configuration ────────────────────────────────────────────────────────


def test_build_rtc_config_maps_ice_servers() -> None:
    config = WebRtcConfig(
        ice_servers=(IceServer(urls=("turn:host:3478",), username="u", credential="p"),)
    )
    rtc = _build_rtc_config(config)
    assert len(rtc.ice_servers) == 1
    assert list(rtc.ice_servers[0].urls) == ["turn:host:3478"]
    assert rtc.ice_servers[0].username == "u"
    assert rtc.ice_servers[0].password == "p"


def test_build_rtc_config_without_servers_is_empty() -> None:
    assert list(_build_rtc_config(WebRtcConfig()).ice_servers) == []


def test_build_rtc_config_maps_relay_policy() -> None:
    config = WebRtcConfig(transport_policy=IceTransportPolicy.RELAY)
    assert _build_rtc_config(config).ice_transport_type == "relay"


def test_build_rtc_config_defaults_to_all_policy() -> None:
    assert _build_rtc_config(WebRtcConfig()).ice_transport_type == "all"


def test_build_rtc_config_maps_port_range() -> None:
    rtc = _build_rtc_config(WebRtcConfig(port_range=(10000, 10100)))
    assert (rtc.min_port, rtc.max_port) == (10000, 10100)


def test_build_rtc_config_leaves_port_range_at_default_when_unset() -> None:
    rtc = _build_rtc_config(WebRtcConfig())
    assert (rtc.min_port, rtc.max_port) == (0, 0)


# ── WARP ─────────────────────────────────────────────────────────────────────


def test_build_rtc_config_asks_for_snap_by_default() -> None:
    assert _build_rtc_config(WebRtcConfig()).sctp_snap is True


def test_build_rtc_config_leaves_snap_off_when_warp_is_off() -> None:
    assert _build_rtc_config(WebRtcConfig(warp=False)).sctp_snap is False


# The message limit and the queue limit the last recorded chunking request asked for.
_chunking_sizes: list[int] = []
# What the step frame codecs were told about NVDEC, in call order.
_step_nvdec: list[bool] = []


def _record_factory_builds(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Point the peer at a recording builder, returning what it is asked for.

    Each SPED flag is recorded as itself, each chunking request as
    ``"dc_chunking"`` and each NVDEC request as ``"nvdec"``, in call order; the
    sizes of the last chunking request are in ``_chunking_sizes``, and what the
    step frame codecs were told about NVDEC is in ``_step_nvdec``.
    """
    recorded: list[object] = []

    class _Builder:
        def with_dtls_in_stun(self, enabled: bool) -> None:
            recorded.append(enabled)

        def with_dc_chunking(self, *, max_message_size: int, send_buffer_limit: int) -> None:
            _chunking_sizes[:] = [max_message_size, send_buffer_limit]
            recorded.append("dc_chunking")

        def with_nvdec(self) -> None:
            recorded.append("nvdec")

        def build(self) -> object:
            return SimpleNamespace()

    _chunking_sizes.clear()
    _step_nvdec.clear()
    monkeypatch.setattr(peer_module, "_factory", None)
    monkeypatch.setattr(peer_module, "use_nvdec", _step_nvdec.append)
    monkeypatch.setattr(peer_module.rw, "PeerConnectionFactoryBuilder", _Builder)
    return recorded


@pytest.mark.parametrize("warp", [True, False])
def test_get_factory_carries_warp_into_sped(monkeypatch: pytest.MonkeyPatch, warp: bool) -> None:
    recorded = _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig(warp=warp, dc_chunking=False))
    assert recorded == [warp]


def test_get_factory_builds_the_engine_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine is process-wide, so the first connection's WARP setting is the one that sticks."""
    recorded = _record_factory_builds(monkeypatch)
    first = peer_module._get_factory(WebRtcConfig(warp=True))
    second = peer_module._get_factory(WebRtcConfig(warp=False, dc_chunking=False))
    assert first is second
    assert recorded == [True, "dc_chunking"]


def test_the_engine_decodes_in_software_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig())
    assert "nvdec" not in recorded
    assert _step_nvdec == [False]


def test_nvdec_reaches_the_engine_and_the_step_frame_codecs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig(nvdec=True))
    assert "nvdec" in recorded
    assert _step_nvdec == [True]


def test_the_first_connection_fixes_nvdec_for_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig(nvdec=True))
    peer_module._get_factory(WebRtcConfig(nvdec=False))
    assert recorded.count("nvdec") == 1
    assert _step_nvdec == [True]


# ── Data-channel chunking ────────────────────────────────────────────────────


def test_build_rtc_config_takes_part_in_chunking_by_default() -> None:
    assert _build_rtc_config(WebRtcConfig()).dc_chunking is True


def test_build_rtc_config_opts_the_connection_out_when_chunking_is_off() -> None:
    assert _build_rtc_config(WebRtcConfig(dc_chunking=False)).dc_chunking is False


@pytest.mark.parametrize("dc_chunking", [True, False])
def test_get_factory_offers_chunking_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, dc_chunking: bool
) -> None:
    recorded = _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig(dc_chunking=dc_chunking))
    assert ("dc_chunking" in recorded) is dc_chunking


def test_the_default_engine_keeps_64_mib_messages_and_a_128_mib_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig())
    assert _chunking_sizes == [64 << 20, 128 << 20]


@pytest.mark.parametrize(
    ("max_message_size", "send_buffer_limit"),
    [(256 << 10, 128 << 20), (64 << 20, 128 << 20), (96 << 20, 192 << 20), (1 << 30, 2 << 30)],
)
def test_the_engine_takes_the_configured_message_limit_and_queues_twice_it(
    monkeypatch: pytest.MonkeyPatch, max_message_size: int, send_buffer_limit: int
) -> None:
    """The queue holds one full message behind another, and never less than the engine's default."""
    _record_factory_builds(monkeypatch)
    peer_module._get_factory(WebRtcConfig(max_message_size=max_message_size))
    assert _chunking_sizes == [max_message_size, send_buffer_limit]


# ── Trickle ICE ──────────────────────────────────────────────────────────────


class _IceRecordingPc:
    def __init__(self) -> None:
        self.added: list[Any] = []

    async def add_ice_candidate(self, candidate: Any) -> None:
        self.added.append(candidate)


async def test_add_ice_forwards_a_real_candidate() -> None:
    peer = WebRTCPeer()
    pc = _IceRecordingPc()
    peer._pc = cast(Any, pc)

    candidate = IceCandidate("candidate:1 1 udp 2122260223 192.0.2.1 50000 typ host", "0", 0)
    await peer.add_ice(candidate)

    assert len(pc.added) == 1
    assert pc.added[0].candidate == candidate.candidate


async def test_add_ice_forwards_the_end_of_candidates_marker() -> None:
    """The empty marker reaches the binding, which accepts it as a no-op."""
    peer = WebRTCPeer()
    pc = _IceRecordingPc()
    peer._pc = cast(Any, pc)

    await peer.add_ice(IceCandidate(""))

    assert len(pc.added) == 1
    assert pc.added[0].candidate == ""


class _FakePeerConnection:
    def __init__(self) -> None:
        self.bitrate_calls: list[tuple[int, int, int]] = []

    async def set_bitrate(self, min_bps: int, start_bps: int, max_bps: int) -> None:
        self.bitrate_calls.append((min_bps, start_bps, max_bps))


async def test_apply_bitrate_limits_converts_kbps_to_bps_in_min_start_max_order() -> None:
    pc = _FakePeerConnection()
    config = WebRtcConfig(bwe_min_kbps=800, bwe_initial_kbps=3000, bwe_max_kbps=8000)

    await _apply_bitrate_limits(cast("rw.PeerConnection", pc), config)

    assert pc.bitrate_calls == [(800_000, 3_000_000, 8_000_000)]


# ── Video codec preferences ──────────────────────────────────────────────────


def test_video_codec_preferences_maps_known_names_in_order() -> None:
    config = WebRtcConfig(
        supported_video_codecs=({"codec": "VP9"}, {"codec": "H264"}, {"codec": "AV1"})
    )
    assert _video_codec_preferences(config) == [
        rw.VideoCodec.Vp9,
        rw.VideoCodec.H264,
        rw.VideoCodec.Av1,
    ]


def test_video_codec_preferences_skips_names_the_binding_does_not_recognize() -> None:
    config = WebRtcConfig(supported_video_codecs=({"codec": "VP8"}, {"codec": "Theora"}))
    assert _video_codec_preferences(config) == [rw.VideoCodec.Vp8]


def test_video_codec_preferences_defaults_to_the_documented_order() -> None:
    assert _video_codec_preferences(WebRtcConfig()) == [
        rw.VideoCodec.Vp9,
        rw.VideoCodec.Vp8,
        rw.VideoCodec.H264,
        rw.VideoCodec.Av1,
        rw.VideoCodec.H265,
    ]


class _FakeTransceiver:
    def __init__(self, kind: Any, mid: str | None) -> None:
        self._kind = kind
        self._mid = mid
        self.codec_preference_calls: list[list[Any]] = []
        self.track_calls: list[Any] = []
        self.direction_calls: list[Any] = []
        self.send_bitrate_calls: list[tuple[int | None, int | None]] = []

    def kind(self) -> Any:
        return self._kind

    def mid(self) -> str | None:
        return self._mid

    async def set_codec_preferences(self, codecs: list[Any]) -> None:
        self.codec_preference_calls.append(list(codecs))

    async def set_track(self, track: Any) -> None:
        self.track_calls.append(track)

    async def set_direction(self, direction: Any) -> None:
        self.direction_calls.append(direction)

    async def set_send_bitrate(self, min_bps: int | None, max_bps: int | None) -> None:
        self.send_bitrate_calls.append((min_bps, max_bps))


class _FakeTransceiverPeerConnection:
    def __init__(self, transceivers: list[_FakeTransceiver]) -> None:
        self._transceivers = transceivers

    async def transceivers(self) -> list[_FakeTransceiver]:
        return self._transceivers


class _FakeTrackFactory:
    def create_video_track(self, name: str) -> Any:
        return SimpleNamespace(name=name)

    def create_audio_track_with_options(self, name: str, *, source: Any = None) -> Any:
        return SimpleNamespace(name=name)


async def test_attach_out_tracks_applies_codec_preferences_to_every_video_transceiver() -> None:
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(supported_video_codecs=({"codec": "VP9"}, {"codec": "VP8"}))
    peer._track_by_mid = {
        "0": TrackInfo(name="cam", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
    }
    out_video = _FakeTransceiver(rw.MediaKind.Video, "0")
    in_video = _FakeTransceiver(rw.MediaKind.Video, "1")  # recvonly: not in _track_by_mid as OUT
    audio = _FakeTransceiver(rw.MediaKind.Audio, "2")
    pc: Any = _FakeTransceiverPeerConnection([out_video, in_video, audio])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    expected = [rw.VideoCodec.Vp9, rw.VideoCodec.Vp8]
    assert out_video.codec_preference_calls == [expected]
    assert in_video.codec_preference_calls == [expected]
    assert audio.codec_preference_calls == []
    assert out_video.track_calls  # the OUT mid still gets its sender track
    assert in_video.track_calls == []  # a receiving transceiver is untouched otherwise


async def test_attach_out_tracks_bounds_only_the_sending_transceivers() -> None:
    """The per-sender ceiling goes on senders, and only on senders.

    A recvonly transceiver's sender is the far end's, so bounding it here would
    be asking libwebrtc to cap a stream this process does not produce.
    """
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(sender_max_kbps=8000, sender_min_kbps=2000)
    peer._track_by_mid = {
        "0": TrackInfo(name="cam", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
    }
    out_video = _FakeTransceiver(rw.MediaKind.Video, "0")
    in_video = _FakeTransceiver(rw.MediaKind.Video, "1")
    pc: Any = _FakeTransceiverPeerConnection([out_video, in_video])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    # kbps in the config, bps at the binding — this is the one place that converts.
    assert out_video.send_bitrate_calls == [(2_000_000, 8_000_000)]
    assert in_video.send_bitrate_calls == []


async def test_an_audio_sender_is_not_given_a_bitrate_bound() -> None:
    """Audio senders are skipped, and libwebrtc makes that non-optional.

    The default this config lifts is the resolution-keyed video one, so there is
    no equivalent for an audio sender to clear — its bounds would apply, we just
    have no reason to set them. And an audio sender materialised from a remote
    offer has no encodings to write until the answer is applied,
    where a video one has them as soon as the transceiver exists: calling it
    here raised ``sender has no encodings`` and failed the whole negotiation,
    which is how this was found.
    """
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(sender_max_kbps=8000)
    peer._track_by_mid = {
        "0": TrackInfo(name="cam", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
        "1": TrackInfo(name="voice", kind=TrackKind.AUDIO, direction=TrackDirection.OUT),
    }
    video = _FakeTransceiver(rw.MediaKind.Video, "0")
    audio = _FakeTransceiver(rw.MediaKind.Audio, "1")
    pc: Any = _FakeTransceiverPeerConnection([video, audio])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert video.send_bitrate_calls == [(None, 8_000_000)]
    assert audio.send_bitrate_calls == []
    # The audio track is still created and attached — only the bound is skipped.
    assert audio.track_calls


async def test_an_unset_sender_bound_is_left_at_the_libwebrtc_default() -> None:
    """``0`` means "leave this alone", and must reach the binding as ``None``.

    Passing 0 through would ask for a hard cap of nothing — the one value that
    reads as a number and behaves as a mute.
    """
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(sender_max_kbps=10000, sender_min_kbps=0)
    peer._track_by_mid = {
        "0": TrackInfo(name="cam", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
    }
    video = _FakeTransceiver(rw.MediaKind.Video, "0")
    pc: Any = _FakeTransceiverPeerConnection([video])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert video.send_bitrate_calls == [(None, 10_000_000)]


async def test_attach_out_tracks_skips_set_codec_preferences_when_none_configured() -> None:
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(supported_video_codecs=({"codec": "Theora"},))
    video = _FakeTransceiver(rw.MediaKind.Video, None)
    pc: Any = _FakeTransceiverPeerConnection([video])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert video.codec_preference_calls == []


# ── Encoded step frames ──────────────────────────────────────────────────────


def _m_section(kind: str, mid: str, direction: str, codecs: list[tuple[int, str]]) -> str:
    """One m-section listing *codecs* as (payload type, rtpmap name), in that order."""
    pts = " ".join(str(pt) for pt, _ in codecs)
    lines = [f"m={kind} 9 UDP/TLS/RTP/SAVPF {pts}", f"a=mid:{mid}", f"a={direction}"]
    rate = "90000" if kind == "video" else "48000/2"
    lines += [f"a=rtpmap:{pt} {name}/{rate}" for pt, name in codecs]
    return "\r\n".join(lines) + "\r\n"


def _stepped_sdp(*sections: str, encoded: bool = True) -> str:
    session = "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n"
    if encoded:
        session += "a=x-reactor-encoded-step-frames\r\n"
    return session + "".join(sections)


# The client's offer: an output video section that prefers VP9, then H.264,
# then VP8; an input video section that prefers AV1, then H.264; and an output
# audio section.
_STEPPED_OFFER = _stepped_sdp(
    _m_section("video", "0", "recvonly", [(98, "VP9"), (99, "rtx"), (102, "H264"), (96, "VP8")]),
    _m_section("video", "1", "sendonly", [(45, "AV1"), (102, "H264"), (127, "H264")]),
    _m_section("audio", "2", "recvonly", [(111, "opus")]),
)

_STEPPED_TRACKS = {
    "0": TrackInfo(name="main_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
    "1": TrackInfo(name="webcam", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
    "2": TrackInfo(name="main_audio", kind=TrackKind.AUDIO, direction=TrackDirection.OUT),
}


def _stepped_peer(
    codecs: peer_module.StepFrameCodecs, *, offer: str = _STEPPED_OFFER
) -> WebRTCPeer:
    """A peer as negotiation leaves it after reading a stepped client's offer."""
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(supported_video_codecs=({"codec": "VP8"},))
    peer._track_by_mid = dict(_STEPPED_TRACKS)
    peer._offer_sdp = offer
    peer._step_frames_offered = True
    peer._step_codecs = codecs
    return peer


_ALL_STEP_CODECS = peer_module.StepFrameCodecs(
    encode=frozenset({"H264", "VP8", "VP9", "AV1"}),
    decode=frozenset({"H264", "VP8", "VP9", "AV1"}),
)


async def test_a_stepped_offer_leaves_its_output_sections_without_a_track() -> None:
    """No sender track, no RTP: a stepped session's frames travel in messages."""
    peer = _stepped_peer(_ALL_STEP_CODECS)
    out_video = _FakeTransceiver(rw.MediaKind.Video, "0")
    in_video = _FakeTransceiver(rw.MediaKind.Video, "1")
    out_audio = _FakeTransceiver(rw.MediaKind.Audio, "2")
    pc: Any = _FakeTransceiverPeerConnection([out_video, in_video, out_audio])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert out_video.track_calls == []
    assert out_audio.track_calls == []
    assert out_video.direction_calls == [rw.TransceiverDirection.SendOnly]
    assert out_audio.direction_calls == [rw.TransceiverDirection.SendOnly]
    assert out_video.send_bitrate_calls == []
    assert peer._out_tracks == {}
    assert in_video.track_calls == []
    assert in_video.direction_calls == []


async def test_a_stepped_offer_sends_no_media_even_once_a_track_is_resumed() -> None:
    peer = _stepped_peer(_ALL_STEP_CODECS)
    pc: Any = _FakeTransceiverPeerConnection([_FakeTransceiver(rw.MediaKind.Video, "0")])
    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    peer.resume_track("main_video")
    peer.send_media(_video_bundle("main_video"))

    assert peer._frame_queue.empty()


async def test_a_stepped_section_prefers_the_clients_codecs_in_the_clients_order() -> None:
    peer = _stepped_peer(_ALL_STEP_CODECS)
    out_video = _FakeTransceiver(rw.MediaKind.Video, "0")
    in_video = _FakeTransceiver(rw.MediaKind.Video, "1")
    pc: Any = _FakeTransceiverPeerConnection([out_video, in_video])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert out_video.codec_preference_calls == [
        [rw.VideoCodec.Vp9, rw.VideoCodec.H264, rw.VideoCodec.Vp8]
    ]
    assert in_video.codec_preference_calls == [[rw.VideoCodec.Av1, rw.VideoCodec.H264]]


async def test_a_stepped_section_keeps_only_the_codecs_its_direction_can_carry() -> None:
    """An output track needs a codec this process encodes; an input one, one it decodes."""
    peer = _stepped_peer(
        peer_module.StepFrameCodecs(encode=frozenset({"H264"}), decode=frozenset({"AV1"}))
    )
    out_video = _FakeTransceiver(rw.MediaKind.Video, "0")
    in_video = _FakeTransceiver(rw.MediaKind.Video, "1")
    pc: Any = _FakeTransceiverPeerConnection([out_video, in_video])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert out_video.codec_preference_calls == [[rw.VideoCodec.H264]]
    assert in_video.codec_preference_calls == [[rw.VideoCodec.Av1]]


async def test_a_stepped_section_without_a_shared_codec_takes_the_configured_order() -> None:
    peer = _stepped_peer(peer_module.StepFrameCodecs())
    out_video = _FakeTransceiver(rw.MediaKind.Video, "0")
    pc: Any = _FakeTransceiverPeerConnection([out_video])

    await peer._attach_out_tracks(pc, cast("Any", _FakeTrackFactory()))

    assert out_video.codec_preference_calls == [[rw.VideoCodec.Vp8]]


def test_each_track_takes_the_codec_its_answer_section_negotiated() -> None:
    peer = _stepped_peer(_ALL_STEP_CODECS)
    answer = _stepped_sdp(
        _m_section("video", "0", "sendonly", [(102, "H264"), (98, "VP9")]),
        _m_section("video", "1", "recvonly", [(45, "AV1"), (102, "H264")]),
        _m_section("audio", "2", "sendonly", [(111, "opus")]),
        encoded=False,
    )

    encodings = peer._negotiated_step_frame_encodings(answer)

    assert peer._step_frames_answered
    assert encodings == {
        "main_video": peer_module.step_pb2.FRAME_ENCODING_H264,
        "webcam": peer_module.step_pb2.FRAME_ENCODING_AV1,
        "main_audio": peer_module.step_pb2.FRAME_ENCODING_RAW,
    }


def test_a_section_whose_negotiated_codec_cannot_carry_step_frames_makes_the_connection_raw() -> (
    None
):
    """VP9 here decodes but does not encode, so the output track cannot carry it.

    The client reads VP9 from the answer as well, so the answer leaves the
    attribute out and both peers read every track as raw.
    """
    peer = _stepped_peer(
        peer_module.StepFrameCodecs(encode=frozenset({"H264"}), decode=frozenset({"VP9"}))
    )
    answer = _stepped_sdp(
        _m_section("video", "0", "sendonly", [(98, "VP9"), (102, "H264")]),
        _m_section("video", "1", "recvonly", [(98, "VP9")]),
        encoded=False,
    )

    encodings = peer._negotiated_step_frame_encodings(answer)

    assert set(encodings.values()) == {peer_module.step_pb2.FRAME_ENCODING_RAW}
    assert set(encodings) == {"main_video", "webcam", "main_audio"}
    assert not peer._step_frames_answered


def test_a_section_that_negotiated_a_codec_outside_the_wire_makes_the_connection_raw() -> None:
    peer = _stepped_peer(_ALL_STEP_CODECS)
    answer = _stepped_sdp(
        _m_section("video", "0", "sendonly", [(102, "H264")]),
        _m_section("video", "1", "recvonly", [(102, "H264")]),
        _m_section("video", "3", "recvonly", [(96, "H265")]),
        encoded=False,
    )
    peer._track_by_mid["3"] = TrackInfo(
        name="depth", kind=TrackKind.VIDEO, direction=TrackDirection.IN
    )

    encodings = peer._negotiated_step_frame_encodings(answer)

    assert set(encodings.values()) == {peer_module.step_pb2.FRAME_ENCODING_RAW}
    assert not peer._step_frames_answered


def test_every_track_is_raw_without_step_frame_codecs() -> None:
    """An offer without the attribute leaves the peer with no codecs to carry step frames in."""
    peer = WebRTCPeer()
    peer._track_by_mid = dict(_STEPPED_TRACKS)
    answer = _stepped_sdp(
        _m_section("video", "0", "sendonly", [(102, "H264")]),
        _m_section("video", "1", "recvonly", [(102, "H264")]),
        encoded=False,
    )

    peer._step_frame_encodings = peer._negotiated_step_frame_encodings(answer)

    assert set(peer.step_frame_encodings.values()) == {peer_module.step_pb2.FRAME_ENCODING_RAW}
    assert set(peer.step_frame_encodings) == {"main_video", "webcam", "main_audio"}


def test_step_frame_codecs_are_empty_and_warn_when_the_capabilities_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _Broken:
        def capabilities(self) -> Any:
            raise RuntimeError("no codec backend")

    monkeypatch.setattr(peer_module, "video_codecs", _Broken)
    peer_module._step_frame_codecs.cache_clear()
    try:
        with caplog.at_level("WARNING", logger=peer_module.logger.name):
            assert not peer_module._step_frame_codecs()
    finally:
        peer_module._step_frame_codecs.cache_clear()
    assert "step frames stay raw" in caplog.text


def test_step_frame_codecs_read_the_real_bindings_capabilities() -> None:
    """The pinned binding's codec names resolve, and VP8 is carried both ways everywhere."""
    peer_module._step_frame_codecs.cache_clear()
    try:
        codecs = peer_module._step_frame_codecs()
    finally:
        peer_module._step_frame_codecs.cache_clear()

    assert "VP8" in codecs.encode
    assert "VP8" in codecs.decode


def test_step_frame_codecs_read_each_direction_from_the_bindings_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Capabilities:
        def can_encode(self, codec: Any) -> bool:
            return codec == rw.VideoCodec.H264

        def can_decode(self, codec: Any) -> bool:
            return codec in (rw.VideoCodec.H264, rw.VideoCodec.Vp9)

    class _VideoCodecs:
        def capabilities(self) -> _Capabilities:
            return _Capabilities()

    monkeypatch.setattr(peer_module, "video_codecs", _VideoCodecs)
    peer_module._step_frame_codecs.cache_clear()
    try:
        codecs = peer_module._step_frame_codecs()
    finally:
        peer_module._step_frame_codecs.cache_clear()

    assert codecs == peer_module.StepFrameCodecs(
        encode=frozenset({"H264"}), decode=frozenset({"H264", "VP9"})
    )


# ── State classification ─────────────────────────────────────────────────────


def test_is_terminal_state() -> None:
    assert _is_terminal_state(rw.PeerConnectionState.Disconnected)
    assert _is_terminal_state(rw.PeerConnectionState.Failed)
    assert _is_terminal_state(rw.PeerConnectionState.Closed)
    assert not _is_terminal_state(rw.PeerConnectionState.Connected)
    assert not _is_terminal_state(rw.PeerConnectionState.New)
    assert not _is_terminal_state(rw.PeerConnectionState.Connecting)


# ── Inbound track naming ─────────────────────────────────────────────────────


def test_inbound_name_matches_metadata_by_kind_order() -> None:
    in_tracks = [
        TrackInfo(name="cam", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
        TrackInfo(name="mic", kind=TrackKind.AUDIO, direction=TrackDirection.IN),
    ]
    assert WebRTCPeer._inbound_name(in_tracks, TrackKind.VIDEO, 0) == "cam"
    assert WebRTCPeer._inbound_name(in_tracks, TrackKind.AUDIO, 0) == "mic"


def test_inbound_name_falls_back_when_unmapped() -> None:
    assert WebRTCPeer._inbound_name([], TrackKind.VIDEO, 2) == "video-3"


# ── Stats mapping ─────────────────────────────────────────────────────────────


def test_stats_from_report_maps_tracks_and_rtt() -> None:
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "0": TrackInfo(name="out_v", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
        "1": TrackInfo(name="in_v", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
    }
    report: Any = SimpleNamespace(
        outbound_rtp=[
            SimpleNamespace(
                mid="0",
                codec_mime_type="video/VP9",
                target_bitrate_bps=1_500_000.0,
                frames_per_second=29.5,
                frame_width=1280,
                frame_height=720,
                packets_sent=417,
                packets_lost=5,
                retransmitted_packets_sent=9,
                bytes_sent=120_000,
                frames_sent=310,
                frames_encoded=312,
                total_encode_time_s=0.624,
                round_trip_time_s=0.18,
                fraction_lost=0.02,
                nack_count=23,
                pli_count=2,
                fir_count=1,
            )
        ],
        inbound_rtp=[
            SimpleNamespace(
                mid="1",
                codec_mime_type="video/VP8",
                frames_per_second=24.0,
                frame_width=640,
                frame_height=360,
                packets_received=200,
                packets_lost=3,
                bytes_received=48_000,
                frames_decoded=150,
                frames_dropped=2,
                nack_count=7,
                pli_count=4,
                fir_count=0,
                jitter_s=0.02,
                total_decode_time_s=0.3,
                jitter_buffer_emitted_count=148,
                jitter_buffer_delay_s=1.8,
                timing_frame=SimpleNamespace(
                    rtp_timestamp=90_000,
                    sender=SimpleNamespace(
                        capture_ms=1_000,
                        encode_start_ms=1_001,
                        encode_finish_ms=1_004,
                        packetization_finish_ms=1_004,
                        pacer_exit_ms=1_007,
                    ),
                ),
            )
        ],
        candidate_pairs=[
            SimpleNamespace(
                nominated=True,
                current_round_trip_time_s=0.05,
                available_outgoing_bitrate_bps=2_400_000.0,
            )
        ],
    )
    stats = peer._stats_from_report(report)

    assert stats.rtt_seconds == 0.05
    assert stats.available_outgoing_bitrate_bps == 2_400_000.0
    out = next(t for t in stats.tracks if t.direction is TrackDirection.OUT)
    assert out.name == "out_v"
    assert out.packets_sent == 417
    # Outbound loss comes from the receiver's report about us, which is the only
    # place it exists: this side cannot see what the network dropped.
    assert out.packets_lost == 5
    assert out.retransmitted_packets_sent == 9
    assert out.bytes_sent == 120_000
    assert out.frames_sent == 310
    # The round trip media took, measured by the receiver, is a different number
    # from the round trip of the ICE checks on the pair.
    assert out.rtt_seconds == 0.18
    assert out.loss_ratio == 0.02
    # What the receiver asked us for, which only the sender's own stats carry.
    assert out.nacks == 23
    # A PLI and a FIR are the same request in two codec dialects, so they are
    # summed rather than left for every reader to add up.
    assert out.keyframe_requests == 3
    inbound = next(t for t in stats.tracks if t.direction is TrackDirection.IN)
    assert inbound.name == "in_v"
    assert inbound.packets_received == 200
    assert inbound.packets_lost == 3
    assert inbound.bytes_received == 48_000
    assert inbound.frames_decoded == 150
    assert inbound.frames_dropped == 2
    assert inbound.nacks == 7
    assert inbound.keyframe_requests == 4
    assert inbound.jitter == 0.02
    # The running totals each stage's time is read from.
    assert (out.frames_encoded, out.encode_seconds) == (312, 0.624)
    assert inbound.decode_seconds == 0.3
    assert (inbound.jitter_buffer_frames, inbound.jitter_buffer_seconds) == (148, 1.8)
    # The sender's own stages, from the stamps it put on a timing frame.
    assert inbound.timing_frame == SenderTiming(
        rtp_timestamp=90_000, encode_wait_ms=1.0, packetize_ms=0.0, pacer_ms=3.0
    )
    assert (out.kind, out.codec, out.target_bitrate_bps) == (
        TrackKind.VIDEO,
        "video/VP9",
        1_500_000.0,
    )
    assert (out.frames_per_second, out.frame_width, out.frame_height) == (29.5, 1280, 720)
    assert (inbound.kind, inbound.codec) == (TrackKind.VIDEO, "video/VP8")
    assert (inbound.frames_per_second, inbound.frame_width, inbound.frame_height) == (
        24.0,
        640,
        360,
    )


def _rtp(mid: str | None, **counts: Any) -> SimpleNamespace:
    """An RTP stream sample with every field the mapping reads, zeroed unless given."""
    fields: dict[str, Any] = {
        "mid": mid,
        "codec_mime_type": None,
        "target_bitrate_bps": 0.0,
        "frames_per_second": 0.0,
        "frame_width": 0,
        "frame_height": 0,
        "packets_sent": 0,
        "packets_received": 0,
        "packets_lost": 0,
        "retransmitted_packets_sent": 0,
        "bytes_sent": 0,
        "bytes_received": 0,
        "frames_sent": 0,
        "frames_encoded": 0,
        "total_encode_time_s": 0.0,
        "frames_decoded": 0,
        "total_decode_time_s": 0.0,
        "jitter_buffer_emitted_count": 0,
        "jitter_buffer_delay_s": 0.0,
        "timing_frame": None,
        "frames_dropped": 0,
        "round_trip_time_s": 0.0,
        "fraction_lost": 0.0,
        "nack_count": 0,
        "pli_count": 0,
        "fir_count": 0,
        "jitter_s": 0.0,
    }
    fields.update(counts)
    return SimpleNamespace(**fields)


def test_stats_from_report_matches_streams_to_tracks_by_mid() -> None:
    # Two tracks per direction, with libwebrtc listing the streams in a
    # different order from the track map: each stream still lands on the
    # track its transceiver carries.
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "0": TrackInfo(name="main_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
        "1": TrackInfo(name="main_audio", kind=TrackKind.AUDIO, direction=TrackDirection.OUT),
        "2": TrackInfo(name="webcam", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
        "3": TrackInfo(name="mic", kind=TrackKind.AUDIO, direction=TrackDirection.IN),
    }
    report: Any = SimpleNamespace(
        outbound_rtp=[
            _rtp("1", codec_mime_type="audio/opus", packets_sent=50, frames_per_second=0.0),
            _rtp("0", codec_mime_type="video/VP9", packets_sent=400, frames_per_second=30.0),
        ],
        inbound_rtp=[
            _rtp("3", codec_mime_type="audio/opus", packets_received=60),
            _rtp("2", codec_mime_type="video/VP8", packets_received=300, frame_width=640),
        ],
        candidate_pairs=[],
    )

    by_name = {t.name: t for t in peer._stats_from_report(report).tracks}

    assert by_name["main_video"].packets_sent == 400
    assert by_name["main_video"].codec == "video/VP9"
    assert by_name["main_video"].frames_per_second == 30.0
    assert by_name["main_audio"].packets_sent == 50
    assert by_name["main_audio"].codec == "audio/opus"
    assert by_name["webcam"].packets_received == 300
    assert by_name["webcam"].frame_width == 640
    assert by_name["mic"].packets_received == 60
    # An audio track has no frames, so the video-only fields stay unset rather
    # than reading as a zero-sized, zero-rate picture.
    assert by_name["main_audio"].frames_per_second is None
    assert by_name["mic"].frame_width is None
    assert by_name["mic"].kind is TrackKind.AUDIO
    # libwebrtc reports zero frames for audio, which is no count either.
    assert by_name["main_audio"].frames_sent is None
    assert (by_name["mic"].frames_decoded, by_name["mic"].frames_dropped) == (None, None)
    assert by_name["main_video"].frames_sent == 0
    assert by_name["webcam"].frames_decoded == 0


def test_stats_from_report_reads_no_frame_size_or_rate_before_one_is_measured() -> None:
    # libwebrtc reports a frame size of zero until a frame has been encoded or
    # decoded, a frame rate of zero while it has measured none, and a target
    # bitrate of zero before the encoder runs; none is a reading of a 0x0
    # picture, a stopped stream or an encoder asked for nothing.
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "0": TrackInfo(name="main_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
        "1": TrackInfo(name="webcam", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
    }
    report: Any = SimpleNamespace(
        outbound_rtp=[
            _rtp("0", frame_width=0, frame_height=0, frames_per_second=0.0, target_bitrate_bps=0.0)
        ],
        inbound_rtp=[_rtp("1", frame_width=0, frame_height=0, frames_per_second=0.0)],
        candidate_pairs=[],
    )

    tracks = peer._stats_from_report(report).tracks
    assert [track.name for track in tracks] == ["main_video", "webcam"]
    for track in tracks:
        assert (track.frame_width, track.frame_height) == (None, None), track.name
        assert track.frames_per_second is None, track.name
        assert track.target_bitrate_bps is None, track.name


def test_stats_from_report_skips_streams_without_a_mapped_track() -> None:
    # A stream with no mid yet, one on a transceiver no track was declared
    # on, and one whose mid names a track of the other direction all have no
    # track to report under.
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "0": TrackInfo(name="main_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
    }
    report: Any = SimpleNamespace(
        outbound_rtp=[_rtp(None, packets_sent=1), _rtp("9", packets_sent=2)],
        inbound_rtp=[_rtp("0", packets_received=3)],
        candidate_pairs=[],
    )

    assert peer._stats_from_report(report).tracks == ()


def test_stats_from_report_reads_only_the_nominated_pair() -> None:
    # ICE keeps every pair it ever checked. A pair that succeeded but was not
    # selected describes a path no media is taking.
    peer = WebRTCPeer()
    peer._track_by_mid = {}
    report: Any = SimpleNamespace(
        outbound_rtp=[],
        inbound_rtp=[],
        candidate_pairs=[
            SimpleNamespace(
                nominated=False,
                current_round_trip_time_s=0.9,
                available_outgoing_bitrate_bps=100.0,
            ),
            SimpleNamespace(
                nominated=True,
                current_round_trip_time_s=0.04,
                available_outgoing_bitrate_bps=3_000_000.0,
            ),
        ],
    )

    stats = peer._stats_from_report(report)

    assert stats.rtt_seconds == 0.04
    assert stats.available_outgoing_bitrate_bps == 3_000_000.0


def test_stats_from_report_ignores_negative_packet_loss() -> None:
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "1": TrackInfo(name="in_v", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
    }
    report: Any = SimpleNamespace(
        outbound_rtp=[],
        inbound_rtp=[
            SimpleNamespace(
                mid="1",
                codec_mime_type=None,
                frames_per_second=0.0,
                frame_width=0,
                frame_height=0,
                packets_received=10,
                packets_lost=-4,
                bytes_received=1_000,
                frames_decoded=8,
                frames_dropped=0,
                nack_count=0,
                pli_count=0,
                fir_count=0,
                jitter_s=0.0,
                total_decode_time_s=0.0,
                jitter_buffer_emitted_count=0,
                jitter_buffer_delay_s=0.0,
                timing_frame=None,
            )
        ],
        candidate_pairs=[],
    )
    stats = peer._stats_from_report(report)
    assert stats.rtt_seconds is None
    assert stats.available_outgoing_bitrate_bps is None
    assert stats.tracks[0].packets_lost == 0


def test_stats_from_report_waits_for_the_receivers_first_report() -> None:
    # libwebrtc holds the round trip at zero until the receiver has reported, and
    # the loss fraction reads zero over the same gap. Reporting that zero would
    # claim a clean path on a stream nobody has said anything about yet.
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "0": TrackInfo(name="out_v", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
    }
    report: Any = SimpleNamespace(
        outbound_rtp=[
            SimpleNamespace(
                mid="0",
                codec_mime_type=None,
                target_bitrate_bps=0.0,
                frames_per_second=0.0,
                frame_width=0,
                frame_height=0,
                packets_sent=40,
                packets_lost=0,
                retransmitted_packets_sent=0,
                bytes_sent=9_000,
                frames_sent=12,
                frames_encoded=12,
                total_encode_time_s=0.03,
                round_trip_time_s=0.0,
                fraction_lost=0.0,
                nack_count=0,
                pli_count=0,
                fir_count=0,
            )
        ],
        inbound_rtp=[],
        candidate_pairs=[],
    )

    out = peer._stats_from_report(report).tracks[0]

    assert out.rtt_seconds is None
    assert out.loss_ratio is None
    # What this side counted itself is there regardless.
    assert out.packets_sent == 40


def test_stats_report_carries_the_outbound_media_counters() -> None:
    peer = WebRTCPeer()
    peer._silence_frames = {"a": 12}
    peer._dropped_samples = 480
    peer._dropped_bundles = 2
    report: Any = SimpleNamespace(outbound_rtp=[], inbound_rtp=[], candidate_pairs=[])

    media = peer._stats_from_report(report).media

    assert media.silence_frames == 12
    assert media.dropped_samples == 480
    assert media.dropped_bundles == 2


async def test_stats_on_a_closed_peer_still_reports_media_counters() -> None:
    peer = WebRTCPeer()
    peer._silence_frames = {"a": 3}

    stats = await peer.stats()

    assert stats.media.silence_frames == 3


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_underrun_warning_needs_a_baseline_sample(caplog: pytest.LogCaptureFixture) -> None:
    peer = WebRTCPeer()
    peer._silence_frames = {"a": 10_000}

    with caplog.at_level(logging.WARNING):
        peer._warn_on_audio_underrun()

    assert _warnings(caplog) == []


def test_underrun_warning_fires_once_silence_dominates_the_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    peer = WebRTCPeer()
    # A second of frames, a fifth of it silence the runtime inserted.
    peer._last_silence_sample = (time.monotonic() - 1.0, {"a": 0})
    peer._silence_frames = {"a": 20}

    with caplog.at_level(logging.WARNING):
        peer._warn_on_audio_underrun()

    assert len(_warnings(caplog)) == 1
    assert "below real time" in _warnings(caplog)[0]


def test_underrun_warning_stays_quiet_for_an_occasional_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    peer = WebRTCPeer()
    peer._last_silence_sample = (time.monotonic() - 1.0, {"a": 0})
    peer._silence_frames = {"a": 2}

    with caplog.at_level(logging.WARNING):
        peer._warn_on_audio_underrun()

    assert _warnings(caplog) == []


# ── Connected: the peer and both channels ────────────────────────────────────


def _connecting_peer() -> tuple[WebRTCPeer, list[int]]:
    """A peer with a running loop whose connected callback counts its firings."""
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    fired: list[int] = []
    peer.on_connected(lambda: fired.append(1))
    return peer, fired


async def _settle() -> None:
    await asyncio.sleep(0.01)


async def test_a_connected_peer_alone_is_not_connected() -> None:
    """The channels open after the peer connection does; a frame sent then is lost."""
    peer, fired = _connecting_peer()

    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    await _settle()

    assert fired == []


async def test_connected_fires_once_the_peer_and_both_channels_are_up() -> None:
    peer, fired = _connecting_peer()
    data: Any = _FakeChannel("data")
    control: Any = _FakeChannel("control")

    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_data_channel(data)
    await _settle()
    assert fired == [], "the data channel alone is not enough"

    peer._on_data_channel(control)
    await _settle()

    assert fired == [1]
    peer.send_message(b"hello")
    peer.send_control(b"\x01")
    assert data.sent == [(b"hello", True)]
    assert control.sent == [(b"\x01", True)]


async def test_channels_that_open_before_the_peer_connects_count() -> None:
    peer, fired = _connecting_peer()

    peer._on_data_channel(cast(Any, _FakeChannel("control")))
    peer._on_data_channel(cast(Any, _FakeChannel("data")))
    await _settle()
    assert fired == []

    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    await _settle()

    assert fired == [1]


async def test_a_channel_handed_over_still_connecting_counts_when_it_opens() -> None:
    peer, fired = _connecting_peer()
    data = _FakeChannel("data", state=rw.DataChannelState.Connecting)

    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_data_channel(cast(Any, _FakeChannel("control")))
    peer._on_data_channel(cast(Any, data))
    await _settle()
    assert fired == []

    data.open()
    await _settle()

    assert fired == [1]


async def test_connected_fires_only_once() -> None:
    peer, fired = _connecting_peer()
    data = _FakeChannel("data")

    peer._on_data_channel(cast(Any, data))
    peer._on_data_channel(cast(Any, _FakeChannel("control")))
    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    data.open()
    await _settle()

    assert fired == [1]


async def test_a_channel_that_closed_again_before_the_peer_connected_does_not_count() -> None:
    """Readiness follows the channel's current state, not its first open."""
    peer, fired = _connecting_peer()
    data = _FakeChannel("data")

    peer._on_data_channel(cast(Any, data))
    peer._on_data_channel(cast(Any, _FakeChannel("control")))
    data.close()
    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    await _settle()
    assert fired == []

    data.open()
    await _settle()

    assert fired == [1]


async def test_a_channel_opening_after_the_wire_is_lost_does_not_connect() -> None:
    peer, fired = _connecting_peer()
    peer.on_disconnect(lambda: None)
    data = _FakeChannel("data", state=rw.DataChannelState.Connecting)

    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_data_channel(cast(Any, _FakeChannel("control")))
    peer._on_data_channel(cast(Any, data))
    peer._report_loss()
    data.open()
    await _settle()

    assert fired == []


# ── Failures before the peer connection ever connects ────────────────────────

_EARLY_FAILURES = [rw.PeerConnectionState.Failed, rw.PeerConnectionState.Disconnected]


def _watched_peer(negotiation_timeout: float = 30.0) -> tuple[WebRTCPeer, list[str]]:
    """A peer with a running loop whose connected and disconnect callbacks log in order."""
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer._config = WebRtcConfig(negotiation_timeout=negotiation_timeout)
    events: list[str] = []
    peer.on_connected(lambda: events.append("connected"))
    peer.on_disconnect(lambda: events.append("disconnect"))
    return peer, events


@pytest.mark.parametrize("state", _EARLY_FAILURES)
async def test_a_failure_before_connecting_is_left_to_the_negotiation_deadline(
    state: rw.PeerConnectionState, caplog: pytest.LogCaptureFixture
) -> None:
    """An ICMP unreachable fails the only pair at once; a later pair can still connect."""
    peer, events = _watched_peer()

    with caplog.at_level(logging.INFO, logger=peer_module.__name__):
        peer._on_connection_state_change(state)
        await _settle()

    assert events == []
    assert not peer._stop_event.is_set()
    assert any(
        r.levelno == logging.INFO and "before it connected" in r.getMessage()
        for r in caplog.records
    )


async def test_a_peer_that_recovers_from_an_early_failure_connects_and_stays_up() -> None:
    """The sequence libwebrtc reports when a dead pair fails before a live one connects."""
    peer, events = _watched_peer()

    peer._on_connection_state_change(rw.PeerConnectionState.Connecting)
    peer._on_connection_state_change(rw.PeerConnectionState.Failed)
    await _settle()
    peer._on_connection_state_change(rw.PeerConnectionState.Connecting)
    _open_wire(peer)
    await _settle()

    assert events == ["connected"]
    assert not peer._stop_event.is_set()


@pytest.mark.parametrize("deadline", [0.0, -1.0])
@pytest.mark.parametrize("state", _EARLY_FAILURES)
async def test_without_a_negotiation_deadline_an_early_failure_ends_the_wire_at_once(
    state: rw.PeerConnectionState, deadline: float
) -> None:
    """Nothing else would ever close the connection, so it is lost as soon as it fails."""
    peer, events = _watched_peer(negotiation_timeout=deadline)

    peer._on_connection_state_change(state)
    await _settle()

    assert events == ["disconnect"]


async def test_closed_before_connecting_ends_the_wire_at_once() -> None:
    """Closed means the connection itself was shut, which nothing recovers from."""
    peer, events = _watched_peer()

    peer._on_connection_state_change(rw.PeerConnectionState.Closed)
    await _settle()

    assert events == ["disconnect"]


async def test_closed_after_an_early_failure_ends_the_wire_at_once() -> None:
    peer, events = _watched_peer()

    peer._on_connection_state_change(rw.PeerConnectionState.Failed)
    await _settle()
    peer._on_connection_state_change(rw.PeerConnectionState.Closed)
    await _settle()

    assert events == ["disconnect"]


@pytest.mark.parametrize("state", _EARLY_FAILURES)
async def test_a_failure_after_connecting_ends_the_wire_at_once(
    state: rw.PeerConnectionState,
) -> None:
    """A wire that was up and went down is lost now, as before."""
    peer, events = _watched_peer()
    _open_wire(peer)
    await _settle()

    peer._on_connection_state_change(state)
    await _settle()

    assert events == ["connected", "disconnect"]


async def test_a_peer_connection_that_connected_before_its_channels_opened_is_lost_at_once() -> (
    None
):
    """Only ICE that never connected is left to the deadline, not channels slow to open."""
    peer, events = _watched_peer()

    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_connection_state_change(rw.PeerConnectionState.Failed)
    await _settle()

    assert events == ["disconnect"]


async def test_a_failure_after_recovering_ends_the_wire_at_once() -> None:
    peer, events = _watched_peer()

    peer._on_connection_state_change(rw.PeerConnectionState.Failed)
    await _settle()
    _open_wire(peer)
    await _settle()
    peer._on_connection_state_change(rw.PeerConnectionState.Failed)
    await _settle()

    assert events == ["connected", "disconnect"]


async def test_an_early_failure_reported_from_a_libwebrtc_thread_waits() -> None:
    """libwebrtc calls the observer on its own thread, never on the loop."""
    peer, events = _watched_peer()

    for target, args in (
        (peer._on_connection_state_change, (rw.PeerConnectionState.Failed,)),
        (_open_wire, (peer,)),
    ):
        thread = threading.Thread(target=target, args=args)
        thread.start()
        thread.join()
        await _settle()

    assert events == ["connected"]


@pytest.mark.parametrize("state", _EARLY_FAILURES)
async def test_an_early_failure_after_the_peer_stopped_is_ignored(
    state: rw.PeerConnectionState, caplog: pytest.LogCaptureFixture
) -> None:
    """A reconnect or the deadline stopped the peer while libwebrtc's callback was in flight."""
    peer, events = _watched_peer()
    peer._stop_event.set()

    with caplog.at_level(logging.DEBUG, logger=peer_module.__name__):
        peer._on_connection_state_change(state)
        await _settle()

    assert events == []
    assert not any("waiting for another candidate pair" in r.getMessage() for r in caplog.records)
    assert not any("connection state changed" in r.getMessage() for r in caplog.records)


async def test_a_connected_state_after_the_peer_stopped_does_not_connect_it() -> None:
    peer, events = _watched_peer()
    peer._stop_event.set()

    _open_wire(peer)
    await _settle()

    assert events == []
    assert not peer._peer_connected
    assert not peer._ever_connected


# ── Frames that arrive before the wire is open ───────────────────────────────


def _recording_peer() -> tuple[WebRTCPeer, list[tuple[str, Any]]]:
    """A peer whose connected, message, and ping callbacks log into one ordered list."""
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    events: list[tuple[str, Any]] = []
    peer.on_connected(lambda: events.append(("connected", None)))
    peer.on_message(
        lambda payload, version, channel: events.append(("message", (payload, version, channel)))
    )
    peer.on_ping(lambda: events.append(("ping", None)))
    return peer, events


def _open_wire(peer: WebRTCPeer) -> None:
    peer._on_connection_state_change(rw.PeerConnectionState.Connected)
    peer._on_data_channel(cast(Any, _FakeChannel("control")))
    peer._on_data_channel(cast(Any, _FakeChannel("data")))


async def test_a_frame_before_the_wire_opens_waits_for_it() -> None:
    peer, events = _recording_peer()

    peer._make_message_sink(Channel.CONTROL)(b'{"type": "hello"}', True)
    await _settle()

    assert events == []


async def test_a_held_frame_is_delivered_right_after_the_connected_callback() -> None:
    peer, events = _recording_peer()

    peer._make_message_sink(Channel.CONTROL)(b'{"type": "hello"}', True)
    _open_wire(peer)
    await _settle()

    assert events == [
        ("connected", None),
        ("message", (b'{"type": "hello"}', ProtocolVersion.V1, Channel.CONTROL)),
        ("ping", None),
    ]


async def test_held_frames_keep_their_arrival_order_across_channels() -> None:
    peer, events = _recording_peer()
    control = peer._make_message_sink(Channel.CONTROL)
    data = peer._make_message_sink(Channel.DATA)

    control(b'{"n": 1}', True)
    data(b'{"n": 2}', True)
    control(b'{"n": 3}', True)
    _open_wire(peer)
    await _settle()

    messages = [detail for kind, detail in events if kind == "message"]
    assert [(payload, channel) for payload, _, channel in messages] == [
        (b'{"n": 1}', Channel.CONTROL),
        (b'{"n": 2}', Channel.DATA),
        (b'{"n": 3}', Channel.CONTROL),
    ]


async def test_a_frame_after_the_wire_opens_follows_the_held_ones() -> None:
    peer, events = _recording_peer()
    control = peer._make_message_sink(Channel.CONTROL)

    control(b'{"n": 1}', True)
    _open_wire(peer)
    control(b'{"n": 2}', True)
    await _settle()

    assert [kind for kind, _ in events] == ["connected", "message", "ping", "message", "ping"]
    payloads = [detail[0] for kind, detail in events if kind == "message"]
    assert payloads == [b'{"n": 1}', b'{"n": 2}']


async def test_held_frames_are_discarded_when_the_wire_is_lost() -> None:
    peer, events = _recording_peer()
    peer.on_disconnect(lambda: None)

    peer._make_message_sink(Channel.CONTROL)(b'{"type": "hello"}', True)
    peer._report_loss()
    _open_wire(peer)
    await _settle()

    assert events == []
    assert peer._early_frames == []


async def test_frames_past_the_bound_are_dropped_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    peer, events = _recording_peer()
    sink = peer._make_message_sink(Channel.DATA)

    with caplog.at_level(logging.WARNING):
        for n in range(_MAX_EARLY_FRAMES + 3):
            sink(f'{{"n": {n}}}'.encode(), True)
    _open_wire(peer)
    await _settle()

    payloads = [detail[0] for kind, detail in events if kind == "message"]
    assert payloads == [f'{{"n": {n}}}'.encode() for n in range(_MAX_EARLY_FRAMES)]
    assert len(_warnings(caplog)) == 3


# ── Lifecycle ─────────────────────────────────────────────────────────────────


async def test_report_loss_fires_disconnect_once() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    fired: list[int] = []
    peer.on_disconnect(lambda: fired.append(1))

    peer._report_loss()
    peer._report_loss()
    await asyncio.sleep(0.01)

    assert fired == [1]
    assert peer._stop_event.is_set()


async def test_close_drains_open_chunked_channels_only() -> None:
    """A chunked channel's queue leaves before the wire is let go; a plain one is left alone."""
    peer = WebRTCPeer()
    data: Any = _FakeChannel(chunked=True)
    control: Any = _FakeChannel("control")
    peer._data_channel = data
    peer._control_channel = control

    await peer.close()

    assert len(data.drain_timeouts) == 1
    assert 0.0 < data.drain_timeouts[0] <= peer_module._CLOSE_DRAIN_S
    assert data.state() == rw.DataChannelState.Closed
    assert control.drain_timeouts == []
    assert control.state() == rw.DataChannelState.Open
    assert peer._data_channel is None
    assert peer._control_channel is None


async def test_close_skips_a_chunked_channel_that_is_no_longer_open() -> None:
    peer = WebRTCPeer()
    data: Any = _FakeChannel(chunked=True, state=rw.DataChannelState.Closing)
    peer._data_channel = data

    await peer.close()

    assert data.drain_timeouts == []


async def test_close_drops_the_media_the_pumps_had_not_taken() -> None:
    """A closed peer lives until a garbage collection; it must not keep frames that long."""
    peer = WebRTCPeer()
    peer._out_tracks["v"] = cast(Any, _FakeTrack())
    for _ in range(3):
        peer.send_media(_video_bundle("v"))
    peer._audio_bufs["a"] = np.zeros(480, np.int16)

    await peer.close()

    assert peer._frame_queue.empty()
    assert peer._audio_bufs == {}


async def test_a_lost_peer_drops_the_media_the_pumps_had_not_taken() -> None:
    """The connection does not close a peer that reported its loss, so the loss drops it."""
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    peer._out_tracks["v"] = cast(Any, _FakeTrack())
    for _ in range(3):
        peer.send_media(_video_bundle("v"))
    peer._audio_bufs["a"] = np.zeros(480, np.int16)

    peer._report_loss()

    assert peer._frame_queue.empty()
    assert peer._audio_bufs == {}


async def test_audio_enqueued_after_a_loss_is_dropped() -> None:
    """A bundle the drain thread dequeued before the loss can still reach its audio after."""
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()

    peer._report_loss()
    peer._enqueue_audio("a", np.ones(480, np.int16))

    assert peer._audio_bufs == {}


def test_audio_enqueueing_across_a_loss_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """An enqueue paused under the audio lock finishes before the loss drops the buffers."""
    peer = WebRTCPeer()
    entered, release = threading.Event(), threading.Event()
    concatenate = np.concatenate

    def paused_concatenate(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(5)
        return concatenate(*args, **kwargs)

    monkeypatch.setattr(peer_module.np, "concatenate", paused_concatenate)
    enqueue = threading.Thread(target=peer._enqueue_audio, args=("a", np.ones(480, np.int16)))
    enqueue.start()
    assert entered.wait(5)
    loss = threading.Thread(target=peer._report_loss)
    loss.start()
    # The loss waits on the lock the enqueue holds.
    time.sleep(0.05)
    assert loss.is_alive()
    release.set()
    enqueue.join(5)
    loss.join(5)

    assert peer._audio_bufs == {}


def test_a_bundle_queued_as_the_peer_closes_is_dropped() -> None:
    peer = WebRTCPeer()
    peer._out_tracks["v"] = cast(Any, _FakeTrack())

    class _ClosingQueue(queue.Queue[Any]):
        # The teardown lands between send_media's stop check and its put.
        def put_nowait(self, item: Any) -> None:
            peer._stop_event.set()
            super().put_nowait(item)

    peer._frame_queue = _ClosingQueue()
    peer.send_media(_video_bundle("v"))

    assert peer._frame_queue.empty()


async def test_close_is_idempotent() -> None:
    peer = WebRTCPeer()
    await peer.close()
    await peer.close()
    assert peer._stop_event.is_set()
    assert peer._pc is None


async def test_factory_rejects_empty_offer() -> None:
    with pytest.raises(ValueError, match="empty SDP offer"):
        await libwebrtc_peer_factory(
            ConnId(1), SdpOffer(sdp="   "), TrackMap(), WebRtcConfig(), ProtocolVersion.V1
        )


def test_the_clock_never_stops_while_the_track_is_on_the_wire() -> None:
    """A feeder that stops leaves the sender reports dating the audio too early.

    libwebrtc estimates a report's RTP timestamp as the last frame's plus the
    time since it, while the packets only advance by samples actually sent. Stop
    for five seconds and the two disagree by five seconds; the client dates the
    audio that follows from the reports and plays it ahead of the video.
    """
    peer, track = _audio_peer()

    peer.pause_track("a")
    for _ in range(200):
        peer._push_audio_tick()
    peer.resume_track("a")
    for _ in range(200):  # long past the idle grace
        peer._push_audio_tick()

    assert len(track.pushed) == 400  # one frame per tick, throughout


# ── Pause as a local renegotiation ───────────────────────────────────────────

_SESSION_OFFER = (
    "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=mid:0\r\na=recvonly\r\n"
    "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=mid:1\r\na=recvonly\r\n"
)
_SESSION_ANSWER = (
    "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=mid:0\r\na=sendonly\r\n"
    "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=mid:1\r\na=sendonly\r\n"
)


class _RecordingTransceiver:
    def __init__(self, mid: str, kind: Any = rw.MediaKind.Audio) -> None:
        self._mid = mid
        self._kind = kind
        self.tracks: list[Any] = []
        self.directions: list[Any] = []
        self.codec_preferences: list[Any] = []
        self.send_bitrates: list[tuple[int | None, int | None]] = []

    def mid(self) -> str:
        return self._mid

    def kind(self) -> Any:
        return self._kind

    async def set_codec_preferences(self, codecs: Any) -> None:
        self.codec_preferences.append(codecs)

    async def set_track(self, track: Any) -> None:
        self.tracks.append(track)

    async def set_direction(self, direction: Any) -> None:
        self.directions.append(direction)

    async def set_send_bitrate(self, min_bps: int | None, max_bps: int | None) -> None:
        self.send_bitrates.append((min_bps, max_bps))


class _RecordingPc:
    def __init__(self) -> None:
        self.applied: list[tuple[str, str]] = []
        self.transceiver_list = [_RecordingTransceiver("0"), _RecordingTransceiver("1")]

    async def set_remote_description(self, sdp: Any) -> None:
        self.applied.append(("remote", sdp.sdp))

    async def set_local_description(self, sdp: Any) -> None:
        self.applied.append(("local", sdp.sdp))

    async def transceivers(self) -> list[_RecordingTransceiver]:
        return self.transceiver_list


def _negotiated_peer() -> tuple[WebRTCPeer, _RecordingPc]:
    peer = WebRTCPeer()
    pc = _RecordingPc()
    peer._pc = cast(Any, pc)
    peer._offer_sdp = _SESSION_OFFER
    peer._answer_sdp = _SESSION_ANSWER
    peer._applied_pauses = frozenset()
    peer._track_by_mid = {
        "0": TrackInfo(name="v", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
        "1": TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT),
    }
    peer._out_tracks["v"] = cast(Any, _FakeTrack())
    peer._out_tracks["a"] = cast(Any, _FakeAudioTrack())
    return peer, pc


async def test_pausing_takes_only_that_section_out_of_the_session() -> None:
    peer, pc = _negotiated_peer()

    peer.pause_track("a")
    await peer._apply_pauses()

    remote, local = pc.applied[0][1], pc.applied[1][1]
    assert "a=mid:1\r\na=inactive" in remote
    assert "a=mid:1\r\na=inactive" in local
    assert "a=mid:0\r\na=recvonly" in remote  # the video section stays up
    assert "a=mid:0\r\na=sendonly" in local


async def test_resuming_one_of_two_paused_tracks_leaves_the_other_paused() -> None:
    """Every section is written on every pass, or a resume forgets the rest."""
    peer, pc = _negotiated_peer()
    peer.pause_track("a")
    await peer._apply_pauses()
    peer.pause_track("v")
    await peer._apply_pauses()
    pc.applied.clear()

    peer.resume_track("a")
    await peer._apply_pauses()

    remote, local = pc.applied[0][1], pc.applied[1][1]
    assert "a=mid:1\r\na=recvonly" in remote  # resumed
    assert "a=mid:1\r\na=sendonly" in local
    assert "a=mid:0\r\na=inactive" in remote  # still paused
    assert "a=mid:0\r\na=inactive" in local


async def test_a_claim_on_a_track_that_is_not_paused_renegotiates_nothing() -> None:
    """publish_track resumes on claim; renegotiating there restarts the session."""
    peer, pc = _negotiated_peer()

    peer.resume_track("a")
    await peer._apply_pauses()

    assert pc.applied == []


async def test_pausing_puts_the_tracks_back_on_their_transceivers() -> None:
    """A sender that comes out of a re-apply without its track sends nothing."""
    peer, pc = _negotiated_peer()

    peer.pause_track("a")
    await peer._apply_pauses()

    assert pc.transceiver_list[0].tracks == [peer._out_tracks["v"]]
    assert pc.transceiver_list[1].tracks == [peer._out_tracks["a"]]


async def test_the_transceiver_direction_follows_the_pause() -> None:
    """libwebrtc answers from the transceiver, not from the SDP string."""
    peer, pc = _negotiated_peer()

    peer.pause_track("a")
    await peer._apply_pauses()

    assert pc.transceiver_list[0].directions == [rw.TransceiverDirection.SendOnly]
    assert pc.transceiver_list[1].directions == [rw.TransceiverDirection.Inactive]


async def _drain_loop() -> None:
    """Let every callback and task the loop holds run to completion."""
    for _ in range(10):
        await asyncio.sleep(0)


async def test_a_burst_of_pause_requests_schedules_one_pass() -> None:
    """A client toggling faster than libwebrtc renegotiates must not queue a pass per request."""
    peer, pc = _negotiated_peer()
    peer._loop = asyncio.get_running_loop()
    before = len(asyncio.all_tasks())

    for _ in range(1000):
        peer.pause_track("v")
        peer.resume_track("v")
    await asyncio.sleep(0)

    assert len(asyncio.all_tasks()) - before <= 1
    await _drain_loop()
    assert pc.applied == []  # the burst ended where it started


async def test_a_coalesced_pass_applies_the_last_request() -> None:
    peer, pc = _negotiated_peer()
    peer._loop = asyncio.get_running_loop()

    for _ in range(100):
        peer.pause_track("v")
        peer.resume_track("v")
    peer.pause_track("v")
    await _drain_loop()

    assert peer._applied_pauses == frozenset({"v"})
    assert len(pc.applied) == 2  # one remote and one local description


async def test_a_request_made_while_a_pass_runs_gets_a_pass_of_its_own() -> None:
    """The running pass read the pause set before this request changed it."""
    started = asyncio.Event()
    release = asyncio.Event()

    class _HeldPc(_RecordingPc):
        async def set_remote_description(self, sdp: Any) -> None:
            started.set()
            await release.wait()
            await super().set_remote_description(sdp)

    peer, _ = _negotiated_peer()
    peer._pc = cast(Any, _HeldPc())
    peer._loop = asyncio.get_running_loop()

    peer.pause_track("v")
    await started.wait()
    peer.resume_track("v")
    release.set()
    await _drain_loop()

    assert peer._applied_pauses == frozenset()


async def test_requests_during_a_slow_renegotiation_queue_no_tasks() -> None:
    """Requests made while a pass is stuck in libwebrtc wait for one more pass, not a task each."""
    started = asyncio.Event()
    release = asyncio.Event()

    class _HeldPc(_RecordingPc):
        async def set_remote_description(self, sdp: Any) -> None:
            started.set()
            await release.wait()
            await super().set_remote_description(sdp)

    peer, _ = _negotiated_peer()
    peer._pc = cast(Any, _HeldPc())
    peer._loop = asyncio.get_running_loop()
    before = len(asyncio.all_tasks())

    peer.pause_track("v")
    await started.wait()
    for _ in range(100):
        peer.resume_track("v")
        peer.pause_track("v")
        await _drain_loop()

    assert len(asyncio.all_tasks()) - before <= 1
    release.set()
    await _drain_loop()
    assert peer._applied_pauses == frozenset({"v"})
    assert not peer._pauses_applier_running


async def test_the_transceivers_are_restated_before_the_local_description() -> None:
    """The order negotiation itself uses: remote, transceivers, then local."""
    order: list[str] = []

    class _OrderedTransceiver(_RecordingTransceiver):
        async def set_direction(self, direction: Any) -> None:
            order.append("direction")

    class _OrderedPc(_RecordingPc):
        def __init__(self) -> None:
            super().__init__()
            self.transceiver_list = [_OrderedTransceiver("0"), _OrderedTransceiver("1")]

        async def set_remote_description(self, sdp: Any) -> None:
            order.append("remote")

        async def set_local_description(self, sdp: Any) -> None:
            order.append("local")

    peer, _ = _negotiated_peer()
    peer._pc = cast(Any, _OrderedPc())

    peer.pause_track("a")
    await peer._apply_pauses()

    assert order[0] == "remote"
    assert order[-1] == "local"
    assert "direction" in order[1:-1]


async def test_a_failed_apply_leaves_the_session_where_it_was() -> None:
    peer, _ = _negotiated_peer()

    class _Rejecting:
        async def set_remote_description(self, sdp: Any) -> None:
            raise RuntimeError("rejected")

    peer._pc = cast(Any, _Rejecting())
    peer.pause_track("a")

    await peer._apply_pauses()

    assert peer._applied_pauses == frozenset()  # not recorded as applied
    assert peer._offer_sdp == _SESSION_OFFER  # the base is never mutated


async def test_the_base_descriptions_are_never_edited() -> None:
    peer, _ = _negotiated_peer()

    peer.pause_track("a")
    await peer._apply_pauses()
    peer.resume_track("a")
    await peer._apply_pauses()

    assert peer._offer_sdp == _SESSION_OFFER
    assert peer._answer_sdp == _SESSION_ANSWER


async def test_outbound_tracks_negotiate_as_sending() -> None:
    """A joining client reads a normal session; the pause lands behind it."""
    peer = WebRTCPeer()
    peer._track_by_mid = {
        "0": TrackInfo(name="v", kind=TrackKind.VIDEO, direction=TrackDirection.OUT),
        "1": TrackInfo(name="a", kind=TrackKind.AUDIO, direction=TrackDirection.OUT),
        "2": TrackInfo(name="cam", kind=TrackKind.VIDEO, direction=TrackDirection.IN),
    }

    class _Factory:
        def create_video_track(self, name: str) -> Any:
            return _FakeTrack()

        def create_audio_track_with_options(self, name: str, *, source: Any = None) -> Any:
            return _FakeAudioTrack()

    pc = _RecordingPc()
    pc.transceiver_list = [
        _RecordingTransceiver("0", rw.MediaKind.Video),
        _RecordingTransceiver("1"),
        _RecordingTransceiver("2", rw.MediaKind.Video),
    ]

    await peer._attach_out_tracks(cast(Any, pc), cast(Any, _Factory()))

    assert pc.transceiver_list[0].directions == [rw.TransceiverDirection.SendOnly]
    assert pc.transceiver_list[1].directions == [rw.TransceiverDirection.SendOnly]
    assert pc.transceiver_list[2].directions == []


async def test_a_first_subscription_leaves_the_others_out() -> None:
    """Everything is paused after negotiation; a resume brings back one track."""
    peer, pc = _negotiated_peer()
    peer._paused_tracks = {"v", "a"}
    peer._applied_pauses = frozenset({"v", "a"})

    peer.resume_track("a")
    await peer._apply_pauses()

    remote, local = pc.applied[0][1], pc.applied[1][1]
    assert "a=mid:1\r\na=recvonly" in remote  # asked for
    assert "a=mid:1\r\na=sendonly" in local
    assert "a=mid:0\r\na=inactive" in remote  # not asked for
    assert "a=mid:0\r\na=inactive" in local


class _TimedTrack:
    """An inbound video track whose engine reports its hand-off totals."""

    def __init__(self) -> None:
        self.stats = SimpleNamespace(convert_s=0.0, handoff_s=0.0, frames=0)

    def kind(self) -> rw.MediaKind:
        return rw.MediaKind.Video

    def handoff_stats(self) -> SimpleNamespace:
        return self.stats


class _TimedChannel:
    def __init__(self) -> None:
        self.stats = SimpleNamespace(handoff_s=0.0, messages=0)

    def handoff_stats(self) -> SimpleNamespace:
        return self.stats


def test_the_first_fold_counts_the_handoffs_since_the_callback_was_set() -> None:
    peer = WebRTCPeer()
    track, channel = _TimedTrack(), _TimedChannel()
    peer._in_tracks["cam"] = cast(Any, track)
    peer._data_channel = cast(Any, channel)
    track.stats = SimpleNamespace(convert_s=0.004, handoff_s=0.002, frames=4)
    channel.stats = SimpleNamespace(handoff_s=0.003, messages=3)

    peer.fold_handoffs()

    stages = {s.name: s for s in peer.frame_stages.take()["cam"]}
    assert (stages["sink_convert"].frames, stages["sink_convert"].total_ms) == (
        4,
        pytest.approx(4.0),
    )
    assert (stages["handoff"].frames, stages["handoff"].total_ms) == (4, pytest.approx(2.0))
    [handoff] = [s for s in peer.message_stages.take() if s.name == "handoff"]
    assert (handoff.messages, handoff.total_ms) == (3, pytest.approx(3.0))


def test_a_fold_counts_only_the_window_and_restarts_from_zero_after_a_reset() -> None:
    peer = WebRTCPeer()
    track, channel = _TimedTrack(), _TimedChannel()
    peer._in_tracks["cam"] = cast(Any, track)
    peer._data_channel = cast(Any, channel)
    track.stats = SimpleNamespace(convert_s=0.004, handoff_s=0.002, frames=4)
    channel.stats = SimpleNamespace(handoff_s=0.003, messages=3)
    peer.fold_handoffs()
    peer.frame_stages.take()
    peer.message_stages.take()

    track.stats = SimpleNamespace(convert_s=0.006, handoff_s=0.003, frames=6)
    channel.stats = SimpleNamespace(handoff_s=0.005, messages=5)
    peer.fold_handoffs()
    [convert] = [s for s in peer.frame_stages.take()["cam"] if s.name == "sink_convert"]
    assert (convert.frames, convert.total_ms) == (2, pytest.approx(2.0))
    [handoff] = [s for s in peer.message_stages.take() if s.name == "handoff"]
    assert (handoff.messages, handoff.total_ms) == (2, pytest.approx(2.0))

    track.stats = SimpleNamespace(convert_s=0.001, handoff_s=0.001, frames=1)
    peer.fold_handoffs()
    [convert] = [s for s in peer.frame_stages.take()["cam"] if s.name == "sink_convert"]
    assert (convert.frames, convert.total_ms) == (1, pytest.approx(1.0))


def test_a_window_without_new_frames_or_messages_adds_no_handoff() -> None:
    peer = WebRTCPeer()
    track, channel = _TimedTrack(), _TimedChannel()
    peer._in_tracks["cam"] = cast(Any, track)
    peer._data_channel = cast(Any, channel)
    track.stats = SimpleNamespace(convert_s=0.004, handoff_s=0.002, frames=4)
    peer.fold_handoffs()
    peer.frame_stages.take()

    peer.fold_handoffs()

    assert peer.frame_stages.take().get("cam", ()) == ()
    assert peer.message_stages.take() == ()


def test_the_handoffs_are_read_only_from_inbound_video_tracks() -> None:
    peer = WebRTCPeer()
    audio = SimpleNamespace(kind=lambda: rw.MediaKind.Audio)
    peer._in_tracks["mic"] = cast(Any, audio)

    peer.fold_handoffs()

    assert peer.frame_stages.take() == {}


async def test_a_message_held_until_the_wire_opens_reports_its_loop_wait() -> None:
    peer = WebRTCPeer()
    peer._loop = asyncio.get_running_loop()
    got: list[Any] = []
    peer.on_message(lambda payload, _version, _channel: got.append(payload))

    peer._make_message_sink(Channel.DATA)(b"x", True)
    await asyncio.sleep(0.005)
    with peer._ready_lock:
        peer._peer_connected = peer._data_open = peer._control_open = True
        peer._fire_connected_if_ready()
    await asyncio.sleep(0.01)

    assert got == [b"x"]
    [wait] = [s for s in peer.message_stages.take() if s.name == "loop_wait"]
    assert wait.messages == 1
    assert wait.total_ms >= 5.0


def _pcm(rate: int, frames: int) -> list[bytes]:
    """*frames* 10 ms frames of a 440 Hz tone at *rate*, as interleaved int16 PCM."""
    size = rate // 100
    tone = (8_000 * np.sin(2 * np.pi * 440 * np.arange(frames * size) / rate)).astype(np.int16)
    return [tone[i * size : (i + 1) * size].tobytes() for i in range(frames)]


@pytest.mark.parametrize(("declared", "decoded"), [(24_000, 48_000), (48_000, 48_000)])
def test_inbound_audio_reaches_the_model_at_the_tracks_declared_rate(
    declared: int, decoded: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer = WebRTCPeer()
    peer._track_map = TrackMap.from_client(
        [{"mid": "0", "name": "agent_audio", "kind": "audio", "direction": "sendonly"}]
    ).with_rates({"agent_audio": float(declared)})
    delivered: list[InputFrame] = []
    peer._cb_media = lambda name, frame: delivered.append(frame)
    monkeypatch.setattr(peer, "_fire", lambda callback, *args: callback(*args))

    sink = peer._make_audio_sink("agent_audio")
    for pcm in _pcm(decoded, 100):
        sink(pcm, decoded, 1, decoded // 100)

    total = sum(frame.data.shape[-1] for frame in delivered)
    # One second of audio arrives as one second at the declared rate.
    assert abs(total - declared) <= 48
    assert all(frame.data.size for frame in delivered)


def test_a_video_frame_converting_when_a_flush_lands_does_not_reach_the_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peer, video, _ = _wired_peer()
    converting = threading.Event()
    release = threading.Event()
    convert = peer_module.rgb_to_bgra

    def slow_convert(frame: Any) -> Any:
        converting.set()
        release.wait(timeout=5.0)
        return convert(frame)

    monkeypatch.setattr(peer_module, "rgb_to_bgra", slow_convert)
    peer.send_media(_av_bundle())
    drain = threading.Thread(target=peer._push_bundle, args=peer._frame_queue.get_nowait())
    drain.start()
    assert converting.wait(timeout=5.0)

    peer.flush_media()
    release.set()
    drain.join(timeout=5.0)

    assert video.pushed == []


def test_a_flush_waits_for_an_audio_frame_the_feeder_is_pushing() -> None:
    """The feeder's frame leaves the buffer and reaches the track as one step."""
    peer = WebRTCPeer()
    pushing = threading.Event()
    release = threading.Event()

    class SlowAudioTrack(_FakeAudioTrack):
        def push_pcm(
            self, pcm: bytes, sample_rate: int, channels: int, capture_time_us: int | None = None
        ) -> None:
            if pcm != _AUDIO_SILENT_FRAME:
                pushing.set()
                release.wait(timeout=5.0)
            super().push_pcm(pcm, sample_rate, channels, capture_time_us)

    audio = SlowAudioTrack()
    peer._out_tracks["a"] = cast(Any, audio)
    peer._push_bundle(_av_bundle())
    peer._push_bundle(_av_bundle())
    feeder = threading.Thread(target=peer._push_audio_frame, args=("a",))
    feeder.start()
    assert pushing.wait(timeout=5.0)

    flushed = threading.Event()
    flusher = threading.Thread(target=lambda: (peer.flush_media(), flushed.set()))
    flusher.start()
    # The frame is on its way to the track, so the flush lands after it.
    assert not flushed.wait(timeout=0.1)
    release.set()
    feeder.join(timeout=5.0)
    flusher.join(timeout=5.0)

    assert flushed.is_set()
    assert len(audio.pushed) == 1
    # The second frame was still buffered at the flush, and is gone.
    assert peer._audio_bufs == {}


# -- the message size and step results ------------------------------------------


@pytest.mark.parametrize(("chunked", "expected"), [(True, 64 * 1024 * 1024), (False, 256 * 1024)])
def test_the_largest_message_is_this_sides_limit(chunked: bool, expected: int) -> None:
    peer = WebRTCPeer()
    data: Any = _FakeChannel(chunked=chunked)
    peer._data_channel = data
    assert peer.message_chunking is chunked
    assert peer.max_message_size == expected


@pytest.mark.parametrize(("chunked", "expected"), [(True, 256 << 20), (False, 256 * 1024)])
def test_a_raised_message_limit_applies_to_chunked_channels_alone(
    chunked: bool, expected: int
) -> None:
    peer = WebRTCPeer()
    peer._config = WebRtcConfig(max_message_size=256 << 20)
    data: Any = _FakeChannel(chunked=chunked)
    peer._data_channel = data
    assert peer.max_message_size == expected


async def test_a_step_result_the_engine_takes_is_sent() -> None:
    peer = WebRTCPeer()
    data = _FakeChannel(chunked=True)
    peer._data_channel = cast(Any, data)

    assert await peer.send_step_result(b"result") is True
    assert data.sent == [(b"result", True)]


async def test_a_step_result_the_engine_finds_too_large_is_reported() -> None:
    peer = WebRTCPeer()
    data = _FakeChannel(chunked=True)
    data.send_error = rw.DataChannelMessageTooLarge("larger than the client takes")
    peer._data_channel = cast(Any, data)

    assert await peer.send_step_result(b"result") is False
    assert data.sent == []


async def test_a_step_result_waits_for_a_full_queue_and_is_sent_again() -> None:
    peer = WebRTCPeer()
    data = _FakeChannel(chunked=True)
    data.send_errors = [rw.DataChannelQueueFull("queue full"), rw.DataChannelQueueFull("still")]
    peer._data_channel = cast(Any, data)

    assert await peer.send_step_result(b"result") is True
    assert data.sent == [(b"result", True)]
    assert data.drains == [peer_module._STEP_RESULT_DRAIN_S] * 2


async def test_step_results_go_out_in_the_order_they_were_sent() -> None:
    peer = WebRTCPeer()
    data = _FakeChannel(chunked=True)
    data.send_errors = [rw.DataChannelQueueFull("queue full")]
    peer._data_channel = cast(Any, data)

    await asyncio.gather(peer.send_step_result(b"first"), peer.send_step_result(b"second"))

    assert [payload for payload, _ in data.sent] == [b"first", b"second"]


async def test_a_step_result_for_a_closed_peer_is_dropped() -> None:
    peer = WebRTCPeer()
    data = _FakeChannel(chunked=True)
    peer._data_channel = cast(Any, data)
    peer._stop_event.set()

    assert await peer.send_step_result(b"result") is True
    assert data.sent == []


def test_a_peer_without_a_data_channel_reports_the_plain_limit() -> None:
    peer = WebRTCPeer()
    assert peer.message_chunking is False
    assert peer.max_message_size == 256 * 1024
