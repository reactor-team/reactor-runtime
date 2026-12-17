"""libwebrtc WebRTC peer.

The WebRTC peer backed by ``reactor_webrtc`` (a PyO3 wrapper around libwebrtc). The peer delegates
encoding, decoding, RTP/RTCP, ICE, and DTLS-SRTP to libwebrtc and works only at
the media boundary:
it feeds outbound video to a track as BGRA and outbound audio to that track's
own source as int16 PCM, and surfaces inbound media and data-channel frames back
through the callbacks the connection registers on it.

The work at that boundary is timing, not codecs. libwebrtc timestamps each video
frame from the moment it is pushed and derives the audio timestamp from the count
of samples it has been handed, so both clocks are the peer's to drive: its job is
to feed the model's paced frames at real time and keep the two streams aligned.
The section below is how it does that without letting audio drift from video or
garble.

Per-peer audio isolation
------------------------
Each outbound audio track is created with
``PeerConnectionFactory.create_audio_track_with_options(source=LocalPush)``,
which backs the track with a ``LocalAudioSource`` — a custom ``AudioSourceInterface`` that
maintains the list of sinks registered by each peer connection's voice send
channel.  When ``track.push_pcm()`` is called, it delivers PCM directly to that
track's encoder via ``AudioTrackSinkInterface::OnData``, bypassing the shared
ADM entirely.  This means:

* Audio pushed to peer A's track never reaches peer B's encoder.
* Different audio content can be sent to different peer connections.
* The single process-wide ``PeerConnectionFactory`` is kept (libwebrtc requires
  at most one factory per process), while per-peer audio isolation is achieved
  at the track level.

Audio/video sync
----------------
Outbound audio carries no timestamp of its own. A track's RTP timestamp is a
sample counter, advanced by however many samples each ``push_pcm`` hands over,
so wall-clock time reaches the wire only as samples. A 10 ms tick that pushes
nothing is 10 ms the stream never accounts for — and since the packets either
side of it stay contiguous in both sequence number and timestamp, the client
cannot see that a gap happened. It sees the whole stream arriving late and
irregularly, and grows its jitter buffer to absorb what looks like network
burstiness.

The feeder therefore pushes exactly one 10 ms frame (480 samples at 48 kHz) per
10 ms tick, for the whole life of the track, without exception: the model's
samples when the buffer holds a frame, and silence when it does not. Silence is
how a gap is expressed, and keeping the pushed-sample count locked to the wall
clock is what keeps the stream on real time.

Simply feeding it less is not an option the wire leaves open. The sender reports
libwebrtc emits alongside the stream estimate their RTP timestamp as the last
frame's plus the time since it, so a feeder that stops leaves the reports and the
packets disagreeing by exactly the time it stopped for; the client dates the
audio that follows from the reports, finds it older than it is, and plays it
ahead of the video. An idle stretch therefore changes only who is blamed for the
silence, never whether it is sent: past a short grace it stops counting as
under-production and keeps going.

An outbound track is negotiated as sending and then paused, so nothing goes out
until a client asks for it: subscription is the client's to declare, and a wire
that sends before anyone says they are watching spends the model's output and
the client's bandwidth on nothing. Answering ``inactive`` would say as much in
the session itself, which a joining client is not expecting to read — so the
answer describes a normal sending track and the pause lands behind it.

Pausing takes that section out of the session, which stops the stream at the
engine and is what lets ``ChannelSend`` re-anchor its sample counter when the
section comes back, so a gap reaches the client as the gap it was. Pushes
meanwhile are dropped before they reach the counter, so the feeder needs no
case for it — see :meth:`WebRTCPeer.pause_track`.

A short scheduling stall is repaid in frames, for the same reason silence
covers a gap: the time has to reach the wire somehow. The buffer between the
drain thread and the feeder stays shallow, so the audio
held ahead of the wire is a small bounded offset rather than a growing lag;
trimming it discards samples, which is reported through
:class:`~reactor_runtime.transport.webrtc.stats.OutboundMediaHealth` rather than
left to be inferred from the sound.

A model may send several audio tracks, and each is a separate stream on the
wire — its own libwebrtc track, buffer, capture anchor, pause state and silence
count, all keyed by track name, exactly as video already was. One feeder thread
serves them all on one tick, so they share a cadence instead of drifting apart
on N clocks; it picks them out of the outbound tracks by kind rather than
holding a second reference that could go stale against the first.

Running on real time is what keeps each stream honest. Tying the two to each
other takes a shared capture timestamp, which reaches the wire for audio only
through the ``abs-capture-time`` header extension — and libwebrtc leaves that
unoffered, so neither peer here negotiates it. Neither track is stamped: with
audio unable to carry one, stamping video alone would move one stream's clock
and leave the other's where it was, which pairs worse than dating both by when
they reached the encoder.

Encoded step frames
-------------------
A stepped client that carries its step frames encoded declares
``a=x-reactor-encoded-step-frames`` in its offer, beside an m-section per
input and output track whose codec list is its preference for that track.
Those sections carry no media: every frame travels in data-channel messages.
So the peer attaches no sender track to them, and nothing it sends reaches
RTP, whatever the client resumes. Each video section prefers the client's
codecs that this process can carry step frames in, encoded for an output
track and decoded for an input one, and the answer's first codec on the
section is the track's encoding (:attr:`WebRTCPeer.step_frame_encodings`).
The client reads the same codec from the answer, so the answer repeats the
attribute only when every mapped video section negotiated a codec this process
can carry that track's step frames in. Otherwise the answer leaves it out and
every track is ``RAW``, as it is on a connection whose offer did not declare
it. An audio track is always ``RAW``.

Inbound silence
---------------
The engine hands a received audio track one frame per 10 ms of playout, but
none for a block whose samples are all zero: the playout clock runs for every
receiver, and one whose client sends no audio would otherwise feed the model a
steady stream of zeros. A client's digital silence is all zeros too, so it
would reach the model as no samples, and a model that keeps time by the samples
it reads would find the client's pauses shorter than they were. From a track's
first frame on, the peer makes that silence up: one 10 ms frame of zeros for
each 10 ms that passed with no frame, so the model reads as many samples as the
client sent, in real time. A track no frame has reached yet gets none. A track
whose client stops sending goes on in silence until the connection ends; the
runner takes a live track's frames only from the connection that holds its
claim, so a client that released the track adds nothing to the next holder's.

Threading
---------
* The asyncio loop thread runs negotiation, ``add_ice``, stats, and close, and
  is shared across every connection this process holds. ``reactor_webrtc``'s
  signaling methods (``create_offer``, ``create_answer``,
  ``set_local_description``, ``set_remote_description``, ``add_ice_candidate``,
  ``get_stats``, ``set_bitrate``) are awaitable: the blocking libwebrtc round-trip runs on a
  Rust-side thread pool, never on this loop. Every other blocking call this
  peer makes into ``reactor_webrtc`` or ``threading`` — attaching outbound
  tracks to their transceivers, waiting on ICE gathering to complete — is
  dispatched to an executor, so a connection negotiating never stalls the
  loop other connections are running on.
* A frame-drain thread pushes outbound video and buffers outbound audio; a
  second thread feeds that audio to each of the peer's audio tracks in steady
  10 ms frames, and on the same tick makes up the inbound silence that is due.
* libwebrtc's own signaling and network threads fire the observer callbacks;
  each one marshals its work onto the asyncio loop before touching peer state, so
  the callbacks the connection registered only ever run on that one loop.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import queue
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import reactor_webrtc as rw

from reactor_runtime.core import (
    ConnId,
    InputFrame,
    MediaBundle,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.protocol import Channel, ProtocolVersion
from reactor_runtime.transport.step_codecs import (
    BY_SDP_NAME,
    STEP_FRAME_CODECS,
    use_nvdec,
    video_codecs,
)
from reactor_runtime.transport.webrtc.config import WebRtcConfig
from reactor_runtime.transport.webrtc.frame_stages import FrameStageWindow
from reactor_runtime.transport.webrtc.frames import (
    AudioRateConverter,
    InboundSilence,
    bgra_to_rgb,
    inbound_audio_to_mono,
    rgb_to_bgra,
    to_int16_mono,
)
from reactor_runtime.transport.webrtc.message_stages import MessageStageWindow
from reactor_runtime.transport.webrtc.sdp import (
    ENCODED_STEP_FRAMES,
    Candidate,
    add_session_attribute,
    bump_session_version,
    deduplicate_bundle_pts,
    embed_ice_candidates,
    has_session_attribute,
    section_codecs,
    set_media_direction,
)
from reactor_runtime.transport.webrtc.signaling import IceCandidate, SdpAnswer, SdpOffer, TrackMap
from reactor_runtime.transport.webrtc.stats import (
    ChunkingSample,
    OutboundMediaHealth,
    PeerStats,
    SctpSample,
    SenderTiming,
    TrackStat,
)
from reactor_wire.v1 import step_pb2

logger = logging.getLogger(__name__)

DATA_CHANNEL_LABEL = "data"
CONTROL_CHANNEL_LABEL = "control"

# Outbound frame queue depth: a bundle that arrives when the drain thread is
# behind is dropped rather than allowed to grow unbounded latency.
_FRAME_QUEUE_MAX = 10

# How many inbound data-channel frames a wire holds while it is not yet open. A
# client may send as soon as its own channels open, which can be before this
# side counts the wire open; those frames wait here and are delivered right
# after the connected callback. A client sends a handful in that window, so the
# bound only stops one that floods before opening from growing memory.
_MAX_EARLY_FRAMES = 64

# Outbound audio reaches libwebrtc as 48 kHz mono, the rate the synthetic audio
# device plays out at; a track declared at another rate is resampled to it before
# it is buffered. The device takes one 10 ms frame (480 samples) per push, so
# audio is fed in 480-sample frames on a 10 ms clock.
_AUDIO_SAMPLE_RATE = 48_000
_AUDIO_FRAME_SAMPLES = 480
_AUDIO_FRAME_SECONDS = 0.010
# Shallow buffer bounding how far audio may run ahead of the wire: deep enough to
# absorb one model bundle's worth of samples between frames, shallow enough that
# the residual audio-behind-video offset stays small. Oldest samples are dropped
# on overflow (sustained over-production) rather than letting latency grow.
_AUDIO_BUFFER_MAX_SAMPLES = 9_600  # 200 ms at 48 kHz
# What one silent 10 ms frame looks like on the wire.
_AUDIO_SILENT_FRAME = np.zeros(_AUDIO_FRAME_SAMPLES, dtype=np.int16).tobytes()
# Stands in for a track that has not buffered anything yet, so a first push
# reads the same as any other.
_EMPTY_AUDIO: npt.NDArray[np.int16] = np.array([], dtype=np.int16)
# How much of a scheduling stall the feeder repays in frames before resyncing.
# Repaying keeps the sample count on the wall clock; the cap keeps a long stall
# (host suspend) from bursting seconds of audio onto the wire at once.
_AUDIO_MAX_CATCHUP_FRAMES = 5
# Share of a stats window that may be runtime-inserted silence before the
# under-production is worth a warning.
_AUDIO_SILENCE_WARN_RATIO = 0.05
# How long the feeder keeps covering for a track that has stopped delivering.
# Silence fills a gap in a stream that is running; past this the track is not
# stalled, it is idle — the model has nothing to say, or the client has
# unpublished — and there is no gap left to describe.
#
# Sized from the capture that prompted this work: its stalls ran 1.5 to 2 s, with a
# median of 1.54 s, so anything shorter leaves the tail of a real stall
# uncovered and hands the client back the gap it cannot see. Three seconds
# clears them with margin and still bounds what an idle track costs.
_AUDIO_GRACE_TICKS = 300  # 3 s

# How long a 10 ms period of an inbound audio track waits for its frame before
# it is made up as silence (see the module's Inbound silence note). The engine
# hands frames over on its own 10 ms clock, so a frame this late is not coming.
# Made-up silence reaches the model this long after the client sent it.
_INBOUND_SILENCE_HOLDBACK_S = 0.05

# How long a teardown waits, across both channels, for frames a chunked channel
# still queues to leave before it closes. A notice broadcast just ahead of the
# close (moderation, session ended) is small, but the channel is ordered, so it
# leaves only after any large message queued before it; early in a connection
# SCTP may move only a few MB a second. Kept well inside the 10 s a crashed
# model's process gets to exit, since a teardown also runs on that path.
_CLOSE_DRAIN_S = 5.0

# The largest message a plain data channel carries: libwebrtc's SCTP limit.
_PLAIN_MAX_MESSAGE_SIZE = 256 * 1024
# The least a chunked channel may queue ahead of the wire, the media engine's
# default. A larger message limit raises it to twice the limit, so one full
# message can wait behind another.
_MIN_SEND_BUFFER_LIMIT = 128 * 1024 * 1024
# How long a step result waits at a time for a full chunked queue to drain
# before it is offered again. It keeps waiting while the connection is open.
_STEP_RESULT_DRAIN_S = 5.0

# Shared media engine: one PeerConnectionFactory per process (libwebrtc requires
# this). Audio isolation between peers is achieved at the track level via
# LocalAudioSource, not via separate factories.
_factory_lock = threading.Lock()
_factory: rw.PeerConnectionFactory | None = None


def _get_factory(config: WebRtcConfig) -> rw.PeerConnectionFactory:
    """Return the process-wide media engine, creating it on first use.

    The engine carries the SPED half of *config*'s WARP setting, which libwebrtc
    reads from the engine's environment rather than per connection, and its
    data-channel chunking with its largest message, and NVDEC decode, which
    the step frame codecs follow too. The engine outlives the connection that
    built it, so the first connection to arrive fixes all of them for the
    process.
    """
    global _factory
    if _factory is None:
        with _factory_lock:
            if _factory is None:
                builder = rw.PeerConnectionFactoryBuilder()
                builder.with_dtls_in_stun(config.warp)
                if config.dc_chunking:
                    builder.with_dc_chunking(
                        max_message_size=config.max_message_size,
                        send_buffer_limit=_send_buffer_limit(config.max_message_size),
                    )
                if config.nvdec:
                    builder.with_nvdec()
                # Before any step frame decoder opens: connections build the
                # engine before they read the offer's step frames.
                use_nvdec(config.nvdec)
                _factory = builder.build()
    return _factory


def _send_buffer_limit(max_message_size: int) -> int:
    """Return what a chunked channel may queue for messages of up to *max_message_size*."""
    return max(_MIN_SEND_BUFFER_LIMIT, 2 * max_message_size)


def _build_rtc_config(config: WebRtcConfig) -> rw.RtcConfiguration:
    """Translate the transport config's ICE servers, port range, WARP, and chunking.

    Returns the libwebrtc configuration the connection is created with.
    """
    rtc = rw.RtcConfiguration()
    rtc.ice_transport_type = str(config.transport_policy)
    rtc.sctp_snap = config.warp
    rtc.dc_chunking = config.dc_chunking
    if config.ice_servers:
        rtc.ice_servers = [
            rw.IceServer(
                urls=list(server.urls),
                username=server.username or "",
                password=server.credential or "",
            )
            for server in config.ice_servers
        ]
    if config.port_range is not None:
        rtc.min_port, rtc.max_port = config.port_range
    return rtc


# Derived from the binding itself rather than hand-listed, so a codec
# reactor_webrtc adds later is recognized here with no code change — the
# name reactor-webrtc's own capability matching expects is one `.upper()`
# away from each variant's Rust name for every current codec (Vp8 -> "VP8",
# Av1 -> "AV1", ...). isinstance guards against a future non-variant
# attribute (a method PyO3 adds to the class) being mistaken for one.
_VIDEO_CODEC_BY_NAME: dict[str, rw.VideoCodec] = {
    name.upper(): value
    for name in dir(rw.VideoCodec)
    if isinstance(value := getattr(rw.VideoCodec, name), rw.VideoCodec)
}


def _video_codec_preferences(config: WebRtcConfig) -> list[rw.VideoCodec]:
    """Map the configured video codec preference order to the binding's enum.

    A name ``reactor_webrtc`` does not recognize is skipped rather than
    raising, matching ``Transceiver.set_codec_preferences``'s own behaviour
    for a codec this build did not compile in (e.g. hardware H264 on a
    software-only build): the caller's fallback order still applies to
    whatever the endpoint actually supports.
    """
    return [
        _VIDEO_CODEC_BY_NAME[entry["codec"]]
        for entry in config.supported_video_codecs
        if entry["codec"] in _VIDEO_CODEC_BY_NAME
    ]


@dataclass(frozen=True)
class StepFrameCodecs:
    """The codecs this process can carry step frames in, by SDP name (``H264``, ``VP8``...).

    Attributes:
        encode: The codecs it can encode, for a track the model sends.
        decode: The codecs it can decode, for a track the model receives.
    """

    encode: frozenset[str] = frozenset()
    decode: frozenset[str] = frozenset()

    def __bool__(self) -> bool:
        """Return whether there is any codec at all, in either direction."""
        return bool(self.encode or self.decode)

    def for_direction(self, direction: TrackDirection) -> frozenset[str]:
        """Return the codecs a track flowing in *direction* can be carried in."""
        return self.encode if direction is TrackDirection.OUT else self.decode


@functools.cache
def _step_frame_codecs() -> StepFrameCodecs:
    """Return the codecs this process can carry step frames in, read once.

    They come from the binding's standalone video codecs. When their
    capabilities cannot be read, a warning is logged and every step frame is
    raw.
    """
    try:
        capabilities = video_codecs().capabilities()
    except Exception:
        logger.warning("could not read the video codecs; step frames stay raw", exc_info=True)
        return StepFrameCodecs()
    return StepFrameCodecs(
        encode=frozenset(c.sdp_name for c in STEP_FRAME_CODECS if capabilities.can_encode(c.codec)),
        decode=frozenset(c.sdp_name for c in STEP_FRAME_CODECS if capabilities.can_decode(c.codec)),
    )


async def _apply_bitrate_limits(pc: rw.PeerConnection, config: WebRtcConfig) -> None:
    """Apply the configured congestion-control bitrate limits to a fresh peer connection.

    ``set_bitrate`` takes bits per second in ``(min, start, max)`` order; the config
    holds kbps floor/starting-point/ceiling, so this is the one place that converts.
    """
    await pc.set_bitrate(
        config.bwe_min_kbps * 1000,
        config.bwe_initial_kbps * 1000,
        config.bwe_max_kbps * 1000,
    )


async def _apply_sender_bitrate(transceiver: rw.Transceiver, config: WebRtcConfig) -> None:
    """Apply the configured per-sender bitrate bounds to one sendonly video transceiver.

    A different limit from ``_apply_bitrate_limits``: that one bounds the whole
    connection's congestion-control estimate, this one bounds what a single
    track's encoder may spend of it. They are conjunctive, so a stream runs fast
    only when both allow it — and this is the one that has to be raised, because
    with nothing set libwebrtc derives a sender's ceiling from the frame size
    alone and it is 2500 kbps for anything above 960x540.

    **Video only**, for two reasons that agree. The default being lifted is
    ``GetMaxDefaultVideoBitrateKbps``, keyed on frame size, so there is no
    equivalent for an audio sender to clear — the config's 10 Mbps ceiling would
    say nothing to a 64 kbps Opus stream. (The bounds themselves do apply to
    audio and would cap its allocation; we simply have no reason to.) And an
    audio transceiver materialised from a remote offer has no encodings to write
    until the answer is applied, where a video one has them as soon as the
    transceiver exists, so calling this here would fail on every audio track.

    ``0`` or less in the config leaves that bound at the libwebrtc default, which
    is how the rest of this config spells an absent limit; the binding takes
    ``None`` for it. Applied per negotiation, since every offer rebuilds the peer
    and its transceivers come up on library defaults.
    """
    await transceiver.set_send_bitrate(
        min_bps=config.sender_min_kbps * 1000 if config.sender_min_kbps > 0 else None,
        max_bps=config.sender_max_kbps * 1000 if config.sender_max_kbps > 0 else None,
    )


def _dimension(pixels: int) -> int | None:
    """Return a frame dimension libwebrtc reported, or ``None`` before it has one.

    libwebrtc reports a frame's width and height as zero until the first frame
    is encoded or decoded, so zero is the absence of a reading, not a picture.
    """
    return int(pixels) if pixels > 0 else None


def _positive(value: float) -> float | None:
    """Return a rate libwebrtc reported, or ``None`` when it measured none.

    The binding reports a stat libwebrtc has not filled in yet as zero: a frame
    rate it has not measured, a target bitrate before the encoder runs. Zero is
    then the absence of a reading. A stalled stream still shows, in frame
    counts that stop rising.
    """
    return value if value > 0 else None


def _is_terminal_state(state: rw.PeerConnectionState) -> bool:
    """Return whether a peer-connection state means the wire is gone.

    The binding delivers a fresh enum instance to each callback rather than a
    stable singleton, so states are matched by value equality, never identity.
    """
    return (
        state == rw.PeerConnectionState.Disconnected
        or state == rw.PeerConnectionState.Failed
        or state == rw.PeerConnectionState.Closed
    )


@dataclass
class _InboundAudio:
    """One received audio track: what reaches the model for it, and its made-up silence.

    The engine's thread delivers the track's frames and the audio thread makes
    up its silence, so both go through ``lock``, which also keeps the frames
    in order on their way to the loop.
    """

    converter: AudioRateConverter | None
    silence: InboundSilence = field(
        default_factory=lambda: InboundSilence(_INBOUND_SILENCE_HOLDBACK_S)
    )
    lock: threading.Lock = field(default_factory=threading.Lock)
    # The size and rate of the last frame the engine delivered, which a frame
    # of made-up silence takes.
    frames: int = 0
    sample_rate: int = 0


class WebRTCPeer:
    """The libwebrtc media engine behind one WebRTC connection.

    Built by :func:`libwebrtc_peer_factory`, which negotiates the offer into an
    answer; the connection then registers its inbound callbacks and drives the
    peer for the rest of its life. Do not instantiate directly.
    """

    def __init__(self) -> None:
        # The wire codec for this connection's data channels, set by the
        # factory from the client's transport version.
        self.protocol_version: ProtocolVersion = ProtocolVersion.V1

        self._loop: asyncio.AbstractEventLoop | None = None

        # Set by the factory before negotiation.
        self._config = WebRtcConfig()
        self._track_map = TrackMap()
        self._track_by_mid: dict[str, TrackInfo] = {}
        # Whether the offer declared encoded step frames, which also says its
        # media sections carry nothing; the codecs this connection may carry
        # step frames in; and what each track negotiated (see the module's
        # Encoded step frames note).
        self._step_frames_offered = False
        self._step_codecs = StepFrameCodecs()
        self._step_frames_answered = False
        self._step_frame_encodings: dict[str, step_pb2.FrameEncoding.ValueType] = {}

        # Inbound callbacks the connection registers; invoked on the asyncio loop.
        self._cb_message: Callable[[bytes, ProtocolVersion, Channel], None] | None = None
        self._cb_media: Callable[[str, InputFrame], None] | None = None
        self._cb_ping: Callable[[], None] | None = None
        self._cb_connected: Callable[[], None] | None = None
        self._cb_disconnect: Callable[[], None] | None = None

        # libwebrtc objects.
        self._pc: rw.PeerConnection | None = None
        self._data_channel: rw.DataChannel | None = None
        self._control_channel: rw.DataChannel | None = None
        # (channel label, refusal) pairs already warned about: a model that
        # oversends on every step would otherwise log a warning per frame.
        self._refusals_warned: set[tuple[str, type[Exception]]] = set()
        self._step_results = asyncio.Lock()

        # OUT tracks (model to client) by track name, attached before the answer.
        self._out_tracks: dict[str, rw.Track] = {}
        # IN tracks (client to model) by track name. Held for the peer's life: the
        # binding stops delivering frames once a track is dropped, so a receiver
        # that is only referenced from its own frame callback would go silent.
        self._in_tracks: dict[str, rw.Track] = {}
        # Each received audio track's state, by track name (see _InboundAudio).
        self._in_audio: dict[str, _InboundAudio] = {}
        # The engine's hand-off totals at the previous fold, per inbound video
        # track and for the data channel (see fold_handoffs).
        self._frame_handoffs_seen: dict[str, rw.HandoffStats] = {}
        self._message_handoffs_seen: rw.MessageHandoffStats | None = None
        # Counters that match inbound tracks to IN track metadata by arrival order.
        self._in_video_seen = 0
        self._in_audio_seen = 0

        # ICE gathering, collected off the callback threads.
        self._ice_candidates: list[Candidate] = []
        self._ice_lock = threading.Lock()
        self._ice_gathering_done = threading.Event()

        # Outbound media: the drain thread pushes video and buffers audio; the
        # audio thread feeds that buffer to this peer's LocalAudioSource track in
        # steady 10 ms frames via track.push_pcm().
        # Each bundle carries the time it was queued, to time its wait for libwebrtc,
        # and the flush count it was queued under, so one queued before a flush
        # and still on its way is dropped rather than played after the cut.
        self._frame_queue: queue.Queue[tuple[MediaBundle, float, int]] = queue.Queue(
            maxsize=_FRAME_QUEUE_MAX
        )
        # Bumped by flush_media(), under both _video_lock and _audio_lock, with
        # the count at the last flush of every track and at the last flush of
        # each track a flush named.
        self._flushes = 0
        self._full_flush_at = 0
        self._track_flush_at: dict[str, int] = {}
        # Held from the last flush-count check to the video frame's push, so a
        # flush lands before the check or after the frame is on the wire.
        self._video_lock = threading.Lock()
        self.frame_stages = FrameStageWindow()
        """Where this peer's frames spend their time; see :mod:`.frame_stages`."""
        self.message_stages = MessageStageWindow()
        """Where this peer's command messages spend their time; see :mod:`.message_stages`."""
        self._frame_thread: threading.Thread | None = None
        # Outbound audio, keyed by track name. A model may send several audio
        # tracks and each is its own stream on the wire: its own buffer, its
        # own capture anchor, its own pause state. The tracks themselves live
        # in _out_tracks with the video ones; holding a second reference to
        # them here is how the two views drift apart.
        self._audio_bufs: dict[str, npt.NDArray[np.int16]] = {}
        # Each outbound audio track declared at another rate than the wire's,
        # and the converter that brings it to 48 kHz before it is buffered.
        self._audio_converters: dict[str, AudioRateConverter] = {}
        self._audio_lock = threading.Lock()
        self._audio_thread: threading.Thread | None = None

        # Outbound media the peer manufactured or discarded. Each counter is
        # written by one thread and read by the stats sampler, which only ever
        # needs a recent value, so plain ints are enough.
        self._silence_frames: dict[str, int] = {}
        # Consecutive ticks a track has gone without a frame of the model's
        # audio. A track that has never delivered starts idle, so nothing is
        # sent or counted until it does.
        self._idle_ticks: dict[str, int] = {}
        self._dropped_samples = 0
        self._dropped_bundles = 0
        # (monotonic time, per-track silence counts) of the previous stats
        # sample, the baseline the under-production warning is measured
        # against. Per track, so one starved stream is not averaged away by
        # the others keeping up.
        self._last_silence_sample: tuple[float, dict[str, int]] | None = None

        self._paused_tracks: set[str] = set()
        # The descriptions negotiation settled on, never mutated. Every pause
        # rewrites them from scratch against the current pause set rather than
        # editing the last rewrite: an edit only carries the change it makes, so
        # resuming one track would hand back a description that had forgotten
        # every other track was paused.
        self._offer_sdp = ""
        self._answer_sdp = ""
        # Which tracks the descriptions libwebrtc holds are paused for. Starts
        # unset so the first change always applies, then tracks what was
        # actually accepted so a request that changes nothing does nothing.
        self._applied_pauses: frozenset[str] | None = None
        # How many local renegotiations have gone out. Each description has to
        # carry a session version past the last one, or it describes no change.
        self._renegotiations = 0
        # Serialises those re-applications: a pause and a resume racing would
        # leave libwebrtc holding whichever description landed last.
        self._sdp_lock = asyncio.Lock()
        # The one task that applies pauses, and whether the pause set changed
        # since its current pass read it. A client toggling a track faster than
        # libwebrtc can renegotiate keeps that task busy rather than queueing a
        # task per request behind the SDP lock.
        self._pauses_applier_running = False
        self._pauses_changed = False
        self._pauses_lock = threading.Lock()
        self._stop_event = threading.Event()
        # The wire is connected once the peer connection is up and both data
        # channels are open. The three facts arrive from different libwebrtc
        # observers, on their own threads, in no fixed order; the lock makes
        # the check that combines them fire the callback exactly once.
        self._ready_lock = threading.Lock()
        self._peer_connected = False
        self._data_open = False
        self._control_open = False
        self._connected = threading.Event()
        # Inbound frames that arrived before the wire counted as open, in arrival
        # order, each with the codec version and channel it came in on. Guarded
        # by ``_ready_lock`` so a frame is either held or delivered, never both.
        self._early_frames: list[tuple[bytes, ProtocolVersion, Channel, float | None]] = []

        logger.info("WebRTCPeer initialized")

    # =========================================================================
    # Seam: inbound callback registrars
    # =========================================================================

    def on_message(self, callback: Callable[[bytes, ProtocolVersion, Channel], None]) -> None:
        """Register the sink for inbound frames on either channel.

        A frame that arrives before the wire is open is held and delivered, in
        arrival order, right after the connected callback, so the receiver
        always learns of the connection before it sees any of its frames.
        """
        self._cb_message = callback

    def on_media(self, callback: Callable[[str, InputFrame], None]) -> None:
        """Register the sink for inbound media frames, by track name."""
        self._cb_media = callback

    def on_ping(self, callback: Callable[[], None]) -> None:
        """Register the sink for client liveness pings."""
        self._cb_ping = callback

    def on_connected(self, callback: Callable[[], None]) -> None:
        """Register the sink for the wire becoming able to carry frames.

        Fires once the peer connection is connected and both the data and the
        control channel are open, so a frame sent from the callback reaches
        the client. The peer connection reaches its connected state first; the
        channels open after it, once the SCTP association is up.

        Frames the client sent before then are delivered to the message sink
        immediately after this callback.
        """
        self._cb_connected = callback

    def on_disconnect(self, callback: Callable[[], None]) -> None:
        """Register the sink for the wire being lost."""
        self._cb_disconnect = callback

    # =========================================================================
    # Negotiation
    # =========================================================================

    async def _negotiate(self, sdp_offer: str) -> str:
        """Create the peer connection, answer the offer, and gather ICE.

        Returns the answer SDP with the runtime's gathered candidates embedded.

        Raises:
            ValueError: If the offer is empty.
            RuntimeError: If the peer is stopped mid-negotiation.
        """
        if not sdp_offer.strip():
            raise ValueError("empty SDP offer")

        loop = asyncio.get_running_loop()
        self._loop = loop
        factory = _get_factory(self._config)

        observer = rw.PeerConnectionObserver()
        observer.on_connection_state_change = self._on_connection_state_change
        observer.on_ice_gathering_change = self._on_ice_gathering_change
        observer.on_ice_candidate = self._on_ice_candidate
        observer.on_track = self._on_track
        observer.on_data_channel = self._on_data_channel

        pc = factory.create_peer_connection(_build_rtc_config(self._config), observer)
        self._pc = pc
        await _apply_bitrate_limits(pc, self._config)

        self._offer_sdp = deduplicate_bundle_pts(sdp_offer)
        self._step_frames_offered = has_session_attribute(self._offer_sdp, ENCODED_STEP_FRAMES)
        if self._step_frames_offered:
            self._step_codecs = _step_frame_codecs()
        offer = rw.SessionDescription("offer", self._offer_sdp)
        await pc.set_remote_description(offer)
        self._raise_if_stopped()

        await self._attach_out_tracks(pc, factory)

        answer = await pc.create_answer()
        # Substituting the ICE credentials has to happen HERE: setting the local
        # description is what creates the transport and starts gathering, so a
        # substitution after it has nothing left to act on. Nothing is
        # substituted unless the configuration asks for it, which is the usual
        # case -- the media engine's own credentials are used.
        credentials = self._config.ice_credentials
        if credentials is not None:
            answer = answer.with_ice_credentials(credentials.ufrag, credentials.pwd)
        self._answer_sdp = answer.sdp
        self._step_frame_encodings = self._negotiated_step_frame_encodings(answer.sdp)
        await pc.set_local_description(answer)
        # The answer describes every outbound track as sending, which is the
        # session a joining client expects to read.
        self._applied_pauses = frozenset()
        self._raise_if_stopped()

        timeout_s = self._config.ice_gathering_timeout_ms / 1000.0
        gathered = await loop.run_in_executor(
            None, lambda: self._ice_gathering_done.wait(timeout=timeout_s)
        )
        if not gathered:
            logger.warning("ICE gathering timed out; answering with partial candidates")

        with self._ice_lock:
            candidates = list(self._ice_candidates)

        self._start_pumps()
        # Nothing goes out until a client asks for it. The answer already
        # describes these tracks as sending, so this is a pause like any other
        # rather than a special case in the negotiation: it takes each section
        # out of the session behind the answer, and the client's `resume_track`
        # puts back the ones it wants.
        for info in self._track_by_mid.values():
            if info.direction is TrackDirection.OUT:
                self.pause_track(info.name)
        answer_sdp = embed_ice_candidates(answer.sdp, candidates)
        # Only the client reads the attribute, so it is added to the answer the
        # client gets rather than to the one libwebrtc holds.
        if self._step_frames_answered:
            answer_sdp = add_session_attribute(answer_sdp, ENCODED_STEP_FRAMES)
        return answer_sdp

    def _negotiated_step_frame_encodings(
        self, answer_sdp: str
    ) -> dict[str, step_pb2.FrameEncoding.ValueType]:
        """Read each mapped track's step frame encoding from the answer.

        A video track takes the encoding of the first codec its section lists,
        the one the section negotiated; every other track is ``RAW``. The
        client reads the same codec from the answer, so the answer declares
        encoded step frames only when this connection can carry every mapped
        video track in the codec its section negotiated, in that track's
        direction. A section that negotiated a codec this process cannot use
        that way makes every track ``RAW`` and leaves the attribute out of the
        answer, so both peers read the connection as raw.
        """
        raw: dict[str, step_pb2.FrameEncoding.ValueType] = {
            info.name: step_pb2.FRAME_ENCODING_RAW for info in self._track_by_mid.values()
        }
        if not (self._step_frames_offered and self._step_codecs):
            return raw
        encodings = dict(raw)
        for mid, info in self._track_by_mid.items():
            if info.kind is not TrackKind.VIDEO:
                continue
            negotiated = section_codecs(answer_sdp, mid)[:1]
            if not negotiated or negotiated[0] not in self._step_codecs.for_direction(
                info.direction
            ):
                logger.info(
                    "track %r negotiated %s, which this process cannot carry its step frames "
                    "in; every step frame of the connection stays raw",
                    info.name,
                    negotiated[0] if negotiated else "no codec",
                )
                return raw
            encodings[info.name] = BY_SDP_NAME[negotiated[0]].encoding
        self._step_frames_answered = True
        return encodings

    @property
    def step_frame_encodings(self) -> Mapping[str, step_pb2.FrameEncoding.ValueType]:
        """The encoding each track's step frames take on this connection, by track name.

        Fixed by negotiation for the connection's life. Every track the client
        mapped is listed, ``FRAME_ENCODING_RAW`` unless the client declared
        encoded step frames and the track's section negotiated a codec this
        process can encode (for a track the model sends) or decode (for one it
        receives). A track not listed is ``RAW`` too.
        """
        return dict(self._step_frame_encodings)

    def _step_codec_preferences(
        self, mid: str | None, info: TrackInfo | None
    ) -> list[rw.VideoCodec]:
        """Return a stepped video section's codec preferences: the client's, as far as they go.

        The client's codecs for the section, in its order, that this connection
        can carry the track's step frames in. Empty for a section that is not
        a stepped video track's, and for one that shares no such codec.
        """
        if not self._step_frames_offered or mid is None or info is None:
            return []
        if info.kind is not TrackKind.VIDEO:
            return []
        usable = self._step_codecs.for_direction(info.direction)
        return [
            BY_SDP_NAME[name].codec
            for name in section_codecs(self._offer_sdp, mid)
            if name in usable and name in BY_SDP_NAME
        ]

    async def _attach_out_tracks(
        self,
        pc: rw.PeerConnection,
        factory: rw.PeerConnectionFactory,
    ) -> None:
        """Bind an outbound track to each transceiver the model sends on.

        Also applies the configured video codec preference order to every video
        transceiver.

        After ``set_remote_description`` libwebrtc has a transceiver per m-section
        carrying the offer's mid. A mid that maps to an ``OUT`` track (the client
        offered it recvonly) gets a fresh sender track and a send-only direction.
        Every video transceiver — sending or receiving — gets the codec preference
        order so both directions of a bundled connection negotiate the same
        preferred codec, not just the ones this side sends on.

        ``set_local_description`` makes each video transceiver's own sender
        actually encode with whichever preferred codec was negotiated, once
        negotiation completes — ``set_codec_preferences`` here only shapes what
        gets negotiated.

        An offer that declares encoded step frames changes two things (see the
        module's Encoded step frames note): an ``OUT`` transceiver goes
        send-only with no track, so it never carries media, and a mapped video
        transceiver prefers the client's codecs this connection can carry the
        track's step frames in, falling back to the configured order when there
        are none.

        ``transceivers()``, ``set_direction()``, ``set_track()``, and
        ``set_codec_preferences()`` are all natively awaitable. Must run before
        ``create_answer()``: a codec preference only takes effect on the next
        SDP generated for that transceiver.
        """
        transceivers = await pc.transceivers()
        codec_preferences = _video_codec_preferences(self._config)
        for transceiver in transceivers:
            mid = transceiver.mid()
            info = self._track_by_mid.get(mid) if mid is not None else None
            if (
                self._step_frames_offered
                and info is not None
                and info.direction is TrackDirection.OUT
            ):
                await transceiver.set_direction(rw.TransceiverDirection.SendOnly)
            elif info is not None and info.direction is TrackDirection.OUT:
                if info.kind is TrackKind.VIDEO:
                    track = factory.create_video_track(info.name)
                else:
                    # LocalPush, not the factory ADM: each outbound audio track
                    # gets its own source, so one peer's audio cannot reach
                    # another's encoder. See the module docstring.
                    track = factory.create_audio_track_with_options(
                        info.name, source=rw.AudioTrackSource.LocalPush
                    )
                await transceiver.set_track(track)
                await transceiver.set_direction(rw.TransceiverDirection.SendOnly)
                if info.kind is TrackKind.VIDEO:
                    await _apply_sender_bitrate(transceiver, self._config)
                self._out_tracks[info.name] = track
            if transceiver.kind() != rw.MediaKind.Video:
                continue
            preferences = self._step_codec_preferences(mid, info) or codec_preferences
            if preferences:
                await transceiver.set_codec_preferences(preferences)

    def _raise_if_stopped(self) -> None:
        if self._stop_event.is_set():
            raise RuntimeError("peer stopped during negotiation")

    # =========================================================================
    # Observer callbacks (libwebrtc threads)
    # =========================================================================

    def _on_connection_state_change(self, state: rw.PeerConnectionState) -> None:
        logger.debug("connection state changed to %r", state)
        if state == rw.PeerConnectionState.Connected:
            with self._ready_lock:
                self._peer_connected = True
                self._fire_connected_if_ready()
        elif _is_terminal_state(state):
            loop = self._loop
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(self._report_loss)

    def _on_ice_gathering_change(self, state: rw.IceGatheringState) -> None:
        if state == rw.IceGatheringState.Complete:
            self._ice_gathering_done.set()

    def _on_ice_candidate(self, candidate: rw.IceCandidate) -> None:
        with self._ice_lock:
            self._ice_candidates.append((candidate.sdp_mline_index, candidate.candidate))

    def _on_track(self, kind: rw.MediaKind, track: rw.Track) -> None:
        """Wire an inbound track's frames to the media callback, by track name.

        Fires on a libwebrtc thread while the remote description is being applied.

        A frame's metadata arrives on ``VideoFrame.metadata`` whenever the sender
        attached a trailer and both peers negotiated support for it: the binding
        advertises the capability in the SDP and reads the trailer off the wire on
        its own.
        """
        in_tracks = self._track_map.by_direction(TrackDirection.IN)
        if kind == rw.MediaKind.Video:
            name = self._inbound_name(in_tracks, TrackKind.VIDEO, self._in_video_seen)
            self._in_video_seen += 1
            self._in_tracks[name] = track
            track.on_video_frame(self._make_video_sink(name))
        elif kind == rw.MediaKind.Audio:
            name = self._inbound_name(in_tracks, TrackKind.AUDIO, self._in_audio_seen)
            self._in_audio_seen += 1
            self._in_tracks[name] = track
            track.on_audio_frame(self._make_audio_sink(name))

    @staticmethod
    def _inbound_name(in_tracks: list[TrackInfo], kind: TrackKind, seen: int) -> str:
        matching = [t for t in in_tracks if t.kind is kind]
        if seen < len(matching):
            return matching[seen].name
        return f"{kind.value}-{seen + 1}"

    def fold_handoffs(self) -> None:
        """Add the engine's hand-offs since the previous fold to this window's stages.

        The engine keeps running totals since a callback was set: on each
        inbound video track, ``sink_convert`` and ``handoff`` over its frames,
        and ``handoff`` on the data channel over its messages. A window's worth
        is the difference since the previous fold. The first fold counts
        everything so far, and a count that went backwards (a callback set
        again) counts from zero.
        """
        for name, track in list(self._in_tracks.items()):
            if track.kind() != rw.MediaKind.Video:
                continue
            try:
                now = track.handoff_stats()
            except Exception:
                logger.debug("handoff_stats failed on track %s", name, exc_info=True)
                continue
            before = self._frame_handoffs_seen.get(name)
            self._frame_handoffs_seen[name] = now
            convert_s, handoff_s, frames = now.convert_s, now.handoff_s, now.frames
            if before is not None and frames >= before.frames:
                convert_s -= before.convert_s
                handoff_s -= before.handoff_s
                frames -= before.frames
            self.frame_stages.add(name, "sink_convert", convert_s * 1000.0, frames)
            self.frame_stages.add(name, "handoff", handoff_s * 1000.0, frames)
        channel = self._data_channel
        if channel is None:
            return
        try:
            now = channel.handoff_stats()
        except Exception:
            logger.debug("handoff_stats failed on the data channel", exc_info=True)
            return
        before = self._message_handoffs_seen
        self._message_handoffs_seen = now
        handoff_s, messages = now.handoff_s, now.messages
        if before is not None and messages >= before.messages:
            handoff_s -= before.handoff_s
            messages -= before.messages
        self.message_stages.add("handoff", handoff_s * 1000.0, messages)

    def _make_video_sink(
        self, name: str
    ) -> Callable[[bytes, int, int, rw.FrameMetadata | None], None]:
        """Build the callback that turns one decoded video frame into an InputFrame.

        The fourth argument is the trailer the sender attached, when it was there
        to read and the receiver transform is in place to strip it. It carries the
        sender's own bytes and, beside them, the capture time the sender declared
        for the frame, which reaches the model as that frame's capture time.
        """

        def sink(
            bgra: bytes, width: int, height: int, meta: rw.FrameMetadata | None = None
        ) -> None:
            if self._stop_event.is_set():
                return
            decoded_at = time.perf_counter()
            metadata = bytes(meta.user_data) if meta is not None else b""
            rgb = bgra_to_rgb(bgra, width, height)
            converted_at = time.perf_counter()
            # Zero is the trailer's "unset", and it is not a clock reading: a frame
            # captured at the epoch is not what a sender means by it.
            capture_us = meta.capture_time_us if meta is not None else 0
            frame = InputFrame(
                data=rgb,
                # An empty trailer is a frame the sender attached nothing to.
                metadata=metadata or None,
                capture_time_us=capture_us or None,
            )
            self._fire(self._deliver_video, name, frame, decoded_at, converted_at)

        return sink

    def _deliver_video(
        self, name: str, frame: InputFrame, decoded_at: float, converted_at: float
    ) -> None:
        """Hand a decoded frame on, timing its trip from the decoder to the model's input.

        ``delivery`` holds two parts, timed too: ``to_rgb``, the conversion of
        the engine's BGRA, and ``loop_wait``, the wait for the event loop to
        run this.
        """
        started = time.perf_counter()
        if self._cb_media is not None:
            self._cb_media(name, frame)
        self.frame_stages.add(name, "to_rgb", (converted_at - decoded_at) * 1000.0)
        self.frame_stages.add(name, "loop_wait", (started - converted_at) * 1000.0)
        self.frame_stages.add(name, "delivery", (time.perf_counter() - decoded_at) * 1000.0)

    def _make_audio_sink(self, name: str) -> Callable[[bytes, int, int, int], None]:
        """Build the callback that turns decoded PCM into InputFrames at the track's rate.

        The decoder reports the rate it decoded at, which need not be the rate
        the track declares, so the samples are brought to the declared rate
        before the model sees them. A track the model does not declare keeps
        the decoded rate. Ahead of each frame go the frames of silence owed
        for the 10 ms periods that passed with none (see the module's Inbound
        silence note).
        """
        declared = next(
            (
                int(info.rate)
                for info in self._track_map.by_direction(TrackDirection.IN)
                if info.name == name and info.rate > 0
            ),
            None,
        )
        track = _InboundAudio(AudioRateConverter(declared) if declared is not None else None)
        self._in_audio[name] = track

        def sink(pcm: bytes, sample_rate: int, channels: int, frames: int) -> None:
            if self._stop_event.is_set() or sample_rate <= 0 or frames <= 0:
                return
            samples = inbound_audio_to_mono(pcm, channels)
            with track.lock:
                owed = track.silence.received(time.monotonic(), frames / sample_rate)
                track.frames, track.sample_rate = frames, sample_rate
                self._deliver_silence(name, track, owed)
                self._deliver_audio(name, track, samples, sample_rate)

        return sink

    def _deliver_audio(
        self, name: str, track: _InboundAudio, samples: npt.NDArray[np.int16], sample_rate: int
    ) -> None:
        """Hand the model one frame of a received audio track, at the track's rate.

        Called with ``track.lock`` held.
        """
        if track.converter is not None:
            samples = track.converter.convert(samples, sample_rate)
            if not samples.size:
                return
        self._fire(self._cb_media, name, InputFrame(data=samples))

    def _deliver_silence(self, name: str, track: _InboundAudio, owed: int) -> None:
        """Hand the model *owed* frames of silence for a received audio track.

        Each is the size of the last frame the engine delivered for the track.
        Called with ``track.lock`` held.
        """
        for _ in range(owed):
            silence = np.zeros((1, track.frames), dtype=np.int16)
            self._deliver_audio(name, track, silence, track.sample_rate)

    def _make_up_inbound_silence(self) -> None:
        """Hand the model the silence now due on every received audio track.

        Iterates a snapshot: the engine adds tracks from its own thread.
        """
        now = time.monotonic()
        for name, track in list(self._in_audio.items()):
            with track.lock:
                self._deliver_silence(name, track, track.silence.due(now))

    def _on_data_channel(self, channel: rw.DataChannel) -> None:
        """Adopt a channel the client opened and watch for it to become open.

        The channel is handed over while still connecting and opens shortly
        after, so the transition callback is what usually reports it open. The
        state is also read once the callback is in place, for a channel that
        opened before this ran; either way the open is marked exactly once.
        """
        if channel.label() == CONTROL_CHANNEL_LABEL:
            self._control_channel = channel
            wire_channel = Channel.CONTROL
        else:
            self._data_channel = channel
            wire_channel = Channel.DATA
        channel.on_message(self._make_message_sink(wire_channel))
        channel.on_state_change(self._make_channel_state_sink(wire_channel))
        self._set_channel_open(wire_channel, channel.state() == rw.DataChannelState.Open)

    def _make_channel_state_sink(self, channel: Channel) -> Callable[[rw.DataChannelState], None]:
        def sink(state: rw.DataChannelState) -> None:
            self._set_channel_open(channel, state == rw.DataChannelState.Open)

        return sink

    def _set_channel_open(self, channel: Channel, is_open: bool) -> None:
        """Record whether *channel* is open right now.

        Readiness follows the channel's current state rather than latching on
        its first open, so a channel that opens and closes again before the
        peer connection reports itself connected does not count toward a wire
        that can no longer carry frames.
        """
        with self._ready_lock:
            if channel is Channel.CONTROL:
                self._control_open = is_open
            else:
                self._data_open = is_open
            self._fire_connected_if_ready()

    def _fire_connected_if_ready(self) -> None:
        """Report the wire connected once, when every part of it is up.

        Called with ``_ready_lock`` held. The frames held while the wire was not
        open are scheduled right behind the connected callback, so the loop runs
        that callback first and then each frame in the order it arrived.
        """
        if self._stop_event.is_set() or self._connected.is_set():
            return
        if self._peer_connected and self._data_open and self._control_open:
            self._connected.set()
            self._fire(self._cb_connected)
            held, self._early_frames = self._early_frames, []
            for payload, version, channel, arrived_at in held:
                self._deliver(payload, version, channel, arrived_at)

    def _make_message_sink(self, channel: Channel) -> Callable[[bytes, bool], None]:
        def sink(data: bytes, binary: bool) -> None:
            if self._stop_event.is_set():
                return
            if not binary:
                self._fire(self._refuse_text_frame, channel)
                return
            arrived_at = time.perf_counter()
            payload = bytes(data)
            with self._ready_lock:
                if not self._connected.is_set():
                    self._hold(payload, channel, arrived_at)
                    return
                self._deliver(payload, self.protocol_version, channel, arrived_at)

        return sink

    def _refuse_text_frame(self, channel: Channel) -> None:
        """Close the connection of a client that sent a text frame.

        Every frame on the wire is binary protobuf, so a text frame comes from
        a client that speaks another protocol, such as JSON. Nothing it sends
        can be read and nothing sent to it can be understood, so the
        connection is closed rather than left to drop its frames one by one.
        """
        if self._stop_event.is_set():
            return
        logger.warning(
            "closing the connection: the client sent a text frame on the %s channel, "
            "and the runtime reads binary protobuf frames only",
            channel.value,
        )
        self._report_loss()

    def _hold(self, payload: bytes, channel: Channel, arrived_at: float | None = None) -> None:
        """Keep a frame that arrived before the wire is open, within the bound.

        *arrived_at* rides with it, so the frame's ``loop_wait`` covers the
        hold. Called with ``_ready_lock`` held.
        """
        if len(self._early_frames) >= _MAX_EARLY_FRAMES:
            logger.warning(
                "dropping an inbound frame on %s: %d frames already wait for the wire to open",
                channel,
                _MAX_EARLY_FRAMES,
            )
            return
        self._early_frames.append((payload, self.protocol_version, channel, arrived_at))

    def _deliver(
        self,
        payload: bytes,
        version: ProtocolVersion,
        channel: Channel,
        arrived_at: float | None = None,
    ) -> None:
        """Hand one inbound frame to the message sink and note the client's liveness."""
        self._fire(self._message_on_loop, payload, version, channel, arrived_at)
        self._fire(self._cb_ping)

    def _message_on_loop(
        self,
        payload: bytes,
        version: ProtocolVersion,
        channel: Channel,
        arrived_at: float | None,
    ) -> None:
        """Pass a frame to the message sink, on the loop, timing its ``loop_wait``.

        ``loop_wait`` runs from the frame reaching this peer's sink until the
        event loop runs this, for the channel whose messages are timed.
        """
        if arrived_at is not None and channel is Channel.DATA:
            self.message_stages.add("loop_wait", (time.perf_counter() - arrived_at) * 1000.0)
        if self._cb_message is not None:
            self._cb_message(payload, version, channel)

    def _report_loss(self) -> None:
        """Release the wire and report an involuntary loss, exactly once.

        Runs on the asyncio loop. Dropping the peer connection here — off the
        libwebrtc callback thread — lets its destructor close cleanly, and honours
        the seam's contract that a peer fires disconnect only after it has let go
        of its own wire, so the connection does not close it again.
        """
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        with self._ready_lock:
            self._connected.clear()
            self._peer_connected = False
            self._data_open = False
            self._control_open = False
        self._release_wire()
        # The connection does not close a peer that reported its own loss, so
        # the teardown's emptying never runs for it.
        self._drop_outbound_media()
        self._fire(self._cb_disconnect)

    def _drain_channels(self) -> None:
        """Close each open chunked channel once what it queues has left.

        A frame sent on a chunked channel can still sit in the channel's queue,
        above libwebrtc's buffer, when the connection is torn down, and letting
        go of the connection would discard it. Closing the channel first sends
        it, so a frame queued ahead of the close arrives ahead of it. A plain
        channel has no such queue and is left to the connection.
        """
        deadline = time.monotonic() + _CLOSE_DRAIN_S
        for channel in (self._data_channel, self._control_channel):
            if channel is None or channel.state() != rw.DataChannelState.Open:
                continue
            try:
                if channel.is_chunked():
                    channel.close(drain_timeout=max(0.0, deadline - time.monotonic()))
            except Exception:
                logger.debug("data-channel close failed", exc_info=True)

    def _release_wire(self) -> None:
        with self._ready_lock:
            self._early_frames.clear()
        self._pc = None
        self._data_channel = None
        self._control_channel = None
        self._out_tracks.clear()
        self._in_tracks.clear()
        self._in_audio.clear()
        self._frame_handoffs_seen.clear()
        self._message_handoffs_seen = None

    def _fire(self, callback: Callable[..., None] | None, *args: Any) -> None:
        """Invoke an inbound callback on the asyncio loop, if one is registered."""
        loop = self._loop
        if loop is None or callback is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(callback, *args)

    # =========================================================================
    # Outbound media pumps (background threads)
    # =========================================================================

    def _start_pumps(self) -> None:
        self._frame_thread = threading.Thread(
            target=self._frame_drain_loop, name="libwebrtc-frame-drain", daemon=True
        )
        self._frame_thread.start()
        self._audio_thread = threading.Thread(
            target=self._audio_feed_loop, name="libwebrtc-audio-feed", daemon=True
        )
        self._audio_thread.start()

    def _frame_drain_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                bundle, queued_at, flushes = self._frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self._push_bundle(bundle, queued_at, flushes)
            except Exception:
                logger.debug("outbound frame push failed", exc_info=True)

    def _push_bundle(
        self, bundle: MediaBundle, queued_at: float | None = None, flushes: int | None = None
    ) -> None:
        """Push a bundle's video and buffer its audio for the feeder thread.

        Video crosses the boundary immediately, carrying the frame's metadata
        into the encoded packet's trailer. Audio is brought to 48 kHz and
        appended to the shallow buffer the feeder drains in 10 ms frames via
        ``track.push_pcm()``.

        A bundle queued under an earlier flush count was queued before a
        flush that has since landed, and is dropped whole, or loses the tracks
        that flush named; the count is checked again under the flush's lock
        right before a video frame is pushed.
        """
        if self._flushed(flushes):
            return
        for track_name, data in bundle.tracks.items():
            info = data.info
            if track_name in self._paused_tracks or info.name in self._paused_tracks:
                continue
            if self._flushed(flushes, track_name, info.name):
                continue
            name = self._attached_name(track_name, info)
            if name is None:
                continue
            if info.kind is TrackKind.VIDEO:
                started = time.perf_counter()
                bgra, width, height = rgb_to_bgra(data.data)
                converted_at = time.perf_counter()
                # A bundle reaching the wire holds one frame, so it holds one
                # metadata value: a batch's list is resolved when it is split.
                metadata = data.metadata if isinstance(data.metadata, bytes) else None
                with self._video_lock:
                    # A flush can land while the frame converts.
                    if self._flushed(flushes, track_name, info.name):
                        continue
                    # Deliberately unstamped: see the module's Audio/video sync note.
                    self._out_tracks[name].push_video_frame(bgra, width, height, user_data=metadata)
                if queued_at is not None:
                    pushed_at = time.perf_counter()
                    # output_queue holds three parts: the wait for this thread,
                    # the conversion to the engine's BGRA, and the engine
                    # taking the frame.
                    for stage, ms in (
                        ("feed_wait", started - queued_at),
                        ("to_bgra", converted_at - started),
                        ("ingest", pushed_at - converted_at),
                        ("output_queue", pushed_at - queued_at),
                    ):
                        self.frame_stages.add(name, stage, ms * 1000.0)
            else:
                self._enqueue_audio(
                    name,
                    to_int16_mono(data.data),
                    flushes,
                    rate=info.rate,
                    keys=(track_name, info.name),
                )

    def _at_wire_rate(
        self, name: str, rate: float, samples: npt.NDArray[np.int16]
    ) -> npt.NDArray[np.int16]:
        """Bring an outbound audio track's samples from its declared *rate* to 48 kHz.

        The feeder hands libwebrtc 48 kHz frames whatever rate the track
        declares, so samples at any other rate are resampled first, by a
        converter kept per track so the stream stays continuous across
        bundles. A track that declares no rate is taken to be at 48 kHz.
        Called under ``_audio_lock``, which a flush clears the converters under.
        """
        rate = int(rate)
        if rate <= 0 or rate == _AUDIO_SAMPLE_RATE:
            return samples
        converter = self._audio_converters.get(name)
        if converter is None:
            converter = self._audio_converters[name] = AudioRateConverter(_AUDIO_SAMPLE_RATE)
        return converter.convert(samples.reshape(1, -1), rate).reshape(-1)

    def _attached_name(self, track_name: str, info: TrackInfo) -> str | None:
        """Resolve a bundle entry to the name its outbound track is held under.

        A producer may key a bundle by either the track's own name or the name
        the model declared it under; the wire knows it by one of them.
        """
        if info.name in self._out_tracks:
            return info.name
        if track_name in self._out_tracks:
            return track_name
        return None

    def _enqueue_audio(
        self,
        name: str,
        samples: npt.NDArray[np.int16],
        flushes: int | None = None,
        *,
        rate: float = 0.0,
        keys: tuple[str, ...] = (),
    ) -> None:
        """Append mono samples to *name*'s outbound buffer at 48 kHz, capping its depth.

        Samples at another declared *rate* are resampled to 48 kHz first, under
        the same lock and after the same checks as the buffer, so a bundle a
        flush made stale leaves no state behind in the track's converter.

        Trimming an overfull buffer discards the oldest samples, which the wire
        can only express by pulling everything after them earlier. The count is
        reported so sustained over-production is a number rather than a
        complaint about the sound.

        Samples from a bundle queued before a flush that landed while the
        bundle was being pushed are dropped, when that flush named the track
        (by *name* or any of *keys*) or every track; the check shares the
        flush's lock.
        So are samples of a bundle still converting when the peer is done:
        the check shares the lock its buffers are dropped under.
        """
        if not samples.size:
            return
        with self._audio_lock:
            if self._flushed(flushes, name, *keys):
                return
            if self._stop_event.is_set():
                return
            samples = self._at_wire_rate(name, rate, samples)
            buf = self._audio_bufs.get(name, _EMPTY_AUDIO)
            buf = np.concatenate([buf, samples])
            overflow = buf.size - _AUDIO_BUFFER_MAX_SAMPLES
            if overflow > 0:
                buf = buf[overflow:]
                self._dropped_samples += overflow
            self._audio_bufs[name] = buf

    def _audio_feed_loop(self) -> None:
        """Feed one 10 ms frame per tick to every LocalAudioSource track.

        A track's RTP timestamp counts the samples handed to it, so the feed is
        what carries wall-clock time onto the wire: every tick pushes a frame to
        each track, the model's when that track's buffer holds one and silence
        when it does not. One thread serves them all — a 10 ms tick is far more
        time than N buffer reads need, and a shared tick keeps the tracks on one
        cadence rather than N drifting ones. A stall long enough to miss whole
        ticks is repaid in frames, up to ``_AUDIO_MAX_CATCHUP_FRAMES``, so the
        sample counts stay on the clock.

        Each tick also makes up the inbound silence that is due, which is
        counted from the clock and so needs no repaying.
        """
        next_tick = time.monotonic() + _AUDIO_FRAME_SECONDS
        while not self._stop_event.is_set():
            self._push_audio_tick()
            self._make_up_inbound_silence()
            next_tick += _AUDIO_FRAME_SECONDS
            now = time.monotonic()
            if now > next_tick:
                missed = min(
                    int((now - next_tick) / _AUDIO_FRAME_SECONDS) + 1, _AUDIO_MAX_CATCHUP_FRAMES
                )
                for _ in range(missed):
                    self._push_audio_tick()
                next_tick += missed * _AUDIO_FRAME_SECONDS
                if next_tick < now:
                    next_tick = now + _AUDIO_FRAME_SECONDS
            sleep = next_tick - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)

    def _push_audio_tick(self) -> None:
        """Hand every unpaused outbound track its one frame for this tick.

        Which of them are audio is settled in :meth:`_push_audio_frame`, along
        with whether they are still there at all; this decides only who the
        client is still asking for.

        Iterates a snapshot of the names: negotiation and teardown both rewrite
        the map from other threads.
        """
        for name in list(self._out_tracks):
            self._push_audio_frame(name)

    def _push_audio_frame(self, name: str) -> None:
        """Hand one audio track exactly one 10 ms frame, the model's or silence.

        Resolves the track itself and does nothing unless *name* still names an
        audio track on this wire — a session sending only video is owed nothing
        and must not be charged for it.

        Every other tick pushes, without exception. The track's RTP timestamp is
        a sample counter that only moves when samples are handed over, while the
        sender reports libwebrtc emits alongside it estimate their timestamp as
        "the last frame's plus the time since" — so a feeder that stops leaves
        the two disagreeing by exactly the time it stopped for. The client dates
        the audio that follows from the reports, finds it older than it is, and
        plays it ahead of the video. Nothing on the wire can undo that: the
        counter advances only by sending, so time only reaches the client as
        samples.

        What varies is which samples, and whose fault the silence is. A paused
        track is fed silence rather than the model's audio — the client asked
        not to hear it, not to lose the clock. A track past
        ``_AUDIO_GRACE_TICKS`` without a frame is idle rather than stalled, so
        its silence stops counting as under-production, but it does not stop.

        """
        track = self._out_tracks.get(name)
        # The binding hands out a fresh enum per call, so match by value.
        if track is None or track.kind() != rw.MediaKind.Audio:
            return
        paused = name in self._paused_tracks
        pushed = False
        if not paused:
            # The model's frame leaves its buffer and reaches the track under
            # the flush's lock, so a flush lands before the frame is taken or
            # after it is on the wire, never in between.
            with self._audio_lock:
                buf = self._audio_bufs.get(name, _EMPTY_AUDIO)
                if buf.size >= _AUDIO_FRAME_SAMPLES:
                    chunk = buf[:_AUDIO_FRAME_SAMPLES]
                    self._audio_bufs[name] = buf[_AUDIO_FRAME_SAMPLES:]
                    self._push_pcm(track, chunk.tobytes())
                    pushed = True
        if pushed:
            self._idle_ticks[name] = 0
            return
        if not paused and name in self._idle_ticks:
            self._idle_ticks[name] = min(self._idle_ticks[name] + 1, _AUDIO_GRACE_TICKS)
            self._silence_frames[name] = self._silence_frames.get(name, 0) + 1
        self._push_pcm(track, _AUDIO_SILENT_FRAME)

    @staticmethod
    def _push_pcm(track: Any, payload: bytes) -> None:
        """Hand one 10 ms frame to *track*, logging a failure rather than raising it."""
        try:
            track.push_pcm(payload, _AUDIO_SAMPLE_RATE, 1)
        except Exception:
            logger.debug("audio feed push failed", exc_info=True)

    # =========================================================================
    # Seam: sending
    # =========================================================================

    def send_media(self, bundle: MediaBundle) -> None:
        """Enqueue a media bundle for the drain thread, dropping it when full.

        A dropped bundle takes its audio with it, so the drop is counted rather
        than left to surface as a shift between audio and video.
        """
        if self._stop_event.is_set() or not self._out_tracks:
            return
        try:
            self._frame_queue.put_nowait((bundle, time.perf_counter(), self._flushes))
        except queue.Full:
            self._dropped_bundles += 1
        # Closed between the check above and the put: the teardown has emptied
        # the queue already, and no drain thread will take this bundle now.
        if self._stop_event.is_set():
            self._empty_frame_queue()

    def flush_media(self, *, tracks: frozenset[str] | None = None) -> None:
        """Drop the media this peer still holds for the wire.

        The bundles waiting for the drain thread are dropped, along with any
        bundle already on its way, and so is each audio track's buffer: up to
        ``_AUDIO_BUFFER_MAX_SAMPLES`` that would otherwise play after the cut.
        The feeder keeps pushing one 10 ms frame per tick, silence until the
        model sends audio again, so each track's sample clock keeps running.
        Nothing dropped here counts as dropped media: the model asked for it.

        With *tracks*, only those tracks are dropped: the waiting bundles keep
        their other tracks, and only the named audio tracks lose their buffer.

        Once this returns, no frame queued before it reaches the wire: the
        last checks before a video push and an audio push share its locks.
        """
        with self._video_lock, self._audio_lock:
            self._flushes += 1
            if tracks is None:
                self._full_flush_at = self._flushes
                self._empty_frame_queue()
                self._audio_bufs.clear()
                # Audio after the cut is a new stretch: nothing the resampler holds
                # from before it may reach the wire.
                self._audio_converters.clear()
                return
            for name in tracks:
                self._track_flush_at[name] = self._flushes
            for name in [n for n in self._audio_bufs if n in tracks]:
                del self._audio_bufs[name]
            for name in [n for n in self._audio_converters if n in tracks]:
                del self._audio_converters[name]

    def _flushed(self, flushes: int | None, *names: str) -> bool:
        """Whether media queued under the flush count *flushes* was cut since.

        A flush of every track cuts it; with *names*, so does a flush that
        named one of them.
        """
        if flushes is None or flushes == self._flushes:
            return False
        if self._full_flush_at > flushes:
            return True
        return any(self._track_flush_at.get(name, 0) > flushes for name in names)

    def _drop_outbound_media(self) -> None:
        """Drop what the pumps had not taken yet, once the peer is done.

        A peer that is done is not freed by its refcount: the connection's
        pacer holds its send_media, and its callbacks hold the connection, so
        the peer lives until a garbage collection, and so would every frame
        left in its queue and every sample left in its audio buffers.
        """
        self._empty_frame_queue()
        # Under the lock an in-flight enqueue holds: one that got in first is
        # dropped here, and one after this sees the stop and adds nothing.
        with self._audio_lock:
            self._audio_bufs.clear()
            self._audio_converters.clear()

    def _empty_frame_queue(self) -> None:
        """Drop every bundle waiting for the drain thread."""
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    @property
    def message_chunking(self) -> bool:
        """Whether the data channel carries chunked messages.

        Decided by the media engine once the channel is open, from both sides'
        declarations; ``False`` before then.
        """
        channel = self._data_channel
        if channel is None:
            return False
        try:
            return channel.is_chunked()
        except Exception:
            return False

    @property
    def max_message_size(self) -> int:
        """The largest message, in bytes, this side sends on the data channel.

        On a chunked channel it is the limit this side's chunking declares,
        the config's ``max_message_size``; the client may take less, which
        :meth:`send_step_result` learns from the media engine. On a plain
        channel it is what one SCTP message takes.
        """
        if self.message_chunking:
            return self._config.max_message_size
        return _PLAIN_MAX_MESSAGE_SIZE

    async def send_step_result(self, payload: bytes) -> bool:
        """Send a step result on the data channel, reporting whether the engine took it.

        The media engine refuses a message larger than both sides' chunking
        allows, and this reports that refusal instead of losing the result.
        While the channel's queue is full the result waits for it to drain and
        is offered again, for as long as the connection is open. Results go out
        one at a time, in the order they were sent.

        Returns:
            ``False`` when the engine refused the message as too large;
            ``True`` once it is queued, or when the connection closed first.
        """
        async with self._step_results:
            while True:
                channel = self._data_channel
                if self._stop_event.is_set() or channel is None:
                    return True
                try:
                    channel.send(payload, binary=True)
                except rw.DataChannelMessageTooLarge:
                    return False
                except rw.DataChannelQueueFull:
                    await channel.drain(timeout=_STEP_RESULT_DRAIN_S)
                    continue
                except Exception:
                    logger.debug("step result send failed", exc_info=True)
                return True

    def send_message(self, payload: bytes) -> None:
        """Send an already-encoded frame over the data channel, as a binary frame."""
        self._send_on(self._data_channel, payload)

    def send_control(self, payload: bytes) -> None:
        """Send an already-encoded frame over the control channel, as a binary frame."""
        self._send_on(self._control_channel, payload)

    def _send_on(self, channel: rw.DataChannel | None, payload: bytes) -> None:
        if self._stop_event.is_set() or channel is None:
            return
        try:
            channel.send(payload, binary=True)
        except (rw.DataChannelMessageTooLarge, rw.DataChannelQueueFull) as exc:
            # Refused whole, with the channel left open: larger than the
            # client accepts, or more than the channel may queue. The frame is
            # lost, which is the sender's problem to see, unlike a send that
            # races teardown. Warned once per channel and kind of refusal;
            # repeats go to debug.
            label = channel.label()
            key = (label, type(exc))
            level = logging.DEBUG if key in self._refusals_warned else logging.WARNING
            self._refusals_warned.add(key)
            logger.log(
                level, "data-channel send refused: %d bytes on %s: %s", len(payload), label, exc
            )
        except Exception:
            logger.debug("data-channel send failed", exc_info=True)

    async def add_ice(self, candidate: IceCandidate) -> None:
        """Add a trickle-ICE candidate; valid before and after the wire connects.

        An empty candidate string is the end-of-candidates marker (RFC 8838);
        the native binding accepts it as a no-op.
        """
        pc = self._pc
        if self._stop_event.is_set() or pc is None:
            return
        ice = rw.IceCandidate(
            candidate=candidate.candidate,
            sdp_mid=candidate.sdp_mid,
            sdp_mline_index=candidate.sdp_mline_index,
        )
        await pc.add_ice_candidate(ice)

    # =========================================================================
    # Seam: track arbitration
    # =========================================================================

    def resume_track(self, name: str) -> None:
        """Resume the named outbound track — the client subscribing to it.

        Outbound tracks start paused, so this is how a track first reaches the
        wire as well as how it comes back.

        Audio resumes on the buffer the pause left behind, which by then holds
        less than a frame, so the feeder re-anchors to whatever arrives next
        rather than dating it from before the pause.
        """
        self._paused_tracks.discard(name)
        self._schedule_direction(name, active=True)

    def pause_track(self, name: str) -> None:
        """Pause the named outbound track (publisher arbitration).

        That track alone stops reaching the wire, and the others carry on: its
        video frames are dropped as bundles arrive, and its sender is taken out
        of the session so nothing at all goes out for it.
        """
        self._paused_tracks.add(name)
        self._schedule_direction(name, active=False)

    def _schedule_direction(self, name: str, *, active: bool) -> None:
        """Run the direction change on the loop, from whatever thread asked.

        One task per peer applies pauses. A request marks the pause set changed
        and starts that task only when it is not already running; the task
        applies passes until a pass starts with nothing new to apply, so a
        request made during a pass gets the next one.
        """
        loop = self._loop
        if loop is None or loop.is_closed() or self._stop_event.is_set():
            return
        with self._pauses_lock:
            self._pauses_changed = True
            if self._pauses_applier_running:
                return
            self._pauses_applier_running = True
        loop.call_soon_threadsafe(lambda: loop.create_task(self._apply_changed_pauses()))

    async def _apply_changed_pauses(self) -> None:
        try:
            while True:
                with self._pauses_lock:
                    if not self._pauses_changed:
                        self._pauses_applier_running = False
                        return
                    self._pauses_changed = False
                await self._apply_pauses()
        except BaseException:
            with self._pauses_lock:
                self._pauses_applier_running = False
            raise

    async def _apply_pauses(self) -> None:
        """Put the session's directions in step with which tracks are paused.

        A paused track's section goes inactive, which stops the stream at the
        engine; starting it again is the one event that makes ``ChannelSend``
        re-anchor its sample counter from the capture time, so the gap reaches
        the client as the gap it was rather than as audio dated too early. A
        sender that merely stops being fed cannot get that, because the sender
        reports carry on estimating their timestamp forward while the packets
        do not.

        Every outbound section is written on every pass, from the descriptions
        negotiation settled on. Editing the previous rewrite instead would carry
        only the change being made, so resuming one of two paused tracks would
        hand libwebrtc a description that had forgotten the other one was
        paused, and resume both.

        Nothing is signalled: the client's view of the session is unchanged and
        it simply receives nothing on a paused track meanwhile.
        """
        pc = self._pc
        if pc is None or not self._offer_sdp:
            return
        async with self._sdp_lock:
            if self._stop_event.is_set() or self._pc is None:
                return
            out_names = {info.name for info in self._track_by_mid.values()}
            paused = frozenset(self._paused_tracks & out_names)
            # A claim on an unpaused track asks for what the session already
            # says, and renegotiating that would restart streams for nothing.
            if paused == self._applied_pauses:
                return
            self._renegotiations += 1
            offer_sdp = bump_session_version(self._offer_sdp, self._renegotiations)
            answer_sdp = bump_session_version(self._answer_sdp, self._renegotiations)
            for mid, info in self._track_by_mid.items():
                if info.direction is not TrackDirection.OUT:
                    continue
                inactive = info.name in paused
                offer_sdp = set_media_direction(
                    offer_sdp, mid, "inactive" if inactive else "recvonly"
                )
                answer_sdp = set_media_direction(
                    answer_sdp, mid, "inactive" if inactive else "sendonly"
                )
            try:
                # The same order negotiation itself uses: the remote description
                # first, then the transceivers, then the local description.
                # Rewriting the SDP alone leaves each transceiver's own
                # direction where `_attach_out_tracks` set it, and libwebrtc
                # answers from the transceiver, not from the string.
                await pc.set_remote_description(rw.SessionDescription("offer", offer_sdp))
                await self._restate_out_tracks(pc, paused)
                await pc.set_local_description(rw.SessionDescription("answer", answer_sdp))
            except Exception:
                logger.warning("could not apply track pauses %s", sorted(paused), exc_info=True)
                return
            self._applied_pauses = paused

    async def _restate_out_tracks(self, pc: rw.PeerConnection, paused: frozenset[str]) -> None:
        """Put each outbound transceiver back in the state the pauses describe.

        Both halves matter. A transceiver carries its own direction, which the
        SDP does not set — libwebrtc answers from the transceiver — so a section
        written inactive while its transceiver still says send-only is a
        description that disagrees with the engine behind it. And re-applying the
        descriptions runs the negotiation again, so a sender that comes out of it
        without its track sends nothing at all.

        The tracks themselves are reused: creating fresh ones would restart the
        streams this exists to leave alone. A transceiver that never had a
        track, a stepped one, gets none and no sender bound.
        """
        for transceiver in await pc.transceivers():
            mid = transceiver.mid()
            info = self._track_by_mid.get(mid) if mid is not None else None
            if info is None or info.direction is not TrackDirection.OUT:
                continue
            track = self._out_tracks.get(info.name)
            if track is not None:
                await transceiver.set_track(track)
            await transceiver.set_direction(
                rw.TransceiverDirection.Inactive
                if info.name in paused
                else rw.TransceiverDirection.SendOnly
            )
            if info.kind is TrackKind.VIDEO and track is not None:
                await _apply_sender_bitrate(transceiver, self._config)

    # =========================================================================
    # Seam: stats and teardown
    # =========================================================================

    async def stats(self) -> PeerStats:
        """Sample current transport statistics from libwebrtc.

        Sampling is also when sustained audio under-production is noticed, so a
        session that is quietly padding its stream with silence says so in the
        log rather than only in the sound.
        """
        self._warn_on_audio_underrun()
        pc = self._pc
        if self._stop_event.is_set() or pc is None:
            return PeerStats(media=self._media_health())
        try:
            report = await pc.get_stats()
        except Exception:
            logger.debug("stats sample failed", exc_info=True)
            return PeerStats(media=self._media_health())
        return self._stats_from_report(report)

    def _media_health(self) -> OutboundMediaHealth:
        """Snapshot the peer's outbound manufacture-and-discard counters.

        The silence count totals every audio track, since the figure is how much
        the runtime manufactured across this peer; which track fell short is the
        warning's job to name.
        """
        return OutboundMediaHealth(
            silence_frames=sum(self._silence_frames.values()),
            dropped_samples=self._dropped_samples,
            dropped_bundles=self._dropped_bundles,
        )

    def _warn_on_audio_underrun(self) -> None:
        """Warn for each track too much of whose window since the last sample was silence.

        The silence is the runtime's own: samples the model never produced, which
        the wire cannot distinguish from samples it did. Measuring it here — at
        the source, per track, in whole 10 ms frames — reports the shortfall
        exactly, without inferring it from a packet rate whose expected value
        depends on the encoder's packetisation, and without one starved track
        being averaged away by the others keeping up.

        A track silent for longer than ``_AUDIO_GRACE_TICKS`` is taken to have
        nothing to say rather than to be failing to say it, and is passed over:
        a model that only speaks in bursts would otherwise warn through every
        gap between them.
        """
        now = time.monotonic()
        frames = dict(self._silence_frames)
        baseline = self._last_silence_sample
        self._last_silence_sample = (now, frames)
        if baseline is None:
            return
        elapsed = now - baseline[0]
        if elapsed <= 0:
            return
        for name, count in frames.items():
            if self._idle_ticks.get(name, 0) >= _AUDIO_GRACE_TICKS:
                continue
            silence = (count - baseline[1].get(name, 0)) * _AUDIO_FRAME_SECONDS
            if silence / elapsed < _AUDIO_SILENCE_WARN_RATIO:
                continue
            logger.warning(
                "Outbound audio track %r ran below real time: %.1fs of the last %.1fs was "
                "silence inserted because the model produced no audio for it",
                name,
                silence,
                elapsed,
            )

    def _stats_from_report(self, report: rw.StatsReport) -> PeerStats:
        rtt: float | None = None
        available_outgoing: float | None = None
        # ICE reports every pair it ever checked. The nominated one is the pair
        # actually carrying media, so its round trip and its bandwidth estimate
        # are the only ones that describe the live path.
        for pair in report.candidate_pairs:
            if not pair.nominated:
                continue
            if pair.current_round_trip_time_s > 0.0:
                rtt = pair.current_round_trip_time_s
            if pair.available_outgoing_bitrate_bps > 0.0:
                available_outgoing = pair.available_outgoing_bitrate_bps
            break

        # Each RTP stream names the transceiver it belongs to, and the client's
        # track map names the track on each transceiver, so a stream is matched
        # to its track by mid. A stream whose mid is not in the map (none yet,
        # or a transceiver no track was declared on) has no track to report.
        tracks: list[TrackStat] = []
        for out in report.outbound_rtp:
            info = self._track_by_mid.get(out.mid) if out.mid is not None else None
            if info is None or info.direction is not TrackDirection.OUT:
                continue
            video = info.kind is TrackKind.VIDEO
            # The round trip and the loss fraction both come from the receiver's
            # RTCP report about this stream, and libwebrtc holds the round trip
            # at zero until the first report lands. That zero is what says no
            # report has arrived, so it gates the loss fraction too: a fraction
            # of zero before any report is silence rather than a clean path.
            reported = out.round_trip_time_s > 0.0
            tracks.append(
                TrackStat(
                    name=info.name,
                    direction=TrackDirection.OUT,
                    kind=info.kind,
                    codec=out.codec_mime_type,
                    frames_per_second=_positive(out.frames_per_second) if video else None,
                    frame_width=_dimension(out.frame_width) if video else None,
                    frame_height=_dimension(out.frame_height) if video else None,
                    target_bitrate_bps=_positive(out.target_bitrate_bps),
                    packets_sent=int(out.packets_sent),
                    # Signed per RFC 3550, and negative when duplicates arrive.
                    packets_lost=max(0, out.packets_lost),
                    retransmitted_packets_sent=int(out.retransmitted_packets_sent),
                    bytes_sent=int(out.bytes_sent),
                    frames_sent=int(out.frames_sent) if video else None,
                    # What the receiver asked this side for. A PLI and a FIR are
                    # the same request in two codec dialects, so they are summed
                    # here rather than left for every reader to add up.
                    nacks=int(out.nack_count),
                    keyframe_requests=int(out.pli_count) + int(out.fir_count),
                    rtt_seconds=out.round_trip_time_s if reported else None,
                    loss_ratio=out.fraction_lost if reported else None,
                    frames_encoded=int(out.frames_encoded) if video else None,
                    encode_seconds=out.total_encode_time_s if video else None,
                )
            )

        for inbound in report.inbound_rtp:
            info = self._track_by_mid.get(inbound.mid) if inbound.mid is not None else None
            if info is None or info.direction is not TrackDirection.IN:
                continue
            video = info.kind is TrackKind.VIDEO
            tracks.append(
                TrackStat(
                    name=info.name,
                    direction=TrackDirection.IN,
                    kind=info.kind,
                    codec=inbound.codec_mime_type,
                    frames_per_second=_positive(inbound.frames_per_second) if video else None,
                    frame_width=_dimension(inbound.frame_width) if video else None,
                    frame_height=_dimension(inbound.frame_height) if video else None,
                    packets_received=int(inbound.packets_received),
                    packets_lost=max(0, inbound.packets_lost),
                    bytes_received=int(inbound.bytes_received),
                    frames_decoded=int(inbound.frames_decoded) if video else None,
                    frames_dropped=int(inbound.frames_dropped) if video else None,
                    nacks=int(inbound.nack_count),
                    keyframe_requests=int(inbound.pli_count) + int(inbound.fir_count),
                    jitter=inbound.jitter_s,
                    decode_seconds=inbound.total_decode_time_s if video else None,
                    jitter_buffer_frames=(
                        int(inbound.jitter_buffer_emitted_count) if video else None
                    ),
                    jitter_buffer_seconds=inbound.jitter_buffer_delay_s if video else None,
                    timing_frame=_sender_timing(inbound.timing_frame) if video else None,
                )
            )

        return PeerStats(
            rtt_seconds=rtt,
            available_outgoing_bitrate_bps=available_outgoing,
            tracks=tuple(tracks),
            media=self._media_health(),
            chunking=self._chunking_sample(),
            sctp=_sctp_sample(getattr(report, "sctp", None)),
        )

    def _chunking_sample(self) -> ChunkingSample | None:
        """Read the command data channel's chunking totals, or ``None`` without chunking."""
        channel = self._data_channel
        if channel is None:
            return None
        try:
            totals = channel.chunking_stats()
        except Exception:
            logger.debug("chunking stats read failed", exc_info=True)
            return None
        if totals is None:
            return None
        return ChunkingSample(
            messages_sent=totals.messages_sent,
            enqueue_s=totals.enqueue_s,
            queue_wait_s=totals.queue_wait_s,
            first_check_s=totals.first_check_s,
            first_build_s=totals.first_build_s,
            first_native_s=totals.first_native_s,
            send_s=totals.send_s,
            native_send_s=totals.native_send_s,
            stall_s=totals.stall_s,
            messages_received=totals.messages_received,
            reassembly_s=totals.reassembly_s,
        )

    async def close(self, *, drain: bool = True) -> None:
        """Tear the peer connection down, joining the pump threads off the loop.

        Args:
            drain: Whether chunked channels first send what they queue (see
                ``_drain_channels``). A connection being replaced passes
                ``False``: its client is the one reconnecting.
        """
        await asyncio.to_thread(self._teardown, drain)

    def _teardown(self, drain: bool = True) -> None:
        if self._stop_event.is_set() and self._frame_thread is None:
            return
        self._stop_event.set()
        if drain:
            self._drain_channels()
        self._release_wire()
        for thread in (self._frame_thread, self._audio_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)
        self._frame_thread = None
        self._audio_thread = None
        self._drop_outbound_media()


async def libwebrtc_peer_factory(
    conn_id: ConnId,
    offer: SdpOffer,
    tracks: TrackMap,
    config: WebRtcConfig,
    version: ProtocolVersion,
) -> tuple[WebRTCPeer, SdpAnswer]:
    """Negotiate *offer* into a :class:`WebRTCPeer` and its SDP answer.

    Threads the connection's config and the client's declared track map into the
    peer, then drives the offer/answer exchange. *version* is the wire codec the
    peer holds for its life.
    """
    logger.debug("negotiating libwebrtc peer for connection %s", conn_id)
    peer = WebRTCPeer()
    peer.protocol_version = version
    peer._config = config
    peer._track_map = tracks
    peer._track_by_mid = {mapped.mid: mapped.info for mapped in tracks.tracks}
    answer_sdp = await peer._negotiate(offer.sdp)
    return peer, SdpAnswer(sdp=answer_sdp)


WebRtcPeerFactory = Callable[
    [ConnId, SdpOffer, TrackMap, WebRtcConfig, ProtocolVersion],
    Awaitable[tuple[WebRTCPeer, SdpAnswer]],
]
"""Build a negotiated :class:`WebRTCPeer` for *(conn id, offer, tracks, config, version)*.

Returns the peer and the SDP answer produced during the exchange. *version* is
the wire codec negotiated for the connection, which the peer holds for its life.
"""


def _sender_timing(info: rw.TimingFrameInfo | None) -> SenderTiming | None:
    """Return the sender's stages for one timing frame."""
    if info is None:
        return None
    sender = info.sender

    def span(start: int, end: int) -> float:
        return float(max(0, end - start))

    return SenderTiming(
        rtp_timestamp=info.rtp_timestamp,
        encode_wait_ms=span(sender.capture_ms, sender.encode_start_ms),
        packetize_ms=span(sender.encode_finish_ms, sender.packetization_finish_ms),
        pacer_ms=span(sender.packetization_finish_ms, sender.pacer_exit_ms),
    )


def _sctp_sample(sctp: rw.SctpStats | None) -> SctpSample | None:
    """Copy the SCTP association's metrics, or ``None`` before an association exists."""
    if sctp is None:
        return None
    return SctpSample(
        smoothed_rtt_ms=float(sctp.smoothed_rtt_ms),
        congestion_window_bytes=sctp.congestion_window_bytes,
        unacked_chunks=sctp.unacked_chunks,
        peer_receive_window_bytes=sctp.peer_receive_window_bytes,
        packets_retransmitted=sctp.packets_retransmitted,
    )
