"""WebRTC as a connection.

:class:`WebRTCConnection` is the concrete
:class:`~reactor_runtime.core.transport.Connection` for the WebRTC wire. It moves
encoded messages and media through its peer, arbitrates publisher tracks, owns
its own liveness through a ping watchdog, and samples connection stats — all the
per-connection behaviour, with none of the signalling, which lives in the
acceptor.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace

from reactor_runtime.core import (
    ClientStatsBatch,
    ConnectionCapabilities,
    ConnectionOrigin,
    ConnId,
    DecodedStep,
    FrameStage,
    InputFrame,
    MediaChunk,
    MessageStage,
    TrackDirection,
    TrackInfo,
    TrackKind,
    TransportReading,
)
from reactor_runtime.protocol import Channel, ProtocolVersion
from reactor_runtime.transport.step_frames import StepFrameGate
from reactor_runtime.transport.webrtc.client_stats import read_client_stats
from reactor_runtime.transport.webrtc.config import WebRtcConfig
from reactor_runtime.transport.webrtc.pacer import MediaPacer
from reactor_runtime.transport.webrtc.peer import WebRTCPeer, WebRtcPeerFactory
from reactor_runtime.transport.webrtc.reading import transport_reading
from reactor_runtime.transport.webrtc.signaling import IceCandidate, SdpAnswer, SdpOffer, TrackMap
from reactor_runtime.transport.webrtc.stats import OutboundMediaHealth, PeerStats
from reactor_runtime.transport.webrtc.version import TRANSPORT_NAME
from reactor_wire.v1 import step_pb2

logger = logging.getLogger(__name__)


def _capabilities_for(tracks: TrackMap) -> ConnectionCapabilities:
    """Derive a connection's outbound capabilities from the model's tracks."""
    outbound = tracks.by_direction(TrackDirection.OUT)
    return ConnectionCapabilities(
        carries_video=any(t.kind is TrackKind.VIDEO for t in outbound),
        carries_audio=any(t.kind is TrackKind.AUDIO for t in outbound),
    )


def _outbound_video_tracks(tracks: TrackMap) -> dict[str, TrackInfo]:
    """Return the outbound video tracks the pacer synthesises black frames for."""
    return {t.name: t for t in tracks.by_direction(TrackDirection.OUT) if t.kind is TrackKind.VIDEO}


class WebRTCConnection:
    """One WebRTC client connection, driven through its media peer.

    Built by the acceptor during negotiation and held until its wire connects.
    The acceptor registers the inbound callbacks before the wire goes live; the
    connection starts its watchdog and stats sampling on connect and stops them
    on loss or close. Its journal entries name the ``webrtc`` transport.
    """

    origin = ConnectionOrigin(transport=TRANSPORT_NAME)

    _WATCHDOG_POLL_SECONDS = 2.0
    _STATS_INTERVAL_SECONDS = 2.0

    def __init__(
        self,
        conn_id: ConnId,
        peer: WebRTCPeer,
        capabilities: ConnectionCapabilities,
        *,
        ping_timeout: float,
        video_tracks: dict[str, TrackInfo] | None = None,
        video_inputs: Collection[str] = (),
    ) -> None:
        """Bind the connection to its peer and outbound capabilities.

        Args:
            conn_id: The centrally-minted id for this connection.
            peer: The media engine driving the wire.
            capabilities: What media this connection's wire can carry outbound.
            ping_timeout: Seconds without a client ping before the watchdog
                declares the connection lost; ``0`` or less disables it.
            video_tracks: The connection's outbound video tracks, so its pacer can
                synthesise black frames before the first real one arrives.
            video_inputs: The names of the model's input video tracks, the only
                tracks a step request's encoded frames decode for; with none, every
                step request that carries an encoded frame is refused.
        """
        self.id = conn_id
        self.capabilities = capabilities
        self._peer = peer
        self._ping_timeout = ping_timeout
        video_tracks = video_tracks or {}
        initial_fps = max((t.rate for t in video_tracks.values() if t.rate > 0), default=30.0)
        self._pacer = MediaPacer(
            video_tracks, self._peer.send_media, fps=initial_fps, stages=self._peer.frame_stages
        )

        self._on_message: Callable[[bytes, ProtocolVersion, Channel], None] | None = None
        self._on_decoded_step: Callable[[DecodedStep, ProtocolVersion], None] | None = None
        # Decodes the encoded frames of a step request or a push before it goes
        # up, in arrival order; a request it cannot decode is answered here, as
        # is a push that breaks a track's stream.
        self._steps = StepFrameGate(
            self._forward_message, self._forward_step, self.send_message, video_inputs
        )
        self._on_media: Callable[[str, InputFrame], None] | None = None
        self._on_ping: Callable[[], None] | None = None
        self._on_client_stats: Callable[[ClientStatsBatch], None] | None = None
        self._on_connected: Callable[[], None] | None = None
        self._on_disconnect: Callable[[], None] | None = None
        self._on_closed: Callable[[], None] | None = None
        self._on_stats: Callable[[PeerStats], None] | None = None

        self._alive = True
        self._last_ping: float | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._stats_task: asyncio.Task[None] | None = None
        self._latest_stats: PeerStats | None = None
        self._latest_reading: TransportReading | None = None
        self._sampled_at: float | None = None
        # The counters as of the previous sample, so each report is what the
        # window cost rather than what the connection has cost since it opened.
        self._reported_media = OutboundMediaHealth()

    @classmethod
    async def create(
        cls,
        conn_id: ConnId,
        offer: SdpOffer,
        tracks: TrackMap,
        config: WebRtcConfig,
        version: ProtocolVersion,
        *,
        peer_factory: WebRtcPeerFactory,
        video_inputs: Collection[str] = (),
    ) -> tuple[WebRTCConnection, SdpAnswer]:
        """Negotiate a peer for *offer* and wrap it as a connection.

        Returns the connection and the SDP answer the exchange produced. The
        peer is built for *version*, the wire codec negotiated for this
        connection, which it holds for its life. The connection subscribes to
        its peer's inbound events here, so it is ready to forward facts the
        moment the acceptor has registered its callbacks.

        *video_inputs* names the model's input video tracks, from its declared
        contract rather than the client's *tracks*: they are the only tracks a
        step request's encoded frames decode for, whether or not the client
        negotiated them.
        """
        peer, answer = await peer_factory(conn_id, offer, tracks, config, version)
        conn = cls(
            conn_id,
            peer,
            _capabilities_for(tracks),
            ping_timeout=config.ping_timeout,
            video_tracks=_outbound_video_tracks(tracks),
            video_inputs=video_inputs,
        )
        conn._subscribe()
        return conn, answer

    def _subscribe(self) -> None:
        """Wire this connection onto its peer's inbound events."""
        self._peer.on_message(self._handle_message)
        self._peer.on_media(self._handle_media)
        self._peer.on_ping(self._handle_ping)
        self._peer.on_connected(self._handle_connected)
        self._peer.on_disconnect(self._report_loss)

    @property
    def latest_stats(self) -> PeerStats | None:
        """The most recent stats sample, or ``None`` before the first cycle."""
        return self._latest_stats

    @property
    def latest_reading(self) -> TransportReading | None:
        """The most recent stats sample as a neutral reading, or ``None`` before the first.

        Each track's bitrate is measured between this sample and the one before
        it, so the reading of a connection's first sample has none.
        """
        return self._latest_reading

    def take_frame_stages(self, tracks: Collection[str]) -> dict[str, tuple[FrameStage, ...]]:
        """Return the stage times of *tracks* since their previous take, and start them again."""
        return self._peer.frame_stages.take(tracks)

    def take_message_stages(self) -> tuple[MessageStage, ...]:
        """Return the message stage times since the previous take, and start them again."""
        return self._peer.message_stages.take()

    @property
    def protocol_version(self) -> ProtocolVersion:
        """The wire codec the connection negotiated, held by its peer."""
        return self._peer.protocol_version

    def on_message(self, callback: Callable[[bytes, ProtocolVersion, Channel], None]) -> None:
        """Register the sink for inbound frames, with the codec version and channel.

        A step request whose media carries encoded frames goes to
        :meth:`on_decoded_step` instead, once decoded; one that does not decode
        is refused to the client and reaches neither.
        """
        self._on_message = callback

    def on_decoded_step(self, callback: Callable[[DecodedStep, ProtocolVersion], None]) -> None:
        """Register the sink for step requests whose encoded frames were decoded.

        Each arrives in its place among the frames :meth:`on_message` gets.
        """
        self._on_decoded_step = callback

    def on_media(self, callback: Callable[[str, InputFrame], None]) -> None:
        """Register the sink for inbound media frames, by track name."""
        self._on_media = callback

    def on_ping(self, callback: Callable[[], None]) -> None:
        """Register the sink for client liveness pings."""
        self._on_ping = callback

    def on_client_stats(self, callback: Callable[[ClientStatsBatch], None]) -> None:
        """Register the sink for the client's own quality readings.

        A control frame that carries a client-stats batch goes here, decoded,
        and not to :meth:`on_message`.
        """
        self._on_client_stats = callback

    def on_connected(self, callback: Callable[[], None]) -> None:
        """Register the sink for the wire becoming able to carry frames.

        Fires once the peer and both data channels are up, so a message sent
        from the callback reaches the client.
        """
        self._on_connected = callback

    def on_disconnect(self, callback: Callable[[], None]) -> None:
        """Register the sink for the connection being lost.

        Fires on an involuntary loss — a peer drop or a ping-watchdog timeout —
        not on a commanded :meth:`close`.
        """
        self._on_disconnect = callback

    def on_closed(self, callback: Callable[[], None]) -> None:
        """Register the observer for a commanded :meth:`close`.

        The mirror of :meth:`on_disconnect`: it fires only when the connection
        is torn down on command (session teardown), never on an involuntary
        loss. It lets the owner that initiated the close drop its own bookkeeping
        for this connection without the loss being reported back as if it came
        from the wire.
        """
        self._on_closed = callback

    def on_stats(self, callback: Callable[[PeerStats], None]) -> None:
        """Register an optional observer for each stats sample."""
        self._on_stats = callback

    def send_message(self, payload: bytes) -> None:
        """Send an already-encoded frame to this client."""
        self._peer.send_message(payload)

    @property
    def max_message_size(self) -> int:
        """The largest message, in bytes, the data channel delivers to this client."""
        return self._peer.max_message_size

    @property
    def message_chunking(self) -> bool:
        """Whether the data channel negotiated chunked messages with this client."""
        return self._peer.message_chunking

    @property
    def step_frame_encodings(self) -> Mapping[str, step_pb2.FrameEncoding.ValueType]:
        """The encoding each track's step frames take with this client, by track name.

        Negotiated in the SDP when the connection was made, and fixed for its
        life: a track whose section negotiated a codec this process can carry
        step frames in takes that codec's encoding, and every other track,
        listed or not, is ``FRAME_ENCODING_RAW``. See
        :attr:`WebRTCPeer.step_frame_encodings`.
        """
        return self._peer.step_frame_encodings

    async def send_step_result(self, payload: bytes) -> bool:
        """Send an already-encoded step result on the data channel, where step requests arrive.

        The media engine decides whether the message fits; see
        :meth:`WebRTCPeer.send_step_result`.
        """
        return await self._peer.send_step_result(payload)

    def send_control(self, payload: bytes) -> None:
        """Send an already-encoded control frame to this client."""
        self._peer.send_control(payload)

    def send_media(self, chunk: MediaChunk) -> None:
        """Submit a media chunk to this connection's pacer.

        The pacer splits the chunk into single frames and drains them to the peer
        at the chunk's declared rate, so the model's bursty, unpaced emission
        reaches the wire as a steady stream. A chunk that asks for backpressure
        (``chunk.wait``) makes this call wait for queue room, throttling the
        producer to the playout rate; otherwise overflow is dropped.
        """
        self._pacer.submit(chunk)

    def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        """Drop this connection's queued media, then cut playout to black or hold it.

        The pacer's queue goes first, so nothing more is handed to the peer,
        then what the peer still holds for the wire, both between two pacer
        ticks: once this returns, no frame queued before it reaches the wire.
        With *tracks*, only those tracks are dropped, at both stages.
        """
        with self._pacer.between_ticks():
            self._pacer.flush(hold=hold, tracks=tracks)
            if tracks is None:
                self._peer.flush_media()
            else:
                self._peer.flush_media(tracks=tracks)

    def set_media_rate(self, fps: float) -> None:
        """Re-pace this connection's queued media at *fps* immediately."""
        self._pacer.set_rate(fps)

    def set_media_depth(self, depth: int) -> None:
        """Bound how many frames may queue between the model and this wire."""
        self._pacer.set_depth(depth)

    def resume_track(self, name: str) -> None:
        """Resume the named outbound track (publisher arbitration)."""
        self._peer.resume_track(name)

    def pause_track(self, name: str) -> None:
        """Pause the named outbound track (publisher arbitration)."""
        self._peer.pause_track(name)

    async def add_ice(self, candidate: IceCandidate) -> None:
        """Add a trickle-ICE candidate, valid before and after the wire connects."""
        await self._peer.add_ice(candidate)

    async def close(self, *, drain: bool = True) -> None:
        """Tear the connection down without reporting a loss upward.

        A commanded close — session teardown — is silent toward the sink: the
        watchdog and stats sampling stop and the peer is closed, but the
        disconnect callback does not fire, because the runner initiated this and
        is not waiting to hear its own command back. The ``on_closed`` observer
        does fire, once, so the owner that built the connection can forget it.

        Args:
            drain: Whether the peer first sends what its chunked channels
                queue. ``False`` for a connection being replaced by a
                reconnect, whose client is not waiting for it.
        """
        if not self._alive:
            return
        self._alive = False
        self._cancel_tasks()
        await self._close_peer(drain=drain)
        if self._on_closed is not None:
            self._on_closed()

    def _handle_message(self, payload: bytes, version: ProtocolVersion, channel: Channel) -> None:
        batch = read_client_stats(payload, version, channel)
        if batch is not None:
            if self._on_client_stats is not None:
                self._on_client_stats(batch)
            return
        self._steps.submit(payload, version, channel)

    def _forward_message(self, payload: bytes, version: ProtocolVersion, channel: Channel) -> None:
        if self._on_message is not None:
            self._on_message(payload, version, channel)

    def _forward_step(self, step: DecodedStep, version: ProtocolVersion) -> None:
        if self._on_decoded_step is not None:
            self._on_decoded_step(step, version)

    def _handle_media(self, track: str, frame: InputFrame) -> None:
        if self._on_media is not None:
            self._on_media(track, frame)

    def _handle_ping(self) -> None:
        self._last_ping = time.monotonic()
        if self._on_ping is not None:
            self._on_ping()

    def _handle_connected(self) -> None:
        if not self._alive:
            return
        self._pacer.start()
        self._start_watchdog()
        self._stats_task = asyncio.create_task(self._stats_loop())
        if self._on_connected is not None:
            self._on_connected()

    def _report_loss(self) -> None:
        """Mark the connection lost, stop its work, and report it once.

        Idempotent and silent on a second call. A peer reports disconnect only
        after releasing its own wire, so this does not close the peer; the
        watchdog path, which declares loss while the peer is still live, closes
        the peer itself before calling this.
        """
        if not self._alive:
            return
        self._alive = False
        self._cancel_tasks()
        if self._on_disconnect is not None:
            self._on_disconnect()

    def _start_watchdog(self) -> None:
        if self._ping_timeout <= 0:
            return
        self._last_ping = time.monotonic()
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def _watchdog_loop(self) -> None:
        """Declare the connection lost when no client ping arrives in time.

        The peer is still live when the watchdog fires, so it is closed here
        before the loss is reported — nothing else tears it down on this path.
        """
        try:
            while self._alive:
                await asyncio.sleep(self._WATCHDOG_POLL_SECONDS)
                last = self._last_ping
                if last is None:
                    return
                if time.monotonic() - last > self._ping_timeout:
                    # The client stopped pinging: nothing would take a drain.
                    await self._close_peer(drain=False)
                    self._report_loss()
                    return
        except asyncio.CancelledError:
            return

    async def _stats_loop(self) -> None:
        """Sample peer stats on a fixed cadence while connected.

        A single failed sample is logged and skipped rather than ending the
        sampler: stats are best-effort, so one transient error must not stop
        sampling for the life of the connection.
        """
        try:
            while self._alive:
                await asyncio.sleep(self._STATS_INTERVAL_SECONDS)
                try:
                    stats = await self._peer.stats()
                except Exception:
                    logger.debug("WebRTC stats sample failed", exc_info=True)
                    continue
                # The pacer is the one place outbound media is discarded that
                # the peer cannot see, so the connection folds its count in.
                stats = replace(
                    stats,
                    media=replace(stats.media, dropped_frames=self._pacer.dropped_frames),
                )
                self._report_media_health(stats.media)
                now = time.monotonic()
                elapsed = now - self._sampled_at if self._sampled_at is not None else None
                self._latest_reading = transport_reading(stats, self._latest_stats, elapsed)
                self._peer.frame_stages.fold(stats, self._latest_stats)
                self._peer.fold_handoffs()
                self._peer.message_stages.fold(
                    stats.chunking,
                    self._latest_stats.chunking if self._latest_stats is not None else None,
                )
                self._latest_stats = stats
                self._sampled_at = now
                if self._on_stats is not None:
                    self._on_stats(stats)
        except asyncio.CancelledError:
            return

    def _report_media_health(self, media: OutboundMediaHealth) -> None:
        """Log what the last window cost this connection's outbound media.

        The counters are cumulative and nothing else reads them, so a window
        that manufactured or discarded nothing says nothing. One that did says
        it once, in the units it happened in, which is the whole reason they
        are counted: none of it is visible in the sound until it is bad enough
        to hear, and none of it appears in transport statistics at all.
        """
        previous, self._reported_media = self._reported_media, media
        silence = media.silence_frames - previous.silence_frames
        samples = media.dropped_samples - previous.dropped_samples
        bundles = media.dropped_bundles - previous.dropped_bundles
        frames = media.dropped_frames - previous.dropped_frames
        if not (silence or samples or bundles or frames):
            return
        logger.info(
            "outbound media over the last %.0fs: %d ms of silence inserted, "
            "%d ms of audio discarded to cap the buffer, %d bundles and %d frames dropped",
            self._STATS_INTERVAL_SECONDS,
            silence * 10,
            round(samples / 48),
            bundles,
            frames,
        )

    async def _close_peer(self, *, drain: bool = True) -> None:
        """Close the media peer, logging but not raising on failure."""
        try:
            await self._peer.close(drain=drain)
        except Exception:
            logger.exception("error closing WebRTC peer")

    def _cancel_tasks(self) -> None:
        self._pacer.stop()
        self._steps.close()
        for task in (self._watchdog_task, self._stats_task):
            if task is not None:
                task.cancel()
        self._watchdog_task = None
        self._stats_task = None
