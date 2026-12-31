"""Transport-boundary protocols.

The two structural protocols that form the seam between a transport and the
runner, pointing opposite ways. ``Connection`` carries commands down to one
client; ``ConnectionSink`` carries facts up from the transport. Both are
``Protocol``s, so a transport author or a test fake conforms by shape and
signaling never reaches the runner. ``TransportStatsSource`` and
``FrameStageSource`` are optional capabilities a connection adds when its
transport measures its wire, ``MessageObserver`` one it adds when its wire
needs what it is sent as plain data rather than as encoded frames, and
``ConnectionOriginSource`` one it adds to name where it comes from.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from reactor_runtime.core.stats import TransportReading
from reactor_runtime.core.values import (
    ClientStatsBatch,
    ConnectionCapabilities,
    ConnectionOrigin,
    ConnId,
    DecodedStep,
    FrameStage,
    InputFrame,
    MediaChunk,
    MessageStage,
)

if TYPE_CHECKING:
    from reactor_wire.v1 import step_pb2
from reactor_runtime.protocol import Channel, ProtocolVersion


@runtime_checkable
class Connection(Protocol):
    """One client connection, regardless of wire — the commands-down half.

    A neutral handle the connection manager holds and the runner sends through.
    Implemented concretely per transport: it moves opaque bytes and media on its
    wire, arbitrates publisher tracks, and owns its own liveness detection. The
    runner only ever holds it as this shape and cannot tell one wire from
    another.

    The object exists before it is live: a transport may build it during its
    handshake (for WebRTC, while negotiating SDP/ICE) and hold it itself. It is
    reported up to the sink only once its wire is actually connected, so a
    half-open connection never reaches the runner.
    """

    id: ConnId
    capabilities: ConnectionCapabilities

    @property
    def protocol_version(self) -> ProtocolVersion:
        """The wire codec negotiated for this connection at its handshake.

        Fixed for the connection's life and read-only here. The runner reads it
        to encode each outbound frame for the codec this client speaks, so a
        mixed-version session addresses each connection in its own version.
        """

    def send_message(self, payload: bytes) -> None:
        """Send an already-encoded frame to this client, as a binary frame."""

    @property
    def max_message_size(self) -> int:
        """The largest message, in bytes, this connection can deliver to its client.

        What the connection negotiated with the client, read once the wire is
        connected. A step result larger than this is not sent.
        """

    @property
    def message_chunking(self) -> bool:
        """Whether the connection negotiated carrying a large message in chunks.

        Without chunking a message is bounded by what the wire takes in one
        piece, too small for most step results, so a stepped session refuses
        the steps a connection without it requests.
        """

    async def send_step_result(self, payload: bytes) -> bool:
        """Send an already-encoded step result to this client.

        It travels the channel the step request came in on, after every frame
        sent before it, and a connection's results go out in the order they
        were sent. While the connection's queue is full the send waits for it
        to drain, so a result is not lost to a burst.

        Returns:
            ``False`` when the connection refused the message as larger than it
            takes, so nothing was sent; ``True`` otherwise, including when the
            connection closed first.
        """

    def send_media(self, chunk: MediaChunk) -> None:
        """Hand a media chunk to the connection, or do nothing when it carries no media.

        The chunk is unpaced — a batch of frames tagged with the rate they should
        play out at. The connection owns pacing it to a steady wire cadence; the
        runner never sees a single frame. A chunk that asks for backpressure
        (``chunk.wait``) may make this call block until the wire has drained
        room for it. A connection that queues the frames applies the chunk's
        ``cut`` to each one right before queueing it, under the lock its
        :meth:`flush_media` takes, so a flush that lands while the chunk is on
        its way still cuts it.
        """

    def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        """Drop this connection's queued media, then cut playout to black or hold it.

        Drops what the connection holds for its wire as well as what its pacer
        queues, audio included, so nothing queued before the flush plays after
        it. With *hold*, no black frame is sent and the last frame stays on
        screen until new media arrives. A plain flush is called with no
        argument.

        With *tracks*, only the named tracks are dropped, matched by a bundle's
        key or a track's own name: what is queued on every other track plays
        on at its pace, nothing is sent in place of the named tracks, and
        *hold* has no effect. A connection that cannot drop single tracks
        leaves the keyword out, and is then given a flush of every track
        instead.
        """

    def set_media_rate(self, fps: float) -> None:
        """Re-pace this connection's queued media at *fps* immediately."""

    def set_media_depth(self, depth: int) -> None:
        """Bound how many frames may queue between the model and this wire."""

    def resume_track(self, name: str) -> None:
        """Resume the named outbound track (publisher arbitration)."""

    def pause_track(self, name: str) -> None:
        """Pause the named outbound track (publisher arbitration)."""

    def send_control(self, payload: bytes) -> None:
        """Send an already-encoded control frame to this client.

        The control channel carries the runtime's replies to a client's control
        requests — a publish-track grant or refusal — encoded for the wire
        version this connection negotiated.
        """

    async def close(self) -> None:
        """Tear the connection down."""


@runtime_checkable
class TransportStatsSource(Protocol):
    """A connection whose transport samples statistics about its own wire.

    Optional, beside :class:`Connection`: a transport that measures its wire
    implements it on its connections, and a reader checks for it with
    ``isinstance`` before reading. A connection without it is a connection
    with nothing to report, not an error, so a transport that predates it
    keeps working unchanged.
    """

    @property
    def latest_reading(self) -> TransportReading | None:
        """The most recent reading of this connection's wire.

        ``None`` before the transport has taken its first. The reading is
        replaced as the transport takes new ones, so reading it never waits on
        the wire.
        """


@runtime_checkable
class FrameStageSource(Protocol):
    """A connection whose transport times each frame's stages on its side of the wire.

    Optional, beside :class:`TransportStatsSource`, and checked for the same
    way. A track's times add up until they are taken, so each take covers the
    window since that track's previous one.
    """

    def take_frame_stages(self, tracks: Collection[str]) -> Mapping[str, tuple[FrameStage, ...]]:
        """Return the stage times of *tracks* since their previous take, and start them again.

        Keyed by track name. A track with no frames in its window is left out,
        and so is a stage with no frames in it. Tracks not named keep their
        times for a later take.
        """


@runtime_checkable
class MessageStageSource(Protocol):
    """A connection whose transport times its data-channel messages stage by stage.

    Optional, beside :class:`FrameStageSource`, and checked for the same way.
    The times add up until they are taken, so each take covers the window since
    the previous one.
    """

    def take_message_stages(self) -> tuple[MessageStage, ...]:
        """Return the message stage times since the previous take, and start them again."""


@runtime_checkable
class StepFrameEncodingSource(Protocol):
    """A connection that negotiated the encoding each track's step frames take.

    Optional, beside :class:`Connection`, and checked for with ``isinstance``.
    A connection without it carries every step frame raw.
    """

    @property
    def step_frame_encodings(self) -> Mapping[str, step_pb2.FrameEncoding.ValueType]:
        """The ``FrameEncoding`` each track's step frames take, by track name.

        Fixed for the connection's life. A track not listed is
        ``FRAME_ENCODING_RAW``.
        """


@runtime_checkable
class MessageObserver(Protocol):
    """A connection that also takes what it is sent as plain data.

    Optional, beside :class:`Connection`, and checked for with ``isinstance``.
    A connection whose wire does not carry the Reactor protocol, such as one
    that answers a command as a remote procedure call, needs the content of a
    reply or a model message rather than its encoded frame. The runner calls
    these next to the encoded send, on every connection that implements them,
    from whichever thread sent the message: the model's own, for its replies
    and messages.
    """

    def message_sent(self, name: str, data: Mapping[str, Any], request_id: str | None) -> None:
        """Take a model message sent to this connection.

        *request_id* is set when the message is the reply to a command this
        connection sent, and ``None`` for a broadcast or a ``client.send``.
        *data* holds the message's fields, without the ``type`` envelope.
        """

    def command_acknowledged(self, request_id: str) -> None:
        """Take the end of a command this connection sent whose handler returned nothing."""

    def command_failed(self, request_id: str, code: str, message: str) -> None:
        """Take the failure of a command this connection sent.

        Covers every refusal the client is told about: arguments the contract
        rejects, an upload that cannot be resolved, and a handler that raised.
        *code* is the stable failure code, such as ``invalid_command`` or the
        code of a raised ``CommandError``.
        """


@runtime_checkable
class InputTrackWatcher(Protocol):
    """A connection that learns when an input track has no holder any more.

    Optional, beside :class:`Connection`, and checked for with ``isinstance``.
    An input track has one holder across the session, the first client to feed
    it. A transport that feeds input tracks for its own clients, and holds back
    a client that was refused, starts that client once the track is free,
    whichever transport held it. The runner calls this on the runtime loop,
    after the holder unpublished the track or closed.
    """

    def input_track_freed(self, name: str) -> None:
        """Take that input track *name* is free to claim."""


class ReplyRoute(StrEnum):
    """Where the answer to a command a transport hands up goes.

    The answer is the command's reply message, its acknowledgement, or its
    failure. A failure is journalled whatever the route.
    """

    PROTOCOL = "protocol"
    """As a Reactor protocol frame, and as plain data to a :class:`MessageObserver`."""
    OBSERVER = "observer"
    """As plain data to the connection's :class:`MessageObserver` alone.

    For a transport that answers the caller on its own wire, such as the
    reply to a remote procedure call.
    """
    NONE = "none"
    """Nowhere: the signal that carried the command has no answer."""


@runtime_checkable
class ConnectionOriginSource(Protocol):
    """A connection that names the transport it comes from.

    Optional, beside :class:`Connection`, and checked for with ``isinstance``
    when the connection registers. Its origin rides the connection's journal
    entries, and a connection whose origin is ``system`` is the session's
    own rather than a client's. A connection without it is journalled by id
    alone.
    """

    @property
    def origin(self) -> ConnectionOrigin:
        """Where this connection comes from. Fixed for the connection's life."""


@runtime_checkable
class ConnectionSink(Protocol):
    """The transport-to-runner upward channel — the facts-up half.

    A transport pushes facts through these as connections come and go and as
    frames arrive; the runner never pulls signaling. Implemented by the runner,
    so several transports can point at the same sink and land in one registry —
    the basis for mixed-transport sessions.
    """

    def connection_opened(self, conn: Connection) -> bool:
        """Register a connection whose wire can carry frames to the client.

        Fired when the transport is actually connected — for WebRTC, when the
        peer connection is connected and both data channels are open — never at
        handshake or offer time. A transport that builds a connection during
        signaling holds it itself until then, so a client that offers but never
        connects never advances the session. Because the wire is open by the
        time this fires, a message the model sends from its ``@connected`` hook
        reaches the joining client.

        Returns:
            ``True`` when the connection is registered. ``False`` when it is
            refused because it does not belong to the live session; the sink
            then closes it, and a transport opens no connection through it.
        """

    def connection_closed(self, conn_id: ConnId) -> None:
        """Drop a previously opened connection that has gone away.

        Reports the loss of a connection that was reported via
        ``connection_opened``. A connection that fails before it ever connects is
        discarded inside the transport and is never seen here. A reconnect
        replaces the wire of an open connection without a close, so when the new
        wire ends without opening, the connection is reported here.
        """

    def message_received(
        self, conn_id: ConnId, payload: bytes, version: ProtocolVersion, channel: Channel
    ) -> None:
        """Hand an inbound encoded frame up for decoding and dispatch.

        The frame is binary, as the codec decodes it. *version* is the codec
        the connection negotiated, so the frame is decoded as the client that
        sent it speaks — per connection, not a single runtime-wide codec.
        *channel* is the physical channel it arrived on (data or control), so
        the gateway decodes it as the right message family rather than
        guessing.
        """

    def decoded_step_received(
        self, conn_id: ConnId, step: DecodedStep, version: ProtocolVersion
    ) -> None:
        """Hand up a step request whose encoded frames the transport decoded.

        Takes the place of :meth:`message_received` for that request: it is
        decoded and dispatched as the same request arriving on the data
        channel, with each encoded frame read as its picture in
        ``step.pictures``. A transport delivers it in the order the request
        arrived among the connection's other messages.
        """

    def command_received(
        self,
        conn_id: ConnId,
        name: str,
        args: Mapping[str, Any],
        request_id: str,
        reply: ReplyRoute = ReplyRoute.PROTOCOL,
    ) -> None:
        """Hand up a command that arrived outside the Reactor protocol.

        For a transport that maps a signal of its own wire, such as an RPC
        call or a data packet, onto one of the model's commands. The command
        goes through the same contract validation, upload resolution, and
        dispatch as one decoded from a frame, and runs as *conn_id*'s. The
        transport chooses *request_id*, and *reply* says where the command's
        reply, acknowledgement, or failure goes under it.
        """

    def media_received(self, conn_id: ConnId, track: str, frame: InputFrame) -> None:
        """Hand an inbound media frame up for the named track.

        The frame reaches the model only when *conn_id* holds the track's
        claim, which a client takes with a publish request
        (:meth:`publish_requested`) or a transport takes for it
        (:meth:`claim_input_track`). Frames from any other connection are
        dropped.
        """

    def keepalive(self, conn_id: ConnId) -> None:
        """Note liveness for a connection."""

    def resume_track(self, conn_id: ConnId, name: str) -> None:
        """Resume an outbound track for one connection, at the client's request."""

    def pause_track(self, conn_id: ConnId, name: str) -> None:
        """Pause an outbound track for one connection, at the client's request."""

    def publish_requested(self, conn_id: ConnId, name: str, request_id: str) -> None:
        """Arbitrate a client's claim to publish an inbound track, and reply.

        First publisher wins across the session; the outcome is sent back to the
        requesting connection on its control channel, correlated by *request_id*.
        """

    def claim_input_track(self, conn_id: ConnId, name: str) -> bool:
        """Claim inbound track *name* for a connection, as a publish request does, unanswered.

        For a transport that learns of a client's media without a publish
        request on the Reactor protocol. The claim is the same one a publish
        request takes: the first claim on a track holds it, across every
        transport of the session, until :meth:`unpublish_track` or the
        connection closes.

        Returns:
            Whether the claim was granted.
        """

    def unpublish_track(self, conn_id: ConnId, name: str) -> None:
        """Release an inbound track a connection had claimed."""

    def file_uploaded(self, conn_id: ConnId, upload_id: str) -> None:
        """Note a client's out-of-band file upload.

        Fired when a client signals it has finished uploading a file outside any
        command (the ``fileUploaded`` notification, carrying the id of the
        uploaded slot). The runner fetches the stored bytes and hands the model
        a file-uploaded reactor event; a model with no upload hook ignores it.
        """

    def schema_requested(self, conn_id: ConnId, request_id: str) -> None:
        """Answer a client's request for the model schema.

        The rendered schema is sent back to the requesting connection,
        correlated by *request_id*, on the channel the connection's wire
        version places it (control for v1).
        """

    def clip_requested(self, conn_id: ConnId, duration_seconds: float, request_id: str) -> None:
        """Answer a client's request for a snap clip of recent output.

        The recorder resolves the last *duration_seconds* to a marker range and a
        playlist URL the client polls, and the result is sent back to the
        requesting connection correlated by *request_id*. A request the recorder
        cannot serve is answered with a clip-failed reply instead.
        """

    def recording_requested(self, conn_id: ConnId, request_id: str) -> None:
        """Answer a client's request for a recording of the whole session.

        Resolves the same way as :meth:`clip_requested` but over the full session
        timeline, correlated by *request_id*.
        """

    def client_stats_received(self, conn_id: ConnId, batch: ClientStatsBatch) -> None:
        """Hand up a batch of client-observed quality samples for one connection.

        The client is the only vantage point onto its own receive-side
        quality, so a transport reports the batch as decoded rather than
        validating it. The connection identity comes from *conn_id*, which the
        transport already holds — never from anything the payload itself
        might claim, because the payload carries none.
        """

    def connection_answered(self, conn_id: ConnId, answer: Mapping[str, str]) -> None:
        """Relay the transport's negotiation answer for one connection.

        Fired once the transport has produced the answer to a client's
        connection offer (for WebRTC, the SDP answer as a ``{"type", "sdp"}``
        mapping). The payload is transport-agnostic and opaque here: the runner
        records it as a self-loop session move that journals the answer for an
        external consumer to hand back to the client, and never parses it.
        Distinct from ``connection_opened``, which fires later when the wire
        actually connects.
        """
