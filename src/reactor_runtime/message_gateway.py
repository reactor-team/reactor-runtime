"""The inbound message router.

The one place where "what does this payload mean" lives. A payload that arrived
on any connection is decoded here through the wire :class:`~reactor_runtime.protocol.Codec`
— the single seam the JSON-to-protobuf swap touches — and routed by what it is:
a ping marks liveness, a command is handed onward as a decoded
:class:`InboundCommand` whose ``request_id`` is guaranteed present, a step
request as a decoded :class:`InboundStep`, frames pushed outside a step as an
:class:`InboundPush`, and a piece of a stream as an :class:`InboundStreamChunk`.

The gateway is transport-neutral: a WebSocket frame and a WebRTC data-channel
frame decode the same way. It does no validation — that belongs to the model
contract — and does not resolve uploads or submit to the model: it decodes and
emits, and the handler it is given owns what happens next.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from google.protobuf.message import DecodeError

from reactor_runtime.core import ConnectionSink, ConnId
from reactor_runtime.protocol import Channel, Codec, ProtocolVersion, select
from reactor_runtime.protocol.common import struct_to_dict
from reactor_wire.v1 import control_pb2, data_pb2, step_pb2

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InboundCommand:
    """A decoded client command, ready for upload resolution and submission.

    Attributes:
        name: The command name the client invoked.
        args: The command arguments as a plain mapping, exactly as decoded — no
            validation or coercion has been applied.
        uploads: Argument name to the ``upload_id`` it references, still
            unresolved. The handler fetches the bytes for these.
        conn_id: The connection the command arrived on. A starting command
            arrives on the system client's, connection id 0.
        request_id: The correlation id, guaranteed present — carried from the
            client when supplied, minted here when absent, and minted by the
            runner for a command it submits itself.
        received_at: When the frame carrying this command reached the runtime, on
            a monotonic clock. Stamped by the caller at the transport edge, so it
            precedes the decode and the wait for the event loop.
    """

    name: str
    args: Mapping[str, Any]
    uploads: Mapping[str, str]
    conn_id: ConnId
    request_id: str
    received_at: float


CommandHandler = Callable[[InboundCommand], Awaitable[None]]
"""Receives each decoded command. Owns upload resolution and submission."""


@dataclass(frozen=True)
class StepCommand:
    """One command of a step request, decoded but not validated.

    Attributes:
        name: The command name.
        args: The command arguments as a plain mapping.
        uploads: Argument name to the ``upload_id`` it references, unresolved.
    """

    name: str
    args: Mapping[str, Any]
    uploads: Mapping[str, str]


@dataclass(frozen=True)
class InboundStep:
    """A decoded request for one step of a stepped session.

    Attributes:
        state: Values for the model's state fields, keyed by field name.
        commands: The commands to run after the state, in order.
        media_input: The frames for each input track, still encoded.
        conn_id: The connection the request arrived on.
        request_id: The correlation id, carried from the client when supplied
            and minted here when absent.
        received_at: When the frame carrying the request reached the runtime,
            on a monotonic clock.
        pictures: The picture the transport decoded each encoded frame to, by
            ``(entry, position)`` in *media_input*; empty when it decoded none.
    """

    state: Mapping[str, Any]
    commands: tuple[StepCommand, ...]
    media_input: tuple[step_pb2.TrackFrames, ...]
    conn_id: ConnId
    request_id: str
    received_at: float
    pictures: Mapping[tuple[int, int], npt.NDArray[np.uint8]] = field(default_factory=dict)


StepHandler = Callable[[InboundStep], Awaitable[None]]
"""Receives each decoded step request. Owns validation, decoding, and submission."""


@dataclass(frozen=True)
class InboundPush:
    """Frames a client pushed to the model's input tracks outside any step.

    Attributes:
        tracks: The frames for each input track, still encoded.
        conn_id: The connection that pushed them.
        pictures: The picture the transport decoded each encoded frame to, by
            ``(entry, position)`` in *tracks*. An encoded frame with no picture
            here did not decode, and is not written.
    """

    tracks: tuple[step_pb2.TrackFrames, ...]
    conn_id: ConnId
    pictures: Mapping[tuple[int, int], npt.NDArray[np.uint8]] = field(default_factory=dict)


PushHandler = Callable[[InboundPush], Awaitable[None]]
"""Receives each decoded push of input frames. Owns checking and submission."""


@dataclass(frozen=True)
class InboundStreamChunk:
    """One piece of a stream of bytes a client sends on a topic.

    Attributes:
        stream_id: The stream, among the streams its client has open.
        topic: What the stream is for, which decides what reads it; set on its
            first chunk only.
        attributes: How to read the stream's bytes, as its topic defines; on
            its first chunk only.
        content: The stream's next bytes.
        end: Whether this is the stream's last chunk.
        conn_id: The connection that sent it.
    """

    stream_id: str
    topic: str
    attributes: Mapping[str, str]
    content: bytes
    end: bool
    conn_id: ConnId


StreamHandler = Callable[[InboundStreamChunk], Awaitable[None]]
"""Receives each decoded piece of a stream. Owns opening, feeding and ending it."""


async def _ignore_step(step: InboundStep) -> None:
    logger.debug("MessageGateway dropped a step request: no step handler is bound")


async def _ignore_push(push: InboundPush) -> None:
    logger.debug("MessageGateway dropped pushed frames: no push handler is bound")


async def _ignore_stream_chunk(chunk: InboundStreamChunk) -> None:
    logger.debug("MessageGateway dropped a stream chunk: no stream handler is bound")


class MessageGateway:
    """Decodes inbound frames and routes them by what they mean.

    Holds the upward sink and selects a codec per inbound frame from the version
    the connection negotiated, so one gateway decodes every client in the
    version it speaks. Pings mark liveness through the sink; commands are decoded
    into an :class:`InboundCommand` and passed to the handler. Other control
    messages decode cleanly but are not routed here — the components that serve
    them are wired by a later layer.
    """

    def __init__(
        self,
        *,
        sink: ConnectionSink,
        on_command: CommandHandler,
        on_step: StepHandler = _ignore_step,
        on_push: PushHandler = _ignore_push,
        on_stream_chunk: StreamHandler = _ignore_stream_chunk,
    ) -> None:
        """Bind the gateway to its upward sink and command handler.

        Codecs are selected per inbound frame from the negotiated version and
        cached, one per version, so repeated frames on a connection reuse one
        codec.
        """
        self._sink = sink
        self._on_command = on_command
        self._on_step = on_step
        self._on_push = on_push
        self._on_stream_chunk = on_stream_chunk
        self._codecs: dict[ProtocolVersion, Codec] = {}

    def _codec_for(self, version: ProtocolVersion) -> Codec:
        """Return the codec for *version*, building and caching it on first use."""
        codec = self._codecs.get(version)
        if codec is None:
            codec = select(version)
            self._codecs[version] = codec
        return codec

    async def handle(
        self,
        conn_id: ConnId,
        payload: bytes | str,
        channel: Channel,
        version: ProtocolVersion,
        *,
        received_at: float,
        pictures: Mapping[tuple[int, int], npt.NDArray[np.uint8]] | None = None,
    ) -> None:
        """Decode one inbound frame and route it.

        The frame is decoded with the codec the connection negotiated
        (*version*), so each client is read in the version it speaks. A ping
        notes liveness on the sink. A command is handed to the handler as an
        :class:`InboundCommand` with a guaranteed ``request_id``. Any other
        decoded message is left for a later layer to route. A frame that cannot
        be decoded is dropped with a warning rather than raised, so one malformed
        frame from any client cannot break the transport read loop.

        *received_at* is when the frame reached the runtime, on a monotonic clock.
        The caller stamps it at the transport edge and it rides the decoded
        command, because the gateway runs as a task and cannot see how long the
        frame waited for the event loop.

        *pictures* are what the transport decoded the encoded frames of a step
        request or a push to, and ride the :class:`InboundStep` or
        :class:`InboundPush` the frame carries.
        """
        try:
            message = self._codec_for(version).decode_inbound(payload, channel)
        except (ValueError, DecodeError) as exc:
            logger.warning("MessageGateway dropped an undecodable frame on %s: %s", channel, exc)
            return

        if isinstance(message, control_pb2.ControlClientMessage):
            self._route_control(conn_id, message)
            return

        if (
            isinstance(message, data_pb2.DataClientMessage)
            and message.WhichOneof("payload") == "command"
        ):
            command = message.command
            await self._on_command(
                InboundCommand(
                    name=command.type,
                    args=struct_to_dict(command.data),
                    uploads={param: ref.upload_id for param, ref in command.uploads.items()},
                    conn_id=conn_id,
                    request_id=message.request_id or _new_request_id(),
                    received_at=received_at,
                )
            )
            return

        if (
            isinstance(message, data_pb2.DataClientMessage)
            and message.WhichOneof("payload") == "request_step"
        ):
            request = message.request_step
            await self._on_step(
                InboundStep(
                    state=struct_to_dict(request.state),
                    commands=tuple(
                        StepCommand(
                            name=command.type,
                            args=struct_to_dict(command.data),
                            uploads={
                                param: ref.upload_id for param, ref in command.uploads.items()
                            },
                        )
                        for command in request.commands
                    ),
                    media_input=tuple(request.media_input),
                    conn_id=conn_id,
                    request_id=message.request_id or _new_request_id(),
                    received_at=received_at,
                    pictures=pictures or {},
                )
            )
            return

        if (
            isinstance(message, data_pb2.DataClientMessage)
            and message.WhichOneof("payload") == "push_frames"
        ):
            await self._on_push(
                InboundPush(
                    tracks=tuple(message.push_frames.tracks),
                    conn_id=conn_id,
                    pictures=pictures or {},
                )
            )
            return

        if (
            isinstance(message, data_pb2.DataClientMessage)
            and message.WhichOneof("payload") == "stream_chunk"
        ):
            chunk = message.stream_chunk
            await self._on_stream_chunk(
                InboundStreamChunk(
                    stream_id=chunk.stream_id,
                    topic=chunk.topic,
                    attributes=dict(chunk.attributes),
                    content=chunk.content,
                    end=chunk.end,
                    conn_id=conn_id,
                )
            )
            return

        logger.debug("MessageGateway received an unrouted message on %s", channel)

    def _route_control(self, conn_id: ConnId, message: control_pb2.ControlClientMessage) -> None:
        """Dispatch a decoded control message by its kind.

        A ping marks liveness; the track verbs cross to the sink for the runner
        to act on — resume/pause gate one connection's outbound streams, and
        publish/unpublish drive the cross-connection publisher arbitration, with
        the publish request carrying its correlation id for the reply. A
        file-uploaded notification crosses with the id of the uploaded slot for
        the runner to resolve. A clip or recording request crosses with a
        correlation id — the client's when present, minted here when absent (the
        shipped client correlates by receipt order) — so the reply can be
        addressed back. Anything else decodes cleanly but has no handler here yet.
        """
        which = message.WhichOneof("payload")
        if which == "ping":
            self._sink.keepalive(conn_id)
        elif which == "resume_track":
            self._sink.resume_track(conn_id, message.resume_track.name)
        elif which == "pause_track":
            self._sink.pause_track(conn_id, message.pause_track.name)
        elif which == "publish_track":
            self._sink.publish_requested(conn_id, message.publish_track.name, message.request_id)
        elif which == "unpublish_track":
            self._sink.unpublish_track(conn_id, message.unpublish_track.name)
        elif which == "file_uploaded":
            self._sink.file_uploaded(conn_id, message.file_uploaded.upload_id)
        elif which == "request_schema":
            self._sink.schema_requested(conn_id, message.request_id)
        elif which == "request_clip":
            self._sink.clip_requested(
                conn_id,
                message.request_clip.duration_seconds,
                message.request_id or _new_request_id(),
            )
        elif which == "request_recording":
            self._sink.recording_requested(conn_id, message.request_id or _new_request_id())
        else:
            logger.debug("MessageGateway received an unrouted control message: %s", which)


def _new_request_id() -> str:
    """Mint a fallback correlation id for a client that supplied none."""
    return uuid.uuid4().hex
