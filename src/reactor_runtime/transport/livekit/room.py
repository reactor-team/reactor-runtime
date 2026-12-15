"""One room connection: the join, the published tracks, and the leave.

A :class:`RoomSession` is built for each room connection a caller opens. It
joins the room in the background, publishes one LiveKit track per output audio
track without waiting for a subscriber, and opens the session's
:class:`~reactor_runtime.transport.livekit.connection.RoomConnection` on the
connection id minted for it. A join that fails never opens the connection: its
failure is reported on the connection and journalled. Each output video track
is published on the model's first frame for it, so a viewer in the room sees
no black placeholder before the model's picture; a video track that cannot be
published within :data:`VIDEO_PUBLISH_TIMEOUT_SECONDS` closes the room
connection.

A room connection never ends the session. When the caller leaves the room, the
room closes, the session's participant is removed, or the connection to the
room is lost after the SDK's own reconnection attempts, the room connection
closes, and the session goes on without it; a session left with no connection
ends after the orphan timeout, as any session does. When the session ends, its
teardown closes the room connection, which leaves the room.

Every other participant is a client of the session, from the moment the room
connection is registered: one :class:`ParticipantConnection` each, on a
connection id minted for the ``livekit`` transport, opened when the participant
joins and closed when it leaves. The Reactor protocol messages a participant
sends, as data packets or byte streams on the protocol's topics, reach the
session as that participant's. When the room connection closes, every
participant connection closes before it.

The room's own signals reach the model as the model's LiveKit block maps them
(:class:`RoomSignals`), the manifest's ``runtime.livekit`` laid over the one
the model class brings: an RPC call to a mapped method runs its
command and answers with the result, and a data packet on a mapped topic runs
its command and answers nothing. Neither is answered on the Reactor protocol's
topics. Participants' tracks and byte streams feed the model's input tracks
(:class:`RoomInputs`).
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any

from livekit import rtc

from reactor_runtime.codes import INVALID_COMMAND
from reactor_runtime.core import (
    ConnId,
    LiveKitConfig,
    ReplyRoute,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.log import get_logger
from reactor_runtime.protocol import ProtocolVersion
from reactor_runtime.transport.livekit.connection import (
    AUDIO_QUEUE_MS,
    RoomConnection,
)
from reactor_runtime.transport.livekit.media_in import RoomInputs
from reactor_runtime.transport.livekit.participant import TOPIC_CHANNELS, ParticipantConnection
from reactor_runtime.transport.livekit.router import IceForwarderEntry
from reactor_runtime.transport.livekit.signals import RoomSignals, payload_args
from reactor_runtime.transport.livekit.version import TRANSPORT_NAME
from reactor_runtime.transport.router import (
    ConnectionsExhaustedError,
    IceServerEntry,
    SessionControl,
)

logger = get_logger(__name__)

JOIN_TIMEOUT_SECONDS = 30.0
"""How long a join, connecting and publishing the output audio tracks, may take before it fails."""

VIDEO_PUBLISH_TIMEOUT_SECONDS = 10.0
"""How long publishing an output video track, on the model's first frame for it, may take.

A publish that fails or runs past it closes the room connection, as a lost
room does, rather than leave the session streaming a picture no one in the
room can see. The publish itself is not cancelled: the SDK cannot undo a
native operation cancelled half way, so it runs to its end in the background,
and the room connection is not :attr:`RoomSession.settled` until it has.

A room connection that closes while a publish runs leaves its room once the
publish has ended, and at the latest when this bound has passed since the
publish started: the SDK answers a publish through the room's event stream,
which leaving the room ends, so a publish the leave overtakes may never be
answered. The close waits for that leave up to :data:`LEAVE_TIMEOUT_SECONDS`,
as for any leave, and the leave goes on past it in the background. A publish
still running past the bound counts in
:meth:`RoomSession.leave_age`, so one that never ends is reported as stuck.
"""

LEAVE_TIMEOUT_SECONDS = 3.0
"""How long closing a room connection waits for the room to be left.

The session's teardown waits for the leave, so a room that never answers would
otherwise hold the session closing, and the model unavailable to the next one.
Past the bound the close goes on without waiting, and logs it; the leave itself
is not cancelled by the close, since a leave cut short may never reach the
server and the participant would stay in the room; at shutdown the process
waits for it a bounded time (``TransportRouter.settle``) before its event loop
ends. It runs on in the background, and the room
connection is not :attr:`RoomSession.settled` until it has finished. The bound
sits above the SDK's own two-second limit on unwinding in-flight RPC calls, so
that step completes inside it.
"""

LEAVE_STUCK_SECONDS = 60.0
"""How long a leave, or an abandoned join, may run before it counts as stuck.

A room connection stuck this long holds its room and its identity in it. The
LiveKit router's ``health()`` reports the process unhealthy when one is stuck
while the LiveKit server has answered this process since: the process, not the
server, is losing room connections, and a replacement releases them. A server
that answers no one leaves every process healthy, however many are stuck,
since replacing them would end live sessions and fix nothing.
"""

_JOIN_REFUSED = "the LiveKit room could not be joined: {cause}"
_JOIN_TIMED_OUT = "joining the LiveKit room timed out"
_ROOM_LOST = "the LiveKit room connection closed ({reason})"
_VIDEO_NOT_PUBLISHED = "the video track {name} could not be published: {cause}"
_VIDEO_PUBLISH_TIMED_OUT = "publishing the video track {name} timed out"
_LEFT = "the room was left on request"
_SESSION_ENDED = "the session ended"

_MASK = "[redacted]"
_ACCESS_TOKEN_PARAM = re.compile(r"(access_token=)[^&#\s\"']+")


def _masked(text: str, *secrets: str) -> str:
    """Return *text* with every one of *secrets*, and any URL's ``access_token`` value, masked.

    The secrets are the room token, the TURN credentials of the caller's ICE
    servers, and the ICE password of the caller's forwarder. The SDK's error
    for a refused connect can repeat the signalling URL it dialled, and that
    URL carries the token as its ``access_token`` query parameter. A join's
    reason is served to the caller and journalled, so every secret is masked
    out of the error's text before it becomes one. A token is URL-safe, so its
    form in a URL is the token itself.

    Longer secrets are masked first: one secret can contain another, and
    masking the shorter first would leave the rest of the longer in the text.
    """
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, _MASK)
    return _ACCESS_TOKEN_PARAM.sub(rf"\g<1>{_MASK}", text)


class RoomState(StrEnum):
    """Where a room connection is in its life."""

    JOINING = "joining"
    """The join runs in the background."""
    OPEN = "open"
    """The join succeeded and the room connection is a connection of the session."""
    FAILED = "failed"
    """The join failed, so the room connection never opened."""
    CLOSED = "closed"
    """The room connection opened, or was still joining, and has since closed."""


class RoomSession:
    """Join one room for one room connection, and leave it once.

    Built when a caller opens a room connection, started once, and closed
    once. Never reused. :attr:`state` and :attr:`reason` report where the
    room connection is, for the caller polling it.

    Args:
        conn_id: The connection id minted for the room connection.
        url: The LiveKit server URL.
        token: The access token for the session's participant. A credential:
            it is used to join, never logged, and masked out of a failed
            join's :attr:`reason`.
        control: The runner's session-control surface.
        config: The model's LiveKit block: the manifest's ``runtime.livekit``
            laid over the one the model class brings.
        room: The room to join; a fresh ``rtc.Room`` unless one is given.
        on_answer: Called each time the LiveKit server answers this room
            connection: a join or a leave that completes.
        ice_servers: The STUN/TURN servers the caller supplies for the join to
            gather against, in place of the servers the LiveKit server offers.
            Empty, the join gathers against the LiveKit server's own. Their
            TURN credentials are secrets, like the token, and are masked out
            of a failed join's :attr:`reason`.
        ice_forwarder: A forwarder all of the room connection's media goes
            through; see :class:`IceForwarderEntry`. Its ICE password is a
            secret, like the token, and is masked out of a failed join's
            :attr:`reason`. Given, the join uses no ICE server.
    """

    def __init__(
        self,
        conn_id: ConnId,
        url: str,
        token: str,
        control: SessionControl,
        config: LiveKitConfig | None = None,
        *,
        room: rtc.Room | None = None,
        on_answer: Callable[[], None] | None = None,
        ice_servers: Sequence[IceServerEntry] = (),
        ice_forwarder: IceForwarderEntry | None = None,
    ) -> None:
        self.conn_id = conn_id
        self._on_answer = on_answer
        self.state = RoomState.JOINING
        self.reason: str | None = None
        self._url = url
        self._token = token
        self._ice_servers = [
            rtc.IceServer(
                urls=entry.uris,
                username=entry.credentials.username if entry.credentials else "",
                password=entry.credentials.password if entry.credentials else "",
            )
            for entry in ice_servers
        ]
        self._ice_forwarder = ice_forwarder
        self._secrets = (
            token,
            *(secret for entry in self._ice_servers for secret in (entry.username, entry.password)),
            *((ice_forwarder.ice_credentials.pwd,) if ice_forwarder is not None else ()),
        )
        self._control = control
        self._config = config or LiveKitConfig()
        self._signals = RoomSignals(self._config)
        self._inputs: RoomInputs | None = None
        self._room = room if room is not None else rtc.Room()
        self._connection: RoomConnection | None = None
        self._join: asyncio.Task[None] | None = None
        self._closing: set[asyncio.Task[Any]] = set()
        # Each leave still running, with when it started; and those the close
        # stopped waiting for.
        self._leaves: dict[asyncio.Task[None], float] = {}
        self._late: set[asyncio.Task[None]] = set()
        # When a timed-out join was abandoned, or a closed room connection's
        # leave was put off for a video publish, while either still holds the room.
        self._abandoned_at: float | None = None
        # A leave put off until an abandoned join attempt settles, or until the
        # video publishes in flight end: set when it is put off, cleared once
        # the room is left.
        self._leave_pending = False
        # Each video track publish in flight, with when it started.
        self._publishes: dict[asyncio.Task[Any], float] = {}
        # The participants that are clients of the session, by identity. Empty
        # until the session registers the room connection: nobody in the room
        # is a client of a session the room is not connected to.
        self._participants: dict[str, ParticipantConnection] = {}
        self._registered = False
        # The RPC methods registered on the room's participant, until the room
        # is left: the LiveKit SDK keeps memory for each one a room leaves
        # registered, about half a megabyte, for as long as the process runs.
        self._methods: list[str] = []
        self._room.on("disconnected", self._on_disconnected)
        self._room.on("participant_connected", lambda p: self._add_participant(p.identity))
        self._room.on("participant_disconnected", lambda p: self._remove_participant(p.identity))
        self._room.on("data_received", self._on_data)
        self._room.on("track_subscribed", self._on_track_subscribed)
        self._room.on("track_unsubscribed", self._on_track_unsubscribed)
        for topic in TOPIC_CHANNELS:
            self._room.register_byte_stream_handler(topic, self._on_byte_stream)

    @property
    def room(self) -> rtc.Room:
        """The LiveKit room this room connection joins."""
        return self._room

    @property
    def joining(self) -> bool:
        """Whether the join is still in flight."""
        return self.state is RoomState.JOINING

    @property
    def settled(self) -> bool:
        """Whether the room connection is over and nothing of it still joins, publishes or leaves.

        A join that timed out or was left keeps its attempt running until it
        settles, and leaves the room after it: until then the room connection
        still holds the room, and its identity in it. A video track publish
        in flight is waited for the same way.
        """
        if self.active or self._leave_pending:
            return False
        return all(task is None or task.done() for task in (self._join, *self._closing))

    def leave_age(self) -> float | None:
        """Return how long the room connection has been leaving its room, in seconds, or ``None``.

        Counted from the oldest leave still running, from when a timed-out
        join was abandoned while its attempt still runs, or, once the room
        connection has closed, from the start of a video track publish still
        in flight: each holds the room.
        """
        starts = list(self._leaves.values())
        if self._leave_pending and self._abandoned_at is not None:
            starts.append(self._abandoned_at)
        if not self.active:
            starts.extend(self._publishes.values())
        if not starts:
            return None
        return time.monotonic() - min(starts)

    async def settle(self) -> None:
        """Wait for the room connection's join, publish and leave work to end, cancelling nothing.

        A join attempt, a video track publish and a leave keep running to
        their end; this only waits for them, including a timed-out join's
        attempt and the leave that follows it. A room connection still open
        waits only for a video track publish in flight. Cancelling the wait
        leaves them running.
        """
        while True:
            pending = [
                task
                for task in (self._join, *self._closing)
                if task is not None and not task.done()
            ]
            if pending:
                await asyncio.wait(pending)
            elif self._leave_pending:
                # The leave an abandoned attempt starts from its done-callback.
                await asyncio.sleep(0.01)
            else:
                return

    @property
    def active(self) -> bool:
        """Whether the room connection is joining or open."""
        return self.state in (RoomState.JOINING, RoomState.OPEN)

    def start(self) -> None:
        """Start joining the room in the background."""
        self._join = asyncio.get_running_loop().create_task(
            self._run_join(), name=f"livekit-join-{self.conn_id}"
        )

    async def leave(self) -> None:
        """Leave the room, closing the room connection. Idempotent.

        A join still in flight is abandoned: it is not cancelled, and the room
        is left once it settles.
        """
        await self._finish(_LEFT)

    async def retire(self) -> None:
        """End a room connection whose session has ended, as :meth:`leave` does."""
        await self._finish(_SESSION_ENDED)

    async def _run_join(self) -> None:
        """Join the room, publish the output audio tracks, and open the room connection.

        Connecting and publishing run as one attempt that is never cancelled:
        the SDK cannot undo a native operation cancelled half way. The deadline
        covers the whole attempt. One that passes it, or that is abandoned by
        a leave, keeps running, and the room is left once it settles.
        """
        attempt = asyncio.get_running_loop().create_task(
            self._connect_and_publish(), name=f"livekit-attempt-{self.conn_id}"
        )
        done, _ = await asyncio.wait({attempt}, timeout=JOIN_TIMEOUT_SECONDS)
        if not done:
            self._leave_pending = True
            self._abandoned_at = time.monotonic()
            # Tracked until it settles, before the callback that starts the leave,
            # so a settle() waiting on it moves on to that leave.
            self._closing.add(attempt)
            attempt.add_done_callback(self._closing.discard)
            attempt.add_done_callback(self._leave_when_settled)
            if self.joining:
                await self._fail(_JOIN_TIMED_OUT, leave=False)
            return
        if not self.joining:
            # Left while joining: the attempt has settled, so leaving is safe.
            attempt.exception()
            await self._disconnect()
            return
        error = attempt.exception()
        if error is not None:
            cause = _masked(str(error), *self._secrets) or type(error).__name__
            await self._fail(_JOIN_REFUSED.format(cause=cause))
            return
        connection = attempt.result()
        self._answered()
        self._connection = connection
        self.state = RoomState.OPEN
        connection.start()
        if not self._control.connection_opened(connection):
            # The session it was opened for has ended; closing it leaves the room.
            return
        self._registered = True
        for participant in list(self._room.remote_participants.values()):
            self._add_participant(participant.identity)
            for publication in participant.track_publications.values():
                if publication.track is not None:
                    self._on_track_subscribed(publication.track, publication, participant)
        logger.info(
            "joined the LiveKit room",
            conn_id=self.conn_id,
            room=self._room.name,
            identity=self._room.local_participant.identity,
            ice_forwarder_port=self._ice_forwarder.port if self._ice_forwarder else None,
            ice_forwarder_addresses=self._ice_forwarder.addresses if self._ice_forwarder else None,
        )

    async def _connect_and_publish(self) -> RoomConnection:
        rtc_config = self._rtc_config()
        if rtc_config is not None:
            await self._room.connect(self._url, self._token, rtc.RoomOptions(rtc_config=rtc_config))
        else:
            await self._room.connect(self._url, self._token)
        self._register_methods()
        self._register_inputs()
        return await self._publish(self._tracks(TrackDirection.OUT))

    def _rtc_config(self) -> rtc.RtcConfiguration | None:
        """Return the join's ICE configuration, or ``None`` to use the LiveKit server's."""
        fwd = self._ice_forwarder
        if fwd is not None:
            return rtc.RtcConfiguration(
                ice_forwarder=rtc.IceForwarder(
                    addresses=list(fwd.addresses),
                    credentials=rtc.IceCredentials(
                        ufrag=fwd.ice_credentials.ufrag, pwd=fwd.ice_credentials.pwd
                    ),
                    local_port=fwd.port,
                )
            )
        if self._ice_servers:
            return rtc.RtcConfiguration(ice_servers=self._ice_servers)
        return None

    def _leave_when_settled(self, attempt: asyncio.Task[RoomConnection]) -> None:
        """Leave the room once an abandoned attempt has finished, whatever its outcome."""
        if not attempt.cancelled() and attempt.exception() is None:
            self._answered()  # late, but the server answered the join
        task = asyncio.get_running_loop().create_task(self._leave_abandoned())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def _leave_abandoned(self) -> None:
        try:
            await self._disconnect()
        finally:
            self._leave_pending = False

    async def _fail(self, reason: str, *, leave: bool = True) -> None:
        """End a join that did not succeed, and report it on the connection.

        Args:
            reason: Why the join failed.
            leave: Whether to leave the room now. A join whose attempt is
                still running leaves once the attempt settles instead.
        """
        self.state = RoomState.FAILED
        self.reason = reason
        if leave:
            await self._disconnect()
        self._control.connection_failed(self.conn_id, TRANSPORT_NAME, reason)

    async def _finish(self, reason: str) -> None:
        """Close the room connection and leave the room, once.

        The room connection is reported closed to the session before its
        media stops, so the session's fan-out stops reaching it first.
        """
        if not self.active:
            return
        joining = self.state is RoomState.JOINING
        self.state = RoomState.CLOSED
        self.reason = reason
        self._registered = False
        if self._inputs is not None:
            self._inputs.close()
        participants = list(self._participants.values())
        self._participants.clear()
        for participant in participants:
            participant.drop()
            self._control.connection_closed(participant.id)
        if joining:
            # The join leaves the room once its attempt settles.
            logger.info("abandoned a LiveKit room join", conn_id=self.conn_id, reason=reason)
            return
        connection, self._connection = self._connection, None
        if connection is not None:
            self._control.connection_closed(self.conn_id)
            await connection.close()
        if self._publishes:
            # A healthy publish ends within moments: waiting for it, up to the
            # leave's own bound, lets the room be left before the close returns,
            # so a reconnect right after finds the room connection settled.
            leave = self._leave_after_publishes(reason)
            await asyncio.wait({leave}, timeout=LEAVE_TIMEOUT_SECONDS)
            return
        if await self._disconnect():
            logger.info("left the LiveKit room", conn_id=self.conn_id, reason=reason)

    def _leave_after_publishes(self, reason: str) -> asyncio.Task[None]:
        """Start leaving the room once the video publishes in flight end, and return the leave.

        A leave that overtakes a publish ends the room's event stream the
        publish is answered on, so the room is left once every publish has
        ended, or once :data:`VIDEO_PUBLISH_TIMEOUT_SECONDS` has passed since
        the oldest started.
        """
        self._leave_pending = True
        self._abandoned_at = min(self._publishes.values())
        task = asyncio.get_running_loop().create_task(
            self._leave_once_published(reason), name=f"livekit-leave-{self.conn_id}"
        )
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
        return task

    async def _leave_once_published(self, reason: str) -> None:
        try:
            deadline = min(self._publishes.values(), default=0.0) + VIDEO_PUBLISH_TIMEOUT_SECONDS
            pending = set(self._publishes)
            if pending:
                await asyncio.wait(pending, timeout=max(0.0, deadline - time.monotonic()))
            if await self._disconnect():
                logger.info("left the LiveKit room", conn_id=self.conn_id, reason=reason)
        finally:
            self._leave_pending = False

    async def _connection_closed(self) -> None:
        """Leave the room when the session closes the room connection itself.

        The session's teardown closes every connection. The participants'
        queued messages leave before the room does, so a notice sent just
        before the session ended still reaches them.
        """
        self._connection = None
        participants = list(self._participants.values())
        self._participants.clear()
        await asyncio.gather(*(participant.close() for participant in participants))
        await self._finish(_SESSION_ENDED)

    async def _disconnect(self) -> bool:
        """Leave the room, waiting at most :data:`LEAVE_TIMEOUT_SECONDS` for it.

        Returns:
            Whether the room was left within the bound. A leave that fails
            returns ``False`` and is logged; one past the bound goes on in the
            background, tracked until it ends, and its end is logged with how
            long it took.
        """
        self._unregister_methods()
        leave = asyncio.get_running_loop().create_task(
            self._room.disconnect(), name=f"livekit-leave-{self.conn_id}"
        )
        self._closing.add(leave)
        self._leaves[leave] = time.monotonic()
        leave.add_done_callback(self._closing.discard)
        leave.add_done_callback(self._leave_ended)
        try:
            done, _ = await asyncio.wait({leave}, timeout=LEAVE_TIMEOUT_SECONDS)
        finally:
            # Also when the caller is cancelled mid-wait: the leave runs on.
            if not leave.done():
                self._late.add(leave)
        if not done:
            logger.warning(
                "leaving the LiveKit room is taking long; going on without waiting",
                conn_id=self.conn_id,
                timeout_s=LEAVE_TIMEOUT_SECONDS,
            )
            return False
        return not leave.cancelled() and leave.exception() is None

    def _leave_ended(self, leave: asyncio.Task[None]) -> None:
        """Log a leave that raised, or that ended past the bound, with how long it took.

        Retrieving a failed leave's exception here keeps it from being reported
        as lost.
        """
        leave_s = round(time.monotonic() - self._leaves.pop(leave), 3)
        late = leave in self._late
        self._late.discard(leave)
        if leave.cancelled():
            return
        error = leave.exception()
        if error is not None:
            logger.warning(
                "leaving the LiveKit room failed",
                conn_id=self.conn_id,
                error=_masked(str(error), *self._secrets) or type(error).__name__,
                error_type=type(error).__name__,
                leave_s=leave_s,
            )
        else:
            self._answered()
            if late:
                logger.info("left the LiveKit room late", conn_id=self.conn_id, leave_s=leave_s)

    def _answered(self) -> None:
        if self._on_answer is not None:
            self._on_answer()

    def _tracks(self, direction: TrackDirection) -> dict[str, TrackInfo]:
        """The model's declared tracks that flow in *direction*."""
        tracks: dict[str, TrackInfo] = {}
        for name, entry in self._control.track_map().items():
            if entry["direction"] != direction.value:
                continue
            tracks[name] = TrackInfo(
                name=name,
                kind=TrackKind(entry["kind"]),
                rate=float(entry["rate"]),
                direction=direction,
            )
        return tracks

    def _register_inputs(self) -> None:
        """Feed the input tracks from the byte stream topics that map to them."""
        inputs = RoomInputs(
            self._tracks(TrackDirection.IN),
            self._config.media_inputs,
            self._control.media_received,
            self._control.claim_input_track,
            self._control.unpublish_track,
        )
        self._inputs = inputs
        for topic in inputs.stream_topics:
            self._room.register_byte_stream_handler(topic, self._on_media_stream)

    def _input_freed(self, name: str) -> None:
        if self._inputs is not None:
            self._inputs.input_freed(name)

    def _on_media_stream(self, reader: rtc.ByteStreamReader, identity: str) -> None:
        conn = self._participants.get(identity)
        if conn is None or self._inputs is None:
            reader.close()
            return
        self._inputs.on_byte_stream(reader, identity, conn.id)

    def _on_track_unsubscribed(self, track: rtc.Track, publication: Any, participant: Any) -> None:
        if self._inputs is not None:
            self._inputs.on_track_gone(track.sid)

    def _on_track_subscribed(self, track: rtc.Track, publication: Any, participant: Any) -> None:
        conn = self._participants.get(participant.identity)
        if conn is not None and self._inputs is not None:
            self._inputs.on_track(track, participant.identity, conn.id)

    async def _publish(self, tracks: Mapping[str, TrackInfo]) -> RoomConnection:
        """Publish one LiveKit track per output audio track, named after it.

        The output video tracks are published by the connection, each on the
        model's first frame for it (:meth:`_publish_video`).
        """
        participant = self._room.local_participant
        audio: dict[str, rtc.AudioSource] = {}
        for name, info in tracks.items():
            if info.kind is TrackKind.VIDEO:
                continue
            audio[name] = rtc.AudioSource(int(info.rate), 1, queue_size_ms=AUDIO_QUEUE_MS)
            local = rtc.LocalAudioTrack.create_audio_track(name, audio[name])
            await participant.publish_track(
                local, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
            )
        return RoomConnection(
            self.conn_id,
            asyncio.get_running_loop(),
            audio,
            tracks,
            on_close=self._connection_closed,
            on_input_freed=self._input_freed,
            publish_video=self._publish_video,
        )

    async def _publish_video(self, name: str, source: rtc.VideoSource) -> None:
        """Publish an output video track whose source has the model's first frame for it.

        A publish that fails, or that has not completed within
        :data:`VIDEO_PUBLISH_TIMEOUT_SECONDS`, closes the room connection.
        One that runs past the bound is not cancelled, and is waited for by
        :meth:`settle`. A room connection that closes or loses its room
        meanwhile is closed by that, and the publish's outcome is not
        reported again.
        """
        if not self._publishing_allowed() or not self._room.isconnected():
            return
        started = time.monotonic()
        publish = asyncio.get_running_loop().create_task(
            self._publish_track(name, source), name=f"livekit-publish-{self.conn_id}-{name}"
        )
        self._publishes[publish] = started
        self._closing.add(publish)
        publish.add_done_callback(self._publish_ended)
        done, _ = await asyncio.wait({publish}, timeout=VIDEO_PUBLISH_TIMEOUT_SECONDS)
        if not self._publishing_allowed():
            return
        error = publish.exception() if done and not publish.cancelled() else None
        if done and not publish.cancelled() and error is None:
            logger.info(
                "published a video track on its first frame",
                conn_id=self.conn_id,
                track=name,
                publish_s=round(time.monotonic() - started, 3),
            )
            return
        if not done:
            reason = _VIDEO_PUBLISH_TIMED_OUT.format(name=name)
        else:
            cause = (
                _masked(str(error), *self._secrets) or type(error).__name__
                if error is not None
                else "cancelled"
            )
            reason = _VIDEO_NOT_PUBLISHED.format(name=name, cause=cause)
        logger.warning("closing the LiveKit room connection", conn_id=self.conn_id, reason=reason)
        # Tracked like a lost room's close, so the room connection is not settled
        # until it has closed and left.
        close = asyncio.get_running_loop().create_task(
            self._finish(reason), name=f"livekit-close-{self.conn_id}"
        )
        self._closing.add(close)
        close.add_done_callback(self._closing.discard)

    def _publishing_allowed(self) -> bool:
        """Whether the room connection is open and its connection has not started closing.

        The session's teardown closes the connection, then the participants'
        queued notices go out, before the state leaves open: a publish then,
        or its failure closing the room connection, would cut those notices
        short and replace the teardown's reason.
        """
        connection = self._connection
        return self.state is RoomState.OPEN and connection is not None and not connection.closed

    async def _publish_track(self, name: str, source: rtc.VideoSource) -> None:
        local = rtc.LocalVideoTrack.create_video_track(name, source)
        await self._room.local_participant.publish_track(
            local, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA)
        )

    def _publish_ended(self, publish: asyncio.Task[Any]) -> None:
        """Forget an ended video publish, reading its error so it is never reported as lost."""
        self._publishes.pop(publish, None)
        self._closing.discard(publish)
        if not publish.cancelled():
            publish.exception()

    def _add_participant(self, identity: str) -> None:
        """Open a connection for a participant that is in the room."""
        if not self._registered or identity in self._participants:
            return
        try:
            conn_id = self._control.new_conn_id(TRANSPORT_NAME)
        except ConnectionsExhaustedError:
            logger.warning("no connection id left for a room participant", participant=identity)
            return
        conn = ParticipantConnection(
            conn_id,
            identity,
            self._room.local_participant,
            asyncio.get_running_loop(),
            lambda data, channel: self._control.message_received(
                conn_id, data, ProtocolVersion.V1, channel
            ),
            self._signals.outbound,
        )
        self._participants[identity] = conn
        if not self._control.connection_opened(conn):
            # Refused, as during a teardown: nothing it holds may outlive it.
            self._participants.pop(identity, None)
            conn.drop()
            self._control.release_conn_id(conn_id, TRANSPORT_NAME)

    def _remove_participant(self, identity: str) -> None:
        """Close the connection of a participant that has left."""
        conn = self._participants.pop(identity, None)
        if conn is None:
            return
        if self._inputs is not None:
            self._inputs.release(identity, conn.id)
        conn.drop()
        self._control.connection_closed(conn.id)

    def _on_data(self, packet: rtc.DataPacket) -> None:
        """Hand a participant's data packet on: a protocol message, or a command."""
        if packet.participant is None:
            return
        conn = self._participants.get(packet.participant.identity)
        if conn is None:
            return
        topic = packet.topic or ""
        channel = TOPIC_CHANNELS.get(topic)
        if channel is not None:
            conn.receive_packet(packet.data, channel)
            return
        command = self._signals.topic_command(topic)
        if command is None:
            return
        args = payload_args(packet.data)
        if args is None:
            logger.info("dropped a data packet that is not a JSON object", topic=topic)
            return
        self._control.command_received(
            conn.id, command, args, f"topic-{uuid.uuid4().hex}", ReplyRoute.NONE
        )

    def _register_methods(self) -> None:
        """Register each mapped RPC method on the session's participant."""
        local = self._room.local_participant
        for method, command in self._signals.inbound.items():
            local.register_rpc_method(method, self._method_handler(command))
            self._methods.append(method)

    def _unregister_methods(self) -> None:
        """Unregister the RPC methods :meth:`_register_methods` registered, once."""
        methods, self._methods = self._methods, []
        for method in methods:
            try:
                self._room.local_participant.unregister_rpc_method(method)
            except Exception:
                logger.warning(
                    "could not unregister an RPC method",
                    conn_id=self.conn_id,
                    method=method,
                    exc_info=True,
                )

    def _method_handler(self, command: str) -> Callable[[rtc.RpcInvocationData], Awaitable[str]]:
        async def handle(call: rtc.RpcInvocationData) -> str:
            """Run *command* for the caller and answer with what it returned."""
            conn = self._participants.get(call.caller_identity)
            if conn is None:
                raise rtc.RpcError(
                    rtc.RpcError.ErrorCode.APPLICATION_ERROR,
                    "The session is not serving this participant.",
                    "not_a_client",
                )
            args = payload_args(call.payload)
            if args is None:
                raise rtc.RpcError(
                    rtc.RpcError.ErrorCode.APPLICATION_ERROR,
                    "The payload must be a JSON object.",
                    INVALID_COMMAND,
                )
            request_id = f"rpc-{call.request_id}"
            reply = conn.expect_reply(request_id)
            self._control.command_received(conn.id, command, args, request_id, ReplyRoute.OBSERVER)
            return await reply

        return handle

    def _on_byte_stream(self, reader: rtc.ByteStreamReader, identity: str) -> None:
        """Hand a protocol message sent as a byte stream to the sender's connection.

        The stream belongs to the connection it opened on. One from a
        participant that is not a client is closed unread.
        """
        conn = self._participants.get(identity)
        if conn is None:
            reader.close()
            return
        conn.receive_stream(reader, TOPIC_CHANNELS[reader.info.topic])

    def _on_disconnected(self, reason: Any = None) -> None:
        """Close the room connection when the room drops the session's participant."""
        if self.state is not RoomState.OPEN:
            return
        name = rtc.DisconnectReason.Name(reason) if isinstance(reason, int) else str(reason)
        task = asyncio.get_running_loop().create_task(self._finish(_ROOM_LOST.format(reason=name)))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
