"""Connection manager — the live-connection multiplexer for one session.

A registry of the connections currently attached to a session, keyed by id, that
drives the session machine on the edges that matter and fans the model's outbound
traffic across the wires. It holds the session through its busy states: the first
connection to arrive moves it to streaming, the last to leave moves it to orphaned,
and every open and close in between rides the machine as a self-loop the runner
turns into a client event.

Published tracks belong to a connection's wire, not to its id. A reconnect that
re-registers an id with a new handle releases the tracks the id held, and the
client publishes them again on the new wire.

It is deliberately wire-blind. Connections enter as the neutral ``Connection``
shape and the manager only ever calls that shape — it never asks which transport
produced a connection, which is exactly what lets one session mix transports.

Threading
---------
Writers run on one thread and readers run on several, so the registry is
replaced rather than edited.

* Every write — a register, a drop, a teardown — arrives on the runtime's event
  loop, because a transport reports a connection opening or closing through the
  sink from that loop. Writers therefore never race each other, and the manager
  holds no lock.
* Reads arrive from any thread. The model's own thread broadcasts messages and
  drives the playout controls, and a worker thread off that loop fans each
  emitted media chunk out, so a fan-out is iterating the registry while a
  client's disconnect is landing on the loop.
* The registry is bound as an immutable ``Mapping`` and swapped for a fresh one
  on every change. A reader takes one attribute load and iterates a mapping
  nothing will ever mutate, so a disconnect mid-fan-out is invisible to it — the
  chunk simply reaches a connection that has just gone, whose stopped pacer no
  longer puts anything on the wire. A lock would be worse than unnecessary
  here: a fan-out can block for seconds inside a connection's pacer waiting for
  queue room, and a lock spanning that wait would hold the event loop out of
  the very disconnect it needs to process.
* The publisher table, the id claims, and the set of connections that do not
  occupy the session stay ordinary mutable containers. They are read and
  written only on the event loop, and nothing iterates them from another
  thread.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from reactor_runtime.core import (
    Connection,
    ConnectionOriginSource,
    ConnId,
    FrameStageSource,
    InputTrackWatcher,
    MediaChunk,
    MessageObserver,
    MessageStageSource,
    SessionEvent,
    StepFrameEncodingSource,
    TransportReading,
    TransportStatsSource,
)
from reactor_runtime.log import get_logger
from reactor_runtime.protocol import Channel, ProtocolVersion
from reactor_runtime.runner.state_machine import SessionStateMachine
from reactor_runtime.runner.system_client import SYSTEM_CONN_ID
from reactor_runtime.transport.router import (
    CONN_ID_MAX,
    MINTED_CONN_ID_MIN,
    ConnectionIdClaimedError,
    ConnectionsExhaustedError,
)
from reactor_wire.v1 import step_pb2

logger = get_logger(__name__)

# The runtime mints connection ids at random in this inclusive range, its own
# part of the session's id space. Ids below it are left to callers that mint
# their own, so the two never draw the same id; the notes on connection ids in
# reactor_runtime.transport.router say how the space is shared.
_MIN_CONN_ID = MINTED_CONN_ID_MIN
_MAX_CONN_ID = CONN_ID_MAX

# Ids no transport can claim or release, whatever it calls itself: the
# runtime's own system client.
_RESERVED_IDS = frozenset({SYSTEM_CONN_ID})

# The most times a mint redraws before giving up. Bounding the draw count keeps
# allocation from spinning the event loop when the id space is dense, without
# imposing a lifetime allowance that would let a client lock out registration by
# minting far below the space. With any realistic number of live-plus-retained
# ids the first draw is almost always free, so this is only ever approached when
# the space is genuinely near-full.
_MAX_MINT_ATTEMPTS = 100


def _connection_detail(conn: Connection, system: bool) -> dict[str, Any]:
    """Build a connection's journal detail: its id, and where it comes from.

    A system connection is marked, whether the runner opened it or a
    transport did. A connection that names its origin also carries its
    transport, and its identity when the transport gives one.
    """
    origin = conn.origin if isinstance(conn, ConnectionOriginSource) else None
    detail: dict[str, Any] = {"conn_id": conn.id}
    if system or (origin is not None and origin.system):
        detail["system"] = True
    if origin is not None:
        detail["transport"] = origin.transport
        if origin.identity is not None:
            detail["identity"] = origin.identity
    return detail


def _deliver(conn: Connection, operation: str, act: Callable[[Connection], None]) -> bool:
    """Hand one already-encoded frame to one wire, containing what the wire raises.

    A fan-out reaches every client in the session, so a failure on one wire is
    the fan-out's to absorb: the remaining connections are still owed the frame,
    and the caller — often the model's own thread, mid-``emit`` — has no wire of
    its own to fail. Left to propagate, one connection's exception would surface
    as a crash of the model's run loop and end the session for everyone on it.
    The failure is logged with its traceback, naming the wire, so one connection
    that fails every time is visible rather than silently dark.

    Only the delivery belongs in here. *act* must already hold its frame, because
    encoding is the model's or the codec's to get right rather than any one
    client's: a payload the codec cannot render fails identically for every
    connection, and absorbing it would turn one authoring mistake into a message
    that silently reaches nobody and a log line per client blaming their wires.

    Returns:
        Whether the wire took the frame.
    """
    try:
        act(conn)
    except Exception:
        logger.exception(
            "connection rejected an outbound frame", operation=operation, conn_id=conn.id
        )
        return False
    return True


def _flush_holding(conn: Connection) -> None:
    """Flush *conn* keeping its picture, or plainly when its transport cannot hold."""
    if _takes(conn.flush_media, "hold"):
        conn.flush_media(hold=True)
    else:
        conn.flush_media()


def _takes(flush_media: Callable[..., None], keyword: str) -> bool:
    """Whether a connection's ``flush_media`` accepts *keyword*."""
    try:
        params = inspect.signature(flush_media).parameters
    except (TypeError, ValueError):
        return False
    return keyword in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _observe(conn: MessageObserver, act: Callable[[MessageObserver], None]) -> None:
    """Hand plain data to one observing connection, containing what it raises.

    An observer runs on the thread that sent the message, often the model's,
    so its failure is logged with its traceback rather than raised there.
    """
    try:
        act(conn)
    except Exception:
        logger.exception(
            "connection rejected an observed message", conn_id=getattr(conn, "id", None)
        )


class ConnectionManager:
    """Registry and multiplexer of the live connections in one session.

    Owns the ``{id: Connection}`` map, advances the session state machine on the
    first and last connection, arbitrates publisher tracks first-come-first-served,
    and exposes the broadcast / addressed / media sends the model's outbound path
    binds to. Constructed with the machine it drives; nothing here is async.

    Reads are safe from any thread and writes belong to the runtime's event
    loop; see the module docstring for what that buys and what it costs.
    """

    def __init__(self, *, state_machine: SessionStateMachine) -> None:
        """Bind the manager to the session machine it advances."""
        self._sm = state_machine
        # Bound as a read-only mapping and swapped whole on every change, so a
        # reader on another thread iterates a snapshot that cannot move under
        # it. The type is what holds the invariant: an in-place write here is a
        # type error rather than a race discovered in production.
        self._by_id: Mapping[ConnId, Connection] = {}
        # The owner of each published track. First publisher wins: a track is held
        # by one connection until it releases or drops, and a later claim on a held
        # track is refused.
        self._publishers: dict[str, ConnId] = {}
        # The transport that claimed each id used in the current session, by
        # minting it or by first using it, so a fresh id never collides with a
        # live or a since-dropped connection and one transport never takes over
        # another's id. Scoped to the session: it is cleared on teardown so ids
        # do not accumulate across sessions and the full range is available
        # again to the next one.
        self._claims: dict[ConnId, str] = {}
        # The registered connections that do not count toward occupancy, so a
        # drop sends the same kind of close its register sent as an open.
        self._unoccupying: set[ConnId] = set()
        # The journal detail each registered connection opened with, so its
        # close carries the same.
        self._details: dict[ConnId, dict[str, Any]] = {}

    @property
    def count(self) -> int:
        """The number of connections currently registered."""
        return len(self._by_id)

    def transport_readings(self) -> list[tuple[ConnId, TransportReading]]:
        """The latest transport reading of every connection that has one.

        A connection whose transport has not taken a reading yet, or does not
        measure its wire (it is not a :class:`TransportStatsSource`), is left
        out. Reading them changes nothing, so any number of callers can.
        """
        return [
            (cid, reading)
            for cid, conn in self._by_id.items()
            if isinstance(conn, TransportStatsSource)
            and (reading := conn.latest_reading) is not None
        ]

    def take_stages(self) -> list[tuple[ConnId, TransportReading]]:
        """Return each connection's latest reading, with its stage times since the previous take.

        The readings are :meth:`transport_readings`. For a connection that
        times its frames (a :class:`FrameStageSource`), each track in its
        reading gets the stage times the connection held for it; for one that
        times its data-channel messages (a :class:`MessageStageSource`), the
        reading gets those. What is added is taken: the next call gets only
        what was timed after this one, so the runner calls this once per
        report. Stages of a track the reading does not carry yet stay with the
        connection until a reading does, and a connection with no reading
        keeps all its stages.
        """
        out: list[tuple[ConnId, TransportReading]] = []
        for cid, reading in self.transport_readings():
            conn = self._by_id.get(cid)
            if isinstance(conn, FrameStageSource) and reading.tracks:
                stages = conn.take_frame_stages([t.track_name for t in reading.tracks])
                if stages:
                    reading = replace(
                        reading,
                        tracks=tuple(
                            replace(track, frame_stages=stages.get(track.track_name, ()))
                            for track in reading.tracks
                        ),
                    )
            if isinstance(conn, MessageStageSource):
                message_stages = conn.take_message_stages()
                if message_stages:
                    reading = replace(reading, message_stages=message_stages)
            out.append((cid, reading))
        return out

    def new_conn_id(self, transport: str) -> ConnId:
        """Mint a fresh random connection id, unique within the session, for *transport*.

        Drawn at random from ``[5000, 9999]`` and retried until one is free.
        The runtime mints only in that range, so an id it mints never meets
        one a caller minted itself from ``[1002, 4999]``, even before the
        caller's connection reaches the session. Allocated centrally so
        connections arriving through several transports cannot collide. The
        id is claimed for *transport* until session teardown, so a new
        connection never reuses the id of one that has since dropped, and a
        draw skips every id a transport has claimed without minting it, such
        as a caller's chosen id that falls in the runtime's range.

        Raises:
            ConnectionsExhaustedError: If a free id is not drawn within the
                bounded number of attempts, which only happens when the id space
                is near-full. Raising bounds the draw: it never loops looking for
                a free id in a full pool.
        """
        for _ in range(_MAX_MINT_ATTEMPTS):
            conn_id = ConnId(random.randint(_MIN_CONN_ID, _MAX_CONN_ID))
            if conn_id not in self._claims and conn_id not in _RESERVED_IDS:
                self._claims[conn_id] = transport
                return conn_id
        raise ConnectionsExhaustedError

    def claim_conn_id(self, conn_id: ConnId, transport: str) -> bool:
        """Claim *conn_id* for *transport*, unless another transport holds it.

        For an id the transport did not mint here, such as one a client chose
        and offered. The claim lasts until session teardown, and claiming an id
        the same transport already holds is accepted, so a re-offer on a
        connection's own id is still a reconnect. The system client's id is
        held by the runtime, so no transport can claim it.

        Returns:
            Whether the claim is new.

        Raises:
            ConnectionIdClaimedError: If another transport holds *conn_id*.
        """
        if conn_id in _RESERVED_IDS:
            raise ConnectionIdClaimedError(conn_id)
        holder = self._claims.get(conn_id)
        if holder is None:
            self._claims[conn_id] = transport
            return True
        if holder != transport:
            raise ConnectionIdClaimedError(conn_id)
        return False

    def claim_holder(self, conn_id: ConnId) -> str | None:
        """Return the transport that holds *conn_id* this session, or ``None``."""
        return self._claims.get(conn_id)

    def release_conn_id(self, conn_id: ConnId, transport: str) -> None:
        """Release *transport*'s claim on *conn_id*, for a connection it refused.

        A claim held by another transport, or by the runtime, is left alone.
        """
        if conn_id not in _RESERVED_IDS and self._claims.get(conn_id) == transport:
            del self._claims[conn_id]

    def register(self, conn: Connection, *, system: bool = False, occupies: bool = True) -> None:
        """Add a connection and advance the session for it.

        A fresh registration sends a single ``CONNECTION_OPENED``; the state
        machine derives occupancy from it, carrying an empty session into
        streaming on the first connection and self-looping for the rest. The
        handle is added before the event so a listener reading the live count
        sees this connection counted. Re-registering an id already present
        replaces the handle without re-driving the session — connection identity
        across a reconnect is the transport's concern, not the manager's.

        A new handle on a known id is a reconnect, and a published track does
        not survive it: every track the id held is released, and each
        :class:`InputTrackWatcher` is told, as when the connection drops. The
        client publishes its tracks again on the new handle. Registering the
        same handle again changes nothing.

        The ``CONNECTION_OPENED`` detail carries the connection's id, and the
        origin a :class:`~reactor_runtime.core.ConnectionOriginSource` names:
        ``system``, ``transport``, and ``identity``. The connection's close
        carries the same detail.

        Args:
            conn: The connection to add.
            system: Whether this is the runtime's own system client. The
                ``CONNECTION_OPENED`` then carries ``system=True`` in its detail.
            occupies: Whether the connection counts toward occupancy. One that
                does not still receives broadcasts and reaches the model as a
                client, but its open and its later close are self-loops that
                leave the session in the state it was in.
        """
        previous = self._by_id.get(conn.id)
        if previous is not None and previous is not conn:
            self._release_tracks(conn.id)
        self._by_id = {**self._by_id, conn.id: conn}
        if previous is not None:
            return
        detail = _connection_detail(conn, system)
        self._details[conn.id] = detail
        if occupies:
            self._sm.send(SessionEvent.CONNECTION_OPENED, **detail)
        else:
            self._unoccupying.add(conn.id)
            self._sm.send_without_occupancy(SessionEvent.CONNECTION_OPENED, **detail)

    def drop(self, cid: ConnId) -> None:
        """Remove a connection and advance the session for its loss.

        Sends a single ``CONNECTION_CLOSED``; the state machine derives occupancy
        from it, carrying the session into orphaned when the last connection
        leaves and self-looping while others remain. A connection registered as
        not occupying the session closes as a self-loop. The handle is removed
        before the event so a listener reading the live count sees this
        connection gone. Any tracks the connection still held are released, and
        each :class:`InputTrackWatcher` is told. A drop for an id that is not
        registered is ignored. The ``CONNECTION_CLOSED`` carries the detail the
        connection opened with.

        Args:
            cid: The connection to remove.
        """
        if cid not in self._by_id:
            return
        self._by_id = {other: conn for other, conn in self._by_id.items() if other != cid}
        detail = self._details.pop(cid)
        if cid in self._unoccupying:
            self._unoccupying.discard(cid)
            self._sm.send_without_occupancy(SessionEvent.CONNECTION_CLOSED, **detail)
        else:
            self._sm.send(SessionEvent.CONNECTION_CLOSED, **detail)
        self._release_tracks(cid)

    def _release_tracks(self, cid: ConnId) -> None:
        """Free every track *cid* holds and tell each other watcher, without pausing a wire.

        The connection releasing its tracks is not told: on a reconnect its old
        handle is still registered when the release runs.
        """
        held = [name for name, owner in self._publishers.items() if owner == cid]
        for name in held:
            del self._publishers[name]
        for name in held:
            self._announce_input_freed(name, skip=cid)

    async def close_all(self) -> None:
        """Close every connection and empty the registry, for session teardown.

        Used when the session itself is ending rather than a single client
        leaving: the registry is cleared and every wire is closed wholesale. It
        does not drive the session machine — the open/close moves are illegal once
        the session has left its running states — and does not announce
        per-connection losses, because the model learns the session has ended
        through the session-end reactor event, not one disconnect per client. The
        registry is emptied before the closes are awaited so the manager presents
        as session-less the moment teardown begins. The id claims are cleared
        too, so the next session starts with the whole id range free again.
        """
        conns = list(self._by_id.values())
        self._by_id = {}
        self._publishers.clear()
        self._claims = {}
        self._unoccupying.clear()
        self._details.clear()
        for conn in conns:
            await conn.close()

    def publisher(self, name: str) -> ConnId | None:
        """Return the connection that holds the publisher slot for track *name*, if any."""
        return self._publishers.get(name)

    def publish_track(self, cid: ConnId, name: str) -> bool:
        """Claim the publisher slot for a track on behalf of a connection.

        First publisher wins: the claim is granted only when the track is unheld
        and the connection is registered, in which case the connection's outbound
        track is resumed. A claim on a track already held — by any connection,
        including the same one — is refused. A reconnect that registers a new
        handle on the connection's id releases what it held, so the client
        publishes its tracks again after a reconnect and the claim is granted.

        Returns:
            ``True`` when the slot was granted, ``False`` when refused.
        """
        conn = self._by_id.get(cid)
        if conn is None or name in self._publishers:
            return False
        self._publishers[name] = cid
        conn.resume_track(name)
        return True

    def unpublish_track(self, cid: ConnId, name: str) -> None:
        """Release a track previously claimed by this connection.

        Only the holding connection can release its track; a release from any other
        connection is ignored. On release the holder's outbound track is paused,
        the slot is free for the next claim, and each :class:`InputTrackWatcher`
        is told.
        """
        if self._publishers.get(name) != cid:
            return
        del self._publishers[name]
        conn = self._by_id.get(cid)
        if conn is not None:
            conn.pause_track(name)
        self._announce_input_freed(name)

    def _announce_input_freed(self, name: str, *, skip: ConnId | None = None) -> None:
        """Tell each connection that watches input tracks that *name* is free.

        A connection whose id is *skip* is not told.
        """
        for conn in list(self._by_id.values()):
            if conn.id == skip or not isinstance(conn, InputTrackWatcher):
                continue
            try:
                conn.input_track_freed(name)
            except Exception:
                logger.exception(
                    "connection failed to take a freed input track", conn_id=conn.id, track=name
                )

    def resume_track(self, cid: ConnId, name: str) -> None:
        """Resume an outbound track on one connection, at the client's request.

        Per-connection: each client gates its own reception of the model's
        outbound tracks. A request for an unregistered connection is ignored.
        """
        conn = self._by_id.get(cid)
        if conn is not None:
            conn.resume_track(name)

    def pause_track(self, cid: ConnId, name: str) -> None:
        """Pause an outbound track on one connection, at the client's request.

        Per-connection: each client gates its own reception of the model's
        outbound tracks. A request for an unregistered connection is ignored.
        """
        conn = self._by_id.get(cid)
        if conn is not None:
            conn.pause_track(name)

    def broadcast(
        self,
        encode: Callable[[ProtocolVersion], bytes],
        *,
        observe: Callable[[MessageObserver], None] | None = None,
    ) -> None:
        """Encode and send a frame to every connection in its own codec.

        *encode* renders the outbound frame for a given wire version. Each
        connection is sent the frame encoded for the codec it negotiated, so a
        mixed-version session reaches every client in the version it speaks.
        Encoding happens outside the per-wire containment, so a frame the codec
        cannot render raises here rather than being absorbed once per client.

        *observe* hands the same message as plain data to each connection that
        is a :class:`MessageObserver`. Both deliveries go to one snapshot of the
        connections, so an observer is told about exactly the broadcasts its
        connection was sent; see :meth:`send` for their order.
        """
        for conn in list(self._by_id.values()):
            if observe is not None and isinstance(conn, MessageObserver):
                _observe(conn, observe)
            frame = encode(conn.protocol_version)
            _deliver(conn, "broadcast", lambda c, payload=frame: c.send_message(payload))

    def send(
        self,
        cid: ConnId,
        encode: Callable[[ProtocolVersion], bytes],
        *,
        observe: Callable[[MessageObserver], None] | None = None,
    ) -> None:
        """Encode and send a frame to one connection in its codec, if registered.

        *observe* hands the same message as plain data to that connection when
        it is a :class:`MessageObserver`. The plain data goes first and its
        failure is contained, so an encoded send that raises cannot keep it
        from an observer that answers on it, such as an RPC caller.
        """
        conn = self._by_id.get(cid)
        if conn is None:
            return
        if observe is not None and isinstance(conn, MessageObserver):
            _observe(conn, observe)
        conn.send_message(encode(conn.protocol_version))

    def send_command_ack(
        self,
        cid: ConnId,
        encode: Callable[[ProtocolVersion], bytes],
        *,
        observe: Callable[[MessageObserver], None] | None = None,
    ) -> None:
        """Send a command acknowledgement to one connection.

        The ack correlates a client's awaited command to its completion on the
        data channel. *observe* reaches an observing connection first, as in
        :meth:`send`.
        """
        conn = self._by_id.get(cid)
        if conn is None:
            return
        if observe is not None and isinstance(conn, MessageObserver):
            _observe(conn, observe)
        conn.send_message(encode(conn.protocol_version))

    def observe(self, cid: ConnId, observe: Callable[[MessageObserver], None]) -> None:
        """Hand plain data to one connection's observer alone, with no frame on its wire."""
        conn = self._by_id.get(cid)
        if conn is not None and isinstance(conn, MessageObserver):
            _observe(conn, observe)

    def send_step_reply(
        self, cid: ConnId, encode: Callable[[ProtocolVersion], tuple[Channel, bytes]]
    ) -> None:
        """Send a reply to a step request on the data channel, where the request came in.

        Every reply to a step travels the channel its request did, whatever
        channel the codec names, so a client reads a step's replies in the order
        they were sent.
        """
        conn = self._by_id.get(cid)
        if conn is None:
            return
        _, frame = encode(conn.protocol_version)
        conn.send_message(frame)

    async def send_step_result(
        self, cid: ConnId, frame: bytes, too_large: Callable[[int], bytes]
    ) -> None:
        """Send a step's encoded result to one connection, or a small one that says it does not fit.

        A result larger than the connection takes, whether it is over the
        connection's own limit or the media engine refuses it, is never sent:
        *too_large*, given the result's size, renders the media-free result
        that goes out instead. A connection whose queue is full is waited on,
        so the result is not lost.
        """
        conn = self._by_id.get(cid)
        if conn is None:
            return
        if len(frame) <= conn.max_message_size and await conn.send_step_result(frame):
            return
        await conn.send_step_result(too_large(len(frame)))

    def max_message_size(self, cid: ConnId) -> int | None:
        """Return the largest message a registered connection takes; ``None`` when unknown."""
        conn = self._by_id.get(cid)
        return None if conn is None else conn.max_message_size

    def message_chunking(self, cid: ConnId) -> bool:
        """Whether a registered connection negotiated chunked messages; ``False`` when unknown."""
        conn = self._by_id.get(cid)
        return conn is not None and conn.message_chunking

    def step_frame_encodings(self, cid: ConnId) -> Mapping[str, step_pb2.FrameEncoding.ValueType]:
        """Return the encoding each track's step frames take on a registered connection.

        Empty, so every track is raw, for a connection that is not registered
        or whose transport negotiates no encoding.
        """
        conn = self._by_id.get(cid)
        if not isinstance(conn, StepFrameEncodingSource):
            return {}
        return conn.step_frame_encodings

    def send_control(self, cid: ConnId, encode: Callable[[ProtocolVersion], bytes]) -> None:
        """Encode and send a control frame to one connection in its codec, if registered.

        The runtime's reply to a client's control request — a publish-track
        grant or refusal — rides this, encoded for the codec the connection
        negotiated.
        """
        conn = self._by_id.get(cid)
        if conn is not None:
            conn.send_control(encode(conn.protocol_version))

    def send_response(
        self, cid: ConnId, encode: Callable[[ProtocolVersion], tuple[Channel, bytes]]
    ) -> None:
        """Encode and send a server reply to one connection on the channel the codec picks.

        The codec places each reply on its physical channel (v1 carries the
        model schema on the control channel), so *encode* returns the channel
        alongside the frame and the manager routes to the matching send.
        """
        conn = self._by_id.get(cid)
        if conn is None:
            return
        channel, frame = encode(conn.protocol_version)
        self._send_on_channel(conn, channel, frame)

    def broadcast_response(
        self, encode: Callable[[ProtocolVersion], tuple[Channel, bytes]]
    ) -> None:
        """Encode and send an unsolicited server frame to every connection.

        The all-connections analogue of :meth:`send_response`: each connection
        receives the frame encoded for its negotiated codec, on the physical
        channel that codec picks for it. A runtime-authored notice with no single
        addressee — a moderation verdict — rides this. As in :meth:`broadcast`,
        encoding happens outside the per-wire containment so a frame the codec
        cannot render raises rather than being absorbed once per client.
        """
        for conn in self._by_id.values():
            channel, frame = encode(conn.protocol_version)
            _deliver(
                conn,
                "broadcast_response",
                lambda c, ch=channel, payload=frame: self._send_on_channel(c, ch, payload),
            )

    @staticmethod
    def _send_on_channel(conn: Connection, channel: Channel, frame: bytes) -> None:
        """Send an already-encoded frame on the channel its codec picked for it."""
        if channel is Channel.CONTROL:
            conn.send_control(frame)
        else:
            conn.send_message(frame)

    def broadcast_media(
        self,
        chunk: MediaChunk,
        *,
        abort: Callable[[], bool] | None = None,
        trim: Callable[[MediaChunk], MediaChunk | None] | None = None,
    ) -> list[ConnId]:
        """Send a media chunk to every connection whose wire carries media.

        Data-only connections are skipped rather than relying on a silent no-op, so
        a chunk only reaches a wire that can deliver it. Each connection paces the
        chunk itself, so this fans the same unpaced chunk out and does no timing.

        Args:
            chunk: The unpaced chunk to fan out.
            abort: Checked before each connection; a truthy result abandons
                the rest of the fan-out. The runner points it at its flush
                generation so a chunk flushed mid-broadcast reaches no
                further connection.
            trim: Applied to the chunk before each connection; it returns the
                chunk to send, or ``None`` to send nothing more. The runner
                points it at the tracks flushed since the chunk was emitted,
                so a flush of some tracks that lands mid-broadcast takes them
                out of the rest of the fan-out.

        Returns:
            The connections that carry video and took the chunk.
        """
        video: list[ConnId] = []
        for cid, conn in list(self._by_id.items()):
            if abort is not None and abort():
                break
            sent = chunk if trim is None else trim(chunk)
            if sent is None:
                break
            caps = conn.capabilities
            if caps.carries_video or caps.carries_audio:
                took = _deliver(conn, "broadcast_media", lambda c, s=sent: c.send_media(s))
                if took and caps.carries_video:
                    video.append(cid)
        return video

    def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        """Drop every connection's queued media, then cut playout to black or hold it.

        A plain flush calls ``flush_media()`` with no argument, so a connection
        written before the hold flush existed still takes it. A hold flush
        gives such a connection a plain flush instead: it loses the picture,
        but still drops what it queued. A flush of some *tracks* gives a
        connection whose ``flush_media`` takes no ``tracks`` a hold flush of
        every track, so a flushed track never plays past the cut there and the
        picture is kept, as a flush of some tracks sends nothing in their
        place.
        """
        for conn in self._by_id.values():
            if tracks is not None and _takes(conn.flush_media, "tracks"):
                _deliver(
                    conn,
                    "flush_media",
                    lambda c: c.flush_media(hold=hold, tracks=tracks),
                )
            elif hold or tracks is not None:
                _deliver(conn, "flush_media", _flush_holding)
            else:
                _deliver(conn, "flush_media", lambda c: c.flush_media())

    def set_media_rate(self, fps: float) -> None:
        """Re-pace every connection's queued media at *fps* immediately."""
        for conn in self._by_id.values():
            _deliver(conn, "set_media_rate", lambda c: c.set_media_rate(fps))

    def set_media_depth(self, depth: int) -> None:
        """Bound every connection's media queue at *depth* frames."""
        for conn in self._by_id.values():
            _deliver(conn, "set_media_depth", lambda c: c.set_media_depth(depth))

    def note_keepalive(self, cid: ConnId) -> None:
        """Record a per-connection liveness ping.

        A keepalive is a fact about one connection's wire, which owns its own
        liveness detection; it does not advance the session. Session-level liveness
        is the runner's own concern, emitted on its session ticker rather than off
        any single connection's pings, so this neither moves the machine nor
        depends on whether the connection is still registered.
        """
