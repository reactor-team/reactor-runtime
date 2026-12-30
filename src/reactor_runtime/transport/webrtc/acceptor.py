"""The WebRTC acceptor.

Where every WebRTC connection is born and where all of WebRTC's signalling is
concentrated. The acceptor negotiates an offer into a
:class:`~reactor_runtime.transport.webrtc.connection.WebRTCConnection`, wires that
connection's inbound facts straight at the sink, and hands it up only once the
wire is live. SDP and ICE never travel above it, so the runner behind the sink
stays blind to WebRTC.

Negotiation runs in the background. A client posts its offer, gets an
acknowledgement, then polls for the answer — because producing the answer can
wait on ICE gathering. :meth:`start_offer` kicks the negotiation off and
:meth:`take_answer` drains the result once it is ready. Trickle ICE is the path
that actually completes the connection, so candidates that arrive while the
offer is still negotiating are buffered and replayed the moment the connection
exists.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Callable, Iterable

from reactor_runtime.core import ConnectionSink, ConnId, TrackDirection
from reactor_runtime.protocol import ProtocolVersion
from reactor_runtime.transport.acceptor import ConnectionAcceptor
from reactor_runtime.transport.router import TooManyConnectionsError
from reactor_runtime.transport.webrtc.config import IceCredentials, IceServer, WebRtcConfig
from reactor_runtime.transport.webrtc.connection import WebRTCConnection
from reactor_runtime.transport.webrtc.metrics import WebRtcMetrics
from reactor_runtime.transport.webrtc.peer import WebRtcPeerFactory
from reactor_runtime.transport.webrtc.signaling import IceCandidate, SdpAnswer, SdpOffer, TrackMap

logger = logging.getLogger(__name__)

# Bounds on candidates buffered before their offer is negotiated. Trickle ICE
# can race ahead of the answer, but a candidate for a connection that never
# offers would otherwise be held for the session's life. These cap the buffer in
# both directions — distinct pre-offer connections, and candidates per one — so
# a client sending candidates for ids that never negotiate cannot grow it
# without bound. Real ICE gathering yields well under these before the offer
# lands; excess is dropped, and a connection that does negotiate replays what
# was kept.
_MAX_PENDING_ICE_CONNS = 128
_MAX_PENDING_ICE_PER_CONN = 256


class PortRangeUnavailableError(RuntimeError):
    """Raised when a single-port ``port_range`` override names a port already held.

    A caller pinning a connection to one port has no second port to fall back
    on. Two connections pinned to the same one both try to bind it: the second
    finds nothing free in its range, gathers no host candidate, and its
    negotiation is logged and dropped — which reaches the caller only as its
    answer poll timing out. Refused at the offer instead, it is an error the
    caller can act on by pinning a different port.

    Only a single-port range is measured. A wider range still has ports left to
    pick, and two wide ranges overlapping is the ordinary case: the acceptor
    knows which range a connection gathers in, never which port inside it the
    ICE agent took.

    Attributes:
        port: The pinned port that is already held.
        held_by: The connection holding it.
    """

    def __init__(self, port: int, held_by: ConnId) -> None:
        """Record the pinned port and the connection already holding it."""
        self.port = port
        self.held_by = held_by
        super().__init__(f"port {port} is already held by connection {held_by}")


def _pinned_port(port_range: tuple[int, int] | None) -> int | None:
    """Return the single port a range pins a connection to, or ``None``.

    A range wider than one port leaves the ICE agent a choice, so there is
    nothing to reserve; only ``min == max`` names a port the connection must
    have.
    """
    if port_range is None:
        return None
    low, high = port_range
    return low if low == high else None


class WebRTCAcceptor(ConnectionAcceptor):
    """Negotiate WebRTC handshakes and register connections once they are live.

    Holds every connection it has negotiated so trickle ICE can keep reaching it
    over the connection's life, and buffers candidates that race ahead of their
    offer. A connection is announced to the sink only on its connected event, so
    an offer that never completes ICE is reaped here and the session never
    advances for it.

    A re-offer on a live connection closes the wire it replaces. The sink keeps
    the connection open across that swap, and hears that it closed only if the
    new wire ends without opening.
    """

    def __init__(
        self,
        *,
        sink: ConnectionSink,
        config: WebRtcConfig,
        peer_factory: WebRtcPeerFactory,
        metrics: WebRtcMetrics,
        track_names: Callable[[], Iterable[str]] | None = None,
        video_inputs: Callable[[], Iterable[str]] | None = None,
        session_epoch: Callable[[], int] | None = None,
    ) -> None:
        """Bind the acceptor to its sink, config, peer factory, and instruments.

        Args:
            sink: The upward channel connections are registered through.
            config: The configuration applied to every negotiated connection.
            peer_factory: Builds the media peer for each offer.
            metrics: Where the handshake timings are recorded.
            track_names: Read the trusted model manifest names for metric labels.
                Without a manifest, tracks use the fixed ``unknown`` label.
            video_inputs: Read the names of the model's input video tracks from
                its declared contract, when a connection negotiates. They are
                the only tracks a step request's encoded frames decode for;
                without them, every step request that carries an encoded frame
                is refused.
            session_epoch: Read the number of the live session, which changes
                each time a session starts. A connection still negotiating when
                its session ended is closed when the next session's first offer
                arrives, so it does not hold a slot or a pinned port against
                that session. Without it, such a connection waits for its
                negotiation deadline.
        """
        self._sink = sink
        self._config = config
        self._peer_factory = peer_factory
        self._metrics = metrics
        self._track_names = track_names
        self._video_inputs = video_inputs
        self._session_epoch = session_epoch
        self._conns: dict[ConnId, WebRTCConnection] = {}
        self._live: set[ConnId] = set()
        # The connections the sink holds open while a re-offer replaces their
        # wire: the old wire is closed and the new one has not opened. An id
        # leaves when the new wire opens, or when the latest offer ends without
        # one and the connection is reported closed.
        self._replaced: set[ConnId] = set()
        # Candidates that arrived before their connection's offer was negotiated,
        # replayed once it exists. Trickle ICE can race ahead of the answer.
        self._pending_ice: dict[ConnId, list[IceCandidate]] = {}
        # The negotiation in flight for a connection and the answer it leaves
        # behind. Both are keyed by connection id and live only at the acceptor:
        # the SDP answer never travels above the sink.
        self._negotiating: dict[ConnId, asyncio.Task[None]] = {}
        self._answers: dict[ConnId, SdpAnswer] = {}
        # When each offer arrived, which is when its client started waiting. Both
        # handshake measurements run from here, and the entry is dropped when the
        # connection opens or is reaped so a client that never arrives leaves
        # nothing behind.
        self._offered_at: dict[ConnId, float] = {}
        # The deadline task for each in-flight connection, keyed with the offer
        # generation that armed it: it reaps a connection that answers but never
        # reaches a live wire, so a stalled half-open offer cannot hold its slot
        # against the ceiling forever. Cancelled the moment the connection opens
        # or is torn down — but only by its own generation, since a reconnect's
        # teardown of the superseded connection runs while the new offer's
        # deadline is already armed and must not carry it off.
        self._deadlines: dict[ConnId, tuple[float, asyncio.Task[None]]] = {}
        # The port each connection offering a single-port range is pinned to,
        # keyed with the offer generation that claimed it: a reconnect claims
        # its port and only then tears the superseded connection down, so a
        # release by id alone would carry the new claim off. Wider ranges are
        # absent — there is nothing to reserve when the agent has a choice.
        self._pinned_ports: dict[ConnId, tuple[float, int]] = {}
        # The session each offer still negotiating was admitted in, from
        # ``session_epoch``. Dropped with the offer's timestamp, once the
        # connection opens or is reaped. An offer left here from an earlier
        # session is retired when the next session offers.
        self._offer_epochs: dict[ConnId, int] = {}
        # Closes of connections retired that way, and negotiations cancelled by
        # it, still running. A new negotiation waits on them before building its
        # peer, so a port the old peer had bound is free again.
        self._retiring: set[asyncio.Task[None]] = set()

    def start_offer(
        self,
        conn_id: ConnId,
        sdp_offer: SdpOffer,
        tracks: TrackMap,
        version: ProtocolVersion,
        ice_servers: tuple[IceServer, ...] | None = None,
        ice_credentials: IceCredentials | None = None,
        port_range: tuple[int, int] | None = None,
    ) -> None:
        """Begin negotiating *sdp_offer* in the background.

        Returns at once; the answer is produced asynchronously (it can wait on
        ICE gathering) and retrieved through :meth:`take_answer`. A fresh offer
        for a connection already negotiating supersedes it: the in-flight
        negotiation is cancelled and any answer it had staged is dropped.
        *version* is the wire codec negotiated for the connection, fixed for its
        life and applied to every frame it carries.

        *ice_servers*, when given, are the STUN/TURN servers this connection
        gathers against, overriding the configured ones for this connection only;
        ``None`` falls back to the acceptor's configuration. Supplied per offer,
        so a reconnect can carry fresh credentials.

        *ice_credentials* and *port_range* override the same fields for this
        connection only, on the same terms: ``None`` — the default for both —
        uses the acceptor's configuration, which for credentials means the media
        engine generates its own. They are here for a deployment that fronts the
        runtime with a relaying layer and must know a connection's ICE
        credentials and media port before the connection exists; a runtime
        driven directly never sets them.

        *port_range* replaces the configured range rather than narrowing it, so
        a caller can name a port outside it. A single-port range is reserved for
        the connection: a second connection pinned to the same port is refused
        here rather than left to fail gathering in the background.

        Raises:
            TooManyConnectionsError: If *conn_id* is a new connection and the
                acceptor already holds its configured maximum. A re-offer on a
                connection already negotiating or live is a reconnect and is
                admitted regardless of the ceiling.
            PortRangeUnavailableError: If *port_range* pins a single port that
                another connection is already pinned to. A re-offer on this same
                connection keeps its own port.
        """
        self._retire_ended_sessions()
        self._guard_capacity(conn_id)
        self._guard_pinned_port(conn_id, port_range)
        in_flight = self._negotiating.pop(conn_id, None)
        if in_flight is not None:
            in_flight.cancel()
        self._cancel_deadline(conn_id)
        self._answers.pop(conn_id, None)
        offered_at = time.monotonic()
        self._offered_at[conn_id] = offered_at
        self._offer_epochs[conn_id] = self._current_epoch()
        self._claim_pinned_port(conn_id, port_range, offered_at)
        self._negotiating[conn_id] = asyncio.create_task(
            self._negotiate(
                conn_id,
                sdp_offer,
                tracks,
                version,
                ice_servers,
                ice_credentials,
                port_range,
                offered_at=offered_at,
            )
        )
        self._arm_deadline(conn_id, offered_at)

    def _current_epoch(self) -> int:
        return self._session_epoch() if self._session_epoch is not None else 0

    def _retire_ended_sessions(self) -> None:
        """Close every connection still negotiating for a session that has ended.

        The runner closes a session's connections at teardown, but it only
        knows the ones that went live. One still negotiating then, such as a
        re-offer whose checks have not succeeded, stays here until its
        negotiation deadline, holding a ``max_connections`` slot and any port
        it pinned. Called as the next session's offer arrives, this frees both
        before that offer is measured against them.

        The bookkeeping is cleared at once; the close runs in the background,
        and the next negotiation waits for it before building its peer.
        """
        epoch = self._current_epoch()
        ended = [cid for cid, admitted in self._offer_epochs.items() if admitted != epoch]
        for conn_id in ended:
            logger.info(
                "closing WebRTC connection %s, still negotiating when its session ended",
                conn_id,
            )
            del self._offer_epochs[conn_id]
            self._offered_at.pop(conn_id, None)
            self._cancel_deadline(conn_id)
            self._pending_ice.pop(conn_id, None)
            self._answers.pop(conn_id, None)
            self._pinned_ports.pop(conn_id, None)
            # The sink dropped the ended session's connections itself.
            self._replaced.discard(conn_id)
            negotiating = self._negotiating.pop(conn_id, None)
            if negotiating is not None:
                negotiating.cancel()
                self._track_retiring(negotiating)
            conn = self._conns.get(conn_id)
            # A live connection on the id is the one this offer was replacing,
            # and it belongs to the runner, whose teardown closes it.
            if conn is not None and conn_id not in self._live:
                del self._conns[conn_id]
                # The acceptor no longer holds this connection, so nothing it
                # reports may reach the bookkeeping a later offer on its id
                # builds, nor open it toward the sink.
                conn.on_connected(lambda: None)
                conn.on_disconnect(lambda: None)
                conn.on_closed(lambda: None)
                self._track_retiring(asyncio.create_task(conn.close(drain=False)))

    def _track_retiring(self, task: asyncio.Task[None]) -> None:
        self._retiring.add(task)
        task.add_done_callback(self._retiring.discard)

    async def _await_retiring(self) -> None:
        """Wait for every retired connection's close, so its port is free.

        Waits without taking the closes over: a superseding offer that cancels
        this negotiation must not cancel a close another offer is waiting on.
        """
        retiring = set(self._retiring)
        if not retiring:
            return
        await asyncio.wait(retiring)
        for task in retiring:
            if task.cancelled():
                continue
            failure = task.exception()
            if failure is not None:
                logger.warning("closing a connection of an ended session failed", exc_info=failure)

    def _guard_capacity(self, conn_id: ConnId) -> None:
        """Refuse a new connection once the concurrent ceiling is reached.

        A connection already negotiating or live is known, so its re-offer (a
        reconnect) passes; only a fresh id is measured against the ceiling. A
        ceiling of ``0`` or less is treated as no limit.
        """
        limit = self._config.max_connections
        if limit <= 0:
            return
        known = conn_id in self._conns or conn_id in self._negotiating
        if not known and len(set(self._conns) | set(self._negotiating)) >= limit:
            raise TooManyConnectionsError(limit)

    def _guard_pinned_port(self, conn_id: ConnId, port_range: tuple[int, int] | None) -> None:
        """Refuse an offer pinned to a port another connection already holds.

        The one bad ``port_range`` the request boundary cannot catch: it is
        structurally valid and only conflicts with what this acceptor is
        currently negotiating. A re-offer on the connection already holding the
        port is a reconnect — its own peer is closed before the new one is
        built, so the port is free for it.
        """
        port = _pinned_port(port_range)
        if port is None:
            return
        for other, (_, held) in self._pinned_ports.items():
            if other != conn_id and held == port:
                raise PortRangeUnavailableError(port, other)

    def _claim_pinned_port(
        self, conn_id: ConnId, port_range: tuple[int, int] | None, offered_at: float
    ) -> None:
        """Record the port this offer pins the connection to, if it pins one.

        A re-offer that supplies a wider range, or none at all, releases the
        port its predecessor claimed: the new peer gathers wherever its range
        allows, so the old claim describes nothing.
        """
        port = _pinned_port(port_range)
        if port is None:
            self._pinned_ports.pop(conn_id, None)
            return
        self._pinned_ports[conn_id] = (offered_at, port)

    def _release_pinned_port(self, conn_id: ConnId, offered_at: float) -> None:
        """Free a claimed port, unless a newer offer on the id already holds it.

        The ordering :meth:`_drop_offer` guards against: a reconnect claims its
        port and then tears the superseded connection down, and that teardown
        must not release the claim the reconnect is negotiating with.
        """
        entry = self._pinned_ports.get(conn_id)
        if entry is not None and entry[0] == offered_at:
            del self._pinned_ports[conn_id]

    def _arm_deadline(self, conn_id: ConnId, offered_at: float) -> None:
        """Start the reaper that frees this connection's slot if it never goes live."""
        if self._config.negotiation_timeout <= 0:
            return
        self._deadlines[conn_id] = (
            offered_at,
            asyncio.create_task(self._enforce_deadline(conn_id, offered_at)),
        )

    def _cancel_deadline(self, conn_id: ConnId, offered_at: float | None = None) -> None:
        """Cancel a connection's negotiation deadline, if one is armed.

        With *offered_at*, only a deadline armed by that same offer generation is
        cancelled: a reconnect tears the superseded connection down after the new
        offer has already armed its own deadline, and that teardown must not
        carry the new deadline off — the same ordering :meth:`_drop_offer` guards
        against. ``None`` cancels unconditionally, for the superseding offer
        itself. Skips the running deadline task, so a reap that tears the
        connection down (and unwinds through here) does not cancel the very task
        driving it.
        """
        entry = self._deadlines.get(conn_id)
        if entry is None:
            return
        armed_at, task = entry
        if offered_at is not None and armed_at != offered_at:
            return
        del self._deadlines[conn_id]
        if task is not asyncio.current_task():
            task.cancel()

    async def _enforce_deadline(self, conn_id: ConnId, offered_at: float) -> None:
        """Reap a connection that has not reached a live wire in time.

        A connection whose offer answered but whose ICE never completed sits in
        ``_conns`` holding a ceiling slot, with no watchdog (that arms only on
        connect) to release it. When the deadline passes with the connection
        still not live and still the current offer for its id, it is closed and
        forgotten so the slot is genuinely tied to a live wire. The task removes
        its own ``_deadlines`` entry on every exit, so a deadline that outlived
        its offer cannot pile up under a client-supplied id.
        """
        try:
            try:
                await asyncio.sleep(self._config.negotiation_timeout)
            except asyncio.CancelledError:
                return
            # A newer offer took this id, or the wire came up: nothing to reap.
            if self._offered_at.get(conn_id) != offered_at or conn_id in self._live:
                return
            logger.warning(
                "WebRTC connection %s never reached a live wire; reaping its slot", conn_id
            )
            negotiating = self._negotiating.pop(conn_id, None)
            if negotiating is not None:
                negotiating.cancel()
            conn = self._conns.get(conn_id)
            if conn is not None:
                # close() fires on_closed → _forget, which clears the bookkeeping.
                await conn.close()
                return
            # Negotiation was still in flight or produced nothing, so no
            # connection exists to close; clear what the offer left behind.
            self._pending_ice.pop(conn_id, None)
            self._answers.pop(conn_id, None)
            self._release_pinned_port(conn_id, offered_at)
            if self._drop_offer(conn_id, offered_at):
                self._report_replaced(conn_id)
        finally:
            entry = self._deadlines.get(conn_id)
            if entry is not None and entry[1] is asyncio.current_task():
                del self._deadlines[conn_id]

    def take_answer(self, conn_id: ConnId) -> SdpAnswer | None:
        """Return and clear the negotiated answer, or ``None`` while still pending."""
        return self._answers.pop(conn_id, None)

    async def _negotiate(
        self,
        conn_id: ConnId,
        sdp_offer: SdpOffer,
        tracks: TrackMap,
        version: ProtocolVersion,
        ice_servers: tuple[IceServer, ...] | None = None,
        ice_credentials: IceCredentials | None = None,
        port_range: tuple[int, int] | None = None,
        *,
        offered_at: float,
    ) -> None:
        """Negotiate one offer into a connection and stage its answer.

        The connection is held here and only reaches the sink when its wire
        connects. The connection is registered *before* buffered ICE is replayed
        so a candidate arriving during negotiation is either buffered (the
        connection is still absent) or delivered live (it is present), never lost
        in the gap. A negotiation that fails is logged and dropped — the client's
        poll for the answer times out — rather than left as an unhandled task.

        *ice_servers*, *ice_credentials* and *port_range* override the
        corresponding configured values for this connection when given; ``None``
        uses the acceptor's configuration for each independently.
        """
        overrides: dict[str, object] = {}
        if ice_servers is not None:
            overrides["ice_servers"] = ice_servers
        if ice_credentials is not None:
            overrides["ice_credentials"] = ice_credentials
        if port_range is not None:
            overrides["port_range"] = port_range
        config = self._config if not overrides else dataclasses.replace(self._config, **overrides)
        try:
            await self._await_retiring()
            previous = self._conns.pop(conn_id, None)
            if previous is not None:
                if conn_id in self._live:
                    self._live.discard(conn_id)
                    self._replaced.add(conn_id)
                # No drain: the client this connection served is the one
                # reconnecting, and the new connection waits on this close.
                await previous.close(drain=False)

            conn, answer = await WebRTCConnection.create(
                conn_id,
                sdp_offer,
                tracks,
                config,
                version,
                peer_factory=self._peer_factory,
                video_inputs=frozenset(self._video_inputs()) if self._video_inputs else (),
            )
            conn.on_message(
                lambda payload, ver, ch: self._sink.message_received(conn_id, payload, ver, ch)
            )
            conn.on_decoded_step(
                lambda step, ver: self._sink.decoded_step_received(conn_id, step, ver)
            )
            conn.on_media(lambda track, frame: self._sink.media_received(conn_id, track, frame))
            conn.on_ping(lambda: self._sink.keepalive(conn_id))
            conn.on_client_stats(lambda batch: self._sink.client_stats_received(conn_id, batch))
            conn.on_connected(lambda: self._opened(conn_id, conn, offered_at))
            conn.on_disconnect(lambda: self._closed(conn_id, offered_at))
            conn.on_closed(lambda: self._forget(conn_id, offered_at))
            # One recorder per connection, because the peer's packet counts are
            # totals and only a difference against the previous sample is a rate.
            # It is held by the connection and released along with it.
            conn.on_stats(
                self._metrics.sampler(
                    allowed_tracks=self._track_names() if self._track_names else (),
                    outbound=[t.name for t in tracks.by_direction(TrackDirection.OUT)],
                    inbound=[t.name for t in tracks.by_direction(TrackDirection.IN)],
                ).observe
            )
            self._conns[conn_id] = conn

            for candidate in self._pending_ice.pop(conn_id, []):
                await conn.add_ice(candidate)
            self._answers[conn_id] = answer
            self._metrics.answered(since=offered_at)
            # The answer is both stashed for the client's HTTP poll (take_answer)
            # and reported up as a transport-agnostic fact, so a consumer driving
            # the runtime without polling (a director) can relay it back instead.
            self._sink.connection_answered(conn_id, {"type": answer.type, "sdp": answer.sdp})
        except asyncio.CancelledError:
            # A superseding offer cancelled this one. The client is no longer
            # waiting on it, so it is neither an answer nor a failure.
            raise
        except Exception:
            self._metrics.negotiation_failed(since=offered_at)
            # No connection was built, so nothing else will ever reap this id;
            # its deadline has nothing left to guard either.
            current = self._drop_offer(conn_id, offered_at)
            self._cancel_deadline(conn_id, offered_at)
            self._release_pinned_port(conn_id, offered_at)
            logger.exception("WebRTC negotiation failed for connection %s", conn_id)
            if current:
                self._report_replaced(conn_id)
        finally:
            # Only clear our own entry: a superseding offer may have already
            # installed a newer task under this id.
            if self._negotiating.get(conn_id) is asyncio.current_task():
                self._negotiating.pop(conn_id, None)

    async def add_ice(self, conn_id: ConnId, candidate: IceCandidate) -> None:
        """Forward a trickle-ICE candidate to its connection, buffering if early.

        A candidate for a connection whose offer has not yet been negotiated is
        held and replayed when the offer arrives, rather than dropped. The buffer
        is bounded per connection and across connections; a candidate past either
        bound is dropped, so candidates for ids that never offer cannot grow it
        without limit.
        """
        conn = self._conns.get(conn_id)
        if conn is None:
            self._buffer_early_ice(conn_id, candidate)
            return
        await conn.add_ice(candidate)

    def _buffer_early_ice(self, conn_id: ConnId, candidate: IceCandidate) -> None:
        """Hold a pre-offer candidate within the buffer's bounds.

        A new connection at the across-connections bound evicts the oldest
        pre-offer entry rather than refusing the new one, so a flood of ids that
        never offer cannot permanently occupy the buffer and starve a later
        client's candidates. Within one connection the per-connection bound drops
        the excess.
        """
        pending = self._pending_ice.get(conn_id)
        if pending is None:
            if len(self._pending_ice) >= _MAX_PENDING_ICE_CONNS:
                oldest = next(iter(self._pending_ice))
                del self._pending_ice[oldest]
            pending = self._pending_ice[conn_id] = []
        if len(pending) >= _MAX_PENDING_ICE_PER_CONN:
            return
        pending.append(candidate)

    def _opened(self, conn_id: ConnId, conn: WebRTCConnection, offered_at: float) -> None:
        """Announce a connection upward once its wire is live.

        *offered_at* is the generation of the offer that built this connection,
        so opening cancels only its own deadline and drops only its own offer
        timestamp — a reconnect already waiting on this id keeps both.
        """
        self._cancel_deadline(conn_id, offered_at)
        self._drop_offer(conn_id, offered_at)
        self._metrics.connected(since=offered_at)
        self._live.add(conn_id)
        self._replaced.discard(conn_id)
        self._sink.connection_opened(conn)

    def _closed(self, conn_id: ConnId, offered_at: float) -> None:
        """Drop a connection, reporting the loss only if the sink holds it open.

        A connection lost before it ever connected is reaped here and never
        reaches the sink — the session must not advance for an offer that never
        completed. The exception is one that was replacing a live wire: the
        sink still holds that connection open, so its loss is reported.
        """
        self._cancel_deadline(conn_id, offered_at)
        self._conns.pop(conn_id, None)
        self._pending_ice.pop(conn_id, None)
        self._answers.pop(conn_id, None)
        current = self._drop_offer(conn_id, offered_at)
        self._release_pinned_port(conn_id, offered_at)
        if conn_id in self._live:
            self._live.discard(conn_id)
            self._sink.connection_closed(conn_id)
        elif current:
            self._report_replaced(conn_id)

    def _forget(self, conn_id: ConnId, offered_at: float) -> None:
        """Drop a connection torn down on command, without reporting that close upward.

        The mirror of :meth:`_closed` for a commanded close (session teardown):
        the connection's owner already drove the close and knows it is gone, so
        the acceptor clears its own bookkeeping but does not notify the sink.
        Without this the acceptor would hold a dead connection for the life of
        the process, since a commanded close is silent.

        The negotiation deadline also closes on command. When the connection it
        reaps was replacing a live wire, the sink still holds that connection
        open and is told it closed.
        """
        self._cancel_deadline(conn_id, offered_at)
        self._conns.pop(conn_id, None)
        self._pending_ice.pop(conn_id, None)
        self._answers.pop(conn_id, None)
        current = self._drop_offer(conn_id, offered_at)
        self._release_pinned_port(conn_id, offered_at)
        self._live.discard(conn_id)
        if current:
            self._report_replaced(conn_id)

    def _report_replaced(self, conn_id: ConnId) -> None:
        """Report a connection closed when the wire replacing its own never opened.

        Called when the latest offer on the id ends without a live wire. Does
        nothing when that offer was not replacing one, since the sink never
        heard of the connection.
        """
        if conn_id not in self._replaced:
            return
        self._replaced.discard(conn_id)
        logger.warning(
            "the new wire of WebRTC connection %s never opened; reporting the connection closed",
            conn_id,
        )
        self._sink.connection_closed(conn_id)

    def _drop_offer(self, conn_id: ConnId, offered_at: float) -> bool:
        """Forget when an offer arrived, unless a newer offer replaced it.

        A reconnect installs its timestamp and then tears the old connection
        down, so the old connection's own teardown runs while the new offer is
        already waiting. Dropping by id alone would take the new offer's
        timestamp with it and leave the reconnect unmeasured.

        Returns:
            Whether the offer was still waiting, and the latest on its id.
        """
        if self._offered_at.get(conn_id) != offered_at:
            return False
        del self._offered_at[conn_id]
        self._offer_epochs.pop(conn_id, None)
        return True
