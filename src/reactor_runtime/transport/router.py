"""The transport-router base and the session-control surface it binds to.

A :class:`TransportRouter` is a connection-type endpoint group: it mounts the
HTTP routes for one transport onto the shared application and owns that
transport's acceptor (or plays the acceptor role itself when there is no
handshake). Adding a transport is adding a router; nothing else in the runtime
changes.

Every router funnels into the same two runner entry points regardless of how it
negotiated — ``connection_opened`` to register a live connection and the
:class:`~reactor_runtime.core.transport.ConnectionSink` callbacks wired onto
each connection — so several transports can share one session. That neutral
session-facing surface is :class:`SessionControl`; the runner satisfies it by
shape, and signalling never crosses it.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, ClassVar, Protocol, runtime_checkable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from reactor_runtime.core import ConnectionSink, ConnId, Health, LiveKitConfig, SessionState
from reactor_runtime.log import get_logger

logger = get_logger(__name__)


class ErrorDetail(BaseModel):
    """The body every rejected request carries: a human-readable motive.

    The one error shape of the HTTP surface — the fixed route groups and the
    transport route groups alike declare their non-2xx responses with it, so a
    client generating types from the published contract sees the same
    ``{"detail": ...}`` body everywhere.
    """

    detail: str


# RFC 8445 §15.4: ice-char = ALPHA / DIGIT / "+" / "/". Anchored, so a value
# is rejected for containing anything else rather than for merely starting with
# something valid.
_ICE_CHAR = r"^[A-Za-z0-9+/]+$"


class IceCredentialsEntry(BaseModel):
    """The ICE credentials a connection uses in its local descriptions.

    The constraints are RFC 8445 §15.4: both values are ``ice-char``
    (ALPHA / DIGIT / "+" / "/"), a ufrag is 4..256 of them and a password
    22..256.

    They are enforced here rather than left to the media engine because of where
    each failure surfaces. The routes that take them answer 202 and set the
    connection up in the background, so a malformed value rejected downstream
    reaches the caller only as a poll that times out or fails, with the reason in
    the runtime's logs. Checked here it is a 422 naming the field.
    """

    ufrag: str = Field(min_length=4, max_length=256, pattern=_ICE_CHAR)
    pwd: str = Field(min_length=22, max_length=256, pattern=_ICE_CHAR)


UdpPort = Annotated[int, Field(ge=1, le=65535)]
"""A UDP port a caller pins. Zero is excluded: it asks the kernel for an
ephemeral port, which is the one thing a caller pinning a port cannot mean."""


class TurnCredentials(BaseModel):
    """TURN authentication for an ICE server; absent on a plain STUN server.

    A credential: a transport never logs or journals it, and a refused request
    does not repeat it.
    """

    username: str
    password: str


class IceServerEntry(BaseModel):
    """One STUN/TURN server a connection gathers its ICE candidates against.

    The wire shape every transport's routes take ICE servers in:
    ``{uris, credentials: {username, password}}``, with ``credentials`` absent
    for a STUN server.
    """

    uris: list[str]
    credentials: TurnCredentials | None = None


class SessionNotRunningError(RuntimeError):
    """Raised by :meth:`SessionControl.require_session_running` when no session is live.

    A neutral signal a router translates into a client-facing rejection. It
    carries no transport detail so the session-control surface stays free of any
    one transport's wire vocabulary.
    """


class UnknownSessionError(RuntimeError):
    """Raised by :meth:`SessionControl.require_session_running` for a wrong session id.

    A request addressed a session id the runtime does not host. Distinct from
    :class:`SessionNotRunningError` — the session-control surface is live but the
    addressed id is not its own — so a router can map it to a not-found rather
    than a not-running rejection.
    """


class TooManyConnectionsError(RuntimeError):
    """Raised when a new connection would exceed the session's concurrent limit.

    The acceptor holds one media peer per live connection, so an unbounded
    number of offers is an unbounded number of native peers. A fresh connection
    offered past the configured ceiling is refused rather than negotiated; a
    re-offer on an already-known connection is a reconnect and is always
    admitted. A router maps this to a transient rejection so a client can retry
    once a slot frees.

    Attributes:
        limit: The concurrent-connection ceiling that was reached.
    """

    def __init__(self, limit: int) -> None:
        """Record the ceiling the offer was refused against."""
        self.limit = limit
        super().__init__(f"connection limit reached ({limit})")


class ConnectionsExhaustedError(RuntimeError):
    """Raised when the session's connection-id space is used up.

    Ids are minted within a bounded per-session range and never reused within
    the session, so a session that mints its whole allowance can mint no more.
    Surfacing this rather than looping keeps id allocation from spinning the
    event loop when the space is full.
    """


# Connection ids. Every connection of a session, through any transport, takes
# its id from one space, 1001 to 9999. An id has one of two sources:
#
# - The caller chooses it: the id a WebRTC offer is made on, or the
#   ``connection_id`` of a room connection. Any free id from 1002 to 9999 is
#   valid, and 1001 stays offerable for legacy single-connection callers.
# - The runtime mints it, for a connection it opens with no caller's choice:
#   each room participant, a room connection opened without an id, and a
#   connection registered through the WebRTC routes.
#
# The two sources keep to separate ranges. The runtime mints only from 5000 to
# 9999, and a caller that mints ids of its own keeps to 1002 to 4999. Two
# minters then never draw the same id, even before either has seen the other's
# connection. The split is by source, not by transport: one transport takes
# ids from both, because a room connection's id can come from its caller while
# its participants' ids come from the runtime.
#
# The claim rule works on top of the split: the first transport to use an id
# holds it for the session, and another transport's use of it is refused
# (:class:`ConnectionIdClaimedError`). That stops one transport from replacing
# another's connection; the split stops two minters from colliding at all.

OFFERED_CONN_ID_MIN = 1001
"""The lowest connection id a client may offer on: ``1001``, kept for legacy
single-connection callers."""

CHOSEN_CONN_ID_MIN = 1002
"""The lowest connection id a caller may choose for a connection the runtime
would otherwise mint, such as a room connection's ``connection_id``."""

MINTED_CONN_ID_MIN = 5000
"""The lowest connection id the runtime mints itself. Ids below it are left to
callers that mint their own."""

CONN_ID_MAX = 9999
"""The highest connection id a caller may offer on or choose, and the runtime mints."""


class ConnectionIdClaimedError(RuntimeError):
    """Raised when a transport uses a connection id another transport has claimed.

    Every transport of a session takes its connection ids from one space, and
    the first transport to use an id holds it for the rest of the session. A
    router maps this to a conflict, so a caller that chose the id itself picks
    another one.

    Attributes:
        conn_id: The id that is held by another transport.
    """

    def __init__(self, conn_id: ConnId) -> None:
        """Record the id that is held by another transport."""
        self.conn_id = conn_id
        super().__init__(f"connection {conn_id} belongs to another transport")


class SessionTransitionError(RuntimeError):
    """Raised when a session start or stop is rejected from the current state.

    The session is opened only from ``READY`` and stopped only from a running
    state; a request that does not fit is rejected without changing state. This
    carries the attempted *action* and the :class:`SessionState` the session is
    in, so a router can map the rejection to a precise client response — the
    motive is explicit rather than a silent no-op idempotent success.

    Attributes:
        action: The control verb that was rejected (``"start"`` or ``"stop"``).
        state: The state the session was in when the transition was rejected.
    """

    def __init__(self, action: str, state: SessionState) -> None:
        """Record the rejected action and the state it was rejected from."""
        self.action = action
        self.state = state
        super().__init__(f"cannot {action} session from state {state.name.lower()}")


@runtime_checkable
class SessionControl(ConnectionSink, Protocol):
    """The session-facing surface a router drives, beyond the upward sink.

    Composes the upward :class:`~reactor_runtime.core.transport.ConnectionSink`
    with the few session-control operations a router needs to admit a
    connection: guarding that a session is live, minting and claiming
    connection ids centrally so transports cannot collide, and reporting the model's declared
    track manifest for connection setup. The runner implements it; a router only
    ever holds it as this shape.
    """

    def require_session_running(self, sid: str) -> None:
        """Admit a request only against the live session.

        Raise :class:`SessionNotRunningError` unless a session is live, and
        :class:`UnknownSessionError` when *sid* is not the id the runtime hosts.

        Args:
            sid: The session id the request addressed.
        """

    def new_conn_id(self, transport: str) -> ConnId:
        """Mint a fresh connection id, unique within the session, and claim it for *transport*.

        For a connection no caller chose an id for. The id comes from the
        runtime's own range, :data:`MINTED_CONN_ID_MIN` to :data:`CONN_ID_MAX`
        (see the connection id notes at the top of this module).

        Raises:
            ConnectionsExhaustedError: If the session's id space is used up.
        """

    def claim_conn_id(self, conn_id: ConnId, transport: str) -> bool:
        """Claim *conn_id* for *transport*, the first time the transport uses it.

        For an id the transport did not mint itself, such as one a client
        chose and offered, from anywhere in the session's id space. An id
        stays with the transport that claimed it first until the session
        ends, so claiming an id the same transport already holds is accepted.

        Returns:
            Whether the claim is new, so a transport that then refuses the
            connection knows to :meth:`release_conn_id` it.

        Raises:
            ConnectionIdClaimedError: If another transport holds *conn_id*.
        """

    def release_conn_id(self, conn_id: ConnId, transport: str) -> None:
        """Release a new claim on *conn_id* whose connection *transport* refused.

        So a refused offer does not hold its id for the rest of the session.
        An id another transport holds is left alone.
        """

    def connection_failed(self, conn_id: ConnId, transport: str, reason: str) -> None:
        """Report that a connection the transport was opening will not open.

        For a connection the transport opens in the background, after the
        request that asked for it has been answered, so the failure still
        reaches the session's journal: an ``error`` entry with *reason*, the
        connection's id, and the transport. *reason* is read by clients of the
        journal, so it names the cause and never a credential.

        Call it while the transport still holds the id's claim, before any
        :meth:`release_conn_id`: a failure from a transport that does not hold
        the id is taken for one of an earlier session, and is not journalled.
        """

    def livekit_config(self) -> LiveKitConfig:
        """Return how a LiveKit room reaches the model.

        The manifest's ``runtime.livekit`` block laid over the one the model
        class brings, resolved once the model class is imported, before the
        session can run.
        """

    def session_epoch(self) -> int:
        """Return a number that changes each time a session starts.

        Everything admitted while one session runs shares its number, so a
        transport holding a connection across requests can tell whether it
        belongs to the live session or to one that has ended.
        """

    def offer_admitted(self, conn_id: ConnId) -> None:
        """Stamp an admitted connection offer with the live session.

        Called as a transport accepts an offer, before negotiation begins. The
        runner uses the stamp to refuse the wire if it only reaches its
        connected state once a later session is running.
        """

    def track_map(self) -> Mapping[str, Any]:
        """Return the model's declared track manifest for connection setup."""


def add_session_error_handlers(app: FastAPI) -> None:
    """Render the session-control errors a router's routes raise as client responses.

    The shared mapping every transport's route group answers with: no session
    running is a 400, a session id the runtime does not host is a 404, and an
    exhausted id space or connection ceiling is a 503 a client retries. Each
    router installs it when it mounts; installing it again is harmless.
    """

    async def _session_not_running(request: Request, exc: Exception) -> Response:
        return JSONResponse(status_code=400, content={"detail": "No session running"})

    async def _unknown_session(request: Request, exc: Exception) -> Response:
        return JSONResponse(status_code=404, content={"detail": "Unknown session"})

    async def _connections_exhausted(request: Request, exc: Exception) -> Response:
        return JSONResponse(status_code=503, content={"detail": "No connection ids left"})

    async def _too_many_connections(request: Request, exc: Exception) -> Response:
        return JSONResponse(status_code=503, content={"detail": "Connection limit reached"})

    app.add_exception_handler(SessionNotRunningError, _session_not_running)
    app.add_exception_handler(UnknownSessionError, _unknown_session)
    app.add_exception_handler(ConnectionsExhaustedError, _connections_exhausted)
    app.add_exception_handler(TooManyConnectionsError, _too_many_connections)


class TransportRouter(ABC):
    """Mount one transport's routes onto the shared application.

    Constructed ahead of serving and handed the application and the runner once.
    A concrete router adds its route group, owns its acceptor (or accepts
    connections inline), and references the runner only as the
    :class:`SessionControl` surface — never reaching into transport internals.

    Attributes:
        protocol: The transport's name, such as ``webrtc``. A router that
            claims connection ids claims them under this name, and the session
            descriptor lists it among the transports the runtime serves.
            ``None`` for a router that names no transport.
        version: The version of the transport the router serves, listed
            beside its name. A router that names no version is served but not
            listed.
    """

    protocol: ClassVar[str | None] = None
    version: ClassVar[str | None] = None

    @abstractmethod
    def mount(self, app: FastAPI, runner: SessionControl) -> None:
        """Register this transport's routes against *app*, bound to *runner*."""

    async def settle(self) -> None:
        """Wait for the work this transport's closed connections left running.

        A connection's close may stop waiting on work it must not cut short,
        such as leaving a room that is slow to answer, and leave it running.
        The process awaits this once at shutdown, after the session has torn
        down, so that work ends before the event loop does; the wait is
        bounded and cancelled at the bound, and must cancel nothing itself.
        A router with no such work returns at once.
        """
        return

    def health(self) -> Health:
        """Report whether the transport is releasing what its connections held.

        Aggregated into the process's ``/health``. Healthy unless the router
        overrides it.
        """
        return Health.healthy()


class Transports:
    """The transports as one service component, released after the runner.

    Its stop awaits every router's :meth:`TransportRouter.settle`, at most
    *settle_timeout* seconds in all, and its health aggregates theirs. The
    service stops components in the reverse of their dependencies, so the
    assembly adds it to the runner's ``depends_on``: that orders the stop
    after the runner has torn the session down and closed its connections,
    and adds nothing the runner uses.

    Args:
        routers: The transports the runtime serves.
        settle_timeout: Seconds the stop waits for the routers to settle; past
            it, the stop logs and returns, and what still runs is cancelled
            when the event loop ends.
    """

    name = "transports"
    depends_on: tuple[str, ...] = ()

    def __init__(self, routers: Sequence[TransportRouter], *, settle_timeout: float) -> None:
        self._routers = list(routers)
        self._settle_timeout = settle_timeout

    async def start(self) -> None:
        """Nothing to start: the routers are mounted with the HTTP app."""

    async def drain(self) -> None:
        """Nothing to drain: the runner's drain ends the session and its connections."""

    async def stop(self) -> None:
        """Wait for every router to settle, bounded by *settle_timeout*."""
        settling = [asyncio.create_task(router.settle()) for router in self._routers]
        if not settling:
            return
        _, pending = await asyncio.wait(settling, timeout=self._settle_timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending)
            logger.warning(
                "transport work still running at shutdown; the event loop's end cancels it",
                timeout_s=self._settle_timeout,
            )

    def health(self) -> Health:
        """Aggregate the routers' health."""
        return Health.aggregate(router.health() for router in self._routers)
