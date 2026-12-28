"""Session vocabulary.

The session lifecycle as enums plus the immutable record of one move between
states. No transition table lives here — the legal edges and their validation
are the session state machine's job in a later flow. This module only names the
states and events and gives a transition its derived session-boundary
properties.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class SessionState(Enum):
    """The lifecycle states one session moves through.

    States:
        CREATED: The process is up but the model has not finished loading.
        READY: The model is loaded and idle, waiting to be told to open a
            session.
        WAITING: A session is open but no connection has reached it yet.
        STREAMING: At least one connection has reached its wire-connected state
            — for WebRTC, the peer connection is ``CONNECTED`` (ICE and DTLS
            established). This is the occupancy signal; it does not assert that a
            data channel is open or that media is flowing.
        ORPHANED: The session was streaming and every connection has since left;
            it awaits a reconnection or the orphan timeout.
        CLOSING: The session is tearing its connections down and unwinding back
            to ``READY`` once cleanup completes.
        TERMINATED: The process is finished — the model failed to load, its run
            loop crashed, or it was evicted — and will not serve again.
    """

    CREATED = auto()
    READY = auto()
    WAITING = auto()
    STREAMING = auto()
    ORPHANED = auto()
    CLOSING = auto()
    TERMINATED = auto()


class SessionEvent(Enum):
    """The events that drive moves between session states.

    Session occupancy — the moves between ``WAITING``/``ORPHANED`` and
    ``STREAMING`` — is not its own event. It is derived by the state machine
    from the per-connection ``CONNECTION_OPENED`` / ``CONNECTION_CLOSED`` facts,
    which it counts: the first connection to arrive carries the session into
    ``STREAMING`` and the last to leave carries it to ``ORPHANED``, while every
    connection in between rides as a self-loop.

    ``CONNECTION_ANSWERED`` records that a transport produced its negotiation
    answer for one connection, before that connection's wire is live. It is a
    pure self-loop in every state: it changes no state and, unlike the
    open/close facts, leaves the live-connection count untouched. An answer is
    always journalled, whatever state the session is in when it arrives. It
    carries the connection id (and the opaque answer) so the move journals
    everything a consumer needs.

    ``EVICTION`` records that the model will not serve again — it was evicted
    while idle or its run loop crashed. It is terminal from any live state,
    moving the session straight to ``TERMINATED`` rather than unwinding through
    ``CLOSING``, and carries an :class:`~reactor_runtime.core.model.EndReason`
    in ``detail.reason`` (and, for a crash, the error in ``detail.error``) so a
    consumer learns why. A crash, raised out of the model's loop or passed to
    its ``crash()``, whose exception is a
    :class:`~reactor_runtime.model_server.ModelServerLost`, wraps one in its
    ``__cause__`` or ``__context__`` chain (a context the error suppressed with
    ``raise ... from None`` is not followed), or holds one in an exception group
    also carries ``detail.cause`` set to
    :attr:`~reactor_runtime.core.model.EvictionCause.MODEL_SERVER_LOST`
    (``model_server_lost``): the session lost its model server, and the model
    did not fail on its own. The runtime sets it from the exception's type,
    never its message, and leaves it out for
    :class:`~reactor_runtime.model_server.ClientClosed` and for every other
    crash.

    ``INITIALIZATION_FAIL`` records that the model did not come up: its class
    did not import, its LiveKit block (the manifest's over the class's) does not match it,
    or building, loading or starting it raised. It moves ``CREATED`` to
    ``TERMINATED`` and carries the exception's message in ``detail.error`` (its
    ``repr`` when the message is empty); the traceback stays in the log.

    Either event's ``detail.error`` is at most 4096 characters long. A longer
    message is cut to fit and ends with ``… (truncated)``; the whole message
    stays in the log.

    ``INITIALIZING`` records that the runtime is still loading its weights. It is
    a self-loop legal only in ``CREATED``, emitted once at boot before the load
    blocks, so a consumer replaying the journal observes the loading phase — the
    one phase otherwise silent, since the runner emits nothing until it leaves
    ``CREATED`` on ``INITIALIZATION_SUCCESS``.

    ``ARTIFACT_SUBMITTED``, ``CHUNK_READY``, ``CLIP_READY``, ``COMMAND``,
    ``ERROR``, ``METRIC``, ``STEP_COMPLETED``, and ``STEP_RESULT_READY`` are the
    journal-only events
    (:data:`JOURNAL_EVENTS`): facts recorded for an external consumer rather
    than moves of the lifecycle. Each is a pure
    self-loop legal in **every** state — a journal fact must never be silently
    dropped by the transition table (the final ``CHUNK_READY`` fires during
    ``CLOSING``; an ``ERROR`` can fire while ``ORPHANED``) — that changes no
    state, runs no side effect, and leaves the live-connection count untouched.
    Its payload rides the transition's ``detail``.
    """

    INITIALIZATION_SUCCESS = auto()
    INITIALIZATION_FAIL = auto()
    INITIALIZING = auto()
    START_SESSION = auto()
    STOP_SESSION = auto()
    TIMEOUT = auto()
    CONNECTION_OPENED = auto()
    CONNECTION_CLOSED = auto()
    CONNECTION_ANSWERED = auto()
    CLEANUP_COMPLETE = auto()
    EVICTION = auto()
    ARTIFACT_SUBMITTED = auto()
    CHUNK_READY = auto()
    CLIP_READY = auto()
    COMMAND = auto()
    ERROR = auto()
    METRIC = auto()
    STEP_COMPLETED = auto()
    STEP_RESULT_READY = auto()


JOURNAL_EVENTS: frozenset[SessionEvent] = frozenset(
    {
        SessionEvent.ARTIFACT_SUBMITTED,
        SessionEvent.CHUNK_READY,
        SessionEvent.CLIP_READY,
        SessionEvent.COMMAND,
        SessionEvent.ERROR,
        SessionEvent.METRIC,
        SessionEvent.STEP_COMPLETED,
        SessionEvent.STEP_RESULT_READY,
    }
)
"""The journal-only events: pure self-loops in every state, payload in ``detail``."""


def _now_ms() -> int:
    """Return the current Unix epoch time in milliseconds."""
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Transition:
    """One move between session states, recorded after the move is applied.

    Attributes:
        event: The event that caused the move.
        from_state: The state left behind.
        to_state: The state now current.
        detail: Out-of-band context for the move (e.g. a connection id or an
            end reason), keyed by name.
        ts_ms: When the move was applied, as Unix epoch milliseconds. Stamped
            at construction, the moment the state machine records the move.
    """

    event: SessionEvent
    from_state: SessionState
    to_state: SessionState
    detail: Mapping[str, Any] = field(default_factory=dict)
    ts_ms: int = field(default_factory=_now_ms)

    @property
    def is_session_start(self) -> bool:
        """Whether this move opens a session (``READY`` to ``WAITING``).

        The real session boundary, distinct from a per-connection open: it fires
        once when the session begins, not for every client that later joins.
        """
        return self.from_state is SessionState.READY and self.to_state is SessionState.WAITING

    @property
    def is_session_end(self) -> bool:
        """Whether this move closes a session (``CLOSING`` to ``READY``).

        The real close, reached once cleanup completes — typically a grace
        period after the last client disconnects — rather than the first
        disconnect.
        """
        return self.from_state is SessionState.CLOSING and self.to_state is SessionState.READY
