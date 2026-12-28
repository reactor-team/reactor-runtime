"""Time how long a session took to reach each of its first events.

Every time is in milliseconds from the start of the session. A connection's
reading carries its own: ``time_to_connection_ms`` (its wire connected),
``time_to_first_command_ms`` (its first command arrived),
``time_to_first_input_frame_ms`` (its first media frame reached the model's
input) and ``time_to_first_media_ms`` (it was handed the model's first media).
It also carries the session's ``time_to_first_step_ms`` (the model's first
step finished) and ``first_step_ms`` (how long that step ran), the same on
each connection.

An event that has not happened is absent. Once it has, every later reading
repeats its time, so a reader that misses a reading still learns it, and takes
one value per connection instead of adding them up.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import replace

from reactor_runtime.core import ConnId, TransportReading

CONNECTION = "time_to_connection_ms"
FIRST_COMMAND = "time_to_first_command_ms"
FIRST_INPUT_FRAME = "time_to_first_input_frame_ms"
FIRST_MEDIA = "time_to_first_media_ms"
FIRST_STEP = "time_to_first_step_ms"
FIRST_STEP_LENGTH = "first_step_ms"


class FirstTimes:
    """When a session, and each connection in it, reached its first events.

    Events come from the transports' threads, the model's and the runtime's
    loop, so every access holds a lock. :meth:`reset` starts a new session, and
    :meth:`forget` lets go of a connection that closed.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Read the time from *clock*, in seconds."""
        self._clock = clock
        self._lock = threading.Lock()
        self._started = clock()
        self._session: dict[str, float] = {}
        self._connections: dict[ConnId, dict[str, float]] = {}

    def reset(self) -> None:
        """Start a session now, with nothing reached."""
        with self._lock:
            self._started = self._clock()
            self._session.clear()
            self._connections.clear()

    def connected(self, conn_id: ConnId) -> None:
        """Record that *conn_id*'s wire connected. A new wire on a known id starts over."""
        with self._lock:
            self._connections[conn_id] = {CONNECTION: self._since_start(self._clock())}

    def forget(self, conn_id: ConnId) -> None:
        """Drop the times of *conn_id*, which closed."""
        with self._lock:
            self._connections.pop(conn_id, None)

    def reached(self, conn_id: ConnId, event: str, at: float | None = None) -> None:
        """Record that *conn_id* reached *event*, unless it already has.

        Args:
            conn_id: The connection. One that is not connected is ignored.
            event: The name the time is reported under.
            at: When it happened, by the clock of this object; now if ``None``.
        """
        with self._lock:
            times = self._connections.get(conn_id)
            if times is not None and event not in times:
                times[event] = self._since_start(self._clock() if at is None else at)

    def step_finished(self, elapsed: float | None) -> None:
        """Record that a step finished, unless one already has.

        Args:
            elapsed: How long the step ran, in seconds, when it was measured.
        """
        with self._lock:
            if FIRST_STEP in self._session:
                return
            self._session[FIRST_STEP] = self._since_start(self._clock())
            if elapsed is not None and math.isfinite(elapsed):
                self._session[FIRST_STEP_LENGTH] = elapsed * 1000.0

    def merge(
        self, readings: Iterable[tuple[ConnId, TransportReading]]
    ) -> list[tuple[ConnId, TransportReading]]:
        """Return *readings* with each connection's times among its metrics."""
        with self._lock:
            return [
                (
                    cid,
                    replace(
                        reading,
                        metrics={
                            **reading.metrics,
                            **self._session,
                            **self._connections.get(cid, {}),
                        },
                    ),
                )
                for cid, reading in readings
            ]

    def _since_start(self, at: float) -> float:
        # An event can be stamped just before the reset that starts its session.
        return max(0.0, (at - self._started) * 1000.0)
