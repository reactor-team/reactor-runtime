"""What the robot reports once it has played a chunk: the ``executed`` message.

A robot that plays the rows of an ``actions`` chunk reports how many it played
with the built-in ``executed`` command::

    {"type": "executed", "data": {"step": 12, "rows": 8}}

``step`` is the step of the ``actions`` message whose chunk it played, and
``rows`` how many of that chunk's rows it played, from the first. Only a role
that steps, ``robot`` by default, may send it: the robot is the one playing the
chunk, so a report from any other role is refused with ``command_not_allowed``
and logged, and counts for nothing. With the
class's ``trigger`` set to ``"executed"``, the policy loop waits for that report
before it takes its next observation; with ``"tick"`` it never waits. Either
way, the rows reported reach the next observation as
:attr:`~reactor_runtime.apps.robot.Observation.executed_rows`, and the next
saved step result keeps them with the step they were for. A stepped session's
steps are never waited for, but a report on the newest stepped chunk reaches
the next stepped observation the same way.

A robot that never reports would hold an ``"executed"`` loop forever. The
class's ``executed_timeout_ms`` bounds the wait: once that long has passed
since the chunk was sent, the loop goes on, the next observation's
``executed_rows`` is ``None``, a report for that chunk arriving later is
ignored, and ``robot_status`` counts the miss as ``executed_timeouts``.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Literal

EXECUTED = "executed"
"""The built-in command a robot reports the rows it played of a chunk with."""

INVALID_EXECUTED = "invalid_executed"
"""The error code an ``executed`` message is refused with when it is malformed."""

Trigger = Literal["tick", "executed"]
"""What starts a step of the policy loop: the loop's own pace, or the robot's report."""

TRIGGERS: tuple[Trigger, ...] = ("tick", "executed")
"""The values the ``trigger`` setting takes."""


def check_executed_timeout(owner: str, timeout_ms: Any) -> None:
    """Check a class's ``executed_timeout_ms`` setting.

    Args:
        owner: The class's name, for the error.
        timeout_ms: The setting's value.

    Raises:
        TypeError: *timeout_ms* is neither ``None`` nor a finite number of
            milliseconds above 0.
    """
    if timeout_ms is None:
        return
    if (
        isinstance(timeout_ms, bool)
        or not isinstance(timeout_ms, int | float)
        or not math.isfinite(timeout_ms)
        or timeout_ms <= 0
    ):
        raise TypeError(
            f"{owner}.executed_timeout_ms must be None or a finite number of milliseconds "
            f"above 0, got {timeout_ms!r}"
        )


class ExecutedError(ValueError):
    """An ``executed`` message that is malformed, with the reason for the client."""


def parse_executed(step: Any, rows: Any) -> tuple[int, int]:
    """Check the fields of an ``executed`` message and return them as integers.

    An integral float is taken as an integer, since the wire has no integer
    type.

    Args:
        step: The ``step`` field as it arrived, ``None`` when it is missing.
        rows: The ``rows`` field as it arrived, ``None`` when it is missing.

    Returns:
        The step and the rows played.

    Raises:
        ExecutedError: Either field is missing, not an integer, or negative.
    """
    return _count("step", step, "the step of the actions played"), _count(
        "rows", rows, "how many rows of the chunk were played"
    )


def _count(name: str, value: Any, meaning: str) -> int:
    """Return *value* as an ``int`` of at least 0, or raise :class:`ExecutedError`."""
    if value is None:
        raise ExecutedError(f"executed needs {name}, {meaning}")
    # is_integer() is false for inf and nan, so only a finite value is narrowed.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExecutedError(f"executed {name} must be an integer, got {value!r}")
    if value < 0:
        raise ExecutedError(f"executed {name} must be zero or more, got {value}")
    return value


class ExecutedReports:
    """The robot's reports of the chunks it played, and the step the policy loop waits on.

    The policy loop notes each chunk it sends with :meth:`sent`. A report
    counts only for the newest chunk sent: one for an older step, or for a
    step not sent, is ignored. The rows of a report that counts are held for
    the next observation, which takes them, with the step they were for, with
    :meth:`take`.

    With a timeout, a wait not ended by a report within it ends when
    :meth:`expire` is called past its deadline; that chunk's report no longer
    counts.

    Not thread-safe: it lives on the model's event loop and is touched only
    there.

    Args:
        timeout_s: How long, in seconds on the runtime's monotonic clock, a
            wait lasts at most from :meth:`sent`. ``None``, the default,
            waits until the report comes or the wait is dropped.
    """

    def __init__(self, timeout_s: float | None = None) -> None:
        """Create the reports of a session that has sent no chunk."""
        self._timeout_s = timeout_s
        self._sent: int | None = None
        self._awaiting: int | None = None
        self._deadline: float | None = None
        self._rows: int | None = None
        self._rows_step: int | None = None
        # Set exactly while no report is awaited, so a reset wakes every waiter.
        self._reported = asyncio.Event()
        self._reported.set()

    @property
    def awaiting(self) -> int | None:
        """The step whose report the policy loop waits for, or ``None`` when it does not wait."""
        return self._awaiting

    def sent(self, step: int, *, wait: bool, now: float | None = None) -> None:
        """Note that the chunk of *step* went to the robot, dropping rows not taken yet.

        Args:
            step: The step of the ``actions`` message sent.
            wait: Whether the policy loop waits for this chunk's report.
            now: The runtime's monotonic clock in seconds when it was sent;
                read from :func:`time.monotonic` when ``None``.
        """
        self._sent = step
        self._rows = None
        self._awaiting = step if wait else None
        self._deadline = None
        if wait:
            self._reported.clear()
            if self._timeout_s is not None:
                self._deadline = (time.monotonic() if now is None else now) + self._timeout_s
        else:
            self._reported.set()

    def remaining(self, now: float | None = None) -> float | None:
        """Return the seconds left before the wait times out, at least 0.

        ``None`` when no report is awaited or the wait has no timeout.
        """
        if self._awaiting is None or self._deadline is None:
            return None
        return max(0.0, self._deadline - (time.monotonic() if now is None else now))

    def expire(self, now: float | None = None) -> int | None:
        """End the wait if its deadline has passed, and return the step it was for.

        The chunk's report no longer counts once its wait has timed out, so
        the next observation's rows stay ``None``.

        Args:
            now: The runtime's monotonic clock in seconds; read from
                :func:`time.monotonic` when ``None``.

        Returns:
            The step whose wait timed out, or ``None`` when no report is
            awaited, the wait has no timeout, or its deadline has not passed.
        """
        remaining = self.remaining(now)
        if remaining is None or remaining > 0:
            return None
        step = self._awaiting
        self._sent = None
        self._awaiting = None
        self._deadline = None
        self._rows = None
        self._reported.set()
        return step

    def report(self, step: int, rows: int, now: float | None = None) -> bool:
        """Take the robot's report that it played *rows* rows of *step*'s chunk.

        A report for an awaited chunk that comes at or past the wait's deadline
        does not count, whether or not :meth:`expire` has run yet: the wait is
        left for :meth:`expire` to end as timed out.

        Args:
            step: The step of the chunk played.
            rows: How many of its rows were played.
            now: The runtime's monotonic clock in seconds; read from
                :func:`time.monotonic` when ``None``.

        Returns:
            Whether the report counts: it is for the newest chunk sent, and
            within its wait's deadline when it is awaited. A report that counts
            ends the wait for that chunk.
        """
        if step != self._sent:
            return False
        if self._awaiting == step and self.remaining(now) == 0:
            return False
        self._rows = rows
        self._rows_step = step
        if self._awaiting == step:
            self._awaiting = None
            self._deadline = None
            self._reported.set()
        return True

    def take(self) -> tuple[int, int] | None:
        """Return the step and the rows reported for the newest chunk sent, once.

        Returns:
            The step of the chunk and how many of its rows the robot played,
            or ``None`` when no report that counts is held.
        """
        rows, self._rows = self._rows, None
        if rows is None or self._rows_step is None:
            return None
        return self._rows_step, rows

    def take_rows(self) -> int | None:
        """Return the rows reported for the newest chunk sent, once; ``None`` when none were."""
        taken = self.take()
        return None if taken is None else taken[1]

    async def wait(self) -> None:
        """Wait until no report is awaited; return at once when none is.

        Returns as soon as the awaited report arrives, a later :meth:`sent`
        awaits none, or :meth:`reset` drops the wait.
        """
        if self._awaiting is None:
            return
        await self._reported.wait()

    def held(self) -> int:
        """Return how many things the reports hold for the session: a chunk, a wait, rows."""
        return sum(value is not None for value in (self._sent, self._awaiting, self._rows))

    def reset(self) -> None:
        """Drop the chunk sent, the wait and the rows held, as for a new session.

        A :meth:`wait` in progress returns.
        """
        self._sent = None
        self._awaiting = None
        self._deadline = None
        self._rows = None
        self._reported.set()
