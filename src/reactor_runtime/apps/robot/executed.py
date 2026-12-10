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
:attr:`~reactor_runtime.apps.robot.Observation.executed_rows`.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

EXECUTED = "executed"
"""The built-in command a robot reports the rows it played of a chunk with."""

INVALID_EXECUTED = "invalid_executed"
"""The error code an ``executed`` message is refused with when it is malformed."""

Trigger = Literal["tick", "executed"]
"""What starts a step of the policy loop: the loop's own pace, or the robot's report."""

TRIGGERS: tuple[Trigger, ...] = ("tick", "executed")
"""The values the ``trigger`` setting takes."""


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
    the next observation, which takes them with :meth:`take_rows`.

    Not thread-safe: it lives on the model's event loop and is touched only
    there.
    """

    def __init__(self) -> None:
        """Create the reports of a session that has sent no chunk."""
        self._sent: int | None = None
        self._awaiting: int | None = None
        self._rows: int | None = None
        # Set exactly while no report is awaited, so a reset wakes every waiter.
        self._reported = asyncio.Event()
        self._reported.set()

    @property
    def awaiting(self) -> int | None:
        """The step whose report the policy loop waits for, or ``None`` when it does not wait."""
        return self._awaiting

    def sent(self, step: int, *, wait: bool) -> None:
        """Note that the chunk of *step* went to the robot, dropping rows not taken yet.

        Args:
            step: The step of the ``actions`` message sent.
            wait: Whether the policy loop waits for this chunk's report.
        """
        self._sent = step
        self._rows = None
        self._awaiting = step if wait else None
        if wait:
            self._reported.clear()
        else:
            self._reported.set()

    def report(self, step: int, rows: int) -> bool:
        """Take the robot's report that it played *rows* rows of *step*'s chunk.

        Returns:
            Whether the report counts: it is for the newest chunk sent. A
            report that counts ends the wait for that chunk.
        """
        if step != self._sent:
            return False
        self._rows = rows
        if self._awaiting == step:
            self._awaiting = None
            self._reported.set()
        return True

    def take_rows(self) -> int | None:
        """Return the rows reported for the newest chunk sent, once; ``None`` when none were."""
        rows, self._rows = self._rows, None
        return rows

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
        self._rows = None
        self._reported.set()
