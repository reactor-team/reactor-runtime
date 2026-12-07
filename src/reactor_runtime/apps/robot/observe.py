"""The robot state a client sends stamped with its capture: the ``observe`` message.

A robot sends its state on the data channel as the ``observe`` command::

    {"type": "observe", "data": {"capture_time_us": 1712345678901, "state": {"joints": [...]}}}

``capture_time_us`` is the stamp of the capture the state belongs to, on the
robot's monotonic clock, the same stamp its camera frames carry, and
``state`` is the robot state, a JSON object whose keys each model defines. Both
are required: the contract refuses a message without them, with a stamp that is
not an integer of zero or more, or a state that is not an object, with
``invalid_command``, before the app sees it. The
:class:`ObserveBuffer` keeps the newest of these in stamp order, bounded until
they are replaced, evicted, or cleared at a session or connection boundary.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from reactor_runtime.apps.robot.sync import CLOCK_JUMP_US

OBSERVE_BUFFER_SIZE = 8
"""How many stamped states a session keeps by default: a quarter of a second at 30 Hz."""


@dataclass(frozen=True)
class StampedState:
    """One robot state, with the stamp of the capture it belongs to.

    Attributes:
        capture_time_us: The capture stamp, in microseconds on the robot's
            monotonic clock. Zero or more.
        state: The robot state, as the JSON object the robot sent. A shallow,
            read-only copy: nested arrays and objects are shared, not frozen.
        received_at: When the runtime received it, in seconds on its own
            monotonic clock.
    """

    capture_time_us: int
    state: Mapping[str, Any]
    received_at: float

    def __post_init__(self) -> None:
        """Keep a read-only copy of the state the caller passed."""
        object.__setattr__(self, "state", MappingProxyType(dict(self.state)))


@dataclass(frozen=True)
class ObserveStats:
    """What a session's ``observe`` messages came to.

    Attributes:
        accepted: Messages taken into the buffer.
        evicted: Accepted states dropped to make room for newer ones, including
            one older than everything a full buffer holds, dropped on arrival.
        buffered: States in the buffer now.
    """

    accepted: int = 0
    evicted: int = 0
    buffered: int = 0


class ObserveBuffer:
    """The newest stamped robot states of one session, ordered by capture stamp.

    Holds at most ``size`` states. A state whose stamp is already held replaces
    the one held. When the buffer is full, the oldest stamp is dropped; a state
    older than everything a full buffer holds is dropped on arrival. Both count
    as evicted.

    Not thread-safe: it lives on the model's event loop and is touched only
    there.

    Args:
        size: How many states to keep. At least 1. Defaults to
            :data:`OBSERVE_BUFFER_SIZE`.

    Raises:
        ValueError: ``size`` is less than 1.
    """

    def __init__(self, size: int = OBSERVE_BUFFER_SIZE) -> None:
        """Create an empty buffer of *size* states."""
        if size < 1:
            raise ValueError(f"an observe buffer holds at least 1 state, got {size}")
        self._size = size
        self._stamps: list[int] = []
        self._states: list[StampedState] = []
        self._accepted = 0
        self._evicted = 0

    def __len__(self) -> int:
        """Return how many states the buffer holds."""
        return len(self._states)

    @property
    def size(self) -> int:
        """The most states the buffer keeps."""
        return self._size

    def push(self, entry: StampedState) -> None:
        """Take *entry* in, in stamp order, dropping the oldest when full."""
        self._accepted += 1
        at = bisect.bisect_left(self._stamps, entry.capture_time_us)
        if at < len(self._stamps) and self._stamps[at] == entry.capture_time_us:
            self._states[at] = entry
            return
        if len(self._states) >= self._size:
            if at == 0:
                self._evicted += 1
                return
            del self._stamps[0], self._states[0]
            self._evicted += 1
            at -= 1
        self._stamps.insert(at, entry.capture_time_us)
        self._states.insert(at, entry)

    def entries(self) -> tuple[StampedState, ...]:
        """Return the states held, oldest stamp first."""
        return tuple(self._states)

    def stats(self) -> ObserveStats:
        """Return the counts since the buffer was created or last reset."""
        return ObserveStats(
            accepted=self._accepted,
            evicted=self._evicted,
            buffered=len(self._states),
        )

    def consume(self, capture_time_us: int, *, after_jump: bool = False) -> None:
        """Drop the states a step took: every one stamped at or before *capture_time_us*.

        Args:
            capture_time_us: The stamp of the state the step took.
            after_jump: The robot's clock jumped to this stamp, so the states
                stamped after it on the old clock go too: only those newer
                and less than a clock jump away are kept.
        """
        keep = [
            (stamp, state)
            for stamp, state in zip(self._stamps, self._states, strict=True)
            if stamp > capture_time_us
            and not (after_jump and stamp - capture_time_us > CLOCK_JUMP_US)
        ]
        self._stamps = [stamp for stamp, _ in keep]
        self._states = [state for _, state in keep]

    def clear(self) -> None:
        """Drop every state, keeping the counts."""
        self._stamps.clear()
        self._states.clear()

    def reset(self) -> None:
        """Drop every state and zero the counts."""
        self.clear()
        self._accepted = 0
        self._evicted = 0
