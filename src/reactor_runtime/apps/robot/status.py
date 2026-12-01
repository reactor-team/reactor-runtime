"""What a robot policy reports about its session: ``robot_status`` and the step latency.

A robot policy tells its clients how its input is going in a ``robot_status``
message (:class:`RobotStatus`)::

    {"type": "robot_status", "data": {"runtime_time_us": 81234567890, "steps": 412,
     "connections": {"robot": 1, "operator": 2}, "refusing": [],
     "sync": {"pushed": 1650, "dropped": 0, "taken": 412, "skipped": 3, ...},
     "buffered": {"scene": 1, "state": 2},
     "observe": {"accepted": 825, "refused": 0, "evicted": 793, "buffered": 32},
     "unstamped": 0, "actions_failed": 0, "executed_timeouts": 0, "clock_offset_us": -1520,
     "capture_to_action_p50_ms": 48.2, "capture_to_action_p95_ms": 61.7,
     "view_emitted": {"scene": 1204}, "view_stamps": {"scene": [..., 1712345678901]},
     "policy_enabled": true}}

The latency from a capture on the robot to its ``actions`` leaving the runtime
spans two clocks: the capture stamp is on the robot's, the send on the
runtime's. A robot measures the offset between them, and reports it with the
built-in ``clock_offset`` command, ``{offset_us}``: the runtime's clock minus
the robot's, in microseconds. ``runtime_time_us``, the runtime's clock when a
``robot_status`` is written, is what a robot measures it against: the reply
to ``get_robot_status`` halfway through its round trip. Until an offset is
reported, the latency is unknown and reported as ``null``.

``view_emitted`` and ``view_stamps`` carry the stamps of the frames emitted on
each camera's view, as ``actions`` does, so a client watching a view keeps
them while no step runs.

An operator turns the policy off and on with the built-in
``set_policy_enabled`` command, ``{enabled}``; ``policy_enabled`` tells every
client which it is.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from reactor_runtime.apps.robot.observe import ObserveStats
from reactor_runtime.apps.robot.sync import SyncStats
from reactor_runtime.interface.events.messages import MessageField, ModelMessage

CLOCK_OFFSET = "clock_offset"
"""The built-in command a robot reports its clock offset to the runtime with."""

GET_ROBOT_STATUS = "get_robot_status"
"""The built-in command that asks for a ``robot_status``, answered to the sender only."""

SET_POLICY_ENABLED = "set_policy_enabled"
"""The built-in command that turns the policy off and on; only a role that does not step may
send it."""

INVALID_POLICY_ENABLED = "invalid_policy_enabled"
"""The error code a ``set_policy_enabled`` is refused with when ``enabled`` is not a boolean."""

INVALID_CLOCK_OFFSET = "invalid_clock_offset"
"""The error code a ``clock_offset`` is refused with when ``offset_us`` is not an integer."""

STATUS_INTERVAL_S = 1.0
"""Seconds between two ``robot_status`` messages the streamed policy loop sends unasked."""

LATENCY_WINDOW = 256
"""How many of the newest steps the capture-to-action percentiles are taken over."""

SYNC_COUNTS = (
    "pushed",
    "dropped",
    "taken",
    "skipped",
    "trimmed",
    "resets",
    "late",
    "late_dropped",
    "stale",
    "jumps",
)
"""The synchronizer counts a ``robot_status`` carries, as named on
:class:`~reactor_runtime.apps.robot.sync.SyncStats`."""


class RobotStatus(ModelMessage):
    """How a robot session's input and steps are going.

    Counts run from the start of the session. Sent to a connection when it
    joins, right after ``joined``; to every connection when the session's
    state changes and, while the streamed policy loop runs, every
    :data:`STATUS_INTERVAL_S`; and as the answer to ``get_robot_status``.
    """

    name = "robot_status"

    runtime_time_us: int = MessageField(
        description=(
            "The runtime's monotonic clock when the status was written, in microseconds; a "
            "robot measures its clock offset against it."
        )
    )
    steps: int = MessageField(description="Steps the policy ran in the session.")
    connections: dict[str, int] = MessageField(
        description="Connections playing each role, by role name, zero included."
    )
    refusing: list[str] = MessageField(
        description="Cameras whose frames are refused now for carrying no capture_time_us."
    )
    sync: dict[str, int] = MessageField(
        description=(
            "What the synchronizer did with the captures in the session: pushed, dropped, "
            "taken, skipped, trimmed, resets, late, late_dropped, stale and jumps."
        )
    )
    buffered: dict[str, int] = MessageField(
        description="Items each synchronizer track holds now, by camera name and state."
    )
    observe: dict[str, int] = MessageField(
        description=(
            "What the session's observe messages came to: accepted, refused, evicted, and "
            "the states buffered now."
        )
    )
    unstamped: int = MessageField(
        description="Camera frames refused in the session for carrying no capture_time_us."
    )
    actions_failed: int = MessageField(
        description="Steps in the session answered with actions_failed instead of actions."
    )
    executed_timeouts: int = MessageField(
        description=(
            "Waits for the robot's executed report in the session that ran past "
            "executed_timeout_ms, so the loop went on without it."
        )
    )
    clock_offset_us: int | None = MessageField(
        description=(
            "The runtime's clock minus the robot's, in microseconds, as the robot last "
            "reported it, or null before it reports one."
        )
    )
    capture_to_action_p50_ms: float | None = MessageField(
        description=(
            "The median milliseconds from a capture on the robot to its actions leaving the "
            "runtime, over the newest steps, or null without a clock offset or a step."
        )
    )
    capture_to_action_p95_ms: float | None = MessageField(
        description=(
            "The 95th percentile of the same latency, or null without a clock offset or a step."
        )
    )
    view_emitted: dict[str, int] = MessageField(
        description=(
            "Frames emitted in the session on each camera's view, by camera name; empty when "
            "the class views no camera."
        )
    )
    view_stamps: dict[str, list[int | None]] = MessageField(
        description=(
            "The capture_time_us of the newest frames emitted on each camera's view, by camera "
            "name, oldest first, null for a frame that had none. The last is the stamp of the "
            "view's frame number view_emitted - 1, counted from 0, so a client gives each view "
            "frame its stamp by the order the frames arrive in."
        )
    )
    policy_enabled: bool = MessageField(
        description=(
            "Whether the policy runs: false after an operator turned it off with "
            "set_policy_enabled, until one turns it on again or the session starts over."
        )
    )


def runtime_now_us() -> int:
    """Return the runtime's monotonic clock in whole microseconds."""
    return round(time.monotonic() * 1_000_000)


def parse_clock_offset(offset_us: Any) -> int | None:
    """Return *offset_us* as a clock offset, or ``None`` when it is not an integer.

    A JSON number with no fractional part, such as ``-1520.0``, counts as an
    integer; a ``bool`` does not.
    """
    if isinstance(offset_us, bool):
        return None
    if isinstance(offset_us, int):
        return offset_us
    if isinstance(offset_us, float) and offset_us.is_integer():
        return int(offset_us)
    return None


class LatencyWindow:
    """The capture-to-action latency of the newest steps, on the runtime's clock.

    Each step adds how long after its capture stamp its actions left, with
    both read as if on one clock; the robot's clock offset is applied when
    the percentiles are read, so steps that ran before an offset was reported
    count once it is.

    Args:
        size: How many of the newest steps are kept. Defaults to
            :data:`LATENCY_WINDOW`.
    """

    def __init__(self, size: int = LATENCY_WINDOW) -> None:
        """Create an empty window of *size* steps."""
        self._raw_us: deque[int] = deque(maxlen=size)

    def __len__(self) -> int:
        """Return how many steps the window holds."""
        return len(self._raw_us)

    def add(self, capture_time_us: int, sent_us: int) -> None:
        """Add a step captured at *capture_time_us* (robot clock) and sent at *sent_us*."""
        self._raw_us.append(sent_us - capture_time_us)

    def latency_ms(self, capture_time_us: int, sent_us: int, offset_us: int | None) -> float | None:
        """Return one step's capture-to-action milliseconds, or ``None`` without an offset."""
        if offset_us is None:
            return None
        return (sent_us - capture_time_us - offset_us) / 1000.0

    def percentiles(self, offset_us: int | None) -> tuple[float | None, float | None]:
        """Return the median and the 95th percentile in milliseconds, corrected by *offset_us*.

        Both are ``None`` when *offset_us* is ``None`` or the window is empty.
        """
        if offset_us is None or not self._raw_us:
            return None, None
        p50, p95 = np.percentile(np.fromiter(self._raw_us, dtype=np.float64), (50, 95))
        return (float(p50) - offset_us) / 1000.0, (float(p95) - offset_us) / 1000.0

    def clear(self) -> None:
        """Drop every step."""
        self._raw_us.clear()


def sync_counts(stats: SyncStats, since: SyncStats) -> dict[str, int]:
    """Return the synchronizer counts of :data:`SYNC_COUNTS` that *stats* added after *since*."""
    return {name: getattr(stats, name) - getattr(since, name) for name in SYNC_COUNTS}


def observe_counts(stats: ObserveStats) -> dict[str, int]:
    """Return the counts of a session's ``observe`` messages as a ``robot_status`` carries them."""
    return {
        "accepted": stats.accepted,
        "refused": stats.refused,
        "evicted": stats.evicted,
        "buffered": stats.buffered,
    }
