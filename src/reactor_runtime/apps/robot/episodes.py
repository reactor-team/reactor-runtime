"""The episode life cycle of a robot session: ``start_episode``, ``end_episode`` and ``reset``.

An episode is one attempt at a task, from the robot's first action to the
end of the attempt. A robot session goes through its episodes one at a time,
in three phases::

    idle ──start_episode──▶ running ──end_episode──▶ ended ──reset──▶ idle
                               ▲                       │
                               └─────start_episode─────┘

The policy runs only while an episode is running. ``reset`` from ``running``
ends the episode and leaves the session ``idle``. The class's ``episodes``
setting says who starts them: in ``"explicit"`` mode a client sends
``start_episode``; in ``"implicit"`` mode the first observation the policy
steps on while none runs starts one. In both modes the robot leaving the
session ends the episode it was in::

    {"type": "start_episode", "data": {}}
    {"type": "end_episode", "data": {}}
    {"type": "reset", "data": {}}
"""

from __future__ import annotations

from typing import Literal

EpisodeMode = Literal["explicit", "implicit"]
"""Who starts the episodes of a robot session: a client, or the policy's first observation."""

EPISODE_MODES: tuple[EpisodeMode, ...] = ("explicit", "implicit")
"""Every value the ``episodes`` setting takes."""

EpisodePhase = Literal["idle", "running", "ended"]
"""Where a robot session stands in its episode life cycle."""

START_EPISODE = "start_episode"
"""The built-in command that starts an episode."""

END_EPISODE = "end_episode"
"""The built-in command that ends the running episode."""

RESET = "reset"
"""The built-in command that ends the running episode, if any, and leaves the session idle."""

EPISODE_RUNNING = "episode_running"
"""The error code ``start_episode`` is refused with while an episode is running."""

NO_EPISODE = "no_episode"
"""The error code ``end_episode`` is refused with while no episode is running."""

NOT_IN_EPISODE = "no episode is running"
"""The reason a step is refused while no episode is running and none starts on its own."""


class EpisodeLifecycle:
    """The phase of one robot session's episodes, and how many have started.

    Starts ``idle`` with no episode. Not thread-safe: it is read and changed
    on the event loop.
    """

    def __init__(self) -> None:
        """Create a life cycle in the ``idle`` phase, with no episode yet."""
        self._phase: EpisodePhase = "idle"
        self._started = 0

    @property
    def phase(self) -> EpisodePhase:
        """The phase the session is in."""
        return self._phase

    @property
    def running(self) -> bool:
        """Whether an episode is running, so the policy may step."""
        return self._phase == "running"

    @property
    def started(self) -> int:
        """How many episodes have started since the life cycle was created or cleared."""
        return self._started

    def start(self) -> bool:
        """Start an episode from ``idle`` or ``ended``; return ``False`` if one already runs.

        A refused start changes nothing.
        """
        if self._phase == "running":
            return False
        self._phase = "running"
        self._started += 1
        return True

    def end(self) -> bool:
        """End the running episode; return ``False`` if none runs.

        A refused end changes nothing.
        """
        if self._phase != "running":
            return False
        self._phase = "ended"
        return True

    def reset(self) -> bool:
        """End the running episode, if any, and go back to ``idle``; return whether one ran."""
        ended = self.end()
        self._phase = "idle"
        return ended

    def clear(self) -> None:
        """Go back to ``idle`` with no episode, as at the start of a session."""
        self._phase = "idle"
        self._started = 0
