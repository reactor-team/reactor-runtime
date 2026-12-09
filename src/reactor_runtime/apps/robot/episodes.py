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
session ends the episode it was in, and a class's ``max_episode_steps`` ends
one once the policy ran that many steps in it::

    {"type": "start_episode", "data": {}}
    {"type": "end_episode", "data": {}}
    {"type": "reset", "data": {}}

A policy hears each boundary with the :func:`episode_started` and
:func:`episode_ended` hooks, each handed the :class:`Episode`::

    class Policy(ReactorRobotApp):
        @episode_started
        def begin(self, episode: Episode) -> None:
            self.memory.clear()

        @episode_ended
        def finish(self, episode: Episode) -> None:
            logger.info("episode over", index=episode.index, by=episode.reason)

Every connection hears them too, as ``episode_started`` and ``episode_ended``
(:mod:`~reactor_runtime.apps.robot.messages`), and each ``actions`` names the
episode its chunk was computed in. A chunk computed in an episode that ended
is never sent.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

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

EpisodeEndReason = Literal[
    "end_episode", "reset", "robot_left", "session_ended", "max_episode_steps"
]
"""What ended an episode.

``end_episode``, ``reset``, the robot leaving, the session ending, or the
policy reaching the class's ``max_episode_steps`` in it.
"""

EPISODE_STARTED_ATTR = "__reactor_robot_episode_started__"
EPISODE_ENDED_ATTR = "__reactor_robot_episode_ended__"

_HOOK_KINDS = {EPISODE_STARTED_ATTR: "episode_started", EPISODE_ENDED_ATTR: "episode_ended"}


@dataclass(frozen=True, slots=True)
class Episode:
    """One episode of a robot session, as its hooks receive it.

    Attributes:
        index: The episode's number in the session, from 1 for its first.
        reason: What ended it, one of :data:`EpisodeEndReason`; ``None`` while it
            runs, as :func:`episode_started` hooks receive it.
    """

    index: int
    reason: EpisodeEndReason | None = None


def episode_started(func: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a method as the hook run each time an episode starts.

    The hook takes one parameter, ``episode``, the :class:`Episode` that
    starts, and may be a coroutine function. It runs on the event loop under
    the step lock, after the synchronizer and the history window dropped what
    they held and before the episode's first ``generate()``, so it is the
    place to reset what a policy carries from one observation to the next.
    An error it raises is logged and the episode goes on.

    A class has one method per episode hook; a subclass extends an inherited
    one by overriding that method and calling ``super()``.

    Raises:
        TypeError: If the method's parameters are not exactly ``episode``.
    """
    _check_signature(func, "episode_started")
    setattr(func, EPISODE_STARTED_ATTR, True)
    return func


def episode_ended(func: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a method as the hook run each time an episode ends.

    The hook takes one parameter, ``episode``, the :class:`Episode` that
    ended, with what ended it in :attr:`Episode.reason`, and may be a
    coroutine function. It runs on the event loop under the step lock, after
    the episode's last step, once for every episode that started: on
    ``end_episode``, on a ``reset`` while it runs, when the robot leaves, and
    when the session ends, before any ``@session_ended`` hook. An error it
    raises is logged and the episode is over all the same.

    A class has one method per episode hook; a subclass extends an inherited
    one by overriding that method and calling ``super()``.

    Raises:
        TypeError: If the method's parameters are not exactly ``episode``.
    """
    _check_signature(func, "episode_ended")
    setattr(func, EPISODE_ENDED_ATTR, True)
    return func


def episode_hooks(cls: type) -> dict[str, Callable[..., Any]]:
    """Return the episode hooks of *cls*, keyed by ``episode_started`` and ``episode_ended``.

    Each hook kind binds to one method name across the class's bases; the
    method that runs is the most-derived definition of that name, marked
    again or not. A kind no method is marked with has no entry.

    Raises:
        TypeError: If two methods are marked with the same hook, in the same
            class or in a subclass, one method name is marked with both hooks
            across the class's bases, or a subclass replaces a hook with
            something that is not a method taking ``episode``.
    """
    owners: dict[str, tuple[type, str]] = {}
    for klass in cls.__mro__:
        for attr_name, attr in vars(klass).items():
            for marker, kind in _HOOK_KINDS.items():
                if not getattr(attr, marker, False):
                    continue
                owner = owners.get(kind)
                if owner is not None and owner[1] != attr_name:
                    raise TypeError(
                        f"{owner[0].__qualname__}.{owner[1]} and {klass.__qualname__}."
                        f"{attr_name} are both marked @{kind}; a class has one method per "
                        "episode hook, so override the inherited one and call super()"
                    )
                owners.setdefault(kind, (klass, attr_name))
    if len(owners) == 2 and len({attr_name for _, attr_name in owners.values()}) == 1:
        (first, name), (second, _) = owners.values()
        raise TypeError(
            f"{first.__qualname__}.{name} and {second.__qualname__}.{name} mark the same "
            "method name with both @episode_started and @episode_ended; one method "
            "cannot be both hooks, so give each hook a method of its own"
        )
    hooks: dict[str, Callable[..., Any]] = {}
    for kind, (klass, attr_name) in owners.items():
        hook = inspect.getattr_static(cls, attr_name)
        if not inspect.isfunction(hook):
            raise TypeError(
                f"{cls.__qualname__}.{attr_name} is {type(hook).__name__}, not a method, but "
                f"{klass.__qualname__}.{attr_name} is marked @{kind}"
            )
        _check_signature(hook, kind)
        hooks[kind] = hook
    return hooks


def _check_signature(func: Callable[..., Any], kind: str) -> None:
    """Raise ``TypeError`` unless *func* takes ``self`` and exactly ``episode``."""
    params = [name for name in inspect.signature(func).parameters if name != "self"]
    if params != ["episode"]:
        raise TypeError(
            f"@{kind} hook {getattr(func, '__qualname__', func)!r} must take exactly one "
            f"parameter named 'episode', got {params}"
        )


class EpisodeLifecycle:
    """The phase of one robot session's episodes, and how many have started.

    Starts ``idle`` with no episode. Not thread-safe: it is read and changed
    on the event loop.
    """

    def __init__(self) -> None:
        """Create a life cycle in the ``idle`` phase, with no episode yet."""
        self._phase: EpisodePhase = "idle"
        self._started = 0
        self._steps = 0
        self._started_at = 0.0
        self._ended_at = 0.0
        self._reason: EpisodeEndReason | None = None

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

    @property
    def steps(self) -> int:
        """How many steps the running episode, or the last one, has run; 0 before any."""
        return self._steps

    @property
    def duration_ms(self) -> float:
        """Milliseconds the last episode ran, from its start to its end, on a monotonic clock.

        While an episode runs, how long it has run so far; 0 before any.
        """
        if self._started == 0:
            return 0.0
        end = time.monotonic() if self.running else self._ended_at
        return (end - self._started_at) * 1000.0

    @property
    def reason(self) -> EpisodeEndReason | None:
        """What ended the last episode; ``None`` while one runs, before any, or if not given."""
        return self._reason

    def count_step(self) -> int:
        """Count one step of the running episode; return its number in it, from 0."""
        self._steps += 1
        return self._steps - 1

    def start(self) -> bool:
        """Start an episode from ``idle`` or ``ended``; return ``False`` if one already runs.

        A refused start changes nothing.
        """
        if self._phase == "running":
            return False
        self._phase = "running"
        self._started += 1
        self._steps = 0
        self._started_at = time.monotonic()
        self._reason = None
        return True

    def end(self, by: EpisodeEndReason | None = None) -> bool:
        """End the running episode, ended *by* what, if given; return ``False`` if none runs.

        A refused end changes nothing.
        """
        if self._phase != "running":
            return False
        self._phase = "ended"
        self._ended_at = time.monotonic()
        self._reason = by
        return True

    def reset(self) -> bool:
        """End the running episode, if any, and go back to ``idle``; return whether one ran."""
        ended = self.end("reset")
        self._phase = "idle"
        return ended

    def clear(self) -> None:
        """Go back to ``idle`` with no episode, as at the start of a session."""
        self._phase = "idle"
        self._started = 0
        self._steps = 0
        self._reason = None
