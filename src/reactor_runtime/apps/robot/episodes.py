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

    {"type": "start_episode", "data": {"task": "pick the cube", "seed": 7,
                                       "metadata": {"operator": "ana"}}}
    {"type": "end_episode", "data": {"result": "success", "detail": "cube in the bin"}}
    {"type": "reset", "data": {}}

Every field of ``start_episode`` may be left out. The episode keeps them on
its :class:`Episode`, and its task is the :attr:`Observation.task` of every
step in it.

An episode ends with a result, one of :data:`RESULTS`: ``success``,
``failure`` or ``aborted``. ``end_episode`` declares it, with an optional
free-text detail, and is ``aborted`` when it declares none. Every other end,
``reset``, the robot leaving, the session ending and ``max_episode_steps``,
is ``aborted``. An episode whose result is not ``success`` also has a
reason, one of :data:`EpisodeEndReason`: what ended it.

A policy hears each boundary with the :func:`episode_started` and
:func:`episode_ended` hooks, each handed the :class:`Episode`::

    class Policy(ReactorRobotApp):
        @episode_started
        def begin(self, episode: Episode) -> None:
            self.memory.clear()

        @episode_ended
        def finish(self, episode: Episode) -> None:
            logger.info("episode over", index=episode.index, result=episode.result)

Every connection hears them too, as ``episode_started`` and ``episode_ended``
(:mod:`~reactor_runtime.apps.robot.messages`), and each ``actions`` names the
episode its chunk was computed in. A chunk computed in an episode that ended
is never sent.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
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
"""The error code ``end_episode`` is refused with while no episode is running, or
while the one running is not the ``episode_id`` it named."""

INVALID_EPISODE = "invalid_episode"
"""The error code ``start_episode`` or ``end_episode`` is refused with for a malformed field."""

NOT_IN_EPISODE = "no episode is running"
"""The reason a step is refused while no episode is running and none starts on its own."""

EpisodeEndReason = Literal[
    "end_episode", "reset", "robot_left", "session_ended", "max_episode_steps"
]
"""What ended an episode.

``end_episode``, ``reset``, the robot leaving, the session ending, or the
policy reaching the class's ``max_episode_steps`` in it.
"""

EpisodeResult = Literal["success", "failure", "aborted"]
"""How an episode turned out: what ``end_episode`` declared, else ``aborted``."""

RESULTS: tuple[EpisodeResult, ...] = ("success", "failure", "aborted")
"""Every result an episode ends with."""

EPISODE_STARTED_ATTR = "__reactor_robot_episode_started__"
EPISODE_ENDED_ATTR = "__reactor_robot_episode_ended__"

_HOOK_KINDS = {EPISODE_STARTED_ATTR: "episode_started", EPISODE_ENDED_ATTR: "episode_ended"}


@dataclass(frozen=True, slots=True)
class Episode:
    """One episode of a robot session, as its hooks receive it.

    Attributes:
        index: The episode's number in the session, from 1 for its first.
        result: How it turned out, one of :data:`RESULTS`; ``None`` while it
            runs, as :func:`episode_started` hooks receive it.
        reason: What ended it, one of :data:`EpisodeEndReason`, when its
            result is not ``success``; ``None`` otherwise and while it runs.
        detail: The free text ``end_episode`` gave with it; ``None`` when it
            gave none or something else ended the episode.
        task: The task ``start_episode`` gave, or ``None`` when it gave none
            or the episode started on its own.
        seed: The seed ``start_episode`` gave, or ``None``.
        metadata: The metadata ``start_episode`` gave, read-only all the way
            down: each JSON object in it is a read-only mapping and each array
            a tuple. Empty when it gave none.
    """

    index: int
    result: EpisodeResult | None = None
    reason: EpisodeEndReason | None = None
    detail: str | None = None
    task: str | None = None
    seed: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        """Keep a read-only copy of the metadata the caller passed, nested values included."""
        object.__setattr__(self, "metadata", freeze_json(dict(self.metadata)))

    def __reduce__(self) -> tuple[type[Episode], tuple[Any, ...]]:
        """Pickle the episode as its constructor arguments, so it crosses a process."""
        return (
            Episode,
            (
                self.index,
                self.result,
                self.reason,
                self.detail,
                self.task,
                self.seed,
                thaw_json(self.metadata),
            ),
        )


def freeze_json(value: Any) -> Any:
    """Return a read-only copy of the JSON *value*: objects as mappings, arrays as tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_json(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(freeze_json(item) for item in value)
    return value


def thaw_json(value: Any) -> Any:
    """Return a plain, mutable copy of a value :func:`freeze_json` made, ready to serialize."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def parse_episode_start(task: Any, seed: Any, metadata: Any) -> str | None:
    """Return why ``start_episode``'s fields are malformed, or ``None`` when they are not.

    Each may be ``None``, for left out. ``task`` is otherwise a string,
    ``seed`` an integer (a JSON number with no fractional part counts, a
    ``bool`` does not) and ``metadata`` a JSON object.
    """
    if task is not None and not isinstance(task, str):
        return f"task must be a string; got {task!r}"
    if seed is not None and episode_seed(seed) is None:
        return f"seed must be an integer; got {seed!r}"
    if metadata is not None and not isinstance(metadata, dict):
        return f"metadata must be a JSON object; got {metadata!r}"
    return None


def episode_seed(seed: Any) -> int | None:
    """Return *seed* as an integer, or ``None`` when it is not one.

    A JSON number with no fractional part, such as ``7.0``, counts as an
    integer; a ``bool`` does not.
    """
    if isinstance(seed, bool):
        return None
    if isinstance(seed, int):
        return seed
    if isinstance(seed, float) and seed.is_integer():
        return int(seed)
    return None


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
    ended, with how it turned out in :attr:`Episode.result` and, unless it
    succeeded, what ended it in :attr:`Episode.reason`, and may be a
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
        self._result: EpisodeResult | None = None
        self._reason: EpisodeEndReason | None = None
        self._detail: str | None = None
        self._episode: Episode | None = None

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
    def result(self) -> EpisodeResult | None:
        """How the last episode turned out; ``None`` while one runs or before any."""
        return self._result

    @property
    def reason(self) -> EpisodeEndReason | None:
        """What ended the last episode, unless it succeeded; ``None`` while one runs."""
        return self._reason

    @property
    def detail(self) -> str | None:
        """The free text ``end_episode`` gave with the last episode's end; ``None`` otherwise."""
        return self._detail

    @property
    def current(self) -> Episode | None:
        """The running episode, or the last one with how it ended; ``None`` before any."""
        if self._episode is None:
            return None
        return replace(self._episode, result=self._result, reason=self._reason, detail=self._detail)

    def count_step(self) -> int:
        """Count one step of the running episode; return its number in it, from 0."""
        self._steps += 1
        return self._steps - 1

    def start(
        self,
        *,
        task: str | None = None,
        seed: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Start an episode from ``idle`` or ``ended``; return ``False`` if one already runs.

        The episode keeps *task*, *seed* and *metadata*. A refused start
        changes nothing.
        """
        if self._phase == "running":
            return False
        self._phase = "running"
        self._started += 1
        self._steps = 0
        self._started_at = time.monotonic()
        self._result = None
        self._reason = None
        self._detail = None
        self._episode = Episode(self._started, task=task, seed=seed, metadata=metadata or {})
        return True

    def end(
        self,
        by: EpisodeEndReason | None = None,
        *,
        result: EpisodeResult = "aborted",
        detail: str | None = None,
    ) -> bool:
        """End the running episode; return ``False`` if none runs.

        It ends with *result* and *detail*; *by* what, if given, is kept as
        its reason unless the result is ``success``. A refused end changes
        nothing.
        """
        if self._phase != "running":
            return False
        self._phase = "ended"
        self._ended_at = time.monotonic()
        self._result = result
        self._reason = None if result == "success" else by
        self._detail = detail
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
        self._result = None
        self._reason = None
        self._detail = None
        self._episode = None
