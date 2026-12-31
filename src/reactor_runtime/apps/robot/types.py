"""What a robot policy reads and returns: :class:`Observation` and :class:`Actions`."""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

import numpy as np

from reactor_runtime.apps.robot.episodes import Episode


@dataclass(frozen=True, eq=False)
class Observation:
    """The camera frames and robot state of one capture, as ``generate()`` reads them.

    Every frame and the state belong to one capture, stamped on the robot's
    clock when it captured them; ``skew_us`` says how far each frame's own
    stamp is from the capture's, the stamp of the ``sync_reference`` track. The
    mappings are read-only copies, so holding an observation past
    ``generate()`` is safe; the frame arrays themselves are not copied.

    Attributes:
        step: The number of the step this observation is for, counted from 0
            in the session.
        capture_time_us: The capture stamp, in microseconds on the robot's
            monotonic clock. It identifies the capture: the actions computed
            from this observation carry the same stamp back to the robot.
        frames: One RGB frame per camera, keyed by track name, each an
            ``(height, width, 3)`` ``uint8`` array; with a policy ``history``
            above 1, a ``(history, height, width, 3)`` array of the frames at
            each instant of the window, oldest first.
        state: The robot state sent with the capture, as the JSON object the
            robot sent. Empty when the capture carried no state. With a
            policy ``history`` above 1, each key maps to a list of its value
            at each instant of the window, oldest first, and ``None`` where
            the state of an instant lacks the key.
        task: The task the policy is asked to perform, or ``None`` when no task
            is set.
        skew_us: Per camera, the stamp of its frame minus ``capture_time_us``,
            in microseconds. Zero for a frame stamped exactly with the capture,
            which is the stamp of the class's ``sync_reference`` track: with a
            camera as the reference, a frame can have zero skew while the state
            was stamped apart from it. A camera missing from the mapping has no
            measured skew.
        repeated: The cameras whose frame is the last one seen again, because
            no new frame arrived in time for this capture, and ``"state"``
            when the state is repeated the same way. Empty by default.
        missing: The cameras that have no frame in this observation, and so no
            key in ``frames``, and ``"state"`` when the capture's state did
            not arrive in time and ``state`` is empty. Empty by default.
        executed_rows: How many rows of the newest chunk sent before this
            observation the robot reports it played, from the first, with
            the ``executed`` message; a policy with ``trigger = "executed"``
            has it on every step that follows one that sent a chunk. ``None`` when no chunk
            was sent yet, the robot has not reported the newest one, or an
            earlier observation already took its report. Defaults to
            ``None``.
        episode: The episode the step runs in, as its hooks receive it while
            it runs; its ``index`` is the ``episode_id`` the step's actions
            carry. ``None`` when the observation was built outside an
            episode, as a stepped session's override may build one.
        proprio: The robot state as the policy's ``proprio`` type, built from
            ``state``: an instance of the type. With a policy ``history`` above
            1, a tuple of instances over the window, oldest first, with
            ``None`` at an instant that carried no state, so
            ``obs.proprio[-1]`` is the newest. ``None`` when the policy
            declares no ``proprio`` type or the capture carried no state.
    """

    step: int
    capture_time_us: int
    frames: Mapping[str, np.ndarray]
    state: Mapping[str, Any] = field(default_factory=dict)
    task: str | None = None
    skew_us: Mapping[str, int] = field(default_factory=dict)
    repeated: frozenset[str] = frozenset()
    missing: frozenset[str] = frozenset()
    executed_rows: int | None = None
    episode: Episode | None = None
    proprio: Any = None

    def __post_init__(self) -> None:
        """Keep read-only copies of the mappings and sets the caller passed."""
        object.__setattr__(self, "frames", MappingProxyType(dict(self.frames)))
        object.__setattr__(self, "state", MappingProxyType(dict(self.state)))
        object.__setattr__(self, "skew_us", MappingProxyType(dict(self.skew_us)))
        object.__setattr__(self, "repeated", frozenset(self.repeated))
        object.__setattr__(self, "missing", frozenset(self.missing))

    def __reduce__(self) -> tuple[type[Observation], tuple[Any, ...]]:
        """Pickle the observation as its constructor arguments, so it crosses a process."""
        values = (getattr(self, f.name) for f in fields(self) if f.init)
        args = tuple(
            dict(value) if isinstance(value, MappingProxyType) else value for value in values
        )
        return (type(self), args)


@dataclass(frozen=True, eq=False, init=False)
class Actions:
    """A chunk of actions a policy returns from one observation.

    The chunk is a table: one row per action, played ``dt_ms`` apart, starting
    at the observation's capture time, and one column per actuator value.

    Attributes:
        chunk: The actions, as a 2-D array or a sequence of rows of numbers.
            Stored as a read-only ``(rows, columns)`` ``float64`` copy, so the
            caller may reuse its buffer once the constructor returns. At least
            one row and one column.
        dt_ms: Milliseconds between two consecutive rows. A finite number
            greater than zero.
        names: The name of each column, in order, or ``None`` to leave the
            columns unnamed. One distinct name per column.
        extra: Anything else the policy returns with the chunk, as a JSON
            object for the robot: string keys, and values ``json.dumps`` encodes
            without NaN or infinity. Stored as a read-only copy. Empty by
            default.

    Raises:
        ValueError: The rows of ``chunk`` differ in length, ``chunk`` is not
            two-dimensional or is empty, ``chunk`` holds NaN or infinity,
            ``dt_ms`` is not a finite number
            greater than zero, ``names`` does not hold one distinct name
            per column, or ``extra`` holds NaN or infinity.
        TypeError: ``chunk`` holds something other than numbers (a boolean
            included), ``dt_ms`` is not a number, a name is not a string, or
            ``extra`` is not a mapping, has a key that is not a string, or holds
            a value JSON cannot encode.
    """

    chunk: np.ndarray
    dt_ms: float
    names: tuple[str, ...] | None
    extra: Mapping[str, Any]

    def __init__(
        self,
        chunk: np.ndarray | Sequence[Sequence[float]],
        dt_ms: float,
        names: Sequence[str] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Validate the chunk, its period and its column names, and keep copies of them."""
        object.__setattr__(self, "chunk", _as_chunk(chunk))
        object.__setattr__(self, "dt_ms", _as_period(dt_ms))
        object.__setattr__(self, "names", _as_names(names, self.chunk.shape[1]))
        object.__setattr__(self, "extra", _as_extra(extra))

    def __reduce__(self) -> tuple[type[Actions], tuple[Any, ...]]:
        """Pickle the actions as their constructor arguments, so they cross a process."""
        return (Actions, (self.chunk, self.dt_ms, self.names, dict(self.extra)))

    @property
    def rows(self) -> int:
        """The number of actions in the chunk."""
        return int(self.chunk.shape[0])

    @property
    def columns(self) -> int:
        """The number of values in each action."""
        return int(self.chunk.shape[1])


class InvalidActionsError(Exception):
    """An :class:`Actions` that breaks a rule of its own or of the class that returned it.

    Every error :class:`Actions` raises for a malformed chunk, ``dt_ms``,
    ``names`` or ``extra`` is one, and so is the error a
    :class:`~reactor_runtime.apps.robot.ReactorRobotApp` fails a step with
    when the actions break its ``actions`` type or ``horizon``. Each is also
    a ``TypeError`` or a ``ValueError``, as the rule it breaks says. A step
    that fails with one is answered with the
    :data:`~reactor_runtime.apps.robot.messages.INVALID_ACTIONS` code.
    """


class _ActionsTypeError(InvalidActionsError, TypeError):
    """Actions of the wrong type, or holding a value of the wrong type."""


class _ActionsValueError(InvalidActionsError, ValueError):
    """Actions holding a value outside what is allowed."""


def _as_chunk(chunk: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Return *chunk* as a read-only 2-D ``float64`` copy, refusing ragged or empty tables."""
    if not isinstance(chunk, np.ndarray):
        try:
            lengths = sorted({len(row) for row in chunk})
        except TypeError as exc:
            raise _ActionsTypeError(
                f"an action chunk is a sequence of rows of numbers, got {chunk!r}"
            ) from exc
        if len(lengths) > 1:
            raise _ActionsValueError(
                f"every row of an action chunk must have the same length, got lengths {lengths}"
            )
        # NumPy promotes [[0.1, True]] to float64, so a boolean is caught here, before it.
        if any(isinstance(value, bool | np.bool_) for row in chunk for value in row):
            raise _ActionsTypeError("an action chunk holds numbers only, not booleans")
    try:
        source = np.asarray(chunk)
    except (TypeError, ValueError) as exc:
        raise _ActionsTypeError(f"an action chunk holds numbers only: {exc}") from exc
    if source.dtype.kind not in "iuf":
        raise _ActionsTypeError(
            f"an action chunk holds numbers only, got values of type {source.dtype}"
        )
    array = np.array(source, dtype=np.float64)
    if array.ndim != 2:
        raise _ActionsValueError(
            f"an action chunk is two-dimensional (rows, columns), got shape {array.shape}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise _ActionsValueError(
            f"an action chunk has at least one row and one column, got shape {array.shape}"
        )
    if not np.isfinite(array).all():
        raise _ActionsValueError("an action chunk holds finite numbers only, got NaN or infinity")
    array.flags.writeable = False
    return array


def _as_period(dt_ms: float) -> float:
    """Return *dt_ms* as a float, refusing a period that is not finite and positive."""
    if isinstance(dt_ms, bool | np.bool_) or not isinstance(dt_ms, numbers.Real):
        raise _ActionsTypeError(f"dt_ms must be a number, got {type(dt_ms).__name__}")
    period = float(dt_ms)
    if not math.isfinite(period) or period <= 0:
        raise _ActionsValueError(f"dt_ms must be a finite number greater than zero, got {dt_ms}")
    return period


def _as_names(names: Sequence[str] | None, columns: int) -> tuple[str, ...] | None:
    """Return *names* as a tuple, refusing one that does not name each column once."""
    if names is None:
        return None
    if isinstance(names, str):
        raise _ActionsTypeError("names is a sequence of column names, got a single string")
    named = tuple(names)
    for name in named:
        if not isinstance(name, str):
            raise _ActionsTypeError(f"a column name must be a string, got {type(name).__name__}")
    if len(named) != columns:
        raise _ActionsValueError(
            f"names must hold one name per column: the chunk has {columns} columns, "
            f"got {len(named)} names"
        )
    if len(set(named)) != len(named):
        raise _ActionsValueError(f"column names must be distinct, got {list(named)}")
    return named


def _as_extra(extra: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return *extra* as a read-only copy, refusing what is not a strict JSON object."""
    if extra is None:
        return MappingProxyType({})
    if not isinstance(extra, Mapping):
        raise _ActionsTypeError(f"extra must be a mapping, got {type(extra).__name__}")
    copied = dict(extra)
    for key in copied:
        if not isinstance(key, str):
            raise _ActionsTypeError(f"extra keys must be strings, got {type(key).__name__}")
    try:
        json.dumps(copied, allow_nan=False)
    except ValueError as exc:
        raise _ActionsValueError(
            f"extra must be a JSON object without NaN or infinity: {exc}"
        ) from exc
    except TypeError as exc:
        raise _ActionsTypeError(f"extra must be a JSON object: {exc}") from exc
    return MappingProxyType(copied)
