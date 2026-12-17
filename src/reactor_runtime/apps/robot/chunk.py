"""The actions a policy returns, declared as a type: :class:`ActionChunk`.

A policy names the columns of the chunks it returns as an :class:`ActionChunk`
subclass, and declares it with an ``actions`` annotation on its
:class:`~reactor_runtime.apps.robot.ReactorRobotApp`. Each field is a group of
columns, in declaration order: a :data:`Column` field is one column, a
:data:`Columns` field is ``length`` columns. The policy builds a chunk by field
and reads it back by attribute, and the model's schema shows the column layout
on the ``chunk`` of the ``actions`` message.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, get_origin, get_type_hints

import numpy as np

from reactor_runtime.apps.robot.proprio import RobotFieldInfo
from reactor_runtime.apps.robot.types import Actions
from reactor_runtime.core.fields import NO_DEFAULT, FieldInfo, own_annotations

type Column = np.ndarray
"""A chunk field of one value per row, read as a ``(rows,)`` array."""

type Columns = np.ndarray
"""A chunk field of ``length`` values per row, read as a ``(rows, length)`` array."""

_RESERVED = frozenset(
    {"chunk", "dt_ms", "names", "extra", "rows", "columns", "period_ms", "horizon", "groups"}
    | {"column_count", "schema_extras"}
)


@dataclass(frozen=True)
class ChunkGroup:
    """One field of an :class:`ActionChunk`: the columns it takes in each row.

    Attributes:
        name: The field's name.
        info: The field's constraints and robot metadata.
        start: The first column of the field.
        stop: The column after the field's last one.
        scalar: Whether the field is a :data:`Column`, read as a ``(rows,)``
            array, rather than :data:`Columns`, read as a ``(rows, n)`` array.
    """

    name: str
    info: FieldInfo
    start: int
    stop: int
    scalar: bool

    def column_names(self) -> list[str]:
        """Return the name of each column of the field, ``<field>.<item>`` for a list."""
        if self.scalar:
            return [self.name]
        items = getattr(self.info, "items", None) or [
            str(index) for index in range(self.stop - self.start)
        ]
        return [f"{self.name}.{item}" for item in items]

    def schema(self) -> dict[str, Any]:
        """Return the group as the model's schema shows it in ``x-reactor-groups``."""
        entry: dict[str, Any] = {
            "name": self.name,
            "start": self.start,
            "stop": self.stop,
            "columns": self.column_names(),
        }
        if self.info.ge is not None:
            entry["minimum"] = self.info.ge
        if self.info.le is not None:
            entry["maximum"] = self.info.le
        if self.info.description:
            entry["description"] = self.info.description
        entry.update(self.info.schema_extras())
        return entry


class ActionChunk(Actions):
    """Base for the chunk of actions a policy returns, with its columns declared as fields.

    Subclass with annotated fields, each a :data:`Column` (one column) or
    :data:`Columns` with a ``length`` (that many columns), and use
    :func:`~reactor_runtime.apps.robot.RobotField` as a field's default to
    attach a range and robot metadata. Pass ``period_ms`` and, optionally,
    ``horizon`` as class arguments::

        class DroidActions(ActionChunk, period_ms=66.7, horizon=15):
            joint_position: Columns = RobotField(unit="rad", mode="absolute", length=7)
            gripper: Column = RobotField(unit="fraction", mode="absolute", open=0.0, closed=1.0)


        class Policy(ReactorRobotApp):
            actions: DroidActions

            def generate(self, obs: Observation, /) -> DroidActions:
                out = self.model(obs)  # (15, 8)
                return DroidActions(joint_position=out[:, :7], gripper=out[:, 7])

    The constructor takes each field as a block with one row per action: a
    ``(rows, n)`` array for a :data:`Columns` field, a ``(rows,)`` or
    ``(rows, 1)`` array for a :data:`Column` field. Reading the field back
    gives the same block, as a read-only array.

    A chunk is an :class:`~reactor_runtime.apps.robot.Actions` whose columns
    are the fields in declaration order, named ``<field>.<item>`` (or
    ``<field>`` for a :data:`Column`), and whose ``dt_ms`` is ``period_ms``. A
    subclass inherits the fields of its parent and appends its own; it may pass
    another ``period_ms`` or ``horizon``.

    Raises:
        TypeError: When the class is defined: a field is not a :data:`Column`
            or :data:`Columns`, a :data:`Columns` field has no ``length``, or a
            :data:`Column` field has a ``length`` other than 1, a field has a
            default, or a field takes the name of an attribute of
            :class:`~reactor_runtime.apps.robot.Actions`. When a chunk is
            built: a field is missing or unknown, or a block holds something
            other than numbers.
        ValueError: When the class is defined: ``period_ms`` is not a finite
            number above 0, or ``horizon`` is not an ``int`` of 1 or more.
            When a chunk is built: the class has no ``period_ms``, a block has
            the wrong shape, the fields have different row counts, the rows
            differ from ``horizon``, or a value is outside its field's range.
    """

    period_ms: ClassVar[float | None] = None
    horizon: ClassVar[int | None] = None
    __chunk_groups__: ClassVar[tuple[ChunkGroup, ...]] = ()

    def __init_subclass__(
        cls, *, period_ms: float | None = None, horizon: int | None = None, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        if period_ms is not None:
            cls.period_ms = _as_period(cls.__qualname__, period_ms)
        if horizon is not None:
            cls.horizon = _as_horizon(cls.__qualname__, horizon)
        groups = list(cls.__chunk_groups__)
        start = groups[-1].stop if groups else 0
        annotations = own_annotations(cls)
        try:
            hints = get_type_hints(cls)
        except Exception:
            hints = {}
        for name in annotations:
            annotation = hints.get(name, annotations[name])
            if get_origin(annotation) is ClassVar or annotation is ClassVar:
                continue
            if name in _RESERVED or name.startswith("_"):
                raise TypeError(
                    f"{cls.__qualname__}: a chunk field cannot be named {name!r}, the name of "
                    "an Actions attribute or a private name"
                )
            raw = cls.__dict__.get(name)
            info = raw if isinstance(raw, FieldInfo) else RobotFieldInfo()
            if raw is not None and not isinstance(raw, FieldInfo):
                raise TypeError(
                    f"{cls.__qualname__}.{name}: a chunk field has no default; declare it "
                    "with RobotField(...)"
                )
            if info.default is not NO_DEFAULT:
                raise TypeError(f"{cls.__qualname__}.{name}: a chunk field has no default")
            width = _width(cls.__qualname__, name, annotation, info)
            group = ChunkGroup(
                name=name,
                info=info,
                start=start,
                stop=start + (width or 1),
                scalar=width is None,
            )
            groups = [existing for existing in groups if existing.name != name]
            groups.append(group)
            start = group.stop
            if name in cls.__dict__:
                delattr(cls, name)
            setattr(cls, name, _Block(group))
        # A redeclared field moves to the end, so the columns are laid out again in order.
        laid: list[ChunkGroup] = []
        column = 0
        for group in groups:
            width = group.stop - group.start
            laid.append(ChunkGroup(group.name, group.info, column, column + width, group.scalar))
            setattr(cls, group.name, _Block(laid[-1]))
            column += width
        cls.__chunk_groups__ = tuple(laid)

    def __init__(self, *, extra: Mapping[str, Any] | None = None, **blocks: Any) -> None:
        """Build the chunk from one block per field, and check it against the fields."""
        cls = type(self)
        if cls.period_ms is None:
            raise ValueError(f"{cls.__qualname__} has no period_ms; pass it as a class argument")
        groups = cls.__chunk_groups__
        if not groups:
            raise TypeError(f"{cls.__qualname__} declares no fields")
        unknown = sorted(set(blocks) - {group.name for group in groups})
        if unknown:
            raise TypeError(f"{cls.__qualname__} has no field {', '.join(map(repr, unknown))}")
        columns: list[np.ndarray] = []
        rows: int | None = None
        for group in groups:
            if group.name not in blocks:
                raise TypeError(f"{cls.__qualname__}: missing the {group.name!r} block")
            block = _as_block(cls.__qualname__, group, blocks[group.name])
            if rows is None:
                rows = block.shape[0]
            elif block.shape[0] != rows:
                raise ValueError(
                    f"{cls.__qualname__}: the {group.name!r} block has {block.shape[0]} rows, "
                    f"the other fields have {rows}"
                )
            _check_range(cls.__qualname__, group, block)
            columns.append(block)
        assert rows is not None
        if cls.horizon is not None and rows != cls.horizon:
            raise ValueError(
                f"{cls.__qualname__}: the chunk has {rows} rows, its horizon is {cls.horizon}"
            )
        names = [name for group in groups for name in group.column_names()]
        super().__init__(np.hstack(columns), dt_ms=cls.period_ms, names=names, extra=extra)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Pickle the chunk as its class and its table, so it crosses a process as its type."""
        return (_rebuild, (type(self), self.chunk, dict(self.extra)))

    @classmethod
    def groups(cls) -> tuple[ChunkGroup, ...]:
        """Return the fields of the chunk as groups of columns, in order."""
        return cls.__chunk_groups__

    @classmethod
    def column_count(cls) -> int:
        """Return the number of columns of each row."""
        return cls.__chunk_groups__[-1].stop if cls.__chunk_groups__ else 0

    @classmethod
    def schema_extras(cls) -> dict[str, Any]:
        """Return the column layout as the ``x-reactor-*`` keys of the ``chunk`` field."""
        extras: dict[str, Any] = {
            "x-reactor-period-ms": cls.period_ms,
            "x-reactor-groups": [group.schema() for group in cls.__chunk_groups__],
            "x-reactor-columns": [
                name for group in cls.__chunk_groups__ for name in group.column_names()
            ],
        }
        if cls.horizon is not None:
            extras["x-reactor-horizon"] = cls.horizon
        return extras


class _Block:
    """Read one field of a chunk as its block of columns."""

    def __init__(self, group: ChunkGroup) -> None:
        self._group = group

    def __get__(self, instance: ActionChunk | None, owner: type) -> Any:
        if instance is None:
            return self
        if self._group.scalar:
            return instance.chunk[:, self._group.start]
        return instance.chunk[:, self._group.start : self._group.stop]


def _rebuild(cls: type[ActionChunk], chunk: np.ndarray, extra: dict[str, Any]) -> ActionChunk:
    """Build an :class:`ActionChunk` of *cls* back from its table, for unpickling."""
    blocks = {
        group.name: chunk[:, group.start] if group.scalar else chunk[:, group.start : group.stop]
        for group in cls.__chunk_groups__
    }
    return cls(extra=extra, **blocks)


def _width(owner: str, name: str, annotation: Any, info: FieldInfo) -> int | None:
    """Return the columns of a :data:`Columns` field, or ``None`` for a :data:`Column` field."""
    if annotation is Column:
        if info.min_length not in (None, 1) or info.max_length not in (None, 1):
            raise TypeError(f"{owner}.{name}: a Column field is one value per row")
        return None
    if annotation is Columns:
        if info.min_length is None or info.min_length != info.max_length:
            raise TypeError(
                f"{owner}.{name}: a Columns field needs a length; declare it with "
                "RobotField(length=...)"
            )
        return info.min_length
    raise TypeError(f"{owner}.{name}: a chunk field is a Column or Columns, got {annotation!r}")


def _as_block(owner: str, group: ChunkGroup, value: Any) -> np.ndarray:
    """Return one field's block as a 2-D ``float64`` array of the field's width."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{owner}: the {group.name!r} block holds numbers only: {exc}") from exc
    if array.dtype.kind not in "iuf":
        raise TypeError(
            f"{owner}: the {group.name!r} block holds numbers only, got values of type "
            f"{array.dtype}"
        )
    width = group.stop - group.start
    if group.scalar and array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[1] != width or array.shape[0] == 0:
        expected = "(rows,) or (rows, 1)" if group.scalar else f"(rows, {width})"
        raise ValueError(
            f"{owner}: the {group.name!r} block must have the shape {expected}, got {array.shape}"
        )
    return array.astype(np.float64, copy=False)


def _check_range(owner: str, group: ChunkGroup, block: np.ndarray) -> None:
    """Refuse a block with a value outside its field's ``ge`` and ``le``."""
    low, high = group.info.ge, group.info.le
    if low is not None and (block < low).any():
        raise ValueError(f"{owner}: the {group.name!r} block has a value below {low}")
    if high is not None and (block > high).any():
        raise ValueError(f"{owner}: the {group.name!r} block has a value above {high}")


def _as_period(owner: str, period_ms: float) -> float:
    """Return *period_ms* as a float, refusing one that is not finite and above 0."""
    if isinstance(period_ms, bool) or not isinstance(period_ms, numbers.Real):
        raise ValueError(f"{owner}: period_ms must be a number, got {period_ms!r}")
    value = float(period_ms)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{owner}: period_ms must be a finite number above 0, got {period_ms}")
    return value


def _as_horizon(owner: str, horizon: int) -> int:
    """Return *horizon*, refusing one that is not an ``int`` of 1 or more."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"{owner}: horizon must be an int of 1 or more, got {horizon!r}")
    return horizon
