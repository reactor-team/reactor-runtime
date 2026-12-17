"""The robot state a policy reads, declared as a type: :class:`Proprio` and :func:`RobotField`.

A policy names the shape of the state its robot sends with each capture as a
:class:`Proprio` subclass, and declares it with a ``proprio`` annotation on
its :class:`~reactor_runtime.apps.robot.ReactorRobotApp`. The ``observe``
command of that class then takes the type as its ``state``: the contract checks
each state before the policy sees it, and the model's schema shows the fields,
their constraints and their robot metadata in the ``observe`` request body.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, dataclass_transform, get_type_hints

from reactor_runtime.core.fields import (
    NO_DEFAULT,
    FieldInfo,
    own_annotations,
    raise_if_default_invalid,
    raise_if_default_not_static,
)
from reactor_runtime.core.typespec import TypeSpec

_MISSING = object()


@dataclass(frozen=True)
class RobotFieldInfo(FieldInfo):
    """A field's constraints, plus what a robot value means.

    Build instances with :func:`RobotField` rather than constructing directly.
    Each set attribute renders as an ``x-reactor-*`` key on the field's schema,
    so a client reads the meaning of a value where it reads its type.

    Attributes:
        unit: The unit of the value, such as ``"rad"``, ``"m"`` or
            ``"fraction"``. Rendered as ``x-reactor-unit``.
        frame: The coordinate frame a pose or a position is in, such as
            ``"base"``. Rendered as ``x-reactor-frame``.
        rotation: How a rotation is written, such as ``"quat_wxyz"``.
            Rendered as ``x-reactor-rotation``.
        open: The value of a gripper when it is open. Rendered as
            ``x-reactor-open``.
        closed: The value of a gripper when it is closed. Rendered as
            ``x-reactor-closed``.
        items: The name of each item of a list value, in order, such as
            ``("j1", ..., "j7")``. Rendered as ``x-reactor-items``.
    """

    unit: str | None = None
    frame: str | None = None
    rotation: str | None = None
    open: float | None = None
    closed: float | None = None
    items: tuple[str, ...] | None = None

    def schema_extras(self) -> dict[str, Any]:
        """Return each robot attribute that is set, as an ``x-reactor-*`` key."""
        extras: dict[str, Any] = {}
        for name in ("unit", "frame", "rotation", "open", "closed"):
            value = getattr(self, name)
            if value is not None:
                extras[f"x-reactor-{name}"] = value
        if self.items is not None:
            extras["x-reactor-items"] = list(self.items)
        return extras


def RobotField(  # noqa: N802 — a capitalised factory reads as a type in field declarations
    default: Any = NO_DEFAULT,
    *,
    description: str | None = None,
    ge: int | float | None = None,
    le: int | float | None = None,
    length: int | None = None,
    unit: str | None = None,
    frame: str | None = None,
    rotation: str | None = None,
    open: float | None = None,
    closed: float | None = None,
    items: Sequence[str] | None = None,
) -> Any:
    """Declare a field of a :class:`Proprio`: its constraints and what its value means.

    Use as the default of a :class:`Proprio` field. ``ge`` and ``le`` bound a
    number, or each item of a list of numbers. The return type is ``Any`` so
    the call can stand in as the default of a field of any annotated type.

    Args:
        default: Default value for the field. With none, the robot must send
            the field in each state.
        description: Human-readable description, surfaced in the schema.
        ge: Minimum allowed value, inclusive. On a list, each item's minimum.
        le: Maximum allowed value, inclusive. On a list, each item's maximum.
        length: The exact number of items of a list value.
        unit: The unit of the value, such as ``"rad"``.
        frame: The coordinate frame of the value, such as ``"base"``.
        rotation: How a rotation is written, such as ``"quat_wxyz"``.
        open: The value of a gripper when it is open.
        closed: The value of a gripper when it is closed.
        items: The name of each item of a list value, in order. When ``length``
            is not given, it is the number of names.

    Returns:
        A :class:`RobotFieldInfo` carrying the default, the constraints and the
        robot metadata.

    Raises:
        TypeError: ``items`` is a single string, or a name is not a string.
        ValueError: ``length`` is less than 1, ``items`` names an item twice,
            ``items`` and ``length`` disagree, or ``open`` or ``closed`` is not
            finite.
    """
    names = _as_items(items)
    if names is not None:
        if length is None:
            length = len(names)
        elif length != len(names):
            raise ValueError(f"RobotField: items names {len(names)} items, but length is {length}")
    if length is not None and length < 1:
        raise ValueError(f"RobotField: length must be at least 1, got {length}")
    for name, value in (("open", open), ("closed", closed)):
        if value is not None and not math.isfinite(value):
            raise ValueError(f"RobotField: {name} must be a finite number, got {value}")
    return RobotFieldInfo(
        default=default,
        description=description,
        ge=ge,
        le=le,
        min_length=length,
        max_length=length,
        unit=unit,
        frame=frame,
        rotation=rotation,
        open=open,
        closed=closed,
        items=names,
    )


def _as_items(items: Sequence[str] | None) -> tuple[str, ...] | None:
    """Return *items* as a tuple of distinct names, or ``None``."""
    if items is None:
        return None
    if isinstance(items, str):
        raise TypeError("RobotField: items is a sequence of item names, got a single string")
    names = tuple(items)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"RobotField: an item name must be a string, got {name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"RobotField: items names an item twice: {list(names)}")
    return names


def _split(info: FieldInfo) -> tuple[FieldInfo | None, FieldInfo | None]:
    """Split a list field's constraints into the list's own and its items'.

    ``ge`` and ``le`` bound each item of a list; the length and the rest stay
    on the list.
    """
    if info.ge is None and info.le is None:
        return info, None
    item = FieldInfo(ge=info.ge, le=info.le)
    return dataclasses.replace(info, ge=None, le=None), item


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(RobotField,))
class Proprio:
    """Base for the robot state a policy reads with each capture.

    Subclass with annotated fields, each a number, a bool, a string or a list
    of numbers, and use :func:`RobotField` as a field's default to attach
    constraints and robot metadata. Declaring the subclass turns it into a
    frozen dataclass whose fields are keyword-only, so the constructor reads
    ``DroidProprio(joint_position=[...], gripper=0.0)``. A subclass inherits
    every field of its parents and may add more; a field it declares again
    replaces the parent's.

    A policy declares the type with a ``proprio`` annotation::

        class DroidProprio(Proprio):
            joint_position: list[float] = RobotField(unit="rad", length=7)
            gripper: float = RobotField(unit="fraction", ge=0.0, le=1.0, open=0.0, closed=1.0)


        class Policy(ReactorRobotApp):
            proprio: DroidProprio

    A field declared without a default is required in every state the robot
    sends. A state with a field the type does not declare is refused.

    Raises:
        TypeError: A field's type is not one the contract supports, a field
            name starts with an underscore, or a default is mutable or breaks
            its own constraints.
    """

    __proprio_window__: ClassVar[type | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        annotations = own_annotations(cls)
        try:
            hints = get_type_hints(cls, include_extras=True)
        except Exception:
            hints = {}
        declared: dict[str, Any] = {}
        for name in list(annotations):
            annotation = hints.get(name, annotations[name])
            if name.startswith("_"):
                raise TypeError(
                    f"{cls.__qualname__}: field '{name}' starts with an underscore; every "
                    "field of a Proprio is a value the robot sends"
                )
            raw = cls.__dict__.get(name, _MISSING)
            if isinstance(raw, FieldInfo):
                declared[name] = _annotate(annotation, raw)
                if raw.default is NO_DEFAULT:
                    delattr(cls, name)
                else:
                    raise_if_default_invalid(cls.__qualname__, name, raw.default, raw)
                    setattr(cls, name, raw.default)
            else:
                if raw is not _MISSING:
                    raise_if_default_not_static(cls.__qualname__, name, raw)
                declared[name] = annotation
        cls.__annotations__ = declared
        dataclasses.dataclass(cls, frozen=True, kw_only=True)
        try:
            TypeSpec.of(cls)
        except TypeError as exc:
            raise TypeError(f"{cls.__qualname__}: {exc}") from None
        cls.__proprio_window__ = None

    @classmethod
    def window(cls) -> type:
        """Return the frozen dataclass that holds this state over a history window.

        It has the same fields, each a list of the field's value at each
        instant of the window, oldest first, and ``None`` at an instant whose
        state lacks the field. A policy with ``history`` above 1 reads it as
        ``obs.proprio``.
        """
        window = cls.__dict__.get("__proprio_window__")
        if window is None:
            window = dataclasses.make_dataclass(
                f"{cls.__name__}Window",
                [(field.name, list[Any]) for field in dataclasses.fields(cls)],
                frozen=True,
                kw_only=True,
            )
            window.__module__ = cls.__module__
            cls.__proprio_window__ = window
        return window


def _annotate(annotation: Any, info: FieldInfo) -> Any:
    """Return *annotation* with *info*'s constraints placed where they apply."""
    own, item = _split(info)
    base = annotation
    if item is not None and getattr(annotation, "__origin__", None) is list:
        (item_type,) = annotation.__args__
        base = list[Annotated[item_type, item]]
    elif item is not None:
        own = info
    return Annotated[base, own]


def as_mapping(state: Any) -> dict[str, Any]:
    """Return a :class:`Proprio` instance, or a mapping, as a plain dict of its fields."""
    if dataclasses.is_dataclass(state) and not isinstance(state, type):
        return {field.name: getattr(state, field.name) for field in dataclasses.fields(state)}
    return dict(state)
