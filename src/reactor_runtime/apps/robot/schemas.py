"""What a robot policy reads as state and returns as actions: the state and action schemas.

A policy declares the robot state it reads with a :class:`StateSchema` of
:class:`StateValue` groups, and the columns of the chunk it returns with an
:class:`ActionSchema` of :class:`Action` groups, as the ``state_schema`` and
``action_schema`` class attributes of
:class:`~reactor_runtime.apps.robot.ReactorRobotApp`::

    class CosmosDroid(ReactorRobotApp):
        embodiment = DROID
        state_schema = StateSchema([
            StateValue("joint_position", unit="rad"),
            StateValue("gripper", unit="fraction", open=0.0, closed=1.0),
        ])
        action_schema = ActionSchema(
            period_ms=66.7,
            horizon=15,
            actions=[
                Action("joint_position", unit="rad", mode="absolute"),
                Action("gripper", unit="fraction", mode="absolute", open=0.0, closed=1.0),
            ],
        )

Each group is a named run of numbers. The schema classes keep what the author
wrote; the class resolves each group against its ``embodiment`` when it is
defined, into a :class:`Group` with one item name per number, and refuses a
schema that does not resolve with a ``TypeError`` naming the class and the
field.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import Any

from reactor_runtime.apps.robot.embodiment import Embodiment

UNITS = ("rad", "deg", "m", "m/s", "rad/s", "fraction", "none")
"""The units a group's numbers may be in."""

MODES = ("absolute", "delta")
"""How an action group's numbers apply: as the target itself, or added to the current value."""

ROTATIONS: dict[str, tuple[str, ...]] = {
    "quat_wxyz": ("qw", "qx", "qy", "qz"),
    "quat_xyzw": ("qx", "qy", "qz", "qw"),
    "axis_angle": ("rx", "ry", "rz"),
    "rot6d": ("r1", "r2", "r3", "r4", "r5", "r6"),
    "euler_xyz": ("roll", "pitch", "yaw"),
}
"""The rotation forms an ``ee_pose`` may take, with the item names each gives its numbers."""

STANDARD_NAMES = ("joint_position", "joint_velocity", "ee_pose", "gripper", "base_velocity")
"""The group names the runtime knows, each also with a ``left_`` or ``right_`` prefix.

A standard name may leave ``items`` out, except ``base_velocity``:
``joint_position`` and ``joint_velocity`` take ``j1`` to ``jN``, one per joint
of an arm of the class's ``embodiment``; ``gripper`` takes ``("gripper",)``;
and ``ee_pose`` takes ``x``, ``y``, ``z`` and the items of its ``rotation``
(:data:`ROTATIONS`).
"""

_PREFIXES = ("left_", "right_")


@dataclass(frozen=True)
class StateValue:
    """One named group of numbers in the robot state.

    Attributes:
        name: The group's name, its key in the ``state`` object the robot
            sends. One of :data:`STANDARD_NAMES`, with or without a ``left_``
            or ``right_`` prefix, or a name of the policy's own.
        unit: The unit of every number in the group, one of :data:`UNITS`.
        items: The name of each number, in order: the group holds as many
            numbers as it has items. ``None``, the default, takes the items a
            standard name gives (:data:`STANDARD_NAMES`); a name of the
            policy's own, or ``base_velocity``, must set them.
        limits: The range each number lies in: one ``(low, high)`` pair for
            every number, or one pair per item. ``None``, the default, is no
            range.
        frame: The frame of reference the numbers are in, such as
            ``"base"``. Required on an ``ee_pose``; ``None`` by default.
        rotation: How an ``ee_pose`` holds its rotation, one of
            :data:`ROTATIONS`. Required on an ``ee_pose`` and refused on any
            other group.
        open: The gripper value when fully open. Set together with
            ``closed``, on a ``gripper`` group only.
        closed: The gripper value when fully closed. Set together with
            ``open``, and different from it.
    """

    name: str
    _: KW_ONLY
    unit: str
    items: Sequence[str] | None = None
    limits: Sequence[float] | Sequence[Sequence[float]] | None = None
    frame: str | None = None
    rotation: str | None = None
    open: float | None = None
    closed: float | None = None


@dataclass(frozen=True)
class Action:
    """One named group of columns in a chunk of actions.

    Every field but ``mode`` means what it means on :class:`StateValue`.

    Attributes:
        name: The group's name, as on :class:`StateValue`.
        unit: The unit of every column in the group, one of :data:`UNITS`.
        mode: How the robot applies the columns, one of :data:`MODES`:
            ``"absolute"``, as the target itself, or ``"delta"``, added to
            the current value. Required.
        items: The name of each column, in order, as on :class:`StateValue`.
        limits: The range of each column, as on :class:`StateValue`.
        frame: The frame of reference, as on :class:`StateValue`.
        rotation: The rotation form of an ``ee_pose``, as on
            :class:`StateValue`.
        open: The gripper value when fully open, as on :class:`StateValue`.
        closed: The gripper value when fully closed, as on :class:`StateValue`.
    """

    name: str
    _: KW_ONLY
    unit: str
    mode: str
    items: Sequence[str] | None = None
    limits: Sequence[float] | Sequence[Sequence[float]] | None = None
    frame: str | None = None
    rotation: str | None = None
    open: float | None = None
    closed: float | None = None


@dataclass(frozen=True)
class StateSchema:
    """The robot state a policy reads: its groups, in order.

    Attributes:
        values: The groups, one :class:`StateValue` each, at least one, no
            name twice.
    """

    values: Sequence[StateValue]


@dataclass(frozen=True)
class ActionSchema:
    """The chunk a policy returns: its period, its length and its column groups.

    The chunk's columns are the items of each group, group after group, in
    the order of ``actions``.

    Attributes:
        period_ms: Milliseconds between two rows of the chunk. A finite
            number above 0.
        actions: The groups, one :class:`Action` each, at least one, no name
            twice.
        horizon: How many rows a chunk holds, or ``None``, the default, when
            it varies. An ``int`` above 0.
    """

    period_ms: float
    actions: Sequence[Action]
    horizon: int | None = None


@dataclass(frozen=True)
class Group:
    """A state or action group resolved against the class's embodiment.

    Attributes:
        name: The group's name.
        unit: The unit of its numbers.
        items: The name of each number, in order; one or more.
        limits: One ``(low, high)`` pair per item, or ``None`` for no range.
        frame: The frame of reference, or ``None``.
        rotation: The rotation form of an ``ee_pose``, or ``None``.
        open: The gripper value when fully open, or ``None``.
        closed: The gripper value when fully closed, or ``None``.
        mode: How an action group applies, or ``None`` for a state group.
    """

    name: str
    unit: str
    items: tuple[str, ...]
    limits: tuple[tuple[float, float], ...] | None = None
    frame: str | None = None
    rotation: str | None = None
    open: float | None = None
    closed: float | None = None
    mode: str | None = None


def resolve_state(owner: str, schema: object, embodiment: Embodiment | None) -> tuple[Group, ...]:
    """Return the groups of a class's ``state_schema``, resolved against its embodiment.

    Returns:
        The groups in order, or ``()`` when *schema* is ``None``.

    Raises:
        TypeError: *schema* is neither ``None`` nor a :class:`StateSchema`, or
            a group does not resolve; the message names *owner* and the field.
    """
    if schema is None:
        return ()
    where = f"{owner}.state_schema"
    if not isinstance(schema, StateSchema):
        raise TypeError(f"{where} must be a StateSchema or None, got {schema!r}")
    return _resolve_all(where, schema.values, StateValue, embodiment)


def resolve_actions(owner: str, schema: object, embodiment: Embodiment | None) -> tuple[Group, ...]:
    """Return the groups of a class's ``action_schema``, resolved against its embodiment.

    Returns:
        The groups in column order, or ``()`` when *schema* is ``None``.

    Raises:
        TypeError: *schema* is neither ``None`` nor an :class:`ActionSchema`,
            ``period_ms`` is not a finite number above 0, ``horizon`` is
            neither ``None`` nor an ``int`` above 0, or a group does not
            resolve; the message names *owner* and the field.
    """
    if schema is None:
        return ()
    where = f"{owner}.action_schema"
    if not isinstance(schema, ActionSchema):
        raise TypeError(f"{where} must be an ActionSchema or None, got {schema!r}")
    period = schema.period_ms
    if not _is_number(period) or not math.isfinite(period) or period <= 0:
        raise TypeError(f"{where}.period_ms must be a finite number above 0, got {period!r}")
    horizon = schema.horizon
    if horizon is not None and (
        isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1
    ):
        raise TypeError(f"{where}.horizon must be None or an int above 0, got {horizon!r}")
    return _resolve_all(where, schema.actions, Action, embodiment)


def _resolve_all(
    where: str,
    values: object,
    kind: type[StateValue] | type[Action],
    embodiment: Embodiment | None,
) -> tuple[Group, ...]:
    """Resolve every group of a schema, refusing an empty one or a name used twice."""
    if isinstance(values, str) or not isinstance(values, Sequence) or not values:
        raise TypeError(f"{where} must hold a non-empty list of {kind.__name__}, got {values!r}")
    groups: list[Group] = []
    for value in values:
        if not isinstance(value, kind):
            raise TypeError(f"{where} holds {value!r}; every entry must be of type {kind.__name__}")
        group = _resolve(where, value, embodiment)
        if any(seen.name == group.name for seen in groups):
            raise TypeError(f"{where} names the group {group.name!r} twice")
        groups.append(group)
    return tuple(groups)


def _resolve(where: str, value: StateValue | Action, embodiment: Embodiment | None) -> Group:
    """Check one group and return it with its items and limits filled in."""
    name = value.name
    if not isinstance(name, str) or not name:
        raise TypeError(f"{where} has a group whose name is not a non-empty string: {name!r}")
    at = f"{where}[{name!r}]"
    base = _standard_base(name)
    if value.unit not in UNITS:
        raise TypeError(f"{at}.unit must be one of {', '.join(UNITS)}, got {value.unit!r}")
    mode = value.mode if isinstance(value, Action) else None
    if isinstance(value, Action) and mode not in MODES:
        raise TypeError(f"{at}.mode must be one of {', '.join(MODES)}, got {mode!r}")
    rotation = value.rotation
    if rotation is not None and base != "ee_pose":
        raise TypeError(f"{at}.rotation is set, but only an ee_pose group has a rotation")
    if rotation is not None and rotation not in ROTATIONS:
        raise TypeError(f"{at}.rotation must be one of {', '.join(ROTATIONS)}, got {rotation!r}")
    if base == "ee_pose" and rotation is None:
        raise TypeError(f"{at}.rotation is required on an ee_pose group")
    frame = value.frame
    if frame is not None and (not isinstance(frame, str) or not frame):
        raise TypeError(f"{at}.frame must be None or a non-empty string, got {frame!r}")
    if base == "ee_pose" and frame is None:
        raise TypeError(f"{at}.frame is required on an ee_pose group")
    _check_gripper(at, base, value.open, value.closed)
    items = _items(at, base, value.items, rotation, embodiment)
    return Group(
        name=name,
        unit=value.unit,
        items=items,
        limits=_limits(at, value.limits, len(items)),
        frame=frame,
        rotation=rotation,
        open=value.open,
        closed=value.closed,
        mode=mode,
    )


def _standard_base(name: str) -> str | None:
    """Return the standard name *name* is, its prefix aside, or ``None`` for a name of its own."""
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    return name if name in STANDARD_NAMES else None


def _check_gripper(at: str, base: str | None, open_: object, closed: object) -> None:
    """Refuse ``open`` and ``closed`` unless both are set, on a gripper, and differ."""
    if open_ is None and closed is None:
        return
    if base != "gripper":
        raise TypeError(f"{at}.open and .closed are set, but only a gripper group has them")
    if not _is_number(open_) or not _is_number(closed):
        raise TypeError(f"{at}.open and .closed must both be numbers, got {open_!r} and {closed!r}")
    if open_ == closed:
        raise TypeError(f"{at}.open and .closed must differ, both are {open_!r}")


def _items(
    at: str,
    base: str | None,
    items: object,
    rotation: str | None,
    embodiment: Embodiment | None,
) -> tuple[str, ...]:
    """Return the group's items: those the author wrote, or those its standard name gives."""
    if items is not None:
        if isinstance(items, str) or not isinstance(items, Sequence) or not items:
            raise TypeError(f"{at}.items must be a non-empty list of names, got {items!r}")
        named = tuple(item for item in items if isinstance(item, str) and item)
        if len(named) != len(items):
            raise TypeError(f"{at}.items must hold non-empty strings, got {list(items)}")
        if len(set(named)) != len(named):
            raise TypeError(f"{at}.items names an item twice: {list(named)}")
        return named
    if base is None or base == "base_velocity":
        raise TypeError(f"{at}.items is required: the runtime derives no items for this name")
    if base == "gripper":
        return ("gripper",)
    if base == "ee_pose":
        assert rotation is not None
        return ("x", "y", "z", *ROTATIONS[rotation])
    if embodiment is None:
        raise TypeError(
            f"{at}.items is required: the class declares no embodiment to count its joints"
        )
    return tuple(f"j{joint}" for joint in range(1, embodiment.arm_joints + 1))


def _limits(at: str, limits: object, count: int) -> tuple[tuple[float, float], ...] | None:
    """Return one ``(low, high)`` pair per item, from one pair for all or one per item."""
    if limits is None:
        return None
    if isinstance(limits, str) or not isinstance(limits, Sequence):
        raise TypeError(f"{at}.limits must be a (low, high) pair or a list of them")
    pairs = [limits] * count if limits and _is_number(limits[0]) else list(limits)
    if len(pairs) != count:
        raise TypeError(
            f"{at}.limits holds {len(pairs)} pairs for {count} items; give one pair for all "
            "or one per item"
        )
    resolved: list[tuple[float, float]] = []
    for pair in pairs:
        if isinstance(pair, str) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise TypeError(f"{at}.limits holds {pair!r}, which is not a (low, high) pair")
        low, high = _as_finite(pair[0]), _as_finite(pair[1])
        if low is None or high is None:
            raise TypeError(f"{at}.limits holds {pair!r}, which is not a (low, high) pair")
        if low > high:
            raise TypeError(f"{at}.limits holds ({low}, {high}), whose low is above its high")
        resolved.append((low, high))
    return tuple(resolved)


def _as_finite(value: object) -> float | None:
    """Return *value* as a float when it is a finite real number, else ``None``."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        # A JSON integer has no size limit, so a client may send one no float holds.
        return None
    return number if math.isfinite(number) else None


def _is_number(value: object) -> bool:
    """Return whether *value* is a real number other than a boolean."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def robot_section(
    embodiment: Embodiment | None,
    state: tuple[Group, ...],
    actions: ActionSchema | None,
    action_groups: tuple[Group, ...],
) -> dict[str, Any] | None:
    """Return the ``x-reactor.robot`` section of a class's schema, or ``None`` when it has none.

    The section holds ``embodiment``, ``state`` and ``actions``, each only
    when the class declares it. Every group lists its resolved ``items``; an
    action group also its ``start`` and ``stop`` column, ``stop`` exclusive,
    and ``actions`` the chunk's total ``columns``.
    """
    section: dict[str, Any] = {}
    if embodiment is not None:
        section["embodiment"] = {
            "name": embodiment.name,
            "cameras": list(embodiment.cameras),
            "arms": embodiment.arms,
            "arm_joints": embodiment.arm_joints,
            **({"gripper": embodiment.gripper} if embodiment.gripper is not None else {}),
        }
    if state:
        section["state"] = [_group_entry(group) for group in state]
    if actions is not None:
        groups: list[dict[str, Any]] = []
        start = 0
        for group in action_groups:
            stop = start + len(group.items)
            groups.append({**_group_entry(group), "start": start, "stop": stop})
            start = stop
        section["actions"] = {
            "period_ms": float(actions.period_ms),
            **({"horizon": actions.horizon} if actions.horizon is not None else {}),
            "columns": start,
            "groups": groups,
        }
    return section or None


def _group_entry(group: Group) -> dict[str, Any]:
    """Return *group* as a JSON object, leaving out the fields it does not set."""
    entry: dict[str, Any] = {"name": group.name, "unit": group.unit}
    if group.mode is not None:
        entry["mode"] = group.mode
    entry["items"] = list(group.items)
    if group.limits is not None:
        entry["limits"] = [list(pair) for pair in group.limits]
    for key in ("frame", "rotation", "open", "closed"):
        value = getattr(group, key)
        if value is not None:
            entry[key] = value
    return entry


def state_error(groups: tuple[Group, ...], state: Mapping[str, Any]) -> str | None:
    """Return why *state* does not match the state *groups*, or ``None`` when it does.

    Each group must be a key of *state* whose value holds one finite number
    per item, as a JSON array, or as a bare number for a group of one item,
    and each number must lie within the group's limits, bounds included.
    Keys that name no group are not checked.
    """
    for group in groups:
        if group.name not in state:
            return f"the state lacks the {group.name!r} group"
        value = state[group.name]
        numbers_ = [value] if len(group.items) == 1 and _is_number(value) else value
        if isinstance(numbers_, str) or not isinstance(numbers_, Sequence):
            return (
                f"the state's {group.name!r} group must be a list of {len(group.items)} "
                f"numbers, got {value!r}"
            )
        if len(numbers_) != len(group.items):
            return (
                f"the state's {group.name!r} group holds {len(numbers_)} values, "
                f"but has {len(group.items)} items ({', '.join(group.items)})"
            )
        for index, (item, raw) in enumerate(zip(group.items, numbers_, strict=True)):
            number = _as_finite(raw)
            if number is None:
                return f"the state's {group.name!r} item {item!r} is not a finite number: {raw!r}"
            if group.limits is not None:
                low, high = group.limits[index]
                if not low <= number <= high:
                    return (
                        f"the state's {group.name!r} item {item!r} is {number}, outside its "
                        f"limits [{low}, {high}]"
                    )
    return None


def column_names(groups: tuple[Group, ...]) -> tuple[str, ...]:
    """Return the name of every column the action *groups* make: ``<group>.<item>``, in order."""
    return tuple(f"{group.name}.{item}" for group in groups for item in group.items)
