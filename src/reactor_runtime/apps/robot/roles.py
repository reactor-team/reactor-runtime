"""The parts a client plays in a robot session: :class:`Role`, ``join`` and ``joined``.

Every connection of a robot session plays one role, named by the class's
``roles`` setting. A connection takes its role with the built-in ``join``
command and is answered with ``joined``, sent to that connection only::

    {"type": "join", "data": {"role": "robot"}}
    {"type": "joined", "data": {
        "role": "robot", "step": true, "history": 1, "period_us": null,
        "commands": ["observe", "executed", "join", "clock_offset", "get_robot_status",
                     "start_episode", "end_episode", "reset"]}}

A robot may say what it is with an optional ``embodiment`` object, its
``name`` and, optionally, its ``cameras``::

    {"type": "join", "data": {"role": "robot",
        "embodiment": {"name": "droid", "cameras": ["wrist", "exterior_1", "exterior_2"]}}}

When the class declares an ``embodiment`` too, the two must match: the same
name, and every camera the class declares among the robot's ``cameras``, when
the robot sends them. A mismatch is refused with :data:`EMBODIMENT_MISMATCH`
and a reason naming both, and the connection may join again. When either side
has no embodiment, nothing is checked. An ``embodiment`` that is not an object
with a string ``name``, or whose ``cameras`` is neither missing, ``null``, nor
a list of strings, is refused with ``invalid_command``; ``null`` means the same
as leaving ``cameras`` out.

``join`` is a connection's first command, sent once: any other command
before it is refused with :data:`NOT_JOINED`, and a second ``join`` with
:data:`ALREADY_JOINED`. The runtime's own connection, which sends a
session's starting input and relays a LiveKit room's signals, never joins and
plays the class's ``default_role``.

A robot policy names the roles that may send each of its commands with this
module's :func:`event` and :func:`InputField`, the runtime's own with one more
argument, ``roles``. A state class whose fields use this :func:`InputField`
derives from :class:`RobotState`, so type checkers read them as fields::

    from reactor_runtime.apps.robot import InputField, ReactorRobotApp, RobotState, event


    class PolicyState(RobotState):
        task: str = InputField(default="", roles=("operator",))


    class Policy(ReactorRobotApp):
        state: PolicyState

        @event(name="home", roles=("operator",))
        def home(self) -> None: ...

A command the sender's role may not send is answered with the
:data:`COMMAND_NOT_ALLOWED` code and never reaches its handler.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, dataclass_transform

from reactor_runtime.apps.robot.embodiment import Embodiment
from reactor_runtime.apps.robot.executed import EXECUTED
from reactor_runtime.apps.robot.status import CLOCK_OFFSET, SET_POLICY_ENABLED
from reactor_runtime.core import fields as core_fields
from reactor_runtime.core.fields import NO_DEFAULT, FieldInfo
from reactor_runtime.interface.app.input_state import InputState
from reactor_runtime.interface.events.decorators import GENERATED_SETTER_ATTR
from reactor_runtime.interface.events.decorators import event as _base_event
from reactor_runtime.interface.events.messages import MessageField, ModelMessage
from reactor_runtime.interface.model.contract import ModelContract

ROBOT = "robot"
"""The role of the robot itself: it sends the camera frames and the stamped state."""

OPERATOR = "operator"
"""The role of anyone else on the session: a viewer, a teleoperator, an evaluation script."""

UNKNOWN_ROLE = "unknown_role"
"""The error code a ``join`` is refused with when its role is missing or not one of the class's."""

NOT_JOINED = "not_joined"
"""The error code a command other than ``join`` is refused with before its connection joined."""

ALREADY_JOINED = "already_joined"
"""The error code a ``join`` is refused with when its connection already joined."""

EMBODIMENT_MISMATCH = "embodiment_mismatch"
"""The error code a ``join`` is refused with when its robot is not the policy's embodiment."""

COMMAND_NOT_ALLOWED = "command_not_allowed"
"""The error code a command is refused with when the sender's role may not send it."""

OBSERVE = "observe"
"""The built-in command that carries the robot state of one capture; only a role that steps
may send it."""


@dataclass(frozen=True, slots=True)
class Role:
    """What a connection playing one role may do.

    Attributes:
        step: Whether the role drives the policy: sends the robot's captures,
            its ``observe`` state and, in a stepped session, its step requests.
            Defaults to ``False``.
    """

    step: bool = False


DEFAULT_ROLES: Mapping[str, Role] = MappingProxyType({ROBOT: Role(step=True), OPERATOR: Role()})
"""The roles a robot policy has unless it declares its own: ``robot``, which steps, and
``operator``, which does not."""


class Joined(ModelMessage):
    """The answer to a ``join``: the role the connection now plays and what it may send.

    Sent to the connection that joined, never broadcast, and only once its
    ``embodiment``, if it sent one, fits the class's. ``commands`` lists the
    commands the role may send, so a client offers those and no other: any
    other command is refused with ``command_not_allowed``. ``history`` and
    ``period_us`` are the model's: with a ``history`` above 1, a stepped robot
    sends with each request the frames captured since its previous one, which
    fill the observation's window, one ``period_us`` apart.
    """

    role: str = MessageField(description="The role the connection plays from now on.")
    step: bool = MessageField(
        description=(
            "Whether the role drives the policy: sends the robot's captures, its observe "
            "state and its step requests."
        )
    )
    commands: list[str] = MessageField(
        description=(
            "The commands the role may send, by name, in the order of the model's contract; "
            "any other command is refused with command_not_allowed."
        )
    )
    history: int = MessageField(
        description=(
            "How many instants an observation holds, the capture's own included, one period "
            "apart; above 1, a stepped robot sends the frames since its previous request."
        )
    )
    period_us: int | None = MessageField(
        description=(
            "The model's period, 1 / fps rounded to whole microseconds, which spaces the "
            "instants of the history; null when the model declares no fps."
        )
    )


def check_roles(owner: str, roles: Any, default_role: Any) -> None:
    """Check a class's ``roles`` and ``default_role`` settings.

    Args:
        owner: The class's name, for the error message.
        roles: The ``roles`` setting as declared.
        default_role: The ``default_role`` setting as declared.

    Raises:
        TypeError: ``roles`` is not a non-empty mapping of non-empty role
            names to :class:`Role`, or ``default_role`` is not one of its
            names.
    """
    if not isinstance(roles, Mapping) or not roles:
        raise TypeError(
            f"{owner}.roles must be a non-empty mapping of role names to Role, got {roles!r}"
        )
    for name, role in roles.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"{owner}.roles names must be non-empty strings, got {name!r}")
        if not isinstance(role, Role):
            raise TypeError(f"{owner}.roles[{name!r}] must be a Role, got {role!r}")
    if not isinstance(default_role, str) or default_role not in roles:
        raise TypeError(
            f"{owner}.default_role must be one of its roles ({', '.join(roles)}), "
            f"got {default_role!r}"
        )


def unknown_role_reason(role: Any, roles: Mapping[str, Role]) -> str | None:
    """Return why ``join`` cannot take *role*, or ``None`` when it is one of *roles*."""
    names = ", ".join(roles)
    if role is None:
        return f"join needs role, one of: {names}"
    if not isinstance(role, str) or role not in roles:
        return f"join role must be one of: {names}; got {role!r}"
    return None


def parse_join_embodiment(sent: Any) -> tuple[str, tuple[str, ...] | None] | None:
    """Return the name and cameras of the embodiment a ``join`` sent, or ``None`` for none.

    Raises:
        ValueError: *sent* is not an object with a string ``name``, or its
            ``cameras`` is neither missing, ``null``, nor a list of strings.
    """
    if sent is None:
        return None
    if not isinstance(sent, Mapping) or not isinstance(sent.get("name"), str):
        raise ValueError(f"join embodiment must be an object with a string name; got {sent!r}")
    cameras = sent.get("cameras")
    if cameras is None:
        return sent["name"], None
    if not isinstance(cameras, list) or not all(isinstance(camera, str) for camera in cameras):
        raise ValueError(f"join embodiment cameras must be a list of strings; got {cameras!r}")
    return sent["name"], tuple(cameras)


def embodiment_mismatch_reason(
    sent: tuple[str, tuple[str, ...] | None] | None,
    embodiment: Embodiment | None,
    cameras: tuple[str, ...],
) -> str | None:
    """Return why the robot a ``join`` describes is not the policy's, or ``None`` when it fits.

    Args:
        sent: The robot's embodiment name and cameras, from
            :func:`parse_join_embodiment`.
        embodiment: The class's ``embodiment``.
        cameras: The cameras the class declares.
    """
    if sent is None or embodiment is None:
        return None
    name, robot_cameras = sent
    if name != embodiment.name:
        return f"the robot is a {name!r}, but the policy is built for a {embodiment.name!r}"
    if robot_cameras is not None:
        missing = [camera for camera in cameras if camera not in robot_cameras]
        if missing:
            return (
                f"the policy uses camera {', '.join(map(repr, missing))}, which the "
                f"{name!r} robot does not have; its cameras are {list(robot_cameras)}"
            )
    return None


def stepping_roles(roles: Mapping[str, Role]) -> frozenset[str]:
    """Return the names of the roles in *roles* that step."""
    return frozenset(name for name, role in roles.items() if role.step)


def watching_roles(roles: Mapping[str, Role]) -> frozenset[str]:
    """Return the names of the roles in *roles* that do not step."""
    return frozenset(name for name, role in roles.items() if not role.step)


def not_allowed_reason(
    role: str, command: str, allowed: frozenset[str], *, in_step: bool, steps: bool
) -> str | None:
    """Return why a connection playing *role* may not send *command*, or ``None`` when it may.

    Args:
        role: The sender's role.
        command: The command's name.
        allowed: The roles that may send *command*.
        in_step: Whether the command is one of a step request's calls.
        steps: Whether *role* steps.

    Returns:
        A reason naming the role and the command, or ``None``.
    """
    if role not in allowed:
        names = ", ".join(sorted(allowed)) or "no role"
        return f"role {role!r} may not send {command!r}; it is open to: {names}"
    if in_step and not steps:
        return f"role {role!r} does not step, so it may not send {command!r} in a step request"
    return None


ROLES_ATTR = "__reactor_robot_roles__"
"""Set by :func:`event` on a handler, holding the roles that may send its command,
or ``None`` when every role may."""


@dataclass(frozen=True)
class RoleFieldInfo(FieldInfo):
    """A state field's declaration, plus the roles that may set it.

    Build instances with :func:`InputField` rather than constructing directly.

    Attributes:
        roles: The roles that may send the field's ``set_<field>`` command, or
            ``None`` when every role may.
    """

    roles: frozenset[str] | None = None


def event(
    *, name: str, description: str = "", roles: Iterable[str] | None = None
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark a method as the handler for a named command that only *roles* may send.

    The same decorator as :func:`reactor_runtime.event`, with the same rules
    for the command's payload and for overriding it in a subclass, plus
    ``roles``. As with the command itself, the most-derived ``@event`` for a
    name sets its roles: an override that re-applies the decorator without
    ``roles`` opens the command to every role, and a plain method of the same
    name keeps the inherited command and its roles.

    Args:
        name: The wire name a client sends as the ``type`` string.
        description: Human-readable description, surfaced in the rendered schema.
        roles: The names of the roles that may send the command. Defaults to
            ``None``: every role of the class may. Each name must be one of the
            class's ``roles``, or the class fails when it is defined.

    Returns:
        A decorator that stamps the handler metadata and its roles onto the method.

    Raises:
        TypeError: *roles* is a string or empty, or holds a name that is not a
            non-empty string.
        ValueError: If *name* collides with a reserved lifecycle name.
    """
    allowed = _role_names(roles, f"@event(name={name!r})")
    mark = _base_event(name=name, description=description)

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        handler = mark(func)
        setattr(handler, ROLES_ATTR, allowed)
        return handler

    return decorator


def InputField(  # noqa: N802 — a capitalised factory reads as a type in field declarations
    default: Any = NO_DEFAULT,
    *,
    default_factory: Any = None,
    description: str | None = None,
    ge: int | float | None = None,
    le: int | float | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    choices: list[Any] | None = None,
    moderate: bool = False,
    roles: Iterable[str] | None = None,
) -> Any:
    """Declare a state field's default and constraints, and the roles that may set it.

    The same declaration as :func:`reactor_runtime.InputField`, plus ``roles``,
    which applies to the ``set_<field>`` command the runtime generates for a
    field of the class's ``state:``. A hand-written ``set_<field>`` handler
    replaces the generated one and takes its roles from its own
    :func:`event`. ``roles`` on a command handler's parameter fails when the
    class is defined; name a command's roles on its :func:`event`.

    Args:
        default: Default value for the field.
        default_factory: Unsupported; passing one raises ``TypeError``.
        description: Human-readable description, surfaced in the rendered schema.
        ge: Minimum allowed value, inclusive.
        le: Maximum allowed value, inclusive.
        min_length: Minimum length for a string or sequence value.
        max_length: Maximum length for a string or sequence value.
        choices: Exhaustive set of allowed values.
        moderate: Whether to mark the field for content moderation; see
            :func:`reactor_runtime.InputField`.
        roles: The names of the roles that may send ``set_<field>``. Defaults
            to ``None``: every role of the class may. Each name must be one of
            the class's ``roles``, or the class fails when it is defined.

    Returns:
        A :class:`RoleFieldInfo` carrying the default, the constraints and the roles.

    Raises:
        TypeError: If ``default_factory`` is supplied, or *roles* is a string
            or empty, or holds a name that is not a non-empty string.
    """
    info = core_fields.InputField(
        default,
        default_factory=default_factory,
        description=description,
        ge=ge,
        le=le,
        min_length=min_length,
        max_length=max_length,
        choices=choices,
        moderate=moderate,
    )
    allowed = _role_names(roles, "InputField")
    values = {field.name: getattr(info, field.name) for field in dataclasses.fields(FieldInfo)}
    return RoleFieldInfo(**values, roles=allowed)


@dataclass_transform(
    field_specifiers=(InputField, core_fields.InputField, FieldInfo, RoleFieldInfo)
)
class RobotState(InputState):
    """Base for a robot policy's state, whose fields may name the roles that set them.

    The same as :class:`~reactor_runtime.InputState`, but type checkers also
    take the robot :func:`InputField` as a field declaration: a field declared
    with it and no default is required, so a construction that leaves it out
    fails the check rather than only at run time. A state class that uses the
    robot :func:`InputField` derives from it, or its policy fails when the
    class is defined.
    """


def command_roles(app: type, roles: Mapping[str, Role]) -> Mapping[str, frozenset[str]]:
    """Return the roles that may send each command of *app*, by command name.

    Reads the commands of *app*'s contract, so each command takes its roles
    from the handler that dispatches it: the most-derived ``@event`` for a
    name, or the inherited handler of the base that declared it, and a
    generated ``set_<field>`` takes them from the field of the state class
    *app* names. A command declared without roles maps to every role in
    *roles*, except the built-in ``observe``, ``clock_offset`` and
    ``executed``, which map to the roles that step, and
    ``set_policy_enabled``, which maps to the roles that do not.

    Args:
        app: A robot policy class whose contract is built.
        roles: Its ``roles`` setting.

    Returns:
        A read-only mapping with one entry per command of *app*.

    Raises:
        TypeError: A command names a role that is not in *roles*, a command
            handler's parameter declares ``roles``, or the state class uses the
            robot :func:`InputField` and is not a :class:`RobotState`.
    """
    every = frozenset(roles)
    state_cls = getattr(app, "__app_state__", None)
    fields: Mapping[str, FieldInfo] = {} if state_cls is None else state_cls._public_fields
    if state_cls is not None and not issubclass(state_cls, RobotState):
        robot_fields = sorted(n for n, f in fields.items() if isinstance(f, RoleFieldInfo))
        if robot_fields:
            raise TypeError(
                f"{app.__qualname__}: state class {state_cls.__qualname__} declares "
                f"{', '.join(map(repr, robot_fields))} with the robot InputField, so it "
                "must derive from RobotState, which type checkers read those fields from"
            )
    table: dict[str, frozenset[str]] = {}
    for name, spec in ModelContract.of(app).commands.items():
        handler = spec.handler
        generated_for = getattr(handler, GENERATED_SETTER_ATTR, None)
        if generated_for is not None:
            allowed = getattr(fields[generated_for], "roles", None)
        else:
            _refuse_parameter_roles(app, handler)
            allowed = getattr(handler, ROLES_ATTR, None)
        if allowed is None:
            table[name] = every
            continue
        unknown = sorted(allowed - every)
        if unknown:
            raise TypeError(
                f"{app.__qualname__}: command {name!r} names roles "
                f"{', '.join(map(repr, unknown))}, which are not in its roles "
                f"({', '.join(roles)})"
            )
        table[name] = allowed
    for robot_only in (OBSERVE, CLOCK_OFFSET, EXECUTED):
        if robot_only in table:
            table[robot_only] = stepping_roles(roles)
    if SET_POLICY_ENABLED in table:
        table[SET_POLICY_ENABLED] = watching_roles(roles)
    return MappingProxyType(table)


def _role_names(roles: Iterable[str] | None, owner: str) -> frozenset[str] | None:
    """Check a ``roles`` argument and return it as a set, or ``None`` for every role."""
    if roles is None:
        return None
    if isinstance(roles, str):
        raise TypeError(
            f"{owner}: roles must be a collection of role names, not the string {roles!r}"
        )
    names = frozenset(roles)
    if not names:
        raise TypeError(f"{owner}: roles must name at least one role; leave it out for every role")
    for name in names:
        if not isinstance(name, str) or not name:
            raise TypeError(f"{owner}: role names must be non-empty strings, got {name!r}")
    return names


def _refuse_parameter_roles(app: type, handler: Any) -> None:
    """Raise ``TypeError`` when a command handler's parameter declares roles."""
    try:
        parameters = inspect.signature(handler).parameters.values()
    except (TypeError, ValueError):
        return
    for parameter in parameters:
        if isinstance(parameter.default, RoleFieldInfo) and parameter.default.roles is not None:
            raise TypeError(
                f"{app.__qualname__}: parameter {parameter.name!r} of "
                f"{handler.__qualname__} declares roles; name the roles that "
                "may send a command on its @event"
            )
