"""The parts a client plays in a robot session: :class:`Role`, ``join`` and ``joined``.

Every connection of a robot session plays one role, named by the class's
``roles`` setting. A connection takes its role with the built-in ``join``
command and is answered with ``joined``, sent to that connection only::

    {"type": "join", "data": {"role": "robot"}}
    {"type": "joined", "data": {"role": "robot", "step": true}}

``join`` is a connection's first command, sent once: any other command
before it is refused with :data:`NOT_JOINED`, and a second ``join`` with
:data:`ALREADY_JOINED`. The runtime's own connection, which sends a
session's starting input and relays a LiveKit room's signals, never joins and
plays the class's ``default_role``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from reactor_runtime.interface.events.messages import MessageField, ModelMessage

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
    """The answer to a ``join``: the role the connection now plays.

    Sent to the connection that joined, never broadcast.
    """

    role: str = MessageField(description="The role the connection plays from now on.")
    step: bool = MessageField(
        description=(
            "Whether the role drives the policy: sends the robot's captures, its observe "
            "state and its step requests."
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
