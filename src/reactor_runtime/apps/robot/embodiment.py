"""The robot a policy is built for: :class:`Embodiment`, and the built-in :data:`DROID`.

A policy names its robot with the ``embodiment`` class attribute of
:class:`~reactor_runtime.apps.robot.ReactorRobotApp`. The embodiment lists the
cameras the robot may carry and the shape of its arms; the class may use any
of those cameras, and only those.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Embodiment:
    """A robot body: its name, the cameras it may carry, and its arms.

    Attributes:
        name: The robot's name, such as ``"droid"``. Not empty.
        cameras: The names of the cameras the robot may carry, in order. A
            policy for this robot uses some or all of them. Stored as a
            tuple; no name twice.
        arms: How many arms the robot has. At least 1. Defaults to ``1``.
        arm_joints: How many joints each arm has. At least 1. Defaults to
            ``7``.
        gripper: The kind of gripper on each arm, such as ``"parallel"``, or
            ``None`` for none. Defaults to ``None``.

    Raises:
        TypeError: ``name`` or a camera name is not a string, ``cameras`` is a
            single string, ``arms`` or ``arm_joints`` is not an ``int``, or
            ``gripper`` is neither ``None`` nor a string.
        ValueError: ``name``, a camera name or ``gripper`` is empty, a camera
            is named twice, or ``arms`` or ``arm_joints`` is less than 1.
    """

    name: str
    cameras: tuple[str, ...]
    arms: int = 1
    arm_joints: int = 7
    gripper: str | None = None

    def __post_init__(self) -> None:
        """Check every field, and keep ``cameras`` as a tuple."""
        _check_name("name", self.name)
        cameras: Sequence[str] = self.cameras
        if isinstance(cameras, str):
            raise TypeError("Embodiment.cameras is a sequence of camera names, got a single string")
        names = tuple(cameras)
        for camera in names:
            _check_name("a camera name", camera)
        if len(set(names)) != len(names):
            raise ValueError(f"Embodiment.cameras names a camera twice: {list(names)}")
        object.__setattr__(self, "cameras", names)
        for field_name in ("arms", "arm_joints"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Embodiment.{field_name} must be an int, got {value!r}")
            if value < 1:
                raise ValueError(f"Embodiment.{field_name} must be at least 1, got {value}")
        if self.gripper is not None:
            _check_name("gripper", self.gripper)


def _check_name(what: str, value: object) -> None:
    """Refuse *value* unless it is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"Embodiment {what} must be a string, got {value!r}")
    if not value:
        raise ValueError(f"Embodiment {what} must not be empty")


DROID = Embodiment(
    name="droid",
    cameras=("wrist", "exterior_1", "exterior_2"),
    arms=1,
    arm_joints=7,
    gripper="parallel",
)
"""The DROID robot: one 7-joint arm, a parallel gripper, a wrist camera and two exterior ones."""


def check_embodiment(owner: str, embodiment: object, cameras: tuple[str, ...]) -> None:
    """Check a class's ``embodiment`` against the cameras it declares.

    Raises:
        TypeError: *embodiment* is neither ``None`` nor an :class:`Embodiment`,
            or one of *cameras* is not one of the embodiment's.
    """
    if embodiment is None:
        return
    if not isinstance(embodiment, Embodiment):
        raise TypeError(f"{owner}.embodiment must be an Embodiment or None, got {embodiment!r}")
    for camera in cameras:
        if camera not in embodiment.cameras:
            raise TypeError(
                f"{owner} declares a camera named {camera!r}, which the {embodiment.name!r} "
                f"embodiment does not have; its cameras are {', '.join(embodiment.cameras)}"
            )
