"""The robot a policy is built for: :class:`Embodiment`, and the built-in DROID.

:data:`DROID` names the robot and its cameras. :class:`DroidProprio` and
:class:`DroidActions` are the shape of its state and of its actions, as types a
policy uses or subclasses.

A policy names its robot with the ``embodiment`` class attribute of
:class:`~reactor_runtime.apps.robot.ReactorRobotApp`. The embodiment lists the
cameras the robot may carry; the class may use any of those cameras, and only
those. The shape of the robot state and of the actions is declared by types on
the policy class, not by the embodiment.
"""

from __future__ import annotations

from dataclasses import dataclass

from reactor_runtime.apps.robot.chunk import ActionChunk, Column, Columns
from reactor_runtime.apps.robot.proprio import Proprio, RobotField


@dataclass(frozen=True)
class Embodiment:
    """A robot body: its name and the cameras it may carry.

    Attributes:
        name: The robot's name, such as ``"droid"``. Not empty.
        cameras: The names of the cameras the robot may carry, in order, as a
            tuple. A policy for this robot uses some or all of them. No name
            twice. An empty tuple declares a robot without cameras.

    Raises:
        TypeError: ``name`` or a camera name is not a string, or ``cameras`` is
            not a tuple.
        ValueError: ``name`` or a camera name is empty, or a camera is named
            twice.
    """

    name: str
    cameras: tuple[str, ...]

    def __post_init__(self) -> None:
        """Check every field."""
        _check_name("name", self.name)
        names: object = self.cameras
        if not isinstance(names, tuple):
            raise TypeError(f"Embodiment.cameras must be a tuple of camera names, got {names!r}")
        for camera in names:
            _check_name("a camera name", camera)
        if len(set(names)) != len(names):
            raise ValueError(f"Embodiment.cameras names a camera twice: {list(names)}")


def _check_name(what: str, value: object) -> None:
    """Refuse *value* unless it is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"Embodiment {what} must be a string, got {value!r}")
    if not value:
        raise ValueError(f"Embodiment {what} must not be empty")


DROID = Embodiment(name="droid", cameras=("wrist", "exterior_1", "exterior_2"))
"""The DROID robot: a wrist camera and two exterior ones."""


class DroidProprio(Proprio):
    """The state of a DROID robot: the seven arm joints and the gripper.

    A policy that reads more subclasses it and adds fields::

        class MyProprio(DroidProprio):
            joint_velocity: list[float] = RobotField(unit="rad/s", length=7)
    """

    joint_position: list[float] = RobotField(
        unit="rad", length=7, description="The position of each arm joint."
    )
    gripper: float = RobotField(
        unit="fraction",
        ge=0.0,
        le=1.0,
        open=0.0,
        closed=1.0,
        description="How closed the gripper is, from 0 (open) to 1 (closed).",
    )


class DroidActions(ActionChunk, period_ms=1000 / 15):
    """A chunk of DROID actions at 15 Hz: absolute joint positions and the gripper.

    A policy uses it as it is and sets its own ``horizon``::

        class MyPolicy(ReactorRobotApp):
            embodiment = DROID
            proprio: DroidProprio
            actions: DroidActions
            horizon = 15

    A subclass is needed only to add or change columns; a field it declares
    again, such as ``joint_position`` with a range, keeps its column.
    """

    joint_position: Columns = RobotField(
        unit="rad", mode="absolute", length=7, description="The target of each arm joint."
    )
    gripper: Column = RobotField(
        unit="fraction",
        mode="absolute",
        ge=0.0,
        le=1.0,
        open=0.0,
        closed=1.0,
        description="How closed the gripper is to be, from 0 (open) to 1 (closed).",
    )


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
            if embodiment.cameras:
                available = f"its cameras are {', '.join(embodiment.cameras)}"
            else:
                available = "it declares no cameras"
            raise TypeError(
                f"{owner} declares a camera named {camera!r}, which the {embodiment.name!r} "
                f"embodiment does not have; {available}"
            )
