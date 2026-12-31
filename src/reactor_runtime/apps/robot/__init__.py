"""Robot policies on the runtime: :class:`ReactorRobotApp` and its step types. Experimental.

A robot policy subclasses :class:`ReactorRobotApp`, writes ``load()`` and
``generate(obs)``, and returns :class:`Actions` from an :class:`Observation`:
the camera frames and the robot state of one capture, joined by their capture
stamp. Each connection plays a :class:`Role`, taken with the ``join`` command;
:func:`event` and :func:`InputField` name the roles that may send a command.
The policy runs in episodes, and hears each one start and end with the
:func:`episode_started` and :func:`episode_ended` hooks, which receive the
:class:`Episode`. A policy names the robot it is built for with an
:class:`Embodiment`, such as the built-in :data:`DROID`, and the robot state it
reads as a :class:`Proprio` type whose fields :func:`RobotField` declares, and
the actions it returns as an :class:`ActionChunk` type.

Experimental: these classes and their contract may change in a minor release.
"""

from reactor_runtime.apps.robot.app import ReactorRobotApp
from reactor_runtime.apps.robot.chunk import ActionChunk, Column, Columns
from reactor_runtime.apps.robot.embodiment import DROID, DroidActions, DroidProprio, Embodiment
from reactor_runtime.apps.robot.episodes import Episode, episode_ended, episode_started
from reactor_runtime.apps.robot.messages import StepFailure
from reactor_runtime.apps.robot.proprio import Proprio, RobotField, RobotFieldInfo
from reactor_runtime.apps.robot.roles import InputField, RobotState, Role, event
from reactor_runtime.apps.robot.types import Actions, InvalidActionsError, Observation

__all__ = [
    "DROID",
    "ActionChunk",
    "Actions",
    "Column",
    "Columns",
    "DroidActions",
    "DroidProprio",
    "Embodiment",
    "Episode",
    "InputField",
    "InvalidActionsError",
    "Observation",
    "Proprio",
    "ReactorRobotApp",
    "RobotField",
    "RobotFieldInfo",
    "RobotState",
    "Role",
    "StepFailure",
    "episode_ended",
    "episode_started",
    "event",
]
