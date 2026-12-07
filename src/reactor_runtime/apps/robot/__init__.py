"""Robot policies on the runtime: :class:`ReactorRobotApp` and its step types.

A robot policy subclasses :class:`ReactorRobotApp` and writes ``generate(obs)``
to return :class:`Actions` from an :class:`Observation`: the camera frames and
the robot state of one capture, joined by their capture stamp. The policy also
writes ``process_input()``, which builds the observation, and
``process_output()``, which turns the actions into what the client receives;
:class:`ReactorRobotApp` keeps the ``ReactorApp`` defaults of both, which
neither build an observation nor accept actions.
"""

from reactor_runtime.apps.robot.app import ReactorRobotApp
from reactor_runtime.apps.robot.types import Actions, Observation

__all__ = ["Actions", "Observation", "ReactorRobotApp"]
