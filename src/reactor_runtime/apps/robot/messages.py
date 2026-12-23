"""What a robot policy tells every client: its actions, its episodes and its refused frames.

``actions`` and ``actions_failed`` are broadcast to every connection of the
session and carry the step and the capture stamp of the observation the step
ran on, so a robot can tell which of its captures the result belongs to.
``actions`` also carries the episode the step ran in and the step's number in
it, so a robot can drop a chunk that does not belong to the episode it is in::

    {"type": "actions", "data": {"step": 7, "capture_time_us": 1712345678901,
     "episode_id": 2, "episode_step": 3,
     "chunk": [[0.1, 0.2], [0.15, 0.25]], "dt_ms": 20.0, "names": ["j0", "j1"],
     "extra": {}, "generate_ms": 41.3, "observation_age_ms": 44.0,
     "capture_to_action_ms": 47.9}}
    {"type": "actions_failed", "data": {"step": 8, "capture_time_us": 1712345678934,
     "code": "step_failed", "reason": "The policy failed on this step."}}

``actions_failed`` carries a stable ``code`` a client can branch on and a
``reason`` written for a person to read, never the text of the exception: the
exception and its traceback stay in the runtime's log.
:meth:`~reactor_runtime.apps.robot.ReactorRobotApp.step_failure` picks both,
and a class overrides it to give its own exceptions their own code and
message.

In a stepped session the connection that requested the step reads its
actions in the step's result instead: the result's ``data`` is the
``actions`` message's ``data`` object, the same fields
(:func:`actions_data`). Every other connection gets the ``actions`` message
itself, and ``actions_failed`` goes to every connection but the requester,
whose result carries the failure.

``episode_started`` and ``episode_ended`` mark each boundary of an episode,
to every connection. The client whose ``start_episode`` started an episode
also gets its ``episode_started`` as the command's reply::

    {"type": "episode_started", "data": {"episode_id": 2, "task": "pick the cube",
     "seed": 7, "metadata": {}}}
    {"type": "episode_ended", "data": {"episode_id": 2, "result": "failure",
     "reason": "end_episode", "detail": "dropped the cube", "steps": 41,
     "duration_ms": 2050.4}}

``frames_refused`` says a camera's frames are being dropped and why::

    {"type": "frames_refused", "data": {"track": "wrist",
     "reason": "frames on camera 'wrist' carry no capture_time_us; ..."}}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from reactor_runtime.core.fields import FieldInfo
from reactor_runtime.interface.events.messages import MessageField, ModelMessage

if TYPE_CHECKING:
    from reactor_runtime.apps.robot.chunk import ActionChunk


class ActionsMessage(ModelMessage):
    """The chunk of actions a policy computed from one observation.

    Sent once for every step whose ``generate()`` returned
    :class:`~reactor_runtime.apps.robot.Actions`, after ``process_output()``
    and before the step's media, and only while the episode the step ran in
    is still running: a chunk computed in an episode that ended is never sent.
    In a stepped session it goes to every connection but the one that
    requested the step, which reads the same fields in the step's result.
    """

    __robot_horizon__: ClassVar[int | None] = None

    name = "actions"

    step: int = MessageField(
        description="The step that computed the chunk, counted from 0 in the session."
    )
    capture_time_us: int = MessageField(
        description=(
            "The stamp of the capture the step observed, in microseconds on the robot's "
            "monotonic clock, as the robot sent it."
        )
    )
    episode_id: int = MessageField(
        description=(
            "The episode the step ran in, numbered from 1 in the session, as in "
            "episode_started and episode_ended."
        )
    )
    episode_step: int = MessageField(
        description="The step's number in its episode, counted from 0 at the episode's start."
    )
    chunk: list[list[float]] = MessageField(
        description=(
            "The actions, one row per action and one column per actuator value. Row i is "
            "meant to play i * dt_ms after the capture."
        )
    )
    dt_ms: float = MessageField(description="Milliseconds between two consecutive rows.")
    names: list[str] | None = MessageField(
        description="The name of each column, or null when the columns are unnamed."
    )
    extra: dict[str, Any] = MessageField(
        description="Anything else the policy returned with the chunk, empty when nothing."
    )
    generate_ms: float = MessageField(
        description="Milliseconds the model's generate() took for this step."
    )
    observation_age_ms: float = MessageField(
        description=(
            "Milliseconds from the runtime receiving the first frame or state of the capture "
            "to this message being sent, on the runtime's clock."
        ),
    )
    capture_to_action_ms: float | None = MessageField(
        default=None,
        description=(
            "Milliseconds from the capture on the robot to this message being sent, across "
            "the robot's clock and the runtime's by the clock offset the robot reported, or "
            "null before it reports one."
        ),
    )


@dataclass(frozen=True)
class _ChunkFieldInfo(FieldInfo):
    """The ``chunk`` of a policy's ``actions`` message, which shows the chunk's column layout."""

    layout: dict[str, Any] | None = None

    def schema_extras(self) -> dict[str, Any]:
        """Return the layout of the policy's :class:`ActionChunk` as ``x-reactor-*`` keys."""
        return dict(self.layout or {})


_CHUNK_DESCRIPTION = (
    "The actions, one row per action and one column per actuator value, laid out as the "
    "policy's action type declares. Row i is meant to play i * dt_ms after the capture."
)


def actions_message(chunk: type[ActionChunk], horizon: int | None) -> type[ActionsMessage]:
    """Return the ``actions`` message of a policy whose chunks are *chunk*.

    The message is :class:`ActionsMessage` with a ``chunk`` field whose schema
    gives the row count (the policy's *horizon*, when it has one), the column
    count, and the layout of *chunk*: ``x-reactor-period-ms``,
    ``x-reactor-groups``, ``x-reactor-columns`` and, with a *horizon*,
    ``x-reactor-horizon``. It takes the ``actions`` name in the message
    registry, so the model's schema shows the layout.
    """
    columns = chunk.column_count()
    row = Annotated[list[float], FieldInfo(min_length=columns, max_length=columns)]
    layout = chunk.schema_extras()
    if horizon is not None:
        layout["x-reactor-horizon"] = horizon
    info = _ChunkFieldInfo(min_length=horizon, max_length=horizon, layout=layout)
    namespace: dict[str, Any] = {
        "__annotations__": {"chunk": Annotated[list[row], info]},
        "chunk": MessageField(description=_CHUNK_DESCRIPTION),
        "name": "actions",
        "__robot_horizon__": horizon,
        "__doc__": ActionsMessage.__doc__,
        "__module__": ActionsMessage.__module__,
    }
    return type(f"{chunk.__name__}Message", (ActionsMessage,), namespace)


def actions_data(message: ActionsMessage) -> dict[str, Any]:
    """Return the fields of *message* as its ``data`` object on the wire, by field name.

    A stepped step's result carries this as its ``data``, so the connection
    that requested the step reads the same fields every other connection
    reads in the ``actions`` message.
    """
    data: dict[str, Any] = message.to_wire_format()["data"]
    return data


STEP_FAILED = "step_failed"
"""The ``actions_failed`` code of a step whose ``generate()`` raised, unless the class maps the
exception to a code of its own."""

INVALID_ACTIONS = "invalid_actions"
"""The ``actions_failed`` code of a step whose actions are malformed or break the class's
declarations: an :class:`~reactor_runtime.apps.robot.types.InvalidActionsError`, such as a
chunk that holds NaN, an ``extra`` that is not JSON, another ``actions`` type, or a chunk whose
rows are not ``horizon``."""


@dataclass(frozen=True)
class StepFailure:
    """What ``actions_failed`` tells clients about a failed step.

    Attributes:
        code: A stable code a client can branch on, such as
            :data:`STEP_FAILED`.
        message: A message for a person to read. It goes to every
            connection, so it must not hold paths, shapes or other internal
            details.
    """

    code: str
    message: str


class ActionsFailed(ModelMessage):
    """A step that has no actions because it failed.

    The policy loop goes on with the next observation. In a stepped session it
    goes to every connection but the one that requested the step, whose
    result fails with ``reason`` as its error.
    """

    step: int = MessageField(description="The step that failed, counted from 0 in the session.")
    capture_time_us: int = MessageField(
        description=(
            "The stamp of the capture the step observed, in microseconds on the robot's "
            "monotonic clock, as the robot sent it."
        )
    )
    code: str = MessageField(
        description=(
            "A stable code for the failure: step_failed when generate() raised, "
            "invalid_actions when the actions break the class's declarations, or a code of "
            "the class's own."
        )
    )
    reason: str = MessageField(
        description=(
            "Why the step failed, for a person to read; never the text of the exception, "
            "which stays in the runtime's log."
        )
    )


class FramesRefused(ModelMessage):
    """A camera whose frames the policy drops, and why.

    Sent to every connection when a camera's frames start arriving without a
    ``capture_time_us`` while the class requires stamps, and not again for
    that camera until one of its frames carries a stamp.
    """

    track: str = MessageField(description="The camera whose frames are dropped.")
    reason: str = MessageField(description="Why they are dropped, for a person to read.")


class EpisodeStarted(ModelMessage):
    """An episode that started: the policy steps from now on until it ends.

    Sent to every connection after the ``episode_started`` hook ran and
    before the episode's first ``actions``.
    """

    episode_id: int = MessageField(
        description="The episode that started, numbered from 1 in the session."
    )
    task: str | None = MessageField(
        description="The task start_episode gave, or null when it gave none."
    )
    seed: int | None = MessageField(description="The seed start_episode gave, or null.")
    metadata: dict[str, Any] = MessageField(
        description="The metadata start_episode gave; empty when it gave none."
    )


class EpisodeEnded(ModelMessage):
    """An episode that ended: no ``actions`` of it is sent from now on.

    Sent to every connection after the ``episode_ended`` hook ran, once for
    every episode that started, including one the session's end cuts short.
    """

    episode_id: int = MessageField(description="The episode that ended.")
    result: str = MessageField(
        description=(
            "How it turned out: success or failure, as end_episode declared, or aborted, "
            "for an end_episode that declared none and every other end."
        )
    )
    reason: str | None = MessageField(
        description=(
            "What ended it, when the result is not success: end_episode, reset, robot_left "
            "(the robot left the session), session_ended, or max_episode_steps (the policy "
            "ran the class's most steps in it); null on success."
        )
    )
    detail: str | None = MessageField(
        description="The free text end_episode gave with the result; null when it gave none "
        "or something else ended the episode."
    )
    steps: int = MessageField(description="How many steps the policy ran in the episode.")
    duration_ms: float = MessageField(
        description=(
            "Milliseconds from the episode's start to its end, on the runtime's monotonic clock."
        )
    )
