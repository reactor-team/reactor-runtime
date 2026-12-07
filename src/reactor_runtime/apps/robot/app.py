"""The base class of a robot policy, :class:`ReactorRobotApp`."""

from __future__ import annotations

import time
from typing import Any

from reactor_runtime.apps.robot.observe import (
    INVALID_OBSERVE,
    ObserveBuffer,
    ObserveError,
    StampedState,
    parse_observe,
)
from reactor_runtime.core.fields import InputField
from reactor_runtime.core.model import (
    ClientDisconnected,
    ReactorEvent,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.interface.app import ReactorApp
from reactor_runtime.interface.events.decorators import event
from reactor_runtime.interface.events.errors import CommandError
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.log import get_logger

logger = get_logger(__name__)


class ReactorRobotApp(ReactorApp):
    """Base class a robot policy subclasses.

    A subclass is a :class:`~reactor_runtime.ReactorApp` and is declared the
    same way: its media inputs, its ``state:`` class, its ``@event`` handlers
    and its lifecycle hooks build the same contract, and the default step loop
    drives ``process_input()``, ``generate()`` and ``process_output()`` exactly
    as it does for a ``ReactorApp``, in streamed and stepped sessions alike.

    A policy's ``generate()`` takes an :class:`Observation` and returns
    :class:`Actions`. This class does not adapt either hook yet, so a policy
    writes both. ``process_input()`` builds the observation: the inherited one
    returns ``self.state``, or ``None`` when no state is declared, never an
    :class:`Observation`. ``process_output()`` turns the :class:`Actions` into
    what the client receives: the inherited one only accepts an
    :class:`~reactor_runtime.Output` and raises ``NotImplementedError`` on
    :class:`Actions`.

    Every subclass also takes the robot's state as the built-in ``observe``
    command, ``{capture_time_us, state}``: the state of one capture, stamped
    with the capture's time on the robot's clock. The newest
    :data:`~reactor_runtime.apps.robot.observe.OBSERVE_BUFFER_SIZE` states are
    kept in stamp order for the session; they are dropped, with their counts,
    when a session starts or ends, and the states alone are dropped when the
    last client leaves. A malformed message is refused with the
    :data:`~reactor_runtime.apps.robot.observe.INVALID_OBSERVE` code and a
    reason the client can read, and counted. A subclass that declares its own
    ``observe`` command fails when the class is defined.
    """

    _observed: ObserveBuffer

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Build the contract as a ``ReactorApp`` does, then keep ``observe`` built in.

        A subclass ``@event`` named ``observe`` on a method of another name is
        already a duplicate command; one on a method named ``_observe`` would
        be taken as an override, so it is refused here.

        Raises:
            TypeError: The subclass rebinds the ``observe`` command.
        """
        super().__init_subclass__(**kwargs)
        observe = ModelContract.of(cls).commands.get("observe")
        if observe is None or observe.handler is not ReactorRobotApp.__dict__["_observe"]:
            raise TypeError(
                f"{cls.__qualname__} rebinds the observe command. A ReactorRobotApp "
                f"takes the robot state as its built-in observe command; a subclass "
                f"cannot declare its own."
            )

    def _on_loop_ready(self) -> None:
        """Create the loop-bound state, the session's observe buffer included."""
        super()._on_loop_ready()
        self._observed = ObserveBuffer()

    @event(
        name="observe",
        description=(
            "Send the robot state of one capture, stamped with the capture's time on "
            "the robot's monotonic clock."
        ),
    )
    def _observe(
        self,
        capture_time_us: Any = InputField(
            default=None,
            description=(
                "The capture stamp, an integer number of microseconds on the robot's "
                "monotonic clock, the same stamp the capture's camera frames carry."
            ),
        ),
        state: Any = InputField(
            default=None,
            description="The robot state at the capture, as a JSON object.",
        ),
    ) -> None:
        """Keep the state of one capture, or refuse a malformed message.

        Raises:
            CommandError: ``invalid_observe``, when the stamp is missing, not an
                integer, or negative, or the state is missing or not a JSON
                object. The message is counted and nothing is kept.
        """
        try:
            stamp, robot_state = parse_observe(capture_time_us, state)
        except ObserveError as refused:
            self._observed.refuse()
            logger.debug("observe refused", reason=str(refused))
            raise CommandError(INVALID_OBSERVE, str(refused)) from None
        self._observed.push(StampedState(stamp, robot_state, time.monotonic()))

    async def _dispatch_reactor_event(self, event: ReactorEvent) -> None:
        """Run the lifecycle as a ``ReactorApp`` does, then drop the states it ends."""
        await super()._dispatch_reactor_event(event)
        if isinstance(event, SessionStarted | SessionEnded):
            async with self._step_lock:
                self._observed.reset()
        elif isinstance(event, ClientDisconnected) and event.total == 0:
            async with self._step_lock:
                self._observed.clear()
