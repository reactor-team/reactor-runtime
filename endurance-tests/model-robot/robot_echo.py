"""The tracked echo on ReactorRobotApp: it echoes the webcam frame of each joined capture.

Each step also returns a one-row chunk of actions, which the robot app sends
to the client, and the next step waits for the client's ``executed`` report
on it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from echo_model import EchoInput, EchoResult
from tracked_echo import TrackedEcho

from echo import _drain
from reactor_runtime import StepCompleted, StepOutcome
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.interface.internal.input_buffer import InputBuffer


class RobotEcho(TrackedEcho, ReactorRobotApp):
    """The tracked echo's streaming, fed by the robot app's synchronizer.

    The webcam is a camera: its reader takes every frame, and a step runs on
    the newest capture whose webcam frame and ``observe`` state share a stamp.
    Each observation holds a window of the last three instants, so the model
    keeps the recent frames and states of the session; it echoes the
    window's newest frame, the capture's own, as the tracked echo does.

    Every step returns a one-row chunk, so the robot app sends ``actions``,
    and the step's echoed frame goes on to the tracked echo's output. With
    ``trigger = "executed"``, each step after the first of a connection waits
    for the client's ``executed`` report on the chunk before it runs, so the
    session holds the chunk it sent and the wait until the client reports or
    leaves.

    Its episodes are explicit, the default: it steps only once the client has
    sent ``start_episode``, and the client leaving ends the episode.
    """

    history = 3
    trigger = "executed"
    _echoed: EchoResult | None = None

    async def process_input(self) -> EchoInput:
        """Take the newest joined capture and hand its webcam frame to the echo."""
        observation: Observation = await ReactorRobotApp.process_input(self)
        self.state._audio = _drain(cast(InputBuffer, self.media.mic))
        self.state._metadata = None
        return EchoInput(
            frame=observation.frames["webcam"][-1],
            effect=self.state.effect,
            intensity=self.state.intensity,
            caption=self.state.caption,
        )

    def generate(self, input: EchoInput) -> Actions:  # ty: ignore[invalid-method-override]
        """Echo the frame as the tracked echo does, and return a one-row chunk for the robot."""
        self._echoed = TrackedEcho.generate(self, input)
        return Actions([[0.0]], dt_ms=1000.0 / float(self.fps))

    async def process_output(self, outcome: StepOutcome) -> StepCompleted:
        """Hand the echoed frame of the step to the tracked echo's output."""
        if isinstance(outcome.result, Actions):
            echoed, self._echoed = self._echoed, None
            outcome = replace(outcome, result=echoed)
        return await TrackedEcho.process_output(self, outcome)
