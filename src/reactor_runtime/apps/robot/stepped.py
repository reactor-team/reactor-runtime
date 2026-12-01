"""Build the capture of a stepped step from its request, with the streamed loop's stamp checks.

In a stepped session the robot sends one capture per step request: a frame per
camera and, as one of the request's calls, its ``observe`` state. Nothing
arrives after the request, so there is nothing to wait for and no
synchronizer: :func:`requested_capture` checks the request's stamps the way
the synchronizer checks a streamed capture's and returns the capture, or
raises :class:`CaptureRefused` with a reason the client reads::

    capture = requested_capture(
        {"scene": scene_frame, "wrist": wrist_frame},
        observed_states,
        reference="scene",
        tolerance_us=5_000,
        require_stamps=True,
        last_us=previous.capture_time_us,
        now_us=runtime_now,
    )
    capture.skew_us  # {"scene": 0, "wrist": 2000, "state": -1000}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from reactor_runtime.apps.robot.observe import StampedState
from reactor_runtime.apps.robot.sync import CLOCK_JUMP_US
from reactor_runtime.core.values import InputFrame

STATE_TRACK = "state"
"""The name the robot state takes among the tracks of a capture."""


class CaptureRefused(Exception):  # noqa: N818 — a refusal, not a failure of the runtime
    """A step request whose capture breaks a stamp rule; its step does not run.

    Attributes:
        unstamped: The camera whose frame carried no stamp, when that is the
            reason, else ``None``.
    """

    def __init__(self, reason: str, *, unstamped: str | None = None) -> None:
        super().__init__(reason)
        self.unstamped = unstamped


@dataclass(frozen=True, slots=True)
class RequestedCapture:
    """The capture one step request carries, checked.

    Attributes:
        capture_time_us: The stamp of the reference track's item.
        frames: Each camera's frame.
        state: The ``observe`` state that joined the capture.
        skew_us: Per camera, and for :data:`STATE_TRACK`, its stamp minus
            ``capture_time_us``: zero for the reference, never beyond the
            tolerance either way.
        jumped: Whether the stamp is more than
            :data:`~reactor_runtime.apps.robot.sync.CLOCK_JUMP_US` from the
            previous step's, so the robot's clock is taken to have jumped.
    """

    capture_time_us: int
    frames: Mapping[str, InputFrame]
    state: StampedState
    skew_us: Mapping[str, int]
    jumped: bool = False


def requested_capture(
    frames: Mapping[str, InputFrame],
    states: Sequence[StampedState],
    *,
    reference: str,
    tolerance_us: int,
    require_stamps: bool,
    last_us: int | None,
    now_us: int,
) -> RequestedCapture:
    """Return the capture of one step request, checked as the synchronizer checks a streamed one.

    Args:
        frames: The frame of every camera the policy declares, by name.
        states: The ``observe`` states held, oldest stamp first.
        reference: The track whose stamp is the capture's: a camera name or
            :data:`STATE_TRACK`, whose stamp is then the newest state's.
        tolerance_us: How far, either way, every other track's stamp may be
            from the reference stamp. The state that joins is the one stamped
            nearest it, the older of two equally near.
        require_stamps: Whether a frame with no ``capture_time_us`` is
            refused. When ``False`` it is stamped *now_us*.
        last_us: The stamp of the session's previous stepped step, or ``None``
            before its first.
        now_us: The runtime's clock now, in microseconds, for unstamped frames.

    Returns:
        The checked capture.

    Raises:
        CaptureRefused: A frame carries no stamp while *require_stamps* is on;
            no state is held; a camera or the state is stamped further than
            *tolerance_us* from the reference; or the reference stamp is at or
            before *last_us* and within
            :data:`~reactor_runtime.apps.robot.sync.CLOCK_JUMP_US` of it, so
            the capture is stale.
    """
    stamps: dict[str, int] = {}
    for name, frame in frames.items():
        if frame.capture_time_us is not None:
            stamps[name] = frame.capture_time_us
        elif require_stamps:
            raise CaptureRefused(
                f"the frame on camera {name!r} carries no capture_time_us; this policy "
                "requires every frame to be stamped with its capture time",
                unstamped=name,
            )
        else:
            stamps[name] = now_us
    if not states:
        raise CaptureRefused(
            "no robot state: send the capture's state with an observe call in the request"
        )
    if reference == STATE_TRACK:
        state = states[-1]
        capture_time_us = state.capture_time_us
    else:
        capture_time_us = stamps[reference]
        state = min(states, key=lambda entry: abs(entry.capture_time_us - capture_time_us))
    stamps[STATE_TRACK] = state.capture_time_us
    skew_us = {name: stamp - capture_time_us for name, stamp in stamps.items()}
    for name, skew in skew_us.items():
        if abs(skew) > tolerance_us:
            what = "the robot state" if name == STATE_TRACK else f"camera {name!r}"
            raise CaptureRefused(
                f"{what} is stamped {skew / 1000:+.3f} ms from the capture stamp "
                f"{capture_time_us} of {reference!r}, beyond the "
                f"{tolerance_us / 1000:g} ms sync_tolerance_ms"
            )
    jumped = last_us is not None and abs(capture_time_us - last_us) > CLOCK_JUMP_US
    if last_us is not None and not jumped and capture_time_us <= last_us:
        raise CaptureRefused(
            f"the capture stamp {capture_time_us} is not after the previous step's "
            f"{last_us}: the capture is stale"
        )
    return RequestedCapture(
        capture_time_us=capture_time_us,
        frames=dict(frames),
        state=state,
        skew_us=skew_us,
        jumped=jumped,
    )
