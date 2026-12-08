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

Before the step runs, :class:`StepViews` emits the request's frames on their
cameras' views, so a client watching a view sees what the policy is about to
act on.

Once it ran, the connection that requested the step reads its actions in the
step's result, and :func:`send_to_others` gives every other connection the
same ``actions`` message a streamed step sends to all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from reactor_runtime.apps.robot.loop import EmitViews
from reactor_runtime.apps.robot.observe import StampedState
from reactor_runtime.apps.robot.views import ViewPacing, view_output
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import AddressedSink
from reactor_runtime.interface.tracks import Output
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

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
    """

    capture_time_us: int
    frames: Mapping[str, InputFrame]
    state: StampedState
    skew_us: Mapping[str, int]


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
            before *last_us*, so the capture is stale.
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
    if last_us is not None and capture_time_us <= last_us:
        raise CaptureRefused(
            f"the capture stamp {capture_time_us} is not after the previous step's "
            f"{last_us}: the capture is stale"
        )
    return RequestedCapture(
        capture_time_us=capture_time_us,
        frames=dict(frames),
        state=state,
        skew_us=skew_us,
    )


def send_to_others(
    addressed: AddressedSink | None,
    connections: Iterable[ConnId],
    requester: ConnId,
    message: ModelMessage,
) -> None:
    """Send *message* to every connection in *connections* but *requester*.

    Args:
        addressed: The sink that delivers a message to one connection, or
            ``None`` before the app is bound to the runtime: nothing is sent.
        connections: The session's connections.
        requester: The connection that requested the step, which reads the
            step's outcome in its result instead.
        message: The message, sent uncorrelated to any request.
    """
    if addressed is None:
        return
    for conn_id in connections:
        if conn_id != requester:
            addressed(conn_id, message, None)


class StepViews:
    """Emit the frames of each step request on their cameras' views, before the step runs.

    :meth:`emit` emits every frame the request carries for a camera with a
    view, in the request's order, the n-th frame of every camera together as
    one chunk, and returns once each emit has, so the
    frames are on their views before ``process_input()`` and ``generate()``
    see the request; a request whose capture is then refused has shown its
    frames all the same, as a streamed camera's reader shows every frame it
    reads. Each frame plays at its camera's frame interval, as
    :class:`~reactor_runtime.apps.robot.views.ViewPacing` measures it across
    requests, the way the streamed views are paced.

    Only the frames a request carries are emitted. Frames a client pushes
    between requests, outside any request, as a client that pushes with
    ``Track.push_frame`` before its ``step`` does, are written to the input
    buffers and may join the next observation, but no view shows them. The
    robot SDK sends every frame of a capture inside its request.

    An emit that raises loses that frame and never refuses the step: the first
    failure of a view is logged as a warning, later ones at debug.

    Args:
        views: The output class of each camera's view, by camera name. Frames
            of any other track are ignored.
        emit: Emits one frame of each of several views as one chunk, with
            the shortest frame interval among them.
        on_emitted: Called with the camera and the frame's capture stamp,
            ``None`` for an unstamped frame, after each emit that returned,
            in emit order. Defaults to ``None``: nothing is called.
    """

    def __init__(
        self,
        views: Mapping[str, type[Output]],
        emit: EmitViews,
        on_emitted: Callable[[str, int | None], None] | None = None,
    ) -> None:
        """Create an emitter that has paced no frame yet."""
        self._views = dict(views)
        self._emit = emit
        self._pacing = ViewPacing()
        self._failed: set[str] = set()

    async def emit(self, frames: Mapping[str, Sequence[InputFrame]], arrived_at: float) -> None:
        """Emit *frames* on their cameras' views, each camera's in order.

        Args:
            frames: The frames of one request, by track name, oldest first.
            arrived_at: When the request reached the runtime, in seconds on
                the monotonic clock, for the interval of an unstamped frame.
        """
        viewed = {
            camera: list(camera_frames)
            for camera, camera_frames in frames.items()
            if camera in self._views
        }
        for n in range(max((len(f) for f in viewed.values()), default=0)):
            tick = [(camera, f[n]) for camera, f in viewed.items() if n < len(f)]
            intervals = [
                interval
                for camera, frame in tick
                if (interval := self._pacing.interval_s(camera, frame.capture_time_us, arrived_at))
                is not None
            ]
            outputs = [view_output(self._views[camera], camera, f.data) for camera, f in tick]
            try:
                await self._emit(outputs, min(intervals) if intervals else None)
            except Exception:
                cameras = [camera for camera, _ in tick]
                first = not self._failed.intersection(cameras)
                self._failed.update(cameras)
                (logger.warning if first else logger.debug)(
                    "view frames not emitted", cameras=cameras, exc_info=True
                )
            else:
                if self._on_emitted is not None:
                    for camera, frame in tick:
                        self._on_emitted(camera, frame.capture_time_us)

    def reset(self) -> None:
        """Forget the frames paced so far and the views that failed, as a new session starts.

        Each camera's next frame plays at the model's fps, and a view's first
        failure after the reset is logged as a warning again, as a streamed
        session's first one is.
        """
        self._pacing.reset()
        self._failed.clear()
