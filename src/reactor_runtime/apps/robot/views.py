"""Declare the camera views of a robot policy: one video output per camera.

A view replays a camera of the robot to the clients that watch the session,
such as an operator. Each camera the class's ``views`` setting names gets a
video output named after it, ``<camera>_view``::

    view_name("scene")  # "scene_view"

To a client a view is an ordinary output: it is in the contract and the
schema like any other track, and a client resumes it to watch it.

Each view plays out at its camera's own rate, as :class:`ViewPacing`
measures it from the interval between the camera's frames. In a streamed
session a camera's reader hands each frame to its view; in a stepped session
each request's frames go to their views before the step runs
(:class:`~reactor_runtime.apps.robot.stepped.StepViews`).

A frame emitted on a view carries no ``capture_time_us``: output frames have
no stamp of their own. :class:`ViewStamps` records, per view and in emit order,
the stamp of every frame emitted, and the class sends the newest of them in
each ``actions`` and ``robot_status``, so a client watching a view can give
each frame its stamp by the order the frames arrive in.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

from reactor_runtime.interface.tracks import Output, Video

VIEW_SUFFIX = "_view"
"""What a camera's name ends with to name its view."""

MAX_VIEW_INTERVAL_S = 1.0
"""The longest interval between two frames of a camera that sets its view's rate, in seconds."""

VIEW_STAMPS = 64
"""How many of the newest stamps emitted on each view a message carries."""


def view_name(camera: str) -> str:
    """Return the name of the output that carries *camera*'s view."""
    return f"{camera}{VIEW_SUFFIX}"


def view_output(view: type[Output], camera: str, frame: Any) -> Output:
    """Return *frame* of *camera* as an instance of its view's output class.

    Args:
        view: The view's output class, as :func:`declare_views` returned it.
        camera: The camera the frame came from.
        frame: The frame, an ``(H, W, 3)`` ``uint8`` RGB array.
    """
    return view(**{view_name(camera): frame})


class ViewPacing:
    """Measure the interval between each camera's frames, the period its view plays out at.

    The interval of a frame is its capture stamp minus the capture stamp of
    the camera's previous frame, so the view plays at the rate the robot
    captured at, whatever jitter the network added on the way; when either
    frame has no stamp, it is the time between their arrivals instead. The
    first frame of a camera has no interval, nor does one whose interval is
    not above zero or is above :data:`MAX_VIEW_INTERVAL_S`, as after a pause
    or a jump of the robot's clock; its view then plays at the model's
    ``fps``.
    """

    def __init__(self) -> None:
        """Create a pacing that has seen no frame yet."""
        self._last: dict[str, tuple[int | None, float]] = {}

    def interval_s(
        self, camera: str, capture_time_us: int | None, arrived_at: float
    ) -> float | None:
        """Note a frame of *camera*, and return its interval from the previous one.

        Args:
            camera: The camera the frame came from.
            capture_time_us: The frame's capture stamp, or ``None`` for an
                unstamped frame.
            arrived_at: When the frame reached the runtime, in seconds on the
                monotonic clock.

        Returns:
            The interval in seconds, or ``None`` when there is none to measure.
        """
        last = self._last.get(camera)
        self._last[camera] = (capture_time_us, arrived_at)
        if last is None:
            return None
        last_stamp, last_at = last
        if capture_time_us is not None and last_stamp is not None:
            interval = (capture_time_us - last_stamp) / 1_000_000
        else:
            interval = arrived_at - last_at
        if not 0 < interval <= MAX_VIEW_INTERVAL_S:
            return None
        return interval

    def reset(self) -> None:
        """Forget every frame seen, so the next frame of each camera has no interval."""
        self._last.clear()


class ViewStamps:
    """The capture stamps of the frames emitted on each view, in emit order.

    Each view counts the frames emitted on it and keeps the stamps of the
    newest *size*, oldest first. With ``emitted`` frames counted and ``k``
    stamps kept, the stamp at position ``i`` is that of frame number
    ``emitted - k + i``, counting the view's frames from 0; messages that
    list overlapping windows therefore line up by that number. A frame that
    reached the view without a stamp is recorded as ``None``, so every frame
    emitted has its place.

    A frame is recorded once its emit returned. Emits drop frames rather
    than wait (``drop=True``), so a frame recorded may still never reach a
    connection whose playout is behind; a client matching by arrival order
    stays in step only while none is dropped on its way.

    Args:
        cameras: The cameras that have a view. Stamps of any other camera
            are ignored.
        size: How many of the newest stamps each view keeps. Defaults to
            :data:`VIEW_STAMPS`.
    """

    def __init__(self, cameras: Iterable[str], size: int = VIEW_STAMPS) -> None:
        """Create a record with no frame emitted on any of *cameras*' views."""
        self._stamps: dict[str, deque[int | None]] = {
            camera: deque(maxlen=size) for camera in cameras
        }
        self._emitted: dict[str, int] = dict.fromkeys(self._stamps, 0)

    def add(self, camera: str, capture_time_us: int | None) -> None:
        """Record that a frame stamped *capture_time_us* was emitted on *camera*'s view."""
        stamps = self._stamps.get(camera)
        if stamps is None:
            return
        stamps.append(capture_time_us)
        self._emitted[camera] += 1

    def emitted(self) -> dict[str, int]:
        """Return how many frames were emitted on each view, by camera name."""
        return dict(self._emitted)

    def stamps(self) -> dict[str, list[int | None]]:
        """Return the stamps of the newest frames emitted on each view, oldest first."""
        return {camera: list(stamps) for camera, stamps in self._stamps.items()}

    def reset(self) -> None:
        """Forget every frame emitted, so each view counts from 0 again."""
        for stamps in self._stamps.values():
            stamps.clear()
        self._emitted = dict.fromkeys(self._stamps, 0)


def resolve_views(owner: str, cameras: tuple[str, ...], views: Any) -> tuple[str, ...]:
    """Return the cameras a class's ``views`` setting names, in declaration order.

    Args:
        owner: The class's name, for the error message.
        cameras: The class's cameras, in declaration order.
        views: The setting: ``None`` for every camera, or the names of the
            cameras to view, an empty collection for none.

    Returns:
        The cameras to view, in the order *cameras* declares them.

    Raises:
        TypeError: *views* is a string or not a collection, or names a camera
            the class does not have, or the same camera twice.
    """
    if views is None:
        return cameras
    if isinstance(views, str | bytes) or not isinstance(views, Iterable):
        raise TypeError(
            f"{owner}.views must be None or a collection of camera names, got {views!r}"
        )
    named = list(views)
    for name in named:
        if not isinstance(name, str) or name not in cameras:
            raise TypeError(
                f"{owner}.views names {name!r}, which is not one of its cameras "
                f"({', '.join(cameras) or 'none'})"
            )
        if named.count(name) > 1:
            raise TypeError(f"{owner}.views names the camera {name!r} more than once")
    return tuple(camera for camera in cameras if camera in named)


def declare_views(
    owner: type, cameras: tuple[str, ...], inputs: Iterable[str]
) -> Mapping[str, type[Output]]:
    """Declare the view output of each of *cameras*, and return them by camera.

    Each view is an :class:`Output` subclass of its own holding one
    :class:`Video` track, ``<camera>_view``, so a view's frame is emitted
    without the others'. Declaring it registers it as an output of the model,
    as declaring any :class:`Output` does.

    Args:
        owner: The robot class the views belong to.
        cameras: The cameras to view.
        inputs: The names of every input track the class declares.

    Returns:
        Camera name to its view's output class, in the order of *cameras*.

    Raises:
        TypeError: A view's name is also the name of one of the class's
            inputs, so the track would be declared in both directions.
    """
    taken = set(inputs)
    declared: dict[str, type[Output]] = {}
    for camera in cameras:
        name = view_name(camera)
        if name in taken:
            raise TypeError(
                f"{owner.__qualname__} declares an input named {name!r}, the name of the "
                f"view of its camera {camera!r}; rename the input or leave {camera!r} "
                "out of views"
            )
        title = "".join(part.capitalize() for part in name.split("_"))
        declared[camera] = type(
            f"{owner.__name__}{title}",
            (Output,),
            {
                "__module__": owner.__module__,
                "__qualname__": f"{owner.__qualname__}.{title}",
                "__annotations__": {name: Video},
                "__doc__": f"The view of the camera {camera!r} of {owner.__qualname__}.",
            },
        )
    return declared
