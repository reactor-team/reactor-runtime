"""Declare the camera views of a robot policy: one video output per camera.

A view replays a camera of the robot to the clients that watch the session,
such as an operator. Each camera the class's ``views`` setting names gets a
video output named after it, ``<camera>_view``::

    view_name("scene")  # "scene_view"

To a client a view is an ordinary output: it is in the contract and the
schema like any other track, and a client resumes it to watch it.

The views go out together, one chunk per tick: in a streamed session each
tick emits the newest frame queued for every view, and in a stepped session
the n-th frame of every viewed camera in a request goes out with the
others' before the step runs
(:class:`~reactor_runtime.apps.robot.stepped.StepViews`). Each chunk plays
at the shortest frame interval among the cameras sending, as
:class:`ViewPacing` measures each from the interval between its frames.

Each frame a view emits carries the ``capture_time_us`` the robot stamped it
with in its frame metadata, ``{"capture_time_us": 1712345678901}``, so a
client watching the view reads which capture each frame shows from the frame
itself, whatever frames were dropped before it arrived. A frame that reached
the view without a stamp carries no metadata.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from types import MappingProxyType
from typing import Any

from reactor_runtime.interface.tracks import OUTPUT_REGISTRY, Output, TrackPayload, Video

VIEW_SUFFIX = "_view"
"""What a camera's name ends with to name its view."""

MAX_VIEW_INTERVAL_S = 1.0
"""The longest interval between two frames of a camera that sets its view's rate, in seconds."""

VIEW_STAMP_KEY = "capture_time_us"
"""The key of the capture stamp in the metadata of each view frame."""

_VIEW_MARK = "__robot_view__"
"""Set on each generated view class, so a class redefined later may replace its own views."""


def view_name(camera: str) -> str:
    """Return the name of the output that carries *camera*'s view."""
    return f"{camera}{VIEW_SUFFIX}"


def view_output(
    view: type[Output], camera: str, frame: Any, capture_time_us: int | None = None
) -> Output:
    """Return *frame* of *camera* as an instance of its view's output class.

    Args:
        view: The view's output class, as :func:`declare_views` returned it.
        camera: The camera the frame came from.
        frame: The frame, an ``(H, W, 3)`` ``uint8`` RGB array.
        capture_time_us: The frame's capture stamp, sent in its metadata as
            ``{"capture_time_us": ...}``; ``None`` sends the frame without
            metadata.
    """
    if capture_time_us is None:
        return view(**{view_name(camera): frame})
    payload = TrackPayload(frame, metadata={VIEW_STAMP_KEY: capture_time_us})
    return view(**{view_name(camera): payload})


class ViewPacing:
    """Measure the interval between each camera's frames, the period its view plays out at.

    The interval of a frame is its capture stamp minus the capture stamp of
    the camera's previous frame, so the view plays at the rate the robot
    captured at, whatever jitter the network added on the way; when either
    frame has no stamp, it is the time between their arrivals instead. The
    first frame of a camera has no interval, nor does one whose interval is
    not above zero or is above :data:`MAX_VIEW_INTERVAL_S`, as after a pause
    or when a robot with another clock connects; its view then plays at the
    model's ``fps``.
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
        TypeError: *views* is a string or not a collection (a generator or
            another one-shot iterable included), or names a camera
            the class does not have, or the same camera twice.
    """
    if views is None:
        return cameras
    if isinstance(views, str | bytes) or not isinstance(views, Collection):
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
    as declaring any :class:`Output` does. Every view is checked before any
    is declared, so a class whose views fail registers none of them.

    Args:
        owner: The robot class the views belong to.
        cameras: The cameras to view.
        inputs: The names of every input track the class declares.

    Returns:
        Camera name to its view's output class, in the order of *cameras*, as
        a read-only mapping.

    Raises:
        TypeError: A view's name is also the name of one of the class's
            inputs, so the track would be declared in both directions, or the
            view's output class, ``<Class><Camera>View``, would take the
            registry name of an output the model already declares, or two
            cameras' views would take the same class name (``cam_1`` and
            ``cam1`` both name ``<Class>Cam1View``).
    """
    taken = set(inputs)
    prepared: list[tuple[str, str, str, str]] = []
    class_names: dict[str, str] = {}
    for camera in cameras:
        name = view_name(camera)
        if name in taken:
            raise TypeError(
                f"{owner.__qualname__} declares an input named {name!r}, the name of the "
                f"view of its camera {camera!r}; rename the input or leave {camera!r} "
                "out of views"
            )
        title = "".join(part.capitalize() for part in name.split("_"))
        class_name = f"{owner.__name__}{title}"
        if class_name in class_names:
            raise TypeError(
                f"{owner.__qualname__} declares the views of its cameras "
                f"{class_names[class_name]!r} and {camera!r} as the same output "
                f"{class_name!r}; rename one of the cameras or leave it out of views"
            )
        class_names[class_name] = camera
        existing = OUTPUT_REGISTRY.get(class_name)
        if existing is not None and not getattr(existing, _VIEW_MARK, False):
            raise TypeError(
                f"{owner.__qualname__} declares the view of its camera {camera!r} as the "
                f"output {class_name!r}, but an output of that name is already declared; "
                f"rename that output or leave {camera!r} out of views"
            )
        prepared.append((camera, name, title, class_name))
    declared = {
        camera: type(
            class_name,
            (Output,),
            {
                "__module__": owner.__module__,
                "__qualname__": f"{owner.__qualname__}.{title}",
                "__annotations__": {name: Video},
                "__doc__": f"The view of the camera {camera!r} of {owner.__qualname__}.",
                _VIEW_MARK: True,
            },
        )
        for camera, name, title, class_name in prepared
    }
    return MappingProxyType(declared)
