"""Every capture a robot sends in an episode, kept with its step results: ``save_captures``.

With the class's ``save_captures`` on and step results saved, the runtime
keeps every capture the robot sent during an episode, whether or not a step
took it, and saves them with the episode's last step folder as two files:

``captures.jsonl``
    One capture per line, oldest first, stamps increasing::

        {"capture_time_us": 1000000, "state": {"joints": [0.1, 0.2]},
         "frames": {"scene": {"file": "scene/000000.rgb", "width": 640,
                              "height": 480, "capture_time_us": 1000000,
                              "stream": 0, "frame": 0}},
         "taken": true, "step": 12, "repeated": [], "missing": [],
         "unrecorded": []}

    ``capture_time_us`` is the capture's stamp on the robot's clock and
    ``state`` the state it joined, ``null`` when it has none. ``frames``
    holds each camera's frame: its size, its own stamp, and where it is in
    ``captures.mp4``, as the ``frame``-th frame of video stream ``stream``.
    ``taken`` says whether a step observed the capture and ``step`` which
    one, the :attr:`~reactor_runtime.apps.robot.Observation.step` its
    ``step.json`` names, ``null`` when none did. ``repeated`` and
    ``missing`` are the observation's lists of late tracks, and
    ``unrecorded`` the cameras whose frame the capture has but the file
    does not hold (see :class:`CaptureRecorder`).

``captures.mp4``
    One video stream per camera that sent a frame, in the order the class
    declares the cameras, encoded with the manifest's ``step_results:``
    codec settings. Each frame plays at its capture's time from the
    episode's first capture. A frame of odd width or height is padded by
    one edge row or column, which the line's ``width`` and ``height``
    leave out.

The lines are those of a recording replayed by the Reactor robot client's
replay tool, which reads a ``captures.jsonl`` whose frames are raw RGB8 files
at each ``file`` path: decoding stream ``stream`` of ``captures.mp4`` and
writing its ``frame``-th frame, cropped to ``width`` by ``height``, to
``file`` turns the folder into one. The other keys are this file's own and
the replay ignores them.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import shutil
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

from reactor_runtime.core import StepResultsConfig
from reactor_runtime.core.local_file import LocalFile
from reactor_runtime.log import get_logger
from reactor_runtime.recording.chunk_encoder import _PIXEL_FORMAT, _PROFILE
from reactor_runtime.step_results.mp4 import _decode_time, _even, _video_options

logger = get_logger(__name__)

CAPTURES_FILE = "captures.jsonl"
"""The file that lists an episode's captures, one per line."""

CAPTURES_VIDEO = "captures.mp4"
"""The file of an episode's camera frames, one video stream per camera."""

CAPTURE_FILES = frozenset({CAPTURES_FILE, CAPTURES_VIDEO})
"""Every file name ``save_captures`` keeps."""

CAPTURE_BACKLOG = 64
"""How many captures may wait to be encoded before the frames of the next are not kept."""

# Frame times in the video are the robot's own stamps, in microseconds.
_TIME_BASE = Fraction(1, 1_000_000)
# The encoder's nominal rate, for its rate control; the frames carry their own times.
_NOMINAL_FPS = 30


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """One camera's frame of a capture: an ``(H, W, 3)`` ``uint8`` array and its own stamp."""

    data: np.ndarray
    capture_time_us: int


@dataclass(frozen=True, slots=True)
class Capture:
    """One capture as the robot sent it: its stamp, each camera's frame and its state.

    Attributes:
        capture_time_us: The capture's stamp on the robot's clock.
        frames: Each camera's frame, by camera name; a camera the capture
            has no frame of is left out.
        state: The robot state it joined, or ``None`` without one.
        repeated: The tracks whose item is the last one seen again.
        missing: The tracks it holds no item for.
    """

    capture_time_us: int
    frames: Mapping[str, CapturedFrame]
    state: Mapping[str, Any] | None
    repeated: frozenset[str] = field(default_factory=frozenset)
    missing: frozenset[str] = field(default_factory=frozenset)


class CaptureRecorder:
    """Keep the captures of one episode and encode their frames as they come.

    :meth:`add` takes a capture newer than every one taken before, and
    :meth:`took` marks one a step observed. Frames are encoded on a worker
    thread of the recorder's own, one camera stream at a time, into a
    temporary directory, so memory holds only the captures waiting to be
    encoded, at most :data:`CAPTURE_BACKLOG` of them, and each capture's line.
    A capture that finds the backlog full is kept without its frames, which
    its line lists as ``unrecorded``, and so is a camera's frame that is not
    an ``(H, W, 3)`` ``uint8`` array or whose size differs from the camera's
    first frame in the episode.

    :meth:`finish` waits for the encoder and writes the episode's files;
    :meth:`discard` drops them. Either ends the recorder. Both block, so the
    caller runs them off the event loop; :meth:`add` and :meth:`took` are
    called from one thread, the event loop's.

    Args:
        cameras: The class's cameras, in the order the video's streams take.
        config: The manifest's ``step_results:`` settings, whose codec the
            frames are encoded with.
        episode: The episode the captures belong to.
    """

    def __init__(self, cameras: Sequence[str], config: StepResultsConfig, episode: int) -> None:
        """Create a recorder that holds no capture yet."""
        self.episode = episode
        self._cameras = tuple(cameras)
        self._config = config
        self._lines: list[dict[str, Any]] = []
        self._by_stamp: dict[int, dict[str, Any]] = {}
        self._first_us: int | None = None
        self._last_us: int | None = None
        self._next_frame: dict[str, int] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()
        self._backlog = 0
        self._executor: ThreadPoolExecutor | None = None
        self._directory: Path | None = None
        self._writers: dict[str, _CameraWriter] = {}
        self._failed: str | None = None
        self._ended = False

    @property
    def last_us(self) -> int | None:
        """The stamp of the newest capture taken, or ``None`` before the first."""
        return self._last_us

    def __len__(self) -> int:
        """Return how many captures the recorder holds."""
        return len(self._lines)

    def add(self, capture: Capture, *, step: int | None = None) -> bool:
        """Keep *capture*, marked taken by *step* when given, and start encoding its frames.

        Returns:
            Whether it was kept: ``False`` for a capture stamped at or before
            the newest one kept, or once the recorder has ended.
        """
        stamp = capture.capture_time_us
        if self._ended or (self._last_us is not None and stamp <= self._last_us):
            return False
        if self._first_us is None:
            self._first_us = stamp
        self._last_us = stamp
        with self._lock:
            full = self._backlog >= CAPTURE_BACKLOG
        frames: dict[str, dict[str, Any]] = {}
        encode: list[tuple[str, np.ndarray]] = []
        unrecorded: list[str] = []
        for camera in self._cameras:
            frame = capture.frames.get(camera)
            if frame is None:
                continue
            data = frame.data
            if full or not _is_rgb(data):
                unrecorded.append(camera)
                continue
            size = (int(data.shape[1]), int(data.shape[0]))
            if self._sizes.setdefault(camera, size) != size:
                unrecorded.append(camera)
                continue
            index = self._next_frame.get(camera, 0)
            self._next_frame[camera] = index + 1
            frames[camera] = {
                "file": f"{camera}/{index:06d}.rgb",
                "width": size[0],
                "height": size[1],
                "capture_time_us": frame.capture_time_us,
                "frame": index,
            }
            encode.append((camera, data))
        line = {
            "capture_time_us": stamp,
            "state": None if capture.state is None else dict(capture.state),
            "frames": frames,
            "taken": step is not None,
            "step": step,
            "repeated": sorted(capture.repeated),
            "missing": sorted(capture.missing),
            "unrecorded": unrecorded,
        }
        self._lines.append(line)
        self._by_stamp[stamp] = line
        if encode:
            with self._lock:
                self._backlog += 1
            self._pool().submit(self._encode, encode, stamp - self._first_us)
        return True

    def took(self, capture_time_us: int, step: int) -> bool:
        """Mark the capture stamped *capture_time_us* as observed by *step*.

        Returns:
            Whether the recorder holds that capture.
        """
        line = self._by_stamp.get(capture_time_us)
        if line is None:
            return False
        line["taken"] = True
        line["step"] = step
        return True

    def finish(self) -> dict[str, LocalFile]:
        """Wait for the encoder and write the episode's files; the recorder ends.

        Blocks while the frames still waiting are encoded. The files stay on
        disk until :meth:`discard`.

        Returns:
            ``captures.jsonl`` and ``captures.mp4``, as files to keep with a
            step. Empty when the recorder holds no capture. ``captures.mp4`` is
            left out when no frame was kept or the frames could not be
            encoded, which is logged.
        """
        self._ended = True
        self._stop_pool()
        if not self._lines:
            return {}
        directory = self._workdir()
        files: dict[str, LocalFile] = {}
        streams = self._close_writers()
        if streams:
            video = directory / CAPTURES_VIDEO
            try:
                _remux([self._writers[camera].path for camera in streams], video)
                files[CAPTURES_VIDEO] = LocalFile(video)
            except (OSError, ValueError, av.FFmpegError) as error:
                logger.warning("captured frames not saved", error=str(error))
                video.unlink(missing_ok=True)
                streams = []
        index = {camera: at for at, camera in enumerate(streams)}
        listing = directory / CAPTURES_FILE
        with listing.open("w", encoding="utf-8") as out:
            for line in self._lines:
                if not streams:
                    line["unrecorded"] = sorted({*line["unrecorded"], *line["frames"]})
                    line["frames"] = {}
                for camera, entry in line["frames"].items():
                    entry["stream"] = index[camera]
                out.write(json.dumps(line, separators=(",", ":"), default=str))
                out.write("\n")
        files[CAPTURES_FILE] = LocalFile(listing)
        return files

    def discard(self) -> None:
        """Drop every capture and file the recorder holds; the recorder ends."""
        self._ended = True
        self._stop_pool()
        self._close_writers()
        self._lines.clear()
        self._by_stamp.clear()
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None

    def _pool(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-captures")
        return self._executor

    def _stop_pool(self) -> None:
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True)

    def _workdir(self) -> Path:
        if self._directory is None:
            self._directory = Path(tempfile.mkdtemp(prefix="reactor-robot-captures-"))
        return self._directory

    def _encode(self, frames: list[tuple[str, np.ndarray]], pts: int) -> None:
        """Encode one capture's frames, on the recorder's worker thread."""
        try:
            if self._failed is not None:
                return
            for camera, data in frames:
                writer = self._writers.get(camera)
                if writer is None:
                    writer = _CameraWriter(self._workdir() / f"{camera}.mp4", data, self._config)
                    self._writers[camera] = writer
                writer.encode(data, pts)
        except (OSError, ValueError, av.FFmpegError) as error:
            self._failed = str(error)
            logger.warning("captured frames not encoded", error=str(error))
        finally:
            with self._lock:
                self._backlog -= 1

    def _close_writers(self) -> list[str]:
        """Close every camera's stream and return the cameras whose stream is whole."""
        whole: list[str] = []
        for camera in self._cameras:
            writer = self._writers.get(camera)
            if writer is None:
                continue
            try:
                writer.close()
            except (OSError, ValueError, av.FFmpegError) as error:
                self._failed = self._failed or str(error)
                logger.warning("captured frames not encoded", error=str(error))
                continue
            whole.append(camera)
        return [] if self._failed is not None else whole


class _CameraWriter:
    """One camera's frames, encoded into an MP4 file of their own as they come."""

    def __init__(self, path: Path, first: np.ndarray, config: StepResultsConfig) -> None:
        self.path = path
        self._container = av.open(str(path), mode="w", format="mp4")
        self._closed = False
        try:
            stream = self._container.add_stream(
                "libx264" if config.video_codec == "h264" else "libx265",
                rate=_NOMINAL_FPS,
                options=_video_options(config, _NOMINAL_FPS),
            )
            stream.width = first.shape[1] + first.shape[1] % 2
            stream.height = first.shape[0] + first.shape[0] % 2
            stream.pix_fmt = _PIXEL_FORMAT
            stream.profile = _PROFILE
            stream.codec_context.time_base = _TIME_BASE
            self._stream = stream
        except BaseException:
            self._container.close()
            raise

    def encode(self, frame: np.ndarray, pts: int) -> None:
        picture = av.VideoFrame.from_ndarray(_even(frame), format="rgb24")
        picture.pts = pts
        picture.time_base = _TIME_BASE
        for packet in self._stream.encode(picture):
            self._container.mux(packet)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for packet in self._stream.encode(None):
                self._container.mux(packet)
        finally:
            self._container.close()


def _remux(parts: list[Path], path: Path) -> None:
    """Copy the one video stream of each of *parts* into one MP4 at *path*, without re-encoding."""
    with contextlib.ExitStack() as stack:
        inputs = [stack.enter_context(av.open(str(part), mode="r")) for part in parts]
        output = av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"})
        try:
            streams = [
                output.add_stream_from_template(source.streams.video[0]) for source in inputs
            ]

            def packets(source: av.container.InputContainer, stream: Any) -> Iterator[av.Packet]:
                for packet in source.demux(source.streams.video[0]):
                    if packet.dts is None:
                        continue
                    packet.stream = stream
                    yield packet

            merged = heapq.merge(
                *(packets(source, stream) for source, stream in zip(inputs, streams, strict=True)),
                key=_decode_time,
            )
            for packet in merged:
                output.mux(packet)
        finally:
            output.close()


def _is_rgb(data: Any) -> bool:
    return (
        isinstance(data, np.ndarray)
        and data.ndim == 3
        and data.shape[2] == 3
        and data.shape[0] > 0
        and data.shape[1] > 0
        and data.dtype == np.uint8
    )
