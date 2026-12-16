"""Writing one step's output as a single MP4 file, :func:`write_mp4`.

Every track of the step's output becomes its own stream in the file: the video
tracks first, as H.264 or H.265 streams, then the audio tracks, each in the
order the output declares them. The file is written once, from a whole step,
so it needs none of the recorder's segmenting or timeline work: each video
stream plays its frames at the step's frame rate from the start of the file,
and each audio stream plays its samples at the track's own rate. The writer
reports each video stream it wrote as a :class:`VideoUsage`.

A long H.264 track is encoded in parts at the same time, each part by its own
encoder, and the parts are joined into one stream (:func:`_encode_parts`).
"""

from __future__ import annotations

import contextlib
import heapq
import io
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
import numpy.typing as npt

from reactor_runtime.core import MediaBundle, StepResultsConfig, TrackData, TrackKind
from reactor_runtime.recording.chunk_encoder import _PIXEL_FORMAT, _PROFILE
from reactor_runtime.step_results.usage import VideoUsage

# The rate an audio track plays at when its track declares none.
_DEFAULT_SAMPLE_RATE = 48_000

# The fewest frames an H.265 track is encoded with B-frames. x265 releases up to
# 4.3 compute the decode time of the first frames from a value set only once
# the third frame arrives, so the packets of a shorter track carry a decode
# time read from uninitialised memory, which the MP4 muxer can refuse
# ("pts/dts pair unsupported"). Fixed upstream after 4.3:
# https://github.com/Multicorewareinc/x265/issues/781. A track this short has
# nothing to reorder, and without B-frames x265 gives each packet its
# presentation time as its decode time.
_X265_REORDER_FRAMES = 3

# One libx264 encoder runs its work on few cores: on a 64-CPU limit, a
# 124-frame 768x1344 track took 0.85 s in one piece and 0.52 s in four parts
# of eight threads each, at the same quality against the frames. Each part
# opens on a keyframe, so a track in four parts is about 9% larger. A part
# shorter than this many frames would spend most of its size on that keyframe;
# at 31, a 124-frame track (a 5 s clip at 24 fps) splits in four.
_PART_MIN_FRAMES = 31
_MOST_PARTS = 4
_MOST_THREADS_PER_PART = 8
_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def write_mp4(
    path: Path, bundle: MediaBundle, fps: float, config: StepResultsConfig
) -> tuple[VideoUsage, ...]:
    """Encode every track of *bundle* into one MP4 file at *path*.

    A video track's payload is one ``(H, W, 3)`` ``uint8`` frame or a batch of
    them, ``(N, H, W, 3)``, played at *fps*. A frame with an odd width or
    height is padded by one row or column, repeating the edge, because the
    encoder's pixel format needs even dimensions. An audio track's payload is
    ``int16`` mono samples, played at the track's rate. The file is moved to
    a progressive layout, so it plays while it downloads.

    An H.264 track of 62 frames or more is encoded in up to four parts at the
    same time, never more parts than the CPUs the process may use, and joined
    into one stream; each part opens on a keyframe, so the track holds one
    keyframe per part.

    A file that fails part-way is removed, so *path* holds either a whole file
    or nothing.

    Args:
        path: Where to write the file.
        bundle: The step's output, one payload per track.
        fps: The rate the video frames play at, in frames per second.
        config: The codec and quality settings.

    Returns:
        One entry per video stream, in the order the file holds them, each as
        the file holds it: its frame count, its padded size, and the rate it
        plays at. Audio streams have no entry.

    Raises:
        ValueError: If *fps* is not positive, *bundle* has no tracks, or a
            video payload is not an RGB frame or a batch of them.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if not bundle.tracks:
        raise ValueError("a step output with no tracks has nothing to encode")
    # Read every payload before the file is opened, so a payload it cannot
    # encode is refused without leaving a file behind.
    videos = [
        (track, _video_frames(track))
        for track in bundle.tracks.values()
        if track.info.kind is TrackKind.VIDEO
    ]
    audios = [track for track in bundle.tracks.values() if track.info.kind is TrackKind.AUDIO]
    rate = Fraction(fps).limit_denominator(1001)
    joined: list[_Parts | None] = []
    try:
        # A track encoded in parts is encoded before the file is opened: its
        # stream copies the parts' stream.
        for _, frames in videos:
            joined.append(_encode_parts(frames, rate, config))
        container = av.open(str(path), mode="w", format="mp4", options={"movflags": "+faststart"})
        try:
            # The muxer writes the file header with the first packet, so every
            # stream is added before any is encoded.
            video_streams = [
                _add_video(container, frames, rate, config)
                if parts is None
                else container.add_stream_from_template(parts.template)
                for (_, frames), parts in zip(videos, joined, strict=True)
            ]
            audio_streams = [_add_audio(container, track, config) for track in audios]
            encoded = [
                *(
                    _encode_video(stream, frames) if parts is None else parts.packets
                    for (_, frames), stream, parts in zip(
                        videos, video_streams, joined, strict=True
                    )
                ),
                *(
                    _encode_audio(stream, track)
                    for track, stream in zip(audios, audio_streams, strict=True)
                ),
            ]
            for stream, parts in zip(video_streams, joined, strict=True):
                for packet in parts.packets if parts is not None else ():
                    packet.stream = stream
            # The muxer buffers only a bounded span of one stream while it waits
            # for the others, so every stream's packets go in by decode time.
            for packet in heapq.merge(*encoded, key=_decode_time):
                container.mux(packet)
            container.close()
        except BaseException:
            with contextlib.suppress(Exception):
                container.close()
            path.unlink(missing_ok=True)
            raise
    finally:
        for parts in joined:
            if parts is not None:
                parts.close()
    return tuple(
        VideoUsage(
            track=track.info.name,
            file=path.name,
            duration_s=float(len(frames) / rate),
            frames=len(frames),
            fps=float(rate),
            width=stream.width,
            height=stream.height,
        )
        for (track, frames), stream in zip(videos, video_streams, strict=True)
    )


@dataclass
class _Parts:
    """A video track encoded in parts, ready to mux as one stream.

    Attributes:
        files: Each part as an MP4 file in memory, opened for reading. They
            stay open until the track's packets are muxed.
        template: The first part's stream, for the joined stream to copy.
        packets: Every part's packets in order, with the timestamps of the
            joined track, in ``template``'s time base.
    """

    files: list[av.container.InputContainer]
    template: av.VideoStream
    packets: list[av.Packet]

    def close(self) -> None:
        """Close every part's file."""
        for file in self.files:
            file.close()


def _encode_parts(
    frames: npt.NDArray[Any], rate: Fraction, config: StepResultsConfig
) -> _Parts | None:
    """Encode *frames* in parts at the same time, or return ``None`` for one piece.

    Only an H.264 track of at least two parts of :data:`_PART_MIN_FRAMES` is
    split, into at most :data:`_MOST_PARTS` and never more parts than the CPUs
    the process may use, so a one-CPU process encodes in one piece. Each part
    is a whole MP4 encoded
    by its own libx264 encoder on its own thread, with the CPUs the process may
    use shared between them. The parts' streams have the same parameters and
    headers, so their packets join into one stream: each part opens on a
    keyframe, and its timestamps are moved to where its first frame plays.
    """
    cpus = _available_cpus()
    count = min(_part_count(config, len(frames)), cpus)
    if count < 2:
        return None
    threads = max(1, min(_MOST_THREADS_PER_PART, cpus // count))
    bounds = [len(frames) * index // count for index in range(count + 1)]
    with ThreadPoolExecutor(max_workers=count) as pool:
        buffers = list(
            pool.map(
                lambda index: _encode_part(
                    frames[bounds[index] : bounds[index + 1]], rate, config, threads
                ),
                range(count),
            )
        )
    files = [av.open(buffer, mode="r", format="mp4") for buffer in buffers]
    try:
        template = files[0].streams.video[0]
        packets: list[av.Packet] = []
        for start, file in zip(bounds, files, strict=False):
            stream = file.streams.video[0]
            offset = round(start / rate / stream.time_base)
            for packet in file.demux(stream):
                # The demuxer ends each stream with an empty packet.
                if packet.size == 0:
                    continue
                if packet.pts is not None:
                    packet.pts += offset
                if packet.dts is not None:
                    packet.dts += offset
                packets.append(packet)
    except BaseException:
        for file in files:
            file.close()
        raise
    return _Parts(files=files, template=template, packets=packets)


def _encode_part(
    frames: npt.NDArray[Any], rate: Fraction, config: StepResultsConfig, threads: int
) -> io.BytesIO:
    """Encode *frames* as a video-only MP4 in memory, played from time zero."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = _add_video(container, frames, rate, config, threads=threads)
        for packet in _encode_video(stream, frames):
            container.mux(packet)
    buffer.seek(0)
    return buffer


def _part_count(config: StepResultsConfig, frame_count: int) -> int:
    """Return how many parts a track of *frame_count* frames is encoded in."""
    if config.video_codec != "h264":
        return 1
    return max(1, min(_MOST_PARTS, frame_count // _PART_MIN_FRAMES))


def _available_cpus(cpu_max: Path = _CPU_MAX) -> int:
    """Return how many CPUs the process may use.

    It is the CPUs the process may run on, lowered to the container's CPU
    limit (cgroup v2 ``cpu.max``) when there is one: a process in a limited
    container still sees every CPU of its host, and a container can set both
    limits.
    """
    on_host = hasattr(os, "sched_getaffinity")
    cpus = len(os.sched_getaffinity(0)) if on_host else (os.cpu_count() or 1)
    with contextlib.suppress(OSError, ValueError):
        quota, period = cpu_max.read_text().split()[:2]
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    return cpus


def _add_video(
    container: av.container.OutputContainer,
    frames: npt.NDArray[Any],
    rate: Fraction,
    config: StepResultsConfig,
    threads: int | None = None,
) -> av.VideoStream:
    stream = container.add_stream(
        "libx264" if config.video_codec == "h264" else "libx265",
        rate=rate,
        options=_video_options(config, len(frames), threads),
    )
    stream.width = frames.shape[2] + frames.shape[2] % 2
    stream.height = frames.shape[1] + frames.shape[1] % 2
    stream.pix_fmt = _PIXEL_FORMAT
    stream.profile = _PROFILE
    stream.time_base = 1 / rate
    return stream


def _add_audio(
    container: av.container.OutputContainer, track: TrackData, config: StepResultsConfig
) -> av.AudioStream:
    rate = int(track.info.rate) or _DEFAULT_SAMPLE_RATE
    # ``add_stream`` is overloaded on a literal set of codec names, so the
    # configured codec resolves to the catch-all return type.
    stream = cast(
        "av.AudioStream", container.add_stream(config.audio_codec, rate=rate, layout="mono")
    )
    stream.bit_rate = config.audio_bitrate_kbps * 1000
    return stream


def _encode_video(stream: av.VideoStream, frames: npt.NDArray[Any]) -> list[av.Packet]:
    packets: list[av.Packet] = []
    for index, frame in enumerate(frames):
        picture = av.VideoFrame.from_ndarray(_even(frame), format="rgb24")
        picture.pts = index
        picture.time_base = stream.time_base
        packets.extend(stream.encode(picture))
    packets.extend(stream.encode(None))
    return packets


def _encode_audio(stream: av.AudioStream, track: TrackData) -> list[av.Packet]:
    rate = stream.rate
    samples = np.ascontiguousarray(track.data, dtype=np.int16).reshape(1, -1)
    block = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
    block.rate = rate
    block.pts = 0
    block.time_base = Fraction(1, rate)
    return [*stream.encode(block), *stream.encode(None)]


def _decode_time(packet: av.Packet) -> Fraction:
    """Return when *packet* is decoded, in seconds, so streams can be merged in order."""
    stamp = packet.dts if packet.dts is not None else packet.pts
    if stamp is None or packet.time_base is None:
        return Fraction(0)
    return stamp * packet.time_base


def _video_frames(track: TrackData) -> npt.NDArray[Any]:
    """Return a video payload as a batch of ``(H, W, 3)`` frames."""
    data = track.data
    frames = data[np.newaxis] if data.ndim == 3 else data
    if frames.ndim != 4 or frames.shape[3] != 3 or frames.shape[0] == 0:
        raise ValueError(
            f"video track {track.info.name!r} must be (H, W, 3) or (N, H, W, 3); "
            f"got shape {data.shape}"
        )
    return frames


def _even(frame: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Pad a frame with an odd width or height by one edge row or column."""
    pad_rows, pad_cols = frame.shape[0] % 2, frame.shape[1] % 2
    if pad_rows or pad_cols:
        frame = np.pad(frame, ((0, pad_rows), (0, pad_cols), (0, 0)), mode="edge")
    return np.ascontiguousarray(frame, dtype=np.uint8)


def _video_options(
    config: StepResultsConfig, frame_count: int, threads: int | None = None
) -> dict[str, str]:
    """Build the private encoder options for the configured video codec and track length.

    *threads* caps the encoder's worker threads; ``None`` lets it choose.
    """
    options = {"preset": config.video_preset, "crf": str(config.video_crf)}
    if threads is not None:
        options["threads"] = str(threads)
    if config.video_codec != "h264":
        # x265 prints a configuration banner to stderr at its default
        # verbosity, which libav's own log level does not reach.
        params = ["log-level=warning"]
        if frame_count < _X265_REORDER_FRAMES:
            params.append("bframes=0")
        options["x265-params"] = ":".join(params)
    return options
