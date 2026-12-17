"""Neutral value vocabulary shared across the runtime.

The plain data every component passes around: connection identifiers, command
failures, inbound and outbound media, the capabilities a transport advertises,
and the health a component reports. These carry no behaviour beyond small pure
helpers and depend on nothing else in the package, so they sit at the root of
the import graph.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Any, NewType

import numpy as np
import numpy.typing as npt

from reactor_runtime.core.local_file import OwnedLocalFile

ConnId = NewType("ConnId", int)
"""Identifier for one client connection within a session.

Allocated centrally so that multiple ingresses cannot collide. A type distinct
from a bare ``int`` keeps connection ids from being confused with counts,
indices, or other integers at the boundaries.
"""


@dataclass(frozen=True)
class CommandFailure:
    """A command's failure, on its way back to the client that issued it.

    What a handler's failure looks like once it leaves model code: the reason a
    client can read, stripped of the exception that produced it. The runtime
    carries it out the same path as a successful reply, correlated with the same
    request id, so an awaiting client rejects rather than waits.

    Attributes:
        code: Short, stable token the client branches on.
        message: Readable explanation for the client.
    """

    code: str
    message: str


@dataclass(frozen=True)
class FrameStage:
    """The time a track's frames spent in one stage of their trip, over one window.

    The stages cover the trip between the client's app and the model:
    ``submit``, ``encode_wait``, ``encode``, ``packetize``, ``pacer``,
    ``jitter_buffer``, ``decode``, ``sink_convert``, ``handoff``,
    ``delivery`` (with its parts ``to_rgb`` and ``loop_wait``),
    ``input_wait``, ``process_input``, ``generate``, ``process_output``,
    ``emit``, ``output_pacing`` and ``output_queue`` (with its parts
    ``feed_wait``, ``to_bgra`` and ``ingest``), in the order a frame goes
    through them. A part names its stage in ``part_of``. Each side
    reports the stages it can see. The set grows, so a reader ignores a name
    it does not know.

    Attributes:
        name: The stage.
        total_ms: The time all *frames* frames spent in the stage together,
            so the average per frame is ``total_ms / frames``.
        frames: How many frames the window counted in the stage.
        part_of: The stage this one is a part of, whose time includes it, or
            ``""`` for a stage of its own. Adding a part to its stage counts
            its time twice.
    """

    name: str
    total_ms: float
    frames: int
    part_of: str = ""


@dataclass(frozen=True)
class MessageStage:
    """The time a connection's data-channel messages spent in one stage, over one window.

    Each side reports the stages it times, in the order a message goes
    through them. Only the data channel that carries commands is timed. The
    set grows, so a reader ignores a name it does not know.

    Attributes:
        name: The stage.
        total_ms: The time all *messages* messages spent in the stage
            together, so the average per message is ``total_ms / messages``.
        messages: How many messages the window counted in the stage.
        part_of: The stage this one is a part of, whose time includes it, or
            ``""`` for a stage of its own. Adding a part to its stage counts
            its time twice.
    """

    name: str
    total_ms: float
    messages: int
    part_of: str = ""


@dataclass(frozen=True)
class ClientTrackStat:
    """One WebRTC quality reading a client took for one of its tracks.

    Carries the client's own view of its receive-side quality — bitrate, frame
    rate, packet loss, jitter, round-trip time — sourced from the browser's own
    ``getStats()``, which is the only vantage point onto that side of the
    connection. Values are taken as reported; the runtime attaches the
    connection identity itself rather than trusting anything the payload might
    claim, because the payload carries none.

    The typed fields carry the facts about the track that are not numbers:
    ``kind``/``direction``/``codec`` are fixed for the track, and
    ``codec_implementation``/``hardware_codec`` describe it at the time of
    the reading, since the client's engine can switch implementation
    mid-session. :attr:`metrics` is where the actual measurements live,
    because that set grows as new stats become worth reporting, without a
    schema change.

    Attributes:
        timestamp: When the client took this reading, on its own clock, in
            epoch milliseconds.
        track_name: The track the reading is for.
        kind: The track's kind; ``None`` when the client did not say.
        direction: The track's direction from the client's own perspective;
            ``None`` when the client did not say.
        codec: The negotiated codec, e.g. ``"VP9"``, ``"opus"`` — empty when
            the browser hasn't reported it yet.
        paused: Whether the client has this track paused right now.
        metrics: The reading's measurements, by name — e.g.
            ``"bitrate_bps"``, ``"frames_per_second"``, ``"packets_lost"``,
            ``"packets_received"``, ``"jitter_ms"``, ``"round_trip_time_ms"``,
            ``"frames_decoded"``, ``"frames_dropped"``, ``"frame_width"``,
            ``"frame_height"``, ``"nack_count"``, ``"keyframe_requests"``.
            A cumulative counter (e.g. ``packets_lost``) rides here as a raw
            count, not a ratio computed once elsewhere — a ratio from two
            readings with different totals cannot be re-aggregated correctly
            afterward; a raw count can always be summed and divided once, at
            query time.
        frame_stages: Where the track's frames spent their time since the
            client's previous batch, stage by stage.
        codec_implementation: The encoder (a track the client sends) or
            decoder (one it receives) the client runs for a video track, as
            its media engine names it, e.g. ``"libvpx"``; empty when unknown.
        hardware_codec: Whether the client's media engine reports that
            implementation as power efficient, which in practice means
            hardware accelerated; ``None`` when the client does not say.
    """

    timestamp: int
    track_name: str
    kind: TrackKind | None
    direction: ClientTrackDirection | None
    codec: str
    paused: bool
    metrics: Mapping[str, float]
    frame_stages: tuple[FrameStage, ...] = ()
    codec_implementation: str = ""
    hardware_codec: bool | None = None


@dataclass(frozen=True)
class ClientEnvironment:
    """The SDK and the system a client runs on, as it describes them.

    Every field is empty when the client does not know it.

    Attributes:
        sdk_type: The SDK, e.g. ``"python"``, ``"js"``, ``"cpp"``.
        sdk_version: The SDK's version, e.g. ``"1.10.0"``.
        os: The operating system, e.g. ``"macos"``, ``"linux"``, or
            ``"browser"`` for the JavaScript SDK.
        os_version: The operating system's version as the client reads it.
        arch: The CPU architecture, e.g. ``"aarch64"``.
        device_model: The device's hardware model as the system names it,
            e.g. ``"iPhone15,2"``.
    """

    sdk_type: str = ""
    sdk_version: str = ""
    os: str = ""
    os_version: str = ""
    arch: str = ""
    device_model: str = ""


@dataclass(frozen=True)
class ClientConnectionStat:
    """A connection-wide reading, not tied to any one track.

    e.g. ``"available_outgoing_bitrate_bps"`` (the client engine's own
    estimate of outgoing headroom — the encoder's own belief, not a
    measurement of the user's internet) or ``"time_to_connect_ms"`` (how long
    this connection waited to establish, start to "ready"). A client sends
    this reading on every batch; a one-time fact like ``"time_to_connect_ms"``
    is in ``metrics`` only on the first batch after connecting.

    Attributes:
        timestamp: When the client took this reading, on its own clock, in
            epoch milliseconds.
        metrics: The reading's measurements, by name.
        environment: What the client runs on, sent on every batch; ``None``
            from a client that does not send it.
        message_stages: Where the client's data-channel messages spent their
            time since its previous batch, stage by stage.
    """

    timestamp: int
    metrics: Mapping[str, float]
    environment: ClientEnvironment | None = None
    message_stages: tuple[MessageStage, ...] = ()


@dataclass(frozen=True)
class ClientStatsBatch:
    """A batch of client-observed quality readings, plus connection-wide facts.

    Mirrors the wire's ``ClientStats`` message: per-track readings alongside
    a fact set that applies to the whole connection rather than any one
    track. A client sends ``connection_stat`` on every batch; a client that
    predates it sends none.

    Attributes:
        track_stats: One reading per track this batch reports on. Empty on a
            batch that carries only ``connection_stat``.
        connection_stat: This batch's connection-wide reading, or ``None``
            from a client that does not send one.
    """

    track_stats: Sequence[ClientTrackStat]
    connection_stat: ClientConnectionStat | None


@dataclass(frozen=True, eq=False)
class InputFrame:
    """A single inbound media frame with its presentation timestamp.

    Carries the decoded payload as a NumPy array plus a transport-agnostic
    ``pts`` so model code can align frames across tracks (or against
    data-channel events) without per-track bookkeeping.

    Equality is identity-based on purpose: the generated array comparison would
    raise on a non-scalar array and the array is unhashable, and two frames
    wrapping byte-identical pixels are not the same frame anyway.

    Attributes:
        data: Decoded payload. Video is ``(H, W, 3)`` ``uint8`` RGB for one
            frame; audio is ``(1, M)`` ``int16`` mono samples.
        pts: Presentation timestamp in seconds, or ``None`` when the transport
            could not provide one.
        metadata: What the sender attached to this frame, as the bytes it sent,
            or ``None`` for a frame that carried nothing. Decoding them is the
            model's business: the transport treats them as opaque.
        capture_time_us: When the sender says this frame was captured, in
            microseconds, or ``None`` for a frame that carried no stamp. The value
            the sender declared, unrounded — a client that stamps several tracks
            from one clock reading therefore delivers that one value on all of
            them, which is what makes a multi-camera capture readable as a single
            moment. A sender that declares nothing has its transport read a clock
            for it, so a stamped frame is the normal case. It rides with the
            metadata, so a sender or a transport that carries neither leaves both
            unset. Unlike ``pts``, it is a reading of another machine's clock:
            differences between stamps from one sender are that source's own
            timing, while anything subtracted from a local clock is mostly the
            offset between two clocks that drift independently.
    """

    data: npt.NDArray[Any]
    pts: float | None = None
    metadata: bytes | None = None
    capture_time_us: int | None = None


class TrackKind(StrEnum):
    """The kind of media a track carries."""

    VIDEO = "video"
    AUDIO = "audio"


class TrackDirection(StrEnum):
    """Direction of flow for a track, from the model's perspective.

    ``IN`` is client to model (e.g. a webcam feed); ``OUT`` is model to client
    (e.g. generated video). Bidirectional flow is expressed as two tracks with
    distinct names.
    """

    IN = "in"
    OUT = "out"


class ClientTrackDirection(StrEnum):
    """Direction of flow for a track, from the client's perspective.

    The opposite polarity of :class:`TrackDirection`: a model output track
    (``OUT``) is one the client receives (``RECVONLY``), and a model input
    track (``IN``) is one the client sends (``SENDONLY``).
    """

    RECVONLY = "recvonly"
    SENDONLY = "sendonly"


@dataclass(frozen=True)
class TrackInfo:
    """Immutable metadata describing a single media track.

    Attributes:
        name: Track identifier, unique within a session (e.g. ``"main_video"``).
        kind: The kind of media the track carries.
        rate: Native rate in units per second — frames/sec for video,
            samples/sec for audio. ``0`` when unknown or not applicable.
        direction: Flow direction from the model's perspective.
        buffer_seconds: How many seconds of audio an input track buffers, or
            ``None`` for the default bound in frames.
    """

    name: str
    kind: TrackKind
    rate: float = 0.0
    direction: TrackDirection = TrackDirection.OUT
    buffer_seconds: float | None = None


@dataclass(eq=False)
class TrackData:
    """One track's payload inside a :class:`MediaBundle`.

    Attributes:
        info: Metadata for the track.
        data: Payload array. Video is ``(H, W, 3)`` ``uint8`` RGB for one frame
            (or ``(N, H, W, 3)`` for a batch); audio is ``(1, M)`` ``int16``
            mono samples.
        metadata: Serialised application metadata the transport carries
            alongside the payload, or ``None`` for none. Follows the shape of
            :attr:`data`: one value for a single frame, or one value per frame
            for a batch, which :func:`split_batch` resolves down to a single
            value per frame.
    """

    info: TrackInfo
    data: npt.NDArray[Any]
    metadata: bytes | list[bytes] | None = None


@dataclass
class MediaBundle:
    """Synchronised multi-track media unit emitted by the model.

    Groups one or more named tracks that belong to the same logical time
    interval and flows from the model out to the transport. Keyed by track name
    for O(1) lookup.

    Attributes:
        tracks: Track name to its payload.
    """

    tracks: dict[str, TrackData] = field(default_factory=dict)

    def get_track(self, name: str) -> TrackData | None:
        """Return the payload for *name*, or ``None`` when absent."""
        return self.tracks.get(name)

    def get_tracks(self) -> list[TrackData]:
        """Return every track in the bundle."""
        return list(self.tracks.values())

    def get_tracks_by_kind(self, kind: TrackKind) -> list[TrackData]:
        """Return the tracks matching *kind*."""
        return [track for track in self.tracks.values() if track.info.kind == kind]

    def without(self, names: Collection[str]) -> MediaBundle:
        """Return a bundle without the tracks named in *names*, or this one when it has none.

        A track is matched by its key in :attr:`tracks` or by its own name, as a
        producer may key a bundle by either.
        """
        if not names or not any(
            key in names or data.info.name in names for key, data in self.tracks.items()
        ):
            return self
        return MediaBundle(
            tracks={
                key: data
                for key, data in self.tracks.items()
                if key not in names and data.info.name not in names
            }
        )

    @property
    def frame_count(self) -> int:
        """How many frames the bundle carries.

        A batched video track is ``(N, H, W, 3)`` and carries ``N`` frames;
        anything else — an unbatched ``(H, W, 3)`` video track, or an audio-only
        bundle — is one frame. When several video tracks are batched they must
        agree on ``N``.

        Raises:
            ValueError: If two batched video tracks disagree on their frame count.
        """
        counts = {
            track.data.shape[0]
            for track in self.get_tracks_by_kind(TrackKind.VIDEO)
            if track.data.ndim == 4
        }
        if not counts:
            return 1
        if len(counts) > 1:
            raise ValueError(f"batched video tracks disagree on frame count: {sorted(counts)}")
        return counts.pop()


def split_batch(bundle: MediaBundle) -> list[MediaBundle]:
    """Split a multi-frame bundle into one bundle per frame.

    A batched video track is ``(N, H, W, 3)``; an unbatched one is ``(H, W, 3)``
    and is repeated into every frame. Audio is divided proportionally across the
    frames. All batched video tracks must agree on ``N``.

    A track's metadata follows its payload: a list carries one entry per frame
    and is distributed across them, while a single value is repeated onto every
    frame, the same way an unbatched video payload is.

    Args:
        bundle: The bundle to split.

    Returns:
        One single-frame bundle per batched frame, or ``[bundle]`` unchanged when
        there is nothing to split.

    Raises:
        ValueError: If two batched video tracks disagree on the batch size, or a
            track's metadata list does not cover every frame.
    """
    video_tracks = bundle.get_tracks_by_kind(TrackKind.VIDEO)
    if not video_tracks:
        return [bundle]

    batched = [(track, track.data.shape[0]) for track in video_tracks if track.data.ndim == 4]
    if not batched:
        return [bundle]

    n_frames = batched[0][1]
    for track in bundle.get_tracks():
        if isinstance(track.metadata, list) and len(track.metadata) != n_frames:
            raise ValueError(
                f"Track '{track.info.name}' carries {len(track.metadata)} metadata "
                f"entries for {n_frames} frames"
            )

    if n_frames == 1:
        # Squeeze the batch dimension into a fresh bundle rather than editing the
        # caller's: the multi-frame path below also leaves the input untouched,
        # and a producer must be able to read back what it submitted.
        squeezed = {
            name: TrackData(
                info=track.info,
                data=track.data[0] if track.data.ndim == 4 else track.data,
                metadata=_frame_metadata(track, 0),
            )
            for name, track in bundle.tracks.items()
        }
        return [MediaBundle(tracks=squeezed)]

    for track, size in batched:
        if size != n_frames:
            raise ValueError(
                f"Video track '{track.info.name}' has batch size {size}, "
                f"expected {n_frames} (from '{batched[0][0].info.name}')"
            )

    video_splits: dict[str, list[Any]] = {}
    for track in video_tracks:
        if track.data.ndim == 4:
            video_splits[track.info.name] = list(track.data)
        else:
            video_splits[track.info.name] = [track.data] * n_frames

    audio_splits: dict[str, list[Any]] = {}
    for track in bundle.get_tracks_by_kind(TrackKind.AUDIO):
        audio = track.data
        if audio.ndim == 1:
            audio = audio.reshape(1, -1)
        audio_splits[track.info.name] = np.array_split(audio, n_frames, axis=1)

    by_name = {track.info.name: track for track in bundle.get_tracks()}
    result: list[MediaBundle] = []
    for index in range(n_frames):
        tracks: dict[str, TrackData] = {}
        for name, payloads in (*video_splits.items(), *audio_splits.items()):
            source = by_name[name]
            tracks[name] = TrackData(
                info=source.info,
                data=payloads[index],
                metadata=_frame_metadata(source, index),
            )
        result.append(MediaBundle(tracks=tracks))
    return result


def _frame_metadata(track: TrackData, index: int) -> bytes | None:
    """Return the metadata frame *index* of *track* carries, if any.

    A list holds one entry per frame; a single value belongs to every frame.
    """
    if isinstance(track.metadata, list):
        return track.metadata[index]
    return track.metadata


@dataclass(frozen=True)
class MediaChunk:
    """A batch of finished media plus the rate it should play out at.

    What the model hands downstream on each emission. The model's only media
    concern is producing this; pacing it to a steady wire cadence, timestamping
    it for a recording, and filling gaps when the model pauses are all consumer
    concerns, decided against :attr:`fps`.

    Attributes:
        bundle: The produced media, one payload per track. A video track may be
            batched (``(N, H, W, 3)``) to carry several frames in one chunk.
        fps: The nominal rate, in frames per second, at which the chunk's frames
            should play out — the model's measured throughput when it emitted
            with a compute time, else its declared rate. Always positive.
        n_frames: How many frames the chunk carries (the batch size, or ``1``).
        wait: Whether a consumer with a bounded queue should make the producer
            wait for room (backpressure, throttling the model to the playout
            rate) instead of dropping the overflow.
        session: The number of the session the model was in when it emitted
            the chunk, counted on the model's side, or ``None`` when the
            emitter does not count sessions. A consumer compares it with its
            own count to tell a late chunk of an earlier session apart.
        emitted_at: When the model called ``emit`` for the chunk, on
            :func:`time.perf_counter`, or ``None`` when not timed. A consumer
            times its ``emit`` stage from it.
        flushes: How many flushes the model had asked for when it called
            ``emit`` for the chunk, counted on the model's side, or ``None``
            when the emitter does not count them. A consumer that has seen
            more flushes than that drops the chunk: a flush the model asked
            for after emitting it cut it, even while it was still on its way.
        cut: What the flushes the model asked for since emitting the chunk
            leave of one of its frames: the frame, the frame without the
            tracks they named, or ``None`` when one of them flushed every
            track. A consumer that queues frames applies it to each frame
            under the lock its flush takes, right before queueing it, so a
            flush that lands while the chunk is on its way cuts it too.
            ``None`` when the chunk is handed over as it is.
    """

    bundle: MediaBundle
    fps: float
    n_frames: int = 1
    wait: bool = False
    session: int | None = None
    emitted_at: float | None = None
    flushes: int | None = None
    cut: Callable[[MediaBundle], MediaBundle | None] | None = field(
        default=None, compare=False, repr=False
    )

    def frames(self) -> list[MediaBundle]:
        """Split the chunk into one single-frame bundle per carried frame."""
        return split_batch(self.bundle)


@dataclass(frozen=True, eq=False)
class DecodedStep:
    """A client's step request or push whose encoded frames its transport already decoded.

    The message goes up as it arrived, its encoded frames still in it, with the
    picture each one decodes to beside it, so the runner reads the pictures
    without the message being rewritten and serialized again.

    Attributes:
        payload: The message's wire frame, as the client sent it.
        pictures: The ``(H, W, 3)`` ``uint8`` RGB picture each encoded frame
            decodes to, keyed by ``(entry, position)``: the index of its entry
            (in a step request's ``media_input``, or a push's ``tracks``), and
            its position among that entry's frames. A pushed frame that did
            not decode has no picture.
    """

    payload: bytes
    pictures: Mapping[tuple[int, int], npt.NDArray[np.uint8]]


@dataclass(frozen=True)
class RequestedStep:
    """A client's request for one step of a stepped session, once accepted.

    Attributes:
        conn_id: The connection that asked for the step.
        request_id: The id the client sent the request with, which every reply
            to it carries.
        index: The step's number in its session, counted from 1. Only an
            accepted step takes one.
        max_message_size: The largest message the connection took when the
            request was admitted, so the step's result is sized against it
            without reading the connection from the model's thread; ``None``
            when unknown.
        stream_generation: Which opening of the connection's output streams
            the request was admitted on, so a result whose connection was
            replaced since is not encoded on, or sent to, its replacement;
            ``None`` when the runtime keeps none.
    """

    conn_id: ConnId
    request_id: str
    index: int
    max_message_size: int | None = None
    stream_generation: int | None = None


class StepRefusalKind(StrEnum):
    """Why a requested step did not run."""

    REFUSED = "refused"
    """The model refused this request, in its session or in ``process_input()``."""
    NOT_READY = "not_ready"
    """No session was running to take the step; the same request can succeed later."""
    COMMAND_FAILED = "command_failed"
    """The handler of one of the request's state keys or commands failed."""


@dataclass(frozen=True)
class StepRefusal:
    """A step a client requested that the model did not run.

    A refused step takes no number and is not recorded as a step.

    Attributes:
        conn_id: The connection that asked for the step.
        request_id: The id the client sent the request with.
        session: The session the request was handled in, counted the way
            :attr:`CompletedStep.session` is.
        reason: Why the step did not run.
        kind: Which kind of refusal it is.
        code: For :attr:`StepRefusalKind.COMMAND_FAILED`, the code of the
            failing handler's :class:`CommandError`, or ``internal_error``.
        entry: The request's entry at fault, such as ``commands[2]``, when one is.
    """

    conn_id: ConnId
    request_id: str
    session: int
    reason: str
    kind: StepRefusalKind = StepRefusalKind.REFUSED
    code: str | None = None
    entry: str | None = None


@dataclass(frozen=True)
class CompletedStep:
    """One finished step, as the model reports it to the runtime.

    The neutral form of a model's step report: the media as a bundle rather
    than the model's own output class, and the files as bytes or owned snapshots, so the
    runtime can count, journal, and save the step without touching model code.

    Attributes:
        bundle: The media the step produced, or ``None`` when it produced none.
        files: Extra files the model keeps with the step, keyed by file name.
        error: Why the step failed, or ``None`` when it worked.
        elapsed: Wall-clock seconds the step took, when measured.
        data: The encoded data the model returned with the step, which its
            step result carries, or ``None`` when it returned none.
        session: The session the step belongs to, as the number of session
            starts the model had received when the step began. The runtime
            counts the session starts it posts the same way, so it can tell a
            late report from an earlier session apart from the current one.
        fps: The rate the step's media was emitted at, which a saved step's
            video plays at: the measured throughput for a model that does not
            pin its rate.
        stages: The time the step spent in each of its frame stages, in
            milliseconds, by stage name: ``process_input``, ``generate`` and
            ``process_output``. Empty when the step was not timed.
        request: The client request the step answers, in a stepped session,
            or ``None`` for a step the model took on its own.
    """

    bundle: MediaBundle | None
    files: Mapping[str, bytes | OwnedLocalFile] = field(default_factory=dict)
    error: str | None = None
    elapsed: float | None = None
    data: bytes | None = field(default=None, kw_only=True)
    session: int = 0
    fps: float = 30.0
    stages: Mapping[str, float] = field(default_factory=dict)
    request: RequestedStep | None = None


@dataclass(frozen=True)
class ConnectionCapabilities:
    """What media a connection's wire can carry.

    Makes heterogeneous sessions sound: a connection with no media is never sent
    the video track, while a full WebRTC client is. A transport advertises what it
    can carry so media is routed only to connections that can receive it, rather
    than relying on a silent no-op. The data channel is universal — every
    connection carries control messages — so only media is optional.

    Attributes:
        carries_video: The wire can deliver outbound video.
        carries_audio: The wire can deliver outbound audio.
    """

    carries_video: bool = False
    carries_audio: bool = False


@dataclass(frozen=True)
class ConnectionOrigin:
    """Where a connection comes from, as the session's journal names it.

    A transport reports it for each connection it opens, and the runner adds
    it to the connection's ``connection_opened`` and ``connection_closed``
    journal entries, so a reader of ``/events`` can tell the connections of
    one transport from another's.

    Attributes:
        transport: The transport that opened the connection, such as
            ``webrtc``.
        identity: The name the client goes by on its transport, for a
            transport whose clients have one; ``None`` otherwise.
        system: Whether the transport opened the connection for the session
            itself rather than for a client. The model sees it as a client
            whose ``system`` is true, as it sees the runtime's own system
            client, and it occupies the session like any other connection.
    """

    transport: str
    identity: str | None = None
    system: bool = False


class HealthStatus(Enum):
    """A component's verdict on itself: working or broken.

    Deliberately two-valued so the verdict is machine-checkable — a probe
    branches on it without interpretation. The lifecycle word a human reads
    alongside it is :class:`RuntimeState`.
    """

    UNHEALTHY = "unhealthy"
    HEALTHY = "healthy"


class RuntimeState(Enum):
    """The lifecycle word describing what the process is doing right now.

    Orthogonal to :class:`HealthStatus`: where the status says whether the
    process is working, the state says what it is up to.

    States:
        LOADING: The model is still loading; a session cannot be opened yet.
        AVAILABLE: The model is loaded and idle, ready to open a session.
        SERVING: A session is open, from its start through its teardown.
        TERMINATED: The process is finished and will not serve again.
    """

    LOADING = "loading"
    AVAILABLE = "available"
    SERVING = "serving"
    TERMINATED = "terminated"


@dataclass(frozen=True)
class Health:
    """The health a component reports, aggregated into process readiness.

    Attributes:
        status: The component's readiness.
        detail: Optional human-readable explanation, useful when not healthy.
    """

    status: HealthStatus
    detail: str | None = None

    @classmethod
    def healthy(cls, detail: str | None = None) -> Health:
        """Return a healthy report."""
        return cls(HealthStatus.HEALTHY, detail)

    @classmethod
    def aggregate(cls, parts: Iterable[Health]) -> Health:
        """Combine component reports into one, keeping the worst status.

        An empty input is healthy: a process with nothing to report is ready.
        The details of every unhealthy part are joined so the reason for an
        unhealthy roll-up is preserved.
        """
        worst = HealthStatus.HEALTHY
        details: list[str] = []
        for part in parts:
            if part.status is HealthStatus.UNHEALTHY:
                worst = HealthStatus.UNHEALTHY
                if part.detail:
                    details.append(part.detail)
        return cls(worst, "; ".join(details) or None)
