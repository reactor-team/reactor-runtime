"""Service-lifecycle vocabulary.

The contract the service supervises and the config threaded through ``serve``. A
``ServiceComponent`` declares its startup dependencies and supports an ordered
drain (stop taking new work) distinct from stop (release resources), so the
service alone arbitrates start, drain, and stop ordering. ``RuntimeConfig`` is
the single object that configures one runtime process.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from reactor_runtime.core.values import Health


@runtime_checkable
class ServiceComponent(Protocol):
    """A piece the service supervises through the process lifecycle.

    A component names the components it must start after and exposes the four
    lifecycle verbs the service drives. It never manages its own place in startup
    or shutdown: the service is the sole arbiter of ordering, and the drain verb
    — stop accepting new work, let in-flight finish — is what graceful shutdown
    of active sessions needs.
    """

    name: str
    depends_on: tuple[str, ...]

    async def start(self) -> None:
        """Bring the component up. Called in dependency order."""

    async def drain(self) -> None:
        """Stop accepting new work and let in-flight work finish."""

    async def stop(self) -> None:
        """Release resources. Called after draining, in reverse order."""

    def health(self) -> Health:
        """Report current readiness, for aggregation into process health."""


@dataclass(frozen=True)
class RecordingConfig:
    """The recorder's tunables, drawn from the manifest's ``recording:`` block.

    Every streamed session is recorded by default, so a model with no
    ``recording:`` block records at these defaults; ``enabled: false`` turns
    recording off. A stepped session is never recorded: its media reaches the
    client in each step's result. ``video_track`` / ``audio_track`` only need
    naming when the model declares more than one track of that kind — otherwise
    the recorder picks the lone track of each kind automatically, and a model
    that emits no video records nothing. The encoder fields surface straight
    into the ffmpeg invocation.

    Recording has a cost even when no client asks for a clip. The encoder runs
    off the model's thread but takes CPU from the same host: at 1080p with the
    defaults, about one CPU-second per second of media, and about 8.5 Mb/s of
    disk (roughly 3.8 GB an hour) on camera-like content. The files are written
    under ``recording_dir`` (``REACTOR_RECORDINGS_DIR``), one directory per
    session, and served over ``GET /clips`` and ``GET /clips/chunks``.

    A live recording keeps every segment of its session, so it is not capped:
    a session's recording takes disk in proportion to how long the session
    runs, and a model whose sessions run for hours needs a volume sized for
    them, or ``enabled: false``. A finished recording is deleted 300 seconds
    after its session ends.

    A recording keeps one size for the whole session: ``target_width`` by
    ``target_height`` when both are set, otherwise the size of the session's
    first frame, either way rounded down to an even width and height. A frame
    of another size is letterboxed onto it: scaled to fit with its aspect ratio
    kept, and centred on black. Each session picks its size again.

    Attributes:
        enabled: Whether the runtime records streamed sessions. ``True`` by
            default.
        chunk_seconds: HLS segment length and the forced-keyframe interval.
        clip_max_seconds: Upper bound a snap-clip request is capped to.
        skip_leading_black: Drop gap-fill frames before the first real frame and
            anchor the timeline there, so a clip's markers and bytes share an
            origin.
        video_track: The output track to record, or ``None`` to auto-pick the
            lone video track.
        audio_track: The output track to record, or ``None`` to auto-pick the
            lone audio track (recording stays video-only when there is none).
        video_codec: ``"h264"`` or ``"h265"``.
        video_preset: The libx264/libx265 preset. ``veryfast`` by default: a
            lighter preset saves CPU but costs about twice the bitrate at the
            same quality target.
        video_crf: The constant-rate-factor quality target.
        target_width: Fixed encode width. Used only when ``target_height`` is
            also set; otherwise both dimensions follow the session's first frame.
        target_height: Fixed encode height. Used only when ``target_width`` is
            also set; otherwise both dimensions follow the session's first frame.
        audio_codec: The audio codec, e.g. ``"aac"``.
        audio_bitrate_kbps: The audio bitrate in kilobits per second.
        recording_dir: Directory clips are written under, or ``None`` to use a
            fresh temporary directory.
    """

    enabled: bool = True
    chunk_seconds: int = 4
    clip_max_seconds: int = 300
    skip_leading_black: bool = True
    video_track: str | None = None
    audio_track: str | None = None
    video_codec: str = "h264"
    video_preset: str = "veryfast"
    video_crf: int = 23
    target_width: int | None = None
    target_height: int | None = None
    audio_codec: str = "aac"
    audio_bitrate_kbps: int = 128
    recording_dir: str | None = None


@dataclass(frozen=True)
class StepResultsConfig:
    """How each finished step is kept, drawn from the manifest's ``step_results:`` block.

    A model with no ``step_results:`` block keeps nothing (``enabled`` is
    ``False``). When enabled, every step the model reports is saved as a
    folder: its output in one ``output.mp4``, with each track of the step's
    ``Output`` as its own stream, beside any extra files and a ``result.json``.
    The codec settings apply to that encode only: a step with no ``Output``
    that supplies ``output.mp4`` as a local file keeps the file as it is.
    Turning it on is the model's choice, not a session option.

    Attributes:
        enabled: Whether the runtime saves each finished step.
        video_codec: ``"h264"`` or ``"h265"``.
        video_preset: The libx264/libx265 preset.
        video_crf: The constant-rate-factor quality target.
        audio_codec: The audio codec, e.g. ``"aac"``.
        audio_bitrate_kbps: The audio bitrate in kilobits per second.
        queue: How many steps may wait to be saved. A step that finds the
            queue full is not saved, so the model never waits on saving.
    """

    enabled: bool = False
    video_codec: str = "h264"
    video_preset: str = "veryfast"
    video_crf: int = 23
    audio_codec: str = "aac"
    audio_bitrate_kbps: int = 128
    queue: int = 8


@dataclass(frozen=True)
class ArtifactsConfig:
    """How much a model's artifacts may hold, drawn from the manifest's ``artifacts:`` block.

    Attributes:
        max_artifact_bytes: The most one artifact's files may hold together:
            2 GiB by default.
        max_artifacts_per_session: The most artifacts one session may have. One
            that was discarded does not count; one that aged out does.
        max_disk_bytes: The most every artifact on disk may hold together, of
            any session, submitted or not: 20 GiB by default.
    """

    max_artifact_bytes: int = 2 << 30
    max_artifacts_per_session: int = 1000
    max_disk_bytes: int = 20 << 30


@dataclass(frozen=True)
class LiveKitRpcMethod:
    """One LiveKit RPC method a room session connects to the model.

    Exactly one of ``command`` and ``message`` is set. A method with a
    ``command`` is one the session's participant registers: a call to it runs
    the command and answers with its result. A method with a ``message`` is one
    the participant calls on others whenever the model sends that message.

    Attributes:
        method: The RPC method name, matched exactly.
        command: The command a call to the method runs.
        message: The message whose sending calls the method.
    """

    method: str
    command: str | None = None
    message: str | None = None


class LiveKitBlockError(ValueError):
    """Raised for a LiveKit block that is malformed or does not fit the model.

    The block is the manifest's ``runtime.livekit``, or the one a model class
    brings in its ``manifest`` class attribute. A manifest mistake, told apart
    from a model that fails to load, so it can be reported as one.
    """


MANIFEST_LIVEKIT = "runtime.livekit"
"""Where the manifest's LiveKit block lives, as its refusals name it."""

LIVEKIT_KEYS = ("rpc", "topics", "media_inputs")
"""The keys of a LiveKit block.

A layer merges ``rpc`` by method and ``media_inputs`` by source, and replaces
``topics`` whole (see :meth:`LiveKitConfig.over`).
"""


@dataclass(frozen=True)
class LiveKitConfig:
    """How a LiveKit room reaches the model: a LiveKit block, or several laid over one another.

    The block comes from ``reactor.yaml``'s ``runtime.livekit``, from a model
    class's ``manifest``, or from both. A model with no block can still join a room: participants
    reach it through the Reactor protocol, and remote tracks feed its input
    tracks by name. The block adds the room's own signals on top of that.

    A model class can bring the block itself, in its ``manifest`` class
    attribute. The runtime lays the layers over one another: the base classes
    first, then each subclass, then ``reactor.yaml``. A layer adds its RPC
    methods and media inputs to the ones below it, replaces the ones it names
    again, and removes the ones it sets to null; it replaces ``topics`` whole
    when it names the key (see :meth:`over`).

    Attributes:
        rpc: RPC methods connected to commands or messages.
        topics: Data topic prefixes. A data packet on ``<prefix>.<command>``
            runs that command.
        media_inputs: Byte stream topics or remote track names, each mapped to
            the declared input track it feeds. Held read-only, and left out of
            the hash, so the configuration stays hashable.
        removed_rpc: RPC methods this layer removes from the layers below it.
        removed_media_inputs: Media input sources this layer removes from the
            layers below it.
        named: Where each key, RPC method (``rpc.<method>``) and media input
            (``media_inputs.<source>``) was set, such as ``runtime.livekit`` or
            ``Talker.manifest.livekit``, which its refusals name. A key that
            holds a value and is not listed is taken as set in
            ``runtime.livekit``, so every key with a value takes part in the
            layering; a key listed with no value is one a layer cleared. Left
            out of the hash and of comparison.
    """

    rpc: tuple[LiveKitRpcMethod, ...] = ()
    topics: tuple[str, ...] = ()
    media_inputs: Mapping[str, str] = field(default_factory=dict, hash=False)
    removed_rpc: frozenset[str] = frozenset()
    removed_media_inputs: frozenset[str] = frozenset()
    named: Mapping[str, str] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        """Hold ``media_inputs`` and ``named`` as read-only copies of what was passed."""
        object.__setattr__(self, "media_inputs", MappingProxyType(dict(self.media_inputs)))
        named = {key: MANIFEST_LIVEKIT for key in LIVEKIT_KEYS if getattr(self, key)}
        named.update(self.named)
        object.__setattr__(self, "named", MappingProxyType(named))

    @classmethod
    def parse(cls, block: Any, where: str) -> LiveKitConfig:
        """Parse a LiveKit block, as written in a manifest, into a configuration.

        Each key the block holds is named as set at *where*, so a key left
        out is taken from the layers below it. Unlike the recording and
        step-results blocks, a block of the wrong shape is refused rather
        than tolerated: every entry connects a room signal to the model, and
        one that is silently dropped is a signal the model never receives. A
        key present with no value (``rpc:`` left empty) is refused the same
        way. Unknown keys are ignored so a manifest can carry forward-looking
        settings.

        An RPC entry whose ``command`` or ``message`` is null, and a media
        input whose track is null, removes that method or source from the
        layers below this one. An empty ``rpc`` list or ``media_inputs``
        mapping adds nothing and removes nothing.

        Args:
            block: The block, as YAML reads it.
            where: Where the block lives, such as ``runtime.livekit``, which
                its refusals name.

        Raises:
            LiveKitBlockError: The block, or one of its entries, has the wrong
                shape, an inbound method is listed twice, or a method or
                source is both removed and set.
        """
        if not isinstance(block, dict):
            raise LiveKitBlockError(f"{where} must be a mapping")
        rpc, removed_rpc = _livekit_rpc(block["rpc"], where) if "rpc" in block else ((), set())
        media_inputs, removed_media_inputs = (
            _livekit_media_inputs(block["media_inputs"], where)
            if "media_inputs" in block
            else ({}, set())
        )
        named = {key: where for key in LIVEKIT_KEYS if key in block}
        named.update({f"rpc.{m}": where for m in {e.method for e in rpc} | removed_rpc})
        named.update({f"media_inputs.{s}": where for s in {*media_inputs, *removed_media_inputs}})
        return cls(
            rpc=rpc,
            topics=_livekit_topics(block["topics"], where) if "topics" in block else (),
            media_inputs=media_inputs,
            removed_rpc=frozenset(removed_rpc),
            removed_media_inputs=frozenset(removed_media_inputs),
            named=named,
        )

    def over(self, base: LiveKitConfig) -> LiveKitConfig:
        """Return this layer laid over *base*.

        The RPC methods and media inputs of *base* stay, except the ones this
        layer names again or removes. A method this layer names replaces every
        entry *base* has for it, so an inbound method keeps one handler.
        ``topics`` is replaced whole when this layer names the key.
        """
        mine = {entry.method for entry in self.rpc}
        gone = mine | self.removed_rpc
        rpc = (*(e for e in base.rpc if e.method not in gone), *self.rpc)
        media_inputs = {
            source: track
            for source, track in base.media_inputs.items()
            if source not in self.removed_media_inputs
        }
        media_inputs.update(self.media_inputs)
        named: dict[str, str] = {**base.named, **self.named}
        for method in self.removed_rpc:
            named.pop(f"rpc.{method}", None)
        for source in self.removed_media_inputs:
            named.pop(f"media_inputs.{source}", None)
        return LiveKitConfig(
            rpc=rpc,
            topics=self.topics if "topics" in self.named else base.topics,
            media_inputs=media_inputs,
            named=named,
        )

    def check(
        self,
        *,
        commands: Collection[str],
        messages: Collection[str],
        input_tracks: Collection[str],
    ) -> None:
        """Refuse a block that names a command, message, or input track the model lacks.

        Args:
            commands: The commands the model declares.
            messages: The messages the model declares.
            input_tracks: The input tracks the model declares.

        Raises:
            LiveKitBlockError: Naming the first entry that refers to something
                the model does not declare, and where it was set.
        """
        for entry in self.rpc:
            where = self._where("rpc", entry.method)
            if entry.command is not None and entry.command not in commands:
                raise LiveKitBlockError(
                    f"{where}.rpc: method {entry.method!r} runs command "
                    f"{entry.command!r}, which the model does not declare"
                )
            if entry.message is not None and entry.message not in messages:
                raise LiveKitBlockError(
                    f"{where}.rpc: method {entry.method!r} is called for message "
                    f"{entry.message!r}, which the model does not declare"
                )
        for source, track in self.media_inputs.items():
            if track not in input_tracks:
                raise LiveKitBlockError(
                    f"{self._where('media_inputs', source)}.media_inputs: {source!r} feeds "
                    f"input track {track!r}, which the model does not declare"
                )

    def _where(self, key: str, entry: str) -> str:
        return self.named.get(f"{key}.{entry}") or self.named.get(key, MANIFEST_LIVEKIT)


def _livekit_rpc(raw: Any, where: str) -> tuple[tuple[LiveKitRpcMethod, ...], set[str]]:
    """Read an ``rpc`` list into its entries and the methods it removes."""
    if not isinstance(raw, list):
        raise LiveKitBlockError(f"{where}.rpc must be a list")
    entries: list[LiveKitRpcMethod] = []
    inbound: set[str] = set()
    removed: set[str] = set()
    for index, item in enumerate(raw):
        at = f"{where}.rpc[{index}]"
        if not isinstance(item, dict):
            raise LiveKitBlockError(f"{at} must be a mapping")
        method = item.get("method")
        if not isinstance(method, str) or not method:
            raise LiveKitBlockError(f"{at}.method must be a non-empty string")
        if ("command" in item) == ("message" in item):
            raise LiveKitBlockError(f"{at} needs exactly one of 'command' and 'message'")
        key = "command" if "command" in item else "message"
        target = item.get(key)
        if target is None:
            removed.add(method)
            continue
        if not isinstance(target, str) or not target:
            raise LiveKitBlockError(f"{at}.{key} must be a non-empty string, or null")
        if key == "message":
            entries.append(LiveKitRpcMethod(method=method, message=target))
            continue
        # A participant keeps one handler per method name.
        if method in inbound:
            raise LiveKitBlockError(f"{at}: method {method!r} already runs a command")
        inbound.add(method)
        entries.append(LiveKitRpcMethod(method=method, command=target))
    both = removed & {entry.method for entry in entries}
    if both:
        raise LiveKitBlockError(f"{where}.rpc: method {min(both)!r} is both removed and set")
    return tuple(entries), removed


def _livekit_topics(raw: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(t, str) and t for t in raw):
        raise LiveKitBlockError(f"{where}.topics must be a list of non-empty strings")
    return tuple(raw)


def _livekit_media_inputs(raw: Any, where: str) -> tuple[dict[str, str], set[str]]:
    """Read a ``media_inputs`` mapping into its sources and the sources it removes."""
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and k and (v is None or (isinstance(v, str) and v))
        for k, v in raw.items()
    ):
        raise LiveKitBlockError(
            f"{where}.media_inputs must map non-empty source names to input track names, or null"
        )
    return (
        {k: v for k, v in raw.items() if v is not None},
        {k for k, v in raw.items() if v is None},
    )


DEFAULT_SHM_INPUT_BYTES = 1 << 20
"""Each session's request block when ``model.resources.sessions.shared_memory`` sets no
``input``: 1 MiB."""

DEFAULT_SHM_OUTPUT_BYTES = 32 << 20
"""Each session's output block when ``model.resources.sessions.shared_memory`` sets no
``output``: 32 MiB.

Sized for a step that returns video. A model whose results are larger sets
``model.resources.sessions.shared_memory.output``; one whose results are small
sets it lower, since every session's blocks are reserved up front. The
``shared memory use`` line each end logs when a session ends gives the largest
message it wrote and a size that holds it.
"""


DEFAULT_MAX_MESSAGE_BYTES = 64 << 20
"""The largest data-channel message a WebRTC connection carries when
``runtime.webrtc.max_message_size`` sets none: 64 MiB.

A stepped session returns each step's result in one message, so this bounds the
media one step returns. A model whose steps are larger raises it in
``reactor.yaml``.
"""

MIN_MAX_MESSAGE_BYTES = 256 << 10
"""The lowest ``runtime.webrtc.max_message_size``: 256 KiB, what a data channel
carries without chunking."""

MAX_MAX_MESSAGE_BYTES = 1 << 30
"""The highest ``runtime.webrtc.max_message_size``: 1 GiB.

A step result is one protobuf message, which cannot reach 2 GiB, and the media
engine queues up to twice the limit on each channel.
"""


SHM_PAGE_BYTES = 64 << 10
"""The unit :func:`shm_slot_bytes` counts a block in: 64 KiB, a multiple of
every common kernel page size (4, 16 and 64 KiB), so the bound is the same on
whichever host computes it and never below what a memory-backed volume
charges."""


def shm_slot_bytes(input_bytes: int, output_bytes: int) -> int:
    """Return the most shared memory one session's slot holds, which its volume must fit.

    Two request blocks of *input_bytes*, the second only after a cancelled
    request, and one output block of *output_bytes* (see
    :mod:`reactor_runtime.model_server.shm_link`). Each block is counted in
    whole :data:`SHM_PAGE_BYTES`. For sizes that are a multiple of 64 KiB, as
    the defaults are, that is ``2 * input_bytes + output_bytes``.
    """
    return 2 * _whole_pages(input_bytes) + _whole_pages(output_bytes)


def _whole_pages(size: int) -> int:
    return -(-size // SHM_PAGE_BYTES) * SHM_PAGE_BYTES


@dataclass(frozen=True)
class SharedMemoryConfig:
    """Each session's shared-memory blocks, from ``model.resources.sessions.shared_memory``.

    A split model runs one session runtime per session, beside one model
    server. Each session runtime exchanges a step with the model server
    through a request block it writes and an output block the model server
    writes, both created at these sizes and never grown. A deployment sizes
    each session's memory-backed volume from the same manifest keys, so what the
    manifest declares is what a deployment gives the model.

    Attributes:
        input_bytes: Each session's request block, from
            ``model.resources.sessions.shared_memory.input``;
            :data:`DEFAULT_SHM_INPUT_BYTES` (1 MiB) when unset. A request whose
            arrays need more is refused.
        output_bytes: Each session's output block, from
            ``model.resources.sessions.shared_memory.output``;
            :data:`DEFAULT_SHM_OUTPUT_BYTES` (32 MiB) when unset. A result
            whose arrays need more is refused.

    Raises:
        ValueError: A size is not a positive integer, naming its manifest key.
    """

    input_bytes: int = DEFAULT_SHM_INPUT_BYTES
    output_bytes: int = DEFAULT_SHM_OUTPUT_BYTES

    def __post_init__(self) -> None:
        """Refuse a size that is not a positive integer, naming its key."""
        for key, value in (("input", self.input_bytes), ("output", self.output_bytes)):
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"model.resources.sessions.shared_memory.{key} must be a positive number "
                    f"of bytes, got {value!r}"
                )

    @property
    def slot_bytes(self) -> int:
        """The most shared memory one session's slot holds, which its volume must fit.

        :func:`shm_slot_bytes` of :attr:`input_bytes` and :attr:`output_bytes`.
        A deployment gives each session runtime's memory-backed volume at least this.
        """
        return shm_slot_bytes(self.input_bytes, self.output_bytes)


@dataclass(frozen=True)
class ModelServerConfig:
    """The model half of a split model, drawn from the manifest's ``runtime.model_server`` block.

    Read by the model server's entry point, ``python -m
    reactor_runtime.model_server``. The block takes ``import``, ``max_batch``
    and ``batch_window``; the shared memory each session runtime exchanges with the
    model server is sized in ``model.resources.sessions.shared_memory``
    (:class:`SharedMemoryConfig`).

    Attributes:
        import_ref: The model half, a ``ModelServer`` subclass, as ``"module:Class"``.
        max_batch: The most requests one step receives; ``None`` serves with
            the class's deprecated ``max_batch``, else 1. How many sessions
            share the model server is ``model.resources.sessions.count``; when
            the file sets no count, the ``reactor`` CLI sets it to
            ``max_batch``, and an explicit count stays independent.
        batch_window: Seconds the model server waits for a batch to fill;
            ``None`` keeps the one the class declares, else
            ``reactor_runtime.model_server.DEFAULT_BATCH_WINDOW`` (5 ms) when
            the model serves with a ``max_batch`` above 1, else 0.

    Raises:
        ValueError: ``import`` is not ``"module:Class"`` with both parts,
            ``max_batch`` is not a positive integer, or ``batch_window`` is not
            a finite number of seconds, at least 0.
    """

    import_ref: str
    max_batch: int | None = None
    batch_window: float | None = None

    def __post_init__(self) -> None:
        """Refuse a value of the wrong type or range, naming its key."""
        module, separator, name = (
            self.import_ref.partition(":") if isinstance(self.import_ref, str) else ("", "", "")
        )
        if not separator or not module or not name:
            raise ValueError(
                f"runtime.model_server.import must name the model half as 'module:Class', "
                f"got {self.import_ref!r}"
            )
        max_batch = self.max_batch
        if max_batch is not None and (type(max_batch) is not int or max_batch < 1):
            raise ValueError(
                f"runtime.model_server.max_batch must be a positive integer, got {max_batch!r}"
            )
        window = self.batch_window
        if window is not None and (
            type(window) not in (int, float) or not 0 <= window < float("inf")
        ):
            raise ValueError(
                f"runtime.model_server.batch_window must be a number of seconds, at least 0, "
                f"got {window!r}"
            )


@dataclass(frozen=True)
class RuntimeConfig:
    """The single configuration object threaded through ``serve``.

    Names where to find the model, how to reach it, and the lifecycle tunables
    the service and runner need. Concrete components read the fields they care
    about; later flows extend it as they grow needs.

    Attributes:
        model_ref: Import reference to the model class, ``"module:Class"``.
        model_name: The name the model is published under (from ``model.name``
            in ``reactor.yaml``), which titles its schema. ``None`` when the
            manifest states none, leaving the name to be derived from the class.
        config_path: Absolute path to the model's config file (from
            ``runtime.config`` in ``reactor.yaml``), or ``None`` when the
            manifest names none. Handed to the model's ``load`` to read however
            it wants; the runtime never parses it.
        host: Address the HTTP ingress binds.
        port: Port the HTTP ingress binds.
        grace_period: Seconds a draining session is given to end before stop.
        exit_timeout: Seconds the orderly shutdown may take, on top of any
            session drain it includes, before the process is forced to exit.
        orphan_timeout: Seconds a session may stay client-less before it closes.
        recording: The recorder's configuration; streamed sessions are
            recorded by default.
        step_results: How each finished step is saved; disabled by default.
        artifacts: How much the artifacts a model submits may hold.
        livekit: How a LiveKit room reaches the model; empty by default.
        model_server: The model half of a model split in two, from
            ``runtime.model_server``; ``None`` for a model that does not split.
        shared_memory: Each session's shared-memory blocks for a split model,
            from ``model.resources.sessions.shared_memory``; the defaults when
            the manifest sets none.
        webrtc_max_message_size: The largest data-channel message, in bytes,
            a WebRTC connection sends or accepts, from
            ``runtime.webrtc.max_message_size``;
            :data:`DEFAULT_MAX_MESSAGE_BYTES` when the manifest sets none.
    """

    model_ref: str
    model_name: str | None = None
    config_path: Path | None = None
    host: str = "0.0.0.0"
    port: int = 8080
    grace_period: float = 30.0
    exit_timeout: float = 10.0
    orphan_timeout: float = 60.0
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    step_results: StepResultsConfig = field(default_factory=StepResultsConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    livekit: LiveKitConfig = field(default_factory=LiveKitConfig)
    model_server: ModelServerConfig | None = None
    shared_memory: SharedMemoryConfig = field(default_factory=SharedMemoryConfig)
    webrtc_max_message_size: int = DEFAULT_MAX_MESSAGE_BYTES
