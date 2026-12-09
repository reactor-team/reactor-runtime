"""Reading the manifest and resolving the model it names.

The ``reactor.yaml`` manifest is the runtime's one configuration file:
``runtime.import`` names the model as a ``"module:Class"`` reference,
``runtime.config`` points at the model's own config file, the
``runtime.recording`` block configures the recorder, the
``runtime.step_results`` block says how each finished step is saved, the
``runtime.livekit`` block says how a LiveKit room reaches the model, the
``runtime.streams`` block maps the topics of streams clients send over any
transport to the audio input tracks they feed, the ``runtime.webrtc`` block
sizes the largest message a WebRTC connection carries, the
``runtime.model_server`` block names the model half of a model split in two,
and ``model.resources.sessions.shared_memory`` sizes the shared memory each of
that model's sessions exchanges with its model server. This module turns that
file into a :class:`~reactor_runtime.core.RuntimeConfig` and the reference into
the model class — and it is the only code that does either, so every entry
point resolves the same model from the same directory.

The module stays deliberately light: it needs YAML and the core config types,
nothing from the server or the transport stack. Rendering a model's schema
imports it without dragging an ASGI server or a media engine along.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Mapping
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from reactor_runtime.core import (
    DEFAULT_MAX_MESSAGE_BYTES,
    MAX_MAX_MESSAGE_BYTES,
    MIN_MAX_MESSAGE_BYTES,
    LiveKitBlockError,
    LiveKitConfig,
    LiveKitRpcMethod,
    ModelServerConfig,
    RecordingConfig,
    RuntimeConfig,
    SharedMemoryConfig,
    StepResultsConfig,
    StreamsBlockError,
    TrackDirection,
    TrackKind,
)
from reactor_runtime.interface.internal.reactor_core import ReactorCore
from reactor_runtime.log import get_logger

if TYPE_CHECKING:
    from reactor_runtime.interface.model.contract import ModelContract

MANIFEST = "reactor.yaml"

WORKERS_KEY_REFUSED_IN = "3.13.0"
"""The reactor-runtime release that refuses ``model.resources.workers``, the
former name of ``model.resources.sessions``. Until then the runtime reads it
the same way and logs a deprecation warning; a model pinned to an earlier
release keeps working as it does."""

logger = get_logger(__name__)


def load_config(manifest: Path) -> RuntimeConfig:
    """Read a ``reactor.yaml`` manifest into a :class:`RuntimeConfig`.

    ``runtime.import`` — the ``"module:Class"`` model reference — and
    ``runtime.config`` — the path to the model's own config file — name the
    model, ``model.name`` is the name it is published under, the
    ``runtime.recording`` block configures the recorder, the
    ``runtime.step_results`` block configures step results, the
    ``runtime.livekit`` block configures room sessions, the ``runtime.streams``
    block maps stream topics to the audio input tracks they feed over every
    transport, the ``runtime.webrtc`` block sizes WebRTC messages, and the
    ``runtime.model_server`` block with ``model.resources.sessions.shared_memory``
    configures a model split in two; the rest of the manifest, the rest of
    ``model.resources`` included, describes the model to the platform and is
    not the runtime's concern. The config path is passed to the model verbatim
    (resolved to an absolute path); the runtime never parses its contents.

    Args:
        manifest: Path to the ``reactor.yaml`` file.

    Returns:
        A configuration naming the model the manifest points at, the name it
        publishes under, the path to its config file when present, the
        recorder's settings, the step-results settings, the room settings, the
        stream topics and the tracks they feed, the largest WebRTC message, and
        a split model's model server and shared-memory settings.

    Raises:
        SystemExit: If the manifest is not valid YAML, is not a mapping, or
            carries no ``runtime.import``.
        ValueError: If a block the runtime refuses to guess about has the
            wrong shape: a ``step_results.queue`` below 1, a malformed
            ``livekit`` block, a malformed ``streams`` block or one that lists a
            topic ``livekit.media_inputs`` lists too (a
            :class:`~reactor_runtime.core.StreamsBlockError`), a malformed
            ``webrtc`` block, a malformed
            ``model_server`` block, or a malformed
            ``model.resources.sessions.shared_memory`` block, or a
            ``model.resources`` that sets both ``sessions`` and its former
            name, ``workers``.
    """
    try:
        document = yaml.safe_load(manifest.read_text())
    except yaml.YAMLError as error:
        raise SystemExit(f"{manifest}: invalid YAML: {error}") from None
    if not isinstance(document, dict):
        raise SystemExit(f"{manifest}: not a valid {MANIFEST}")
    runtime = document.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    model_ref = runtime.get("import")
    if not isinstance(model_ref, str) or not model_ref:
        raise SystemExit(f"{manifest}: missing runtime.import (the model reference)")
    livekit = _livekit_from_manifest(runtime)
    return RuntimeConfig(
        model_ref=model_ref,
        model_name=_model_name(document.get("model")),
        config_path=_resolve_config_path(runtime, manifest),
        recording=_recording_from_manifest(runtime, document),
        step_results=_step_results_from_manifest(runtime),
        livekit=livekit,
        streams=_streams_from_manifest(runtime, livekit),
        model_server=_model_server_from_manifest(runtime),
        shared_memory=_shared_memory_from_manifest(document.get("model")),
        webrtc_max_message_size=_webrtc_max_message_size_from_manifest(runtime),
    )


def load_workspace(directory: Path | None = None) -> RuntimeConfig:
    """Load the model workspace in *directory*: its manifest, with its code on the import path.

    The workspace is the directory that holds ``reactor.yaml``, the working
    directory when omitted. Its directory is put first on the import path, so
    a model referenced as ``"pipeline:Model"`` resolves to the code beside the
    manifest. Every entry point of the runtime starts this way.

    Raises:
        SystemExit: No ``reactor.yaml`` is there, or it is not valid YAML or
            carries no ``runtime.import``.
        ValueError: A block of the manifest has the wrong shape.
    """
    root = directory or Path.cwd()
    manifest = root / MANIFEST
    if not manifest.is_file():
        raise SystemExit(f"no {MANIFEST} found in {root}")
    sys.path.insert(0, str(manifest.parent))
    return load_config(manifest)


def _model_name(block: Any) -> str | None:
    """Read ``model.name``, the name the model is published under.

    The name is the model's identity on the platform, and it carries characters
    a Python class name cannot — ``mage-vl`` and ``morpheus-v4`` are hyphenated.
    A manifest that omits it leaves the name to be derived from the class.

    Args:
        block: The raw ``model:`` value from the manifest, if any.

    Returns:
        The published name, or ``None`` when the manifest states none.
    """
    if not isinstance(block, dict):
        return None
    name = block.get("name")
    return name if isinstance(name, str) and name else None


_MODEL_SERVER_KEYS = {
    "import": "import_ref",
    "max_batch": "max_batch",
    "batch_window": "batch_window",
}


def _model_server_from_manifest(runtime: dict[str, Any]) -> ModelServerConfig | None:
    """Parse the manifest's ``runtime.model_server`` block into a :class:`ModelServerConfig`.

    The block names the model half and its serving settings::

        runtime:
          import: plasma:Plasma
          model_server:
            import: plasma_model:PlasmaModel
            max_batch: 2
            batch_window: 0.005

    An unknown key is refused rather than ignored: a misspelt setting would
    otherwise leave the model server at its default without a word.

    Args:
        runtime: The manifest's ``runtime`` section.

    Returns:
        The parsed block, or ``None`` when the manifest has no ``model_server`` key.

    Raises:
        ValueError: The block is not a mapping (an empty ``model_server:``
            included), names a key it does not take, or holds a value of the
            wrong type or range.
    """
    if "model_server" not in runtime:
        return None
    block = runtime["model_server"]
    if not isinstance(block, dict):
        raise ValueError(
            f"runtime.model_server must be a block with `import: module:Class`, got {block!r}"
        )
    if not isinstance(block.get("import"), str):
        raise ValueError("runtime.model_server.import must name the model half as 'module:Class'")
    unknown = sorted(set(block) - set(_MODEL_SERVER_KEYS))
    if unknown:
        raise ValueError(
            f"runtime.model_server has unknown keys {unknown}; "
            f"it takes {', '.join(_MODEL_SERVER_KEYS)}"
        )
    return ModelServerConfig(**{_MODEL_SERVER_KEYS[key]: value for key, value in block.items()})


_SESSIONS_KEYS = ("sessions", "workers")
_SHARED_MEMORY_KEYS = {"input": "input_bytes", "output": "output_bytes"}


def _shared_memory_from_manifest(model: Any) -> SharedMemoryConfig:
    """Parse ``model.resources.sessions.shared_memory`` into a :class:`SharedMemoryConfig`.

    The block sizes the two shared-memory blocks of each session of a split
    model, as Kubernetes resource quantities (see :func:`_byte_quantity`)::

        model:
          resources:
            sessions:
              shared_memory:
                input: 1Mi
                output: 24Mi

    ``model.resources.workers`` is the block's former name. It is read the
    same way, with a deprecation warning, until reactor-runtime
    :data:`WORKERS_KEY_REFUSED_IN` refuses it; a manifest that sets both is
    refused. Only ``shared_memory`` is
    read. Every other key under ``model.resources`` and its ``sessions`` block
    sizes the deployment, not the runtime, and is ignored, as is a
    ``resources`` or ``sessions`` that is not a mapping. Inside
    ``shared_memory`` an unknown key is refused: a misspelt size would
    otherwise leave a session's memory at its default without a word.

    Args:
        model: The raw ``model:`` value from the manifest, if any.

    Returns:
        The declared sizes, with :data:`~reactor_runtime.core.DEFAULT_SHM_INPUT_BYTES`
        and :data:`~reactor_runtime.core.DEFAULT_SHM_OUTPUT_BYTES` for what the
        block leaves out or when there is no block.

    Raises:
        ValueError: ``model.resources`` sets both ``sessions`` and ``workers``;
            or ``shared_memory`` is not a mapping (an empty ``shared_memory:``
            included), names a key other than ``input`` and ``output``, or
            holds a size that is not a quantity of whole bytes, at least 1.
    """
    resources = model.get("resources") if isinstance(model, dict) else None
    if not isinstance(resources, dict):
        return SharedMemoryConfig()
    present = [key for key in _SESSIONS_KEYS if key in resources]
    if len(present) > 1:
        raise ValueError(
            "model.resources sets both `sessions` and `workers`: they are one block, "
            "keep `sessions`"
        )
    if not present:
        return SharedMemoryConfig()
    if present[0] == "workers":
        logger.warning(
            "model.resources.workers is deprecated: rename it to model.resources.sessions; "
            f"reactor-runtime {WORKERS_KEY_REFUSED_IN} refuses it"
        )
    sessions = resources[present[0]]
    if not isinstance(sessions, dict) or "shared_memory" not in sessions:
        return SharedMemoryConfig()
    where = f"model.resources.{present[0]}.shared_memory"
    block = sessions["shared_memory"]
    if not isinstance(block, dict):
        raise ValueError(f"{where} must be a block with `input` and `output` sizes, got {block!r}")
    unknown = sorted(set(block) - set(_SHARED_MEMORY_KEYS), key=str)
    if unknown:
        raise ValueError(
            f"{where} has unknown keys {unknown}; it takes {', '.join(_SHARED_MEMORY_KEYS)}"
        )
    return SharedMemoryConfig(
        **{
            _SHARED_MEMORY_KEYS[key]: _byte_quantity(f"{where}.{key}", value)
            for key, value in block.items()
        }
    )


_WEBRTC = "runtime.webrtc"
_WEBRTC_KEYS = ("max_message_size",)


def _webrtc_max_message_size_from_manifest(runtime: dict[str, Any]) -> int:
    """Parse ``runtime.webrtc.max_message_size``, the largest WebRTC data-channel message.

    The size is a Kubernetes resource quantity (see :func:`_byte_quantity`)::

        runtime:
          import: world:World
          webrtc:
            max_message_size: 256Mi

    A stepped session returns each step's result in one data-channel message,
    so a model whose steps return more media than the default 64 MiB raises it
    here. The runtime declares the size to every client in its SDP answer, and
    a connection carries the smaller of the two sides' limits: a client that
    declares less still gets ``step_result_too_large`` for a larger step. The
    limit holds in both directions and is process-wide, set on the media
    engine. The engine may queue up to twice the limit, and at least 128 MiB,
    on each data channel.

    An unknown key is refused rather than ignored: a misspelt size would
    otherwise leave the limit at its default without a word.

    Args:
        runtime: The manifest's ``runtime`` section.

    Returns:
        The size in bytes, or :data:`~reactor_runtime.core.DEFAULT_MAX_MESSAGE_BYTES`
        when the manifest has no ``webrtc`` block or the block sets no size.

    Raises:
        ValueError: ``webrtc`` is not a mapping (an empty ``webrtc:``
            included), names a key other than ``max_message_size``, or holds a
            size that is not a quantity of whole bytes from 256Ki to 1Gi.
    """
    if "webrtc" not in runtime:
        return DEFAULT_MAX_MESSAGE_BYTES
    block = runtime["webrtc"]
    if not isinstance(block, dict):
        raise ValueError(f"{_WEBRTC} must be a block with `max_message_size`, got {block!r}")
    unknown = sorted(set(block) - set(_WEBRTC_KEYS), key=str)
    if unknown:
        raise ValueError(
            f"{_WEBRTC} has unknown keys {unknown}; it takes {', '.join(_WEBRTC_KEYS)}"
        )
    if "max_message_size" not in block:
        return DEFAULT_MAX_MESSAGE_BYTES
    key = f"{_WEBRTC}.max_message_size"
    size = _byte_quantity(key, block["max_message_size"])
    if not MIN_MAX_MESSAGE_BYTES <= size <= MAX_MAX_MESSAGE_BYTES:
        raise ValueError(f"{key} must be from 256Ki to 1Gi; got {block['max_message_size']!r}")
    return size


_QUANTITY = re.compile(
    r"(?P<number>[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))"
    r"(?:(?P<suffix>[KMGTPE]i|[numkMGTPE])|[eE](?P<exponent>[+-]?[0-9]+))?"
)
_SUFFIX_FACTORS: dict[str, Fraction] = {
    "": Fraction(1),
    **{f"{s}i": Fraction(2) ** (10 * (i + 1)) for i, s in enumerate("KMGTPE")},
    **{s: Fraction(10) ** (3 * (i + 1)) for i, s in enumerate("kMGTPE")},
    "m": Fraction(1, 10**3),
    "u": Fraction(1, 10**6),
    "n": Fraction(1, 10**9),
}
_MAX_BYTES = 2**63 - 1


def _byte_quantity(key: str, value: Any) -> int:
    """Read a size given as a Kubernetes resource quantity into a number of bytes.

    A YAML integer is a number of bytes. A string is a quantity: a decimal
    number, with an optional sign and fraction, then an optional suffix, binary
    (``Ki Mi Gi Ti Pi Ei``), decimal (``n u m k M G T P E``), or a decimal
    exponent (``e6``, ``E-3``). This is the grammar of Kubernetes'
    ``resource.ParseQuantity``. The value is computed exactly and must be a
    whole number of bytes from 1 to ``2**63 - 1``: ``24Mi``, ``1.5Mi``,
    ``1e6``, ``1G`` and ``1048576`` are sizes; ``0``, ``-1Mi``, ``100m``,
    ``0.5``, ``1MiB`` and ``abc`` are not. A YAML float, such as an unquoted
    ``2.0``, is refused: a quantity with a fraction is written as a string.

    Args:
        key: The manifest key the value sits under, for the error message.
        value: The raw value from the manifest.

    Returns:
        The size in bytes.

    Raises:
        ValueError: The value is not a quantity of whole bytes, at least 1 and at
            most ``2**63 - 1``, naming *key*.
    """
    wrong = f"{key} must be a quantity of whole bytes, at least 1, such as 24Mi; got {value!r}"
    too_large = f"{key} must be at most {_MAX_BYTES} bytes; got {value!r}"
    if isinstance(value, float):
        raise ValueError(
            f"{wrong}, which YAML reads as a float: write the quantity as a string, such as '1.5Mi'"
        )
    if type(value) is int:
        size = Fraction(value)
    elif isinstance(value, str) and (match := _QUANTITY.fullmatch(value)):
        number = Fraction(Decimal(match["number"]))
        if match["exponent"] is None:
            size = number * _SUFFIX_FACTORS[match["suffix"] or ""]
        else:
            exponent = int(match["exponent"])
            # A number written in n characters lies within [10**-n, 10**n) when positive, so
            # outside these exponents it is below 1 or above _MAX_BYTES (under 10**19). Settling
            # those first keeps an exponent such as e999999999 from being computed.
            digits = len(match["number"])
            if exponent < -digits:
                raise ValueError(wrong)
            if exponent > digits + 19:
                raise ValueError(too_large if number > 0 else wrong)
            size = number * Fraction(10) ** exponent
    else:
        raise ValueError(wrong)
    if size.denominator != 1 or size < 1:
        raise ValueError(wrong)
    if size > _MAX_BYTES:
        raise ValueError(too_large)
    return int(size)


def import_model_class(model_ref: str) -> type[ReactorCore]:
    """Resolve a ``"module:Class"`` reference into the model class it names.

    Args:
        model_ref: An import reference of the form ``"package.module:Class"``.

    Returns:
        The referenced model class.

    Raises:
        ValueError: If the reference is not of the form ``"module:Class"``.
        TypeError: If the reference does not name a :class:`ReactorCore` subclass.
    """
    module_name, separator, class_name = model_ref.partition(":")
    if not separator or not module_name or not class_name:
        raise ValueError(f"model_ref must be 'module:Class', got {model_ref!r}")
    model_cls = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(model_cls, type) or not issubclass(model_cls, ReactorCore):
        raise TypeError(f"{model_ref} does not name a ReactorCore subclass")
    return model_cls


def _recording_from_manifest(runtime: dict[str, Any], document: dict[str, Any]) -> RecordingConfig:
    """Parse the manifest's ``recording:`` block into a :class:`RecordingConfig`.

    The block nests under ``runtime:``. A top-level ``recording:`` block is
    still honored for older manifests, and the nested block wins when both are
    present. A missing or non-mapping block leaves the recorder at its
    defaults, which record every streamed session; ``enabled: false`` turns it
    off. Unknown keys are ignored so a manifest can carry forward-looking
    settings without breaking an older runtime.

    Args:
        runtime: The manifest's ``runtime`` section.
        document: The whole manifest document, for the legacy top-level block.

    Returns:
        The parsed recorder configuration.
    """
    block = runtime.get("recording")
    if not isinstance(block, dict):
        block = document.get("recording")
    if not isinstance(block, dict):
        return RecordingConfig()
    raw_video = block.get("video")
    video: dict[str, Any] = raw_video if isinstance(raw_video, dict) else {}
    raw_audio = block.get("audio")
    audio: dict[str, Any] = raw_audio if isinstance(raw_audio, dict) else {}
    defaults = RecordingConfig()
    return RecordingConfig(
        enabled=bool(block.get("enabled", defaults.enabled)),
        chunk_seconds=int(block.get("chunk_seconds", defaults.chunk_seconds)),
        clip_max_seconds=int(block.get("clip_max_seconds", defaults.clip_max_seconds)),
        skip_leading_black=bool(block.get("skip_leading_black", defaults.skip_leading_black)),
        video_track=block.get("video_track"),
        audio_track=block.get("audio_track"),
        video_codec=str(video.get("codec", defaults.video_codec)),
        video_preset=str(video.get("preset", defaults.video_preset)),
        video_crf=int(video.get("crf", defaults.video_crf)),
        target_width=_optional_int(video.get("target_width")),
        target_height=_optional_int(video.get("target_height")),
        audio_codec=str(audio.get("codec", defaults.audio_codec)),
        audio_bitrate_kbps=int(audio.get("bitrate_kbps", defaults.audio_bitrate_kbps)),
    )


def _step_results_from_manifest(runtime: dict[str, Any]) -> StepResultsConfig:
    """Parse the manifest's ``runtime.step_results`` block into a :class:`StepResultsConfig`.

    A missing or non-mapping block leaves step results disabled at their
    defaults, and so does a non-mapping ``video`` or ``audio`` sub-block for
    its own settings. Unknown keys are ignored so a manifest can carry
    forward-looking settings without breaking an older runtime. The block names
    no tracks: every track of a step's output is kept as its own stream.

    Args:
        runtime: The manifest's ``runtime`` section.

    Returns:
        The parsed step-results configuration.

    Raises:
        ValueError: ``queue`` is below 1.
    """
    block = runtime.get("step_results")
    if not isinstance(block, dict):
        return StepResultsConfig()
    raw_video = block.get("video")
    video: dict[str, Any] = raw_video if isinstance(raw_video, dict) else {}
    raw_audio = block.get("audio")
    audio: dict[str, Any] = raw_audio if isinstance(raw_audio, dict) else {}
    defaults = StepResultsConfig()
    queue = int(block.get("queue", defaults.queue))
    if queue < 1:
        raise ValueError(f"runtime.step_results.queue must be at least 1, got {queue}")
    return StepResultsConfig(
        enabled=bool(block.get("enabled", defaults.enabled)),
        video_codec=str(video.get("codec", defaults.video_codec)),
        video_preset=str(video.get("preset", defaults.video_preset)),
        video_crf=int(video.get("crf", defaults.video_crf)),
        audio_codec=str(audio.get("codec", defaults.audio_codec)),
        audio_bitrate_kbps=int(audio.get("bitrate_kbps", defaults.audio_bitrate_kbps)),
        queue=queue,
    )


def _livekit_from_manifest(runtime: dict[str, Any]) -> LiveKitConfig:
    """Parse the manifest's ``runtime.livekit`` block into a :class:`LiveKitConfig`.

    A missing block, or a missing key in it, leaves that part empty. Unlike
    the recording and step-results blocks, a block of the wrong shape is
    refused rather than tolerated: every entry connects a room signal to the
    model, and one that is silently dropped is a signal the model never
    receives. A key present with no value (``livekit:`` or ``rpc:`` left
    empty) is refused the same way. Unknown keys are ignored so a manifest
    can carry forward-looking settings.

    Args:
        runtime: The manifest's ``runtime`` section.

    Returns:
        The parsed LiveKit configuration.

    Raises:
        LiveKitBlockError: The block, or one of its entries, has the wrong shape, or
            an inbound method is listed twice.
    """
    if "livekit" not in runtime:
        return LiveKitConfig()
    block = runtime["livekit"]
    if not isinstance(block, dict):
        raise LiveKitBlockError("runtime.livekit must be a mapping")
    return LiveKitConfig(
        rpc=_livekit_rpc(block["rpc"]) if "rpc" in block else (),
        topics=_livekit_topics(block["topics"]) if "topics" in block else (),
        media_inputs=(
            _livekit_media_inputs(block["media_inputs"]) if "media_inputs" in block else {}
        ),
    )


def check_manifest_blocks(config: RuntimeConfig, contract: ModelContract) -> None:
    """Refuse a manifest whose blocks name something *contract* does not declare.

    The runtime runs this when the model loads, so a wrong block stops the
    model from loading instead of failing in a session.

    Raises:
        ManifestBlockError: A :class:`LiveKitBlockError` or a
            :class:`StreamsBlockError`, naming the first entry that refers to
            something the model lacks.
    """
    check_livekit_block(config.livekit, contract)
    check_streams_block(config.streams, contract)


def check_streams_block(streams: Mapping[str, str], contract: ModelContract) -> None:
    """Refuse a ``runtime.streams`` block that maps a topic to anything but an audio input track.

    Raises:
        StreamsBlockError: Naming the first topic whose track the model does
            not declare as an audio input track.
    """
    for topic, track in streams.items():
        info = contract.tracks.get(track)
        if (
            info is None
            or info.direction is not TrackDirection.IN
            or info.kind is not TrackKind.AUDIO
        ):
            raise StreamsBlockError(
                f"runtime.streams: topic {topic!r} feeds input track {track!r}, "
                "which the model does not declare as an audio input track"
            )


def check_livekit_block(config: LiveKitConfig, contract: ModelContract) -> None:
    """Refuse a ``runtime.livekit`` block that names something *contract* does not declare.

    The runtime runs this when the model loads, so a wrong block stops the
    model from loading instead of failing in a session.

    Raises:
        LiveKitBlockError: Naming the first command, message, or input track
            the block refers to that the model lacks.
    """
    config.check(
        commands=contract.commands.keys(),
        messages=contract.messages.keys(),
        input_tracks=[
            name for name, info in contract.tracks.items() if info.direction is TrackDirection.IN
        ],
    )


def _livekit_rpc(raw: Any) -> tuple[LiveKitRpcMethod, ...]:
    if not isinstance(raw, list):
        raise LiveKitBlockError("runtime.livekit.rpc must be a list")
    entries: list[LiveKitRpcMethod] = []
    inbound: set[str] = set()
    for index, item in enumerate(raw):
        where = f"runtime.livekit.rpc[{index}]"
        if not isinstance(item, dict):
            raise LiveKitBlockError(f"{where} must be a mapping")
        method = item.get("method")
        if not isinstance(method, str) or not method:
            raise LiveKitBlockError(f"{where}.method must be a non-empty string")
        if ("command" in item) == ("message" in item):
            raise LiveKitBlockError(f"{where} needs exactly one of 'command' and 'message'")
        key = "command" if "command" in item else "message"
        target = item.get(key)
        if not isinstance(target, str) or not target:
            raise LiveKitBlockError(f"{where}.{key} must be a non-empty string")
        if key == "message":
            entries.append(LiveKitRpcMethod(method=method, message=target))
            continue
        # A participant keeps one handler per method name.
        if method in inbound:
            raise LiveKitBlockError(f"{where}: method {method!r} already runs a command")
        inbound.add(method)
        entries.append(LiveKitRpcMethod(method=method, command=target))
    return tuple(entries)


def _livekit_topics(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(t, str) and t for t in raw):
        raise LiveKitBlockError("runtime.livekit.topics must be a list of non-empty strings")
    return tuple(raw)


def _streams_from_manifest(runtime: dict[str, Any], livekit: LiveKitConfig) -> dict[str, str]:
    """Parse the manifest's ``runtime.streams`` block: each stream topic and the track it feeds.

    A missing block maps no topic. A topic listed here and also in
    ``runtime.livekit.media_inputs`` is refused: it belongs in one place, and
    a topic here already reaches the model over LiveKit too.

    Raises:
        StreamsBlockError: The block is not a mapping of non-empty topics to
            non-empty track names, or lists a topic ``media_inputs`` lists too.
    """
    if "streams" not in runtime:
        return {}
    raw = runtime["streams"]
    if (
        not isinstance(raw, dict)
        or not raw
        or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in raw.items())
    ):
        raise StreamsBlockError(
            "runtime.streams must map non-empty stream topics to input track names"
        )
    for topic in raw:
        if topic in livekit.media_inputs:
            raise StreamsBlockError(
                f"runtime.streams: topic {topic!r} is also in runtime.livekit.media_inputs; "
                "list it in runtime.streams alone"
            )
    return dict(raw)


def _livekit_media_inputs(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v for k, v in raw.items()
    ):
        raise LiveKitBlockError(
            "runtime.livekit.media_inputs must map non-empty source names to input track names"
        )
    return dict(raw)


def _optional_int(value: Any) -> int | None:
    """Coerce an optional manifest value to ``int``, leaving ``None`` as is."""
    return None if value is None else int(value)


def _resolve_config_path(runtime: dict[str, Any], manifest: Path) -> Path | None:
    """Resolve ``runtime.config`` to an absolute path, relative to the manifest.

    A relative ``config`` is resolved against the manifest's directory so it
    works regardless of the process's working directory. Returns ``None`` when
    no config file is named.

    Args:
        runtime: The manifest's ``runtime`` section.
        manifest: Path to the ``reactor.yaml`` file, whose parent anchors a
            relative config path.

    Returns:
        The absolute config path, or ``None`` when none is configured.
    """
    config = runtime.get("config")
    if not isinstance(config, str) or not config:
        return None
    candidate = Path(config)
    return candidate if candidate.is_absolute() else manifest.parent / candidate
